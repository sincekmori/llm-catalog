# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""AISDKCatalog: which API serves a model, the vendors and APIs that must
raise, request params, the clients' lifetime, and the request that leaves (a
recording mock transport stands in for the network; see the ``wire`` fixture).

These are also contract tests against the beta ``ai`` package: every one that
goes through ``ai.stream`` fails if ``ai`` stops honouring the injected client,
base URL, key or protocol.
"""

import contextlib
import json

import ai
import anthropic
import httpx2
import openai
import pytest
from ai.providers.anthropic import AnthropicMessagesProtocol
from ai.providers.openai import OpenAIChatCompletionsProtocol, OpenAIResponsesProtocol

from llm_catalog.ai_sdk import AISDKCatalog
from llm_catalog.core import Catalog
from llm_catalog.core.errors import ConfigError, LLMCatalogError, ResolutionError

BASE = "https://gateway.example.invalid/base"
OWN_BASE = "https://api.fireworks.example.invalid/inference/v1"
LOCAL_BASE = "http://localhost:11434/v1"


async def _send(model: ai.Model, params: ai.InferenceRequestParams | None = None):
    # The mock answers 418; only the request that left matters.
    with contextlib.suppress(ai.AIError):
        async with ai.stream(model, [ai.user_message("hi")], params=params) as stream:
            async for _ in stream:
                pass


async def _sent(config: dict, wire, model_id: str, **options) -> httpx2.Request:
    """Send one request for a role or an address, and return what left."""
    catalog = AISDKCatalog(config, transport_factory=wire.transport, **options)
    async with catalog:
        await _send(catalog.model(model_id), catalog.params(model_id))
    (request,) = wire.requests
    return request


# --- which API serves a model -------------------------------------------------


def test_apis_on_a_gateway(config_dict: dict) -> None:
    cat = AISDKCatalog(config_dict)
    assert isinstance(cat.model("reasoning").protocol, AnthropicMessagesProtocol)
    # The model says "chat".
    assert isinstance(cat.model("fast").protocol, OpenAIChatCompletionsProtocol)
    # `api` left out: OpenAI's default is the Responses API.
    assert isinstance(cat.model("respond").protocol, OpenAIResponsesProtocol)


def test_apis_at_an_endpoint_of_its_own(config_dict: dict) -> None:
    cat = AISDKCatalog(config_dict)
    assert isinstance(cat.model("chat").protocol, AnthropicMessagesProtocol)
    assert isinstance(cat.model("direct-responses").protocol, OpenAIResponsesProtocol)
    assert isinstance(cat.model("direct-chat").protocol, OpenAIChatCompletionsProtocol)
    # The provider says "chat" for all its models.
    assert isinstance(cat.model("bulk").protocol, OpenAIChatCompletionsProtocol)
    assert isinstance(cat.model("offline").protocol, OpenAIChatCompletionsProtocol)


@pytest.mark.parametrize(
    ("provider", "api", "protocol"),
    [
        ("anthropic", "languageModel", AnthropicMessagesProtocol),
        ("anthropic", "messages", AnthropicMessagesProtocol),
        ("anthropic", "chat", AnthropicMessagesProtocol),
        ("openai", "languageModel", OpenAIResponsesProtocol),
        ("openai", "responses", OpenAIResponsesProtocol),
        ("openai", "chat", OpenAIChatCompletionsProtocol),
    ],
)
def test_api_names_are_the_typescript_providers(
    config_dict: dict, provider: str, api: str, protocol: type
) -> None:
    # In ai-sdk-catalog `api` is a method of the vendor's provider. The same
    # name picks the same API here.
    config_dict["providers"][provider]["api"] = api
    cat = AISDKCatalog(config_dict)
    assert isinstance(cat.model(f"{provider}:some-model").protocol, protocol)


def test_a_model_is_asked_for_by_role_or_by_address(config_dict: dict) -> None:
    cat = AISDKCatalog(Catalog(config_dict))
    model = cat.model("examplegw:light-openai")
    assert isinstance(model, ai.Model)
    # The body carries the model's id; the slug is its name in the URL only.
    assert model.id == "light-openai"
    assert cat.model("fast") is model
    # A model no table lists is reached by its address.
    assert cat.model("openai:not-listed").id == "not-listed"


def test_as_is_the_id_the_sdk_is_given(config_dict: dict) -> None:
    config_dict["providers"]["examplegw"]["models"]["light-openai"]["as"] = "gpt-6-luna"
    assert AISDKCatalog(config_dict).model("fast").id == "gpt-6-luna"


def test_typescript_only_fields_are_passed_over(config_dict: dict) -> None:
    openai_provider = config_dict["providers"]["openai"]
    openai_provider["options"] = {"organization": "org-example"}
    openai_provider["settings"] = {
        "providerOptions": {"openai": {"reasoningEffort": "low"}}
    }
    cat = AISDKCatalog(config_dict)
    assert isinstance(cat.model("direct-chat"), ai.Model)
    assert cat.params("direct-chat") == ai.InferenceRequestParams()


# --- what must raise instead of going to another API --------------------------


@pytest.mark.parametrize("vendor", ["google", "mistral", "openai-compatible"])
def test_another_vendor_raises_when_the_model_is_built(
    config_dict: dict, vendor: str
) -> None:
    # A config may hold providers only the TypeScript side uses. They are
    # valid, and fail here only when a model of theirs is asked for.
    config_dict["providers"]["other"] = {
        "vendor": vendor,
        "baseURL": "https://other.example.invalid/v1",
    }
    cat = AISDKCatalog(config_dict)
    with pytest.raises(LLMCatalogError, match=f'the vendor "{vendor}"'):
        cat.model("other:m")
    assert cat._clients == []


def test_a_route_of_another_vendor_raises(config_dict: dict) -> None:
    gateway = config_dict["providers"]["examplegw"]
    gateway["routes"]["google"] = {"path": "gemini/{model}:{method}"}
    gateway["models"]["search-google"] = {"route": "google"}
    cat = AISDKCatalog(config_dict)
    with pytest.raises(LLMCatalogError, match='the vendor "google"'):
        cat.model("examplegw:search-google")


@pytest.mark.parametrize(
    ("provider", "api"),
    [
        ("anthropic", "responses"),
        ("anthropic", "completion"),
        ("openai", "completion"),
        ("openai", "embedding"),
        ("fireworks", "completion"),
    ],
)
def test_an_api_the_vendor_lacks_here_raises(
    config_dict: dict, provider: str, api: str
) -> None:
    config_dict["providers"][provider]["api"] = api
    cat = AISDKCatalog(config_dict)
    with pytest.raises(LLMCatalogError, match=f'api="{api}"'):
        cat.model(f"{provider}:some-model")
    # Nothing was opened for a model that could not be built.
    assert cat._clients == []


def test_a_models_api_wins_over_its_providers(config_dict: dict) -> None:
    config_dict["providers"]["fireworks"]["models"] = {"m": {"api": "completion"}}
    cat = AISDKCatalog(config_dict)
    with pytest.raises(LLMCatalogError, match='api="completion"'):
        cat.model("fireworks:m")
    assert isinstance(cat.model("bulk").protocol, OpenAIChatCompletionsProtocol)


def test_a_missing_value_raises_with_the_cores_message(
    config_dict: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXAMPLEGW_API_KEY")
    cat = AISDKCatalog(config_dict)
    with pytest.raises(
        ResolutionError,
        match='Provider "examplegw" needs "EXAMPLEGW_API_KEY", but no value was ',
    ):
        cat.model("fast")
    assert cat._clients == []
    # A provider whose values are there is not held back by it.
    assert isinstance(cat.model("bulk"), ai.Model)


def test_an_unknown_role_raises(config_dict: dict) -> None:
    with pytest.raises(ResolutionError, match='No role "nope"'):
        AISDKCatalog(config_dict).model("nope")


# --- the catalog underneath ---------------------------------------------------


async def test_env_is_passed_on_to_the_catalog(config_dict: dict, wire) -> None:
    request = await _sent(
        config_dict, wire, "fast", env={"EXAMPLEGW_API_KEY": "from-the-app"}
    )
    assert request.headers["authorization"] == "Bearer from-the-app"


def test_required_roles_are_passed_on_to_the_catalog(config_dict: dict) -> None:
    assert AISDKCatalog(config_dict, required_roles=["fast"]).catalog.roles()
    with pytest.raises(ConfigError, match='"summarize"'):
        AISDKCatalog(config_dict, required_roles=["fast", "summarize"])


def test_a_ready_catalog_keeps_its_own_env_and_roles(config_dict: dict) -> None:
    catalog = Catalog(config_dict)
    assert AISDKCatalog(catalog).catalog is catalog
    with pytest.raises(TypeError, match="belong to the Catalog"):
        AISDKCatalog(catalog, env={})
    with pytest.raises(TypeError, match="belong to the Catalog"):
        AISDKCatalog(catalog, required_roles=["fast"])


# --- request params -----------------------------------------------------------


def test_params_translate_the_merged_settings(config_dict: dict) -> None:
    cat = AISDKCatalog(config_dict)
    # The model's settings win over the provider's (temperature 0 -> 0.5).
    assert cat.params("fast") == ai.InferenceRequestParams(
        sampling={
            ai.TemperatureSamplerParams: ai.TemperatureSamplerParams(temperature=0.5),
            ai.TopPSamplerParams: ai.TopPSamplerParams(top_p=0.9),
            ai.SeedSamplerParams: ai.SeedSamplerParams(seed=7),
        },
        output=ai.OutputParams(max_tokens=256),
    )
    # The provider's setting stays where the model says nothing. Anthropic's SDK
    # takes no sampling arguments, so there they are fields of the body.
    assert cat.params("examplegw:light-anthropic") == ai.InferenceRequestParams(
        extra_body={"temperature": 0}
    )


def test_a_roles_settings_go_on_top(config_dict: dict) -> None:
    cat = AISDKCatalog(config_dict)
    by_role = cat.params("careful")
    assert by_role == ai.InferenceRequestParams(
        sampling={
            ai.TemperatureSamplerParams: ai.TemperatureSamplerParams(temperature=0),
            ai.TopPSamplerParams: ai.TopPSamplerParams(top_p=0.9),
            ai.SeedSamplerParams: ai.SeedSamplerParams(seed=7),
        },
        output=ai.OutputParams(max_tokens=64),
    )
    # The address the role names has the model's settings only.
    assert cat.params("examplegw:light-openai") == cat.params("fast")
    assert cat.params("examplegw:light-openai") != by_role
    # The model is one and the same: it holds no settings.
    assert cat.model("careful") is cat.model("examplegw:light-openai")


def test_params_need_no_key(config_dict: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXAMPLEGW_API_KEY")
    cat = AISDKCatalog(config_dict)
    assert cat.params("reasoning").sampling


def test_params_are_empty_without_settings(config_dict: dict) -> None:
    assert AISDKCatalog(config_dict).params("chat") == ai.InferenceRequestParams()


def test_penalties_and_top_k(config_dict: dict) -> None:
    config_dict["providers"]["openai"]["settings"] = {
        "topK": 40,
        "presencePenalty": 0.1,
        "frequencyPenalty": 0.2,
        "providerOptions": {"openai": {"reasoningEffort": "low"}},  # passed over
    }
    assert AISDKCatalog(config_dict).params("openai:m") == ai.InferenceRequestParams(
        sampling={
            ai.TopKSamplerParams: ai.TopKSamplerParams(top_k=40),
            ai.RepetitionPenaltyParams: ai.RepetitionPenaltyParams(
                presence_penalty=0.1, frequency_penalty=0.2
            ),
        }
    )


def test_stop_sequences_go_by_each_apis_own_name(config_dict: dict) -> None:
    config_dict["providers"]["examplegw"]["settings"] = {"stopSequences": ["END"]}
    cat = AISDKCatalog(config_dict)
    assert cat.params("reasoning").extra_body == {"stop_sequences": ["END"]}
    assert cat.params("fast").extra_body == {"stop": ["END"]}
    with pytest.raises(LLMCatalogError, match="no parameter for stop sequences"):
        cat.params("respond")


async def test_params_reach_the_request_body(config_dict: dict, wire) -> None:
    request = await _sent(config_dict, wire, "fast")
    body = json.loads(request.content)
    assert body["model"] == "light-openai"
    assert body["temperature"] == 0.5
    assert body["top_p"] == 0.9
    assert body["seed"] == 7
    assert body["max_completion_tokens"] == 256


async def test_anthropics_sampling_settings_reach_the_request_body(
    config_dict: dict, wire
) -> None:
    config_dict["providers"]["examplegw"]["settings"] = {
        "temperature": 0.3,
        "topP": 0.8,
        "topK": 40,
        "stopSequences": ["END"],
    }
    request = await _sent(config_dict, wire, "reasoning")
    body = json.loads(request.content)
    assert {
        key: body[key] for key in ("temperature", "top_p", "top_k", "stop_sequences")
    } == {"temperature": 0.3, "top_p": 0.8, "top_k": 40, "stop_sequences": ["END"]}


async def test_a_roles_settings_reach_the_request_body(config_dict: dict, wire) -> None:
    request = await _sent(config_dict, wire, "careful")
    body = json.loads(request.content)
    assert body["temperature"] == 0
    assert body["top_p"] == 0.9
    assert body["max_completion_tokens"] == 64


# --- the clients' lifetime ----------------------------------------------------


async def test_models_are_reused_and_clients_closed(config_dict: dict, wire) -> None:
    cat = AISDKCatalog(config_dict, transport_factory=wire.transport)
    first = cat.model("fast")
    assert cat.model("examplegw:light-openai") is first  # one client per model
    cat.model("reasoning")
    clients = list(cat._clients)
    assert len(clients) == 2
    await cat.aclose()
    assert all(client.is_closed for client in clients)
    assert cat._clients == []
    # Usable again after closing: a model is built anew when asked for.
    assert cat.model("fast") is not first
    await cat.aclose()


# --- a gateway gets the request at its `path`, and nothing after it -----------


async def test_anthropic_on_a_gateway(config_dict: dict, wire) -> None:
    request = await _sent(config_dict, wire, "reasoning")
    # The SDK's own "/v1/messages" is gone: the URL ends with the path.
    assert str(request.url) == f"{BASE}/anthropic/light-anthropic"
    assert request.headers["x-api-key"] == "test-key"  # the gateway's key
    assert json.loads(request.content)["model"] == "light-anthropic"


async def test_openai_chat_on_a_gateway(config_dict: dict, wire) -> None:
    request = await _sent(config_dict, wire, "fast")
    # The slug is the name in the URL; the body keeps the model's id.
    assert str(request.url) == f"{BASE}/gpt/oai-light"
    assert request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == "light-openai"
    assert "messages" in body


async def test_openai_responses_on_a_gateway(config_dict: dict, wire) -> None:
    request = await _sent(config_dict, wire, "respond")
    assert str(request.url) == f"{BASE}/gpt/resp-openai"
    # A Responses API body ("input"), not a Chat Completions one ("messages").
    body = json.loads(request.content)
    assert "input" in body
    assert "messages" not in body


@pytest.mark.parametrize(
    ("role", "url"),
    [
        ("reasoning", f"{BASE}/anthropic/light-anthropic"),
        ("fast", f"{BASE}/gpt/oai-light"),
        ("respond", f"{BASE}/gpt/resp-openai"),
    ],
)
async def test_plain_and_streamed_calls_reach_one_url(
    config_dict: dict, wire, role: str, url: str
) -> None:
    async with AISDKCatalog(config_dict, transport_factory=wire.transport) as cat:
        with contextlib.suppress(ai.AIError):
            await ai.generate(cat.model(role), [ai.user_message("hi")])
        await _send(cat.model(role))
    assert [str(request.url) for request in wire.requests] == [url, url]


async def test_the_configs_headers_and_query_arrive(config_dict: dict, wire) -> None:
    gateway = config_dict["providers"]["examplegw"]
    gateway["headers"] = {
        "Authorization": "Bearer {env:EXAMPLEGW_API_KEY}",
        "x-tenant": "acme",
    }
    gateway["query"] = {"api-version": "2026-01-01"}
    request = await _sent(config_dict, wire, "reasoning")
    assert str(request.url) == (
        f"{BASE}/anthropic/light-anthropic?api-version=2026-01-01"
    )
    # On top of the key the SDK sends its own way.
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["x-api-key"] == "test-key"
    assert request.headers["x-tenant"] == "acme"


async def test_requests_get_the_sdks_own_timeout(config_dict: dict, wire) -> None:
    # The catalog sets no timeout on its client: both SDKs read httpx2's
    # default of 5 seconds as "not set" and send their own default instead.
    async with AISDKCatalog(config_dict, transport_factory=wire.transport) as cat:
        await _send(cat.model("reasoning"))  # anthropic
        await _send(cat.model("fast"))  # openai
    assert [request.extensions["timeout"] for request in wire.requests] == [
        anthropic.DEFAULT_TIMEOUT.as_dict(),
        openai.DEFAULT_TIMEOUT.as_dict(),
    ]


# --- a vendor's own endpoint: no base URL, the key left to `ai` ---------------


async def test_anthropic_at_its_own_endpoint(config_dict: dict, wire) -> None:
    request = await _sent(config_dict, wire, "chat")
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    # `ai` reads the vendor's own variable (ANTHROPIC_API_KEY).
    assert request.headers["x-api-key"] == "anthropic-test-key"


async def test_openai_at_its_own_endpoint(config_dict: dict, wire) -> None:
    async with AISDKCatalog(config_dict, transport_factory=wire.transport) as cat:
        await _send(cat.model("direct-responses"))
        await _send(cat.model("direct-chat"))
    responses, chat = wire.requests
    assert str(responses.url) == "https://api.openai.com/v1/responses"
    assert str(chat.url) == "https://api.openai.com/v1/chat/completions"
    assert responses.headers["authorization"] == "Bearer openai-test-key"
    assert chat.headers["authorization"] == "Bearer openai-test-key"


async def test_a_key_from_the_config_at_the_vendors_endpoint(
    config_dict: dict, wire
) -> None:
    config_dict["providers"]["openai"]["apiKey"] = "{env:FIREWORKS_API_KEY}"
    request = await _sent(config_dict, wire, "direct-chat")
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer fireworks-test-key"


# --- an address of its own, with and without a key ----------------------------


async def test_an_address_of_its_own_with_a_key(config_dict: dict, wire) -> None:
    request = await _sent(config_dict, wire, "bulk")
    assert str(request.url) == f"{OWN_BASE}/chat/completions?api-version=2026-01-01"
    assert request.headers["authorization"] == "Bearer fireworks-test-key"
    assert request.headers["x-tenant"] == "acme"
    body = json.loads(request.content)
    assert body["model"] == "accounts/fireworks/models/gpt-oss-120b"


async def test_an_address_of_its_own_with_no_key_gets_none(
    config_dict: dict, wire
) -> None:
    request = await _sent(config_dict, wire, "offline")
    assert str(request.url) == f"{LOCAL_BASE}/chat/completions"
    assert json.loads(request.content)["model"] == "gemma4:e4b"
    # OPENAI_API_KEY is set, and is a key for another place: it stays home.
    assert "authorization" not in request.headers
    assert "x-api-key" not in request.headers


async def test_anthropic_at_an_address_of_its_own_with_no_key(
    config_dict: dict, wire
) -> None:
    # "baseURL" is the root the TypeScript SDK takes, which ends in "/v1".
    config_dict["providers"]["claude"] = {
        "vendor": "anthropic",
        "baseURL": "https://claude.example.invalid/v1",
    }
    request = await _sent(config_dict, wire, "claude:claude-sonnet-5-5")
    assert str(request.url) == "https://claude.example.invalid/v1/messages"
    # ANTHROPIC_API_KEY is set, and stays home too.
    assert "x-api-key" not in request.headers
    assert "authorization" not in request.headers


async def test_a_header_of_the_config_stands_in_for_the_key(
    config_dict: dict, wire
) -> None:
    config_dict["providers"]["local"]["headers"] = {
        "Authorization": "Bearer {env:EXAMPLEGW_API_KEY}"
    }
    request = await _sent(config_dict, wire, "offline")
    assert request.headers["authorization"] == "Bearer test-key"


# --- the hooks ----------------------------------------------------------------


async def test_rewrite_hooks_reach_the_wire(config_dict: dict, wire) -> None:
    def add_header(headers: httpx2.Headers) -> None:
        headers["x-gateway-extra"] = "on"

    request = await _sent(
        config_dict,
        wire,
        "reasoning",
        header_rewrite=add_header,
        body_rewrite=lambda _request: b'{"replaced": true}',
    )
    assert request.url.path == "/base/anthropic/light-anthropic"
    assert request.headers["x-gateway-extra"] == "on"
    assert request.content == b'{"replaced": true}'


async def test_header_rewrite_runs_for_a_model_with_no_key(
    config_dict: dict, wire
) -> None:
    seen: list[dict[str, str]] = []

    def note(headers: httpx2.Headers) -> None:
        seen.append(dict(headers))
        headers["x-gateway-extra"] = "on"

    request = await _sent(config_dict, wire, "offline", header_rewrite=note)
    assert request.headers["x-gateway-extra"] == "on"
    # The hook sees the request as it leaves: with no key in it.
    assert "authorization" not in seen[0]
