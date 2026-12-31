# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""PydanticAICatalog: the model built for each kind of provider, what a request
carries and where it arrives, the cache of built models, and capabilities.

A recording mock transport stands in for the network (see the ``wire``
fixture), so every URL asserted here is the one a gateway would receive.
"""

import contextlib
import json

import httpx2
import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput, PromptedOutput, ToolOutput
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider

from llm_catalog.core import Catalog, CatalogConfig
from llm_catalog.core.errors import ConfigError, LLMCatalogError, ResolutionError
from llm_catalog.pydantic_ai import PydanticAICatalog

BASE = "https://gateway.example.invalid/base"
OWN_BASE = "https://own.example.invalid"

# Minimal vendor responses, just enough for the SDK to parse a reply.
_ANTHROPIC_RESP = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "light-anthropic",
    "content": [{"type": "text", "text": "hi"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_OPENAI_CHAT_RESP = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "oai-light",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


async def _run(model) -> None:
    # The mock's reply only needs to get the request out; parsing may fail.
    with contextlib.suppress(Exception):
        await Agent(model).run("hi")


async def _run_stream(model) -> None:
    with contextlib.suppress(Exception):
        async with Agent(model).run_stream("hi") as result:
            await result.get_output()


# --- the model built for each kind of provider --------------------------------


def test_gateway_model_kinds(pac: PydanticAICatalog) -> None:
    assert isinstance(pac.model("reasoning"), AnthropicModel)
    assert isinstance(pac.model("fast"), OpenAIChatModel)  # "api": "chat"
    # No "api": the vendor's default is the Responses API, as in ai-sdk-catalog.
    assert isinstance(pac.model("respond"), OpenAIResponsesModel)
    assert isinstance(pac.model("search"), GoogleModel)


def test_models_of_other_providers(
    pac: PydanticAICatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sdk-key")
    assert isinstance(pac.model("chat"), AnthropicModel)
    # A server that speaks OpenAI's API is the "openai" vendor at another address.
    assert isinstance(pac.model("bulk"), OpenAIChatModel)


def test_model_by_address(pac: PydanticAICatalog) -> None:
    assert isinstance(pac.model("examplegw:light-anthropic"), AnthropicModel)
    # A model needs no listing when one route serves it.
    model = pac.model("fireworks:some/other-model")
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "some/other-model"


def test_the_sdk_is_given_the_models_own_id(config_dict: dict) -> None:
    models = config_dict["providers"]["examplegw"]["models"]
    models["light-anthropic"]["as"] = "claude-real-id"
    pac = PydanticAICatalog(config_dict)
    assert pac.model("reasoning").model_name == "claude-real-id"


def test_accepts_a_catalog_and_a_validated_config(config_dict: dict) -> None:
    catalog = Catalog(config_dict)
    assert PydanticAICatalog(catalog).catalog is catalog
    validated = CatalogConfig.model_validate(config_dict)
    assert isinstance(PydanticAICatalog(validated).model("reasoning"), AnthropicModel)


@pytest.mark.parametrize("api", ["responses", "languageModel"])
def test_openai_api_names_for_the_responses_api(config_dict: dict, api: str) -> None:
    config_dict["providers"]["examplegw"]["models"]["resp-openai"]["api"] = api
    pac = PydanticAICatalog(config_dict)
    assert isinstance(pac.model("respond"), OpenAIResponsesModel)


def test_a_vendors_api_by_its_own_name(config_dict: dict) -> None:
    config_dict["providers"]["examplegw"]["routes"]["anthropic"]["api"] = "messages"
    config_dict["providers"]["examplegw"]["routes"]["google"]["api"] = "generativeAI"
    pac = PydanticAICatalog(config_dict)
    assert isinstance(pac.model("reasoning"), AnthropicModel)
    assert isinstance(pac.model("search"), GoogleModel)


def test_unknown_vendor_fails_when_the_model_is_built(config_dict: dict) -> None:
    # A config may name a vendor only another library drives. It is valid,
    # and fails here only when that model is asked for.
    gateway = config_dict["providers"]["examplegw"]
    gateway["routes"]["mistral"] = {"path": "mistral/{model}"}
    gateway["models"]["m-large"] = {"route": "mistral"}
    pac = PydanticAICatalog(config_dict)
    assert pac.catalog.describe("examplegw:m-large").vendor == "mistral"
    with pytest.raises(LLMCatalogError, match=r'Vendor "mistral" .* is not supported'):
        pac.model("examplegw:m-large")
    assert pac._clients == []


@pytest.mark.parametrize(
    ("role", "route", "api"),
    [
        ("fast", "openai", "completion"),
        ("reasoning", "anthropic", "responses"),
        ("search", "google", "responses"),
    ],
)
def test_unsupported_api_fails_when_the_model_is_built(
    config_dict: dict, role: str, route: str, api: str
) -> None:
    gateway = config_dict["providers"]["examplegw"]
    gateway["routes"][route]["api"] = api
    gateway["models"]["light-openai"].pop("api")
    pac = PydanticAICatalog(config_dict)
    with pytest.raises(LLMCatalogError, match=f'sets api="{api}"'):
        pac.model(role)
    assert pac._clients == []


def test_missing_env_value_fails_with_the_cores_message(
    config_dict: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXAMPLEGW_API_KEY")
    pac = PydanticAICatalog(config_dict)
    with pytest.raises(
        ResolutionError,
        match='Provider "examplegw" needs "EXAMPLEGW_API_KEY", but no value was found',
    ):
        pac.model("fast")
    assert pac._clients == []


def test_unknown_role_fails_with_the_cores_message(pac: PydanticAICatalog) -> None:
    with pytest.raises(ResolutionError, match='No role "nope"'):
        pac.model("nope")


def test_typescript_only_fields_do_not_fail(config_dict: dict) -> None:
    # "options" and "providerOptions" are settings of the TypeScript AI SDK.
    gateway = config_dict["providers"]["examplegw"]
    gateway["options"] = {"organization": "{env:EXAMPLEGW_API_KEY}"}
    gateway["settings"] = {"providerOptions": {"openai": {"reasoningEffort": "low"}}}
    pac = PydanticAICatalog(config_dict)
    assert pac.model("fast").settings == {"temperature": 0.5, "max_tokens": 256}
    assert pac.model("respond").settings is None


# --- env and required_roles go to the Catalog built here ----------------------


async def test_env_is_passed_to_the_catalog(config_dict: dict, wire) -> None:
    pac = PydanticAICatalog(
        config_dict,
        env={"EXAMPLEGW_API_KEY": "from-the-mapping"},
        transport_factory=wire.transport,
    )
    wire.json = _OPENAI_CHAT_RESP
    await _run(pac.model("fast"))
    assert wire.requests[0].headers["authorization"] == "Bearer from-the-mapping"


def test_required_roles_are_passed_to_the_catalog(config_dict: dict) -> None:
    PydanticAICatalog(config_dict, required_roles=["fast", "chat"])
    with pytest.raises(ConfigError, match='"absent"'):
        PydanticAICatalog(config_dict, required_roles=["fast", "absent"])


def test_a_ready_catalog_takes_no_env_or_required_roles(config_dict: dict) -> None:
    catalog = Catalog(config_dict)
    with pytest.raises(TypeError, match="arguments of the Catalog"):
        PydanticAICatalog(catalog, env={})
    with pytest.raises(TypeError, match="arguments of the Catalog"):
        PydanticAICatalog(catalog, required_roles=["fast"])


# --- settings -----------------------------------------------------------------


def test_every_setting_gets_its_pydantic_ai_name(config_dict: dict) -> None:
    config_dict["providers"]["anthropic"]["models"]["claude-sonnet-5-5"] = {
        "settings": {
            "maxOutputTokens": 512,
            "temperature": 1,
            "topP": 0.9,
            "topK": 40,
            "presencePenalty": 0.1,
            "frequencyPenalty": 0.2,
            "stopSequences": ["END"],
            "seed": 7,
            "providerOptions": {"anthropic": {"effort": "low"}},
        }
    }
    pac = PydanticAICatalog(config_dict, env={})
    # The key comes from the SDK's own variable, which no test sets by default.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")
        settings = pac.model("chat").settings
    assert settings == {
        "max_tokens": 512,
        "temperature": 1,
        "top_p": 0.9,
        "top_k": 40,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.2,
        "stop_sequences": ["END"],
        "seed": 7,
    }


async def test_settings_reach_the_request(pac: PydanticAICatalog, wire) -> None:
    wire.json = _OPENAI_CHAT_RESP
    await _run(pac.model("fast"))
    body = json.loads(wire.requests[0].content)
    assert body["temperature"] == 0.5
    assert body["max_completion_tokens"] == 256


async def test_role_settings_go_on_top(pac: PydanticAICatalog, wire) -> None:
    assert pac.model("careful").settings == {"temperature": 0, "max_tokens": 256}
    wire.json = _OPENAI_CHAT_RESP
    await _run(pac.model("careful"))
    body = json.loads(wire.requests[0].content)
    assert body["temperature"] == 0
    assert body["max_completion_tokens"] == 256


# --- the cache of built models and their clients ------------------------------


def test_ids_with_the_same_address_and_settings_share_a_model(
    pac: PydanticAICatalog,
) -> None:
    first = pac.model("fast")
    assert pac.model("fast") is first
    assert pac.model("examplegw:light-openai") is first
    assert len(pac._clients) == 1


def test_a_role_with_settings_of_its_own_gets_a_model_of_its_own(
    pac: PydanticAICatalog,
) -> None:
    # "careful" and "fast" lead to one address. Whichever is asked for first,
    # neither gets the model built for the other.
    careful = pac.model("careful")
    fast = pac.model("fast")
    assert careful is not fast
    assert careful.settings == {"temperature": 0, "max_tokens": 256}
    assert fast.settings == {"temperature": 0.5, "max_tokens": 256}
    assert pac.model("examplegw:light-openai") is fast
    assert pac.model("careful") is careful


def test_a_built_model_is_returned_without_reading_the_environment(
    pac: PydanticAICatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = pac.model("fast")
    monkeypatch.delenv("EXAMPLEGW_API_KEY")
    assert pac.model("fast") is first


async def test_models_are_reused_and_clients_closed(config_dict: dict, wire) -> None:
    pac = PydanticAICatalog(config_dict, transport_factory=wire.transport)
    first = pac.model("fast")
    pac.model("reasoning")
    clients = list(pac._clients)
    assert len(clients) == 2  # one client per model
    await pac.aclose()
    assert all(client.is_closed for client in clients)
    assert pac._clients == []
    # Usable again after closing: models are rebuilt when asked for.
    assert pac.model("fast") is not first
    await pac.aclose()


async def test_async_with_closes_clients(config_dict: dict, wire) -> None:
    async with PydanticAICatalog(config_dict, transport_factory=wire.transport) as pac:
        pac.model("reasoning")
        (client,) = pac._clients
    assert client.is_closed


# --- output modes -------------------------------------------------------------


class _Schema(BaseModel):
    value: int


def test_output_for_modes(pac: PydanticAICatalog) -> None:
    Schema = _Schema
    assert isinstance(pac.output_for("fast", Schema), NativeOutput)  # the default
    assert isinstance(pac.output_for("reasoning", Schema), ToolOutput)
    assert isinstance(pac.output_for("respond", Schema), PromptedOutput)
    # By address too, and without the provider's key.
    address = "examplegw:light-anthropic"
    assert isinstance(pac.output_for(address, Schema), ToolOutput)


def test_capabilities_need_no_key(
    config_dict: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXAMPLEGW_API_KEY")
    pac = PydanticAICatalog(config_dict)
    assert isinstance(pac.output_for("reasoning", _Schema), ToolOutput)
    assert len(pac.grounding_tools("search")) == 2


# --- grounding ----------------------------------------------------------------


def test_grounding_tools(pac: PydanticAICatalog) -> None:
    assert len(pac.grounding_tools("search")) == 2  # web_search + code_execution
    assert len(pac.grounding_tools("examplegw:search-google")) == 2
    assert pac.grounding_tools("fast") == []


def test_grounding_unknown_raises(config_dict: dict) -> None:
    google = config_dict["providers"]["examplegw"]["models"]["search-google"]
    google["capabilities"]["grounding"] = ["bogus"]
    bad = PydanticAICatalog(config_dict)
    with pytest.raises(LLMCatalogError, match="Unknown grounding tool"):
        bad.grounding_tools("search")


# --- a gateway: each vendor's request arrives at the gateway's URL ------------


async def test_anthropic_reaches_gateway_url(pac: PydanticAICatalog, wire) -> None:
    wire.json = _ANTHROPIC_RESP
    await _run(pac.model("reasoning"))
    request = wire.requests[0]
    # The SDK sends "/v1/messages?beta=true" below its base URL. The gateway's
    # URL ends with the path, and the SDK's own query string is kept.
    assert str(request.url) == f"{BASE}/anthropic/light-anthropic?beta=true"
    assert request.headers["x-api-key"] == "test-key"


async def test_openai_chat_reaches_gateway_url(pac: PydanticAICatalog, wire) -> None:
    wire.json = _OPENAI_CHAT_RESP
    await _run(pac.model("fast"))
    request = wire.requests[0]
    assert str(request.url) == f"{BASE}/gpt/oai-light"
    assert request.headers["authorization"] == "Bearer test-key"
    # The slug is the name in the URL only: the SDK is given the model's id.
    assert json.loads(request.content)["model"] == "light-openai"


async def test_openai_responses_reaches_gateway_url(
    pac: PydanticAICatalog, wire
) -> None:
    await _run(pac.model("respond"))
    assert str(wire.requests[0].url) == f"{BASE}/gpt/resp-openai"


async def test_google_reaches_gateway_url(pac: PydanticAICatalog, wire) -> None:
    # google-genai sends "/v1beta/models/{model}:{method}" below the base URL.
    # A path with "{method}" replaces all of it.
    await _run(pac.model("search"))
    request = wire.requests[0]
    assert str(request.url) == f"{BASE}/gemini/search-google:generateContent"
    assert request.headers["x-goog-api-key"] == "test-key"


async def test_google_method_gets_the_gateways_name(
    pac: PydanticAICatalog, wire
) -> None:
    await _run_stream(pac.model("search"))
    assert str(wire.requests[0].url) == (
        f"{BASE}/gemini/search-google:customStreamGenerateContent?alt=sse"
    )


@pytest.mark.parametrize(
    ("role", "url"),
    [
        ("reasoning", f"{BASE}/anthropic/light-anthropic?beta=true"),
        ("fast", f"{BASE}/gpt/oai-light"),
        ("respond", f"{BASE}/gpt/resp-openai"),
    ],
)
async def test_a_streamed_call_reaches_the_same_url(
    pac: PydanticAICatalog, wire, role: str, url: str
) -> None:
    await _run_stream(pac.model(role))
    request = wire.requests[0]
    assert json.loads(request.content)["stream"] is True
    assert str(request.url) == url


async def test_google_path_without_a_method(config_dict: dict, wire) -> None:
    # A path with no "{method}" is where the URL ends for Google too, so only
    # the SDK's query string tells a streamed call from a plain one.
    config_dict["providers"]["examplegw"]["routes"]["google"] = {
        "path": "gemini/{model}"
    }
    pac = PydanticAICatalog(config_dict, transport_factory=wire.transport)
    await _run(pac.model("search"))
    assert str(wire.requests[-1].url) == f"{BASE}/gemini/search-google"
    await _run_stream(pac.model("search"))
    assert str(wire.requests[-1].url) == f"{BASE}/gemini/search-google?alt=sse"


@pytest.mark.parametrize(
    ("role", "url"),
    [
        (
            "reasoning",
            f"{BASE}/anthropic/light-anthropic?beta=true&api-version=2026-01-01",
        ),
        ("fast", f"{BASE}/gpt/oai-light?api-version=2026-01-01"),
        ("respond", f"{BASE}/gpt/resp-openai?api-version=2026-01-01"),
        (
            "search",
            f"{BASE}/gemini/search-google:generateContent?api-version=2026-01-01",
        ),
    ],
)
async def test_gateway_headers_and_query_arrive(
    config_dict: dict, wire, role: str, url: str
) -> None:
    gateway = config_dict["providers"]["examplegw"]
    gateway["headers"] = {"Authorization": "Bearer {env:EXAMPLEGW_API_KEY}"}
    gateway["query"] = {"api-version": "2026-01-01"}
    pac = PydanticAICatalog(config_dict, transport_factory=wire.transport)
    await _run(pac.model(role))
    request = wire.requests[0]
    assert str(request.url) == url
    # The config's header wins over the one the SDK sets itself.
    assert request.headers["authorization"] == "Bearer test-key"


# --- the vendor's own endpoint: no base URL, and the key left to the SDK ------


@pytest.mark.parametrize(
    ("vendor", "variable", "url", "header", "sent"),
    [
        (
            "anthropic",
            "ANTHROPIC_API_KEY",
            "https://api.anthropic.com/v1/messages?beta=true",
            "x-api-key",
            "sdk-key",
        ),
        (
            "openai",
            "OPENAI_API_KEY",
            "https://api.openai.com/v1/responses",
            "authorization",
            "Bearer sdk-key",
        ),
        (
            "google",
            "GOOGLE_API_KEY",
            "https://generativelanguage.googleapis.com/v1beta/models/some-model:generateContent",
            "x-goog-api-key",
            "sdk-key",
        ),
    ],
)
async def test_vendors_own_endpoint(  # noqa: PLR0913, PLR0917 - one row per vendor
    wire,
    monkeypatch: pytest.MonkeyPatch,
    vendor: str,
    variable: str,
    url: str,
    header: str,
    sent: str,
) -> None:
    monkeypatch.setenv(variable, "sdk-key")
    pac = PydanticAICatalog(
        {"providers": {vendor: {}}}, transport_factory=wire.transport
    )
    await _run(pac.model(f"{vendor}:some-model"))
    request = wire.requests[0]
    assert str(request.url) == url
    assert request.headers[header] == sent


# --- an address of its own, with a key and without ----------------------------


async def test_own_address_with_a_key(pac: PydanticAICatalog, wire) -> None:
    wire.json = _OPENAI_CHAT_RESP
    await _run(pac.model("bulk"))
    request = wire.requests[0]
    assert str(request.url) == (
        f"{OWN_BASE}/inference/v1/chat/completions?api-version=2026-01-01"
    )
    assert request.headers["x-tenant"] == "acme"
    assert request.headers["authorization"] == "Bearer fireworks-test-key"
    body = json.loads(request.content)
    assert body["model"] == "accounts/fireworks/models/gpt-oss-120b"


@pytest.mark.parametrize(
    ("vendor", "base", "variable", "url", "header"),
    [
        (
            # The config's base URL is the TypeScript SDK's root, with "/v1".
            "anthropic",
            f"{OWN_BASE}/v1",
            "ANTHROPIC_API_KEY",
            f"{OWN_BASE}/v1/messages?beta=true",
            "x-api-key",
        ),
        (
            "openai",
            f"{OWN_BASE}/v1",
            "OPENAI_API_KEY",
            f"{OWN_BASE}/v1/responses",
            "authorization",
        ),
        (
            "google",
            f"{OWN_BASE}/v1beta",
            "GOOGLE_API_KEY",
            f"{OWN_BASE}/v1beta/models/some-model:generateContent",
            "x-goog-api-key",
        ),
    ],
)
async def test_own_address_without_a_key_never_gets_the_vendors(  # noqa: PLR0913, PLR0917 - one row per vendor
    wire,
    monkeypatch: pytest.MonkeyPatch,
    vendor: str,
    base: str,
    variable: str,
    url: str,
    header: str,
) -> None:
    # The vendor's own key is in the environment, and it is another's: it
    # must not go to this address.
    monkeypatch.setenv(variable, "the-vendors-real-key")
    pac = PydanticAICatalog(
        {"providers": {"own": {"vendor": vendor, "baseURL": base}}},
        transport_factory=wire.transport,
    )
    await _run(pac.model("own:some-model"))
    request = wire.requests[0]
    assert str(request.url) == url
    assert header not in request.headers
    assert "the-vendors-real-key" not in str(request.headers.raw)


# --- timeouts match the clients Pydantic AI builds itself ---------------------


@pytest.mark.parametrize(
    ("role", "provider"),
    [
        ("search", GoogleProvider),
        ("reasoning", AnthropicProvider),
        ("fast", OpenAIProvider),
        ("respond", OpenAIProvider),
    ],
)
async def test_request_timeouts(pac: PydanticAICatalog, wire, role, provider) -> None:
    # Fails when a Pydantic AI release changes a timeout, so ours can follow.
    own = provider(api_key="test-key")._own_http_client
    await _run(pac.model(role))
    assert wire.requests[0].extensions["timeout"] == own.timeout.as_dict()


async def test_google_keeps_its_20_minute_timeout(pac: PydanticAICatalog, wire) -> None:
    await _run(pac.model("search"))
    timeout = wire.requests[0].extensions["timeout"]
    assert timeout["read"] == 20 * 60
    assert timeout["connect"] == 5


@pytest.mark.filterwarnings("error")
def test_google_model_builds_without_warnings(pac: PydanticAICatalog) -> None:
    # Pydantic AI warns about a client that still has httpx2's 5-second default.
    pac.model("search")


# --- the hooks ----------------------------------------------------------------


async def test_rewrite_hooks_reach_the_wire(config_dict: dict, wire) -> None:
    # header_rewrite and body_rewrite given to the catalog are applied to the
    # request that goes out, and see the gateway's URL.
    urls: list[str] = []

    def add_header(headers: httpx2.Headers) -> None:
        headers["x-gateway-extra"] = "on"

    def replace_body(request: httpx2.Request) -> bytes:
        urls.append(str(request.url))
        return b'{"replaced": true}'

    hooked = PydanticAICatalog(
        config_dict,
        header_rewrite=add_header,
        body_rewrite=replace_body,
        transport_factory=wire.transport,
    )
    wire.json = _ANTHROPIC_RESP
    await _run(hooked.model("reasoning"))
    request = wire.requests[0]
    url = f"{BASE}/anthropic/light-anthropic?beta=true"
    assert str(request.url) == url
    assert urls == [url]
    assert request.headers["x-gateway-extra"] == "on"
    assert request.content == b'{"replaced": true}'
