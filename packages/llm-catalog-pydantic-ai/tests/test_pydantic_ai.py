# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""PydanticAICatalog: model/provider kinds (gateway and direct), output modes,
grounding, and that requests reach the right URL (a recording mock transport
in place of the network; see the ``wire`` fixture)."""

import contextlib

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

from llm_catalog.core import Catalog
from llm_catalog.core.errors import LLMCatalogError
from llm_catalog.pydantic_ai import PydanticAICatalog

BASE = "https://gateway.example.invalid/base"
COMPAT_BASE = "https://compat.example.invalid/v1"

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


# --- model / provider kinds -------------------------------------------------


def test_gateway_model_kinds(pac: PydanticAICatalog) -> None:
    assert isinstance(pac.model_for_role("reasoning"), AnthropicModel)
    assert isinstance(pac.model_for_role("fast"), OpenAIChatModel)  # api=chat
    # api omitted -> the OpenAI vendor default is the Responses API (TS parity)
    assert isinstance(pac.model_for_role("respond"), OpenAIResponsesModel)
    assert isinstance(pac.model_for_role("search"), GoogleModel)


def test_direct_model_kinds(pac: PydanticAICatalog) -> None:
    assert isinstance(pac.model_for_role("chat"), AnthropicModel)
    # openai-compatible speaks Chat Completions
    assert isinstance(pac.model_for_role("bulk"), OpenAIChatModel)


def test_model_by_key(pac: PydanticAICatalog) -> None:
    assert isinstance(pac.model("examplegw:light-anthropic"), AnthropicModel)


def test_accepts_plain_config_mapping(config_dict: dict) -> None:
    # The wrapper validates raw config itself, like the core Catalog.
    pac = PydanticAICatalog(config_dict)
    assert isinstance(pac.model_for_role("reasoning"), AnthropicModel)


def test_unsupported_vendor_raises_at_use(config_dict: dict) -> None:
    # A shared config may route some vendors only from the TypeScript side;
    # they validate fine and fail here only when actually used.
    gw = config_dict["providers"][0]["gateway"]
    gw["backends"]["mistral"] = {
        "vendor": "mistral",
        "pathTemplate": "mistral/{slug}",
    }
    config_dict["providers"][0]["models"].append(
        {"id": "m-large", "backend": "mistral"}
    )
    pac = PydanticAICatalog(config_dict)
    with pytest.raises(LLMCatalogError, match="not supported by the Pydantic AI"):
        pac.model("examplegw:m-large")


def test_completion_api_raises(config_dict: dict) -> None:
    config_dict["providers"][0]["models"][1]["api"] = "completion"
    pac = PydanticAICatalog(config_dict)
    with pytest.raises(LLMCatalogError, match="Completions API"):
        pac.model_for_role("fast")


def test_openai_compatible_responses_raises(config_dict: dict) -> None:
    config_dict["providers"][2]["models"][0]["api"] = "responses"
    pac = PydanticAICatalog(config_dict)
    with pytest.raises(LLMCatalogError, match="Chat Completions"):
        pac.model_for_role("bulk")


# --- client lifecycle ---------------------------------------------------------


async def test_models_are_reused_and_clients_closed(config_dict: dict, wire) -> None:
    pac = PydanticAICatalog(config_dict, transport_factory=wire.transport)
    first = pac.model_for_role("fast")
    assert pac.model("examplegw:light-openai") is first  # one client per model
    pac.model_for_role("reasoning")
    clients = list(pac._clients)
    assert len(clients) == 2
    await pac.aclose()
    assert all(client.is_closed for client in clients)
    assert pac._clients == []
    # usable again after closing: models are rebuilt on demand
    assert pac.model_for_role("fast") is not first
    await pac.aclose()


async def test_async_with_closes_clients(config_dict: dict, wire) -> None:
    async with PydanticAICatalog(config_dict, transport_factory=wire.transport) as pac:
        pac.model_for_role("reasoning")
        (client,) = pac._clients
    assert client.is_closed


def test_failed_build_opens_no_client(config_dict: dict) -> None:
    config_dict["providers"][0]["models"][1]["api"] = "completion"
    pac = PydanticAICatalog(config_dict)
    with pytest.raises(LLMCatalogError):
        pac.model_for_role("fast")
    assert pac._clients == []


# --- output modes -----------------------------------------------------------


class _Schema(BaseModel):
    value: int


def test_output_for_modes(pac: PydanticAICatalog) -> None:
    Schema = _Schema
    assert isinstance(pac.output_for("fast", Schema), NativeOutput)  # native
    assert isinstance(pac.output_for("reasoning", Schema), ToolOutput)  # tool
    assert isinstance(pac.output_for("respond", Schema), PromptedOutput)  # prompted


# --- grounding --------------------------------------------------------------


def test_grounding_tools(pac: PydanticAICatalog) -> None:
    tools = pac.grounding_tools("search")
    assert len(tools) == 2  # web_search + code_execution


def test_grounding_unknown_raises(config_dict: dict) -> None:
    config_dict["providers"][0]["models"][3]["capabilities"]["grounding"] = ["bogus"]
    bad = PydanticAICatalog(Catalog(config_dict))
    with pytest.raises(LLMCatalogError, match="Unknown grounding tool"):
        bad.grounding_tools("search")


# --- reaches the gateway at the rewritten URL -------------------------------


async def _run(model) -> None:
    # The mock's reply only needs to get the request out; parsing may fail.
    with contextlib.suppress(Exception):
        await Agent(model).run("hi")


async def test_anthropic_reaches_gateway_url(pac: PydanticAICatalog, wire) -> None:
    wire.json = _ANTHROPIC_RESP
    await _run(pac.model_for_role("reasoning"))
    url = wire.requests[0].url
    # The SDK's own query string (?beta=true) is carried over to the gateway.
    assert str(url.copy_with(query=None)) == f"{BASE}/anthropic/light-anthropic"


async def test_openai_chat_reaches_gateway_url(pac: PydanticAICatalog, wire) -> None:
    wire.json = _OPENAI_CHAT_RESP
    await _run(pac.model_for_role("fast"))
    assert str(wire.requests[0].url) == f"{BASE}/gpt/oai-light"


async def test_google_reaches_gateway_url(pac: PydanticAICatalog, wire) -> None:
    # google-genai carries the model and action in the URL; both are rewritten.
    await _run(pac.model_for_role("search"))
    assert wire.requests[0].url.path == "/base/gemini/search-google:generateContent"


async def test_gateway_headers_and_query_reach_the_wire(
    config_dict: dict, wire
) -> None:
    gw = config_dict["providers"][0]["gateway"]
    gw["headers"] = {"Authorization": "Bearer {apiKey}"}
    gw["query"] = {"api-version": "2026-01-01"}
    pac = PydanticAICatalog(Catalog(config_dict), transport_factory=wire.transport)
    wire.json = _ANTHROPIC_RESP
    await _run(pac.model_for_role("reasoning"))
    request = wire.requests[0]
    assert request.url.path == "/base/anthropic/light-anthropic"
    # {apiKey} resolved from EXAMPLEGW_API_KEY, overriding the SDK's own auth
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.url.params.get("api-version") == "2026-01-01"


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
    await _run(pac.model_for_role(role))
    assert wire.requests[0].extensions["timeout"] == own.timeout.as_dict()


@pytest.mark.filterwarnings("error")
def test_google_model_builds_without_warnings(pac: PydanticAICatalog) -> None:
    # Pydantic AI warns about a client that still has httpx2's 5-second default.
    pac.model_for_role("search")


# --- direct providers hit the vendor endpoint (no rewrite) --------------------


async def test_direct_anthropic_reaches_vendor_url(
    pac: PydanticAICatalog, wire
) -> None:
    wire.json = _ANTHROPIC_RESP
    await _run(pac.model_for_role("chat"))
    request = wire.requests[0]
    assert request.url.host == "api.anthropic.com"
    assert request.url.path == "/v1/messages"
    # the vendor SDK's own key env var applies (ANTHROPIC_API_KEY)
    assert request.headers["x-api-key"] == "anthropic-test-key"


async def test_direct_openai_compatible_url_and_headers(
    pac: PydanticAICatalog, wire
) -> None:
    wire.json = _OPENAI_CHAT_RESP
    await _run(pac.model_for_role("bulk"))
    request = wire.requests[0]
    assert str(request.url) == f"{COMPAT_BASE}/chat/completions"
    assert request.headers["x-tenant"] == "acme"  # declarative vendor header
    assert request.headers["authorization"] == "Bearer fireworks-test-key"


async def test_rewrite_hooks_reach_the_wire(config_dict: dict, wire) -> None:
    # header_rewrite / body_rewrite passed to the catalog end up applied to the
    # outgoing gateway request.
    def add_header(headers: httpx2.Headers) -> None:
        headers["x-gateway-extra"] = "on"

    hooked = PydanticAICatalog(
        Catalog(config_dict),
        header_rewrite=add_header,
        body_rewrite=lambda _request: b'{"replaced": true}',
        transport_factory=wire.transport,
    )
    wire.json = _ANTHROPIC_RESP
    await _run(hooked.model_for_role("reasoning"))
    request = wire.requests[0]
    assert request.url.path == "/base/anthropic/light-anthropic"
    assert request.headers["x-gateway-extra"] == "on"
    assert request.content == b'{"replaced": true}'
