# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""LiteLLM adapter: calls reach the place the config describes, answers come
back in OpenAI's form, and timeouts, retries and hooks reach the gateway.

The gateway is respx's mock of ``httpx``, below everything LiteLLM does: what
it sees is what would leave the machine.
"""

import contextlib
import json
from pathlib import Path
from typing import Any

import httpx
import litellm
import pytest
import respx
from litellm import CustomStreamWrapper
from litellm.types.utils import ModelResponse

import llm_catalog.litellm as adapter
from llm_catalog.core import Catalog, ConfigError, ResolutionError
from llm_catalog.core.errors import LLMCatalogError
from llm_catalog.litellm import (
    CONFIG_ENV_VAR,
    ChatCatalogLLM,
    ProviderNameCollisionWarning,
)

BASE = "https://gateway.example.invalid/base"
HI = [{"role": "user", "content": "hi"}]

_ANTHROPIC = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "hello"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_CHAT = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_RESPONSES = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "status": "completed",
    "model": "m",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hello", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}
_GOOGLE = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "hello"}]},
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 1,
        "candidatesTokenCount": 1,
        "totalTokenCount": 2,
    },
}


def _sse(*events: dict[str, Any], named: bool = False) -> bytes:
    lines = [
        (f"event: {event['type']}\n" if named else "")
        + f"data: {json.dumps(event)}\n\n"
        for event in events
    ]
    return "".join(lines).encode()


def _chat_chunk(text: str | None, finish: str | None = None) -> dict[str, Any]:
    delta = {} if text is None else {"role": "assistant", "content": text}
    return {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _google_chunk(text: str, **more: Any) -> dict[str, Any]:
    content = {"role": "model", "parts": [{"text": text}]}
    return {"candidates": [{"content": content, "index": 0, **more}]}


_ANTHROPIC_STREAM = _sse(
    {"type": "message_start", "message": {**_ANTHROPIC, "content": []}},
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    *(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        }
        for text in ("he", "llo")
    ),
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": 1},
    },
    {"type": "message_stop"},
    named=True,
)
_CHAT_STREAM = (
    _sse(_chat_chunk("he"), _chat_chunk("llo"), _chat_chunk(None, "stop"))
    + b"data: [DONE]\n\n"
)
_RESPONSES_STREAM = _sse(
    {
        "type": "response.created",
        "response": {**_RESPONSES, "status": "in_progress", "output": []},
    },
    *(
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        }
        for text in ("he", "llo")
    ),
    {"type": "response.completed", "response": _RESPONSES},
    named=True,
)
_GOOGLE_STREAM = _sse(_google_chunk("he"), _google_chunk("llo", finishReason="STOP"))

# Each API on the gateway: the model asked for, the path a plain call and a
# streamed one have to arrive at, and what the vendor answers to each.
APIS = [
    pytest.param(
        "light-anthropic",
        "/base/anthropic/light-anthropic/messages",
        "/base/anthropic/light-anthropic/messages",
        _ANTHROPIC,
        _ANTHROPIC_STREAM,
        id="anthropic",
    ),
    pytest.param(
        "light-openai",
        "/base/gpt/oai-light/chat/completions",
        "/base/gpt/oai-light/chat/completions",
        _CHAT,
        _CHAT_STREAM,
        id="openai-chat",
    ),
    pytest.param(
        "resp-openai",
        "/base/gpt/resp-openai/responses",
        "/base/gpt/resp-openai/responses",
        _RESPONSES,
        _RESPONSES_STREAM,
        id="openai-responses",
    ),
    pytest.param(
        "search-google",
        "/base/gemini/search-google:generateContent",
        "/base/gemini/search-google:customStreamGenerateContent",
        _GOOGLE,
        _GOOGLE_STREAM,
        id="google",
    ),
]


def _text(resp: object) -> str | None:
    assert isinstance(resp, ModelResponse)
    assert resp.object == "chat.completion"
    return resp.choices[0].message.content


def _pieces(chunks: list[Any]) -> str:
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks)


def _arrived(mock: respx.MockRouter, path: str) -> httpx.Request:
    """Return the one request that was sent, which has to be at ``path``."""
    assert [call.request.url.path for call in mock.calls] == [path]
    return mock.calls[0].request


# --- where a call goes, and what comes back -----------------------------------


@pytest.mark.parametrize(("model", "path", "_stream_path", "answer", "_stream"), APIS)
async def test_a_plain_call(
    registered, model, path, _stream_path, answer, _stream
) -> None:
    kwargs: dict[str, Any] = {"model": f"examplegw/{model}", "messages": HI}
    for is_async in (False, True):
        with respx.mock as mock:
            mock.route().respond(200, json=answer)
            resp = (
                await litellm.acompletion(**kwargs)
                if is_async
                else litellm.completion(**kwargs)
            )
            request = _arrived(mock, path)
        assert _text(resp) == "hello"
        # The config's headers and query arrive, whatever LiteLLM sets itself.
        assert request.headers["x-team"] == "a"
        assert request.url.params["api-version"] == "2026-01-01"


@pytest.mark.parametrize(("model", "_path", "path", "_answer", "stream"), APIS)
async def test_a_streamed_call(registered, model, _path, path, _answer, stream) -> None:
    kwargs: dict[str, Any] = {
        "model": f"examplegw/{model}",
        "messages": HI,
        "stream": True,
    }
    for is_async in (False, True):
        with respx.mock as mock:
            mock.route().respond(
                200, headers={"content-type": "text/event-stream"}, content=stream
            )
            if is_async:
                resp = await litellm.acompletion(**kwargs)
                assert isinstance(resp, CustomStreamWrapper)
                chunks = [chunk async for chunk in resp]
            else:
                resp = litellm.completion(**kwargs)
                assert isinstance(resp, CustomStreamWrapper)
                chunks = list(resp)
            _arrived(mock, path)
        assert _pieces(chunks) == "hello"


def test_responses_of_a_model_litellm_does_not_know_come_whole(registered) -> None:
    # LiteLLM streams the Responses API only for models of its own list. For any
    # other name it asks for the whole answer and hands it out as a stream.
    with respx.mock as mock:
        mock.route().respond(200, json=_RESPONSES)
        resp = litellm.completion(model="examplegw/own-name", messages=HI, stream=True)
        assert isinstance(resp, CustomStreamWrapper)
        assert _pieces(list(resp)) == "hello"
        request = _arrived(mock, "/base/gpt/own-name/responses")
    assert not json.loads(request.content).get("stream")


def test_the_sdk_is_given_the_models_own_id(registered, config_dict) -> None:
    models = config_dict["providers"]["examplegw"]["models"]
    models["light-openai"]["as"] = "gpt-real-id"
    registered.handler.set_catalog(Catalog(config_dict))
    with respx.mock as mock:
        mock.route().respond(200, json=_CHAT)
        litellm.completion(model="examplegw/fast", messages=HI)
        request = _arrived(mock, "/base/gpt/oai-light/chat/completions")
    assert json.loads(request.content)["model"] == "gpt-real-id"


# --- roles, addresses and settings --------------------------------------------


@pytest.mark.parametrize(
    ("model", "sent"),
    [
        ("examplegw/light-openai", {"temperature": 0.5}),
        ("examplegw/fast", {"temperature": 0.5}),
        ("examplegw/careful", {"temperature": 0, "max_tokens": 9}),
    ],
)
def test_a_role_or_a_model_with_its_settings(registered, model, sent) -> None:
    with respx.mock as mock:
        mock.route().respond(200, json=_CHAT)
        litellm.completion(model=model, messages=HI)
        body = json.loads(mock.calls[0].request.content)
    assert {key: body[key] for key in body if key in {"temperature", "max_tokens"}} == (
        sent
    )


def test_what_the_caller_passes_wins(registered) -> None:
    with respx.mock as mock:
        mock.route().respond(200, json=_CHAT)
        litellm.completion(model="examplegw/careful", messages=HI, temperature=1)
        body = json.loads(mock.calls[0].request.content)
    assert (body["temperature"], body["max_tokens"]) == (1, 9)


def test_a_name_that_is_neither_role_nor_model_fails(registered) -> None:
    with pytest.raises(Exception, match='several routes could serve "nowhere"'):
        litellm.completion(model="examplegw/nowhere", messages=HI)


# --- keys ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "answer", "header", "value"),
    [
        ("light-anthropic", _ANTHROPIC, "x-api-key", "test-key"),
        ("light-openai", _CHAT, "authorization", "Bearer test-key"),
        ("resp-openai", _RESPONSES, "authorization", "Bearer test-key"),
        ("search-google", _GOOGLE, "x-goog-api-key", "test-key"),
    ],
)
def test_the_configs_key_is_sent(registered, model, answer, header, value) -> None:
    with respx.mock as mock:
        mock.route().respond(200, json=answer)
        litellm.completion(model=f"examplegw/{model}", messages=HI)
        assert mock.calls[0].request.headers[header] == value


@pytest.mark.parametrize(
    ("vendor", "api", "answer"),
    [
        ("anthropic", None, _ANTHROPIC),
        ("openai", "chat", _CHAT),
        ("openai", None, _RESPONSES),
        ("google", None, _GOOGLE),
    ],
)
async def test_an_endpoint_with_no_key_is_sent_none(vendor, api, answer) -> None:
    # Neither the stand-in nor the vendor's own variable, whose key is another's.
    place = {"vendor": vendor, "baseURL": "http://localhost:1/v1"}
    if api is not None:
        place["api"] = api
    handler = ChatCatalogLLM({"providers": {"here": place}})
    call = handler._prep("m", HI, {}, {"custom_llm_provider": "here"}, 5)
    with respx.mock as mock:
        mock.route().respond(200, json=answer)
        litellm.completion(client=handler._sync_client(call), **call.kwargs)
        request = mock.calls[0].request
    assert request.url.host == "localhost"
    sent = f"{request.url} {dict(request.headers)}"
    assert "env-key" not in sent
    assert "no-key" not in sent


def test_a_missing_value_fails_with_its_name(registered, monkeypatch) -> None:
    monkeypatch.delenv("EXAMPLEGW_API_KEY")
    with (
        respx.mock as mock,
        pytest.raises(Exception, match='needs "EXAMPLEGW_API_KEY"'),
    ):
        litellm.completion(model="examplegw/fast", messages=HI)
    assert not mock.calls


def test_env_is_the_apps_own_lookup(config_dict, monkeypatch) -> None:
    monkeypatch.delenv("EXAMPLEGW_API_KEY")
    handler = ChatCatalogLLM(config_dict, env={"EXAMPLEGW_API_KEY": "from-the-app"})
    call = handler._prep("fast", HI, {}, None, None)
    assert call.model.api_key == "from-the-app"


# --- the vendor's own endpoint, and what cannot be driven ---------------------


def test_a_vendors_own_endpoint(registered) -> None:
    with respx.mock as mock:
        route = mock.post("https://api.anthropic.com/v1/messages").respond(
            200, json=_ANTHROPIC
        )
        resp = litellm.completion(model="claude-direct/chat", messages=HI)
    assert route.calls[0].request.headers["x-api-key"] == "anthropic-env-key"
    assert _text(resp) == "hello"


def test_a_vendor_it_cannot_drive_is_refused(config_dict) -> None:
    config_dict["providers"]["mistral-direct"] = {"vendor": "mistral"}
    handler = ChatCatalogLLM(config_dict)
    with pytest.raises(LLMCatalogError, match='has the vendor "mistral"'):
        handler._prep("m", HI, {}, {"custom_llm_provider": "mistral-direct"}, None)


def test_an_api_it_cannot_drive_is_refused(config_dict) -> None:
    models = config_dict["providers"]["examplegw"]["models"]
    models["light-openai"]["api"] = "completion"
    with pytest.raises(LLMCatalogError, match='sets api="completion"'):
        ChatCatalogLLM(config_dict)._prep("fast", HI, {}, None, None)


# --- timeouts, retries and hooks ----------------------------------------------


@pytest.mark.parametrize("seconds", [None, 7])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "model", ["light-anthropic", "light-openai", "resp-openai", "search-google"]
)
async def test_timeout_reaches_the_gateway(registered, model, stream, seconds) -> None:
    # LiteLLM applies the timeout in a different place for each vendor, plain or
    # streaming, sync or async.
    kwargs: dict[str, Any] = {
        "model": f"examplegw/{model}",
        "messages": HI,
        "stream": stream,
        "timeout": seconds,
    }
    with respx.mock(assert_all_called=False) as mock:
        route = mock.route(host="gateway.example.invalid").respond(400)
        # The mock's 400 ends each call; only the outgoing requests matter. Some
        # vendors send theirs on the first read of the stream.
        with contextlib.suppress(Exception):
            resp = litellm.completion(**kwargs)
            if isinstance(resp, CustomStreamWrapper):
                list(resp)
        with contextlib.suppress(Exception):
            resp = await litellm.acompletion(**kwargs)
            if isinstance(resp, CustomStreamWrapper):
                async for _ in resp:
                    pass
    reads = [call.request.extensions["timeout"]["read"] for call in route.calls]
    # [sync, async]; 600 is LiteLLM's default when the caller sets none.
    assert reads == [seconds or 600] * 2


async def test_retry_after_a_connection_error_goes_to_the_gateway(registered) -> None:
    # LiteLLM's async handler retries once, on a new client that it builds itself.
    with respx.mock as mock:
        route = mock.post(f"{BASE}/anthropic/light-anthropic/messages").mock(
            side_effect=[
                httpx.ConnectError("refused"),
                httpx.Response(200, json=_ANTHROPIC),
            ]
        )
        await litellm.acompletion(model="examplegw/light-anthropic", messages=HI)
    assert route.call_count == 2


def test_rewrite_hooks_reach_the_wire(config_dict) -> None:
    def add_header(headers: httpx.Headers) -> None:
        headers["x-gateway-extra"] = "on"

    handler = ChatCatalogLLM(
        config_dict,
        header_rewrite=add_header,
        body_rewrite=lambda _request: b'{"replaced": true}',
    )
    call = handler._prep("reasoning", HI, {}, None, None)
    with respx.mock as mock:
        mock.route().respond(200, json=_ANTHROPIC)
        litellm.completion(client=handler._sync_client(call), **call.kwargs)
        request = _arrived(mock, "/base/anthropic/light-anthropic/messages")
    assert request.headers["x-gateway-extra"] == "on"
    assert request.content == b'{"replaced": true}'


# --- register() ---------------------------------------------------------------


def test_register_can_be_called_again(registered) -> None:
    registered.register()
    names = [entry["provider"] for entry in litellm.custom_provider_map]
    assert names == ["examplegw", "claude-direct", "local"]


def test_register_warns_on_a_built_in_providers_name(registered, config_dict) -> None:
    config_dict["providers"]["anthropic"] = {}
    registered.handler.set_catalog(Catalog(config_dict))
    with pytest.warns(ProviderNameCollisionWarning, match="#23352"):
        registered.register()


def test_register_fails_without_a_config(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setattr(adapter, "handler", ChatCatalogLLM())
    with pytest.raises(FileNotFoundError, match=r"ai-sdk-catalog\.json"):
        adapter.register()


# --- the config ---------------------------------------------------------------


def _write(path: Path, config: dict[str, Any], role: str) -> Path:
    """Write a config with one more role, so tests can tell files apart."""
    roles = {**config["roles"], role: "examplegw:light-openai"}
    path.write_text(json.dumps({**config, "roles": roles}), encoding="utf-8")
    return path


def test_the_variable_names_the_file(tmp_path, monkeypatch, config_dict) -> None:
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "ai-sdk-catalog.json", config_dict, "from-default")
    named = _write(tmp_path / "named.json", config_dict, "from-variable")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(named))
    assert "from-variable" in ChatCatalogLLM().get_catalog().roles()
    monkeypatch.delenv(CONFIG_ENV_VAR)
    assert "from-default" in ChatCatalogLLM().get_catalog().roles()


def test_reload_reads_the_file_again(tmp_path, config_dict) -> None:
    path = _write(tmp_path / "config.json", config_dict, "before")
    handler = ChatCatalogLLM(path)
    assert "before" in handler.get_catalog().roles()
    _write(path, config_dict, "after")
    assert "after" not in handler.get_catalog().roles()
    handler.reload()
    assert "after" in handler.get_catalog().roles()


def test_a_file_that_is_not_json_is_refused(tmp_path) -> None:
    path = tmp_path / "ai-sdk-catalog.json"
    path.write_text("providers: {}", encoding="utf-8")  # YAML, not JSON
    with pytest.raises(ConfigError, match="not valid JSON"):
        ChatCatalogLLM(path).get_catalog()


def test_required_roles_are_checked(config_dict) -> None:
    with pytest.raises(ConfigError, match='"vision"'):
        ChatCatalogLLM(config_dict, required_roles=["vision"]).get_catalog()


def test_a_ready_catalog_brings_its_own_lookup(config_dict) -> None:
    catalog = Catalog(config_dict, env={})
    with pytest.raises(TypeError, match="belong to the Catalog"):
        ChatCatalogLLM(catalog, env={})
    with pytest.raises(ResolutionError, match="EXAMPLEGW_API_KEY"):
        ChatCatalogLLM(catalog)._prep("fast", HI, {}, None, None)
