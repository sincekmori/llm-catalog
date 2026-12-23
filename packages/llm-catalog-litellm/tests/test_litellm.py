# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""LiteLLM adapter: in-process register(), OpenAI-form responses, model
resolution, self-resolution (no gateway details in litellm_params), and that
timeouts and retries reach the gateway."""

import contextlib
from typing import Any

import httpx
import litellm
import pytest
import respx
from litellm import CustomStreamWrapper
from litellm.types.utils import ModelResponse

from llm_catalog.core import Catalog

BASE = "https://gateway.example.invalid/base"

_ANTHROPIC_RESP = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "light-anthropic",
    "content": [{"type": "text", "text": "ok-anthropic"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_OPENAI_RESP = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "oai-light",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok-openai"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

_OPENAI_STREAM = (
    'data: {"id":"x","object":"chat.completion.chunk","created":0,"model":"m",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"he"},"finish_reason":null}]}\n\n'
    'data: {"id":"x","object":"chat.completion.chunk","created":0,"model":"m",'
    '"choices":[{"index":0,"delta":{"content":"llo"},"finish_reason":null}]}\n\n'
    'data: {"id":"x","object":"chat.completion.chunk","created":0,"model":"m",'
    '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)


def test_in_process_completion_openai_form(registered) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(f"{BASE}/anthropic/light-anthropic").mock(
            return_value=httpx.Response(200, json=_ANTHROPIC_RESP)
        )
        resp = litellm.completion(
            model="examplegw/reasoning",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert route.called
    # OpenAI-form response
    assert isinstance(resp, ModelResponse)
    assert resp.choices[0].message.content == "ok-anthropic"
    assert resp.object == "chat.completion"


async def test_in_process_acompletion(registered) -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(f"{BASE}/gpt/oai-light").mock(
            return_value=httpx.Response(200, json=_OPENAI_RESP)
        )
        resp = await litellm.acompletion(
            model="examplegw/fast",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert route.called
    assert isinstance(resp, ModelResponse)
    assert resp.choices[0].message.content == "ok-openai"


async def test_streaming_yields_openai_form(registered) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.post(f"{BASE}/gpt/oai-light").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_OPENAI_STREAM.encode(),
            )
        )
        collected = []
        resp = await litellm.acompletion(
            model="examplegw/fast",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        assert isinstance(resp, CustomStreamWrapper)
        async for chunk in resp:
            piece = chunk.choices[0].delta.content
            if piece:
                collected.append(piece)
    assert "".join(collected) == "hello"


async def test_include_usage_adds_stream_options(registered, config_dict) -> None:
    # `includeUsage: true` on an openai-compatible backend asks for usage in
    # streaming responses, as in ai-sdk-catalog; other backends send nothing.
    import json

    provider = config_dict["providers"][0]
    provider["gateway"]["backends"]["fw"] = {
        "vendor": "openai-compatible",
        "pathTemplate": "fw/{slug}",
        "includeUsage": True,
    }
    provider["models"].append({"id": "some-model", "backend": "fw"})
    registered.handler.set_catalog(Catalog(config_dict))

    def stream_response() -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_OPENAI_STREAM.encode(),
        )

    with respx.mock(assert_all_called=False) as mock:
        flagged = mock.post(f"{BASE}/fw/some-model").mock(
            return_value=stream_response()
        )
        plain = mock.post(f"{BASE}/gpt/oai-light").mock(return_value=stream_response())
        for model in ("examplegw/some-model", "examplegw/fast"):
            resp = await litellm.acompletion(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            assert isinstance(resp, CustomStreamWrapper)
            async for _ in resp:
                pass
    flagged_body = json.loads(flagged.calls[0].request.content)
    assert flagged_body["stream_options"] == {"include_usage": True}
    assert "stream_options" not in json.loads(plain.calls[0].request.content)


# --- timeouts and retries -----------------------------------------------------


@pytest.mark.parametrize("seconds", [None, 7])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", ["light-anthropic", "light-openai", "search-google"])
async def test_timeout_reaches_the_gateway(registered, model, stream, seconds) -> None:
    # LiteLLM applies the timeout in a different place for each vendor, plain or
    # streaming, sync or async.
    kwargs: dict[str, Any] = {
        "model": f"examplegw/{model}",
        "messages": [{"role": "user", "content": "hi"}],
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


async def test_retry_after_a_connection_error_is_rewritten(registered) -> None:
    # LiteLLM's async handler retries once, on a new client that it builds itself.
    with respx.mock as mock:
        route = mock.post(f"{BASE}/anthropic/light-anthropic").mock(
            side_effect=[
                httpx.ConnectError("refused"),
                httpx.Response(200, json=_ANTHROPIC_RESP),
            ]
        )
        await litellm.acompletion(
            model="examplegw/light-anthropic",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert route.call_count == 2


def test_resolves_role_and_provider_model_key(registered) -> None:
    # A non-role model id under the provider must also resolve.
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(f"{BASE}/anthropic/light-anthropic").mock(
            return_value=httpx.Response(200, json=_ANTHROPIC_RESP)
        )
        litellm.completion(
            model="examplegw/light-anthropic",  # model id, not a role
            messages=[{"role": "user", "content": "hi"}],
        )
    assert route.called


def test_register_is_idempotent(registered) -> None:
    before = [
        e for e in litellm.custom_provider_map if e.get("provider") == "examplegw"
    ]
    registered.register()
    registered.register()
    after = [e for e in litellm.custom_provider_map if e.get("provider") == "examplegw"]
    assert len(before) == 1
    assert len(after) == 1


def test_self_resolves_without_litellm_params(config_dict) -> None:
    # The handler must resolve purely from the catalog (issue #18216 mitigation):
    # given only the model name + provider, it produces a full ResolvedModel.
    from llm_catalog.core import EnvVarRef
    from llm_catalog.litellm import ChatCatalogLLM

    h = ChatCatalogLLM(catalog=Catalog(config_dict))
    rm = h._resolve("fast", {"custom_llm_provider": "examplegw"})
    assert rm.kind == "gateway"
    assert rm.backend == "openai"
    assert rm.vendor == "openai"
    assert rm.base_url == BASE
    assert rm.api_key_config == EnvVarRef(envVarName="EXAMPLEGW_API_KEY")


def test_direct_provider_reaches_vendor_url(registered) -> None:
    # A direct provider skips the path rewrite and calls the vendor endpoint,
    # with the key coming from the vendor's own env var (ANTHROPIC_API_KEY).
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=_ANTHROPIC_RESP)
        )
        resp = litellm.completion(
            model="claude-direct/chat",  # role defined on the direct provider
            messages=[{"role": "user", "content": "hi"}],
        )
    assert route.called
    assert isinstance(resp, ModelResponse)
    assert resp.choices[0].message.content == "ok-anthropic"


def test_register_warns_on_builtin_provider_id_collision(config_dict) -> None:
    import llm_catalog.litellm as mod
    from llm_catalog.litellm import ChatCatalogLLM, ProviderIdCollisionWarning

    config_dict["providers"][1]["id"] = "anthropic"  # collides with a built-in
    config_dict["roles"]["chat"] = "anthropic:claude-sonnet-5-5"
    original_handler = mod.handler
    mod.handler = ChatCatalogLLM(catalog=Catalog(config_dict))
    try:
        with pytest.warns(ProviderIdCollisionWarning, match="#23352"):
            mod.register()
    finally:
        # Undo the global registration so other tests see a clean LiteLLM state.
        litellm.custom_provider_map = [
            e for e in litellm.custom_provider_map if e.get("provider") != "anthropic"
        ]
        mod._registered.discard("anthropic")
        mod.handler = original_handler


def test_rewrite_hooks_reach_the_wire(config_dict) -> None:
    # header_rewrite / body_rewrite on a handler end up applied to the outgoing
    # gateway request (the module-level `handler` stays hook-free).
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    from llm_catalog.litellm import ChatCatalogLLM

    def add_header(headers: httpx.Headers) -> None:
        headers["x-gateway-extra"] = "on"

    h = ChatCatalogLLM(
        catalog=Catalog(config_dict),
        header_rewrite=add_header,
        body_rewrite=lambda _request: b'{"replaced": true}',
    )
    rm = h._resolve("reasoning", {"custom_llm_provider": "examplegw"})
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(f"{BASE}/anthropic/light-anthropic").mock(
            return_value=httpx.Response(200, json=_ANTHROPIC_RESP)
        )
        http = h._sync_client(rm, timeout=600)
        assert isinstance(http, HTTPHandler)  # anthropic backend -> HTTPHandler
        http.client.post(f"{BASE}/v1/messages", json={"model": "light-anthropic"})
    assert route.called
    request = route.calls[0].request
    assert request.headers["x-gateway-extra"] == "on"
    assert request.content == b'{"replaced": true}'


def test_get_catalog_reads_config_json(tmp_path, config_dict) -> None:
    import json

    from llm_catalog.litellm import ChatCatalogLLM

    path = tmp_path / "ai-sdk-catalog.json"
    path.write_text(json.dumps(config_dict), encoding="utf-8")
    h = ChatCatalogLLM(config_path=path)
    assert set(h.get_catalog().roles) == {"fast", "reasoning", "chat"}


def test_get_catalog_rejects_non_json(tmp_path) -> None:
    from llm_catalog.core import ConfigError
    from llm_catalog.litellm import ChatCatalogLLM

    path = tmp_path / "ai-sdk-catalog.json"
    path.write_text("providers: []", encoding="utf-8")  # YAML, not JSON
    h = ChatCatalogLLM(config_path=path)
    with pytest.raises(ConfigError, match="not valid JSON"):
        h.get_catalog()


# --- default config search chain: env var > ai-sdk-catalog.json > legacy ------


def _write_config(path, config_dict, marker_role: str) -> None:
    """Write config_dict plus a marker role so tests can tell files apart."""
    import json

    cfg = json.loads(json.dumps(config_dict))
    cfg["roles"][marker_role] = "examplegw:light-openai"
    path.write_text(json.dumps(cfg), encoding="utf-8")


def test_config_search_env_var_wins(tmp_path, monkeypatch, config_dict) -> None:
    from llm_catalog.litellm import CONFIG_ENV_VAR, ChatCatalogLLM

    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path / "env.json", config_dict, "from-env")
    _write_config(tmp_path / "ai-sdk-catalog.json", config_dict, "from-new")
    _write_config(tmp_path / "llm-catalog.json", config_dict, "from-legacy")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(tmp_path / "env.json"))

    assert "from-env" in ChatCatalogLLM().get_catalog().roles


def test_config_search_prefers_new_default_over_legacy(
    tmp_path, monkeypatch, config_dict
) -> None:
    import warnings

    from llm_catalog.litellm import CONFIG_ENV_VAR, ChatCatalogLLM

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    _write_config(tmp_path / "ai-sdk-catalog.json", config_dict, "from-new")
    _write_config(tmp_path / "llm-catalog.json", config_dict, "from-legacy")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)  # new name: no warning
        catalog = ChatCatalogLLM().get_catalog()
    assert "from-new" in catalog.roles


def test_config_search_legacy_fallback_warns(
    tmp_path, monkeypatch, config_dict
) -> None:
    from llm_catalog.litellm import CONFIG_ENV_VAR, ChatCatalogLLM

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    _write_config(tmp_path / "llm-catalog.json", config_dict, "from-legacy")

    with pytest.warns(DeprecationWarning, match="ai-sdk-catalog.json"):
        catalog = ChatCatalogLLM().get_catalog()
    assert "from-legacy" in catalog.roles
