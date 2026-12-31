# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""GatewayTransport: the gateway's layout, the config's headers, and the hooks.

Every test runs twice, against the ``httpx`` flavour
(:mod:`llm_catalog.core.transport`) and the ``httpx2`` flavour
(:mod:`llm_catalog.core.transport2`), so the two stay behaviourally identical.

Tests use the library's ``MockTransport`` as the inner transport: the
GatewayTransport rewrites the request before delegating, so the mock handler
sees what the gateway would receive. Each request is sent the way the vendor's
Python SDK sends it, to the base URL the catalog hands that SDK.
"""

import json
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from llm_catalog.core import Catalog, transport, transport2
from llm_catalog.core._rewrite import moved

BASE = "https://gateway.example.invalid/base"
KEYS = {"EXAMPLEGW_API_KEY": "gw-key", "FIREWORKS_API_KEY": "fw-key"}


@pytest.fixture(params=[transport, transport2], ids=["httpx", "httpx2"])
def lib(request: pytest.FixtureRequest) -> SimpleNamespace:
    """The transports under test plus the HTTP library they are built on."""
    module: ModuleType = request.param
    return SimpleNamespace(
        http=module.GatewayTransport._http,
        GatewayTransport=module.GatewayTransport,
        GatewayTransportSync=module.GatewayTransportSync,
    )


def _capturer(http: Any) -> tuple[list[Any], Any]:
    seen: list[Any] = []

    def handler(request):
        seen.append(request)
        return http.Response(200, json={"ok": True})

    return seen, http.MockTransport(handler)


async def _sent(lib, config: dict[str, Any], model_id: str, sdk_path: str) -> Any:
    """Send one request as the vendor's SDK would, and return what arrived."""
    model = Catalog(config, env=KEYS).resolve(model_id)
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransport.for_model(inner, model)
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post(f"{model.sdk_base_url}{sdk_path}", json={"model": "m"})
    return seen[0]


@pytest.mark.parametrize(
    ("role", "sdk_path", "place"),
    [
        ("fast", "/chat/completions", "gpt/oai-light"),
        ("fast", "/responses", "gpt/oai-light"),
        ("reasoning", "/v1/messages", "anthropic/light-anthropic"),
    ],
)
async def test_a_path_with_no_method_is_where_the_url_ends(
    lib, config_dict, role, sdk_path, place
) -> None:
    request = await _sent(lib, config_dict, role, sdk_path)
    assert str(request.url) == f"{BASE}/{place}"


async def test_a_path_with_no_method_keeps_the_query(lib, config_dict) -> None:
    # The SDK's own parameters stay, and the config's go on top of them.
    config_dict["providers"]["examplegw"]["query"] = {"api-version": "2026-01-01"}
    request = await _sent(
        lib, config_dict, "reasoning", "/v1/messages?beta=true&api-version=old"
    )
    assert str(request.url) == (
        f"{BASE}/anthropic/light-anthropic?beta=true&api-version=2026-01-01"
    )


async def test_google_path_with_a_method_replaces_the_sdks(lib, config_dict) -> None:
    request = await _sent(
        lib,
        config_dict,
        "search",
        "/v1beta/models/search-google:streamGenerateContent?alt=sse",
    )
    assert request.url.path == "/base/gemini/search-google:customStreamGenerateContent"
    assert request.url.params.get("alt") == "sse"


async def test_a_method_not_listed_keeps_its_name(lib, config_dict) -> None:
    request = await _sent(
        lib, config_dict, "search", "/v1beta/models/search-google:generateContent"
    )
    assert request.url.path == "/base/gemini/search-google:generateContent"


async def test_the_slug_is_the_name_in_the_url_only(lib, config_dict) -> None:
    models = config_dict["providers"]["examplegw"]["models"]
    models["search-google"] = {"route": "google", "as": "gemini-3.8-flash", "slug": "g"}
    request = await _sent(
        lib, config_dict, "search", "/v1beta/models/gemini-3.8-flash:generateContent"
    )
    assert request.url.path == "/base/gemini/g:generateContent"


async def test_a_request_for_another_model_is_passed_on(lib, config_dict) -> None:
    request = await _sent(
        lib, config_dict, "search", "/v1beta/models/other:generateContent"
    )
    assert request.url.path == "/base/models/other:generateContent"


async def test_query_is_set_on_every_request(lib, direct_config_dict) -> None:
    request = await _sent(
        lib, direct_config_dict, "bulk", "/chat/completions?api-version=old&x=1"
    )
    assert request.url.path == "/inference/v1/chat/completions"
    assert request.url.params.get("api-version") == "2026-01-01"
    assert request.url.params.get("x") == "1"


async def test_the_configs_headers_win_over_the_sdks(lib, direct_config_dict) -> None:
    model = Catalog(direct_config_dict, env=KEYS).resolve("bulk")
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransport.for_model(inner, model)
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post(
            f"{model.sdk_base_url}/chat/completions",
            json={},
            headers={"x-tenant": "the-sdk", "x-kept": "yes"},
        )
    assert seen[0].headers["x-tenant"] == "acme"
    assert seen[0].headers["x-kept"] == "yes"


@pytest.mark.parametrize(
    ("header", "form"),
    [("authorization", "Bearer {}"), ("x-api-key", "{}"), ("x-goog-api-key", "{}")],
)
async def test_an_endpoint_with_no_key_is_sent_none(lib, header, form) -> None:
    config = {"providers": {"local": {"vendor": "openai", "baseURL": BASE}}}
    model = Catalog(config).resolve("local:m")
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransport.for_model(inner, model)
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post(
            f"{BASE}/chat/completions",
            json={},
            headers={header: form.format(model.sdk_api_key)},
        )
    assert header not in seen[0].headers


async def test_the_vendors_own_endpoint_is_left_alone(lib, direct_config_dict) -> None:
    model = Catalog(direct_config_dict, env={}).resolve("chat")
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransport.for_model(inner, model)
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post("https://api.anthropic.com/v1/messages", json={})
    assert str(seen[0].url) == "https://api.anthropic.com/v1/messages"


async def test_an_address_of_its_own_means_the_typescript_root(lib) -> None:
    # "baseURL" is the root the TypeScript SDK takes, which ends in "/v1".
    config = {"providers": {"claude": {"vendor": "anthropic", "baseURL": f"{BASE}/v1"}}}
    request = await _sent(lib, config, "claude:claude-sonnet-5-5", "/v1/messages")
    assert str(request.url) == f"{BASE}/v1/messages"


async def test_an_sdk_that_adds_no_root_is_told_so(lib) -> None:
    config = {"providers": {"claude": {"vendor": "anthropic", "baseURL": f"{BASE}/v1"}}}
    model = Catalog(config).resolve("claude:claude-sonnet-5-5")
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransport.for_model(inner, model, sdk_root="")
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post(f"{BASE}/v1/messages", json={})
    assert str(seen[0].url) == f"{BASE}/v1/messages"


async def test_a_request_to_another_place_goes_out_untouched(lib, config_dict) -> None:
    model = Catalog(config_dict, env=KEYS).resolve("fast")
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransport.for_model(inner, model)
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.get("https://files.example.invalid/v1/a.png")
    assert str(seen[0].url) == "https://files.example.invalid/v1/a.png"


def test_moved_never_reads_a_body() -> None:
    url = moved(
        f"{BASE}/v1beta/models/m:generateContent?alt=sse",
        base_url=BASE,
        sdk_base_url=BASE,
        sdk_root="/v1beta",
        path="google/{model}:{method}",
        methods={"generateContent": "custom"},
        sdk_id="m",
        slug="name",
        query={"api-version": "1"},
    )
    assert url == f"{BASE}/google/name:custom?alt=sse&api-version=1"


async def test_header_rewrite_runs_last(lib) -> None:
    seen, inner = _capturer(lib.http)

    def rewrite(headers) -> None:
        headers["x-gateway-auth"] = "rewritten"

    gateway = lib.GatewayTransport(
        inner, headers={"x-gateway-auth": "config"}, header_rewrite=rewrite
    )
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post(f"{BASE}/v1/messages", json={"model": "m"})
    assert seen[0].headers["x-gateway-auth"] == "rewritten"


async def test_body_rewrite_replaces_body_and_content_length(lib) -> None:
    seen, inner = _capturer(lib.http)

    def rewrite(request) -> bytes | None:
        body = json.loads(request.content)
        body.pop("unwanted", None)
        return json.dumps(body).encode()

    gateway = lib.GatewayTransport(inner, body_rewrite=rewrite)
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post(f"{BASE}/x", json={"contents": [], "unwanted": "x"})
    assert json.loads(seen[0].content) == {"contents": []}
    # Content-Length matches the rewritten body, not the original one.
    assert seen[0].headers["content-length"] == str(len(seen[0].content))


async def test_body_rewrite_keeps_the_timeout(lib) -> None:
    # The timeout travels in the request's extensions: a rebuilt request that
    # lacks them never times out.
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransport(inner, body_rewrite=lambda _request: b"{}")
    async with lib.http.AsyncClient(transport=gateway, timeout=7) as client:
        await client.post(f"{BASE}/v1/messages", json={"model": "m"})
    assert seen[0].content == b"{}"
    assert seen[0].extensions["timeout"]["read"] == 7


async def test_body_rewrite_sees_the_gateways_url(lib, config_dict) -> None:
    model = Catalog(config_dict, env=KEYS).resolve("search")
    _, inner = _capturer(lib.http)
    urls: list[str] = []

    def rewrite(request) -> bytes | None:
        urls.append(str(request.url))
        return None

    gateway = lib.GatewayTransport.for_model(inner, model, body_rewrite=rewrite)
    async with lib.http.AsyncClient(transport=gateway) as client:
        await client.post(
            f"{BASE}/v1beta/models/search-google:generateContent", json={"keep": True}
        )
    assert urls == [f"{BASE}/gemini/search-google:generateContent"]


def test_sync_transport(lib, config_dict) -> None:
    model = Catalog(config_dict, env=KEYS).resolve("reasoning")
    seen, inner = _capturer(lib.http)
    gateway = lib.GatewayTransportSync.for_model(
        inner, model, body_rewrite=lambda _request: b'{"replaced": true}'
    )
    with lib.http.Client(transport=gateway) as client:
        client.post(f"{model.sdk_base_url}/v1/messages", json={"model": "m"})
    assert str(seen[0].url) == f"{BASE}/anthropic/light-anthropic"
    assert json.loads(seen[0].content) == {"replaced": True}
    assert seen[0].headers["content-length"] == str(len(seen[0].content))
