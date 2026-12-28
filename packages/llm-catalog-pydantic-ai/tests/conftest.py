# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the Pydantic AI adapter tests."""

from typing import Any

import httpx2
import pytest

from llm_catalog.pydantic_ai import PydanticAICatalog

BASE = "https://gateway.example.invalid/base"
OWN_BASE = "https://own.example.invalid"

# Every variable a vendor's SDK reads a key from. Each test starts without
# them, so a key that shows up in a request was put there by the test.
_SDK_KEY_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "OPENAI_ADMIN_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SDK_KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EXAMPLEGW_API_KEY", "test-key")
    monkeypatch.setenv("FIREWORKS_API_KEY", "fireworks-test-key")


@pytest.fixture
def config_dict() -> dict[str, Any]:
    """A gateway with three vendors' APIs behind it, and providers of other kinds."""
    return {
        "providers": {
            "examplegw": {
                "baseURL": BASE,
                "apiKey": "{env:EXAMPLEGW_API_KEY}",
                "routes": {
                    "anthropic": {"path": "anthropic/{model}"},
                    "openai": {"path": "gpt/{model}"},
                    "google": {
                        "path": "gemini/{model}:{method}",
                        "methods": {
                            "streamGenerateContent": "customStreamGenerateContent"
                        },
                    },
                },
                "models": {
                    "light-anthropic": {
                        "route": "anthropic",
                        "capabilities": {"structuredOutput": "tool"},
                    },
                    "light-openai": {
                        "route": "openai",
                        "slug": "oai-light",
                        "api": "chat",
                        "settings": {"temperature": 0.5, "maxOutputTokens": 256},
                    },
                    # No "api": the vendor's default, the Responses API.
                    "resp-openai": {
                        "route": "openai",
                        "capabilities": {"structuredOutput": "prompted"},
                    },
                    "search-google": {
                        "route": "google",
                        "capabilities": {"grounding": ["web_search", "code_execution"]},
                    },
                },
            },
            # At the vendor's own endpoint; the vendor is the provider's name.
            "anthropic": {
                "models": {"claude-sonnet-5-5": {"settings": {"temperature": 1}}}
            },
            # At an address of its own, with a key.
            "fireworks": {
                "vendor": "openai",
                "baseURL": f"{OWN_BASE}/inference/v1",
                "apiKey": "{env:FIREWORKS_API_KEY}",
                "api": "chat",
                "headers": {"x-tenant": "acme"},
                "query": {"api-version": "2026-01-01"},
            },
        },
        "roles": {
            "fast": "examplegw:light-openai",
            "respond": "examplegw:resp-openai",
            "reasoning": "examplegw:light-anthropic",
            "search": "examplegw:search-google",
            "chat": "anthropic:claude-sonnet-5-5",
            "bulk": "fireworks:accounts/fireworks/models/gpt-oss-120b",
            # The model of "fast", with a setting of the role's own on top.
            "careful": {
                "model": "examplegw:light-openai",
                "settings": {"temperature": 0},
            },
        },
    }


class Wire:
    """Stands in for the network: records each request, answers with ``json``.

    ``transport`` is a ``transport_factory``: the mock sits inside the
    GatewayTransport, so it sees the final request, after the URL rewrite,
    the headers, the query and the hooks. That is what the gateway (or the
    vendor's endpoint) would receive.
    """

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.json: dict[str, Any] = {}

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handler)

    def _handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=self.json)


@pytest.fixture
def wire() -> Wire:
    return Wire()


@pytest.fixture
def pac(config_dict: dict[str, Any], wire: Wire) -> PydanticAICatalog:
    return PydanticAICatalog(config_dict, transport_factory=wire.transport)
