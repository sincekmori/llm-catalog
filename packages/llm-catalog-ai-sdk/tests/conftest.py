# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the AI SDK for Python adapter tests."""

from typing import Any

import httpx2
import pytest

BASE = "https://gateway.example.invalid/base"
OWN_BASE = "https://api.fireworks.example.invalid/inference/v1"
LOCAL_BASE = "http://localhost:11434/v1"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXAMPLEGW_API_KEY", "test-key")
    monkeypatch.setenv("FIREWORKS_API_KEY", "fireworks-test-key")
    # A provider at its vendor's own endpoint leaves the key to `ai`, which
    # reads the vendor's own variable.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    # `ai` reads these too when it is given no base URL; keep the tests hermetic.
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)


@pytest.fixture
def config_dict() -> dict[str, Any]:
    return {
        "providers": {
            # A gateway with two vendors' APIs behind it.
            "examplegw": {
                "baseURL": BASE,
                "apiKey": "{env:EXAMPLEGW_API_KEY}",
                "settings": {"temperature": 0},
                "routes": {
                    "anthropic": {"path": "anthropic/{model}"},
                    # `api` left out: OpenAI's default, the Responses API.
                    "openai": {"path": "gpt/{model}"},
                },
                "models": {
                    "light-anthropic": {"route": "anthropic"},
                    "light-openai": {
                        "route": "openai",
                        "slug": "oai-light",
                        "api": "chat",
                        "settings": {
                            "temperature": 0.5,
                            "maxOutputTokens": 256,
                            "topP": 0.9,
                            "seed": 7,
                        },
                    },
                    "resp-openai": {"route": "openai"},
                },
            },
            # Providers at their vendors' own endpoints: the vendor is the
            # provider's name.
            "anthropic": {},
            "openai": {"models": {"gpt-6-luna": {"api": "chat"}}},
            # A server that speaks OpenAI's API at an address of its own, with
            # a key.
            "fireworks": {
                "vendor": "openai",
                "baseURL": OWN_BASE,
                "apiKey": "{env:FIREWORKS_API_KEY}",
                "api": "chat",
                "headers": {"x-tenant": "acme"},
                "query": {"api-version": "2026-01-01"},
            },
            # The same with no key.
            "local": {"vendor": "openai", "baseURL": LOCAL_BASE, "api": "chat"},
        },
        "roles": {
            "fast": "examplegw:light-openai",
            "respond": "examplegw:resp-openai",
            "reasoning": "examplegw:light-anthropic",
            "careful": {
                "model": "examplegw:light-openai",
                "settings": {"temperature": 0, "maxOutputTokens": 64},
            },
            "chat": "anthropic:claude-sonnet-5-5",
            "direct-responses": "openai:gpt-6-astra",
            "direct-chat": "openai:gpt-6-luna",
            "bulk": "fireworks:accounts/fireworks/models/gpt-oss-120b",
            "offline": "local:gemma4:e4b",
        },
    }


class Wire:
    """Stands in for the network: records each request, answers with an error.

    ``transport`` is a ``transport_factory``: the mock sits inside the
    GatewayTransport, so it sees the request as it leaves, after the URL
    rewrite, the headers, the query and the hooks. A reply that is not a
    success makes ``ai`` raise before it reads a stream, so a test only has to
    get the request out and look at it.
    """

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handler)

    def _handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(418, json={"error": {"message": "mock"}})


@pytest.fixture
def wire() -> Wire:
    return Wire()
