# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the LiteLLM adapter tests."""

from typing import Any

import litellm
import pytest

import llm_catalog.litellm as adapter
from llm_catalog.core import Catalog

BASE = "https://gateway.example.invalid/base"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXAMPLEGW_API_KEY", "test-key")
    # The vendors' own variables: read for a vendor's own endpoint, and never
    # for an endpoint of its own.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-env-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-key")
    # LiteLLM fetches a list of Anthropic's beta headers at the first call
    # otherwise, and uses the one it ships only when that fails.
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")


@pytest.fixture
def config_dict() -> dict[str, Any]:
    return {
        "providers": {
            "examplegw": {
                "baseURL": BASE,
                "apiKey": "{env:EXAMPLEGW_API_KEY}",
                "headers": {"x-team": "a"},
                "query": {"api-version": "2026-01-01"},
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
                    "light-anthropic": {"route": "anthropic"},
                    "light-openai": {
                        "route": "openai",
                        "slug": "oai-light",
                        "api": "chat",
                        "settings": {"temperature": 0.5},
                    },
                    # A model id LiteLLM knows: see the test of streaming.
                    "resp-openai": {"route": "openai", "as": "gpt-5"},
                    "own-name": {"route": "openai"},
                    "search-google": {"route": "google"},
                },
            },
            "claude-direct": {"vendor": "anthropic"},
            "local": {
                "vendor": "openai",
                "baseURL": "http://localhost:11434/v1",
                "api": "chat",
            },
        },
        "roles": {
            "fast": "examplegw:light-openai",
            "reasoning": "examplegw:light-anthropic",
            "chat": "claude-direct:claude-sonnet-5-5",
            "careful": {
                "model": "examplegw:light-openai",
                "settings": {"temperature": 0, "maxOutputTokens": 9},
            },
        },
    }


@pytest.fixture
def registered(config_dict: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    """Wire the module-level handler to a test catalog and register it.

    Exercises the real in-process path: a config, then register(), then
    litellm.completion("examplegw/...").
    """
    monkeypatch.setattr(litellm, "custom_provider_map", [])
    monkeypatch.setattr(adapter, "_registered", set())
    monkeypatch.setattr(adapter, "handler", adapter.ChatCatalogLLM())
    adapter.handler.set_catalog(Catalog(config_dict))
    adapter.register()
    return adapter
