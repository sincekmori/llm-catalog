# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for core tests."""

from typing import Any

import pytest

BASE = "https://gateway.example.invalid/base"


@pytest.fixture
def config_dict() -> dict[str, Any]:
    """A gateway with three vendors' APIs behind it, in its file form."""
    return {
        "providers": {
            "examplegw": {
                "baseURL": BASE,
                "apiKey": "{env:EXAMPLEGW_API_KEY}",
                "settings": {"temperature": 0},
                "routes": {
                    "anthropic": {"path": "anthropic/{model}"},
                    "openai": {"path": "gpt/{model}", "api": "chat"},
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
                        "settings": {"temperature": 0.5},
                    },
                    "search-google": {
                        "route": "google",
                        "capabilities": {
                            "multiStepTools": False,
                            "grounding": ["web_search"],
                        },
                    },
                },
            }
        },
        "roles": {
            "fast": "examplegw:light-openai",
            "reasoning": "examplegw:light-anthropic",
            "search": "examplegw:search-google",
        },
    }


@pytest.fixture
def direct_config_dict() -> dict[str, Any]:
    """Providers at their vendors' own endpoints, and one at an address of its own."""
    return {
        "providers": {
            "anthropic": {
                "models": {"claude-sonnet-5-5": {"settings": {"temperature": 1}}}
            },
            "oai": {
                "vendor": "openai",
                "settings": {"temperature": 0.7},
                "models": {"gpt-6-luna": {"api": "chat"}},
            },
            "fireworks": {
                "vendor": "openai",
                "baseURL": "https://api.fireworks.example.invalid/inference/v1",
                "apiKey": "{env:FIREWORKS_API_KEY}",
                "api": "chat",
                "headers": {"x-tenant": "acme"},
                "query": {"api-version": "2026-01-01"},
            },
        },
        "roles": {
            "chat": "anthropic:claude-sonnet-5-5",
            "fast": "oai:gpt-6-luna",
            "bulk": {
                "model": "fireworks:accounts/fireworks/models/gpt-oss-120b",
                "settings": {"maxOutputTokens": 512},
            },
        },
    }


@pytest.fixture
def advanced_config_dict() -> dict[str, Any]:
    """A verbatim copy of ai-sdk-catalog's ``examples/ai-sdk-catalog.advanced.json``.

    A config written for ai-sdk-catalog works here as it is; this fixture
    holds the library to that. (Only the "$schema" pointer is dropped: it is a
    relative path into the other repository.)
    """
    return {
        "providers": {
            "openai": {
                "options": {"organization": "{env:OPENAI_ORGANIZATION}"},
                "settings": {
                    "temperature": 0.7,
                    "maxOutputTokens": 128000,
                    "providerOptions": {"openai": {"reasoningEffort": "low"}},
                },
                "models": {
                    "gpt-6-luna": {
                        "settings": {
                            "temperature": 0.2,
                            "providerOptions": {"openai": {"parallelToolCalls": False}},
                        }
                    }
                },
            },
            "anthropic": {
                "models": {"claude-sonnet-5-5": {"settings": {"temperature": 1}}}
            },
            "fireworks": {
                "vendor": "openai",
                "baseURL": "https://api.fireworks.ai/inference/v1",
                "apiKey": "{env:FIREWORKS_API_KEY}",
                "api": "chat",
            },
            "acme": {
                "baseURL": "https://gateway.example.com/v1",
                "apiKey": "{env:ACME_API_KEY}",
                "headers": {
                    "Authorization": "Bearer {env:ACME_API_KEY}",
                    "Ocp-Apim-Subscription-Key": "{env:ACME_SUBSCRIPTION_KEY}",
                },
                "query": {"api-version": "2026-01-01"},
                "routes": {
                    "claude-eu": {
                        "vendor": "anthropic",
                        "path": "eu/anthropic/{model}",
                    },
                    "claude-us": {
                        "vendor": "anthropic",
                        "path": "us/anthropic/{model}",
                    },
                    "google": {
                        "path": "google/{model}:{method}",
                        "methods": {
                            "streamGenerateContent": "customStreamGenerateContent"
                        },
                    },
                },
                "models": {
                    "claude-opus-5-5": {"route": "claude-eu"},
                    "gemini-3.8-flash": {"route": "google", "slug": "flash"},
                },
            },
        },
        "roles": {
            "chat": "anthropic:claude-sonnet-5-5",
            "search": "acme:gemini-3.8-flash",
            "summarize": "openai:gpt-6-luna",
            "bulk": "fireworks:accounts/fireworks/models/gpt-oss-120b",
            "review": {
                "model": "anthropic:claude-sonnet-5-5",
                "settings": {"temperature": 0},
            },
        },
    }
