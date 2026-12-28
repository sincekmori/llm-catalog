# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""The catalog: what a config says about a model, and what it takes to call it."""

from typing import Any

import pytest

from llm_catalog.core import Catalog, ConfigError, ResolutionError

BASE = "https://gateway.example.invalid/base"
KEYS = {"EXAMPLEGW_API_KEY": "gw-key", "FIREWORKS_API_KEY": "fw-key"}


def test_describes_a_role(config_dict: dict[str, Any]) -> None:
    info = Catalog(config_dict).describe("fast")
    assert info.key == "examplegw:light-openai"
    assert (info.provider, info.model, info.route) == (
        "examplegw",
        "light-openai",
        "openai",
    )
    assert info.vendor == "openai"
    assert info.api == "chat"  # the route's, since the model states none
    assert (info.sdk_id, info.slug) == ("light-openai", "oai-light")


def test_describes_an_address_the_config_does_not_list(
    direct_config_dict: dict[str, Any],
) -> None:
    info = Catalog(direct_config_dict).describe("anthropic:claude-opus-5-6")
    assert (info.vendor, info.sdk_id, info.slug) == (
        "anthropic",
        "claude-opus-5-6",
        "claude-opus-5-6",
    )


def test_as_is_the_id_the_sdk_is_given() -> None:
    catalog = Catalog({"providers": {"openai": {"models": {"fast": {"as": "gpt-6"}}}}})
    info = catalog.describe("openai:fast")
    assert (info.model, info.sdk_id, info.slug) == ("fast", "gpt-6", "fast")


def test_a_vendor_is_stated_or_the_route_or_the_provider(
    config_dict: dict[str, Any], direct_config_dict: dict[str, Any]
) -> None:
    assert Catalog(config_dict).describe("search").vendor == "google"
    direct = Catalog(direct_config_dict)
    assert direct.describe("fast").vendor == "openai"
    assert direct.describe("chat").vendor == "anthropic"


def test_settings_go_provider_then_model_then_role(
    config_dict: dict[str, Any],
) -> None:
    config_dict["roles"]["careful"] = {
        "model": "examplegw:light-openai",
        "settings": {"maxOutputTokens": 100},
    }
    catalog = Catalog(config_dict)
    assert catalog.describe("reasoning").settings == {"temperature": 0}
    assert catalog.describe("fast").settings == {"temperature": 0.5}
    assert catalog.describe("careful").settings == {
        "temperature": 0.5,
        "maxOutputTokens": 100,
    }
    # Asked for by address, a model has no role's settings.
    assert catalog.describe("examplegw:light-openai").settings == {"temperature": 0.5}


def test_settings_tables_merge_key_by_key(advanced_config_dict: dict[str, Any]) -> None:
    settings = Catalog(advanced_config_dict).describe("summarize").settings
    assert settings["temperature"] == 0.2
    assert settings["providerOptions"] == {
        "openai": {"reasoningEffort": "low", "parallelToolCalls": False}
    }


def test_capabilities_are_the_models_or_the_defaults(
    config_dict: dict[str, Any],
) -> None:
    catalog = Catalog(config_dict)
    assert catalog.describe("reasoning").capabilities.structured_output == "tool"
    assert catalog.describe("search").capabilities.grounding == ["web_search"]
    assert catalog.describe("fast").capabilities.structured_output == "native"


def test_lists_what_the_config_names(direct_config_dict: dict[str, Any]) -> None:
    catalog = Catalog(direct_config_dict)
    assert catalog.providers() == ["anthropic", "oai", "fireworks"]
    assert catalog.roles() == ["chat", "fast", "bulk"]
    # The ones listed under `models`, then the ones only a role points at.
    assert catalog.configured_models() == [
        "anthropic:claude-sonnet-5-5",
        "oai:gpt-6-luna",
        "fireworks:accounts/fireworks/models/gpt-oss-120b",
    ]
    assert catalog.configured_models("oai") == ["oai:gpt-6-luna"]
    with pytest.raises(ResolutionError, match='No provider "nowhere"'):
        catalog.configured_models("nowhere")


def test_unknown_role_and_provider(config_dict: dict[str, Any]) -> None:
    catalog = Catalog(config_dict)
    with pytest.raises(ResolutionError, match='No role "nope"'):
        catalog.describe("nope")
    with pytest.raises(ResolutionError, match='No provider "nowhere"'):
        catalog.describe("nowhere:model")


def test_required_roles_lists_every_missing_role(config_dict: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match='"chat", "vision" required by'):
        Catalog(config_dict, required_roles=["fast", "chat", "vision"])
    Catalog(config_dict, required_roles=["fast", "search"])


def test_describing_reads_no_environment(config_dict: dict[str, Any]) -> None:
    catalog = Catalog(config_dict, env={})
    assert catalog.describe("fast").key == "examplegw:light-openai"
    with pytest.raises(
        ResolutionError,
        match='Provider "examplegw" needs "EXAMPLEGW_API_KEY", but no value',
    ):
        catalog.resolve("fast")


def test_resolves_a_model_on_a_gateway(config_dict: dict[str, Any]) -> None:
    model = Catalog(config_dict, env=KEYS).resolve("fast")
    assert model.base_url == BASE
    assert model.api_key == "gw-key"
    assert model.path == "gpt/{model}"
    # The SDK is given the model's place; its own path follows.
    assert model.sdk_base_url == f"{BASE}/gpt/oai-light"


def test_a_path_with_a_method_leaves_the_sdk_at_the_base(
    config_dict: dict[str, Any],
) -> None:
    model = Catalog(config_dict, env=KEYS).resolve("search")
    assert model.sdk_base_url == BASE
    assert model.methods == {"streamGenerateContent": "customStreamGenerateContent"}


def test_resolves_a_model_at_the_vendors_own_endpoint(
    direct_config_dict: dict[str, Any],
) -> None:
    model = Catalog(direct_config_dict, env={}).resolve("chat")
    assert model.base_url is None
    assert model.sdk_base_url is None
    assert model.api_key is None  # the vendor SDK's own default applies
    assert model.sdk_api_key is None
    assert model.headers == {}
    assert model.query == {}


def test_resolves_a_provider_at_an_address_of_its_own(
    direct_config_dict: dict[str, Any],
) -> None:
    model = Catalog(direct_config_dict, env=KEYS).resolve("bulk")
    assert model.sdk_base_url == "https://api.fireworks.example.invalid/inference/v1"
    assert model.api_key == "fw-key"
    assert model.headers == {"x-tenant": "acme"}
    assert model.query == {"api-version": "2026-01-01"}
    assert model.settings == {"maxOutputTokens": 512}
    assert model.sdk_id == "accounts/fireworks/models/gpt-oss-120b"


def test_an_endpoint_of_its_own_with_no_key_gets_an_empty_key() -> None:
    catalog = Catalog(
        {
            "providers": {
                "local": {"vendor": "openai", "baseURL": "http://localhost/v1/"}
            }
        }
    )
    model = catalog.resolve("local:llama3.3")
    assert model.api_key == ""
    assert model.sdk_api_key  # never empty: an SDK would read its own variable
    assert model.base_url == "http://localhost/v1"  # trailing slashes go


def test_values_from_outside_are_filled_in_everywhere(
    advanced_config_dict: dict[str, Any],
) -> None:
    env = {
        "ACME_API_KEY": "acme-key",
        "ACME_SUBSCRIPTION_KEY": "sub-key",
        "OPENAI_ORGANIZATION": "org-1",
    }
    catalog = Catalog(advanced_config_dict, env=env.get)
    search = catalog.resolve("search")
    assert search.headers == {
        "Authorization": "Bearer acme-key",
        "Ocp-Apim-Subscription-Key": "sub-key",
    }
    assert search.slug == "flash"
    assert catalog.resolve("summarize").options == {"organization": "org-1"}


def test_the_environment_is_the_default_lookup(
    config_dict: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXAMPLEGW_API_KEY", "from-env")
    assert Catalog(config_dict).resolve("fast").api_key == "from-env"


def test_a_model_whose_name_is_no_path_text_cannot_be_routed(
    config_dict: dict[str, Any],
) -> None:
    config_dict["providers"]["examplegw"]["models"]["../etc"] = {"route": "openai"}
    with pytest.raises(ResolutionError, match="must be plain URL path text"):
        Catalog(config_dict, env=KEYS).resolve("examplegw:../etc")
