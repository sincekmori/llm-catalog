# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""The config's shape, and the references in it that must lead somewhere."""

from typing import Any

import pytest

from llm_catalog.core import (
    Catalog,
    CatalogConfig,
    ConfigError,
    RoleTable,
    env_name_of,
    env_names,
    env_ref,
    fill_env,
    merge_configs,
    places_of,
    split_address,
)


def _problem(config: dict[str, Any]) -> str:
    with pytest.raises(ConfigError) as caught:
        Catalog(config)
    return str(caught.value)


def test_reads_the_file_form(config_dict: dict[str, Any]) -> None:
    config = CatalogConfig.model_validate(config_dict)
    gateway = config.providers["examplegw"]
    assert gateway.base_url == "https://gateway.example.invalid/base"
    assert gateway.routes is not None
    assert gateway.routes["google"].methods == {
        "streamGenerateContent": "customStreamGenerateContent"
    }
    assert gateway.models is not None
    assert gateway.models["light-openai"].slug == "oai-light"


def test_python_names_are_accepted_too() -> None:
    config = CatalogConfig.model_validate(
        {
            "providers": {
                "local": {"vendor": "openai", "base_url": "http://localhost/v1"}
            },
            "roles": {"chat": "local:llama3.3"},
        }
    )
    assert config.providers["local"].base_url == "http://localhost/v1"


def test_as_is_read_under_a_python_name() -> None:
    config = CatalogConfig.model_validate(
        {"providers": {"openai": {"models": {"fast": {"as": "gpt-6-luna"}}}}}
    )
    models = config.providers["openai"].models
    assert models is not None
    assert models["fast"].as_ == "gpt-6-luna"


def test_schema_pointer_and_empty_tables_are_accepted() -> None:
    Catalog({"$schema": "./schema.json", "providers": {}, "roles": {}})


def test_advanced_example_of_ai_sdk_catalog_is_read_as_it_is(
    advanced_config_dict: dict[str, Any],
) -> None:
    catalog = Catalog(advanced_config_dict)
    assert catalog.roles() == ["chat", "search", "summarize", "bulk", "review"]
    assert catalog.describe("review").settings == {"temperature": 0}
    assert catalog.describe("search").vendor == "google"


def test_a_role_is_an_address_or_a_table(direct_config_dict: dict[str, Any]) -> None:
    config = CatalogConfig.model_validate(direct_config_dict)
    assert config.roles is not None
    assert config.roles["chat"] == "anthropic:claude-sonnet-5-5"
    assert isinstance(config.roles["bulk"], RoleTable)


def test_unknown_keys_fail(config_dict: dict[str, Any]) -> None:
    config_dict["providers"]["examplegw"]["baseUrl"] = "x"
    assert "providers.examplegw.baseUrl" in _problem(config_dict)


def test_unknown_setting_fails(config_dict: dict[str, Any]) -> None:
    config_dict["providers"]["examplegw"]["settings"] = {"temprature": 0}
    assert "temprature" in _problem(config_dict)


def test_a_role_that_is_no_address_fails(config_dict: dict[str, Any]) -> None:
    config_dict["roles"]["fast"] = "light-openai"
    assert "roles.fast" in _problem(config_dict)


def test_a_role_must_lead_to_a_provider(config_dict: dict[str, Any]) -> None:
    config_dict["roles"]["fast"] = "nowhere:model"
    assert 'roles.fast: No provider "nowhere" for "nowhere:model".' in _problem(
        config_dict
    )


def test_a_role_table_is_reported_at_its_model(config_dict: dict[str, Any]) -> None:
    config_dict["roles"]["fast"] = {"model": "nowhere:model"}
    assert "roles.fast.model: No provider" in _problem(config_dict)


def test_several_routes_need_the_model_listed(config_dict: dict[str, Any]) -> None:
    config_dict["roles"]["fast"] = "examplegw:unlisted"
    problem = _problem(config_dict)
    assert 'several routes could serve "unlisted"' in problem
    assert "(anthropic, openai, google)" in problem


def test_a_model_must_name_a_route_that_exists(config_dict: dict[str, Any]) -> None:
    config_dict["providers"]["examplegw"]["models"]["light-openai"]["route"] = "gpt"
    assert (
        'providers.examplegw.models.light-openai: Provider "examplegw": '
        '"light-openai" names the route "gpt", which is not under "routes".'
    ) in _problem(config_dict)


def test_one_route_serves_every_model_of_its_provider() -> None:
    catalog = Catalog(
        {
            "providers": {
                "acme": {
                    "baseURL": "https://acme.example.invalid",
                    "routes": {"openai": {"path": "openai/{model}"}},
                }
            }
        }
    )
    assert catalog.describe("acme:anything").route == "openai"


def test_a_layout_needs_a_base_url() -> None:
    problem = _problem({"providers": {"acme": {"path": "x/{model}", "query": {}}}})
    assert (
        'providers.acme: "path", "query" describe a gateway, so a "baseURL" is needed.'
    ) in problem


def test_unknown_placeholder_in_a_path_fails(config_dict: dict[str, Any]) -> None:
    config_dict["providers"]["examplegw"]["routes"]["openai"]["path"] = "gpt/{slug}"
    assert (
        'providers.examplegw.routes.openai: Unknown placeholder "{slug}" in path '
        '"gpt/{slug}"'
    ) in _problem(config_dict)


def test_methods_need_the_method_in_the_path(config_dict: dict[str, Any]) -> None:
    config_dict["providers"]["examplegw"]["routes"]["openai"]["methods"] = {"a": "b"}
    assert '"methods" renames the "{method}" of the path' in _problem(config_dict)


def test_a_slug_needs_a_path(direct_config_dict: dict[str, Any]) -> None:
    direct_config_dict["providers"]["oai"]["models"]["gpt-6-luna"]["slug"] = "luna"
    assert (
        'providers.oai.models.gpt-6-luna: "slug" is the model\'s name in a "path"'
    ) in _problem(direct_config_dict)


def test_names_hold_no_colon() -> None:
    problem = _problem({"providers": {"a:b": {}}})
    assert 'providers.a:b: A name must not contain ":".' in problem


def test_options_cannot_restate_a_field() -> None:
    problem = _problem({"providers": {"openai": {"options": {"apiKey": "k"}}}})
    assert '"apiKey" cannot be an option' in problem


def test_an_impossible_price_fails(direct_config_dict: dict[str, Any]) -> None:
    models = direct_config_dict["providers"]["anthropic"]["models"]
    models["claude-sonnet-5-5"]["cost"] = {"input": 3000}
    assert "cost.input" in _problem(direct_config_dict)


def test_every_complaint_is_reported_at_once(config_dict: dict[str, Any]) -> None:
    config_dict["roles"]["fast"] = "nowhere:model"
    config_dict["providers"]["examplegw"]["models"]["light-openai"]["route"] = "gpt"
    problem = _problem(config_dict)
    assert problem.startswith("Invalid catalog config (2 issue(s)):")
    assert problem.count("\n") == 2


def test_a_validated_config_passes_through(config_dict: dict[str, Any]) -> None:
    config = CatalogConfig.model_validate(config_dict)
    assert Catalog(config).config is config


def test_places_are_a_provider_or_each_of_its_routes(
    config_dict: dict[str, Any], direct_config_dict: dict[str, Any]
) -> None:
    gateway = places_of(CatalogConfig.model_validate(config_dict))
    assert [(".".join(place.path), place.vendor) for place in gateway] == [
        ("providers.examplegw.routes.anthropic", "anthropic"),
        ("providers.examplegw.routes.openai", "openai"),
        ("providers.examplegw.routes.google", "google"),
    ]
    # A route takes over its provider's fields.
    assert gateway[0].fields.base_url == "https://gateway.example.invalid/base"
    assert gateway[0].fields.api_key == "{env:EXAMPLEGW_API_KEY}"
    direct = places_of(CatalogConfig.model_validate(direct_config_dict))
    assert [(place.provider, place.route, place.vendor) for place in direct] == [
        ("anthropic", None, "anthropic"),
        ("oai", None, "openai"),
        ("fireworks", None, "openai"),
    ]


def test_a_route_merges_its_tables_over_its_providers() -> None:
    config = CatalogConfig.model_validate(
        {
            "providers": {
                "acme": {
                    "baseURL": "https://acme.example.invalid",
                    "headers": {"x-team": "a", "x-env": "prod"},
                    "routes": {"openai": {"headers": {"x-team": "b"}}},
                }
            }
        }
    )
    assert places_of(config)[0].fields.headers == {"x-team": "b", "x-env": "prod"}


def test_merge_configs_puts_tables_on_top_of_each_other() -> None:
    merged = merge_configs(
        {
            "providers": {"openai": {"settings": {"temperature": 0.7, "topP": 1}}},
            "roles": {"chat": "openai:gpt-6-astra"},
        },
        {
            "providers": {"openai": {"settings": {"temperature": 0}}},
            "roles": {"chat": "openai:gpt-6-luna", "fast": "openai:gpt-6-luna"},
        },
    )
    assert merged == {
        "providers": {"openai": {"settings": {"temperature": 0, "topP": 1}}},
        "roles": {"chat": "openai:gpt-6-luna", "fast": "openai:gpt-6-luna"},
    }


def test_split_address_splits_at_the_first_colon() -> None:
    assert split_address("ollama:gemma4:e4b") == ("ollama", "gemma4:e4b")


def test_env_names_lists_each_name_once_in_written_order() -> None:
    names = env_names(
        {
            "providers": {
                "openai": {"apiKey": "{env:OPENAI_API_KEY}"},
                "acme": {
                    "baseURL": "https://{env:ACME_HOST}/v1",
                    "headers": {"Authorization": "Bearer {env:ACME_KEY}"},
                    "query": {"api-version": "{env:ACME_VERSION}"},
                    "options": {"organization": "{env:OPENAI_API_KEY}"},
                    "routes": {"google": {"apiKey": "{env:ACME_GOOGLE_KEY}"}},
                },
                "soon": "not a table yet",
            }
        }
    )
    assert names == [
        "OPENAI_API_KEY",
        "ACME_HOST",
        "ACME_KEY",
        "ACME_VERSION",
        "ACME_GOOGLE_KEY",
    ]


def test_env_names_reads_a_validated_config(config_dict: dict[str, Any]) -> None:
    assert env_names(CatalogConfig.model_validate(config_dict)) == ["EXAMPLEGW_API_KEY"]


def test_env_references_are_written_and_read_back() -> None:
    assert env_ref("OPENAI_API_KEY") == "{env:OPENAI_API_KEY}"
    assert env_name_of("{env:OPENAI_API_KEY}") == "OPENAI_API_KEY"
    assert env_name_of("Bearer {env:ACME_KEY}") is None
    assert env_name_of("sk-plain") is None


def test_fill_env_fills_every_string_however_deep() -> None:
    values = {"HOST": "acme.example", "KEY": "secret"}
    filled = fill_env(
        {
            "baseURL": "https://{env:HOST}/v1",
            "headers": {"Authorization": "Bearer {env:KEY}", "x-team": "{env:TEAM}"},
            "retries": 2,
        },
        values.get,
        lambda name: f"<{name}>",
    )
    assert filled == {
        "baseURL": "https://acme.example/v1",
        "headers": {"Authorization": "Bearer secret", "x-team": "<TEAM>"},
        "retries": 2,
    }
