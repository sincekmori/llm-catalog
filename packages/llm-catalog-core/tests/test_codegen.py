# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""The native LiteLLM config generated from a catalog config."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_catalog.core import Catalog, ConfigError, to_litellm_config
from llm_catalog.core.codegen import main


def generate(config: dict[str, Any]) -> dict[str, Any]:
    return to_litellm_config(Catalog(config).config)


@pytest.fixture
def plain_config() -> dict[str, Any]:
    """Providers a LiteLLM config can express: no layout, no headers."""
    return {
        "providers": {
            "anthropic": {
                "settings": {"temperature": 0.7, "providerOptions": {"x": {"a": 1}}},
                "models": {"claude-sonnet-5-5": {"settings": {"maxOutputTokens": 9}}},
            },
            "local": {
                "vendor": "openai",
                "baseURL": "http://localhost:11434/v1",
                "apiKey": "{env:LOCAL_API_KEY}",
                "models": {"fast": {"as": "llama3.3"}},
            },
            "gemini": {"vendor": "google", "apiKey": "literal-key"},
        },
        "roles": {
            "chat": "anthropic:claude-sonnet-5-5",
            "search": "gemini:gemini-3.8-flash",
            "careful": {
                "model": "anthropic:claude-sonnet-5-5",
                "settings": {"temperature": 0},
            },
        },
    }


def test_the_models_a_config_names_use_built_in_providers(
    plain_config: dict[str, Any],
) -> None:
    models = {
        m["model_name"]: m["litellm_params"]
        for m in generate(plain_config)["model_list"]
    }
    assert models["anthropic/claude-sonnet-5-5"] == {
        "model": "anthropic/claude-sonnet-5-5",
        "temperature": 0.7,
        "max_tokens": 9,
    }
    # The id the SDK is given goes to LiteLLM; a key is named, never written.
    assert models["local/fast"] == {
        "model": "openai/llama3.3",
        "api_base": "http://localhost:11434/v1",
        "api_key": "os.environ/LOCAL_API_KEY",
    }
    # A model only a role points at is written too; a literal key is kept.
    assert models["gemini/gemini-3.8-flash"] == {
        "model": "gemini/gemini-3.8-flash",
        "api_key": "literal-key",
    }


def test_a_role_is_an_alias_or_an_entry_of_its_own(
    plain_config: dict[str, Any],
) -> None:
    out = generate(plain_config)
    assert out["router_settings"]["model_group_alias"] == {
        "chat": "anthropic/claude-sonnet-5-5",
        "search": "gemini/gemini-3.8-flash",
    }
    careful = next(m for m in out["model_list"] if m["model_name"] == "careful")
    assert careful["litellm_params"] == {
        "model": "anthropic/claude-sonnet-5-5",
        "temperature": 0,
        "max_tokens": 9,
    }


def test_a_gateways_layout_is_refused(config_dict: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=r'routes\.anthropic sets "path"'):
        generate(config_dict)


def test_headers_are_refused(plain_config: dict[str, Any]) -> None:
    plain_config["providers"]["local"]["headers"] = {"x-team": "a"}
    with pytest.raises(ConfigError, match=r'providers\.local sets "headers"'):
        generate(plain_config)


def test_a_vendor_without_a_built_in_is_refused(plain_config: dict[str, Any]) -> None:
    plain_config["providers"]["mistral"] = {}
    plain_config["roles"]["bulk"] = "mistral:mistral-large"
    with pytest.raises(ConfigError, match='the vendor "mistral"'):
        generate(plain_config)


def test_a_value_inside_a_longer_text_is_refused(plain_config: dict[str, Any]) -> None:
    plain_config["providers"]["local"]["baseURL"] = "http://{env:HOST}/v1"
    with pytest.raises(ConfigError, match="inside a longer text"):
        generate(plain_config)


def test_json_output_is_valid_yaml(plain_config: dict[str, Any]) -> None:
    # LiteLLM loads its config with a YAML parser, and JSON is a subset of
    # YAML, so the generated file must round-trip.
    out = generate(plain_config)
    assert yaml.safe_load(json.dumps(out, indent=2)) == out


def test_cli_writes_file(tmp_path: Path, plain_config: dict[str, Any]) -> None:
    src = tmp_path / "ai-sdk-catalog.json"
    src.write_text(json.dumps(plain_config), encoding="utf-8")
    dst = tmp_path / "litellm.config.json"

    assert main([str(src), "-o", str(dst)]) == 0

    generated = json.loads(dst.read_text(encoding="utf-8"))
    assert generated == generate(plain_config)


def test_cli_rejects_invalid_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "ai-sdk-catalog.json"
    src.write_text("providers: {}", encoding="utf-8")  # YAML, not JSON

    assert main([str(src)]) == 1
    assert "ai-sdk-catalog.json" in capsys.readouterr().err


def test_cli_rejects_invalid_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "ai-sdk-catalog.json"
    src.write_text(json.dumps({"providers": {"a:b": {}}}), encoding="utf-8")

    assert main([str(src)]) == 1
    assert "A name must not contain" in capsys.readouterr().err
