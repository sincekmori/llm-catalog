# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Generate a native LiteLLM proxy config from a catalog config.

This is the lean alternative to the LiteLLM plugin: it emits a plain LiteLLM
config that uses LiteLLM's built-in providers (``anthropic/...``,
``openai/...``, ``gemini/...``) plus ``api_base``, with an alias for each role.

It imports neither ``litellm`` nor any adapter (it is pure dict/JSON text), so
it ships in core and runs with only ``llm-catalog-core`` installed. The CLI
writes JSON; JSON is a subset of YAML, so LiteLLM's YAML config loader reads
the generated file directly (``litellm --config litellm.config.json``).

LiteLLM builds its own URLs and headers, so a provider that describes a
gateway's layout (``path``, ``methods``, ``query``) or sets ``headers`` cannot
be expressed here and is refused, as is a vendor LiteLLM has no built-in for.
Use the ``llm-catalog-litellm`` plugin for those. Only the models a config
names are written: a model list cannot hold what is not listed.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .catalog import Catalog
from .config import CatalogConfig, RoleTable, places_of
from .env import env_name_of
from .errors import ConfigError
from .resolve import ModelInfo

__all__ = ["main", "to_litellm_config", "to_litellm_settings"]

# catalog vendor -> LiteLLM built-in provider prefix.
_VENDOR_TO_LITELLM: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "gemini",
}

# A call setting in the config -> the LiteLLM/OpenAI parameter name.
_SETTINGS_TO_LITELLM: dict[str, str] = {
    "maxOutputTokens": "max_tokens",
    "temperature": "temperature",
    "topP": "top_p",
    "topK": "top_k",
    "presencePenalty": "presence_penalty",
    "frequencyPenalty": "frequency_penalty",
    "stopSequences": "stop",
    "seed": "seed",
}


def to_litellm_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Translate call settings (camelCase) to LiteLLM parameters.

    ``providerOptions`` has no LiteLLM equivalent and is dropped; everything
    else maps 1:1.
    """
    return {
        _SETTINGS_TO_LITELLM[key]: value
        for key, value in settings.items()
        if key in _SETTINGS_TO_LITELLM
    }


def _value(stated: str, at: str) -> str:
    """Render a value of the config for a LiteLLM config file.

    LiteLLM reads ``os.environ/NAME`` as a reference to the environment, and
    only as a whole value: a secret is never written into the generated file.
    """
    name = env_name_of(stated)
    if name is not None:
        return f"os.environ/{name}"
    if "{env:" in stated:
        raise ConfigError(
            f'{at} holds "{{env:NAME}}" inside a longer text, which a LiteLLM '
            "config cannot express. Use the llm-catalog-litellm plugin instead."
        )
    return stated


def _refuse_layouts(config: CatalogConfig) -> None:
    """Refuse what LiteLLM's own URL and header building cannot express."""
    for place in places_of(config):
        fields = place.fields
        stated = [
            key
            for key, value in (
                ("path", fields.path),
                ("methods", fields.methods),
                ("query", fields.query),
                ("headers", fields.headers),
            )
            if value is not None
        ]
        if stated:
            names = ", ".join(f'"{key}"' for key in stated)
            raise ConfigError(
                f"{'.'.join(place.path)} sets {names}, which a LiteLLM config "
                "cannot express. Use the llm-catalog-litellm plugin instead."
            )


def _litellm_params(catalog: Catalog, info: ModelInfo) -> dict[str, Any]:
    prefix = _VENDOR_TO_LITELLM.get(info.vendor)
    if prefix is None:
        raise ConfigError(
            f'"{info.key}" uses the vendor "{info.vendor}", which has no LiteLLM '
            f"built-in provider here. Supported: {sorted(_VENDOR_TO_LITELLM)}."
        )
    place = next(
        found.fields
        for found in places_of(catalog.config)
        if found.provider == info.provider and found.route == info.route
    )
    at = f'Provider "{info.provider}"'
    params: dict[str, Any] = {"model": f"{prefix}/{info.sdk_id}"}
    if place.base_url is not None:
        params["api_base"] = _value(place.base_url, at)
    if place.api_key is not None:
        params["api_key"] = _value(place.api_key, at)
    params.update(to_litellm_settings(info.settings))
    return params


def to_litellm_config(config: CatalogConfig) -> dict[str, Any]:
    """Build a LiteLLM proxy config: the models a config names, and its roles.

    A role is an alias of its model. A role that brings settings of its own
    is a model entry of its own instead, under the role's name.
    """
    _refuse_layouts(config)
    catalog = Catalog(config)
    model_list: list[dict[str, Any]] = [
        {
            "model_name": key.replace(":", "/", 1),
            "litellm_params": _litellm_params(catalog, catalog.describe(key)),
        }
        for key in catalog.configured_models()
    ]
    aliases: dict[str, str] = {}
    for name, role in (config.roles or {}).items():
        if isinstance(role, RoleTable) and role.settings is not None:
            model_list.append(
                {
                    "model_name": name,
                    "litellm_params": _litellm_params(catalog, catalog.describe(name)),
                }
            )
        else:
            aliases[name] = catalog.describe(name).key.replace(":", "/", 1)

    result: dict[str, Any] = {"model_list": model_list}
    if aliases:
        result["router_settings"] = {"model_group_alias": aliases}
    return result


def main(argv: list[str] | None = None) -> int:
    """Generate a LiteLLM proxy config from a catalog config (CLI entry point).

    Usage: ``llm-catalog-codegen ai-sdk-catalog.json -o litellm.config.json``.
    """
    parser = argparse.ArgumentParser(
        prog="llm-catalog-codegen",
        description=(
            "Generate a native LiteLLM proxy config (JSON, readable by "
            "LiteLLM's YAML loader) from a catalog config JSON."
        ),
    )
    parser.add_argument("catalog", type=Path, help="path to the catalog config JSON")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output path (default: stdout)",
    )
    args = parser.parse_args(argv)

    try:
        data = json.loads(args.catalog.read_text(encoding="utf-8"))
        config = Catalog(data).config
        rendered = json.dumps(to_litellm_config(config), indent=2) + "\n"
    except (OSError, json.JSONDecodeError, ConfigError) as exc:
        sys.stderr.write(f"{parser.prog}: {args.catalog}: {exc}\n")
        return 1

    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
