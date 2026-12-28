# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""The catalog: everything a config describes, asked for by role or by address.

:class:`Catalog` validates its input (hand it the mapping you parsed from
JSON) and answers two questions about a model: what the config says about it
(:meth:`Catalog.describe`), and what it takes to call it
(:meth:`Catalog.resolve`). It returns no objects of any runtime (those are
built by the adapter distributions) and never touches the filesystem:

    import json
    from pathlib import Path
    from llm_catalog.core import Catalog

    config = json.loads(Path("ai-sdk-catalog.json").read_text(encoding="utf-8"))
    catalog = Catalog(config)
    catalog.describe("fast")                # a role
    catalog.describe("openai:gpt-6-astra")  # an address
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from .config import (
    CatalogConfig,
    Served,
    follow,
    format_validation_error,
    is_address,
    merge,
    named_models,
    spelled_out,
)
from .costs import default_cost
from .env import ENV_FIELDS, Lookup, fill_env, lookup_of
from .errors import ConfigError, ResolutionError
from .resolve import ModelInfo, ResolvedModel

__all__ = ["Catalog"]

# Text that can stand in a URL path as it is: only the characters a path
# segment may hold unescaped (RFC 3986 `pchar`) and "/".
_PATH_TEXT = re.compile(r"^[\w\-.~!$&'()*+,;=:@/]+$", re.ASCII)


def _is_path_text(name: str) -> bool:
    """Whether a name cannot point a URL anywhere but below its place."""
    return _PATH_TEXT.match(name) is not None and not any(
        part in {".", ".."} for part in name.split("/")
    )


class Catalog:
    """Everything a config describes, asked for by role or by address.

    The constructor validates its input: pass the plain mapping you parsed
    from JSON (or built in code) and invalid input raises :class:`ConfigError`
    with every complaint and where it is. A ready :class:`CatalogConfig`
    passes through as it is.

    Nothing else happens until a model is asked for: no key is read. So a
    config may hold providers this app never uses, whose key it lacks.

    ``env`` finds the value of a ``{env:NAME}`` in the config: a function, or
    a mapping. Default: the environment variable of that name. It is asked
    each time a model is resolved.

    ``required_roles`` names the roles the app depends on. A config that
    lacks one is refused at once, instead of at the first lookup deep inside
    the app. The config may define more roles than that.
    """

    def __init__(
        self,
        config: CatalogConfig | Mapping[str, Any],
        *,
        env: Lookup | Mapping[str, str] | None = None,
        required_roles: Sequence[str] | None = None,
    ) -> None:
        if not isinstance(config, CatalogConfig):
            try:
                config = CatalogConfig.model_validate(dict(config))
            except ValidationError as exc:
                raise ConfigError(format_validation_error(exc)) from exc
        roles = config.roles or {}
        missing = [role for role in required_roles or [] if role not in roles]
        if missing:
            raise ConfigError(
                "Config roles are missing "
                + ", ".join(f'"{role}"' for role in missing)
                + ' required by Catalog\'s "required_roles".'
            )
        self._config = config
        self._env = lookup_of(env)

    @property
    def config(self) -> CatalogConfig:
        """The validated config."""
        return self._config

    def providers(self) -> list[str]:
        """Return the names of the config's providers."""
        return list(self._config.providers)

    def roles(self) -> list[str]:
        """Return the names of the config's roles."""
        return list(self._config.roles or {})

    def configured_models(self, provider: str | None = None) -> list[str]:
        """Return the addresses of the models the config names.

        Of one provider or of all: the ones listed under ``models``, then the
        ones only a role points at. A model needs no naming to be used, so
        this is not all a provider serves.
        """
        if provider is not None and provider not in self._config.providers:
            raise ResolutionError(f'No provider "{provider}".')
        keys = named_models(self._config)
        if provider is None:
            return keys
        return [key for key in keys if key.startswith(f"{provider}:")]

    def describe(self, model_id: str) -> ModelInfo:
        """Return what the config says about the model behind a role or an address.

        The environment is not read: a model whose key is not there can still
        be described.
        """
        return self._find(model_id)[0]

    def resolve(self, model_id: str) -> ResolvedModel:
        """Return what it takes to call the model behind a role or an address.

        Every ``{env:NAME}`` of its provider is filled in here, so this raises
        :class:`ResolutionError` when a value is not there.
        """
        info, found = self._find(model_id)
        fields = found.fields

        def missing(name: str) -> str:
            raise ResolutionError(
                f'Provider "{info.provider}" needs "{name}", but no value was '
                "found for it."
            )

        stated = fields.model_dump(by_alias=True, exclude_none=True)
        filled = fill_env(
            {key: stated[key] for key in ENV_FIELDS if key in stated},
            self._env,
            missing,
        )
        base_url = filled.get("baseURL")
        if base_url is not None:
            base_url = base_url.rstrip("/")
        if fields.path is not None and not (
            _is_path_text(info.sdk_id) and _is_path_text(info.slug)
        ):
            raise ResolutionError(
                f'Cannot route model "{info.key}": its id and its name on the '
                "gateway must be plain URL path text."
            )
        # An endpoint of its own with no key gets an empty key.
        api_key = filled.get("apiKey", None if base_url is None else "")
        return ResolvedModel(
            key=info.key,
            provider=info.provider,
            model=info.model,
            route=info.route,
            vendor=info.vendor,
            sdk_id=info.sdk_id,
            slug=info.slug,
            api=info.api,
            settings=info.settings,
            cost=info.cost,
            capabilities=info.capabilities,
            base_url=base_url,
            api_key=api_key,
            headers=filled.get("headers", {}),
            path=fields.path,
            methods=dict(fields.methods or {}),
            query=filled.get("query", {}),
            options=filled.get("options", {}),
        )

    def _find(self, model_id: str) -> tuple[ModelInfo, Served]:
        """Follow a role or an address to its model and the route that serves it."""
        # What has the form of an address is one. Anything else is a role,
        # which may bring settings of its own.
        role = (
            model_id
            if is_address(model_id)
            else (self._config.roles or {}).get(model_id)
        )
        if role is None:
            raise ResolutionError(f'No role "{model_id}".')
        spelled = spelled_out(role)
        found = follow(self._config.providers, spelled.model)
        if isinstance(found, str):
            raise ResolutionError(found)
        entry = found.model
        vendor = found.fields.vendor or found.route or found.provider_id
        sdk_id = (entry.as_ if entry is not None else None) or found.model_id
        settings: dict[str, Any] = {}
        for layer in (
            found.provider.settings,
            entry.settings if entry is not None else None,
            spelled.settings,
        ):
            settings = merge(settings, None if layer is None else layer.as_dict())
        info = ModelInfo(
            key=f"{found.provider_id}:{found.model_id}",
            provider=found.provider_id,
            model=found.model_id,
            route=found.route,
            vendor=vendor,
            sdk_id=sdk_id,
            slug=(entry.slug if entry is not None else None) or found.model_id,
            api=(entry.api if entry is not None else None) or found.fields.api,
            settings=settings,
            cost=(entry.cost if entry is not None else None)
            or default_cost(vendor, sdk_id),
            **(
                {}
                if entry is None or entry.capabilities is None
                else {"capabilities": entry.capabilities}
            ),
        )
        return info, found
