# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""``{env:NAME}``: a value from outside, named in the config.

A config never holds a secret. Where a value from outside may stand (an
address, a key, a header, a query value, an option of the vendor), it writes
``{env:NAME}``, alone or inside a longer string such as
``"Bearer {env:ACME_API_KEY}"``. The value is looked up by name when a model
is resolved: in the environment by default, or wherever the app keeps its
secrets (see the ``env`` argument of :class:`~llm_catalog.core.Catalog`).
"""

import os
import re
from collections.abc import Callable, Mapping
from typing import Any

from .config import CatalogConfig

__all__ = ["Lookup", "env_name_of", "env_names", "env_ref", "fill_env"]

# Finds the value a name stands for, or nothing.
Lookup = Callable[[str], str | None]

_REFERENCE = re.compile(r"\{env:(?P<name>[^{}]+)\}")

# The fields of a provider or a route in which "{env:NAME}" is filled in. The
# shape of the layout (`path`, `methods`) and the names are read as written.
ENV_FIELDS = ("baseURL", "apiKey", "headers", "query", "options")


def from_environment(name: str) -> str | None:
    """Look a name up among the environment variables."""
    return os.environ.get(name)


def lookup_of(env: Lookup | Mapping[str, str] | None) -> Lookup:
    """Return the lookup an ``env`` argument stands for."""
    if env is None:
        return from_environment
    if isinstance(env, Mapping):
        return env.get
    return env


def env_ref(name: str) -> str:
    """Write a name as a config writes it: ``{env:NAME}``."""
    return f"{{env:{name}}}"


def env_name_of(text: str) -> str | None:
    """Return the name, when a text is one ``{env:NAME}`` and nothing else."""
    found = _REFERENCE.fullmatch(text)
    return None if found is None else found.group("name")


def _map_strings(value: Any, change: Callable[[str], str]) -> Any:
    """Return a copy of a value in which every string went through ``change``."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [_map_strings(item, change) for item in value]
    if isinstance(value, Mapping):
        return {key: _map_strings(item, change) for key, item in value.items()}
    return value


def fill_env(value: Any, env: Lookup, missing: Callable[[str], str]) -> Any:
    """Fill in every ``{env:NAME}`` in the strings of a value, however deep.

    ``missing`` answers for a name with no value: it gives the text to put
    there, or raises.
    """

    def filled(found: re.Match[str]) -> str:
        name = found.group("name")
        looked_up = env(name)
        return missing(name) if looked_up is None else looked_up

    return _map_strings(value, lambda text: _REFERENCE.sub(filled, text))


def env_names(config: CatalogConfig | Mapping[str, Any]) -> list[str]:
    """Return the names a config asks for as ``{env:NAME}``, each once.

    In the order the config writes them: a provider's own fields, then each
    of its routes'. For a program that gets its values from somewhere slow
    (a keychain, another process) and so fetches them first. The config need
    not be valid: what is not a table is passed over.
    """
    data = (
        config.model_dump(by_alias=True, exclude_none=True)
        if isinstance(config, CatalogConfig)
        else config
    )
    names: dict[str, None] = {}

    def note(text: str) -> str:
        for found in _REFERENCE.finditer(text):
            names[found.group("name")] = None
        return text

    providers = data.get("providers")
    for provider in providers.values() if isinstance(providers, Mapping) else ():
        if not isinstance(provider, Mapping):
            continue
        routes = provider.get("routes")
        places = [provider, *(routes.values() if isinstance(routes, Mapping) else ())]
        for place in places:
            if isinstance(place, Mapping):
                _map_strings([place.get(field) for field in ENV_FIELDS], note)
    return list(names)
