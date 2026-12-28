# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""LiteLLM adapter for llm-catalog.

Call :func:`register` once to wire the module-level :data:`handler` into
LiteLLM for every provider of your catalog config.

    from llm_catalog.litellm import register

    register()

    import litellm
    litellm.completion(model="examplegw/fast", messages=[...])

A proxy config names the same :data:`handler` as
``custom_handler: llm_catalog.litellm.handler``; the proxy does not need
:func:`register`.

import namespace: ``llm_catalog.litellm``
"""

import warnings
from typing import Any

import litellm
from litellm.types.utils import LlmProviders

from .custom_llm import CONFIG_ENV_VAR, ChatCatalogLLM

__all__ = [
    "CONFIG_ENV_VAR",
    "ChatCatalogLLM",
    "ProviderNameCollisionWarning",
    "handler",
    "register",
]


class ProviderNameCollisionWarning(UserWarning):
    """A provider has the name of a built-in LiteLLM provider.

    LiteLLM passes over a ``custom_provider_map`` entry whose name is one of
    its built-in providers (upstream issue #23352), so :func:`register` says
    so before it shows as a call that went somewhere else.

    The config itself is fine: a provider at its vendor's own endpoint is
    naturally named after the vendor (``"openai": {}``). But
    ``litellm.completion("openai/...")`` is then served by LiteLLM's built-in
    provider and not by this handler, so what the catalog says about that
    provider is not applied. A role that points at it is still served by this
    handler, under the name of any provider that does not collide.
    """


# The names of LiteLLM's built-in providers.
_LITELLM_BUILTIN_PROVIDERS: frozenset[str] = frozenset(
    provider.value for provider in LlmProviders
)

# The one shared instance: register() wires it in, and a proxy config names it.
handler = ChatCatalogLLM()

# The providers already wired in, so register() can be called again.
_registered: set[str] = set()


def register() -> None:
    """Register :data:`handler` for each provider of the catalog.

    Reads the config JSON (the file the ``LLM_CATALOG_CONFIG`` environment
    variable names, or ``ai-sdk-catalog.json`` in the current directory) and
    adds a ``custom_provider_map`` entry for each provider. Calling it again
    adds nothing. It raises when no config can be read, so a setup that is
    wrong fails here and not at the first call. A provider with the name of a
    built-in LiteLLM provider gets a :class:`ProviderNameCollisionWarning`.
    """
    catalog = handler.get_catalog()
    existing = {entry.get("provider") for entry in litellm.custom_provider_map}
    for name in catalog.providers():
        if name in _LITELLM_BUILTIN_PROVIDERS:
            warnings.warn(
                f'Provider "{name}" has the name of a built-in LiteLLM provider, '
                "which LiteLLM uses in place of this handler (issue #23352): "
                f'"{name}/..." is served by LiteLLM\'s own provider, and what '
                "the catalog says about it is not applied.",
                ProviderNameCollisionWarning,
                stacklevel=2,
            )
        if name not in _registered and name not in existing:
            entry: Any = {"provider": name, "custom_handler": handler}
            litellm.custom_provider_map.append(entry)
        _registered.add(name)
