# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""llm-catalog-core: the config, the catalog over it, and the gateway transport.

This distribution knows nothing about any runtime adapter (Pydantic AI, the AI
SDK for Python, LiteLLM) and never touches the filesystem. Parse your config
JSON yourself and hand the mapping to :class:`Catalog`, which validates it and
answers for a role or an address: what the config says about the model
(:meth:`Catalog.describe`), and what it takes to call it
(:meth:`Catalog.resolve`). It also provides the :class:`GatewayTransport` that
sends a vendor SDK's requests to a gateway's layout, and generates a native
LiteLLM config (:func:`to_litellm_config`).

The config is the one of the TypeScript ``ai-sdk-catalog`` (0.15): one file
drives both.

The :class:`GatewayTransport` exported here is the ``httpx`` flavour. Vendor
SDKs built on ``httpx2`` (``openai>=3``, ``anthropic>=1``) need the identical
classes in :mod:`llm_catalog.core.transport2`, which is imported explicitly
because ``httpx2`` is an optional dependency (``llm-catalog-core[httpx2]``).

The config's JSON Schema ships as ``schema.json`` inside this package (see
:func:`config_json_schema`): point a config's ``"$schema"`` at it for editor
validation and autocompletion.

``llm_catalog`` is a PEP 420 namespace shared with the adapter distributions;
this package ships only ``llm_catalog.core``.
"""

from ._rewrite import SDK_ROOTS
from .catalog import Catalog
from .codegen import to_litellm_config
from .config import (
    CatalogConfig,
    ModelCapabilities,
    ModelCost,
    ModelEntry,
    ModelSettings,
    Place,
    Provider,
    Role,
    RoleTable,
    Route,
    config_json_schema,
    merge_configs,
    places_of,
    split_address,
)
from .costs import MODEL_COSTS
from .env import Lookup, env_name_of, env_names, env_ref, fill_env
from .errors import ConfigError, LLMCatalogError, ResolutionError
from .resolve import ModelInfo, ResolvedModel
from .transport import (
    BodyRewrite,
    GatewayTransport,
    GatewayTransportSync,
    HeaderRewrite,
)

__all__ = [
    "MODEL_COSTS",
    "SDK_ROOTS",
    "BodyRewrite",
    "Catalog",
    "CatalogConfig",
    "ConfigError",
    "GatewayTransport",
    "GatewayTransportSync",
    "HeaderRewrite",
    "LLMCatalogError",
    "Lookup",
    "ModelCapabilities",
    "ModelCost",
    "ModelEntry",
    "ModelInfo",
    "ModelSettings",
    "Place",
    "Provider",
    "ResolutionError",
    "ResolvedModel",
    "Role",
    "RoleTable",
    "Route",
    "config_json_schema",
    "env_name_of",
    "env_names",
    "env_ref",
    "fill_env",
    "merge_configs",
    "places_of",
    "split_address",
    "to_litellm_config",
]
