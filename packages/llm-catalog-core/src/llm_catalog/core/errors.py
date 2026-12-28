# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Error and warning types raised by llm-catalog-core.

Everything user-facing inherits from :class:`LLMCatalogError` so callers can
catch the whole family with one ``except``.
"""


class LLMCatalogError(Exception):
    """Base class for every error raised by llm-catalog."""


class ConfigError(LLMCatalogError):
    """The config is not one: its shape is wrong, or a reference leads nowhere.

    Raised by :class:`llm_catalog.core.Catalog` with every complaint and where
    it is in the config.
    """


class ResolutionError(LLMCatalogError):
    """A role or an address could not be followed to a model that can be called.

    There is no such role or provider, the config does not say which route
    serves the model, or a value named as ``{env:NAME}`` is not there.
    """
