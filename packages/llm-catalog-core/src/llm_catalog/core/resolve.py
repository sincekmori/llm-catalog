# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""What a catalog says about one model, and what it takes to call it.

:class:`ModelInfo` is what the config says about a model: read without
touching the environment, so it can be asked for a model whose key is not
there. :class:`ResolvedModel` adds where and how the model is reached, with
every ``{env:NAME}`` filled in. Neither holds any type of a runtime.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from .config import ModelCapabilities, ModelCost

__all__ = ["NO_KEY", "ModelInfo", "ResolvedModel", "place"]

# What a vendor's SDK is given for an endpoint of its own with no key. The SDKs
# take an empty key as none at all and read their own environment variable in
# its place, whose key is another's, or refuse to start. So they get this text,
# and GatewayTransport takes the header that carries it out again.
NO_KEY = "llm-catalog-no-key"

_PLACEHOLDER = re.compile(r"\{(?:model|method)\}")


@dataclass(frozen=True, kw_only=True)
class ModelInfo:
    """What the config says about one model."""

    # Its address, "provider:model".
    key: str
    provider: str
    model: str
    # The route that serves it, when its provider has routes.
    route: str | None = None
    vendor: str
    # The id the vendor's SDK is given (`as` in the config).
    sdk_id: str
    # Its name in the gateway's URL.
    slug: str
    api: str | None = None
    # The effective default call settings, in their camelCase (file) form: the
    # provider's, with the model's on top, and the role's on top of those when
    # the model was asked for by role.
    settings: dict[str, Any] = field(default_factory=dict)
    # Its price sheet: the config's `cost`, or else the one models.dev lists
    # for the vendor and `sdk_id` (a snapshot that ships with this package).
    cost: ModelCost | None = None
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)


@dataclass(frozen=True, kw_only=True)
class ResolvedModel(ModelInfo):
    """One model with everything needed to call it.

    ``base_url`` is the address the config states (``None`` for the vendor's
    own endpoint), and ``path``/``methods``/``query`` the gateway's layout
    below it. ``api_key`` is ``None`` when the vendor's SDK is to use its own
    default, and empty for an endpoint of its own with no key: the SDK must
    not fall back to its own environment variable there, whose key is
    another's. Hand the SDK :attr:`sdk_api_key` and :attr:`sdk_base_url`, and
    send its requests through the core's ``GatewayTransport``.
    """

    base_url: str | None = None
    api_key: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    path: str | None = None
    methods: dict[str, str] = field(default_factory=dict)
    query: dict[str, str] = field(default_factory=dict)
    # Settings of the vendor's provider in the TypeScript AI SDK, as data.
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def sdk_api_key(self) -> str | None:
        """The key to hand the vendor's SDK, or ``None`` for its own default.

        In place of an empty key it is :data:`NO_KEY`, which never leaves the
        machine: ``GatewayTransport`` removes the header that carries it.
        """
        return NO_KEY if self.api_key == "" else self.api_key

    @property
    def sdk_base_url(self) -> str | None:
        """The base URL to hand the vendor's SDK, or ``None`` for its own.

        With a ``path`` such as ``"openai/{model}"`` it is the model's place
        on the gateway, which is the whole URL of a request. The SDK still
        adds its own path to it (``/chat/completions``, say), and
        ``GatewayTransport`` takes that off again, so an SDK used without the
        transport sends to another URL. A path with ``{method}`` is filled in
        by the transport, so the SDK is given the gateway's base.
        """
        if self.base_url is None:
            return None
        if self.path is None or "{method}" in self.path:
            return self.base_url
        return place(self.base_url, self.path, self.slug)


def place(base_url: str, path: str, model: str, method: str = "") -> str:
    """Return a model's place on a gateway: its ``path`` below the base, filled in."""
    # One pass with a function, so a name is inserted as it is: a "{method}"
    # in it is no placeholder.
    filled = _PLACEHOLDER.sub(
        lambda found: model if found.group(0) == "{model}" else method,
        path.lstrip("/"),
    )
    return f"{base_url}/{filled}" if filled else base_url
