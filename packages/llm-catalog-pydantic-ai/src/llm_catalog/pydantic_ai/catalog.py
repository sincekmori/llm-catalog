# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Build native Pydantic AI models from a catalog.

:class:`PydanticAICatalog` wraps the core :class:`~llm_catalog.core.Catalog`
and, for a role or an address, builds the Pydantic AI ``Model`` and
``Provider`` of the model's vendor. Every model gets an ``httpx2.AsyncClient``
whose transport is the core
:class:`~llm_catalog.core.transport2.GatewayTransport`: it moves the vendor
SDK's requests to a gateway's layout and sets the config's ``headers`` and
``query``. Nothing about any gateway is written here: all of it comes from the
config.

The HTTP client is ``httpx2`` (the Pydantic-maintained continuation of
``httpx``): Pydantic AI and the vendor SDKs it wraps (``openai>=3``,
``anthropic>=1``) are built on it, and the Anthropic SDK rejects an ``httpx``
client outright.

What the vendor SDKs put after their base URL
---------------------------------------------
A config's ``baseURL`` is the root the TypeScript SDK takes, which includes
the API version. The SDKs Pydantic AI drives were read as installed
(``anthropic`` 1.17, ``openai`` 3.74, ``google-genai`` 2.34 under
``pydantic-ai`` 2.83):

* ``anthropic`` adds ``/v1/messages``.
* ``google-genai`` adds ``/v1beta/models/{model}:{method}``.
* ``openai`` adds ``/chat/completions`` or ``/responses``, with no version.

So the transport takes ``/v1`` and ``/v1beta`` out again, which is its default
for these two vendors (:data:`llm_catalog.core.SDK_ROOTS`).
"""

import json
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any, Self, cast

import httpx2

from llm_catalog.core import Catalog, CatalogConfig, Lookup, ResolvedModel
from llm_catalog.core.errors import LLMCatalogError
from llm_catalog.core.transport2 import BodyRewrite, GatewayTransport, HeaderRewrite
from pydantic_ai import (
    CodeExecutionTool,
    NativeOutput,
    PromptedOutput,
    ToolOutput,
    WebSearchTool,
)
from pydantic_ai.models import Model, create_async_httpx2_client
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

__all__ = ["PydanticAICatalog"]

# A capability's grounding name -> the Pydantic AI native tool for it.
#
# Whether the tool Pydantic AI sends is the exact variant a gateway expects is
# not guaranteed. If it is not, drive the tool through the vendor's own client
# on the provider.
_GROUNDING_TOOLS: dict[str, type[AbstractNativeTool]] = {
    "web_search": WebSearchTool,
    "url_context": WebSearchTool,  # the closest one; check the gateway's variant
    "code_execution": CodeExecutionTool,
}

# A config's call settings (the AI SDK's names) -> Pydantic AI's ModelSettings
# keys. `providerOptions` is TypeScript vocabulary with no key here, so it is
# left out.
_SETTINGS: dict[str, str] = {
    "maxOutputTokens": "max_tokens",
    "temperature": "temperature",
    "topP": "top_p",
    "topK": "top_k",
    "presencePenalty": "presence_penalty",
    "frequencyPenalty": "frequency_penalty",
    "stopSequences": "stop_sequences",
    "seed": "seed",
}

# What Pydantic AI gives the Google client it builds itself: a long answer can
# take 20 minutes.
_GOOGLE_TIMEOUT = httpx2.Timeout(20 * 60, connect=5)


def _to_model_settings(settings: dict[str, Any]) -> ModelSettings | None:
    translated = {
        _SETTINGS[key]: value for key, value in settings.items() if key in _SETTINGS
    }
    return cast("ModelSettings", translated) if translated else None


def _check_api(rm: ResolvedModel, *names: str) -> None:
    """Refuse an ``api`` this adapter cannot drive for the model's vendor.

    ``names`` are the ones it can, as the vendor's provider in the TypeScript
    AI SDK spells them. ``"languageModel"`` is that SDK's name for the default,
    so it means the same as leaving ``api`` out.
    """
    if rm.api is not None and rm.api not in {"languageModel", *names}:
        known = ", ".join(f'"{name}"' for name in names)
        raise LLMCatalogError(
            f'Model "{rm.key}" sets api="{rm.api}", which the Pydantic AI adapter '
            f'cannot use with the vendor "{rm.vendor}". Supported: {known}, or '
            "leave it out."
        )


class PydanticAICatalog:
    """A thin Pydantic AI layer over the core :class:`Catalog`.

    Accepts a ready :class:`Catalog`, or what :class:`Catalog` itself accepts:
    the mapping you parsed from your config JSON, or a validated
    :class:`CatalogConfig`. ``env`` and ``required_roles`` then go to the
    :class:`Catalog` built here; a ready one already has its own.

        config = json.loads(Path("ai-sdk-catalog.json").read_text("utf-8"))
        async with PydanticAICatalog(config) as cat:
            agent = Agent(cat.model("fast"))
            ...

    A model is asked for by role or by address (``"provider:model"``), as in
    the core. Each model owns one ``httpx2`` client. A model is built once and
    reused, so repeated lookups share a connection pool: two ids share a model
    when they lead to the same address with the same settings, and a role with
    settings of its own gets a model of its own. :meth:`aclose` (or the
    ``async with`` form) closes every client this catalog opened.

    ``header_rewrite`` and ``body_rewrite`` are passed to every
    :class:`~llm_catalog.core.transport2.GatewayTransport` this catalog
    builds. They are the way out for a gateway that needs a header changed or
    part of a vendor's payload adjusted. Both run after the URL is rewritten,
    so they can pick a gateway path by ``request.url``. They receive
    ``httpx2`` objects (``httpx2.Headers`` and ``httpx2.Request``).

    ``transport_factory`` builds the network transport each
    ``GatewayTransport`` wraps (default: ``httpx2.AsyncHTTPTransport``). Pass
    one to go through a proxy, to set mTLS or connection limits, or to put
    ``httpx2.MockTransport`` there in tests.
    """

    def __init__(  # noqa: PLR0913 - keyword-only options
        self,
        catalog: Catalog | CatalogConfig | Mapping[str, Any],
        *,
        env: Lookup | Mapping[str, str] | None = None,
        required_roles: Sequence[str] | None = None,
        header_rewrite: HeaderRewrite | None = None,
        body_rewrite: BodyRewrite | None = None,
        transport_factory: Callable[[], httpx2.AsyncBaseTransport] | None = None,
    ) -> None:
        if not isinstance(catalog, Catalog):
            catalog = Catalog(catalog, env=env, required_roles=required_roles)
        elif env is not None or required_roles is not None:
            raise TypeError(
                '"env" and "required_roles" are arguments of the Catalog: pass '
                "them to the one you built, or pass the config here instead."
            )
        self._catalog = catalog
        self._header_rewrite = header_rewrite
        self._body_rewrite = body_rewrite
        self._transport_factory = transport_factory or httpx2.AsyncHTTPTransport
        # By address and settings: a role's own settings make another model.
        self._models: dict[tuple[str, str], Model] = {}
        self._clients: list[httpx2.AsyncClient] = []

    @property
    def catalog(self) -> Catalog:
        """The catalog underneath, which knows no runtime."""
        return self._catalog

    def model(self, model_id: str) -> Model:
        """Return the native Pydantic AI ``Model`` behind a role or an address.

        The config's settings for it are the model's defaults, which a call
        can still override.
        """
        # Describing reads no environment, so a model already built needs none.
        info = self._catalog.describe(model_id)
        cached = (info.key, json.dumps(info.settings, sort_keys=True))
        model = self._models.get(cached)
        if model is None:
            model = self._models[cached] = self._build(self._catalog.resolve(model_id))
        return model

    async def aclose(self) -> None:
        """Close every HTTP client this catalog opened and forget its models."""
        clients, self._clients = self._clients, []
        self._models.clear()
        for client in clients:
            await client.aclose()

    async def __aenter__(self) -> Self:
        """Enter the context; the catalog is usable without it too."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the HTTP clients on exit."""
        await self.aclose()

    def output_for(
        self, model_id: str, schema: Any
    ) -> NativeOutput[Any] | ToolOutput[Any] | PromptedOutput[Any]:
        """Pick the output mode the model's ``structuredOutput`` capability names.

        ``native`` gives ``NativeOutput``, ``tool`` gives ``ToolOutput`` and
        ``prompted`` gives ``PromptedOutput``. So a model whose gateway refuses
        native structured output is moved to tool mode by the config alone.
        """
        mode = self._catalog.describe(model_id).capabilities.structured_output
        if mode == "native":
            return NativeOutput(schema)
        if mode == "tool":
            return ToolOutput(schema)
        return PromptedOutput(schema)

    def grounding_tools(self, model_id: str) -> list[AbstractNativeTool]:
        """Return the Pydantic AI native tools for the model's ``grounding`` names."""
        tools: list[AbstractNativeTool] = []
        for name in self._catalog.describe(model_id).capabilities.grounding:
            factory = _GROUNDING_TOOLS.get(name)
            if factory is None:
                raise LLMCatalogError(
                    f'Unknown grounding tool "{name}" for "{model_id}". '
                    f"Known: {sorted(_GROUNDING_TOOLS)}."
                )
            tools.append(factory())
        return tools

    def _build(self, rm: ResolvedModel) -> Model:
        settings = _to_model_settings(rm.settings)
        if rm.vendor == "anthropic":
            return self._anthropic(rm, settings)
        if rm.vendor == "openai":
            return self._openai(rm, settings)
        if rm.vendor == "google":
            return self._google(rm, settings)
        # A config names any vendor, so that one file serves every library
        # that reads it. This adapter drives these three.
        raise LLMCatalogError(
            f'Vendor "{rm.vendor}" (model "{rm.key}") is not supported by the '
            'Pydantic AI adapter. Supported vendors: "anthropic", "openai", '
            '"google".'
        )

    def _client(self, rm: ResolvedModel, **options: Any) -> httpx2.AsyncClient:
        """Build the model's httpx2 client, with the gateway transport in it.

        Pydantic AI's own factory builds the client (``options`` go to it), so
        requests time out as they do without a catalog.
        """
        transport = GatewayTransport.for_model(
            self._transport_factory(),
            rm,
            header_rewrite=self._header_rewrite,
            body_rewrite=self._body_rewrite,
        )
        client = create_async_httpx2_client(transport=transport, **options)
        self._clients.append(client)
        return client

    def _provider_kwargs(self, rm: ResolvedModel, **options: Any) -> dict[str, Any]:
        """Build what every Pydantic AI provider takes; ``options`` are the client's.

        At the vendor's own endpoint neither a base URL nor a key is passed,
        so the vendor's SDK applies its own (its endpoint, and its key from a
        variable such as ``OPENAI_API_KEY``).
        """
        kwargs: dict[str, Any] = {}
        if rm.sdk_base_url is not None:
            kwargs["base_url"] = rm.sdk_base_url
        if rm.sdk_api_key is not None:
            kwargs["api_key"] = rm.sdk_api_key
        kwargs["http_client"] = self._client(rm, **options)
        return kwargs

    def _anthropic(
        self, rm: ResolvedModel, settings: ModelSettings | None
    ) -> AnthropicModel:
        _check_api(rm, "messages", "chat")
        provider = AnthropicProvider(**self._provider_kwargs(rm))
        return AnthropicModel(rm.sdk_id, provider=provider, settings=settings)

    def _openai(self, rm: ResolvedModel, settings: ModelSettings | None) -> Model:
        _check_api(rm, "responses", "chat")
        provider = OpenAIProvider(**self._provider_kwargs(rm))
        if rm.api == "chat":
            return OpenAIChatModel(rm.sdk_id, provider=provider, settings=settings)
        # Left out, the vendor's API is the Responses API, as in ai-sdk-catalog.
        return OpenAIResponsesModel(rm.sdk_id, provider=provider, settings=settings)

    def _google(self, rm: ResolvedModel, settings: ModelSettings | None) -> GoogleModel:
        _check_api(rm, "generativeAI", "chat")
        provider = GoogleProvider(**self._provider_kwargs(rm, timeout=_GOOGLE_TIMEOUT))
        return GoogleModel(rm.sdk_id, provider=provider, settings=settings)
