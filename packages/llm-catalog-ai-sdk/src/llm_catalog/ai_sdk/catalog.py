# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""Build models of the AI SDK for Python from a catalog.

:class:`AISDKCatalog` wraps the core :class:`~llm_catalog.core.Catalog` and
builds, for a role or an address, an ``ai.Model`` bound to the right provider
and protocol. Each model gets an ``httpx2.AsyncClient`` whose transport is the
core :class:`~llm_catalog.core.transport2.GatewayTransport`, which sends the
requests to the gateway's layout and sets the config's ``headers`` and
``query``. Nothing about any one gateway is written here: all of it comes from
the config.

The AI SDK for Python (``ai``) is in public beta, so everything that touches
it lives in this one module and uses only its documented surface:
``ai.get_provider`` (with ``base_url`` / ``api_key`` / ``client``), ``ai.Model``
(with an explicit ``protocol``), the three exported protocols, and
``ai.InferenceRequestParams``. ``ai`` builds the official OpenAI / Anthropic
SDK clients itself from the ``httpx2`` client handed to it; this module never
imports those SDKs.

Vendors and APIs
----------------
``ai`` speaks Anthropic Messages, OpenAI Responses and OpenAI Chat
Completions, which covers the ``anthropic`` and ``openai`` vendors (see
``_APIS``). A server that speaks OpenAI's API is the ``openai`` vendor at
another ``baseURL``, with ``"api": "chat"`` when it only has Chat Completions.
Any other vendor, and any ``api`` a vendor does not offer here, raises
:class:`~llm_catalog.core.errors.LLMCatalogError` when the model is built:
nothing is sent to another API than the one the config names.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import ai
import httpx2
from ai.providers.anthropic import AnthropicMessagesProtocol
from ai.providers.openai import OpenAIChatCompletionsProtocol, OpenAIResponsesProtocol

from llm_catalog.core import Catalog, CatalogConfig, Lookup, ModelInfo, ResolvedModel
from llm_catalog.core.errors import LLMCatalogError
from llm_catalog.core.transport2 import BodyRewrite, GatewayTransport, HeaderRewrite

__all__ = ["AISDKCatalog"]


@dataclass(frozen=True)
class _Api:
    """One of the APIs ``ai`` speaks, and how this adapter drives it."""

    # Which of `ai`'s providers sends the requests ("openai" / "anthropic").
    # It only picks the SDK: the address, the key and the transport come from
    # the catalog.
    provider_id: str
    protocol: type[ai.ProviderProtocol[Any]]
    # What the SDK puts between its base URL and its paths, where the
    # TypeScript SDK keeps it in the base URL. `ai` sends through the official
    # Python SDKs: Anthropic's posts to "/v1/messages", OpenAI's to
    # "/responses" and "/chat/completions".
    sdk_root: str
    # The settings that travel as fields of the request body, with the API's
    # own names for them, because `ai` cannot hand them to the SDK. It has no
    # parameter for stop sequences. And it passes the sampling settings to
    # Anthropic's SDK as arguments, which that SDK no longer takes
    # (`anthropic` 1.17), so the call would fail before a request is sent.
    body_fields: Mapping[str, str]


_MESSAGES = _Api(
    "anthropic",
    AnthropicMessagesProtocol,
    "/v1",
    {
        "temperature": "temperature",
        "topP": "top_p",
        "topK": "top_k",
        "stopSequences": "stop_sequences",
    },
)
_RESPONSES = _Api("openai", OpenAIResponsesProtocol, "", {})
_CHAT = _Api("openai", OpenAIChatCompletionsProtocol, "", {"stopSequences": "stop"})

# vendor -> `api` (None when left out) -> the API that serves it. The names
# are the ones ai-sdk-catalog takes, where `api` is a method of the vendor's
# TypeScript provider: Anthropic's provider has one API under three names, and
# OpenAI's default is the Responses API.
_APIS: dict[str, dict[str | None, _Api]] = {
    "anthropic": {
        None: _MESSAGES,
        "languageModel": _MESSAGES,
        "messages": _MESSAGES,
        "chat": _MESSAGES,
    },
    "openai": {
        None: _RESPONSES,
        "languageModel": _RESPONSES,
        "responses": _RESPONSES,
        "chat": _CHAT,
    },
}


def _api(model: ModelInfo) -> _Api:
    """Pick the API that serves a model, or raise."""
    by_name = _APIS.get(model.vendor)
    if by_name is None:
        raise LLMCatalogError(
            f'Model "{model.key}" has the vendor "{model.vendor}", which the AI '
            "SDK for Python adapter cannot drive. It drives "
            + " and ".join(f'"{vendor}"' for vendor in _APIS)
            + '. A server that speaks OpenAI\'s API is the "openai" vendor at '
            'another "baseURL".'
        )
    api = by_name.get(model.api)
    if api is None:
        offered = ", ".join(f'"{name}"' for name in by_name if name is not None)
        raise LLMCatalogError(
            f'Model "{model.key}" sets api="{model.api}", which the AI SDK for '
            f'Python adapter does not offer for the vendor "{model.vendor}". '
            f"Leave it out, or use one of {offered}."
        )
    return api


def _to_params(model: ModelInfo) -> ai.InferenceRequestParams:
    """Translate a model's default call settings into ``ai`` request params.

    ``providerOptions`` is passed over: its entries are options of the
    TypeScript AI SDK's providers, which ``ai`` has no counterpart for.
    """
    api = _api(model)
    body = {
        field: model.settings[key]
        for key, field in api.body_fields.items()
        if key in model.settings
    }
    settings = {
        key: value
        for key, value in model.settings.items()
        if key not in api.body_fields
    }
    if "stopSequences" in settings:
        raise LLMCatalogError(
            f'Model "{model.key}" sets "stopSequences", but the OpenAI Responses '
            "API has no parameter for stop sequences. Drop the setting, or use "
            'api="chat".'
        )
    samplers: list[Any] = []
    if "temperature" in settings:
        samplers.append(
            ai.TemperatureSamplerParams(temperature=settings["temperature"])
        )
    if "topP" in settings:
        samplers.append(ai.TopPSamplerParams(top_p=settings["topP"]))
    if "topK" in settings:
        samplers.append(ai.TopKSamplerParams(top_k=settings["topK"]))
    penalties = {
        name: settings[key]
        for key, name in (
            ("presencePenalty", "presence_penalty"),
            ("frequencyPenalty", "frequency_penalty"),
        )
        if key in settings
    }
    if penalties:
        samplers.append(ai.RepetitionPenaltyParams(**penalties))
    if "seed" in settings:
        samplers.append(ai.SeedSamplerParams(seed=settings["seed"]))

    kwargs: dict[str, Any] = {}
    if samplers:
        kwargs["sampling"] = {type(sampler): sampler for sampler in samplers}
    if "maxOutputTokens" in settings:
        kwargs["output"] = ai.OutputParams(max_tokens=settings["maxOutputTokens"])
    if body:
        kwargs["extra_body"] = body
    return ai.InferenceRequestParams(**kwargs)


class AISDKCatalog:
    """Builds ``ai.Model`` objects from a catalog, by role or by address.

    Give it the mapping you parsed from your config JSON, a validated
    :class:`CatalogConfig`, or a ready :class:`Catalog`:

        config = json.loads(Path("ai-sdk-catalog.json").read_text("utf-8"))
        async with AISDKCatalog(config) as cat:
            model = cat.model("fast")
            params = cat.params("fast")
            async with ai.stream(model, messages, params=params) as stream:
                ...

    A model is asked for by a role (``"fast"``) or by its address
    (``"openai:gpt-6-astra"``), as in the core.

    An ``ai.Model`` holds no default call settings, so the config's
    ``settings`` come back from :meth:`params` as an
    ``ai.InferenceRequestParams`` to pass, or to change, per call. A role may
    bring settings of its own, so the params of a role and the params of the
    address it names can differ.

    ``env`` and ``required_roles`` are passed on to the :class:`Catalog` built
    here (see there). A ready :class:`Catalog` already has its own, so they
    cannot be given with one.

    Each model owns one ``httpx2`` client. A model is built once and reused,
    and :meth:`aclose` (or the ``async with`` form) closes every client this
    catalog opened.

    ``header_rewrite`` and ``body_rewrite`` are passed on to every
    :class:`~llm_catalog.core.transport2.GatewayTransport` built here: the way
    out for a gateway that needs a header changed or part of a request body
    adjusted. Both run after the URL is rewritten, so they can tell requests
    apart by ``request.url``. They receive ``httpx2`` objects
    (``httpx2.Headers`` / ``httpx2.Request``).

    ``transport_factory`` builds the network transport each
    ``GatewayTransport`` wraps (default: ``httpx2.AsyncHTTPTransport``). Pass
    one to go through a proxy, to set mTLS or connection limits, or to put
    ``httpx2.MockTransport`` in its place in tests.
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
                '"env" and "required_roles" belong to the Catalog: pass them '
                "where it is built."
            )
        self._catalog = catalog
        self._header_rewrite = header_rewrite
        self._body_rewrite = body_rewrite
        self._transport_factory = transport_factory or httpx2.AsyncHTTPTransport
        self._models: dict[str, ai.Model] = {}
        self._clients: list[httpx2.AsyncClient] = []

    @property
    def catalog(self) -> Catalog:
        """The catalog underneath, for what the config says about a model."""
        return self._catalog

    def model(self, model_id: str) -> ai.Model:
        """Return the ``ai.Model`` behind a role or an address."""
        info = self._catalog.describe(model_id)
        model = self._models.get(info.key)
        if model is None:
            # What the config gets wrong is said before any value is looked
            # up, and before a client is opened.
            api = _api(info)
            model = self._build(self._catalog.resolve(model_id), api)
            self._models[info.key] = model
        return model

    def params(self, model_id: str) -> ai.InferenceRequestParams:
        """Return the default call settings of a role or an address.

        Asked by role, the role's own settings are on top of the model's.
        """
        return _to_params(self._catalog.describe(model_id))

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

    def _build(self, model: ResolvedModel, api: _Api) -> ai.Model:
        # Left out, `ai` uses the vendor's own endpoint and reads the vendor's
        # own variable for the key (OPENAI_API_KEY, ANTHROPIC_API_KEY).
        kwargs: dict[str, Any] = {}
        if model.sdk_base_url is not None:
            kwargs["base_url"] = model.sdk_base_url
        if model.sdk_api_key is not None:
            kwargs["api_key"] = model.sdk_api_key
        transport = GatewayTransport.for_model(
            self._transport_factory(),
            model,
            sdk_root=api.sdk_root,
            header_rewrite=self._header_rewrite,
            body_rewrite=self._body_rewrite,
        )
        client = httpx2.AsyncClient(transport=transport)
        self._clients.append(client)
        provider = ai.get_provider(api.provider_id, client=client, **kwargs)
        return ai.Model(id=model.sdk_id, provider=provider, protocol=api.protocol())
