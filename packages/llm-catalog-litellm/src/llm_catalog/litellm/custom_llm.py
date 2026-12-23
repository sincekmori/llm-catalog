# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""A LiteLLM ``CustomLLM`` that drives a catalog config through the gateway.

One implementation serves both deployment shapes:

* **in-process** — call :func:`llm_catalog.litellm.register` once to wire the
  module-level :data:`handler` into LiteLLM, then
  ``litellm.completion("examplegw/fast", ...)`` works; and
* **proxy** — the proxy config references ``llm_catalog.litellm.handler`` from
  its ``custom_provider_map`` (no ``register`` call needed).

Resolution is self-contained: the handler reads the catalog config JSON itself
(``LLM_CATALOG_CONFIG``, else ``ai-sdk-catalog.json``, else the legacy
``llm-catalog.json``) and resolves the role/model from it, so the proxy never
needs gateway details in ``litellm_params`` (sidestepping LiteLLM issue
#18216).

Upstream strategy (route 1 of the spec's §6.2)
----------------------------------------------
The handler reuses LiteLLM's own request building and response conversion: it
calls ``litellm.(a)completion`` against the matching **built-in** provider
(``anthropic`` / ``openai`` / ``gemini``; an ``openai-compatible`` vendor goes
through ``openai``) with a client whose transport is the core
:class:`~llm_catalog.core.GatewayTransport`. LiteLLM builds the native body
and parses the native response into OpenAI form; for a gateway model the
transport rewrites the path to the gateway's layout, and for a direct model it
only injects the declarative ``headers``/``query``. (If a future LiteLLM
version stops honouring a custom client, the documented fallback — §6.2 route
2 — is to convert native responses to ``ModelResponse`` /
``GenericStreamingChunk`` by hand.)
"""

import json
import os
import warnings
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import httpx
from openai import AsyncOpenAI, OpenAI

import litellm
from litellm import CustomLLM, CustomStreamWrapper
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.openai import ChatCompletionUsageBlock
from litellm.types.utils import GenericStreamingChunk, ModelResponse
from llm_catalog.core import (
    BodyRewrite,
    Catalog,
    GatewayTransport,
    GatewayTransportSync,
    HeaderRewrite,
    ResolvedModel,
)
from llm_catalog.core.codegen import to_litellm_settings
from llm_catalog.core.errors import ConfigError, ResolutionError

__all__ = ["CONFIG_ENV_VAR", "ChatCatalogLLM"]

# Environment variable naming the catalog config JSON (in-process & proxy).
CONFIG_ENV_VAR = "LLM_CATALOG_CONFIG"

# Default config location when CONFIG_ENV_VAR is unset. The format is defined
# by ai-sdk-catalog (TypeScript), so the file is named after the format.
_DEFAULT_CONFIG_PATH = "ai-sdk-catalog.json"

# Pre-0.6 default filename, still honoured as a deprecated fallback.
_LEGACY_CONFIG_PATH = "llm-catalog.json"

# catalog vendor -> LiteLLM built-in provider prefix used for the inner call.
_VENDOR_TO_LITELLM: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "openai-compatible": "openai",
    "google": "gemini",
}


def _default_config_path() -> Path:
    """Resolve the config path: env var > ``ai-sdk-catalog.json`` > legacy name."""
    env = os.environ.get(CONFIG_ENV_VAR)
    if env:
        return Path(env)
    default = Path(_DEFAULT_CONFIG_PATH)
    legacy = Path(_LEGACY_CONFIG_PATH)
    if not default.exists() and legacy.exists():
        warnings.warn(
            f'Falling back to the legacy "{_LEGACY_CONFIG_PATH}"; the default '
            f'config filename is now "{_DEFAULT_CONFIG_PATH}" (named after the '
            f"ai-sdk-catalog format it implements). Rename the file or set "
            f"{CONFIG_ENV_VAR}.",
            DeprecationWarning,
            stacklevel=3,
        )
        return legacy
    return default


class ChatCatalogLLM(CustomLLM):
    """A catalog-driven LiteLLM custom provider (in-process and proxy).

    ``header_rewrite`` / ``body_rewrite`` are passed through to every
    :class:`~llm_catalog.core.GatewayTransport` this handler builds — the
    escape hatch for gateways that need a header tweaked or part of a vendor
    payload adjusted. Both hooks run after the URL rewrite. The module-level
    ``handler`` uses no hooks; instantiate your own ``ChatCatalogLLM`` (and
    reference it from ``custom_provider_map``) to use them.
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        catalog: Catalog | None = None,
        *,
        header_rewrite: HeaderRewrite | None = None,
        body_rewrite: BodyRewrite | None = None,
    ) -> None:
        self._config_path = config_path
        self._catalog = catalog
        self._header_rewrite = header_rewrite
        self._body_rewrite = body_rewrite

    # --- config / resolution ------------------------------------------------

    def get_catalog(self) -> Catalog:
        """Return the catalog, loading its config JSON from disk on first use.

        This adapter is the deployment edge (the proxy points at a file via
        ``LLM_CATALOG_CONFIG``), so the file read lives here — core itself
        never touches the filesystem. Without an explicit path the search
        order is ``LLM_CATALOG_CONFIG``, then ``ai-sdk-catalog.json``, then
        the legacy ``llm-catalog.json`` (with a :class:`DeprecationWarning`).
        """
        if self._catalog is None:
            path = (
                Path(self._config_path) if self._config_path else _default_config_path()
            )
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ConfigError(f"{path}: not valid JSON: {exc}") from exc
            self._catalog = Catalog(data)
        return self._catalog

    def set_catalog(self, catalog: Catalog) -> None:
        """Inject a catalog directly (used by the proxy launcher and tests)."""
        self._catalog = catalog

    def reload(self) -> None:
        """Drop the cached catalog so the next call re-reads it from disk."""
        self._catalog = None

    def _resolve(
        self, model: str, litellm_params: Mapping[str, Any] | None
    ) -> ResolvedModel:
        catalog = self.get_catalog()
        # A model string "{provider}/{name}" reaches us as name="{name}"; the
        # provider name comes through litellm_params.
        if model in catalog.config.roles:
            return catalog.resolve_role(model)
        provider_id = (litellm_params or {}).get("custom_llm_provider")
        if provider_id:
            return catalog.resolve_key(f"{provider_id}:{model}")
        if ":" in model:
            return catalog.resolve_key(model)
        raise ResolutionError(
            f'Cannot resolve "{model}": it is not a role and no provider was supplied.'
        )

    def _prep(
        self,
        model: str,
        optional_params: Mapping[str, Any] | None,
        litellm_params: Mapping[str, Any] | None,
    ) -> tuple[ResolvedModel, str, dict[str, Any]]:
        rm = self._resolve(model, litellm_params)
        prefix = _VENDOR_TO_LITELLM.get(rm.vendor)
        if prefix is None:
            # The config schema accepts every ai-sdk-catalog vendor so a shared
            # file validates as-is; this adapter can only drive these four.
            raise ResolutionError(
                f'Vendor "{rm.vendor}" (model "{rm.key}") '
                "is not supported by the LiteLLM adapter. Supported vendors: "
                f"{sorted(_VENDOR_TO_LITELLM)}."
            )
        # Gateway paths use the slug; a direct call carries the model id itself.
        inner_model = f"{prefix}/{rm.slug or rm.model_id}"
        # provider/model settings are defaults; the caller's params win.
        params: dict[str, Any] = {
            **to_litellm_settings(rm.settings),
            **(optional_params or {}),
        }
        params.pop("stream", None)  # set explicitly per method
        return rm, inner_model, params

    # --- client construction (transport carries the path rewrite) -----------
    # A gateway model gets the path rewrite; a direct model (path_template is
    # None) only the declarative headers/query and the code-level hooks.
    #
    # The clients are ``httpx`` ones because LiteLLM is built on ``httpx``: its
    # own handlers are, and so are the clients it hands the OpenAI SDK. OpenAI
    # SDK 3.x annotates ``http_client`` as ``httpx2`` only but accepts an
    # ``httpx`` client at runtime (the path LiteLLM itself relies on), hence
    # the ``ty: ignore`` below.
    #
    # ``timeout`` is the one LiteLLM resolved for this call. The inner call gets
    # it too, but LiteLLM's Gemini code drops it for plain (not streaming) calls
    # when it is handed a client, so the client has to carry it as well.

    def _async_client(
        self, rm: ResolvedModel, timeout: float | httpx.Timeout | None
    ) -> AsyncHTTPHandler | AsyncOpenAI:
        transport = GatewayTransport.for_model(
            httpx.AsyncHTTPTransport(),
            rm,
            header_rewrite=self._header_rewrite,
            body_rewrite=self._body_rewrite,
        )
        if _VENDOR_TO_LITELLM.get(rm.vendor) == "openai":
            client = httpx.AsyncClient(transport=transport)
            return AsyncOpenAI(
                api_key=rm.api_key(),
                base_url=rm.base_url,
                http_client=client,  # ty: ignore[invalid-argument-type]
            )
        # After a connection error the handler retries on a new client, which it
        # builds around this transport. Redirects stay off, as with a plain httpx
        # client: the transport would send every hop back to the gateway path.
        return AsyncHTTPHandler(
            timeout=timeout, transport=transport, follow_redirects=False
        )

    def _sync_client(
        self, rm: ResolvedModel, timeout: float | httpx.Timeout | None
    ) -> HTTPHandler | OpenAI:
        client = httpx.Client(
            transport=GatewayTransportSync.for_model(
                httpx.HTTPTransport(),
                rm,
                header_rewrite=self._header_rewrite,
                body_rewrite=self._body_rewrite,
            ),
            timeout=timeout,
        )
        if _VENDOR_TO_LITELLM.get(rm.vendor) == "openai":
            return OpenAI(
                api_key=rm.api_key(),
                base_url=rm.base_url,
                http_client=client,  # ty: ignore[invalid-argument-type]
            )
        return HTTPHandler(client=client)

    # --- CustomLLM interface ------------------------------------------------
    # LiteLLM 1.109 annotates these parameters as ``list``/``dict`` and newer
    # releases as ``Sequence``/``Mapping``; the wider types satisfy both.

    def completion(
        self,
        model: str,
        messages: Sequence[Any],
        api_base: str,
        custom_prompt_dict: Mapping[str, Any],
        model_response: ModelResponse,
        print_verbose: Any,
        encoding: Any,
        api_key: Any,
        logging_obj: Any,
        optional_params: Mapping[str, Any],
        acompletion: Any = None,
        litellm_params: Mapping[str, Any] | None = None,
        logger_fn: Any = None,
        headers: Mapping[str, Any] | None = None,
        timeout: Any = None,
        client: Any = None,
    ) -> ModelResponse:
        rm, inner_model, params = self._prep(model, optional_params, litellm_params)
        return _as_response(
            litellm.completion(
                model=inner_model,
                messages=list(messages),
                api_base=rm.base_url,
                api_key=rm.api_key(),
                client=self._sync_client(rm, timeout),
                timeout=timeout,
                **params,
            )
        )

    async def acompletion(
        self,
        model: str,
        messages: Sequence[Any],
        api_base: str,
        custom_prompt_dict: Mapping[str, Any],
        model_response: ModelResponse,
        print_verbose: Any,
        encoding: Any,
        api_key: Any,
        logging_obj: Any,
        optional_params: Mapping[str, Any],
        acompletion: Any = None,
        litellm_params: Mapping[str, Any] | None = None,
        logger_fn: Any = None,
        headers: Mapping[str, Any] | None = None,
        timeout: Any = None,
        client: Any = None,
    ) -> ModelResponse:
        rm, inner_model, params = self._prep(model, optional_params, litellm_params)
        return _as_response(
            await litellm.acompletion(
                model=inner_model,
                messages=list(messages),
                api_base=rm.base_url,
                api_key=rm.api_key(),
                client=self._async_client(rm, timeout),
                timeout=timeout,
                **params,
            )
        )

    def streaming(
        self,
        model: str,
        messages: Sequence[Any],
        api_base: str,
        custom_prompt_dict: Mapping[str, Any],
        model_response: ModelResponse,
        print_verbose: Any,
        encoding: Any,
        api_key: Any,
        logging_obj: Any,
        optional_params: Mapping[str, Any],
        acompletion: Any = None,
        litellm_params: Mapping[str, Any] | None = None,
        logger_fn: Any = None,
        headers: Mapping[str, Any] | None = None,
        timeout: Any = None,
        client: Any = None,
    ) -> Iterator[GenericStreamingChunk]:
        rm, inner_model, params = self._prep(model, optional_params, litellm_params)
        response = _as_stream(
            litellm.completion(
                model=inner_model,
                messages=list(messages),
                api_base=rm.base_url,
                api_key=rm.api_key(),
                client=self._sync_client(rm, timeout),
                timeout=timeout,
                stream=True,
                **_stream_params(rm, params),
            )
        )
        for chunk in response:
            yield _to_generic_chunk(chunk)

    async def astreaming(  # ty: ignore[incompatible-method-override]
        self,
        model: str,
        messages: Sequence[Any],
        api_base: str,
        custom_prompt_dict: Mapping[str, Any],
        model_response: ModelResponse,
        print_verbose: Any,
        encoding: Any,
        api_key: Any,
        logging_obj: Any,
        optional_params: Mapping[str, Any],
        acompletion: Any = None,
        litellm_params: Mapping[str, Any] | None = None,
        logger_fn: Any = None,
        headers: Mapping[str, Any] | None = None,
        timeout: Any = None,
        client: Any = None,
    ) -> AsyncIterator[GenericStreamingChunk]:
        rm, inner_model, params = self._prep(model, optional_params, litellm_params)
        response = _as_stream(
            await litellm.acompletion(
                model=inner_model,
                messages=list(messages),
                api_base=rm.base_url,
                api_key=rm.api_key(),
                client=self._async_client(rm, timeout),
                timeout=timeout,
                stream=True,
                **_stream_params(rm, params),
            )
        )
        async for chunk in response:
            yield _to_generic_chunk(chunk)


def _as_response(result: object) -> ModelResponse:
    """Narrow a non-streaming LiteLLM result to ``ModelResponse``.

    ``litellm.completion`` / ``acompletion`` are typed as returning either a
    ``ModelResponse`` or a stream wrapper; without ``stream=True`` only the
    former can come back, so anything else is a LiteLLM contract violation.
    """
    if not isinstance(result, ModelResponse):
        msg = f"LiteLLM returned {type(result).__name__} for a non-streaming call"
        raise TypeError(msg)
    return result


def _as_stream(result: object) -> CustomStreamWrapper:
    """Narrow a ``stream=True`` LiteLLM result to its stream wrapper."""
    if not isinstance(result, CustomStreamWrapper):
        msg = f"LiteLLM returned {type(result).__name__} for a streaming call"
        raise TypeError(msg)
    return result


def _stream_params(rm: ResolvedModel, params: dict[str, Any]) -> dict[str, Any]:
    """Add the config's ``includeUsage`` to a streaming call's params.

    ``includeUsage: true`` on an ``openai-compatible`` vendor or backend asks
    for usage in streaming responses (``stream_options.include_usage``), as in
    ai-sdk-catalog. The caller's own ``stream_options`` win.
    """
    if not rm.include_usage or "stream_options" in params:
        return params
    return {**params, "stream_options": {"include_usage": True}}


def _to_generic_chunk(chunk: Any) -> GenericStreamingChunk:
    """Map a LiteLLM streaming chunk (OpenAI form) to a GenericStreamingChunk."""
    choice = chunk.choices[0] if getattr(chunk, "choices", None) else None
    delta = getattr(choice, "delta", None)
    text = (getattr(delta, "content", None) or "") if delta is not None else ""
    finish = getattr(choice, "finish_reason", None) if choice is not None else None

    usage_block: ChatCompletionUsageBlock | None = None
    usage = getattr(chunk, "usage", None)
    if usage is not None:
        usage_block = cast(
            "ChatCompletionUsageBlock",
            {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            },
        )

    return {
        "text": text,
        "tool_use": None,
        "is_finished": bool(finish),
        "finish_reason": finish or "",
        "usage": usage_block,
        "index": getattr(choice, "index", 0) if choice is not None else 0,
    }
