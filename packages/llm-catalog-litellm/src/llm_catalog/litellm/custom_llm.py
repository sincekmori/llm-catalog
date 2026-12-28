# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""A LiteLLM ``CustomLLM`` that calls the models of a catalog config.

One implementation serves both ways LiteLLM is run:

* **in-process**: call :func:`llm_catalog.litellm.register` once to wire the
  module-level :data:`~llm_catalog.litellm.handler` into LiteLLM, then
  ``litellm.completion("examplegw/fast", ...)`` works; and
* **proxy**: the proxy config names ``llm_catalog.litellm.handler`` in its
  ``custom_provider_map`` (no ``register`` call needed).

The handler reads the config itself and resolves each model from it, so a
proxy config never needs a gateway's details in ``litellm_params``.

The model string
----------------
LiteLLM splits ``"examplegw/fast"`` at the first ``/`` into the provider it
looked the handler up by and the rest. The rest is a role when the config has
a role of that name, and otherwise a model of that provider: so
``"examplegw/fast"`` is the role ``fast``, and ``"examplegw/light-openai"`` is
the address ``examplegw:light-openai``.

How a call is passed on
-----------------------
The handler reuses LiteLLM's own request building and response conversion: it
calls ``litellm.completion`` or ``litellm.acompletion`` for the vendor's
**built-in** provider (``anthropic/...``, ``openai/...``, ``gemini/...``) and
gives it a client whose transport is the core's
:class:`~llm_catalog.core.GatewayTransport`. LiteLLM builds the vendor's body
and turns the vendor's response into OpenAI's form; the transport moves each
request to the place the config describes and sets the config's ``headers``
and ``query``.

The clients are ``httpx`` ones because LiteLLM is built on ``httpx``: its own
handlers are, and so are the clients it hands the OpenAI SDK.
"""

import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass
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
    CatalogConfig,
    GatewayTransport,
    GatewayTransportSync,
    HeaderRewrite,
    Lookup,
    ModelInfo,
    ResolvedModel,
)
from llm_catalog.core.codegen import to_litellm_settings
from llm_catalog.core.errors import ConfigError, LLMCatalogError

__all__ = ["CONFIG_ENV_VAR", "ChatCatalogLLM"]

# The environment variable that names the config JSON file.
CONFIG_ENV_VAR = "LLM_CATALOG_CONFIG"

# Where the config is read from when CONFIG_ENV_VAR is not set. The format is
# the one of ai-sdk-catalog (TypeScript), so the file is named after it.
_DEFAULT_CONFIG_PATH = "ai-sdk-catalog.json"


@dataclass(frozen=True)
class _Api:
    """One of the APIs LiteLLM speaks, and how this adapter drives it."""

    # The built-in LiteLLM provider the call is passed on to, as the prefix of
    # its model string.
    prefix: str
    # What LiteLLM puts between `api_base` and its paths, where the TypeScript
    # SDK keeps it in the base URL.
    sdk_root: str
    # LiteLLM sends this API through the OpenAI SDK, so the client that
    # carries the transport is an OpenAI one. Otherwise it is one of LiteLLM's
    # own HTTP handlers.
    openai_sdk: bool = False
    # Whether `litellm.acompletion` uses the client it is given for this API.
    # Where it does not, the async call runs LiteLLM's sync one in a thread.
    async_client: bool = True


# LiteLLM posts to "{api_base}/v1/messages".
_MESSAGES = _Api("anthropic/", "/v1")
# LiteLLM posts to "{api_base}/responses". `litellm.completion` hands the
# client on to its Responses code; `litellm.acompletion` drops it there and
# would send the request around the transport.
_RESPONSES = _Api("openai/responses/", "", async_client=False)
# The OpenAI SDK posts to "{base_url}/chat/completions".
_CHAT = _Api("openai/", "", openai_sdk=True)
# LiteLLM posts to "{api_base}/models/{model}:{method}". Given an `api_base`
# it adds no "/v1beta": that is only in its URL of Google's own endpoint.
_GENERATE_CONTENT = _Api("gemini/", "")

# vendor -> `api` (None when left out) -> the API that serves it. The names
# are the ones ai-sdk-catalog takes, where `api` is a method of the vendor's
# TypeScript provider: Anthropic's and Google's providers have one API under
# three names, and OpenAI's default is the Responses API.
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
    "google": {
        None: _GENERATE_CONTENT,
        "languageModel": _GENERATE_CONTENT,
        "generativeAI": _GENERATE_CONTENT,
        "chat": _GENERATE_CONTENT,
    },
}


def _api(model: ModelInfo) -> _Api:
    """Pick the API that serves a model, or raise."""
    by_name = _APIS.get(model.vendor)
    if by_name is None:
        raise LLMCatalogError(
            f'Model "{model.key}" has the vendor "{model.vendor}", which the '
            "LiteLLM adapter cannot drive. It drives "
            + ", ".join(f'"{vendor}"' for vendor in _APIS)
            + '. A server that speaks OpenAI\'s API is the "openai" vendor at '
            'another "baseURL".'
        )
    api = by_name.get(model.api)
    if api is None:
        offered = ", ".join(f'"{name}"' for name in by_name if name is not None)
        raise LLMCatalogError(
            f'Model "{model.key}" sets api="{model.api}", which the LiteLLM '
            f'adapter does not offer for the vendor "{model.vendor}". Leave it '
            f"out, or use one of {offered}."
        )
    return api


@dataclass(frozen=True)
class _Call:
    """One call, ready to be passed on to LiteLLM's built-in provider."""

    model: ResolvedModel
    api: _Api
    # The timeout LiteLLM resolved for this call.
    timeout: float | httpx.Timeout | None
    # The arguments of `litellm.completion` / `litellm.acompletion`, without
    # the client.
    kwargs: dict[str, Any]


class ChatCatalogLLM(CustomLLM):
    """A LiteLLM custom provider that calls the models of a catalog config.

    ``config`` is a ready :class:`~llm_catalog.core.Catalog`, a validated
    :class:`~llm_catalog.core.CatalogConfig`, the mapping parsed from the
    config JSON, or the path of that JSON file. Left out, the file is the one
    the ``LLM_CATALOG_CONFIG`` environment variable names, or
    ``ai-sdk-catalog.json`` in the current directory. A file is read at the
    first call, not here.

    ``env`` and ``required_roles`` are passed on to the
    :class:`~llm_catalog.core.Catalog` built here (see there). A ready
    :class:`~llm_catalog.core.Catalog` already has its own, so they cannot be
    given with one.

    ``header_rewrite`` and ``body_rewrite`` are passed on to every
    :class:`~llm_catalog.core.GatewayTransport` built here: the way out for a
    gateway that needs a header changed or part of a request body adjusted.
    Both run after the URL is rewritten, so they can tell requests apart by
    ``request.url``. The module-level ``handler`` has neither: build a
    ``ChatCatalogLLM`` of your own, and name it in ``custom_provider_map``, to
    use them.
    """

    def __init__(
        self,
        config: Catalog | CatalogConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        env: Lookup | Mapping[str, str] | None = None,
        required_roles: Sequence[str] | None = None,
        header_rewrite: HeaderRewrite | None = None,
        body_rewrite: BodyRewrite | None = None,
    ) -> None:
        if isinstance(config, Catalog) and (
            env is not None or required_roles is not None
        ):
            raise TypeError(
                '"env" and "required_roles" belong to the Catalog: pass them '
                "where it is built."
            )
        self._source = config
        self._env = env
        self._required_roles = required_roles
        self._catalog = config if isinstance(config, Catalog) else None
        self._header_rewrite = header_rewrite
        self._body_rewrite = body_rewrite

    # --- the catalog ---------------------------------------------------------

    def get_catalog(self) -> Catalog:
        """Return the catalog, building it from its config on first use.

        This adapter is where a deployment meets the config (a proxy names a
        file with ``LLM_CATALOG_CONFIG``), so the file is read here: the core
        never touches the filesystem.
        """
        if self._catalog is None:
            source = self._source
            if source is None or isinstance(source, str | Path):
                path = Path(
                    source or os.environ.get(CONFIG_ENV_VAR) or _DEFAULT_CONFIG_PATH
                )
                try:
                    source = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ConfigError(f"{path}: not valid JSON: {exc}") from exc
            self._catalog = (
                source
                if isinstance(source, Catalog)
                else Catalog(source, env=self._env, required_roles=self._required_roles)
            )
        return self._catalog

    def set_catalog(self, catalog: Catalog) -> None:
        """Put a ready catalog in the place of the config this handler had."""
        self._source = catalog
        self._catalog = catalog

    def reload(self) -> None:
        """Forget the catalog, so the next call reads its config file again."""
        self._catalog = None

    def _model_id(self, model: str, litellm_params: Mapping[str, Any] | None) -> str:
        """Return the role or the address a LiteLLM model string asks for.

        LiteLLM hands over ``"examplegw/fast"`` in two parts: the provider it
        found this handler by, and the rest as ``model``. The rest is a role
        when the config has one of that name, and otherwise a model of that
        provider.
        """
        if model in self.get_catalog().roles():
            return model
        provider = (litellm_params or {}).get("custom_llm_provider")
        if not provider:
            raise LLMCatalogError(
                f'"{model}" is not a role, and LiteLLM named no provider it '
                "could be a model of."
            )
        return f"{provider}:{model}"

    def _prep(
        self,
        model: str,
        messages: Sequence[Any],
        optional_params: Mapping[str, Any] | None,
        litellm_params: Mapping[str, Any] | None,
        timeout: float | httpx.Timeout | None,
    ) -> _Call:
        catalog = self.get_catalog()
        model_id = self._model_id(model, litellm_params)
        # What the config gets wrong is said before any value is looked up.
        api = _api(catalog.describe(model_id))
        rm = catalog.resolve(model_id)
        # The config's settings are defaults: what the caller passes wins.
        params: dict[str, Any] = {
            **to_litellm_settings(rm.settings),
            **(optional_params or {}),
        }
        params.pop("stream", None)  # each method sets it itself
        return _Call(
            model=rm,
            api=api,
            timeout=timeout,
            kwargs={
                "model": f"{api.prefix}{rm.sdk_id}",
                "messages": list(messages),
                # None for the vendor's own endpoint: LiteLLM then uses its own.
                "api_base": rm.sdk_base_url,
                # None leaves the key to LiteLLM, which reads the vendor's own
                # environment variable.
                "api_key": rm.sdk_api_key,
                "timeout": timeout,
                **params,
            },
        )

    # --- the clients that carry the transport --------------------------------
    # The client is built anew for each call, with the timeout LiteLLM resolved
    # for it. The inner call gets that timeout too, but LiteLLM's Gemini code
    # drops it for plain (not streaming) calls when it is handed a client, so
    # the client has to carry it as well.
    #
    # OpenAI SDK 3.x annotates ``http_client`` as ``httpx2`` only but accepts an
    # ``httpx`` client at runtime (the path LiteLLM itself relies on), hence
    # the ``ty: ignore`` below.

    def _sync_client(self, call: _Call) -> HTTPHandler | OpenAI:
        rm = call.model
        client = httpx.Client(
            transport=GatewayTransportSync.for_model(
                httpx.HTTPTransport(),
                rm,
                sdk_root=call.api.sdk_root,
                header_rewrite=self._header_rewrite,
                body_rewrite=self._body_rewrite,
            ),
            timeout=call.timeout,
        )
        if call.api.openai_sdk:
            return OpenAI(
                api_key=call.kwargs["api_key"],
                base_url=rm.sdk_base_url,
                http_client=client,  # ty: ignore[invalid-argument-type]
            )
        return HTTPHandler(client=client)

    def _async_client(self, call: _Call) -> AsyncHTTPHandler | AsyncOpenAI:
        rm = call.model
        transport = GatewayTransport.for_model(
            httpx.AsyncHTTPTransport(),
            rm,
            sdk_root=call.api.sdk_root,
            header_rewrite=self._header_rewrite,
            body_rewrite=self._body_rewrite,
        )
        if call.api.openai_sdk:
            return AsyncOpenAI(
                api_key=call.kwargs["api_key"],
                base_url=rm.sdk_base_url,
                http_client=httpx.AsyncClient(transport=transport),  # ty: ignore[invalid-argument-type]
            )
        # After a connection error the handler retries on a new client, which it
        # builds around this transport. Redirects stay off, as with a plain httpx
        # client: the transport would send every hop back to the gateway's path.
        return AsyncHTTPHandler(
            timeout=call.timeout, transport=transport, follow_redirects=False
        )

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
        call = self._prep(model, messages, optional_params, litellm_params, timeout)
        return _as_response(
            litellm.completion(client=self._sync_client(call), **call.kwargs)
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
        call = self._prep(model, messages, optional_params, litellm_params, timeout)
        if not call.api.async_client:
            return _as_response(
                await asyncio.to_thread(
                    litellm.completion, client=self._sync_client(call), **call.kwargs
                )
            )
        return _as_response(
            await litellm.acompletion(client=self._async_client(call), **call.kwargs)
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
        call = self._prep(model, messages, optional_params, litellm_params, timeout)
        response = _as_stream(
            litellm.completion(
                client=self._sync_client(call), stream=True, **call.kwargs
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
        call = self._prep(model, messages, optional_params, litellm_params, timeout)
        if not call.api.async_client:
            chunks = iter(
                _as_stream(
                    await asyncio.to_thread(
                        litellm.completion,
                        client=self._sync_client(call),
                        stream=True,
                        **call.kwargs,
                    )
                )
            )
            # Each read of the stream waits on the network, so it runs in a
            # thread as well. `next` gets a default because a StopIteration
            # cannot cross from the thread into a coroutine.
            while (chunk := await asyncio.to_thread(next, chunks, None)) is not None:
                yield _to_generic_chunk(chunk)
            return
        response = _as_stream(
            await litellm.acompletion(
                client=self._async_client(call), stream=True, **call.kwargs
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
