# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""The request rewrite shared by the ``httpx`` and ``httpx2`` transports.

A gateway lays out its URLs its own way, and a config says how (``path``,
``methods``, ``query``):

* A ``path`` such as ``"openai/{model}"`` is where the URL ends, below the
  gateway's base URL: ``.../openai/gpt-6-astra``. The path the vendor's SDK
  adds (``/chat/completions``, ``/responses``, ``/messages``) is taken off,
  and the query parameters it adds are kept. This differs from
  ``ai-sdk-catalog``, where the vendor's path follows:
  ``.../openai/gpt-6-astra/chat/completions``.
* A ``path`` with ``{method}``, such as ``"google/{model}:{method}"``, is for
  a vendor whose own URLs end in ``{model}:{method}``. It replaces the
  vendor's path: ``.../google/gemini-3.8-flash:generateContent``. ``methods``
  gives the gateway's names for the vendor's methods. ``ai-sdk-catalog``
  builds the same URL.
* With no ``path``, the vendor's path follows the base URL, as in
  ``ai-sdk-catalog``.
* ``query`` parameters are set on every request to the gateway.

A ``GatewayTransport`` sits in the vendor SDK's HTTP client and does the part
an SDK cannot be configured to do. Nothing in a request is parsed: only its
URL and headers change, and only for a request to the gateway. The config's
``headers`` are set on top of the SDK's own.

One more thing differs between the languages. A config's ``baseURL`` is the
root the TypeScript SDKs take, which includes the API version
(``https://api.anthropic.com/v1``). Some Python SDKs add that version
themselves (``/v1/messages``), so the transport takes the SDK's own root out
of the path again (``sdk_root``; see :data:`SDK_ROOTS`).

Two HTTP libraries
------------------
``httpx2`` is the Pydantic-maintained continuation of ``httpx``: the same API
under a different import name, with its own (incompatible) ``Request`` / ``URL``
/ ``Headers`` classes. The vendor SDKs are split between the two, so the
rewrite is written once here against the API both share, and each transport
module (:mod:`~llm_catalog.core.transport` for ``httpx``,
:mod:`~llm_catalog.core.transport2` for ``httpx2``) binds it to its library:
the type parameters of :class:`RewriteMixin` give the public constructor its
precise types, and :attr:`RewriteMixin._http` hands the rewrite the imported
module. Inside this module requests and the library handle are typed ``Any``.
"""

import re
from collections.abc import Callable
from typing import Any, ClassVar, Self
from urllib.parse import parse_qsl, urlencode

from .resolve import NO_KEY, ResolvedModel, place

__all__ = ["SDK_ROOTS", "RewriteMixin", "moved"]

# What the vendor's official Python SDK puts between its base URL and its
# paths, where the TypeScript SDK keeps it in the base URL. A vendor not
# listed adds nothing (OpenAI's base URL ends in "/v1" in both languages).
SDK_ROOTS: dict[str, str] = {"anthropic": "/v1", "google": "/v1beta"}

# What a header holds that carries the stand-in for "no key" (see NO_KEY).
_NO_KEY_VALUES = {NO_KEY, f"Bearer {NO_KEY}"}

# A URL that ends in ":{method}", as Google's do, with what follows the path.
_METHOD_URL = re.compile(r"^(?P<head>[^?#]*):(?P<method>\w+)(?P<rest>(?:[?#].*)?)$")


def _with_query(url: str, query: dict[str, str]) -> str:
    """Set query parameters on a URL, replacing the ones it already has."""
    location, _, stated = url.partition("?")
    kept = [
        (name, value)
        for name, value in parse_qsl(stated, keep_blank_values=True)
        if name not in query
    ]
    return f"{location}?{urlencode([*kept, *query.items()])}"


def moved(
    url: str,
    *,
    base_url: str,
    sdk_base_url: str | None = None,
    sdk_root: str | None = None,
    path: str | None = None,
    methods: dict[str, str] | None = None,
    sdk_id: str | None = None,
    slug: str | None = None,
    query: dict[str, str] | None = None,
) -> str:
    """Return the URL a request goes to on the gateway, given the SDK's own.

    A URL that is not below ``base_url`` is returned as it is: a vendor's SDK
    sends other requests through the same client (it downloads a file from a
    URL, say), and those go out untouched.
    """
    if not url.startswith(f"{base_url}/"):
        return url
    # The API version the Python SDK added is already in the config's base URL.
    root = f"{sdk_base_url or base_url}{sdk_root or ''}"
    if sdk_root and (url == root or url[len(root) : len(root) + 1] in {"/", "?"}):
        url = f"{sdk_base_url or base_url}{url[len(root) :]}"
    # A path with no "{method}" is where the URL ends: the path the SDK added
    # is taken off, and its query parameters stay.
    name = slug or sdk_id
    if path is not None and "{method}" not in path and name is not None:
        _, mark, stated = url.partition("?")
        url = place(base_url, path, name) + mark + stated
    # A path with "{method}" replaces the vendor's own, for a request whose URL
    # ends in "/{model}:{method}". Anything else the SDK sends is passed on.
    if path is not None and "{method}" in path and sdk_id is not None:
        found = _METHOD_URL.match(url)
        if found is not None and found.group("head").endswith(f"/{sdk_id}"):
            method = (methods or {}).get(found.group("method"), found.group("method"))
            url = place(base_url, path, slug or sdk_id, method) + found.group("rest")
    return _with_query(url, query) if query else url


def _apply_body_rewrite(
    http: Any, request: Any, rewrite: Callable[[Any], bytes | None]
) -> Any:
    """Run the body hook and rebuild the request when it returns a new body.

    Rebuilding (rather than mutating) keeps ``Content-Length`` correct: the
    stale header is dropped and the library recomputes it for the new content.
    Streaming uploads (body not materialised) are left untouched.
    """
    try:
        _ = request.content
    except http.RequestNotRead:  # pragma: no cover - unusual for JSON APIs
        return request
    new_body = rewrite(request)
    if new_body is None:
        return request
    headers = http.Headers(
        [(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"]
    )
    return http.Request(
        request.method,
        request.url,
        headers=headers,
        content=new_body,
        # The timeout travels here; without it the request would never time out.
        extensions=request.extensions,
    )


class RewriteMixin[InnerT, HeadersT, RequestT]:
    """The constructor and request rewrite shared by every transport flavour.

    The type parameters are the bound library's inner transport, ``Headers``
    and ``Request`` classes; a concrete transport fixes them and sets
    :attr:`_http` to the library module.
    """

    # The HTTP library the concrete transport is built on (httpx or httpx2).
    _http: ClassVar[Any]

    def __init__(
        self,
        inner: InnerT,
        *,
        base_url: str | None = None,
        sdk_base_url: str | None = None,
        sdk_root: str | None = None,
        path: str | None = None,
        methods: dict[str, str] | None = None,
        sdk_id: str | None = None,
        slug: str | None = None,
        headers: dict[str, str] | None = None,
        query: dict[str, str] | None = None,
        header_rewrite: Callable[[HeadersT], None] | None = None,
        body_rewrite: Callable[[RequestT], bytes | None] | None = None,
    ) -> None:
        self.inner = inner
        self.base_url = None if base_url is None else base_url.rstrip("/")
        self.sdk_base_url = None if sdk_base_url is None else sdk_base_url.rstrip("/")
        self.sdk_root = sdk_root
        self.path = path
        self.methods = methods or {}
        self.sdk_id = sdk_id
        self.slug = slug
        self.headers = headers or {}
        self.query = query or {}
        self.header_rewrite = header_rewrite
        self.body_rewrite = body_rewrite

    @classmethod
    def for_model(
        cls,
        inner: InnerT,
        model: ResolvedModel,
        *,
        sdk_root: str | None = None,
        header_rewrite: Callable[[HeadersT], None] | None = None,
        body_rewrite: Callable[[RequestT], bytes | None] | None = None,
    ) -> Self:
        """Build the transport for a resolved model.

        Give the vendor's SDK :attr:`~llm_catalog.core.ResolvedModel.sdk_base_url`
        as its base URL and :attr:`~llm_catalog.core.ResolvedModel.sdk_api_key`
        as its key; the transport does the rest. ``sdk_root`` is what
        that SDK puts between its base URL and its paths; left out, it is the
        official Python SDK's for the model's vendor (:data:`SDK_ROOTS`). Pass
        an empty string for an SDK that adds nothing.
        """
        return cls(
            inner,
            base_url=model.base_url,
            sdk_base_url=model.sdk_base_url,
            sdk_root=SDK_ROOTS.get(model.vendor) if sdk_root is None else sdk_root,
            path=model.path,
            methods=model.methods,
            sdk_id=model.sdk_id,
            slug=model.slug,
            headers=model.headers,
            query=model.query,
            header_rewrite=header_rewrite,
            body_rewrite=body_rewrite,
        )

    def _rewrite(self, request: Any) -> Any:
        # 1. The gateway's layout: only the URL of a request to it changes.
        if self.base_url is not None:
            url = str(request.url)
            target = moved(
                url,
                base_url=self.base_url,
                sdk_base_url=self.sdk_base_url,
                sdk_root=self.sdk_root,
                path=self.path,
                methods=self.methods,
                sdk_id=self.sdk_id,
                slug=self.slug,
                query=self.query,
            )
            if target != url:
                request.url = self._http.URL(target)
        # 2. An endpoint with no key gets none: the stand-in goes. Then the
        #    config's headers win over the vendor SDK's own.
        carriers = [
            name for name, value in request.headers.items() if value in _NO_KEY_VALUES
        ]
        for name in carriers:
            del request.headers[name]
        for name, value in self.headers.items():
            request.headers[name] = value
        # 3. Code-level escape hatches run last, seeing the final request.
        if self.header_rewrite is not None:
            self.header_rewrite(request.headers)
        if self.body_rewrite is not None:
            request = _apply_body_rewrite(self._http, request, self.body_rewrite)
        return request
