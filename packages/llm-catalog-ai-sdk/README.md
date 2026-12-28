# llm-catalog-ai-sdk

[AI SDK for Python](https://ai-python.dev/) adapter for [llm-catalog](https://github.com/sincekmori/llm-catalog).
It turns a role or an address in your catalog config (`ai-sdk-catalog.json`, the format of [`ai-sdk-catalog`](https://github.com/sincekmori/ai-sdk-utils/tree/main/packages/catalog)) into a native `ai.Model`, at the vendor's own endpoint, at an address of its own, or behind a gateway.

```python
import json
from pathlib import Path

import ai
from llm_catalog.ai_sdk import AISDKCatalog

config = json.loads(Path("ai-sdk-catalog.json").read_text(encoding="utf-8"))

async with AISDKCatalog(config) as cat:  # closes its HTTP clients on exit
    model = cat.model("fast")  # a role, or an address such as "openai:gpt-6-astra"
    params = cat.params("fast")
    async with ai.stream(model, [ai.user_message("hi")], params=params) as stream:
        async for event in stream:
            if isinstance(event, ai.events.TextDelta):
                print(event.chunk, end="", flush=True)
```

`ai.Model` carries no default call settings, so the config's `settings` come back separately from `params()` as an `ai.InferenceRequestParams` to pass (or change) per call.
`providerOptions` is skipped: its entries are options of the TypeScript AI SDK providers and have no counterpart here.

A value written `{env:NAME}` in the config comes from the environment, or from your own lookup: `AISDKCatalog(config, env=...)`, a function or a mapping.

## Vendors and APIs

`ai` speaks three wire protocols directly, which cover two vendors.
Every other combination raises `LLMCatalogError` when the model is built; nothing is silently sent to a different API.

| Vendor | `api` left out | `responses` | `chat` | anything else |
|---|---|---|---|---|
| `anthropic` | Messages | error | Messages | error |
| `openai` | Responses | Responses | Chat Completions | error |
| any other vendor | error | error | error | error |

In `ai-sdk-catalog`, `api` is the name of a method of the vendor's TypeScript provider, so the other names of the same API (`messages` for `anthropic`, and `languageModel` for the default) work here too.
Other vendors have no native protocol in `ai`; an endpoint of theirs that speaks Chat Completions is the `openai` vendor at that `baseURL`, with `"api": "chat"`.
`stopSequences` has no stop parameter on the OpenAI Responses API, so it raises there rather than being dropped.

## Beta notice

`ai` is in public beta and may change its API in any 0.x minor release.
This adapter pins the `ai` minor lines it is tested against (currently 0.7.x to 0.12.x) and uses only `ai`'s documented surface: `ai.get_provider` with `base_url` / `api_key` / `client`, `ai.Model` with an explicit `protocol`, and `ai.InferenceRequestParams`.
Its tests send requests through `ai` to a mock transport, so an `ai` release that stops honouring the injected client fails CI instead of failing at runtime.

Requires Python 3.12+ (the floor of `ai`).
The HTTP client is [`httpx2`](https://github.com/pydantic/httpx2), which `ai` and the official OpenAI / Anthropic SDKs are built on; the `header_rewrite` / `body_rewrite` hooks receive `httpx2.Headers` / `httpx2.Request`.
Pass `transport_factory` to supply the underlying `httpx2` transport yourself (a proxy, mTLS, connection limits, or `httpx2.MockTransport` in tests).
Installing this package pulls in neither `pydantic-ai` nor `litellm`.

See the [repository README](https://github.com/sincekmori/llm-catalog) for the config and the verification notes.

import namespace: `llm_catalog.ai_sdk`
