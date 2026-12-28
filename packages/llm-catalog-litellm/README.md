# llm-catalog-litellm

[LiteLLM](https://docs.litellm.ai) `CustomLLM` plugin for [llm-catalog](https://github.com/sincekmori/llm-catalog).
One implementation serves both in-process use and the central proxy.

For in-process use, call `register()` once to wire the handler into LiteLLM.

```python
from llm_catalog.litellm import register

register()  # reads the file LLM_CATALOG_CONFIG names, or ai-sdk-catalog.json here

import litellm

resp = litellm.completion(
    model="examplegw/fast",
    messages=[{"role": "user", "content": "hi"}],
)
```

For the proxy, reference `llm_catalog.litellm.handler` from `config.yaml`'s `custom_provider_map` (no `register()` call needed).

The part after the first `/` is a role when the config has one of that name, and otherwise a model of that provider: `examplegw/fast` is the role `fast`, and `examplegw/light-openai` the model `light-openai` of `examplegw`.

The handler resolves each model from `ai-sdk-catalog.json` itself (the format of [`ai-sdk-catalog`](https://github.com/sincekmori/ai-sdk-utils/tree/main/packages/catalog)), so the proxy config never needs a gateway's details in `litellm_params`, sidestepping LiteLLM issue #18216.
It drives the vendors `anthropic`, `openai` and `google`; a server that speaks OpenAI's API is the `openai` vendor at another `baseURL`, with `"api": "chat"` when it only has Chat Completions.

To use a config that is not a file, your own lookup for `{env:NAME}`, or a hook that changes a request, build a handler of your own: `ChatCatalogLLM(config, env=..., header_rewrite=..., body_rewrite=...)`, and name it in `custom_provider_map`.

Two things LiteLLM does with OpenAI's Responses API, which is the default for the `openai` vendor:

- It streams only the models of its own list. For any other name, such as a gateway's, it asks for the whole answer and hands it out as a stream. Set `"api": "chat"` where a gateway has Chat Completions and streaming matters.
- Its async code drops the client this adapter hands it, so an async call runs LiteLLM's sync one in a thread.

Requires Python 3.12+ and LiteLLM 1.109 or newer, the first release that supports Python 3.15 and accepts `openai>=3`.
LiteLLM is built on `httpx`, while `llm-catalog-pydantic-ai` and `llm-catalog-ai-sdk` use `httpx2`; the two stacks install side by side, so this adapter can share an environment with those two.

See the [repository README](https://github.com/sincekmori/llm-catalog) for the config, the proxy, and the verification notes.

import namespace: `llm_catalog.litellm`
