# llm-catalog-pydantic-ai

[Pydantic AI](https://ai.pydantic.dev) adapter for [llm-catalog](https://github.com/sincekmori/llm-catalog).
It turns a role or an address in your catalog config (`ai-sdk-catalog.json`, the format of [`ai-sdk-catalog`](https://github.com/sincekmori/ai-sdk-utils/tree/main/packages/catalog)) into a native Pydantic AI `Model`, at the vendor's own endpoint, at an address of its own, or behind a gateway.
It drives the vendors `anthropic`, `openai` and `google`; a server that speaks OpenAI's API is the `openai` vendor at another `baseURL`, with `"api": "chat"` when it only has Chat Completions.

```python
import json
from pathlib import Path

from pydantic_ai import Agent
from llm_catalog.pydantic_ai import PydanticAICatalog

config = json.loads(Path("ai-sdk-catalog.json").read_text(encoding="utf-8"))
cat = PydanticAICatalog(config)  # validates the config itself
agent = Agent(cat.model("fast"))  # a role, or an address such as "openai:gpt-6-astra"

out = cat.output_for(
    "fast", MySchema
)  # the output mode of capabilities.structuredOutput
tools = cat.grounding_tools("search")  # the native tools of capabilities.grounding
```

The config's `settings` for the role or the model are the model's defaults, which a call can still override.
A value written `{env:NAME}` in the config comes from the environment, or from your own lookup: `PydanticAICatalog(config, env=...)`, a function or a mapping.

Each model is built once and reused, with its own HTTP client, so repeated `model()` calls share a connection pool.
Close the clients with `await cat.aclose()` when you are done, or use the catalog as `async with PydanticAICatalog(config) as cat:`.

Installing this package does not pull in `litellm`.
The distributions are deliberately split so a Pydantic AI user's lockfile never references it.

Requires Python 3.12+ and `pydantic-ai>=2.61`.
The HTTP client is [`httpx2`](https://github.com/pydantic/httpx2): Pydantic AI and the SDKs it wraps (`openai>=3`, `anthropic>=1`) are built on it, and the Anthropic SDK rejects an `httpx` client outright.
The `header_rewrite` / `body_rewrite` hooks therefore receive `httpx2.Headers` / `httpx2.Request`.
Pass `transport_factory` to supply the underlying `httpx2` transport yourself (a proxy, mTLS, connection limits, or `httpx2.MockTransport` in tests).

See the [repository README](https://github.com/sincekmori/llm-catalog) for the config and the verification notes.

import namespace: `llm_catalog.pydantic_ai`
