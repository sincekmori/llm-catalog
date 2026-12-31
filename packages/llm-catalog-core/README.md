# llm-catalog-core

Runtime-agnostic core for [llm-catalog](https://github.com/sincekmori/llm-catalog).
It holds the config's schema (shipped as `schema.json` for editor validation), the catalog over a config, the `GatewayTransport` that sends a vendor SDK's requests to a gateway's layout, native LiteLLM codegen, and the models.dev price table that gives a model its `cost` when the config states none.

The config is the one of the TypeScript [`ai-sdk-catalog`](https://github.com/sincekmori/ai-sdk-utils/tree/main/packages/catalog) (0.15), read by the same rules: one file drives both.
One rule differs: a `path` without `{method}` is where a request's URL ends here, while `ai-sdk-catalog` lets the vendor's own path (such as `/chat/completions`) follow it.

This package knows nothing about any runtime adapter and never touches the filesystem, so installing it pulls in neither Pydantic AI nor LiteLLM.
Use it directly when you only need what a config says, or codegen.
Otherwise install one of the adapter distributions (`llm-catalog-pydantic-ai`, `llm-catalog-ai-sdk`, `llm-catalog-litellm`), which depend on this.

Read the file yourself and hand the parsed mapping to `Catalog`, which validates it:

```python
import json
from pathlib import Path

from llm_catalog.core import Catalog

config = json.loads(Path("ai-sdk-catalog.json").read_text(encoding="utf-8"))
catalog = Catalog(config)

info = catalog.describe("fast")  # a role, or an address such as "openai:gpt-6-astra"
print(info.key, info.vendor, info.settings, info.cost)

model = catalog.resolve("fast")  # fills in every {env:NAME}: what it takes to call it
print(model.sdk_base_url, model.headers)
```

`describe` reads no environment, so it answers for a model whose key is not there.
`catalog.providers()`, `catalog.roles()` and `catalog.configured_models()` list what the config names.

A value from outside is written `{env:NAME}` in the config and looked up when a model is resolved: in the environment by default, or through `Catalog(config, env=...)`, a function or a mapping.
`env_names(config)` lists the names a config asks for, for a program that fetches them first.
`merge_configs(base, override)` puts configs on top of each other: tables are merged key by key, and anything else is replaced by the later value.

To keep using YAML, parse it yourself (e.g. `yaml.safe_load`) and pass the result the same way.

`GatewayTransport` comes in two flavours with identical behaviour, because vendor SDKs are split between `httpx` and its continuation `httpx2`:

- `llm_catalog.core.transport` (also re-exported from `llm_catalog.core`) for `httpx` clients, e.g. LiteLLM.
- `llm_catalog.core.transport2` for `httpx2` clients (`openai>=3`, `anthropic>=1`, Pydantic AI, the AI SDK for Python); install the optional dependency with `pip install "llm-catalog-core[httpx2]"`.

Build one for a resolved model with `GatewayTransport.for_model(inner, model)`, and give the vendor's SDK `model.sdk_base_url` as its base URL.
The transport changes a request's URL and headers only, and only for a request to the gateway: no body is read.

See the [repository README](https://github.com/sincekmori/llm-catalog) for the full picture, the public/private boundary, and the verification notes.

import namespace: `llm_catalog.core`
