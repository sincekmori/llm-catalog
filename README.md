# llm-catalog

[![CI](https://github.com/sincekmori/llm-catalog/actions/workflows/ci.yml/badge.svg)](https://github.com/sincekmori/llm-catalog/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/sincekmori/llm-catalog)](LICENSE)
[![Python](https://img.shields.io/pypi/pyversions/llm-catalog-core)](https://pypi.org/project/llm-catalog-core/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/badge/types-ty-261230)](https://github.com/astral-sh/ty)

Drive multiple LLM runtimes from one declarative JSON config — implement nothing, configure once.
It is the Python counterpart of [`ai-sdk-catalog`](https://github.com/sincekmori/ai-sdk-utils) (Vercel AI SDK), reading the **same config file** by the same rules: one `ai-sdk-catalog.json` drives TypeScript and Python alike (the format of ai-sdk-catalog 0.15).
You ask for a model by **role** (`fast`, `reasoning`, `search`, …) or by address (`openai:gpt-6-astra`), and the config says where it lives: at a vendor's own endpoint (OpenAI, Anthropic, Google), at any server that speaks a vendor's API, or behind a **gateway** with a URL layout of its own.

It targets three runtimes from the same config and the same core.

- **Pydantic AI** — in-process, native fidelity.
- **AI SDK for Python** — Vercel's [`ai`](https://ai-python.dev/) package (public beta), in-process.
- **LiteLLM** — OpenAI-compatible, both in-process (SDK) and as a central proxy.

A gateway's ways (its path layout, its names for a vendor's methods, auth headers, query parameters, structured-output mode, grounding tools) are values in the config, never code.
The same generic code therefore works for any gateway that serves the vendors' own APIs under paths of its own.

## Packages

Four independently versioned distributions share the PEP 420 namespace `llm_catalog`.
All of them require Python 3.12+.

| Distribution | PyPI | Import | Depends on | HTTP client |
|---|---|---|---|---|
| [`llm-catalog-core`](packages/llm-catalog-core) | [![PyPI](https://img.shields.io/pypi/v/llm-catalog-core)](https://pypi.org/project/llm-catalog-core/) | `llm_catalog.core` | `pydantic`, `httpx` (`httpx2` optional) | both |
| [`llm-catalog-pydantic-ai`](packages/llm-catalog-pydantic-ai) | [![PyPI](https://img.shields.io/pypi/v/llm-catalog-pydantic-ai)](https://pypi.org/project/llm-catalog-pydantic-ai/) | `llm_catalog.pydantic_ai` | core + `pydantic-ai>=2.61` | `httpx2` |
| [`llm-catalog-ai-sdk`](packages/llm-catalog-ai-sdk) | [![PyPI](https://img.shields.io/pypi/v/llm-catalog-ai-sdk)](https://pypi.org/project/llm-catalog-ai-sdk/) | `llm_catalog.ai_sdk` | core + `ai` 0.7.x–0.12.x | `httpx2` |
| [`llm-catalog-litellm`](packages/llm-catalog-litellm) | [![PyPI](https://img.shields.io/pypi/v/llm-catalog-litellm)](https://pypi.org/project/llm-catalog-litellm/) | `llm_catalog.litellm` | core + `litellm>=1.109.0` | `httpx` |

`llm-catalog-core` holds the config's schema and checks, the catalog over a config, `GatewayTransport`, and LiteLLM codegen, and knows no runtime (and touches no filesystem).
The three adapters depend only on core; core imports no adapter.

**Why separate distributions, not one with extras?**
Python has no tree-shaking, so the only way to guarantee "don't pay for what you don't use" is to split the distributions.
A Pydantic AI user's environment and lockfile never reference `litellm`, and vice versa.

**Why two HTTP clients?**
The Python LLM ecosystem is split between [`httpx`](https://github.com/encode/httpx) and [`httpx2`](https://github.com/pydantic/httpx2), its Pydantic-maintained continuation with the same API under a different import name.
The official OpenAI (`>=3`) and Anthropic (`>=1`) SDKs, Pydantic AI, and the AI SDK for Python are built on `httpx2`; LiteLLM is still built on `httpx`, and hands the OpenAI SDK an `httpx` client, which `openai>=3` keeps accepting.
Core therefore ships `GatewayTransport` in both flavours, `llm_catalog.core.transport` (`httpx`) and `llm_catalog.core.transport2` (`httpx2`, via the `llm-catalog-core[httpx2]` extra), over one shared rewrite, and each adapter uses the one its runtime speaks.
The two stacks install side by side, so all three adapters can share one environment (LiteLLM accepts `openai>=3` since 1.109).

## Install

```bash
pip install llm-catalog-pydantic-ai   # Pydantic AI (pulls in core)
pip install llm-catalog-ai-sdk        # AI SDK for Python (pulls in core)
pip install llm-catalog-litellm       # LiteLLM plugin (pulls in core)
pip install llm-catalog-core          # core only (config / catalog / codegen)
```

## The config: `ai-sdk-catalog.json`

The config is **JSON**, the format of `ai-sdk-catalog` (0.15): write one file and hand it to both.
The file is named after the format, not the reader: the format comes from the TypeScript `ai-sdk-catalog` package, which also says what it means, and llm-catalog is a Python reader of it (the way many tools read `tsconfig.json`).

A config holds `providers`, each a place models are reached at, and `roles`, the names an app asks for a model by.

```json
{
  "$schema": "./node_modules/ai-sdk-catalog/schema.json",
  "providers": {
    "anthropic": {
      "models": {
        "claude-sonnet-5-5": {
          "cost": { "input": 2, "output": 10, "cacheRead": 0.2, "cacheWrite": 2.5 }
        }
      }
    },
    "local": {
      "vendor": "openai",
      "baseURL": "http://localhost:11434/v1",
      "api": "chat"
    },
    "examplegw": {
      "baseURL": "https://gateway.example.invalid/base",
      "apiKey": "{env:EXAMPLEGW_API_KEY}",
      "headers": { "Authorization": "Bearer {env:EXAMPLEGW_API_KEY}" },
      "query": { "api-version": "2026-01-01" },
      "routes": {
        "claude": { "vendor": "anthropic", "path": "anthropic/{model}" },
        "gpt": { "vendor": "openai", "path": "gpt/{model}", "api": "chat" },
        "gemini": {
          "vendor": "google",
          "path": "gemini/{model}:{method}",
          "methods": { "streamGenerateContent": "customStreamGenerateContent" }
        }
      },
      "models": {
        "light-openai": { "route": "gpt" },
        "light-anthropic": { "route": "claude" },
        "search-google": { "route": "gemini" }
      }
    }
  },
  "roles": {
    "chat": "anthropic:claude-sonnet-5-5",
    "fast": "examplegw:light-openai",
    "reasoning": "examplegw:light-anthropic",
    "search": "examplegw:search-google",
    "careful": { "model": "anthropic:claude-sonnet-5-5", "settings": { "temperature": 0 } }
  }
}
```

- **A provider** is a table under its name. Its own fields describe one place: `vendor` (which vendor's API is spoken there; left out, the provider's name), `baseURL` (left out, the vendor's own endpoint), `apiKey`, `headers`, `query`, `api`, and the gateway layout `path` and `methods`.
- **A gateway** is a provider with several `routes`, one for each vendor's API behind it. A route takes over the provider's fields and overrides the ones it states.
- **The layout** is written with `{model}` and `{method}`. A path without `{method}`, such as `"gpt/{model}"`, is where the URL ends: `.../gpt/light-openai`. The path the vendor's SDK adds (`/chat/completions`, `/responses`, `/messages`) is taken off, and query parameters are kept. TypeScript builds another URL here: `ai-sdk-catalog` lets the vendor's path follow, as in `.../gpt/light-openai/chat/completions`. A path with `{method}`, as Google's URLs need, is filled in with the vendor's method: `.../gemini/search-google:generateContent`, and `methods` gives the gateway's names for the vendor's methods. With `{method}`, or with no `path` at all, both languages build the same URL.
- **A model** needs listing under `models` only to say something about it: which `route` serves it, the id the vendor's SDK is given when it differs (`as`), its name in the gateway's URL when that differs (`slug`), its `api`, `settings`, or `cost`. Any other `provider:model` address works as it is, wherever one route serves it.
- **A role** is a model's address, or a table with `model` and default call `settings` of that use, which go on top of the provider's and the model's.
- **`api`** says which of the vendor's APIs serves language models. For `openai`, left out means the Responses API and `"chat"` means Chat Completions, which is what most servers that speak OpenAI's API offer.
- **A value from outside** is written `{env:NAME}`, alone or inside a longer string, in `baseURL`, `apiKey`, `headers`, `query` and `options`. It is looked up when a model is asked for: in the environment by default, or wherever your app keeps its secrets (`Catalog(config, env=...)`). A config never holds a secret.
- **A key**: left out with a `baseURL`, the vendor's SDK is given an empty key; without a `baseURL`, the SDK uses its own default (such as the `OPENAI_API_KEY` variable).

Every model's metadata carries a price sheet (`cost`), in the billing buckets of [models.dev](https://models.dev), in USD per 1 million tokens: `input` (non-cached), `output`, `cacheRead`, `cacheWrite`.
You rarely write it: `llm-catalog-core` ships a table of the models.dev price sheets of nine vendors' language models, matched by the model's vendor and the id the vendor's SDK is given; write a `cost` only to pin or correct a price.
A `cost` in the config always wins, and a price above $1,000/1M (a per-token or per-1K unit mix-up) fails validation.
The catalog never computes with `cost`: read it back for your own cost accounting; a run's cost is the plain dot product over the same four token buckets.
A model the table does not list has no `cost`; the table is the file `ai-sdk-catalog` ships, copied from it weekly by CI, so pin prices in the config where exactness matters.

Declare the roles your app depends on with `Catalog(config, required_roles=[...])` and a config that lacks one is refused at once, instead of at the first lookup deep inside the app.
See [`examples/ai-sdk-catalog.example.json`](examples/ai-sdk-catalog.example.json) for a fuller placeholder file.

`llm-catalog-core` ships the schema as `schema.json` inside the package (`llm_catalog/core/schema.json`; also `llm_catalog.core.config_json_schema()`), so editors validate and autocomplete the file; point `"$schema"` at whichever side's schema fits your repo.
Validation is strict on both sides: an unknown key fails loudly instead of being dropped.

Three things differ between the languages.
A `path` without `{method}` gives another URL in each, as described under "The layout" above.
The one key Python adds is `capabilities` on a model (structured-output mode, grounding tools); `ai-sdk-catalog` refuses unknown keys, so keep `capabilities` out of a file shared with TypeScript (its defaults then apply here) and use it only in Python-only configs.
And `options` and `settings.providerOptions` are settings of the TypeScript AI SDK's own providers: they are read here, so a shared file validates, and handed on as data, but the Python runtimes are not given them.

Loading is explicit and filesystem-free in every package: read the file yourself and hand the parsed mapping over.
`llm_catalog.core.merge_configs(base, override)` puts configs on top of each other.
To keep using YAML, parse it yourself and pass the result the same way (`Catalog(yaml.safe_load(text))`).

## Usage

### 1. Pydantic AI (in-process)

```python
import json
from pathlib import Path

from pydantic_ai import Agent
from llm_catalog.pydantic_ai import PydanticAICatalog

config = json.loads(Path("ai-sdk-catalog.json").read_text(encoding="utf-8"))
cat = PydanticAICatalog(config)  # validates the config itself
agent = Agent(
    cat.model("fast")
)  # a role, or an address such as "anthropic:claude-opus-5-5"

# structured output mode follows capabilities.structuredOutput (native/tool/prompted)
out = cat.output_for("reasoning", MySchema)
# grounding tools mapped from capabilities.grounding
tools = cat.grounding_tools("search")

await (
    cat.aclose()
)  # close the HTTP clients (or use `async with PydanticAICatalog(...)`)
```

This environment never installs `litellm`.

### 2. AI SDK for Python (in-process)

```python
import json
from pathlib import Path

import ai
from llm_catalog.ai_sdk import AISDKCatalog

config = json.loads(Path("ai-sdk-catalog.json").read_text(encoding="utf-8"))

async with AISDKCatalog(config) as cat:  # closes its HTTP clients on exit
    model = cat.model("fast")  # an ai.Model with an explicit protocol
    params = cat.params("fast")  # the settings of that role, as ai params
    async with ai.stream(model, [ai.user_message("hi")], params=params) as stream:
        async for event in stream:
            if isinstance(event, ai.events.TextDelta):
                print(event.chunk, end="", flush=True)
```

`ai` speaks Anthropic Messages, OpenAI Responses, and OpenAI Chat Completions, so this adapter drives the `anthropic` and `openai` vendors.
Any other vendor, and any `api` the vendor does not offer here (e.g. `completion`), raises when the model is built: nothing is silently sent to a different API.
`ai` is in public beta, so the adapter pins the `ai` minor line it is tested against.

### 3. LiteLLM (in-process)

Call `register()` once to wire the handler into LiteLLM, then use `litellm` as usual.

```python
from llm_catalog.litellm import register

register()  # reads ai-sdk-catalog.json (LLM_CATALOG_CONFIG or default path)

import litellm

resp = litellm.completion(
    model="examplegw/fast",
    messages=[{"role": "user", "content": "hi"}],
)
```

Each process uses its own per-user key (`EXAMPLEGW_API_KEY`), and no server is needed.

### 4. LiteLLM proxy (central, "config only" for everyone)

Run one LiteLLM proxy that references the plugin from `config.yaml`.
See [`examples/litellm.proxy.example.yaml`](examples/litellm.proxy.example.yaml).
The system key lives in the proxy's env, and each user gets a **virtual key** to call `model="fast"` from any language or tool (OpenAI SDK, Pydantic AI, curl), with OpenAI-form responses.

```bash
pip install llm-catalog-litellm
export EXAMPLEGW_API_KEY=...                 # gateway system key
export LLM_CATALOG_CONFIG=/path/ai-sdk-catalog.json
export LITELLM_MASTER_KEY=...
litellm --config litellm.proxy.example.yaml
```

The handler resolves each model from `ai-sdk-catalog.json` itself, so the proxy config's `litellm_params` needs no gateway details (sidesteps LiteLLM #18216).
The proxy references `llm_catalog.litellm.handler` directly, so it does not call `register()`.

### Alternative: generate a native LiteLLM config (no plugin)

`llm-catalog-core` alone can emit a plain LiteLLM proxy config using LiteLLM's built-in providers.
The output is JSON — a subset of YAML, so LiteLLM's config loader reads it directly.

```bash
llm-catalog-codegen ai-sdk-catalog.json -o litellm.config.json
# or: python -m llm_catalog.core.codegen ai-sdk-catalog.json -o litellm.config.json
litellm --config litellm.config.json
```

This lean alternative relies on LiteLLM building its own URLs and headers, so it refuses a provider that describes a gateway's layout (`path`, `methods`, `query`) or sets `headers`, and it writes only the models the config names.
Use the `llm-catalog-litellm` plugin for a gateway.

## Public / private boundary (strict)

This (public) repository ships generic code, placeholder examples, and mock tests only — no real base URLs, model ids, or capability values.
Your real `ai-sdk-catalog.json` is private data, distributed inside your org, and is never committed here.
Secrets (API keys) live only in env or a secret manager; `.gitignore` excludes `*.local.json`, `ai-sdk-catalog.json`, and `.env*`.

## Verification notes (confirm against your real gateway)

These depend on your gateway and the installed library versions, and are not asserted by the (mock-only) test suite.
Confirm them before relying on them; the code documents the fallback at each point.

1. Each route's exact `path` and auth header (a header the config can state, or one that needs `header_rewrite`).
2. Whether google-genai honours a custom HTTP client/transport on your gateway (the mock suite confirms the rewritten URL with Pydantic AI's `httpx2` client); if not, fall back to building a genai `Client` and passing it via `GoogleProvider(client=...)`.
3. Whether Pydantic AI's builtin grounding tool emits the exact variant your gateway expects, else drive the raw vendor client.
4. Whether LiteLLM sends every request through the client it is given: checked here against a mock gateway for each of the vendors' APIs, plain and streamed, sync and async.
5. LiteLLM gotchas mitigated in code: a provider with the name of a LiteLLM built-in (#23352, warned at `register()`: `openai/...` and `anthropic/...` are served by LiteLLM's own providers, not the handler) and per-model `litellm_params` not reaching the handler (#18216, the handler self-resolves).
6. Pydantic AI output-mode symbols `NativeOutput` / `ToolOutput` / `PromptedOutput` (confirmed against the installed version).
7. LiteLLM pinned `>=1.109.0` (the first release that supports Python 3.15 and accepts `openai>=3`, so the adapter shares an environment with the other two; also past the 1.82.7 / 1.82.8 supply-chain incident).
8. uv workspace × PEP 420 namespace × editable install: after `uv sync`, the workspace members (`llm_catalog.core` / `.pydantic_ai` / `.ai_sdk` / `.litellm`) import in one venv (covered by the test suite and CI).
9. The AI SDK for Python is in beta: the adapter's tests assert that `ai` honours the injected `httpx2` client, base URL, key, and protocol, so an incompatible `ai` release fails CI rather than at runtime — but confirm streaming and tool calls against your real gateway.

## Development

Python 3.12+, [uv](https://docs.astral.sh/uv/).

The four distributions form one uv workspace with one lockfile, so every adapter is tested against the same dependency versions.

```bash
uv sync                      # one venv, all four members editable
uv run pytest                # mock-only tests; no real gateway/keys
uv run ruff check . && uv run ruff format --check .   # covers every package
uv run ty check packages     # strict type check
uv build --all-packages      # build the four distributions
```

Local dev runs on Python 3.12 (the floor of the supported range, pinned in `.python-version`), so 3.12-incompatible code is caught immediately; CI runs the full 3.12–3.15 matrix.
The workspace sets `exclude-newer = "1 day"`, so `uv lock --upgrade` never resolves to a release younger than a day.

## Releases

Releases are automated with [release-please](https://github.com/googleapis/release-please) (GitHub only).
Commits on `main` follow [Conventional Commits](https://www.conventionalcommits.org), and `feat:` / `fix:` entries drive each package's version bump.
release-please maintains a release PR that bumps the affected versions and updates their `CHANGELOG.md`; merging it tags each changed package (e.g. `llm-catalog-core-v0.2.0`) and publishes it to PyPI via Trusted Publishing (OIDC, no API token).
The four distributions are versioned and released independently.

A week in which only prices changed needs nobody.
Every Monday `refresh-costs.yml` copies `costs.json` from [ai-sdk-utils](https://github.com/sincekmori/ai-sdk-utils/blob/main/packages/catalog/src/costs.json), which snapshots models.dev, and when the file changed it opens a PR and merges it once CI passes.
A release PR that holds nothing but that refresh is merged the same way, which publishes the `llm-catalog-core` patch release.
Any other release PR waits for a maintainer.
The merges need a GitHub App installed on this repository with **Contents** and **Pull requests** read & write, its Client ID in the Actions variable `APP_CLIENT_ID` and a private key in the Actions secret `APP_PRIVATE_KEY`: GitHub starts no workflow for what `GITHUB_TOKEN` does, so without the App both PRs are opened and left for a maintainer.
