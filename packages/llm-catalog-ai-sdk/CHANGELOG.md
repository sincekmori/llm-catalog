# Changelog

## [0.3.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-ai-sdk-v0.2.4...llm-catalog-ai-sdk-v0.3.0) (2026-12-28)


### ⚠ BREAKING CHANGES

* read the config of ai-sdk-catalog 0.15 by the same rules, so that one file gives the same models and the same URLs in both languages, ask for a model by role or by address with one method in every adapter, and take the price table from ai-sdk-utils as one JSON file refreshed and released without a manual step

### Features

* read the config of ai-sdk-catalog 0.15 by the same rules, so that one file gives the same models and the same URLs in both languages, ask for a model by role or by address with one method in every adapter, and take the price table from ai-sdk-utils as one JSON file refreshed and released without a manual step ([d2e71b8](https://github.com/sincekmori/llm-catalog/commit/d2e71b8563dbff33f29754d9f05d1575ed3473b0))

## [0.2.4](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-ai-sdk-v0.2.3...llm-catalog-ai-sdk-v0.2.4) (2026-12-23)


### Bug Fixes

* make requests time out as they do without a catalog: llm-catalog-pydantic-ai no longer cuts Google models off after 5 seconds (and now requires pydantic-ai 2.61), llm-catalog-litellm applies the caller's timeout and sends LiteLLM's retry after a connection error to the gateway path, and llm-catalog-core keeps the timeout when body_rewrite replaces a request body ([46efa77](https://github.com/sincekmori/llm-catalog/commit/46efa772cb2abb089741284900ec403caa1e56c8))

## [0.2.3](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-ai-sdk-v0.2.2...llm-catalog-ai-sdk-v0.2.3) (2026-12-22)


### Bug Fixes

* **ai-sdk:** allow ai 0.10.x to 0.12.x, whose changes (evaluate() renamed to decide(), reworked provider errors, an xAI provider) do not break the provider, Model, protocol, or InferenceRequestParams surface this adapter uses ([d80ca0f](https://github.com/sincekmori/llm-catalog/commit/d80ca0feb5c3401c8a31903ad8efe4ef47d3138e))

## [0.2.2](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-ai-sdk-v0.2.1...llm-catalog-ai-sdk-v0.2.2) (2026-11-16)


### Bug Fixes

* **ai-sdk:** allow ai 0.9.x, whose 0.9.0 changes (ToolRunner tracking, hook events, DurableAgent, TypeSafe adapter) do not touch the provider, Model, protocol, or InferenceRequestParams surface this adapter uses ([0afa704](https://github.com/sincekmori/llm-catalog/commit/0afa704f45e1b17093a350fc8fa56f64d3cdd69c))

## [0.2.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-ai-sdk-v0.2.0...llm-catalog-ai-sdk-v0.2.1) (2026-10-10)


### Documentation

* move every example, test and comment to the current model generation (claude-sonnet-5-5, claude-opus-5-5, gpt-6-astra, gpt-6-luna, gemini-3.8-flash, qwen3.8) to match ai-sdk-catalog ([e0b5e2f](https://github.com/sincekmori/llm-catalog/commit/e0b5e2f22084da57333942d7a5fa43c5f019384c))

## [0.2.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-ai-sdk-v0.1.0...llm-catalog-ai-sdk-v0.2.0) (2026-10-10)


### Features

* support Python 3.15 in llm-catalog-core, llm-catalog-pydantic-ai, and llm-catalog-ai-sdk, and cap llm-catalog-litellm at Python &lt;3.15 to mirror LiteLLM's own requires-python ([1a9126b](https://github.com/sincekmori/llm-catalog/commit/1a9126bb4238f84f683f04db625003760c06390b))


### Bug Fixes

* allow ai 0.8.x in llm-catalog-ai-sdk, whose 0.8.0 breaking changes (stream buffering, evaluate typing, ops namespace) do not touch the provider, Model, protocol, or InferenceRequestParams surface this adapter uses ([d49f358](https://github.com/sincekmori/llm-catalog/commit/d49f3588f7d5d1689f184368998221ed0e7b569a))
* require llm-catalog-core 0.10 in llm-catalog-pydantic-ai, llm-catalog-ai-sdk, and llm-catalog-litellm so the adapters released alongside core 0.10.0 actually install it instead of staying on the 0.9 line ([61d1253](https://github.com/sincekmori/llm-catalog/commit/61d12539003b8dfebae6305339ce429290ae3b0a))

## 0.1.0 (2026-10-04)


### ⚠ BREAKING CHANGES

* add the llm-catalog-ai-sdk adapter for the AI SDK for Python, move to httpx2 with a second GatewayTransport flavour that fixes Anthropic models in the Pydantic AI adapter, reach schema parity with ai-sdk-catalog 0.13, require Python 3.12+, and split llm-catalog-litellm into its own uv project

### Features

* add the llm-catalog-ai-sdk adapter for the AI SDK for Python, move to httpx2 with a second GatewayTransport flavour that fixes Anthropic models in the Pydantic AI adapter, reach schema parity with ai-sdk-catalog 0.13, require Python 3.12+, and split llm-catalog-litellm into its own uv project ([f07e226](https://github.com/sincekmori/llm-catalog/commit/f07e22674cb1cced755d3a859b4fb810b355a1fc))
