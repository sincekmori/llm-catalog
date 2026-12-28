# Changelog

## [0.10.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.9.1...llm-catalog-litellm-v0.10.0) (2026-12-28)


### ⚠ BREAKING CHANGES

* read the config of ai-sdk-catalog 0.15 by the same rules, so that one file gives the same models and the same URLs in both languages, ask for a model by role or by address with one method in every adapter, and take the price table from ai-sdk-utils as one JSON file refreshed and released without a manual step

### Features

* read the config of ai-sdk-catalog 0.15 by the same rules, so that one file gives the same models and the same URLs in both languages, ask for a model by role or by address with one method in every adapter, and take the price table from ai-sdk-utils as one JSON file refreshed and released without a manual step ([d2e71b8](https://github.com/sincekmori/llm-catalog/commit/d2e71b8563dbff33f29754d9f05d1575ed3473b0))

## [0.9.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.9.0...llm-catalog-litellm-v0.9.1) (2026-12-23)


### Bug Fixes

* make requests time out as they do without a catalog: llm-catalog-pydantic-ai no longer cuts Google models off after 5 seconds (and now requires pydantic-ai 2.61), llm-catalog-litellm applies the caller's timeout and sends LiteLLM's retry after a connection error to the gateway path, and llm-catalog-core keeps the timeout when body_rewrite replaces a request body ([46efa77](https://github.com/sincekmori/llm-catalog/commit/46efa772cb2abb089741284900ec403caa1e56c8))

## [0.9.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.8.1...llm-catalog-litellm-v0.9.0) (2026-11-16)


### Features

* **litellm:** support Python 3.15 and join the uv workspace by requiring LiteLLM 1.109 or newer ([3325847](https://github.com/sincekmori/llm-catalog/commit/33258471db0325aa90e77851e4233034e413efcf))

## [0.8.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.8.0...llm-catalog-litellm-v0.8.1) (2026-10-10)


### Documentation

* move every example, test and comment to the current model generation (claude-sonnet-5-5, claude-opus-5-5, gpt-6-astra, gpt-6-luna, gemini-3.8-flash, qwen3.8) to match ai-sdk-catalog ([e0b5e2f](https://github.com/sincekmori/llm-catalog/commit/e0b5e2f22084da57333942d7a5fa43c5f019384c))

## [0.8.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.7.0...llm-catalog-litellm-v0.8.0) (2026-10-10)


### Features

* support Python 3.15 in llm-catalog-core, llm-catalog-pydantic-ai, and llm-catalog-ai-sdk, and cap llm-catalog-litellm at Python &lt;3.15 to mirror LiteLLM's own requires-python ([1a9126b](https://github.com/sincekmori/llm-catalog/commit/1a9126bb4238f84f683f04db625003760c06390b))


### Bug Fixes

* require llm-catalog-core 0.10 in llm-catalog-pydantic-ai, llm-catalog-ai-sdk, and llm-catalog-litellm so the adapters released alongside core 0.10.0 actually install it instead of staying on the 0.9 line ([61d1253](https://github.com/sincekmori/llm-catalog/commit/61d12539003b8dfebae6305339ce429290ae3b0a))

## [0.7.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.6.1...llm-catalog-litellm-v0.7.0) (2026-10-04)


### ⚠ BREAKING CHANGES

* add the llm-catalog-ai-sdk adapter for the AI SDK for Python, move to httpx2 with a second GatewayTransport flavour that fixes Anthropic models in the Pydantic AI adapter, reach schema parity with ai-sdk-catalog 0.13, require Python 3.12+, and split llm-catalog-litellm into its own uv project

### Features

* add the llm-catalog-ai-sdk adapter for the AI SDK for Python, move to httpx2 with a second GatewayTransport flavour that fixes Anthropic models in the Pydantic AI adapter, reach schema parity with ai-sdk-catalog 0.13, require Python 3.12+, and split llm-catalog-litellm into its own uv project ([f07e226](https://github.com/sincekmori/llm-catalog/commit/f07e22674cb1cced755d3a859b4fb810b355a1fc))

## [0.6.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.6.0...llm-catalog-litellm-v0.6.1) (2026-08-07)


### Bug Fixes

* constrain llm-catalog-core to &gt;=0.8.1,&lt;0.9 in both adapters so published wheels resolve a core that exports BodyRewrite instead of the incompatible 0.3 line ([215032a](https://github.com/sincekmori/llm-catalog/commit/215032a366c1579d3b85f8d49a97f28119778fa9))

## [0.6.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.5.0...llm-catalog-litellm-v0.6.0) (2026-07-27)


### Features

* default the config filename to ai-sdk-catalog.json, keeping llm-catalog.json as a deprecated fallback after LLM_CATALOG_CONFIG ([c44b7a3](https://github.com/sincekmori/llm-catalog/commit/c44b7a35f6db68cd13782b71445321973cf9eaa1))

## [0.5.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.4.0...llm-catalog-litellm-v0.5.0) (2026-07-15)


### ⚠ BREAKING CHANGES

* restructure the config schema for parity with ai-sdk-catalog 0.7

### Features

* restructure the config schema for parity with ai-sdk-catalog 0.7 ([8050cc2](https://github.com/sincekmori/llm-catalog/commit/8050cc28f91afe583d352d2a65f7293705a85da5))

## [0.4.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.3.0...llm-catalog-litellm-v0.4.0) (2026-07-10)


### Features

* add a body_rewrite hook to GatewayTransport and both adapters ([0682c8b](https://github.com/sincekmori/llm-catalog/commit/0682c8b9ded2212f1a1051db9904361a02ad92ae))

## [0.3.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.2.0...llm-catalog-litellm-v0.3.0) (2026-07-10)


### ⚠ BREAKING CHANGES

* YAML support is dropped along with the pyyaml dependency; parse YAML yourself and pass the mapping to Catalog. load_config and parse_config are removed — Catalog(config) accepts the parsed mapping (or a CatalogConfig) and validates it. Catalog.from_file and PydanticAICatalog.from_file are removed; read the file yourself with json.loads. The LiteLLM handler's default config path changes from catalog.yaml to llm-catalog.json (JSON only). The api-on-non-openai config error is gone (adapters reject unsupported surfaces at use time), and gateway apiKeyEnvVarName is now optional.

### Features

* adopt the ai-sdk-catalog 0.5.0 config contract ([f8762fb](https://github.com/sincekmori/llm-catalog/commit/f8762fb7431b866f6f2bdd4147fe75610b4a245c))

## [0.2.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-litellm-v0.1.0...llm-catalog-litellm-v0.2.0) (2026-06-28)


### Features

* config-driven Pydantic AI and LiteLLM behind your own LLM gateway ([14a07c4](https://github.com/sincekmori/llm-catalog/commit/14a07c416ac9fea19d8ec4f467186d954391e483))


### Bug Fixes

* mark packages OS-independent; set per-package release components ([7270924](https://github.com/sincekmori/llm-catalog/commit/7270924c849e01f1308c0f46c4872b25c370ee50))

## 0.1.0 (2026-06-28)


### Features

* config-driven Pydantic AI and LiteLLM behind your own LLM gateway ([14a07c4](https://github.com/sincekmori/llm-catalog/commit/14a07c416ac9fea19d8ec4f467186d954391e483))
