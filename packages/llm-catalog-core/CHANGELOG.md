# Changelog

## [0.11.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.11.0...llm-catalog-core-v0.11.1) (2026-12-31)


### Bug Fixes

* **core:** end a request's URL with the config's `path` when that has no `{method}`, as 0.10.12 did and pull request 81 restored, and say in the package's README that `ai-sdk-catalog` lets the vendor's path follow there ([85a8a6b](https://github.com/sincekmori/llm-catalog/commit/85a8a6bbd4f14ceee66dea9ff05ece6c029eff40))

## [0.11.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.12...llm-catalog-core-v0.11.0) (2026-12-28)


### ⚠ BREAKING CHANGES

* read the config of ai-sdk-catalog 0.15 by the same rules, so that one file gives the same models and the same URLs in both languages, ask for a model by role or by address with one method in every adapter, and take the price table from ai-sdk-utils as one JSON file refreshed and released without a manual step

### Features

* read the config of ai-sdk-catalog 0.15 by the same rules, so that one file gives the same models and the same URLs in both languages, ask for a model by role or by address with one method in every adapter, and take the price table from ai-sdk-utils as one JSON file refreshed and released without a manual step ([d2e71b8](https://github.com/sincekmori/llm-catalog/commit/d2e71b8563dbff33f29754d9f05d1575ed3473b0))

## [0.10.12](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.11...llm-catalog-core-v0.10.12) (2026-12-23)


### Bug Fixes

* make requests time out as they do without a catalog: llm-catalog-pydantic-ai no longer cuts Google models off after 5 seconds (and now requires pydantic-ai 2.61), llm-catalog-litellm applies the caller's timeout and sends LiteLLM's retry after a connection error to the gateway path, and llm-catalog-core keeps the timeout when body_rewrite replaces a request body ([46efa77](https://github.com/sincekmori/llm-catalog/commit/46efa772cb2abb089741284900ec403caa1e56c8))

## [0.10.11](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.10...llm-catalog-core-v0.10.11) (2026-12-22)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([fc82d7b](https://github.com/sincekmori/llm-catalog/commit/fc82d7b1567c1b16c9e5bb46cb5a59d14d88c5a9))

## [0.10.10](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.9...llm-catalog-core-v0.10.10) (2026-12-15)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([cbc8421](https://github.com/sincekmori/llm-catalog/commit/cbc8421f70dda4cef0de41793f026bf09acc6973))

## [0.10.9](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.8...llm-catalog-core-v0.10.9) (2026-12-09)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([ae93f6c](https://github.com/sincekmori/llm-catalog/commit/ae93f6ce0ca87026db633004acd8b58462120c9b))

## [0.10.8](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.7...llm-catalog-core-v0.10.8) (2026-12-02)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([f009ec7](https://github.com/sincekmori/llm-catalog/commit/f009ec7aa5174d3b3ea5fcc6504924375e26ddeb))

## [0.10.7](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.6...llm-catalog-core-v0.10.7) (2026-11-24)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([0d4ef4d](https://github.com/sincekmori/llm-catalog/commit/0d4ef4d0f0e81235df0c03268530a47046a7a7c5))
* refresh the embedded models.dev cost snapshot ([e218fe3](https://github.com/sincekmori/llm-catalog/commit/e218fe3d78afe606b5131b50f307ed0dbebd2e8e))

## [0.10.6](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.5...llm-catalog-core-v0.10.6) (2026-11-16)


### Documentation

* **core:** describe the httpx transport as the one LiteLLM uses regardless of the OpenAI SDK version ([fd45804](https://github.com/sincekmori/llm-catalog/commit/fd45804d55e6f947bb60feaecea4d6463953c419))

## [0.10.5](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.4...llm-catalog-core-v0.10.5) (2026-11-03)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([754b386](https://github.com/sincekmori/llm-catalog/commit/754b38625bcaf468ca52da824e269b7bec5cb9bc))

## [0.10.4](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.3...llm-catalog-core-v0.10.4) (2026-10-28)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([26d3749](https://github.com/sincekmori/llm-catalog/commit/26d3749263b9f2413ac4174b2fc956d4b7929030))

## [0.10.3](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.2...llm-catalog-core-v0.10.3) (2026-10-20)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([d33096e](https://github.com/sincekmori/llm-catalog/commit/d33096e6a5346eed6174e1825fd2ff4eebeafe41))

## [0.10.2](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.1...llm-catalog-core-v0.10.2) (2026-10-12)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([f1829f2](https://github.com/sincekmori/llm-catalog/commit/f1829f28fd83de2e473de6d4d8f8474e1824f6ec))

## [0.10.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.10.0...llm-catalog-core-v0.10.1) (2026-10-10)


### Documentation

* move every example, test and comment to the current model generation (claude-sonnet-5-5, claude-opus-5-5, gpt-6-astra, gpt-6-luna, gemini-3.8-flash, qwen3.8) to match ai-sdk-catalog ([e0b5e2f](https://github.com/sincekmori/llm-catalog/commit/e0b5e2f22084da57333942d7a5fa43c5f019384c))

## [0.10.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.9.1...llm-catalog-core-v0.10.0) (2026-10-10)


### Features

* support Python 3.15 in llm-catalog-core, llm-catalog-pydantic-ai, and llm-catalog-ai-sdk, and cap llm-catalog-litellm at Python &lt;3.15 to mirror LiteLLM's own requires-python ([1a9126b](https://github.com/sincekmori/llm-catalog/commit/1a9126bb4238f84f683f04db625003760c06390b))

## [0.9.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.9.0...llm-catalog-core-v0.9.1) (2026-10-06)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([3801687](https://github.com/sincekmori/llm-catalog/commit/380168747ee797927953d34bbc8f812f94a471c4))

## [0.9.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.8...llm-catalog-core-v0.9.0) (2026-10-04)


### ⚠ BREAKING CHANGES

* add the llm-catalog-ai-sdk adapter for the AI SDK for Python, move to httpx2 with a second GatewayTransport flavour that fixes Anthropic models in the Pydantic AI adapter, reach schema parity with ai-sdk-catalog 0.13, require Python 3.12+, and split llm-catalog-litellm into its own uv project

### Features

* add the llm-catalog-ai-sdk adapter for the AI SDK for Python, move to httpx2 with a second GatewayTransport flavour that fixes Anthropic models in the Pydantic AI adapter, reach schema parity with ai-sdk-catalog 0.13, require Python 3.12+, and split llm-catalog-litellm into its own uv project ([f07e226](https://github.com/sincekmori/llm-catalog/commit/f07e22674cb1cced755d3a859b4fb810b355a1fc))

## [0.8.8](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.7...llm-catalog-core-v0.8.8) (2026-09-29)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([8d20810](https://github.com/sincekmori/llm-catalog/commit/8d2081049a4aa20134127f02637937419004b1f6))

## [0.8.7](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.6...llm-catalog-core-v0.8.7) (2026-09-22)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([e62b22e](https://github.com/sincekmori/llm-catalog/commit/e62b22e820bce4cbaf250e09f3e57e1adb7cf6c1))

## [0.8.6](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.5...llm-catalog-core-v0.8.6) (2026-09-15)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([ce066a7](https://github.com/sincekmori/llm-catalog/commit/ce066a78a1735845bf21f2dc2856f4c67985b017))

## [0.8.5](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.4...llm-catalog-core-v0.8.5) (2026-08-31)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([87dd173](https://github.com/sincekmori/llm-catalog/commit/87dd17386719cf0ee81b0af98c9e311d938c3887))

## [0.8.4](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.3...llm-catalog-core-v0.8.4) (2026-08-25)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([b86b752](https://github.com/sincekmori/llm-catalog/commit/b86b752ddea99b69e77c8d093c84fbc3fdaaf067))

## [0.8.3](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.2...llm-catalog-core-v0.8.3) (2026-08-20)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([1019e68](https://github.com/sincekmori/llm-catalog/commit/1019e68024f6c46f4596b8db3aee9d5f6aa315b8))

## [0.8.2](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.1...llm-catalog-core-v0.8.2) (2026-08-11)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([3fda9e1](https://github.com/sincekmori/llm-catalog/commit/3fda9e10adaa3d139cf63cc5af3639a4b923f297))

## [0.8.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.8.0...llm-catalog-core-v0.8.1) (2026-08-02)


### Bug Fixes

* refresh the embedded models.dev cost snapshot ([adc8123](https://github.com/sincekmori/llm-catalog/commit/adc8123bef4b2f6816feec85afbf7d7cc34b2d77))

## [0.8.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.7.0...llm-catalog-core-v0.8.0) (2026-08-02)


### Features

* add a required_roles option to Catalog that fails construction on missing role assignments, for parity with ai-sdk-catalog 0.10 ([69d296a](https://github.com/sincekmori/llm-catalog/commit/69d296a150cd2723eddd3e4ad8688d2b0880e558))

## [0.7.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.6.0...llm-catalog-core-v0.7.0) (2026-07-29)


### Features

* fill a model's missing cost from an embedded models.dev price snapshot matched by vendor and model id, refreshed weekly by CI, with an explicit config cost always winning ([27a053e](https://github.com/sincekmori/llm-catalog/commit/27a053e6691f1e98e6ca1865b34bc16f64d10f02))

## [0.6.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.5.1...llm-catalog-core-v0.6.0) (2026-07-29)


### Features

* add the declarative per-model cost field (models.dev vocabulary, USD per 1M tokens) for schema parity with ai-sdk-catalog 0.8, exposed via ResolvedModel.cost ([2d95ebf](https://github.com/sincekmori/llm-catalog/commit/2d95ebf932a5d4ffb0004fcb8620a305ffea6f1d))

## [0.5.1](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.5.0...llm-catalog-core-v0.5.1) (2026-07-27)


### Documentation

* rename config file references from llm-catalog.json to ai-sdk-catalog.json across READMEs, docstrings, examples, and test fixtures ([2e5c7b6](https://github.com/sincekmori/llm-catalog/commit/2e5c7b622163a0d28a2b94d3766906f19612e2f9))

## [0.5.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.4.0...llm-catalog-core-v0.5.0) (2026-07-15)


### ⚠ BREAKING CHANGES

* restructure the config schema for parity with ai-sdk-catalog 0.7

### Features

* restructure the config schema for parity with ai-sdk-catalog 0.7 ([8050cc2](https://github.com/sincekmori/llm-catalog/commit/8050cc28f91afe583d352d2a65f7293705a85da5))

## [0.4.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.3.0...llm-catalog-core-v0.4.0) (2026-07-10)


### Features

* add a body_rewrite hook to GatewayTransport and both adapters ([0682c8b](https://github.com/sincekmori/llm-catalog/commit/0682c8b9ded2212f1a1051db9904361a02ad92ae))

## [0.3.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.2.0...llm-catalog-core-v0.3.0) (2026-07-10)


### ⚠ BREAKING CHANGES

* YAML support is dropped along with the pyyaml dependency; parse YAML yourself and pass the mapping to Catalog. load_config and parse_config are removed — Catalog(config) accepts the parsed mapping (or a CatalogConfig) and validates it. Catalog.from_file and PydanticAICatalog.from_file are removed; read the file yourself with json.loads. The LiteLLM handler's default config path changes from catalog.yaml to llm-catalog.json (JSON only). The api-on-non-openai config error is gone (adapters reject unsupported surfaces at use time), and gateway apiKeyEnvVarName is now optional.

### Features

* adopt the ai-sdk-catalog 0.5.0 config contract ([f8762fb](https://github.com/sincekmori/llm-catalog/commit/f8762fb7431b866f6f2bdd4147fe75610b4a245c))

## [0.2.0](https://github.com/sincekmori/llm-catalog/compare/llm-catalog-core-v0.1.0...llm-catalog-core-v0.2.0) (2026-06-28)


### Features

* config-driven Pydantic AI and LiteLLM behind your own LLM gateway ([14a07c4](https://github.com/sincekmori/llm-catalog/commit/14a07c416ac9fea19d8ec4f467186d954391e483))


### Bug Fixes

* mark packages OS-independent; set per-package release components ([7270924](https://github.com/sincekmori/llm-catalog/commit/7270924c849e01f1308c0f46c4872b25c370ee50))

## 0.1.0 (2026-06-28)


### Features

* config-driven Pydantic AI and LiteLLM behind your own LLM gateway ([14a07c4](https://github.com/sincekmori/llm-catalog/commit/14a07c416ac9fea19d8ec4f467186d954391e483))
