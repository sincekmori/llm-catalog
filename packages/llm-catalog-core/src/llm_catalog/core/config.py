# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""The catalog config: its shape, and the references in it that must lead somewhere.

This is the format of the TypeScript ``ai-sdk-catalog`` (0.15), read here by
the same rules, so that one JSON file drives both. A config holds
``providers``, each a place models are reached at, and ``roles``, the names an
app asks for a model by.

A provider's own fields (``vendor``, ``baseURL``, ``apiKey``, ``headers``,
``path``, ``methods``, ``query``, ``api``, ``options``) describe one place.
When several vendors' APIs live behind it (a gateway), each gets an entry
under ``routes``, which takes over the provider's fields and overrides the
ones it states. A model needs listing under ``models`` only to say something
about it.

Every object is strict: an unknown key fails validation instead of being
dropped. The camelCase keys of the file are accepted through aliases, and
Python code may build the models with snake_case names. Nothing here touches
the filesystem or the environment: ``{env:NAME}`` is filled in when a model is
resolved (see :mod:`llm_catalog.core.env`).

The one key this side adds is ``capabilities`` on a model. ``ai-sdk-catalog``
refuses unknown keys, so keep it out of a file shared with TypeScript. The one
rule that differs is that of a ``path`` without ``{method}``: a request's URL
ends with it here, and there the vendor's own path follows it.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

__all__ = [
    "CatalogConfig",
    "ModelCapabilities",
    "ModelCost",
    "ModelEntry",
    "ModelSettings",
    "Place",
    "Provider",
    "Role",
    "RoleTable",
    "Route",
    "config_json_schema",
    "layout_problem",
    "merge",
    "merge_configs",
    "places_of",
    "split_address",
]

# camelCase aliases must round-trip both ways (read camelCase from JSON, or build
# from snake_case in code), so every model uses this config.
_MODEL_CONFIG = ConfigDict(populate_by_name=True, extra="forbid")

_Text = Annotated[str, StringConstraints(min_length=1)]

# What the catalog itself hands to a vendor's SDK. `options` cannot restate it.
_OWN_SETTINGS = ("baseURL", "apiKey", "headers", "fetch")


def merge(base: Any, over: Any) -> Any:
    """Put one piece of config on top of another.

    Tables are merged key by key, and anything else is replaced by the later
    value. A later ``None`` says nothing, so it replaces nothing. This is the
    one rule for layering: files, a route over its provider, a model's
    settings over its provider's.
    """
    if over is None:
        return base
    if not isinstance(over, Mapping):
        return over
    merged: dict[str, Any] = dict(base) if isinstance(base, Mapping) else {}
    for key, value in over.items():
        merged[key] = merge(merged.get(key), value)
    return merged


def merge_configs(*configs: Mapping[str, Any]) -> dict[str, Any]:
    """Put configs on top of each other, the later ones winning (see :func:`merge`).

    The result is plain data, not validated yet: hand it to
    :class:`~llm_catalog.core.Catalog`.
    """
    merged: dict[str, Any] = {}
    for config in configs:
        merged = merge(merged, config)
    return merged


def split_address(address: str) -> tuple[str, str]:
    """Take an address apart: ``"provider:model"`` is split at its first ``:``.

    A model id may hold more (``"ollama:gemma4:e4b"``).
    """
    provider, _, model = address.partition(":")
    return provider, model


class ModelSettings(BaseModel):
    """Default call settings, in the AI SDK's names.

    They are defaults the adapters bake into the model they build, so anything
    set here can still be overridden per call. Every field is optional.
    """

    model_config = _MODEL_CONFIG

    max_output_tokens: int | None = Field(default=None, alias="maxOutputTokens", gt=0)
    temperature: float | None = None
    top_p: float | None = Field(default=None, alias="topP")
    top_k: int | None = Field(default=None, alias="topK")
    presence_penalty: float | None = Field(default=None, alias="presencePenalty")
    frequency_penalty: float | None = Field(default=None, alias="frequencyPenalty")
    stop_sequences: list[str] | None = Field(default=None, alias="stopSequences")
    seed: int | None = None
    # Options of one vendor's SDK in the TypeScript AI SDK, by vendor
    # (e.g. { "openai": { "reasoningEffort": "low" } }). Values must be JSON.
    provider_options: dict[str, dict[str, JsonValue]] | None = Field(
        default=None, alias="providerOptions"
    )

    def as_dict(self) -> dict[str, Any]:
        """Return the settings in their camelCase (file) form, unset fields dropped."""
        return self.model_dump(by_alias=True, exclude_none=True)


# A sane price: nonnegative, and bounded above the most expensive model ever
# listed on models.dev (a lone $600/1M legacy outlier), so a unit mix-up
# (per 1K, per token, cents) fails validation instead of silently inflating
# every estimate.
_Price = Annotated[float, Field(ge=0, le=1000)]


class ModelCost(BaseModel):
    """What one model run costs, in the billing buckets of models.dev.

    **USD per 1 million tokens**, one price per bucket. ``input`` prices the
    non-cached input; cache reads and writes are their own buckets, so with
    token counts kept in the same four buckets a run's cost is the sum of
    ``tokens[bucket] * cost[bucket] / 1e6``. The catalog never computes with
    it: it is read back through :meth:`~llm_catalog.core.Catalog.describe`.
    """

    model_config = _MODEL_CONFIG

    input: _Price | None = None
    output: _Price | None = None
    cache_read: _Price | None = Field(default=None, alias="cacheRead")
    cache_write: _Price | None = Field(default=None, alias="cacheWrite")

    def as_dict(self) -> dict[str, float]:
        """Return the prices in their camelCase (file) form, unset buckets dropped."""
        return self.model_dump(by_alias=True, exclude_none=True)


class ModelCapabilities(BaseModel):
    """How the adapters drive a model: the one key this side adds to the format.

    ``ai-sdk-catalog`` refuses unknown keys, so a config that sets
    ``capabilities`` no longer validates there. Keep it out of a shared file
    (the defaults below then apply) and use it in Python-only configs.
    """

    model_config = _MODEL_CONFIG

    structured_output: Literal["native", "tool", "prompted"] = Field(
        default="native", alias="structuredOutput"
    )
    multi_step_tools: bool = Field(default=True, alias="multiStepTools")
    grounding: list[str] = Field(default_factory=list)


class Route(BaseModel):
    """Where one vendor's API is, and how it is reached.

    In ``baseURL``, ``apiKey``, ``headers``, ``query`` and ``options``,
    ``{env:NAME}`` stands for a value looked up by name when a model is
    resolved.
    """

    model_config = _MODEL_CONFIG

    # Which vendor speaks to this place. Left out, it is the name of the table
    # these fields are in: the provider `openai` uses "openai".
    vendor: _Text | None = None
    # Left out, the vendor's own endpoint.
    base_url: _Text | None = Field(default=None, alias="baseURL")
    # Left out with a `baseURL`, the vendor gets an empty key; without one, the
    # vendor's SDK uses its own default (such as the OPENAI_API_KEY variable).
    api_key: _Text | None = Field(default=None, alias="apiKey")
    # Extra request headers. A header named here wins over the SDK's own.
    headers: dict[_Text, _Text] | None = None
    # The gateway's layout. All three need a `baseURL`; `methods` also needs
    # "{method}" in `path`.
    path: _Text | None = None
    methods: dict[_Text, _Text] | None = None
    query: dict[_Text, str] | None = None
    # Which of the vendor's APIs serves language models ("chat").
    api: _Text | None = None
    # Settings of the vendor's provider in the TypeScript AI SDK, passed on
    # there as they are. Read here, and handed to the adapters as data.
    options: dict[str, JsonValue] | None = None

    @field_validator("options")
    @classmethod
    def _options_restate_nothing(
        cls, options: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        restated = [key for key in options or {} if key in _OWN_SETTINGS]
        if restated:
            names = ", ".join(f'"{key}"' for key in restated)
            raise ValueError(f"{names} cannot be an option: it is a field of its own.")
        return options


class ModelEntry(BaseModel):
    """What the config says about one model.

    Listing a model is only needed to say something about it.
    """

    model_config = _MODEL_CONFIG

    # Which of the provider's routes serves it. Needed when there are several.
    route: _Text | None = None
    # The id the vendor's SDK is given, when the model goes by another name here.
    as_: _Text | None = Field(default=None, alias="as")
    # The name in the gateway's URL, when that differs. Needs a `path`.
    slug: _Text | None = None
    api: _Text | None = None
    # Merged over the provider's `settings`.
    settings: ModelSettings | None = None
    cost: ModelCost | None = None
    # Python-only; see ModelCapabilities.
    capabilities: ModelCapabilities | None = None


class Provider(Route):
    """A provider: one place models are reached at.

    Its own fields describe that place. When several vendors' APIs live behind
    it (a gateway), each gets an entry under ``routes``, which takes over the
    provider's fields and overrides the ones it states.
    """

    # Default call settings of every model of this provider.
    settings: ModelSettings | None = None
    routes: dict[_Text, Route] | None = None
    models: dict[_Text, ModelEntry] | None = None


# A model's address: "provider:model", split at the first ":" (a model id may
# contain more).
_ModelKey = Annotated[str, StringConstraints(pattern=r"^[^:]+:.")]
_ADDRESS = re.compile(r"^[^:]+:.")


def is_address(text: str) -> bool:
    """Whether a text has the form of an address, ``"provider:model"``."""
    return _ADDRESS.match(text) is not None


class RoleTable(BaseModel):
    """A role spelled out: its model, and the default call settings of that use."""

    model_config = _MODEL_CONFIG

    model: _ModelKey
    # They go on top of the provider's and the model's.
    settings: ModelSettings | None = None


# A role: the model one use of the app gets. It is the model's address, or a
# table that names the model and holds settings of its own.
Role = _ModelKey | RoleTable


def spelled_out(role: Role) -> RoleTable:
    """Return a role as a table, whichever way it was written."""
    return RoleTable(model=role) if isinstance(role, str) else role


def layout_problem(path: str | None, methods: Mapping[str, str] | None) -> str | None:
    """Say what is wrong with a gateway's layout, or ``None`` when it is fine."""
    path = path or ""
    stray = re.search(r"\{(?!(?:model|method)\})[^{}]*\}", path)
    if stray is not None:
        return (
            f'Unknown placeholder "{stray.group(0)}" in path "{path}": only '
            '"{model}" and "{method}" are filled in.'
        )
    if methods is not None and "{method}" not in path:
        return f'"methods" renames the "{{method}}" of the path, but "{path}" has none.'
    return None


@dataclass(frozen=True)
class Place:
    """One place a config reaches a vendor at.

    A provider, or each route of a provider that has routes.
    """

    # Where it is written: ("providers", "acme"), or
    # ("providers", "acme", "routes", "openai").
    path: tuple[str, ...]
    provider: str
    # The route's name. None when the provider itself is the place.
    route: str | None
    # The vendor that speaks to it: what it states, else the route's name,
    # else the provider's.
    vendor: str
    # Its fields, with the provider's own filled in under a route's.
    fields: Route


def _own_fields(provider: Provider) -> dict[str, Any]:
    """Return the fields of a provider that describe one place, in file form."""
    return provider.model_dump(
        by_alias=True, exclude_none=True, exclude={"settings", "routes", "models"}
    )


def _routes_of(provider: Provider) -> dict[str, Route]:
    """Return each route of a provider as a whole place."""
    own = _own_fields(provider)
    return {
        name: Route.model_validate(
            merge(own, stated.model_dump(by_alias=True, exclude_none=True))
        )
        for name, stated in (provider.routes or {}).items()
    }


def places_of(config: "CatalogConfig") -> list[Place]:
    """Return the places a config describes, in the order it writes them."""
    places: list[Place] = []
    for provider_id, provider in config.providers.items():
        routes = _routes_of(provider)
        if not routes:
            fields = Route.model_validate(_own_fields(provider))
            places.append(
                Place(
                    path=("providers", provider_id),
                    provider=provider_id,
                    route=None,
                    vendor=fields.vendor or provider_id,
                    fields=fields,
                )
            )
        places.extend(
            Place(
                path=("providers", provider_id, "routes", name),
                provider=provider_id,
                route=name,
                vendor=fields.vendor or name,
                fields=fields,
            )
            for name, fields in routes.items()
        )
    return places


@dataclass(frozen=True)
class Served:
    """What an address leads to: the provider, and the route that serves the model."""

    provider_id: str
    model_id: str
    provider: Provider
    # The route's name under `routes`; None when the provider itself is the route.
    route: str | None
    fields: Route
    # What the config says about the model, when it lists it.
    model: ModelEntry | None


def _route_of(
    provider_id: str, provider: Provider, model_id: str
) -> tuple[str | None, Route, ModelEntry | None] | str:
    """Find the route that serves a model of a provider.

    When the config does not say (an unknown route, or several routes and no
    ``route`` on the model), the result is the reason instead, as a sentence.
    """
    routes = _routes_of(provider)
    model = (provider.models or {}).get(model_id)
    names = list(routes)
    name = (model.route if model is not None else None) or (
        names[0] if len(names) == 1 else None
    )
    if name is None:
        if len(names) > 1:
            return (
                f'Provider "{provider_id}": several routes could serve '
                f'"{model_id}": list it under "models" with its "route" '
                f"({', '.join(names)})."
            )
        return None, Route.model_validate(_own_fields(provider)), model
    place = routes.get(name)
    if place is None:
        return (
            f'Provider "{provider_id}": "{model_id}" names the route "{name}", '
            'which is not under "routes".'
        )
    return name, place, model


def follow(providers: Mapping[str, Provider], key: str) -> Served | str:
    """Follow an address to the provider and the route that serves the model.

    When it leads nowhere, the result is the reason instead, as a sentence.
    """
    provider_id, model_id = split_address(key)
    provider = providers.get(provider_id)
    if provider is None:
        return f'No provider "{provider_id}" for "{key}".'
    found = _route_of(provider_id, provider, model_id)
    if isinstance(found, str):
        return found
    name, fields, model = found
    return Served(
        provider_id=provider_id,
        model_id=model_id,
        provider=provider,
        route=name,
        fields=fields,
        model=model,
    )


def listed_models(config: "CatalogConfig") -> list[str]:
    """Return the addresses of the models a config lists under ``models``."""
    return [
        f"{provider_id}:{model_id}"
        for provider_id, provider in config.providers.items()
        for model_id in provider.models or {}
    ]


def named_models(config: "CatalogConfig") -> list[str]:
    """Return the addresses of the models a config names.

    The ones listed under ``models``, then the ones only a role points at.
    """
    pointed_at = [spelled_out(role).model for role in (config.roles or {}).values()]
    return list(dict.fromkeys([*listed_models(config), *pointed_at]))


class CatalogConfig(BaseModel):
    """A config: which providers there are, and which model each role uses.

    The shape is checked by the fields; what reaches from one part to another
    (a role to its provider, a model to its route) by the validator below.
    Every complaint is collected before raising, each with where it is.
    """

    model_config = _MODEL_CONFIG

    # A pointer to the JSON Schema, for editors. Ignored here.
    schema_: str | None = Field(default=None, alias="$schema")
    providers: dict[_Text, Provider]
    # The names the app asks for, each pointing at a model.
    roles: dict[_Text, Role] | None = None

    @model_validator(mode="after")
    def _check_references(self) -> "CatalogConfig":
        issues: list[str] = []

        def report(path: tuple[str, ...], message: str) -> None:
            issues.append(f"{'.'.join(path)}: {message}")

        def named(path: tuple[str, ...], name: str) -> None:
            # ":" separates provider and model in an address, so no name holds one.
            if ":" in name:
                report((*path, name), 'A name must not contain ":".')

        def placed(path: tuple[str, ...], fields: Route) -> None:
            stated = [
                key
                for key, value in (
                    ("path", fields.path),
                    ("methods", fields.methods),
                    ("query", fields.query),
                )
                if value is not None
            ]
            if fields.base_url is None and stated:
                names = ", ".join(f'"{key}"' for key in stated)
                report(path, f'{names} describe a gateway, so a "baseURL" is needed.')
                return
            problem = layout_problem(fields.path, fields.methods)
            if problem is not None:
                report(path, problem)

        for provider_id, provider in self.providers.items():
            named(("providers",), provider_id)
            for name in provider.routes or {}:
                named(("providers", provider_id, "routes"), name)
            for model_id in provider.models or {}:
                found = _route_of(provider_id, provider, model_id)
                at = ("providers", provider_id, "models", model_id)
                if isinstance(found, str):
                    report(at, found)
                elif (
                    found[2] is not None
                    and found[2].slug is not None
                    and found[1].path is None
                ):
                    report(
                        at,
                        '"slug" is the model\'s name in a "path", but its route '
                        "has none.",
                    )
        for place in places_of(self):
            placed(place.path, place.fields)

        # A mistake is reported once, where it is written: a role answers for
        # an address that leads nowhere, and a model the config lists answers
        # for itself above.
        listed = set(listed_models(self))
        for name, role in (self.roles or {}).items():
            named(("roles",), name)
            key = spelled_out(role).model
            if key not in listed:
                found_role = follow(self.providers, key)
                if isinstance(found_role, str):
                    at_role = (
                        ("roles", name)
                        if isinstance(role, str)
                        else (
                            "roles",
                            name,
                            "model",
                        )
                    )
                    report(at_role, found_role)

        if issues:
            raise ValueError("\n".join(issues))
        return self


def config_json_schema() -> dict[str, Any]:
    """Return the config's JSON Schema in its camelCase (file) form.

    This is what ships as ``schema.json`` in this package: point a config's
    ``"$schema"`` at that file for editor validation and autocompletion.
    Regenerate the shipped copy with ``scripts/generate_schema.py`` after
    changing the models here; a test fails if it drifts.
    """
    schema = CatalogConfig.model_json_schema(by_alias=True)
    # Declare the dialect first, like any hand-written schema would.
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}


def format_validation_error(exc: ValidationError) -> str:
    """Render a Pydantic error as a readable list, one complaint a line."""
    lines: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        if loc:
            lines.append(f"  {loc}: {msg}")
        else:
            # The cross-reference check reports its complaints as lines of
            # their own, each with where it is.
            lines.extend(f"  {line}" for line in msg.splitlines())
    return "\n".join([f"Invalid catalog config ({len(lines)} issue(s)):", *lines])
