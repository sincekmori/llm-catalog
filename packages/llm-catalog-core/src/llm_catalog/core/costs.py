# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""The models.dev price sheets that ship with this package.

A model whose config states no ``cost`` gets the sheet for its vendor and the
id the vendor's SDK is given. The match is exact: the vendor is looked up by
the name models.dev gives it, and the id as the vendor spells it. A model the
table does not list has no cost. A ``cost`` in the config always wins.
"""

import json
from importlib import resources

from .config import ModelCost

__all__ = ["MODEL_COSTS", "default_cost"]

# vendor -> model id -> price sheet (USD per 1M tokens, in the camelCase
# buckets of :class:`ModelCost`): the language models of nine vendors, each
# vendor's newest first.
#
# ``costs.json`` is a copy of ``packages/catalog/src/costs.json`` in
# sincekmori/ai-sdk-utils, which snapshots it from models.dev. Both libraries
# ship the same file, so nothing here reads models.dev and the file is never
# edited by hand: the weekly workflow replaces it (``refresh-costs.yml``).
MODEL_COSTS: dict[str, dict[str, dict[str, float]]] = json.loads(
    resources.files(__package__).joinpath("costs.json").read_text("utf-8")
)


def default_cost(vendor: str, sdk_id: str) -> ModelCost | None:
    """Return the price sheet the table has for a vendor's model, if any."""
    sheet = MODEL_COSTS.get(vendor, {}).get(sdk_id)
    return None if sheet is None else ModelCost.model_validate(sheet)
