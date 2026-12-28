# Copyright 2026 Shinsuke Mori
# SPDX-License-Identifier: Apache-2.0
"""A model whose config states no ``cost`` gets the sheet the price table has.

Assertions compare against the committed table itself, and name the models by
it, so a price refresh never breaks them: nobody reads a refresh before it is
merged.
"""

from typing import Any

from llm_catalog.core import MODEL_COSTS, Catalog, ModelCost

CLAUDE = next(iter(MODEL_COSTS["anthropic"]))
GPT = next(iter(MODEL_COSTS["openai"]))


def _cost(providers: dict[str, Any], key: str) -> dict[str, float] | None:
    cost = Catalog({"providers": providers}).describe(key).cost
    return None if cost is None else cost.as_dict()


def test_a_model_gets_its_vendors_sheet() -> None:
    assert (
        _cost({"anthropic": {}}, f"anthropic:{CLAUDE}")
        == MODEL_COSTS["anthropic"][CLAUDE]
    )


def test_the_vendor_is_the_stated_one_not_the_providers_name() -> None:
    assert (
        _cost({"proxy": {"vendor": "openai"}}, f"proxy:{GPT}")
        == MODEL_COSTS["openai"][GPT]
    )


def test_the_sheet_is_looked_up_by_the_id_the_sdk_is_given() -> None:
    providers = {"openai": {"models": {"fast": {"as": GPT}}}}
    assert _cost(providers, "openai:fast") == MODEL_COSTS["openai"][GPT]


def test_a_cost_in_the_config_wins() -> None:
    providers = {"anthropic": {"models": {CLAUDE: {"cost": {"input": 1, "output": 2}}}}}
    assert _cost(providers, f"anthropic:{CLAUDE}") == {"input": 1.0, "output": 2.0}


def test_a_model_the_table_does_not_list_has_no_cost() -> None:
    assert _cost({"anthropic": {}}, "anthropic:claude-imaginary-9") is None
    assert _cost({"local": {}}, f"local:{GPT}") is None


def test_a_model_on_a_gateway_gets_its_routes_vendors_sheet(
    config_dict: dict[str, Any],
) -> None:
    config_dict["providers"]["examplegw"]["models"][CLAUDE] = {"route": "anthropic"}
    cost = Catalog(config_dict).describe(f"examplegw:{CLAUDE}").cost
    assert cost is not None
    assert cost.as_dict() == MODEL_COSTS["anthropic"][CLAUDE]


def test_every_sheet_of_the_table_is_a_price_sheet() -> None:
    assert MODEL_COSTS
    for sheets in MODEL_COSTS.values():
        assert sheets
        for sheet in sheets.values():
            assert sheet == ModelCost.model_validate(sheet).as_dict()
