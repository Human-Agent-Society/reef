"""``ServingConfig``: a scenario's serving fields by component, changed field by field (RFC #1097)."""

from __future__ import annotations

import math
from itertools import product

import pytest

from reef.core.serving_config import ServingConfig


@pytest.mark.property
def test_updates_match_applying_individual_overrides_in_any_order():
    initial = {"weights": {"temperature": 0.6, "min_replicas": 1}, "harness": {"turns": 3}}
    original = ServingConfig(initial)
    for temperature, top_p, turns in product((None, 0, 0.8), (None, 0.9), (None, 5)):
        updates = {"weights": {"temperature": temperature, "top_p": top_p}, "harness": {"turns": turns}}
        expected = {"weights": {"min_replicas": 1}}
        for component, values in updates.items():
            for key, value in values.items():
                if value is not None:
                    expected.setdefault(component, {})[key] = value
        changed = original.updated(updates)
        assert changed.to_json() == expected
        assert changed.component("weights") == expected["weights"]
        assert changed.component("unknown") == {}
        assert ServingConfig.from_json(expected) == changed
        assert changed.updated(updates) == changed
        for order in (updates, reversed(updates)):
            partial = original
            for component in order:
                partial = partial.updated({component: updates[component]})
            assert partial == changed
        assert original.to_json() == initial


@pytest.mark.property
@pytest.mark.parametrize(
    "overrides",
    [
        {"weights": {}},
        {"weights": {"temperature": None}},
        {"": {"temperature": 0.6}},
        {"weights": {"temperature": math.inf}},
        {"weights": {"stop": [object()]}},
        {"weights": "fast"},
    ],
)
def test_a_config_holds_only_non_empty_overrides_of_finite_json_values(overrides):
    with pytest.raises(ValueError):
        ServingConfig(overrides)
    with pytest.raises(ValueError):
        ServingConfig.from_json(overrides)


@pytest.mark.property
@pytest.mark.parametrize(
    "update",
    ["fast", {"weights": "fast"}, {"weights": {"": 1}}, {"weights": {"t": math.nan}}, {"weights": {"t": 10**400}}],
)
def test_a_malformed_update_is_refused(update):
    with pytest.raises(ValueError):
        ServingConfig().updated(update)
    config = ServingConfig({"weights": {"top_p": 0.5}})
    with pytest.raises(ValueError):
        config.updated(update)
    assert config.to_json() == {"weights": {"top_p": 0.5}}
