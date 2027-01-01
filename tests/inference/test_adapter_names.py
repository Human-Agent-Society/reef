"""The engine-side naming contract for scenario-owned adapter revisions."""

from __future__ import annotations

from itertools import product

import pytest

from reef.inference.residency import adapter_name, parse_adapter_name


def test_adapter_name_is_lossless_and_scenario_qualified() -> None:
    scenarios = ("a", "b", "a.b", "team/math v2", "模型", "🚀")
    revisions = ("v1", "b.v1", "sha:abc.1")
    names = set()
    for scenario, revision in product(scenarios, revisions):
        name = adapter_name(scenario, revision)
        assert name.startswith("reef-adapter-") and name.endswith("." + revision)
        assert parse_adapter_name(name) == (scenario, revision)
        assert name not in names
        names.add(name)


def test_adapter_name_requires_a_scenario_and_a_runtime_load_id() -> None:
    with pytest.raises(ValueError, match="scenario"):
        adapter_name("", "v1")
    with pytest.raises(ValueError, match="runtime_load_id"):
        adapter_name("a", "")


@pytest.mark.parametrize("name", ["lora-1", "reef-adapter-", "reef-adapter-YQ", "reef-adapter-.v1"])
def test_parse_adapter_name_rejects_names_reef_never_minted(name: str) -> None:
    with pytest.raises(ValueError):
        parse_adapter_name(name)
