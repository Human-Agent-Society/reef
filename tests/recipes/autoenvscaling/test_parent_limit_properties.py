"""A generated variant gets the same time as the seed it is meant to improve on."""

import tomllib

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from recipes.beta.autoenvscaling.recipe.src import admission


# Fixes: 25e10f9d2
@pytest.mark.unit
@example(1200, 60)
@given(st.integers(1, 7200), st.integers(1, 3600))
def test_variants_inherit_both_seed_deadlines(agent: int, verifier: int) -> None:
    parent = {"agent": {"timeout_sec": agent}, "verifier": {"timeout_sec": verifier}}
    for depth in range(3):
        parent = tomllib.loads(admission.task_toml(parent, {"depth": str(depth)}))
        assert parent["agent"]["timeout_sec"] == agent
        assert parent["verifier"]["timeout_sec"] == verifier


@pytest.mark.unit
@given(st.integers(1, 128), st.integers(1, 1024))
def test_variant_preserves_old_harbor_resource_names(memory, storage) -> None:
    from harbor.models.task.config import EnvironmentConfig

    limits = {"memory": f"{memory}G", "storage": f"{storage}G"}
    child = tomllib.loads(admission.task_toml({"environment": limits}, {}))
    environment = EnvironmentConfig.model_validate(child["environment"])
    assert (environment.memory_mb, environment.storage_mb) == (1024 * memory, 1024 * storage)
