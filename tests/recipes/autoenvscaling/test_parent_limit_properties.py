"""A generated variant gets the same time as the seed it is meant to improve on."""

import tomllib

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from recipes.beta.autoenvscaling.recipe.src import admission


# Fixes: 25e10f9d2
@pytest.mark.property
@example(1200, 60, {"cpus": 4, "memory_mb": 512})
@given(
    st.integers(1, 7200),
    st.integers(1, 3600),
    st.dictionaries(st.sampled_from(["cpus", "memory_mb", "storage_mb", "gpus"]), st.integers(1, 8192)),
)
def test_variants_inherit_both_seed_deadlines(agent: int, verifier: int, limits: dict[str, int]) -> None:
    parent = {"environment": limits, "agent": {"timeout_sec": agent}, "verifier": {"timeout_sec": verifier}}
    for depth in range(3):
        parent = tomllib.loads(admission.task_toml(parent, {"depth": str(depth)}))
        assert parent["agent"]["timeout_sec"] == agent
        assert parent["verifier"]["timeout_sec"] == verifier
        assert parent["metadata"] == {"depth": str(depth)}
        machine = parent["environment"]
        assert {key: machine[key] for key in ("cpus", "memory_mb", "storage_mb", "gpus") if key in machine} == limits


@pytest.mark.property
@given(st.integers(1, 128), st.integers(1, 1024))
def test_legacy_harbor_resource_units_do_not_compound_over_successive_generations(memory, storage) -> None:
    from harbor.models.task.config import EnvironmentConfig

    limits = {"memory": f"{memory}G", "storage": f"{storage}G"}
    parent = {"environment": limits}
    for generation in range(4):
        parent = tomllib.loads(admission.task_toml(parent, {"generation": str(generation)}))
        environment = EnvironmentConfig.model_validate(parent["environment"])
        assert (environment.memory_mb, environment.storage_mb) == (1024 * memory, 1024 * storage)
        assert parent["metadata"] == {"generation": str(generation)}
        assert parent["environment"]["network_mode"] == "no-network"
