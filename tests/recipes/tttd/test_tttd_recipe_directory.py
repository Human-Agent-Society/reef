"""The TTT-Discover recipe directory: what a round trains of one step's grid of reports, without a GPU.

The recipe's script chooses a step's comparison groups and registers them with Reef's generic ``ScoredRolloutSamples``.
These tests run the script as Reef runs a round, and check that its job holds the samples of the job that the recipe
file of the example makes (``recipes/tttd/examples/tttd/recipe.yaml``, ``TTTDRecipe``), on the same records: the same
rollouts, rewards and comparison sets. They also check that the recipe's grid is the example's.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.support.config_helpers import offline_pipeline
from tests.support.round_scripts import ServedReef, run_round

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.atif import trajectory_reward
from reef.testing import OfflinePipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
TTTD = REPO_ROOT / "recipes" / "tttd"
RECIPE = TTTD / "recipe"
EXAMPLE = TTTD / "examples" / "tttd"
#: A grid of three groups by three rollouts, for a small job.
GRID = {"groups_per_step": 3, "rollouts_per_group": 3}


def example_recipe() -> dict:
    return yaml.safe_load((EXAMPLE / "recipe.yaml").read_text())


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OfflinePipeline:
    """The example's recipe file of the TTT-Discover classes, on its deployment, with a grid of 3 by 3."""
    monkeypatch.setenv("TTTD_MAX_TOKENS_PER_GPU", "32768")
    recipe = example_recipe()
    recipe["recipe"]["samples"].update({"groups-per-step": 3, "rollouts-per-group": 3})
    recipe["recipe"]["jobs"]["job-samples"] = 9
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    return offline_pipeline(EXAMPLE / "serve.yaml", path)


@pytest.fixture
def reef(tmp_path: Path):
    served = ServedReef(tmp_path / "reef")
    try:
        yield served
    finally:
        served.close()


def comparison_sets(samples) -> set[frozenset[tuple[str, float]]]:
    """The comparison sets of ``samples``: each the replies and rewards of the samples of one group. Each reply names
    its rollout."""
    groups: dict[str | None, set[tuple[str, float]]] = {}
    for sample in samples:
        reply = sample.trajectory["steps"][-1]["message"]
        groups.setdefault(sample.group_id, set()).add((reply, trajectory_reward(sample)))
    return {frozenset(members) for members in groups.values()}


@pytest.mark.integration
def test_a_round_trains_the_comparison_sets_that_the_recipe_file_of_the_example_trains(
    reference, reef: ServedReef, tmp_path: Path
) -> None:
    # Groups 0 and 2 have different scores; group 1's rollouts all score 0.5, so neither job trains it.
    for group, scores in enumerate(((0.1, 0.9, 0.4), (0.5, 0.5, 0.5), (0.0, 0.0, 1.0))):
        for rollout, score in enumerate(scores):
            receipt = reference.call(
                [{"role": "user", "content": "Improve the bound."}], f"program {group}{rollout}", artifact_id="v1"
            )
            metadata = {"step": 0, "group": group, "rollout": rollout, **GRID}
            reference.report([receipt], score=score, metadata=metadata)
    job = reference.next_job()
    assert job is not None

    for record in reference.records.values():
        reef.dispatcher.records.accept_record(replace(record, scenario="s"))
    run_round(tmp_path, reef, "tttd", GRID)
    made = reef.wait_for_job()
    assert comparison_sets(made.samples) == comparison_sets(job.data.samples)
    assert len(comparison_sets(made.samples)) == 2


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_its_grid_is_the_example_s() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "tttd",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("tttd",)
    assert 'reef-client>=0.11"' in (RECIPE / "environment" / "Dockerfile").read_text()
    recipe = example_recipe()["recipe"]
    config = manifest.config
    assert (config["groups_per_step"], config["rollouts_per_group"]) == (
        recipe["samples"]["groups-per-step"],
        recipe["samples"]["rollouts-per-group"],
    )
    options = recipe["config"]["job-parameters"]["options"]
    assert config["groups_per_step"] * config["rollouts_per_group"] == int(options["global-batch-size"])
