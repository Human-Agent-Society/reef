"""The TTT-Discover recipe directory: what a round trains of one step's grid of reports, without a GPU.

The recipe's script chooses a step's comparison groups and registers the reports of each group as a comparison set.
These tests run the script as Reef runs a round, and check the rollouts, rewards and comparison sets of its job. They
also check the configs with which the examples run the recipe.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.support.records import inference, report
from tests.support.round_scripts import ServedReef, run_round

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.atif import trajectory_reward

REPO_ROOT = Path(__file__).resolve().parents[3]
TTTD = REPO_ROOT / "recipes" / "tttd"
RECIPE = TTTD / "recipe"
EXAMPLE = TTTD / "examples" / "tttd"
#: A grid of three groups by three rollouts, for a small job.
GRID = {"groups_per_step": 3, "rollouts_per_group": 3}


def comparison_sets(samples) -> set[frozenset[tuple[str, float]]]:
    """The comparison sets of ``samples``: each the replies and rewards of the samples of one group. Each reply names
    its rollout."""
    groups: dict[str | None, set[tuple[str, float]]] = {}
    for sample in samples:
        reply = sample.trajectory["steps"][-1]["message"]
        groups.setdefault(sample.group_id, set()).add((reply, trajectory_reward(sample)))
    return {frozenset(members) for members in groups.values()}


@pytest.mark.integration
def test_a_round_trains_the_groups_of_a_step_whose_rollouts_have_different_scores(
    reef: ServedReef, tmp_path: Path
) -> None:
    records = reef.dispatcher.records
    # Groups 0 and 2 have different scores; group 1's rollouts all score 0.5, so the job does not train it.
    for group, scores in enumerate(((0.1, 0.9, 0.4), (0.5, 0.5, 0.5), (0.0, 0.0, 1.0))):
        for rollout, score in enumerate(scores):
            name = f"{group}{rollout}"
            response = {"choices": [{"message": {"role": "assistant", "content": f"program {name}"}}]}
            messages = [{"role": "user", "content": "Improve the bound."}]
            records.accept_record(inference(f"i{name}", scenario="s", messages=messages, response=response))
            metadata = {"step": 0, "group": group, "rollout": rollout, **GRID}
            records.accept_record(report(f"r{name}", f"i{name}", scenario="s", score=score, metadata=metadata))

    run_round(tmp_path, reef, "tttd", GRID)

    assert comparison_sets(reef.wait_for_job().samples) == {
        frozenset({("program 00", 0.1), ("program 01", 0.9), ("program 02", 0.4)}),
        frozenset({("program 20", 0.0), ("program 21", 0.0), ("program 22", 1.0)}),
    }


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
    assert 'reef-client>=0.15"' in (RECIPE / "environment" / "Dockerfile").read_text()
    config = manifest.config
    example = json.loads((EXAMPLE / "config.json").read_text())
    grid = (example["groups_per_step"], example["rollouts_per_group"])
    assert (config["groups_per_step"], config["rollouts_per_group"]) == grid


@pytest.mark.unit
@pytest.mark.parametrize("example", ["tttd", "guidance_ttt"])
def test_an_example_trains_its_whole_grid_as_one_optimizer_step(example: str) -> None:
    config = json.loads((TTTD / "examples" / example / "config.json").read_text())
    options = config["job_parameters"]["options"]
    groups, rollouts = config["groups_per_step"], config["rollouts_per_group"]
    assert (options["rollout-batch-size"], options["n-samples-per-prompt"]) == (groups, rollouts)
    assert options["global-batch-size"] == groups * rollouts
