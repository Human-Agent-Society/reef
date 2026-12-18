"""The OPSD example: its recipe file names rounds that process each round's attempts with the hint operator and
train them with the ``opsd`` algorithm. No model and no platform."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.control.recipe.rounds import RoundsSettings
from reef.deploy.scenario_cli import read_recipe_file
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.opsd import OpsdAlgorithm, OpsdSettings

RECIPE_FILE = Path(__file__).resolve().parents[3] / "recipes" / "opsd" / "examples" / "rounds" / "recipe.yaml"


@pytest.mark.unit
def test_the_recipe_file_names_on_policy_rounds_with_the_hint_operator_and_the_opsd_algorithm() -> None:
    recipe = read_recipe_file(RECIPE_FILE).recipe
    named = recipe["recipes"]["opsd"]
    assert named["entrypoint"] == "reef.control.recipe.rounds:Rounds.run"
    assert recipe["run_policy"]["entrypoints"] == ["opsd"]
    assert set(recipe["run_policy"]["kinds"]) == {"evaluate", "process", "train"}

    rounds = RoundsSettings.from_config(named["config"])
    # Each round trains its own attempts from the artifact that made them.
    assert (rounds.rollout_with, rounds.data_policy, rounds.score) == ("newest", "this_round", None)
    assert [step["operator"] for step in rounds.process["steps"]] == ["hint"]

    parameters = rounds.parameters
    assert parameters is not None and parameters["objective"] == "opsd"
    assert isinstance(resolve_objective(parameters["objective"]), OpsdAlgorithm)
    options = {name.replace("-", "_"): value for name, value in parameters["algorithm_options"].items()}
    assert OpsdSettings(**options) == OpsdSettings(
        anchor_weight=0.1, success_reward_threshold=1.0, teacher_update_rate=0.01
    )
