"""A recipe class carries an activation rule and an evaluation. These tests end with the recipe classes."""

from __future__ import annotations

import pytest

from reef.config.training import training_recipe_config
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.evaluation.activation import NeverActivate
from reef.protocol.evaluation.selection import Evaluation, VersionScores


@pytest.mark.unit
def test_the_recipe_carries_its_activation_rule_into_each_scenario() -> None:
    config = training_recipe_config(WeightTrainingRecipe, {}, model_path="/models/student")
    config["activation"] = {"module": "never"}
    config["pipeline"] = {"jobs": {"config": {"job_samples": 1}}}
    recipe = load_recipe(WeightTrainingRecipe, config, {})
    assert isinstance(recipe.activation_rule(), NeverActivate)


class HalfOrMore(Evaluation):
    """Accept a version whose mean score is at least a half."""

    def accepts(self, scores: VersionScores) -> bool:
        return scores.mean_score is not None and scores.mean_score >= 0.5


@pytest.mark.unit
def test_a_harness_recipe_takes_its_policy_name_from_the_sides_of_its_evaluation() -> None:
    class GatedRecipe(HarnessEvolutionRecipe):
        evaluation = HalfOrMore

    assert GatedRecipe.section_defaults["evolution"]["evaluation"] == {"policy": "floor"}
    with pytest.raises(TypeError, match=r"Broken\.evaluation is an Evaluation class"):
        type("Broken", (HarnessEvolutionRecipe,), {"evaluation": "compare"})
