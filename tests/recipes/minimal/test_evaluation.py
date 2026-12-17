"""An evaluation class of one's own, tested without a server: build the scores that Reef gives the class, and call
``accepts``. The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) shows this module."""

from dataclasses import dataclass

import pytest

from reef.control.recipe import RecipeConfigError, WeightTrainingRecipe
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation import RolloutScore
from reef.protocol.evaluation.scores import RolloutScores
from reef.protocol.evaluation.selection import Evaluation, VersionScores


class PassingVersions(Evaluation):
    """Accept a new version when its mean score on the evaluation tasks is at least a half."""

    # The decision reads the scores of the new version. Reef runs the evaluation tasks with it first.
    sides = ("candidate",)

    def accepts(self, scores: VersionScores) -> bool:
        return scores.mean_score is not None and scores.mean_score >= 0.5


@pytest.mark.unit
def test_a_version_serves_when_its_mean_score_is_at_least_a_half():
    # Two evaluation tasks with two runs each: the scores are given task by task.
    tasks = ["add", "subtract"]
    three_of_four = [RolloutScore.scored(value) for value in (1.0, 0.0, 1.0, 1.0)]
    one_of_four = [RolloutScore.scored(value) for value in (0.0, 0.0, 1.0, 0.0)]
    assert PassingVersions().accepts(VersionScores(candidate=RolloutScores.by_task(tasks, three_of_four)))
    assert not PassingVersions().accepts(VersionScores(candidate=RolloutScores.by_task(tasks, one_of_four)))
    # A run that the sandbox could not run has no score. When no run has a score, the mean is None.
    no_run = [RolloutScore.failed()] * 4
    assert not PassingVersions().accepts(VersionScores(candidate=RolloutScores.by_task(tasks, no_run)))


@pytest.mark.unit
def test_a_rule_that_needs_config_is_not_a_recipe_s_evaluation_class():
    @dataclass(frozen=True, kw_only=True)
    class EvaluatedRecipe(WeightTrainingRecipe):
        name: str = "evaluated"
        algorithm = "sft"
        # EvaluatedActivation needs min_mean_score: name it in the recipe file's activation section instead.
        evaluation = EvaluatedActivation

    with pytest.raises(RecipeConfigError, match="which needs config"):
        EvaluatedRecipe()
