"""``Evaluation`` is the one base class of a recipe's ``evaluation``: ``accepts(scores)`` decides on a version.

The activation rules of a weight recipe and the publication policies of a harness recipe are evaluations. A class
that subclasses ``Evaluation`` alone runs in both kinds of recipe.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import pytest

from reef.core.activation import MadeArtifact
from reef.core.evaluation import (
    EVALUATION_SIDES,
    Evaluation,
    EvaluationResult,
    RolloutScore,
    RolloutScores,
    UpdateCandidate,
    VersionScores,
)
from reef.evaluation import AlwaysActivate, EvaluatedActivation, NeverActivate
from reef.evaluation.activation import EvaluationActivation
from reef.evaluation.harness import (
    ComparePolicy,
    EvaluationPolicy,
    FloorPolicy,
    HarnessCandidateEvaluator,
    NoEvaluationPolicy,
    policy_name_of,
)
from reef.recipe.harness import HarnessEvolutionRecipe


def scores(*values: float) -> RolloutScores:
    return RolloutScores.by_task(
        [f"task-{index}" for index in range(len(values))], [RolloutScore.scored(value) for value in values]
    )


class EveryVersion(Evaluation):
    """Accept every version, without scores."""

    sides = ()

    def accepts(self, scores: VersionScores) -> bool:
        return True


class HalfOrMore(Evaluation):
    """Accept a version whose mean score is at least a half."""

    def accepts(self, scores: VersionScores) -> bool:
        return scores.mean_score is not None and scores.mean_score >= 0.5


class BetterMean(Evaluation):
    """Accept a version whose mean score is above the mean of the version that it would replace."""

    sides = EVALUATION_SIDES

    def accepts(self, scores: VersionScores) -> bool:
        mine, theirs = scores.mean_score, scores.current_mean_score
        return mine is not None and theirs is not None and mine > theirs


class ScoresOnRequest:
    """Stands in for the harness evaluator: each side that a policy asks for gets its fixed scores."""

    def __init__(self, candidate: RolloutScores, current: RolloutScores) -> None:
        self.by_side = {"candidate": candidate, "current": current}
        self.asked: list[tuple[str, ...]] = []

    def evaluate(self, candidate: UpdateCandidate, *, sides: Sequence[str] = EVALUATION_SIDES) -> EvaluationResult:
        self.asked.append(tuple(sides))
        metrics: dict[str, Any] = {f"{side}_scores": self.by_side[side].to_json() for side in sides}
        return EvaluationResult("fixed", "1", {**metrics, "evaluation_sides": list(sides)})


def policy_of(evaluation: Evaluation, evaluator: ScoresOnRequest) -> EvaluationPolicy:
    return EvaluationPolicy(cast(HarnessCandidateEvaluator, evaluator), evaluation)


@pytest.mark.unit
def test_every_class_that_reef_has_is_an_evaluation_and_decides_by_accepts() -> None:
    high, low = scores(1.0, 0.5), scores(0.0, 0.5)
    # The rules of a weight recipe.
    assert (AlwaysActivate.sides, NeverActivate.sides, EvaluatedActivation.sides) == ((), (), ("candidate",))
    assert AlwaysActivate().accepts(VersionScores()) and not NeverActivate().accepts(VersionScores())
    assert EvaluatedActivation(0.7).accepts(VersionScores(high)) and not EvaluatedActivation(0.8).accepts(
        VersionScores(high)
    )
    # The policies of a harness recipe. A policy needs its evaluator only to run the tasks, not to decide.
    assert (NoEvaluationPolicy.sides, FloorPolicy.sides, ComparePolicy.sides) == ((), ("candidate",), EVALUATION_SIDES)
    nothing = cast(HarnessCandidateEvaluator, None)
    assert NoEvaluationPolicy().accepts(VersionScores())
    assert FloorPolicy(nothing, floor_score=0.5).accepts(VersionScores(high))
    assert not FloorPolicy(nothing, floor_score=0.5).accepts(VersionScores(low))
    assert ComparePolicy(nothing).accepts(VersionScores(high, low))
    assert not ComparePolicy(nothing).accepts(VersionScores(low, high))


@pytest.mark.unit
def test_the_sides_of_a_class_are_a_start_of_candidate_then_current() -> None:
    with pytest.raises(TypeError, match=r"OnlyCurrent\.sides is \(\), \('candidate',\) or"):

        class OnlyCurrent(Evaluation):
            sides = ("current",)

            def accepts(self, scores: VersionScores) -> bool:
                return True


@pytest.mark.unit
def test_one_evaluation_class_decides_for_a_weight_recipe() -> None:
    weights = MadeArtifact("weights")
    # Without sides: the class decides when training makes the version, and no evaluation is needed.
    at_once = EvaluationActivation(EveryVersion())
    assert not at_once.reads_scores() and at_once.activates(weights)
    # With the candidate's scores: the version waits for its evaluation.
    gated = EvaluationActivation(HalfOrMore())
    assert gated.reads_scores() and not gated.activates(weights)
    assert gated.accepts(VersionScores(scores(1.0, 0.0))) and not gated.accepts(VersionScores(scores(0.0)))


@pytest.mark.unit
def test_the_same_evaluation_class_decides_for_a_harness_recipe() -> None:
    candidate = UpdateCandidate("candidate-1")
    high, low = scores(1.0, 0.5), scores(0.0, 0.5)

    # Without sides, no task runs, and the tree is kept.
    evaluator = ScoresOnRequest(low, high)
    kept = policy_of(EveryVersion(), evaluator).evaluate_and_decide(candidate)
    assert (kept.selected, kept.policy, evaluator.asked) == (True, "none", [])

    # The job runs exactly the sides that the class names, and the class decides from their scores.
    evaluator = ScoresOnRequest(high, low)
    decision = policy_of(HalfOrMore(), evaluator).evaluate_and_decide(candidate)
    assert (decision.selected, decision.policy, evaluator.asked) == (True, "floor", [("candidate",)])
    assert (decision.reason, decision.metrics) == (
        "HalfOrMore accepted the candidate",
        {"evaluation_class": "HalfOrMore"},
    )
    evaluator = ScoresOnRequest(high, low)
    decision = policy_of(BetterMean(), evaluator).evaluate_and_decide(candidate)
    assert (decision.selected, decision.policy, evaluator.asked) == (True, "compare", [EVALUATION_SIDES])
    refused = policy_of(BetterMean(), ScoresOnRequest(low, high)).evaluate_and_decide(candidate)
    assert (refused.selected, refused.reason) == (False, "BetterMean did not accept the candidate")

    # A class that reads scores keeps nothing when no task was scored.
    unscored = policy_of(HalfOrMore(), evaluator).decide(candidate, EvaluationResult("fixed", "1", {}))
    assert (unscored.selected, unscored.reason) == (False, "no evaluation task was scored")


@pytest.mark.unit
def test_a_harness_recipe_takes_its_policy_name_from_the_sides_of_its_evaluation() -> None:
    assert [policy_name_of(each) for each in (EveryVersion, HalfOrMore, BetterMean)] == ["none", "floor", "compare"]
    assert policy_name_of(FloorPolicy) == "floor"

    class GatedRecipe(HarnessEvolutionRecipe):
        evaluation = HalfOrMore

    assert GatedRecipe.section_defaults["evolution"]["evaluation"] == {"policy": "floor"}
    with pytest.raises(TypeError, match=r"Broken\.evaluation is an Evaluation class"):
        type("Broken", (HarnessEvolutionRecipe,), {"evaluation": "compare"})
