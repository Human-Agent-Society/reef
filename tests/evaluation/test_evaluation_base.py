"""``Evaluation`` is the one base class of a recipe's ``evaluation``: ``accepts(scores)`` decides on a version.

The activation rules of a weight recipe and the publication policies of a harness recipe are evaluations. A class
that subclasses ``Evaluation`` alone runs in both kinds of recipe.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from typing import Any, cast

import pytest

from reef.core.evaluation.selection import EvaluationResult, UpdateCandidate
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate
from reef.evaluation.harness.evaluator import HarnessCandidateEvaluator
from reef.evaluation.harness.policy import (
    ComparePolicy,
    EvaluationPolicy,
    FloorPolicy,
    NoEvaluationPolicy,
    policy_name_of,
)
from reef.protocol.evaluation.scores import PairedMeans, RolloutScore, RolloutScores
from reef.protocol.evaluation.selection import EVALUATION_SIDES, Evaluation, VersionScores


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
    """Accept a tree whose mean score is above the current tree's, on the runs that both scored."""

    sides = EVALUATION_SIDES

    def accepts(self, scores: VersionScores) -> bool:
        means = scores.paired_means()
        return means is not None and means.difference is not None and means.difference > 0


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


@pytest.mark.property
def test_the_sides_of_a_class_are_a_start_of_candidate_then_current() -> None:
    for length in range(4):
        for sides in product(("candidate", "current"), repeat=length):
            if sides in ((), ("candidate",), EVALUATION_SIDES):
                continue
            with pytest.raises(TypeError, match="sides"):
                type("InvalidOrder", (Evaluation,), {"sides": sides})
    with pytest.raises(TypeError, match=r"OnlyCurrent\.sides is \(\), \('candidate',\) or"):

        class OnlyCurrent(Evaluation):
            sides = ("current",)

            def accepts(self, scores: VersionScores) -> bool:
                return True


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


def one_task(*values: float | None) -> RolloutScores:
    return RolloutScores.by_task(["task"], [RolloutScore(value) for value in values])


@pytest.mark.property
def test_mean_comparisons_use_only_complete_pairs_but_each_side_keeps_its_own_mean() -> None:
    # Vary each score independently. Failed runs can change the sign of a comparison if paired incorrectly.
    for values in product((None, 0.0, 1.0), repeat=6):
        candidate, current = values[:3], values[3:]
        proposed, baseline = one_task(*candidate), one_task(*current)
        versions = VersionScores(proposed, baseline)
        pairs = [(a, b) for a, b in zip(candidate, current, strict=True) if a is not None and b is not None]
        count = len(pairs)
        left = sum(a for a, _ in pairs)
        right = sum(b for _, b in pairs)
        assert versions.paired_means() == PairedMeans(
            left / count if count else None, right / count if count else None, paired=count, dropped=3 - count
        ), values
        for side, mean in ((candidate, versions.mean_score), (current, versions.current_mean_score)):
            scored = [score for score in side if score is not None]
            assert mean == (sum(scored) / len(scored) if scored else None), side

        evaluator = ScoresOnRequest(proposed, baseline)
        harness = cast(HarnessCandidateEvaluator, evaluator)
        unrestricted = ComparePolicy(harness, statistic="mean")
        assert BetterMean().accepts(versions) == unrestricted.accepts(versions) == (left > right), values
        # The harness also checks the share of complete pairs. Exactly two of three is sufficient.
        policy = ComparePolicy(harness, statistic="mean", min_scored_share=2 / 3)
        decision = policy.evaluate_and_decide(UpdateCandidate("candidate-1"))
        assert evaluator.asked == [EVALUATION_SIDES]
        assert decision.selected == (count >= 2 and left > right), values
        assert (decision.metrics["paired"], decision.metrics["dropped"]) == (count, 3 - count)
        if count >= 2:
            assert decision.metrics["candidate_mean"] == left / count
            assert decision.metrics["current_mean"] == right / count


@pytest.mark.property
def test_a_missing_side_and_unequal_repeat_counts_have_no_comparison() -> None:
    # A side that did not run has no comparison; sides that do not pair raise.
    for left, right in product(range(1, 6), repeat=2):
        candidate = one_task(*([1.0] * left))
        assert VersionScores(candidate).paired_means() is None
        if left != right:
            with pytest.raises(ValueError, match="same tasks the same number of times"):
                VersionScores(candidate, one_task(*([0.0] * right))).paired_means()


@pytest.mark.property
def test_paired_means_hold_finite_means_exactly_when_a_pair_is_complete() -> None:
    for paired, left, right in product((0, 1, 2), (None, 0.5), (None, 0.5)):
        if (left is None) != (paired == 0) or (right is None) != (paired == 0):
            with pytest.raises(ValueError):
                PairedMeans(left, right, paired=paired, dropped=1)
    with pytest.raises(ValueError, match="without a complete pair are None"):
        PairedMeans(0.5, None, paired=0, dropped=1)
    with pytest.raises(ValueError, match="finite numbers"):
        PairedMeans(0.5, None, paired=1, dropped=0)
    with pytest.raises(ValueError, match="integer from 0"):
        PairedMeans(None, None, paired=-1, dropped=0)


@pytest.mark.property
def test_the_policy_name_of_an_evaluation_class_follows_its_sides() -> None:
    assert [policy_name_of(each) for each in (EveryVersion, HalfOrMore, BetterMean)] == ["none", "floor", "compare"]
    for builtin, recipe in (
        (NoEvaluationPolicy, EveryVersion),
        (FloorPolicy, HalfOrMore),
        (ComparePolicy, BetterMean),
    ):
        assert policy_name_of(builtin) == policy_name_of(recipe)
        assert policy_name_of(type("CustomPolicy", (recipe,), {})) == policy_name_of(recipe)
