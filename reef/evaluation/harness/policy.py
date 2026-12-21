"""The publication policies of harness evolution: how a candidate is evaluated, and when the job keeps it.

A kept candidate becomes a new artifact; the scenario's activation rule then
decides whether it serves. ``evolution.evaluation.policy`` names one policy:

``compare``
    Score the candidate and the head tree on the same (task, repeat) pairs.
    Both statistics drop pairs with a failed run. ``statistic: wins`` keeps
    the candidate when wins minus losses exceed ``min_margin``.
    ``statistic: mean`` keeps it when its mean exceeds the head's mean by
    more than ``min_margin`` over the remaining pairs. The head's scores
    usually come from the score cache. With ``min_scored_share``, the
    remaining pairs must be at least that share of all pairs.
``floor``
    Score the candidate alone; keep it when every task meets ``floor_score``,
    by ``check_floor``: a failed run does not fail its task, but a task
    whose runs all failed does not pass. With ``min_scored_share``, a task
    also needs that share of its runs to have a score.
``none``
    Run no task; keep every candidate that passed validation.

A recipe names its policy class in ``HarnessEvolutionRecipe.evaluation``: one of the three classes, or a subclass
that fixes a setting (``setting_defaults``) or decides in its own way (``decide``).
"""

from __future__ import annotations

import math
from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

from reef.core.evaluation.selection import (
    CandidateEvaluationPlugin,
    EvaluationResult,
    SelectionDecision,
    UpdateCandidate,
)
from reef.evaluation.harness.evaluator import HarnessCandidateEvaluator
from reef.protocol.evaluation.scores import PairedMeans, RolloutScores, pair_rollouts
from reef.protocol.evaluation.selection import EVALUATION_SIDES, Evaluation, VersionScores

#: The ``evolution.evaluation.policy`` names, and the ``statistic`` names of ``compare``.
POLICIES = ("compare", "floor", "none")
STATISTICS = ("wins", "mean")


@dataclass(frozen=True)
class ScoreComparison:
    """How a candidate's rollouts compare with the current snapshot's, pair by pair.

    Values: ``wins``, ``losses``, ``ties`` and ``dropped`` are non-negative ints, and their sum is the number of
    pairs. Purpose: ``compare_scores`` makes it; the ``compare`` policy reads it.
    """

    wins: int
    losses: int
    ties: int
    dropped: int

    def __post_init__(self) -> None:
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in self.counts()):
            raise ValueError("ScoreComparison counts are non-negative ints")

    def counts(self) -> tuple[int, int, int, int]:
        return self.wins, self.losses, self.ties, self.dropped


def compare_scores(candidate: RolloutScores, current: RolloutScores) -> ScoreComparison:
    """Compare two snapshots' rollouts pair by pair: the same task and the same run on each side.

    The rollouts of a pair rank by their values. A pair with a failed side is dropped: the environment, not
    either policy, decided it. ``ValueError`` when the two did not run the same tasks the same number of times.
    """
    wins = losses = ties = dropped = 0
    for mine, theirs in pair_rollouts(candidate, current):
        if mine.value is None or theirs.value is None:
            dropped += 1
        elif mine.value > theirs.value:
            wins += 1
        elif mine.value < theirs.value:
            losses += 1
        else:
            ties += 1
    return ScoreComparison(wins, losses, ties, dropped)


@dataclass(frozen=True)
class FloorCheck:
    """Which tasks of a candidate met a floor score.

    Values: ``passed`` and ``failed`` are non-negative ints whose sum is the number of tasks, and
    ``failed_rollouts`` is the non-negative number of rollouts that failed. Purpose: ``check_floor`` makes it;
    the ``floor`` policy reads it.
    """

    passed: int
    failed: int
    failed_rollouts: int

    def __post_init__(self) -> None:
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in self.counts()):
            raise ValueError("FloorCheck counts are non-negative ints")

    def counts(self) -> tuple[int, int, int]:
        return self.passed, self.failed, self.failed_rollouts


def check_floor(candidate: RolloutScores, floor_score: float, min_scored_share: float = 0.0) -> FloorCheck:
    """Check each task of ``candidate`` against ``floor_score``.

    A task passes when at least one of its rollouts did not fail, at least the share ``min_scored_share`` of its
    rollouts did not fail, and every such rollout is at least ``floor_score``. With the default share of 0, a failed
    rollout does not fail its task, but a task whose rollouts all failed does not pass.
    """
    passed = 0
    for _, scores in candidate.tasks:
        values = [score.value for score in scores if score.value is not None]
        enough = len(values) / len(scores) >= min_scored_share
        if values and enough and all(value >= floor_score for value in values):
            passed += 1
    return FloorCheck(passed, len(candidate.tasks) - passed, candidate.failed_count())


def scores_of(evaluation: EvaluationResult) -> VersionScores:
    """The scores that ``evaluation`` holds for each side: ``candidate_scores`` and ``current_scores`` of its
    metrics. A side that the evaluation did not run is None."""
    candidate = evaluation.metrics.get("candidate_scores")
    current = evaluation.metrics.get("current_scores")
    return VersionScores(
        None if not candidate else RolloutScores.from_json(candidate),
        None if not current else RolloutScores.from_json(current),
    )


def evaluation_of(scores: VersionScores) -> EvaluationResult:
    """An evaluation result that holds ``scores``, as ``decide`` of a policy reads them."""
    metrics: dict[str, Any] = {"evaluation_sides": []}
    for side, held in (("candidate", scores.candidate), ("current", scores.current)):
        if held is not None:
            metrics[f"{side}_scores"] = held.to_json()
            metrics["evaluation_sides"].append(side)
    return EvaluationResult(evaluator="scores", evaluator_version="1", metrics=metrics)


class PublicationPolicy(CandidateEvaluationPlugin, Evaluation, ABC):
    """The base of the publication policies of harness evolution: the ``Evaluation`` classes that Reef has for a
    harness recipe. A policy also runs the evaluation (``evaluate``) and records its decision (``decide``).

    Values: ``policy_name`` is the ``evolution.evaluation.policy`` name of the class, one of ``POLICIES``; a
    subclass of a built-in policy keeps its name, and the harness training component builds the subclass as it
    builds that policy. ``setting_defaults`` maps keys of the ``evolution.evaluation`` section to the values that a
    recipe with this class has unless the deployment sets them: for example ``{"statistic": "mean"}``.
    Operations: ``accepts(scores)``, the method of ``Evaluation``, is what ``decide`` selects for an evaluation
    that holds ``scores``.
    Purpose: ``HarnessEvolutionRecipe.evaluation`` names a subclass; the recipe reads the two values, and the
    harness training component builds the class for each scenario component (``build_policy``).
    """

    policy_name: ClassVar[str]
    setting_defaults: ClassVar[Mapping[str, Any]] = MappingProxyType({})

    def accepts(self, scores: VersionScores) -> bool:
        return self.decide(UpdateCandidate("scores"), evaluation_of(scores)).selected


class TaskScorePolicy(PublicationPolicy, ABC):
    """A publication policy that decides by the scores of evaluation runs.

    Values: ``evaluator`` scores the candidate; ``sides`` are the sides each
    evaluation scores, a non-empty subset of ``EVALUATION_SIDES`` in its order.
    Purpose: the harness training component builds one per job from
    ``evolution.evaluation``; the trainer calls ``evaluate`` and then
    ``decide`` on each job's candidate. ``decide`` reads each side's
    ``RolloutScores`` JSON, ``candidate_scores`` and ``current_scores``.
    """

    sides: ClassVar[tuple[str, ...]] = EVALUATION_SIDES

    def __init__(self, evaluator: HarnessCandidateEvaluator) -> None:
        self.evaluator = evaluator

    def evaluate(self, candidate: UpdateCandidate) -> EvaluationResult:
        return self.evaluator.evaluate(candidate, sides=self.sides)


class ComparePolicy(TaskScorePolicy):
    """Keep a candidate that scores better than the head tree on the same tasks.

    Values: ``statistic`` is one of ``STATISTICS``; ``min_margin`` ≥ 0 is
    the margin the candidate must exceed: in wins minus losses for ``wins``,
    in mean score for ``mean``. ``min_scored_share`` is a number from 0 to
    1: the least share of the pairs that must be complete; 0, the default,
    sets no limit.
    Operations: ``decide`` selects exactly when the evaluation has at least
    one complete pair, the complete pairs are at least the share
    ``min_scored_share`` of all pairs, and the statistic exceeds
    ``min_margin``. ``wins`` uses wins minus losses. ``mean`` uses the
    difference between the means of the two sides on the complete pairs and
    reports the paired and dropped counts.
    Contract: Reef applies ``min_scored_share`` only in this ``decide``. A
    subclass that overrides ``decide`` must apply it too.
    """

    policy_name = "compare"

    def __init__(
        self,
        evaluator: HarnessCandidateEvaluator,
        *,
        statistic: str = "wins",
        min_margin: float = 0.0,
        min_scored_share: float = 0.0,
    ):
        if statistic not in STATISTICS:
            raise ValueError(f"the compare statistic must be one of {', '.join(STATISTICS)}")
        if isinstance(min_margin, bool) or not math.isfinite(min_margin) or min_margin < 0:
            raise ValueError("min_margin must be a finite number of at least 0")
        if isinstance(min_scored_share, bool) or not 0 <= min_scored_share <= 1:
            raise ValueError("min_scored_share must be a number from 0 to 1")
        super().__init__(evaluator)
        self.statistic = statistic
        self.min_margin = float(min_margin)
        self.min_scored_share = float(min_scored_share)

    def too_few_pairs(self, complete: int, dropped: int) -> str | None:
        """The reason that ``complete`` of ``complete + dropped`` pairs are below ``min_scored_share``, else None.
        With no pair, there is no share to check: None."""
        pairs = complete + dropped
        if pairs == 0 or complete / pairs >= self.min_scored_share:
            return None
        return (
            f"Only {complete} of {pairs} rollout pairs have two scores, "
            f"below the required share of {self.min_scored_share:g}."
        )

    def decide(self, candidate: UpdateCandidate, evaluation: EvaluationResult) -> SelectionDecision:
        if not evaluation.metrics.get("candidate_scores"):
            counts = {"paired": 0, "dropped": 0} if self.statistic == "mean" else {}
            return SelectionDecision(False, "compare", "no evaluation task was scored", evaluation, counts)
        candidate_scores = RolloutScores.from_json(evaluation.metrics["candidate_scores"])
        current_scores = RolloutScores.from_json(evaluation.metrics["current_scores"])
        metrics: dict[str, Any] = {"statistic": self.statistic, "min_margin": self.min_margin}
        if self.statistic == "wins":
            comparison = compare_scores(candidate_scores, current_scores)
            wins, losses = comparison.wins, comparison.losses
            metrics.update({"wins": wins, "losses": losses, "ties": comparison.ties, "dropped": comparison.dropped})
            too_few = self.too_few_pairs(wins + losses + comparison.ties, comparison.dropped)
            if too_few is not None:
                return SelectionDecision(False, "compare", too_few, evaluation, metrics)
            selected = wins - losses > self.min_margin
            reason = (
                f"candidate won {wins} task pairings and lost {losses}"
                if selected
                else f"candidate did not exceed its {losses} losses with {wins} wins"
            )
            if comparison.dropped:
                reason += f"; {comparison.dropped} pairings with a failed run were dropped"
            return SelectionDecision(selected, "compare", reason, evaluation, metrics)
        means = PairedMeans.of(candidate_scores, current_scores)
        dropped = means.dropped
        metrics.update({"paired": means.paired, "dropped": dropped})
        difference = means.difference
        if difference is None:
            return SelectionDecision(
                False,
                "compare",
                f"No rollout pair has two scores. Dropped {dropped} pairs.",
                evaluation,
                metrics,
            )
        too_few = self.too_few_pairs(means.paired, dropped)
        if too_few is not None:
            return SelectionDecision(False, "compare", too_few, evaluation, metrics)
        candidate_mean, current_mean = means.candidate_mean, means.current_mean
        metrics.update({"candidate_mean": candidate_mean, "current_mean": current_mean})
        selected = difference > self.min_margin
        reason = f"candidate scored {candidate_mean:.4f} against {current_mean:.4f} over {means.paired} rollout pairs"
        if dropped:
            reason += f". Dropped {dropped} pairs."
        return SelectionDecision(selected, "compare", reason, evaluation, metrics)


class FloorPolicy(TaskScorePolicy):
    """Keep a candidate whose every task meets ``floor_score``; the head tree does not run.

    Values: ``floor_score`` is a positive finite number. ``min_scored_share``
    is a number from 0 to 1: the least share of a task's runs that must have
    a score; 0, the default, sets no limit.
    Operations: ``decide`` selects exactly when the evaluation scored at least
    one task and ``check_floor`` fails none: each task has a run that did
    not fail, at least the share ``min_scored_share`` of its runs did not
    fail, and every such run scores at least ``floor_score``.
    Contract: Reef applies ``min_scored_share`` only in this ``decide``. A
    subclass that overrides ``decide`` must apply it too.
    """

    policy_name = "floor"
    sides = ("candidate",)

    def __init__(
        self, evaluator: HarnessCandidateEvaluator, *, floor_score: float = 1.0, min_scored_share: float = 0.0
    ) -> None:
        if isinstance(floor_score, bool) or not math.isfinite(floor_score) or floor_score <= 0:
            raise ValueError("floor_score must be a positive number")
        if isinstance(min_scored_share, bool) or not 0 <= min_scored_share <= 1:
            raise ValueError("min_scored_share must be a number from 0 to 1")
        super().__init__(evaluator)
        self.floor_score = float(floor_score)
        self.min_scored_share = float(min_scored_share)

    def decide(self, candidate: UpdateCandidate, evaluation: EvaluationResult) -> SelectionDecision:
        if not evaluation.metrics.get("candidate_scores"):
            return SelectionDecision(
                False, "floor", "no evaluation task was scored", evaluation, {"floor_score": self.floor_score}
            )
        floor = check_floor(
            RolloutScores.from_json(evaluation.metrics["candidate_scores"]), self.floor_score, self.min_scored_share
        )
        tasks = floor.passed + floor.failed
        if floor.failed:
            reason = f"candidate missed the floor on {floor.failed} of {tasks} tasks"
        else:
            reason = f"candidate met the floor on all {tasks} tasks"
        return SelectionDecision(
            selected=not floor.failed,
            policy="floor",
            reason=reason,
            evaluation=evaluation,
            metrics={
                "passed": floor.passed,
                "failed": floor.failed,
                "failed_rollouts": floor.failed_rollouts,
                "floor_score": self.floor_score,
            },
        )


class NoEvaluationPolicy(PublicationPolicy):
    """Keep every candidate that passed validation, without running a run.

    Purpose: the harness training component builds it for ``policy: none``; its
    evaluation result holds no scores.
    """

    policy_name = "none"
    sides = ()

    def evaluate(self, candidate: UpdateCandidate) -> EvaluationResult:
        return EvaluationResult(evaluator="none", evaluator_version="1", metrics={"evaluation_sides": []})

    def decide(self, candidate: UpdateCandidate, evaluation: EvaluationResult) -> SelectionDecision:
        return SelectionDecision(True, "none", "the deployment keeps every valid candidate", evaluation)


#: The ``evolution.evaluation.policy`` name of each ``Evaluation.sides``: the policy that runs the same sides.
POLICY_OF_SIDES: Mapping[tuple[str, ...], str] = MappingProxyType(
    {(): "none", ("candidate",): "floor", EVALUATION_SIDES: "compare"}
)


def policy_name_of(evaluation: type[Evaluation]) -> str:
    """The ``evolution.evaluation.policy`` name of a recipe's evaluation class: its ``policy_name``, or for a
    class that is no publication policy the name of the policy that runs the sides of the class."""
    if issubclass(evaluation, PublicationPolicy):
        return evaluation.policy_name
    return POLICY_OF_SIDES[evaluation.sides]


class EvaluationPolicy(PublicationPolicy):
    """The publication policy of a harness recipe whose ``evaluation`` is an ``Evaluation`` that is no policy
    itself.

    Values: ``evaluator`` scores the candidate, and ``evaluation`` is the recipe's evaluation, built without
    arguments.
    Operations: ``evaluate`` runs the sides that the evaluation names, and no task for an evaluation without
    sides. ``decide`` selects exactly when ``evaluation.accepts`` is true for the scores of those sides; an
    evaluation that reads scores selects nothing when no task was scored.
    Purpose: the harness training component builds one for each job (``build_policy``).
    """

    def __init__(self, evaluator: HarnessCandidateEvaluator, evaluation: Evaluation) -> None:
        if not isinstance(evaluation, Evaluation):
            raise TypeError("EvaluationPolicy holds an Evaluation")
        self.evaluator = evaluator
        self.evaluation = evaluation
        self.policy = policy_name_of(type(evaluation))

    def evaluate(self, candidate: UpdateCandidate) -> EvaluationResult:
        if not self.evaluation.sides:
            return EvaluationResult(evaluator="none", evaluator_version="1", metrics={"evaluation_sides": []})
        return self.evaluator.evaluate(candidate, sides=self.evaluation.sides)

    def decide(self, candidate: UpdateCandidate, evaluation: EvaluationResult) -> SelectionDecision:
        name = type(self.evaluation).__name__
        metrics = {"evaluation_class": name}
        scores = scores_of(evaluation)
        if self.evaluation.sides and scores.candidate is None:
            return SelectionDecision(False, self.policy, "no evaluation task was scored", evaluation, metrics)
        accepted = self.evaluation.accepts(scores)
        reason = f"{name} accepted the candidate" if accepted else f"{name} did not accept the candidate"
        return SelectionDecision(accepted, self.policy, reason, evaluation, metrics)

    def accepts(self, scores: VersionScores) -> bool:
        return self.evaluation.accepts(scores)


#: The built-in policy class of each ``evolution.evaluation.policy`` name.
POLICY_CLASSES: Mapping[str, type[PublicationPolicy]] = MappingProxyType(
    {policy.policy_name: policy for policy in (ComparePolicy, FloorPolicy, NoEvaluationPolicy)}
)


__all__ = [
    "POLICIES",
    "POLICY_CLASSES",
    "POLICY_OF_SIDES",
    "STATISTICS",
    "ComparePolicy",
    "EvaluationPolicy",
    "FloorCheck",
    "FloorPolicy",
    "NoEvaluationPolicy",
    "PublicationPolicy",
    "ScoreComparison",
    "TaskScorePolicy",
    "check_floor",
    "compare_scores",
]
