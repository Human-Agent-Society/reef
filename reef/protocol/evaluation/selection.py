"""The contracts that decide whether Reef accepts a version.

``Evaluation`` is the base class of a recipe's ``evaluation``, and ``VersionScores`` holds the scores that it
decides from. A ``CandidateEvaluationPlugin`` measures an ``UpdateCandidate`` (``EvaluationResult``) and decides
whether Reef publishes it (``SelectionDecision``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from reef.protocol.evaluation.scores import PairedMeans, RolloutScores, mean_score


@dataclass(frozen=True)
class UpdateCandidate:
    """One update that has been produced but not selected for serving.

    ``candidate_id`` is the stable idempotency and audit key for the attempt.
    """

    candidate_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ValueError("candidate_id must be a non-empty string")


@dataclass(frozen=True)
class EvaluationResult:
    """Measurements produced by evaluating one candidate against the incumbent."""

    evaluator: str
    evaluator_version: str
    metrics: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.evaluator, str) or not self.evaluator:
            raise ValueError("evaluator must be a non-empty string")
        if not isinstance(self.evaluator_version, str) or not self.evaluator_version:
            raise ValueError("evaluator_version must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator": self.evaluator,
            "evaluator_version": self.evaluator_version,
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SelectionDecision:
    """The durable, explainable decision for one evaluated candidate."""

    selected: bool
    policy: str
    reason: str
    evaluation: EvaluationResult
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.selected, bool):
            raise ValueError("selected must be a boolean")
        if not isinstance(self.policy, str) or not self.policy:
            raise ValueError("policy must be a non-empty string")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("reason must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "policy": self.policy,
            "reason": self.reason,
            "evaluation": self.evaluation.to_dict(),
            "metrics": dict(self.metrics),
        }


#: The versions that an evaluation scores, in pairing order: the new version, and the version that it would
#: replace.
EVALUATION_SIDES: tuple[str, ...] = ("candidate", "current")


@dataclass(frozen=True)
class VersionScores:
    """The scores that an ``Evaluation`` decides from.

    Values: ``candidate`` holds the score of each evaluation run of the new version, or None when no task ran
    with it. ``current`` holds the scores of the version that the new one would replace, on the same tasks, or
    None when the evaluation did not run that version.
    Operations: ``mean_score`` and ``current_mean_score`` are ``mean_score`` of each side's rollouts: the score of
    one version, or None for a side that is None or has no scored run. The two means are no comparison: each side
    averages its own scored runs, so they can cover different tasks. ``paired_means()`` is the comparison:
    ``PairedMeans.of(candidate, current)``, or None when a side is None; ``ValueError`` when the sides do not run
    the same tasks the same number of times.
    Purpose: Reef makes it from an evaluation of a new version, and ``Evaluation.accepts`` reads it.
    """

    candidate: RolloutScores | None = None
    current: RolloutScores | None = None

    def __post_init__(self) -> None:
        for side in (self.candidate, self.current):
            if side is not None and not isinstance(side, RolloutScores):
                raise TypeError("the scores of a version are RolloutScores or None")

    @property
    def mean_score(self) -> float | None:
        return None if self.candidate is None else mean_score(self.candidate.rollouts())

    @property
    def current_mean_score(self) -> float | None:
        return None if self.current is None else mean_score(self.current.rollouts())

    def paired_means(self) -> PairedMeans | None:
        if self.candidate is None or self.current is None:
            return None
        return PairedMeans.of(self.candidate, self.current)


class Evaluation(ABC):
    """The base class of a recipe's ``evaluation``: decides whether Reef accepts a version that training made.

    Values: ``sides`` names the versions whose scores the decision reads, a start of ``EVALUATION_SIDES``.
    ``("candidate",)``, the default, is the new version. ``("candidate", "current")`` adds the version that the new
    one would replace, on the same tasks. ``()`` is a decision without scores: no evaluation task runs.
    Operations: ``accepts(scores)`` is true when Reef accepts the version. ``scores`` holds the sides that the
    class names, and the method decides from it alone.
    Purpose: a recipe names a subclass in its attribute ``evaluation``, and Reef builds the class without
    arguments. For a weight recipe, an accepted version serves; Reef scores the new version on the scenario's
    evaluation tasks (``artifact_evaluation``), and only the candidate side exists. For a harness recipe, an
    accepted tree is kept as a new version; the job scores the sides on the tasks of ``evolution.evaluation``.
    ``ActivationRule`` and the publication policies of ``reef.evaluation.harness`` are the subclasses that Reef has.
    """

    sides: ClassVar[tuple[str, ...]] = ("candidate",)

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        sides = cls.sides
        if not isinstance(sides, tuple) or sides != EVALUATION_SIDES[: len(sides)]:
            raise TypeError(f"{cls.__name__}.sides is (), ('candidate',) or ('candidate', 'current'), not {sides!r}")

    @abstractmethod
    def accepts(self, scores: VersionScores) -> bool:
        """Whether Reef accepts the version whose scores are ``scores``."""


class CandidateSelector(ABC):
    """Turn an evaluation result into a select-or-reject decision.

    Implementations inherit this contract explicitly. Evaluation and selection
    remain independent capabilities; a complete plugin implements both.
    """

    @abstractmethod
    def decide(self, candidate: UpdateCandidate, evaluation: EvaluationResult) -> SelectionDecision:
        """The decision on ``candidate``. It must carry ``evaluation``, the result that the method was given."""


class CandidateEvaluator(ABC):
    """Measure a candidate without deciding whether to publish it."""

    @abstractmethod
    def evaluate(self, candidate: UpdateCandidate) -> EvaluationResult:
        """The measurements of ``candidate``. Make the evaluation idempotent by ``candidate.candidate_id``: recovery
        can repeat an evaluation whose result no commit recorded."""


class CandidateEvaluationPlugin(CandidateEvaluator, CandidateSelector):
    """Measure a candidate and decide whether Reef publishes it.

    An exception from ``evaluate`` or ``decide`` publishes nothing. The activation rule, not the plugin, decides
    whether a published candidate serves.
    """

    def evaluate_and_decide(self, candidate: UpdateCandidate) -> SelectionDecision:
        """Evaluate ``candidate`` and decide on that evaluation.

        Raise ``ValueError`` when the decision does not carry the evaluation
        that ``evaluate`` returned, since Reef records the two together.
        """
        evaluation = self.evaluate(candidate)
        decision = self.decide(candidate, evaluation)
        if decision.evaluation is not evaluation:
            raise ValueError("candidate evaluator must retain the evaluation result supplied by Reef")
        return decision


__all__ = [
    "EVALUATION_SIDES",
    "CandidateEvaluationPlugin",
    "CandidateEvaluator",
    "CandidateSelector",
    "Evaluation",
    "EvaluationResult",
    "SelectionDecision",
    "UpdateCandidate",
    "VersionScores",
]
