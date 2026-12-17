"""The policy of a rollout, the request for one rollout, and the runner of rollouts.

A policy is a harness (``PolicyHarness``) and a model (``PolicyModel``). A ``RolloutRequest`` names one task under
a policy, and a ``RolloutRunner`` runs one rollout for each request. ``PolicyEvaluation`` holds a policy with the
scores of its rollouts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.core.evaluation.scores import RolloutScore, RolloutScores, mean_score
from reef.protocol.evaluation import ARTIFACT_KINDS, ArtifactKind, PolicyHarness, PolicyModel


@dataclass(frozen=True)
class PolicyEvaluation:
    """One evaluation of a policy: the policy, and the score of each of its rollouts.

    Values: ``harness`` and ``model`` are the policy that every rollout ran. ``scores`` holds the score of each
    rollout, by task, in run order. ``mean_score`` is ``mean_score(scores.rollouts())``.
    Purpose: an evaluation of an artifact gives it; ``to_json`` and ``from_json`` keep it with the evaluation.
    """

    harness: PolicyHarness
    model: PolicyModel
    scores: RolloutScores

    def __post_init__(self) -> None:
        if not isinstance(self.harness, PolicyHarness) or not isinstance(self.model, PolicyModel):
            raise TypeError("a policy evaluation holds a PolicyHarness and a PolicyModel")
        if not isinstance(self.scores, RolloutScores):
            raise TypeError("a policy evaluation holds RolloutScores")

    @property
    def mean_score(self) -> float | None:
        return mean_score(self.scores.rollouts())

    def to_json(self) -> dict[str, Any]:
        return {"harness": self.harness.to_json(), "model": self.model.to_json(), "scores": self.scores.to_json()}

    @classmethod
    def from_json(cls, value: object) -> PolicyEvaluation:
        """The evaluation that ``to_json`` gave; raise ``ValueError`` for any other value."""
        if not isinstance(value, Mapping) or set(value) != {"harness", "model", "scores"}:
            raise ValueError("a policy evaluation is an object of harness, model and scores")
        return cls(
            PolicyHarness.from_json(value["harness"]),
            PolicyModel.from_json(value["model"]),
            RolloutScores.from_json(value["scores"]),
        )


@dataclass(frozen=True)
class RolloutRequest:
    """One rollout to run: a task, under a harness and a model.

    Values: ``harness`` and ``model`` are the policy of the rollout. ``task`` is a non-empty task: a task prompt,
    or the path of a Harbor task directory. ``record_dir`` is None, or a directory that does not exist yet, where
    the runner keeps the rollout's trajectory.
    Purpose: a caller gives requests to ``RolloutRunner.run_rollouts``, which runs one rollout for each.
    """

    harness: PolicyHarness
    model: PolicyModel
    task: str
    record_dir: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.harness, PolicyHarness) or not isinstance(self.model, PolicyModel):
            raise TypeError("a rollout request holds a PolicyHarness and a PolicyModel")
        if not isinstance(self.task, str) or not self.task:
            raise ValueError("a rollout request names a non-empty task")
        if self.record_dir is not None and not isinstance(self.record_dir, Path):
            raise TypeError("a rollout request's record_dir is None or a Path")


class RolloutRunner[RolloutT](ABC):
    """Runs rollouts in one environment: one rollout for each ``RolloutRequest``.

    Values: an implementation holds what all its rollouts share, such as the environment and the model endpoint.
    ``RolloutT`` is the result of one rollout, with its trajectory. The Harbor agent runner
    (``TaskRolloutRunner``) and the harness tree runner (``HarnessTaskEvaluator``) implement it.
    Purpose: a harness evaluation, a checkpoint evaluation and training on tasks run their rollouts through it.
    To run a task ``count`` times, a caller repeats its request ``count`` times.
    """

    @abstractmethod
    def run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutT]:
        """Run one rollout of each request, and give one rollout per request, in request order.

        Raise ``ValueError`` before any rollout runs when a request names a harness, a model or a record
        directory that this runner cannot use.
        """

    @abstractmethod
    def rollout_score(self, rollout: RolloutT) -> RolloutScore:
        """The score of one rollout that ``run_rollouts`` gave."""


__all__ = [
    "ARTIFACT_KINDS",
    "ArtifactKind",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "RolloutRequest",
    "RolloutRunner",
]
