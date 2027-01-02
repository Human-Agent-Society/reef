"""How one harness run is scored, and what Reef keeps of a scored run.

The objects of a harness job hold its :class:`TaskScorer` (``JobObjects.scorer``).
:class:`VerifierRewardScorer` scores a Harbor task directory by its verifier's
reward. :class:`ScoredRun` is one run as the evaluation keeps it, and
:class:`FailureObservation` is why a run failed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from reef.core.plugins import ConfiguredPlugin
from reef.core.tasks.harbor import primary_reward
from reef.execution.executor.requirements import ExecutionRequirements
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.runs.run import TaskResult
from reef.protocol.base import ReefError, finite_float
from reef.protocol.evaluation.scores import RolloutScore

#: The stage of a run that passed its time limit (``FailureObservation``).
TIMEOUT_STAGE = "timeout"
#: The stage of a run that left a log or files that Reef cannot read.
OUTPUT_STAGE = "output"


class TaskScorer(ConfiguredPlugin, ABC):
    """Base class for scoring one harness-evolution run.

    Implement:
        ``score`` — given a task name and its run result, return a
        float score. Higher is better; non-finite values raise.
    A model-based judge also overrides ``score_with_models``, which receives
    the job's model bindings. ``score`` stays abstract, so a judge
    implements it too, for example to raise because it needs the bindings.
    """

    @abstractmethod
    def score(self, task: str, result: TaskResult) -> float:
        """Score one run result for a task."""

    def execution_requirements(self) -> ExecutionRequirements:
        """Override when scoring loads a local GPU model or needs cluster placement.

        API calls do not request local GPUs. GPU scorers must initialize their
        model lazily in the allocated worker, not while the scorer is built.
        """
        return ExecutionRequirements()

    def score_with_models(self, task: str, result: TaskResult, models: ModelBindings) -> float:
        """The score that the evaluation records for one run: ``score(task, result)`` unless a judge overrides
        it to call ``models``, the job's bindings."""
        return self.score(task, result)


class VerifierFailedError(ReefError):
    """The verifier of a task directory run gave no reward that can score the run.

    Values: the text says why: the verifier wrote no reward, or a reward that is not a finite number.
    Purpose: :func:`verifier_reward` raises it. The evaluation's runner catches it and keeps the run as failed,
    with no score, so that a fault of the verifier does not count as a score of 0 for the tree.
    """


def verifier_reward(task: str, result: TaskResult) -> float:
    """The Harbor verifier's reward for a task directory run; :class:`VerifierRewardScorer` scores with it.

    A task directory run's trajectory holds one ``verifier`` row with the task it ran and the rewards
    its verifier wrote (``reef.harness.harbor.agent`` writes it, and so may an adapter's own runner);
    Harbor's primary reward is the ``reward`` entry, else the sole entry. A run that exited nonzero without a row
    scores 0: the run stopped before its verifier. A failed row, a row with no reward, and a reward that is not a
    finite number raise :class:`VerifierFailedError`: the verifier ran and gave no score. A row for another task,
    several rewards without a ``reward`` entry, or no row after a run that exited with 0 is a ``ValueError``.
    """
    rows = [event for event in result.trajectory if event.get("type") == "verifier"]
    if not rows and result.exit_code:
        return 0.0
    if len(rows) != 1:
        raise ValueError(f"expected one verifier record for {task!r}, found {len(rows)}")
    row = rows[0]
    if row.get("task") != task:
        raise ValueError(f"the verifier record names {row.get('task')!r}, not {task!r}")
    rewards = row.get("rewards")
    reward = primary_reward(rewards) if isinstance(rewards, Mapping) else row.get("reward")
    if isinstance(rewards, Mapping) and len(rewards) > 1 and "reward" not in rewards:
        raise ValueError(f"the verifier for {task!r} wrote {sorted(rewards)} and no 'reward' entry")
    if row.get("failed") or reward is None:
        detail = f": {row['error']}" if row.get("error") else ""
        raise VerifierFailedError(f"the verifier for {task!r} wrote no reward{detail}")
    score = finite_float(reward)
    if score is None:
        raise VerifierFailedError(f"the verifier reward for {task!r} must be a finite number, not {reward!r}")
    return score


class VerifierRewardScorer(TaskScorer):
    """Score a run by its Harbor verifier's reward (:func:`verifier_reward`), for tasks that are task directories."""

    def score(self, task: str, result: TaskResult) -> float:
        return verifier_reward(task, result)


@dataclass(frozen=True)
class FailureObservation:
    """Why one run failed, as the evaluation saw it.

    Values: ``task`` is the task the run completed; ``stage`` names where it
    failed (``launch``, ``timeout``, ``output``, ``trajectory``, ``residue``, ``trial``, ``verifier``,
    ``graph``, ``loop`` or ``exit``); ``cause`` is the error text.
    Purpose: the evaluation makes one per failed run; the history keeps
    it with the run's record.
    """

    task: str
    stage: str
    cause: str

    def to_dict(self) -> dict[str, str]:
        return {"task": self.task, "stage": self.stage, "cause": self.cause}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FailureObservation:
        return cls(task=str(value["task"]), stage=str(value["stage"]), cause=str(value["cause"]))


@dataclass(frozen=True)
class ScoredRun:
    """One run as the evaluation keeps it: its run score, why it failed, and what the trajectory showed.

    Values: ``score`` is a ``RolloutScore``. It is failed when the run
    could not launch, its trial never ran, its trajectory could not be read
    or its verifier gave no reward (``VerifierFailedError``): the environment,
    not the tree, decided it. It is 0 when the tree gave no
    answer: it passed the time limit, it left output that Reef cannot read, an error ended its turn, or ``forbid_residue`` refused the files it
    left. ``failure`` says why in each of these cases, and is also set for a
    scored run that exited nonzero (stage ``exit``). ``residue`` ≥ 0 counts files the
    run left outside the cleanup whitelist. ``agents`` sums the work of
    each agent; ``path`` is the root's stage path and end reason, ``None``
    when no trajectory was read. ``reply`` is the final assistant text, the
    reply a text grader reads, ``None`` when the trajectory holds none.
    ``transcript_read`` says whether a session log was found.
    ``record_archive`` is the kept record of a remote worker, as a gzip tar.
    Purpose: an evaluation worker makes one per run; the evaluator
    stores it in the history and reads its scores.
    """

    def __post_init__(self) -> None:
        if not isinstance(self.score, RolloutScore):
            raise TypeError("ScoredRun.score must be a RolloutScore")
        if self.score.is_failed and self.failure is None:
            raise ValueError("a failed ScoredRun must say why it failed")

    score: RolloutScore
    failure: FailureObservation | None
    residue: int = 0
    agents: dict[str, dict[str, int]] = field(default_factory=dict)
    path: dict[str, Any] | None = None
    reply: str | None = None
    transcript_read: bool = True
    record_archive: bytes | None = field(default=None, repr=False)


__all__ = [
    "OUTPUT_STAGE",
    "TIMEOUT_STAGE",
    "FailureObservation",
    "ScoredRun",
    "TaskScorer",
    "VerifierFailedError",
    "VerifierRewardScorer",
    "verifier_reward",
]
