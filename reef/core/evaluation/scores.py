"""The score of one rollout, the scores of an evaluation's rollouts, and their means.

``RolloutScore`` is the score of one rollout, or its failure. ``RolloutScores`` holds the scores of an evaluation
by task. ``PairedMeans`` compares two versions over the rollout pairs that both versions scored.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.values import require_integer


#: The JSON value of a failed rollout's score (``RolloutScore.to_json``).
FAILED = "failed"


#: The cause of a rollout that ended with no score, when Reef names none: any other failure.
OTHER_FAILURE_CAUSE = "harness_error"


#: The causes of a rollout that ended with no score (RFC #1632). A reader takes a name outside this list as
#: ``OTHER_FAILURE_CAUSE``, so that the list can grow.
ROLLOUT_FAILURE_CAUSES = (
    "provider_credit",
    "provider_access",
    "provider_throttled",
    "provider_unavailable",
    "invalid_answer",
    "sandbox_capacity",
    "sandbox_start_failed",
    "sandbox_lost",
    "verifier_failed",
    "storage_unavailable",
    "worker_lost",
    OTHER_FAILURE_CAUSE,
)


#: The failure cause of a trial that ended with no score, by the class name of the Harbor error that ended it. Each
#: other name has ``OTHER_FAILURE_CAUSE``. The evaluation worker and the reader of a rollout's result both use it.
TRIAL_EXCEPTION_CAUSES = {
    "VerifierTimeoutError": "verifier_failed",
    "RewardFileNotFoundError": "verifier_failed",
    "SandboxBuildFailedError": "sandbox_start_failed",
    "EnvironmentStartTimeoutError": "sandbox_start_failed",
}


@dataclass(frozen=True)
class RolloutScore:
    """The score of one rollout: one run of a task under one policy in one environment.

    Values: ``value`` is a finite number when the rollout ran: the scorer's value, or 0 when the policy gave no
    answer. ``value`` is None when the rollout failed: the environment could not run it, so the policy did not
    cause the result. Purpose: a rollout runner makes it; publication policies and sample assembly read it
    through ``RolloutScores``.
    """

    value: float | None

    def __post_init__(self) -> None:
        value = self.value
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("a rollout score is a finite number, or None for a failed rollout")
        object.__setattr__(self, "value", float(value))

    @classmethod
    def scored(cls, value: float) -> RolloutScore:
        """The score of a rollout that ran; ``ValueError`` unless ``value`` is a finite number."""
        if value is None:
            raise ValueError("a scored rollout has a finite value")
        return cls(value)

    @classmethod
    def failed(cls) -> RolloutScore:
        return cls(None)

    @property
    def is_failed(self) -> bool:
        return self.value is None

    def to_json(self) -> float | str:
        """The value, or ``FAILED`` for a failed rollout."""
        return FAILED if self.value is None else self.value

    @classmethod
    def from_json(cls, value: object) -> RolloutScore:
        """Read ``to_json``'s value; ``ValueError`` for another value."""
        if value == FAILED:
            return cls.failed()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"a rollout score is a number or {FAILED!r}, not {value!r}")
        return cls.scored(value)


@dataclass(frozen=True)
class RolloutScores:
    """The scores of an evaluation's rollouts, by task.

    Values: ``tasks`` is a non-empty tuple of ``(task, scores)`` pairs, in run order. ``task`` is a non-empty
    string; a task may appear more than once. ``scores`` is a non-empty tuple of ``RolloutScore`` values, one
    for each run of the task, and every task has the same number of them (``count``). Purpose: an evaluation
    gives it; a publication policy reads it, such as ``compare_scores``, ``PairedMeans`` and ``check_floor``.
    """

    tasks: tuple[tuple[str, tuple[RolloutScore, ...]], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.tasks, tuple) or not self.tasks:
            raise ValueError("RolloutScores holds one or more tasks")
        counts = set()
        for entry in self.tasks:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("RolloutScores.tasks holds (task, scores) pairs")
            task, scores = entry
            if not isinstance(task, str) or not task:
                raise ValueError("a RolloutScores task is a non-empty string")
            if not isinstance(scores, tuple) or not scores or not all(isinstance(s, RolloutScore) for s in scores):
                raise TypeError("a RolloutScores task has a non-empty tuple of RolloutScore values")
            counts.add(len(scores))
        if len(counts) != 1:
            raise ValueError("every task of a RolloutScores has the same number of rollouts")

    @classmethod
    def by_task(cls, tasks: Sequence[str], scores: Sequence[RolloutScore]) -> RolloutScores:
        """The scores of ``scores``, given task by task: the first ``len(scores) // len(tasks)`` belong to the first
        task, and so on. ``ValueError`` when ``scores`` does not divide evenly."""
        if not tasks or len(scores) % len(tasks):
            raise ValueError("the rollout scores divide evenly among one or more tasks")
        count = len(scores) // len(tasks)
        return cls(
            tuple((task, tuple(scores[index * count : (index + 1) * count])) for index, task in enumerate(tasks))
        )

    @property
    def count(self) -> int:
        """The rollouts of each task."""
        return len(self.tasks[0][1])

    def rollouts(self) -> tuple[RolloutScore, ...]:
        """Every rollout's score, task by task, in run order."""
        return tuple(score for _, scores in self.tasks for score in scores)

    def failed_count(self) -> int:
        """The rollouts that failed."""
        return sum(score.is_failed for score in self.rollouts())

    def scored_share(self) -> float:
        """The share of the rollouts that have a score: a number from 0 to 1."""
        rollouts = self.rollouts()
        return (len(rollouts) - self.failed_count()) / len(rollouts)

    def to_json(self) -> list[dict[str, Any]]:
        """The value as JSON: ``[{"task": ..., "scores": [...]}, ...]``; ``from_json`` reads it back."""
        return [{"task": task, "scores": [score.to_json() for score in scores]} for task, scores in self.tasks]

    @classmethod
    def from_json(cls, value: object) -> RolloutScores:
        """Read ``to_json``'s value; ``ValueError`` for another value."""
        if not isinstance(value, list):
            raise ValueError("rollout scores are a list of tasks")
        tasks = []
        for entry in value:
            if (
                not isinstance(entry, Mapping)
                or set(entry) != {"task", "scores"}
                or not isinstance(entry["scores"], list)
            ):
                raise ValueError("each task of rollout scores is an object of task and scores")
            tasks.append((entry["task"], tuple(RolloutScore.from_json(score) for score in entry["scores"])))
        return cls(tuple(tasks))


def mean_score(scores: Iterable[RolloutScore]) -> float | None:
    """The mean of the rollouts that did not fail; None when every rollout failed."""
    values = [score.value for score in scores if score.value is not None]
    return math.fsum(values) / len(values) if values else None


def pair_rollouts(candidate: RolloutScores, current: RolloutScores) -> Iterator[tuple[RolloutScore, RolloutScore]]:
    """Pair each candidate rollout with the current rollout for the same task and repeat.

    Raise ``ValueError`` if the task order or repeat count differs.
    """
    if [task for task, _ in candidate.tasks] != [
        task for task, _ in current.tasks
    ] or candidate.count != current.count:
        raise ValueError("compared artifacts run the same tasks the same number of times")
    return zip(candidate.rollouts(), current.rollouts(), strict=True)


@dataclass(frozen=True)
class PairedMeans:
    """The mean scores of two versions over the rollout pairs that both versions scored.

    Values: ``paired`` and ``dropped`` are non-negative ints. ``paired`` counts the complete pairs: the pairs of
    ``pair_rollouts`` in which neither rollout failed. ``dropped`` counts the other pairs. ``candidate_mean`` and
    ``current_mean`` are the means of each side's scores on the complete pairs: finite numbers when ``paired`` is
    positive, and both None when it is 0.
    Operations: ``of(candidate, current)`` is the value for two ``RolloutScores``; ``ValueError`` when
    ``pair_rollouts`` cannot pair them. ``difference`` is ``candidate_mean - current_mean``, or None when ``paired``
    is 0.
    Purpose: the one mean comparison of two versions. ``VersionScores.paired_means`` and the ``compare`` policy
    with ``statistic: mean`` make it, and an ``Evaluation`` reads it. Each side's mean over its own scored rollouts
    (``mean_score``) is no comparison, because the two sides can cover different tasks.
    """

    candidate_mean: float | None
    current_mean: float | None
    paired: int
    dropped: int

    def __post_init__(self) -> None:
        for count in (self.paired, self.dropped):
            require_integer(count, "a paired count", minimum=0)
        means = (self.candidate_mean, self.current_mean)
        if self.paired == 0:
            if means != (None, None):
                raise ValueError("paired means without a complete pair are None")
        elif any(
            isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(mean) for mean in means
        ):
            raise ValueError("paired means over complete pairs are finite numbers")

    @classmethod
    def of(cls, candidate: RolloutScores, current: RolloutScores) -> PairedMeans:
        pairs = list(pair_rollouts(candidate, current))
        complete_pairs = [(mine, theirs) for mine, theirs in pairs if not mine.is_failed and not theirs.is_failed]
        return cls(
            mean_score(mine for mine, _ in complete_pairs),
            mean_score(theirs for _, theirs in complete_pairs),
            len(complete_pairs),
            len(pairs) - len(complete_pairs),
        )

    @property
    def difference(self) -> float | None:
        if self.candidate_mean is None or self.current_mean is None:
            return None
        return self.candidate_mean - self.current_mean


def mean_benchmark_score(benchmark_means: Iterable[float | None]) -> float | None:
    """The mean of ``benchmark_means``, with equal weight for each benchmark. Return None if a benchmark has no
    score, because the mean of the other benchmarks does not cover the collection."""
    means = list(benchmark_means)
    scored_means = [mean for mean in means if mean is not None]
    if not scored_means or len(scored_means) < len(means):
        return None
    return math.fsum(scored_means) / len(scored_means)


__all__ = [
    "FAILED",
    "OTHER_FAILURE_CAUSE",
    "ROLLOUT_FAILURE_CAUSES",
    "TRIAL_EXCEPTION_CAUSES",
    "PairedMeans",
    "RolloutScore",
    "RolloutScores",
    "mean_benchmark_score",
    "mean_score",
    "pair_rollouts",
]
