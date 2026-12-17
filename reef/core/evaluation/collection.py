"""The collection that an evaluation runs on (``EvaluationCollection``, RFC #1312), and its mean score."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from reef.protocol.evaluation.scores import RolloutScores, mean_benchmark_score, mean_score

#: How an evaluation on a collection computes its mean score: ``task`` is the mean of every rollout, and ``benchmark``
#: is the mean of the mean scores of the benchmarks.
CollectionAverage = Literal["task", "benchmark"]


COLLECTION_AVERAGES: tuple[CollectionAverage, ...] = ("task", "benchmark")


@dataclass(frozen=True)
class EvaluationCollection:
    """The collection that an evaluation runs on, with the tasks of each of its benchmarks (RFC #1312).

    Values: ``name`` is the non-empty name of the collection. ``average`` is ``task`` or ``benchmark``.
    ``benchmarks`` is a non-empty tuple of ``(benchmark, task_names)`` pairs with distinct non-empty benchmark names;
    each ``task_names`` is a non-empty tuple of distinct non-empty task names. A task can be in several benchmarks.
    Purpose: the evaluation service makes it when it accepts a request that names a collection, and stores it in
    the ``ArtifactEvaluationRequest``; ``StoredEvaluation.to_json`` reads the scores of a result with it.
    """

    name: str
    average: CollectionAverage
    benchmarks: tuple[tuple[str, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("an evaluation collection has a non-empty name")
        if self.average not in COLLECTION_AVERAGES:
            raise ValueError(f"an evaluation collection's average is one of {', '.join(COLLECTION_AVERAGES)}")
        if not isinstance(self.benchmarks, tuple) or not self.benchmarks:
            raise ValueError("an evaluation collection has one or more benchmarks")
        for entry in self.benchmarks:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("an evaluation collection's benchmarks are (benchmark, task_names) pairs")
            benchmark, task_names = entry
            if (
                not isinstance(benchmark, str)
                or not benchmark
                or not isinstance(task_names, tuple)
                or not task_names
                or any(not isinstance(name, str) or not name for name in task_names)
                or len(set(task_names)) != len(task_names)
            ):
                raise ValueError("each benchmark of an evaluation collection has a name and distinct task names")
        if len({benchmark for benchmark, _ in self.benchmarks}) != len(self.benchmarks):
            raise ValueError("the benchmarks of an evaluation collection have distinct names")

    def task_names(self) -> frozenset[str]:
        """Every task of the collection."""
        return frozenset(name for _, task_names in self.benchmarks for name in task_names)

    def covering_tasks(self, ranked: Sequence[str], count: int) -> set[str]:
        """Select tasks that cover each benchmark, from its tasks in ``ranked``.

        Take each benchmark's highest-ranked task if they fit in ``count``. Otherwise take tasks that
        cover the most uncovered benchmarks first, breaking ties by rank. Raise ValueError if this
        selection exceeds ``count``.
        """
        rank = {name: index for index, name in enumerate(ranked)}
        selected = {min(names, key=rank.__getitem__) for _, names in self.benchmarks}
        if len(selected) <= count:
            return selected

        tasks_by_benchmark = dict(self.benchmarks)
        memberships: list[set[str]] = [set() for _ in ranked]
        for benchmark, names in self.benchmarks:
            for name in names:
                memberships[rank[name]].add(benchmark)
        candidates = [(-len(benchmarks), index) for index, benchmarks in enumerate(memberships)]
        heapq.heapify(candidates)
        uncovered_count = len(self.benchmarks)
        selected = set()
        for remaining_slots in range(count, 0, -1):
            negative_coverage, index = heapq.heappop(candidates)
            while -negative_coverage != len(memberships[index]):
                negative_coverage, index = heapq.heappop(candidates)
            if -negative_coverage * remaining_slots < uncovered_count:
                break
            selected.add(ranked[index])
            for benchmark in tuple(memberships[index]):
                uncovered_count -= 1
                for name in tasks_by_benchmark[benchmark]:
                    task_rank = rank[name]
                    remaining = memberships[task_rank]
                    remaining.remove(benchmark)
                    if remaining:
                        heapq.heappush(candidates, (-len(remaining), task_rank))
            if uncovered_count == 0:
                return selected
        raise ValueError("increase num_samples to cover every benchmark in the eval split of the collection")

    def benchmark_scores(self, scores: RolloutScores) -> list[dict[str, Any]]:
        """The score of each benchmark, in order: ``{"benchmark", "task_count", "mean_score"}``. ``task_count`` is
        the number of the benchmark's tasks, and ``mean_score`` is ``mean_score`` of the rollouts of those tasks in
        ``scores``. A task in two benchmarks counts in both."""
        by_task = dict(scores.tasks)
        return [
            {
                "benchmark": benchmark,
                "task_count": len(task_names),
                "mean_score": mean_score(score for name in task_names for score in by_task.get(name, ())),
            }
            for benchmark, task_names in self.benchmarks
        ]

    def mean_score(self, scores: RolloutScores) -> float | None:
        """The mean score of ``scores`` by ``average``: the mean of every rollout for ``task``; for ``benchmark``, the
        mean of the benchmark means, or None when a benchmark mean is None."""
        if self.average == "task":
            return mean_score(scores.rollouts())
        return mean_benchmark_score(entry["mean_score"] for entry in self.benchmark_scores(scores))

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "average": self.average,
            "benchmarks": [
                {"benchmark": benchmark, "task_names": list(task_names)} for benchmark, task_names in self.benchmarks
            ],
        }

    @classmethod
    def from_json(cls, value: object) -> EvaluationCollection:
        """The collection that ``to_json`` gave; raise ``ValueError`` for any other value."""
        if (
            not isinstance(value, Mapping)
            or set(value) != {"name", "average", "benchmarks"}
            or not isinstance(value["benchmarks"], list)
            or any(
                not isinstance(entry, Mapping)
                or set(entry) != {"benchmark", "task_names"}
                or not isinstance(entry["task_names"], list)
                for entry in value["benchmarks"]
            )
        ):
            raise ValueError("an evaluation collection is an object of name, average and benchmarks")
        return cls(
            value["name"],
            value["average"],
            tuple((entry["benchmark"], tuple(entry["task_names"])) for entry in value["benchmarks"]),
        )


__all__ = ["COLLECTION_AVERAGES", "CollectionAverage", "EvaluationCollection"]
