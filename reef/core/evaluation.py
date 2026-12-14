"""Artifact-agnostic contracts for evaluating and selecting candidate updates.

An evaluation runs rollouts and gives their scores (``RolloutScores``). ``Evaluation`` is the base class of a
recipe's ``evaluation``: it reads the scores of a new version (``VersionScores``) and decides whether Reef accepts
the version. A publication policy of a harness recipe and an activation rule of a weight recipe are both
evaluations; training on tasks assembles the same rollouts into samples.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Literal

from reef.core.job_data import FILES_DIGEST_PATTERN, TrajectorySample
from reef.core.values import JsonValue, require_integer, require_text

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


#: The kind of an artifact. A ``harness`` is a whole agent harness that Reef runs as it is, such as a Harbor agent
#: or an adapter's binary. A ``harness_plugin`` installs into a base harness, such as an evolved tree, a skill
#: tree, or request defaults. A ``model`` is a whole model, such as a provider's model or full weights. A ``model_adapter`` is a LoRA
#: adapter on a base model.
ArtifactKind = Literal["harness", "harness_plugin", "model", "model_adapter"]
ARTIFACT_KINDS: tuple[ArtifactKind, ...] = ("harness", "harness_plugin", "model", "model_adapter")


@dataclass(frozen=True)
class PolicyHarness:
    """The harness side of a policy: a base harness, with the plugin that installs into it.

    Values: ``base`` is the non-empty name of the base harness: an adapter name, such as ``pi`` or ``native``, or a
    Harbor agent name, such as ``terminus-2``. ``plugin`` maps each relative path of the plugin's files to the
    file's text. An empty ``plugin`` runs the base harness as it is.
    Purpose: a ``RolloutRequest`` names the harness of its rollout, and a ``RolloutRunner`` runs it.
    ``kind`` is ``harness_plugin`` when ``plugin`` has files, else ``harness``.
    """

    base: str
    plugin: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.base, str) or not self.base:
            raise ValueError("a policy harness names its base harness")
        if not isinstance(self.plugin, Mapping) or any(
            not isinstance(path, str) or not path or not isinstance(text, str) for path, text in self.plugin.items()
        ):
            raise ValueError("a policy harness plugin maps non-empty file paths to text")
        object.__setattr__(self, "plugin", MappingProxyType(dict(self.plugin)))

    @property
    def kind(self) -> ArtifactKind:
        return "harness_plugin" if self.plugin else "harness"

    def to_json(self) -> dict[str, Any]:
        return {"base": self.base, "plugin": dict(self.plugin)}

    @classmethod
    def from_json(cls, value: object) -> PolicyHarness:
        """The harness that ``to_json`` gave; raise ``ValueError`` for any other value."""
        if not isinstance(value, Mapping) or set(value) != {"base", "plugin"}:
            raise ValueError("a policy harness is an object of base and plugin")
        return cls(value["base"], value["plugin"])


@dataclass(frozen=True)
class PolicyModel:
    """The model side of a policy: a model, with at most one LoRA adapter on it.

    Values: ``name`` is the non-empty name that an endpoint serves the model under: a provider's model name, or the
    name that a deployment serves its weights under. ``adapter`` is None, or the non-empty location of a LoRA
    adapter on that model, such as a Tinker sampler path.
    Purpose: a ``RolloutRequest`` names the model of its rollout, and a ``RolloutRunner`` serves it.
    ``kind`` is ``model_adapter`` when ``adapter`` is set, else ``model``.
    """

    name: str
    adapter: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a policy model names the model")
        if self.adapter is not None and (not isinstance(self.adapter, str) or not self.adapter):
            raise ValueError("a policy model adapter is None or a non-empty location")

    @property
    def kind(self) -> ArtifactKind:
        return "model" if self.adapter is None else "model_adapter"

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "adapter": self.adapter}

    @classmethod
    def from_json(cls, value: object) -> PolicyModel:
        """The model that ``to_json`` gave; raise ``ValueError`` for any other value."""
        if not isinstance(value, Mapping) or set(value) != {"name", "adapter"}:
            raise ValueError("a policy model is an object of name and adapter")
        return cls(value["name"], value["adapter"])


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


#: The name that an evaluation's ``sandbox`` had before the deployment's ``sandbox`` section. A stored request or
#: stored settings, and a queued rollout, can still hold it: each reads it as ``sandbox``. A client's request that names
#: it is refused (``refuse_legacy_sandbox_key``).
LEGACY_SANDBOX_KEY = "environment"


def refuse_legacy_sandbox_key(value: object) -> None:
    """Raise ``ValueError`` when ``value``, a client's evaluation request or settings, names ``LEGACY_SANDBOX_KEY``.
    Return None for any other value, which ``ArtifactEvaluationSettings.from_json`` then checks."""
    if isinstance(value, Mapping) and LEGACY_SANDBOX_KEY in value:
        raise ValueError(
            "an evaluation names its sandbox provider in sandbox, not environment; leave it out to use the "
            "deployment's sandbox.tasks.provider"
        )


#: The name of an environment variable that a harness item's ``env`` sets.
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def harness_item(harness: Mapping[str, Any] | None) -> str | None:
    """The artifact item that ``harness``, an ``ArtifactEvaluationRequest``'s value, names; None for a Harbor agent or
    no harness."""
    return None if harness is None else harness.get("item")


def harness_item_env(harness: Mapping[str, Any] | None) -> dict[str, str]:
    """The variables that ``harness``, an ``ArtifactEvaluationRequest``'s value, gives the commands of a harness
    item's agent: its ``env``; none for no harness or a harness without one."""
    return {} if harness is None else dict(harness.get("env") or {})


def harness_item_config(harness: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    """The config that ``harness``, an ``ArtifactEvaluationRequest``'s value, merges into a harness item's tree, by
    config target: its ``config``; none for no harness or a harness without one."""
    return {} if harness is None else dict(harness.get("config") or {})


@dataclass(frozen=True)
class ArtifactEvaluationRequest:
    """A client's request to evaluate one artifact: a component of a snapshot, with the other side of its policy.

    Values: ``artifact_id`` is the non-empty ID of one of the scenario's artifacts, and ``component`` a
    non-empty name of one of its components: the evaluated artifact. Exactly one of ``harness`` and ``model`` is set: ``harness``, the
    harness that runs a model artifact: a Harbor agent (an object with a non-empty ``name`` or ``import_path``, as
    ``TaskRolloutRunner``'s ``agent``), or an artifact item of a harness tree of the scenario's owner (an object
    with a non-empty ``item``, and optionally ``env``, which maps variable names to the values that the agent's
    commands get, where a value holds no ``${``, which Harbor would fill from Reef's own environment, and
    ``config``, which maps the name of each of the adapter's config targets to a JSON object that merges into the
    tree's ``config/<target>.json``); or ``model``, the
    non-empty name of the deployment's model binding that a harness artifact runs on. ``task_names`` names distinct eval tasks, or is empty for every eval task.
    ``collection`` is None, or the ``EvaluationCollection`` that the evaluation runs on; its tasks are then exactly
    ``task_names``.
    ``rollouts_per_task`` is a positive int, and ``sandbox`` a non-empty Harbor environment type: the provider of the
    task sandboxes, such as ``docker`` or ``e2b``.
    ``max_concurrent_rollouts`` is the most rollouts of the evaluation that run at once, a positive int, or None for
    no limit. ``max_failed_fraction`` is the largest fraction of failed rollouts, a number greater than 0 and less
    than 1, above which Reef stops the evaluation; None for no limit. ``log_probs`` is a bool: True asks the
    candidate's engine for the sampled tokens' log probabilities and token IDs in every model call of the
    evaluation (``ArtifactEndpoint``), so that the kept calls hold them.
    For a pinned evaluation, ``task_digests`` holds one lowercase hex SHA-256 per accepted task, in task order.
    An unpinned request has no digests. A list view can omit them for a pinned request.
    Purpose: the evaluation service makes the request, stores it (``to_json``), and runs it.
    """

    artifact_id: str
    component: str
    harness: Mapping[str, Any] | None = None
    model: str | None = None
    task_names: tuple[str, ...] = ()
    rollouts_per_task: int = 1
    sandbox: str = "docker"
    max_concurrent_rollouts: int | None = None
    max_failed_fraction: float | None = None
    collection: EvaluationCollection | None = None
    log_probs: bool = False
    task_digests: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("artifact_id", self.artifact_id),
            ("component", self.component),
            ("sandbox", self.sandbox),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"an artifact evaluation's {name} must be a non-empty string")
        if (self.harness is None) == (self.model is None):
            raise ValueError("an artifact evaluation configures exactly one of harness and model")
        if self.harness is not None:
            if not isinstance(self.harness, Mapping):
                raise ValueError("an artifact evaluation's harness is a JSON object")
            if "item" in self.harness:
                if (
                    not set(self.harness) <= {"item", "env", "config"}
                    or not isinstance(self.harness["item"], str)
                    or not self.harness["item"]
                ):
                    raise ValueError(
                        "an artifact evaluation's harness item is a non-empty string, with no other key but env "
                        "and config"
                    )
                config = self.harness.get("config", {})
                if not isinstance(config, Mapping) or not all(
                    isinstance(target, str) and target and isinstance(data, Mapping) for target, data in config.items()
                ):
                    raise ValueError(
                        "an artifact evaluation's harness config maps config target names to JSON objects"
                    )
                env = self.harness.get("env", {})
                if not isinstance(env, Mapping) or not all(
                    isinstance(name, str) and ENV_NAME.fullmatch(name) and isinstance(value, str) and "${" not in value
                    for name, value in env.items()
                ):
                    raise ValueError(
                        "an artifact evaluation's harness env maps variable names to text values without ${"
                    )
            elif not any(
                isinstance(self.harness.get(key), str) and self.harness[key] for key in ("name", "import_path")
            ):
                raise ValueError("an artifact evaluation's harness is a Harbor agent with a name or an import_path")
            object.__setattr__(self, "harness", MappingProxyType(dict(self.harness)))
        if self.model is not None and (not isinstance(self.model, str) or not self.model):
            raise ValueError("an artifact evaluation's model is the non-empty name of a model binding")
        if (
            not isinstance(self.task_names, tuple)
            or any(not isinstance(name, str) or not name for name in self.task_names)
            or len(set(self.task_names)) != len(self.task_names)
        ):
            raise ValueError("an artifact evaluation's task_names are distinct non-empty strings")
        if self.task_digests is not None and (
            not isinstance(self.task_digests, tuple)
            or len(self.task_digests) != len(self.task_names)
            or any(
                not isinstance(digest, str) or FILES_DIGEST_PATTERN.fullmatch(digest) is None
                for digest in self.task_digests
            )
        ):
            raise ValueError("task_digests must give one files digest per task name")
        if self.collection is not None and (
            not isinstance(self.collection, EvaluationCollection)
            or self.collection.task_names() != frozenset(self.task_names)
        ):
            raise ValueError("an artifact evaluation's collection is an EvaluationCollection of its task_names")
        count = self.rollouts_per_task
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("an artifact evaluation's rollouts_per_task is a positive integer")
        limit = self.max_concurrent_rollouts
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ValueError("an artifact evaluation's max_concurrent_rollouts is a positive integer or null")
        fraction = self.max_failed_fraction
        if fraction is not None and (
            isinstance(fraction, bool) or not isinstance(fraction, int | float) or not 0 < fraction < 1
        ):
            raise ValueError("an artifact evaluation's max_failed_fraction is a number between 0 and 1, or null")
        if not isinstance(self.log_probs, bool):
            raise ValueError("an artifact evaluation's log_probs is true or false")

    def task_digest(self, index: int) -> str | None:
        """The files digest of the task at ``index``, or None if this request has no task digests."""
        return None if self.task_digests is None else self.task_digests[index]

    def to_json(self, *, include_task_digests: bool = True) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "component": self.component,
            "harness": None if self.harness is None else dict(self.harness),
            "model": self.model,
            "task_names": list(self.task_names),
            "rollouts_per_task": self.rollouts_per_task,
            "sandbox": self.sandbox,
            "max_concurrent_rollouts": self.max_concurrent_rollouts,
            "max_failed_fraction": self.max_failed_fraction,
            "collection": None if self.collection is None else self.collection.to_json(),
            "log_probs": self.log_probs,
            **(
                {"task_digests": list(self.task_digests)}
                if include_task_digests and self.task_digests is not None
                else {}
            ),
        }

    @classmethod
    def from_json(cls, value: object) -> ArtifactEvaluationRequest:
        """The request that ``to_json`` gave; raise ``ValueError`` for any other value. A request stored before
        ``max_concurrent_rollouts`` or ``max_failed_fraction`` existed has no such limit, one stored before
        ``collection`` existed has no collection, and older requests can omit ``log_probs`` and ``task_digests``. A
        request stored before the rename to ``sandbox`` holds it as ``environment`` (``LEGACY_SANDBOX_KEY``)."""
        keys = {"artifact_id", "component", "harness", "model", "task_names", "rollouts_per_task", "sandbox"}
        if isinstance(value, Mapping) and LEGACY_SANDBOX_KEY in value and "sandbox" not in value:
            value = {("sandbox" if key == LEGACY_SANDBOX_KEY else key): item for key, item in value.items()}
        if (
            not isinstance(value, Mapping)
            or set(value)
            - {"max_concurrent_rollouts", "max_failed_fraction", "collection", "log_probs", "task_digests"}
            != keys
            or not isinstance(value["task_names"], list)
            or ("task_digests" in value and not isinstance(value["task_digests"], list))
        ):
            raise ValueError(f"an artifact evaluation request is an object of {sorted(keys)}")
        return cls(
            value["artifact_id"],
            value["component"],
            value["harness"],
            value["model"],
            tuple(value["task_names"]),
            value["rollouts_per_task"],
            value["sandbox"],
            value.get("max_concurrent_rollouts"),
            value.get("max_failed_fraction"),
            None if value.get("collection") is None else EvaluationCollection.from_json(value["collection"]),
            value.get("log_probs", False),
            tuple(value["task_digests"]) if "task_digests" in value else None,
        )


@dataclass(frozen=True)
class ArtifactEvaluationSettings:
    """How to evaluate an artifact that is not named yet: an ``ArtifactEvaluationRequest`` without its
    ``artifact_id``.

    Values: ``component`` is None, for the one component of the snapshots that has a kind, or a non-empty
    component name. ``sandbox`` is None, for the deployment's ``sandbox.tasks.provider``, or meets the
    conditions of ``ArtifactEvaluationRequest``, as do ``harness``, ``model``, ``task_names``, ``rollouts_per_task``,
    ``max_concurrent_rollouts``, ``max_failed_fraction`` and ``log_probs``.
    ``collection`` is None, or the non-empty name of a collection of the scenario's owner, and then ``task_names`` is
    empty: the evaluation runs the eval tasks of the collection. ``num_samples`` is None, to run every task that the
    other fields select, or a positive int: the most tasks that the evaluation runs (``sampled_task_names``).
    ``sample_seed`` is None, to keep the order of the tasks, or an int: the seed of the random order that the
    evaluation runs them in.
    Purpose: a client's evaluation request is these settings and an artifact ID, and a scenario keeps settings to
    evaluate each new artifact with; ``request`` makes the request of one artifact.
    """

    component: str | None = None
    harness: Mapping[str, Any] | None = None
    model: str | None = None
    task_names: tuple[str, ...] = ()
    rollouts_per_task: int = 1
    sandbox: str | None = None
    max_concurrent_rollouts: int | None = None
    max_failed_fraction: float | None = None
    collection: str | None = None
    num_samples: int | None = None
    sample_seed: int | None = None
    log_probs: bool = False

    def __post_init__(self) -> None:
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("an artifact evaluation's component is None or a non-empty string")
        count = self.num_samples
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
            raise ValueError("an artifact evaluation's num_samples is a positive integer or null")
        seed = self.sample_seed
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("an artifact evaluation's sample_seed is an integer or null")
        if self.collection is not None and (not isinstance(self.collection, str) or not self.collection):
            raise ValueError("an artifact evaluation's collection is None or a non-empty collection name")
        if self.collection is not None and self.task_names:
            raise ValueError("an artifact evaluation gives collection or task_names, not both")
        # The request of any snapshot checks every other field.
        checked = self.request("any", self.component or "any", task_sandbox_provider="docker")
        object.__setattr__(self, "harness", checked.harness)

    def request(self, artifact_id: str, component: str, *, task_sandbox_provider: str) -> ArtifactEvaluationRequest:
        """The request to evaluate ``component`` of the artifact ``artifact_id`` with these settings, in ``sandbox``
        or, when it is None, in ``task_sandbox_provider``, the deployment's ``sandbox.tasks.provider``.
        It has no collection: the evaluation service adds the tasks of ``collection`` when it accepts the request,
        and then keeps the tasks that ``sampled_task_names`` gives."""
        return ArtifactEvaluationRequest(
            artifact_id,
            component,
            self.harness,
            self.model,
            self.task_names,
            self.rollouts_per_task,
            task_sandbox_provider if self.sandbox is None else self.sandbox,
            self.max_concurrent_rollouts,
            self.max_failed_fraction,
            log_probs=self.log_probs,
        )

    def sampled_task_names(
        self, task_names: Sequence[str], collection: EvaluationCollection | None = None
    ) -> tuple[str, ...]:
        """Select up to ``num_samples`` distinct ``task_names`` and return them in run order.

        Without a seed, rank by SHA-256 of each name and keep the input order. With a seed, rank by
        SHA-256 of ``"<sample_seed>:<name>"`` and use rank order. If ``collection`` uses a benchmark
        average, its tasks must match ``task_names``. Cover its benchmarks before filling the remaining
        places by rank. Raise ValueError if the coverage selection exceeds the budget.
        """
        count = len(task_names) if self.num_samples is None else min(self.num_samples, len(task_names))
        prefix = "" if self.sample_seed is None else f"{self.sample_seed}:"
        ranked = sorted(task_names, key=lambda name: hashlib.sha256(f"{prefix}{name}".encode()).digest())
        if collection is not None and collection.average == "benchmark" and count < len(task_names):
            sampled = collection.covering_tasks(ranked, count)
            remaining = [name for name in ranked if name not in sampled]
            sampled.update(remaining[: count - len(sampled)])
        else:
            sampled = set(ranked[:count])
        order = task_names if self.sample_seed is None else ranked
        return tuple(name for name in order if name in sampled)

    def to_json(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "harness": None if self.harness is None else dict(self.harness),
            "model": self.model,
            "task_names": list(self.task_names),
            "rollouts_per_task": self.rollouts_per_task,
            "sandbox": self.sandbox,
            "max_concurrent_rollouts": self.max_concurrent_rollouts,
            "max_failed_fraction": self.max_failed_fraction,
            "collection": self.collection,
            "num_samples": self.num_samples,
            "sample_seed": self.sample_seed,
            "log_probs": self.log_probs,
        }

    @classmethod
    def from_json(cls, value: object) -> ArtifactEvaluationSettings:
        """The settings of a JSON object of these fields, each left-out field at its default. Settings stored before
        the rename to ``sandbox`` hold it as ``environment`` (``LEGACY_SANDBOX_KEY``); a client's settings are checked
        with ``refuse_legacy_sandbox_key`` first.

        Raise ``ValueError`` for a value that is not an object, has a field of another name, or has
        ``task_names`` that is not a list.
        """
        if not isinstance(value, Mapping):
            raise ValueError("artifact evaluation settings are a JSON object")
        if LEGACY_SANDBOX_KEY in value and "sandbox" not in value:
            value = {("sandbox" if key == LEGACY_SANDBOX_KEY else key): item for key, item in value.items()}
        known = {
            "component",
            "harness",
            "model",
            "task_names",
            "rollouts_per_task",
            "sandbox",
            "max_concurrent_rollouts",
            "max_failed_fraction",
            "collection",
            "num_samples",
            "sample_seed",
            "log_probs",
        }
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(f"artifact evaluation settings take no {unknown}; they take {sorted(known)}")
        task_names = value.get("task_names", [])
        if not isinstance(task_names, list):
            raise ValueError("task_names is a list of task names")
        return cls(
            value.get("component"),
            value.get("harness"),
            value.get("model"),
            tuple(task_names),
            value.get("rollouts_per_task", 1),
            value.get("sandbox"),
            value.get("max_concurrent_rollouts"),
            value.get("max_failed_fraction"),
            value.get("collection"),
            value.get("num_samples"),
            value.get("sample_seed"),
            value.get("log_probs", False),
        )


def request_settings(body: object) -> tuple[str, ArtifactEvaluationSettings]:
    """The artifact ID and the settings of a client's evaluation request ``body``.

    Raise ``ValueError`` for a body that is not an object, has no non-empty ``artifact_id``, names the old key
    ``environment`` (``refuse_legacy_sandbox_key``), or has settings that ``ArtifactEvaluationSettings.from_json``
    refuses.
    """
    if not isinstance(body, Mapping):
        raise ValueError("an evaluation request is a JSON object")
    artifact_id = body.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise ValueError("an evaluation request names a non-empty artifact_id")
    refuse_legacy_sandbox_key(body)
    return artifact_id, ArtifactEvaluationSettings.from_json(
        {key: value for key, value in body.items() if key != "artifact_id"}
    )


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


#: What made an evaluation call: the agent, which calls the candidate, or the task's verifier, which writes its calls
#: to ``/logs/verifier/judge/calls.jsonl`` (RFC #1293).
Caller = Literal["agent", "verifier"]
CALLERS: tuple[Caller, ...] = ("agent", "verifier")
#: The longest ``label`` of a call.
MAX_CALL_LABEL_CHARACTERS = 200


@dataclass(frozen=True)
class EvaluationCallSummary:
    """One model call of an evaluation rollout, without its bodies.

    Values: ``task_index`` and ``repeat`` name the rollout in its evaluation, as ``EvaluationRollout`` does.
    ``attempt`` is the 1-based attempt of the rollout's work item that made the call. ``index`` is the 0-based
    position of the call in that attempt, in the order in which the calls ended. ``path`` is the non-empty path that
    the agent called, and ``status`` the HTTP status that it got, an integer from 100. ``started_at`` is a finite time in seconds, and
    ``duration_s`` a finite number of seconds from 0. ``prompt_tokens`` and ``completion_tokens`` are integers from 0,
    or None when the reply does not tell them. ``finish_reason`` is the non-empty reason that the reply gives, or
    None. ``tool_calls`` is the number of tool calls in the reply, an integer from 0. A call whose ``status`` is not
    200 has no ``finish_reason`` and no tool call. ``caller`` is the ``Caller`` that made the call; ``index`` counts
    the calls of each caller of the attempt apart. ``label`` is a non-empty string of at most
    ``MAX_CALL_LABEL_CHARACTERS`` characters that the verifier gave the call, or None; an agent call has none.
    ``(task_index, repeat, attempt, caller, index)`` is the key of the call in its evaluation.

    Purpose: the evaluation worker makes it for each call that a rollout's capture proxy captures, and for each call
    that the rollout's verifier wrote; the evaluation routes answer it with ``to_json``.
    """

    task_index: int
    repeat: int
    attempt: int
    index: int
    path: str
    status: int
    started_at: float
    duration_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    tool_calls: int
    caller: Caller = "agent"
    label: str | None = None

    def __post_init__(self) -> None:
        for count, name in (
            (self.task_index, "task_index"),
            (self.repeat, "repeat"),
            (self.index, "index"),
            (self.tool_calls, "tool_calls"),
        ):
            require_integer(count, name)
        require_integer(self.attempt, "attempt", minimum=1)
        require_integer(self.status, "status", minimum=100)
        for tokens, name in ((self.prompt_tokens, "prompt_tokens"), (self.completion_tokens, "completion_tokens")):
            if tokens is not None:
                require_integer(tokens, name)
        require_text(self.path, "path")
        if not math.isfinite(self.started_at):
            raise ValueError("a call's started_at is a finite time")
        if not math.isfinite(self.duration_s) or self.duration_s < 0:
            raise ValueError("a call's duration_s is a finite number of seconds from 0")
        if self.finish_reason is not None and (not isinstance(self.finish_reason, str) or not self.finish_reason):
            raise ValueError("a call's finish_reason is a non-empty string or None")
        if self.status != 200 and (self.finish_reason is not None or self.tool_calls):
            raise ValueError("a failed call has no finish_reason and no tool call")
        if self.caller not in CALLERS:
            raise ValueError(f"a call's caller is one of {', '.join(CALLERS)}")
        if self.label is not None and (
            not isinstance(self.label, str) or not 1 <= len(self.label) <= MAX_CALL_LABEL_CHARACTERS
        ):
            raise ValueError(f"a call's label is a string of 1 to {MAX_CALL_LABEL_CHARACTERS} characters or None")
        if self.caller == "agent" and self.label is not None:
            raise ValueError("an agent call has no label")

    def to_json(self) -> dict[str, JsonValue]:
        """The call as the call routes answer it in its rollout: every field but ``task_index`` and ``repeat``."""
        return {
            "caller": self.caller,
            "label": self.label,
            "attempt": self.attempt,
            "index": self.index,
            "path": self.path,
            "status": self.status,
            "started_at": self.started_at,
            "duration_s": self.duration_s,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "tool_calls": self.tool_calls,
        }


@dataclass(frozen=True)
class EvaluationCall:
    """One model call of an evaluation rollout, with its bodies.

    Values: ``summary`` is the call's ``EvaluationCallSummary``. ``request`` is the JSON object that the agent sent,
    and ``response`` the JSON object that it got: the reply, or the error body of a failed call. Each is None when the
    capture proxy kept no JSON object.

    Purpose: the evaluation worker makes it for each captured call, and the data store keeps it as a record item
    (``reef.storage.scenario.record_items.evaluation_call_item``). The call route answers it with ``to_json``.
    """

    summary: EvaluationCallSummary
    request: Mapping[str, JsonValue] | None
    response: Mapping[str, JsonValue] | None

    def __post_init__(self) -> None:
        if not isinstance(self.summary, EvaluationCallSummary):
            raise TypeError("a call's summary is an EvaluationCallSummary")
        for body, name in ((self.request, "request"), (self.response, "response")):
            if body is not None and not isinstance(body, Mapping):
                raise TypeError(f"a call's {name} is a JSON object or None")

    def to_json(self) -> dict[str, JsonValue]:
        """The summary's ``to_json`` with ``request`` and ``response``."""
        return {
            **self.summary.to_json(),
            "request": None if self.request is None else dict(self.request),
            "response": None if self.response is None else dict(self.response),
        }


@dataclass(frozen=True)
class EvaluationTrajectory:
    """An ATIF trajectory that the verifier of one attempt of an evaluation rollout wrote (RFC #1293).

    Values: ``task_index`` and ``repeat`` name the rollout, as ``EvaluationCallSummary`` does, and ``attempt`` is the
    1-based attempt. ``index`` is the 0-based position of the trajectory's file among the attempt's trajectory files,
    in name order, and ``name`` is the non-empty name of that file. ``document`` is the ATIF document
    (``TrajectorySample`` checks it). ``(task_index, repeat, attempt, index)`` is its key in its evaluation.

    Purpose: the evaluation worker reads it from the trial; the data store keeps it as a trajectory item
    (``reef.storage.scenario.record_items.evaluation_trajectory_item``), and the trajectories route answers it.
    """

    task_index: int
    repeat: int
    attempt: int
    index: int
    name: str
    document: Mapping[str, Any]

    def __post_init__(self) -> None:
        for count, name in ((self.task_index, "task_index"), (self.repeat, "repeat"), (self.index, "index")):
            require_integer(count, name)
        require_integer(self.attempt, "attempt", minimum=1)
        require_text(self.name, "name")
        TrajectorySample(self.document)


@dataclass(frozen=True)
class EvaluationCallTotals:
    """The totals of the kept calls of one evaluation rollout, over all its attempts.

    Values: ``count`` is the number of calls, an integer from 1. ``failed`` is the number of calls whose status is
    not 200, from 0 to ``count``. ``prompt_tokens`` and ``completion_tokens`` are the sums of the known token counts
    of the calls, integers from 0; a call whose count is None adds nothing.

    Purpose: ``EvaluationReads.rollouts_json`` adds up the calls of each rollout into one; the rollouts route
    answers it with ``to_json``.
    """

    count: int
    failed: int
    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        require_integer(self.count, "count", minimum=1)
        require_integer(self.failed, "failed")
        require_integer(self.prompt_tokens, "prompt_tokens")
        require_integer(self.completion_tokens, "completion_tokens")
        if self.failed > self.count:
            raise ValueError("a rollout has no more failed calls than calls")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "count": self.count,
            "failed": self.failed,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


__all__ = [
    "ARTIFACT_KINDS",
    "CALLERS",
    "COLLECTION_AVERAGES",
    "FAILED",
    "LEGACY_SANDBOX_KEY",
    "MAX_CALL_LABEL_CHARACTERS",
    "ArtifactEvaluationRequest",
    "ArtifactEvaluationSettings",
    "ArtifactKind",
    "Caller",
    "CandidateEvaluationPlugin",
    "CandidateEvaluator",
    "CandidateSelector",
    "CollectionAverage",
    "EvaluationCall",
    "EvaluationCallSummary",
    "EvaluationCallTotals",
    "EvaluationCollection",
    "EvaluationResult",
    "EvaluationTrajectory",
    "PairedMeans",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "RolloutRequest",
    "RolloutRunner",
    "RolloutScore",
    "RolloutScores",
    "SelectionDecision",
    "UpdateCandidate",
    "mean_benchmark_score",
    "mean_score",
    "pair_rollouts",
    "refuse_legacy_sandbox_key",
    "request_settings",
]
