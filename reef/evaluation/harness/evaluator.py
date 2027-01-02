"""Evaluate harness trees by running runs, with the history as the score cache.

:class:`HarnessTaskEvaluator` renders a tree with the served model
binding, runs each task as a run in a worker pool, and scores it with
the job's :class:`TaskScorer`.
It is the harness tree runner of ``RolloutRunner``: :meth:`HarnessTaskEvaluator.run_rollouts`
runs ``RolloutRequest`` values without the cache.
:meth:`HarnessTaskEvaluator.runs` scores any tree on any tasks, for a
method's ``tools.evaluate``.
:meth:`HarnessTaskEvaluator.evaluate` scores a :class:`HarnessCandidate`
and the head tree for a publication policy. Both run only the runs that
the history does not hold: a run of the same tree, task, repeat and
evaluation context that did not fail is reused.
"""

from __future__ import annotations

import hashlib
import json
import math
import tarfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from reef.core.evaluation.policy import PolicyHarness, PolicyModel, RolloutRequest, RolloutRunner
from reef.core.evaluation.selection import CandidateEvaluator, EvaluationResult, UpdateCandidate
from reef.evaluation.harness.history import History, RunRecord
from reef.evaluation.harness.runner import BatchRuns, EvaluationWorkerPool, TaskEvaluationWorker, TaskRun
from reef.evaluation.harness.scoring import ScoredRun, TaskScorer
from reef.execution.executor.base import WorkerSpec
from reef.execution.executor.config import ExecutorSelection
from reef.execution.executor.requirements import ExecutionRequirements
from reef.execution.sandbox.process import ProgramExecutor
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.runs.run import TrajectoryKeepError
from reef.harness.runs.trajectory import sum_agents
from reef.harness.tree.checks import clip_record_text
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.base import finite_float
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.evaluation.selection import EVALUATION_SIDES
from reef.storage.data.local_tasks import files_digest

#: How many candidate runs an evaluation summarizes, and how much of each text it keeps: a summary for the
#: pages, never the traffic.
RUN_SUMMARIES = 8
RUN_SUMMARY_CHARS = 240


@dataclass(frozen=True)
class EvaluationContext:
    """Everything a run's score depends on besides the tree and the task.

    Values: ``model`` is the served model. ``named_models`` pairs each name of
    ``harness.models`` with its model, sorted by name, each name once: a
    judge scorer reads these models. ``adapter`` and ``adapter_version`` name
    the harness adapter and its pinned version (``None`` for an adapter
    without one); ``binary`` is the deployment's own harness binary
    (``harness.binary``), ``None`` when the pinned one runs. ``executor`` is
    the run sandbox's configuration (the deployment's
    ``sandbox.harness-runs``) as one canonical JSON text, which only ``key``
    reads. ``scorer`` names the scorer class and its configuration.
    ``task_timeout_s``, a finite number above 0, and ``forbid_residue``
    are the run settings.
    Purpose: the evaluator makes one for the current models; ``key`` is the
    context part of every cache key, so a score is never reused across
    contexts.
    """

    model: str
    named_models: tuple[tuple[str, str], ...]
    adapter: str
    adapter_version: str | None
    binary: str | None
    executor: str
    scorer: str
    task_timeout_s: float
    forbid_residue: bool

    def __post_init__(self) -> None:
        names = [name for name, _ in self.named_models]
        if names != sorted(set(names)):
            raise ValueError("EvaluationContext.named_models must be sorted by name, each name once")
        timeout = self.task_timeout_s
        if finite_float(timeout) is None:
            raise ValueError("EvaluationContext.task_timeout_s must be a finite number")
        if timeout <= 0:
            raise ValueError("EvaluationContext.task_timeout_s must be above 0")

    def key(self) -> str:
        """The first 16 hexadecimal digits of the SHA-256 digest of the context's JSON form."""
        encoded = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True, kw_only=True)
class HarnessCandidate(UpdateCandidate):
    """One candidate tree, evaluated against the head tree.

    Values: ``candidate_tree`` is the tree under evaluation, and
    ``current_tree`` is the head tree the job started from.
    ``evaluation_tasks`` are the tasks both sides run, the seed tasks first.
    ``step`` ≥ 1 is the number of the job that made it.
    Purpose: ``HarnessBackend.prepare_job`` makes it; the evaluator scores
    both trees and the publication policy decides on it.
    """

    candidate_tree: HarnessTree
    current_tree: HarnessTree
    evaluation_tasks: tuple[str, ...]
    step: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 1:
            raise ValueError("HarnessCandidate.step must be a positive integer")

    @property
    def patch(self) -> TreePatch:
        """``current_tree.diff(candidate_tree)``: the smallest patch that makes the candidate from the head tree."""
        return self.current_tree.diff(self.candidate_tree)


class HarnessCandidateEvaluator(CandidateEvaluator, ABC):
    """Score a harness candidate on one or both sides.

    Purpose: a publication policy measures through it; the harness backend
    implements it over its evaluator, and the evaluator implements it itself.
    """

    @abstractmethod
    def evaluate(self, candidate: UpdateCandidate, *, sides: Sequence[str] = EVALUATION_SIDES) -> EvaluationResult:
        """The scores of ``candidate`` on the named ``sides``, from ``EVALUATION_SIDES``."""


class HarnessTaskEvaluator(HarnessCandidateEvaluator, RolloutRunner[ScoredRun]):
    """Score harness trees on tasks by running runs, reusing the scores that the history holds.

    This is the harness tree runner of ``RolloutRunner``: a request's harness
    is this adapter with a rendered tree as its plugin, and its model is the
    served model. The runs render each tree with the served model binding,
    which never enters a tree's files. ``binary`` is the installed binary the runs
    run; ``binary_setting`` is the deployment's ``harness.binary``, which
    the evaluation context names, and ``executor_setting`` is the run
    executor's configuration as canonical JSON text, which the context
    digests. The evaluator owns the worker pool, so the
    caller must :meth:`close` it.
    """

    def __init__(
        self,
        *,
        descriptor: AdapterDescriptor,
        scorer: TaskScorer,
        scorer_name: str,
        models: ModelBindings,
        binary: str | None,
        binary_setting: str | None,
        executor_setting: str,
        task_timeout_s: float,
        task_repeats: int,
        executor: ProgramExecutor,
        forbid_residue: bool,
        worker_selection: ExecutorSelection,
        worker_requirements: ExecutionRequirements,
        history: History,
    ) -> None:
        if task_repeats < 1:
            raise ValueError("task_repeats must be at least 1")
        self.descriptor = descriptor
        self.scorer_name = scorer_name
        self.binary_setting = binary_setting
        self.executor_setting = executor_setting
        self.task_timeout_s = task_timeout_s
        self.task_repeats = task_repeats
        self.forbid_residue = forbid_residue
        self.history = history
        # Resolving the binding here refuses an adapter without a matching model_binding before any task runs.
        models.served.config_overlays(descriptor)
        #: The served binding renders into each tree, and scorers receive all of them.
        self.models = models
        # These workers may run on another host, where a path of this host means nothing.
        is_remote = worker_selection.settings.backend not in ("uni", "mp")
        self.worker_pool = EvaluationWorkerPool(
            worker_selection,
            worker_requirements,
            WorkerSpec(
                TaskEvaluationWorker,
                args=(
                    descriptor,
                    scorer,
                    binary,
                    task_timeout_s,
                    executor,
                    forbid_residue,
                    worker_selection.settings.backend != "uni",
                    is_remote,
                ),
            ),
        )

    def cancel(self) -> None:
        """Retire the worker pool without waiting for an active batch."""
        self.worker_pool.cancel()

    def close(self) -> None:
        self.worker_pool.close()

    def can_run(self) -> bool:
        """Whether this evaluator can still run: its worker pool can (``EvaluationWorkerPool.can_run``).

        A pool that a run worker or a start failure retired never restarts itself, so the caller replaces the
        evaluator, and the backend that owns it, for the next job.
        """
        return self.worker_pool.can_run()

    def context(self) -> EvaluationContext:
        """The evaluation context of the current models."""
        return EvaluationContext(
            model=self.models.served.model,
            named_models=tuple(sorted((name, binding.model) for name, binding in self.models.named.items())),
            adapter=self.descriptor.name,
            adapter_version=None if self.descriptor.install is None else self.descriptor.install.version,
            binary=self.binary_setting,
            executor=self.executor_setting,
            scorer=self.scorer_name,
            task_timeout_s=self.task_timeout_s,
            forbid_residue=self.forbid_residue,
        )

    @property
    def policy_model(self) -> PolicyModel:
        """The model that every request must name: the served model, which the runs call."""
        return PolicyModel(self.models.served.model)

    def render(self, tree: HarnessTree) -> dict[str, str]:
        """``tree``'s files for one run, pointed at the served model."""
        return render_tree(tree, self.descriptor, self.models.served.config_overlays(self.descriptor))

    def policy_harness(self, tree: HarnessTree) -> PolicyHarness:
        """``tree`` as a run request's harness: this adapter, with ``tree``'s rendered files as its plugin."""
        return PolicyHarness(self.descriptor.name, self.render(tree))

    def run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[ScoredRun]:
        """Run and score one run of each request in the worker pool, in request order, without the cache.

        Raise ``ValueError`` before any task runs when a request names
        another adapter than this one, or another model than the served one.
        Raise the first error of a run that raised, after every run has finished.
        """
        return self.run_batch(requests).scored()

    def run_batch(self, requests: Sequence[RolloutRequest]) -> BatchRuns:
        """Run and score one run of each request in the worker pool, without the cache, and return the batch: the
        runs that finished, by the position of their request, and the first error of a run that raised.

        Raise ``ValueError`` before any task runs when a request names
        another adapter than this one, or another model than the served one. A
        remote worker returns the kept record as an archive; it is extracted
        here into the request's ``record_dir``. A run whose archive does not
        extract does not finish: the other runs still finish, and the first
        such failure is the batch error when no run raised. When a run
        raised, that error stays the batch error and the extraction failure
        is a note on it.
        """
        served = self.policy_model
        for request in requests:
            if request.harness.base != self.descriptor.name:
                raise ValueError(
                    f"this runner runs the {self.descriptor.name!r} adapter, not {request.harness.base!r}"
                )
            if request.model != served:
                raise ValueError(f"this runner serves {served}, not {request.model}")
        runs = [TaskRun(dict(request.harness.plugin), request.task, request.record_dir) for request in requests]
        batch = self.worker_pool.run_batch(runs, self.models)
        finished: dict[int, ScoredRun] = {}
        keep_error: TrajectoryKeepError | None = None
        for position, result in sorted(batch.finished.items()):
            # A worker returns an archive only for a run that keeps its record.
            record_dir = runs[position].record_dir
            if result.record_archive is not None and record_dir is not None:
                try:
                    keep_remote_record(result.record_archive, record_dir)
                except TrajectoryKeepError as exc:
                    # This run has no record on disk, so it did not finish; the other runs keep theirs.
                    if keep_error is None:
                        keep_error = exc
                    continue
            finished[position] = result
        if keep_error is None:
            return batch
        if batch.error is None:
            return BatchRuns(batch.count, finished, keep_error)
        batch.error.add_note(f"a finished run's record also failed to extract: {keep_error}")
        return BatchRuns(batch.count, finished, batch.error)

    def rollout_score(self, task_run: ScoredRun) -> RolloutScore:
        return task_run.score

    def task_key(self, task: str) -> str:
        """What identifies a task's content: the digest of a task directory's files as they are now, or of a prompt's
        text."""
        if self.descriptor.takes_task_directory:
            return files_digest(Path(task))
        return hashlib.sha256(task.encode("utf-8")).hexdigest()

    def run(
        self, requests: Sequence[tuple[HarnessTree, str, int]], *, step: int, use_cache: bool = True
    ) -> list[RunRecord]:
        """One run record per ``(tree, task, repeat)`` request, in request order.

        Every tree must be a candidate of the history. A request that the
        cache holds takes the cached record, unless ``use_cache`` is False. The other requests run as one
        wave of ``run_batch``, in request order, and their records join the
        history. When a run of the wave raises, the records of the runs that
        finished join the history first, and then the first error is raised:
        a later call takes those records from the cache.
        """
        context = self.context().key()
        checksums = [tree.checksum() for tree, _, _ in requests]
        # The evaluator outlives a job, and a task directory can change between two calls: no key is kept after this one.
        task_keys = {task: self.task_key(task) for task in dict.fromkeys(task for _, task, _ in requests)}
        keys = [task_keys[task] for _, task, _ in requests]
        records: dict[int, RunRecord] = {}
        for index, (checksum, key, (_, _, repeat)) in enumerate(zip(checksums, keys, requests, strict=True)):
            if checksum not in self.history.candidates:
                raise ValueError(f"tree {checksum} is not a candidate of the history")
            cached = self.history.cached(checksum, key, repeat, context) if use_cache else None
            if cached is not None:
                records[index] = cached
        missing = [index for index in range(len(requests)) if index not in records]
        harnesses: dict[str, PolicyHarness] = {}
        task_runs: list[str] = []
        to_run: list[RolloutRequest] = []
        for index in missing:
            tree, task, _ = requests[index]
            if checksums[index] not in harnesses:
                harnesses[checksums[index]] = self.policy_harness(tree)
            task_run, record_dir = self.history.new_run()
            task_runs.append(task_run)
            to_run.append(RolloutRequest(harnesses[checksums[index]], self.policy_model, task, record_dir))
        batch = self.run_batch(to_run)
        for position, result in sorted(batch.finished.items()):
            index = missing[position]
            record = RunRecord.from_scored(
                result,
                run_id=task_runs[position],
                tree=checksums[index],
                task=to_run[position].task,
                task_key=keys[index],
                repeat=requests[index][2],
                context=context,
                step=step,
            )
            self.history.add_run(record)
            records[index] = record
        if batch.error is not None:
            raise batch.error
        return [records[index] for index in range(len(requests))]

    def run_pairs(
        self, requests: Sequence[tuple[HarnessTree, str, int]], *, current: int, step: int
    ) -> list[RunRecord]:
        """The run records of ``requests``, in which the two sides of each pair are neighbors.

        Values: ``current`` is the position, 0 or 1, of the current tree in each pair.

        A slow model can stop a run. Its 0 is no match for a score that an earlier job cached, when the model was
        faster, so a pair that the candidate would win that way runs again, both sides beside each other. A pair that it
        would lose stays as it is: running both again could hide a candidate that hangs on its own.
        """
        known = len(self.history.runs)
        records = self.run(requests, step=step)
        new = {record.run_id for record in self.history.runs[known:]}
        again: list[int] = []
        for first in range(0, len(records), 2):
            old, candidate = records[first + current], records[first + 1 - current]
            old_value, value = old.score.value, candidate.score.value
            if old_value is None or value is None or value <= old_value:
                continue
            fresh = [record for record in (old, candidate) if record.run_id in new]
            if len(fresh) == 1 and not fresh[0].is_reusable:
                again += first, first + 1
        rerun = self.run([requests[index] for index in again], step=step, use_cache=False)
        for index, record in zip(again, rerun, strict=True):
            records[index] = record
        return records

    def check_runs(self, tasks: Sequence[str], *, repeats: int) -> None:
        """Raise what :meth:`runs` would raise for these ``tasks`` and ``repeats`` before its first run: ``ValueError``
        for ``repeats`` below 1, and the error of a task directory that cannot be read."""
        require_repeats(repeats)
        for task in tasks:
            self.task_key(task)

    def runs(self, tree: HarnessTree, tasks: Sequence[str], *, repeats: int, step: int) -> tuple[RunRecord, ...]:
        """``repeats`` run records of ``tree`` on each task, task by task; cached ones are reused."""
        return tuple(self.run(run_requests(tree, tasks, repeats), step=step))

    def run_count(self, candidate: HarnessCandidate, side_count: int) -> int:
        """How many runs :meth:`evaluate` asks for on ``side_count`` sides, cached ones included."""
        return len(candidate.evaluation_tasks) * self.task_repeats * side_count

    def evaluate(self, candidate: UpdateCandidate, *, sides: Sequence[str] = EVALUATION_SIDES) -> EvaluationResult:
        """Score the named ``sides`` of ``candidate`` on its evaluation tasks.

        The default scores the candidate and the current tree as pairs.
        ``candidate_scores`` and ``current_scores`` are each side's
        ``RolloutScores`` JSON, by task; a side without tasks has an empty list.
        A policy that evaluates the candidate alone (a floor) passes
        ``("candidate",)``: no current task runs, ``current_scores`` is
        empty, the other ``current_*`` keys are absent, and
        ``evaluation_sides`` records the choice. The runs that must run
        interleave the sides inside each pairing, so a drift during the run
        (upstream load, rate limits) lands on both sides of a pair.
        """
        if not isinstance(candidate, HarnessCandidate):
            raise TypeError(f"harness evaluation requires HarnessCandidate, got {type(candidate).__name__}")
        sides = tuple(sides)
        if not sides or any(side not in EVALUATION_SIDES for side in sides):
            raise ValueError(f"sides must name one or both of {EVALUATION_SIDES}, got {sides!r}")
        trees = {"candidate": candidate.candidate_tree, "current": candidate.current_tree}
        requests = [
            (trees[side], task, repeat)
            for task in candidate.evaluation_tasks
            for repeat in range(self.task_repeats)
            for side in sides
        ]
        known = len(self.history.runs)
        if len(sides) == 2:
            records = self.run_pairs(requests, current=sides.index("current"), step=candidate.step)
        else:
            records = self.run(requests, step=candidate.step)
        new = {record.run_id for record in self.history.runs[known:]}
        runs = {side: records[offset :: len(sides)] for offset, side in enumerate(sides)}
        scores = {side: [record.score for record in runs[side]] for side in sides}
        tasks = candidate.evaluation_tasks
        metrics: dict[str, Any] = {
            # The run scores of each side, by task.
            **{
                f"{side}_scores": (
                    RolloutScores.by_task(tasks, scores[side]).to_json() if side in scores and tasks else []
                )
                for side in EVALUATION_SIDES
            },
            # Runs that failed or gave no answer: every failure except a scored run that exited nonzero.
            "run_failures": sum(
                record.failure is not None and record.failure.stage != "exit"
                for side in sides
                for record in runs[side]
            ),
            "task_repeats": self.task_repeats,
            "runs_run": len(new),
            "runs_cached": sum(record.run_id not in new for record in records),
        }
        for side in sides:
            metrics[f"{side}_residue"] = sum(record.residue for record in runs[side])
            metrics[f"{side}_score"] = math.fsum(score.value for score in scores[side] if score.value is not None)
            # Per agent sums over the side's runs, so a result says which agent did the work.
            metrics[f"{side}_agents"] = sum_agents(record.agents for record in runs[side])
            # Per run, in pairing order: the root's stage path and how its turn ended.
            metrics[f"{side}_paths"] = tuple(record.path for record in runs[side])
        if "candidate" in sides:
            # What the first candidate runs were graded on, so a rejected job names the task, the reply and why.
            metrics["candidate_runs"] = [
                {
                    "task": clip_record_text(record.task, RUN_SUMMARY_CHARS),
                    "score": record.score.to_json(),
                    "failure": (
                        None if record.failure is None else clip_record_text(record.failure.cause, RUN_SUMMARY_CHARS)
                    ),
                    "reply": None if record.reply is None else clip_record_text(record.reply, RUN_SUMMARY_CHARS),
                    "run": record.run_id,
                    # Only when missing, so a summary of an ordinary run keeps its shape.
                    **({} if record.transcript_read else {"transcript_read": False}),
                }
                for record in runs["candidate"][:RUN_SUMMARIES]
            ]
        if sides != EVALUATION_SIDES:
            metrics["evaluation_sides"] = list(sides)
        return EvaluationResult(evaluator="harness_runs", evaluator_version="2", metrics=metrics)


def require_repeats(repeats: int) -> None:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")


def run_requests(tree: HarnessTree, tasks: Sequence[str], repeats: int) -> list[tuple[HarnessTree, str, int]]:
    """The ``(tree, task, repeat)`` requests of ``repeats`` runs of ``tree`` on each task, task by task.

    ``ValueError`` when ``repeats`` is below 1.
    """
    require_repeats(repeats)
    return [(tree, task, repeat) for task in tasks for repeat in range(repeats)]


def keep_remote_record(archive: bytes, record_dir: Path) -> None:
    """Extract a remote worker's record archive into ``record_dir``, which must not exist yet.

    Extraction refuses path traversal, links that escape the directory and
    special files, so a remote record never merges into another one.
    """
    try:
        record_dir.mkdir(parents=True)
        with tarfile.open(fileobj=BytesIO(archive), mode="r:gz") as opened:
            opened.extractall(record_dir, filter="data")
    except (OSError, tarfile.TarError) as exc:
        raise TrajectoryKeepError(f"cannot keep remote run trajectory under {record_dir}: {exc}") from exc


__all__ = [
    "RUN_SUMMARIES",
    "RUN_SUMMARY_CHARS",
    "EvaluationContext",
    "HarnessCandidate",
    "HarnessCandidateEvaluator",
    "HarnessTaskEvaluator",
    "keep_remote_record",
]
