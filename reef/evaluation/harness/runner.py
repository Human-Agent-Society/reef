"""Run and score harness runs in a pool of worker processes.

:class:`TaskEvaluationWorker` runs one run of a rendered tree and
scores it with the deployment's :class:`TaskScorer`.
:class:`EvaluationWorkerPool` runs those workers on the executor that
:func:`evaluation_selection` chooses from ``execution.evolution``. The pool
returns results in submission order and never runs failed work again.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import tarfile
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from threading import Lock

from reef.core.closing import CloseErrors
from reef.evaluation.harness.scoring import (
    OUTPUT_STAGE,
    TIMEOUT_STAGE,
    FailureObservation,
    ScoredRun,
    TaskScorer,
    VerifierFailedError,
)
from reef.execution.executor.base import Executor, ExecutorLaunch, WorkerSpec
from reef.execution.executor.config import (
    ExecutorSelection,
    ExecutorSettings,
    local_gpu_assignments,
    select_executor,
    worker_requirements,
)
from reef.execution.executor.failure import ExecutorFailedError
from reef.execution.executor.idle import run_on_idle_workers
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.requirements import ExecutionRequirements
from reef.execution.executor.uniproc import UniProcExecutor
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope, ProcessScopeClosedError
from reef.execution.sandbox.process import RUN_OWNER_LEASE, ProgramExecutor
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.runs.run import (
    TaskOutputError,
    TaskResult,
    TaskRunError,
    TaskTimeoutError,
    keep_trajectory,
    run_task,
)
from reef.harness.runs.trajectory import (
    TrajectoryError,
    failed_trial_error,
    final_assistant_text,
    reader_for,
    root_header,
    stage_path,
)
from reef.harness.tree.checks import clip_record_text
from reef.protocol.evaluation.scores import RolloutScore

#: The record file beside one evaluation run's kept trajectory.
RECORD_RUN_FILE = "run.json"
#: Bounded wait for a worker's active local/remote executions to stop when cancelled
#: (above E2B's 30 s sandbox deletion timeout plus local process-stop time).
WORKER_CANCEL_TIMEOUT_SECONDS = 40.0
#: Slight buffer above ``WORKER_CANCEL_TIMEOUT_SECONDS`` for the Ray cancel RPC round-trip.
RAY_CANCEL_TIMEOUT_SECONDS = 45.0


@dataclass(frozen=True)
class TaskRun:
    """One run to run: a rendered tree, the task, and the directory that keeps its record.

    Values: ``files`` maps each rendered path to its text; ``task`` is the
    prompt or the task directory the run plays; ``record_dir`` is ``None``,
    which keeps no record, or an absent or empty directory that receives the
    run's trajectory files and ``run.json``.
    Purpose: the evaluator makes one per ``RolloutRequest`` it runs; the worker
    pool runs it.
    """

    files: Mapping[str, str]
    task: str
    record_dir: Path | None


@dataclass(repr=False)
class TaskEvaluationWorker:
    """Run and score one run in a worker process.

    Values: the adapter ``descriptor``, the deployment's ``scorer``, the
    installed ``binary`` (``None`` for the adapter's own), the run
    ``timeout`` in seconds, the ``executor`` the task runs in, and
    ``forbid_residue``, which scores a littering run 0.
    ``owner_lease`` marks the run's processes as owned by this worker.
    ``transfer_records`` returns the record as an archive, for a worker that
    does not share the driver's file system.
    Purpose: the worker pool builds one per worker; only run and scorer
    state crosses the process boundary, never the method.
    """

    descriptor: AdapterDescriptor
    scorer: TaskScorer
    binary: str | None
    timeout: float
    executor: ProgramExecutor
    forbid_residue: bool
    owner_lease: bool = False
    transfer_records: bool = False

    def __post_init__(self) -> None:
        self.executor.preflight()
        self.init_cancel_state()

    def init_cancel_state(self) -> None:
        self.cancel_lock = Lock()
        self.active_scopes: set[ProcessScope] = set()
        self.cancelled = False

    def __getstate__(self) -> dict[str, object]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if key not in ("cancel_lock", "active_scopes", "cancelled")
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self.init_cancel_state()

    def cancel(self, *, timeout_seconds: float = WORKER_CANCEL_TIMEOUT_SECONDS) -> None:
        """Stop every active run on this worker and wait for its local or remote cleanup."""
        with self.cancel_lock:
            self.cancelled = True
            scopes = tuple(self.active_scopes)
        deadline = time.monotonic() + timeout_seconds
        for scope in scopes:
            scope.request_stop()

        def wait_scope(scope: ProcessScope, remaining: float) -> None:
            if not scope.wait_closed(remaining):
                raise TimeoutError(f"evaluation worker scope did not close within {timeout_seconds}s")

        errors = CloseErrors()
        for scope in scopes:
            remaining = max(0.0, deadline - time.monotonic())
            errors.attempt(wait_scope, scope, remaining)
        errors.raise_first()

    def run(self, task_run: TaskRun, models: ModelBindings) -> ScoredRun:
        """The scored run; a remote worker keeps the record on its side and returns it as an archive."""
        scope = ProcessScope()
        parent_scope = CURRENT_PROCESS_SCOPE.get()
        if parent_scope is not None:
            try:
                parent_scope.attach(scope)
            except ProcessScopeClosedError as exc:
                raise RuntimeError("evaluation worker was cancelled") from exc
        with self.cancel_lock:
            if self.cancelled:
                scope.request_stop()
                raise RuntimeError("evaluation worker was cancelled")
            self.active_scopes.add(scope)
        scope_token = CURRENT_PROCESS_SCOPE.set(scope)
        try:
            if not self.transfer_records or task_run.record_dir is None:
                return self.run_and_score(task_run.files, task_run.task, task_run.record_dir, models)
            # A remote worker must not read the driver's path as a local path.
            with tempfile.TemporaryDirectory(prefix="reef-worker-record-") as temporary:
                record_dir = Path(temporary) / "run"
                scored = self.run_and_score(task_run.files, task_run.task, record_dir, models)
                buffer = BytesIO()
                with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
                    archive.add(record_dir, arcname=".")
                return replace(scored, record_archive=buffer.getvalue())
        finally:
            CURRENT_PROCESS_SCOPE.reset(scope_token)
            with self.cancel_lock:
                self.active_scopes.discard(scope)

    def run_and_score(
        self, files: Mapping[str, str], task: str, record_dir: Path | None, models: ModelBindings
    ) -> ScoredRun:
        """Score one run; a failed score marks a run that the environment could not run.

        A run that started and passed its time limit scores 0: it gave no answer in the time that the task allows.
        A run that left a log or files that Reef cannot read also scores 0: its own processes wrote them, so a run
        cannot take a 0 back with them.

        The failure observation keeps the stage and the cause that the
        exception would otherwise discard. A native turn that ended on an
        error scores 0; any other nonzero exit still scores and is observed
        beside the score. ``record_dir`` receives the trajectory files only
        after the run is confirmed not cancelled (staged in a temporary
        directory first), so cancellation never leaves an orphan
        ``record_dir`` on disk; a copy that fails is
        not a run failure and propagates, so the job stops instead of
        scoring a result that a disk error shaped.
        """
        scope = CURRENT_PROCESS_SCOPE.get()
        token = RUN_OWNER_LEASE.set(self.owner_lease)
        with (
            tempfile.TemporaryDirectory(prefix="reef-run-record-")
            if record_dir is not None
            else contextlib.nullcontext()
        ) as staged_parent:
            staged_dir = None if staged_parent is None else Path(staged_parent) / "run"
            try:
                result = run_task(
                    self.descriptor,
                    files,
                    task,
                    binary=self.binary,
                    timeout=self.timeout,
                    executor=self.executor,
                    keep_dir=staged_dir,
                )
            except TaskRunError as error:
                if scope is not None and scope.closed:
                    raise RuntimeError("evaluation worker was cancelled") from error
                if isinstance(error, TaskTimeoutError):
                    score, stage = RolloutScore.scored(0.0), TIMEOUT_STAGE
                elif isinstance(error, TaskOutputError):
                    score, stage = RolloutScore.scored(0.0), OUTPUT_STAGE
                else:
                    score, stage = RolloutScore.failed(), "launch"
                scored = ScoredRun(score, FailureObservation(task=task, stage=stage, cause=str(error)))
                if record_dir is not None and staged_dir is not None:
                    keep_trajectory(staged_dir, record_dir)
                write_run_record(record_dir, task, None, scored)
                return scored
            except TrajectoryError as error:
                if scope is not None and scope.closed:
                    raise RuntimeError("evaluation worker was cancelled") from error
                scored = ScoredRun(
                    RolloutScore.failed(), FailureObservation(task=task, stage="trajectory", cause=str(error))
                )
                if record_dir is not None and staged_dir is not None:
                    keep_trajectory(staged_dir, record_dir)
                write_run_record(record_dir, task, None, scored)
                return scored
            finally:
                RUN_OWNER_LEASE.reset(token)
            if scope is not None and scope.closed:
                raise RuntimeError("evaluation worker was cancelled")
            scored = self.score_result(result, task, models)
            if scope is not None and scope.closed:
                raise RuntimeError("evaluation worker was cancelled")
            if record_dir is not None and staged_dir is not None:
                keep_trajectory(staged_dir, record_dir)
            write_run_record(record_dir, task, result, scored)
            return scored

    def score_result(self, result: TaskResult, task: str, models: ModelBindings) -> ScoredRun:
        """The score and the observations of a run that completed."""
        residue = len(result.residue)
        # The run's own format: another format's lines can look alike (a pi session also starts with a session line).
        agents = reader_for(self.descriptor.trajectory_format).agent_work(result.trajectory)
        path = stage_path(result.trajectory)
        if residue and self.forbid_residue:
            cause = f"{residue} file(s) outside the cleanup whitelist: {result.residue[0]}"
            return ScoredRun(
                RolloutScore.scored(0.0),
                FailureObservation(task=task, stage="residue", cause=cause),
                residue,
                agents,
                path,
            )
        # Only the runner of a task directory writes this row itself. Any other log is the agent's own, and the agent
        # could void its 0 with such a row.
        trial_error = failed_trial_error(result.trajectory) if self.descriptor.takes_task_directory else ""
        if trial_error:
            # The trial never ran (the image did not build, the agent could not
            # start): the environment did not run it, so it counts for neither side.
            return ScoredRun(
                RolloutScore.failed(),
                FailureObservation(task=task, stage="trial", cause=trial_error),
                residue,
                agents,
                path,
            )
        if path.get("error") is not None:
            # The native loop ended its turn on an error (a tree that cannot load, a graph that cannot run, an
            # agent whose failure ended the run): nothing it wrote is an answer, and the tree caused it, so it
            # scores 0.
            error = path["error"]
            cause = f"{error.get('code', 'error')}: {error.get('message', '')}".strip(": ")
            if path.get("errored_agent"):
                cause = f"agent {path['errored_agent']}: {cause}"
            # A loop turn walks no graph: the failure names the loop when the root's header does.
            stage = "loop" if root_header(result.trajectory).get("loop") else "graph"
            return ScoredRun(
                RolloutScore.scored(0.0),
                FailureObservation(task=task, stage=stage, cause=cause),
                residue,
                agents,
                path,
            )
        try:
            score = float(self.scorer.score_with_models(task, result, models))
        except VerifierFailedError as error:
            # The verifier ran and gave no reward: a score of 0 would judge the tree for the verifier's fault.
            return ScoredRun(
                RolloutScore.failed(),
                FailureObservation(task=task, stage="verifier", cause=str(error)),
                residue,
                agents,
                path,
            )
        if not math.isfinite(score):
            raise ValueError(f"run scorer returned a non-finite score {score!r} for task {task!r}")
        reply = final_assistant_text(result.trajectory)
        if result.exit_code != 0:
            stderr_lines = result.stderr.strip().splitlines()
            cause = f"exit {result.exit_code}: {stderr_lines[-1] if stderr_lines else ''}".strip()
            return ScoredRun(
                RolloutScore.scored(score),
                FailureObservation(task=task, stage="exit", cause=cause),
                residue,
                agents,
                path,
                reply,
            )
        # An empty trajectory is no failure: a grader that reads files scored the run as it stands. The record
        # still says no transcript was read, so a low score that a text grader gave is not blamed on the request.
        return ScoredRun(
            RolloutScore.scored(score), None, residue, agents, path, reply, transcript_read=bool(result.trajectory)
        )


def write_run_record(record_dir: Path | None, task: str, result: TaskResult | None, scored: ScoredRun) -> None:
    """``run.json`` beside the kept trajectory: what the scorer saw, so a result can be derived again.

    A run without a record directory keeps no record."""
    if record_dir is None:
        return
    record = {
        "task": clip_record_text(task),
        "score": scored.score.to_json(),
        "failure": None if scored.failure is None else scored.failure.to_dict(),
        "path": scored.path,
        "exit_code": None if result is None else result.exit_code,
        "stdout": None if result is None else clip_record_text(result.stdout),
        "stderr": None if result is None else clip_record_text(result.stderr),
        "residue": None if result is None else [clip_record_text(str(path)) for path in result.residue],
    }
    # A run that never wrote an event has no trajectory copy, so the directory may not exist yet.
    record_dir.mkdir(parents=True, exist_ok=True)
    with open(record_dir / RECORD_RUN_FILE, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=2, default=str) + "\n")


@dataclass(frozen=True)
class BatchRuns:
    """The outcome of one batch of runs of an ``EvaluationWorkerPool``.

    Values: ``count`` is the number of runs of the batch, a non-negative int. ``finished`` maps the position of
    each run that finished, from 0 in submission order, to its scored run; each position is less than ``count``.
    ``error`` is the first error, in submission order, that a run of the batch raised. It is None exactly when
    every run finished, so that ``finished`` then has ``count`` runs.
    Operations: ``scored()`` is the scored runs in submission order; it raises ``error`` when a run raised.
    Purpose: ``EvaluationWorkerPool.run_batch`` makes it. The evaluator adds the finished runs to its history before
    it raises ``error``, so that a later call does not run them again.
    """

    count: int
    finished: Mapping[int, ScoredRun]
    error: Exception | None

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError("a batch has a non-negative number of runs")
        if any(not 0 <= position < self.count for position in self.finished):
            raise ValueError("a finished run has a position of its batch")
        if (self.error is None) != (len(self.finished) == self.count):
            raise ValueError("a batch has an error exactly when a run did not finish")

    def scored(self) -> list[ScoredRun]:
        if self.error is not None:
            raise self.error
        return [self.finished[position] for position in range(self.count)]


class EvaluationWorkerPool:
    """One lazy, fixed-size group of run workers per scenario; it never runs failed work again.

    Values: ``selection`` and ``requirements`` choose the executor and its
    worker count; ``worker`` is the worker each slot runs. The executor starts
    on the first call. After a failure that a later call cannot recover from,
    the pool is closed and refuses work.
    Purpose: the evaluator owns one and runs every run through it.
    """

    def __init__(self, selection: ExecutorSelection, requirements: ExecutionRequirements, worker: WorkerSpec):
        self.selection = selection
        self.requirements = requirements
        self.worker = worker
        self.executor: Executor | None = None
        self.lock = Lock()
        #: Guards ``closed``, ``executor``, ``active_scope`` and ``shutdown_started`` without blocking on an active batch holding ``lock``.
        self.state_lock = Lock()
        self.active_scope: ProcessScope | None = None
        self.closed = False
        self.shutdown_started = False
        self.shutdown_done = threading.Event()

    def run(self, task_runs: Sequence[TaskRun], models: ModelBindings) -> list[ScoredRun]:
        """Run every run and return the scored runs in submission order.

        A batch drains before the next one starts, scorer errors included. The
        first error of a batch is raised after every run of the batch has
        finished.
        """
        return self.run_batch(task_runs, models).scored()

    def run_batch(self, task_runs: Sequence[TaskRun], models: ModelBindings) -> BatchRuns:
        """Run every run and return the batch: the runs that finished, and the first error of a run that raised.

        Each run goes to the first idle worker (``run_on_idle_workers``).

        A batch drains before the next one starts, scorer errors included. An error that is no run's error is
        raised: a closed pool, an executor that does not start, and a submission that fails.
        """
        with self.lock:
            with self.state_lock:
                closed = self.closed
                executor = self.executor
            if closed:
                if executor is not None and executor.failure is not None:
                    executor.check_health()
                raise RuntimeError("evolution worker pool is closed")
            if not task_runs:
                return BatchRuns(0, {}, None)
            batch_scope = ProcessScope()
            parent_scope = CURRENT_PROCESS_SCOPE.get()
            if parent_scope is not None:
                try:
                    parent_scope.attach(batch_scope)
                except ProcessScopeClosedError as exc:
                    with self.state_lock:
                        self.closed = True
                    raise RuntimeError("evolution worker pool is closed") from exc
            with self.state_lock:
                if self.closed:
                    batch_scope.request_stop()
                    raise RuntimeError("evolution worker pool is closed")
                self.active_scope = batch_scope

            def stop_batch(active_executor: Executor) -> None:
                batch_scope.request_stop()
                try:
                    self.finish_shutdown(active_executor)
                finally:
                    batch_scope.wait_closed()

            scope_token = CURRENT_PROCESS_SCOPE.set(batch_scope)
            try:
                if executor is None:
                    config = evaluation_executor_config(self.selection, self.requirements, self.worker)
                    try:
                        executor = Executor.create(config)
                    except BaseException:
                        with self.state_lock:
                            self.closed = True
                        batch_scope.request_stop()
                        batch_scope.wait_closed()
                        raise
                    with self.state_lock:
                        aborted = self.closed
                        if not aborted:
                            self.executor = executor
                    if aborted:
                        stop_batch(executor)
                        raise RuntimeError("evolution worker pool is closed")
                try:
                    outcomes = run_on_idle_workers(
                        executor, self.requirements.workers, "run", [(task_run, models) for task_run in task_runs]
                    )
                except BaseException:
                    # A batch that stopped partway cannot be run again safely, so the pool retires.
                    with self.state_lock:
                        self.closed = True
                    stop_batch(executor)
                    raise
                with self.state_lock:
                    closed = self.closed
                if closed:
                    stop_batch(executor)
                    raise RuntimeError("evolution worker pool is closed")
                first_error = outcomes.errors[min(outcomes.errors)] if outcomes.errors else None
                return BatchRuns(len(task_runs), outcomes.results, first_error)
            finally:
                CURRENT_PROCESS_SCOPE.reset(scope_token)
                with self.state_lock:
                    if self.active_scope is batch_scope:
                        self.active_scope = None

    def can_run(self) -> bool:
        """Whether the pool can still run work: it is not closed, and its executor has no failure.

        The pool never restarts a failed worker, so its owner replaces it: ``HarnessTrainingComponent.backend_for``
        builds a new backend, with a new pool, for the next job.
        """
        with self.state_lock:
            if self.closed:
                return False
            executor = self.executor
            return executor is None or executor.failure is None

    def shutdown_executor(self, executor: Executor) -> None:
        try:
            try:
                if isinstance(executor, RayExecutor) and executor.failure is None:
                    try:
                        executor.collective_rpc_in_group("cancel", "cancel", timeout=RAY_CANCEL_TIMEOUT_SECONDS)
                    except (TimeoutError, ExecutorFailedError, RuntimeError, OSError):
                        logging.getLogger(__name__).warning(
                            "failed to cancel Ray evaluation workers before shutdown",
                            exc_info=True,
                        )
            finally:
                executor.shutdown()
        finally:
            self.shutdown_done.set()

    def finish_shutdown(self, executor: Executor) -> None:
        with self.state_lock:
            if self.shutdown_started:
                start = False
            else:
                self.shutdown_started = True
                start = True
        if start:
            self.shutdown_executor(executor)
        elif not isinstance(executor, UniProcExecutor):
            # Keep in-process pure-Python cancellations non-blocking; their scope wait already reaps subprocesses.
            self.shutdown_done.wait()

    def cancel(self) -> None:
        """Retire the pool without waiting for an active batch holding ``self.lock``.

        Stops the active batch scope first so an in-process worker's local or remote
        execution is cancelled before shutting down the executor on a daemon thread.
        """
        with self.state_lock:
            if self.closed:
                return
            self.closed = True
            executor = self.executor
            scope = self.active_scope
            start_shutdown = executor is not None and not self.shutdown_started
            if start_shutdown:
                self.shutdown_started = True
        if scope is not None:
            scope.request_stop()
        if start_shutdown and executor is not None:
            threading.Thread(
                target=self.shutdown_executor,
                args=(executor,),
                name="reef-eval-pool-cancel",
                daemon=True,
            ).start()

    def close(self) -> None:
        with self.state_lock:
            self.closed = True
            executor = self.executor
        if executor is not None:
            self.finish_shutdown(executor)


def evaluation_selection(
    scorer: TaskScorer, settings: ExecutorSettings
) -> tuple[ExecutorSelection, ExecutionRequirements]:
    """The executor and the worker requirements of the run pool, from ``execution.evolution`` and the scorer."""
    declared = scorer.execution_requirements()
    if not isinstance(declared, ExecutionRequirements):
        raise TypeError("TaskScorer.execution_requirements must return ExecutionRequirements")
    requirements = worker_requirements(settings, declared)
    gpus = requirements.gpus_per_worker
    configured_gpus = settings.options.get("num_gpus", gpus)
    if configured_gpus != gpus:
        raise ValueError(
            "declare GPU needs through execution.evolution.resources.gpus_per_worker, not executor.options.num_gpus"
        )
    if settings.options.get("num_cpus", requirements.cpus_per_worker) != requirements.cpus_per_worker:
        raise ValueError(
            "declare CPU needs through execution.evolution.resources.cpus_per_worker, not executor.options.num_cpus"
        )
    runtime_env = settings.options.get("runtime_env", {})
    if not isinstance(runtime_env, dict):
        raise ValueError("evolution executor runtime_env must be an object")
    if "CUDA_VISIBLE_DEVICES" in runtime_env.get("env_vars", {}):
        raise ValueError(
            "Ray owns evolution worker CUDA visibility; declare execution.evolution.resources.gpus_per_worker"
        )
    if settings.options.get("max_restarts", 0) != 0 or settings.options.get("max_task_retries", 0) != 0:
        raise ValueError("evolution executors must not replay evaluations")
    return select_executor(settings, role="evolution", requirements=requirements), requirements


def evaluation_executor_config(
    selection: ExecutorSelection, requirements: ExecutionRequirements, worker: WorkerSpec
) -> ExecutorLaunch:
    """The executor configuration of the run pool: one copy of ``worker`` per worker slot."""
    backend = Executor.get_class(selection.settings.backend)
    options = dict(selection.settings.options)
    if issubclass(backend, RayExecutor) or (
        selection.settings.backend not in ("uni", "mp")
        and (requirements.gpus_per_worker or selection.settings.resources.cpus_per_worker is not None)
    ):
        options = {**options, "num_cpus": requirements.cpus_per_worker, "num_gpus": requirements.gpus_per_worker}
    if issubclass(backend, RayExecutor):
        existing_groups = options.get("concurrency_groups", {})
        if not isinstance(existing_groups, Mapping):
            raise ValueError("evolution executor concurrency_groups must be an object")
        options = {
            **options,
            "concurrency_groups": {**existing_groups, "cancel": existing_groups.get("cancel", 1)},
        }
    logging.getLogger(__name__).info(
        "evolution: executor=%s workers=%s gpus_per_worker=%s (%s)",
        selection.settings.backend,
        requirements.workers,
        requirements.gpus_per_worker,
        selection.reason,
    )
    workers = (worker,) * requirements.workers
    if selection.settings.backend == "mp" and requirements.gpus_per_worker:
        workers = tuple(
            replace(worker, options={"cuda_visible_devices": ",".join(devices)})
            for devices in local_gpu_assignments(requirements)
        )
    return ExecutorLaunch(backend=backend, options=options, workers=workers)


__all__ = [
    "RECORD_RUN_FILE",
    "EvaluationWorkerPool",
    "TaskEvaluationWorker",
    "TaskRun",
    "evaluation_executor_config",
    "evaluation_selection",
    "write_run_record",
]
