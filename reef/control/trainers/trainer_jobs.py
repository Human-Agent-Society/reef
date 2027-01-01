"""Job lifecycle, reconciliation, and commit preparation for ``Trainer``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from threading import Lock
from typing import Any

from reef.control.trainers.job_loop import JobCommit, JobLoop, JobLoopState
from reef.control.trainers.request_job_data import RequestJobData
from reef.control.trainers.trainer_types import PendingTrainingResult
from reef.core.training_request import TrainingRequest
from reef.core.work.training_requests import DataProgressSink
from reef.observability.operations import OperationMetrics
from reef.storage.scenario.records import RecordStore
from reef.train.component import JobCheckPendingError
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import TrainingCommit


class TrainerJobsBase(ABC):
    """The trainer that ``TrainerJobs`` runs the jobs of.

    Values: a trainer with these attributes and with the abstract members below: its lock, its algorithm state, its
    job loop, its job data and its record store, its commit bookkeeping, and what is on the way to its next commit
    (``pending_commit``): the reserved request while its job is submitted, then the result that waits for its commit.

    Purpose: ``Trainer`` implements it for its ``TrainerJobs`` collaborator.
    """

    _lock: Lock
    _state: dict[str, Any]
    _job_loop: JobLoop | None
    _records: RecordStore
    operations: OperationMetrics
    pending_commit: TrainingRequest | PendingTrainingResult | None
    recorded_result: TrainingCommit | None
    consumed_record_ids: set[str]
    job_check_waits: bool

    @property
    @abstractmethod
    def scenario(self) -> str:
        """The trainer's scenario."""

    @property
    @abstractmethod
    def trains(self) -> bool:
        """Whether the trainer trains: through a job loop."""

    @abstractmethod
    def accepts_job(self) -> bool:
        """Whether the trainer submits its next job now. The caller holds the lock."""

    @abstractmethod
    def algorithm_state_dict(self) -> Mapping[str, Any]:
        """The trainer's current algorithm state, for artifact metadata."""

    @abstractmethod
    def job_loop_required(self) -> JobLoop:
        """The trainer's job loop; raise ``RuntimeError`` for a trainer that does not train."""

    @abstractmethod
    def job_data_required(self) -> RequestJobData:
        """The trainer's job data; raise ``RuntimeError`` for a trainer that does not train."""

    @abstractmethod
    def request_failure(self, request_id: str) -> str | None:
        """What the failed step of the queued request ``request_id`` said, or None when it did not fail."""


class TrainerJobs:
    """Job polling, submission, cancellation, reconciliation, and commit preparation for ``Trainer``.

    Values: ``trainer`` is the owning trainer (``TrainerJobsBase``).

    Purpose: ``Trainer`` owns one as ``jobs`` to manage jobs and commits without mixin inheritance.
    """

    def __init__(self, trainer: TrainerJobsBase) -> None:
        self.trainer = trainer

    def poll_jobs(self, *, late_parent: Callable[[str, int], str] | None = None) -> TrainingCommit | None:
        """Read the progress of the running jobs. Return the next commit about one of them, or None: when a result
        waits for its commit or a request is reserved, when no job runs, and while every job runs with nothing new."""
        with self.trainer._lock:
            if self.trainer._job_loop is None or self.trainer.pending_commit is not None:
                return None
            observed_state = self.trainer._state
        # Reading a job's checkpoints can take a while: the trainer lock stays free, so status remains live.
        with self.trainer.operations.measure("execution"):
            polled = self.trainer._job_loop.poll(JobLoopState.from_dict(observed_state), late_parent=late_parent)
        with self.trainer._lock:
            # A new training start, or a reservation, since the poll read the state: the next cycle polls again.
            if polled is None or self.trainer._state is not observed_state or self.trainer.pending_commit is not None:
                return None
            self.trainer.pending_commit = PendingTrainingResult(polled.result)
            return polled.result

    def pending_result(self) -> TrainingCommit | None:
        """The result that waits for its commit, or None."""
        with self.trainer._lock:
            return (
                self.trainer.pending_commit.result
                if isinstance(self.trainer.pending_commit, PendingTrainingResult)
                else None
            )

    def reserve_job(self) -> TrainingRequest | None:
        """Reserve the request whose job the trainer submits next, or return the reserved one. Return None when the
        trainer accepts no job now (``accepts_job``), when no request waits, and while a result waits for its commit.
        The call reads and writes no data: ``submit_job`` does, so an error of the data or of a store finds the
        request reserved."""
        with self.trainer._lock:
            pending = self.trainer.pending_commit
            if pending is not None:
                return None if isinstance(pending, PendingTrainingResult) else pending
            if not self.trainer.accepts_job():
                return None
            request = self.trainer.job_data_required().next_request()
            if request is None:
                # The request of a job that waited for its check is gone, such as after it was cancelled.
                self.trainer.job_check_waits = False
                return None
            self.trainer.pending_commit = request
            return request

    def submit_job(
        self,
        request: TrainingRequest,
        *,
        start: str | None = None,
        train_from_artifact_id: str | None = None,
        progress_sink: DataProgressSink | None = None,
    ) -> TrainingCommit | None:
        """Write the data of ``request``, which ``reserve_job`` gave, submit its job, and return its commit. Return
        None while the training component waits for the check of the job (``JobCheckPendingError``): nothing is
        submitted, and the reservation is released without consuming a sample or a request, so the scenario's other
        operations and the commits of running jobs go on. The worker polls (``needs_polling``), and the next poll
        reserves the request and submits again: the request names the same job, whose check then has its answer.

        The job of a request that names ``train_from`` starts from ``start``, what ``import_start`` gave for that
        artifact. Any other job gives no ``start`` and continues the training start; ``train_from_artifact_id`` is
        then the artifact of the training start, which the job records for the job listing. ``progress_sink`` gets how
        far the write of the data is. A failed request
        (``request_failure``) submits no job: its commit consumes the request alone. After any error the request stays
        reserved, and the worker decides about it (``LocalTrainingWorkers.settle_submission_error``).
        """
        with self.trainer._lock:
            observed_state = self.trainer._state
        # Submitting a job writes its data directory, which can take a while.
        # Keep the request reserved, but release the trainer lock so status remains live.
        with self.trainer.operations.measure("execution"):
            failure = self.trainer.request_failure(request.id)
            if failure is not None:
                # Committed without a job: the failed request is consumed alone and the catalog row names why.
                skipped = TrainingCommit(dict(observed_state), {"skipped": "request failed", "error": failure})
                submitted: JobCommit | None = JobCommit(skipped, frozenset({request.id}))
            else:
                submitted = self.submit_to_job_loop(
                    observed_state,
                    request,
                    start=start,
                    train_from_artifact_id=train_from_artifact_id,
                    progress_sink=progress_sink,
                )
        if submitted is None:
            return None
        with self.trainer._lock:
            self.trainer.job_check_waits = False
            if self.trainer.pending_commit is not request:
                raise RuntimeError("trainer reservation changed while its step was being prepared")
            self.trainer.pending_commit = PendingTrainingResult(submitted.result, request, submitted.consumed_ids)
        return submitted.result

    def submit_to_job_loop(
        self,
        observed_state: Mapping[str, Any],
        request: TrainingRequest,
        *,
        start: str | None,
        train_from_artifact_id: str | None,
        progress_sink: DataProgressSink | None,
    ) -> JobCommit | None:
        """Submit the job of the reserved ``request`` through the job loop, from the trainer state ``observed_state``,
        and return the job loop's commit. The caller does not hold the lock.

        Return None when the training component waits for the check of the job (``JobCheckPendingError``): the
        reservation of ``request`` is released, and ``job_check_waits`` becomes True. Any other failure sets
        ``job_check_waits`` to False and propagates.
        """
        job_data = self.trainer.job_data_required()
        try:
            return self.trainer.job_loop_required().submit(
                JobLoopState.from_dict(observed_state),
                request,
                job_data.job_parameters(request),
                partial(job_data.write, sink=progress_sink),
                start=start,
                train_from=None if start is None else request.train_from,
                train_from_artifact_id=train_from_artifact_id,
            )
        except JobCheckPendingError:
            with self.trainer._lock:
                if self.trainer.pending_commit is request:
                    self.trainer.pending_commit = None
                self.trainer.job_check_waits = True
            return None
        except BaseException:
            with self.trainer._lock:
                self.trainer.job_check_waits = False
            raise

    def prepare_commit(
        self, result: TrainingCommit | None, correlation_metrics: Mapping[str, Any] | None = None
    ) -> PreparedCommit:
        """Prepare the pending result without exposing its state as committed.

        ``correlation_metrics`` are the experiment tracker's fields, which join the result's metrics in the commit.

        Consuming the request mutates the trainer's in-memory bookkeeping, so
        the prepared value is cached and reused after a publication retry. The
        trainer's algorithm state and pending reservation remain unchanged
        until :meth:`commit` is called after the scenario's artifact and commit
        record settle.
        """
        with self.trainer._lock:
            if self.trainer.pending_commit is None:
                if result is not None and result is self.trainer.recorded_result:
                    raise RuntimeError("training result is on record already: committing it again is a second commit")
                return PreparedCommit(algorithm_state=self.trainer.algorithm_state_dict())
            pending = self.trainer.pending_commit
            if isinstance(pending, TrainingRequest):
                if result is not None:
                    raise RuntimeError("training result does not match the pending commit")
                raise RuntimeError("the job of the reserved request has no result")
            if pending.result is not result:
                raise RuntimeError("training result does not match the pending commit")
            if pending.prepared_commit is not None:
                return pending.prepared_commit
            result = pending.result
            if not isinstance(result.state, Mapping):
                raise TypeError("training step state must be a mapping")
            job_data = self.trainer.job_data_required()
            if pending.request is not None:
                job_data.consume(pending.request.id)
            released = frozenset(job_data.requests.consumed)
            metrics = self.commit_metrics(result, pending.request, correlation_metrics)
            prepared = PreparedCommit(
                algorithm_state=dict(result.state),
                consumed_ids=pending.consumed_ids | released,
                released_ids=released,
                metrics=metrics or None,
                training_job_id=result.training_job_id,
                train_from=result.train_from,
                isolated=result.isolated,
            )
            self.trainer.pending_commit = replace(pending, prepared_commit=prepared)
            return prepared

    def commit_metrics(
        self,
        result: TrainingCommit,
        request: TrainingRequest | None,
        correlation_metrics: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """The metrics of the commit of ``result``: the result's metrics, then ``correlation_metrics``, the count of
        the scenario's evicted records when there are any, and ``request`` under
        ``training_request`` unless the result names one. The caller holds the lock."""
        metrics = {**dict(result.metrics), **dict(correlation_metrics or {})}
        loss = self.trainer._records.loss(self.trainer.scenario)
        if loss.record_count > 0:
            metrics.update({"records/evicted_count": loss.record_count, "records/data_incomplete": 1})
        if request is not None:
            # The step's own dict, when it wrote one, carries what its method added to ``requires``.
            metrics.setdefault("training_request", {"id": request.id, **request.to_json()})
        return metrics

    def settle_commit(self, prepared: PreparedCommit) -> None:
        """Expose one prepared state after its scenario commit has settled."""
        with self.trainer._lock:
            if self.trainer.pending_commit is None:
                return
            if (
                not isinstance(self.trainer.pending_commit, PendingTrainingResult)
                or self.trainer.pending_commit.prepared_commit is not prepared
            ):
                raise RuntimeError("prepared commit does not match the pending training commit")
            self.trainer.job_data_required().requests.release(prepared.released_ids)
            self.trainer._state = dict(prepared.algorithm_state)
            self.trainer.consumed_record_ids.update(prepared.consumed_ids)
            self.trainer.recorded_result = self.trainer.pending_commit.result
            self.trainer.pending_commit = None

    def cancel_job(self) -> None:
        """Cancel the running training jobs at their component; nothing for a trainer without one."""
        if self.trainer._job_loop is None:
            return
        with self.trainer._lock:
            state = JobLoopState.from_dict(self.trainer._state)
        self.trainer._job_loop.cancel(state)
