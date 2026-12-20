"""Job lifecycle, reconciliation, and commit preparation for ``Trainer``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import replace
from threading import Lock
from typing import Any

from reef.control.recipe.interface import CallFinished
from reef.control.recipe.run_state import RunState, call_id_for, training_end
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer_types import CommittedJob, JobDataReservation, PendingTrainingResult
from reef.observability.operations import OperationMetrics
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import JobDataRef
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.records import RecordStore
from reef.train.component import JobCheckPendingError
from reef.train.types import PreparedCommit, TrainingCommit


class TrainerJobsBase(ABC):
    """The trainer that ``TrainerJobs`` runs the jobs of.

    Values: a trainer with these attributes and with the abstract members below: its lock, its algorithm state, its
    job loop, its pipeline and its record store, its commit bookkeeping, and the reservation or the result that waits
    for its commit (``pending_commit``).

    Purpose: ``Trainer`` implements it for its ``TrainerJobs`` collaborator.
    """

    _lock: Lock
    _state: dict[str, Any]
    _job_loop: JobLoop | None
    _pipeline: TrainingPipeline
    _records: RecordStore
    _data_sequence: int
    _data_offset: int
    operations: OperationMetrics
    pending_commit: JobDataReservation | PendingTrainingResult | None
    recorded_result: TrainingCommit | None
    committed_jobs: Mapping[str, CommittedJob]
    consumed_record_ids: set[str]
    committed_record_ids: set[str]
    job_samples: int | None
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

    @property
    @abstractmethod
    def pending_job_directory(self) -> JobDataRef | None:
        """The job data directory that the pipeline wrote for the reserved data, or None."""


class TrainerJobs:
    """Job polling, submission, cancellation, reconciliation, and commit preparation for ``Trainer``.

    Values: ``trainer`` is the owning trainer (``TrainerJobsBase``).

    Purpose: ``Trainer`` owns one as ``jobs`` to manage jobs and commits without mixin inheritance.
    """

    def __init__(self, trainer: TrainerJobsBase) -> None:
        self.trainer = trainer

    def reconcile_training(self, history: Sequence[CommitRecord]) -> None:
        """Finish an acknowledged training step whose terminal commit the runner missed.

        A job can end before the pipeline reads its request ID, including on recovery. A cancelled request can
        commit without a job. Answer only the outstanding call, so the samples stage sees each job end once.
        The caller holds the trainer lock and has read the job IDs and artifacts of this history.
        """
        stored = self.trainer._pipeline.read_state(self.trainer._pipeline.run_key)
        if not isinstance(stored, Mapping):
            return
        for run in RunState.from_json(stored).attempts():
            self.reconcile_attempt(run, history)

    def reconcile_attempt(self, run: RunState, history: Sequence[CommitRecord]) -> None:
        """Match a single acknowledged training attempt to its terminal commit."""
        request_id = run.request_id
        if run.status != "running" or request_id is None:
            return
        for record in reversed(history):
            metrics = record.metrics or {}
            if record.training_job_id is None:
                request = metrics.get("training_request")
                if (
                    isinstance(request, Mapping)
                    and request.get("id") == request_id
                    and metrics.get("skipped") == "request failed"
                ):
                    self.trainer._pipeline.give(
                        CallFinished(
                            call_id_for(self.trainer._pipeline.run_key, run),
                            error=str(metrics["error"]),
                            request_id=request_id,
                        )
                    )
                    return
                continue
            job = self.trainer.committed_jobs.get(record.training_job_id)
            if job is None or job.request_id != request_id:
                continue
            state = JobLoopState.from_dict(record.algorithm_state or {})
            if state.last_job is not None and state.last_job.job_id == record.training_job_id:
                self.trainer._pipeline.give(
                    training_end(
                        call_id_for(self.trainer._pipeline.run_key, run), request_id, state.last_job, job.artifact_id
                    )
                )
            return

    def poll_jobs(self) -> TrainingCommit | None:
        """Read the progress of the running jobs. Return the next commit about one of them, or None: when a result
        waits for its commit or job data is reserved, when no job runs, and while every job runs with nothing new."""
        with self.trainer._lock:
            if self.trainer._job_loop is None or self.trainer.pending_commit is not None:
                return None
            observed_state = self.trainer._state
        # Reading a job's checkpoints can take a while: the trainer lock stays free, so status remains live.
        with self.trainer.operations.measure("execution"):
            polled = self.trainer._job_loop.poll(JobLoopState.from_dict(observed_state))
        with self.trainer._lock:
            # A new training start, or a reservation, since the poll read the state: the next cycle polls again.
            if polled is None or self.trainer._state is not observed_state or self.trainer.pending_commit is not None:
                return None
            self.trainer.pending_commit = PendingTrainingResult(data=None, result=polled.result)
            return polled.result

    def pending_result(self) -> TrainingCommit | None:
        """The result that waits for its commit, or None."""
        with self.trainer._lock:
            return (
                self.trainer.pending_commit.result
                if isinstance(self.trainer.pending_commit, PendingTrainingResult)
                else None
            )

    def reserve_job(self, *, automatic_jobs: bool = True) -> JobData | None:
        """Reserve the data of the job that the trainer submits next, or return the reserved data. Return None when
        the trainer accepts no job now (``accepts_job``), when no job data is ready, and while a result waits for
        its commit. Without ``automatic_jobs``, only a request's job data is ready."""
        with self.trainer._lock:
            if isinstance(self.trainer.pending_commit, PendingTrainingResult):
                return None
            if self.trainer.pending_commit is None and not self.trainer.accepts_job():
                return None
            return self.reserve_job_data(automatic_jobs)

    def submit_job(
        self, data: JobData, *, start: str | None = None, train_from_artifact_id: str | None = None
    ) -> TrainingCommit | None:
        """Submit the job of ``data``, which ``reserve_job`` gave, and return its commit. Return None while the
        training component waits for the check of the job (``JobCheckPendingError``): nothing is submitted, and the
        reservation is released without consuming a sample or a request, so the scenario's other operations and the
        commits of running jobs go on. The worker polls (``needs_polling``), and the next poll reserves the data
        and submits again: the same data names the same job, whose check then has its answer.

        The job of a request that names ``train_from`` starts from ``start``, what ``import_start`` gave for that
        artifact. Any other job gives no ``start`` and continues the training start; ``train_from_artifact_id`` is
        then the artifact of the training start, which the job records for the job listing. A failed request
        (``request_failure``) submits no job: its commit consumes the request alone.
        """
        with self.trainer._lock:
            observed_state = self.trainer._state
        # Submitting a job writes its data directory, which can take a while.
        # Keep the job data reserved, but release the trainer lock so status remains live.
        with self.trainer.operations.measure("execution"):
            failure = None if data.request is None else self.trainer._pipeline.request_failure(data.request.id)
            if data.request is not None and failure is not None:
                # Committed without a job: the failed request is consumed alone and the catalog row names why.
                result = self.skip_failed_request(data, data.request.id, failure)
            else:
                submitted = self.submit_to_job_loop(
                    observed_state, data, start=start, train_from_artifact_id=train_from_artifact_id
                )
                if submitted is None:
                    return None
                result = submitted
        with self.trainer._lock:
            self.trainer.job_check_waits = False
            reservation = self.trainer.pending_commit
            if not isinstance(reservation, JobDataReservation) or reservation.data_id != data.data_id:
                raise RuntimeError("trainer reservation changed while its step was being prepared")
            self.trainer.pending_commit = PendingTrainingResult(
                data=data, result=result, consumed_ids=reservation.consumed_ids
            )
            return result

    def submit_to_job_loop(
        self,
        observed_state: Mapping[str, Any],
        data: JobData,
        *,
        start: str | None,
        train_from_artifact_id: str | None,
    ) -> TrainingCommit | None:
        """Submit the job of the reserved ``data`` through the job loop, from the trainer state ``observed_state``,
        and return the job loop's commit. The caller does not hold the lock.

        Return None when the training component waits for the check of the job (``JobCheckPendingError``): the
        reservation of ``data`` is released, and ``job_check_waits`` becomes True. Any other failure sets
        ``job_check_waits`` to False and propagates.
        """
        try:
            return (
                self.trainer.job_loop_required()
                .submit(
                    JobLoopState.from_dict(observed_state),
                    data,
                    self.trainer._pipeline.job_data.parameters,
                    start=start,
                    train_from=None if start is None or data.request is None else data.request.train_from,
                    train_from_artifact_id=train_from_artifact_id,
                    directory=self.trainer.pending_job_directory,
                )
                .result
            )
        except JobCheckPendingError:
            with self.trainer._lock:
                reservation = self.trainer.pending_commit
                if isinstance(reservation, JobDataReservation) and reservation.data_id == data.data_id:
                    self.trainer._pipeline.release_job_data(data.data_id)
                    self.trainer.pending_commit = None
                self.trainer.job_check_waits = True
            return None
        except BaseException:
            with self.trainer._lock:
                self.trainer.job_check_waits = False
            raise

    def advance_job(self, *, train_from_artifact_id: str | None = None) -> TrainingCommit | None:
        """Move the trainer's jobs forward and return the next commit, if any: the result that waits for its commit,
        else news of a running job (``poll_jobs``), else the submission of the next job, which continues the
        training start (``reserve_job``, ``submit_job``). A scenario gives the job of a request that names
        ``train_from`` its own start (``Scenario.prepare_job``)."""
        result = self.pending_result() or self.poll_jobs()
        if result is not None or not self.trainer.trains:
            return result
        data = self.reserve_job()
        return None if data is None else self.submit_job(data, train_from_artifact_id=train_from_artifact_id)

    def skip_failed_request(self, data: JobData, request_id: str, error: str) -> TrainingCommit:
        """Consume the request alone; the samples of its job data stay untrained."""
        with self.trainer._lock:
            pending = self.trainer.pending_commit
            if not isinstance(pending, JobDataReservation) or pending.data_id != data.data_id:
                raise RuntimeError("trainer reservation changed while its request was being skipped")
            self.trainer._pipeline.release_job_data(data.data_id)
            self.trainer.pending_commit = replace(
                pending, consumed_ids=self.trainer._pipeline.discard_request(request_id)
            )
        return TrainingCommit(dict(self.trainer._state), {"skipped": "request failed", "error": error})

    def reserve_job_data(self, automatic_jobs: bool = True) -> JobData | None:
        """Return the reserved job data, or reserve the next data when the pipeline is ready. The caller holds the
        lock."""
        if self.trainer.pending_commit is not None:
            return self.trainer.pending_commit.data
        # The record selection makes the samples (``produce_samples``); the cycle only reads the sample store.
        # Without a sample count the pipeline starts no automatic job (``TrainingPipeline.holds_job_data``).
        sample_count = self.trainer.job_samples if automatic_jobs else None
        if not (self.trainer.trains and self.trainer._pipeline.ready(sample_count)):
            # The data of a job that waited for its check is gone, such as after its request was cancelled.
            self.trainer.job_check_waits = False
            return None
        data = self.trainer._pipeline.build_job_data(sample_count)
        self.trainer.pending_commit = JobDataReservation(data)
        return data

    def prepare_commit(
        self, result: TrainingCommit | None, correlation_metrics: Mapping[str, Any] | None = None
    ) -> PreparedCommit:
        """Prepare the pending result without exposing its state as committed.

        ``correlation_metrics`` are the experiment tracker's fields, which join the result's metrics in the commit.

        Acknowledging a pipeline mutates its in-memory job data bookkeeping, so
        the prepared value is cached and reused after a publication retry. The
        trainer's algorithm state and pending reservation remain unchanged
        until :meth:`commit` is called after the scenario's artifact and commit
        record settle.
        """
        with self.trainer._lock:
            if self.trainer.pending_commit is None:
                if result is not None and result is self.trainer.recorded_result:
                    raise RuntimeError("training result is on record already: committing it again is a second commit")
                return PreparedCommit(
                    algorithm_state=self.trainer.algorithm_state_dict(),
                    high_water_sequence=self.trainer._data_sequence,
                    high_water_offset=self.trainer._data_offset,
                )
            pending = self.trainer.pending_commit
            if isinstance(pending, JobDataReservation):
                if result is not None:
                    raise RuntimeError("training result does not match the pending commit")
                raise RuntimeError("trainer pending job data has no result")
            if pending.result is not result:
                raise RuntimeError("training result does not match the pending commit")
            if pending.prepared_commit is not None:
                return pending.prepared_commit
            data_id, result = pending.data_id, pending.result
            if not isinstance(result.state, Mapping):
                raise TypeError("training step state must be a mapping")
            consumed = pending.consumed_ids
            if consumed is None:
                # A commit about a running job consumes no job data.
                consumed = frozenset() if data_id is None else self.trainer._pipeline.acknowledge(data_id)
            released = frozenset(self.trainer._pipeline.consumed_requests)
            # The records that the stages ended since the last commit, in whichever process the stages run.
            ended_records = self.trainer._pipeline.store.ended_record_ids() - self.trainer.committed_record_ids
            metrics = self.commit_metrics(result, pending.data, correlation_metrics)
            prepared = PreparedCommit(
                algorithm_state=dict(result.state),
                high_water_sequence=self.trainer._data_sequence,
                high_water_offset=self.trainer._data_offset,
                consumed_ids=frozenset(consumed | released | ended_records),
                released_ids=released,
                metrics=metrics or None,
                training_job_id=result.training_job_id,
                train_from=result.train_from,
                isolated=result.isolated,
            )
            self.trainer.pending_commit = replace(pending, prepared_commit=prepared)
            return prepared

    def commit_metrics(
        self, result: TrainingCommit, data: JobData | None, correlation_metrics: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        """The metrics of the commit of ``result``: the result's metrics, then ``correlation_metrics``, the count of
        the scenario's evicted records when there are any, and the training request of ``data`` under
        ``training_request`` unless the result names one. The caller holds the lock."""
        metrics = {**dict(result.metrics), **dict(correlation_metrics or {})}
        loss = self.trainer._records.loss(self.trainer.scenario)
        if loss.record_count > 0:
            metrics.update({"records/evicted_count": loss.record_count, "records/data_incomplete": 1})
        request = None if data is None else data.request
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
            self.trainer._pipeline.release_requests(prepared.released_ids)
            self.trainer._state = dict(prepared.algorithm_state)
            self.trainer.consumed_record_ids.update(prepared.consumed_ids)
            self.trainer.committed_record_ids.update(prepared.consumed_ids)
            self.trainer.recorded_result = self.trainer.pending_commit.result
            self.trainer.pending_commit = None

    def cancel_job(self) -> None:
        """Cancel the running training jobs at their component; nothing for a trainer without one."""
        if self.trainer._job_loop is None:
            return
        with self.trainer._lock:
            state = JobLoopState.from_dict(self.trainer._state)
        self.trainer._job_loop.cancel(state)
