"""Record consumption, start-file import, and shutdown methods for ``Trainer``."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from threading import Lock
from typing import Any

from reef.artifact.artifact import Artifact
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer_types import CommittedJob, JobDataReservation, PendingTrainingResult
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.trajectory.index import RecordLink
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.context import RecordReader
from reef.storage.data.store import DataStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.record_items import used_record, used_records
from reef.storage.scenario.records import RecordStore

logger = logging.getLogger(__name__)


class TrainerDataHost(ABC):
    """The trainer that ``TrainerData`` reads records and updates state for.

    Values: a valid host binds the attributes below.

    Purpose: ``Trainer`` implements it for its ``TrainerData`` collaborator.
    """

    _DATA_READ_BATCH_SIZE: int
    _consumed_record_sequence: int
    _data_offset: int
    _data_sequence: int
    _job_loop: JobLoop | None
    _lock: Lock
    _pipeline: TrainingPipeline
    _record_links: RecordReader | None
    _records: RecordStore
    _state: dict[str, Any]
    _used_read: int
    _used_sequence: int
    committed_jobs: Mapping[str, CommittedJob]
    committed_record_ids: set[str]
    consumed_record_ids: set[str]
    job_ends_read: int
    memory_store: DataStore | None
    pending_commit: JobDataReservation | PendingTrainingResult | None
    skipped_record_ids: set[str]

    @property
    @abstractmethod
    def pipeline(self) -> TrainingPipeline:
        """The trainer's pipeline."""

    @property
    @abstractmethod
    def scenario(self) -> str:
        """The trainer's scenario."""

    @property
    @abstractmethod
    def trains(self) -> bool:
        """Whether the trainer runs jobs through a job loop."""

    @abstractmethod
    def job_loop_required(self) -> JobLoop:
        """The trainer's job loop; raise ``RuntimeError`` when it does not train."""


class TrainerData:
    """Record paging, start import, and close lifecycle for ``Trainer``.

    Values: ``trainer`` is the owning trainer (``TrainerDataHost``).

    Purpose: ``Trainer`` owns one as ``data`` to consume records and manage shutdown without mixin inheritance.
    """

    def __init__(self, trainer: TrainerDataHost) -> None:
        self.trainer = trainer

    def push_retained(self, item: AgentRecord, link: RecordLink | None = None) -> None:
        """Push ``item`` into the pipeline, with ``link``, its store's link (``RecordReader.links``), unless the trainer
        consumed it. Consumption state is independent of record visibility in storage."""
        if item.agent_record_id in self.trainer.consumed_record_ids:
            return
        if item.request_type is RequestType.REPORT and self.report_cannot_train(item):
            # The report ends without samples at the end of the step (``TrainingPipeline.settle_ended_records``).
            self.trainer.skipped_record_ids.add(item.agent_record_id)
            return
        if item.request_type not in self.trainer.pipeline.facts.request_types:
            return
        reader = self.trainer._pipeline.context.records
        if reader is None:
            self.trainer._pipeline.push(item, link)
        else:
            # The record comes from the trainer's stores, so a stage can read it again (``RecordReader.gives``).
            with reader.giving(item):
                self.trainer._pipeline.push(item, link)

    def report_cannot_train(self, report: AgentRecord) -> bool:
        """Whether the ``report`` record cannot train: a record that it references was consumed, or is no longer
        stored in this scenario or in a scenario that this one uses. Log a warning for records that are not stored."""
        if any(ref in self.trainer.consumed_record_ids for ref in report.references):
            return True
        missing = [
            ref
            for ref in report.references
            if self.trainer._records.read(self.trainer.scenario, ref) is None and self.used_record(ref) is None
        ]
        if not missing:
            return False
        logger.warning(
            "Skipping report %s in scenario %s: %d referenced records are no longer stored; training data is incomplete",
            report.agent_record_id,
            self.trainer.scenario,
            len(missing),
        )
        return True

    def read_commits(self, records: Iterable[CommitRecord], jobs: Mapping[str, CommittedJob] | None = None) -> None:
        """Read ``records``, this trainer's newer training commits in commit number order: give the pipeline each job end that
        it has not read, and hold the record IDs that they name. ``jobs`` is what the trainer's whole commit history
        says of its jobs (``committed_jobs``): the pipeline gets the request and the artifact of each job with its
        end."""
        with self.trainer._lock:
            if jobs is not None:
                self.trainer.committed_jobs = jobs
            for record in records:
                self.read_job_end(JobLoopState.from_dict(record.algorithm_state or {}))
                self.trainer.consumed_record_ids.update(record.consumed_ids)
                self.trainer.committed_record_ids.update(record.consumed_ids)

    def read_job_end(self, state: JobLoopState) -> None:
        """Give the pipeline ``state``'s last job end unless it has read that end. The caller holds the lock."""
        if state.finished_jobs > self.trainer.job_ends_read and state.last_job is not None:
            self.trainer._pipeline.decisions.retry_task_writes()
            job = self.trainer.committed_jobs.get(state.last_job.job_id, CommittedJob())
            outcome = state.last_job
            # A job can fail before the sampler reports rewards. Its submission still identifies its tasks.
            reported = outcome.metrics.get("rollout_rewards", {})
            if job.generated_tasks and isinstance(reported, Mapping) and not reported:
                rewards: dict[str, list[float]] = {name: [] for name in sorted(job.generated_tasks)}
                outcome = replace(outcome, metrics={**outcome.metrics, "rollout_rewards": rewards})
            self.trainer.job_ends_read = state.finished_jobs
            self.trainer._pipeline.job_ended(outcome, job.request_id, job.artifact_id)

    def read_records(self, page_read: Callable[[], None] | None = None) -> int | None:
        """Push every record after the record cursor into the pipeline and move the cursor; call ``page_read`` after
        each page. Return the data sequence of the first record of this scenario that it read, or None. The caller
        holds the lock."""
        self.read_used_records()
        first: int | None = None
        while True:
            items = self.trainer._records.replay_page(
                self.trainer.scenario,
                after_sequence=self.trainer._data_sequence,
                limit=self.trainer._DATA_READ_BATCH_SIZE,
            )
            if not items:
                return first
            links = self.page_links([item for _, item in items])
            for sequence, item in items:
                self.trainer._pipeline.note_read(item.agent_record_id)
                self.push_retained(item, links.get(item.agent_record_id))
                self.trainer._data_offset += 1
                self.trainer._data_sequence = sequence
                first = sequence if first is None else first
            if page_read is not None:
                page_read()

    def page_links(self, records: Sequence[AgentRecord]) -> dict[str, RecordLink]:
        """The store's links of the inference records of one page that the trainer reads, read together; none without
        a record reader."""
        reader = self.trainer._record_links
        inferences = [record for record in records if record.request_type is RequestType.INFERENCE]
        return {} if reader is None or not inferences else reader.links(inferences)

    def used_record(self, record_id: str) -> AgentRecord | None:
        """The record item of another scenario that this scenario uses, read as its record, or None."""
        samples = self.trainer._pipeline.store.store
        return used_record(samples.data, samples.owner, self.trainer.scenario, record_id)

    def read_used_records(self) -> None:
        """Push the record items of other scenarios that this scenario uses and that this process has not read. The
        caller holds the lock."""
        samples = self.trainer._pipeline.store.store
        while True:
            cursor, records = used_records(
                samples.data,
                samples.owner,
                self.trainer.scenario,
                after_sequence=self.trainer._used_sequence,
                limit=self.trainer._DATA_READ_BATCH_SIZE,
            )
            self.trainer._used_sequence = cursor
            links = self.page_links(records)
            for item in records:
                self.trainer._pipeline.note_read(item.agent_record_id)
                self.push_retained(item, links.get(item.agent_record_id))
                self.trainer._used_read += 1
            if not records:
                return

    @property
    def start_files(self) -> tuple[str, ...] | None:
        """The files of a start that ``import_start`` reads (``TrainingBackendFacts.start_files`` of the trainer's
        component); None for all of them, and for a trainer that trains nothing."""
        return None if self.trainer._job_loop is None else self.trainer._job_loop.component.facts.start_files

    def import_start(self, artifact: Artifact) -> str:
        """The start of a job that trains from ``artifact``, the trainer's component of a snapshot, local with at
        least the files of ``start_files`` (``TrainingComponent.snapshot_start``): control's component checks the artifact and names its snapshot, and
        the training service imports it when it takes the job. Raise ``TrainingStartRefusedError`` when this
        trainer cannot start from ``artifact``."""
        if artifact.local_path is None:
            raise TrainingStartRefusedError(f"artifact {artifact.ref.revision!r} has no local files to train from")
        if self.trainer._job_loop is None:
            raise TrainingStartRefusedError(
                f"the trainer of scenario {self.trainer.scenario!r} trains nothing to start"
            )
        try:
            return self.trainer._job_loop.component.snapshot_start(artifact)
        except ValueError as exc:
            raise TrainingStartRefusedError(
                f"scenario {self.trainer.scenario!r} cannot train from this artifact: {exc}"
            ) from exc

    def start_from(self, start: str) -> None:
        """Set the training start to ``start``, what ``import_start`` gave for an artifact, after the component
        cancelled the running job that continues the start before (``JobLoop.stop_continuing``). Raise
        ``CommitPendingError`` while a commit is in preparation. Raise the error of the component when it does not
        cancel the job: the trainer does not change then. A sync and a replay at a restart set their start here."""
        with self.trainer._lock:
            if self.trainer.pending_commit is not None:
                raise CommitPendingError("cannot set the training start while a training result waits for its commit")
            job_loop = self.trainer.job_loop_required()
            loop_state = JobLoopState.from_dict(self.trainer._state)
            job_loop.stop_continuing(loop_state)
            self.trainer._state = job_loop.started_from(loop_state, start).to_dict()

    @contextmanager
    def starting_from(self, start: str) -> Iterator[None]:
        """Hold the trainer while the caller's block runs, then do what ``start_from(start)`` does, in the other
        order: the trainer takes the start before the component cancels the job.

        The block stores the record of the start. No training result becomes pending between the check and the
        change of the start, so the trainer takes the start that the record names. Raise ``CommitPendingError``
        before the block while a commit is in preparation. When the block raises, the trainer does not change.
        The block must not call a method of the trainer that takes its lock.
        """
        with self.trainer._lock:
            if self.trainer.pending_commit is not None:
                raise CommitPendingError("cannot set the training start while a training result waits for its commit")
            yield
            job_loop = self.trainer.job_loop_required()
            loop_state = JobLoopState.from_dict(self.trainer._state)
            # The trainer takes the start before the component stops the job that continued the start before. When
            # the stop fails, the job stays marked cancelled: its checkpoints publish nothing, and the next start
            # or the cancel of the scenario's jobs (``TrainerJobs.cancel_job``) stops it again.
            self.trainer._state = job_loop.started_from(loop_state, start).to_dict()
            job_loop.stop_continuing(loop_state)

    def close(self) -> None:
        """Release the pipeline, which the trainer owns.

        Held under the trainer lock so a pipeline is never closed while a
        record is being pushed or job data is built on the training thread.
        """
        with self.trainer._lock:
            try:
                self.trainer._pipeline.close()
            finally:
                try:
                    if self.trainer._job_loop is not None:
                        self.trainer._job_loop.close()
                finally:
                    if self.trainer.memory_store is not None:
                        self.trainer.memory_store.close()

    def restore_consumed_records(self, consumed_ids: frozenset[str]) -> None:
        """Set the records that committed job data or stored samples consumed, which a recovered trainer skips.

        A recovered trainer reads every retained record again, so the records of a step that was not complete reach
        its pipeline again. Retention can keep a consumed record stored, and a consumed record never trains twice.
        """
        with self.trainer._lock:
            self.trainer.consumed_record_ids.update(consumed_ids)

    def restore_committed_records(self, record_ids: frozenset[str]) -> None:
        """Set the record IDs that the commits of this trainer named, so that its next commit does not name them again."""
        with self.trainer._lock:
            self.trainer.committed_record_ids = set(record_ids)
