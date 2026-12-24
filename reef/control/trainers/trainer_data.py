"""Record consumption, sample production, start-file import, and shutdown methods for ``Trainer``."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from threading import Lock
from typing import Any

from reef.artifact.artifact import Artifact
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer_types import CommittedJob, JobDataReservation, PendingTrainingResult, committed_jobs
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.trajectory.index import RecordLink
from reef.core.work.samples import ProducedSamples
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.context import RecordReader
from reef.samples.service.worker import Selection
from reef.samples.staleness import ServedArtifacts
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
    read_commit_number: int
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
    """Record paging, sample production, start import, and close lifecycle for ``Trainer``.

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
            # The report ends without samples at the end of the step (``produce_samples``).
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

    def produce_samples(
        self,
        selection: Selection | None = None,
        served: ServedArtifacts | None = None,
    ) -> ProducedSamples:
        """Read the job ends of this trainer's state, judge the stored samples against ``served``
        (``TrainingPipeline.mark_stale``; nothing is stale without it), then push every record that arrived since the last
        call into the pipeline and make samples of the formed record sets, which are judged as they are stored.
        Return whether the trainer received new input (samples, requests, or a new judgment), whether background
        work of the pipeline still runs, and when a set that waits for time alone is due, so the record selection comes
        back. ``selection`` gets the counts so far after each page of records and after the stage runs, and names the
        task in the samples that the step stores."""
        with self.trainer._lock:
            if not self.trainer.trains:
                return ProducedSamples(changed=False, background=False)
            before_samples = self.trainer._pipeline.stored_sample_count
            self.read_job_end(JobLoopState.from_dict(self.trainer._state))
            # Another samples process can have stored the samples of later records since this trainer loaded;
            # the records that stored samples consumed never form a record set again.
            newly_consumed, self.trainer._consumed_record_sequence = (
                self.trainer._pipeline.store.consumed_record_ids_after(
                    after_sequence=self.trainer._consumed_record_sequence
                )
            )
            self.trainer.consumed_record_ids.update(newly_consumed)
            before_records = self.trainer._data_offset + self.trainer._used_read

            def report() -> None:
                if selection is not None:
                    selection.progress(
                        self.trainer._data_offset + self.trainer._used_read - before_records,
                        self.trainer._pipeline.stored_sample_count - before_samples,
                    )

            # Each write of the step checks first that the selection's worker still holds it.
            self.trainer._pipeline.selection = selection
            try:
                # The selection judges the stored samples first, so that the samples that this step stores are
                # judged against the same artifacts when they are stored.
                judged = self.trainer._pipeline.mark_stale(ServedArtifacts() if served is None else served)
                self.trainer._pipeline.selection_task = None if selection is None else selection.task_id
                try:
                    first_sequence = self.read_records(report)
                    stored = self.trainer._pipeline.produce()
                finally:
                    self.trainer._pipeline.selection_task = None
                report()
                self.trainer._pipeline.settle_ended_records(self.trainer.committed_record_ids)
                self.trainer.skipped_record_ids -= self.trainer.committed_record_ids
                if self.trainer.skipped_record_ids:
                    self.trainer._pipeline.check_lease()
                    self.trainer._pipeline.store.end_records(self.trainer.skipped_record_ids)
            finally:
                self.trainer._pipeline.selection = None
            due = self.trainer._pipeline.next_due()
            return ProducedSamples(
                changed=stored or judged,
                background=self.trainer._pipeline.background_jobs_running(),
                records_read=self.trainer._data_offset + self.trainer._used_read - before_records,
                samples_created=self.trainer._pipeline.stored_sample_count - before_samples,
                due_in_seconds=None if due is None else max(0.0, due - time.monotonic()),
                record_sequences=None if first_sequence is None else (first_sequence, self.trainer._data_sequence),
            )

    def read_commits(self, records: Iterable[CommitRecord], loaded_commit_number: int = 0) -> None:
        """Read the commits of ``records`` after ``read_commit_number``. ``records`` are this trainer's training
        commits in commit number order, with every one after that number.

        Add what they say of the trainer's jobs to ``committed_jobs``: the pipeline gets the request and the artifact
        of each job with its end. The trainer was built from the state of the commits up to ``loaded_commit_number``.
        For each later commit, give the pipeline a job end that it has not read, and hold the record IDs that the
        commit names. When a step fails, ``committed_jobs`` and ``read_commit_number`` stay as they were, so the next
        call reads the same commits again. The record selection calls it (``Scenario.produce_samples``)."""
        with self.trainer._lock:
            unread = [record for record in records if record.commit_number > self.trainer.read_commit_number]
            if not unread:
                return
            jobs = committed_jobs(unread, self.trainer.committed_jobs)
            for record in unread:
                if record.commit_number > loaded_commit_number:
                    self.read_job_end(JobLoopState.from_dict(record.algorithm_state or {}), jobs)
                    self.trainer.consumed_record_ids.update(record.consumed_ids)
                    self.trainer.committed_record_ids.update(record.consumed_ids)
            self.trainer.committed_jobs = jobs
            self.trainer.read_commit_number = unread[-1].commit_number

    def read_job_end(self, state: JobLoopState, jobs: Mapping[str, CommittedJob] | None = None) -> None:
        """Give the pipeline ``state``'s last job end unless it has read that end, with what ``jobs`` says of the job;
        None takes the trainer's ``committed_jobs``. The caller holds the lock."""
        if state.finished_jobs > self.trainer.job_ends_read and state.last_job is not None:
            self.trainer._pipeline.decisions.retry_task_writes()
            known = self.trainer.committed_jobs if jobs is None else jobs
            job = known.get(state.last_job.job_id, CommittedJob())
            outcome = state.last_job
            # A job can fail before the sampler reports rewards. Its submission still identifies its tasks.
            reported = outcome.metrics.get("rollout_rewards", {})
            if job.generated_tasks and isinstance(reported, Mapping) and not reported:
                rewards: dict[str, list[float]] = {name: [] for name in sorted(job.generated_tasks)}
                outcome = replace(outcome, metrics={**outcome.metrics, "rollout_rewards": rewards})
            self.trainer.job_ends_read = state.finished_jobs
            self.trainer._pipeline.job_ended(outcome, job.request_id, job.artifact_id)

    def read_new_records(self) -> None:
        """Move the record cursor of a trainer that trains nothing past the new records, which its pipeline ends. The
        dispatcher calls it when records arrive."""
        with self.trainer._lock:
            self.read_records()

    def read_records(self, page_read: Callable[[], None] | None = None) -> int | None:
        """Push every record after the record cursor into the pipeline and move the cursor; call ``page_read`` after
        each page. Return the data sequence of the first record of this scenario that it read, or None. The samples
        service calls it for a trainer that trains (``produce_samples``); ``read_new_records`` calls it for one that
        trains nothing. The caller holds the lock."""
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
        """Set the training start to ``start``, what ``import_start`` gave for an artifact, and cancel the running
        job that continues the start before (``JobLoop.started_from``). Raise ``CommitPendingError`` while a commit is
        in preparation."""
        with self.trainer._lock:
            if self.trainer.pending_commit is not None:
                raise CommitPendingError("cannot set the training start while a training result waits for its commit")
            loop_state = JobLoopState.from_dict(self.trainer._state)
            self.trainer._state = self.trainer.job_loop_required().started_from(loop_state, start).to_dict()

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
