"""Record consumption, sample production, start-file import, and shutdown methods for ``Trainer``."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from threading import Lock
from typing import Any

from reef.artifact.artifact import Artifact
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.procedure import StaleProcedureError
from reef.control.trainers.trainer_types import CommittedJob, JobDataReservation, PendingTrainingResult
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.records_types import AgentRecord, RequestType
from reef.core.trajectory.index import RecordLink
from reef.core.work.samples import ProducedSamples
from reef.samples.context import RecordReader
from reef.samples.service import Selection
from reef.samples.staleness import ServedArtifacts
from reef.storage.data.store import DataStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.record_items import used_record, used_records
from reef.storage.scenario.records import RecordStore

logger = logging.getLogger(__name__)


class _TrainerDataBase:
    """Host attributes and hooks required by ``TrainerDataMixin``."""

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
    def pipeline(self) -> TrainingPipeline:
        raise NotImplementedError

    @property
    def scenario(self) -> str:
        raise NotImplementedError

    @property
    def trains(self) -> bool:
        raise NotImplementedError

    def job_loop_required(self) -> JobLoop:
        raise NotImplementedError

    def reconcile_training(self, history: Sequence[CommitRecord]) -> None:
        raise NotImplementedError


class TrainerDataMixin(_TrainerDataBase):
    """Record paging, sample production, start import, and close lifecycle for ``Trainer``."""

    def push_retained(self, item: AgentRecord, link: RecordLink | None = None) -> None:
        """Push ``item`` into the pipeline, with ``link``, its store's link (``RecordReader.links``), unless the trainer
        consumed it. Consumption state is independent of record visibility in storage."""
        if item.agent_record_id in self.consumed_record_ids:
            return
        if item.request_type is RequestType.REPORT and self.report_cannot_train(item):
            # The report ends without samples at the end of the step (``produce_samples``).
            self.skipped_record_ids.add(item.agent_record_id)
            return
        if item.request_type not in self.pipeline.required_request_types:
            return
        reader = self._pipeline.context.records
        if reader is None:
            self._pipeline.push(item, link)
        else:
            # The record comes from the trainer's stores, so a stage can read it again (``RecordReader.gives``).
            with reader.giving(item):
                self._pipeline.push(item, link)

    def report_cannot_train(self, report: AgentRecord) -> bool:
        """Whether the ``report`` record cannot train: a record that it references was consumed, or is no longer
        stored in this scenario or in a scenario that this one uses. Log a warning for records that are not stored."""
        if any(ref in self.consumed_record_ids for ref in report.references):
            return True
        missing = [
            ref
            for ref in report.references
            if self._records.read(self.scenario, ref) is None and self.used_record(ref) is None
        ]
        if not missing:
            return False
        logger.warning(
            "Skipping report %s in scenario %s: %d referenced records are no longer stored; training data is incomplete",
            report.agent_record_id,
            self.scenario,
            len(missing),
        )
        return True

    def produce_samples(
        self,
        selection: Selection | None = None,
        served: ServedArtifacts | None = None,
        *,
        history: Sequence[CommitRecord] = (),
    ) -> ProducedSamples:
        """Read the job ends of this trainer's state, judge the stored samples against ``served``
        (``TrainingPipeline.mark_stale``; nothing is stale without it), then push every record that arrived since the last
        call into the pipeline and make samples of the formed record sets, which are judged as they are stored.
        Return whether the trainer received new input (samples, requests, or a new judgment), whether background
        work of the pipeline still runs, and when a set that waits for time alone is due, so the record selection comes
        back. ``selection`` gets the counts so far after each page of records and after the stage runs, and names the
        task in the samples that the step stores. For a procedure, ``history`` supplies the trainer's commits in
        order, so a late acknowledgement can still find the end of its request."""
        with self._lock:
            if not self.trains:
                return ProducedSamples(changed=False, background=False)
            # Capture before read_job_end so normal returns, progress reports, and StaleProcedureError count samples
            # stored during read_job_end consistently.
            before_samples = self._pipeline.stored_sample_count
            judged = False
            try:
                self.read_job_end(JobLoopState.from_dict(self._state))
                # Another samples process can have stored the samples of later records since this trainer loaded;
                # the records that stored samples consumed never form a record set again.
                newly_consumed, self._consumed_record_sequence = self._pipeline.store.consumed_record_ids_after(
                    after_sequence=self._consumed_record_sequence
                )
                self.consumed_record_ids.update(newly_consumed)
                before_records = self._data_offset + self._used_read

                def report() -> None:
                    if selection is not None:
                        selection.progress(
                            self._data_offset + self._used_read - before_records,
                            self._pipeline.stored_sample_count - before_samples,
                        )

                # Each write of the step checks first that the selection's worker still holds it.
                self._pipeline.selection = selection
                try:
                    # The selection judges the stored samples first, so that the samples that this step stores are
                    # judged against the same artifacts when they are stored.
                    judged = self._pipeline.mark_stale(ServedArtifacts() if served is None else served)
                    self._pipeline.selection_task = None if selection is None else selection.task_id
                    try:
                        first_sequence = self.read_records(report)
                        stored = self._pipeline.produce()
                        if history and self._pipeline.has_procedure:
                            self.reconcile_training(history)
                    finally:
                        self._pipeline.selection_task = None
                    report()
                    self._pipeline.settle_ended_records(self.committed_record_ids)
                    self.skipped_record_ids -= self.committed_record_ids
                    if self.skipped_record_ids:
                        self._pipeline.check_lease()
                        self._pipeline.store.end_records(self.skipped_record_ids)
                finally:
                    self._pipeline.selection = None
            except StaleProcedureError as exc:
                raise StaleProcedureError(
                    str(exc),
                    samples_created=self._pipeline.stored_sample_count - before_samples,
                    judged=judged,
                ) from exc
            due = self._pipeline.next_due()
            return ProducedSamples(
                changed=stored or judged,
                background=self._pipeline.background_jobs_running(),
                records_read=self._data_offset + self._used_read - before_records,
                samples_created=self._pipeline.stored_sample_count - before_samples,
                due_in_seconds=None if due is None else max(0.0, due - time.monotonic()),
                record_sequences=None if first_sequence is None else (first_sequence, self._data_sequence),
            )

    def read_commits(self, records: Iterable[CommitRecord], jobs: Mapping[str, CommittedJob] | None = None) -> None:
        """Read ``records``, this trainer's newer training commits in commit number order: give the pipeline each job end that
        it has not read, and hold the record IDs that they name. ``jobs`` is what the trainer's whole commit history
        says of its jobs (``committed_jobs``): the pipeline gets the request and the artifact of each job with its
        end. The record selection calls it (``Scenario.produce_samples``)."""
        with self._lock:
            if jobs is not None:
                self.committed_jobs = jobs
            for record in records:
                self.read_job_end(JobLoopState.from_dict(record.algorithm_state or {}))
                self.consumed_record_ids.update(record.consumed_ids)
                self.committed_record_ids.update(record.consumed_ids)

    def read_job_end(self, state: JobLoopState) -> None:
        """Give the pipeline ``state``'s last job end unless it has read that end. The caller holds the lock."""
        if state.finished_jobs > self.job_ends_read and state.last_job is not None:
            self.job_ends_read = state.finished_jobs
            job = self.committed_jobs.get(state.last_job.job_id, CommittedJob())
            self._pipeline.job_ended(state.last_job, job.request_id, job.artifact_id)

    def read_new_records(self) -> None:
        """Move the record cursor of a trainer that trains nothing past the new records, which its pipeline ends. The
        dispatcher calls it when records arrive."""
        with self._lock:
            self.read_records()

    def read_records(self, page_read: Callable[[], None] | None = None) -> int | None:
        """Push every record after the record cursor into the pipeline and move the cursor; call ``page_read`` after
        each page. Return the data sequence of the first record of this scenario that it read, or None. The samples
        service calls it for a trainer that trains (``produce_samples``); ``read_new_records`` calls it for one that
        trains nothing. The caller holds the lock."""
        self.read_used_records()
        first: int | None = None
        while True:
            items = self._records.replay_page(
                self.scenario,
                after_sequence=self._data_sequence,
                limit=self._DATA_READ_BATCH_SIZE,
            )
            if not items:
                return first
            links = self.page_links([item for _, item in items])
            for sequence, item in items:
                self._pipeline.note_read(item.agent_record_id)
                self.push_retained(item, links.get(item.agent_record_id))
                self._data_offset += 1
                self._data_sequence = sequence
                first = sequence if first is None else first
            if page_read is not None:
                page_read()

    def page_links(self, records: Sequence[AgentRecord]) -> dict[str, RecordLink]:
        """The store's links of the inference records of one page that the trainer reads, read together; none without
        a record reader."""
        reader = self._record_links
        inferences = [record for record in records if record.request_type is RequestType.INFERENCE]
        return {} if reader is None or not inferences else reader.links(inferences)

    def used_record(self, record_id: str) -> AgentRecord | None:
        """The record item of another scenario that this scenario uses, read as its record, or None."""
        samples = self._pipeline.store.store
        return used_record(samples.data, samples.owner, self.scenario, record_id)

    def read_used_records(self) -> None:
        """Push the record items of other scenarios that this scenario uses and that this process has not read. The
        caller holds the lock."""
        samples = self._pipeline.store.store
        while True:
            cursor, records = used_records(
                samples.data,
                samples.owner,
                self.scenario,
                after_sequence=self._used_sequence,
                limit=self._DATA_READ_BATCH_SIZE,
            )
            self._used_sequence = cursor
            links = self.page_links(records)
            for item in records:
                self._pipeline.note_read(item.agent_record_id)
                self.push_retained(item, links.get(item.agent_record_id))
                self._used_read += 1
            if not records:
                return

    @property
    def start_files(self) -> tuple[str, ...] | None:
        """The files of a start that ``import_start`` reads (``TrainingBackendFacts.start_files`` of the trainer's
        component); None for all of them, and for a trainer that trains nothing."""
        return None if self._job_loop is None else self._job_loop.component.facts.start_files

    def import_start(self, artifact: Artifact) -> str:
        """The start of a job that trains from ``artifact``, the trainer's component of a snapshot, local with at
        least the files of ``start_files`` (``TrainingComponent.snapshot_start``): control's component checks the artifact and names its snapshot, and
        the training service imports it when it takes the job. Raise ``TrainingStartRefusedError`` when this
        trainer cannot start from ``artifact``."""
        if artifact.local_path is None:
            raise TrainingStartRefusedError(f"artifact {artifact.ref.revision!r} has no local files to train from")
        if self._job_loop is None:
            raise TrainingStartRefusedError(f"the trainer of scenario {self.scenario!r} trains nothing to start")
        try:
            return self._job_loop.component.snapshot_start(artifact)
        except ValueError as exc:
            raise TrainingStartRefusedError(
                f"scenario {self.scenario!r} cannot train from this artifact: {exc}"
            ) from exc

    def start_from(self, start: str) -> None:
        """Set the training start to ``start``, what ``import_start`` gave for an artifact, and cancel the running
        job that continues the start before (``JobLoop.started_from``). Raise ``CommitPendingError`` while a commit is
        in preparation."""
        with self._lock:
            if self.pending_commit is not None:
                raise CommitPendingError("cannot set the training start while a training result waits for its commit")
            loop_state = JobLoopState.from_dict(self._state)
            self._state = self.job_loop_required().started_from(loop_state, start).to_dict()

    def close(self) -> None:
        """Release the pipeline, which the trainer owns.

        Held under the trainer lock so a pipeline is never closed while a
        record is being pushed or job data is built on the training thread.
        """
        with self._lock:
            try:
                self._pipeline.close()
            finally:
                try:
                    if self._job_loop is not None:
                        self._job_loop.close()
                finally:
                    if self.memory_store is not None:
                        self.memory_store.close()

    def restore_consumed_records(self, consumed_ids: frozenset[str]) -> None:
        """Set the records that committed job data or stored samples consumed, which a recovered trainer skips.

        A recovered trainer reads every retained record again, so the records of a step that was not complete reach
        its pipeline again. Retention can keep a consumed record stored, and a consumed record never trains twice.
        """
        with self._lock:
            self.consumed_record_ids.update(consumed_ids)

    def restore_committed_records(self, record_ids: frozenset[str]) -> None:
        """Set the record IDs that the commits of this trainer named, so that its next commit does not name them again."""
        with self._lock:
            self.committed_record_ids = set(record_ids)
