"""The trainer: record consumption, training jobs, and commit preparation.

A trainer pages records into its pipeline. A trainer that trains hands each
ready job's data to its ``JobLoop``, which submits training jobs and turns their
saved checkpoints into commits (``reef.control.trainers.job_loop``): weight jobs, and the
harness steps of the harness training component. Consumption progress is
committed before pipeline memory is released. Storage owns disk eviction
independently; new training commits never retire record bodies.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any

from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.trainers.memory_store import memory_data_store
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer_data import TrainerData, TrainerDataHost
from reef.control.trainers.trainer_jobs import TrainerJobs, TrainerJobsBase
from reef.control.trainers.trainer_types import CommittedJob, JobDataReservation, PendingTrainingResult
from reef.core.errors import TrainingStartRefusedError
from reef.core.plugins import PluginConfigError
from reef.core.training_request import TrainingRequest
from reef.observability.base import ExperimentLogger, NullExperimentLogger
from reef.observability.operations import OperationMetrics
from reef.protocol.reports import Report
from reef.protocol.samples import SAMPLE_KINDS, SampleKind
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext, RecordReader
from reef.samples.service.records import TrainerRecords
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskReads, TaskStorage
from reef.storage.scenario.record_items import used_records
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import SampleListing, TrainerSamples, memory_samples
from reef.train.component import ScenarioRoot
from reef.train.types.results import TrainingCommit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComponentTrainer:
    """One trainer and the snapshot component that it evolves.

    Values: ``component`` is a non-empty component name, and ``trainer`` is a ``Trainer``; the constructor checks both.
    ``key`` is the trainer's key in the scenario's stores (``TrainerStores.key_of``), and the component that its
    training commits name: the component's name, or ``""`` for a trainer whose commits name none. The constructor
    refuses any other key.

    Purpose: ``reef.control.trainers.builder.build_trainers`` makes them, and the scenario's committer reads the
    trainer of each component.
    """

    component: str
    trainer: Trainer
    key: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.component, str) or not self.component:
            raise ValueError("component must be a non-empty string")
        if not isinstance(self.trainer, Trainer):
            raise TypeError("trainer must be a Trainer")
        if self.key not in ("", self.component):
            raise ValueError(f"the key of the trainer of {self.component!r} must be empty or that name")


class Trainer(TrainerJobsBase, TrainerDataHost):
    """Turn a scenario's records into job data, and each training job's progress into commits.

    A trainer that trains submits jobs through its ``JobLoop``. A trainer without one trains nothing: it reads
    every record and is never ready.
    """

    _DATA_READ_BATCH_SIZE = 256

    @classmethod
    def build(
        cls,
        scenario: str,
        records: RecordStore,
        *,
        pipeline_factory: Callable[[PipelineContext, PipelineStores], TrainingPipeline],
        job_loop: JobLoop | None = None,
        root: ScenarioRoot | None = None,
        algorithm_state: Mapping[str, Any] | None = None,
        report_type: type[Report] | None = None,
        admitted_report_type: type[Report] | None = None,
        experiment_logger: ExperimentLogger | None = None,
        training_mode: str = "auto",
        task_storage: TaskStorage | None = None,
        task_reads: TaskReads | None = None,
        sample_listing: SampleListing | None = None,
        record_reader: RecordReader | None = None,
        samples: TrainerSamples | None = None,
        job_parameters: Mapping[SampleKind, Mapping[str, Any]] | None = None,
        needs_root_start: bool = True,
    ) -> Trainer:
        """Build a trainer and its pipeline.

        A trainer trains through ``job_loop`` (weight jobs, or harness steps as jobs of the harness training
        component), or without one, when it only consumes records.
        The trainer's ``job_samples`` is the jobs class's
        ``job_samples``: the stage config's value, or the stage's own default,
        and the stage checks its own size rules. A trainer that trains with no
        ``job_samples`` is a ``PluginConfigError``.
        ``pipeline_factory`` receives the recipe's read context and the trainer's writable stores separately.
        The pipeline uses the same stores from construction through recovery and settlement.
        ``task_reads`` opens the reads of the task stores that the stages read, such as the data service's
        (``reef.storage.scenario.data_service.ServiceTaskReads``); None reads them through ``task_storage``.
        ``record_reader`` reads records again for the stages, such as ``reef.samples.service.records.ServiceRecordReader``;
        None reads them from the trainer's stores (``TrainerRecords``). ``sample_listing``
        lists the scenario's samples for the stages, such as the data service's; None lists them through ``samples``.
        ``admitted_report_type`` is the contract that the scenario's ingress admits, when several trainers share one
        scenario and it is wider than ``report_type`` (``PipelineContext.admitted_report_type``).
        ``job_parameters`` is the parameters of each job of ``job_loop``, by
        the kind of its samples (``PipelineContext.job_parameters``); the
        pipeline's stage gives them with each job's data. ``None`` gives
        every kind empty parameters, so the training component's defaults
        apply. ``algorithm_state`` is the trainer's committed state, or
        ``None`` for a trainer that has none. Such a trainer that trains
        starts its first job from ``root``, its scenario's root snapshot
        (``TrainingComponent.root_start``); ``root`` is then required, and a
        root that the component cannot start from raises
        ``TrainingStartRefusedError``, or gives the trainer no start without ``needs_root_start``. A root with no weights waits for a training artifact.
        """
        trains = job_loop is not None
        memory_store = None
        if samples is None and job_loop is not None:
            # Without a scenario session, the samples are in memory. Their task files and the jobs' data directories
            # go to the store of the job loop, which the training worker reads.
            memory_store = memory_data_store(job_loop.data_store)
            samples = memory_samples(scenario, memory_store).for_trainer("")
        try:
            # The trainer reads the links of its records from its stores; its stages read records again through
            # ``record_reader`` when one is given.
            stored_records = None if samples is None else TrainerRecords(records, samples.store)
            pipeline = pipeline_factory(
                PipelineContext(
                    scenario=scenario,
                    report_type=report_type,
                    admitted_report_type=admitted_report_type,
                    experiment_logger=(experiment_logger if experiment_logger is not None else NullExperimentLogger()),
                    training_mode=training_mode,
                    task_reads=task_storage if task_reads is None else task_reads,
                    sample_listing=sample_listing if sample_listing is not None or samples is None else samples.store,
                    trainer="" if samples is None else samples.trainer,
                    # None gives every kind empty parameters: the training component's own defaults.
                    job_parameters={kind: {} for kind in SAMPLE_KINDS} if job_parameters is None else job_parameters,
                    # A stage can read again a record that the trainer gives from these stores (push_retained), instead of
                    # keeping every body of a long replay.
                    records=stored_records if record_reader is None or stored_records is None else record_reader,
                ),
                PipelineStores(
                    task_storage,
                    samples,
                    None if job_loop is None else job_loop.data_store.job_directories,
                ),
            )
            try:
                if pipeline.context.training_mode != training_mode:
                    raise ValueError("pipeline_factory must preserve the requested training_mode")
                # Only an automatic job needs a size: in manual, each job holds what its request names.
                if trains and training_mode == "auto" and pipeline.facts.job_samples is None:
                    raise PluginConfigError(
                        "the recipe's jobs class has no job_samples: set recipe.jobs.job-samples, "
                        "the fewest samples one training job trains"
                    )
                trainer = cls(
                    scenario=scenario,
                    records=records,
                    pipeline=pipeline,
                    job_loop=job_loop,
                    state=cls.initial_state(
                        scenario, job_loop, root, algorithm_state, needs_root_start=needs_root_start
                    ),
                    record_links=stored_records,
                    memory_store=memory_store,
                )
            except BaseException:
                pipeline.close()
                raise
        except BaseException:
            # The trainer owns the store of its memory samples only once it exists.
            if memory_store is not None:
                memory_store.close()
            raise
        return trainer

    @staticmethod
    def initial_state(
        scenario: str,
        job_loop: JobLoop | None,
        root: ScenarioRoot | None,
        algorithm_state: Mapping[str, Any] | None,
        *,
        needs_root_start: bool = True,
    ) -> dict[str, Any]:
        """The state that a new trainer object of ``scenario`` starts with.

        It is ``algorithm_state``, the trainer's committed state, when one is given. Else a trainer without a
        ``job_loop`` starts with no state, and a trainer that trains starts its first job from ``root``
        (``TrainingComponent.root_start``). Raise ``ValueError`` when such a trainer has no ``root``, and
        ``TrainingStartRefusedError`` when its component cannot start from ``root``. Without ``needs_root_start``, such
        a trainer has no start: its jobs start from the artifacts that their requests name.
        """
        if algorithm_state is not None:
            state = dict(algorithm_state)
            if job_loop is not None and state.get("component") != job_loop.state_component:
                state = replace(JobLoopState.from_dict(state), component=job_loop.state_component).to_dict()
            return state
        if job_loop is None:
            return {}
        if root is None:
            raise ValueError(f"a new trainer of scenario {scenario!r} starts from the scenario's root: give root")
        if root.source.empty_weights:
            return JobLoopState(None, component=job_loop.state_component).to_dict()
        try:
            start = job_loop.component.root_start(root)
        except ValueError as exc:
            if not needs_root_start:
                return JobLoopState(None, component=job_loop.state_component).to_dict()
            raise TrainingStartRefusedError(
                f"scenario {scenario!r} cannot train from its root snapshot {root.artifact.ref.revision}: {exc}"
            ) from exc
        return JobLoopState(start, component=job_loop.state_component).to_dict()

    def __init__(
        self,
        *,
        scenario: str,
        records: RecordStore,
        pipeline: TrainingPipeline,
        state: Mapping[str, Any],
        job_loop: JobLoop | None = None,
        record_links: RecordReader | None = None,
        memory_store: DataStore | None = None,
    ) -> None:
        self._scenario = scenario
        #: The store of the samples that ``build`` made for a trainer without a scenario session, which the trainer
        #: closes; None otherwise.
        self.memory_store = memory_store
        #: Reads the store's links of the records that the trainer reads (``page_links``); None without a sample
        #: store.
        self._record_links = record_links
        self._records = records
        self._pipeline = pipeline
        self._job_loop = job_loop
        #: The fewest samples one job trains: automatic job data holds at least this many. None when the
        #: trainer trains nothing (it reads every record and is never ready).
        self.job_samples = pipeline.facts.job_samples if self.trains else None
        self._state = dict(state)
        self._data_offset = 0
        self._data_sequence = 0
        # The records of other scenarios that this one uses. Commits name the ones that trained, so a new process reads
        # them from the start and ``push_retained`` skips those.
        self._used_sequence = 0
        self._used_read = 0
        self.consumed_record_ids: set[str] = set()
        self._consumed_record_sequence: int = 0
        self.skipped_record_ids: set[str] = set()
        #: The record IDs that a commit of this trainer named; the next commit names the other consumed records.
        self.committed_record_ids: set[str] = set()
        #: The number of job ends that the pipeline has read (``read_job_ends``). A restart can fall between the
        #: durable commit of a job's end and the pipeline reading it, so a new pipeline with no running job reads the
        #: last end again.
        self.job_ends_read = 0
        #: What the trainer's commits up to ``read_commit_number`` say of its jobs. The record selection reads the
        #: commits (``read_commits``), which changes both together; empty and 0 before the first read.
        self.committed_jobs: Mapping[str, CommittedJob] = {}
        self.read_commit_number = 0
        if job_loop is not None:
            restored = JobLoopState.from_dict(self._state)
            self.job_ends_read = restored.finished_jobs - (not restored.jobs and restored.last_job is not None)
        self.pending_commit: JobDataReservation | PendingTrainingResult | None = None
        #: Whether the last job that the trainer tried to submit waits for the training component's check
        #: (``JobCheckPendingError``): the worker then polls, and the next poll submits the job again.
        self.job_check_waits = False
        #: False while the scenario changes its recipe, and after it: the next instance takes the jobs (``stop_jobs``).
        self.takes_jobs = True
        # The result of the last pending commit that went on record: committing it again is a second commit.
        self.recorded_result: TrainingCommit | None = None
        self._lock = Lock()
        self.operations = OperationMetrics(("execution",))
        #: Job polling, submission, cancellation, reconciliation, and commit preparation.
        self.jobs = TrainerJobs(self)
        #: Record paging, sample production, start import, and close lifecycle.
        self.data = TrainerData(self)

    def close(self) -> None:
        """Close the trainer's pipeline and memory store through ``data``."""
        self.data.close()

    def operational_metrics(self) -> dict[str, float | int]:
        """Sample backlog and execution separately; a job of reserved data can be running.

        Unread records are not necessarily trainable. Pipeline counts retain
        their recipe-defined names rather than being guessed into a queue depth.
        A busy pipeline omits its gauges for this sample instead of blocking
        execution metrics behind record push or commit work.
        """
        loss = self._records.loss(self.scenario)
        values = {f"training/{key}": value for key, value in self.operations.snapshot().items()}
        values.update(
            {
                "records/evicted_count": loss.record_count,
                "records/evicted_body_bytes": loss.body_bytes,
                "records/data_incomplete": int(loss.record_count > 0),
            }
        )
        if not self._lock.acquire(blocking=False):
            return values
        try:
            values["records/unread_count"] = self._records.count(self.scenario, after_sequence=self._data_sequence)
            oldest = self._records.replay_page(self.scenario, after_sequence=self._data_sequence, limit=1)
            values["records/oldest_unread_age_seconds"] = (
                max(0.0, time.time() - oldest[0][1].created_at) if oldest else 0.0
            )
            values["training/reserved_job_data"] = int(
                self.pending_commit is not None and self.pending_commit.data is not None
            )
            values["training/auto_enabled"] = int(self._pipeline.context.training_mode == "auto")
            pipeline_metrics = {
                **self._pipeline.status(),
                "job_samples": self.job_samples,
                **self._pipeline.operational_metrics(),
            }
            for name, value in pipeline_metrics.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    values[f"pipeline/{name}"] = int(value) if isinstance(value, bool) else value
        finally:
            self._lock.release()
        return values

    @property
    def scenario(self) -> str:
        return self._scenario

    def set_training_mode(self, training_mode: str) -> None:
        """Serialize mode selection with record push and job data reservation (``TrainingPipeline.set_training_mode``)."""
        with self._lock:
            self._pipeline.set_training_mode(training_mode)

    def consumed_among(self, ids: Iterable[str]) -> frozenset[str]:
        """The IDs among ``ids`` that a commit of this trainer consumed, or that its recovery read as consumed."""
        with self._lock:
            return frozenset(ids) & self.consumed_record_ids

    def queue_requests(self, requests: Iterable[TrainingRequest], failures: Mapping[str, str] | None = None) -> None:
        """Give the pipeline the scenario's queued requests (``TrainingPipeline.queue_requests``)."""
        with self._lock:
            self._pipeline.queue_requests(requests, failures)

    @property
    def reserved_request_id(self) -> str | None:
        """The ID of the request whose job data is reserved for a submission, or None."""
        with self._lock:
            pending = self.pending_commit
            if not isinstance(pending, JobDataReservation) or pending.data.request is None:
                return None
            return pending.data.request.id

    @property
    def submitted_request_id(self) -> str | None:
        """The ID of the request whose submitted job, or whose failure, waits for its commit, or None."""
        with self._lock:
            pending = self.pending_commit
            if not isinstance(pending, PendingTrainingResult) or pending.data is None or pending.data.request is None:
                return None
            return pending.data.request.id

    def fail_pending_request(self, error: str) -> str | None:
        """Mark the reserved request as failed, so its next job data is a skip row; return its ID, or None when no
        request is reserved. ``Scenario.fail_pending_request`` stores the failure."""
        with self._lock:
            pending = self.pending_commit
            if not isinstance(pending, JobDataReservation) or pending.data.request is None:
                return None
            self._pipeline.requests.mark_failed(pending.data.request.id, error)
            return pending.data.request.id

    @property
    def pipeline(self) -> TrainingPipeline:
        return self._pipeline

    @property
    def job_loop(self) -> JobLoop | None:
        return self._job_loop

    @property
    def trains(self) -> bool:
        """Whether this trainer trains: through a job loop."""
        return self._job_loop is not None

    @property
    def running_jobs(self) -> tuple[RunningJob, ...]:
        """The running jobs that this trainer's committed state names."""
        with self._lock:
            return () if self._job_loop is None else JobLoopState.from_dict(self._state).jobs

    @property
    def job_running(self) -> bool:
        """Whether this trainer's committed state names a running job, which its worker polls."""
        return bool(self.running_jobs)

    def accepts_job(self) -> bool:
        """Whether the trainer takes its next job data now. The next job continues the training start unless it is the
        job of a request that names ``train_from`` (``JobLoop.accepts_job``). A failed request submits no job
        (``TrainerJobs.skip_failed_request``): it needs no start and waits for no job. The caller holds the lock."""
        if self._job_loop is None or not self.takes_jobs:
            return False
        request = self._pipeline.sample_reads.next_request()
        if request is not None and self._pipeline.requests.failure(request.id) is not None:
            return True
        continues = request is None or request.train_from is None
        return self._job_loop.accepts_job(JobLoopState.from_dict(self._state), continues=continues)

    def stop_jobs(self, *, jobs_continue: bool) -> bool:
        """Take no job any more, and return True. Return False and change nothing while a job is being submitted, up to
        its commit: another instance of the scenario would not know the job. Do so too while a job runs, unless
        ``jobs_continue``: the next instance of the scenario polls the jobs of this trainer's component."""
        with self._lock:
            pending = self.pending_commit
            if pending is not None and pending.data is not None:
                return False
            if self._job_loop is not None and JobLoopState.from_dict(self._state).jobs and not jobs_continue:
                return False
            self.takes_jobs = False
            return True

    def take_jobs(self) -> None:
        """Take jobs again after ``stop_jobs``."""
        with self._lock:
            self.takes_jobs = True

    def job_slot_free(self) -> bool:
        """Whether ``reserve_job`` can give job data now: data is reserved, or the trainer accepts a job."""
        with self._lock:
            return isinstance(self.pending_commit, JobDataReservation) or (
                self.pending_commit is None and self.accepts_job()
            )

    def needs_polling(self) -> bool:
        """Whether the trainer's worker polls at a fixed interval: a job runs, a job waits for its check, or the
        pipeline's own work runs.

        Otherwise the worker sleeps until the next accepted record.
        """
        with self._lock:
            if self.job_check_waits:
                return True
            if self._job_loop is not None and JobLoopState.from_dict(self._state).jobs:
                return True
            return self._pipeline.background_jobs_running()

    @property
    def state(self) -> Mapping[str, Any]:
        return self._state

    def algorithm_state_dict(self) -> Mapping[str, Any]:
        """Serialize the current algorithm state for artifact metadata."""
        return dict(self._state)

    def job_loop_required(self) -> JobLoop:
        """The job loop of a trainer that trains; raise ``RuntimeError`` for one that does not."""
        if self._job_loop is None:
            raise RuntimeError("only a trainer that trains has a job loop")
        return self._job_loop

    @property
    def has_training_start(self) -> bool:
        """Whether this trainer can start a job without a per-job artifact."""
        with self._lock:
            return self.trains and JobLoopState.from_dict(self._state).start is not None

    @property
    def has_trained(self) -> bool:
        """Whether the trainer's committed state names a job: one that runs, or one that ended."""
        with self._lock:
            if self._job_loop is None:
                return False
            state = JobLoopState.from_dict(self._state)
            return bool(state.jobs) or state.finished_jobs > 0

    @property
    def has_pending_commit(self) -> bool:
        """Whether a commit is in preparation: reserved job data, or a job commit not yet recorded."""
        with self._lock:
            return self.pending_commit is not None

    @property
    def pending_job_data(self) -> JobData | None:
        with self._lock:
            return None if self.pending_commit is None else self.pending_commit.data

    def job_data_ready(self) -> bool:
        """Whether reserved or buildable job data is waiting; a pending job commit holds no job data."""
        with self._lock:
            if self.pending_commit is not None and self.pending_commit.data is not None:
                return True
            return self.trains and self._pipeline.sample_reads.holds_job_data(self.job_samples)

    def holds_untrained_records(self) -> bool:
        """Whether this trainer has records that its jobs would still train on.

        That is the case when rows are unread, job data is ready or reserved,
        or a background job runs. A trainer that trains nothing (``trains``
        is False) has none. The rows that the pipeline keeps for later job data do
        not count, because a rebuilt trainer reads them again from storage.
        """
        if not self.trains:
            return False
        with self._lock:
            if (
                self.pending_commit is not None
                or self._pipeline.background_jobs_running()
                or self._pipeline.sample_reads.holds_job_data(self.job_samples)
            ):
                return True
            if self._pipeline.sample_reads.has_unread_samples():
                return True
            if self._records.has_records(self.scenario, after_sequence=self._data_sequence):
                return True
            samples = self._pipeline.store.store
            used = used_records(
                samples.data, samples.owner, self.scenario, after_sequence=self._used_sequence, limit=1
            )
            return bool(used[1])

    def next_job_listing(self) -> Mapping[str, Any]:
        """The trainer's training mode and the samples of its next automatic job (``TrainingPipeline.next_job_listing``)."""
        with self._lock:
            self._pipeline.sample_reads.read_store()
            return {
                "training_mode": self._pipeline.context.training_mode,
                "samples": list(self._pipeline.sample_reads.next_job_listing()),
            }

    def check_request(self, request: TrainingRequest) -> None:
        """Raise ``ValueError`` unless this trainer can run ``request`` (``TrainingPipeline.check_request``)."""
        with self._lock:
            if request.train_from is None and self.trains and JobLoopState.from_dict(self._state).start is None:
                raise ValueError("select a training artifact or specify train_from before training")
            self._pipeline.sample_reads.check_request(request)

    def pipeline_status(self) -> Mapping[str, Any]:
        """Return caller-visible pipeline state under the pipeline's lock."""
        with self._lock:
            loss = self._records.loss(self.scenario)
            status = {**self._pipeline.status(), "job_samples": self.job_samples}
            if not loss.record_count:
                return status
            return {
                **status,
                "record_data_incomplete": loss.record_count > 0,
                "evicted_record_count": loss.record_count,
                "evicted_body_bytes": loss.body_bytes,
            }
