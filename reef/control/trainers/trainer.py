"""The trainer: training requests into jobs, and each job's progress into commits.

A trainer that trains hands the data of each training request to its ``JobLoop``, which submits training jobs and turns
their saved checkpoints into commits (``reef.control.trainers.job_loop``): weight jobs, and the harness steps of the
harness training component. A request is consumed in a commit before the trainer forgets it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any

from reef.artifact.artifact import Artifact
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.trainers.memory_store import memory_data_store
from reef.control.trainers.request_job_data import RequestInputs, RequestJobData
from reef.control.trainers.trainer_jobs import TrainerJobs, TrainerJobsBase
from reef.control.trainers.trainer_types import PendingTrainingResult, request_of
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.training_request import TrainingRequest
from reef.observability.base import ExperimentLogger, NullExperimentLogger
from reef.observability.operations import OperationMetrics
from reef.protocol.records import AgentRecord
from reef.storage.data.store import DataStore
from reef.storage.scenario.record_items import used_record
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import TrainerSamples, memory_samples
from reef.train.component import ScenarioRoot
from reef.train.types.results import TrainingCommit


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


class Trainer(TrainerJobsBase):
    """Turn a scenario's training requests into jobs, and each job's progress into commits.

    Values: ``samples`` is the scenario's samples as this trainer reads them, or None for a trainer that trains
    nothing and has no scenario session. ``job_data`` holds the queued requests and the data of the next job, or None
    for a trainer that trains nothing. ``experiment_logger`` takes the metrics of the scenario's operations.

    A trainer that trains submits jobs through its ``JobLoop``. A trainer without one trains nothing: it takes no
    request and is never ready.

    Purpose: ``reef.control.trainers.builder.build_trainer`` builds it, and the scenario runs it one step at a time.
    A pass of the scenario's worker reads the queued requests and the trainer's own state. It does not read the
    commit history: ``consumed_record_ids`` holds what the commits consumed, from the recovery and from each commit
    that this process settled. A pass that fails changes neither, so the next one starts at the same request.
    """

    @classmethod
    def build(
        cls,
        scenario: str,
        records: RecordStore,
        *,
        job_loop: JobLoop | None = None,
        inputs: RequestInputs | None = None,
        root: ScenarioRoot | None = None,
        algorithm_state: Mapping[str, Any] | None = None,
        experiment_logger: ExperimentLogger | None = None,
        samples: TrainerSamples | None = None,
        needs_root_start: bool = True,
    ) -> Trainer:
        """Build a trainer.

        A trainer trains through ``job_loop`` (weight jobs, or harness steps as jobs of the harness training
        component), or trains nothing without one. ``inputs`` is what its requests can name; None allows uploaded
        trajectories alone. Without ``samples``, a trainer that trains keeps its samples in memory.
        ``algorithm_state`` is the trainer's committed state, or
        ``None`` for a trainer that has none. Such a trainer that trains
        starts its first job from ``root``, its scenario's root snapshot
        (``TrainingComponent.root_start``); ``root`` is then required, and a
        root that the component cannot start from raises
        ``TrainingStartRefusedError``, or gives the trainer no start without ``needs_root_start``. A root with no weights waits for a training artifact.
        """
        memory_store = None
        if samples is None and job_loop is not None:
            # Without a scenario session, the samples are in memory. Their task files and the jobs' data directories
            # go to the store of the job loop, which the training worker reads.
            memory_store = memory_data_store(job_loop.data_store)
            samples = memory_samples(scenario, memory_store).for_trainer("")
        try:
            return cls(
                scenario=scenario,
                records=records,
                samples=samples,
                inputs=RequestInputs() if inputs is None else inputs,
                job_loop=job_loop,
                state=cls.initial_state(scenario, job_loop, root, algorithm_state, needs_root_start=needs_root_start),
                experiment_logger=experiment_logger,
                memory_store=memory_store,
            )
        except BaseException:
            # The trainer owns the store of its memory samples only once it exists.
            if memory_store is not None:
                memory_store.close()
            raise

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
        state: Mapping[str, Any],
        samples: TrainerSamples | None = None,
        inputs: RequestInputs | None = None,
        job_loop: JobLoop | None = None,
        experiment_logger: ExperimentLogger | None = None,
        memory_store: DataStore | None = None,
    ) -> None:
        self._scenario = scenario
        #: The store of the samples that ``build`` made for a trainer without a scenario session, which the trainer
        #: closes; None otherwise.
        self.memory_store = memory_store
        self._records = records
        self.samples = samples
        self.experiment_logger = NullExperimentLogger() if experiment_logger is None else experiment_logger
        self._job_loop = job_loop
        self.job_data: RequestJobData | None = None
        if job_loop is not None:
            if samples is None:
                raise ValueError("a trainer that trains needs the scenario's samples")
            self.job_data = RequestJobData(
                samples,
                RequestInputs() if inputs is None else inputs,
                job_directories=job_loop.data_store.job_directories,
            )
        self._state = dict(state)
        #: What the commits of this trainer consumed: the IDs of requests, and ``sample:<id>`` of each trained sample.
        self.consumed_record_ids: set[str] = set()
        self.pending_commit: TrainingRequest | PendingTrainingResult | None = None
        #: Whether the last job that the trainer tried to submit waits for the training component's check
        #: (``JobCheckPendingError``): the worker then polls, and the next poll submits the job again.
        self.job_check_waits = False
        # The result of the last pending commit that went on record: committing it again is a second commit.
        self.recorded_result: TrainingCommit | None = None
        self._lock = Lock()
        self.operations = OperationMetrics(("execution",))
        #: Job polling, submission, cancellation, reconciliation, and commit preparation.
        self.jobs = TrainerJobs(self)

    def close(self) -> None:
        """Close the job loop and the memory store. The caller runs no cycle of the trainer any more: a submission
        writes to both without the trainer lock."""
        with self._lock:
            try:
                if self._job_loop is not None:
                    self._job_loop.close()
            finally:
                if self.memory_store is not None:
                    self.memory_store.close()

    def operational_metrics(self) -> dict[str, float | int]:
        """Reserved work and execution separately; a job of reserved data can be running.

        A busy trainer omits its gauges for this sample instead of blocking
        execution metrics behind job data or commit work.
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
            values["training/reserved_job_data"] = int(request_of(self.pending_commit) is not None)
            if self.job_data is not None:
                values["pipeline/queued_requests"] = len(self.job_data.requests.queued)
        finally:
            self._lock.release()
        return values

    @property
    def scenario(self) -> str:
        return self._scenario

    def consumed_among(self, ids: Iterable[str]) -> frozenset[str]:
        """The IDs among ``ids`` that a commit of this trainer consumed, or that its recovery read as consumed."""
        with self._lock:
            return frozenset(ids) & self.consumed_record_ids

    def restore_consumed_records(self, consumed_ids: frozenset[str]) -> None:
        """Add what the scenario's commits consumed before this trainer was built, so that no request trains twice."""
        with self._lock:
            self.consumed_record_ids.update(consumed_ids)

    def queue_requests(self, requests: Iterable[TrainingRequest], failures: Mapping[str, str] | None = None) -> None:
        """Hold the scenario's queued requests, oldest first: each one that this trainer did not consume yet.

        The scenario reads them from the training request queue before each step. ``failures`` holds what the failed
        step of each failed request said, by ID, as the queue stores it; they join the failures that this trainer
        holds. A request that left the queue, because a commit consumed it, leaves the trainer with its failure. A
        trainer that trains nothing holds no request.
        """
        if self.job_data is None:
            return
        with self._lock:
            self.job_data.requests.refresh(requests, failures)

    def request_failure(self, request_id: str) -> str | None:
        """What the failed step of the queued request ``request_id`` said, or None when it did not fail."""
        return None if self.job_data is None else self.job_data.requests.failure(request_id)

    def used_record(self, record_id: str) -> AgentRecord | None:
        """The record item of another scenario that this scenario uses, read as its record, or None."""
        if self.samples is None:
            return None
        store = self.samples.store
        return used_record(store.data, store.owner, self.scenario, record_id)

    # ------------------------------------------------------------ the training start

    @property
    def start_files(self) -> tuple[str, ...] | None:
        """The files of a start that ``import_start`` reads (``TrainingBackendFacts.start_files`` of the trainer's
        component); None for all of them, and for a trainer that trains nothing."""
        return None if self._job_loop is None else self._job_loop.component.facts.start_files

    def import_start(self, artifact: Artifact) -> str:
        """The start of a job that trains from ``artifact``, the trainer's component of a snapshot, local with at
        least the files of ``start_files`` (``TrainingComponent.snapshot_start``): control's component checks the
        artifact and names its snapshot, and the training service imports it when it takes the job. Raise
        ``TrainingStartRefusedError`` when this trainer cannot start from ``artifact``."""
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
        """Set the training start to ``start``, what ``import_start`` gave for an artifact, after the component
        cancelled the running job that continues the start before (``JobLoop.stop_continuing``). Raise
        ``CommitPendingError`` while a commit is in preparation. Raise the error of the component when it does not
        cancel the job: the trainer does not change then. A sync and a replay at a restart set their start here."""
        with self._lock:
            if self.pending_commit is not None:
                raise CommitPendingError("cannot set the training start while a training result waits for its commit")
            job_loop = self.job_loop_required()
            loop_state = JobLoopState.from_dict(self._state)
            job_loop.stop_continuing(loop_state)
            self.apply_start_locked(job_loop, loop_state, start)

    def apply_start_locked(self, job_loop: JobLoop, state: JobLoopState, start: str) -> None:
        """Install the new start under the trainer lock. The caller orders cancellation around this change."""
        self._state = job_loop.started_from(state, start).to_dict()

    @contextmanager
    def starting_from(self, start: str) -> Iterator[None]:
        """Hold the trainer while the caller's block runs, then do what ``start_from(start)`` does, in the other
        order: the trainer takes the start before the component cancels the job.

        The block stores the record of the start. No training result becomes pending between the check and the
        change of the start, so the trainer takes the start that the record names. Raise ``CommitPendingError``
        before the block while a commit is in preparation. When the block raises, the trainer does not change.
        The block must not call a method of the trainer that takes its lock.
        """
        with self._lock:
            if self.pending_commit is not None:
                raise CommitPendingError("cannot set the training start while a training result waits for its commit")
            job_loop = self.job_loop_required()
            loop_state = JobLoopState.from_dict(self._state)
            yield
            # The trainer takes the start before the component stops the job that continued the start before. When
            # the stop fails, the job stays marked cancelled: its checkpoints publish nothing, and the next start
            # or the cancel of the scenario's jobs (``TrainerJobs.cancel_job``) stops it again.
            self.apply_start_locked(job_loop, loop_state, start)
            job_loop.stop_continuing(loop_state)

    @contextmanager
    def starting_from(self, start: str) -> Iterator[None]:
        """Hold the trainer while the caller's block stores the start record, then take ``start``.

        Raise ``CommitPendingError`` before the block while a commit is in preparation. When the block raises, the
        trainer does not change. The block must not call a method of the trainer that takes its lock.
        """
        with self._lock:
            if self.pending_commit is not None:
                raise CommitPendingError("cannot set the training start while a training result waits for its commit")
            yield
            loop_state = JobLoopState.from_dict(self._state)
            self._state = self.job_loop_required().started_from(loop_state, start).to_dict()

    # ------------------------------------------------------------ jobs

    @property
    def reserved_request_id(self) -> str | None:
        """The ID of the request that is reserved for a submission, or None."""
        with self._lock:
            pending = self.pending_commit
            return pending.id if isinstance(pending, TrainingRequest) else None

    @property
    def submitted_request_id(self) -> str | None:
        """The ID of the request whose submitted job, or whose failure, waits for its commit, or None."""
        with self._lock:
            pending = self.pending_commit
            if not isinstance(pending, PendingTrainingResult) or pending.request is None:
                return None
            return pending.request.id

    def fail_pending_request(self, error: str) -> str | None:
        """Mark the reserved request as failed, so its next step is a skip row; return its ID, or None when no
        request is reserved. ``Scenario.fail_pending_request`` stores the failure."""
        with self._lock:
            pending = self.pending_commit
            if not isinstance(pending, TrainingRequest):
                return None
            self.job_data_required().requests.mark_failed(pending.id, error)
            return pending.id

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
        (``TrainerJobs.submit_job``): it needs no start and waits for no job. The caller holds the lock."""
        if self._job_loop is None or self.job_data is None:
            return False
        request = self.job_data.next_request()
        if request is not None and self.job_data.requests.failure(request.id) is not None:
            return True
        continues = request is None or request.train_from is None
        return self._job_loop.accepts_job(JobLoopState.from_dict(self._state), continues=continues)

    def job_slot_free(self) -> bool:
        """Whether ``reserve_job`` can give a request now: one is reserved, or the trainer accepts a job."""
        with self._lock:
            return isinstance(self.pending_commit, TrainingRequest) or (
                self.pending_commit is None and self.accepts_job()
            )

    def needs_polling(self) -> bool:
        """Whether the trainer's worker polls at a fixed interval: a job runs, or a job waits for its check.

        Otherwise the worker sleeps until the next request.
        """
        with self._lock:
            if self.job_check_waits:
                return True
            return self._job_loop is not None and bool(JobLoopState.from_dict(self._state).jobs)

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

    def job_data_required(self) -> RequestJobData:
        """The job data of a trainer that trains; raise ``RuntimeError`` for one that does not."""
        if self.job_data is None:
            raise RuntimeError("only a trainer that trains has job data")
        return self.job_data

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
    def pending_request(self) -> TrainingRequest | None:
        """The request that is reserved for a submission, or whose submitted job waits for its commit, or None."""
        with self._lock:
            return request_of(self.pending_commit)

    def job_data_ready(self) -> bool:
        """Whether a request is reserved, waits for its commit, or waits in the queue."""
        with self._lock:
            return request_of(self.pending_commit) is not None or (
                self.job_data is not None and self.job_data.next_request() is not None
            )

    def holds_waiting_work(self) -> bool:
        """Whether this trainer has work that needs its scenario loaded: a commit in preparation, or a waiting
        request. A trainer that trains nothing (``trains`` is False) has none. Records are no work: a job trains only
        what its request names."""
        with self._lock:
            return self.job_data is not None and (
                self.pending_commit is not None or self.job_data.next_request() is not None
            )

    def check_request(self, request: TrainingRequest) -> None:
        """Raise ``ValueError`` unless this trainer can run ``request`` (``RequestJobData.check_request``)."""
        with self._lock:
            if self.job_data is None:
                raise ValueError("this scenario trains nothing")
            if request.train_from is None and JobLoopState.from_dict(self._state).start is None:
                raise ValueError("select a training artifact or specify train_from before training")
            self.job_data.check_request(request)

    def record_loss_status(self) -> Mapping[str, Any]:
        """The records that retention removed before a trainer read them, for the scenario's status; empty when there
        are none."""
        with self._lock:
            loss = self._records.loss(self.scenario)
            if not loss.record_count:
                return {}
            return {
                "record_data_incomplete": True,
                "evicted_record_count": loss.record_count,
                "evicted_body_bytes": loss.body_bytes,
            }
