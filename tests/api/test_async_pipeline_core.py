from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Condition, Event

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import became_true, wait_for_value
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.serving import wait_for_serving

from reef.artifact import Artifact, ArtifactPublicationError, InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.operational_metrics import OperationalMetrics
from reef.control.scenario.factory import FixedRecipe
from reef.control.trainers.trainer_data import TrainerData
from reef.core.training_jobs import SavedCheckpoint
from reef.core.trajectory.atif import source_record_id
from reef.core.work.samples import ProducedSamples
from reef.inference.contracts import InferenceHandler
from reef.observability import ExperimentLogger, ExperimentTracker
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.service import Selection
from reef.samples.staleness import ServedArtifacts
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitRecord
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import JobQueueComponent

_ASYNC_WAIT_TIMEOUT_S = 10.0
_ASYNC_WAIT_POLL_S = 0.01


class MaterializingInference(StubInferenceRuntime):
    """Serve each snapshot under the version its ``model.txt`` names, so the initial snapshot serves as ``w0``."""

    def serve(self, artifact: Artifact) -> str:
        return super().serve(artifact.materialize())


class DurableComponent(StubTrainingComponent):
    """A component whose jobs run in ``submit``; ``block`` holds a job until the test sets ``release``.

    ``calls`` lists the jobs that trained, and each saved checkpoint carries ``complete_metrics``.
    """

    def __init__(self, checkpoint_root: Path, *, block: bool = False, complete_metrics: dict | None = None) -> None:
        super().__init__(checkpoint_root)
        self.block = block
        self.complete_metrics = complete_metrics or {}
        self.started = Event()
        self.release = Event()
        self.calls: list[TrainingJob] = []
        # A model name gives the engine a served_models row, so the scenario answers model calls.
        self.inference = MaterializingInference(base_url="http://inference", model_path="stub-model")

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        self.calls.append(job)
        self.started.set()
        if self.block and not self.release.wait(_ASYNC_WAIT_TIMEOUT_S):
            raise TimeoutError("test did not release blocked training")
        (checkpoint,) = super().train(job)
        return (SavedCheckpoint(checkpoint.step, checkpoint.path, checkpoint.artifact_path, self.complete_metrics),)


class BlockingLostAckBackend(InMemoryRepositoryBackend):
    started = Event()
    release = Event()
    failed = False

    def publish_stored(self, files, *, metadata, expected_parent, advance_head=True):
        type(self).started.set()
        if not type(self).release.wait(_ASYNC_WAIT_TIMEOUT_S):
            raise TimeoutError("test did not release blocked publication")
        ref = super().publish_stored(
            files, metadata=metadata, expected_parent=expected_parent, advance_head=advance_head
        )
        if not type(self).failed:
            type(self).failed = True
            raise ArtifactPublicationError("lost publication acknowledgement")
        return ref


class ImmediateBackend(InferenceHandler):
    async def inference(self, artifact, path, payload):
        return {"metadata": {"runtime_load_id": "w0"}}


class RecordingExperimentTracker(ExperimentTracker):
    def __init__(self) -> None:
        self.contexts = []
        self.events = []
        self.loggers = {}
        self.closed = False

    def bind_scenario(self, *, scenario, recipe, source_artifacts, run_segment):
        del recipe, source_artifacts, run_segment
        return self.loggers.setdefault(scenario, RecordingExperimentLogger())

    def correlation_metrics(self, context):
        self.contexts.append(context)
        return {
            "experiment/provider": "test",
            "experiment/run_id": f"run-{context.scenario}",
        }

    def record(self, event):
        self.events.append(event)

    def close(self):
        self.closed = True


class RecordingExperimentLogger(ExperimentLogger):
    def __init__(self) -> None:
        self.logged = []

    def log(self, metrics, *, namespace):
        self.logged.append((namespace, dict(metrics)))


class OperationalExperimentTracker(RecordingExperimentTracker):
    @property
    def operational_metrics_enabled(self) -> bool:
        return True


def wait_for_operational_sample(
    tracker: RecordingExperimentTracker, expected: Mapping[str, int]
) -> dict[str, float | int]:
    def find() -> dict[str, float | int] | None:
        for namespace, metrics in tracker.loggers["math"].logged:
            if namespace == "operations" and all(metrics.get(key) == value for key, value in expected.items()):
                return metrics
        return None

    return wait_for_value(
        find,
        timeout_seconds=_ASYNC_WAIT_TIMEOUT_S,
        interval_seconds=_ASYNC_WAIT_POLL_S,
        message=f"no operational sample matching {expected}",
    )


@pytest.fixture
def start_dispatcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Stub jobs finish immediately; polling must not consume the assertion timeout.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    opened = []

    def start(backend_type=None, *, experiment_tracker=None, max_artifact_lag=0, **component_options):
        component = DurableComponent(tmp_path / "checkpoints", **component_options)
        factory = (backend_type or InMemoryRepositoryBackend).factory(directory=tmp_path / "repository")
        dispatcher = Dispatcher(
            factory,
            live=live_objects(component, component.inference),
            local_artifact_dir=tmp_path / "staged",
            experiment_tracker=experiment_tracker,
            scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
            coordination=memory_coordination(),
            recipes=FixedRecipe(TestPolicyRecipe(max_artifact_lag=max_artifact_lag)),
        )
        opened.append((component, dispatcher))
        return component, dispatcher

    yield start
    for component, dispatcher in opened:
        component.release.set()
        dispatcher.close()


def _submit_pair(dispatcher: Dispatcher, suffix: str = "1") -> None:
    """Accept an inference, answered by the artifact that scenario ``math`` serves, and its report."""
    served = dispatcher.get_or_create_scenario("math").serving_artifact_id()
    inference_id = f"inference-{suffix}"
    records = (
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.INFERENCE,
            agent_record_id=inference_id,
            payload={
                "artifact_id": served,
                "response": {"training": {"tokens": [1, 2], "loss_mask": [1], "rollout_log_probs": [-0.2]}},
            },
        ),
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.REPORT,
            agent_record_id=f"report-{suffix}",
            payload={"score": 1.0, "references": [inference_id]},
            references=(inference_id,),
        ),
    )
    for record in records:
        dispatcher.records.accept_record(record)


def _wait_for_jobs(dispatcher: Dispatcher, finished_jobs: int) -> None:
    """Wait until ``finished_jobs`` jobs ended; each job commits its submission, its checkpoint and its end."""

    def done() -> bool:
        status = dispatcher.build_training_status()["scenarios"]["math"]
        return status["finished_jobs"] == finished_jobs and not status["training_jobs"]

    if not became_true(done, timeout_seconds=_ASYNC_WAIT_TIMEOUT_S, interval_seconds=_ASYNC_WAIT_POLL_S):
        pytest.fail(f"scenario did not finish {finished_jobs} jobs: {dispatcher.build_training_status()}")


def _hold_job_submission(monkeypatch: pytest.MonkeyPatch) -> tuple[Event, Event]:
    """Hold control's job submission (the jobs-queue component's ``submit``, which runs in the trainer's cycle) until
    the test sets the returned ``release``; ``started`` is set when a submission waits."""
    started, release = Event(), Event()
    queued_submit = JobQueueComponent.submit

    def held(self: JobQueueComponent, job: TrainingJob) -> None:
        started.set()
        if not release.wait(_ASYNC_WAIT_TIMEOUT_S):
            raise TimeoutError("test did not release the held job submission")
        queued_submit(self, job)

    monkeypatch.setattr(JobQueueComponent, "submit", held)
    return started, release


class SamplesHold:
    """A hold on control's samples step (``TrainerData.produce_samples``) that a test closes and opens.

    Values: ``closed`` is whether a new step waits before it reads records; ``running`` is the number of steps that
    passed the hold and run now. Each step passes the hold while it is open. ``close`` returns when no step runs,
    so no step that passed the hold before ``close`` reads a record that the test stores after it. ``open`` lets
    the waiting steps go on. A step that waits ``_ASYNC_WAIT_TIMEOUT_S`` raises ``TimeoutError``, and so does a
    ``close`` whose running steps do not end within that time.

    Purpose: a test that keeps records unread while a job trains installs it before it stores the records.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.condition = Condition()
        self.closed = False
        self.running = 0
        produce_samples = TrainerData.produce_samples
        hold = self

        def held_samples(
            data: TrainerData,
            selection: Selection | None = None,
            served: ServedArtifacts | None = None,
            *,
            history: Sequence[CommitRecord] = (),
        ) -> ProducedSamples:
            with hold.condition:
                if not hold.condition.wait_for(lambda: not hold.closed, _ASYNC_WAIT_TIMEOUT_S):
                    raise TimeoutError("test did not release the held samples worker")
                hold.running += 1
            try:
                return produce_samples(data, selection, served, history=history)
            finally:
                with hold.condition:
                    hold.running -= 1
                    hold.condition.notify_all()

        monkeypatch.setattr(TrainerData, "produce_samples", held_samples)

    def close(self) -> None:
        """Hold each new step, and return when no step runs; ``TimeoutError`` when a step still runs after
        ``_ASYNC_WAIT_TIMEOUT_S``."""
        with self.condition:
            self.closed = True
            if not self.condition.wait_for(lambda: self.running == 0, _ASYNC_WAIT_TIMEOUT_S):
                raise TimeoutError("a samples step that began before the hold did not end")

    def open(self) -> None:
        """Let the held steps and each new step run."""
        with self.condition:
            self.closed = False
            self.condition.notify_all()


def _wait_for_error(dispatcher: Dispatcher) -> str:
    found: list[str] = []

    def has_error() -> bool:
        error = dispatcher.build_training_status()["error"]
        if isinstance(error, str):
            found.append(error)
            return True
        return False

    if not became_true(has_error, timeout_seconds=_ASYNC_WAIT_TIMEOUT_S, interval_seconds=_ASYNC_WAIT_POLL_S):
        pytest.fail(f"training error was not reported: {dispatcher.build_training_status()}")
    return found[0]


@pytest.mark.unit
def test_report_returns_and_inference_resolves_while_training_job_is_blocked(start_dispatcher) -> None:
    component, dispatcher = start_dispatcher(block=True)
    scenario = dispatcher.get_or_create_scenario("math")
    expected = scenario.current_snapshot()
    _submit_pair(dispatcher)
    assert component.started.wait(_ASYNC_WAIT_TIMEOUT_S)
    assert scenario.current_snapshot() == expected
    component.release.set()
    _wait_for_jobs(dispatcher, 1)
    assert len(component.calls) == 1
    assert scenario.commit_number == 3


@pytest.mark.unit
def test_lost_submission_acknowledgement_resubmits_the_same_job(start_dispatcher, monkeypatch) -> None:
    failure_timeout_seconds = 30
    component, dispatcher = start_dispatcher()
    # Control submits a job by adding it to the jobs queue; the first addition loses its acknowledgement.
    queued_submit = JobQueueComponent.submit
    submissions: list[str] = []

    def lose_first_acknowledgement(self: JobQueueComponent, job: TrainingJob) -> None:
        # A submission that waits for the job's check raises before this line.
        queued_submit(self, job)
        submissions.append(job.job_id)
        if len(submissions) == 1:
            raise ConnectionError("lost submission acknowledgement")

    monkeypatch.setattr(JobQueueComponent, "submit", lose_first_acknowledgement)
    _submit_pair(dispatcher)
    # Each record wakes the worker, so a retry may clear the error before a poll sees it: wait for the count.
    deadline = time.monotonic() + failure_timeout_seconds
    while dispatcher.errors.failure_count("math") == 0 and time.monotonic() < deadline:
        time.sleep(_ASYNC_WAIT_POLL_S)
    assert dispatcher.errors.failure_count("math") == 1
    dispatcher.local_workers.wake(dispatcher.get_or_create_scenario("math"))
    _wait_for_jobs(dispatcher, 1)

    # The retry names the same job, so the component trains it once.
    assert submissions[0] == submissions[1]
    assert len(component.calls) == 1


@pytest.mark.unit
def test_backend_failure_reaches_reef_status(start_dispatcher, monkeypatch) -> None:
    component, dispatcher = start_dispatcher()

    def fail(job: TrainingJob) -> None:
        del job
        raise RuntimeError("backend submission failed")

    monkeypatch.setattr(component, "submit", fail)
    _submit_pair(dispatcher)

    # The training service runs the job on the component: the component's failure ends the job, and the job's
    # end reaches the status.
    _wait_for_jobs(dispatcher, 1)
    status = dispatcher.build_training_status()["scenarios"]["math"]["last_training_commit"]
    assert status["metrics"]["training_job"]["event"] == "failed"
    assert status["metrics"]["training_job"]["error"] == "RuntimeError: backend submission failed"


@pytest.mark.unit
def test_lost_ack_publication_commits_the_checkpoint_once(start_dispatcher) -> None:
    BlockingLostAckBackend.started = Event()
    BlockingLostAckBackend.release = Event()
    BlockingLostAckBackend.failed = False
    component, dispatcher = start_dispatcher(BlockingLostAckBackend)
    _submit_pair(dispatcher)
    assert BlockingLostAckBackend.started.wait(_ASYNC_WAIT_TIMEOUT_S)
    BlockingLostAckBackend.release.set()
    _wait_for_jobs(dispatcher, 1)

    assert len(component.calls) == 1
    published = [row for row in dispatcher.list_artifacts("math") if row["operation"] == "training"]
    assert len(published) == 1
    wait_for_serving(dispatcher)
    assert component.inference.served == "w1"


@pytest.mark.unit
def test_weight_inference_does_not_materialize_its_checkpoint(start_dispatcher, monkeypatch) -> None:
    _, dispatcher = start_dispatcher()
    scenario = dispatcher.get_or_create_scenario("math")
    wait_for_serving(dispatcher)
    monkeypatch.setattr(
        scenario.repository,
        "resolve",
        lambda ref: pytest.fail(f"unexpected inference materialization: {ref.revision}"),
    )

    async def run() -> dict:
        async with TestClient(TestServer(create_app(dispatcher, inference_handler=ImmediateBackend()))) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"x-reef-scenario": "math"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status == 200
            return await response.json()

    assert asyncio.run(run())["metadata"]["runtime_load_id"] == "w0"


@pytest.mark.unit
def test_two_jobs_form_one_deterministic_snapshot_chain(start_dispatcher) -> None:
    component, dispatcher = start_dispatcher()
    _submit_pair(dispatcher)
    _wait_for_jobs(dispatcher, 1)
    scenario = dispatcher.get_or_create_scenario("math")
    first = scenario.current_snapshot()
    _submit_pair(dispatcher, "2")
    _wait_for_jobs(dispatcher, 2)

    assert [source_record_id(job.read_data().samples[0]) for job in component.calls] == [
        "inference-1",
        "inference-2",
    ]
    # Training is linear: the second job starts from the first job's checkpoint.
    assert component.calls[0].start == component.base_start
    assert component.calls[1].start == str(component.checkpoint_root / "1")
    assert scenario.current_snapshot().parent_revision == first.revision
    with pytest.raises(ReefError, match="already bound"):
        dispatcher.get_or_create_scenario("other")


@pytest.mark.unit
def test_training_result_metrics_reach_the_durable_commit(start_dispatcher) -> None:
    metrics = {"train/loss": 0.25, "train/grad_norm": 1.5}
    _, dispatcher = start_dispatcher(complete_metrics=metrics)
    dispatcher.get_or_create_scenario("math")

    assert dispatcher.build_training_status()["scenarios"]["math"]["last_training_commit"] is None

    _submit_pair(dispatcher)
    _wait_for_jobs(dispatcher, 1)
    scenario = dispatcher.get_or_create_scenario("math")

    # The checkpoint's commit publishes the snapshot and carries the job's training metrics.
    committed = next(record.metrics for record in scenario.store.history() if record.checkpoint)
    assert committed is not None
    assert {key: committed[key] for key in metrics} == metrics
    assert committed["training_job"]["event"] == "checkpoint"
    assert not {"selected", "selection"} & set(committed)
    # The default activation rule serves the checkpoint at its commit.
    [checkpoint] = [record for record in scenario.store.history() if record.checkpoint]
    assert checkpoint.activated and scenario.current_snapshot() == checkpoint.snapshot
    # The last commit is the job's end.
    status = dispatcher.build_training_status()["scenarios"]["math"]["last_training_commit"]
    assert status["commit_number"] == 3
    assert isinstance(status["recorded_at"], float)
    assert status["metrics"]["training_job"]["event"] == "finished"
    status["metrics"]["training_job"]["event"] = "failed"
    refreshed = dispatcher.build_training_status()["scenarios"]["math"]["last_training_commit"]
    assert refreshed["metrics"]["training_job"]["event"] == "finished"


@pytest.mark.unit
def test_experiment_provider_observes_the_generic_commit_boundary(start_dispatcher) -> None:
    tracker = RecordingExperimentTracker()
    _, dispatcher = start_dispatcher(
        experiment_tracker=tracker,
        complete_metrics={"train/loss": 0.25},
    )

    _submit_pair(dispatcher)
    _wait_for_jobs(dispatcher, 1)
    scenario = dispatcher.get_or_create_scenario("math")
    produced = scenario.current_snapshot()
    committed = next(
        record.metrics
        for record in scenario.store.history()
        if record.snapshot == produced and record.operation == "training"
    )

    assert committed is not None
    assert committed["experiment/provider"] == "test"
    assert committed["experiment/run_id"] == "run-math"
    # One event per commit: the job's submission, its checkpoint and its end.
    assert [event.metrics["training_job"]["event"] for event in tracker.events] == [
        "submitted",
        "checkpoint",
        "finished",
    ]
    event = tracker.events[1]
    assert event.context.scenario == "math"
    assert event.context.recipe == "test_policy"
    assert event.context.backend == "stub"
    assert event.context.backend_config == {
        "job_parameters": {kind: {"objective": "sft"} for kind in ("trajectory", "task")},
    }
    assert event.context.source_artifacts.components == {
        "weights": scenario.repository.resolve(
            scenario.repository.backend.resolve_snapshot(produced.parent_revision)
        ).artifact_id
    }
    assert event.produced_artifacts.components == {"weights": scenario.repository.resolve(produced).artifact_id}
    assert event.metrics["train/loss"] == pytest.approx(0.25)
    assert event.training_job_id == tracker.events[0].training_job_id
    assert scenario.trainer.pipeline.experiment_logger is tracker.loggers["math"]
    scenario.trainer.pipeline.experiment_logger.log({"accepted": 1}, namespace="processor")
    assert tracker.loggers["math"].logged == [("processor", {"accepted": 1})]


def test_operational_sample_wait_ignores_a_matching_backlog_before_training() -> None:
    tracker = OperationalExperimentTracker()
    logger = RecordingExperimentLogger()
    tracker.loggers["math"] = logger
    logger.log({"records/unread_count": 2, "training/execution/active": 0}, namespace="operations")
    running = {"records/unread_count": 2, "training/execution/active": 1}
    logger.log(running, namespace="operations")

    assert wait_for_operational_sample(tracker, running) == running


def test_periodic_metrics_report_backlog_during_training_without_status_reads(start_dispatcher, monkeypatch) -> None:
    monkeypatch.setattr(OperationalMetrics, "interval_seconds", 0.01)
    tracker = OperationalExperimentTracker()
    # The hold is in place before the dispatcher starts, so it sees each samples step.
    samples_hold = SamplesHold(monkeypatch)
    # The root snapshot answers the second pair while the first job trains, so that pair trains one artifact behind.
    _, dispatcher = start_dispatcher(experiment_tracker=tracker, max_artifact_lag=1)
    # The trainer's cycle executes while it submits the first job: hold the submission.
    started, release = _hold_job_submission(monkeypatch)
    _submit_pair(dispatcher)
    assert started.wait(_ASYNC_WAIT_TIMEOUT_S)
    # The samples worker must not read the second pair, so that the pair's two records are the backlog. A step
    # that began before the hold could read them: the hold waits for it to end before the pair is stored.
    samples_hold.close()
    _submit_pair(dispatcher, "2")
    sample = wait_for_operational_sample(tracker, {"records/unread_count": 2, "training/execution/active": 1})
    assert sample["training/execution/active"] == 1
    assert sample["training/execution/elapsed_seconds"] >= 0
    assert sample["records/oldest_unread_age_seconds"] >= 0
    assert sample["training/reserved_job_data"] == 1
    # A ready report leaves the record stage when its sample is stored, so the reserved job data holds none.
    assert sample["pipeline/waiting_reports"] == 0
    # The pipeline status is exported too; the default buffer holds the data of one job.
    assert "pipeline/ready_samples" in sample
    assert (sample["pipeline/job_samples"], sample["pipeline/buffer_size"]) == (1, 1)
    assert not tracker.events
    samples_hold.open()
    release.set()
    _wait_for_jobs(dispatcher, 2)
    dispatcher.close()
    final = [metrics for namespace, metrics in tracker.loggers["math"].logged if namespace == "operations"][-1]
    assert final["records/unread_count"] == 0
    assert final["training/execution/active"] == 0
    assert final["training/failed_attempts_total"] == 0
    assert tracker.closed
    assert not dispatcher.background_threads.metrics_thread.is_alive()


def test_periodic_metrics_keep_failures_after_training_recovery(start_dispatcher, monkeypatch) -> None:
    monkeypatch.setattr(OperationalMetrics, "interval_seconds", 0.01)
    tracker = OperationalExperimentTracker()
    _, dispatcher = start_dispatcher(experiment_tracker=tracker)
    # Control's submission of the job to the jobs queue fails until the test restores it.
    submit = JobQueueComponent.submit
    failures: list[TrainingJob] = []

    def fail(self: JobQueueComponent, job: TrainingJob) -> None:
        failures.append(job)
        raise ConnectionError("training submission unavailable")

    monkeypatch.setattr(JobQueueComponent, "submit", fail)
    _submit_pair(dispatcher)
    sample = wait_for_operational_sample(tracker, {"training/error": 1})
    assert sample["training/error"] == 1
    assert not tracker.events
    monkeypatch.setattr(JobQueueComponent, "submit", submit)
    dispatcher.local_workers.wake(dispatcher.get_or_create_scenario("math"))
    _wait_for_jobs(dispatcher, 1)
    dispatcher.operational_metrics.record()
    final = [metrics for namespace, metrics in tracker.loggers["math"].logged if namespace == "operations"][-1]
    assert final["training/error"] == 0
    assert final["training/failed_attempts_total"] == len(failures)
    assert final["training/failed_attempts_total"] >= sample["training/failed_attempts_total"]


def test_disabled_tracking_does_not_start_periodic_sampling(start_dispatcher) -> None:
    _, dispatcher = start_dispatcher()
    assert dispatcher.background_threads.metrics_thread is None


def test_processor_lock_does_not_hide_execution_metrics(start_dispatcher, monkeypatch) -> None:
    _, dispatcher = start_dispatcher()
    # The trainer's cycle executes while it submits the job: hold the submission.
    started, release = _hold_job_submission(monkeypatch)
    try:
        _submit_pair(dispatcher)
        assert started.wait(_ASYNC_WAIT_TIMEOUT_S)
        trainer = dispatcher.get_or_create_scenario("math").trainer
        with trainer._lock:
            sample = trainer.operational_metrics()
    finally:
        release.set()
    assert sample["training/execution/active"] == 1
    assert "records/unread_count" not in sample
