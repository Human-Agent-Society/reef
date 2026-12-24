from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from threading import Condition, Event

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.polling import became_true, wait_for_value
from tests.support.records import report, token_inference
from tests.support.request_training import file_request, trained_sessions
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.serving import wait_for_serving

from reef.artifact.artifact import Artifact, ArtifactPublicationError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operational_metrics import OperationalMetrics
from reef.control.scenario.training_commits import TrainingCommits
from reef.control.trainers.trainer_data import TrainerData
from reef.core.training_jobs import SavedCheckpoint
from reef.core.work.samples import ProducedSamples
from reef.inference.contracts import InferenceHandler
from reef.observability.base import ExperimentLogger, ExperimentTracker
from reef.protocol.base import ReefError
from reef.samples.service.worker import Selection
from reef.samples.staleness import ServedArtifacts
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import JobQueueComponent
from reef.train.types.results import TrainingCommit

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

    def start(backend_type=None, *, experiment_tracker=None, **component_options):
        component = DurableComponent(tmp_path / "checkpoints", **component_options)
        factory = (backend_type or InMemoryRepositoryBackend).factory(directory=tmp_path / "repository")
        dispatcher = assemble_dispatcher(
            factory,
            live=live_objects(component, component.inference),
            local_artifact_dir=tmp_path / "staged",
            experiment_tracker=experiment_tracker,
            scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
            coordination=memory_coordination(),
        ).start()
        opened.append((component, dispatcher))
        return component, dispatcher

    yield start
    for component, dispatcher in opened:
        component.release.set()
        dispatcher.close()


def _wait_for_jobs(dispatcher: Dispatcher, finished_jobs: int) -> None:
    """Wait until ``finished_jobs`` jobs ended; each job commits its submission, its checkpoint and its end."""

    def done() -> bool:
        status = dispatcher.training_status.build()["scenarios"]["math"]
        return status["finished_jobs"] == finished_jobs and not status["training_jobs"]

    if not became_true(done, timeout_seconds=_ASYNC_WAIT_TIMEOUT_S, interval_seconds=_ASYNC_WAIT_POLL_S):
        pytest.fail(f"scenario did not finish {finished_jobs} jobs: {dispatcher.training_status.build()}")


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
        ) -> ProducedSamples:
            with hold.condition:
                if not hold.condition.wait_for(lambda: not hold.closed, _ASYNC_WAIT_TIMEOUT_S):
                    raise TimeoutError("test did not release the held samples worker")
                hold.running += 1
            try:
                return produce_samples(data, selection, served)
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


@pytest.mark.unit
def test_request_returns_and_inference_resolves_while_training_job_is_blocked(start_dispatcher) -> None:
    component, dispatcher = start_dispatcher(block=True)
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    expected = scenario.repository.require_current_artifact()
    file_request(dispatcher, "math", "t1")
    assert component.started.wait(_ASYNC_WAIT_TIMEOUT_S)
    assert scenario.repository.require_current_artifact() == expected
    component.release.set()
    _wait_for_jobs(dispatcher, 1)
    assert len(component.calls) == 1
    assert scenario.commit_number == 3


def _fail_commits(monkeypatch: pytest.MonkeyPatch, count: int | None = None) -> list[TrainingCommit]:
    """Make the first ``count`` training commits of every scenario fail, or each one until the test restores
    ``TrainingCommits.commit``. Return the list of the results whose commit failed."""
    commit = TrainingCommits.commit
    failures: list[TrainingCommit] = []

    def fail(self: TrainingCommits, result: TrainingCommit, *args: object, **kwargs: object) -> object:
        if count is None or len(failures) < count:
            failures.append(result)
            raise ConnectionError("the store did not answer")
        return commit(self, result, *args, **kwargs)

    monkeypatch.setattr(TrainingCommits, "commit", fail)
    return failures


@pytest.mark.unit
def test_a_lost_submission_commit_records_the_job_that_the_queue_took(start_dispatcher, monkeypatch) -> None:
    component, dispatcher = start_dispatcher()
    submit = JobQueueComponent.submit
    submissions: list[str] = []

    def submitted(self: JobQueueComponent, job: TrainingJob) -> None:
        # A submission that waits for the job's check raises before the next line.
        submit(self, job)
        submissions.append(job.job_id)

    monkeypatch.setattr(JobQueueComponent, "submit", submitted)
    # The job is in the jobs queue, but the commit of its submission fails.
    failures = _fail_commits(monkeypatch, 1)
    file_request(dispatcher, "math", "t1")
    _wait_for_jobs(dispatcher, 1)

    # The retry finds the job in the queue and records it, so the component trains it once.
    assert len(failures) == dispatcher.lifecycle.errors.failure_count("math") == 1
    assert [job.job_id for job in component.calls] == submissions
    history = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    assert {row.training_job_id for row in history} == set(submissions)


@pytest.mark.unit
def test_backend_failure_reaches_reef_status(start_dispatcher, monkeypatch) -> None:
    component, dispatcher = start_dispatcher()

    def fail(job: TrainingJob) -> None:
        del job
        raise RuntimeError("backend submission failed")

    monkeypatch.setattr(component, "submit", fail)
    file_request(dispatcher, "math", "t1")

    # The training service runs the job on the component: the component's failure ends the job, and the job's
    # end reaches the status.
    _wait_for_jobs(dispatcher, 1)
    status = dispatcher.training_status.build()["scenarios"]["math"]["last_training_commit"]
    assert status["metrics"]["training_job"]["event"] == "failed"
    assert status["metrics"]["training_job"]["error"] == "RuntimeError: backend submission failed"


@pytest.mark.unit
def test_lost_ack_publication_commits_the_checkpoint_once(start_dispatcher) -> None:
    BlockingLostAckBackend.started = Event()
    BlockingLostAckBackend.release = Event()
    BlockingLostAckBackend.failed = False
    component, dispatcher = start_dispatcher(BlockingLostAckBackend)
    file_request(dispatcher, "math", "t1")
    assert BlockingLostAckBackend.started.wait(_ASYNC_WAIT_TIMEOUT_S)
    BlockingLostAckBackend.release.set()
    _wait_for_jobs(dispatcher, 1)

    assert len(component.calls) == 1
    published = [row for row in dispatcher.artifacts.list_artifacts("math") if row["operation"] == "training"]
    assert len(published) == 1
    wait_for_serving(dispatcher)
    assert component.inference.served == "w1"


@pytest.mark.unit
def test_weight_inference_does_not_materialize_its_checkpoint(start_dispatcher, monkeypatch) -> None:
    _, dispatcher = start_dispatcher()
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    wait_for_serving(dispatcher)
    monkeypatch.setattr(
        scenario.repository,
        "materialize",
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
    file_request(dispatcher, "math", "t1")
    _wait_for_jobs(dispatcher, 1)
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    first = scenario.repository.require_current_artifact()
    file_request(dispatcher, "math", "t2")
    _wait_for_jobs(dispatcher, 2)

    assert [trained_sessions(job) for job in component.calls] == [["t1"], ["t2"]]
    # Training is linear: the second job starts from the first job's checkpoint.
    assert component.calls[0].start == component.base_start
    assert component.calls[1].start == str(component.checkpoint_root / "1")
    assert scenario.repository.require_current_artifact().parent_revision == first.revision
    with pytest.raises(ReefError, match="already bound"):
        file_request(dispatcher, "other")


@pytest.mark.unit
def test_training_result_metrics_reach_the_durable_commit(start_dispatcher) -> None:
    metrics = {"train/loss": 0.25, "train/grad_norm": 1.5}
    _, dispatcher = start_dispatcher(complete_metrics=metrics)
    dispatcher.lifecycle.registry.get_or_create("math")

    assert dispatcher.training_status.build()["scenarios"]["math"]["last_training_commit"] is None

    file_request(dispatcher, "math", "t1")
    _wait_for_jobs(dispatcher, 1)
    scenario = dispatcher.lifecycle.registry.get_or_create("math")

    # The checkpoint's commit publishes the snapshot and carries the job's training metrics.
    committed = next(record.metrics for record in scenario.store.history() if record.checkpoint)
    assert committed is not None
    assert {key: committed[key] for key in metrics} == metrics
    assert committed["training_job"]["event"] == "checkpoint"
    assert not {"selected", "selection"} & set(committed)
    # The default activation rule serves the checkpoint at its commit.
    [checkpoint] = [record for record in scenario.store.history() if record.checkpoint]
    assert checkpoint.activated and scenario.repository.require_current_artifact() == checkpoint.snapshot
    # The last commit is the job's end.
    status = dispatcher.training_status.build()["scenarios"]["math"]["last_training_commit"]
    assert status["commit_number"] == 3
    assert isinstance(status["recorded_at"], float)
    assert status["metrics"]["training_job"]["event"] == "finished"
    status["metrics"]["training_job"]["event"] = "failed"
    refreshed = dispatcher.training_status.build()["scenarios"]["math"]["last_training_commit"]
    assert refreshed["metrics"]["training_job"]["event"] == "finished"


@pytest.mark.unit
def test_experiment_provider_observes_the_generic_commit_boundary(start_dispatcher) -> None:
    tracker = RecordingExperimentTracker()
    _, dispatcher = start_dispatcher(
        experiment_tracker=tracker,
        complete_metrics={"train/loss": 0.25},
    )

    file_request(dispatcher, "math", "t1")
    _wait_for_jobs(dispatcher, 1)
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    produced = scenario.repository.require_current_artifact()
    committed = next(
        record.metrics
        for record in scenario.store.history()
        if record.snapshot == produced and record.operation == "training"
    )

    assert committed is not None
    assert committed["experiment/provider"] == "test"
    assert committed["experiment/run_id"] == "run-math"
    # One event per commit: the job's submission, its checkpoint and its end. A thread sends the events after the
    # commits, so the end event can come after the job status.
    assert became_true(lambda: len(tracker.events) >= 3, timeout_seconds=_ASYNC_WAIT_TIMEOUT_S)
    assert [event.metrics["training_job"]["event"] for event in tracker.events] == [
        "submitted",
        "checkpoint",
        "finished",
    ]
    event = tracker.events[1]
    assert event.context.scenario == "math"
    assert event.context.recipe == "recipe"
    assert event.context.backend == "stub"
    assert event.context.backend_config == {"job_parameters": {"trajectory": {}, "task": {}}}
    assert event.context.source_artifacts.components == {
        "weights": scenario.repository.materialize(
            scenario.repository.backend.resolve_snapshot(produced.parent_revision)
        ).artifact_id
    }
    assert event.produced_artifacts.components == {"weights": scenario.repository.materialize(produced).artifact_id}
    assert event.metrics["train/loss"] == pytest.approx(0.25)
    assert event.training_job_id == tracker.events[0].training_job_id
    assert scenario.trainer.pipeline.context.experiment_logger is tracker.loggers["math"]
    scenario.trainer.pipeline.context.experiment_logger.log({"accepted": 1}, namespace="processor")
    assert tracker.loggers["math"].logged == [("processor", {"accepted": 1})]


def test_periodic_metrics_report_backlog_during_training_without_status_reads(start_dispatcher, monkeypatch) -> None:
    monkeypatch.setattr(OperationalMetrics, "interval_seconds", 0.01)
    tracker = OperationalExperimentTracker()
    # The hold is in place before the dispatcher starts, so it sees each samples step.
    samples_hold = SamplesHold(monkeypatch)
    _, dispatcher = start_dispatcher(experiment_tracker=tracker)
    # The trainer's cycle executes while it submits the first job: hold the submission.
    started, release = _hold_job_submission(monkeypatch)
    file_request(dispatcher, "math", "t1")
    assert started.wait(_ASYNC_WAIT_TIMEOUT_S)
    # The samples worker must not read the two records that arrive now, so that they are the backlog. A step
    # that began before the hold could read them: the hold waits for it to end before they are stored.
    samples_hold.close()
    dispatcher.records.accept_records((token_inference("i1"), report("r1", "i1")))
    sample = wait_for_operational_sample(tracker, {"records/unread_count": 2, "training/execution/active": 1})
    assert sample["training/execution/elapsed_seconds"] >= 0
    assert sample["records/oldest_unread_age_seconds"] >= 0
    assert sample["training/reserved_job_data"] == 1
    # The pipeline status is exported too.
    assert "pipeline/ready_samples" in sample
    assert not tracker.events
    samples_hold.open()
    release.set()
    _wait_for_jobs(dispatcher, 1)

    def newest_sample() -> dict[str, float | int]:
        return [metrics for namespace, metrics in tracker.loggers["math"].logged if namespace == "operations"][-1]

    # The job can end before the samples worker reads the backlog, and a close stops that worker.
    assert became_true(lambda: newest_sample().get("records/unread_count") == 0, timeout_seconds=_ASYNC_WAIT_TIMEOUT_S)
    dispatcher.close()
    final = newest_sample()
    assert final["records/unread_count"] == 0
    assert final["training/execution/active"] == 0
    assert final["training/failed_attempts_total"] == 0
    assert tracker.closed
    assert not dispatcher.background_threads.metrics_thread.is_alive()


def test_periodic_metrics_keep_failures_after_training_recovery(start_dispatcher, monkeypatch) -> None:
    monkeypatch.setattr(OperationalMetrics, "interval_seconds", 0.01)
    tracker = OperationalExperimentTracker()
    _, dispatcher = start_dispatcher(experiment_tracker=tracker)
    # Control's commit of the job's submission fails until the test restores it.
    commit = TrainingCommits.commit
    failures = _fail_commits(monkeypatch)
    file_request(dispatcher, "math", "t1")
    sample = wait_for_operational_sample(tracker, {"training/error": 1})
    assert sample["training/error"] == 1
    assert not tracker.events
    monkeypatch.setattr(TrainingCommits, "commit", commit)
    dispatcher.lifecycle.local_workers.wake(dispatcher.lifecycle.registry.get_or_create("math"))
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
        file_request(dispatcher, "math", "t1")
        assert started.wait(_ASYNC_WAIT_TIMEOUT_S)
        trainer = dispatcher.lifecycle.registry.get_or_create("math").trainer
        with trainer._lock:
            sample = trainer.operational_metrics()
    finally:
        release.set()
    assert sample["training/execution/active"] == 1
    assert "records/unread_count" not in sample
