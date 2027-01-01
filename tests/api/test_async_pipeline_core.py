from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from threading import Event

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.artifact.artifact import Artifact, ArtifactPublicationError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operational_metrics import OperationalMetrics
from reef.control.scenario.training_commits import TrainingCommits
from reef.core.training_jobs import SavedCheckpoint
from reef.inference.contracts import InferenceHandler
from reef.observability.base import ExperimentLogger, ExperimentTracker
from reef.protocol.base import ReefError
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import JobQueueComponent
from reef.train.types.results import TrainingCommit
from tests.support.coordination import memory_coordination
from tests.support.polling import became_true, wait_for_value
from tests.support.request_training import file_request, trained_sessions
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.serving import wait_for_serving

_ASYNC_WAIT_TIMEOUT_S = 30.0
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
        if self.block and not self.release.wait(2 * _ASYNC_WAIT_TIMEOUT_S):
            raise TimeoutError("test did not release blocked training")
        (checkpoint,) = super().train(job)
        return (SavedCheckpoint(checkpoint.step, checkpoint.path, checkpoint.artifact_path, self.complete_metrics),)


class BlockingLostAckBackend(InMemoryRepositoryBackend):
    started = Event()
    release = Event()
    failed = False

    def publish_stored(self, files, *, metadata, expected_parent, advance_head=True):
        type(self).started.set()
        if not type(self).release.wait(2 * _ASYNC_WAIT_TIMEOUT_S):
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
        return {"metadata": {"runtime_load_id": artifact.artifact_id}}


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
        if not release.wait(2 * _ASYNC_WAIT_TIMEOUT_S):
            raise TimeoutError("test did not release the held job submission")
        queued_submit(self, job)

    monkeypatch.setattr(JobQueueComponent, "submit", held)
    return started, release


@pytest.mark.integration
def test_inference_uses_the_published_version_while_training_advances_the_chain(start_dispatcher, monkeypatch) -> None:
    component, dispatcher = start_dispatcher(block=True)
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    expected = scenario.repository.require_current_artifact()
    file_request(dispatcher, "math", "t1")
    assert component.started.wait(_ASYNC_WAIT_TIMEOUT_S)
    assert scenario.repository.require_current_artifact() == expected
    wait_for_serving(dispatcher)

    async def run() -> dict:
        async with TestClient(TestServer(create_app(dispatcher, inference_handler=ImmediateBackend()))) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"x-reef-scenario": "math"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status == 200
            return await response.json()

    with monkeypatch.context() as patch:
        patch.setattr(
            scenario.repository,
            "materialize",
            lambda ref: pytest.fail(f"unexpected inference materialization: {ref.revision}"),
        )
        assert component.inference.active_artifact_id == scenario.serving_artifact_id()
        assert asyncio.run(run())["metadata"]["runtime_load_id"] == scenario.serving_artifact_id()
    component.release.set()
    _wait_for_jobs(dispatcher, 1)
    assert len(component.calls) == 1
    assert scenario.commit_number == 3
    first = scenario.repository.require_current_artifact()
    file_request(dispatcher, "math", "t2")
    _wait_for_jobs(dispatcher, 2)

    assert [trained_sessions(job) for job in component.calls] == [["t1"], ["t2"]]
    # Training is linear: the second job starts from the first job's checkpoint.
    assert component.calls[0].start == component.base_start
    assert component.calls[1].start == str(component.checkpoint_root / "1")
    assert scenario.repository.require_current_artifact().parent_revision == first.revision
    wait_for_serving(dispatcher)
    assert component.inference.served == "w2"
    assert asyncio.run(run())["metadata"]["runtime_load_id"] == scenario.serving_artifact_id()
    assert [row["operation"] for row in dispatcher.artifacts.list_artifacts("math")] == [
        "training",
        "training",
        "creation",
    ]
    with pytest.raises(ReefError, match="already bound"):
        file_request(dispatcher, "other")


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


@pytest.mark.integration
def test_lost_submission_and_publication_acknowledgements_persist_one_job_and_checkpoint(
    start_dispatcher, monkeypatch
) -> None:
    BlockingLostAckBackend.started = Event()
    BlockingLostAckBackend.release = Event()
    BlockingLostAckBackend.failed = False
    component, dispatcher = start_dispatcher(BlockingLostAckBackend)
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
    assert BlockingLostAckBackend.started.wait(_ASYNC_WAIT_TIMEOUT_S)
    assert len(failures) == dispatcher.lifecycle.errors.failure_count("math") == 1
    BlockingLostAckBackend.release.set()
    _wait_for_jobs(dispatcher, 1)

    assert len(component.calls) == 1
    published = [row for row in dispatcher.artifacts.list_artifacts("math") if row["operation"] == "training"]
    assert len(published) == 1
    wait_for_serving(dispatcher)
    assert component.inference.served == "w1"
    # The retry finds the job in the queue and records it, so the component trains it once.
    assert [job.job_id for job in component.calls] == submissions
    history = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    assert {row.training_job_id for row in history} == set(submissions)
    assert [row.checkpoint for row in history] == [False, True, False]
    assert published[0]["artifact_id"] == dispatcher.lifecycle.registry.reload("math").serving_artifact_id()


@pytest.mark.integration
def test_a_failed_backend_reports_its_error_and_the_next_job_uses_the_unmodified_start(
    start_dispatcher, monkeypatch
) -> None:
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
    assert [row["operation"] for row in dispatcher.artifacts.list_artifacts("math")] == ["creation"]
    monkeypatch.undo()
    file_request(dispatcher, "math", "t2")
    _wait_for_jobs(dispatcher, 2)
    (job,) = component.calls
    assert trained_sessions(job) == ["t2"] and job.start == component.base_start
    status = dispatcher.training_status.build()["scenarios"]["math"]["last_training_commit"]
    assert status["metrics"]["training_job"]["event"] == "finished"
    assert [row["operation"] for row in dispatcher.artifacts.list_artifacts("math")] == ["training", "creation"]


@pytest.mark.integration
def test_training_metrics_agree_across_status_tracker_and_reopened_history(start_dispatcher) -> None:
    metrics = {"train/loss": 0.25, "train/grad_norm": 1.5}
    tracker = RecordingExperimentTracker()
    _, dispatcher = start_dispatcher(
        experiment_tracker=tracker,
        complete_metrics=metrics,
    )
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
    produced = scenario.repository.require_current_artifact()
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
    assert event.context.source_artifacts.components == {
        "weights": scenario.repository.materialize(
            scenario.repository.backend.resolve_snapshot(produced.parent_revision)
        ).artifact_id
    }
    assert event.produced_artifacts.components == {"weights": scenario.repository.materialize(produced).artifact_id}
    assert event.metrics["train/loss"] == pytest.approx(0.25)
    assert event.training_job_id == tracker.events[0].training_job_id
    assert scenario.trainer.experiment_logger is tracker.loggers["math"]
    scenario.trainer.experiment_logger.log({"accepted": 1}, namespace="processor")
    assert tracker.loggers["math"].logged == [("processor", {"accepted": 1})]
    reopened = dispatcher.lifecycle.registry.reload("math")
    assert [event.metrics for event in tracker.events] == [record.metrics for record in reopened.store.history()]


def test_periodic_metrics_report_a_running_job_without_status_reads(start_dispatcher, monkeypatch) -> None:
    monkeypatch.setattr(OperationalMetrics, "interval_seconds", 0.01)
    tracker = OperationalExperimentTracker()
    _, dispatcher = start_dispatcher(experiment_tracker=tracker)
    # The trainer's cycle executes while it submits the first job: hold the submission.
    started, release = _hold_job_submission(monkeypatch)
    file_request(dispatcher, "math", "t1")
    assert started.wait(_ASYNC_WAIT_TIMEOUT_S)
    sample = wait_for_operational_sample(tracker, {"training/execution/active": 1})
    assert sample["training/execution/elapsed_seconds"] >= 0
    assert sample["training/reserved_job_data"] == 1
    assert "pipeline/queued_requests" in sample
    assert not tracker.events
    release.set()
    _wait_for_jobs(dispatcher, 1)

    dispatcher.close()
    final = [metrics for namespace, metrics in tracker.loggers["math"].logged if namespace == "operations"][-1]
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
