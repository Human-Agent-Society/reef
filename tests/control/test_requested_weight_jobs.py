"""The weight jobs of training requests: their commits, a restart, a new start, a delete and the job's check."""

from __future__ import annotations

import asyncio
import shutil
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from aiohttp import web
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactNotFoundError
from reef.artifact.backend import ArtifactBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control import ingest
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.factory import ScenarioFactory
from reef.control.scenario.live_objects import DeploymentChecks, LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.job_loop import JobLoopState, RunningJob
from reef.control.trainers.request_job_data import RequestDataError, RequestJobData, WrittenRequest
from reef.control.trainers.trainer_types import committed_jobs
from reef.control.workers.training import SUBMISSION_RETRY_SECONDS, LocalTrainingWorkers, SubmissionRepeatedError
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.core.work.queue import NewWork, WorkItem
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE, job_records_content
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.data.http_client import RemoteQueueUnavailableError
from reef.execution.listener import bind_listener
from reef.execution.workers import SERVICE_NAMES
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import JobDataRef
from reef.storage.data.job_directories import JobDirectories
from reef.storage.data.tasks import TaskFileStore, TaskStoreError
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import SampleStore, StoredSample, TrainerSamples, consumed_sample_id
from reef.storage.scenario.store import ScenarioStore
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import SnapshotStart
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR, scenario_requests
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from reef.train.types.results import TrainingCommit
from tests.support.component_trainers import accept_drafts, checked_commit, stop_workers, wait_for_job_check
from tests.support.harbor_tasks import task_for
from tests.support.polling import became_true
from tests.support.request_training import (
    add_trajectories,
    file_request,
    queue_request,
    request_body,
    trained_sessions,
)
from tests.support.runtime_stubs import VERSION_FILE, StubInferenceRuntime, StubTrainingComponent
from tests.support.serving import wait_for_serving

#: The services of a dispatcher whose jobs wait in the queue: the test runs the training service itself.
WITHOUT_TRAINING = frozenset(SERVICE_NAMES) - {"training"}


class HeldJobs(StubTrainingComponent):
    """A component whose jobs run until the test finishes them: ``submit`` leaves a job running.

    A job enters ``submitted`` after its status: the test waits on ``submitted`` from another thread and then finishes
    or cancels the job, which a later ``running`` status would undo.
    """

    def submit(self, job: TrainingJob) -> None:
        if job.job_id in self.statuses:
            return
        self.statuses[job.job_id] = JobStatus(job.job_id, "running")
        self.submitted.append(job)

    def finish(self, job: TrainingJob) -> None:
        """End ``job`` with the checkpoint that the stub saves for it."""
        self.statuses[job.job_id] = JobStatus(job.job_id, "finished", self.train(job))


class Deployment:
    """Opens the dispatchers of one deployment, one after another as its restarts do, over the same records, work
    queues and artifact store, and closes each at teardown."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.backends: ArtifactBackend = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
        self.opened: list[Dispatcher] = []

    def open(
        self,
        training: StubTrainingComponent,
        *,
        hold_local_cycles: bool = True,
        in_memory: bool = False,
        components: frozenset[str] = frozenset(SERVICE_NAMES),
    ) -> Dispatcher:
        """A dispatcher of scenarios without a recipe whose jobs ``training`` runs. With ``hold_local_cycles``, no
        trainer's worker makes a commit, so the test makes each one."""
        records = self.tmp_path / "records"
        storage = SQLiteScenarioStorage(None if in_memory else records)
        dispatcher = assemble_dispatcher(
            self.backends,
            live=LiveObjects(runtime=StubInferenceRuntime(), training=training, data_store=storage.data),
            local_artifact_dir=self.tmp_path / "staged",
            scenario_storage=storage,
            # The work queues live beside the records, so a restart finds the running job, as in a deployment.
            coordination=open_coordination("sqlite", agent_record_dir=str(records), record_database_url=None),
            hold_local_cycles=hold_local_cycles,
            components=components,
        ).start()
        self.opened.append(dispatcher)
        return dispatcher

    @contextmanager
    def checking(self, dispatcher: Dispatcher, training: StubTrainingComponent) -> Iterator[None]:
        """A training service that answers the checks of jobs and runs no job."""
        worker = TrainingCheckWorker(
            training,
            dispatcher.coordination.work_queue,
            dispatcher.job_directory_store,
            self.backends,
            worker_id="checks",
            poll_seconds=0.01,
        )

        worker.start()
        try:
            yield
        finally:
            worker.stop()

    def close(self) -> None:
        for dispatcher in reversed(self.opened):
            dispatcher.close()


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    # A trainer's worker polls a job that runs, or that waits for its check, at this interval.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.05)
    opened = Deployment(tmp_path)
    yield opened
    opened.close()


def scenario_for(dispatcher: Dispatcher, name: str = "math") -> Scenario:
    scenario = dispatcher.lifecycle.registry.get_or_create(name)
    assert scenario is not None
    return scenario


def queued_job(queue: WorkQueue, job_id: str) -> WorkItem:
    item = queue.read(JOBS_QUEUE, job_id)
    assert item is not None
    return item


def loaded(dispatcher: Dispatcher) -> Scenario:
    """Scenario ``math``, once its selected artifact serves."""
    scenario = scenario_for(dispatcher)
    wait_for_serving(dispatcher)
    return scenario


def submit_job(scenario: Scenario) -> None:
    """Commit the submission of the oldest queued request's job."""
    result = checked_commit(scenario)
    assert result is not None and result.metrics["training_job"]["event"] == "submitted"
    scenario.training_commits.commit(result)


def settle_job(scenario: Scenario) -> None:
    """Commit the running job's checkpoints and its end, as the trainer's worker does once the training worker
    reported them in the jobs queue."""
    while scenario.trainer.job_running:
        scenario.training_commits.commit(next_commit(scenario))


def next_commit(scenario: Scenario) -> TrainingCommit:
    """The trainer's next prepared commit, once the training worker reported the news that it needs."""
    deadline = time.monotonic() + 10
    while (result := scenario.next_commit()) is None:
        assert time.monotonic() < deadline, "the training worker did not report the running job"
        time.sleep(0.01)
    return result


def submitted_jobs(training: StubTrainingComponent, count: int) -> list[TrainingJob]:
    """The jobs that ``training`` took, once the training worker gave it ``count`` of them from the jobs queue."""
    assert became_true(lambda: len(training.submitted) == count)
    return training.submitted


def job_events(scenario: Scenario) -> list[str | None]:
    return [(record.metrics or {}).get("training_job", {}).get("event") for record in scenario.store.history()]


def loop_state(scenario: Scenario) -> JobLoopState:
    return JobLoopState.from_dict(scenario.trainer.state)


def root_artifact(scenario: Scenario) -> str:
    """The artifact of the scenario's root snapshot."""
    return scenario.repository.materialize(scenario.repository.start_artifact).artifact_id


def lose_submission_answers(dispatcher: Dispatcher, monkeypatch: pytest.MonkeyPatch, *, count: int = 1) -> list[str]:
    """Lose the answer of the next ``count`` submissions: the jobs queue stores the job, and the caller gets a
    connection error. Return the list that gets the ID of each such job."""
    queue = dispatcher.coordination.work_queue
    append = queue.append
    lost: list[str] = []

    def append_and_lose_the_answer(work: NewWork, *, now: float | None = None) -> WorkItem:
        item = append(work, now=now)
        if work.queue == JOBS_QUEUE and len(lost) < count:
            lost.append(item.id)
            raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")
        return item

    monkeypatch.setattr(queue, "append", append_and_lose_the_answer)
    return lost


def manual_cycles(dispatcher: Dispatcher, monkeypatch: pytest.MonkeyPatch) -> LocalTrainingWorkers:
    """The workers of ``dispatcher``, whose cycles the test runs itself: a wake starts no competing worker."""
    workers = dispatcher.lifecycle.local_workers
    monkeypatch.setattr(workers, "start", lambda scenario, component=None: None)
    dispatcher.open_local_cycles()
    return workers


def run_until_submitted(dispatcher: Dispatcher, workers: LocalTrainingWorkers) -> None:
    """Run cycles until a commit records a submitted job."""

    def submitted() -> bool:
        workers.process_step("math")
        return "submitted" in job_events(scenario_for(dispatcher))

    assert became_true(submitted)


COMPLETED = ["submitted", "checkpoint", "finished"]


def consumed(request: str, *samples: str) -> set[str]:
    return {request, *(consumed_sample_id(name) for name in samples)}


def finish_next(scenario: Scenario, training: HeldJobs, request_id: str, *sessions: str) -> TrainingJob:
    count = len(training.submitted) + 1
    submit_job(scenario)
    job = submitted_jobs(training, count)[-1]
    assert job.request_id == request_id and trained_sessions(job) == list(sessions)
    assert scenario.store.history()[-1].consumed_ids == consumed(request_id, *sessions)
    training.finish(job)
    settle_job(scenario)
    return job


@pytest.mark.integration
def test_restarts_preserve_the_job_and_block_start_changes_until_its_checkpoint_commits(
    tmp_path: Path, deployment: Deployment
) -> None:
    first = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(first)
    scenario = loaded(dispatcher)
    request = queue_request(scenario, "t1")
    submit_job(scenario)
    [original] = submitted_jobs(first, 1)
    dispatcher.close()

    # The replacement training service has no local state from the first worker.
    training = HeldJobs(tmp_path / "other-checkpoints")
    restarted = deployment.open(training, hold_local_cycles=False)
    restarted.lifecycle.preload_scenarios(("math",))
    scenario = scenario_for(restarted)
    [job] = submitted_jobs(training, 1)
    assert (job.job_id, job.request_id, trained_sessions(job)) == (original.job_id, request, ["t1"])
    assert job_events(scenario) == ["submitted"]
    assert [running.job_id for running in loop_state(scenario).jobs] == [job.job_id]
    training.finish(job)
    assert became_true(lambda: job_events(scenario) == COMPLETED)
    assert scenario.store.history()[0].consumed_ids == consumed(request, "t1")
    served = scenario.repository.require_current_artifact()
    root = root_artifact(scenario)
    scenario.artifact_changes.train_from(root)
    named = loop_state(scenario).start
    assert named is not None
    assert SnapshotStart.from_text(named) == SnapshotStart(scenario.repository.start_artifact.revision)
    restarted.close()

    # The new start has a train_from record but no training commit yet.
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    assert scenario.repository.require_current_artifact() == served
    assert loop_state(scenario).start == named and training.imported == []
    second = queue_request(scenario, "t2")
    submit_job(scenario)
    [_, resumed] = submitted_jobs(training, 2)
    assert resumed.request_id == second and resumed.start == str(training.imported[-1])
    training.finish(resumed)
    decided = next_commit(scenario)
    assert decided.metrics["training_job"]["event"] == "checkpoint"
    assert scenario.trainer.pending_request is None and scenario.trainer.has_pending_commit
    for change in (scenario.artifact_changes.activate, scenario.artifact_changes.train_from):
        with pytest.raises(CommitPendingError, match="waits for its commit"):
            change(root)
        assert scenario.repository.require_current_artifact() == served
    scenario.training_commits.commit(decided)
    assert scenario.repository.require_current_artifact() != served
    settle_job(scenario)
    scenario.artifact_changes.activate(root)
    recovered = dispatcher.lifecycle.registry.reload("math")
    assert recovered.repository.require_current_artifact().revision == recovered.repository.start_artifact.revision
    assert [event for event in job_events(recovered) if event] == COMPLETED * 2


@pytest.mark.integration
@pytest.mark.parametrize(
    "in_memory, initial", [(True, "root"), (True, "job"), (True, "sync"), (False, "root"), (False, "sync")]
)
def test_a_late_checkpoint_branches_without_reparenting_or_reactivating_newer_steps(
    tmp_path: Path, deployment: Deployment, in_memory: bool, initial: str
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, in_memory=in_memory)
    scenario = loaded(dispatcher)
    root = root_artifact(scenario)
    earlier: Sequence[str | None] = []
    if initial == "job":
        queue_request(scenario)
        submit_job(scenario)
        [previous] = submitted_jobs(training, 1)
        training.finish(previous)
        settle_job(scenario)
        previous_artifact = committed_jobs(scenario.store.history())[previous.job_id].artifact_id
        assert previous_artifact is not None
        root = previous_artifact
        earlier = COMPLETED
    elif initial == "sync":
        synced = tmp_path / "synced"
        synced.mkdir()
        (synced / VERSION_FILE).write_text("w-synced")
        root = scenario.artifact_changes.sync_artifact(
            Artifact.local(synced), component="weights", expected_selection=scenario.artifact_selection(), metrics={}
        ).artifact_id
        earlier = [None]  # A sync sets the training start without a job event.
    queue_request(scenario)
    submit_job(scenario)
    job = submitted_jobs(training, 2 if initial == "job" else 1)[-1]
    saved = {}
    artifacts = {}
    for step in (8, 4, 2, 6):
        path = tmp_path / f"step-{step}"
        path.mkdir()
        (path / VERSION_FILE).write_text(f"w{step}")
        saved[step] = SavedCheckpoint(step, str(path), str(path), {"loss": step})
        training.statuses[job.job_id] = JobStatus(
            job.job_id, "finished" if step == 6 else "running", tuple(saved[s] for s in sorted(saved))
        )
        result = next_commit(scenario)
        assert result.metrics["training_job"]["step"] == result.metrics["loss"] == step
        scenario.training_commits.commit(result)
        if not in_memory:
            scenario = dispatcher.lifecycle.registry.reload("math")
        record = scenario.store.history()[-1]
        assert record.artifact_ids is not None
        artifacts[step] = record.artifact_ids["weights"]
        assert record.isolated == (step != 8)
        assert record.activated == (step == 8)
        assert scenario.artifact_status()["weights"]["active"] == artifacts[8]
        if not in_memory:
            assert scenario.artifact_status()["weights"]["training_start"] == artifacts[8]
        if step != 8:
            assert record.train_from == (artifacts[4] if step == 6 else root)
        assert loop_state(scenario).start == saved[8].path
        assert loop_state(scenario).jobs[0].checkpoint_steps == tuple(sorted(artifacts))
        if step != 6:
            assert scenario.next_commit() is None
    settle_job(scenario)
    assert scenario.next_commit() is None
    assert job_events(scenario) == [*earlier, "submitted", *(["checkpoint"] * 4), "finished"]
    assert committed_jobs(scenario.store.history())[job.job_id].artifact_id == artifacts[8]
    if in_memory:
        if initial == "sync":
            resolve_start = scenario.commit_artifacts.training_start_snapshot
            assert resolve_start(root, "weights") == scenario.store.history()[0].snapshot
            with pytest.raises(ValueError, match="no component 'harness'"):
                resolve_start(root, "harness")
            with pytest.raises(ArtifactNotFoundError):
                scenario.artifact_snapshot(root, "weights")
        with pytest.raises(ArtifactNotFoundError):
            scenario.artifact_snapshot(artifacts[4], "weights")
        return
    parents = scenario.snapshot_queries.artifact_parents(scenario.commit_number, ("weights",))
    assert {step: parents[artifact] for step, artifact in artifacts.items()} == {
        8: root,
        4: root,
        2: root,
        6: artifacts[4],
    }


@pytest.mark.integration
def test_idle_polls_and_repeated_store_faults_preserve_the_consumed_prefix_across_reload(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_drafts(monkeypatch)
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    queue_request(scenario, "t2", request_id="r2")

    def refuse_history(session: ScenarioStore) -> tuple[CommitRecord, ...]:
        raise AssertionError("an idle poll read the commit history")

    def idle(current, consumed_ids):
        with monkeypatch.context() as patch:
            patch.setattr(type(current.store), "history", refuse_history)
            for _ in range(3):
                assert current.next_commit() is None
                assert current.trainer.consumed_record_ids == consumed_ids

    first = consumed("r1", "t1")
    idle(scenario, first)
    scenario = dispatcher.lifecycle.registry.reload("math")
    idle(scenario, first)
    training.finish(job)
    settle_job(scenario)
    trainer = scenario.trainer
    commits = scenario.commit_number
    for target, method, reserved in (
        (type(scenario.training_requests), "queued", None),
        (SampleStore, "read", "r2"),
        (trainer.job_data_required().job_directories, "write_batches", "r2"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, method, unavailable)
            for _ in range(2):
                with pytest.raises(OSError, match="does not answer"):
                    scenario.next_commit()
                assert trainer.reserved_request_id == reserved
                assert scenario.commit_number == commits and trainer.consumed_record_ids == first
                assert training.submitted == [job]
    finish_next(scenario, training, "r2", "t2")
    assert [job.request_id for job in training.submitted] == ["r1", "r2"]
    assert job_events(scenario) == COMPLETED * 2
    idle(dispatcher.lifecycle.registry.reload("math"), first | consumed("r2", "t2"))


def unavailable(*args: object, **kwargs: object) -> None:
    raise OSError("the store does not answer")


@pytest.mark.integration
def test_waiting_and_unreachable_checks_release_reservations_and_only_the_new_start_runs(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_drafts(monkeypatch)
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    trainer = scenario.trainer
    queue = dispatcher.coordination.work_queue
    for _ in range(3):
        assert scenario.next_commit() is None
    assert trainer.job_check_waits and trainer.needs_polling() and not trainer.has_pending_commit
    [check] = queue.items(CHECKS_QUEUE)
    assert check.state == "queued"
    root = root_artifact(scenario)
    scenario.artifact_changes.activate(root)
    scenario.artifact_changes.train_from(root)
    assert scenario.store.history()[-1].operation == "train_from"
    assert all(row.training_job_id is None for row in scenario.store.history())
    assert scenario.next_commit() is None
    first, second = queue.items(CHECKS_QUEUE)
    assert first.id == check.id and second.id != check.id and second.state == "queued"
    commits = scenario.commit_number

    def unreachable(job):
        raise ConnectionError("the artifact store did not answer")

    with monkeypatch.context() as patch:
        patch.setattr(training, "check_job", unreachable)
        with (
            deployment.checking(dispatcher, training),
            pytest.raises(RuntimeError, match=r"so nothing was decided about it: .*the artifact store did not answer"),
        ):
            checked_commit(scenario)
    assert scenario.commit_number == commits and training.submitted == [] and queue.items(JOBS_QUEUE) == ()
    with deployment.checking(dispatcher, training):
        submit_job(scenario)
    assert not trainer.job_check_waits
    assert scenario.store.history()[-1].consumed_ids == consumed("r1", "t1")
    [queued] = queue.items(JOBS_QUEUE)
    assert SnapshotStart.from_text(queued.payload["start"]) == SnapshotStart(
        scenario.repository.start_artifact.revision
    )
    dispatcher.close()
    recovered = loaded(deployment.open(training))
    [accepted] = submitted_jobs(training, 1)
    assert accepted.job_id == queued.id and trained_sessions(accepted) == ["t1"]
    settle_job(recovered)
    assert job_events(recovered)[-3:] == COMPLETED


def age_out_jobs(dispatcher: Dispatcher, monkeypatch: pytest.MonkeyPatch) -> EndedWorkSweeper:
    sweeper = dispatcher.lifecycle.sweeper
    assert sweeper is not None
    monkeypatch.setattr(sweeper.queue, "current_time", lambda: time.time() + sweeper.retention_seconds + 60)
    return sweeper


@pytest.mark.integration
def test_deletion_reclaims_running_and_queued_work_but_preserves_the_neighboring_scenario(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "running")
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    pending = [queue_request(scenario, name) for name in ("t1", "t2")]
    other = scenario_for(dispatcher, "physics")
    assert other.training_requests is not None
    kept = other.training_requests.file(TrainingRequest("train", "", "", id="t3", samples=("s1",)))
    queue = dispatcher.coordination.work_queue
    dispatcher.lifecycle.delete_scenario("math")

    def ended():
        items = [queue.read(TRAINING_REQUESTS_QUEUE, request_id) for request_id in pending]
        return all(item is not None and item.cancelled and item.error == SCENARIO_DELETED_ERROR for item in items)

    assert became_true(ended)
    assert became_true(lambda: training.statuses[job.job_id].error == "cancelled")
    assert became_true(lambda: queued_job(queue, job.job_id).final)
    assert not dispatcher.scenarios.has("math")
    assert queue.read(TRAINING_REQUESTS_QUEUE, kept.id) == kept
    sweeper = age_out_jobs(dispatcher, monkeypatch)
    for _ in range(2):
        sweeper.sweep()
        assert queue.items(JOBS_QUEUE) == ()
        assert queue.read(TRAINING_REQUESTS_QUEUE, kept.id) == kept
        assert training.submitted == [job]


@pytest.mark.integration
@pytest.mark.parametrize("winner", ["sweeper", "control", "training"])
def test_deletion_between_submit_and_commit_never_publishes_a_checkpoint(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, winner: str
) -> None:
    # Let one actor observe the orphan first. In the last race control is suspended after appending the job.
    monkeypatch.setattr(EndedWorkSweeper, "start", lambda self: None)
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    queue = dispatcher.coordination.work_queue
    worker = TrainingJobWorker(
        training,
        queue,
        dispatcher.job_directory_store,
        deployment.backends,
        checks=DeploymentChecks(ScenarioComponents()),
        worker_id="training",
    )
    with deployment.checking(dispatcher, training):
        if winner == "sweeper":
            assert checked_commit(scenario) is not None
            [job] = queue.items(JOBS_QUEUE)
            assert job.state == "queued" and scenario.trainer.state["jobs"] == []
            dispatcher.lifecycle.delete_scenario("math")
            sweeper = dispatcher.lifecycle.sweeper
            assert sweeper is not None and sweeper.deletions is not None
            sweeper.deletions.answer_seconds = 0.0
            sweeper.sweep()
        else:
            workers = manual_cycles(dispatcher, monkeypatch)
            wait_for_job_check(scenario)
            component = scenario.trainer.job_loop_required().component
            submit = component.submit
            appended, release = threading.Event(), threading.Event()

            def delete_and_submit(job):
                dispatcher.lifecycle.delete_scenario("math")
                assert queue.items(JOBS_QUEUE) == ()
                submit(job)
                appended.set()
                if winner == "training":
                    assert release.wait(20)

            monkeypatch.setattr(component, "submit", delete_and_submit)
            with ThreadPoolExecutor(1) as pool:
                cycle = pool.submit(workers.process_step, "math")
                try:
                    assert appended.wait(10)
                    [job] = queue.items(JOBS_QUEUE)
                    if winner == "training":
                        assert job.state == "queued" and worker.run_once()
                        cancelled = queued_job(queue, job.id)
                        assert (cancelled.state, cancelled.error, cancelled.progress) == (
                            "failed",
                            SCENARIO_DELETED_ERROR,
                            (),
                        )
                finally:
                    release.set()
                cycle.result(10)
    cancelled = queued_job(queue, job.id)
    assert cancelled.state == "failed" and cancelled.error in {SCENARIO_DELETED_ERROR, "cancelled"}
    assert cancelled.progress == () and training.submitted == []
    assert not worker.run_once() and not dispatcher.scenarios.has("math")
    with pytest.raises(ArtifactNotFoundError):
        deployment.backends("math").contents.materialize(job_records_content(job.id))


@pytest.mark.integration
def test_writes_allow_status_and_new_requests_and_deletion_cancels_only_unfinished_work(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_drafts(monkeypatch)
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    writing, release = threading.Event(), threading.Event()
    write_batches = JobDirectories.write_batches

    def held(self: JobDirectories, *args: Any, **options: Any) -> JobDataRef:
        writing.set()
        assert release.wait(10)
        return write_batches(self, *args, **options)

    def look():
        assert scenario.trainer.reserved_request_id == "r1" and scenario.trainer.job_data_ready()
        assert scenario.trainer.operational_metrics()["training/reserved_job_data"] == 1
        assert dispatcher.training_status.build()["scenarios"]["math"]["job_data_ready"]
        scenario.trainer.check_request(scenario.training_requests.queued()[0])
        queue_request(scenario, "t2", request_id="r2")

    with ThreadPoolExecutor(2) as pool, monkeypatch.context() as patch:
        patch.setattr(JobDirectories, "write_batches", held)
        first_cycle = pool.submit(scenario.next_commit)
        try:
            assert writing.wait(10)
            pool.submit(look).result(5)
        finally:
            release.set()
        assert first_cycle.result(10) is None
    first = finish_next(scenario, training, "r1", "t1")
    wait_for_job_check(scenario)
    workers = manual_cycles(dispatcher, monkeypatch)
    registry = dispatcher.lifecycle.registry
    archive, write = registry.archive_registration, RequestJobData.write
    marked, writing, release = threading.Event(), threading.Event(), threading.Event()

    def archive_and_tell(name):
        archived = archive(name)
        marked.set()
        return archived

    def hold_checked_request(self, request, *args, **named):
        writing.set()
        assert release.wait(20)
        return write(self, request, *args, **named)

    monkeypatch.setattr(registry, "archive_registration", archive_and_tell)
    monkeypatch.setattr(RequestJobData, "write", hold_checked_request)
    with ThreadPoolExecutor(2) as pool:
        cycle = pool.submit(workers.process_step, "math")
        try:
            assert writing.wait(10)
            deleting = pool.submit(dispatcher.lifecycle.delete_scenario, "math")
            assert marked.wait(10)
        finally:
            release.set()
        cycle.result(10)
        deleting.result(10)
    queue = dispatcher.coordination.work_queue
    assert became_true(lambda: all(item.final for item in queue.items(JOBS_QUEUE)))
    assert queued_job(queue, first.job_id).state == "finished"
    assert all(item.state == "failed" for item in queue.items(JOBS_QUEUE) if item.id != first.job_id)
    assert registry.get_optional("math") is None and not workers.process_step("math")


@pytest.mark.integration
def test_deleted_and_stopped_workers_ignore_stale_failures_wakes_and_reopens(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, hold_local_cycles=False)
    old = loaded(dispatcher)
    workers = dispatcher.lifecycle.local_workers
    stop_workers(dispatcher, "math")
    dispatcher.lifecycle.delete_scenario("math")
    monkeypatch.setattr(old, "fail_pending_request", lambda error, component: True)
    workers.fail_request(old, RuntimeError("rollout failed"), None)
    workers.wake(old)
    with workers.lock:
        assert workers.workers == {}
    dispatcher.close()

    dispatcher = deployment.open(training)
    fresh = scenario_for(dispatcher, "physics")
    queue_request(fresh, "pending")
    dispatcher.stop_local_cycles()
    workers = dispatcher.lifecycle.local_workers
    for _ in range(2):
        dispatcher.open_local_cycles()
        assert workers.process_step("physics") is False
        assert training.submitted == [] and fresh.commit_number == 0
        assert dispatcher.coordination.work_queue.items(JOBS_QUEUE) == ()
    dispatcher.close()
    workers.start("late")
    assert all(key[0] != "late" for key in workers.workers)


@pytest.mark.integration
def test_reloads_close_every_replaced_instance_once_even_if_the_cycle_fails(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = deployment.open(StubTrainingComponent(tmp_path / "checkpoints"), hold_local_cycles=False)
    registry = dispatcher.lifecycle.registry
    workers = dispatcher.lifecycle.local_workers
    current = loaded(dispatcher)
    closed: list[Scenario] = []
    expected: list[Scenario] = []

    def observe(instance):
        original = instance.close

        def close():
            closed.append(instance)
            original()

        monkeypatch.setattr(instance, "close", close)

    for count, fails in ((1, False), (1, True), (3, True), (2, False)):
        prior = list(expected)
        with pytest.raises(RuntimeError, match="cycle failed") if fails else nullcontext(), workers.cycle("math"):
            for _ in range(count):
                observe(current)
                expected.append(current)
                current = registry.reload("math")
                assert closed == prior
            if fails:
                raise RuntimeError("cycle failed")
        assert became_true(lambda: closed == expected)
        assert registry.get_optional("math") is current
        with workers.lock:
            assert workers.scenarios["math"].replaced == []


def expire_submission(workers: LocalTrainingWorkers, request: str) -> None:
    [(key, (failed, first_failure))] = workers.failed_submissions.items()
    assert failed == request
    workers.failed_submissions[key] = (request, first_failure - SUBMISSION_RETRY_SECONDS)


@pytest.mark.integration
def test_reaching_a_check_resets_the_retry_window_after_transient_store_errors(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_drafts(monkeypatch)
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    samples = queue_named(scenario, tmp_path, ("task",), "r1")
    workers = manual_cycles(dispatcher, monkeypatch)

    def missing(self: TaskFileStore, partition: str, digest: str) -> Path:
        raise TaskStoreError("the store does not answer")

    # Both failure types can mean the store is offline even when the task files exist.
    for error in (unavailable, missing):
        with monkeypatch.context() as patch:
            patch.setattr(type(samples.data.task_files), "path", error)
            for _ in range(3):
                with pytest.raises(SubmissionRepeatedError, match="does not answer"):
                    workers.process_step("math")
                current = scenario_for(dispatcher)
                assert current.training_requests is not None
                assert current.training_requests.failures() == {} and current.store.history() == ()

    def fail_once():
        with monkeypatch.context() as patch:
            patch.setattr(SampleStore, "listed", unavailable)
            with pytest.raises(SubmissionRepeatedError, match="'r1' stays queued"):
                workers.process_step("math")

    fail_once()
    expire_submission(workers, "r1")
    assert workers.process_step("math") is False
    assert scenario_for(dispatcher).trainer.job_check_waits
    assert not workers.failed_submissions
    fail_once()
    with deployment.checking(dispatcher, training):
        run_until_submitted(dispatcher, workers)
    assert not workers.failed_submissions
    dispatcher.close()
    recovered = loaded(deployment.open(training))
    [job] = submitted_jobs(training, 1)
    assert (job.request_id, job.data.sample_count) == ("r1", 1)
    training.finish(job)
    settle_job(recovered)
    assert job_events(recovered) == COMPLETED and recovered.store.history()[0].consumed_ids == consumed("r1", "task")


@pytest.mark.integration
def test_expired_write_and_refused_snapshot_fail_once_without_blocking_the_next_request(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_drafts(monkeypatch)
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="expired")
    queue_request(scenario, "t2", request_id="refused", train_from=root_artifact(scenario))
    queue_request(scenario, "t3", request_id="next")
    workers = manual_cycles(dispatcher, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(JobDirectories, "write_batches", unavailable)
        with pytest.raises(SubmissionRepeatedError, match="'expired' stays queued"):
            workers.process_step("math")
        expire_submission(workers, "expired")
        with pytest.raises(OSError, match="does not answer"):
            workers.process_step("math")
    assert workers.process_step("math") is True
    scenario = scenario_for(dispatcher)
    [skipped] = scenario.store.history()
    assert_skipped(skipped, "expired", "the store does not answer")

    def refuse(artifact: Artifact) -> str:
        raise ValueError("this artifact has no adapter")

    monkeypatch.setattr(scenario.trainer.job_loop_required().component, "snapshot_start", refuse)
    with pytest.raises(TrainingStartRefusedError):
        workers.process_step("math")
    assert workers.process_step("math") is True
    scenario = scenario_for(dispatcher)
    assert_skipped(scenario.store.history()[-1], "refused", "this artifact has no adapter")
    assert dispatcher.coordination.work_queue.items(JOBS_QUEUE) == ()
    finish_next(scenario, training, "next", "t3")
    assert len(training.submitted) == 1 and len(scenario.store.history()) == 5


@pytest.mark.integration
def test_lost_acknowledgments_and_failed_commit_writes_recover_exactly_one_job_per_request(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    with monkeypatch.context() as patch:
        patch.setattr(scenario.store, "append_commit", unavailable)
        with pytest.raises(OSError, match="the store does not answer"):
            submit_job(scenario)
    rebuilt = dispatcher.lifecycle.registry.reload("math")
    assert rebuilt is not scenario and rebuilt.commit_number == 0
    submit_job(rebuilt)
    settle_job(rebuilt)
    assert job_events(rebuilt) == COMPLETED
    assert [job.request_id for job in training.submitted] == ["r1"]

    # The next request loses both the queue reply and the record of its successful resubmission.
    workers = manual_cycles(dispatcher, monkeypatch)
    queue_request(rebuilt, "t2", request_id="r2")
    wait_for_job_check(rebuilt)
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(SubmissionRepeatedError):
        workers.process_step("math")
    expire_submission(workers, "r2")

    def offline(*args, **kwargs):
        raise RemoteQueueUnavailableError("the Data Service did not answer")

    current = scenario_for(dispatcher)
    with monkeypatch.context() as patch:
        patch.setattr(current.store, "append_commit", offline)
        with pytest.raises(RemoteQueueUnavailableError):
            workers.process_step("math")
    assert not workers.failed_submissions
    with monkeypatch.context() as patch:
        patch.setattr(dispatcher.coordination.work_queue, "read", offline)
        with pytest.raises(SubmissionRepeatedError):
            workers.process_step("math")
    assert workers.process_step("math") is True
    current = scenario_for(dispatcher)
    assert current.store.history()[-1].training_job_id == lost[0]
    settle_job(current)
    recovered = dispatcher.lifecycle.registry.reload("math")
    assert job_events(recovered) == COMPLETED * 2
    rows = recovered.store.history()[::3]
    assert [row.consumed_ids for row in rows] == [consumed("r1", "t1"), consumed("r2", "t2")]
    assert [job.job_id for job in training.submitted] == [row.training_job_id for row in rows]
    assert [job.request_id for job in training.submitted] == ["r1", "r2"]
    assert len(dispatcher.coordination.work_queue.items(JOBS_QUEUE)) == 2


@pytest.mark.integration
@pytest.mark.parametrize("ended", [False, True])
def test_changing_the_start_discards_a_lost_job_even_if_its_checkpoint_is_ready(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, ended: bool
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t0", request_id="first")
    finish_next(scenario, training, "first", "t0")
    first_start = loop_state(scenario).start
    assert first_start is not None
    served = scenario.repository.require_current_artifact()

    queue_request(scenario, "t1", request_id="lost")
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(RemoteQueueUnavailableError):
        checked_commit(scenario)
    job = submitted_jobs(training, 2)[1]
    queue = dispatcher.coordination.work_queue
    if ended:
        training.finish(job)
        assert became_true(lambda: queued_job(queue, lost[0]).state == "finished")
    scenario = dispatcher.lifecycle.registry.reload("math")
    root = root_artifact(scenario)
    scenario.artifact_changes.train_from(root)
    new_start = loop_state(scenario).start
    assert new_start != first_start
    submit_job(scenario)
    assert loop_state(scenario).jobs == (RunningJob(lost[0], first_start, cancelled=True),)
    settle_job(scenario)
    assert job_events(scenario)[-2:] == ["submitted", "failed"]
    assert loop_state(scenario).start == new_start and scenario.repository.require_current_artifact() == served
    assert scenario.artifact_status()["weights"]["training_start"] == root
    assert len(queue.items(JOBS_QUEUE)) == len(training.submitted) == 2

    recovered = dispatcher.lifecycle.registry.reload("math")
    queue_request(recovered, "t2", request_id="next")
    next_job = finish_next(recovered, training, "next", "t2")
    assert next_job.start == str(training.imported[-1]) and next_job.job_id != lost[0]
    assert job_events(recovered)[-5:] == ["submitted", "failed", *COMPLETED]


def queue_named(scenario, directory, names, request_id):
    """A single imported task, or two trajectory sets with unequal repeats."""
    samples = scenario.trainer.samples.store
    if len(names) == 1:
        name = names[0]
        task = write_harbor_task(task_for(name, "record", 9000 if name == "task" else 9001), directory / "tasks")
        samples.data.create(samples.owner, [NewItem(name, task, {"kind": "task", "scenarios": {"math": "train"}})])
        scenario.training_requests.file(TrainingRequest("train", "", "", id=request_id, samples=names))
    else:
        for name in names:
            add_trajectories(samples, "math", name, trajectory_sets=[f"set-{name}"])
        sets = [{"name": f"set-{name}", "repeat": 2 if name == names[0] else 1} for name in names]
        ingest.file_request(scenario, request_id, request_body("", sets=sets), samples)
    return samples


@pytest.mark.integration
def test_admission_replay_keeps_the_original_members_and_identity(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    samples = queue_named(scenario, tmp_path, ("t1", "replaced"), "original")
    assert scenario.training_requests is not None
    original = scenario.training_requests.get("original")
    assert original is not None and original.payload["selection_digest"]
    sets = [{"name": "set-t1", "repeat": 2}, {"name": "set-replaced"}]
    body = request_body("", sets=sets)
    add_trajectories(samples, "math", "later", trajectory_sets=["set-replaced"])
    assert ingest.file_request(scenario, "original", body, samples) == original
    (request,) = scenario.training_requests.queued()
    assert scenario.trainer.job_data is not None
    written = scenario.trainer.job_data.write(request)
    assert written.sample_ids == ("t1", "replaced")
    assert written.directory.sample_count == 3
    replace_one_sample(samples)
    assert ingest.file_request(scenario, "original", body, samples) == original
    with pytest.raises(RequestDataError, match="changed after admission"):
        scenario.trainer.job_data.write(request)
    dispatcher.close()

    # A restart loses the directory cache. The durable request must still reject the substituted trajectory.
    dispatcher = deployment.open(training)
    current = loaded(dispatcher)
    workers = manual_cycles(dispatcher, monkeypatch)
    assert current.trainer.samples is not None and current.training_requests is not None
    samples = current.trainer.samples.store
    assert ingest.file_request(current, "original", body, samples) == original
    assert current.training_requests.queued() == (request,)
    admitted = ingest.file_request(current, "fresh", body, samples)
    assert admitted.payload["selection_digest"] != original.payload["selection_digest"]
    with pytest.raises(RequestDataError, match="changed after admission"):
        workers.process_step("math")
    assert workers.process_step("math") is True
    assert dispatcher.coordination.work_queue.items(JOBS_QUEUE) == ()
    current = scenario_for(dispatcher)
    (skipped,) = current.store.history()
    assert_skipped(skipped, "original", "changed after admission")

    submit_job(current)
    (job,) = submitted_jobs(training, 1)
    assert job.request_id == "fresh"
    assert sorted(trained_sessions(job)) == ["later", "replaced", "t1", "t1"]
    assert current.store.history()[-1].consumed_ids == consumed("fresh", "t1", "replaced", "later")
    training.finish(job)
    settle_job(current)
    assert job_events(current) == [None, *COMPLETED]


def delete_samples(samples):
    for name in ("d1", "d2"):
        samples.data.delete(samples.owner, name)


def delete_one_sample(samples):
    samples.data.delete(samples.owner, "gone")


def replace_one_sample(samples):
    stored = samples.data.read(samples.owner, "replaced")
    samples.data.replace_trajectory(
        samples.owner, "replaced", {**stored.content, "steps": [{"step_id": 1, "message": "new"}]}
    )


def split_group(samples):
    samples.data.update(samples.owner, ["t1", "t2"], {"group_id": "g"})


def make_eval_task(samples):
    samples.data.update(samples.owner, ["task"], {"scenarios": {samples.scenario: "eval"}})


def lose_task_files(samples):
    item = samples.task_item("missing")
    assert item is not None
    shutil.rmtree(samples.data.task_path(item).parent)


UNUSABLE = {
    "one-deleted": (("kept", "gone"), delete_one_sample, "holds no samples ['gone']"),
    "same-id-replaced": (("other", "replaced"), replace_one_sample, "selected samples changed after admission"),
    "deleted": (("d1", "d2"), delete_samples, "uses no sample of the request any more: 'd1', 'd2'"),
    "group": (("t1", "t2"), split_group, "'t1' trains 2 times and 't2' 1 times"),
    "evaluation": (("task",), make_eval_task, "cannot train the samples ['task']"),
    "files": (("missing",), lose_task_files, "holds no files of the tasks 'missing'"),
}


def assert_skipped(record: CommitRecord, request: str, message: str) -> None:
    assert record.consumed_ids == {request} and record.training_job_id is None
    assert record.metrics is not None
    assert record.metrics["skipped"] == "request failed" and message in record.metrics["error"]


@pytest.mark.property
@settings(deadline=None, max_examples=4)
@given(
    st.permutations(tuple(UNUSABLE)),
    st.lists(st.sampled_from(["none", "before", "checked", "failed"]), min_size=len(UNUSABLE), max_size=len(UNUSABLE)),
)
@example(list(UNUSABLE), ["none"] * len(UNUSABLE))
@example(list(UNUSABLE), ["before"] * len(UNUSABLE))
@example(list(UNUSABLE), ["checked"] * len(UNUSABLE))
@example(list(UNUSABLE), ["failed"] * len(UNUSABLE))
def test_only_bad_requests_are_skipped_in_order_across_mixed_restart_points(
    order: Sequence[str], restarts: list[str]
) -> None:
    with (
        TemporaryDirectory() as directory,
        closing(Deployment(Path(directory))) as deployment,
        pytest.MonkeyPatch.context() as patch,
    ):
        accept_drafts(patch)
        training = HeldJobs(Path(directory) / "checkpoints")

        def start():
            dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
            loaded(dispatcher)
            return dispatcher, manual_cycles(dispatcher, patch)

        dispatcher, workers = start()
        scenario = scenario_for(dispatcher)
        for request in order:
            queue_named(scenario, Path(directory), UNUSABLE[request][0], request)
        queue_request(scenario, "next", request_id="next")
        for index, (request, restart) in enumerate(zip(order, restarts, strict=True)):
            scenario = scenario_for(dispatcher)
            if restart == "checked":
                assert scenario.next_commit() is None and scenario.trainer.job_check_waits
            _, change, message = UNUSABLE[request]
            assert scenario.trainer.samples is not None
            change(scenario.trainer.samples.store)
            if restart in ("before", "checked"):
                dispatcher.close()
                dispatcher, workers = start()
            with pytest.raises(RequestDataError) as failed:
                workers.process_step("math")
            assert message in str(failed.value)
            if restart == "failed":
                dispatcher.close()
                dispatcher, workers = start()
            assert workers.process_step("math") is True
            rows = scenario_for(dispatcher).store.history()
            assert len(rows) == index + 1
            assert_skipped(rows[-1], request, message)
            assert dispatcher.coordination.work_queue.items(JOBS_QUEUE) == ()
        dispatcher.close()
        recovered = loaded(deployment.open(training))
        finish_next(recovered, training, "next", "next")
        rows = recovered.store.history()
        assert len(rows) == len(order) + 3 and job_events(recovered)[-3:] == COMPLETED
        for record, request in zip(rows[:-3], order, strict=True):
            assert_skipped(record, request, UNUSABLE[request][2])
        assert [job.request_id for job in training.submitted] == ["next"]


@pytest.mark.integration
def test_repeated_changes_during_read_never_train_an_inconsistent_group_or_task(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_drafts(monkeypatch)
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    loaded(dispatcher)
    workers = manual_cycles(dispatcher, monkeypatch)
    read = TrainerSamples.read

    def exercise(request, restore):
        names, change, _ = UNUSABLE[request]
        current = scenario_for(dispatcher)
        samples = queue_named(current, tmp_path, names, request)
        count = len(training.submitted)

        def modified_read(self: TrainerSamples, sample_ids: Sequence[str]) -> tuple[StoredSample, ...]:
            change(samples)
            try:
                return read(self, sample_ids)
            finally:
                samples.data.update(samples.owner, list(names), restore)

        with monkeypatch.context() as patch:
            patch.setattr(TrainerSamples, "read", modified_read)
            for _ in range(2):
                with pytest.raises(SubmissionRepeatedError, match="changed while their job data was written"):
                    workers.process_step("math")
                assert len(training.submitted) == count
                assert len(dispatcher.coordination.work_queue.items(JOBS_QUEUE)) == count
        current = scenario_for(dispatcher)
        submit_job(current)
        job = submitted_jobs(training, count + 1)[-1]
        assert job.request_id == request and job.data.sample_count == (3 if request == "group" else 1)
        if request == "group":
            assert sorted(trained_sessions(job)) == ["t1", "t1", "t2"]
        assert current.store.history()[-1].consumed_ids == consumed(request, *names)
        training.finish(job)
        settle_job(current)

    exercise("evaluation", {"scenarios": {"math": "train"}})
    exercise("group", {"group_id": None})
    assert job_events(dispatcher.lifecycle.registry.reload("math")) == COMPLETED * 2


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(st.integers(2, 5), st.booleans())
@example(2, False)
def test_missing_sample_identity_cancels_a_partial_submission_before_the_next_request(
    size: int, from_end: bool
) -> None:
    with (
        TemporaryDirectory() as directory,
        closing(Deployment(Path(directory))) as deployment,
        pytest.MonkeyPatch.context() as patch,
    ):
        training = HeldJobs(Path(directory) / "checkpoints")
        dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
        scenario = loaded(dispatcher)
        workers = manual_cycles(dispatcher, patch)
        names = tuple(f"t{i + 1}" for i in range(size))
        request = queue_request(scenario, *names)
        queue_request(scenario, "clean", request_id="next")
        lost = lose_submission_answers(dispatcher, patch)
        write = RequestJobData.write

        def write_subset(self: RequestJobData, asked: TrainingRequest, *args: Any, **named: Any) -> WrittenRequest:
            subset = names[1:] if from_end else names[:-1]
            return write(self, replace(asked, samples=subset, sources=(), selection_digest=None), *args, **named)

        with deployment.checking(dispatcher, training), patch.context() as temporarily:
            temporarily.setattr(RequestJobData, "write", write_subset)
            wait_for_job_check(scenario)
            with pytest.raises(SubmissionRepeatedError):
                workers.process_step("math")
        with pytest.raises(ValueError, match="which samples of the request"):
            workers.process_step("math")
        assert workers.process_step("math") is True
        [skipped] = scenario_for(dispatcher).store.history()
        assert_skipped(skipped, request, "which samples of the request")
        [job] = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
        assert (job.id, job.state) == (lost[0], "failed")
        assert job.error is not None and "which samples of the request" in job.error
        dispatcher.close()
        recovered = loaded(deployment.open(training))
        finish_next(recovered, training, "next", "clean")
        assert len(training.submitted) == 1 and training.submitted[0].job_id != lost[0]


@pytest.mark.integration
def test_retention_preserves_checkpoint_content_through_reload_until_the_end_is_durable(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1")
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    training.finish(job)
    queue = dispatcher.coordination.work_queue
    assert became_true(lambda: queued_job(queue, job.job_id).final)
    scenario.refresh_requests()
    assert queue.items(TRAINING_REQUESTS_QUEUE)[0].final
    sweeper = age_out_jobs(dispatcher, monkeypatch)

    def fail(scenario):
        raise OSError("the record store did not answer")

    with monkeypatch.context() as patch:
        patch.setattr(ScenarioFactory, "running_jobs", staticmethod(fail))
        sweeper.sweep()
    assert queued_job(queue, job.job_id).final and "the record store did not answer" in caplog.text
    for event in ("checkpoint", "finished"):
        sweeper.sweep()
        assert queued_job(queue, job.job_id).final
        scenario = dispatcher.lifecycle.registry.reload("math")
        decision = next_commit(scenario)
        assert decision.metrics["training_job"]["event"] == event
        sweeper.sweep()
        assert queued_job(queue, job.job_id).final
        scenario.training_commits.commit(decision)
    assert job_events(scenario) == COMPLETED and scenario.store.history()[1].checkpoint
    trained = dispatcher.artifacts.list_artifacts("math")[0]
    assert trained["operation"] == "training" and "record_progress" not in trained
    published = scenario.repository.require_current_artifact()
    sweeper.sweep()
    assert queue.items(JOBS_QUEUE) == ()
    assert dispatcher.lifecycle.registry.reload("math").repository.require_current_artifact() == published


@pytest.mark.integration
def test_background_submission_recovers_both_a_lost_reply_and_an_unwritable_failure(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.control.workers.training.FIRST_RETRY_SECONDS", 0.05)
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, hold_local_cycles=False)
    loaded(dispatcher)
    queue = dispatcher.coordination.work_queue
    lost = lose_submission_answers(dispatcher, monkeypatch)
    first = file_request(dispatcher, "math", "t1")
    assert became_true(lambda: job_events(scenario_for(dispatcher)) == COMPLETED)
    first_row = scenario_for(dispatcher).store.history()[0]
    assert first_row.consumed_ids == consumed(first, "t1")
    assert [job.job_id for job in training.submitted] == lost == [first_row.training_job_id]

    read, write = queue.read, queue.write_metadata
    refused_metadata = threading.Event()

    def read_or_fail(name, item_id):
        if name == JOBS_QUEUE:
            raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")
        return read(name, item_id)

    def write_or_fail(name, *args, **fields):
        if name == TRAINING_REQUESTS_QUEUE:
            refused_metadata.set()
            raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")
        return write(name, *args, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(queue, "read", read_or_fail)
        patch.setattr(queue, "write_metadata", write_or_fail)
        second = file_request(dispatcher, "math", "t2")
        errors = dispatcher.lifecycle.errors
        assert became_true(
            lambda: any(
                "SubmissionRepeatedError: training request" in error for error in errors.snapshot()[0].values()
            )
        )
        listed = scenario_requests(queue, "math")[-1]
        assert (listed["id"], listed["state"], listed["error"]) == (second, "queued", None)
        patch.setattr("reef.control.workers.training.SUBMISSION_RETRY_SECONDS", 0.0)
        failures = errors.failure_count("math")
        assert became_true(lambda: errors.failure_count("math") > failures + 1)
        assert refused_metadata.is_set()
        assert job_events(scenario_for(dispatcher)) == COMPLETED
    assert became_true(lambda: job_events(scenario_for(dispatcher)) == COMPLETED * 2)
    assert [job.request_id for job in training.submitted] == [first, second]
    assert scenario_for(dispatcher).store.history()[3].consumed_ids == consumed(second, "t2")


@pytest.mark.integration
def test_exhausting_submission_retries_cancels_only_the_accepted_job_before_a_worker_restart(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.control.workers.training.FIRST_RETRY_SECONDS", 0.05)
    monkeypatch.setattr("reef.control.workers.training.SUBMISSION_RETRY_SECONDS", 0.0)
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, hold_local_cycles=False, components=WITHOUT_TRAINING)
    loaded(dispatcher)
    lost = lose_submission_answers(dispatcher, monkeypatch)
    queue = dispatcher.coordination.work_queue
    with deployment.checking(dispatcher, training):
        request = file_request(dispatcher, "math", "t1")
        next_request = file_request(dispatcher, "math", "t2")
        assert became_true(lambda: len(queue.items(JOBS_QUEUE)) == 2)
    skipped = scenario_for(dispatcher).store.history()[0]
    assert_skipped(skipped, request, "RemoteQueueUnavailableError")
    first, second = queue.items(JOBS_QUEUE)
    assert (first.id, first.state) == (lost[0], "failed") and second.state == "queued"
    dispatcher.close()
    restarted = deployment.open(training, hold_local_cycles=False)
    restarted.lifecycle.preload_scenarios(("math",))
    scenario = scenario_for(restarted)
    assert became_true(lambda: job_events(scenario)[-3:] == COMPLETED)
    [job] = training.submitted
    assert (job.job_id, job.request_id, trained_sessions(job)) == (second.id, next_request, ["t2"])
    assert len(scenario.store.history()) == 4
    assert scenario.store.history()[1].consumed_ids == consumed(next_request, "t2")


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=5), st.sampled_from(["reload", "restart", "restart_offline"]))
@example([False], "restart")
@example([False, False], "restart_offline")
@example([False, True], "reload")
@example([True, True], "reload")
def test_recovery_commits_the_accepted_job_and_its_original_samples_once(removed: list[bool], recovery: str) -> None:
    """The queue accepted a job before its reply was lost. Recovery must use the data the job actually took."""
    with (
        TemporaryDirectory() as directory,
        closing(Deployment(Path(directory))) as deployment,
        pytest.MonkeyPatch.context() as patch,
    ):
        training = StubTrainingComponent(Path(directory) / "checkpoints")
        dispatcher = deployment.open(training)
        scenario = loaded(dispatcher)
        names = [f"t{i}" for i in range(1, len(removed) + 1)]
        request = queue_request(scenario, *names)
        lost = lose_submission_answers(dispatcher, patch)
        with pytest.raises(RemoteQueueUnavailableError):
            checked_commit(scenario)

        assert scenario.trainer.samples is not None
        samples = scenario.trainer.samples.store
        for name, remove in zip(names, removed, strict=True):
            if remove:
                samples.data.delete(samples.owner, name)

        if recovery == "reload":
            scenario = dispatcher.lifecycle.registry.reload("math")
        else:
            submitted_jobs(training, 1)
            dispatcher.close()
            scenario = loaded(deployment.open(training))
        assert scenario.commit_number == 0

        def unavailable(*args: object, **kwargs: object) -> None:
            raise OSError("the store does not answer")

        with patch.context() as retry:
            if recovery == "restart_offline":
                # A restarted control can recover even when the data stores are unavailable.
                retry.setattr(JobDirectories, "write_batches", unavailable)
                retry.setattr(SampleStore, "listed", unavailable)
            submit_job(scenario)

        [submitted] = scenario.store.history()
        assert submitted.consumed_ids == {request, *(consumed_sample_id(name) for name in names)}
        [job] = submitted_jobs(training, 1)
        assert trained_sessions(job) == names
        assert submitted.training_job_id == job.job_id == lost[0]
        settle_job(scenario)
        assert job_events(scenario) == ["submitted", "checkpoint", "finished"]
        assert [(job.job_id, job.request_id) for job in training.submitted] == [(lost[0], request)]


@pytest.mark.integration
def test_preloaded_training_waits_for_the_app_to_listen(tmp_path: Path, deployment: Deployment) -> None:
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    request = file_request(dispatcher, "math")
    dispatcher.lifecycle.preload_scenarios(("math",))
    assert dispatcher.lifecycle.local_workers.process_step("math") is False
    assert not training.submitted and dispatcher.coordination.work_queue.items(CHECKS_QUEUE) == ()
    assert scenario.commit_number == 0

    async def serve() -> None:
        with bind_listener("127.0.0.1", 0) as listener:
            app = create_app(dispatcher, open_local_cycles_at=f"http://127.0.0.1:{listener.getsockname()[1]}")
            runner = web.AppRunner(app)
            await runner.setup()
            try:
                await web.SockSite(runner, listener).start()
                [job] = await asyncio.to_thread(submitted_jobs, training, 1)
                assert job.request_id == request
            finally:
                await runner.cleanup()

    asyncio.run(serve())
