"""The weight jobs of training requests: their commits, a restart, a new start, a delete and the job's check."""

from __future__ import annotations

import asyncio
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from tests.support.component_trainers import checked_commit, stop_workers, wait_for_job_check
from tests.support.harbor_tasks import task_for
from tests.support.polling import became_true
from tests.support.request_training import (
    add_trajectories,
    file_request,
    queue_request,
    request_body,
    trained_sessions,
)
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent
from tests.support.serving import wait_for_serving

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
from reef.control.workers.training import SUBMISSION_RETRY_SECONDS, LocalTrainingWorkers, SubmissionRepeatedError
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_jobs import JobStatus
from reef.core.training_request import TrainingRequest
from reef.core.work.queue import NewWork, WorkItem
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.data.http_client import RemoteQueueUnavailableError
from reef.execution.listener import bind_listener
from reef.execution.workers import SERVICE_NAMES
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
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR, job_records_content, scenario_requests
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from reef.train.types.results import TrainingCommit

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
        components: frozenset[str] = frozenset(SERVICE_NAMES),
    ) -> Dispatcher:
        """A dispatcher of scenarios without a recipe whose jobs ``training`` runs. With ``hold_local_cycles``, no
        trainer's worker makes a commit, so the test makes each one."""
        records = self.tmp_path / "records"
        storage = SQLiteScenarioStorage(records)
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

    def check_worker(self, dispatcher: Dispatcher, training: StubTrainingComponent) -> TrainingCheckWorker:
        """A training service that answers the checks of jobs and runs no job."""
        return TrainingCheckWorker(
            training,
            dispatcher.coordination.work_queue,
            dispatcher.job_directory_store,
            self.backends,
            worker_id="checks",
            poll_seconds=0.01,
        )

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


def loaded(dispatcher: Dispatcher) -> Scenario:
    """Scenario ``math``, once its selected artifact serves."""
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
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


@pytest.mark.unit
def test_a_restart_polls_the_running_job_and_commits_its_checkpoint(tmp_path: Path, deployment: Deployment) -> None:
    """The running job is in the trainer's committed state. The restarted trainer polls that job instead of making a
    job of its request again, and commits the checkpoint that the job saved meanwhile. The next request's job starts
    from that checkpoint."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1")
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    assert scenario.next_commit() is None
    queue_request(scenario, "t2")
    dispatcher.close()

    training.finish(job)
    restarted = deployment.open(training, hold_local_cycles=False)
    # What a restart does for every registration that a repository lists: the load wakes the trainer's worker.
    restarted.lifecycle.preload_scenarios(("math",))
    scenario = restarted.lifecycle.registry.get_or_create("math")
    assert became_true(lambda: job_events(scenario)[:3] == ["submitted", "checkpoint", "finished"])
    second = submitted_jobs(training, 2)[1]
    assert training.submitted[0] == job
    assert trained_sessions(second) == ["t2"]
    assert second.start == str(tmp_path / "checkpoints" / "1")


@pytest.mark.unit
def test_a_restarted_training_worker_runs_again_the_job_that_the_stopped_one_gave_back(
    tmp_path: Path, deployment: Deployment
) -> None:
    """A stopped training worker gives its running job back to the jobs queue. The restarted worker takes it and
    submits it to its component, which runs it again from its latest checkpoint; a component that lost the job does
    not end it."""
    dispatcher = deployment.open(HeldJobs(tmp_path / "checkpoints"))
    scenario = loaded(dispatcher)
    queue_request(scenario)
    submit_job(scenario)
    dispatcher.close()

    other = HeldJobs(tmp_path / "other-checkpoints")
    restarted = deployment.open(other, hold_local_cycles=False)
    restarted.lifecycle.preload_scenarios(("math",))
    scenario = restarted.lifecycle.registry.get_or_create("math")
    [job] = submitted_jobs(other, 1)
    assert job_events(scenario) == ["submitted"]
    assert [running.job_id for running in loop_state(scenario).jobs] == [job.job_id]


@pytest.mark.unit
def test_a_restart_before_the_trainers_next_commit_imports_its_start_again(
    tmp_path: Path, deployment: Deployment
) -> None:
    """The process stops after the ``train_from`` record and before the trainer's next commit records the start.
    The trainer's state recovers from its earlier commit, so the restarted scenario names the snapshot again."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    submit_job(scenario)
    training.finish(submitted_jobs(training, 1)[0])
    settle_job(scenario)
    served = scenario.repository.require_current_artifact()
    scenario.artifact_changes.train_from(root_artifact(scenario))
    named = loop_state(scenario).start
    assert SnapshotStart.from_text(named) == SnapshotStart(scenario.repository.start_artifact.revision)
    dispatcher.close()

    scenario = loaded(deployment.open(training))
    assert scenario.repository.require_current_artifact() == served
    assert loop_state(scenario).start == named and training.imported == []
    queue_request(scenario)
    submit_job(scenario)
    assert submitted_jobs(training, 2)[-1].start == str(training.imported[-1])


class RefusedImports(HeldJobs):
    """A training component that cannot start a job from the weights of a published snapshot."""

    def check_import_start(self, artifact_dir: Path) -> None:
        raise ValueError("cannot train from these weights")


@pytest.mark.unit
def test_a_start_that_the_training_component_refuses_changes_nothing(tmp_path: Path, deployment: Deployment) -> None:
    training = RefusedImports(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    submit_job(scenario)
    training.finish(submitted_jobs(training, 1)[0])
    settle_job(scenario)
    served = scenario.repository.require_current_artifact()
    commits, start = scenario.commit_number, loop_state(scenario).start
    with pytest.raises(TrainingStartRefusedError, match="cannot train from these weights"):
        scenario.artifact_changes.train_from(root_artifact(scenario))
    assert scenario.repository.require_current_artifact() == served
    assert (scenario.commit_number, loop_state(scenario).start) == (commits, start)
    assert dispatcher.live.runtime is not None and dispatcher.live.runtime.inference_admission_status["open"]


@pytest.mark.unit
def test_an_activation_and_a_new_start_wait_for_a_prepared_job_commit(tmp_path: Path, deployment: Deployment) -> None:
    """A job's checkpoint decision is prepared without reserved job data; both operations still wait for its commit."""
    training = HeldJobs(tmp_path / "checkpoints")
    scenario = loaded(deployment.open(training))
    queue_request(scenario)
    submit_job(scenario)
    training.finish(submitted_jobs(training, 1)[0])
    settle_job(scenario)
    queue_request(scenario)
    submit_job(scenario)
    training.finish(submitted_jobs(training, 2)[-1])
    decided = next_commit(scenario)
    assert decided.metrics["training_job"]["event"] == "checkpoint"
    assert scenario.trainer.pending_request is None and scenario.trainer.has_pending_commit
    root, served = root_artifact(scenario), scenario.repository.require_current_artifact()
    with pytest.raises(CommitPendingError, match="waits for its commit"):
        scenario.artifact_changes.activate(root)
    with pytest.raises(CommitPendingError, match="waits for its commit"):
        scenario.artifact_changes.train_from(root)
    assert scenario.repository.require_current_artifact() == served
    scenario.training_commits.commit(decided)
    assert scenario.repository.require_current_artifact() != served
    scenario.artifact_changes.activate(root)
    assert scenario.repository.require_current_artifact().revision == scenario.repository.start_artifact.revision


@pytest.mark.unit
def test_a_failed_activation_record_leaves_the_active_artifact_and_a_retry_completes(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    submit_job(scenario)
    training.finish(submitted_jobs(training, 1)[0])
    settle_job(scenario)
    trained, commits = scenario.repository.require_current_artifact(), scenario.commit_number

    def store_away(**fields: object) -> None:
        raise OSError("commit storage away")

    with monkeypatch.context() as patch:
        patch.setattr(scenario.store, "append_commit", store_away)
        with pytest.raises(OSError, match="commit storage away"):
            scenario.artifact_changes.activate(root_artifact(scenario))
    assert (scenario.repository.require_current_artifact(), scenario.commit_number) == (trained, commits)

    scenario.artifact_changes.activate(root_artifact(scenario))
    assert scenario.repository.require_current_artifact().revision == scenario.repository.start_artifact.revision
    record = scenario.store.history()[-1]
    assert (record.operation, record.checkpoint) == ("activate", False)
    assert dispatcher.live.runtime is not None and dispatcher.live.runtime.inference_admission_status["open"]


@pytest.mark.unit
def test_deleting_a_scenario_cancels_its_running_training_job(tmp_path: Path, deployment: Deployment) -> None:
    """Nothing would read the job's checkpoints once its scenario is gone, so the delete cancels the job."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    dispatcher.lifecycle.delete_scenario("math")
    assert became_true(lambda: training.statuses[job.job_id].error == "cancelled")
    assert not dispatcher.scenarios.has("math")


@pytest.mark.unit
@pytest.mark.parametrize("deleted", ["after the cycle", "inside the cycle"])
def test_a_job_that_was_submitted_and_not_committed_is_cancelled_when_its_scenario_is_deleted(
    tmp_path: Path, deployment: Deployment, deleted: str
) -> None:
    """A trainer adds a job to the queue before the commit that records it. A delete of the scenario in between
    finds the job in no trainer's state: the job must still not run, or it would store a checkpoint and its
    record files for a scenario that is gone."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    checks = deployment.check_worker(dispatcher, training)
    checks.start()
    try:
        if deleted == "after the cycle":
            # The cycle submitted the job and stopped before its commit.
            assert checked_commit(scenario) is not None
            (job,) = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
            assert job.state == "queued" and scenario.trainer.state["jobs"] == []
            dispatcher.lifecycle.delete_scenario("math")
            # Control's sweep cancels the scenario's jobs. No training service answers the archive of the scenario
            # here, so the sweep stops at once after the cancel instead of waiting for that answer.
            assert dispatcher.lifecycle.sweeper.deletions is not None
            dispatcher.lifecycle.sweeper.deletions.answer_seconds = 0.0
            dispatcher.lifecycle.sweeper.sweep()
        else:
            # The delete ends while the cycle is about to add the job to the queue.
            queued = scenario.trainer.job_loop_required().component
            submit = queued.submit

            def delete_then_submit(job: TrainingJob) -> None:
                dispatcher.lifecycle.delete_scenario("math")
                assert dispatcher.coordination.work_queue.items(JOBS_QUEUE) == ()
                submit(job)

            wait_for_job_check(scenario)
            queued.submit = delete_then_submit  # type: ignore[method-assign]
            dispatcher.open_local_cycles()
            dispatcher.lifecycle.local_workers.process_step("math")
            (job,) = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
    finally:
        checks.stop()
    cancelled = dispatcher.coordination.work_queue.read(JOBS_QUEUE, job.id)
    assert cancelled.state == "failed" and cancelled.error in (SCENARIO_DELETED_ERROR, "cancelled")
    assert training.submitted == []


@pytest.mark.unit
def test_a_job_queued_after_the_delete_does_not_run_when_the_cycle_stops_before_its_cancel(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cycle adds its job to the queue after the delete, and its process stops before the cycle cancels the
    job: here the cycle waits until the test ends. Control's sweep does not run either. The job stays queued, and
    the training worker that takes it finds no registration of the scenario: it cancels the job before the
    component runs it."""
    monkeypatch.setattr(EndedWorkSweeper, "start", lambda self: None)
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    checks = deployment.check_worker(dispatcher, training)
    checks.start()
    queued = scenario.trainer.job_loop_required().component
    submit = queued.submit
    submitted, stopped = threading.Event(), threading.Event()

    def delete_submit_and_stop(job: TrainingJob) -> None:
        dispatcher.lifecycle.delete_scenario("math")
        submit(job)
        submitted.set()
        stopped.wait(30)

    try:
        wait_for_job_check(scenario)
        queued.submit = delete_submit_and_stop  # type: ignore[method-assign]
        dispatcher.open_local_cycles()
        assert submitted.wait(30)
        (job,) = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
        assert job.state == "queued"

        worker = TrainingJobWorker(
            training,
            dispatcher.coordination.work_queue,
            dispatcher.job_directory_store,
            deployment.backends,
            checks=DeploymentChecks(ScenarioComponents()),
            worker_id="training",
        )
        assert worker.run_once()
        cancelled = dispatcher.coordination.work_queue.read(JOBS_QUEUE, job.id)
        assert (cancelled.state, cancelled.error, cancelled.progress) == ("failed", SCENARIO_DELETED_ERROR, ())
        assert training.submitted == []
        with pytest.raises(ArtifactNotFoundError):
            deployment.backends("math").contents.materialize(job_records_content(job.id))
    finally:
        stopped.set()
        checks.stop()


@pytest.mark.unit
def test_a_job_that_waits_for_its_check_holds_nothing_of_the_scenario(tmp_path: Path, deployment: Deployment) -> None:
    """No training service answers. The job's data is not reserved between two polls, so the scenario's other
    operations run, and nothing is consumed. Once the check is answered, the next poll submits the job."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    trainer = scenario.trainer
    for _ in range(3):
        assert scenario.next_commit() is None
    # The worker polls for the answer at its usual interval, and the trainer holds no reservation meanwhile.
    assert trainer.job_check_waits and trainer.needs_polling() and not trainer.has_pending_commit
    [check] = dispatcher.coordination.work_queue.items(CHECKS_QUEUE)
    assert check.state == "queued"

    root = root_artifact(scenario)
    # Each of these raised CommitPendingError while a waiting job kept its data reserved.
    scenario.artifact_changes.activate(root)
    scenario.artifact_changes.train_from(root)
    assert scenario.store.history()[-1].operation == "train_from"
    assert all(record.training_job_id is None for record in scenario.store.history())
    # The job now starts from another start, so it is another job with a check of its own.
    assert scenario.next_commit() is None
    first, second = dispatcher.coordination.work_queue.items(CHECKS_QUEUE)
    assert first.id == check.id and second.state == "queued"

    # The training service comes up and answers; the next poll submits the job of the request that waited.
    checks = deployment.check_worker(dispatcher, training)
    checks.start()
    try:
        submit_job(scenario)
    finally:
        checks.stop()
    assert not trainer.job_check_waits
    assert scenario.store.history()[-1].consumed_ids == {"r1", consumed_sample_id("t1")}
    [queued] = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
    assert SnapshotStart.from_text(queued.payload["start"]) == SnapshotStart(
        scenario.repository.start_artifact.revision
    )


@pytest.mark.unit
def test_a_pass_without_news_does_not_read_the_commit_history(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trainer keeps what its commits consumed. Only the recovery reads the commits, once for each load."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    # A second request waits behind the running job.
    queue_request(scenario, "t2", request_id="r2")

    def refuse(session: ScenarioStore) -> tuple[CommitRecord, ...]:
        raise AssertionError("a pass read the commit history")

    def passes(current: Scenario) -> None:
        with monkeypatch.context() as patched:
            patched.setattr(type(current.store), "history", refuse)
            for _ in range(3):
                assert current.next_commit() is None

    passes(scenario)
    assert scenario.trainer.consumed_record_ids == {"r1", consumed_sample_id("t1")}
    recovered = dispatcher.lifecycle.registry.reload("math")
    assert recovered.trainer.consumed_record_ids == {"r1", consumed_sample_id("t1")}
    passes(recovered)

    training.finish(job)
    settle_job(recovered)
    submit_job(recovered)
    training.finish(submitted_jobs(training, 2)[1])
    settle_job(recovered)
    # No job runs and no request waits.
    passes(recovered)


@pytest.mark.unit
@pytest.mark.parametrize("step", ["requests", "samples", "directory"])
def test_a_pass_that_fails_changes_nothing_and_the_next_one_submits_the_job(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    scenario = loaded(deployment.open(training))
    queue_request(scenario, "t1", request_id="r1")
    submit_job(scenario)
    training.finish(submitted_jobs(training, 1)[0])
    settle_job(scenario)
    trainer = scenario.trainer
    consumed, commits = set(trainer.consumed_record_ids), scenario.commit_number
    queue_request(scenario, "t2", request_id="r2")

    def refuse(*args: object, **options: object) -> None:
        raise OSError("the store does not answer")

    target, method = {
        "requests": (type(scenario.training_requests), "queued"),
        "samples": (SampleStore, "read"),
        "directory": (trainer.job_data.job_directories, "write_batches"),
    }[step]
    with monkeypatch.context() as patched:
        patched.setattr(target, method, refuse)
        for _ in range(2):
            with pytest.raises(OSError, match="does not answer"):
                scenario.next_commit()
    # The queue gave no request in one case. In the others the request stays reserved for the next pass.
    assert trainer.reserved_request_id == (None if step == "requests" else "r2")
    assert scenario.commit_number == commits
    assert trainer.consumed_record_ids == consumed

    submit_job(scenario)
    assert trainer.consumed_record_ids == {*consumed, "r2", consumed_sample_id("t2")}
    # The request of the first job does not train again.
    assert [job.request_id for job in submitted_jobs(training, 2)] == ["r1", "r2"]


@pytest.mark.unit
def test_a_check_that_could_not_run_consumes_no_request(tmp_path: Path, deployment: Deployment) -> None:
    """The training service cannot run the check. The error is no refusal and no commit is made, and the request
    trains once the check runs."""

    class Unreachable(StubTrainingComponent):
        reachable = False

        def check_job(self, job: TrainingJob) -> None:
            if not self.reachable:
                raise ConnectionError("the artifact store did not answer")

    training = Unreachable(tmp_path / "checkpoints")
    scenario = loaded(deployment.open(training))
    queue_request(scenario, "t1")
    commits = scenario.commit_number
    with pytest.raises(RuntimeError, match=r"so nothing was decided about it: .*the artifact store did not answer"):
        checked_commit(scenario)
    assert scenario.commit_number == commits and training.submitted == []
    training.reachable = True
    submit_job(scenario)
    assert trained_sessions(submitted_jobs(training, 1)[0]) == ["t1"]


@pytest.mark.unit
def test_a_submission_whose_record_fails_leaves_the_request_to_the_reloaded_trainer(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trainer submits the job before its record is durable. When that record fails, the reloaded scenario
    submits the same job again, and the job runs once."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    request = queue_request(scenario, "t1")

    def fail(*, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        raise OSError("transient store write error")

    with monkeypatch.context() as patch:
        patch.setattr(scenario.store, "append_commit", fail)
        with pytest.raises(OSError, match="transient store write error"):
            submit_job(scenario)
    rebuilt = dispatcher.lifecycle.registry.reload("math")
    assert rebuilt is not scenario and rebuilt.commit_number == 0
    submit_job(rebuilt)
    settle_job(rebuilt)
    assert [job.request_id for job in training.submitted] == [request]
    assert job_events(rebuilt) == ["submitted", "checkpoint", "finished"]


def lose_submission_answers(dispatcher: Dispatcher, monkeypatch: pytest.MonkeyPatch, *, count: int = 1) -> list[str]:
    """Lose the answer of the next ``count`` submissions: the jobs queue stores the job, and the caller gets a
    connection error. Return the list that gets the ID of each such job."""
    queue = dispatcher.coordination.work_queue
    append, lost = queue.append, []

    def append_and_lose_the_answer(work: NewWork, *, now: float | None = None) -> WorkItem:
        item = append(work, now=now)
        if work.queue == JOBS_QUEUE and len(lost) < count:
            lost.append(item.id)
            raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")
        return item

    monkeypatch.setattr(queue, "append", append_and_lose_the_answer)
    return lost


@pytest.mark.unit
def test_a_submission_whose_answer_is_lost_is_repeated_and_records_the_same_job(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jobs queue took the job, and the connection broke before its answer. The trainer submits the request again,
    finds its job in the queue, and commits the result of that one job."""
    monkeypatch.setattr("reef.control.workers.training.FIRST_RETRY_SECONDS", 0.05)
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, hold_local_cycles=False)
    loaded(dispatcher)
    lost = lose_submission_answers(dispatcher, monkeypatch)
    request = file_request(dispatcher, "math", "t1")

    def history() -> list[CommitRecord]:
        return list(dispatcher.lifecycle.registry.get_or_create("math").store.history())

    assert became_true(lambda: len(history()) == 3 or any("skipped" in (row.metrics or {}) for row in history()))
    assert [(row.metrics or {}).get("training_job", {}).get("event") for row in history()] == [
        "submitted",
        "checkpoint",
        "finished",
    ], [row.metrics for row in history()]
    assert history()[0].consumed_ids == {request, consumed_sample_id("t1")}
    assert [job.job_id for job in training.submitted] == lost == [history()[0].training_job_id]


@pytest.mark.unit
def test_a_restart_after_a_lost_answer_records_the_job_that_the_queue_took(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control stops between the submission and its record. The restarted control submits the request again."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    request = queue_request(scenario, "t1")
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(RemoteQueueUnavailableError):
        checked_commit(scenario)
    submitted_jobs(training, 1)
    dispatcher.close()

    scenario = loaded(deployment.open(training))
    assert scenario.commit_number == 0
    submit_job(scenario)
    settle_job(scenario)
    assert job_events(scenario) == ["submitted", "checkpoint", "finished"]
    assert [(job.job_id, job.request_id) for job in training.submitted] == [(lost[0], request)]


@pytest.mark.unit
@pytest.mark.parametrize("first_job", ["queued", "ended"])
def test_a_job_whose_answer_was_lost_is_cancelled_when_the_start_changed(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, first_job: str
) -> None:
    """The training start changes before the submission is repeated. The request keeps the job that the queue took, and
    control cancels it as any job that continued the start before: it publishes nothing, and the new start stays."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t0")
    submit_job(scenario)
    training.finish(submitted_jobs(training, 1)[0])
    settle_job(scenario)
    first_start = loop_state(scenario).start

    queue_request(scenario, "t1")
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(RemoteQueueUnavailableError):
        checked_commit(scenario)
    job = submitted_jobs(training, 2)[1]
    queue = dispatcher.coordination.work_queue
    if first_job == "ended":
        training.finish(job)
        assert became_true(lambda: queue.read(JOBS_QUEUE, lost[0]).state == "finished")
    scenario = dispatcher.lifecycle.registry.reload("math")
    root = root_artifact(scenario)
    scenario.artifact_changes.train_from(root)
    new_start = loop_state(scenario).start
    assert new_start != first_start

    submit_job(scenario)
    assert loop_state(scenario).jobs == (RunningJob(lost[0], first_start, cancelled=True),)
    settle_job(scenario)
    assert job_events(scenario)[-2:] == ["submitted", "failed"]
    assert loop_state(scenario).start == new_start
    assert scenario.artifact_status()["weights"]["training_start"] == root
    assert len(queue.items(JOBS_QUEUE)) == len(training.submitted) == 2


@pytest.mark.unit
def test_a_job_whose_answer_was_lost_consumes_the_samples_that_it_trains(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sample leaves the scenario before the submission is repeated, so the request's data has fewer rows. The job
    that the queue took trains every named sample, and its commit consumes every one."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    request = queue_request(scenario, "t1", "t2")
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(RemoteQueueUnavailableError):
        checked_commit(scenario)
    samples = scenario.trainer.samples.store
    samples.data.delete(samples.owner, "t2")
    scenario = dispatcher.lifecycle.registry.reload("math")

    submit_job(scenario)
    submitted = scenario.store.history()[-1]
    assert submitted.consumed_ids == {request, consumed_sample_id("t1"), consumed_sample_id("t2")}
    assert submitted.training_job_id == lost[0]
    [job] = submitted_jobs(training, 1)
    assert trained_sessions(job) == ["t1", "t2"]


@pytest.mark.unit
def test_a_request_fails_when_the_samples_of_its_accepted_job_are_unknown(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job that the queue took trains one of the two named samples, and the repeated submission names both. Nothing
    says which sample the job left out, so the job is cancelled and the request fails."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    workers = dispatcher.lifecycle.local_workers
    # The test runs each cycle itself; a wake starts no competing worker.
    monkeypatch.setattr(workers, "start", lambda scenario, component=None: None)
    dispatcher.open_local_cycles()
    request = queue_request(scenario, "t1", "t2")
    lost = lose_submission_answers(dispatcher, monkeypatch)
    write = RequestJobData.write

    def write_one(self: RequestJobData, asked: TrainingRequest) -> WrittenRequest:
        return write(self, replace(asked, samples=("t1",), sources=()))

    checks = deployment.check_worker(dispatcher, training)
    checks.start()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(RequestJobData, "write", write_one)
            wait_for_job_check(scenario)
            with pytest.raises(SubmissionRepeatedError):
                workers.process_step("math")
    finally:
        checks.stop()
    with pytest.raises(ValueError, match="which samples of the request"):
        workers.process_step("math")
    assert workers.process_step("math") is True
    [skipped] = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    assert skipped.consumed_ids == {request} and skipped.metrics["skipped"] == "request failed"
    [job] = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
    assert (job.id, job.state) == (lost[0], "failed") and "which samples of the request" in job.error


def delete_samples(samples: SampleStore, tmp_path: Path) -> None:
    for name in ("t1", "t2"):
        samples.data.delete(samples.owner, name)


def split_group(samples: SampleStore, tmp_path: Path) -> None:
    """``t1`` trains twice and ``t2`` once: the two become one comparison group."""
    samples.data.update(samples.owner, ["t1", "t2"], {"group_id": "g"})


def make_eval_task(samples: SampleStore, tmp_path: Path) -> None:
    samples.data.update(samples.owner, ["task"], {"scenarios": {samples.scenario: "eval"}})


def lose_task_files(samples: SampleStore, tmp_path: Path) -> None:
    item = samples.task_item("task")
    assert item is not None
    shutil.rmtree(samples.data.task_path(item).parent)


#: What makes the queued request give no job data: the samples that it names, the change, and the words of its error.
UNUSABLE = {
    "no-sample-left": (("t1", "t2"), delete_samples, "uses no sample of the request any more: 't1', 't2'"),
    "repeats-of-a-group": (("t1", "t2"), split_group, "'t1' trains 2 times and 't2' 1 times"),
    "eval-task": (("task",), make_eval_task, "cannot train the samples ['task']"),
    "task-files": (("task",), lose_task_files, "holds no files of the tasks 'task'"),
}


def queue_named(scenario: Scenario, tmp_path: Path, names: tuple[str, ...], request_id: str) -> SampleStore:
    """Queue the request ``request_id`` for ``names``: the imported task ``task``, or trajectories of which the first
    trains twice."""
    samples = scenario.trainer.samples.store
    metadata = {"kind": "task", "scenarios": {"math": "train"}}
    if names == ("task",):
        task = write_harbor_task(task_for("task", "record", 9000), tmp_path / "tasks")
        samples.data.create(samples.owner, [NewItem("task", task, metadata)])
        scenario.training_requests.file(TrainingRequest("train", "", "", id=request_id, samples=names))
        return samples
    for name in names:
        add_trajectories(samples, "math", name, trajectory_sets=[f"set-{name}"])
    sets = [{"name": f"set-{name}", "repeat": 2 if name == names[0] else 1} for name in names]
    ingest.file_request(scenario, request_id, request_body("", sets=sets), samples)
    return samples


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
        return "submitted" in job_events(dispatcher.lifecycle.registry.get_or_create("math"))

    assert became_true(submitted)


@pytest.mark.unit
@pytest.mark.parametrize("restart", ["none", "before-the-look", "after-the-look", "after-the-failure"])
@pytest.mark.parametrize("case", sorted(UNUSABLE))
def test_a_request_that_gives_no_job_data_fails_once_and_the_next_one_runs(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, case: str, restart: str
) -> None:
    names, change, message = UNUSABLE[case]
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    scenario = loaded(dispatcher)
    samples = queue_named(scenario, tmp_path, names, "unusable")
    queue_request(scenario, "next", request_id="next")
    if restart == "after-the-look":
        # The job of the request waits for its check, so its data was written once.
        assert scenario.next_commit() is None and scenario.trainer.job_check_waits
    change(samples, tmp_path)
    if restart in ("before-the-look", "after-the-look"):
        dispatcher.close()
        dispatcher = deployment.open(training)
        loaded(dispatcher)
    workers = manual_cycles(dispatcher, monkeypatch)
    with pytest.raises(RequestDataError) as failed:
        workers.process_step("math")
    assert message in str(failed.value)
    if restart == "after-the-failure":
        dispatcher.close()
        dispatcher = deployment.open(training)
        loaded(dispatcher)
        workers = manual_cycles(dispatcher, monkeypatch)
    # The next cycle consumes the request alone, with the reason.
    assert workers.process_step("math") is True
    [skipped] = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    assert skipped.consumed_ids == {"unusable"} and skipped.training_job_id is None
    assert skipped.metrics["skipped"] == "request failed" and message in skipped.metrics["error"]
    if restart == "none":
        dispatcher.close()
        dispatcher = deployment.open(training)
        loaded(dispatcher)
        workers = manual_cycles(dispatcher, monkeypatch)
    run_until_submitted(dispatcher, workers)
    [job] = submitted_jobs(training, 1)
    assert (job.request_id, trained_sessions(job)) == ("next", ["next"])


@pytest.mark.unit
@pytest.mark.parametrize("case", ["eval-task", "repeats-of-a-group"])
def test_a_sample_that_changes_for_the_time_of_its_read_trains_no_job(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The sample changes after its check and changes back after its read, so its state before and after is equal."""
    names, change, _ = UNUSABLE[case]
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    samples = queue_named(scenario, tmp_path, names, "r1")
    workers = manual_cycles(dispatcher, monkeypatch)
    before = {
        "eval-task": {"scenarios": {samples.scenario: "train"}},
        "repeats-of-a-group": {"group_id": None},
    }[case]
    read = TrainerSamples.read

    def read_meanwhile(self: TrainerSamples, sample_ids: Sequence[str]) -> tuple[StoredSample, ...]:
        change(samples, tmp_path)
        try:
            return read(self, sample_ids)
        finally:
            samples.data.update(samples.owner, list(names), before)

    with monkeypatch.context() as patched:
        patched.setattr(TrainerSamples, "read", read_meanwhile)
        with pytest.raises(SubmissionRepeatedError, match="changed while their job data was written"):
            workers.process_step("math")
    assert submitted_jobs(training, 0) == []
    run_until_submitted(dispatcher, workers)
    [job] = submitted_jobs(training, 1)
    assert job.request_id == "r1"


@pytest.mark.unit
@pytest.mark.parametrize("error", [OSError, TaskStoreError])
def test_an_error_of_a_store_that_ends_does_not_end_a_request(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """The task file store does not answer. Its error can have the type of one for missing files, so the store says
    whether it holds the files."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    samples = queue_named(scenario, tmp_path, ("task",), "r1")
    workers = manual_cycles(dispatcher, monkeypatch)
    store_type = type(samples.data.task_files)

    def refuse(self: TaskFileStore, partition: str, digest: str) -> Path:
        raise error("the store does not answer")

    with monkeypatch.context() as patched:
        patched.setattr(store_type, "path", refuse)
        for _ in range(3):
            with pytest.raises(SubmissionRepeatedError, match="does not answer"):
                workers.process_step("math")
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    assert scenario.training_requests.failures() == {} and scenario.store.history() == ()
    run_until_submitted(dispatcher, workers)
    [job] = submitted_jobs(training, 1)
    assert (job.request_id, job.data.sample_count) == ("r1", 1)


@pytest.mark.unit
def test_an_error_of_a_store_that_lasts_fails_the_request_and_the_next_one_runs(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    queue_request(scenario, "t2", request_id="r2")
    workers = manual_cycles(dispatcher, monkeypatch)

    def refuse(*args: object, **options: object) -> None:
        raise OSError("the store does not answer")

    with monkeypatch.context() as patched:
        patched.setattr(JobDirectories, "write_batches", refuse)
        with pytest.raises(SubmissionRepeatedError, match="'r1' stays queued"):
            workers.process_step("math")
        [(key, (_, first_failure))] = workers.failed_submissions.items()
        workers.failed_submissions[key] = ("r1", first_failure - SUBMISSION_RETRY_SECONDS)
        with pytest.raises(OSError, match="does not answer"):
            workers.process_step("math")
    assert workers.process_step("math") is True
    [skipped] = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    assert skipped.consumed_ids == {"r1"} and "the store does not answer" in skipped.metrics["error"]
    run_until_submitted(dispatcher, workers)
    [job] = submitted_jobs(training, 1)
    assert job.request_id == "r2"


@pytest.mark.unit
def test_a_submission_that_reaches_its_check_starts_the_retry_time_again(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two short errors with a good attempt between them are not one error that lasts."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, components=WITHOUT_TRAINING)
    queue_request(loaded(dispatcher), "t1", request_id="r1")
    workers = manual_cycles(dispatcher, monkeypatch)

    def refuse(*args: object, **options: object) -> None:
        raise OSError("the store does not answer")

    def fail_once() -> None:
        with monkeypatch.context() as patched:
            patched.setattr(SampleStore, "listed", refuse)
            with pytest.raises(SubmissionRepeatedError, match="'r1' stays queued"):
                workers.process_step("math")

    fail_once()
    [(key, (_, first_failure))] = workers.failed_submissions.items()
    workers.failed_submissions[key] = ("r1", first_failure - SUBMISSION_RETRY_SECONDS)
    assert workers.process_step("math") is False
    assert dispatcher.lifecycle.registry.get_or_create("math").trainer.job_check_waits
    fail_once()


@pytest.mark.unit
def test_a_restart_records_the_accepted_job_without_the_stores_of_its_data(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job has its data, so its record needs neither the samples nor a directory."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    request = queue_request(scenario, "t1", "t2")
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(RemoteQueueUnavailableError):
        checked_commit(scenario)
    dispatcher.close()

    def refuse(*args: object, **options: object) -> None:
        raise OSError("the store does not answer")

    scenario = loaded(deployment.open(training))
    monkeypatch.setattr(JobDirectories, "write_batches", refuse)
    monkeypatch.setattr(SampleStore, "listed", refuse)
    submit_job(scenario)
    [submitted] = scenario.store.history()
    assert submitted.consumed_ids == {request, consumed_sample_id("t1"), consumed_sample_id("t2")}
    assert submitted.training_job_id == lost[0]


@pytest.mark.unit
def test_a_slow_write_blocks_no_status_and_no_request(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request can name gigabytes. While control writes them, a client reads the status, and files, checks and
    cancels requests."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    writing, go_on = threading.Event(), threading.Event()
    write_batches = JobDirectories.write_batches

    def held(self: JobDirectories, *args: Any, **options: Any) -> JobDataRef:
        writing.set()
        assert go_on.wait(10)
        return write_batches(self, *args, **options)

    monkeypatch.setattr(JobDirectories, "write_batches", held)
    with ThreadPoolExecutor(2) as threads:
        cycle = threads.submit(scenario.next_commit)
        try:
            assert writing.wait(10)

            def look() -> None:
                assert scenario.trainer.reserved_request_id == "r1" and scenario.trainer.job_data_ready()
                assert scenario.trainer.operational_metrics()["training/reserved_job_data"] == 1
                assert dispatcher.training_status.build()["scenarios"]["math"]["job_data_ready"]
                scenario.trainer.check_request(scenario.training_requests.queued()[0])

            threads.submit(look).result(5)
        finally:
            go_on.set()
        assert cycle.result(10) is None
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    assert job.request_id == "r1"


@pytest.mark.unit
def test_a_scenario_that_is_deleted_during_the_write_leaves_no_job(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The delete waits for the submission of a lone trainer, and then cancels its job."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1", request_id="r1")
    wait_for_job_check(scenario)
    workers = manual_cycles(dispatcher, monkeypatch)
    write, deletes, marked = RequestJobData.write, [], threading.Event()
    registry = dispatcher.lifecycle.registry
    archive = registry.archive_registration

    def archive_and_tell(name: str) -> object:
        archived = archive(name)
        marked.set()
        return archived

    with ThreadPoolExecutor(1) as threads:

        def delete_meanwhile(self: RequestJobData, request: TrainingRequest) -> WrittenRequest:
            deletes.append(threads.submit(dispatcher.lifecycle.delete_scenario, "math"))
            assert marked.wait(10)
            return write(self, request)

        monkeypatch.setattr(registry, "archive_registration", archive_and_tell)
        monkeypatch.setattr(RequestJobData, "write", delete_meanwhile)
        workers.process_step("math")
        [deleted] = deletes
        deleted.result(10)
    queue = dispatcher.coordination.work_queue
    assert became_true(lambda: all(item.final for item in queue.items(JOBS_QUEUE)))
    assert dispatcher.lifecycle.registry.get_optional("math") is None


@pytest.mark.unit
def test_a_request_whose_samples_are_all_gone_keeps_the_job_that_the_queue_took(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    request = queue_request(scenario, "t1", "t2")
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(RemoteQueueUnavailableError):
        checked_commit(scenario)
    delete_samples(scenario.trainer.samples.store, tmp_path)
    scenario = dispatcher.lifecycle.registry.reload("math")

    submit_job(scenario)
    submitted = scenario.store.history()[-1]
    assert submitted.consumed_ids == {request, consumed_sample_id("t1"), consumed_sample_id("t2")}
    assert submitted.training_job_id == lost[0]
    [job] = submitted_jobs(training, 1)
    assert trained_sessions(job) == ["t1", "t2"]


@pytest.mark.unit
def test_a_request_whose_start_the_component_refuses_fails_at_once(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = deployment.open(StubTrainingComponent(tmp_path / "checkpoints"))
    scenario = loaded(dispatcher)
    workers = dispatcher.lifecycle.local_workers
    monkeypatch.setattr(workers, "start", lambda scenario, component=None: None)
    dispatcher.open_local_cycles()
    request = queue_request(scenario, "t1", train_from=root_artifact(scenario))

    def refuse(artifact: Artifact) -> str:
        raise ValueError("this artifact has no adapter")

    monkeypatch.setattr(scenario.trainer.job_loop_required().component, "snapshot_start", refuse)
    with pytest.raises(TrainingStartRefusedError):
        workers.process_step("math")
    assert workers.process_step("math") is True
    [skipped] = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    assert skipped.consumed_ids == {request} and "this artifact has no adapter" in skipped.metrics["error"]


@pytest.mark.unit
def test_the_sweep_keeps_an_ended_job_until_the_trainer_commits_its_end(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Control was down for longer than the retention time while its recorded job ended. The sweep runs before the
    trainer polls: the job's checkpoint must still be there for the commit that publishes it."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1")
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    training.finish(job)
    queue = dispatcher.coordination.work_queue
    assert became_true(lambda: queue.read(JOBS_QUEUE, job.job_id).final)
    sweeper = dispatcher.lifecycle.sweeper
    monkeypatch.setattr(sweeper.queue, "current_time", lambda: time.time() + sweeper.retention_seconds + 60)
    # The request is consumed: only the trainer's stored state names the job.
    scenario.refresh_requests()
    assert queue.items(TRAINING_REQUESTS_QUEUE)[0].final

    def fail(scenario: str) -> dict[str, frozenset[str]]:
        raise OSError("the record store did not answer")

    with monkeypatch.context() as patch:
        patch.setattr(ScenarioFactory, "running_jobs", staticmethod(fail), raising=False)
        sweeper.sweep()
    assert queue.read(JOBS_QUEUE, job.job_id) is not None and "the record store did not answer" in caplog.text
    sweeper.sweep()
    settle_job(scenario)
    assert job_events(scenario) == ["submitted", "checkpoint", "finished"]
    checkpoint = scenario.store.history()[1]
    (trained, *_) = dispatcher.artifacts.list_artifacts("math")
    assert trained["operation"] == "training" and checkpoint.checkpoint
    # A request names its data, so its step has no position in the records to answer.
    assert "record_progress" not in trained
    # The end is committed, so the next sweep deletes the item.
    sweeper.sweep()
    assert queue.items(JOBS_QUEUE) == ()


@pytest.mark.unit
def test_the_sweep_keeps_no_job_of_a_deleted_scenario(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing consumes the request of a deleted scenario, and its stored state names the job for good."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario, "t1")
    submit_job(scenario)
    [job] = submitted_jobs(training, 1)
    queue_request(scenario, "t2")
    dispatcher.lifecycle.delete_scenario("math")
    queue = dispatcher.coordination.work_queue
    assert became_true(lambda: (item := queue.read(JOBS_QUEUE, job.job_id)) is not None and item.final)
    sweeper = dispatcher.lifecycle.sweeper
    monkeypatch.setattr(sweeper.queue, "current_time", lambda: time.time() + sweeper.retention_seconds + 60)
    sweeper.sweep()
    assert queue.items(JOBS_QUEUE) == ()


@pytest.mark.unit
def test_a_successful_submission_starts_the_time_of_failed_submissions_again(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A submission fails, the next one succeeds and its commit fails. A failure after that is a first one again, also
    when the time since the first failure is over."""
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    workers = dispatcher.lifecycle.local_workers
    # The test runs each cycle itself; a wake starts no competing worker.
    monkeypatch.setattr(workers, "start", lambda scenario, component=None: None)
    dispatcher.open_local_cycles()
    request = queue_request(scenario, "t1")
    wait_for_job_check(scenario)
    lost = lose_submission_answers(dispatcher, monkeypatch)
    with pytest.raises(SubmissionRepeatedError):
        workers.process_step("math")
    [(key, (failed, first_failure))] = workers.failed_submissions.items()
    assert failed == request
    workers.failed_submissions[key] = (request, first_failure - SUBMISSION_RETRY_SECONDS)

    def fail(*args: object, **fields: object) -> None:
        raise RemoteQueueUnavailableError("the Data Service did not answer")

    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    with monkeypatch.context() as patch:
        patch.setattr(scenario.store, "append_commit", fail)
        with pytest.raises(RemoteQueueUnavailableError):
            workers.process_step("math")
    with monkeypatch.context() as patch:
        patch.setattr(dispatcher.coordination.work_queue, "read", fail)
        with pytest.raises(SubmissionRepeatedError):
            workers.process_step("math")
    assert workers.process_step("math") is True
    [submitted] = dispatcher.lifecycle.registry.get_or_create("math").store.history()
    assert (submitted.training_job_id, submitted.metrics["training_job"]["event"]) == (lost[0], "submitted")


@pytest.mark.unit
def test_a_request_whose_submissions_keep_failing_fails_and_leaves_no_job(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The time for repeated submissions is over. The request fails, the job that the queue took is cancelled before
    the commit that consumes the request, and the next request trains."""
    monkeypatch.setattr("reef.control.workers.training.FIRST_RETRY_SECONDS", 0.05)
    monkeypatch.setattr("reef.control.workers.training.SUBMISSION_RETRY_SECONDS", 0.0)
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training, hold_local_cycles=False, components=WITHOUT_TRAINING)
    loaded(dispatcher)
    lost = lose_submission_answers(dispatcher, monkeypatch)
    queue = dispatcher.coordination.work_queue
    checks = deployment.check_worker(dispatcher, training)
    checks.start()
    try:
        request = file_request(dispatcher, "math", "t1")
        file_request(dispatcher, "math", "t2")
        assert became_true(lambda: len(queue.items(JOBS_QUEUE)) == 2)
    finally:
        checks.stop()
    skipped = dispatcher.lifecycle.registry.get_or_create("math").store.history()[0]
    assert skipped.consumed_ids == {request} and skipped.metrics is not None
    assert skipped.metrics["skipped"] == "request failed"
    assert "RemoteQueueUnavailableError" in skipped.metrics["error"]
    first, second = queue.items(JOBS_QUEUE)
    assert (first.id, first.state) == (lost[0], "failed") and second.state == "queued"


@pytest.mark.unit
def test_a_request_stays_queued_while_its_submission_is_repeated(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The training status says that the request is submitted again. The queue that cannot store the request's failure
    does not lose the request either."""
    monkeypatch.setattr("reef.control.workers.training.FIRST_RETRY_SECONDS", 0.05)
    dispatcher = deployment.open(StubTrainingComponent(tmp_path / "checkpoints"), hold_local_cycles=False)
    loaded(dispatcher)
    queue = dispatcher.coordination.work_queue
    read, write_metadata, away = queue.read, queue.write_metadata, threading.Event()

    def read_or_fail(name: str, item_id: str) -> WorkItem | None:
        if name == JOBS_QUEUE and away.is_set():
            raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")
        return read(name, item_id)

    def write_or_fail(name: str, *args: object, **fields: object) -> object:
        if name == TRAINING_REQUESTS_QUEUE and away.is_set():
            raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")
        return write_metadata(name, *args, **fields)

    monkeypatch.setattr(queue, "read", read_or_fail)
    monkeypatch.setattr(queue, "write_metadata", write_or_fail)
    away.set()
    file_request(dispatcher, "math", "t1")
    errors = dispatcher.lifecycle.errors
    assert became_true(
        lambda: any("SubmissionRepeatedError: training request" in error for error in errors.snapshot()[0].values())
    )
    [listed] = scenario_requests(queue, "math")
    assert (listed["state"], listed["error"]) == ("queued", None)

    monkeypatch.setattr("reef.control.workers.training.SUBMISSION_RETRY_SECONDS", 0.0)
    failures = errors.failure_count("math")
    assert became_true(lambda: errors.failure_count("math") > failures + 1)
    away.clear()
    assert became_true(
        lambda: (
            job_events(dispatcher.lifecycle.registry.get_or_create("math")) == ["submitted", "checkpoint", "finished"]
        )
    )


@pytest.mark.unit
def test_held_local_cycles_train_no_request_until_the_service_answers(tmp_path: Path, deployment: Deployment) -> None:
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    loaded(dispatcher)
    file_request(dispatcher, "math")
    dispatcher.lifecycle.preload_scenarios(("math",))
    time.sleep(0.2)
    assert training.submitted == [] and dispatcher.coordination.work_queue.items(CHECKS_QUEUE) == ()
    dispatcher.open_local_cycles()
    submitted_jobs(training, 1)


@pytest.mark.unit
def test_the_app_opens_held_local_cycles_once_it_listens(tmp_path: Path, deployment: Deployment) -> None:
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    loaded(dispatcher)
    file_request(dispatcher, "math")
    # The app serves on the listener that it names, which stays bound, so no other process can answer its probe.
    listener = bind_listener("127.0.0.1", 0)
    app = create_app(dispatcher, open_local_cycles_at=f"http://127.0.0.1:{listener.getsockname()[1]}")

    async def serve() -> None:
        runner = web.AppRunner(app)
        await runner.setup()
        await web.SockSite(runner, listener).start()
        try:
            # Waited for off the loop, which has to answer the app's own probe.
            await asyncio.to_thread(submitted_jobs, training, 1)
        finally:
            await runner.cleanup()

    asyncio.run(serve())


@pytest.mark.unit
def test_an_opened_cycle_after_the_workers_stopped_trains_nothing(tmp_path: Path, deployment: Deployment) -> None:
    training = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = deployment.open(training)
    scenario = loaded(dispatcher)
    queue_request(scenario)
    dispatcher.stop_local_cycles()
    dispatcher.open_local_cycles()
    assert dispatcher.lifecycle.local_workers.process_step("math") is False
    assert training.submitted == [] and scenario.commit_number == 0
    dispatcher.close()
    dispatcher.lifecycle.local_workers.start("late")
    assert all(key[0] != "late" for key in dispatcher.lifecycle.local_workers.workers)


@pytest.mark.unit
@pytest.mark.parametrize("cycle_fails", [False, True])
def test_an_instance_parked_while_its_cycle_lock_is_held_closes_when_the_holder_lets_go(
    tmp_path: Path, deployment: Deployment, cycle_fails: bool
) -> None:
    """A reload lands while a cycle of the scenario holds its cycle lock: the instance it replaced closes when the
    cycle ends, also when the cycle fails, not at shutdown."""
    dispatcher = deployment.open(StubTrainingComponent(tmp_path / "checkpoints"), hold_local_cycles=False)
    scenario = loaded(dispatcher)
    closed: list[bool] = []
    close: Callable[[], None] = scenario.close

    def observed_close() -> None:
        closed.append(True)
        close()

    scenario.close = observed_close  # type: ignore[method-assign]
    with (
        pytest.raises(RuntimeError, match="cycle failed") if cycle_fails else nullcontext(),
        dispatcher.lifecycle.local_workers.cycle("math"),
    ):
        dispatcher.lifecycle.registry.reload("math")
        assert closed == []
        if cycle_fails:
            raise RuntimeError("cycle failed")
    # Another worker can hold the cycle lock as this cycle ends; it closes the old instance when its own cycle ends.
    assert became_true(lambda: closed == [True])
    with dispatcher.lifecycle.local_workers.lock:
        assert dispatcher.lifecycle.local_workers.scenarios["math"].replaced == []


@pytest.mark.unit
def test_a_failed_request_of_a_scenario_that_is_gone_starts_no_worker(
    tmp_path: Path, deployment: Deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workers started for a deleted name would record errors that nothing clears."""
    dispatcher = deployment.open(StubTrainingComponent(tmp_path / "checkpoints"), hold_local_cycles=False)
    old = loaded(dispatcher)
    stop_workers(dispatcher, "math")
    dispatcher.lifecycle.delete_scenario("math")
    monkeypatch.setattr(old, "fail_pending_request", lambda error, component: True)
    dispatcher.lifecycle.local_workers.fail_request(old, RuntimeError("rollout failed"), None)
    # A record selection that read the instance before the delete wakes its workers after it, without the lock.
    dispatcher.lifecycle.local_workers.wake(old)
    with dispatcher.lifecycle.local_workers.lock:
        assert dispatcher.lifecycle.local_workers.workers == {}
