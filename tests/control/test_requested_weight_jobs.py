"""The weight jobs of training requests: their commits, a restart, a new start, a delete and the job's check."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path

import pytest
from aiohttp import web
from tests.support.component_trainers import checked_commit, stop_workers, wait_for_job_check
from tests.support.polling import became_true
from tests.support.request_training import file_request, queue_request, trained_sessions
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent
from tests.support.serving import wait_for_serving

from reef.artifact.artifact import ArtifactNotFoundError
from reef.artifact.backend import ArtifactBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import DeploymentChecks, LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.job_loop import JobLoopState
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.training_jobs import JobStatus
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE
from reef.execution.listener import bind_listener
from reef.execution.workers import SERVICE_NAMES
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import consumed_sample_id
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import SnapshotStart
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR, job_records_content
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
def test_a_new_start_cancels_the_running_job_and_moves_the_next_jobs_start(
    tmp_path: Path, deployment: Deployment
) -> None:
    """A new start names the snapshot and cancels the running job. The next job starts from the imported snapshot,
    not from the last checkpoint, and serving does not change."""
    training = HeldJobs(tmp_path / "checkpoints")
    scenario = loaded(deployment.open(training))
    queue_request(scenario)
    submit_job(scenario)
    training.finish(submitted_jobs(training, 1)[0])
    settle_job(scenario)
    queue_request(scenario)
    submit_job(scenario)
    running = submitted_jobs(training, 2)[-1]
    assert running.start == str(tmp_path / "checkpoints" / "1")

    served = scenario.repository.require_current_artifact()
    scenario.artifact_changes.train_from(root_artifact(scenario))
    # The training worker stops the job on the component once it sees the cancelled item.
    assert became_true(lambda: training.statuses[running.job_id].error == "cancelled")
    # Control names the snapshot and imports nothing: the training service imports it for the next job.
    assert training.imported == []
    assert scenario.repository.require_current_artifact() == served
    state = loop_state(scenario)
    # The cancelled job stays until the trainer commits its end as failed; it continues no start.
    assert [(job.job_id, job.cancelled) for job in state.jobs] == [(running.job_id, True)]
    assert state.continuing_job is None
    assert SnapshotStart.from_text(state.start) == SnapshotStart(scenario.repository.start_artifact.revision)
    settle_job(scenario)
    ended = scenario.store.history()[-1].metrics["training_job"]
    assert (ended["job_id"], ended["event"]) == (running.job_id, "failed") and "start changed" in ended["error"]
    queue_request(scenario)
    submit_job(scenario)
    assert submitted_jobs(training, 3)[-1].start == str(training.imported[-1])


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
    assert scenario.trainer.pending_job_data is None and scenario.trainer.has_pending_commit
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
    monkeypatch.setattr(old.trainer, "fail_pending_request", lambda error: True)
    dispatcher.lifecycle.local_workers.fail_request(old, RuntimeError("rollout failed"), None)
    # A record selection that read the instance before the delete wakes its workers after it, without the lock.
    dispatcher.lifecycle.local_workers.wake(old)
    with dispatcher.lifecycle.local_workers.lock:
        assert dispatcher.lifecycle.local_workers.workers == {}
