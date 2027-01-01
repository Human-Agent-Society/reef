"""One trainer per snapshot component: independent workers that meet at the commit boundary."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.component_trainers import (
    HARNESS,
    WEIGHTS,
    ComponentJobs,
    Dispatchers,
    WeightsJobComponent,
    _RecordingTracker,
    _repository,
    _scenario,
    checked_commit,
    commit_submission,
    component_files,
    component_id,
    finish_job,
    stop_workers,
    submit_request,
    train,
    wait_for_job_check,
)
from tests.support.polling import became_true
from tests.support.records import memory_records
from tests.support.request_training import file_request, queue_request, trained_sessions
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime, harness_live_objects
from tests.support.serving import wait_for_serving

from reef.artifact.artifact import Artifact, ArtifactNotFoundError
from reef.artifact.components import ComponentSpec, ScenarioComponents, TextFileTree
from reef.artifact.repository import Repository
from reef.control.api.app import create_app
from reef.control.api.pages.artifact import harness_artifact_page
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_artifacts, harness_manifest
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario, validate_component_trainers
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.workers import training as local_training
from reef.core.components import RECORDS_COMPONENT
from reef.core.requirements import required_by
from reef.core.snapshot import SCENARIO_METADATA_KEY, RootSource, SnapshotRef
from reef.core.training_jobs import JobStatus
from reef.core.work.training import JOBS_QUEUE
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.protocol.base import ReefError
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import (
    CommitHistoryError,
    CommitRecord,
    parse_scenario_metadata,
    scenario_metadata_for,
)
from reef.storage.scenario.samples import consumed_sample_id
from reef.train.component import SnapshotStart
from reef.train.service.job_queue import JobQueueComponent


class HeldCycle:
    """Holds or fails the cycle in which a harness trainer submits a job that the training service accepted.

    ``attempts`` counts those cycles. With ``blocks``, a cycle sets ``submitting`` and waits for ``release``, under the
    scenario's cycle lock. With ``fails``, it then raises ``ValueError("queue away")``: a refusal of the job,
    which fails its request at once.
    """

    def __init__(self) -> None:
        self.blocks = False
        self.fails = False
        self.attempts = 0
        self.submitting = threading.Event()
        self.release = threading.Event()

    def submit(self) -> None:
        self.attempts += 1
        if self.blocks:
            self.submitting.set()
            assert self.release.wait(30)
        if self.fails:
            raise ValueError("queue away")


@pytest.fixture
def held_cycle(monkeypatch: pytest.MonkeyPatch) -> Iterator[HeldCycle]:
    """The ``HeldCycle`` of each harness trainer; its cycles go on at teardown."""
    held = HeldCycle()
    require_checked = JobQueueComponent.require_checked

    def held_require_checked(self: JobQueueComponent, job: TrainingJob) -> None:
        require_checked(self, job)
        if job.component == HARNESS:
            held.submit()

    monkeypatch.setattr(JobQueueComponent, "require_checked", held_require_checked)
    yield held
    held.release.set()


def listed_revisions(scenario: Scenario) -> list[str]:
    """The storage revision of each harness catalog row, oldest first."""
    return [row["artifact_snapshot"].revision for row in reversed(scenario.artifact_catalog.harness_snapshot_rows())]


@pytest.fixture
def dispatchers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Dispatchers]:
    # A trainer's worker polls a job that runs, or that waits for its check, at this interval.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.05)
    opened = Dispatchers(tmp_path)
    yield opened
    opened.close()


def loaded(dispatcher: Dispatcher) -> Scenario:
    """The scenario ``agent``, once its selected artifact serves."""
    scenario = _scenario(dispatcher)
    wait_for_serving(dispatcher, "agent")
    return scenario


def reload_agent(dispatcher: Dispatcher) -> Scenario:
    """Reload the scenario ``agent`` and stop the workers that the load woke: the test makes the commits."""
    rebuilt = dispatcher.lifecycle.registry.reload("agent")
    stop_workers(dispatcher, "agent")
    return rebuilt


def submitted_jobs(training: WeightsJobComponent, count: int) -> list[TrainingJob]:
    """The jobs that ``training`` took, once the training worker gave it ``count`` of them from the jobs queue."""
    assert became_true(lambda: len(training.submitted) == count)
    return training.submitted


def training_components(scenario: Scenario) -> list[str]:
    """The component of each training job that ended, newest first: one per step."""
    return [
        row.get("component", WEIGHTS)
        for row in scenario.snapshot_queries.snapshot_rows(scenario.commit_number)
        if row["operation"] == "training"
        and (row.get("metrics") or {}).get("training_job", {}).get("event") in ("finished", "failed")
    ]


def wait_for_jobs(dispatcher: Dispatcher, training: WeightsJobComponent, count: int) -> list[TrainingJob]:
    """The jobs that ``training`` ran, once the training worker took ``count`` of them from the jobs queue and ended
    their items, as the weights trainer then reads them."""

    def ended() -> bool:
        items = [dispatcher.coordination.work_queue.read(JOBS_QUEUE, job.job_id) for job in training.submitted]
        return len(items) == count and all(item is not None and item.final for item in items)

    assert became_true(ended)
    return training.submitted


def settle_weights_job(scenario: Scenario) -> None:
    """Commit the running weights job's checkpoint decisions and its end, as the weights worker does once the training
    worker reported them in the jobs queue. Then wait until the selected artifact serves."""
    while scenario.trainer_for(WEIGHTS).job_running:
        deadline = time.monotonic() + 10
        while (result := scenario.next_commit(WEIGHTS)) is None:
            assert time.monotonic() < deadline, "the training worker did not report the running job"
            time.sleep(0.02)
        scenario.training_commits.commit(result, component=WEIGHTS)
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())


def component_of(record: CommitRecord) -> str:
    """The component of the training commit ``record``. The weights trainer, the first one of the scenario, owns the
    commits that name no component (``TrainerStores``)."""
    return record.component or WEIGHTS


def submission(scenario: Scenario, component: str) -> CommitRecord:
    """The newest commit of ``scenario`` that submitted a job of ``component``: the one that consumed its request."""
    return next(
        record
        for record in reversed(scenario.store.history())
        if component_of(record) == component and job_event(record) == "submitted"
    )


def drain(dispatcher: Dispatcher, component: str) -> None:
    """Run ``component``'s local cycles until one commits nothing and no job of the component runs or waits for its
    check: the cycles commit its job's submission, checkpoint and end, as the training worker reports them."""
    deadline = time.monotonic() + 10
    while True:
        committed = dispatcher.lifecycle.local_workers.process_step("agent", component)
        scenario = dispatcher.lifecycle.registry.get_optional("agent")
        assert scenario is not None
        trainer = scenario.trainer_for(component)
        if not committed:
            if not trainer.job_running and not trainer.job_check_waits:
                return
            assert time.monotonic() < deadline, "the training worker did not report the job"
            time.sleep(0.01)


def job_event(record: CommitRecord) -> str | None:
    """The training job event a commit records: submitted, checkpoint, finished or failed; None for no job."""
    metrics = record.metrics or {}
    return metrics["training_job"]["event"] if "training_job" in metrics else None


class HeldJobs(WeightsJobComponent):
    """The weights job component whose jobs run until the test finishes them: ``submit`` leaves a job running.

    A job enters ``submitted`` after its status: the test waits on ``submitted`` from another thread and then finishes
    or cancels the job, which a later ``running`` status would undo.
    """

    def submit(self, job: TrainingJob) -> None:
        if job.job_id in self.statuses:
            return
        self.statuses[job.job_id] = JobStatus(job.job_id, "running")
        self.submitted.append(job)

    def finish(self, job: TrainingJob) -> None:
        """End ``job`` with the checkpoint the stub saves for it."""
        self.statuses[job.job_id] = JobStatus(job.job_id, "finished", self.train(job))


def job_events(scenario: Scenario) -> list[str | None]:
    return [job_event(record) for record in scenario.store.history() if component_of(record) == WEIGHTS]


@pytest.mark.integration
def test_a_weights_job_trainer_and_the_harness_trainer_share_one_snapshot_chain(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """The weights trainer commits its job's submission, its checkpoint and its end; the harness commits between them
    on the same chain. Only the submission consumes the job's request and sample, both trainers can train one sample,
    and a reload recovers each trainer from its own commits: the next job starts from the last checkpoint."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    scenario = loaded(dispatcher)
    assert [component_trainer.component for component_trainer in scenario.trainers] == [WEIGHTS, HARNESS]
    assert scenario.trainer_for(HARNESS) is scenario.trainers[1].trainer
    first = submit_request(scenario, WEIGHTS, "t1")
    [job] = wait_for_jobs(dispatcher, training, 1)
    assert trained_sessions(job) == ["t1"]
    second = queue_request(scenario, sets=[{"name": first}], component=HARNESS)
    assert commit_submission(scenario, HARNESS) == second
    finish_job(scenario, HARNESS)
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights seed",
        HARNESS: "harness step 1",
    }
    for _ in range(2):
        wait_for_serving(dispatcher, "agent")
        result = scenario.next_commit(WEIGHTS)
        assert result is not None
        scenario.training_commits.commit(result, component=WEIGHTS)
    assert scenario.next_commit(WEIGHTS) is None
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights job 1",
        HARNESS: "harness step 1",
    }

    records = scenario.store.history()
    assert [(component_of(record), job_event(record)) for record in records] == [
        (WEIGHTS, "submitted"),
        (HARNESS, "submitted"),
        (HARNESS, "checkpoint"),
        (HARNESS, "finished"),
        (WEIGHTS, "checkpoint"),
        (WEIGHTS, "finished"),
    ]
    assert records[0].consumed_ids == {first, consumed_sample_id("t1")}
    assert records[1].consumed_ids == {second, consumed_sample_id("t1")}
    assert all(record.consumed_ids == frozenset() for record in records[2:])
    assert {record.training_job_id for record in records if component_of(record) == WEIGHTS} == {job.job_id}

    reloaded = reload_agent(dispatcher)
    state = JobLoopState.from_dict(reloaded.trainer_for(WEIGHTS).state)
    assert (state.jobs, state.finished_jobs, state.start) == ((), 1, str(tmp_path / "checkpoints" / "1"))
    assert JobLoopState.from_dict(reloaded.trainer_for(HARNESS).state).finished_jobs == 1
    assert commit_submission(reloaded, WEIGHTS) is None and commit_submission(reloaded, HARNESS) is None
    submit_request(reloaded, WEIGHTS)
    assert wait_for_jobs(dispatcher, training, 2)[-1].start == state.start
    train(reloaded, HARNESS)


@pytest.mark.integration
def test_a_weights_job_waits_for_the_harness_cycle_of_its_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatchers: Dispatchers, held_cycle: HeldCycle
) -> None:
    """A scenario runs one step at a time: the weights worker submits nothing while the harness cycle submits its job. Once
    the cycle ends, the worker submits the job and commits its checkpoint and its end."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training)
    with monkeypatch.context() as background:
        # A late wake, such as for the end of the serving start, must not start a worker that submits the harness job
        # before the test holds that cycle.
        background.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
        scenario = loaded(dispatcher)
        for component in (WEIGHTS, HARNESS):
            queue_request(scenario, component=component)
        # The training service checked the harness job, so the cycle that the test holds is the one that submits it.
        wait_for_job_check(scenario, HARNESS)
        held_cycle.blocks = True
        harness = threading.Thread(target=lambda: drain(dispatcher, HARNESS))
        harness.start()
        assert held_cycle.submitting.wait(30)
    dispatcher.lifecycle.local_workers.start("agent", WEIGHTS)
    time.sleep(0.2)
    assert training.submitted == []
    assert scenario.trainer_for(WEIGHTS).pending_request is None
    assert scenario.commit_number == 0
    held_cycle.release.set()
    harness.join(10)
    assert not harness.is_alive()
    assert became_true(lambda: scenario.commit_number == 6)
    events = [(component_of(record), job_event(record)) for record in scenario.store.history()]
    # The harness job was submitted first; the weights job's commits may come between the harness job's own.
    assert events[0] == (HARNESS, "submitted")
    for component in (HARNESS, WEIGHTS):
        assert [event for name, event in events if name == component] == ["submitted", "checkpoint", "finished"]
    assert len(training.submitted) == 1


@pytest.mark.integration
def test_a_reload_leaves_the_harness_cycle_in_flight_its_instance(
    monkeypatch: Any, dispatchers: Dispatchers, held_cycle: HeldCycle
) -> None:
    """A reload rebuilds the scenario at once; the instance a harness cycle works on stays open until the cycle
    ends, and the cycle then looks again on the rebuilt instance instead of failing."""
    dispatcher, _ = dispatchers.open()
    # The test runs each cycle itself; background notifications must not start sibling workers.
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    scenario = loaded(dispatcher)
    queue_request(scenario, component=HARNESS)
    # The training service checked the job, so the cycle that the test holds is the one that submits it.
    wait_for_job_check(scenario, HARNESS)
    held_cycle.blocks = True
    closed_under_the_cycle: list[bool] = []
    close = scenario.close

    def observed_close() -> None:
        closed_under_the_cycle.append(not held_cycle.release.is_set())
        close()

    monkeypatch.setattr(scenario, "close", observed_close)
    outcome: list[bool] = []
    errors: list[BaseException] = []

    def cycle() -> None:
        try:
            outcome.append(dispatcher.lifecycle.local_workers.process_step("agent", HARNESS))
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=cycle)
    worker.start()
    assert held_cycle.submitting.wait(10)
    reloading = threading.Thread(target=lambda: dispatcher.lifecycle.registry.reload("agent"))
    reloading.start()
    reloading.join(5)
    # The reload does not wait for the cycle.
    assert not reloading.is_alive()
    rebuilt = dispatcher.lifecycle.registry.get_optional("agent")
    assert rebuilt is not None and rebuilt is not scenario
    held_cycle.release.set()
    worker.join(10)
    assert not worker.is_alive()
    assert errors == [] and outcome == [True]
    # The original cycle closes its instance only after releasing it.
    assert became_true(lambda: closed_under_the_cycle == [False])
    assert dispatcher.training_status.build()["error"] is None
    # The request that the cycle held trains on the rebuilt instance.
    drain(dispatcher, HARNESS)
    assert training_components(rebuilt) == [HARNESS]


@pytest.mark.integration
def test_a_harness_backlog_is_kept_for_the_next_start_when_the_service_stops(
    tmp_path: Path, dispatchers: Dispatchers, held_cycle: HeldCycle
) -> None:
    """The cycle that a stopping service still runs ends, and commits nothing: no further cycle starts."""
    held_cycle.blocks = True
    # One repository for both starts: the job of the second start trains from a snapshot of the first.
    factory = _repository(tmp_path)
    dispatcher, stopped = dispatchers.open(backend_factory=factory)
    scenario = loaded(dispatcher)
    queue_request(scenario, component=HARNESS)
    queue_request(scenario, component=HARNESS)
    dispatcher.lifecycle.local_workers.start("agent", HARNESS)
    assert held_cycle.submitting.wait(10)
    dispatcher.stop_local_cycles()
    closing = threading.Thread(target=dispatcher.close)
    closing.start()
    held_cycle.release.set()
    closing.join(10)
    assert not closing.is_alive()
    # The training service can still run the job that the cycle submitted. No commit names the job, so the request waits.
    assert held_cycle.attempts == 1 and scenario.commit_number == 0
    # The next start finds both requests and trains them, with no new request to wake the harness.
    held_cycle.blocks = False
    restarted, backends = dispatchers.open(backend_factory=factory)
    # What a restart does for every registration a repository lists (this in-memory one lists none).
    restarted.lifecycle.preload_scenarios(("agent",))
    scenario = _scenario(restarted)
    assert became_true(lambda: training_components(scenario).count(HARNESS) == 2)
    # The restart records a job that the stopped service ran already, and does not run it again.
    assert stopped[HARNESS].prepared + backends[HARNESS].prepared == 2


@pytest.mark.integration
def test_a_failing_local_cycle_shows_its_error_and_fails_its_request(
    dispatchers: Dispatchers, held_cycle: HeldCycle
) -> None:
    """A cycle that fails shows its error in the status and fails the request, which the next cycle ends without a
    job: a failure is never a loop of reloads."""
    held_cycle.fails = True
    dispatcher, backends = dispatchers.open()
    scenario = loaded(dispatcher)
    request = queue_request(scenario, component=HARNESS)
    dispatcher.lifecycle.local_workers.start("agent", HARNESS)
    assert became_true(lambda: dispatcher.training_status.build()["error"] == "agent: ValueError: queue away")
    assert became_true(lambda: _scenario(dispatcher).commit_number == 1)
    [ended] = _scenario(dispatcher).store.history()
    assert (ended.component, ended.consumed_ids) == (HARNESS, {request})
    assert (ended.metrics["skipped"], ended.metrics["error"]) == ("request failed", "ValueError: queue away")
    assert held_cycle.attempts == 1 and backends[HARNESS].prepared == 0


@pytest.mark.integration
def test_a_sibling_waiting_at_the_cycle_lock_looks_again_after_a_reload_under_it(
    tmp_path: Path, monkeypatch: Any, dispatchers: Dispatchers, held_cycle: HeldCycle
) -> None:
    """The failing cycle rebuilds the scenario at once, under the lock; the sibling that read the old instance looks again
    on the new one instead of sleeping with its request unread."""
    weights = ComponentJobs(WEIGHTS, tmp_path / "candidates")
    dispatcher, _ = dispatchers.open(training=weights)
    # Patch before loaded() so background notifications cannot start a worker early, and so the
    # reload after failure does not wake another worker; the test runs each cycle itself.
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    scenario = loaded(dispatcher)
    for component in (WEIGHTS, HARNESS):
        queue_request(scenario, component=component)
    wait_for_job_check(scenario, HARNESS)
    # The harness cycle waits for the test to let it go, then fails.
    away = held_cycle
    away.blocks = away.fails = True
    failures: list[BaseException] = []

    def fail() -> None:
        try:
            dispatcher.lifecycle.local_workers.process_step("agent", HARNESS)
        except ValueError as exc:
            failures.append(exc)

    failing = threading.Thread(target=fail)
    failing.start()
    assert away.submitting.wait(10)
    # The sibling reads the instance, then reaches the cycle lock the failing cycle holds.
    reached = threading.Event()
    cycle_lock = dispatcher.lifecycle.local_workers.cycle_lock
    outcome: list[bool] = []
    sibling = threading.Thread(
        target=lambda: outcome.append(dispatcher.lifecycle.local_workers.process_step("agent", WEIGHTS))
    )

    def observed(name: str):
        lock = cycle_lock(name)
        if threading.current_thread() is sibling:
            reached.set()
        return lock

    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "cycle_lock", observed)
    sibling.start()
    assert reached.wait(10)
    away.release.set()
    failing.join(10)
    sibling.join(10)
    assert [str(error) for error in failures] == ["queue away"]
    rebuilt = dispatcher.lifecycle.registry.get_optional("agent")
    assert rebuilt is not None and rebuilt is not scenario
    assert outcome == [True] and weights.prepared == 0
    # Looking again on the rebuilt instance commits the job of the request that was there all along.
    drain(dispatcher, WEIGHTS)
    assert training_components(rebuilt) == [WEIGHTS]


def declared_live(*, harness: bool) -> LiveObjects:
    """The live objects of a deployment that declares the weights and, with ``harness``, the harness component,
    and trains neither: its scenarios only keep records."""
    return LiveObjects(
        runtime=StubInferenceRuntime(),
        training=DeclaredFacts(),
        harness=DeclaredFacts(ComponentSpec(files=TextFileTree()), name="declared-harness") if harness else None,
    )


@pytest.mark.integration
def test_a_records_only_deployment_can_reopen_a_flat_scenario_without_weights(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    factory = _repository(tmp_path)
    training = DeclaredFacts()
    training.trains_scenario_models = True
    live = LiveObjects(runtime=StubInferenceRuntime(), training=training)
    first, _ = dispatchers.open(live=live, backend_factory=factory)
    assert _scenario(first).snapshot_queries.root_source.empty_weights
    first.close()
    second, _ = dispatchers.open(live=LiveObjects(), backend_factory=factory)
    reopened = _scenario(second)
    assert reopened.components.names == ()
    assert not reopened.missing_weights()


@pytest.mark.integration
def test_a_deployment_serving_fewer_components_than_registered_is_refused(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """A step carries forward only the components the deployment serves; one it does not serve would leave every
    snapshot."""
    factory = _repository(tmp_path)
    first, _ = dispatchers.open(live=declared_live(harness=True), backend_factory=factory)
    assert first.lifecycle.registry.get_or_create("agent") is not None
    first.close()
    second, _ = dispatchers.open(live=declared_live(harness=False), backend_factory=factory)
    with pytest.raises(ReefError, match=r"registered with components \['weights', 'harness'\]"):
        second.lifecycle.registry.get_or_create("agent")


@pytest.mark.integration
def test_a_weights_job_commits_while_the_harness_cycle_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatchers: Dispatchers, held_cycle: HeldCycle
) -> None:
    """The harness cycle fails and the failure shows; the weights job still lands. The next harness
    cycle runs only after ``failed_cycle_delay_seconds``: neither the reload after the failure nor a wake runs it at
    once."""
    monkeypatch.setattr(local_training, "FIRST_RETRY_SECONDS", 3600.0)
    monkeypatch.setattr(local_training, "MAX_RETRY_SECONDS", 3600.0)
    away = held_cycle
    away.fails = True
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training)
    scenario = loaded(dispatcher)
    queue_request(scenario, component=HARNESS)
    file_request(dispatcher, "agent", component=WEIGHTS)
    assert became_true(lambda: dispatcher.training_status.build()["error"] == "agent: ValueError: queue away")
    training.finish(submitted_jobs(training, 1)[0])
    assert became_true(
        lambda: "finished" in [job_event(row) for row in _scenario(dispatcher).store.history()],
        timeout_seconds=15,
    )
    # Without the wait, the next harness cycle ends the failed request while the weights job commits.
    history = _scenario(dispatcher).store.history()
    assert away.attempts == 1 and HARNESS not in [record.component for record in history]


def fail_first_record_of(monkeypatch: pytest.MonkeyPatch, scenario: Scenario, component: str) -> None:
    """Fail the first attempt to store this component's training record, then allow the retry."""
    original = scenario.store.append_commit
    failed = False

    def append(*, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        nonlocal failed
        if commit.operation == "training" and component_of(commit) == component and not failed:
            failed = True
            raise OSError("transient store write error")
        return original(expected_commit_number=expected_commit_number, commit=commit)

    monkeypatch.setattr(scenario.store, "append_commit", append)


@pytest.mark.integration
@pytest.mark.parametrize(("failing", "sibling"), [(HARNESS, WEIGHTS), (WEIGHTS, HARNESS)])
def test_a_commit_that_fails_leaves_its_request_to_the_trainer_after_a_commit_of_the_other(
    monkeypatch: pytest.MonkeyPatch, dispatchers: Dispatchers, failing: str, sibling: str
) -> None:
    """A trainer acknowledges its request before its record is durable. When that commit fails, the scenario reloads
    at once, and a job of the other trainer that commits after it leaves the request queued: the rebuilt trainer trains
    the request once."""
    dispatcher, backends = dispatchers.open()
    # Recovery reloads wake workers; this test drives each cycle explicitly.
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    scenario = loaded(dispatcher)
    request = queue_request(scenario, "t1", component=failing)
    fail_first_record_of(monkeypatch, scenario, failing)
    with pytest.raises(OSError, match="transient store write error"):
        drain(dispatcher, failing)
    rebuilt = dispatcher.lifecycle.registry.get_optional("agent")
    assert rebuilt is not None and rebuilt is not scenario
    other = train(rebuilt, sibling)
    drain(dispatcher, failing)
    current = dispatcher.lifecycle.registry.get_optional("agent")
    assert current is not None
    assert submission(current, failing).consumed_ids == {request, consumed_sample_id("t1")}
    assert submission(current, sibling).consumed_ids == {other, consumed_sample_id(f"trajectory-{other}")}
    assert training_components(current) == [failing, sibling] and backends[failing].prepared == 1


@pytest.mark.integration
def test_an_activation_of_the_creation_after_a_rejected_first_step(dispatchers: Dispatchers) -> None:
    """A rejected step records the creation without a checkpoint; the creation still has its own bytes."""
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    creation = scenario.repository.require_current_artifact().revision
    backends[HARNESS].reject_next = True
    for _ in range(2):
        train(scenario, HARNESS)
    assert scenario.repository.require_current_artifact().revision != creation
    assert (
        next(
            row
            for row in scenario.snapshot_queries.snapshot_rows(scenario.commit_number)
            if row["operation"] == "creation"
        )["restorable"]
        is True
    )
    scenario.artifact_changes.activate(
        component_id(scenario, scenario.repository.start_artifact.revision, HARNESS), HARNESS
    )
    assert component_files(scenario, scenario.repository.require_current_artifact())[HARNESS] == "harness seed"


@pytest.mark.integration
def test_a_job_submitted_on_an_instance_reloaded_under_it_is_the_same_job_on_the_new_instance(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """The old instance's submission is never committed. The rebuilt trainer takes the same request, whose job has
    the same ID, so the component runs it once and the new instance commits it."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    old = loaded(dispatcher)
    request = queue_request(old, component=WEIGHTS)
    assert checked_commit(old, WEIGHTS) is not None
    [job] = submitted_jobs(training, 1)
    new = reload_agent(dispatcher)
    assert new is not old
    assert new.store.history() == ()
    assert commit_submission(new, WEIGHTS) == request
    assert training.submitted == [job]
    assert new.store.history()[-1].training_job_id == job.job_id


@pytest.mark.integration
def test_an_empty_weights_start_keeps_the_harness_seed(
    tmp_path: Path, dispatchers: Dispatchers, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = ComponentJobs(WEIGHTS, tmp_path / "candidates", seeded=False)
    weights.facts.trains_scenario_models = True
    dispatcher, _ = dispatchers.open(hold_local_cycles=True, training=weights)
    scenario = _scenario(dispatcher)
    status = scenario.artifact_status()
    assert status[WEIGHTS] == {"active": None, "training_start": None}
    harness = status[HARNESS]["active"]
    assert harness and status[HARNESS]["training_start"] == harness
    assert scenario.active_artifact_ids() == {HARNESS: harness}
    assert JobLoopState.from_dict(scenario.trainer_for(HARNESS).state).start is not None
    assert JobLoopState.from_dict(scenario.trainer_for(WEIGHTS).state).start is None

    def activate(component: str) -> str:
        tree = tmp_path / component
        tree.mkdir()
        (tree / f"{component}.txt").write_text("edited")
        selected = dispatcher.artifacts.publish_import(
            scenario.name, Artifact.local(tree), component, source={"uri": tree.as_uri(), "version": ""}
        )
        scenario.artifact_changes.activate(selected.artifact_id, component)
        return selected.artifact_id

    updated = activate(HARNESS)
    assert scenario.active_artifact_ids() == {HARNESS: updated}
    empty_commit = scenario.commit_number
    with pytest.raises(ReefError, match="select weights"):
        dispatcher.serving.set_served(scenario.name, {updated: 100}, HARNESS)
    scenario.set_serves(True)
    assert not scenario.serves
    model = activate(WEIGHTS)
    # A failed manifest read after load cannot turn real weights back into the empty root.
    queries = scenario.snapshot_queries
    monkeypatch.setattr(queries, "creation_components", lambda commit_number: None)
    assert scenario.serves
    assert scenario.active_artifact_ids() == {HARNESS: updated, WEIGHTS: model}
    with pytest.raises(ValueError, match="no weights to restore"):
        scenario.artifact_changes.restore(empty_commit)
    assert scenario.artifact_changes.restore(scenario.commit_number) == {HARNESS: updated, WEIGHTS: model}


@pytest.mark.integration
def test_a_registration_starts_an_unseeded_component_empty(tmp_path: Path, dispatchers: Dispatchers) -> None:
    """A default start that seeds only the harness starts the weights component empty; it fills at its first step."""
    unseeded = ComponentJobs(WEIGHTS, tmp_path / "candidates", seeded=False)
    dispatcher, _ = dispatchers.open(hold_local_cycles=True, backends={WEIGHTS: unseeded})
    scenario = loaded(dispatcher)
    base = scenario.repository.materialize(scenario.repository.require_current_artifact())
    assert base.components is not None and base.components.names == (WEIGHTS, HARNESS)
    assert TextFileTree().read_files(base.component(WEIGHTS)) is None
    train(scenario, WEIGHTS)
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights step 1",
        HARNESS: "harness seed",
    }


@pytest.mark.integration
def test_recovery_refuses_a_registration_without_a_component_manifest(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """A scenario registered by a deployment serving one component is not read as a composed one."""
    backend_factory = _repository(tmp_path)
    backend = backend_factory("agent")
    (tmp_path / "flat-root").mkdir()
    # Registration as a deployment serving one component writes it: no component manifest.
    backend.register(
        Artifact.local(tmp_path / "flat-root"),
        metadata={SCENARIO_METADATA_KEY: scenario_metadata_for(name="agent", source=RootSource("default"))},
    )
    dispatcher, _ = dispatchers.open(backend_factory=backend_factory)
    with pytest.raises(ReefError, match="registered without a component manifest"):
        dispatcher.lifecycle.registry.get_or_create("agent")


@pytest.mark.integration
def test_each_components_step_reaches_the_tracker_under_its_name(dispatchers: Dispatchers) -> None:
    """The event the dispatcher records for a step names the trainer that made it."""
    tracker = _RecordingTracker()
    dispatcher, _ = dispatchers.open(experiment_tracker=tracker, hold_local_cycles=True)
    scenario = loaded(dispatcher)
    train(scenario, HARNESS)
    train(scenario, WEIGHTS)
    dispatcher.lifecycle.registry.experiment_reports.flush()
    # Each job's submission, checkpoint and end is one event, named by its trainer's component and training component.
    # The weights trainer owns the commits without a component name.
    assert [event.context.component for event in tracker.events] == [HARNESS] * 3 + [None] * 3
    assert [event.context.backend for event in tracker.events] == [HARNESS] * 3 + [WEIGHTS] * 3
    assert [event.context.commit_number for event in tracker.events] == [1, 2, 3, 4, 5, 6]
    assert [row.get("component") for row in scenario.snapshot_queries.snapshot_rows(scenario.commit_number)] == [
        None
    ] * 3 + [HARNESS] * 3 + [None]


@pytest.mark.integration
def test_the_harness_catalog_is_one_lineage_of_trees(dispatchers: Dispatchers) -> None:
    """A rejected step, an unlisted weights step and an activation never break the chain or list a new row."""
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    creation = scenario.repository.require_current_artifact().revision
    requires = {"training_request": {"id": "r1", "requires": [{"name": "TOKEN", "kind": "env"}]}}
    train(scenario, HARNESS, checkpoint_metrics=requires)
    h1 = scenario.repository.require_current_artifact().revision
    train(scenario, WEIGHTS)
    w1 = scenario.repository.require_current_artifact().revision
    # The weights step carried the tree forward: clients see no new head, and the catalog lists no new row.
    assert w1 != h1
    manifest = harness_manifest(dispatcher, "agent")
    assert manifest["artifact_id"] == component_id(scenario, h1, HARNESS)
    assert manifest["files"] == {"harness.txt": "harness step 1"}
    assert [
        (row["operation"], row["artifact_id"], row["active"])
        for row in harness_artifacts(dispatcher, "agent")["artifacts"]
    ] == [
        ("creation", component_id(scenario, creation, HARNESS), False),
        ("training", component_id(scenario, h1, HARNESS), True),
    ]

    # A rejected harness step is listed for its page, but it published nothing and names no head.
    backends[HARNESS].reject_next = True
    train(scenario, HARNESS)
    assert not any(record.made_artifact for record in scenario.store.history()[-2:])
    assert scenario.repository.require_current_artifact().revision == w1
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, h1, HARNESS)
    catalog = harness_artifacts(dispatcher, "agent")["artifacts"]
    # The rejected row is named by the listed snapshot it ran on, so a client's poll agrees with the head;
    # like a flat scenario's rejected row, it lists the head's parent, not itself.
    assert listed_revisions(scenario) == [creation, h1, h1]
    assert catalog[-1]["metrics"]["selected"] is False
    assert "ran on" in harness_artifact_page(dispatcher, "agent", 2).lower()
    assert harness_manifest(dispatcher, "agent", form="source")["artifact_id"] == component_id(scenario, h1, HARNESS)

    # The next harness artifact descends from h1 in the listed chain; the weights artifact it was published
    # on stays under another name, and the requires chain walks the listed rows.
    train(scenario, WEIGHTS)
    train(scenario, HARNESS)
    h2 = scenario.repository.require_current_artifact().revision
    catalog = harness_artifacts(dispatcher, "agent")["artifacts"]
    assert listed_revisions(scenario) == [creation, h1, h1, h2]
    assert required_by(catalog, component_id(scenario, h2, HARNESS)) == [{"name": "TOKEN", "kind": "env"}]
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, h2, HARNESS)
    page = harness_artifact_page(dispatcher, "agent", 3)
    assert component_id(scenario, h2, HARNESS) in page
    assert h2 not in page

    # Activating h1's harness serves h1's tree again on the weights served now: the activation publishes that
    # combination, which the catalog does not list, and the head is the listed snapshot h1.
    scenario.artifact_changes.activate(component_id(scenario, h1, HARNESS), HARNESS)
    activated_view = scenario.repository.require_current_artifact().revision
    assert activated_view not in (h1, h2)
    catalog = harness_artifacts(dispatcher, "agent")["artifacts"]
    assert listed_revisions(scenario) == [creation, h1, h1, h2]
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, h1, HARNESS)
    assert required_by(catalog, component_id(scenario, h1, HARNESS)) == [{"name": "TOKEN", "kind": "env"}]

    # Weights that waited for a person are activated as weights: the served tree stays, so the head stays a listed
    # snapshot and names no weights artifact or combination.
    scenario.set_activation_rule(NeverActivate())
    train(scenario, WEIGHTS)
    scenario.set_activation_rule(AlwaysActivate())
    checkpoint = next(record for record in reversed(scenario.store.history()) if record.made_artifact)
    assert checkpoint.activated is False
    held = checkpoint.snapshot.revision
    train(scenario, HARNESS)
    h3 = scenario.repository.require_current_artifact().revision
    scenario.artifact_changes.activate(component_id(scenario, held, WEIGHTS), WEIGHTS)
    assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights step 3"
    catalog = harness_artifacts(dispatcher, "agent")["artifacts"]
    assert listed_revisions(scenario) == [creation, h1, h1, h2, h3]
    assert harness_manifest(dispatcher, "agent", form="source")["artifact_id"] == component_id(scenario, h3, HARNESS)
    assert required_by(catalog, component_id(scenario, h3, HARNESS)) == [{"name": "TOKEN", "kind": "env"}]


@pytest.mark.integration
def test_a_training_step_carries_the_active_artifact_and_keeps_an_activated_component(
    dispatchers: Dispatchers,
) -> None:
    """After an older weights artifact is activated, a harness step carries the active weights, not the chain tip's."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    train(scenario, WEIGHTS)
    assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights step 1"
    scenario.artifact_changes.activate(
        component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
    )
    wait_for_serving(dispatcher, "agent")
    train(scenario, HARNESS)
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights seed",
        HARNESS: "harness step 1",
    }
    active = {row["component"]: row["artifact_id"] for row in scenario.artifact_catalog.artifacts() if row["active"]}
    assert active == {
        WEIGHTS: component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS),
        HARNESS: component_id(scenario, scenario.repository.require_current_artifact().revision, HARNESS),
    }


@pytest.mark.integration
def test_the_harness_catalog_marks_one_active_row_and_a_client_activates_a_row(
    dispatchers: Dispatchers,
) -> None:
    """Each catalog row names its harness artifact; exactly one row is active, and posting a row's artifact_id and
    component as the ``served`` mapping of the update route makes that row the active one."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    train(scenario, HARNESS)
    train(scenario, WEIGHTS)
    train(scenario, HARNESS)
    headers = {"x-reef-scenario": "agent"}

    async def run() -> None:
        client = TestClient(TestServer(create_app(dispatcher)))
        await client.start_server()
        try:
            rows = (await (await client.get("/reef/harness/artifacts", headers=headers)).json())["artifacts"]
            assert [row["active"] for row in rows] == [False, False, True]
            assert all(row["component"] == HARNESS and row["activated"] for row in rows)
            first = rows[1]
            body = {"served": {first["artifact_id"]: 100}, "component": first["component"]}
            before = (await (await client.get("/reef/scenarios/agent/settings")).json())["served"]
            assert before[HARNESS] == {rows[2]["artifact_id"]: 100} and set(before) == {HARNESS, WEIGHTS}
            # A scenario of two components needs the component, and the artifact must be one of that component.
            unnamed = await client.post("/reef/scenarios/agent/update", json={"served": body["served"]})
            assert unnamed.status == 400 and "name the component" in await unnamed.text()
            other = await client.post("/reef/scenarios/agent/update", json={**body, "component": WEIGHTS})
            assert other.status == 404
            assert (await (await client.get("/reef/scenarios/agent/settings")).json())["served"] == before
            answer = await client.post("/reef/scenarios/agent/update", json=body)
            assert answer.status == 200, await answer.text()
            assert (await answer.json())["served"] == {first["artifact_id"]: 100}
            rows = (await (await client.get("/reef/harness/artifacts", headers=headers)).json())["artifacts"]
            assert [row["artifact_id"] for row in rows if row["active"]] == [first["artifact_id"]]
            after = (await (await client.get("/reef/scenarios/agent/settings")).json())["served"]
            assert after == {**before, HARNESS: {first["artifact_id"]: 100}}
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.integration
def test_a_creation_manifest_read_that_failed_is_asked_again(monkeypatch: Any, dispatchers: Dispatchers) -> None:
    """One failed read of the creation artifact must not hide the creation's manifest for the process lifetime."""
    dispatcher, _ = dispatchers.open()
    scenario = _scenario(dispatcher)
    wait_for_serving(dispatcher, "agent")
    # The serving of the weights read the creation's manifest; the test reads it as a process that has not.
    scenario.snapshot_queries.creation_components_read = False
    original = Repository.snapshot
    calls = {"failed": 0}

    reader = threading.current_thread()

    def fail_once(self: Repository, ref: SnapshotRef) -> Artifact:
        # The serving worker reads snapshots too; only the test's own read of the manifest fails.
        if calls["failed"] == 0 and threading.current_thread() is reader:
            calls["failed"] += 1
            raise ArtifactNotFoundError("the remote is away")
        return original(self, ref)

    monkeypatch.setattr(Repository, "snapshot", fail_once)
    assert scenario.snapshot_queries.creation_components(0) is None
    # Not asked again at the same step (a page polls every few seconds; a remote read is a fetch)...
    assert scenario.snapshot_queries.creation_components(0) is None
    assert calls["failed"] == 1
    # ...but asked again after the next commit.
    components = scenario.snapshot_queries.creation_components(1)
    assert components is not None and set(components) == {WEIGHTS, HARNESS}
    assert calls["failed"] == 1
    assert scenario.snapshot_queries.creation_components(0) is not None


@pytest.mark.integration
def test_an_activation_of_weights_held_at_step_one_is_no_harness_artifact(dispatchers: Dispatchers) -> None:
    """The creation artifact has no record; its manifest still says the activated tree did not change."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    scenario.set_activation_rule(NeverActivate())
    creation = scenario.repository.require_current_artifact().revision
    train(scenario, WEIGHTS)
    # The rule never activates, so the job made an artifact that does not serve.
    checkpoint = next(record for record in reversed(scenario.store.history()) if record.made_artifact)
    assert checkpoint.activated is False
    held = checkpoint.snapshot.revision
    scenario.artifact_changes.activate(component_id(scenario, held, WEIGHTS), WEIGHTS)
    assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights step 1"
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, creation, HARNESS)
    assert listed_revisions(scenario) == [creation]


@pytest.mark.integration
def test_an_activation_under_the_same_tree_is_no_new_harness_head(dispatchers: Dispatchers) -> None:
    """An activation that changes only the weights names the same harness artifact; none adds a row."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    base = scenario.repository.require_current_artifact().revision
    train(scenario, HARNESS)
    harness_snapshot = scenario.repository.require_current_artifact().revision
    train(scenario, WEIGHTS)
    first_weights = scenario.repository.require_current_artifact().revision
    train(scenario, WEIGHTS)

    # Back to the first weights under the same tree: nothing to pull.
    scenario.artifact_changes.activate(component_id(scenario, first_weights, WEIGHTS), WEIGHTS)
    assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights step 1"
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, harness_snapshot, HARNESS)
    assert listed_revisions(scenario) == [base, harness_snapshot]

    # Back to the root's harness: the seed tree is served again, named by the root snapshot.
    scenario.artifact_changes.activate(
        component_id(scenario, scenario.repository.start_artifact.revision, HARNESS), HARNESS
    )
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, base, HARNESS)
    assert harness_manifest(dispatcher, "agent")["files"] == {"harness.txt": "harness seed"}
    assert listed_revisions(scenario) == [base, harness_snapshot]


@pytest.mark.integration
def test_adopted_checkpoint_is_attributed_to_the_trainer_that_made_it(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """A checkpoint read back from the artifact head names its component, so a lost commit history resets no trainer."""
    backend_factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(
        records_dir=tmp_path / "records-1", backend_factory=backend_factory, hold_local_cycles=True
    )
    scenario = loaded(dispatcher)
    train(scenario, HARNESS)
    head = scenario.repository.materialize(scenario.repository.require_current_artifact())
    checkpoint = head.metadata[SCENARIO_METADATA_KEY]
    assert isinstance(checkpoint, Mapping)
    assert checkpoint["component"] == HARNESS
    _, _, _, adopted = parse_scenario_metadata(checkpoint, checkpoint_head=head.ref)
    assert adopted is not None and adopted.component == HARNESS
    dispatcher.close()

    # The record store is gone; the checkpoint is adopted from the head and belongs to the harness trainer.
    recovered, _ = dispatchers.open(records_dir=tmp_path / "records-2", backend_factory=backend_factory)
    scenario = recovered.lifecycle.registry.get_or_create("agent")
    # The checkpoint restores the running job; its worker must commit the end before inspecting final state.
    assert became_true(lambda: scenario.commit_number == 3)
    harness = JobLoopState.from_dict(scenario.trainer_for(HARNESS).state)
    assert harness.finished_jobs == 1 and harness.jobs == ()
    assert JobLoopState.from_dict(scenario.trainer_for(WEIGHTS).state).finished_jobs == 0
    training = [record for record in scenario.store.history() if record.operation == "training"]
    last = training[-1]
    assert last is not None and last.commit_number == 3 and last.component == HARNESS
    assert all(record.component != WEIGHTS for record in training)


@pytest.mark.integration
def test_a_lone_trainer_names_no_component_on_record(tmp_path: Path, dispatchers: Dispatchers) -> None:
    """A scenario of one trainer writes what it wrote before components: its commit record and the checkpoint's
    scenario metadata name no component."""
    live = harness_live_objects(ComponentJobs(HARNESS, tmp_path / "candidates"))
    dispatcher, _ = dispatchers.open(live=live, hold_local_cycles=True)
    scenario = _scenario(dispatcher)
    train(scenario, HARNESS)
    record = scenario.store.history()[-1]
    assert (record.component, record.components) == (None, None)
    checkpoint = scenario.repository.materialize(scenario.repository.require_current_artifact()).metadata[
        SCENARIO_METADATA_KEY
    ]
    assert isinstance(checkpoint, Mapping)
    assert "component" not in checkpoint


@pytest.mark.property
def test_commit_record_carries_its_component() -> None:
    record = CommitRecord(
        scenario="agent",
        commit_number=3,
        snapshot=SnapshotRef("r3", "r2"),
        checkpoint=True,
        algorithm_state={"steps": 1},
        high_water_sequence=2,
        high_water_offset=2,
        component=HARNESS,
    )
    start = CommitRecord(
        scenario="agent",
        commit_number=4,
        snapshot=SnapshotRef("r1", None),
        checkpoint=False,
        algorithm_state=None,
        high_water_sequence=0,
        high_water_offset=0,
        operation="train_from",
        component=HARNESS,
    )
    for component in (HARNESS, "weights", None):
        for entry in (record, start):
            tagged = replace(entry, component=component)
            encoded = tagged.to_dict()
            assert ("component" in encoded) == (component is not None)
            assert encoded.get("component") == component
            assert CommitRecord.from_dict(encoded) == tagged
            assert "component" not in CommitRecord.from_dict({**encoded, "component": None}).to_dict()
    with pytest.raises(CommitHistoryError, match="operation 'activate' names a component"):
        replace(start, operation="activate")


@pytest.mark.integration
def test_component_trainers_must_match_the_components() -> None:
    def trainer() -> Trainer:
        return Trainer.build("agent", memory_records("agent"))

    flat = ScenarioComponents(components={HARNESS: ComponentSpec(files=TextFileTree())})
    composed = ScenarioComponents(components={WEIGHTS: ComponentSpec(), HARNESS: ComponentSpec(files=TextFileTree())})
    harness_only = (ComponentTrainer(HARNESS, trainer()),)
    assert validate_component_trainers(harness_only, flat) == harness_only
    assert validate_component_trainers(harness_only, composed) == harness_only
    named = (ComponentTrainer(WEIGHTS, trainer()), ComponentTrainer(HARNESS, trainer()))
    assert validate_component_trainers(named, composed) == named
    records_only = (ComponentTrainer(RECORDS_COMPONENT, trainer()),)
    assert validate_component_trainers(records_only, ScenarioComponents()) == records_only
    with pytest.raises(ReefError, match="serving no component"):
        validate_component_trainers(harness_only, ScenarioComponents())
    with pytest.raises(ValueError, match="non-empty"):
        ComponentTrainer("", trainer())
    with pytest.raises(ReefError, match="does not serve"):
        validate_component_trainers((ComponentTrainer("config", trainer()),), composed)
    with pytest.raises(ReefError, match="distinct"):
        validate_component_trainers(
            (ComponentTrainer(HARNESS, trainer()), ComponentTrainer(HARNESS, trainer())), composed
        )


@pytest.mark.integration
def test_dispatcher_runs_the_weights_jobs_and_the_harness_on_their_own_workers(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """Each trainer has its worker: the weights worker submits a job per request and commits its checkpoint and end,
    and each job starts from the checkpoint of the job before it."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    scenario = loaded(dispatcher)
    for component in (WEIGHTS, HARNESS, WEIGHTS, HARNESS):
        queue_request(scenario, component=component)
    dispatcher.open_local_cycles()

    def both_trained_twice() -> bool:
        ended = training_components(_scenario(dispatcher))
        return ended.count(WEIGHTS) == ended.count(HARNESS) == 2

    assert became_true(both_trained_twice, timeout_seconds=20), "both component workers did not train twice"
    current = _scenario(dispatcher)
    assert component_files(current, current.repository.require_current_artifact()) == {
        WEIGHTS: "weights job 2",
        HARNESS: "harness step 2",
    }
    first, second = training.submitted
    assert second.start == training.statuses[first.job_id].checkpoints[-1].path
    assert dispatcher.training_status.build()["error"] is None


@pytest.mark.integration
def test_a_restart_polls_the_running_weights_job_and_commits_its_checkpoint(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """The running job is in the weights trainer's committed state, also after the harness moved the commit number.
    The restarted trainer polls that job instead of taking its request again, and commits the checkpoint that the
    job saved meanwhile."""
    training = HeldJobs(tmp_path / "checkpoints")
    factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True, backend_factory=factory)
    scenario = loaded(dispatcher)
    submit_request(scenario, WEIGHTS)
    [job] = submitted_jobs(training, 1)
    assert scenario.next_commit(WEIGHTS) is None
    train(scenario, HARNESS)
    queue_request(scenario, "t2", component=WEIGHTS)
    dispatcher.close()

    training.finish(job)
    restarted, _ = dispatchers.open(training=training, backend_factory=factory)
    # What a restart does for every registration a repository lists: the load wakes the weights worker.
    restarted.lifecycle.preload_scenarios(("agent",))
    scenario = _scenario(restarted)
    assert became_true(lambda: job_events(scenario)[:3] == ["submitted", "checkpoint", "finished"])
    assert training.submitted[0] == job
    # The next request's job starts from the checkpoint.
    second = submitted_jobs(training, 2)[1]
    assert trained_sessions(second) == ["t2"]
    assert second.start == str(tmp_path / "checkpoints" / "1")


@pytest.mark.integration
def test_a_weights_start_cancels_the_running_job_and_moves_the_next_jobs_start(
    tmp_path: Path, dispatchers: Dispatchers
) -> None:
    """A new start imports the snapshot into the training component and cancels the running job. The next job
    starts from the imported snapshot, not from the last checkpoint, and serving does not change."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    scenario = loaded(dispatcher)
    submit_request(scenario, WEIGHTS)
    training.finish(submitted_jobs(training, 1)[0])
    settle_weights_job(scenario)
    submit_request(scenario, WEIGHTS)
    running = submitted_jobs(training, 2)[-1]
    assert running.start == str(tmp_path / "checkpoints" / "1")

    served = scenario.repository.require_current_artifact()
    scenario.artifact_changes.train_from(
        component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
    )
    # The training worker stops the job on the component once it sees the cancelled item.
    assert became_true(lambda: training.statuses[running.job_id].error == "cancelled")
    # Control names the snapshot and imports nothing: the training service imports it for the next job.
    assert training.imported == []
    assert scenario.repository.require_current_artifact() == served
    assert component_files(scenario, served)[WEIGHTS] == "weights job 1"
    # The harness trainer's start is its own: it does not move.
    assert component_of(scenario.store.history()[-1]) == WEIGHTS
    state = JobLoopState.from_dict(scenario.trainer_for(WEIGHTS).state)
    # The cancelled job stays until the trainer commits its end as failed; it continues no start.
    assert [(job.job_id, job.cancelled) for job in state.jobs] == [(running.job_id, True)]
    assert state.continuing_job is None
    assert SnapshotStart.from_text(state.start) == SnapshotStart(scenario.repository.start_artifact.revision)
    settle_weights_job(scenario)
    ended = scenario.store.history()[-1].metrics["training_job"]
    assert (ended["job_id"], ended["event"]) == (running.job_id, "failed") and "start changed" in ended["error"]
    submit_request(scenario, WEIGHTS)
    assert submitted_jobs(training, 3)[-1].start == str(training.imported[-1])
