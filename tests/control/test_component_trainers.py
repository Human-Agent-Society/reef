"""One trainer per snapshot component: independent workers that meet at the commit boundary."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Hashable, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Self

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from tests.support.component_trainers import (
    HARNESS,
    MAX_ARTIFACT_LAG,
    WEIGHTS,
    ComponentJobs,
    JudgedAtOnce,
    WeightsJobComponent,
    WeightsRecipe,
    _append_records,
    _dispatcher,
    _RecordingTracker,
    _records,
    _repository,
    _scenario,
    checked_commit,
    component_files,
    component_id,
    component_stages,
    finish_job,
    harness_recipe,
    stop_workers,
    two_trainer_recipe,
    wait_for_job_check,
)
from tests.support.polling import became_true
from tests.support.record_stages import JudgedTurns
from tests.support.records import memory_records, report
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime, harness_live_objects, job_sized_stages
from tests.support.samples_service import make_samples, without_samples_worker
from tests.support.serving import wait_for_serving
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples
from tests.support.trajectories import policy_trajectory

from reef.artifact.artifact import Artifact, ArtifactNotFoundError
from reef.artifact.components import ComponentSpec, ScenarioComponents, TextFileTree
from reef.artifact.repository import Repository
from reef.control.api.app import create_app
from reef.control.api.pages.artifact import harness_artifact_page
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_artifacts, harness_manifest
from reef.control.recipe.base import Recipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.live_objects import DeploymentChecks, LiveObjects
from reef.control.scenario.scenario import Scenario, validate_component_trainers
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.components import RECORDS_COMPONENT
from reef.core.requirements import required_by
from reef.core.snapshot import SCENARIO_METADATA_KEY, RootSource, SnapshotRef
from reef.core.training_jobs import JobStatus
from reef.core.work.samples import SAMPLES_QUEUE
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE
from reef.execution.jobs import SupportsReceipt
from reef.execution.listener import bind_listener
from reef.execution.workers import SERVICE_NAMES
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.reports import GroupDecision, ReportContext, ReportGrouping, ReportSamples
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import (
    CommitHistoryError,
    CommitRecord,
    parse_scenario_metadata,
    scenario_metadata_for,
)
from reef.storage.scenario.samples import consumed_sample_id, record_samples_set, stage_item_id
from reef.train.component import SnapshotStart
from reef.train.jobs.traces import TraceJobData
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR, job_records_content
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker


class _HeldJobData(ThresholdJobData):
    """Batches like ``ThresholdJobData``, and holds or fails the trainer's cycle that prepares a job.

    ``job_parameters`` runs in the trainer's cycle, under the scenario's cycle lock, when the recipe plans the job
    whose data the trainer reserves. It counts its calls in ``attempts``. With ``blocks``, it sets ``evaluating`` and waits for ``release``, as a step of minutes would.
    With ``fails``, it then raises ``RuntimeError("proposer away")``, so the cycle fails. The ``held_cycle`` fixture
    resets the class attributes and sets ``release`` at teardown.
    """

    blocks = False
    fails = False
    attempts = 0
    evaluating = threading.Event()
    release = threading.Event()

    def job_parameters(self, data: JobData, evaluation_tasks: tuple[str, ...]) -> Mapping[str, Any]:
        held = type(self)
        held.attempts += 1
        if held.blocks:
            held.evaluating.set()
            assert held.release.wait(30)
        if held.fails:
            raise RuntimeError("proposer away")
        return super().job_parameters(data, evaluation_tasks)


@pytest.fixture
def held_cycle() -> Iterator[type[_HeldJobData]]:
    """``_HeldJobData`` with its class attributes as new, for one test."""
    _HeldJobData.blocks = False
    _HeldJobData.fails = False
    _HeldJobData.attempts = 0
    _HeldJobData.evaluating = threading.Event()
    _HeldJobData.release = threading.Event()
    yield _HeldJobData
    _HeldJobData.release.set()


def held_recipe(component: str) -> CompositeRecipe:
    """The two trainer recipe whose ``component`` trainer builds its job data with ``_HeldJobData``."""
    stages = component_stages(jobs=_HeldJobData)
    if component == WEIGHTS:
        return two_trainer_recipe(weights=WeightsRecipe(pipeline_stages=stages))
    return two_trainer_recipe(harness=harness_recipe(stages))


def listed_revisions(scenario: Scenario) -> list[str]:
    """The storage revision of each harness catalog row, oldest first."""
    return [row["artifact_snapshot"].revision for row in reversed(scenario.artifact_catalog.harness_snapshot_rows())]


agent_report = partial(report, scenario="agent", score=0.5)


class _Dispatchers:
    """Opens a test's dispatchers over its directory and closes each at teardown, letting held backends go first."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.opened: list[tuple[Dispatcher, Mapping[str, ComponentJobs]]] = []

    def open(self, **options: Any) -> tuple[Dispatcher, dict[str, ComponentJobs]]:
        """``_dispatcher`` over the test's directory, closed at teardown."""
        dispatcher, backends = _dispatcher(self.tmp_path, **options)
        self.opened.append((dispatcher, backends))
        return dispatcher, backends

    def close(self) -> None:
        for dispatcher, backends in reversed(self.opened):
            for backend in backends.values():
                if isinstance(backend, ComponentJobs):
                    backend.unblock()
            dispatcher.close()


@pytest.fixture
def dispatchers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Dispatchers]:
    # A trainer's worker polls a job that runs, or that waits for its check, at this interval.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.05)
    opened = _Dispatchers(tmp_path)
    yield opened
    opened.close()


def settle_samples(dispatcher: Dispatcher, name: str = "agent") -> None:
    """Wait until the samples worker ended every record selection of scenario ``name``, such as the one that a load
    asks for. A selection wakes the trainers' workers, so stop them again: the test, not a worker, decides when a
    trainer prepares."""
    assert became_true(
        lambda: all(item.final for item in dispatcher.coordination.work_queue.items(SAMPLES_QUEUE, scenario=name))
    )
    stop_workers(dispatcher, name)


def loaded(dispatcher: Dispatcher, *steps: int) -> Scenario:
    """Load the scenario and wait for its serving and sample selections before the test prepares training."""
    scenario = _scenario(dispatcher)
    if scenario.runtime is not None and scenario.runtime.serves_requests:
        wait_for_serving(dispatcher, "agent")
    settle_samples(dispatcher)
    _append_records(scenario, *steps)
    make_samples(scenario)
    return scenario


def reload_agent(dispatcher: Dispatcher) -> Scenario:
    """Reload scenario ``agent``, once the samples worker ended the selection that the load asked for."""
    rebuilt = dispatcher.lifecycle.registry.reload("agent")
    settle_samples(dispatcher)
    return rebuilt


def submitted_jobs(training: WeightsJobComponent, count: int) -> list[TrainingJob]:
    """The jobs that ``training`` took, once the training worker gave it ``count`` of them from the jobs queue."""
    assert became_true(lambda: len(training.submitted) == count)
    return training.submitted


def training_components(scenario: Scenario) -> list[str]:
    """The component of each training job that ended, newest first: one per step."""
    return [
        row["component"]
        for row in scenario.snapshot_queries.snapshot_rows(scenario.commit_number)
        if row["operation"] == "training"
        and (row.get("metrics") or {}).get("training_job", {}).get("event") in ("finished", "failed")
    ]


def append_commit(
    scenario: Scenario,
    component: str,
    *,
    checkpoint_metrics: Mapping[str, Any] | None = None,
    make: bool = True,
) -> list[tuple[str, ...]] | None:
    """Make the samples of the new records, as the samples worker does, then commit ``component``'s next job: its
    submission, and for a component whose job ends in ``submit`` (``ComponentJobs``) its checkpoint and its end too;
    the sources of its batch, or None when nothing was ready. ``checkpoint_metrics`` join the checkpoint's commit;
    ``make`` False trains the samples that are stored already."""
    if make:
        make_samples(scenario)
    result = checked_commit(scenario, component)
    if result is None:
        return None
    batch = scenario.trainer_for(component).pending_job_data
    assert batch is not None
    sources = [tuple(item.source_agent_record_ids) for item in batch.samples]
    scenario.training_commits.commit(result, component=component)
    finish_job(scenario, component, checkpoint_metrics)
    return sources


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
    worker reported them in the jobs queue. Then wait until the selected artifact serves: the next automatic job
    waits for it."""
    while scenario.trainer_for(WEIGHTS).job_running:
        deadline = time.monotonic() + 10
        while (result := scenario.next_commit(WEIGHTS)) is None:
            assert time.monotonic() < deadline, "the training worker did not report the running job"
            time.sleep(0.02)
        scenario.training_commits.commit(result, component=WEIGHTS)
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())


@pytest.mark.unit
def test_component_trainers_take_turns_on_one_snapshot_chain(dispatchers: _Dispatchers) -> None:
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert [component_trainer.component for component_trainer in scenario.trainers] == [WEIGHTS, HARNESS]
    assert scenario.trainer_for(HARNESS) is scenario.trainers[1].trainer

    assert append_commit(scenario, HARNESS) is not None
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights seed",
        HARNESS: "harness step 1",
    }
    assert append_commit(scenario, WEIGHTS) is not None
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights step 1",
        HARNESS: "harness step 1",
    }
    assert backends[WEIGHTS].prepared == backends[HARNESS].prepared == 1

    # Each step is one job: its submission, its checkpoint and its end.
    records = scenario.store.history()
    assert [record.component for record in records] == [HARNESS] * 3 + [WEIGHTS] * 3
    # A commit retires no row: each trainer consumed the same rows, and its own sample of them, at its job's
    # submission.
    assert scenario.records.count("agent") == 2
    assert records[0].consumed_ids == {"i1", "r1", consumed_sample_id(stage_item_id("agent", f"{HARNESS}:r1:0"))}
    assert records[3].consumed_ids == {"i1", "r1", consumed_sample_id(stage_item_id("agent", f"{WEIGHTS}:r1:0"))}

    # Each trainer recovers from its own commits.
    reloaded = reload_agent(dispatcher)
    for component in (WEIGHTS, HARNESS):
        recovered = JobLoopState.from_dict(reloaded.trainer_for(component).state)
        assert recovered.finished_jobs == 1 and recovered.jobs == ()
    assert reloaded.commit_number == 6
    _append_records(reloaded, 2)
    make_samples(reloaded)
    assert checked_commit(reloaded, HARNESS) is not None


def submission(scenario: Scenario, component: str) -> CommitRecord:
    """The newest commit of ``scenario`` that submitted a job of ``component``: the one that consumed its rows."""
    return next(
        record
        for record in reversed(scenario.store.history())
        if record.component == component and job_event(record) == "submitted"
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


@pytest.mark.unit
def test_a_weights_job_trainer_and_the_harness_trainer_share_one_snapshot_chain(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """The weights trainer commits its job's submission, its checkpoint and its end; the harness commits between them
    on the same chain. Only the submission consumes the job's rows, and a reload recovers each trainer from its own
    commits: the next job starts from the last checkpoint."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert [component_trainer.component for component_trainer in scenario.trainers] == [WEIGHTS, HARNESS]
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    [job] = wait_for_jobs(dispatcher, training, 1)
    assert [item.source_agent_record_ids for item in job.data.read().samples] == [("i1", "r1")]
    assert append_commit(scenario, HARNESS) == [("i1", "r1")]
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
    assert [(record.component, job_event(record)) for record in records] == [
        (WEIGHTS, "submitted"),
        (HARNESS, "submitted"),
        (HARNESS, "checkpoint"),
        (HARNESS, "finished"),
        (WEIGHTS, "checkpoint"),
        (WEIGHTS, "finished"),
    ]
    assert records[0].consumed_ids == {"i1", "r1", consumed_sample_id(stage_item_id("agent", f"{WEIGHTS}:r1:0"))}
    assert records[1].consumed_ids == {"i1", "r1", consumed_sample_id(stage_item_id("agent", f"{HARNESS}:r1:0"))}
    assert all(record.consumed_ids == frozenset() for record in records[2:])
    assert {record.training_job_id for record in records if record.component == WEIGHTS} == {job.job_id}

    reloaded = reload_agent(dispatcher)
    state = JobLoopState.from_dict(reloaded.trainer_for(WEIGHTS).state)
    assert (state.jobs, state.finished_jobs, state.start) == ((), 1, str(tmp_path / "checkpoints" / "1"))
    assert JobLoopState.from_dict(reloaded.trainer_for(HARNESS).state).finished_jobs == 1
    _append_records(reloaded, 2)
    assert append_commit(reloaded, WEIGHTS) == [("i2", "r2")]
    assert wait_for_jobs(dispatcher, training, 2)[-1].start == state.start


@pytest.mark.unit
def test_a_weights_job_waits_for_the_harness_cycle_of_its_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatchers: _Dispatchers, held_cycle: type[_HeldJobData]
) -> None:
    """A scenario runs one step at a time: the weights worker submits nothing while the harness cycle evaluates. Once
    the cycle ends, the worker submits the job and commits its checkpoint and its end."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(recipe=held_recipe(HARNESS), training=training)
    with monkeypatch.context() as background:
        # A late wake, such as for the end of the serving start, must not start a worker that submits the harness job
        # before the test holds that cycle.
        background.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
        scenario = loaded(dispatcher, 1)
        # The training service checked the harness job, so the cycle that the test holds is the one that submits it.
        wait_for_job_check(scenario, HARNESS)
        held_cycle.blocks = True
        harness = threading.Thread(target=lambda: drain(dispatcher, HARNESS))
        harness.start()
        assert held_cycle.evaluating.wait(30)
    dispatcher.lifecycle.local_workers.start("agent", WEIGHTS)
    time.sleep(0.2)
    assert training.submitted == []
    assert scenario.trainer_for(WEIGHTS).pending_job_data is None
    assert scenario.commit_number == 0
    held_cycle.release.set()
    harness.join(10)
    assert not harness.is_alive()
    assert became_true(lambda: scenario.commit_number == 6)
    events = [(record.component, job_event(record)) for record in scenario.store.history()]
    # The harness job was submitted first; the weights job's commits may come between the harness job's own.
    assert events[0] == (HARNESS, "submitted")
    for component in (HARNESS, WEIGHTS):
        assert [event for name, event in events if name == component] == ["submitted", "checkpoint", "finished"]
    assert len(training.submitted) == 1


@pytest.mark.unit
def test_a_reload_leaves_the_harness_cycle_in_flight_its_instance(
    monkeypatch: Any, dispatchers: _Dispatchers, held_cycle: type[_HeldJobData]
) -> None:
    """A reload rebuilds the scenario at once; the instance a harness cycle evaluates on stays open until the cycle
    ends, and the cycle then looks again on the rebuilt instance instead of failing."""
    dispatcher, _ = dispatchers.open(recipe=held_recipe(HARNESS))
    # The test runs each cycle itself; background notifications must not start sibling workers.
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    scenario = loaded(dispatcher, 1)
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
    assert held_cycle.evaluating.wait(10)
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
    # The rows the cycle held train on the rebuilt instance.
    drain(dispatcher, HARNESS)
    assert training_components(rebuilt) == [HARNESS]


@pytest.mark.unit
def test_a_harness_backlog_is_kept_for_the_next_start_when_the_service_stops(
    tmp_path: Path, dispatchers: _Dispatchers, held_cycle: type[_HeldJobData]
) -> None:
    """A stopping service takes its routes away first, so a harness cycle's model calls through them fail and would
    come back as a skip that consumes the batch: the cycle ending then commits nothing and no further cycle starts."""
    held_cycle.blocks = True
    # One repository for both starts: the job of the second start trains from a snapshot of the first.
    factory = _repository(tmp_path)
    dispatcher, stopped = dispatchers.open(recipe=held_recipe(HARNESS), backend_factory=factory)
    loaded(dispatcher, 1, 2)
    dispatcher.lifecycle.local_workers.start("agent", HARNESS)
    assert held_cycle.evaluating.wait(10)
    dispatcher.stop_local_cycles()
    closing = threading.Thread(target=dispatcher.close)
    closing.start()
    held_cycle.release.set()
    closing.join(10)
    assert not closing.is_alive()
    assert held_cycle.attempts == 1 and stopped[HARNESS].prepared == 0
    # The next start finds both batches unread and trains them, with no new record to wake the harness.
    restarted, backends = dispatchers.open(backend_factory=factory)
    # What a restart does for every registration a repository lists (this in-memory one lists none).
    restarted.lifecycle.preload_scenarios(("agent",))
    scenario = _scenario(restarted)
    assert became_true(lambda: training_components(scenario).count(HARNESS) == 2)
    assert backends[HARNESS].prepared == 2


@pytest.mark.unit
def test_held_local_cycles_run_nothing_until_the_service_answers(tmp_path: Path, dispatchers: _Dispatchers) -> None:
    """A service whose recipe calls itself holds its local cycles while it starts: a harness step woken by the
    preload or by a record would fail its model calls into a skip that consumes its batch."""
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = _scenario(dispatcher, 1)
    dispatcher.lifecycle.preload_scenarios(("agent",))
    for record in _records(2, scenario.serving_artifact_id()):
        dispatcher.records.accept_record(record)
    time.sleep(0.2)
    assert backends[HARNESS].prepared == 0
    dispatcher.open_local_cycles()
    assert became_true(lambda: training_components(scenario).count(HARNESS) == 2)
    assert backends[HARNESS].prepared == 2


@pytest.mark.unit
def test_the_app_opens_held_local_cycles_once_it_listens(tmp_path: Path, dispatchers: _Dispatchers) -> None:
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    _scenario(dispatcher, 1)
    # The app serves on the listener it names, which stays bound, so no other process can answer its probe.
    listener = bind_listener("127.0.0.1", 0)
    app = create_app(dispatcher, open_local_cycles_at=f"http://127.0.0.1:{listener.getsockname()[1]}")

    async def serve() -> None:
        runner = web.AppRunner(app)
        await runner.setup()
        await web.SockSite(runner, listener).start()
        try:
            # Waited for off the loop, which has to answer the app's own probe.
            await asyncio.to_thread(became_true, lambda: backends[HARNESS].prepared > 0)
        finally:
            await runner.cleanup()

    asyncio.run(serve())
    assert backends[HARNESS].prepared == 1


@pytest.mark.unit
@pytest.mark.parametrize("cycle_fails", [False, True])
def test_an_instance_parked_while_its_cycle_lock_is_held_closes_when_the_holder_lets_go(
    dispatchers: _Dispatchers, cycle_fails: bool
) -> None:
    """A reload lands while a cycle of the scenario holds its cycle lock: the instance it replaced closes when the
    cycle ends, also when the cycle fails, not at shutdown."""
    dispatcher, _ = dispatchers.open()
    scenario = _scenario(dispatcher)
    closed: list[bool] = []
    close = scenario.close

    def observed_close() -> None:
        closed.append(True)
        close()

    scenario.close = observed_close  # type: ignore[method-assign]
    with (
        pytest.raises(RuntimeError, match="cycle failed") if cycle_fails else nullcontext(),
        dispatcher.lifecycle.local_workers.cycle("agent"),
    ):
        dispatcher.lifecycle.registry.reload("agent")
        assert closed == []
        if cycle_fails:
            raise RuntimeError("cycle failed")
    # Another worker can hold the cycle lock as this cycle ends; it closes the old instance when its own cycle ends.
    assert became_true(lambda: closed == [True])
    with dispatcher.lifecycle.local_workers.lock:
        assert dispatcher.lifecycle.local_workers.scenarios["agent"].replaced == []


@pytest.mark.unit
def test_a_failed_request_of_a_scenario_that_is_gone_starts_no_worker(
    monkeypatch: Any, dispatchers: _Dispatchers
) -> None:
    """Workers started for a deleted name would record errors that nothing clears."""
    dispatcher, _ = dispatchers.open()
    old = _scenario(dispatcher)
    dispatcher.lifecycle.delete_scenario("agent")
    monkeypatch.setattr(old.trainer_for(HARNESS), "fail_pending_request", lambda error: True)
    dispatcher.lifecycle.local_workers.fail_request(old, RuntimeError("rollout failed"), HARNESS)
    # A record selection that read the instance before the delete wakes its workers after it, without the lock.
    dispatcher.lifecycle.local_workers.wake(old)
    with dispatcher.lifecycle.local_workers.lock:
        assert dispatcher.lifecycle.local_workers.workers == {}


@pytest.mark.unit
def test_a_failing_local_cycle_runs_once_per_wake_and_keeps_its_error_in_the_status(
    dispatchers: _Dispatchers, held_cycle: type[_HeldJobData]
) -> None:
    """A cycle that fails costs one attempt per wake, never a loop of reloads, and the failure stays visible."""
    away = held_cycle
    away.fails = True
    dispatcher, _ = dispatchers.open(recipe=held_recipe(HARNESS))
    # Both rows first, then one wake: an accept wakes the worker per row, which would be two wakes.
    loaded(dispatcher, 1)
    dispatcher.lifecycle.local_workers.start("agent", HARNESS)
    assert became_true(lambda: dispatcher.training_status.build()["error"] == "agent: RuntimeError: proposer away")
    assert away.attempts == 1
    # Another wake: the worker looks again, once.
    dispatcher.lifecycle.local_workers.start("agent", HARNESS)
    assert became_true(
        lambda: (
            away.attempts > 1 and dispatcher.training_status.build()["error"] == "agent: RuntimeError: proposer away"
        )
    )
    assert away.attempts == 2


@pytest.mark.unit
def test_a_sibling_waiting_at_the_cycle_lock_looks_again_after_a_reload_under_it(
    tmp_path: Path, monkeypatch: Any, dispatchers: _Dispatchers, held_cycle: type[_HeldJobData]
) -> None:
    """The failing cycle rebuilds the scenario at once, under the lock; the sibling that read the old instance looks again
    on the new one instead of sleeping with its rows unread."""
    # The weights cycle waits for the test to let it go, then fails.
    away = held_cycle
    away.blocks = away.fails = True
    harness = ComponentJobs(HARNESS, tmp_path / "candidates")
    dispatcher, _ = dispatchers.open(recipe=held_recipe(WEIGHTS), backends={HARNESS: harness})
    # Patch before loaded() so background sample notifications cannot start a weights worker early, and so the
    # reload after failure does not wake another worker; the test runs each cycle itself.
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    scenario = loaded(dispatcher, 1)
    failures: list[BaseException] = []

    def fail() -> None:
        try:
            dispatcher.lifecycle.local_workers.process_step("agent", WEIGHTS)
        except RuntimeError as exc:
            failures.append(exc)

    failing = threading.Thread(target=fail)
    failing.start()
    assert away.evaluating.wait(10)
    # The sibling reads the instance, then reaches the cycle lock the failing cycle holds.
    reached = threading.Event()
    cycle_lock = dispatcher.lifecycle.local_workers.cycle_lock
    outcome: list[bool] = []
    sibling = threading.Thread(
        target=lambda: outcome.append(dispatcher.lifecycle.local_workers.process_step("agent", HARNESS))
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
    assert [str(error) for error in failures] == ["proposer away"]
    rebuilt = dispatcher.lifecycle.registry.get_optional("agent")
    assert rebuilt is not None and rebuilt is not scenario
    assert outcome == [True] and harness.prepared == 0
    # Looking again on the rebuilt instance commits the rows that were there all along.
    drain(dispatcher, HARNESS)
    assert training_components(rebuilt) == [HARNESS]


def declared_live(*, harness: bool) -> LiveObjects:
    """The live objects of a deployment that declares the weights and, with ``harness``, the harness component,
    and trains neither: its scenarios run the record-only recipe."""
    return LiveObjects(
        runtime=StubInferenceRuntime(),
        training=DeclaredFacts(),
        harness=DeclaredFacts(ComponentSpec(files=TextFileTree()), name="declared-harness") if harness else None,
    )


@pytest.mark.unit
def test_a_records_only_deployment_can_reopen_a_flat_scenario_without_weights(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    factory = _repository(tmp_path)
    training = DeclaredFacts()
    training.trains_scenario_models = True
    live = LiveObjects(runtime=StubInferenceRuntime(), training=training)
    first, _ = dispatchers.open(recipe=Recipe(), live=live, backend_factory=factory)
    assert _scenario(first).snapshot_queries.root_source.empty_weights
    first.close()
    second, _ = dispatchers.open(recipe=Recipe(), live=LiveObjects(), backend_factory=factory)
    reopened = _scenario(second)
    assert reopened.components.names == ()
    assert not reopened.missing_weights()


@pytest.mark.unit
def test_a_deployment_serving_fewer_components_than_registered_is_refused(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """A step carries forward only the components the deployment serves; one it does not serve would leave every
    snapshot."""
    factory = _repository(tmp_path)
    first, _ = dispatchers.open(recipe=Recipe(), live=declared_live(harness=True), backend_factory=factory)
    assert first.lifecycle.registry.get_or_create("agent") is not None
    first.close()
    second, _ = dispatchers.open(recipe=Recipe(), live=declared_live(harness=False), backend_factory=factory)
    with pytest.raises(ReefError, match=r"registered with components \['weights', 'harness'\]"):
        second.lifecycle.registry.get_or_create("agent")


@pytest.mark.unit
def test_a_weights_job_commits_while_the_harness_cycle_fails(
    tmp_path: Path, dispatchers: _Dispatchers, held_cycle: type[_HeldJobData]
) -> None:
    """The harness cycle fails and the failure shows; the weights job still lands. A harness trace never goes
    stale, so the harness keeps its rows and tries again, but each failed cycle in a row waits longer before the
    next one (``failed_cycle_delay_seconds``): a reload after the failure does not run the cycle again at once."""
    away = held_cycle
    away.fails = True
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(recipe=held_recipe(HARNESS), training=training)
    scenario = _scenario(dispatcher)
    for record in _records(1, scenario.serving_artifact_id()):
        dispatcher.records.accept_record(record)
    assert became_true(lambda: dispatcher.training_status.build()["error"] == "agent: RuntimeError: proposer away")
    training.finish(submitted_jobs(training, 1)[0])
    assert became_true(
        lambda: "finished" in [job_event(row) for row in _scenario(dispatcher).store.history()],
        timeout_seconds=15,
    )
    # The waits grow: 2, 4, 8 seconds after the failures in a row, so three seconds see at most two more attempts.
    # Without them, each failure reloads the scenario and the new worker fails again at once, many times a second.
    attempts = away.attempts
    assert attempts >= 1
    time.sleep(3.0)
    assert away.attempts - attempts <= 2


@pytest.mark.unit
@pytest.mark.parametrize("select_before_commit", [False, True])
def test_a_second_report_on_a_trained_inference_is_settled_after_a_restart(
    dispatchers: _Dispatchers, select_before_commit: bool
) -> None:
    """The restarted harness settles a second report on a trained source; weights keep independent consumption."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    scenario.records.append(agent_report("r1b", "i1"))
    if select_before_commit:
        make_samples(scenario)
    # The job trains r1a alone; r1b references the same source and makes no new sample.
    assert append_commit(scenario, HARNESS, make=False) is not None
    assert scenario.records.count("agent") == 3
    assert scenario.next_commit(HARNESS) is None
    rebuilt = reload_agent(dispatcher)
    make_samples(rebuilt)
    assert rebuilt.next_commit(HARNESS) is None
    # Selection before the commit can persist the skipped report as consumed.
    harness = rebuilt.trainer_for(HARNESS)
    assert "r1b" in harness.skipped_record_ids | harness.consumed_record_ids
    assert "r1b" not in rebuilt.trainer_for(WEIGHTS).consumed_record_ids


@pytest.mark.unit
def test_a_report_settled_between_two_commits_stays_settled_after_a_restart(dispatchers: _Dispatchers) -> None:
    """r1b arrived after commit A trained i1 and before commit B: the replay settles it at A's watermark, as it was."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None
    scenario.records.append(agent_report("r1b", "i1"))
    assert scenario.next_commit(HARNESS) is None
    _append_records(scenario, 2)
    assert append_commit(scenario, HARNESS) is not None
    rebuilt = reload_agent(dispatcher)
    assert rebuilt.next_commit(HARNESS) is None
    # Settled, not live: commit B names it as consumed, so the rebuilt harness skips it.
    assert "r1b" in rebuilt.trainer_for(HARNESS).consumed_record_ids


@pytest.mark.unit
def test_a_report_on_an_inference_the_weights_job_trained_is_skipped_not_raised(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """The weights job's submission holds i1 while the harness commits and r1b arrives; the submission's commit
    consumes i1 with r1b unread by the weights trainer. Every later read skips r1b, on the live path and after a
    restart."""
    dispatcher, _ = dispatchers.open(training=WeightsJobComponent(tmp_path / "checkpoints"), hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    submitted = checked_commit(scenario, WEIGHTS)
    assert submitted is not None
    assert append_commit(scenario, HARNESS) is not None
    scenario.records.append(agent_report("r1b", "i1"))
    assert scenario.next_commit(HARNESS) is None
    scenario.training_commits.commit(submitted, component=WEIGHTS)
    settle_weights_job(scenario)
    wait_for_serving(dispatcher, "agent")
    make_samples(scenario)
    assert scenario.records.read("agent", "i1") is not None
    assert scenario.next_commit(WEIGHTS) is None
    weights = scenario.trainer_for(WEIGHTS)
    # The samples worker can skip the report before the job's final commit consumes the skipped ID.
    assert "r1b" in weights.skipped_record_ids | weights.consumed_record_ids
    _append_records(scenario, 2)
    assert append_commit(scenario, HARNESS) is not None
    rebuilt = reload_agent(dispatcher)
    assert rebuilt.next_commit(HARNESS) is None
    assert append_commit(rebuilt, WEIGHTS) == [("i2", "r2")]


class _SlotGrouping(ReportGrouping):
    """Reports batch by the group and the retry slot named in their metadata; a group is ready at two slots."""

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        metadata = context.report.payload["metadata"]
        return metadata["group"], metadata["slot"]

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        return GroupDecision.READY if len(members) >= 2 else GroupDecision.INCOMPLETE


class _SlottedSamples(ThresholdSamples):
    """The threshold stage with ``_SlotGrouping``."""

    def make_grouping(self) -> _SlotGrouping:
        return _SlotGrouping()


def slotted_recipe() -> CompositeRecipe:
    """The two trainer recipe whose harness batches reports by group and retry slot."""
    return two_trainer_recipe(harness=harness_recipe(component_stages(samples=_SlottedSamples)))


def slotted_report(record_id: str, reference: str, group: str, slot: int) -> AgentRecord:
    return AgentRecord.create(
        scenario="agent",
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": [reference], "metadata": {"group": group, "slot": slot}},
        agent_record_id=record_id,
        references=(reference,),
    )


@pytest.mark.unit
def test_a_retry_settled_for_a_taken_slot_stays_settled_after_a_restart(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """r1dup retried slot 0 while r1 held it, so the harness settled it; the harness commit names r1dup as consumed
    with the rows it trained. The replay skips r1 and r1dup alike, so the rebuilt harness keeps r1dup out of G."""
    dispatcher, _ = dispatchers.open(recipe=slotted_recipe(), hold_local_cycles=True)
    scenario = loaded(dispatcher)
    for step in (1, 2, 3):
        scenario.records.append(_records(step, scenario.serving_artifact_id())[0])
    scenario.records.append(slotted_report("r1", "i1", "G", 0))
    scenario.records.append(slotted_report("r1dup", "i3", "G", 0))
    scenario.records.append(slotted_report("r2", "i2", "G", 1))
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert append_commit(scenario, HARNESS) == [("i1", "r1"), ("i2", "r2")]
    assert scenario.records.read("agent", "r1dup") is not None
    rebuilt = reload_agent(dispatcher)
    rebuilt.records.append(_records(4, rebuilt.serving_artifact_id())[0])
    rebuilt.records.append(slotted_report("r4", "i4", "G", 2))
    # Live, slot 0 was never r1dup's: G holds r4 alone and waits.
    assert rebuilt.next_commit(HARNESS) is None
    assert "r1dup" in submission(rebuilt, HARNESS).consumed_ids


def fail_first_record_of(monkeypatch: pytest.MonkeyPatch, scenario: Scenario, component: str) -> None:
    """Fail the first attempt to store this component's training record, then allow the retry."""
    original = scenario.store.append_commit
    failed = False

    def append(*, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        nonlocal failed
        if commit.operation == "training" and commit.component == component and not failed:
            failed = True
            raise OSError("transient store write error")
        return original(expected_commit_number=expected_commit_number, commit=commit)

    monkeypatch.setattr(scenario.store, "append_commit", append)


@pytest.mark.unit
def test_a_harness_commit_that_fails_leaves_its_rows_to_the_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatchers: _Dispatchers
) -> None:
    """The harness acknowledges its batch before its record is durable. When that commit fails, the scenario
    reloads at once, and the weights job submitted after it leaves the harness's rows stored. The harness's sample
    of them is an item of the scenario, and the harness consumed the rows when it saved it: the rebuilt harness
    trains the sample once."""
    dispatcher, _ = dispatchers.open(training=WeightsJobComponent(tmp_path / "checkpoints"))
    # Recovery reloads wake workers; this test drives each cycle explicitly.
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    scenario = loaded(dispatcher, 1)
    fail_first_record_of(monkeypatch, scenario, HARNESS)
    with pytest.raises(OSError, match="transient store write error"):
        drain(dispatcher, HARNESS)
    rebuilt = dispatcher.lifecycle.registry.get_optional("agent")
    assert rebuilt is not None and rebuilt is not scenario
    assert append_commit(rebuilt, WEIGHTS) == [("i1", "r1")]
    assert rebuilt.records.read("agent", "i1") is not None and rebuilt.records.read("agent", "r1") is not None
    drain(dispatcher, HARNESS)
    current = dispatcher.lifecycle.registry.get_optional("agent")
    assert current is not None
    history = current.store.history()
    # A job's submission consumes its rows; its checkpoint and its end consume none.
    submissions = [record for record in history if job_event(record) == "submitted"]
    assert [sorted(record.consumed_ids) for record in submissions if record.component == HARNESS] == [
        ["i1", "r1", consumed_sample_id(stage_item_id("agent", f"{HARNESS}:r1:0"))]
    ]
    # Likewise, the weights trainer's sample was stored before the reload: its submission names it and its rows.
    assert [sorted(record.consumed_ids) for record in submissions if record.component == WEIGHTS] == [
        ["i1", "r1", consumed_sample_id(stage_item_id("agent", f"{WEIGHTS}:r1:0"))]
    ]


@pytest.mark.unit
def test_a_weights_commit_that_fails_leaves_its_batch_to_the_weights_trainer_after_a_harness_commit(
    monkeypatch: pytest.MonkeyPatch, dispatchers: _Dispatchers
) -> None:
    """The reverse: a weights commit that fails after its acknowledgment, then a harness commit before the weights
    trainer's reload. The harness commit leaves the rows stored, so the rebuilt weights trainer trains the batch its
    failed commit had acknowledged."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) == [("i1", "r1")]
    _append_records(scenario, 2)
    fail_first_record_of(monkeypatch, scenario, WEIGHTS)
    with pytest.raises(OSError, match="transient store write error"):
        append_commit(scenario, WEIGHTS)
    assert append_commit(scenario, HARNESS) == [("i2", "r2")]
    assert scenario.records.read("agent", "i1") is not None and scenario.records.read("agent", "r1") is not None
    rebuilt = reload_agent(dispatcher)
    assert append_commit(rebuilt, WEIGHTS) == [("i1", "r1")]


class _RetiringRetriesSamples(JudgedTurns):
    """A turn is judged once its successor arrives, and a retry of a turn already seen ends untrained, as OpenClaw-RL
    retires a client's duplicate turn; one-token stub samples, each judged as its sample is made."""

    def __init__(self) -> None:
        super().__init__(JudgedAtOnce())
        self.seen: set[str] = set()
        self.retries: set[str] = set()

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        return cls()

    def completes(self, record: AgentRecord) -> str | None:
        if record.payload["turn"] in self.seen:
            self.retries.add(record.agent_record_id)
        self.seen.add(record.payload["turn"])
        return record.payload.get("completes")

    def tracks(self, record: AgentRecord) -> bool:
        return record.agent_record_id not in self.retries

    def make_sample(self, record: AgentRecord, judgment: SupportsReceipt) -> Any:
        return policy_trajectory(
            source_agent_record_id=record.agent_record_id,
            tokens=(1, 2),
            loss_mask=(1,),
            rollout_log_probs=(-0.1,),
            reward=1.0,
            artifact_id=record.payload["artifact_id"],
        )


class RetiringRetriesJobData(ThresholdJobData):
    """Batches the judged turns of ``_RetiringRetriesJudging``."""

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


def computed_weights_recipe() -> CompositeRecipe:
    """The two trainer recipe whose weights trainer computes its own feedback: it trains the judged turns of
    ``_RetiringRetriesJudging``."""
    stages = component_stages(
        _RetiringRetriesSamples, RetiringRetriesJobData, samples_config={"max_artifact_lag": MAX_ARTIFACT_LAG}
    )
    return two_trainer_recipe(weights=WeightsRecipe(pipeline_stages=stages))


def turn_record(scenario: Scenario, record_id: str, turn: str, completes: str | None = None) -> AgentRecord:
    """The record of one turn, answered by the artifact that ``scenario`` serves now."""
    payload: dict[str, Any] = {
        "turn": turn,
        "tokens": [1, 2],
        "loss_mask": [0, 1],
        "rollout_log_probs": [-0.2],
        "artifact_id": scenario.serving_artifact_id(),
    }
    if completes:
        payload["completes"] = completes
    return AgentRecord.create(
        scenario="agent", request_type=RequestType.INFERENCE, payload=payload, agent_record_id=record_id
    )


@pytest.mark.unit
@pytest.mark.parametrize("reload", [False, True])
def test_a_retry_a_computed_processor_retired_never_trains_after_a_reload(
    tmp_path: Path, reload: bool, dispatchers: _Dispatchers
) -> None:
    """A retries turn t1 after A trained; the weights processor retires the retry, and its next commit names the
    retry as consumed. A reload keeps it out, so a later turn that completes the retry finds nothing to judge, as on
    the live path."""
    dispatcher, _ = dispatchers.open(recipe=computed_weights_recipe(), hold_local_cycles=True)
    scenario = loaded(dispatcher)
    scenario.records.append(turn_record(scenario, "A", "t1"))
    scenario.records.append(turn_record(scenario, "B", "t2", completes="A"))
    assert append_commit(scenario, WEIGHTS) == [("A",)]
    scenario.records.append(turn_record(scenario, "A-retry", "t1"))
    scenario.records.append(turn_record(scenario, "C", "t3", completes="B"))
    assert append_commit(scenario, WEIGHTS) == [("B",)]
    assert "A-retry" in submission(scenario, WEIGHTS).consumed_ids
    if reload:
        scenario = reload_agent(dispatcher)
    scenario.records.append(turn_record(scenario, "E", "t4", completes="A-retry"))
    assert append_commit(scenario, WEIGHTS) is None


@pytest.mark.unit
def test_a_run_report_on_an_inference_both_trainers_trained_is_skipped_by_both(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """run references i1 and i2 and is stored before the weights job's submission commits i1, which the harness
    trained already. Each trainer then skips run, since one of its sources trained, instead of raising on it."""
    dispatcher, _ = dispatchers.open(training=WeightsJobComponent(tmp_path / "checkpoints"), hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    scenario.records.append(_records(2, scenario.serving_artifact_id())[0])
    submitted = checked_commit(scenario, WEIGHTS)
    assert submitted is not None
    assert append_commit(scenario, HARNESS) is not None
    scenario.records.append(agent_report("run", "i1", "i2"))
    scenario.training_commits.commit(submitted, component=WEIGHTS)
    settle_weights_job(scenario)
    wait_for_serving(dispatcher, "agent")
    make_samples(scenario)
    assert scenario.next_commit(HARNESS) is None
    assert scenario.next_commit(WEIGHTS) is None
    for component in (WEIGHTS, HARNESS):
        trainer = scenario.trainer_for(component)
        assert "run" in trainer.skipped_record_ids | trainer.consumed_record_ids, component


@pytest.mark.unit
def test_an_activation_of_the_creation_after_a_rejected_first_step(dispatchers: _Dispatchers) -> None:
    """A rejected step records the creation without a checkpoint; the creation still has its own bytes."""
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    creation = scenario.repository.require_current_artifact().revision
    backends[HARNESS].reject_next = True
    for step in (1, 2):
        _append_records(scenario, step)
        assert append_commit(scenario, HARNESS) is not None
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


@pytest.mark.unit
def test_a_job_submitted_on_an_instance_reloaded_under_it_is_the_same_job_on_the_new_instance(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """The old instance's submission is never committed. The rebuilt trainer reserves the same rows, whose job has
    the same ID, so the component runs it once and the new instance commits it."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    old = loaded(dispatcher, 1)
    assert checked_commit(old, WEIGHTS) is not None
    [job] = submitted_jobs(training, 1)
    new = reload_agent(dispatcher)
    assert new is not old
    assert new.store.history() == ()
    assert append_commit(new, WEIGHTS) == [("i1", "r1")]
    assert training.submitted == [job]
    assert new.store.history()[-1].training_job_id == job.job_id


@pytest.mark.unit
def test_an_empty_weights_start_keeps_the_harness_seed(
    tmp_path: Path, dispatchers: _Dispatchers, monkeypatch: pytest.MonkeyPatch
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
    assert scenario.trainer_for(HARNESS).has_training_start
    assert not scenario.trainer_for(WEIGHTS).has_training_start

    def activate(component: str) -> str:
        tree = tmp_path / component
        tree.mkdir()
        (tree / f"{component}.txt").write_text("edited")
        selected = scenario.artifact_changes.publish_import(
            Artifact.local(tree), component, source={"uri": tree.as_uri(), "version": ""}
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


@pytest.mark.unit
def test_composite_registration_starts_an_unseeded_component_empty(tmp_path: Path, dispatchers: _Dispatchers) -> None:
    """A default start that seeds only the harness starts the weights component empty; it fills at its first step."""
    unseeded = ComponentJobs(WEIGHTS, tmp_path / "candidates", seeded=False)
    dispatcher, _ = dispatchers.open(hold_local_cycles=True, backends={WEIGHTS: unseeded})
    scenario = loaded(dispatcher)
    base = scenario.repository.materialize(scenario.repository.require_current_artifact())
    assert base.components is not None and base.components.names == (WEIGHTS, HARNESS)
    assert TextFileTree().read_files(base.component(WEIGHTS)) is None
    _append_records(scenario, 1)
    assert append_commit(scenario, WEIGHTS) is not None
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights step 1",
        HARNESS: "harness seed",
    }


@pytest.mark.unit
def test_composite_recovery_refuses_a_registration_without_a_component_manifest(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """A scenario registered by a recipe serving one component is not read as a composed one."""
    backend_factory = _repository(tmp_path)
    backend = backend_factory("agent")
    (tmp_path / "flat-root").mkdir()
    # Registration as a recipe serving one component writes it: no component manifest.
    backend.register(
        Artifact.local(tmp_path / "flat-root"),
        metadata={SCENARIO_METADATA_KEY: scenario_metadata_for(name="agent", source=RootSource("default"))},
    )
    dispatcher, _ = dispatchers.open(backend_factory=backend_factory)
    with pytest.raises(ReefError, match="registered without a component manifest"):
        dispatcher.lifecycle.registry.get_or_create("agent")


@pytest.mark.unit
def test_the_samples_service_of_another_process_follows_the_commits_of_control(dispatchers: _Dispatchers) -> None:
    """Control commits from the sample store, and its stage reads no record. The stage of the other process ends the
    records, control's commit names them, and that stage then reads the job's end and releases them."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    control = loaded(dispatcher)
    samples_process = dispatcher.lifecycle.registry.factory.load_or_create("agent")
    try:
        ended: list[str] = []
        pipeline = samples_process.trainer_for(WEIGHTS).pipeline
        original = pipeline.job_ended
        pipeline.job_ended = lambda outcome, *job: (ended.append(outcome.event), original(outcome, *job))[1]
        stage = pipeline.classic_recipe.stage
        control_stage = control.trainer_for(WEIGHTS).pipeline.classic_recipe.stage
        _append_records(control, 1)
        samples_process.produce_samples(WEIGHTS)
        assert {"i1", "r1"} <= stage.releasable_record_ids()
        assert control_stage.releasable_record_ids() == frozenset()

        assert append_commit(control, WEIGHTS, make=False) == [("i1", "r1")]
        assert {"i1", "r1"} <= submission(control, WEIGHTS).consumed_ids
        assert control_stage.releasable_record_ids() == frozenset()
        assert ended == [], "the stage reads a job's end in the samples worker's step"

        samples_process.produce_samples(WEIGHTS)
        assert ended == ["finished"]
        assert not {"i1", "r1"} & stage.releasable_record_ids()
        samples_process.produce_samples(WEIGHTS)
        assert ended == ["finished"], "a job's end is read once"
    finally:
        samples_process.close()


@pytest.mark.unit
def test_rows_one_trainer_consumed_before_a_restart_still_train_the_other(dispatchers: _Dispatchers) -> None:
    """A restart between two trainers' commits of the same rows: the second still trains them, the first never again."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None

    reloaded = reload_agent(dispatcher)
    assert reloaded.next_commit(HARNESS) is None
    assert append_commit(reloaded, WEIGHTS) is not None
    # The weights trainer's stage ended the rows and saved its sample of them before the restart: the store keeps
    # both, so the commit names them.
    assert submission(reloaded, WEIGHTS).consumed_ids == {
        "i1",
        "r1",
        consumed_sample_id(stage_item_id("agent", f"{WEIGHTS}:r1:0")),
    }
    assert reloaded.records.count("agent") == 2


@pytest.mark.unit
def test_a_weights_step_marks_the_older_weights_samples_stale_and_the_harness_still_trains_them(
    dispatchers: _Dispatchers,
) -> None:
    """Weights and harness train from one stream of records. The weights stage is on-policy; the harness stage reads
    traces, which never go stale. Once a weights step activates new weights, the samples worker marks the weights'
    sample of a row that the old weights answered stale, and the harness still trains that row."""
    weights = WeightsRecipe(pipeline_stages=component_stages(samples_config={}))
    harness = harness_recipe(job_sized_stages(PipelineSpec(ReportSamples, TraceJobData)))
    recipe = two_trainer_recipe(weights=weights, harness=harness)
    dispatcher, _ = dispatchers.open(recipe=recipe, hold_local_cycles=True)
    scenario = loaded(dispatcher, 1, 2)
    root = scenario.serving_artifact_id()
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert scenario.serving_artifact_id() != root
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())

    make_samples(scenario)
    stale = {stored.sample_id: stored.stale for stored in scenario.trainer_for(WEIGHTS).pipeline.store.store.page()}
    assert stale[stage_item_id("agent", f"{WEIGHTS}:r2:0")], "the old weights answered row 2"
    assert not stale[stage_item_id("agent", f"{HARNESS}:r2:0")], "a trace never goes stale"
    assert append_commit(scenario, WEIGHTS) is None
    assert append_commit(scenario, HARNESS) is not None
    assert append_commit(scenario, HARNESS) is not None
    assert scenario.trainer_for(HARNESS).state["finished_jobs"] == 2


def on_policy_weights(
    dispatchers: _Dispatchers, *, max_artifact_lag: int = 0, **options: Any
) -> tuple[Dispatcher, Scenario]:
    """A dispatcher whose weights trainer accepts ``max_artifact_lag`` (0: on-policy) and that runs no samples
    worker: the test makes the samples. Its scenario serves, and holds no row yet."""
    config = {"max_artifact_lag": max_artifact_lag}
    weights = WeightsRecipe(pipeline_stages=component_stages(samples_config=config))
    dispatcher, _ = dispatchers.open(recipe=two_trainer_recipe(weights=weights), hold_local_cycles=True, **options)
    without_samples_worker(dispatcher)
    scenario = _scenario(dispatcher)
    wait_for_serving(dispatcher, "agent")
    return dispatcher, scenario


@pytest.mark.unit
def test_a_rollback_to_an_artifact_judged_before_waits_for_a_new_judgment(dispatchers: _Dispatchers) -> None:
    """A serves; a weights step activates B; row 2, answered by B, is judged fresh. An activation of A makes the
    history A, B, A: row 2 is one artifact behind. No automatic job takes it before the samples worker judges the
    new history, and that judgment marks it stale."""
    dispatcher, scenario = on_policy_weights(dispatchers)
    root = scenario.serving_artifact_id()
    _append_records(scenario, 1)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    _append_records(scenario, 2)
    make_samples(scenario)
    pipeline = scenario.trainer_for(WEIGHTS).pipeline
    row_two = stage_item_id("agent", f"{WEIGHTS}:r2:0")
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [False]

    dispatcher.serving.activate("agent", root, WEIGHTS)
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())
    assert not pipeline.judged(scenario.served_artifacts())
    assert checked_commit(scenario, WEIGHTS) is None, "no job before the new judgment"
    make_samples(scenario)
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [True]
    assert checked_commit(scenario, WEIGHTS) is None, "row 2 is stale and nothing else waits"


@pytest.mark.unit
def test_a_stricter_staleness_rule_judges_the_stored_samples_again(dispatchers: _Dispatchers) -> None:
    """Rows 1 and 2 are answered by A; a weights step on row 1 activates B. With a lag of 1, row 2 still trains.
    A scenario config with a lag of 0 is a new rule at the same served commit: the samples worker judges again
    and marks row 2 stale, and no automatic job takes it before that."""
    dispatcher, scenario = on_policy_weights(dispatchers, max_artifact_lag=1)
    _append_records(scenario, 1, 2)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())
    make_samples(scenario)
    row_two = stage_item_id("agent", f"{WEIGHTS}:r2:0")
    assert [stored.stale for stored in scenario.trainer_for(WEIGHTS).pipeline.store.read([row_two])] == [False]

    dispatcher.settings.set_samples_config("agent", {WEIGHTS: {"max_artifact_lag": 0}})
    stricter = dispatcher.lifecycle.registry.require("agent")
    pipeline = stricter.trainer_for(WEIGHTS).pipeline
    assert not pipeline.judged(stricter.served_artifacts())
    assert checked_commit(stricter, WEIGHTS) is None, "no job before the judgment under the new rule"
    make_samples(stricter)
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [True]
    assert checked_commit(stricter, WEIGHTS) is None


@pytest.mark.unit
def test_a_new_pipeline_judges_the_stored_samples_once_under_the_same_config(
    dispatchers: _Dispatchers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staleness code that changed under the same class, config and bound, as after an upgrade, judges the stored
    samples again: a reload builds a new pipeline, which judges once whatever the stored judgments say."""
    dispatcher, scenario = on_policy_weights(dispatchers, max_artifact_lag=1)
    _append_records(scenario, 1, 2)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())
    make_samples(scenario)
    row_two = stage_item_id("agent", f"{WEIGHTS}:r2:0")
    assert [stored.stale for stored in scenario.trainer_for(WEIGHTS).pipeline.store.read([row_two])] == [False]

    monkeypatch.setattr("reef.control.recipe.classic.lags_behind", lambda samples, served, max_artifact_lag: True)
    upgraded = dispatcher.lifecycle.registry.reload("agent")
    pipeline = upgraded.trainer_for(WEIGHTS).pipeline
    make_samples(upgraded)
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [True]
    assert checked_commit(upgraded, WEIGHTS) is None


@pytest.mark.unit
def test_a_weights_step_is_no_new_harness_head(dispatchers: _Dispatchers) -> None:
    """Clients pull the tree: a step that carried it forward unchanged is not announced or listed as a snapshot."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None
    harness_snapshot = scenario.repository.require_current_artifact().revision
    assert append_commit(scenario, WEIGHTS) is not None
    assert scenario.repository.require_current_artifact().revision != harness_snapshot
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, harness_snapshot, HARNESS)
    manifest = harness_manifest(dispatcher, "agent")
    assert manifest["artifact_id"] == component_id(scenario, harness_snapshot, HARNESS)
    assert manifest["files"] == {"harness.txt": "harness step 1"}
    catalog = harness_artifacts(dispatcher, "agent")["artifacts"]
    assert [row["operation"] for row in catalog] == ["creation", "training"]
    # The root snapshot made the creation's artifacts; the harness step made its own.
    base = scenario.repository.start_artifact.revision
    assert [row["artifact_id"] for row in catalog] == [
        component_id(scenario, base, HARNESS),
        component_id(scenario, harness_snapshot, HARNESS),
    ]
    assert [row["active"] for row in catalog] == [False, True]


@pytest.mark.unit
def test_each_components_step_reaches_the_tracker_under_its_name(dispatchers: _Dispatchers) -> None:
    """The event the dispatcher records for a step names the trainer that made it."""
    tracker = _RecordingTracker()
    dispatcher, _ = dispatchers.open(experiment_tracker=tracker, hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None
    assert append_commit(scenario, WEIGHTS) is not None
    dispatcher.lifecycle.registry.experiment_reports.flush()
    # Each job's submission, checkpoint and end is one event, named by its trainer's component and training component.
    assert [event.context.component for event in tracker.events] == [HARNESS] * 3 + [WEIGHTS] * 3
    assert [event.context.backend for event in tracker.events] == [HARNESS] * 3 + [WEIGHTS] * 3
    assert [event.context.commit_number for event in tracker.events] == [1, 2, 3, 4, 5, 6]
    assert [row.get("component") for row in scenario.snapshot_queries.snapshot_rows(scenario.commit_number)] == [
        WEIGHTS
    ] * 3 + [HARNESS] * 3 + [None]


@pytest.mark.unit
def test_the_harness_catalog_is_one_lineage_of_trees(dispatchers: _Dispatchers) -> None:
    """A rejected step, an unlisted weights step and an activation never break the chain or list a new row."""
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    creation = scenario.repository.require_current_artifact().revision
    _append_records(scenario, 1)
    requires = {"training_request": {"id": "r1", "requires": [{"name": "TOKEN", "kind": "env"}]}}
    assert append_commit(scenario, HARNESS, checkpoint_metrics=requires) is not None
    h1 = scenario.repository.require_current_artifact().revision
    assert append_commit(scenario, WEIGHTS) is not None
    w1 = scenario.repository.require_current_artifact().revision

    # A rejected harness step is listed for its page, but it published nothing and names no head.
    _append_records(scenario, 2)
    backends[HARNESS].reject_next = True
    assert append_commit(scenario, HARNESS) is not None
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
    assert append_commit(scenario, WEIGHTS) is not None
    _append_records(scenario, 3)
    assert append_commit(scenario, HARNESS) is not None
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

    # Weights held for review are activated as weights: the served tree stays, so the head stays a listed
    # snapshot and names no weights artifact or combination.
    _append_records(scenario, 4)
    backends[WEIGHTS].hold_next = True
    assert append_commit(scenario, WEIGHTS) is not None
    checkpoint = next(record for record in reversed(scenario.store.history()) if record.made_artifact)
    assert checkpoint.activated is False
    held = checkpoint.snapshot.revision
    _append_records(scenario, 5)
    assert append_commit(scenario, HARNESS) is not None
    h3 = scenario.repository.require_current_artifact().revision
    scenario.artifact_changes.activate(component_id(scenario, held, WEIGHTS), WEIGHTS)
    assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights step 3"
    catalog = harness_artifacts(dispatcher, "agent")["artifacts"]
    assert listed_revisions(scenario) == [creation, h1, h1, h2, h3]
    assert harness_manifest(dispatcher, "agent", form="source")["artifact_id"] == component_id(scenario, h3, HARNESS)
    assert required_by(catalog, component_id(scenario, h3, HARNESS)) == [{"name": "TOKEN", "kind": "env"}]


@pytest.mark.unit
def test_a_training_step_carries_the_active_artifact_and_keeps_an_activated_component(
    dispatchers: _Dispatchers,
) -> None:
    """After an older weights artifact is activated, a harness step carries the active weights, not the chain tip's."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, WEIGHTS) is not None
    assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights step 1"
    scenario.artifact_changes.activate(
        component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
    )
    wait_for_serving(dispatcher, "agent")
    assert append_commit(scenario, HARNESS) is not None
    assert component_files(scenario, scenario.repository.require_current_artifact()) == {
        WEIGHTS: "weights seed",
        HARNESS: "harness step 1",
    }
    active = {row["component"]: row["artifact_id"] for row in scenario.artifact_catalog.artifacts() if row["active"]}
    assert active == {
        WEIGHTS: component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS),
        HARNESS: component_id(scenario, scenario.repository.require_current_artifact().revision, HARNESS),
    }


@pytest.mark.unit
def test_the_composite_harness_catalog_marks_one_active_row_and_a_client_activates_a_row(
    dispatchers: _Dispatchers,
) -> None:
    """Each catalog row names its harness artifact; exactly one row is active, and posting a row's artifact_id and
    component as the ``served`` mapping of the update route makes that row the active one."""
    from aiohttp.test_utils import TestClient

    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None
    assert append_commit(scenario, WEIGHTS) is not None
    _append_records(scenario, 2)
    assert append_commit(scenario, HARNESS) is not None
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
            # The next automatic job is one trainer's, so a scenario of several components names the component.
            unnamed = await client.get("/reef/scenarios/agent/next-job")
            assert unnamed.status == 400 and "name one with component" in await unnamed.text()
            assert (await client.get(f"/reef/scenarios/agent/next-job?component={WEIGHTS}")).status == 200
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


@pytest.mark.unit
def test_a_creation_manifest_read_that_failed_is_asked_again(monkeypatch: Any, dispatchers: _Dispatchers) -> None:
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


@pytest.mark.unit
def test_an_activation_of_weights_held_at_step_one_is_no_harness_artifact(dispatchers: _Dispatchers) -> None:
    """The creation artifact has no record; its manifest still says the activated tree did not change."""
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    backends[WEIGHTS].hold_next = True
    scenario = loaded(dispatcher)
    creation = scenario.repository.require_current_artifact().revision
    _append_records(scenario, 1)
    assert append_commit(scenario, WEIGHTS) is not None
    # The job's checkpoint changed the held kind, so it made an artifact that does not serve.
    checkpoint = next(record for record in reversed(scenario.store.history()) if record.made_artifact)
    assert checkpoint.activated is False
    held = checkpoint.snapshot.revision
    scenario.artifact_changes.activate(component_id(scenario, held, WEIGHTS), WEIGHTS)
    assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights step 1"
    assert harness_manifest(dispatcher, "agent")["artifact_id"] == component_id(scenario, creation, HARNESS)
    assert listed_revisions(scenario) == [creation]


@pytest.mark.unit
def test_an_activation_under_the_same_tree_is_no_new_harness_head(dispatchers: _Dispatchers) -> None:
    """An activation that changes only the weights names the same harness artifact; none adds a row."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher)
    base = scenario.repository.require_current_artifact().revision
    _append_records(scenario, 1)
    assert append_commit(scenario, HARNESS) is not None
    harness_snapshot = scenario.repository.require_current_artifact().revision
    assert append_commit(scenario, WEIGHTS) is not None
    first_weights = scenario.repository.require_current_artifact().revision
    _append_records(scenario, 2)
    assert append_commit(scenario, WEIGHTS) is not None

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


@pytest.mark.unit
def test_adopted_checkpoint_is_attributed_to_the_trainer_that_made_it(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """A checkpoint read back from the artifact head names its component, so a lost commit history resets no trainer."""
    backend_factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(
        records_dir=tmp_path / "records-1", backend_factory=backend_factory, hold_local_cycles=True
    )
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None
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


@pytest.mark.unit
def test_a_lone_trainer_names_no_component_on_record(tmp_path: Path, dispatchers: _Dispatchers) -> None:
    """A scenario of one trainer writes what it wrote before components: its commit record and the checkpoint's
    scenario metadata name no component."""
    # The harness recipe alone, serving one component: the shape of every shipped recipe.
    live = harness_live_objects(ComponentJobs(HARNESS, tmp_path / "candidates"))
    dispatcher, _ = dispatchers.open(recipe=harness_recipe(), live=live, hold_local_cycles=True)
    scenario = loaded(dispatcher, 1, 2)
    assert append_commit(scenario, HARNESS) is not None
    record = scenario.store.history()[-1]
    assert (record.component, record.components) == (None, None)
    checkpoint = scenario.repository.materialize(scenario.repository.require_current_artifact()).metadata[
        SCENARIO_METADATA_KEY
    ]
    assert isinstance(checkpoint, Mapping)
    assert "component" not in checkpoint


@pytest.mark.unit
def test_dispatcher_runs_one_worker_per_component(dispatchers: _Dispatchers) -> None:
    dispatcher, _ = dispatchers.open()
    served = _scenario(dispatcher).serving_artifact_id()
    for step in (1, 2):
        for record in _records(step, served):
            dispatcher.records.accept_record(record)

    def both_trained_twice() -> bool:
        ended = training_components(_scenario(dispatcher))
        return ended.count(WEIGHTS) == ended.count(HARNESS) == 2

    assert became_true(both_trained_twice, timeout_seconds=20), "both component workers did not train twice"
    current = _scenario(dispatcher)
    assert component_files(current, current.repository.require_current_artifact()) == {
        WEIGHTS: "weights step 2",
        HARNESS: "harness step 2",
    }
    assert dispatcher.training_status.build()["error"] is None


@pytest.mark.unit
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
    encoded = record.to_dict()
    assert encoded["component"] == HARNESS
    assert CommitRecord.from_dict(encoded) == record
    assert "component" not in CommitRecord.from_dict({**encoded, "component": None}).to_dict()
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
    assert CommitRecord.from_dict(start.to_dict()) == start
    with pytest.raises(CommitHistoryError, match="operation 'activate' names a component"):
        replace(start, operation="activate")


@pytest.mark.unit
def test_component_trainers_must_match_the_components() -> None:
    def trainer() -> Trainer:
        return Trainer.build("agent", memory_records("agent"), pipeline_factory=TrainingPipeline)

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


@pytest.mark.unit
def test_service_start_notification_cannot_reopen_stopping_workers(dispatchers: _Dispatchers) -> None:
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = _scenario(dispatcher, 1)
    dispatcher.stop_local_cycles()
    dispatcher.open_local_cycles()
    assert dispatcher.lifecycle.local_workers.process_step("agent", HARNESS) is False
    assert backends[HARNESS].prepared == 0
    assert scenario.commit_number == 0
    dispatcher.close()
    dispatcher.lifecycle.local_workers.start("late", HARNESS)
    assert ("late", HARNESS) not in dispatcher.lifecycle.local_workers.workers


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
    return [job_event(record) for record in scenario.store.history() if record.component == WEIGHTS]


@pytest.mark.unit
def test_dispatcher_runs_the_weights_jobs_and_the_harness_on_their_own_workers(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """Each trainer has its worker: the weights worker submits a job per batch and commits its checkpoint and end,
    and each job starts from the checkpoint of the job before it."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    scenario = loaded(dispatcher)
    # Both trainers must observe the base weights before a job can replace them, so their samples stay trainable.
    for component in (WEIGHTS, HARNESS):
        assert scenario.next_commit(component) is None
    served = scenario.serving_artifact_id()
    for step in (1, 2):
        for record in _records(step, served):
            dispatcher.records.accept_record(record)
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


@pytest.mark.unit
def test_a_manual_weights_trainer_submits_the_samples_of_the_requested_set(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """The manual weights stage trains the selected record set and consumes the request and its records."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(
        training=training, hold_local_cycles=True, recipe=two_trainer_recipe(training_mode="manual")
    )
    scenario = loaded(dispatcher)
    _append_records(scenario, 1)
    make_samples(scenario)
    # The samples worker stores the step's sample, but without a training request nothing trains.
    assert scenario.next_commit(WEIGHTS) is None
    trainer = scenario.trainer_for(WEIGHTS)
    held = tuple(stored.sample_id for stored in trainer.pipeline.store.page())
    # In a scenario of several components, a sample's name names its component first.
    assert held == (stage_item_id("agent", f"{WEIGHTS}:r1:0"),)
    samples = dispatcher.storage.sample_store("agent", scenario.store)
    # Both components write to the record set. Add the weights trajectory to its own set.
    records = record_samples_set(samples.data, samples.owner, "agent")
    samples.data.update(samples.owner, list(held), {"trajectory_sets": [records, "weights"]})
    dispatcher.records.accept_request(
        "agent",
        {"text": "learn the tool", "session": "session-1", "artifact_id": "artifact-1", "sets": [{"name": "weights"}]},
        request_id="t1",
    )
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    [job] = submitted_jobs(training, 1)
    assert job.data.data_id == "agent:request:t1"
    assert job.request_id == "t1"
    assert {"t1", "i1", "r1"} <= scenario.store.history()[-1].consumed_ids
    settle_weights_job(scenario)
    assert job_events(scenario) == ["submitted", "checkpoint", "finished"]


@pytest.mark.unit
def test_a_restart_polls_the_running_weights_job_and_commits_its_checkpoint(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """The running job is in the weights trainer's committed state, also after the harness moved the commit number.
    The restarted trainer polls that job instead of reserving its rows again, and commits the checkpoint that the
    job saved meanwhile."""
    training = HeldJobs(tmp_path / "checkpoints")
    factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True, backend_factory=factory)
    scenario = loaded(dispatcher, 1, 2)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    [job] = submitted_jobs(training, 1)
    assert scenario.next_commit(WEIGHTS) is None
    assert append_commit(scenario, HARNESS) == [("i1", "r1")]
    assert append_commit(scenario, HARNESS) == [("i2", "r2")]
    dispatcher.close()

    training.finish(job)
    restarted, _ = dispatchers.open(training=training, backend_factory=factory)
    # What a restart does for every registration a repository lists: the load wakes the weights worker.
    restarted.lifecycle.preload_scenarios(("agent",))
    scenario = _scenario(restarted)
    assert became_true(lambda: job_events(scenario)[:3] == ["submitted", "checkpoint", "finished"])
    assert training.submitted[0] == job
    # The commit history keeps the artifacts that served before the restart. The base answered the rows behind the
    # job, and it is within the limit of the stage, so they train in the next job, which starts from the checkpoint.
    component = scenario.served_component()
    assert component is not None
    served = scenario.snapshot_queries.served_history(scenario.commit_number, component, scenario.components.names)
    assert len(served) == 2 and served[-1] == scenario.serving_artifact_id()
    assert became_true(lambda: len(training.submitted) == 2)
    assert [item.source_agent_record_ids for item in training.submitted[1].data.read().samples] == [("i2", "r2")]
    assert training.submitted[1].start == str(tmp_path / "checkpoints" / "1")


@pytest.mark.unit
def test_a_restarted_training_worker_runs_again_the_job_that_the_stopped_one_gave_back(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """A stopped training worker gives its running job back to the jobs queue. The restarted worker takes it and
    submits it to its component, which runs it again from its latest checkpoint; a component that lost the job does
    not end it."""
    factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(
        training=HeldJobs(tmp_path / "checkpoints"), hold_local_cycles=True, backend_factory=factory
    )
    assert append_commit(loaded(dispatcher, 1), WEIGHTS) == [("i1", "r1")]
    dispatcher.close()

    other = HeldJobs(tmp_path / "other-checkpoints")
    restarted, _ = dispatchers.open(training=other, backend_factory=factory)
    restarted.lifecycle.preload_scenarios(("agent",))
    scenario = _scenario(restarted)
    assert became_true(lambda: len(other.submitted) == 1)
    assert job_events(scenario) == ["submitted"]
    state = JobLoopState.from_dict(scenario.trainer_for(WEIGHTS).state)
    assert [job.job_id for job in state.jobs] == [other.submitted[0].job_id]


@pytest.mark.unit
def test_a_weights_start_cancels_the_running_job_and_moves_the_next_jobs_start(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """A new start imports the snapshot into the training component and cancels the running job. The next job
    starts from the imported snapshot, not from the last checkpoint, and serving does not change."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    training.finish(submitted_jobs(training, 1)[0])
    settle_weights_job(scenario)
    _append_records(scenario, 2)
    assert append_commit(scenario, WEIGHTS) == [("i2", "r2")]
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
    assert scenario.store.history()[-1].component == WEIGHTS
    state = JobLoopState.from_dict(scenario.trainer_for(WEIGHTS).state)
    # The cancelled job stays until the trainer commits its end as failed; it continues no start.
    assert [(job.job_id, job.cancelled) for job in state.jobs] == [(running.job_id, True)]
    assert state.continuing_job is None
    assert SnapshotStart.from_text(state.start) == SnapshotStart(scenario.repository.start_artifact.revision)
    settle_weights_job(scenario)
    ended = scenario.store.history()[-1].metrics["training_job"]
    assert (ended["job_id"], ended["event"]) == (running.job_id, "failed") and "start changed" in ended["error"]
    _append_records(scenario, 3)
    assert append_commit(scenario, WEIGHTS) == [("i3", "r3")]
    assert submitted_jobs(training, 3)[-1].start == str(training.imported[-1])


@pytest.mark.unit
@pytest.mark.parametrize("deleted", ["after the cycle", "inside the cycle"])
def test_a_job_that_was_submitted_and_not_committed_is_cancelled_when_its_scenario_is_deleted(
    tmp_path: Path, dispatchers: _Dispatchers, deleted: str
) -> None:
    """A trainer adds a job to the queue before the commit that records it. A delete of the scenario in between
    finds the job in no trainer's state: the job must still not run, or it would store a checkpoint and its
    record files for a scenario that is gone."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(
        training=training,
        hold_local_cycles=True,
        backend_factory=factory,
        components=frozenset(SERVICE_NAMES) - {"training"},
    )
    scenario = loaded(dispatcher, 1)
    # The training service answers the job's check and runs no job, so the job waits in the queue.
    checks = TrainingCheckWorker(
        training,
        dispatcher.coordination.work_queue,
        dispatcher.job_directory_store,
        factory,
        worker_id="checks",
        poll_seconds=0.01,
    )
    checks.start()
    try:
        if deleted == "after the cycle":
            # The cycle submitted the job and stopped before its commit.
            assert checked_commit(scenario, WEIGHTS) is not None
            (job,) = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
            assert job.state == "queued" and scenario.trainer_for(WEIGHTS).state["jobs"] == []
            dispatcher.lifecycle.delete_scenario("agent")
            # Control's sweep cancels the scenario's jobs. No training service answers the archive of the scenario
            # here, so the sweep stops at once after the cancel instead of waiting for that answer.
            assert dispatcher.lifecycle.sweeper.deletions is not None
            dispatcher.lifecycle.sweeper.deletions.answer_seconds = 0.0
            dispatcher.lifecycle.sweeper.sweep()
        else:
            # The delete ends while the cycle is about to add the job to the queue.
            queued = scenario.trainer_for(WEIGHTS).job_loop_required().component
            submit = queued.submit

            def delete_then_submit(job: TrainingJob) -> None:
                dispatcher.lifecycle.delete_scenario("agent")
                assert dispatcher.coordination.work_queue.items(JOBS_QUEUE) == ()
                submit(job)

            wait_for_job_check(scenario, WEIGHTS)
            queued.submit = delete_then_submit  # type: ignore[method-assign]
            dispatcher.open_local_cycles()
            dispatcher.lifecycle.local_workers.process_step("agent", WEIGHTS)
            (job,) = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
    finally:
        checks.stop()
    cancelled = dispatcher.coordination.work_queue.read(JOBS_QUEUE, job.id)
    assert cancelled.state == "failed" and cancelled.error in ("the scenario was deleted", "cancelled")
    assert training.submitted == []


@pytest.mark.unit
def test_a_job_queued_after_the_delete_does_not_run_when_the_cycle_stops_before_its_cancel(
    tmp_path: Path, dispatchers: _Dispatchers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cycle adds its job to the queue after the delete, and its process stops before the cycle cancels the
    job: here the cycle waits until the test ends. Control's sweep does not run either. The job stays queued, and
    the training worker that takes it finds no registration of the scenario: it cancels the job before the
    component runs it."""
    monkeypatch.setattr(EndedWorkSweeper, "start", lambda self: None)
    training = WeightsJobComponent(tmp_path / "checkpoints")
    factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(
        training=training,
        hold_local_cycles=True,
        backend_factory=factory,
        components=frozenset(SERVICE_NAMES) - {"training"},
    )
    scenario = loaded(dispatcher, 1)
    checks = TrainingCheckWorker(
        training,
        dispatcher.coordination.work_queue,
        dispatcher.job_directory_store,
        factory,
        worker_id="checks",
        poll_seconds=0.01,
    )
    checks.start()
    queued = scenario.trainer_for(WEIGHTS).job_loop_required().component
    submit = queued.submit
    submitted, stopped = threading.Event(), threading.Event()

    def delete_submit_and_stop(job: TrainingJob) -> None:
        dispatcher.lifecycle.delete_scenario("agent")
        submit(job)
        submitted.set()
        stopped.wait(30)

    try:
        wait_for_job_check(scenario, WEIGHTS)
        queued.submit = delete_submit_and_stop  # type: ignore[method-assign]
        dispatcher.open_local_cycles()
        assert submitted.wait(30)
        (job,) = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
        assert job.state == "queued"

        worker = TrainingJobWorker(
            training,
            dispatcher.coordination.work_queue,
            dispatcher.job_directory_store,
            factory,
            checks=DeploymentChecks(ScenarioComponents()),
            worker_id="training",
        )
        assert worker.run_once()
        cancelled = dispatcher.coordination.work_queue.read(JOBS_QUEUE, job.id)
        assert (cancelled.state, cancelled.error, cancelled.progress) == ("failed", SCENARIO_DELETED_ERROR, ())
        assert training.submitted == []
        with pytest.raises(ArtifactNotFoundError):
            factory("agent").contents.materialize(job_records_content(job.id))
    finally:
        stopped.set()
        checks.stop()


@pytest.mark.unit
def test_a_job_that_waits_for_its_check_holds_nothing_of_the_scenario(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """No training service answers. The job's data is not reserved between two polls, so the scenario's other
    operations run, and nothing is consumed. Once the check is answered, the next poll submits the job."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(
        training=training,
        hold_local_cycles=True,
        backend_factory=factory,
        components=frozenset(SERVICE_NAMES) - {"training"},
    )
    scenario = loaded(dispatcher, 1)
    trainer = scenario.trainer_for(WEIGHTS)
    for _ in range(3):
        assert scenario.next_commit(WEIGHTS) is None
    # The worker polls for the answer at its usual interval, and the trainer holds no reservation meanwhile.
    assert trainer.job_check_waits and trainer.needs_polling() and not trainer.has_pending_commit
    [check] = dispatcher.coordination.work_queue.items(CHECKS_QUEUE)
    assert check.state == "queued"

    root = scenario.artifact_status()[WEIGHTS]["training_start"]
    # Each of these raised CommitPendingError while a waiting job kept its data reserved.
    scenario.artifact_changes.activate(root, WEIGHTS)
    scenario.artifact_changes.train_from(root, WEIGHTS)
    assert scenario.store.history()[-1].operation == "train_from"
    assert all(record.training_job_id is None for record in scenario.store.history())
    # The job now starts from another start, so it is another job with a check of its own. The samples worker
    # judges the samples against the activation first, as it does after each commit.
    make_samples(scenario)
    assert scenario.next_commit(WEIGHTS) is None
    first, second = dispatcher.coordination.work_queue.items(CHECKS_QUEUE)
    assert first.id == check.id and second.state == "queued"

    # The training service comes up and answers; the next poll submits the job with the samples that waited.
    checks = TrainingCheckWorker(
        training,
        dispatcher.coordination.work_queue,
        dispatcher.job_directory_store,
        factory,
        worker_id="checks",
        poll_seconds=0.01,
    )
    checks.start()
    try:
        assert append_commit(scenario, WEIGHTS, make=False) == [("i1", "r1")]
    finally:
        checks.stop()
    assert not trainer.job_check_waits
    [queued] = dispatcher.coordination.work_queue.items(JOBS_QUEUE)
    assert SnapshotStart.from_text(queued.payload["start"]) == SnapshotStart(
        scenario.repository.start_artifact.revision
    )


@pytest.mark.unit
def test_a_check_that_could_not_run_consumes_no_sample(tmp_path: Path, dispatchers: _Dispatchers) -> None:
    """The training service cannot run the check. The trainer's cycle fails with an error that is no refusal, no
    commit is made, and the samples train once the check runs."""

    class Unreachable(WeightsJobComponent):
        reachable = False

        def check_job(self, job: TrainingJob) -> None:
            if not self.reachable:
                raise ConnectionError("the artifact store did not answer")

    training = Unreachable(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    commits = scenario.commit_number
    with pytest.raises(RuntimeError, match=r"so nothing was decided about it: .*the artifact store did not answer"):
        checked_commit(scenario, WEIGHTS)
    assert scenario.commit_number == commits and training.submitted == []
    assert scenario.trainer_for(WEIGHTS).holds_untrained_records()
    training.reachable = True
    assert append_commit(scenario, WEIGHTS, make=False) == [("i1", "r1")]


@pytest.mark.unit
def test_a_restart_before_the_trainers_next_commit_imports_its_start_again(
    tmp_path: Path, dispatchers: _Dispatchers
) -> None:
    """The process stops after the ``train_from`` record and before the trainer's next commit records the start.
    The trainer's state recovers from its earlier commit, so the restarted scenario names the snapshot again."""
    training = HeldJobs(tmp_path / "checkpoints")
    factory = _repository(tmp_path)
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True, backend_factory=factory)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    training.finish(submitted_jobs(training, 1)[0])
    settle_weights_job(scenario)
    served = scenario.repository.require_current_artifact()
    scenario.artifact_changes.train_from(
        component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
    )
    named = JobLoopState.from_dict(scenario.trainer_for(WEIGHTS).state).start
    assert SnapshotStart.from_text(named) == SnapshotStart(scenario.repository.start_artifact.revision)
    dispatcher.close()

    restarted, _ = dispatchers.open(training=training, hold_local_cycles=True, backend_factory=factory)
    runtime = restarted.live.runtime
    assert isinstance(runtime, StubInferenceRuntime)
    # The previous owner's routes can remain until recovery starts. Wait for the new runtime to load its weights.
    assert became_true(lambda: runtime.served == "w1")
    scenario = loaded(restarted, 2)
    assert scenario.repository.require_current_artifact() == served
    state = JobLoopState.from_dict(scenario.trainer_for(WEIGHTS).state)
    assert state.start == named and training.imported == []
    assert append_commit(scenario, WEIGHTS) == [("i2", "r2")]
    assert submitted_jobs(training, 2)[-1].start == str(training.imported[-1])


@pytest.mark.unit
def test_deleting_a_scenario_cancels_its_running_training_job(tmp_path: Path, dispatchers: _Dispatchers) -> None:
    """Nothing would read the job's checkpoints once its scenario is gone, so the delete cancels the job."""
    training = HeldJobs(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(training=training, hold_local_cycles=True)
    assert append_commit(loaded(dispatcher, 1), WEIGHTS) == [("i1", "r1")]
    [job] = submitted_jobs(training, 1)
    dispatcher.lifecycle.delete_scenario("agent")
    # The training worker stops the job on the component once it sees the cancelled item.
    assert became_true(lambda: training.statuses[job.job_id].error == "cancelled")
    assert not dispatcher.scenarios.has("agent")
