"""The training status that ``GET /reef/status`` reports, and when a local training worker may sleep.

The status tests bind a scenario double to the dispatcher's registry, so each
one checks one status field. The wait tests pin when a worker looks again
without a new record: a running training job saves checkpoints, and a
background job, such as a judgment, can make a batch ready. A scenario
created with no record starts its worker when its pipeline starts such a job.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from typing import Literal

import pytest
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.runtime_stubs import (
    DeclaredFacts,
    StubInferenceRuntime,
    StubTrainingComponent,
    job_sized_stages,
    live_objects,
)
from tests.support.samples import made_task
from tests.support.threshold_pipeline import ThresholdJobData

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.training_errors import TrainingErrors, local_error_source
from reef.control.workers import training as training_workers
from reef.control.workers.training import LocalBackendWorker, LocalTrainingWorkers
from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobOutcome
from reef.samples import NoSamples, NoStage, SampleStage
from reef.samples.context import PipelineContext
from reef.storage.scenario.samples import stage_item_id
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

pytestmark = pytest.mark.unit


def scenario_double(
    *,
    background_jobs_running: bool = False,
    job_running: bool = False,
    job_data_ready: bool = False,
    pipeline_status: dict | None = None,
    runtime=None,
    last_training_commit: dict | None = None,
    job_loop=None,
    state: dict | None = None,
) -> SimpleNamespace:
    """A scenario with one trainer; it carries what the status, the local workers and ``Dispatcher.close`` read."""
    pipeline = SimpleNamespace(
        background_jobs_running=lambda: background_jobs_running,
        training_mode="auto",
        supported_training_modes=frozenset({"auto"}),
    )
    trainer = SimpleNamespace(
        pipeline=pipeline,
        trains=True,
        job_running=job_running,
        needs_polling=lambda: job_running or job_data_ready or background_jobs_running,
        job_loop=job_loop,
        state={} if state is None else state,
        job_data_ready=lambda: job_data_ready,
        pipeline_status=lambda: dict(pipeline_status or {}),
    )
    return SimpleNamespace(
        trainer=trainer,
        trainers=(SimpleNamespace(component=None, trainer=trainer),),
        trainer_for=lambda component: trainer,
        runtime=runtime,
        commit_status={"commit_number": 0, "last_training_commit": last_training_commit},
        artifact_status=lambda: {"weights": {"active": "base", "training_start": "base"}},
        served_artifact_id=lambda: "base",
        close=lambda: None,
    )


def registry_double(
    scenario: SimpleNamespace, experiment_reports=None, others: Mapping[str, SimpleNamespace] | None = None
) -> SimpleNamespace:
    """A registry of ``scenario``, named ``s``, and of ``others`` after it, by name; ``experiment_reports`` is what
    ``Dispatcher.close`` closes."""
    scenarios = {"s": scenario, **(others or {})}
    return SimpleNamespace(
        training_status_scenario_names=tuple(scenarios),
        experiment_reports=experiment_reports,
        get_optional=scenarios.get,
        loaded_scenarios=lambda: tuple(scenarios.values()),
        preload_errors={},
    )


def bound_dispatcher(scenario: SimpleNamespace, others: Mapping[str, SimpleNamespace] | None = None) -> Dispatcher:
    root = Path(tempfile.mkdtemp(prefix="reef-artifacts-"))
    initial = root / "initial"
    initial.mkdir()
    dispatcher = Dispatcher(
        InMemoryRepositoryBackend.factory(directory=root / "repository"),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    )
    dispatcher.registry = registry_double(scenario, dispatcher.registry.experiment_reports, others)
    dispatcher.local_workers.registry = dispatcher.registry
    dispatcher.training_status.registry = dispatcher.registry
    return dispatcher


def test_status_exposes_the_ready_state() -> None:
    dispatcher = bound_dispatcher(scenario_double(job_data_ready=True))

    assert dispatcher.build_training_status()["scenarios"]["s"]["job_data_ready"] is True


def test_status_exposes_the_last_training_commit() -> None:
    committed = {
        "commit_number": 3,
        "recorded_at": 1_756_400_000.0,
        "metrics": {"skipped": "no proposal", "selection": {"reason": "candidate lost"}},
    }
    dispatcher = bound_dispatcher(scenario_double(last_training_commit=committed))

    assert dispatcher.build_training_status()["scenarios"]["s"]["last_training_commit"] == committed


def test_status_names_the_served_artifact_and_the_inference_admission() -> None:
    class Runtime:
        open = False
        per_scenario_adapters = False

        @property
        def inference_admission_status(self):
            return {"open": self.open, "active": 0}

    runtime = Runtime()
    scenario = scenario_double(runtime=runtime)
    dispatcher = bound_dispatcher(scenario)

    status = dispatcher.build_training_status()["scenarios"]["s"]
    assert status["served_artifact_id"] == "base"
    assert status["inference_admission"] == {"open": False, "active": 0}

    scenario.served_artifact_id = lambda: "trained"
    runtime.open = True
    status = dispatcher.build_training_status()["scenarios"]["s"]
    assert status["served_artifact_id"] == "trained"
    assert status["inference_admission"] == {"open": True, "active": 0}


def test_status_exposes_terminal_processor_outcomes() -> None:
    outcome = {"failed_steps": [{"step": 1, "reason": "mixed_artifact_ids", "artifact_ids": ["old", "new"]}]}
    dispatcher = bound_dispatcher(scenario_double(pipeline_status=outcome))

    assert dispatcher.build_training_status()["scenarios"]["s"]["pipeline"] == outcome


def test_status_reports_the_running_job_and_the_finished_jobs_of_a_job_trainer() -> None:
    finished = JobOutcome("job-2", "stub", "finished")
    jobs = (
        RunningJob("job-3", "stub:base", checkpoints_handled=1),
        RunningJob("job-4", "stub:other", train_from="a1"),
    )
    running = JobLoopState("stub:base", jobs, finished_jobs=2, last_job=finished)
    loop = JobLoop(StubTrainingComponent(), scenario="s")
    dispatcher = bound_dispatcher(scenario_double(job_loop=loop, state=running.to_dict()))

    status = dispatcher.build_training_status()["scenarios"]["s"]
    assert status["training_jobs"] == [{**job.to_dict(), "backend": "stub"} for job in jobs]
    assert status["training_jobs"][1] == {
        "job_id": "job-4",
        "start": "stub:other",
        "checkpoints_handled": 0,
        "train_from": "a1",
        "backend": "stub",
    }
    assert status["finished_jobs"] == 2

    dispatcher.registry.get_optional("s").trainer.state = JobLoopState(
        "stub:base", finished_jobs=3, last_job=finished
    ).to_dict()
    status = dispatcher.build_training_status()["scenarios"]["s"]
    assert status["training_jobs"] == []
    assert status["finished_jobs"] == 3


class ResidencyRuntime(StubInferenceRuntime):
    """A runtime that reports ``residency`` as its adapter residency, or raises ``failure`` when it is asked."""

    def __init__(self, residency: Mapping[str, int] | None = None, failure: Exception | None = None) -> None:
        super().__init__()
        self.residency = residency
        self.failure = failure

    def adapter_residency_status(self) -> Mapping[str, int] | None:
        if self.failure is not None:
            raise self.failure
        return self.residency


def serving_status(live: LiveObjects, tmp_path: Path) -> Mapping[str, object]:
    """The ``serving`` block of the status that a dispatcher of ``live`` builds."""
    dispatcher = Dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    )
    try:
        return dispatcher.build_training_status()["serving"]
    finally:
        dispatcher.close()


def test_status_reports_the_adapter_residency_that_the_runtime_of_the_weights_reports(tmp_path: Path) -> None:
    residency = {"resident": 1, "capacity": 2}
    resident = live_objects(runtime=ResidencyRuntime(residency))

    assert serving_status(resident, tmp_path) == {"adapters": residency}
    # A deployment that also evolves a harness reports the residency of its weights the same way.
    with_harness = replace(resident, harness=DeclaredFacts(name="harness"))
    assert serving_status(with_harness, tmp_path) == {"adapters": residency}
    # A runtime that reports no residency, and a deployment that trains no weights, add nothing.
    assert serving_status(live_objects(), tmp_path) == {}
    assert serving_status(LiveObjects(runtime=ResidencyRuntime(residency)), tmp_path) == {}
    # A runtime that cannot answer leaves the rest of the status readable.
    failing = live_objects(runtime=ResidencyRuntime(failure=RuntimeError("engines are down")))
    assert serving_status(failing, tmp_path) == {"error": "RuntimeError: engines are down"}


def test_status_of_a_trainer_without_a_job_loop_has_no_job_fields() -> None:
    status = bound_dispatcher(scenario_double()).build_training_status()["scenarios"]["s"]

    assert "training_jobs" not in status
    assert "finished_jobs" not in status


def test_status_reports_build_failure_instead_of_raising() -> None:
    dispatcher = bound_dispatcher(scenario_double())

    def fail() -> bool:
        raise RuntimeError("processor status is unavailable")

    dispatcher.registry.get_optional("s").trainer.job_data_ready = fail

    status = dispatcher.build_training_status()

    assert status["scenarios"] == {}
    assert status["error"] == "s: RuntimeError: processor status is unavailable"

    dispatcher.registry.get_optional("s").trainer.job_data_ready = lambda: False
    recovered = dispatcher.build_training_status()
    assert recovered["error"] is None
    assert "s" in recovered["scenarios"]


def test_one_scenario_whose_status_fails_leaves_the_status_of_the_others() -> None:
    """A scenario whose status read raises is named in the error; the scenarios before and after it report."""
    first, failing, last = scenario_double(), scenario_double(), scenario_double(job_data_ready=True)

    def fail() -> bool:
        raise KeyError("held sample")

    failing.trainer.job_data_ready = fail
    dispatcher = bound_dispatcher(first, {"u": failing, "v": last})

    status = dispatcher.build_training_status()

    assert set(status["scenarios"]) == {"s", "v"}
    assert status["scenarios"]["v"]["job_data_ready"] is True
    assert status["error"] == "u: KeyError: 'held sample'"
    # A second failure is reported beside the first.
    first.trainer.job_data_ready = fail
    status = dispatcher.build_training_status()
    assert set(status["scenarios"]) == {"v"}
    assert status["error"] == "s: KeyError: 'held sample'\nu: KeyError: 'held sample'"


def test_status_reports_training_and_build_failures() -> None:
    dispatcher = bound_dispatcher(scenario_double())
    dispatcher.errors.record("s", "RuntimeError: backend failed", local_error_source(None))

    def fail() -> bool:
        raise RuntimeError("processor status is unavailable")

    dispatcher.registry.get_optional("s").trainer.job_data_ready = fail

    assert dispatcher.build_training_status()["error"] == (
        "s: RuntimeError: backend failed\ns: RuntimeError: processor status is unavailable"
    )


class RecordingEvent(Event):
    """An event whose ``wait`` returns at once and records the timeout it was given."""

    def __init__(self) -> None:
        super().__init__()
        self.timeouts: list[float | None] = []

    def wait(self, timeout: float | None = None) -> bool:
        self.timeouts.append(timeout)
        return True


def worker_wait_timeout(scenario: SimpleNamespace) -> float | None:
    """The timeout that the worker of ``scenario``'s trainer waits with."""
    workers = LocalTrainingWorkers(registry_double(scenario), TrainingErrors(), held=False)
    ready = RecordingEvent()
    workers.workers[("s", None)] = LocalBackendWorker(ready, Thread(target=print))
    assert workers.wait("s", None, ready) is True
    return ready.timeouts[-1]


def test_an_idle_worker_sleeps_until_the_next_record() -> None:
    assert worker_wait_timeout(scenario_double()) is None


def test_a_worker_with_a_running_job_polls_for_its_checkpoints() -> None:
    assert worker_wait_timeout(scenario_double(job_running=True)) == training_workers.POLL_SECONDS


def test_a_worker_with_running_background_jobs_polls_on_a_bounded_interval() -> None:
    # A judgment that lands makes a batch ready without a new record waking the worker:
    # sleeping without a timeout stalls training on a quiet workload.
    timeout = worker_wait_timeout(scenario_double(background_jobs_running=True))

    assert timeout is not None and timeout > 0


class BackgroundStep(NoSamples):
    """Its stage runs one step from no record, as the rounds of generated tasks do, and makes the step's one task.

    The first look starts the step. The step runs until a look after ``finished`` is set; that look ends it, and
    the stage then makes the step's one task from no record set. ``finished`` is a class attribute, which
    ``background_step_dispatcher`` replaces for each dispatcher.
    """

    finished = Event()

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return BackgroundStepStage(self)


class BackgroundStepStage(NoStage):
    def __init__(self, samples: BackgroundStep) -> None:
        super().__init__(samples)
        self.finished = samples.finished
        self.step: Literal["not started", "running", "ended"] = "not started"
        self.made = False

    def advance(self, now: float) -> None:
        super().advance(now)
        if self.step == "not started":
            self.step = "running"
        elif self.step == "running" and self.finished.is_set():
            self.step = "ended"

    def background_jobs_running(self) -> bool:
        return self.step == "running"

    def made_samples(self) -> tuple[tuple[str, Sample], ...]:
        if self.made or self.step != "ended":
            return ()
        self.made = True
        return (("generated-task", made_task("generated-task")),)


@dataclass(frozen=True)
class BackgroundStepRecipe(TestPolicyRecipe):
    """A weights recipe that trains the task of a ``BackgroundStep``."""

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(BackgroundStep, ThresholdJobData)


def background_step_dispatcher(tmp_path: Path) -> tuple[Dispatcher, Event, StubTrainingComponent]:
    """A dispatcher of ``BackgroundStepRecipe`` with no scenario yet, the event that ends the step of its scenarios'
    ``BackgroundStep``, and the component that runs its jobs."""
    initial = tmp_path / "initial"
    initial.mkdir()
    component = StubTrainingComponent(tmp_path / "checkpoints")
    BackgroundStep.finished = Event()
    dispatcher = Dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(component),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(
            BackgroundStepRecipe(pipeline_stages=job_sized_stages(BackgroundStepRecipe.pipeline_spec()))
        ),
    )
    return dispatcher, BackgroundStep.finished, component


def assert_trains_the_generated_task(component: StubTrainingComponent) -> None:
    """Wait up to ten seconds for the one job, which trains the step's task: it passes the jobs queue, whose
    workers poll, so a loaded host takes longer than an idle one."""
    deadline = time.monotonic() + 10
    while not component.submitted and time.monotonic() < deadline:
        time.sleep(0.01)
    [job] = component.submitted
    assert [sample.task_path.name for sample in job.read_data().samples] == [
        stage_item_id("generated", "generated-task")
    ]


def test_a_scenario_created_after_start_trains_the_job_data_its_pipeline_makes_without_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What POST /reef/scenarios does for a recipe that needs no record, such as generated tasks: no record or
    # upload ever wakes the worker, so the worker must start with the scenario and poll while the step runs.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    dispatcher, step_finished, component = background_step_dispatcher(tmp_path)
    try:
        dispatcher.get_or_create_scenario("generated", allow_implicit_creation=True)
        step_finished.set()
        assert_trains_the_generated_task(component)
    finally:
        dispatcher.close()


def test_a_status_read_leaves_a_finished_step_to_the_worker_which_trains_its_job_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A status read between the worker's last step and its wait does not advance the pipeline: the finished
    # step stays running until the worker's next cycle collects it, so the worker keeps polling and trains it.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    wait = LocalTrainingWorkers.wait
    waits = 0
    read_ready: list[bool] = []

    def wait_after_a_status_read(
        self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event
    ) -> bool:
        nonlocal waits
        waits += 1
        if waits == 2:
            # The worker ran its first step, which found the step running; no record wakes it again.
            ready.clear()
            step_finished.set()
            read_ready.append(dispatcher.build_training_status()["scenarios"][scenario]["job_data_ready"])
        return wait(self, scenario, component, ready)

    monkeypatch.setattr(LocalTrainingWorkers, "wait", wait_after_a_status_read)
    dispatcher, step_finished, training_component = background_step_dispatcher(tmp_path)
    try:
        dispatcher.get_or_create_scenario("generated", allow_implicit_creation=True)
        assert_trains_the_generated_task(training_component)
        assert read_ready == [False]
    finally:
        dispatcher.close()


def test_worker_wait_handles_recipe_host_error_without_dying(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from reef.control.recipe.channel import RecipeHostError

    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    ran = Event()
    fail_once = [True]

    class _Trainer:
        trains = True

        def needs_polling(self) -> bool:
            if fail_once[0]:
                fail_once[0] = False
                raise RecipeHostError("recipe process exited")
            return False

    scenario = SimpleNamespace(name="s", trainer_for=lambda component: _Trainer())
    workers = LocalTrainingWorkers(registry_double(scenario), TrainingErrors(), held=False)

    def drain_and_signal(sc: str, component: str | None) -> None:
        ran.set()

    monkeypatch.setattr(workers, "drain", drain_and_signal)
    try:
        with caplog.at_level("WARNING", logger="reef.control.workers.training"):
            workers.start("s", "c")
            assert ran.wait(timeout=2.0), "worker died when needs_polling raised RecipeHostError"
        assert "recipe process exited" in caplog.text
        assert ("s", "c") in workers.workers
    finally:
        for worker in workers.begin_close():
            worker.thread.join(timeout=2.0)


def test_worker_unregisters_itself_on_unexpected_wait_error(monkeypatch: pytest.MonkeyPatch) -> None:
    first_failed = Event()
    second_ran = Event()
    attempts = [0]

    def flaky_wait(self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event) -> bool:
        attempts[0] += 1
        if attempts[0] == 1:
            first_failed.set()
            raise RuntimeError("boom in wait")
        ready.wait(timeout=2.0)
        ready.clear()
        with self.lock:
            worker = self.workers.get((scenario, component))
            return self.phase != "closed" and worker is not None and worker.ready is ready

    monkeypatch.setattr(LocalTrainingWorkers, "wait", flaky_wait)
    scenario = SimpleNamespace(name="s")
    workers = LocalTrainingWorkers(registry_double(scenario), TrainingErrors(), held=False)
    monkeypatch.setattr(workers, "drain", lambda sc, component: second_ran.set())
    try:
        workers.start("s", "c")
        assert first_failed.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while ("s", "c") in workers.workers and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ("s", "c") not in workers.workers, "dead worker remained registered"
        workers.start("s", "c")
        assert second_ran.wait(timeout=2.0), "start() did not launch a replacement worker"
    finally:
        for worker in workers.begin_close():
            worker.thread.join(timeout=2.0)


def test_exiting_worker_does_not_remove_replacement_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    old_exited = Event()
    gate = Event()
    scenario = SimpleNamespace(name="s")
    workers = LocalTrainingWorkers(registry_double(scenario), TrainingErrors(), held=False)

    def wait_once(self: LocalTrainingWorkers, sc: str, component: str | None, ready: Event) -> bool:
        gate.wait(timeout=2.0)
        return False

    monkeypatch.setattr(LocalTrainingWorkers, "wait", wait_once)
    old_ready = Event()
    new_ready = Event()
    replacement = LocalBackendWorker(new_ready, Thread(target=lambda: None))
    workers.workers[("s", "c")] = replacement
    gate.set()
    try:
        workers.run_worker("s", "c", old_ready)
        old_exited.set()
        assert workers.workers.get(("s", "c")) is replacement
    finally:
        workers.begin_close()


def test_concurrent_start_during_worker_teardown_transfers_wake(monkeypatch: pytest.MonkeyPatch) -> None:
    recording = Event()
    release_record = Event()
    second_ran = Event()
    attempts = [0]

    def flaky_wait(self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event) -> bool:
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("boom in wait")
        ready.wait(timeout=2.0)
        ready.clear()
        with self.lock:
            worker = self.workers.get((scenario, component))
            return self.phase != "closed" and worker is not None and worker.ready is ready

    errors = TrainingErrors()
    original_record = errors.record

    def blocking_record(scenario: str, error: str, source: str) -> None:
        recording.set()
        assert release_record.wait(timeout=2.0)
        original_record(scenario, error, source)

    monkeypatch.setattr(LocalTrainingWorkers, "wait", flaky_wait)
    monkeypatch.setattr(errors, "record", blocking_record)
    scenario = SimpleNamespace(name="s")
    workers = LocalTrainingWorkers(registry_double(scenario), errors, held=False)
    monkeypatch.setattr(workers, "drain", lambda sc, component: second_ran.set())
    try:
        workers.start("s", "c")
        assert recording.wait(timeout=2.0)
        first_worker = workers.workers[("s", "c")]
        # Concurrent start arrives while the exiting worker records its error.
        workers.start("s", "c")
        release_record.set()
        assert second_ran.wait(timeout=2.0), "concurrent start() wake was lost during teardown"
        assert workers.workers[("s", "c")] is not first_worker
        assert workers.pending_wakes == set()
    finally:
        release_record.set()
        for worker in workers.begin_close():
            worker.thread.join(timeout=2.0)


def test_concurrent_start_during_worker_teardown_does_not_restart_when_stopping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = Event()
    release_record = Event()

    def failing_wait(self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event) -> bool:
        raise RuntimeError("boom in wait")

    errors = TrainingErrors()
    original_record = errors.record

    def blocking_record(scenario: str, error: str, source: str) -> None:
        recording.set()
        assert release_record.wait(timeout=2.0)
        original_record(scenario, error, source)

    monkeypatch.setattr(LocalTrainingWorkers, "wait", failing_wait)
    monkeypatch.setattr(errors, "record", blocking_record)
    scenario = SimpleNamespace(name="s")
    workers = LocalTrainingWorkers(registry_double(scenario), errors, held=False)
    try:
        workers.start("s", "c")
        assert recording.wait(timeout=2.0)
        first_worker = workers.workers[("s", "c")]
        workers.start("s", "c")
        workers.stop()
        release_record.set()
        first_worker.thread.join(timeout=2.0)
        assert not first_worker.thread.is_alive()
        assert ("s", "c") not in workers.workers
        assert workers.pending_wakes == set()
    finally:
        release_record.set()
        for worker in workers.begin_close():
            worker.thread.join(timeout=2.0)


def test_concurrent_start_before_error_handler_transfers_wake(monkeypatch: pytest.MonkeyPatch) -> None:
    in_wait = Event()
    release_wait = Event()
    second_ran = Event()
    attempts = [0]

    def flaky_wait(self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event) -> bool:
        attempts[0] += 1
        if attempts[0] == 1:
            in_wait.set()
            assert release_wait.wait(timeout=2.0)
            raise RuntimeError("boom before except handler")
        ready.wait(timeout=2.0)
        ready.clear()
        with self.lock:
            worker = self.workers.get((scenario, component))
            return self.phase != "closed" and worker is not None and worker.ready is ready

    monkeypatch.setattr(LocalTrainingWorkers, "wait", flaky_wait)
    scenario = SimpleNamespace(name="s")
    workers = LocalTrainingWorkers(registry_double(scenario), TrainingErrors(), held=False)
    monkeypatch.setattr(workers, "drain", lambda sc, component: second_ran.set())
    try:
        workers.start("s", "c")
        assert in_wait.wait(timeout=2.0)
        first_worker = workers.workers[("s", "c")]
        # Wake arrives before wait() raises and before run_worker() enters except.
        workers.start("s", "c")
        release_wait.set()
        assert second_ran.wait(timeout=2.0), "wake arriving before except handler was lost"
        assert workers.workers[("s", "c")] is not first_worker
        assert workers.pending_wakes == set()
    finally:
        release_wait.set()
        for worker in workers.begin_close():
            worker.thread.join(timeout=2.0)


def test_failed_replacement_launch_rolls_back_registration(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recording = Event()
    release_record = Event()
    third_ran = Event()
    wait_attempts = [0]
    start_attempts = [0]
    original_thread_start = Thread.start

    def flaky_wait(self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event) -> bool:
        wait_attempts[0] += 1
        if wait_attempts[0] == 1:
            raise RuntimeError("boom in wait")
        ready.wait(timeout=2.0)
        ready.clear()
        with self.lock:
            worker = self.workers.get((scenario, component))
            return self.phase != "closed" and worker is not None and worker.ready is ready

    def flaky_thread_start(self: Thread) -> None:
        start_attempts[0] += 1
        if start_attempts[0] == 2:
            raise RuntimeError("cannot start replacement thread")
        original_thread_start(self)

    errors = TrainingErrors()
    original_record = errors.record

    def blocking_record(scenario: str, error: str, source: str) -> None:
        recording.set()
        assert release_record.wait(timeout=2.0)
        original_record(scenario, error, source)

    monkeypatch.setattr(LocalTrainingWorkers, "wait", flaky_wait)
    monkeypatch.setattr(Thread, "start", flaky_thread_start)
    monkeypatch.setattr(errors, "record", blocking_record)
    scenario = SimpleNamespace(name="s")
    workers = LocalTrainingWorkers(registry_double(scenario), errors, held=False)
    monkeypatch.setattr(workers, "drain", lambda sc, component: third_ran.set())
    try:
        with caplog.at_level("ERROR", logger="reef.control.workers.training"):
            workers.start("s", "c")
            assert recording.wait(timeout=2.0)
            first_worker = workers.workers[("s", "c")]
            workers.start("s", "c")
            release_record.set()
            first_worker.thread.join(timeout=2.0)
        assert ("s", "c") not in workers.workers, "failed replacement remained registered"
        assert "cannot start replacement thread" in caplog.text
        assert workers.pending_wakes == set()
        workers.start("s", "c")
        assert third_ran.wait(timeout=2.0), "subsequent start() did not retry after failed replacement"
    finally:
        release_record.set()
        for worker in workers.begin_close():
            worker.thread.join(timeout=2.0)
