"""The training status that ``GET /reef/status`` reports, and when a local training worker may sleep.

The status tests bind a scenario double to the dispatcher's registry, so each
one checks one status field. The wait tests pin when a worker looks again
without a new record: a running training job saves checkpoints, and a
background job, such as a judgment, can make a batch ready.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime, StubTrainingComponent, live_objects

from reef.control.scenario.live_objects import LiveObjects
from reef.control.status import TrainingStatus
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.training_errors import TrainingErrors, local_error_source
from reef.control.workers import training as training_workers
from reef.control.workers.training import LocalBackendWorker, LocalTrainingWorkers
from reef.protocol.training.job_data import JobOutcome


def scenario_double(
    *,
    needs_polling: bool = False,
    job_data_ready: bool = False,
    record_loss: dict | None = None,
    runtime=None,
    last_training_commit: dict | None = None,
    job_loop=None,
    state: dict | None = None,
) -> SimpleNamespace:
    """A scenario with one trainer; it carries what the status, the local workers and ``Dispatcher.close`` read."""
    trainer = SimpleNamespace(
        trains=True,
        needs_polling=lambda: needs_polling,
        job_loop=job_loop,
        state={} if state is None else state,
        job_data_ready=lambda: job_data_ready,
        record_loss_status=lambda: dict(record_loss or {}),
    )
    return SimpleNamespace(
        trainer=trainer,
        trainers=(SimpleNamespace(component=None, trainer=trainer),),
        trainer_for=lambda component: trainer,
        runtime=runtime,
        commits=SimpleNamespace(commit_status={"commit_number": 0, "last_training_commit": last_training_commit}),
        artifact_status=lambda: {"weights": {"active": "base", "training_start": "base"}},
        served_artifact_id=lambda: "base",
        pending_requests=lambda: 0,
        close=lambda: None,
    )


def registry_double(scenario: SimpleNamespace, others: Mapping[str, SimpleNamespace] | None = None) -> SimpleNamespace:
    """A registry with one scenario named s followed by the other scenarios in insertion order."""
    scenarios = {"s": scenario, **(others or {})}
    return SimpleNamespace(
        training_status_scenario_names=tuple(scenarios),
        get_optional=scenarios.get,
        get_settled=scenarios.get,
        loaded_scenarios=lambda: tuple(scenarios.values()),
        preload_errors={},
    )


def training_status(scenario: SimpleNamespace, others: Mapping[str, SimpleNamespace] | None = None) -> TrainingStatus:
    return TrainingStatus(LiveObjects(), registry_double(scenario, others), TrainingErrors())


@pytest.mark.property
def test_status_keeps_loss_progress_and_last_commit_local_to_each_scenario() -> None:
    loss = {"record_data_incomplete": True, "evicted_record_count": 2, "evicted_body_bytes": 10}
    committed = {
        "commit_number": 3,
        "recorded_at": 1_756_400_000.0,
        "metrics": {"skipped": "no proposal", "selection": {"reason": "candidate lost"}},
    }
    for ready in (False, True):
        for loss_name, committed_name in (("s", "other"), ("other", "s")):
            scenarios = {
                loss_name: scenario_double(job_data_ready=ready, record_loss=loss),
                committed_name: scenario_double(last_training_commit=committed),
            }
            rows = training_status(scenarios["s"], {"other": scenarios["other"]}).build()["scenarios"]
            assert rows[loss_name]["job_data_ready"] is ready
            assert rows[loss_name]["pipeline"] == {**loss, "pending_requests": 0}
            assert rows[loss_name]["last_training_commit"] is None
            assert rows[committed_name]["last_training_commit"] == committed
            assert rows[committed_name]["pipeline"] == {"pending_requests": 0}
            for status in rows.values():
                assert {"training_mode", "training_jobs", "finished_jobs"}.isdisjoint(status)


@pytest.mark.property
def test_status_names_the_served_artifact_and_the_inference_admission() -> None:
    class Runtime:
        open = False
        active = 0
        per_scenario_adapters = False

        @property
        def inference_admission_status(self):
            return {"open": self.open, "active": self.active}

    runtime = Runtime()
    scenario = scenario_double(runtime=runtime)
    reader = training_status(scenario)

    for artifact in ("base", "trained"):
        scenario.served_artifact_id = lambda artifact=artifact: artifact
        for opened in (True, False):
            runtime.open = opened
            for active in range(4):
                runtime.active = active
                status = reader.build()["scenarios"]["s"]
                assert status["served_artifact_id"] == artifact
                assert status["inference_admission"] == {"open": opened, "active": active}


@pytest.mark.integration
def test_status_reports_the_running_job_and_the_finished_jobs_of_a_job_trainer() -> None:
    finished = JobOutcome("job-2", "stub", "finished")
    jobs = (
        RunningJob("job-3", "stub:base", checkpoints_handled=1),
        RunningJob("job-4", "stub:other", train_from="a1"),
    )
    running = JobLoopState("stub:base", jobs, finished_jobs=2, last_job=finished)
    loop = JobLoop(StubTrainingComponent(), scenario="s")
    reader = training_status(scenario_double(job_loop=loop, state=running.to_dict()))

    status = reader.build()["scenarios"]["s"]
    assert status["training_jobs"] == [{**job.to_dict(), "backend": "stub"} for job in jobs]
    assert status["training_jobs"][1] == {
        "job_id": "job-4",
        "start": "stub:other",
        "checkpoints_handled": 0,
        "train_from": "a1",
        "backend": "stub",
    }
    assert status["finished_jobs"] == 2

    reader.registry.get_optional("s").trainer.state = JobLoopState(
        "stub:base", finished_jobs=3, last_job=finished
    ).to_dict()
    status = reader.build()["scenarios"]["s"]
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


def serving_status(live: LiveObjects) -> Mapping[str, object]:
    return TrainingStatus(live, registry_double(scenario_double()), TrainingErrors()).serving_status()


@pytest.mark.property
def test_adapter_residency_tracks_only_the_training_runtime_across_capacity_changes() -> None:
    for capacity in range(1, 6):
        for count in range(capacity + 1):
            residency = {"resident": count, "capacity": capacity}
            resident = live_objects(runtime=ResidencyRuntime(residency))
            with_harness = replace(resident, harness=DeclaredFacts(name="harness"))
            assert serving_status(resident) == serving_status(with_harness) == {"adapters": residency}
            assert serving_status(LiveObjects(runtime=ResidencyRuntime(residency))) == {}
    assert serving_status(live_objects()) == {}
    # A runtime that cannot answer leaves the rest of the status readable.
    failing = live_objects(runtime=ResidencyRuntime(failure=RuntimeError("engines are down")))
    assert serving_status(failing) == {"error": "RuntimeError: engines are down"}


@pytest.mark.integration
def test_status_reports_a_build_failure_beside_a_training_failure_until_it_ends() -> None:
    reader = training_status(scenario_double())
    reader.errors.record("s", "RuntimeError: backend failed", local_error_source(None))

    def fail() -> bool:
        raise RuntimeError("processor status is unavailable")

    reader.registry.get_optional("s").trainer.job_data_ready = fail

    status = reader.build()

    assert status["scenarios"] == {}
    assert status["error"] == "s: RuntimeError: backend failed\ns: RuntimeError: processor status is unavailable"

    reader.registry.get_optional("s").trainer.job_data_ready = lambda: False
    recovered = reader.build()
    assert recovered["error"] == "s: RuntimeError: backend failed"
    assert "s" in recovered["scenarios"]


@pytest.mark.property
def test_each_scenario_recovers_its_own_status_after_any_other_failures() -> None:
    from itertools import product

    scenarios = {"s": scenario_double(), "u": scenario_double(), "v": scenario_double(job_data_ready=True)}
    reader = training_status(scenarios["s"], {"u": scenarios["u"], "v": scenarios["v"]})
    healthy = reader.build()

    def fail() -> bool:
        raise KeyError("held sample")

    for states in product((True, False), repeat=len(scenarios)):
        failing = set()
        for name, broken in zip(scenarios, states, strict=True):
            scenarios[name].trainer.job_data_ready = fail if broken else lambda name=name: name == "v"
            if broken:
                failing.add(name)
        status = reader.build()
        assert status["scenarios"] == {k: v for k, v in healthy["scenarios"].items() if k not in failing}
        if failing:
            assert status["error"] == "\n".join(f"{k}: KeyError: 'held sample'" for k in sorted(failing))
        else:
            assert not status["error"]
            assert status["scenarios"]["v"]["job_data_ready"] is True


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


@pytest.mark.property
def test_a_worker_polls_only_while_the_trainer_needs_it() -> None:
    scenario = scenario_double()
    for polling in (False, True, False):
        scenario.trainer.needs_polling = lambda polling=polling: polling
        assert worker_wait_timeout(scenario) == (training_workers.POLL_SECONDS if polling else None)


@pytest.mark.integration
def test_worker_unregisters_itself_on_unexpected_wait_error(monkeypatch: pytest.MonkeyPatch) -> None:
    first_failed = Event()
    second_ran = Event()
    attempts = [0]

    def flaky_wait(self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event) -> bool:
        attempts[0] += 1
        if attempts[0] == 1:
            first_failed.set()
            raise RuntimeError("boom in wait")
        ready.wait()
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
        assert first_failed.wait(timeout=30.0)
        deadline = time.monotonic() + 30.0
        while ("s", "c") in workers.workers and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ("s", "c") not in workers.workers, "dead worker remained registered"
        workers.start("s", "c")
        assert second_ran.wait(timeout=30.0), "start() did not launch a replacement worker"
    finally:
        for worker in workers.begin_close():
            worker.thread.join(timeout=30.0)


@pytest.mark.property
def test_exiting_worker_does_not_remove_replacement_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    workers = LocalTrainingWorkers(registry_double(SimpleNamespace(name="s")), TrainingErrors(), held=False)
    monkeypatch.setattr(workers, "wait", lambda scenario, component, ready: False)
    for component in ("c", "weights", None):
        for replaced in (True, False):
            key = ("s", component)
            current = LocalBackendWorker(Event(), Thread(target=lambda: None))
            workers.workers[key] = current
            workers.run_worker("s", component, Event() if replaced else current.ready)
            if replaced:
                assert workers.workers[key] is current
            else:
                assert key not in workers.workers


@pytest.mark.integration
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
        assert release_record.wait(timeout=30.0)
        original_record(scenario, error, source)

    monkeypatch.setattr(LocalTrainingWorkers, "wait", failing_wait)
    monkeypatch.setattr(errors, "record", blocking_record)
    scenario = SimpleNamespace(name="s")
    workers = LocalTrainingWorkers(registry_double(scenario), errors, held=False)
    try:
        workers.start("s", "c")
        assert recording.wait(timeout=30.0)
        first_worker = workers.workers[("s", "c")]
        workers.start("s", "c")
        workers.stop()
        release_record.set()
        first_worker.thread.join(timeout=30.0)
        assert not first_worker.thread.is_alive()
        assert ("s", "c") not in workers.workers
        assert workers.pending_wakes == set()
    finally:
        release_record.set()
        for worker in workers.begin_close():
            worker.thread.join(timeout=30.0)


@pytest.mark.integration
@pytest.mark.parametrize("held", ["wait", "record"])
def test_a_start_while_a_worker_fails_starts_its_replacement(monkeypatch: pytest.MonkeyPatch, held: str) -> None:
    """The start arrives before the failing ``wait`` raises, or while the worker records its error."""
    reached, release, second_ran = Event(), Event(), Event()
    attempts = [0]

    def hold(point: str) -> None:
        if point == held:
            reached.set()
            assert release.wait(timeout=30.0)

    def flaky_wait(self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event) -> bool:
        attempts[0] += 1
        if attempts[0] == 1:
            hold("wait")
            raise RuntimeError("boom in wait")
        ready.wait()
        ready.clear()
        with self.lock:
            worker = self.workers.get((scenario, component))
            return self.phase != "closed" and worker is not None and worker.ready is ready

    errors = TrainingErrors()
    original_record = errors.record

    def held_record(scenario: str, error: str, source: str) -> None:
        hold("record")
        original_record(scenario, error, source)

    monkeypatch.setattr(LocalTrainingWorkers, "wait", flaky_wait)
    monkeypatch.setattr(errors, "record", held_record)
    workers = LocalTrainingWorkers(registry_double(SimpleNamespace(name="s")), errors, held=False)
    monkeypatch.setattr(workers, "drain", lambda sc, component: second_ran.set())
    try:
        workers.start("s", "c")
        assert reached.wait(timeout=30.0)
        first_worker = workers.workers[("s", "c")]
        workers.start("s", "c")
        release.set()
        assert second_ran.wait(timeout=30.0), "the start was lost"
        assert workers.workers[("s", "c")] is not first_worker
        assert workers.pending_wakes == set()
    finally:
        release.set()
        for worker in workers.begin_close():
            worker.thread.join(timeout=30.0)


@pytest.mark.integration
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
        ready.wait()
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
        assert release_record.wait(timeout=30.0)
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
            assert recording.wait(timeout=30.0)
            first_worker = workers.workers[("s", "c")]
            workers.start("s", "c")
            release_record.set()
            first_worker.thread.join(timeout=30.0)
        assert ("s", "c") not in workers.workers, "failed replacement remained registered"
        assert "cannot start replacement thread" in caplog.text
        assert workers.pending_wakes == set()
        workers.start("s", "c")
        assert third_ran.wait(timeout=30.0), "subsequent start() did not retry after failed replacement"
    finally:
        release_record.set()
        for worker in workers.begin_close():
            worker.thread.join(timeout=30.0)
