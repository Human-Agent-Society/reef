"""The training status that ``GET /reef/status`` reports, and when a local training worker may sleep.

The status tests bind a scenario double to the dispatcher's registry, so each
one checks one status field. The wait tests pin when a worker looks again
without a new record: a running training job saves checkpoints, and a
background job, such as a judgment, can make a batch ready.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.scenario.live_objects import LiveObjects
from reef.control.status import TrainingStatus
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.training_errors import TrainingErrors, local_error_source
from reef.control.workers import training as training_workers
from reef.control.workers.training import LocalBackendWorker, LocalTrainingWorkers
from reef.protocol.training.job_data import JobOutcome
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime, StubTrainingComponent, live_objects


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


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(st.integers(0, 50), st.integers(1, 7), st.integers(1, 20))
@example(1, 1, 2)
@example(0, 3, 2)
def test_status_recovers_the_latest_jobs_after_a_failed_read_without_clearing_training_errors(
    checkpoints, count, done
):
    jobs = (
        RunningJob("job-3", "stub:base", checkpoints_handled=checkpoints),
        *(RunningJob(f"job-{4 + i}", "stub:other", train_from=f"a{i + 1}") for i in range(count)),
    )
    finished = JobOutcome("job-2", "stub", "finished")
    state = JobLoopState("stub:base", jobs, finished_jobs=done, last_job=finished)
    scenario = scenario_double(job_loop=JobLoop(StubTrainingComponent(), scenario="s"), state=state.to_dict())
    reader = training_status(scenario)
    first = reader.build()["scenarios"]["s"]
    assert first["training_jobs"] == [{**job.to_dict(), "backend": "stub"} for job in jobs]
    assert first["training_jobs"][1] == {
        "job_id": "job-4",
        "start": "stub:other",
        "checkpoints_handled": 0,
        "train_from": "a1",
        "backend": "stub",
    }
    assert first["finished_jobs"] == done

    def fail():
        raise RuntimeError("processor status is unavailable")

    reader.errors.record("s", "RuntimeError: backend failed", local_error_source(None))
    scenario.trainer.job_data_ready = fail
    status = reader.build()
    assert status["scenarios"] == {}
    assert status["error"] == "s: RuntimeError: backend failed\ns: RuntimeError: processor status is unavailable"
    scenario.trainer.job_data_ready = lambda: False
    scenario.trainer.state = replace(state, jobs=(), finished_jobs=done + 1).to_dict()
    recovered = reader.build()
    assert recovered["error"] == "s: RuntimeError: backend failed"
    assert recovered["scenarios"]["s"]["training_jobs"] == []
    assert recovered["scenarios"]["s"]["finished_jobs"] == done + 1
    reader.errors.clear("s", local_error_source(None))
    assert not reader.build()["error"] and first["finished_jobs"] == done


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


@pytest.mark.property
def test_failing_worker_transfers_pending_wakes_once_or_discards_them_during_shutdown(caplog):
    """Block the first failure before or after it reaches the error recorder. Exercise the real wait on recovery."""

    @settings(max_examples=16, deadline=None)
    @given(st.sampled_from(["wait", "record"]), st.integers(0, 5), st.sampled_from(["stop", "run", "launch failure"]))
    @example("wait", 0, "run")
    @example("record", 1, "stop")
    @example("record", 1, "run")
    @example("wait", 1, "run")
    @example("record", 1, "launch failure")
    def check(held, wakes, outcome):
        reached, release, ran = Event(), Event(), Event()
        launches, cycles = [], []
        workers = LocalTrainingWorkers(registry_double(scenario_double()), TrainingErrors(), held=False)
        record, wait = workers.errors.record, workers.wait
        key = ("s", "c")

        def hold(point):
            if held == point:
                reached.set()
                assert release.wait(30)

        def fail_first(scenario, component, ready):
            if len(launches) == 1:
                hold("wait")
                raise RuntimeError("boom in wait")
            return wait(scenario, component, ready)

        def record_error(*args):
            hold("record")
            record(*args)

        def drain(scenario, component):
            cycles.append((scenario, component))
            ran.set()

        class WorkerThread(Thread):
            def start(self):
                launches.append(self)
                if wakes and outcome == "launch failure" and len(launches) == 2:
                    raise RuntimeError("cannot start replacement thread")
                super().start()

        caplog.clear()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(training_workers, "Thread", WorkerThread)
            patch.setattr(workers, "wait", fail_first)
            patch.setattr(workers.errors, "record", record_error)
            patch.setattr(workers, "drain", drain)
            try:
                workers.start(*key)
                assert reached.wait(30)
                for _ in range(wakes):
                    workers.start(*key)
                if outcome == "stop":
                    workers.stop()
                release.set()
                launches[0].join(30)
                assert not launches[0].is_alive() and workers.errors.failure_count("s") == 1
                assert not workers.pending_wakes
                if outcome == "stop":
                    workers.start(*key)
                    assert not workers.workers and len(launches) == 1 and not cycles
                    return
                if not wakes or outcome == "launch failure":
                    assert not workers.workers and not cycles
                    if wakes:
                        assert "cannot start replacement thread" in caplog.text
                    workers.start(*key)
                assert ran.wait(30) and cycles == [key]
                assert workers.workers[key].thread is launches[-1]
                assert len(launches) == (3 if wakes and outcome == "launch failure" else 2)
            finally:
                release.set()
                for worker in workers.begin_close():
                    worker.thread.join(30)
                    assert not worker.thread.is_alive()
            assert not workers.workers and not workers.pending_wakes

    check()
