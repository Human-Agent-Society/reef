"""Idle scenarios unload and load again. Admission limits the scenarios that a service registers and loads."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import TEST_METHOD
from tests.support.polling import wait_until
from tests.support.runtime_stubs import StubTrainingComponent, harness_live_objects
from tests.support.serving import publish_loaded

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control import dispatcher_lifecycle
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.scenario.admission import LoadAdmission, LoadedScenario, ScenarioAdmission, ScenarioLimits
from reef.control.scenario.scenario import Scenario
from reef.core.errors import ScenarioCapacityFullError, ScenarioLimitReachedError
from reef.core.training_jobs import SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class StepJobs(StubTrainingComponent):
    """A harness training component whose ``n``-th job saves one checkpoint holding ``model.txt`` = ``step <n>``. With
    ``block``, a job waits in ``submit``, on the thread of the training worker, so the job keeps running."""

    def __init__(self, artifact_dir: Path) -> None:
        super().__init__(artifact_dir, name="steps", shares_scenarios=True)
        self.block = False
        self.started = Event()
        self.resume = Event()

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        if self.block:
            self.started.set()
            assert self.resume.wait(10), "the test did not release the cycle"
        step = len(self.submitted)
        path = self.checkpoint_root / f"{job.data.data_id.replace(':', '-')}-{step}"
        path.mkdir(parents=True)
        (path / "model.txt").write_text(f"step {step}", encoding="utf-8")
        return (SavedCheckpoint(0, str(path), str(path)),)


def make_dispatcher(
    tmp_path: Path,
    *,
    backend: StepJobs | None = None,
    admission: ScenarioAdmission | None = None,
    idle_unload_seconds: float | None = None,
    storage: SQLiteScenarioStorage | None = None,
) -> Dispatcher:
    initial = tmp_path / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "model.txt").write_text("initial", encoding="utf-8")
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage if storage is not None else SQLiteScenarioStorage(tmp_path / "records"),
        scenario_admission=admission,
        scenario_idle_unload_seconds=idle_unload_seconds,
        coordination=memory_coordination(),
        live=None if backend is None else harness_live_objects(backend),
    ).start()


def scored_pair(scenario: str, index: int) -> tuple[AgentRecord, AgentRecord]:
    inference = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"tokens": [1, 2], "loss_mask": [0, 1], "rollout_log_probs": [-0.2]},
        agent_record_id=f"i{index}",
    )
    report = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": [f"i{index}"]},
        agent_record_id=f"r{index}",
        references=(f"i{index}",),
    )
    return inference, report


def train_body() -> dict[str, object]:
    """A training request, which the harness trainer of a scenario without a recipe answers with one job."""
    return {"text": "train", "session": "", "artifact_id": "", "parameters": {"objective": TEST_METHOD}}


def loaded_names(dispatcher: Dispatcher) -> list[str]:
    return [row["scenario"] for row in dispatcher.scenarios.list() if row["loaded"]]


def trained(dispatcher: Dispatcher, name: str, step: int) -> Scenario:
    """Accept one call with its report and one training request, and wait until the local worker commits the job of ``step``: its submission, its
    checkpoint and its end, commit number ``3 * step``."""
    current = dispatcher.lifecycle.registry.get_or_create(name)
    assert current is not None
    dispatcher.records.accept_records(scored_pair(name, step))
    dispatcher.records.accept_request(name, train_body(), request_id=f"request-{step}")
    wait_until(lambda: current.commit_number == 3 * step and not current.trainer.holds_waiting_work())
    return current


@pytest.mark.integration
def test_idle_scenario_unloads_and_loads_again_with_its_history(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, backend=StepJobs(tmp_path / "candidates"))
    try:
        before = trained(dispatcher, "math", 1)
        artifacts = before.snapshot_queries.snapshot_rows(before.commit_number)

        # The worker ends its cycle after the commit, so the scenario is idle a moment later.
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("math"))
        assert loaded_names(dispatcher) == []
        assert [row["scenario"] for row in dispatcher.scenarios.list()] == ["math"]
        assert dispatcher.training_status.build()["loaded_scenarios"] == 0

        after = dispatcher.lifecycle.registry.get_or_create("math")
        assert after is not None and after is not before
        assert after.commit_number == 3
        assert after.snapshot_queries.snapshot_rows(after.commit_number) == artifacts
        assert [row["agent_record_id"] for row in dispatcher.records.read_records("math")["records"]] == ["i1", "r1"]
        # The reloaded scenario trains on, with a new local worker.
        trained(dispatcher, "math", 2)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_records_that_no_request_trains_do_not_keep_a_scenario_loaded(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, backend=StepJobs(tmp_path / "candidates"))
    try:
        for index in (1, 2):
            dispatcher.records.accept_records(scored_pair("math", index))
        current = dispatcher.lifecycle.registry.require("math")
        assert current.trainer.trains and not current.trainer.holds_waiting_work()
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("math"))
        assert loaded_names(dispatcher) == []
        # No job trained them, and a request of the reloaded scenario trains.
        trained(dispatcher, "math", 1)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_idle_unload_runs_after_the_configured_idle_time(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, idle_unload_seconds=0.05)
    try:
        dispatcher.records.accept_record(scored_pair("math", 1)[0])
        wait_until(lambda: loaded_names(dispatcher) == [])
        assert dispatcher.lifecycle.registry.get_or_create("math", allow_implicit_creation=False) is not None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_publishing_serving_requests_is_not_a_use_of_the_scenario(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path)
    try:
        dispatcher.lifecycle.registry.get_or_create("math")
        after_last_use = time.monotonic()
        assert dispatcher.lifecycle.publisher is not None and dispatcher.lifecycle.publisher.held
        publish_loaded(dispatcher.lifecycle.publisher)
        # The idle unload reads this. The publisher runs each second, so its read must not count as a use.
        assert dispatcher.lifecycle.registry.unused_since(after_last_use) == ("math",)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_scenario_with_a_queued_request_stays_loaded(tmp_path, monkeypatch) -> None:
    dispatcher = make_dispatcher(tmp_path, backend=StepJobs(tmp_path / "candidates"))
    try:
        # The load wakes a worker. None of its cycles trains, so the request stays queued.
        monkeypatch.setattr(dispatcher.lifecycle.local_workers, "cycles_run", lambda: False)
        current = dispatcher.lifecycle.registry.get_or_create("math")
        assert current is not None and current.training_requests is not None
        assert not current.trainer.holds_waiting_work()
        current.training_requests.file(TrainingRequest.from_json(train_body(), request_id="request-1"))
        current.refresh_requests()

        # The trainer holds the request, so the refusal does not come from a lock that a cycle holds.
        assert current.trainer.holds_waiting_work()
        assert not dispatcher.lifecycle.scenario_is_idle(current)
        assert not dispatcher.lifecycle.unload_if_idle("math")
        assert loaded_names(dispatcher) == ["math"]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_scenario_with_a_running_job_stays_loaded(tmp_path) -> None:
    backend = StepJobs(tmp_path / "candidates")
    dispatcher = make_dispatcher(tmp_path, backend=backend)
    try:
        backend.block = True
        dispatcher.lifecycle.registry.get_or_create("math")
        dispatcher.records.accept_request("math", train_body())
        assert backend.started.wait(10)

        assert not dispatcher.lifecycle.unload_if_idle("math")
    finally:
        backend.resume.set()
        dispatcher.close()


@pytest.mark.integration
def test_scenario_stays_loaded_until_the_round_loop_closes_its_recipe_runs(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path)
    try:
        # The test writes the runs and rounds itself: the dispatcher's loop must not step them.
        dispatcher.lifecycle.round_loop.stop()
        current = dispatcher.lifecycle.registry.get_or_create("math")
        assert current is not None
        with dispatcher.lifecycle.registry.lock_for("math"):
            runs = scenario_recipe_runs(current)
            run = runs.start("0" * 64, "weights", {})
            rounds = scenario_recipe_rounds(current, run.run_id)
            record = rounds.open(0, 1, None, None)
        assert not dispatcher.lifecycle.unload_if_idle("math")
        # The run ended, and its round is still open: the loop must cancel its trial first.
        with dispatcher.lifecycle.registry.lock_for("math"):
            runs.end(run, "stopped", "a person stopped the run")
        assert not dispatcher.lifecycle.unload_if_idle("math")
        with dispatcher.lifecycle.registry.lock_for("math"):
            rounds.advance(record, "decided")
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("math"))
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_preload_loads_a_scenario_once_a_load_slot_frees(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dispatcher_lifecycle, "PRELOAD_RETRY_SECONDS", 0.05)
    dispatcher = make_dispatcher(tmp_path, admission=ScenarioLimits(max_loaded_scenarios=1))
    try:
        dispatcher.lifecycle.registry.get_or_create("b")
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("b"))
        busy = dispatcher.lifecycle.registry.get_or_create("a")
        assert busy is not None
        measurement = busy.operations.start("ingest/write")
        preload = Thread(target=dispatcher.lifecycle.preload_scenarios, args=(("b",),), daemon=True)
        preload.start()
        time.sleep(0.2)
        assert loaded_names(dispatcher) == ["a"]

        measurement.finish(succeeded=True)
        preload.join(10)
        assert not preload.is_alive() and loaded_names(dispatcher) == ["b"]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_load_limit_unloads_the_least_recently_used_idle_scenario(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, admission=ScenarioLimits(max_loaded_scenarios=2))
    try:
        dispatcher.lifecycle.registry.get_or_create("a")
        dispatcher.lifecycle.registry.get_or_create("b")
        dispatcher.lifecycle.registry.get_or_create("a")  # Now the last use of "b" is older than that of "a".

        dispatcher.lifecycle.registry.get_or_create("c")

        assert loaded_names(dispatcher) == ["a", "c"]
        assert [row["scenario"] for row in dispatcher.scenarios.list()] == ["a", "b", "c"]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_full_service_refuses_a_load_when_no_scenario_is_idle(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, admission=ScenarioLimits(max_loaded_scenarios=1))
    try:
        busy = dispatcher.lifecycle.registry.get_or_create("a")
        assert busy is not None
        measurement = busy.operations.start("ingest/write")
        assert not dispatcher.lifecycle.unload_if_idle("a")

        with pytest.raises(ScenarioCapacityFullError) as refused:
            dispatcher.lifecycle.registry.get_or_create("b")

        assert refused.value.retry_after_seconds > 0
        assert loaded_names(dispatcher) == ["a"]
        measurement.finish(succeeded=True)
        assert dispatcher.lifecycle.registry.get_or_create("b") is not None
        assert loaded_names(dispatcher) == ["b"]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_concurrent_loads_share_the_load_limit(tmp_path) -> None:
    class SlowLoads(ScenarioLimits):
        """The built-in admission, with a delay. The delay lets a second load run at the same time as the first."""

        def admit_load(self, scenario: str, *, loaded: tuple[LoadedScenario, ...]) -> LoadAdmission:
            admission = super().admit_load(scenario, loaded=loaded)
            time.sleep(0.05)
            return admission

    dispatcher = make_dispatcher(tmp_path, admission=SlowLoads(max_loaded_scenarios=1))

    def load(name: str) -> None:
        # Timing decides which load is refused. The test checks only the limit.
        with suppress(ScenarioCapacityFullError):
            dispatcher.lifecycle.registry.get_or_create(name)

    try:
        threads = [Thread(target=load, args=(name,)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(loaded_names(dispatcher)) == 1
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_registration_limit_refuses_a_new_scenario_and_stores_nothing(tmp_path) -> None:
    storage = SQLiteScenarioStorage(tmp_path / "records")
    dispatcher = make_dispatcher(tmp_path, admission=ScenarioLimits(max_scenarios=1), storage=storage)
    try:
        dispatcher.lifecycle.registry.get_or_create("a")
        # A worker of the dispatcher can hold a lock of the scenario for a moment, and it is then not idle.
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("a"))

        # A registered scenario loads again. The limit counts registrations, not loads.
        assert dispatcher.lifecycle.registry.get_or_create("a") is not None
        with pytest.raises(ScenarioLimitReachedError, match=r"reef\.max-scenarios"):
            dispatcher.lifecycle.registry.get_or_create("b")
        with pytest.raises(ScenarioLimitReachedError):
            dispatcher.lifecycle.create_scenario("b")

        assert not dispatcher.scenarios.has("b")
        assert storage.read_settings("b") == ScenarioSettings()
    finally:
        dispatcher.close()


@pytest.mark.property
def test_admission_limits_apply_at_capacity_and_evict_the_oldest_first() -> None:
    for limit in (-1, 0):
        with pytest.raises(ValueError, match=r"reef\.max-loaded-scenarios"):
            ScenarioLimits(max_loaded_scenarios=limit)
        with pytest.raises(ValueError, match=r"reef\.max-scenarios"):
            ScenarioLimits(max_scenarios=limit)
    for limit in range(1, 6):
        policy = ScenarioLimits(max_loaded_scenarios=limit, max_scenarios=limit)
        for count in range(7):
            if count < limit:
                policy.check_creation("new", registered_count=count)
            else:
                with pytest.raises(ScenarioLimitReachedError):
                    policy.check_creation("new", registered_count=count)
            loaded = tuple(LoadedScenario(str(i), i) for i in reversed(range(count)))
            admission = policy.admit_load("new", loaded=loaded)
            assert admission.unload_count == max(0, count + 1 - limit)
            assert admission.candidates == (tuple(map(str, range(count))) if count >= limit else ())


@pytest.mark.integration
@pytest.mark.parametrize("held_lock", ["registry", "cycle"])
def test_unload_returns_without_waiting_for_scenario_locks(tmp_path, held_lock) -> None:
    dispatcher = make_dispatcher(tmp_path)
    try:
        dispatcher.lifecycle.registry.get_or_create("math")
        if held_lock == "registry":
            lock = dispatcher.lifecycle.registry.lock_for("math")
        else:
            lock = dispatcher.lifecycle.local_workers.cycle_lock("math")
        with ThreadPoolExecutor(max_workers=1) as pool:
            with lock:
                assert pool.submit(dispatcher.lifecycle.unload_if_idle, "math").result(timeout=2) is False
                assert loaded_names(dispatcher) == ["math"]
            wait_until(lambda: pool.submit(dispatcher.lifecycle.unload_if_idle, "math").result(timeout=2))
        assert loaded_names(dispatcher) == []
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_registry_skips_list_registrations_when_admission_ignores_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = make_dispatcher(tmp_path, admission=ScenarioLimits(max_scenarios=None))
    try:
        registry = dispatcher.lifecycle.registry
        list_calls = 0
        original_list = registry.factory.backend_factory.list_registrations

        def counting_list():
            nonlocal list_calls
            list_calls += 1
            return original_list()

        monkeypatch.setattr(registry.factory.backend_factory, "list_registrations", counting_list)
        registry.get_or_create("alpha")
        assert list_calls == 0

        # With max_scenarios configured, check_creation lists registrations and enforces the limit.
        registry.admission = ScenarioLimits(max_scenarios=1)
        with pytest.raises(ScenarioLimitReachedError):
            registry.get_or_create("beta")
        assert list_calls == 1

        # Custom ScenarioAdmission keeps default needs_registered_count() -> True.
        seen_counts: list[int] = []

        class CountingAdmission(ScenarioAdmission):
            def check_creation(self, scenario: str, *, registered_count: int) -> None:
                seen_counts.append(registered_count)

            def admit_load(self, scenario: str, *, loaded: tuple[LoadedScenario, ...]) -> LoadAdmission:
                return LoadAdmission()

        registry.admission = CountingAdmission()
        registry.get_or_create("gamma")
        assert seen_counts == [1]
        assert list_calls == 2

        # A ScenarioLimits subclass overriding check_creation inherits count listing unless it opts out.
        subclass_counts: list[int] = []

        class CustomLimits(ScenarioLimits):
            def check_creation(self, scenario: str, *, registered_count: int) -> None:
                subclass_counts.append(registered_count)

        registry.admission = CustomLimits(max_scenarios=None)
        registry.get_or_create("delta")
        assert subclass_counts == [2]
        assert list_calls == 3

        class OptOutLimits(ScenarioLimits):
            def needs_registered_count(self) -> bool:
                return False

            def check_creation(self, scenario: str, *, registered_count: int) -> None:
                subclass_counts.append(registered_count)

        registry.admission = OptOutLimits(max_scenarios=None)
        registry.get_or_create("epsilon")
        assert subclass_counts == [2, 0]
        assert list_calls == 3
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_get_or_create_existing_unloaded_scenario_skips_duplicate_has_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = make_dispatcher(tmp_path)
    try:
        registry = dispatcher.lifecycle.registry
        registry.get_or_create("math")
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("math"))

        has_calls = 0
        original_has = registry.factory.backend_factory.has_registration

        def counting_has(scenario: str, **kwargs):
            nonlocal has_calls
            has_calls += 1
            return original_has(scenario, **kwargs)

        monkeypatch.setattr(registry.factory.backend_factory, "has_registration", counting_has)
        loaded = registry.get_or_create("math", allow_implicit_creation=False)
        assert loaded is not None
        # Only directory.has() checks registration; _resolve() skips the duplicate call.
        assert has_calls == 1
    finally:
        dispatcher.close()


# Fixes: b64e18d26
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 3), st.integers(1, 5))
def test_publication_never_refreshes_a_scenarios_idle_time(size, cycles):
    with TemporaryDirectory() as directory:
        dispatcher = make_dispatcher(Path(directory))
        try:
            registry = dispatcher.lifecycle.registry
            names = {f"scenario-{i}" for i in range(size)}
            for name in sorted(names):
                registry.get_or_create(name)
            cutoff = time.monotonic()
            for _ in range(cycles):
                publish_loaded(dispatcher.lifecycle.publisher)
                assert set(registry.unused_since(cutoff)) == names
        finally:
            dispatcher.close()


@pytest.mark.unit
@given(failures=st.integers(1, 8))
def test_a_transient_idle_check_failure_does_not_retire_the_worker(failures):
    from types import SimpleNamespace

    from sqlalchemy.exc import OperationalError

    attempts = []

    def unload(name):
        attempts.append(name)
        if name == "busy":
            raise OperationalError("SELECT", {}, OSError("database offline"))

    worker = SimpleNamespace(
        registry=SimpleNamespace(unused_since=lambda _: ("busy", "idle")),
        local_workers=SimpleNamespace(closed=SimpleNamespace(wait=lambda _: len(attempts) >= 2 * failures)),
        unload_if_idle=unload,
    )
    dispatcher_lifecycle.DispatcherLifecycle.run_idle_unload(worker, 1, 1)
    assert attempts == ["busy", "idle"] * failures
