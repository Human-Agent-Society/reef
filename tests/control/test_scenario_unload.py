"""Idle scenarios unload and load again. Admission limits the scenarios that a service registers and loads."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Semaphore, Thread
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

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
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import TEST_METHOD
from tests.support.polling import wait_until
from tests.support.runtime_stubs import StubTrainingComponent, harness_live_objects
from tests.support.serving import publish_loaded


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
        assert self.checkpoint_root is not None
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
def test_reloading_after_each_step_preserves_artifacts_records_and_training_progress(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, backend=StepJobs(tmp_path / "candidates"))
    try:
        for index in (1, 2):
            dispatcher.records.accept_records(scored_pair("math", index))
        pending = dispatcher.lifecycle.registry.require("math")
        assert pending.trainer.trains and not pending.trainer.holds_waiting_work()
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("math"))
        assert loaded_names(dispatcher) == []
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
        assert [row["agent_record_id"] for row in dispatcher.records.read_records("math")["records"]] == [
            "i1",
            "r1",
            "i2",
            "r2",
        ]
        # The reloaded scenario trains on, with a new local worker.
        second = trained(dispatcher, "math", 2)
        assert second is after
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("math"))
        resumed = dispatcher.lifecycle.registry.get_or_create("math", allow_implicit_creation=False)
        assert resumed is not None and resumed.commit_number == 6
        assert [row["agent_record_id"] for row in dispatcher.records.read_records("math")["records"]] == [
            "i1",
            "r1",
            "i2",
            "r2",
        ]
        assert len(resumed.store.history()) == 6
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_publishing_does_not_keep_idle_scenarios_loaded_or_lose_their_records(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, idle_unload_seconds=0.05)
    try:
        current = dispatcher.lifecycle.registry.get_or_create("math")
        assert current is not None
        use = current.operations.start("ingest/write")
        try:
            dispatcher.records.accept_record(scored_pair("math", 1)[0])
            cutoff = time.monotonic()
            publisher = dispatcher.lifecycle.publisher
            assert publisher is not None and publisher.held
            publish_loaded(publisher)
            assert dispatcher.lifecycle.registry.unused_since(cutoff) == ("math",)
            assert not dispatcher.lifecycle.unload_if_idle("math")
        finally:
            use.finish(succeeded=True)
        wait_until(lambda: loaded_names(dispatcher) == [])
        reloaded = dispatcher.lifecycle.registry.get_or_create("math", allow_implicit_creation=False)
        assert reloaded is not None and reloaded is not current
        assert [row["agent_record_id"] for row in dispatcher.records.read_records("math")["records"]] == ["i1"]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_queued_work_keeps_its_instance_until_the_running_job_commits(tmp_path, monkeypatch):
    backend = StepJobs(tmp_path / "candidates")
    dispatcher = make_dispatcher(tmp_path, backend=backend)
    try:
        backend.block = True
        registry = dispatcher.lifecycle.registry
        with monkeypatch.context() as patch:
            patch.setattr(dispatcher.lifecycle.local_workers, "cycles_run", lambda: False)
            current = registry.get_or_create("math")
            assert current is not None and current.training_requests is not None
            assert not current.trainer.holds_waiting_work()
            current.training_requests.file(TrainingRequest.from_json(train_body(), request_id="request-1"))
            current.refresh_requests()
            assert current.trainer.holds_waiting_work()
            assert not dispatcher.lifecycle.scenario_is_idle(current)
            assert not dispatcher.lifecycle.unload_if_idle("math")
            assert loaded_names(dispatcher) == ["math"]
        dispatcher.records.accept_request("math", train_body(), request_id="request-2")
        assert backend.started.wait(10)
        assert not dispatcher.lifecycle.unload_if_idle("math") and registry.require("math") is current
        backend.resume.set()
        wait_until(lambda: current.commit_number == 6 and not current.trainer.holds_waiting_work(), timeout_seconds=30)
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("math"))
        assert len(backend.submitted) == 2 and not loaded_names(dispatcher)
        assert registry.get_or_create("math").commit_number == 6
    finally:
        backend.resume.set()
        dispatcher.close()


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(
    st.lists(st.tuples(st.sampled_from(["request", "load", "unload"]), st.sampled_from(["a", "b", "c"])), max_size=8)
)
@example([("request", "a"), ("load", "b")])
@example([("request", "a"), ("unload", "a")])
def test_a_scenario_stays_loaded_until_its_trainer_took_every_queued_request(steps):
    with TemporaryDirectory() as root:
        dispatcher = make_dispatcher(
            Path(root), backend=StepJobs(Path(root) / "c"), admission=ScenarioLimits(max_loaded_scenarios=2)
        )
        try:
            # No worker runs, so each request is only in the queue, as in the moment before its worker reads it.
            dispatcher.stop_local_cycles()
            waiting: set[str] = set()
            for index, (step, name) in enumerate(steps):
                try:
                    if step == "unload":
                        assert not (dispatcher.lifecycle.unload_if_idle(name) and name in waiting)
                    else:
                        dispatcher.lifecycle.create_scenario(name)
                        if step == "request":
                            dispatcher.records.accept_request(name, train_body(), request_id=f"request-{index}")
                            waiting.add(name)
                except ScenarioCapacityFullError:
                    assert len(waiting) == 2 and name not in waiting
                assert waiting <= set(loaded_names(dispatcher))
        finally:
            dispatcher.close()


@pytest.mark.integration
def test_recipe_rounds_and_inflight_locks_delay_eviction_until_every_owner_is_done(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path)
    try:
        # The test writes the runs and rounds itself: the dispatcher's loop must not step them.
        assert dispatcher.lifecycle.round_loop is not None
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
        with ThreadPoolExecutor(max_workers=1) as pool:
            for lock in (
                dispatcher.lifecycle.registry.lock_for("math"),
                dispatcher.lifecycle.local_workers.cycle_lock("math"),
            ):
                with lock:
                    assert pool.submit(dispatcher.lifecycle.unload_if_idle, "math").result(timeout=2) is False
                    assert loaded_names(dispatcher) == ["math"]
            wait_until(lambda: pool.submit(dispatcher.lifecycle.unload_if_idle, "math").result(timeout=2))
        assert not loaded_names(dispatcher)
        resumed = dispatcher.lifecycle.registry.get_or_create("math")
        assert resumed is not None and resumed is not current
        assert not scenario_recipe_runs(resumed).need_steps()
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_preload_retries_only_after_an_active_measurement_releases_capacity(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dispatcher_lifecycle, "PRELOAD_RETRY_SECONDS", 0.05)
    dispatcher = make_dispatcher(tmp_path, admission=ScenarioLimits(max_loaded_scenarios=1))
    try:
        dispatcher.lifecycle.registry.get_or_create("b")
        wait_until(lambda: dispatcher.lifecycle.unload_if_idle("b"))
        busy = dispatcher.lifecycle.registry.get_or_create("a")
        assert busy is not None
        measurement = busy.operations.start("ingest/write")
        assert not dispatcher.lifecycle.unload_if_idle("a")
        with pytest.raises(ScenarioCapacityFullError) as conflict:
            dispatcher.lifecycle.registry.get_or_create("b")
        assert conflict.value.retry_after_seconds > 0
        refused = Event()
        registry = dispatcher.lifecycle.registry
        original = registry.get_or_create

        def attempt(*args, **kwargs):
            try:
                return original(*args, **kwargs)
            except ScenarioCapacityFullError:
                refused.set()
                raise

        monkeypatch.setattr(registry, "get_or_create", attempt)
        preload = Thread(target=dispatcher.lifecycle.preload_scenarios, args=(("b",),), daemon=True)
        preload.start()
        assert refused.wait(10) and preload.is_alive()
        assert loaded_names(dispatcher) == ["a"]

        measurement.finish(succeeded=True)
        preload.join(10)
        assert not preload.is_alive() and loaded_names(dispatcher) == ["b"]
        assert registry.get_or_create("b", allow_implicit_creation=False) is not None
        assert [r["scenario"] for r in dispatcher.scenarios.list()] == ["a", "b"]
    finally:
        dispatcher.close()


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=6))
@example(["a", "b", "a", "c"])
def test_load_pressure_evicts_only_the_oldest_and_registration_limits_persist(order):
    with TemporaryDirectory() as root:
        tmp_path = Path(root)
        storage = SQLiteScenarioStorage(tmp_path / "records")
        dispatcher = make_dispatcher(
            tmp_path, admission=ScenarioLimits(max_loaded_scenarios=2, max_scenarios=3), storage=storage
        )
        registry = dispatcher.lifecycle.registry
        try:
            recent = []
            registered = set()
            for name in [*order, "a", "b", "c"]:
                assert registry.get_or_create(name) is not None
                if name in recent:
                    recent.remove(name)
                recent = [*recent[-1:], name]
                registered.add(name)
                assert loaded_names(dispatcher) == sorted(recent)
                assert [row["scenario"] for row in dispatcher.scenarios.list()] == sorted(registered)
            wait_until(lambda: dispatcher.lifecycle.unload_if_idle("c"))
            backend = registry.factory.backend_factory
            with patch.object(backend, "has_registration", wraps=backend.has_registration) as lookup:
                assert registry.get_or_create("c", allow_implicit_creation=False) is not None
                assert lookup.call_count == 1
            with pytest.raises(ScenarioLimitReachedError, match=r"reef\.max-scenarios"):
                registry.get_or_create("overflow")
            with pytest.raises(ScenarioLimitReachedError):
                dispatcher.lifecycle.create_scenario("overflow")
            assert not dispatcher.scenarios.has("overflow")
            assert storage.read_settings("overflow") == ScenarioSettings()
            assert [row["scenario"] for row in dispatcher.scenarios.list()] == ["a", "b", "c"]
        finally:
            dispatcher.close()


@pytest.mark.integration
def test_concurrent_contenders_share_the_limit_and_a_later_load_can_use_the_slot(tmp_path):
    class SlowLoads(ScenarioLimits):
        def admit_load(self, scenario: str, *, loaded: tuple[LoadedScenario, ...]) -> LoadAdmission:
            admission = super().admit_load(scenario, loaded=loaded)
            time.sleep(0.05)
            return admission

    dispatcher = make_dispatcher(tmp_path, admission=SlowLoads(max_loaded_scenarios=1))
    registry = dispatcher.lifecycle.registry
    ready = Barrier(3)

    def load(name):
        ready.wait(timeout=5)
        try:
            return registry.get_or_create(name)
        except ScenarioCapacityFullError as exc:
            assert exc.retry_after_seconds > 0
            return None

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            outcomes = list(pool.map(load, ("a", "b", "c")))
        (winner,) = loaded_names(dispatcher)
        assert registry.require(winner) in outcomes

        def admit_next():
            try:
                return registry.get_or_create("next") is not None
            except ScenarioCapacityFullError:
                return False

        wait_until(admit_next)
        assert loaded_names(dispatcher) == ["next"]
        assert dispatcher.scenarios.has(winner)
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


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(
    limit=st.integers(1, 4),
    registered=st.integers(0, 2),
    creations=st.lists(st.booleans(), min_size=2, max_size=6),
)
@example(limit=1, registered=0, creations=[True, True])
@example(limit=2, registered=1, creations=[False, True, True])
def test_creations_at_the_same_time_keep_the_scenario_limit(
    limit: int, registered: int, creations: list[bool]
) -> None:
    """``creations`` says of each concurrent creation whether it succeeds once admission let it go on."""
    with TemporaryDirectory() as root:
        dispatcher = make_dispatcher(Path(root), admission=ScenarioLimits(max_scenarios=limit))
        registry = dispatcher.lifecycle.registry
        before = min(registered, limit)
        answered = Semaphore(0)
        proceed = Event()
        real_load = registry.factory.load_or_create

        def load(name, *args, **kwargs):
            answered.release()
            assert proceed.wait(10)
            if name.startswith("bad"):
                raise OSError("the creation failed")
            return real_load(name, *args, **kwargs)

        def create(name: str) -> str:
            try:
                dispatcher.lifecycle.create_scenario(name)
            except ScenarioLimitReachedError:
                answered.release()
                return "refused"
            except OSError:
                if not name.startswith("bad"):
                    raise
                return "failed"
            return "created"

        try:
            for index in range(before):
                dispatcher.lifecycle.create_scenario(f"old-{index}")
            names = [f"{'good' if good else 'bad'}-{index}" for index, good in enumerate(creations)]
            with patch.object(registry.factory, "load_or_create", load), ThreadPoolExecutor(len(names)) as pool:
                answers = [pool.submit(create, name) for name in names]
                # Every creation has its answer of admission before the first one registers its scenario.
                for _ in names:
                    assert answered.acquire(timeout=10)
                proceed.set()
                results = [answer.result(10) for answer in answers]
            assert len(names) - results.count("refused") == min(len(names), limit - before)
            kept = len(dispatcher.scenarios.names())
            assert kept == before + results.count("created") <= limit
            # A creation that failed gave its place back.
            assert [create(f"new-{index}") for index in range(limit - kept)] == ["created"] * (limit - kept)
            assert create("over") == "refused"
        finally:
            proceed.set()
            dispatcher.close()


@pytest.mark.integration
def test_admission_reads_registration_counts_only_when_the_policy_needs_them(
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
        for name in ("alpha", "gamma", "delta", "epsilon"):
            wait_until(partial(dispatcher.lifecycle.unload_if_idle, name))
            assert registry.get_or_create(name, allow_implicit_creation=False) is not None
        assert list_calls == 3 and subclass_counts == [2, 0] and seen_counts == [1]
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


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 8), st.integers(1, 4))
@example(8, 1)
def test_maintenance_recovers_each_failed_name_without_skipping_its_neighbors(failures, neighbors):
    from types import SimpleNamespace

    from sqlalchemy.exc import OperationalError

    attempts = []

    def unload(name):
        attempts.append(name)
        if name == "busy" and attempts.count(name) <= failures:
            raise OperationalError("SELECT", {}, OSError("database offline"))

    names = ["busy", *[f"idle-{i}" for i in range(neighbors)]]
    worker = SimpleNamespace(
        registry=SimpleNamespace(unused_since=lambda _: tuple(names)),
        local_workers=SimpleNamespace(
            closed=SimpleNamespace(wait=lambda _: len(attempts) >= len(names) * (failures + 1))
        ),
        unload_if_idle=unload,
    )
    dispatcher_lifecycle.DispatcherLifecycle.run_idle_unload(worker, 1, 1)
    assert attempts == names * (failures + 1)
