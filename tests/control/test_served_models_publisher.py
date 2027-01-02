"""Control queues artifact selections and renews its lease without changing an engine."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event, RLock, Thread
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy.event import listen, remove
from sqlalchemy.exc import OperationalError

from reef.control.workers.served_models import (
    ControlInstance,
    ServedModelsPublisher,
    retry_delay_seconds,
    wait_for_control_lease,
)
from reef.core.artifact_selection import ArtifactSelection
from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    AUTOMATIC_RETRIES,
    CACHE_SECONDS,
    SERVING_KIND,
    SERVING_QUEUE,
    ScheduledStop,
    ServedBesideArtifact,
)
from reef.core.work.queue import WorkItem
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.store import Coordination
from reef.storage.sql.coordination import served_models as sql_served_models
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.polling import became_true, wait_for_value
from tests.support.serving import published_round


class Runtime:
    """A runtime that records stops and refuses engine access from control."""

    serves_requests = True

    def __init__(self) -> None:
        self.artifact_id = "artifact-1"
        self.base_url = "http://engine:8000"
        self.stopped: list[ServedArtifact] = []

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        raise AssertionError("control must not ask the runtime to serve an artifact")

    def stop_serving(self, served: ServedArtifact) -> None:
        self.stopped.append(served)


class Registry:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self._locks_guard = RLock()
        self._locks: dict[str, RLock] = {}
        self.scenario = SimpleNamespace(
            name="math",
            runtime=runtime,
            serves=True,
            serving_config_refusal=None,
            published_artifacts=lambda: (runtime.artifact_id, (runtime.artifact_id,)),
            artifact_selection=lambda ref=None: ArtifactSelection(
                {"weights": runtime.artifact_id if ref is None else "older-weights"}
            ),
            artifact_catalog=SimpleNamespace(served_beside=dict),
            served_serving_config=lambda: {"temperature": 0.6},
            # A scenario of weights, whose root names the training backend's model.
            components=SimpleNamespace(loaded_component="weights"),
            model="base-model",
            # The scenario uses the deployment's model.
            named_model=None,
        )

    @contextmanager
    def lock_for(self, scenario: str, *, blocking: bool = True) -> Iterator[bool]:
        with self._locks_guard:
            lock = self._locks.setdefault(scenario, RLock())
        acquired = lock.acquire(blocking=blocking)
        try:
            yield acquired
        finally:
            if acquired:
                lock.release()

    def loaded_scenarios(self) -> tuple[SimpleNamespace, ...]:
        return (self.scenario,)

    def get_settled(self, scenario: str) -> SimpleNamespace | None:
        return self.scenario if scenario == "math" else None


class Instance(ControlInstance):
    def __init__(self) -> None:
        self.lost = 0

    def control_lease_lost(self) -> None:
        self.lost += 1


def coordination(*, lease_seconds: float = 30.0) -> Coordination:
    database = SQLiteCoordinationDatabase(None)
    lease = SQLControlLease(database, lease_seconds=lease_seconds)
    queue = SQLWorkQueue(database)
    serving = SQLServedModels(queue, lease)
    return Coordination(database, queue, serving, lease, serving_requests=serving)


def fail_current_request(store: Coordination, *, now: float) -> str:
    """Let an inference worker take the current serving request and fail it for good; return its ID."""
    item = store.work_queue.take(SERVING_QUEUE, "inference", [SERVING_KIND], now=now)
    assert item is not None
    store.work_queue.fail(SERVING_QUEUE, item.id, "inference", "the engine is not ready", retryable=False, now=now)
    return item.id


def current_request(store: Coordination, name: str = "math") -> WorkItem:
    item = store.serving_requests.current_request(name)
    assert item is not None
    return item


def current_lease(store: Coordination):
    lease = store.control_lease.current()
    assert lease is not None
    return lease


def publisher_for(
    registry, store: Coordination, instance: Instance | None = None, *, name: str = "control", interval: float = 1.0
) -> ServedModelsPublisher:
    return ServedModelsPublisher(
        registry,
        store,
        instance or Instance(),
        instance_id=name,
        stop_delay_seconds=CACHE_SECONDS + 10,
        interval_seconds=interval,
    )


@pytest.mark.integration
def test_publication_survives_unload_then_replaces_beside_references_and_withdraws() -> None:
    class UnloadingRegistry(Registry):
        def __init__(self, runtime: Runtime) -> None:
            super().__init__(runtime)
            self.loaded = True

        def get_settled(self, scenario: str) -> SimpleNamespace | None:
            return super().get_settled(scenario) if self.loaded else None

    store = coordination()
    runtime = Runtime()
    registry = UnloadingRegistry(runtime)
    publisher = publisher_for(registry, store)
    publisher.acquire(now=99.0)
    assert published_round(publisher, now=100.0)
    first = current_request(store)
    assert first.state == "queued" and first.started_at is None
    assert first.payload == {
        "artifact_id": "artifact-1",
        "selection": Registry(runtime).scenario.artifact_selection().to_dict(),
        "aliases": ["artifact-1"],
        "beside": {},
        "serving_config": {"temperature": 0.6},
    }
    assert store.served_models.read_scenario("math") == {}
    assert published_round(publisher, now=100.5)
    assert current_request(store).id == first.id

    runtime.artifact_id = "artifact-2"
    assert published_round(publisher, now=101.0)
    second = current_request(store)
    assert second.id != first.id and second.payload["artifact_id"] == "artifact-2"
    superseded = store.work_queue.read(first.queue, first.id)
    assert superseded is not None and superseded.state == "failed"
    assert store.served_models.read_scenario("math") == {}
    assert runtime.stopped == []
    registry.loaded = False
    assert publisher.desired("math") is None
    assert published_round(publisher, now=102.0)
    assert current_request(store) == second
    registry.loaded = True
    registry.scenario.artifact_catalog.served_beside = lambda: {
        "older-weights": ServedBesideArtifact(
            "weights", "older-weights", ArtifactSelection({"weights": "older-weights"})
        )
    }
    assert published_round(publisher, now=103.0)
    request = current_request(store)
    assert request.id != second.id
    assert request.payload["beside"] == {
        "older-weights": {
            "selection": registry.scenario.artifact_selection(SimpleNamespace(revision="artifact-0")).to_dict(),
            "component": "weights",
        }
    }
    publisher.withdraw("math", now=104)
    assert current_request(store).payload == {}
    previous = store.work_queue.read(request.queue, request.id)
    assert previous is not None and previous.state == "failed"
    assert store.served_models.read_scenario("math") == {} and runtime.stopped == []
    publisher.stop()
    store.close()


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(2, 20), st.booleans())
@example(10, True)
@example(10, False)
def test_lease_thirds_and_expiry_fence_the_old_publisher_but_leave_engine_stops_to_inference(third, standby_first):
    store = coordination(lease_seconds=3 * third)
    runtime = Runtime()
    first, second = Instance(), Instance()
    publisher = publisher_for(Registry(runtime), store, first, name="control-1")
    publisher.acquire(now=100.0)
    epoch = publisher.lease_number
    old = ServedArtifact("artifact-0", runtime.base_url, "math-artifact-0")
    scheduled = ScheduledStop(old, 100.0 + third)
    store.served_models.schedule_stop(scheduled, control_lease_number=epoch)
    renewed_at: list[float] = []
    extend = store.control_lease.extend

    def recorded_extend(instance_id: str, *, now: float):
        renewed_at.append(now)
        return extend(instance_id, now=now)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store.control_lease, "extend", recorded_extend)
        for moment in (100, 101, 99 + third, 100 + third):
            assert published_round(publisher, now=moment)
    assert renewed_at == [100, 100 + third]
    assert store.control_lease.acquire("control-2", now=100 + third) is None
    expired = 101.0 + 4 * third
    standby = publisher_for(Registry(runtime), store, second, name="control-2")
    if not standby_first:
        # No instance took the expired lease, so the holder still has it.
        assert published_round(publisher, now=expired)
        assert store.control_lease.acquire("control-2", now=expired) is None
        expired += 3 * third + 1
    standby.acquire(now=expired)
    assert not published_round(publisher, now=expired)
    assert published_round(standby, now=expired + 1)
    assert current_lease(store).instance_id == "control-2"
    assert current_lease(store).number == epoch + 1
    assert not published_round(publisher, now=expired + 2)
    assert (first.lost, second.lost) == (1, 0)
    assert runtime.stopped == []
    assert store.served_models.due_stops(expired + 2) == (scheduled,)
    publisher.stop()
    standby.stop()
    store.close()


CLOCK_STEPS = st.floats(-7200, 7200)


@settings(max_examples=12, deadline=None)
@given(holder=CLOCK_STEPS, standby=CLOCK_STEPS, later_step=CLOCK_STEPS, step_at=st.integers(1, 100))
@example(holder=0, standby=0, later_step=-60, step_at=15)
@example(holder=0, standby=0, later_step=32, step_at=15)
@example(holder=0, standby=40, later_step=0, step_at=15)
def test_a_live_holder_keeps_the_lease_whatever_the_host_clocks_say(holder, standby, later_step, step_at):
    """The holder and the standby run on hosts whose clocks are wrong by ``holder`` and ``standby`` seconds, and the
    clock of the holder steps by ``later_step`` meanwhile. The database has its own clock."""
    store = coordination()
    lost = Instance()
    publisher = publisher_for(Registry(Runtime()), store, lost)
    now = {"true": 1_000_000.0, "host_error": holder}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store.control_lease.database, "current_time", lambda: now["true"])
        patch.setattr(time, "time", lambda: now["true"] + now["host_error"])
        patch.setattr(time, "monotonic", lambda: now["true"])
        publisher.acquire()
        for second in range(120):
            now["true"] += 1
            now["host_error"] = holder + (later_step if second >= step_at else 0)
            assert publisher.run_once()
            now["host_error"] = standby
            assert store.control_lease.acquire("standby") is None
        # The holder stops its rounds: the standby gets the lease once it ends, and the holder learns of it.
        now["true"] += store.control_lease.lease_seconds + 1
        assert store.control_lease.acquire("standby") is not None
        now["host_error"] = holder + later_step
        assert not publisher.run_once()
    assert lost.lost == 1
    publisher.stop()
    store.close()


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.integers(1, 8))
@example(1)
@example(8)
def test_automatic_backoff_is_reset_by_a_manual_retry_and_by_a_new_selection(attempts):
    runtime = Runtime()
    store = coordination(lease_seconds=4000)
    registry = Registry(runtime)
    publisher = publisher_for(registry, store)
    publisher.acquire(now=0.0)
    published_round(publisher, now=0.0)
    delays = [60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3600.0, 3600.0]
    assert [retry_delay_seconds(retries) for retries in range(len(delays))] == delays
    assert retry_delay_seconds(10_000) == 3600.0
    moment = 0.0
    for retries, delay in enumerate(delays[:attempts]):
        failed = fail_current_request(store, now=moment)
        assert published_round(publisher, now=moment + delay - 1)
        assert current_request(store).id == failed
        moment += delay
        assert published_round(publisher, now=moment)
        retried = current_request(store)
        assert retried.id != failed and retried.state == "queued"
        assert retried.metadata == {AUTOMATIC_RETRIES: retries + 1}
    fail_current_request(store, now=moment)
    assert current_request(store).metadata[AUTOMATIC_RETRIES] == attempts
    moment += 1
    publisher.publish(registry.scenario, retry_failed=True, now=moment)
    manual = current_request(store)
    assert manual.state == "queued" and manual.metadata == {}
    fail_current_request(store, now=moment)
    assert published_round(publisher, now=moment + 59)
    assert current_request(store).id == manual.id
    moment += 60
    assert published_round(publisher, now=moment)
    assert current_request(store).metadata == {AUTOMATIC_RETRIES: 1}
    fail_current_request(store, now=moment)
    runtime.artifact_id = "artifact-2"
    assert published_round(publisher, now=moment + 1)
    replaced = current_request(store)
    assert replaced.payload["artifact_id"] == "artifact-2" and replaced.metadata == {}
    publisher.stop()
    store.close()


class ManyRegistry(Registry):
    """A registry that loaded ``count`` scenarios, ``s0`` to ``s<count - 1>``, which select one artifact."""

    def __init__(self, runtime: Runtime, count: int) -> None:
        super().__init__(runtime)
        self.scenarios = {f"s{n}": SimpleNamespace(**{**vars(self.scenario), "name": f"s{n}"}) for n in range(count)}

    def loaded_scenarios(self) -> tuple[SimpleNamespace, ...]:
        return tuple(self.scenarios.values())

    def get_settled(self, scenario: str) -> SimpleNamespace | None:
        return self.scenarios.get(scenario)


@pytest.mark.integration
def test_idle_rounds_cost_the_same_for_many_scenarios_and_fallback_recovers_the_same_selections(monkeypatch) -> None:
    counts = []
    for count in (1, 3, 12):
        runtime, store = Runtime(), coordination()
        publisher = publisher_for(ManyRegistry(runtime, count), store)
        publisher.acquire(now=0.0)
        published_round(publisher, now=0.0)
        statements: list[str] = []

        def keep(*event: object, statements: list[str] = statements) -> None:
            statements.append(str(event[2]))

        listen(store.database.engine, "before_cursor_execute", keep)
        published_round(publisher, now=1.0)
        remove(store.database.engine, "before_cursor_execute", keep)
        counts.append(len(statements))
        # The next round still notices what changed in one of them.
        runtime.artifact_id = "artifact-2"
        published_round(publisher, now=2.0)
        requests = store.serving_requests.current_requests([f"s{n}" for n in range(count)])
        assert [each.payload["artifact_id"] for each in requests.values()] == ["artifact-2"] * count

        def fail(scenarios: Sequence[str], size: int = 500) -> list[list[str]]:
            raise OperationalError("SELECT", {}, OSError("the store did not answer"))

        with monkeypatch.context() as patch:
            patch.setattr(sql_served_models, "batches", fail)
            runtime.artifact_id = "artifact-3"
            assert published_round(publisher, now=3)
        for name, previous in requests.items():
            current = current_request(store, name)
            assert current.payload["artifact_id"] == "artifact-3" and current.id != previous.id
        assert store.serving_requests.current_requests(tuple(requests)) == {
            name: current_request(store, name) for name in requests
        }
        publisher.stop()
        store.close()
    assert len(set(counts)) == 1


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 16), st.integers(2, 12), st.integers(0, 11))
@example(5, 3, 1)
@example(500, 3, 1)
def test_a_corrupt_batch_entry_is_omitted_without_displacing_healthy_redeployments(list_size, count, pick):
    damaged = f"s{pick % count}"
    store = coordination(lease_seconds=4000)
    registry = ManyRegistry(Runtime(), count)
    publisher = publisher_for(registry, store)
    publisher.acquire(now=0)
    names = [*registry.scenarios, "unknown"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sql_served_models, "IN_LIST_SIZE", list_size)
        assert published_round(publisher, now=0)
        first = current_request(store, damaged)
        publisher.publish(registry.scenarios[damaged], redeploy=True, now=1)
        expected = {name: current_request(store, name) for name in registry.scenarios}
        assert expected[damaged].id != first.id
        assert store.serving_requests.current_requests(names) == expected
        assert not store.serving_requests.current_requests([])
        read = sql_served_models.item_from_row

        def fail_for_damaged(row):
            if row["scenario"] == damaged:
                raise ValueError("the payload of the scenario is no JSON")
            return read(row)

        patch.setattr(sql_served_models, "item_from_row", fail_for_damaged)
        assert store.serving_requests.current_requests(names) == {k: v for k, v in expected.items() if k != damaged}
    assert store.serving_requests.current_requests(names) == expected
    publisher.stop()
    store.close()


def renewed_after(store: Coordination, expires_at: float):
    """The check that the stored control lease expires after ``expires_at``: a renewal after that expiry was read."""
    return lambda: current_lease(store).expires_at > expires_at


class HeldRegistry(Registry):
    """Two loaded scenarios, ``math`` and ``code``. The read of the selection of ``math`` waits for ``release``, as a
    read of the artifact store waits for an upload; ``reading`` is set once it waits, and ``reads`` counts the reads.
    """

    def __init__(self, runtime: Runtime) -> None:
        super().__init__(runtime)
        self.reading, self.release = Event(), Event()
        self.reads = 0
        self.other = SimpleNamespace(**vars(self.scenario))
        self.other.name = "code"
        read = self.scenario.artifact_selection

        def held_selection(ref: object = None) -> ArtifactSelection:
            self.reads += 1
            self.reading.set()
            assert self.release.wait(60)
            return read(ref)

        self.scenario.artifact_selection = held_selection

    def loaded_scenarios(self) -> tuple[SimpleNamespace, ...]:
        return (self.scenario, self.other)

    def get_settled(self, scenario: str) -> SimpleNamespace | None:
        return {"math": self.scenario, "code": self.other}.get(scenario)


@pytest.fixture
def held() -> Iterator[HeldRegistry]:
    registry = HeldRegistry(Runtime())
    yield registry
    registry.release.set()


@pytest.mark.integration
def test_lease_renewal_survives_a_blocked_read_and_drain_then_control_transfers_at_once(held: HeldRegistry) -> None:
    # Renew every second while the read is blocked, as in the publisher lifecycle test.
    store = coordination(lease_seconds=3.0)
    instance = Instance()
    publisher = ServedModelsPublisher(
        held, store, instance, instance_id="control-1", stop_delay_seconds=60, interval_seconds=0.05
    )
    publisher.start()
    try:
        assert held.reading.wait(60)
        expires_at = current_lease(store).expires_at
        # Two renewals in a row: a round that ran before the read waited can give only the first.
        for _ in range(2):
            assert became_true(renewed_after(store, current_lease(store).expires_at), timeout_seconds=60)
        # A standby that comes after the first expiry does not get the lease.
        assert store.control_lease.acquire("control-2", now=expires_at + 0.001) is None
        # The rounds go on for the other scenario, and start no second read of this one.
        first = wait_for_value(lambda: store.serving_requests.current_request("code"))
        held.runtime.artifact_id = "artifact-2"
        assert became_true(lambda: current_request(store, "code").id != first.id, timeout_seconds=60)
        assert store.serving_requests.current_request("math") is None and held.reads == 1
        held.release.set()
        assert became_true(lambda: store.serving_requests.current_request("math") is not None, timeout_seconds=60)
        publisher.begin_stop()
        assert publisher.drain(0) is True
        assert not publisher.stopped.is_set()
        # Two renewals in a row: a round that ran before begin_stop can give only the first.
        for _ in range(2):
            assert became_true(renewed_after(store, current_lease(store).expires_at), timeout_seconds=5.0)
    finally:
        # The stop waits for the held read.
        held.release.set()
        publisher.stop()
    assert instance.lost == 0
    assert not publisher.held and publisher.thread is None
    assert current_lease(store).expires_at <= time.time()
    with pytest.raises(RuntimeError, match="released the control lease"):
        publisher.start()
    state = wait_for_control_lease(store.control_lease, "control-2", poll_seconds=0.01)
    assert (state.instance_id, state.number) == ("control-2", 2)
    store.close()


@pytest.mark.integration
@pytest.mark.parametrize("takeover", [False, True])
def test_a_blocked_publish_serializes_only_its_own_withdrawal_and_cannot_cross_a_takeover(
    held: HeldRegistry, takeover: bool
) -> None:
    store = coordination()
    instance = Instance()
    publisher = publisher_for(held, store, instance, name="control-1")
    publisher.acquire(now=100)
    main = publisher.registry.get_settled("math")
    other = publisher.registry.get_settled("code")
    assert main is not None and other is not None
    with ThreadPoolExecutor(3) as pool:
        waiting = pool.submit(publisher.publish, main, now=100)
        try:
            assert held.reading.wait(60)
            pool.submit(publisher.publish, other, now=101).result(60)
            assert current_request(store, "code").payload["artifact_id"] == "artifact-1"
            pool.submit(publisher.withdraw, "code", now=102).result(60)
            assert current_request(store, "code").payload == {}
            assert not waiting.done()
            if takeover:
                replacement = store.control_lease.acquire("control-2", now=131)
                assert replacement is not None and replacement.number == publisher.lease_number + 1
            else:
                withdrawal = pool.submit(publisher.withdraw, "math", now=103)
                assert not withdrawal.done()
        finally:
            held.release.set()
        if takeover:
            assert publisher.held
            with pytest.raises(ControlLeaseConflictError):
                waiting.result(60)
            assert store.serving_requests.current_request("math") is None
            assert not publisher.run_once(now=132) and instance.lost == 1
        else:
            waiting.result(60)
            withdrawal.result(60)
            assert current_request(store).payload == {}
    assert current_request(store, "code").payload == {}
    publisher.stop()
    store.close()


@pytest.mark.integration
def test_failed_renewal_start_allows_an_immediate_replacement_without_stale_cleanup(monkeypatch):
    store = coordination()
    publisher = ServedModelsPublisher(
        Registry(Runtime()), store, Instance(), instance_id="first", stop_delay_seconds=60
    )

    def unavailable(thread):
        raise RuntimeError("cannot start renewal thread")

    try:
        with monkeypatch.context() as failure:
            failure.setattr(Thread, "start", unavailable)
            with pytest.raises(RuntimeError, match="cannot start renewal thread"):
                publisher.start()
        replacement = publisher_for(Registry(Runtime()), store, name="replacement")
        replacement.acquire()
        assert current_lease(store).number == 2
        publisher.stop()
        assert published_round(replacement)
        assert current_request(store).state == "queued"
        assert current_lease(store).instance_id == "replacement"
        replacement.stop()
    finally:
        store.close()


def test_publish_under_registry_lock_matches_lock_order_without_deadlock() -> None:
    store = coordination()
    registry = Registry(Runtime())
    publisher = ServedModelsPublisher(registry, store, Instance(), instance_id="control-1", stop_delay_seconds=60)
    publisher.acquire(now=0.0)
    entered_desired = Event()
    release_desired = Event()
    original_desired = publisher.desired

    def blocked_desired(scenario: str):
        entered_desired.set()
        assert release_desired.wait(5.0)
        # The first publish needs the registry lock while it holds its scenario lock, as a caller of
        # ``scenario_committed`` does: with the inverted order, it would wait for the second publish forever.
        with registry.lock_for(scenario):
            return original_desired(scenario)

    second_tried = Event()
    second_got_the_lock_at_once: list[bool] = []

    def publish_under_registry_lock() -> None:
        # Try the registry lock without waiting first, so the test sees whether the first publish holds it.
        with registry.lock_for("math", blocking=False) as acquired:
            second_got_the_lock_at_once.append(acquired)
            second_tried.set()
            if acquired:
                publisher.publish(registry.scenario, now=2.0)
                return
        with registry.lock_for("math"):
            publisher.publish(registry.scenario, now=2.0)

    publisher.desired = blocked_desired  # type: ignore[method-assign]
    # Daemon threads, so that a deadlock fails the test instead of holding the interpreter at exit.
    first = Thread(target=publisher.publish, args=(registry.scenario,), kwargs={"now": 1.0}, daemon=True)
    second = Thread(target=publish_under_registry_lock, daemon=True)
    first.start()
    assert entered_desired.wait(5.0)
    second.start()
    assert second_tried.wait(5.0)
    # The first publish took the registry lock before its scenario lock, so the second one waits for it.
    assert second_got_the_lock_at_once == [False]
    release_desired.set()
    first.join(5.0)
    second.join(5.0)
    assert not first.is_alive() and not second.is_alive(), "the publishes deadlocked on the lock order"
    assert store.serving_requests.current_request("math") is not None


@pytest.mark.integration
def test_steady_state_and_retry_rounds_write_only_changes_and_redeployment_supersedes_the_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = Runtime()
    store = coordination(lease_seconds=300.0)
    registry = Registry(runtime)
    publisher = publisher_for(registry, store, name="control-1")
    request_calls: list[tuple[bool, int]] = []
    write_calls: list[int] = []
    real_request = store.serving_requests.request
    real_write = store.database.write_queues

    def tracked_request(scenario, payload, **kwargs):
        request_calls.append((kwargs.get("retry_failed", False), kwargs.get("automatic_retries", 0)))
        return real_request(scenario, payload, **kwargs)

    def tracked_write(queues):
        write_calls.append(tuple(queues))
        return real_write(queues)

    monkeypatch.setattr(store.serving_requests, "request", tracked_request)
    monkeypatch.setattr(store.database, "write_queues", tracked_write)

    publisher.acquire(now=100.0)
    assert published_round(publisher, now=100.0)
    assert len(request_calls) == 1 and len(write_calls) == 1

    # Steady-state rounds skip both serving writes and the locks of queue counters.
    assert published_round(publisher, now=101.0)
    assert published_round(publisher, now=199.9)
    assert len(request_calls) == 1 and len(write_calls) == 1

    # A failed matching request waits until its retry delay ends.
    fail_current_request(store, now=150.0)
    writes_after_fail = len(write_calls)
    assert published_round(publisher, now=209.0)
    assert len(request_calls) == 1 and len(write_calls) == writes_after_fail

    # A payload change replaces an unrelated failed request without carrying retry flags.
    runtime.artifact_id = "artifact-2"
    assert published_round(publisher, now=209.5)
    assert request_calls[-1] == (False, 0)
    replaced = current_request(store)
    assert replaced.payload["artifact_id"] == "artifact-2" and replaced.metadata == {}

    # A due automatic retry of the new matching payload runs once the delay elapses.
    fail_current_request(store, now=209.5)
    assert published_round(publisher, now=269.5)
    assert request_calls[-1] == (True, 1)
    assert current_request(store).metadata == {AUTOMATIC_RETRIES: 1}

    # Explicit redeploy bypasses the no-op early return.
    previous = current_request(store)
    scenario = publisher.registry.get_settled("math")
    assert scenario is not None
    publisher.publish(scenario, redeploy=True, now=270)
    renewed = current_request(store)
    assert renewed.id != previous.id and isinstance(renewed.payload["redeploy"], int)
    assert renewed.payload == {**previous.payload, "redeploy": renewed.payload["redeploy"]}
    assert renewed.metadata == {}
    assert len(request_calls) == 4
    publisher.stop()
    assert publisher.lease is None
    store.close()


# Fixes: 533f5bb56
@settings(max_examples=5, deadline=None)
@given(st.integers(2, 4), st.integers(1, 1000))
@example(4, 36)
def test_the_lease_outlives_repeated_renewals_during_a_blocked_publish(renewals, epoch):
    held = HeldRegistry(Runtime())
    store = coordination(lease_seconds=1.5)
    publisher = ServedModelsPublisher(
        held, store, Instance(), instance_id=f"control-{epoch}", stop_delay_seconds=60, interval_seconds=0.02
    )
    # Keep the blocked artifact read on a real worker. Advance the lease clock one renewal at a time.
    publisher.acquire(now=epoch)
    try:
        assert publisher.run_once(now=epoch)
        assert held.reading.wait(15)
        expires = current_lease(store).expires_at
        for step in range(1, renewals + 1):
            now = epoch + step * 0.5
            assert publisher.run_once(now=now)
            assert current_lease(store).expires_at == now + 1.5
        assert store.control_lease.acquire("standby", now=max(now, expires + 0.001)) is None
        assert held.reads == 1 and store.serving_requests.current_request("math") is None
    finally:
        held.release.set()
        publisher.stop()
        store.close()


# Fixes: cafa64999
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=8))
@example([(True, False), (False, False), (True, True), (False, True)])
def test_every_publish_and_withdraw_enters_the_registry_before_the_scenario_lock(actions):
    """A commit already holds a registry lock. Check both paths at each scenario lock acquisition."""
    order = []

    class ObservedRegistry(Registry):
        @contextmanager
        def lock_for(self, scenario, *, blocking=True):
            with super().lock_for(scenario, blocking=blocking) as held:
                order.append(scenario)
                try:
                    yield held
                finally:
                    order.pop()

    registry = ObservedRegistry(Runtime())
    observed = []

    class ScenarioLock:
        def __enter__(self):
            observed.append(tuple(order))

        def __exit__(self, *args):
            assert observed[-1] == tuple(order)

    store = coordination()
    try:
        publisher = ServedModelsPublisher(registry, store, Instance(), instance_id="control-1", stop_delay_seconds=60)
        publisher.acquire(now=0.0)
        publisher.scenario_locks["math"] = ScenarioLock()
        for i, (publish, under_lock) in enumerate(actions, 1):
            with registry.lock_for("math") if under_lock else nullcontext():
                if publish:
                    publisher.publish(registry.scenario, now=float(i))
                else:
                    publisher.withdraw("math", now=float(i))
            assert observed[-1] == ("math",) * (1 + int(under_lock))
            assert not order
            queued = store.serving_requests.current_request("math")
            if publish:
                assert queued.payload["artifact_id"] == "artifact-1"
            else:
                assert queued is None or queued.payload == {}
        assert len(observed) == len(actions)
    finally:
        store.close()
