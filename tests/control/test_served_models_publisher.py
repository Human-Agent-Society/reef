"""Control queues artifact selections and renews its lease without changing an engine."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event, RLock, Thread
from types import SimpleNamespace

import pytest
from sqlalchemy.event import listen, remove
from sqlalchemy.exc import OperationalError
from tests.support.polling import became_true, wait_for_value
from tests.support.serving import published_round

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
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.store import Coordination
from reef.storage.sql.coordination import served_models as sql_served_models
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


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

    def get_optional(self, scenario: str) -> SimpleNamespace | None:
        return self.scenario if scenario == "math" else None


class EmptyRegistry(Registry):
    """A registry that has loaded no scenario yet."""

    def loaded_scenarios(self) -> tuple[SimpleNamespace, ...]:
        return ()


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
    store.work_queue.fail(SERVING_QUEUE, item.id, "inference", "the engine is not ready", retryable=False, now=now)
    return item.id


@pytest.mark.unit
def test_control_queues_the_selected_artifact_without_publishing_a_ready_route() -> None:
    runtime = Runtime()
    store = coordination()
    publisher = ServedModelsPublisher(
        Registry(runtime),
        store,
        Instance(),
        instance_id="control-1",
        stop_delay_seconds=CACHE_SECONDS + 10,
    )
    publisher.acquire(now=99.0)
    assert published_round(publisher, now=100.0)
    first = store.serving_requests.current_request("math")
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
    assert store.serving_requests.current_request("math").id == first.id

    runtime.artifact_id = "artifact-2"
    assert published_round(publisher, now=101.0)
    second = store.serving_requests.current_request("math")
    assert second.id != first.id and second.payload["artifact_id"] == "artifact-2"
    assert store.work_queue.read(first.queue, first.id).state == "failed"
    assert store.served_models.read_scenario("math") == {}
    assert runtime.stopped == []


@pytest.mark.unit
def test_control_queues_beside_artifacts_as_references_and_withdraws_the_current_request() -> None:
    runtime = Runtime()
    registry = Registry(runtime)
    registry.scenario.artifact_catalog.served_beside = lambda: {
        "older-weights": ServedBesideArtifact(
            "weights", "older-weights", ArtifactSelection({"weights": "older-weights"})
        )
    }
    store = coordination()
    publisher = ServedModelsPublisher(registry, store, Instance(), instance_id="control", stop_delay_seconds=60)
    publisher.acquire(now=0)
    published_round(publisher, now=1)
    request = store.serving_requests.current_request("math")
    assert request.payload["beside"] == {
        "older-weights": {
            "selection": registry.scenario.artifact_selection(SimpleNamespace(revision="artifact-0")).to_dict(),
            "component": "weights",
        }
    }
    publisher.withdraw("math", now=2)
    assert store.serving_requests.current_request("math").payload == {}
    assert store.work_queue.read(request.queue, request.id).state == "failed"


@pytest.mark.unit
def test_a_standby_takes_over_when_the_lease_expires_and_the_old_instance_stops_its_work() -> None:
    store = coordination()
    registry = Registry(Runtime())
    first, second = Instance(), Instance()
    active = ServedModelsPublisher(
        registry,
        store,
        first,
        instance_id="control-1",
        stop_delay_seconds=60,
    )
    active.acquire(now=100.0)
    assert published_round(active, now=100.0)
    assert store.control_lease.acquire("control-2", now=110.0) is None
    standby = ServedModelsPublisher(registry, store, second, instance_id="control-2", stop_delay_seconds=60)
    standby.acquire(now=131.0)
    assert published_round(standby, now=131.0)
    assert store.control_lease.current().instance_id == "control-2"
    assert not published_round(active, now=132.0)
    assert (first.lost, second.lost) == (1, 0)


@pytest.mark.unit
def test_a_stopped_instance_releases_the_lease_so_the_next_one_starts_at_once() -> None:
    store = coordination()
    active = ServedModelsPublisher(
        Registry(Runtime()), store, Instance(), instance_id="control-1", stop_delay_seconds=60
    )
    active.acquire()
    assert published_round(active)
    active.stop()
    state = wait_for_control_lease(store.control_lease, "control-2", poll_seconds=0.01)
    assert (state.instance_id, state.number) == ("control-2", 2)


@pytest.mark.unit
def test_an_instance_whose_lease_expired_while_it_started_stops_at_its_first_round() -> None:
    store = coordination()
    instance = Instance()
    publisher = ServedModelsPublisher(
        Registry(Runtime()), store, instance, instance_id="control-1", stop_delay_seconds=60
    )
    publisher.acquire(now=100.0)
    assert store.control_lease.acquire("control-2", now=131.0) is not None
    assert not published_round(publisher, now=132.0)
    assert instance.lost == 1


@pytest.mark.unit
def test_an_expired_owner_cannot_renew_a_loaded_trainer_into_a_new_epoch() -> None:
    store = coordination()
    instance = Instance()
    publisher = ServedModelsPublisher(
        Registry(Runtime()), store, instance, instance_id="control", stop_delay_seconds=60
    )
    publisher.acquire(now=100.0)
    first_number = publisher.lease_number
    assert not published_round(publisher, now=131.0)
    assert instance.lost == 1
    assert store.control_lease.acquire("next", now=131.0).number == first_number + 1


@pytest.mark.unit
def test_control_leaves_scheduled_engine_stops_to_inference() -> None:
    runtime = Runtime()
    store = coordination()
    old = ServedArtifact("artifact-0", runtime.base_url, "math-artifact-0")
    former = store.control_lease.acquire("control-1", now=100.0)
    store.served_models.schedule_stop(ScheduledStop(old, 110.0), control_lease_number=former.number)
    publisher = ServedModelsPublisher(
        EmptyRegistry(runtime),
        store,
        Instance(),
        instance_id="control-2",
        stop_delay_seconds=60,
    )
    publisher.acquire(now=131.0)
    assert published_round(publisher, now=131.0)
    assert runtime.stopped == []
    assert store.served_models.due_stops(131.0) == (ScheduledStop(old, 110.0),)


@pytest.mark.unit
def test_control_retries_a_failed_request_after_a_delay_that_doubles_up_to_an_hour() -> None:
    runtime = Runtime()
    store = coordination(lease_seconds=4000)
    publisher = ServedModelsPublisher(
        Registry(runtime), store, Instance(), instance_id="control", stop_delay_seconds=60
    )
    publisher.acquire(now=0.0)
    published_round(publisher, now=0.0)
    delays = [60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3600.0, 3600.0]
    assert [retry_delay_seconds(retries) for retries in range(len(delays))] == delays
    assert retry_delay_seconds(10_000) == 3600.0
    moment = 0.0
    for retries, delay in enumerate(delays):
        failed = fail_current_request(store, now=moment)
        assert published_round(publisher, now=moment + delay - 1)
        assert store.serving_requests.current_request("math").id == failed
        moment += delay
        assert published_round(publisher, now=moment)
        retried = store.serving_requests.current_request("math")
        assert retried.id != failed and retried.state == "queued"
        assert retried.metadata == {AUTOMATIC_RETRIES: retries + 1}

    # A failed request whose payload is no longer desired is replaced at once, with no retry count.
    fail_current_request(store, now=moment)
    runtime.artifact_id = "artifact-2"
    assert published_round(publisher, now=moment + 1)
    replaced = store.serving_requests.current_request("math")
    assert replaced.payload["artifact_id"] == "artifact-2" and replaced.metadata == {}


class ManyRegistry(Registry):
    """A registry that loaded ``count`` scenarios, ``s0`` to ``s<count - 1>``, which select one artifact."""

    def __init__(self, runtime: Runtime, count: int) -> None:
        super().__init__(runtime)
        self.scenarios = {f"s{n}": SimpleNamespace(**{**vars(self.scenario), "name": f"s{n}"}) for n in range(count)}

    def loaded_scenarios(self) -> tuple[SimpleNamespace, ...]:
        return tuple(self.scenarios.values())

    def get_optional(self, scenario: str) -> SimpleNamespace | None:
        return self.scenarios.get(scenario)


@pytest.mark.unit
def test_a_round_of_idle_scenarios_reads_the_store_as_often_for_many_as_for_one() -> None:
    counts = []
    for count in (1, 12):
        runtime, store = Runtime(), coordination()
        publisher = ServedModelsPublisher(
            ManyRegistry(runtime, count), store, Instance(), instance_id="control", stop_delay_seconds=60
        )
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
    assert counts[0] == counts[1]


@pytest.mark.unit
def test_a_round_whose_read_of_all_requests_fails_publishes_each_scenario_alone(monkeypatch) -> None:
    runtime, store = Runtime(), coordination()
    publisher = ServedModelsPublisher(
        ManyRegistry(runtime, 3), store, Instance(), instance_id="control", stop_delay_seconds=60
    )
    publisher.acquire(now=0.0)
    published_round(publisher, now=0.0)
    names = ["s0", "s1", "s2"]

    def fail(scenarios: Sequence[str], size: int = 500) -> list[list[str]]:
        raise OperationalError("SELECT", {}, OSError("the store did not answer"))

    # The read of all the requests fails; the read of each request alone does not use ``batches``.
    monkeypatch.setattr(sql_served_models, "batches", fail)
    runtime.artifact_id = "artifact-2"
    published_round(publisher, now=1.0)
    monkeypatch.undo()
    requests = [store.serving_requests.current_request(name) for name in names]
    assert [None if each is None else each.payload["artifact_id"] for each in requests] == ["artifact-2"] * 3


@pytest.mark.unit
@pytest.mark.parametrize("list_size", [5, 500])
def test_a_store_gives_the_current_request_of_each_scenario_that_has_one(monkeypatch, list_size: int) -> None:
    # With a list size of 5, each statement looks up one scenario.
    monkeypatch.setattr(sql_served_models, "IN_LIST_SIZE", list_size)
    store = coordination(lease_seconds=4000)
    registry = ManyRegistry(Runtime(), 3)
    publisher = ServedModelsPublisher(registry, store, Instance(), instance_id="control", stop_delay_seconds=60)
    publisher.acquire(now=0.0)
    published_round(publisher, now=0.0)
    publisher.publish(registry.scenarios["s1"], redeploy=True, now=1.0)
    names = ["s0", "s1", "s2", "unknown"]
    assert store.serving_requests.current_requests(names) == {
        name: store.serving_requests.current_request(name) for name in names[:3]
    }
    assert store.serving_requests.current_requests([]) == {}


@pytest.mark.unit
def test_a_request_that_does_not_read_leaves_only_its_scenario_out(monkeypatch) -> None:
    store = coordination(lease_seconds=4000)
    publisher = ServedModelsPublisher(
        ManyRegistry(Runtime(), 3), store, Instance(), instance_id="control", stop_delay_seconds=60
    )
    publisher.acquire(now=0.0)
    published_round(publisher, now=0.0)
    read = sql_served_models.item_from_row

    def fail_for_s1(row):
        if row["scenario"] == "s1":
            raise ValueError("the payload of s1 is no JSON")
        return read(row)

    monkeypatch.setattr(sql_served_models, "item_from_row", fail_for_s1)
    assert sorted(store.serving_requests.current_requests(["s0", "s1", "s2"])) == ["s0", "s2"]


@pytest.mark.unit
def test_a_manual_retry_starts_at_once_and_resets_the_delay() -> None:
    store = coordination(lease_seconds=4000)
    registry = Registry(Runtime())
    publisher = ServedModelsPublisher(registry, store, Instance(), instance_id="control", stop_delay_seconds=60)
    publisher.acquire(now=0.0)
    published_round(publisher, now=0.0)
    fail_current_request(store, now=0.0)
    published_round(publisher, now=60.0)
    fail_current_request(store, now=60.0)
    assert store.serving_requests.current_request("math").metadata == {AUTOMATIC_RETRIES: 1}

    # Activate and restore publish with retry_failed: the retry starts before the 120 s delay ends.
    publisher.publish(registry.scenario, retry_failed=True, now=61.0)
    manual = store.serving_requests.current_request("math")
    assert manual.state == "queued" and manual.metadata == {}
    fail_current_request(store, now=61.0)
    published_round(publisher, now=120.0)
    assert store.serving_requests.current_request("math").id == manual.id
    published_round(publisher, now=121.0)
    assert store.serving_requests.current_request("math").metadata == {AUTOMATIC_RETRIES: 1}


@pytest.mark.unit
def test_unloading_a_scenario_before_desired_keeps_its_published_request() -> None:
    class UnloadingRegistry(Registry):
        def __init__(self, runtime: Runtime) -> None:
            super().__init__(runtime)
            self.loaded = True

        def get_optional(self, scenario: str) -> SimpleNamespace | None:
            return super().get_optional(scenario) if self.loaded else None

    store = coordination()
    registry = UnloadingRegistry(Runtime())
    publisher = ServedModelsPublisher(registry, store, Instance(), instance_id="control", stop_delay_seconds=60)
    publisher.acquire(now=0.0)
    assert published_round(publisher, now=0.0)
    published = store.serving_requests.current_request("math")
    assert published is not None and published.payload["artifact_id"] == "artifact-1"

    # The scenario unloads after loaded_scenarios() snapshots it and before desired() reads it.
    registry.loaded = False
    assert publisher.desired("math") is None
    assert published_round(publisher, now=1.0)
    assert store.serving_requests.current_request("math").id == published.id


def renewed_after(store: Coordination, expires_at: float):
    """The check that the stored control lease expires after ``expires_at``: a renewal after that expiry was read."""
    return lambda: store.control_lease.current().expires_at > expires_at


@pytest.mark.unit
def test_a_publisher_renews_its_lease_until_stop_then_releases_it_and_does_not_start_again() -> None:
    # The publisher renews once in each third of the lease; a slow machine still renews within the other two.
    store = coordination(lease_seconds=3.0)
    publisher = ServedModelsPublisher(
        Registry(Runtime()),
        store,
        Instance(),
        instance_id="control-1",
        stop_delay_seconds=CACHE_SECONDS + 10,
        interval_seconds=0.05,
    )
    publisher.start()
    # The other workers of the process drain: the publisher still renews the lease.
    publisher.begin_stop()
    assert publisher.drain(0) is True
    assert not publisher.stopped.is_set()
    # Two renewals in a row: a round that ran before begin_stop can give only the first.
    for _ in range(2):
        assert became_true(renewed_after(store, store.control_lease.current().expires_at), timeout_seconds=5.0)
    publisher.stop()
    assert not publisher.held and publisher.thread is None
    assert store.control_lease.current().expires_at <= time.time()
    with pytest.raises(RuntimeError, match="released the control lease"):
        publisher.start()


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

    def get_optional(self, scenario: str) -> SimpleNamespace | None:
        return {"math": self.scenario, "code": self.other}.get(scenario)


@pytest.fixture
def held() -> Iterator[HeldRegistry]:
    registry = HeldRegistry(Runtime())
    yield registry
    registry.release.set()


@pytest.mark.unit
def test_a_scenario_whose_store_read_waits_does_not_stop_the_renewal_of_the_lease(held: HeldRegistry) -> None:
    store = coordination()
    instance = Instance()
    publisher = ServedModelsPublisher(
        held, store, instance, instance_id="control-1", stop_delay_seconds=60, interval_seconds=0.05
    )
    publisher.start()
    try:
        assert held.reading.wait(60)
        expires_at = store.control_lease.current().expires_at
        # Two renewals in a row: a round that ran before the read waited can give only the first.
        for _ in range(2):
            assert became_true(renewed_after(store, store.control_lease.current().expires_at), timeout_seconds=60)
        # A standby that comes after the first expiry does not get the lease.
        assert store.control_lease.acquire("control-2", now=expires_at + 0.001) is None
        # The rounds go on for the other scenario, and start no second read of this one.
        first = wait_for_value(lambda: store.serving_requests.current_request("code"))
        held.runtime.artifact_id = "artifact-2"
        assert became_true(lambda: store.serving_requests.current_request("code").id != first.id, timeout_seconds=60)
        assert store.serving_requests.current_request("math") is None and held.reads == 1
        held.release.set()
        assert became_true(lambda: store.serving_requests.current_request("math") is not None, timeout_seconds=60)
    finally:
        # The stop waits for the held read.
        held.release.set()
        publisher.stop()
    assert instance.lost == 0


@pytest.mark.unit
def test_a_scenario_whose_store_read_waits_holds_up_no_publish_or_withdrawal_of_another(held: HeldRegistry) -> None:
    store = coordination()
    publisher = ServedModelsPublisher(held, store, Instance(), instance_id="control-1", stop_delay_seconds=60)
    publisher.acquire()
    with ThreadPoolExecutor(3) as pool:
        waiting = pool.submit(publisher.publish, held.scenario)
        try:
            assert held.reading.wait(60)
            pool.submit(publisher.publish, held.other).result(60)
            assert store.serving_requests.current_request("code").payload["artifact_id"] == "artifact-1"
            pool.submit(publisher.withdraw, "code").result(60)
            assert store.serving_requests.current_request("code").payload == {}
            # The withdrawal of the scenario itself waits, so that the older selection does not follow it.
            withdrawal = pool.submit(publisher.withdraw, "math")
            assert not waiting.done() and not withdrawal.done()
        finally:
            held.release.set()
        waiting.result(60)
        withdrawal.result(60)
    assert store.serving_requests.current_request("math").payload == {}


@pytest.mark.unit
def test_a_publish_that_outlives_the_lease_writes_nothing(held: HeldRegistry) -> None:
    store = coordination()
    instance = Instance()
    publisher = ServedModelsPublisher(held, store, instance, instance_id="control-1", stop_delay_seconds=60)
    publisher.acquire(now=100.0)
    with ThreadPoolExecutor(2) as pool:
        waiting = pool.submit(publisher.publish, held.scenario, now=100.0)
        try:
            assert held.reading.wait(60)
            assert store.control_lease.acquire("control-2", now=131.0).number == publisher.lease_number + 1
        finally:
            held.release.set()
        # This instance has not seen the loss: the store refuses the number of its lease.
        assert publisher.held
        with pytest.raises(ControlLeaseConflictError):
            waiting.result(60)
    assert store.serving_requests.current_request("math") is None
    assert not publisher.run_once(now=132.0) and instance.lost == 1


@pytest.mark.unit
def test_failed_renewal_thread_start_releases_control_immediately(monkeypatch):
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
        assert store.control_lease.acquire("replacement") is not None
        publisher.stop()
    finally:
        store.close()


@pytest.mark.unit
def test_steady_state_round_skips_writes_and_throttles_lease_extend(monkeypatch) -> None:
    store = coordination(lease_seconds=30.0)
    publisher = ServedModelsPublisher(
        Registry(Runtime()), store, Instance(), instance_id="control", stop_delay_seconds=60
    )
    publisher.acquire(now=100.0)
    request_calls = 0
    extend_calls = 0
    original_request = store.serving_requests.request
    original_extend = store.control_lease.extend

    def counting_request(*args, **kwargs):
        nonlocal request_calls
        request_calls += 1
        return original_request(*args, **kwargs)

    def counting_extend(*args, **kwargs):
        nonlocal extend_calls
        extend_calls += 1
        return original_extend(*args, **kwargs)

    monkeypatch.setattr(store.serving_requests, "request", counting_request)
    monkeypatch.setattr(store.control_lease, "extend", counting_extend)
    try:
        assert publisher.run_once(now=100.0)
        for running in tuple(publisher.publishing.values()):
            running.result(timeout=5.0)
        assert (request_calls, extend_calls) == (1, 1)
        assert publisher.run_once(now=101.0)
        for running in tuple(publisher.publishing.values()):
            running.result(timeout=5.0)
        assert publisher.run_once(now=109.0)
        for running in tuple(publisher.publishing.values()):
            running.result(timeout=5.0)
        assert (request_calls, extend_calls) == (1, 1)
        assert publisher.run_once(now=110.0)
        for running in tuple(publisher.publishing.values()):
            running.result(timeout=5.0)
        assert (request_calls, extend_calls) == (1, 2)
    finally:
        publisher.stop()


@pytest.mark.unit
def test_publish_selection_calls_publisher_once_without_double_publish() -> None:
    from reef.control.serving import ScenarioServing

    calls: list[str] = []
    commit_flags: list[bool] = []
    scenario = SimpleNamespace(
        name="math",
        artifact_changes=SimpleNamespace(activate=lambda artifact_id, component: "changed"),
    )
    registry = SimpleNamespace(
        lock_for=lambda name: nullcontext(),
        require=lambda name: scenario,
        lifecycle=SimpleNamespace(
            scenario_committed=lambda current, *, publish_served=True: commit_flags.append(publish_served)
        ),
    )
    publisher = SimpleNamespace(publish=lambda current, **kwargs: calls.append(current.name))
    serving = ScenarioServing(registry, SimpleNamespace(), publisher)
    serving.activate("math", "a1")
    assert calls == ["math"]
    assert commit_flags == [False]


@pytest.mark.unit
def test_concurrent_publish_under_registry_lock_and_round_publish_do_not_deadlock() -> None:
    import threading

    class LockingRegistry(Registry):
        def __init__(self, runtime: Runtime) -> None:
            super().__init__(runtime)
            self.scenario_lock = threading.RLock()

        def lock_for(self, scenario: str):
            return self.scenario_lock

    registry = LockingRegistry(Runtime())
    store = coordination()
    publisher = ServedModelsPublisher(registry, store, Instance(), instance_id="control", stop_delay_seconds=60)
    publisher.acquire()
    errors: list[BaseException] = []

    def under_registry_lock() -> None:
        try:
            for _ in range(50):
                with registry.lock_for("math"):
                    publisher.publish(registry.scenario)
        except BaseException as exc:
            errors.append(exc)

    def from_round_thread() -> None:
        try:
            for _ in range(50):
                publisher.publish_in_round(registry.scenario, None)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=under_registry_lock), threading.Thread(target=from_round_thread)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "deadlock between registry.lock_for and scenario_locks"
    publisher.stop()
    assert errors == []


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


@pytest.mark.unit
def test_steady_state_round_skips_serving_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = Runtime()
    store = coordination(lease_seconds=300.0)
    publisher = ServedModelsPublisher(
        Registry(runtime), store, Instance(), instance_id="control-1", stop_delay_seconds=60
    )
    request_calls: list[tuple[bool, int]] = []
    write_calls: list[int] = []
    real_request = store.serving_requests.request
    real_write = store.database.write

    def tracked_request(scenario, payload, **kwargs):
        request_calls.append((kwargs.get("retry_failed", False), kwargs.get("automatic_retries", 0)))
        return real_request(scenario, payload, **kwargs)

    def tracked_write(sequence):
        write_calls.append(sequence)
        return real_write(sequence)

    monkeypatch.setattr(store.serving_requests, "request", tracked_request)
    monkeypatch.setattr(store.database, "write", tracked_write)

    publisher.acquire(now=100.0)
    assert published_round(publisher, now=100.0)
    assert len(request_calls) == 1 and len(write_calls) == 1

    # Steady-state rounds skip both serving writes and WORK_SEQUENCE locks.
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
    replaced = store.serving_requests.current_request("math")
    assert replaced.payload["artifact_id"] == "artifact-2" and replaced.metadata == {}

    # A due automatic retry of the new matching payload runs once the delay elapses.
    fail_current_request(store, now=209.5)
    assert published_round(publisher, now=269.5)
    assert request_calls[-1] == (True, 1)
    assert store.serving_requests.current_request("math").metadata == {AUTOMATIC_RETRIES: 1}

    # Explicit redeploy bypasses the no-op early return.
    publisher.publish(publisher.registry.scenario, redeploy=True, now=270.0)
    assert len(request_calls) == 4
    publisher.stop()
    assert publisher.lease is None
