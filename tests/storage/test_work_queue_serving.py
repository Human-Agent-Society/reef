"""The queue publishes served models, and keeps an endpoint until its last call ended."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import count, product

import pytest
import sqlalchemy
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    AUTOMATIC_RETRIES,
    INFERENCE_OWNER_QUEUE,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    WITHDRAWAL,
    ScenarioModel,
    ScheduledStop,
)
from reef.core.work.queue import (
    NewWork,
)
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import (
    WorkLeaseLostError,
)
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import (
    WORK_SEQUENCE,
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.serving import serve_payload, take_inference_owner


@pytest.mark.integration
def test_control_takeover_serializes_publication_and_fences_all_earlier_generations(open_coordination, monkeypatch):
    stores = open_coordination(lease_seconds=10)
    lease, table = stores.lease, stores.served
    first = lease.acquire("control-a", now=0)
    assert first.number == 1 and lease.acquire("control-b", now=5) is None
    assert lease.extend("control-a", now=6).expires_at == 16
    checked, release, taking, taken = (threading.Event() for _ in range(4))
    check = table.checked

    def pause_after_check(connection, number):
        check(connection, number)
        checked.set()
        assert release.wait(5)

    def take_over():
        taking.set()
        value = lease.acquire("control-b", now=17)
        taken.set()
        return value

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as executor:
        patch.setattr(table, "checked", pause_after_check)
        writing = executor.submit(table.request, "s", serve_payload("a"), control_lease_number=first.number, now=7)
        try:
            assert checked.wait(2)
            takeover = executor.submit(take_over)
            assert taking.wait(2)
            assert not taken.wait(0.05)
        finally:
            release.set()
        published = writing.result(2)
        assert published.state == "queued"
        second = takeover.result(2)
    assert second.instance_id == "control-b" and second.number == 2
    assert lease.extend("control-a", now=17) is None and lease.current() == second
    assert not lease.release("control-a", now=18)
    assert lease.release("control-b", now=18)
    current = lease.acquire("control-a", now=19)
    assert current.number == 3

    served = ServedArtifact("artifact-1", "http://engine:8000/", "artifact-1")
    assert served.url == "http://engine:8000"
    before = table.changed_sequence()
    model = ScenarioModel("s")
    stop = ScheduledStop(served, 30)
    for stale in (first, second):
        with pytest.raises(ControlLeaseConflictError):
            table.request("s", serve_payload("b"), control_lease_number=stale.number, now=20)
        with pytest.raises(ControlLeaseConflictError):
            table.write(model, served, control_lease_number=stale.number)
        with pytest.raises(ControlLeaseConflictError):
            table.schedule_stop(stop, control_lease_number=stale.number)
    assert table.changed_sequence() == before and table.current_request("s") == published
    assert table.read_scenario("s") == {} and table.due_stops(30) == ()

    table.write(model, served, control_lease_number=current.number)
    assert table.read(model) == served and table.read_scenario("s") == {"active": served}
    assert table.read(ScenarioModel("s", "judge")) is None
    assert table.is_referenced(served) and table.changed_sequence() > before
    table.schedule_stop(stop, control_lease_number=current.number)
    assert table.due_stops(29) == () and table.due_stops(30) == (stop,)
    with pytest.raises(ControlLeaseConflictError):
        table.delete(model, control_lease_number=first.number)
    assert table.delete(model, control_lease_number=current.number) == served
    assert not table.is_referenced(served)


@pytest.mark.property
def test_a_served_artifact_is_reachable_and_names_one_model():
    with pytest.raises(ValueError, match="HTTP"):
        ServedArtifact("a", "ftp://engine", "a")
    with pytest.raises(ValueError, match="credentials"):
        ServedArtifact("a", "http://user:secret@engine", "a")
    for scheme, host, model in product(("http", "https"), ("e", "e:9990"), ("m", "owner/model")):
        served = ServedArtifact("a", f"{scheme}://{host}", model)
        assert ServedArtifact.from_json(served.to_json()) == served


@pytest.mark.integration
def test_matching_control_numbers_do_not_allow_cross_database_publication():
    with closing(SQLiteCoordinationDatabase(None)) as first, closing(SQLiteCoordinationDatabase(None)) as second:
        q1, q2 = SQLWorkQueue(first), SQLWorkQueue(second)
        lease1, lease2 = SQLControlLease(first), SQLControlLease(second)
        number = lease1.acquire("control", now=0).number
        assert lease2.acquire("control", now=0).number == number
        with pytest.raises(ValueError, match="share a coordination database"):
            SQLServedModels(q1, lease2)
        table1 = SQLServedModels(q1, lease1)
        table2 = SQLServedModels(q2, lease2)
        table1.request("s", serve_payload("a"), control_lease_number=number, now=0)
        assert table2.current_request("s") is None and q2.items(SERVING_QUEUE) == ()
        held = q1.take(SERVING_QUEUE, "w", [SERVING_KIND], now=1)
        with pytest.raises(WorkLeaseLostError):
            table2.complete_request(
                held,
                "w",
                {},
                owner=take_inference_owner(q2, "w", now=1),
                serving_config={},
                stop_delay_seconds=0,
                now=2,
            )
        assert table1.current_request("s") == held and table2.read_scenario("s") == {}


@pytest.mark.property
def test_serving_publication_is_atomic_across_reassignment_invalid_routes_and_retention(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    cases = count()

    @settings(max_examples=5, deadline=None)
    @given(st.integers(1, 5), st.booleans())
    @example(1, False)
    @example(2, True)
    def check(aliases, expire):
        scenario = f"scenario-{next(cases)}"
        assert table.current_request(scenario) is None
        request = partial(table.request, scenario, serve_payload("a"), control_lease_number=lease.number)
        requested = request(now=0)
        assert requested.state == "queued" and requested.started_at is None
        assert request(now=1) == requested
        assert table.read_scenario(scenario) == {}
        first = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        now = 2
        if expire:
            queue.maintenance.requeue_expired(now=12)
            now = 13
        owner = take_inference_owner(queue, "worker", now=now)
        held = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=now) if expire else first
        served = ServedArtifact("a", "http://engine-a", "model-a")
        routes = {"active": served, **{f"alias-{i}": served for i in range(aliases)}}
        complete = partial(
            table.complete_request,
            worker_id="worker",
            owner=owner,
            serving_config={"temperature": 0.3},
            stop_delay_seconds=10,
            now=now + 1,
        )
        before = table.changed_sequence()
        if expire:
            with pytest.raises(WorkLeaseLostError, match="later attempt"):
                complete(first, models=routes)
        # The invalid alias follows valid writes, so a partial commit would leak a live route.
        with pytest.raises(ValueError, match="model name"):
            complete(held, models={**routes, "": served})
        assert table.changed_sequence() == before and table.read_scenario(scenario) == {}
        assert table.read_serving_config(scenario) == {} and table.current_request(scenario) == held
        done = complete(held, models=routes)
        assert done.state == "finished" and done.result == {key: served.to_json() for key in routes}
        assert table.current_request(scenario) == done
        assert table.read_scenario(scenario) == routes
        assert table.read_serving_config(scenario) == {"temperature": 0.3}
        assert queue.maintenance.delete_final(finished_before=100) == 0
        assert table.current_request(scenario) == done
        queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=now + 2)
        assert queue.maintenance.delete_final(finished_before=100) == 1

    check()


@pytest.mark.integration
def test_supersession_withdrawal_and_reselection_keep_only_the_latest_routes_and_weights(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "first", now=0)
    request = partial(table.request, "s", control_lease_number=lease.number, stop_delay_seconds=10)
    take = partial(queue.take, SERVING_QUEUE, "first", [SERVING_KIND])
    complete = partial(table.complete_request, worker_id="first", owner=owner, stop_delay_seconds=10)
    request(serve_payload("a"), now=0)
    old = take(now=1)
    waiting = request(serve_payload("b"), now=2)
    newest = request(serve_payload("c"), now=3)
    assert queue.read(SERVING_QUEUE, waiting.id).state == "failed"
    assert queue.read(SERVING_QUEUE, old.id) == old
    assert queue.take(SERVING_QUEUE, "second", [SERVING_KIND], now=4) is None
    abandoned = ServedArtifact("a", "http://old", "a")
    obsolete = complete(old, models={"active": abandoned}, serving_config={}, now=4)
    assert obsolete.state == "finished" and obsolete.result == {}
    assert table.read_scenario("s") == {}
    first_stop = ScheduledStop(abandoned, 14)
    assert table.due_stops(14) == (first_stop,)
    current = take(now=5)
    assert current.id == newest.id and queue.maintenance.delete_final(finished_before=100) == 2
    assert table.current_request("s") == current

    served = ServedArtifact("c", "http://engine", "c")
    before = table.changed_sequence()
    complete(current, models={"active": served}, serving_config={"temperature": 0.3}, now=6)
    assert table.read_serving_config("s") == {"temperature": 0.3}
    assert table.changed_sequence() > before
    for weights in ({"a": 50, "b": 25, "c": 25}, {"active": 100, "absent": 0}):
        before = table.changed_sequence()
        table.write_traffic_weights("s", weights, control_lease_number=lease.number)
        assert table.read_traffic_weights("s") == weights and table.changed_sequence() > before

    queue.extend_lease(INFERENCE_OWNER_QUEUE, owner.id, "first", now=7)
    request(serve_payload("b"), now=7)
    running = take(now=8)
    withdrawn = request(WITHDRAWAL, now=9)
    assert withdrawn.state == "finished" and withdrawn.payload == {}
    assert table.read_scenario("s") == table.read_serving_config("s") == table.read_traffic_weights("s") == {}
    assert table.due_stops(18) == (first_stop,)
    assert table.due_stops(19) == (first_stop, ScheduledStop(served, 19))
    late = complete(running, models={"active": served}, serving_config={"temperature": 0.9}, now=10)
    assert late.result == {} and table.current_request("s") == withdrawn
    assert table.read_scenario("s") == table.read_serving_config("s") == table.read_traffic_weights("s") == {}
    again = request(serve_payload("c"), now=11)
    assert again.id not in {current.id, running.id, withdrawn.id}
    assert table.current_request("s") == again
    restored = complete(take(now=12), models={"active": served}, serving_config={}, now=13)
    assert table.current_request("s") == restored
    assert table.read_scenario("s") == {"active": served}
    assert table.is_referenced(served) and not table.is_referenced(abandoned)
    assert table.due_stops(20) == (first_stop, ScheduledStop(served, 20))


@pytest.mark.property
def test_serving_replays_are_read_only_except_for_explicit_retries_under_current_control(
    open_coordination, monkeypatch
):
    stores = open_coordination(lease_seconds=10)
    table, queue = stores.served, stores.queue
    cases = count()
    real_write = table.database.write
    writes = []

    def tracked_write(sequence):
        writes.append(sequence)
        return real_write(sequence)

    monkeypatch.setattr(table.database, "write", tracked_write)

    @settings(max_examples=5, deadline=None)
    @given(st.lists(st.integers(0, 9), min_size=1, max_size=4))
    @example([0, 2])
    def check(retries):
        case = next(cases)
        scenario = f"scenario-{case}"
        clock = 30 * case
        control = stores.lease.acquire(f"control-{case}", now=clock)
        payload = serve_payload("a")
        request = partial(table.request, scenario, control_lease_number=control.number, now=clock + 1)
        current = request(payload)
        with pytest.raises(ControlLeaseConflictError):
            table.request("empty", payload, control_lease_number=control.number + 1)
        for count_retries in retries:
            writes.clear()
            assert request(payload) == current
            with pytest.raises(ControlLeaseConflictError):
                table.request(scenario, payload, control_lease_number=control.number + 1)
            assert writes == []
            item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=clock + 2)
            assert item.id == current.id
            writes.clear()
            assert request(payload) == item and writes == []
            failed = queue.fail(SERVING_QUEUE, item.id, "worker", "cannot start", retryable=False, now=clock + 3)
            writes.clear()
            assert request(payload) == failed
            with pytest.raises(ValueError, match="automatic_retries"):
                request(payload, retry_failed=True, automatic_retries=-1)
            assert writes == []
            current = request(payload, retry_failed=True, automatic_retries=count_retries)
            assert current.id != item.id and current.state == "queued" and writes == [WORK_SEQUENCE]
            assert current.metadata == ({AUTOMATIC_RETRIES: count_retries} if count_retries else {})
        other = request(serve_payload("b"), automatic_retries=3)
        assert other.metadata == {}
        successor = stores.lease.acquire(f"next-{case}", now=clock + 11)
        with pytest.raises(ControlLeaseConflictError):
            request(WITHDRAWAL, now=clock + 12)
        assert table.current_request(scenario) == other
        table.request(scenario, WITHDRAWAL, control_lease_number=successor.number, now=clock + 12)
        assert queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=clock + 13) is None

    check()


@pytest.mark.integration
def test_endpoint_calls_outlive_routes_and_cleanup_failures_respect_the_stop_deadline(
    open_coordination, monkeypatch, caplog
):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table = stores.served
    assert table.due_or_idle_stops(10) == ()
    due = ScheduledStop(ServedArtifact("due", "http://one", "m1"), 10)
    busy = ScheduledStop(ServedArtifact("busy", "http://two", "m2"), 20)
    idle = ScheduledStop(ServedArtifact("idle", "http://one", "m2"), 30)
    alias = ScheduledStop(ServedArtifact("alias", "http://two", "m2"), 40)
    other_idle = ScheduledStop(ServedArtifact("other", "http://two", "m1"), 50)
    for stop in (other_idle, alias, idle, busy, due):
        table.schedule_stop(stop, control_lease_number=lease.number)
    for scenario, stop in (("s", busy), ("t", alias), ("u", due)):
        table.write(ScenarioModel(scenario), stop.served, control_lease_number=lease.number)
    sequence = table.changed_sequence()
    first = table.begin_request("s", busy.served)
    second = table.begin_request("t", alias.served)
    due_calls = [table.begin_request("u", due.served) for _ in range(2)]
    assert first and second and all(due_calls) and len({first, second, *due_calls}) == 4
    assert table.begin_request("s", alias.served) is None and table.changed_sequence() == sequence
    harness = table.begin_request("s", alias.served, require_artifact=False)
    assert harness
    table.end_request(harness)
    assert not table.has_requests(other_idle.served)
    for scenario in ("s", "t", "u"):
        table.delete(ScenarioModel(scenario), control_lease_number=lease.number)
    assert table.begin_request("s", busy.served) is None

    statements = []

    def record_statement(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    engine = table.database.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", record_statement)
    try:
        found = table.due_or_idle_stops(10)
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", record_statement)
    assert len(statements) == 1 and found == (due, idle, other_idle)
    table.end_request(second)
    table.end_request(second)
    assert table.has_requests(alias.served) and table.due_or_idle_stops(10) == found

    def unavailable(*, write):
        raise OSError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(table.database, "connection", unavailable)
        table.end_request(first)
    assert "stop deadline still applies" in caplog.text
    assert table.has_requests(busy.served)
    assert table.due_or_idle_stops(19) == found
    assert table.due_or_idle_stops(20) == (due, busy, idle, other_idle)
    table.end_request(first)
    assert not table.has_requests(alias.served)
    assert table.due_or_idle_stops(10) == (due, busy, idle, alias, other_idle)
    for call in due_calls:
        table.end_request(call)


@pytest.mark.integration
def test_withdrawal_waits_for_rechecked_admission_and_cleanup_observes_the_last_call(open_coordination, monkeypatch):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table = stores.served
    served = ServedArtifact("a", "http://engine", "model")
    table.write(ScenarioModel("s"), served, control_lease_number=lease.number)
    inserting, release, withdrawing, withdrawn = (threading.Event() for _ in range(4))

    def before_insert(conn, cursor, statement, params, context, many):
        if context.isinsert and context.compiled.statement.table.name == "serving_request":
            inserting.set()
            assert release.wait(10)

    def withdraw():
        withdrawing.set()
        table.request("s", WITHDRAWAL, control_lease_number=lease.number, stop_delay_seconds=10, now=1)
        withdrawn.set()

    # Consume the first locking SELECT to model a binding replaced during admission.
    def miss_old_row(conn, clause, multiparams, params, execution_options, result):
        assert result.fetchone() is not None

    engine = table.database.engine
    with monkeypatch.context() as patch:
        patch.setattr(type(table.database), "locks_rows", True)
        sqlalchemy.event.listen(engine, "after_execute", miss_old_row, once=True)
        try:
            admitted = table.begin_request("s", served)
            assert admitted and table.has_requests(served)
        finally:
            sqlalchemy.event.remove(engine, "after_execute", miss_old_row)
    sqlalchemy.event.listen(engine, "before_cursor_execute", before_insert)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            admission = executor.submit(table.begin_request, "s", served)
            try:
                assert inserting.wait(5)
                retirement = executor.submit(withdraw)
                assert withdrawing.wait(5)
                assert not withdrawn.wait(0.05)
            finally:
                release.set()
            concurrent = admission.result(5)
            assert concurrent and admitted != concurrent
            retirement.result(5)
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", before_insert)
    stop = ScheduledStop(served, 11)
    assert table.due_stops(11) == (stop,)
    assert table.has_requests(served) and table.begin_request("s", served) is None
    table.end_request(admitted)
    assert table.has_requests(served) and table.due_or_idle_stops(10) == ()
    table.end_request(concurrent)
    assert not table.has_requests(served) and table.due_or_idle_stops(10) == (stop,)


@pytest.mark.integration
def test_endpoint_aliases_survive_replacement_until_last_withdrawal_and_fence_stale_cleanup(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    previous = ServedArtifact("old", "http://engine", "shared-model")
    current = ServedArtifact("new", previous.url, previous.model_name)
    request = partial(table.request, control_lease_number=lease.number, stop_delay_seconds=10)
    for i, (scenario, served) in enumerate((("s", previous), ("s", current), ("t", current))):
        request(scenario, serve_payload(served.artifact_id), now=i)
        item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=i)
        table.complete_request(
            item, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=i
        )
        assert table.read_scenario(scenario) == {"active": served}
        assert table.is_referenced(previous) and table.due_stops(100) == ()
    request("s", WITHDRAWAL, now=3)
    assert table.is_referenced(previous) and table.due_stops(100) == ()
    request("t", WITHDRAWAL, now=4)
    stop = ScheduledStop(current, 14)
    assert not table.is_referenced(previous) and table.due_stops(14) == (stop,)
    queue.extend_lease(INFERENCE_OWNER_QUEUE, owner.id, "worker", now=9)
    queue.append(NewWork(SERVING_QUEUE, "stop-1", "t", STOP_SERVING_KIND, {}, serial_key=SERVING_QUEUE), now=14)
    item = queue.take(SERVING_QUEUE, "worker", [STOP_SERVING_KIND], now=14)
    table.schedule_stop(ScheduledStop(current, 30), control_lease_number=lease.number)
    done = table.complete_stop(item, "worker", stop, owner=owner, now=15)
    assert done.state == "finished" and table.due_stops(30) == (ScheduledStop(current, 30),)
    assert table.current_request("t").payload == {}


@pytest.mark.integration
def test_recovery_requeues_completed_selections_once_and_keeps_only_adopted_engines(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    live, gone = ServedArtifact("a", "http://live", "a"), ServedArtifact("b", "http://gone", "b")
    request = partial(table.request, control_lease_number=lease.number)
    completed = {}
    for scenario, served in (("live", live), ("gone", gone)):
        request(scenario, serve_payload(served.artifact_id), now=0)
        running = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        completed[scenario] = table.complete_request(
            running, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=2
        )
    failed = request("failed", serve_payload("b"), now=0)
    queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    failed = queue.fail(SERVING_QUEUE, failed.id, "worker", "cannot load", retryable=False, now=2)
    unchanged = {
        "failed": failed,
        "queued": request("queued", serve_payload("c"), now=3),
        "withdrawn": request("withdrawn", WITHDRAWAL, now=3),
    }
    previous = ServedArtifact("previous-c", "http://engine", "previous-c")
    table.write(ScenarioModel("queued"), previous, control_lease_number=lease.number)
    table.write(ScenarioModel("failed"), previous, control_lease_number=lease.number)
    queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=3)
    new = take_inference_owner(queue, "worker", now=3)

    with pytest.raises(WorkLeaseLostError):
        table.recover_completed(owner, "worker", stop_delay_seconds=10, kept=(), now=4)
    assert table.current_requests(list(completed)) == completed and table.due_stops(14) == ()
    recover = partial(table.recover_completed, new, "worker", stop_delay_seconds=10)
    recover(kept=(live,), now=4)
    recovery = table.current_requests(list(completed))
    for name, original in completed.items():
        retried = recovery[name]
        assert retried.id != original.id and retried.payload == original.payload
        assert retried.state == "queued" and retried.metadata == {"recovery": True}
    assert table.read_scenario("live") == {"active": live}
    assert table.read_scenario("gone") == table.read_scenario("queued") == table.read_scenario("failed") == {}
    assert set(table.due_stops(14)) == {ScheduledStop(gone, 14), ScheduledStop(previous, 14)}
    assert table.current_requests(list(unchanged)) == unchanged

    # If adoption fails after startup, the next pass removes the remaining route without another retry.
    recover(kept=(), now=5)
    assert table.read_scenario("live") == {}
    assert set(table.due_stops(15)) == {ScheduledStop(gone, 14), ScheduledStop(previous, 14), ScheduledStop(live, 15)}
    with pytest.raises(WorkLeaseLostError):
        recover(kept=(), now=14)
    expected = {**recovery, **unchanged}
    assert table.current_requests(list(expected)) == expected


@pytest.mark.property
def test_only_latest_owner_can_publish_and_stop_across_repeated_expiry_and_recreation(open_coordination):
    stores = open_coordination(max_attempts={INFERENCE_OWNER_QUEUE: 6})
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    cases = count()

    @settings(max_examples=5, deadline=None)
    @given(st.lists(st.booleans(), min_size=1, max_size=4))
    @example([False])
    @example([True])
    @example([True, False, True])
    def check(recreations):
        scenario = f"case-{next(cases)}"
        served = ServedArtifact("a", "http://engine", "a")
        owner_job = NewWork(INFERENCE_OWNER_QUEUE, scenario, "runtime", INFERENCE_OWNER_QUEUE)
        queue.append(owner_job, now=0)
        take_owner = partial(queue.take, INFERENCE_OWNER_QUEUE, "worker", [INFERENCE_OWNER_QUEUE])
        owner = take_owner(now=0)
        table.request(scenario, serve_payload("a"), control_lease_number=lease.number, now=0)
        startup = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        publish = partial(
            table.complete_request, startup, "worker", {"active": served}, serving_config={}, stop_delay_seconds=10
        )
        stale = []
        now = 0
        for recreate in recreations:
            stale.append(owner)
            renewed = queue.extend_lease(SERVING_QUEUE, startup.id, "worker", now=now + 7)
            with pytest.raises(WorkLeaseLostError):
                publish(owner=owner, now=now + 11)
            assert table.read_scenario(scenario) == {} and table.current_request(scenario) == renewed
            if recreate:
                queue.cancel(INFERENCE_OWNER_QUEUE, owner.id, "shutdown")
                queue.maintenance.delete_final(finished_before=time.time() + 1)
                queue.append(owner_job, now=now + 11)
            else:
                queue.maintenance.requeue_expired(now=now + 11)
            now += 12
            owner = take_owner(now=now)
            assert (owner.created_sequence != stale[-1].created_sequence) == recreate
            assert owner.attempt_count == (1 if recreate else stale[-1].attempt_count + 1)
            queue.extend_lease(SERVING_QUEUE, startup.id, "worker", now=now)
        for old in stale:
            with pytest.raises(WorkLeaseLostError, match="later attempt"):
                publish(owner=old, now=now + 1)
        assert not table.read_scenario(scenario)
        assert publish(owner=owner, now=now + 1).state == "finished"
        assert table.read_scenario(scenario) == {"active": served}

        stop = ScheduledStop(ServedArtifact("old", "http://engine", "old"), now + 2)
        table.schedule_stop(stop, control_lease_number=lease.number)
        queue.append(
            NewWork(SERVING_QUEUE, f"stop-{scenario}", scenario, STOP_SERVING_KIND, serial_key=SERVING_QUEUE),
            now=now + 2,
        )
        cleanup = queue.take(SERVING_QUEUE, "worker", [STOP_SERVING_KIND], now=now + 2)
        for old in stale:
            with pytest.raises(WorkLeaseLostError, match="later attempt"):
                table.complete_stop(cleanup, "worker", stop, owner=old, now=now + 3)
            assert table.due_stops(now + 3) == (stop,) and queue.read(SERVING_QUEUE, cleanup.id) == cleanup
        assert table.complete_stop(cleanup, "worker", stop, owner=owner, now=now + 3).state == "finished"
        assert table.due_stops(now + 3) == ()
        queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=now + 4)

    check()
