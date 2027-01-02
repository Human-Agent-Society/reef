"""The change counter of each work queue: its order, its locks, and the upgrade from one counter for all queues."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing

import pytest
import sqlalchemy
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.queue import NewWork
from reef.protocol.base import ReefError
from reef.storage.sql.coordination import request_receipts
from reef.storage.sql.coordination.database import (
    RETIRED_WORK_SEQUENCE,
    SERVED_SEQUENCE,
    PostgresCoordinationDatabase,
    SequenceCounter,
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.request_receipts import request_transaction
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

QUEUES = ("a", "b")


def work(queue: str, item_id: str) -> NewWork:
    return NewWork(queue, item_id, "s", "task", {})


@pytest.fixture
def postgres_queue(postgres_config):
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        yield SQLWorkQueue(database, lease_seconds=10)


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["append", "take", "expire", "read"]),
            st.lists(st.sampled_from(QUEUES), min_size=1, max_size=3),
            st.booleans(),
        ),
        max_size=14,
    )
)
@example([("append", ["a"], False), ("append", ["b", "a"], True), ("read", ["a"], True), ("take", ["a"], True)])
@example([("append", ["a", "b"], True), ("take", ["b", "a"], True), ("expire", ["a"], True), ("read", ["b"], True)])
def test_readers_see_each_committed_change_of_their_queue_once_in_order(steps) -> None:
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=10)
        cursors = dict.fromkeys(QUEUES, 0)
        unread: dict[str, dict[str, int]] = {name: {} for name in QUEUES}
        highest = dict.fromkeys(QUEUES, 0)

        def read(name: str) -> None:
            found = {item.id: item.changed_sequence for item in queue.read_changes(name, cursors[name])}
            assert found == unread[name]
            cursors[name] = max([cursors[name], *found.values()])
            unread[name].clear()

        for index, (action, names, commit) in enumerate(steps):
            if action == "read":
                read(names[0])
                continue
            changed = []
            try:
                with queue.transaction(*names) as bound:
                    for number, name in enumerate(names):
                        if action == "append":
                            changed.append(bound.append(work(name, f"{index}-{number}"), now=index))
                        elif action == "take" and (taken := bound.take(name, "w", ["task"], now=index)) is not None:
                            changed.append(taken)
                    if action == "expire":
                        changed.extend(bound.maintenance.requeue_expired(now=index + 11))
                    if not commit:
                        raise InterruptedError
            except InterruptedError:
                continue
            for item in changed:
                assert item.changed_sequence > highest[item.queue]
                highest[item.queue] = unread[item.queue][item.id] = item.changed_sequence
        for name in QUEUES:
            read(name)


@pytest.mark.parametrize("returned", [False, True])
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_upgrade_continues_the_numbers_and_refuses_the_writes_of_an_earlier_reef(backend, returned, request, tmp_path):
    config = request.getfixturevalue("postgres_config") if backend == "postgres" else None

    def opened():
        if config is not None:
            return PostgresCoordinationDatabase(config[0], schema=config[1])
        return SQLiteCoordinationDatabase(tmp_path / "coordination")

    def retired(connection, database):
        table = database.tables.sequence
        return connection.execute(sqlalchemy.select(table.c.value).where(table.c.id == RETIRED_WORK_SEQUENCE)).scalar()

    with closing(opened()) as database:
        kept = SQLWorkQueue(database).append(work("a", "kept"))
        # The state of an earlier Reef whose queues made 40 changes, the newest ones of items since deleted. The table
        # of the counters is there when this Reef ran before the earlier one.
        with database.connection(write=True) as connection:
            if not returned:
                database.tables.queue_sequence.drop(connection)
            connection.execute(
                sqlalchemy.update(database.tables.sequence)
                .where(database.tables.sequence.c.id == RETIRED_WORK_SEQUENCE)
                .values(value=40)
            )
    with ExitStack() as stack:
        # The second open of an upgraded database changes nothing.
        database, again = (stack.enter_context(closing(opened())) for _ in range(2))
        queue = SQLWorkQueue(database)
        assert queue.read("a", "kept") == kept
        assert [queue.append(work(name, "new")).created_sequence for name in ("a", "b")] == [41, 41]
        assert [SQLWorkQueue(again).append(work(name, "next")).created_sequence for name in ("a", "b")] == [42, 42]
        assert [item.id for item in queue.read_changes("a", 40)] == ["new", "next"]
        with database.read() as connection:
            # An earlier Reef made a counter of this value first in each queue write.
            with pytest.raises(ValueError, match="non-negative"):
                SequenceCounter(retired(connection, database))
            # It adds the rows that it does not find, so a missing one would start again at 0.
            ids = set(connection.execute(sqlalchemy.select(database.tables.sequence.c.id)).scalars())
        assert ids == {RETIRED_WORK_SEQUENCE, SERVED_SEQUENCE}


def test_upgrade_does_not_deadlock_with_an_open_write_of_an_earlier_reef(postgres_config):
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database, ThreadPoolExecutor(1) as pool:
        item = SQLWorkQueue(database).append(work("a", "item"))
        sequence, items = database.tables.sequence, database.tables.work_item
        old_counter = sequence.c.id == RETIRED_WORK_SEQUENCE
        with database.connection(write=True) as connection:
            connection.execute(sqlalchemy.update(sequence).where(old_counter).values(value=1))
        with database.connection(write=True) as connection:
            # An earlier Reef locks its counter, and then changes an item.
            connection.execute(sqlalchemy.select(sequence.c.value).where(old_counter).with_for_update())
            opening = pool.submit(PostgresCoordinationDatabase, url, schema=schema)
            blocked = sqlalchemy.text(
                "SELECT pid FROM pg_locks WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))"
            )
            deadline = time.monotonic() + 20
            while connection.execute(blocked).first() is None:
                assert time.monotonic() < deadline, "the upgrade did not wait for the open write"
                time.sleep(0.01)
            connection.execute(sqlalchemy.update(items).values(changed_sequence=2))
            connection.execute(sqlalchemy.update(sequence).where(old_counter).values(value=2))
        with closing(opening.result(timeout=20)) as upgraded:
            assert SQLWorkQueue(upgraded).append(work("a", "next")).changed_sequence == 3
        assert SQLWorkQueue(database).read("a", item.id).changed_sequence == 2


def test_a_transaction_changes_only_the_queues_that_it_opened(open_coordination):
    queue = open_coordination().queue
    for name in QUEUES:
        queue.append(work(name, "held"), now=0)
        assert queue.take(name, "w", ["task"], now=0) is not None
    with pytest.raises(ReefError, match=r"did not open the queues \['b'\]"), queue.transaction("a") as bound:
        bound.append(work("b", "other"))
    assert queue.read("b", "other") is None
    with queue.transaction("a") as bound:
        assert [item.queue for item in bound.maintenance.requeue_expired(now=100)] == ["a"]
        bound.cancel_items("a", ["held"], "stop")
        assert bound.maintenance.delete_final(finished_before=time.time() + 1) == 1
    assert queue.read("a", "held") is None and queue.read("b", "held").state == "assigned"
    assert [item.queue for item in queue.maintenance.requeue_expired(now=100)] == ["b"]


def test_a_change_waits_for_an_open_transaction_of_its_own_queue_only(postgres_queue):
    queue = postgres_queue
    with ThreadPoolExecutor(1) as pool:
        with queue.transaction("a") as bound:
            bound.append(work("a", "first"))
            # No timeout of its own: with one lock for all queues, this call would never return.
            assert pool.submit(queue.append, work("b", "free")).result(timeout=20).changed_sequence == 1
            waiting = pool.submit(queue.append, work("a", "second"))
            time.sleep(0.2)
            assert not waiting.done()
            assert queue.read_changes("a", 0) == ()
        assert waiting.result(timeout=20).changed_sequence == 2
    assert [item.id for item in queue.read_changes("a", 0)] == ["first", "second"]


def test_transactions_that_name_their_queues_in_opposite_orders_do_not_deadlock(postgres_queue):
    queue, workers, rounds = postgres_queue, 6, 12
    barrier = threading.Barrier(workers)

    def change(number: int) -> None:
        names = QUEUES if number % 2 else QUEUES[::-1]
        barrier.wait(timeout=20)
        for index in range(rounds):
            if number % 3:
                queue.append_many([work(name, f"{number}-{index}") for name in names])
            else:
                with queue.transaction(*names) as bound:
                    for name in names:
                        bound.append(work(name, f"{number}-{index}"))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(change, range(workers)))
    for name in QUEUES:
        numbers = [item.changed_sequence for item in queue.read_changes(name, 0)]
        assert numbers == list(range(1, workers * rounds + 1))


def test_requests_of_two_queues_do_not_wait_for_each_others_expired_receipts(postgres_queue, monkeypatch):
    monkeypatch.setattr(request_receipts, "PRUNE_INTERVAL", 1)
    queue, fingerprint = postgres_queue, "0" * 64

    def request(name: str, key: str, now: float, operation=lambda bound: {}):
        return request_transaction(
            queue,
            "worker",
            "POST",
            "/tasks",
            key,
            fingerprint,
            operation,
            queues=(name,),
            now=now,
            retention_seconds=1,
        )

    for index in range(5):
        request("a", f"old-{index}", 0)
    with ThreadPoolExecutor(1) as pool:

        def other_request(bound: SQLWorkQueue) -> dict[str, bool]:
            # This transaction has deleted the expired receipts, and the other one finds them locked.
            return {"replayed": pool.submit(request, "b", "new-b", 10).result(timeout=20)[1]}

        assert request("a", "new-a", 10, other_request) == ({"replayed": False}, False)
    table = queue.database.tables.work_request
    with queue.database.read() as connection:
        assert connection.scalar(sqlalchemy.select(sqlalchemy.func.count()).select_from(table)) == 2
