"""On PostgreSQL, a change of a queue frees the queue before it is on disk, and no answer leaves before it is."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import event

from reef.core.work.queue import NewWork
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError
from reef.storage.sql.coordination import database as database_module
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


@pytest.fixture
def queue(postgres_config):
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        yield SQLWorkQueue(database, lease_seconds=600)


def test_a_change_frees_its_queue_before_the_flush_and_other_writes_do_not(queue) -> None:
    def setting(connection) -> str:
        return connection.exec_driver_sql("SHOW synchronous_commit").scalar()

    with queue.database.write_queues(("q",)) as (connection, _):
        assert setting(connection) == "off"
    with queue.database.connection(write=True) as connection:
        assert setting(connection) == "on"
    with queue.database.connection() as connection:
        assert setting(connection) == "on"


def test_a_server_without_the_log_functions_commits_to_disk_under_the_lock(postgres_config, monkeypatch) -> None:
    url, schema = postgres_config
    monkeypatch.setattr(database_module, "FLUSH_LOG", "SELECT no_such_function()")
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        queue = SQLWorkQueue(database)
        with database.write_queues(("q",)) as (connection, _):
            assert connection.exec_driver_sql("SHOW synchronous_commit").scalar() == "on"
        queue.append(NewWork("q", "a", "s", "k", {}))
        taken = queue.take("q", "w", ["k"])
        assert queue.finish("q", "a", "w", {}, claim=taken).state == "finished"


def operate(queue: SQLWorkQueue, operation: str, name: str) -> None:
    """Call one operation of ``queue`` that changes items or reads them, for one of a few items."""
    match operation:
        case "append":
            queue.append(NewWork("q", name, "s", "k", {}))
        case "append other":
            queue.append(NewWork("q", name, "s", "k", {"other": 1}))
        case "append two":
            queue.append_many([NewWork("q", name, "s", "k", {}), NewWork(JOBS_QUEUE, name, "s", "k", {})])
        case "transaction":
            with queue.transaction("q") as bound:
                bound.append(NewWork("q", name, "s", "k", {}))
                bound.take("q", "w", ["k"])
        case "take":
            queue.take("q", "w", ["k"])
        case "finish":
            queue.finish("q", name, "w", {})
        case "cancel":
            queue.cancel("q", name, "stop")
        case "changes":
            queue.read_changes("q", 0)
        case "snapshot":
            with queue.read_transaction() as bound:
                bound.items("q")
        case "expire":
            queue.maintenance.requeue_expired()
        case _:
            with queue.job_locks.hold(name):
                pass


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    st.lists(
        st.tuples(
            st.sampled_from(
                [
                    "append",
                    "append other",
                    "append two",
                    "transaction",
                    "take",
                    "finish",
                    "cancel",
                    "changes",
                    "snapshot",
                    "expire",
                    "hold",
                ]
            ),
            st.sampled_from("ab"),
        ),
        max_size=8,
    )
)
def test_each_answer_waits_until_what_it_read_or_wrote_is_on_disk(queue, operations) -> None:
    """After each call, also one that is refused, no connection has read or committed anything since its last flush."""
    borrowed: set[object] = set()

    @event.listens_for(queue.database.engine, "checkout")
    def note(connection, record, proxy) -> None:
        borrowed.add(connection)

    for operation, name in operations:
        with suppress(WorkConflictError, WorkLeaseLostError):
            operate(queue, operation, name)
        assert borrowed
        assert not any(connection.reads_unflushed for connection in borrowed)
    event.remove(queue.database.engine, "checkout", note)


def test_a_refusal_waits_for_the_change_that_caused_it(queue) -> None:
    statements: list[str] = []
    queue.append(NewWork("q", "a", "s", "k", {}))
    event.listen(queue.database.engine, "before_cursor_execute", lambda *call: statements.append(call[2]))
    with pytest.raises(ReefError), queue.database.connection(write=True) as connection:
        queue.rows.row(connection, "q", "a", lock=True)
        raise ReefError("refused")
    assert len(statements) == 2


def test_a_held_job_is_on_disk_when_its_holder_gets_it(queue, monkeypatch) -> None:
    """A change between the read that waits for the disk and the lock makes ``hold`` read again."""
    queue.append(NewWork(JOBS_QUEUE, "job", "s", "k", {}))
    row, reads = queue.rows.row, []

    def change_after_the_first_read(connection, name, item_id, *, lock=False):
        item = row(connection, name, item_id, lock=lock)
        reads.append(lock)
        if len(reads) == 1:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(queue.append_note).result()
        return item

    monkeypatch.setattr(
        queue, "append_note", lambda: queue.write_metadata(JOBS_QUEUE, "job", "note", 1), raising=False
    )
    monkeypatch.setattr(queue.job_locks.rows, "row", change_after_the_first_read)
    with queue.job_locks.hold("job") as held:
        assert held.metadata == {"note": 1}
    assert reads.count(True) >= 2
