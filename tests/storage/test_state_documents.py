"""The contract of the state documents of a scenario on every bundled scenario storage."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, closing, suppress
from threading import Event

import pytest
from sqlalchemy import Connection, event

from reef.core.errors import ScenarioDeletedError
from reef.protocol.base import ReefError
from reef.storage.scenario.state_documents import StateStorageReads, StateStore, StateStoreReads
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage


def test_a_state_document_is_replaced_and_removed(session):
    store = session.states.open("runs")
    assert store.state_document("cursor") is None and store.state_document_keys() == ()
    store.write_state_document(key="cursor", document='{"next":1}')
    store.write_state_document(key="cursor", document='{"next":2}')
    store.write_state_document(key="open/00010", document="ten")
    store.write_state_document(key="open/00002", document="")
    store.write_state_document(key="OPEN/00001", document="other prefix")
    store.write_state_document(key="open%", document="no pattern")
    assert store.state_document("cursor") == '{"next":2}', "a write replaces the document of the key"
    assert store.state_document("open/00002") == ""
    assert store.state_document_keys() == ("OPEN/00001", "cursor", "open%", "open/00002", "open/00010")
    assert store.state_document_keys(prefix="open/") == ("open/00002", "open/00010"), "the prefix is exact"
    assert store.state_document_keys(prefix="open%") == ("open%",)

    store.delete_state_document(key="open/00002")
    store.delete_state_document(key="open/00002")
    store.delete_state_document(key="unknown")
    assert store.state_document("open/00002") is None
    assert store.state_document_keys(prefix="open/") == ("open/00010",), "an unknown key changes nothing"
    with pytest.raises(ValueError, match="non-empty key"):
        store.write_state_document(key="", document="x")
    assert session.states.open("other").state_document_keys() == ()
    with pytest.raises(ValueError, match="non-empty string"):
        session.states.open("")


def check_state_document_reads(store: StateStore) -> None:
    """Write state documents whose keys sort in another order by language than by code point, and check each read by
    prefix against Python's order and against the default reads of ``StateStoreReads``."""
    keys = ("run/a", "run/B", "run/é", "run/%", "run/_", "run/\uffff", "run/\U0001f41f", "run0", "ru", "open-run/a")
    nested = ("run/a/round/000000002", "run/a/round/000000010", "run/a/round/000000001", "run/a/summary/000000001")
    documents = {key: f"text of {key}" for key in (*keys, *nested)}
    for key, document in documents.items():
        store.write_state_document(key=key, document=document)
    for prefix in ("", "run/", "run/a", "run/a/round/", "run/\U0001f41f", "run/%", "none/"):
        found = [(key, documents[key]) for key in sorted(documents) if key.startswith(prefix)]
        direct = [(key, document) for key, document in found if "/" not in key.removeprefix(prefix)]
        assert store.state_document_keys(prefix=prefix) == tuple(key for key, _ in found)
        assert list(store.state_documents(prefix=prefix).items()) == found
        assert list(store.state_documents(prefix=prefix, nested=False).items()) == direct
        assert list(StateStoreReads.state_documents(store, prefix=prefix).items()) == found
        assert list(StateStoreReads.state_documents(store, prefix=prefix, nested=False).items()) == direct
        for count in (1, 2, len(documents) + 1):
            assert list(store.latest_state_documents(prefix=prefix, count=count).items()) == found[-count:]
            assert list(StateStoreReads.latest_state_documents(store, prefix=prefix, count=count).items()) == (
                found[-count:]
            )


def test_state_documents_are_read_by_prefix_in_code_point_order(session):
    check_state_document_reads(session.states.open("runs"))


def test_postgres_reads_state_documents_in_code_point_order_under_another_collation(postgres_config, tmp_path):
    url, schema = postgres_config
    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage,
        closing(storage.open("math")) as session,
    ):
        store = session.states.open("runs")
        with store.database._transaction(write=True) as connection:
            # A database of another locale sorts "a" before "B" and skips punctuation.
            connection.exec_driver_sql(
                f'ALTER TABLE {schema}.task_state_document ALTER COLUMN document_key TYPE text COLLATE "en-x-icu"'
            )
        check_state_document_reads(store)


def test_task_reads_read_the_stored_state_without_a_session(open_durable_storage, monkeypatch):
    with closing(open_durable_storage()) as storage, closing(open_durable_storage()) as writer:
        with storage.state_reads("math") as reads:
            assert reads.open("runs").state_document_keys() == (), "a scenario that was not opened yet has no document"
        with closing(writer.open("math")) as session, monkeypatch.context() as patched:
            patched.setattr(storage, "open", lambda scenario: pytest.fail("the read opened a session"))
            store = session.states.open("runs")
            for text in ("first", "second"):
                store.write_state_document(key="cursor", document=text)
                with storage.state_reads("math") as reads:
                    assert reads.open("runs").state_documents() == {"cursor": text}, "each block reads the store"
                    assert reads.open("other").state_document("cursor") is None
        writer.archive("math")
        with pytest.raises(ScenarioDeletedError), storage.state_reads("math"):
            pass


def test_a_state_read_that_starts_during_an_archive_of_its_storage_waits_for_it(open_durable_storage, monkeypatch):
    """A read of the same storage that starts while the storage archives the scenario waits for the archive, and then
    finds the scenario deleted, as a session does. So the round check of a script refuses its call."""
    reads: list[Future[str | None]] = []
    started = Event()

    def read() -> str | None:
        with storage.state_reads("math") as states:
            return states.open("runs").state_document("run-1")

    with closing(open_durable_storage()) as storage, ThreadPoolExecutor(1) as pool:
        with closing(storage.open("math")) as session:
            session.states.open("runs").write_state_document(key="run-1", document="running")
        delete_scenario = storage.data.delete_scenario
        state_reads = storage.state_reads

        def started_task_reads(scenario: str) -> AbstractContextManager[StateStorageReads]:
            started.set()
            return state_reads(scenario)

        def delete_during_a_read(owner: str, scenario: str) -> int:
            reads.append(pool.submit(read))
            assert started.wait(60)
            with suppress(TimeoutError):
                reads[0].result(timeout=0.5)
            assert not reads[0].done(), "the read waits for the archive"
            return delete_scenario(owner, scenario)

        monkeypatch.setattr(storage, "state_reads", started_task_reads)
        monkeypatch.setattr(storage.data, "delete_scenario", delete_during_a_read)
        storage.archive("math")
        with pytest.raises(ScenarioDeletedError):
            reads[0].result(timeout=60)


def test_a_postgres_state_read_that_a_retirement_overtakes_is_refused(postgres_config, tmp_path):
    """Another process retires the generation while a block reads its snapshot. The block raises at its end, as the
    next read of a session does, so the round check of a script does not admit a call on what it read."""
    url, schema = postgres_config
    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage,
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as control,
    ):
        with closing(storage.open("math")) as session:
            session.states.open("runs").write_state_document(key="run-1", document="running")
        with pytest.raises(RuntimeError, match="archived"), storage.state_reads("math") as states:
            assert states.open("runs").state_document("run-1") == "running"
            control.archive("math")
            assert states.open("runs").state_document("run-1") == "running", "the snapshot is older than the archive"


def test_a_postgres_state_read_is_refused_once_the_storage_closes(postgres_config, tmp_path):
    url, schema = postgres_config
    storage = PostgresScenarioStorage(url, tmp_path, schema=schema)
    with closing(storage.open("math")):
        pass
    with ThreadPoolExecutor(1) as pool:
        # An operation in progress holds the close, which refuses each new use of the storage.
        with storage.operation("other"):
            closed = pool.submit(storage.close)
            with storage.condition:
                storage.condition.wait_for(lambda: storage.closing, timeout=60)
            with pytest.raises(RuntimeError, match="closed"), storage.state_reads("math"):
                pass
        closed.result(timeout=60)


def test_postgres_task_reads_are_one_snapshot_that_waits_for_no_writer(postgres_config, tmp_path):
    url, schema = postgres_config
    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage,
        closing(storage.open("math")) as session,
        ThreadPoolExecutor(1) as pool,
    ):
        store = session.states.open("runs")
        store.write_state_document(key="cursor", document="first")
        transactions: list[Connection] = []

        def read() -> str | None:
            with storage.state_reads("math") as reads:
                return reads.open("runs").state_document("cursor")

        event.listen(storage._database._engine, "begin", transactions.append)
        # Another thread uses the name, and another transaction holds the lock of its generation.
        with storage.operation("math"), storage._database.transaction() as connection:
            storage._database.lock_generation(connection, "math")
            transactions.clear()
            assert pool.submit(read).result(timeout=60) == "first"
        # The snapshot, and the check after the block that its generation is still active.
        assert len(transactions) == 2
        with storage.state_reads("math") as reads:
            snapshot = reads.open("runs")
            assert snapshot.state_document("cursor") == "first"
            store.write_state_document(key="cursor", document="second")
            assert snapshot.state_document("cursor") == "first"
            assert isinstance(snapshot, StateStore)
            with pytest.raises(ReefError, match="takes no writes"):
                snapshot.write_state_document(key="cursor", document="third")
        assert read() == "second"


def test_state_documents_survive_a_restart_and_archive_retires_them(open_durable_storage):
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        store = session.states.open("runs")
        store.write_state_document(key="cursor", document="first")
        store.write_state_document(key="cursor", document="second")
        store.write_state_document(key="open/00000", document="removed")
        store.delete_state_document(key="open/00000")

    with closing(open_durable_storage()) as storage:
        with closing(storage.open("math")) as session:
            store = session.states.open("runs")
            assert store.state_document_keys() == ("cursor",) and store.state_document("cursor") == "second"
        storage.archive("math")
        with pytest.raises(ScenarioDeletedError):
            storage.open("math")


def test_the_archive_retires_the_generated_tasks_of_an_older_reef(open_durable_storage):
    """No code reads these rows, and they go with the scenario as its other rows do."""
    with closing(open_durable_storage()) as storage:
        with closing(storage.open("math")) as session:
            store = session.states.open("runs")
            tables = store.table.metadata.tables
            (documents,) = (table for table in tables.values() if table.name == "task_document")
            with store.database._transaction(write=True) as connection:
                connection.execute(documents.insert().values(**store.key, document_key="old", document="kept"))
        storage.archive("math")
        with pytest.raises(ScenarioDeletedError):
            storage.open("math")


def test_an_archived_postgres_session_writes_no_state_document(postgres_config, tmp_path):
    url, schema = postgres_config
    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage,
        closing(storage.open("math")) as session,
    ):
        store = session.states.open("runs")
        storage.archive("math")
        with pytest.raises(RuntimeError, match="archived"):
            store.write_state_document(key="cursor", document="late")
