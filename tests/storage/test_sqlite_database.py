"""The SQLite database of a scenario's state and its data store."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError
from tests.support.records import report

from reef.core.snapshot import SnapshotRef
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql import setup as sql_setup
from reef.storage.sql.scenario import sqlite as sqlite_module
from reef.storage.sql.scenario.schema import SCENARIO_FIRST_VERSION, SCENARIO_SCHEMA_STEPS
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage


def commit(step: int = 1) -> CommitRecord:
    return CommitRecord(
        scenario="math",
        commit_number=step,
        snapshot=SnapshotRef(f"snapshot:{step}", "base"),
        checkpoint=True,
        algorithm_state={"step": step},
        high_water_sequence=step,
        high_water_offset=step,
        consumed_ids=frozenset({f"record-{step}"}),
        recorded_at=1000.0 + step,
    )


@settings(deadline=None)
@given(limit=st.sampled_from([0, 32, 8000]), legacy=st.booleans())
def test_opening_a_database_samples_unused_indexes_and_preserves_the_analysis_limit(limit, legacy):
    with TemporaryDirectory() as root:
        database = Path(root) / "data.sqlite3"
        with closing(sqlite3.connect(database)) as writer:
            writer.executescript(
                "CREATE TABLE dormant(id INTEGER PRIMARY KEY, value INTEGER);"
                "CREATE INDEX by_value ON dormant(value);"
                "WITH RECURSIVE numbers(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM numbers WHERE n<30000)"
                " INSERT INTO dormant SELECT n, n % 20 FROM numbers;"
            )
        # A fresh connection has never read the populated table. Count VM steps to detect a full index scan.
        engine = create_engine(f"sqlite:///{database}")
        try:
            with engine.begin() as connection:
                if legacy:
                    engine.dialect.server_version_info = (3, 45, 0)
                connection.exec_driver_sql(f"PRAGMA analysis_limit = {limit}")
                steps = 0

                def progress():
                    nonlocal steps
                    steps += 1000
                    return 0

                driver = connection.connection.driver_connection
                driver.set_progress_handler(progress, 1000)
                try:
                    sql_setup.optimize_sqlite(connection)
                finally:
                    driver.set_progress_handler(None, 0)
                assert steps < 100000
                assert connection.exec_driver_sql("PRAGMA analysis_limit").scalar_one() == limit
                assert connection.exec_driver_sql("SELECT stat FROM sqlite_stat1 WHERE idx='by_value'").scalar_one()
        finally:
            engine.dispose()


def test_a_read_transaction_keeps_one_snapshot_while_another_connection_commits(tmp_path):
    database = tmp_path / "math.sqlite3"
    with closing(SQLiteScenarioDatabase(database)) as reader, closing(SQLiteScenarioDatabase(database)) as writer:
        with reader._transaction(write=False) as connection:
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM scenario_commit").scalar_one() == 0
            writer.commit_history().append(commit())
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM scenario_commit").scalar_one() == 0
        assert len(reader.commit_history().records()) == 1


def test_a_storage_keeps_the_records_in_its_own_data_store_across_a_restart(tmp_path):
    first = report("r1")
    with closing(SQLiteScenarioStorage(tmp_path)) as storage, closing(storage.open("math")) as session:
        session.records.append(first)
    with closing(SQLiteScenarioStorage(tmp_path)) as storage, closing(storage.open("math")) as session:
        assert session.records.read("math", "r1") == first
        assert storage.data.read("math", "math/r1") is not None


class SwitchCursor:
    def __init__(self, row) -> None:
        self._row = row

    def fetchone(self):
        return self._row


class SwitchReplies:
    """A connection whose journal-mode switch answers the way SQLite would.

    Replies are played in order and the last one repeats: ``"busy"`` raises
    SQLITE_BUSY, the way a contended switch does; any other value is returned as
    the resulting journal mode, which is how SQLite reports a switch it declined
    to make.
    """

    def __init__(self, *replies: str) -> None:
        self._replies = list(replies)
        self.calls = 0

    def exec_driver_sql(self, statement: str) -> SwitchCursor:
        self.calls += 1
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if reply == "busy":
            raise OperationalError(statement, None, sqlite3.OperationalError("database is locked"))
        return SwitchCursor((reply,))


@pytest.mark.unit
def test_a_storage_opens_a_scenario_again_without_the_write_lock(tmp_path):
    """The first open of a scenario makes its tables and its generation in write transactions. A later open by the
    same storage only reads them, so it does not wait for a writer of the scenario's database or of the data store."""
    storage = SQLiteScenarioStorage(tmp_path)
    try:
        storage.open("math").close()
        for database in (storage.state_paths("math")[0], tmp_path / "data" / "data-store.sqlite3"):
            with closing(sqlite3.connect(database, timeout=0)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                started = monotonic()
                storage.open("math").close()
                assert monotonic() - started < 25
    finally:
        storage.close()


def read_settings(storage: SQLiteScenarioStorage) -> None:
    storage.read_settings("math")


def open_session(storage: SQLiteScenarioStorage) -> None:
    storage.open("math").close()


@pytest.fixture
def storages(tmp_path: Path) -> Iterator[tuple[SQLiteScenarioStorage, SQLiteScenarioStorage]]:
    """Two storages of one directory, as of two services. Both opened the scenario "math", whose owner is "acme"."""
    with closing(SQLiteScenarioStorage(tmp_path)) as first, closing(SQLiteScenarioStorage(tmp_path)) as second:
        first.write_settings("math", ScenarioSettings(owner="acme"))
        for storage in (first, second):
            open_session(storage)
        yield first, second


@contextmanager
def changed_by_another(storage: SQLiteScenarioStorage) -> Iterator[sqlite3.Connection]:
    """A connection to the database of "math" whose changes are committed at the end."""
    with closing(sqlite3.connect(storage.state_paths("math")[0])) as connection, connection:
        yield connection


@pytest.mark.unit
@pytest.mark.parametrize("call", [read_settings, open_session])
def test_an_open_of_a_current_database_waits_for_no_writer(tmp_path: Path, call) -> None:
    with closing(SQLiteScenarioStorage(tmp_path)) as writer, closing(SQLiteScenarioStorage(tmp_path)) as storage:
        writer.write_settings("math", ScenarioSettings(owner="acme"))
        # Another service makes the generation of the records.
        open_session(writer)
        with closing(sqlite3.connect(writer.state_paths("math")[0], timeout=0)) as held:
            held.execute("BEGIN IMMEDIATE")
            started = monotonic()
            # Also the first open of a storage.
            call(storage)
            assert monotonic() - started < 25


@pytest.mark.unit
@pytest.mark.parametrize("call", [read_settings, open_session])
def test_a_database_that_a_later_reef_upgraded_meanwhile_is_refused(storages, call) -> None:
    first, second = storages
    with changed_by_another(first) as connection:
        connection.execute("UPDATE schema_version SET version = 999")
    for storage in (first, second):
        with pytest.raises(ReefError, match="a later Reef wrote them"):
            call(storage)
    with changed_by_another(first) as connection:
        assert connection.execute("SELECT version FROM schema_version").fetchall() == [(999,)]


@pytest.mark.unit
@pytest.mark.parametrize("call", [read_settings, open_session])
@pytest.mark.parametrize("version", [SCENARIO_FIRST_VERSION, SCENARIO_FIRST_VERSION + 1])
def test_an_older_database_that_replaces_the_file_is_upgraded(storages, call, version: int) -> None:
    storage, _ = storages
    config = {"records": {"window": 2}}
    with changed_by_another(storage) as connection:
        # An earlier Reef stored a samples config, which is no setting any more. The last step moves the older sandbox key.
        name = "record2sample_config" if version == SCENARIO_FIRST_VERSION else "samples_config"
        connection.execute("INSERT INTO scenario_setting VALUES (?, ?)", (name, json.dumps(config)))
        connection.execute(
            "INSERT INTO scenario_setting VALUES (?, ?)", ("artifact_evaluation", '{"environment": "e2b"}')
        )
        if version == SCENARIO_FIRST_VERSION:
            connection.execute("DROP TABLE schema_version")
        else:
            connection.execute("UPDATE schema_version SET version = ?", (version,))
    call(storage)
    with changed_by_another(storage) as connection:
        assert connection.execute("SELECT version FROM schema_version").fetchall() == [
            (SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS),)
        ]
    settings = storage.read_settings("math")
    assert settings == ScenarioSettings(owner="acme", artifact_evaluation={"sandbox": "e2b"})


@pytest.mark.unit
@pytest.mark.parametrize("call", [read_settings, open_session])
def test_an_open_makes_a_table_that_came_without_a_new_version(storages, call) -> None:
    storage, _ = storages
    with changed_by_another(storage) as connection:
        connection.execute("DROP TABLE artifact_evaluation_model")
    call(storage)
    with changed_by_another(storage) as connection:
        assert connection.execute("SELECT count(*) FROM artifact_evaluation_model").fetchone() == (0,)


@pytest.mark.unit
def test_a_read_of_settings_that_no_one_changed_runs_no_statement_and_a_change_is_read(storages) -> None:
    first, second = storages
    assert second.read_settings("math").owner == "acme"
    database = second.settings_databases[second._scenario_key("math")][1]
    statements: list[str] = []
    event.listen(database._engine, "before_cursor_execute", lambda *call: statements.append(call[2]))
    assert second.read_settings("math").owner == "acme"
    assert statements == []
    # A write of another service, a write of this one, and a write of a connection that is not Reef's.
    first.write_settings("math", ScenarioSettings(owner="beta"))
    assert second.read_settings("math").owner == "beta"
    second.write_settings("math", ScenarioSettings(owner="gamma"))
    assert second.read_settings("math").owner == "gamma"
    assert first.read_settings("math").owner == "gamma"
    with changed_by_another(second) as connection:
        connection.execute("UPDATE scenario_setting SET value_json = '\"delta\"' WHERE name = 'owner'")
    assert [storage.read_settings("math").owner for storage in (first, second)] == ["delta", "delta"]
    del statements[:]
    assert second.read_settings("math").owner == "delta"
    assert statements == []


@pytest.mark.unit
def test_a_storage_that_read_the_settings_makes_a_table_that_another_removed_after(storages) -> None:
    storage, _ = storages
    assert storage.read_settings("math").owner == "acme"
    with changed_by_another(storage) as connection:
        connection.execute("DROP TABLE artifact_evaluation_model")
    assert storage.read_settings("math").owner == "acme"
    with changed_by_another(storage) as connection:
        assert connection.execute("SELECT count(*) FROM artifact_evaluation_model").fetchone() == (0,)


@pytest.mark.unit
def test_the_settings_of_a_scenario_that_another_service_deleted_make_no_database(storages) -> None:
    first, second = storages
    first.archive("math")
    assert second.read_settings("math") == ScenarioSettings()
    assert not any(path.exists() for path in second.state_paths("math"))


@pytest.mark.unit
def test_read_settings_creates_no_database_when_file_is_archived_after_exists_check(
    storages, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = storages
    real_exists = Path.exists
    archived = False
    target = second.state_paths("math")[0]

    def exists_then_archive(self: Path) -> bool:
        nonlocal archived
        present = real_exists(self)
        if not archived and self == target and present:
            archived = True
            first.archive("math")
        return present

    monkeypatch.setattr(Path, "exists", exists_then_archive)
    assert second.read_settings("math") == ScenarioSettings()
    assert archived
    assert not any(path.exists() for path in second.state_paths("math"))


@pytest.mark.unit
@pytest.mark.parametrize("database", [None, ":memory:"])
def test_sqlite_scenario_database_refuses_create_false_for_in_memory_database(database: str | None) -> None:
    with pytest.raises(ValueError, match="create=False applies only to a file database"):
        SQLiteScenarioDatabase(database, create=False)


@pytest.mark.unit
def test_read_settings_handles_operational_error_when_database_is_removed_during_read(
    storages, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, second = storages

    def remove_then_fail(self: SQLiteScenarioDatabase) -> ScenarioSettings:
        for path in second.state_paths("math"):
            path.unlink(missing_ok=True)
        raise OperationalError("SELECT 1", {}, Exception("disk I/O error"))

    monkeypatch.setattr(SQLiteScenarioDatabase, "read_settings", remove_then_fail)
    assert second.read_settings("math") == ScenarioSettings()
    assert not any(path.exists() for path in second.state_paths("math"))


@pytest.mark.unit
def test_read_settings_reraises_operational_error_when_database_still_exists(
    storages, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, _ = storages

    def fail_read(self: SQLiteScenarioDatabase) -> ScenarioSettings:
        raise OperationalError("SELECT 1", {}, Exception("database is locked"))

    monkeypatch.setattr(SQLiteScenarioDatabase, "read_settings", fail_read)
    with pytest.raises(OperationalError, match="database is locked"):
        storage.read_settings("math")


@pytest.mark.unit
def test_a_read_of_the_settings_makes_the_tables_of_a_new_file(storages) -> None:
    storage, _ = storages
    for file in storage.state_paths("math"):
        file.unlink(missing_ok=True)
    storage.state_paths("math")[0].touch()
    assert storage.read_settings("math") == ScenarioSettings()
    with changed_by_another(storage) as connection:
        assert connection.execute("SELECT count(*) FROM scenario_commit").fetchone() == (0,)


def test_a_storage_makes_the_tables_again_when_the_database_file_is_new(tmp_path):
    storage = SQLiteScenarioStorage(tmp_path)
    try:
        storage.open("math").close()
        for file in storage.state_paths("math"):
            file.unlink(missing_ok=True)
        store = storage.open("math")
        try:
            store.append_commit(expected_commit_number=0, commit=commit())
            assert [record.commit_number for record in store.history()] == [1]
        finally:
            store.close()
    finally:
        storage.close()


def test_a_declined_journal_mode_switch_is_retried_until_the_database_is_wal() -> None:
    # SQLite can return the unchanged mode when it cannot make the switch.
    replies = SwitchReplies("delete", "wal")
    sql_setup.enable_wal(replies, "records.sqlite3", timeout_seconds=1, retry_seconds=0)
    assert replies.calls >= 2


@pytest.mark.unit
@pytest.mark.parametrize("reply, reported", [("busy", "unknown"), ("delete", "delete")])
def test_a_switch_that_never_lands_names_the_database_and_the_wait(reply: str, reported: str) -> None:
    with pytest.raises(
        ReefError, match=rf"could not switch records\.sqlite3 to WAL within 0\.01s;.*mode is {reported}"
    ):
        sql_setup.enable_wal(SwitchReplies(reply), "records.sqlite3", timeout_seconds=0.01, retry_seconds=0.001)


@pytest.mark.unit
def test_concurrent_openers_all_upgrade_a_rollback_mode_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "records.sqlite3"

    def open_store(_: int) -> ScenarioSettings:
        with SQLiteScenarioDatabase(database) as store:
            return store.read_settings()

    with closing(sqlite3.connect(database, check_same_thread=False)) as holder:
        holder.execute("CREATE TABLE old_table (value TEXT)")
        holder.commit()
        # A real write transaction prevents the switch until both openers have tried.
        holder.execute("BEGIN IMMEDIATE")
        retrying = Barrier(2, action=holder.rollback)

        def wait_for_unlock(_: float) -> None:
            if holder.in_transaction:
                retrying.wait(timeout=60)

        monkeypatch.setattr(sql_setup, "time", SimpleNamespace(monotonic=monotonic, sleep=wait_for_unlock))
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert tuple(executor.map(open_store, range(2))) == (ScenarioSettings(),) * 2
    with closing(sqlite3.connect(database)) as reopened:
        assert reopened.execute("PRAGMA journal_mode").fetchone() == ("wal",)


@pytest.mark.unit
def test_an_open_adds_the_evaluation_indexes_without_a_new_version(tmp_path: Path) -> None:
    expected = {
        "artifact_evaluation_created_seq",
        "artifact_evaluation_state_created_seq",
        "artifact_evaluation_start_pending",
    }
    path = tmp_path / "scenario.sqlite3"
    with SQLiteScenarioDatabase(path):
        pass
    with closing(sqlite3.connect(path)) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert expected <= names
        # A database of an earlier Reef: the same version, without the indexes.
        for name in expected:
            connection.execute(f"DROP INDEX {name}")
        connection.commit()
        (version,) = connection.execute("SELECT version FROM schema_version").fetchone()

    with SQLiteScenarioDatabase(path):
        pass
    with closing(sqlite3.connect(path)) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        # The version stays, so the earlier Reef still opens the database.
        assert connection.execute("SELECT version FROM schema_version").fetchone() == (version,)
    assert expected <= names
    assert version == SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)


@pytest.mark.unit
def test_repeated_read_settings_reuses_cached_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = ScenarioSettings(owner="acme", owner_change_step="reload")
    with closing(SQLiteScenarioStorage(tmp_path)) as storage:
        storage.write_settings("math", expected)
        assert storage.read_settings("math") == expected
        ((_, cached_db),) = storage.settings_databases.values()

        engine_calls = 0
        upgrade_calls = 0
        statements: list[str] = []
        real_create_engine = sqlite_module.create_engine
        real_upgrade_schema = sqlite_module.upgrade_schema

        def count_create_engine(*args, **kwargs):
            nonlocal engine_calls
            engine_calls += 1
            return real_create_engine(*args, **kwargs)

        def count_upgrade_schema(*args, **kwargs):
            nonlocal upgrade_calls
            upgrade_calls += 1
            return real_upgrade_schema(*args, **kwargs)

        def record_statement(_conn, _cursor, statement: str, _params, _context, _executemany) -> None:
            statements.append(statement)

        monkeypatch.setattr(sqlite_module, "create_engine", count_create_engine)
        monkeypatch.setattr(sqlite_module, "upgrade_schema", count_upgrade_schema)
        event.listen(cached_db._engine, "before_cursor_execute", record_statement)
        try:
            for _ in range(5):
                assert storage.read_settings("math") == expected
            assert engine_calls == 0
            assert upgrade_calls == 0
            assert not any("BEGIN IMMEDIATE" in statement.upper() for statement in statements)

            advanced = ScenarioSettings(owner="acme", owner_change_step="copy")
            assert storage.advance_owner_change("math", expected) == advanced
            storage.write_settings("math", ScenarioSettings(owner="acme"))
            assert engine_calls == 0
        finally:
            event.remove(cached_db._engine, "before_cursor_execute", record_statement)


@pytest.mark.unit
def test_cached_settings_database_sees_cross_instance_writes(tmp_path: Path) -> None:
    with closing(SQLiteScenarioStorage(tmp_path)) as first, closing(SQLiteScenarioStorage(tmp_path)) as second:
        initial = ScenarioSettings(owner="acme")
        updated = ScenarioSettings(owner="beta", serves=False)
        first.write_settings("math", initial)
        assert first.read_settings("math") == initial
        second.write_settings("math", updated)
        assert first.read_settings("math") == updated


@pytest.mark.unit
def test_cached_settings_database_evicts_on_archive_unlink_recreation_and_newer_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed_paths: list[str] = []
    real_close = SQLiteScenarioDatabase.close

    def record_close(self: SQLiteScenarioDatabase) -> None:
        closed_paths.append(self.database)
        real_close(self)

    monkeypatch.setattr(SQLiteScenarioDatabase, "close", record_close)
    with closing(SQLiteScenarioStorage(tmp_path)) as first, closing(SQLiteScenarioStorage(tmp_path)) as second:
        first.write_settings("math", ScenarioSettings(owner="acme"))
        assert first.read_settings("math") == ScenarioSettings(owner="acme")
        math_path = first.state_paths("math")[0]
        first.archive("math")
        assert str(math_path) in closed_paths
        assert first.settings_databases == {}
        assert first.read_settings("math") == ScenarioSettings()
        assert not any(path.exists() for path in first.state_paths("math"))

        first.write_settings("code", ScenarioSettings(owner="old"))
        assert first.read_settings("code") == ScenarioSettings(owner="old")
        code_path = first.state_paths("code")[0]
        closed_paths.clear()
        for path in first.state_paths("code"):
            path.unlink(missing_ok=True)
        assert first.read_settings("code") == ScenarioSettings()
        assert str(code_path) in closed_paths
        assert first.settings_databases == {}

        second.write_settings("code", ScenarioSettings(owner="new"))
        assert first.read_settings("code") == ScenarioSettings(owner="new")

        closed_paths.clear()
        with closing(sqlite3.connect(code_path)) as connection, connection:
            connection.execute("UPDATE schema_version SET version = 999")
        with pytest.raises(ReefError, match="a later Reef wrote them"):
            first.read_settings("code")
        assert str(code_path) in closed_paths
        assert first.settings_databases == {}


@pytest.mark.unit
def test_cached_settings_database_lru_eviction_and_close_closes_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite_module, "MAX_CACHED_SETTINGS_DATABASES", 2)
    closed_paths: list[str] = []
    real_close = SQLiteScenarioDatabase.close

    def record_close(self: SQLiteScenarioDatabase) -> None:
        closed_paths.append(self.database)
        real_close(self)

    monkeypatch.setattr(SQLiteScenarioDatabase, "close", record_close)
    storage = SQLiteScenarioStorage(tmp_path)
    try:
        storage.write_settings("alpha", ScenarioSettings(owner="a"))
        storage.write_settings("beta", ScenarioSettings(owner="b"))
        storage.write_settings("gamma", ScenarioSettings(owner="c"))
        alpha_path = str(storage.state_paths("alpha")[0])
        beta_path = str(storage.state_paths("beta")[0])
        gamma_path = str(storage.state_paths("gamma")[0])
        assert storage.settings_databases == {}
        closed_paths.clear()

        assert storage.read_settings("alpha") == ScenarioSettings(owner="a")
        assert storage.read_settings("beta") == ScenarioSettings(owner="b")
        assert closed_paths == []

        # Refresh alpha so beta becomes least recently used.
        assert storage.read_settings("alpha") == ScenarioSettings(owner="a")
        assert storage.read_settings("gamma") == ScenarioSettings(owner="c")
        assert closed_paths == [beta_path]
        assert len(storage.settings_databases) == 2
    finally:
        storage.close()
    assert storage.settings_databases == {}
    assert set(closed_paths[1:]) == {alpha_path, gamma_path}
