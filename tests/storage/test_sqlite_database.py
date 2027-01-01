"""The SQLite database of a scenario's state and its data store."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError

from reef.core.snapshot import SnapshotRef
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql import setup as sql_setup
from reef.storage.sql.scenario import sqlite as sqlite_module
from reef.storage.sql.scenario.schema import SCENARIO_FIRST_VERSION, SCENARIO_SCHEMA_STEPS
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage
from tests.support.records import report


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


def read_settings(storage: SQLiteScenarioStorage) -> None:
    storage.read_settings("math")


def open_session(storage: SQLiteScenarioStorage) -> None:
    storage.open("math").close()


@contextmanager
def services(tmp_path: Path) -> Iterator[tuple[SQLiteScenarioStorage, SQLiteScenarioStorage]]:
    """Two storages of one directory, as of two services. Both opened the scenario "math", whose owner is "acme"."""
    with closing(SQLiteScenarioStorage(tmp_path)) as first, closing(SQLiteScenarioStorage(tmp_path)) as second:
        first.write_settings("math", ScenarioSettings(owner="acme"))
        for storage in (first, second):
            open_session(storage)
        yield first, second


@pytest.fixture
def storages(tmp_path: Path) -> Iterator[tuple[SQLiteScenarioStorage, SQLiteScenarioStorage]]:
    with services(tmp_path) as pair:
        yield pair


@contextmanager
def changed_by_another(storage: SQLiteScenarioStorage) -> Iterator[sqlite3.Connection]:
    """A connection to the database of "math" whose changes are committed at the end."""
    with closing(sqlite3.connect(storage.state_paths("math")[0])) as connection, connection:
        yield connection


@pytest.mark.integration
@pytest.mark.parametrize("call", [read_settings, open_session])
def test_new_and_warm_services_read_the_current_generation_during_writes_to_both_stores(tmp_path: Path, call) -> None:
    with closing(SQLiteScenarioStorage(tmp_path)) as writer, closing(SQLiteScenarioStorage(tmp_path)) as storage:
        writer.write_settings("math", ScenarioSettings(owner="acme"))
        # Another service makes the generation of the records.
        open_session(writer)
        paths = (writer.state_paths("math")[0], tmp_path / "data" / "data-store.sqlite3")
        with (
            closing(sqlite3.connect(paths[0], timeout=0)) as state,
            closing(sqlite3.connect(paths[1], timeout=0)) as data,
        ):
            for connection in (state, data):
                connection.execute("BEGIN IMMEDIATE")
            started = monotonic()
            call(storage)
            for reader in (writer, storage):
                assert reader.read_settings("math") == ScenarioSettings(owner="acme")
                open_session(reader)
            assert state.in_transaction and data.in_transaction
            assert monotonic() - started < 25
        writer.write_settings("math", ScenarioSettings(owner="updated"))
        assert storage.read_settings("math") == ScenarioSettings(owner="updated")


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(
    st.sampled_from([read_settings, open_session]),
    st.sampled_from([SCENARIO_FIRST_VERSION, SCENARIO_FIRST_VERSION + 1]),
    st.booleans(),
)
def test_both_services_reject_future_versions_then_migrate_and_repair_the_replacement(
    call: Callable[[SQLiteScenarioStorage], None], version: int, warm: bool
) -> None:
    with TemporaryDirectory() as folder, services(Path(folder)) as pair:
        first, second = pair
        if warm:
            for storage in pair:
                assert storage.read_settings("math") == ScenarioSettings(owner="acme")
        with changed_by_another(first) as connection:
            connection.execute("UPDATE schema_version SET version = 999")
        for storage in (first, second):
            with pytest.raises(ReefError, match="a later Reef wrote them"):
                call(storage)
        with changed_by_another(first) as connection:
            assert connection.execute("SELECT version FROM schema_version").fetchall() == [(999,)]
        storage = first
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
        assert second.read_settings("math") == settings
        # Drop the unversioned table twice so both the cold and the refreshed settings cache see the repair.
        for repair in (call, read_settings):
            with changed_by_another(second) as connection:
                connection.execute("DROP TABLE artifact_evaluation_model")
            repair(first)
            with changed_by_another(first) as connection:
                assert connection.execute("SELECT count(*) FROM artifact_evaluation_model").fetchone() == (0,)
            assert first.read_settings("math") == second.read_settings("math") == settings


@pytest.mark.integration
def test_a_read_of_settings_that_no_one_changed_runs_no_statement_and_a_change_is_read(storages) -> None:
    first, second = storages
    assert second.read_settings("math").owner == "acme"
    database = second.settings_databases[second._scenario_key("math")][1]
    statements: list[str] = []
    event.listen(database._engine, "before_cursor_execute", lambda *call: statements.append(call[2]))

    def expect_cached(expected: ScenarioSettings) -> None:
        statements.clear()
        assert second.read_settings("math") == expected
        assert statements == []

    expect_cached(ScenarioSettings(owner="acme"))
    updated = ScenarioSettings(owner="beta", serves=False)
    first.write_settings("math", updated)
    assert second.read_settings("math") == updated
    expect_cached(updated)
    current = ScenarioSettings(owner="gamma")
    second.write_settings("math", current)
    assert first.read_settings("math") == second.read_settings("math") == current
    # Neither service can observe a raw SQLite write until commit, and a rollback keeps the cache warm.
    with changed_by_another(second) as connection:
        for owner in ("discarded", "delta"):
            connection.execute("UPDATE scenario_setting SET value_json = ? WHERE name = 'owner'", (json.dumps(owner),))
            assert first.read_settings("math") == current
            expect_cached(current)
            if owner == "discarded":
                connection.rollback()
                expect_cached(current)
    committed = ScenarioSettings(owner="delta")
    assert first.read_settings("math") == second.read_settings("math") == committed
    expect_cached(committed)


@pytest.mark.integration
def test_archive_during_a_settings_lookup_invalidates_both_services_without_recreating_the_file(
    storages, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = storages
    real_exists = Path.exists
    archived = False
    target = second.state_paths("math")[0]
    assert second.read_settings("math") == ScenarioSettings(owner="acme")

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
    assert first.read_settings("math") == second.read_settings("math") == ScenarioSettings()
    assert not first.settings_databases and not second.settings_databases
    assert not any(path.exists() for path in first.state_paths("math"))


@pytest.mark.integration
@pytest.mark.parametrize("database", [None, ":memory:"])
def test_sqlite_scenario_database_refuses_create_false_for_in_memory_database(database: str | None) -> None:
    with SQLiteScenarioDatabase(database) as store:
        assert store.read_settings() == ScenarioSettings()
    with pytest.raises(ValueError, match="create=False applies only to a file database"):
        SQLiteScenarioDatabase(database, create=False)


@pytest.mark.integration
def test_locked_then_unlinked_settings_recover_only_after_the_new_file_is_initialized(
    storages, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = storages

    def fail_read(self: SQLiteScenarioDatabase) -> ScenarioSettings:
        raise OperationalError("SELECT 1", {}, Exception("database is locked"))

    with monkeypatch.context() as patch:
        patch.setattr(SQLiteScenarioDatabase, "read_settings", fail_read)
        with pytest.raises(OperationalError, match="database is locked"):
            first.read_settings("math")
    assert first.read_settings("math") == ScenarioSettings(owner="acme")

    def remove_then_fail(self: SQLiteScenarioDatabase) -> ScenarioSettings:
        for path in second.state_paths("math"):
            path.unlink(missing_ok=True)
        raise OperationalError("SELECT 1", {}, Exception("disk I/O error"))

    with monkeypatch.context() as patch:
        patch.setattr(SQLiteScenarioDatabase, "read_settings", remove_then_fail)
        assert second.read_settings("math") == ScenarioSettings()
    assert not any(path.exists() for path in second.state_paths("math"))
    assert first.read_settings("math") == ScenarioSettings()
    storage = first
    storage.state_paths("math")[0].touch()
    assert storage.read_settings("math") == ScenarioSettings()
    with changed_by_another(storage) as connection:
        assert connection.execute("SELECT count(*) FROM scenario_commit").fetchone() == (0,)
    second.write_settings("math", ScenarioSettings(owner="recreated"))
    assert first.read_settings("math") == ScenarioSettings(owner="recreated")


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


@pytest.mark.property
@pytest.mark.parametrize("reply, reported", [("busy", "unknown"), ("delete", "delete")])
def test_a_switch_that_never_lands_names_the_database_and_the_wait(reply: str, reported: str) -> None:
    for attempts in range(1, 5):
        recovered = SwitchReplies(*([reply] * attempts), "wal")
        sql_setup.enable_wal(recovered, "records.sqlite3", timeout_seconds=1, retry_seconds=0)
        assert recovered.calls == attempts + 1
    with pytest.raises(
        ReefError, match=rf"could not switch records\.sqlite3 to WAL within 0\.01s;.*mode is {reported}"
    ):
        sql_setup.enable_wal(SwitchReplies(reply), "records.sqlite3", timeout_seconds=0.01, retry_seconds=0.001)


@pytest.mark.integration
def test_concurrent_openers_preserve_existing_rows_through_wal_upgrade_and_unversioned_index_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "records.sqlite3"

    def open_store(_: int) -> ScenarioSettings:
        with SQLiteScenarioDatabase(database) as store:
            return store.read_settings()

    with closing(sqlite3.connect(database, check_same_thread=False)) as holder:
        holder.execute("CREATE TABLE old_table (value TEXT)")
        holder.execute("INSERT INTO old_table VALUES ('preserved')")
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
    expected = {
        "artifact_evaluation_created_seq",
        "artifact_evaluation_state_created_seq",
        "artifact_evaluation_start_pending",
    }
    path = database
    with closing(sqlite3.connect(path)) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert expected <= names
        # A database of an earlier Reef: the same version, without the indexes.
        for name in expected:
            connection.execute(f"DROP INDEX {name}")
        connection.commit()
        (version,) = connection.execute("SELECT version FROM schema_version").fetchone()

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert tuple(executor.map(open_store, range(2))) == (ScenarioSettings(),) * 2
    with closing(sqlite3.connect(path)) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        # The version stays, so the earlier Reef still opens the database.
        assert connection.execute("SELECT version FROM schema_version").fetchone() == (version,)
        assert connection.execute("SELECT value FROM old_table").fetchall() == [("preserved",)]
    assert expected <= names
    assert version == SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)


@pytest.mark.integration
def test_repeated_read_settings_reuses_cached_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = ScenarioSettings(owner="acme", owner_change_step="reload")
    advanced = ScenarioSettings(owner="acme", owner_change_step="copy")
    final = ScenarioSettings(owner="acme")
    other = ScenarioSettings(owner="beta", owner_change_step="reload")
    with closing(SQLiteScenarioStorage(tmp_path)) as storage, monkeypatch.context() as guard:
        storage.write_settings("math", expected)
        storage.write_settings("writing", other)
        assert storage.read_settings("math") == expected
        assert storage.read_settings("writing") == other

        def refuse_reopen(*args, **kwargs):
            pytest.fail("a warm read must reuse the open database without upgrading it")

        guard.setattr(sqlite_module, "create_engine", refuse_reopen)
        with monkeypatch.context() as patch:
            patch.setattr(sqlite_module, "upgrade_schema", refuse_reopen)
            for _ in range(5):
                assert storage.read_settings("math") == expected
                assert storage.read_settings("writing") == other

        assert storage.advance_owner_change("math", other) is None
        assert storage.advance_owner_change("math", expected) == advanced
        assert storage.advance_owner_change("math", expected) is None
        assert storage.read_settings("math") == advanced
        assert storage.advance_owner_change("math", advanced) == final
        assert storage.read_settings("math") == final
        storage.write_settings("math", expected)
        assert storage.read_settings("math") == expected
        storage.write_settings("math", final)
        assert storage.read_settings("math") == final
        assert storage.read_settings("writing") == other

    with closing(SQLiteScenarioStorage(tmp_path)) as reopened:
        assert reopened.read_settings("math") == final
        assert reopened.read_settings("writing") == other


def observe_settings_closes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    closed_paths: list[str] = []
    real_close = SQLiteScenarioDatabase.close

    def record_close(self: SQLiteScenarioDatabase) -> None:
        closed_paths.append(self.database)
        real_close(self)

    monkeypatch.setattr(SQLiteScenarioDatabase, "close", record_close)
    return closed_paths


@pytest.mark.integration
def test_cached_handles_do_not_follow_archived_removed_or_incompatible_scenario_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed_paths = observe_settings_closes(monkeypatch)
    with closing(SQLiteScenarioStorage(tmp_path)) as first, closing(SQLiteScenarioStorage(tmp_path)) as second:
        first.write_settings("math", ScenarioSettings(owner="acme"))
        assert first.read_settings("math") == ScenarioSettings(owner="acme")
        math_path = first.state_paths("math")[0]
        assert second.read_settings("math") == ScenarioSettings(owner="acme")
        first.archive("math")
        assert str(math_path) in closed_paths
        assert first.settings_databases == {}
        assert first.read_settings("math") == ScenarioSettings()
        assert not any(path.exists() for path in first.state_paths("math"))

        assert second.read_settings("math") == ScenarioSettings() and not second.settings_databases
        assert not any(path.exists() for path in second.state_paths("math"))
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
        with closing(sqlite3.connect(code_path)) as connection, connection:
            connection.execute(
                "UPDATE schema_version SET version = ?", (SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS),)
            )
        assert first.read_settings("code") == second.read_settings("code") == ScenarioSettings(owner="new")


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 3), st.lists(st.sampled_from(["alpha", "beta", "gamma"]), min_size=1, max_size=12))
@example(2, ["alpha", "beta", "alpha", "gamma"])
def test_settings_cache_evicts_in_access_order_and_closes_every_live_handle_once(limit: int, reads: list[str]) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlite_module, "MAX_CACHED_SETTINGS_DATABASES", limit)
        closed_paths = observe_settings_closes(patch)
        settings = {name: ScenarioSettings(owner=name[0]) for name in ("alpha", "beta", "gamma")}
        active: list[str] = []
        evicted: list[str] = []
        with closing(SQLiteScenarioStorage(Path(folder))) as storage:
            paths = {name: str(storage.state_paths(name)[0]) for name in settings}
            for name, expected in settings.items():
                storage.write_settings(name, expected)
            assert not storage.settings_databases
            closed_paths.clear()
            for name in reads:
                assert storage.read_settings(name) == settings[name]
                if name in active:
                    active.remove(name)
                active.append(name)
                if len(active) > limit:
                    evicted.append(paths[active.pop(0)])
                assert closed_paths == evicted
                assert [db.database for _, db in storage.settings_databases.values()] == [paths[key] for key in active]
        assert not storage.settings_databases
        assert sorted(closed_paths[len(evicted) :]) == sorted(paths[key] for key in active)
