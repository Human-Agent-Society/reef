"""Scenario store contracts and the commit history adapter's recovery boundaries."""

from __future__ import annotations

import hashlib
import multiprocessing
import subprocess
import sys
import textwrap
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, nullcontext, suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Barrier, Event, Thread, get_ident

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import event
from sqlalchemy.engine import Engine

from reef.core.errors import ScenarioDeletedError
from reef.core.snapshot import SnapshotRef
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.items import ScenarioArchivedError, StoredItem
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario import item_storage
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.observer import CommitObserver, RecordObserver
from reef.storage.scenario.record_items import record_item
from reef.storage.scenario.records import AppendResult, RecordConflictError
from reef.storage.scenario.store import ScenarioSettings, ScenarioStoreConflictError
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage
from tests.support.records import memory_records


def record(record_id: str, *, scenario: str = "math") -> AgentRecord:
    return AgentRecord.create(
        agent_record_id=record_id,
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"text": record_id},
    )


def commit(step: int = 1, *, scenario: str = "math") -> CommitRecord:
    return CommitRecord(
        scenario=scenario,
        commit_number=step,
        snapshot=SnapshotRef(f"snapshot:{step}", "base"),
        checkpoint=True,
        algorithm_state={"step": step},
        high_water_sequence=step,
        high_water_offset=step,
        consumed_ids=frozenset({f"record-{step}"}),
        recorded_at=1000.0 + step,
    )


def test_commit_is_fenced_and_preserves_readable_records(session):
    session.records.append(record("record-1"))
    accepted = session.append_commit(expected_commit_number=0, commit=commit())

    assert accepted == commit()
    assert session.history() == (accepted,)
    assert [row.agent_record_id for row in session.records.replay("math")] == ["record-1"]
    assert session.training_run_position() == (0, 1)


def test_retry_returns_original_timestamp_even_after_later_commits(session):
    original = session.append_commit(expected_commit_number=0, commit=commit())
    session.append_commit(expected_commit_number=1, commit=commit(2))

    accepted = session.append_commit(expected_commit_number=0, commit=replace(original, recorded_at=9999.0))

    assert accepted.recorded_at == original.recorded_at
    assert len(session.history()) == 2
    assert session.training_run_position() == (0, 2)


def test_retry_with_tuple_values_matches_the_stored_json(session):
    # A stored record reads back lists where the caller's commit held tuples.
    tuples = replace(commit(), algorithm_state={"path": ("a", "b")}, metrics={"paths": ({"stages": ()},)})

    original = session.append_commit(expected_commit_number=0, commit=tuples)

    assert session.append_commit(expected_commit_number=0, commit=tuples) == original
    assert session.history()[0].metrics == {"paths": [{"stages": []}]}


@pytest.mark.parametrize(
    "changed",
    [
        {"algorithm_state": {"step": 99}},
        {"consumed_ids": frozenset({"other"})},
        {"metrics": {"loss": 1.0}},
        {"training_job_id": "another-job"},
        {"checkpoint": False},
    ],
)
def test_retry_rejects_different_committed_content(session, changed):
    original = session.append_commit(expected_commit_number=0, commit=commit())

    with pytest.raises(ScenarioStoreConflictError, match="conflicts"):
        session.append_commit(expected_commit_number=0, commit=replace(original, **changed))

    assert session.history() == (original,)


def test_commit_rejects_skips_wrong_expected_commit_number_and_foreign_scenario(session):
    with pytest.raises(ScenarioStoreConflictError, match="current commit number is 0"):
        session.append_commit(expected_commit_number=1, commit=commit(2))
    with pytest.raises(ScenarioStoreConflictError, match="commit number must be 1"):
        session.append_commit(expected_commit_number=0, commit=commit(2))
    with pytest.raises(ScenarioStoreConflictError, match="scenario 'code'"):
        session.append_commit(expected_commit_number=0, commit=commit(scenario="code"))

    assert session.history() == ()


@pytest.mark.parametrize("expected", [-1, True, 0.5])
def test_commit_validates_expected_commit_number(session, expected):
    with pytest.raises(ValueError, match="expected_commit_number"):
        session.append_commit(expected_commit_number=expected, commit=commit())


def test_recover_adopts_checkpoint_and_preserves_its_fields(session):
    session.records.append(record("record-2"))
    checkpoint = replace(commit(2), metrics={"quality": 0.5})

    assert session.recover(checkpoint=checkpoint) == checkpoint
    assert checkpoint.operation_verified and checkpoint.consumed_ids == frozenset({"record-2"})
    assert session.records.count("math") == 1
    assert session.history() == (checkpoint,)
    session.append_commit(expected_commit_number=2, commit=commit(3))
    assert session.training_run_position() == (0, 2)


def test_recover_keeps_unverified_checkpoint_operation(session):
    head = session.recover(checkpoint=replace(commit(2), operation_verified=False))

    assert head.operation == "training"
    assert head.operation_verified is False


def test_recovery_at_creation_is_empty_and_foreign_checkpoint_is_rejected(session):
    assert session.recover(checkpoint=None) is None
    with pytest.raises(ReefError, match="checkpoint belongs to scenario 'code'"):
        session.recover(checkpoint=commit(scenario="code"))


def test_recovery_rejects_a_commit_that_is_not_a_checkpoint(session):
    with pytest.raises(ReefError, match="requires a checkpoint commit"):
        session.recover(checkpoint=replace(commit(), checkpoint=False))
    assert session.history() == ()


def operation_commit(step: int, operation: str) -> CommitRecord:
    """An activation or a new training start at ``step``: it names an artifact and carries no trainer state."""
    return CommitRecord(
        scenario="math",
        commit_number=step,
        snapshot=commit().snapshot,
        checkpoint=False,
        algorithm_state=None,
        high_water_sequence=0,
        high_water_offset=0,
        operation=operation,
    )


def test_training_position_ignores_activate_and_resets_on_train_from(session):
    session.append_commit(expected_commit_number=0, commit=commit())
    session.append_commit(expected_commit_number=1, commit=operation_commit(2, "activate"))
    assert session.training_run_position() == (0, 1)
    session.append_commit(expected_commit_number=2, commit=operation_commit(3, "train_from"))
    session.append_commit(expected_commit_number=3, commit=commit(4))
    assert session.training_run_position() == (3, 1)


def test_close_is_idempotent_and_rejects_further_use(session, monkeypatch):
    calls = 0
    records = session.records
    close_records = records.close

    def close_once():
        nonlocal calls
        calls += 1
        close_records()

    monkeypatch.setattr(records, "close", close_once)
    session.close()
    session.close()

    assert calls == 1
    with pytest.raises(RuntimeError, match="store is closed"):
        session.history()
    with pytest.raises(RuntimeError, match="store is closed"):
        session.append_commit(expected_commit_number=0, commit=commit())
    with pytest.raises(RuntimeError, match="store is closed"):
        session.recover(checkpoint=None)
    with pytest.raises(RuntimeError, match="store is closed"):
        _ = session.records
    with pytest.raises(RuntimeError, match="store is closed"):
        session.observe(CommitObserver())
    with pytest.raises(RuntimeError, match="closed"):
        session.states.open("runs")


def test_a_storage_closes_each_resource_and_reports_each_failed_close(storage, monkeypatch, caplog):
    closed: list[str] = []

    class RecordingObserver(CommitObserver):
        def close(self) -> None:
            closed.append("observer")

    def close_and_fail(name: str) -> None:
        closed.append(name)
        raise RuntimeError(f"{name} close failed")

    monkeypatch.setattr(storage, "observers", (RecordingObserver(),))
    storage.open("math").close()
    if isinstance(storage, PostgresScenarioStorage):
        database = storage._database
    else:
        # The memory database of the scenario, or its cached settings database.
        storage.read_settings("math")
        kept = storage._memory_anchors or storage.settings_databases
        _, database = next(iter(kept.values()))
    resources = {"database": database, "data": storage.data, "task files": storage.task_files}
    with monkeypatch.context() as patched:
        for name, resource in resources.items():
            patched.setattr(resource, "close", partial(close_and_fail, name))
        with pytest.raises(RuntimeError, match="database close failed"):
            storage.close()
    for resource in resources.values():
        resource.close()
    assert closed == ["database", "data", "task files", "observer"]
    logged = [str(record.exc_info[1]) for record in caplog.records if record.exc_info]
    assert logged == ["data close failed", "task files close failed"]


def test_a_storage_closes_each_observer_also_after_an_interrupt_of_another(storage, monkeypatch):
    closed: list[str] = []

    class InterruptedObserver(CommitObserver):
        def close(self) -> None:
            raise KeyboardInterrupt

    class RecordingObserver(CommitObserver):
        def close(self) -> None:
            closed.append("observer")

    monkeypatch.setattr(storage, "observers", (InterruptedObserver(), RecordingObserver()))
    storage.open("math").close()
    with pytest.raises(KeyboardInterrupt):
        storage.close()
    assert closed == ["observer"]


def sqlite_session(*, database=None, initial_commit_number=0):
    opened = SQLiteScenarioDatabase(database)
    return CommitHistoryScenarioStore(
        "math",
        memory_records(),
        opened.commit_history(),
        states=opened.state_storage(),
        training_state=opened.training_state(),
        evaluations=opened.evaluation_store(),
        database=opened,
        initial_commit_number=initial_commit_number,
    )


def test_recovery_preserves_records_from_commits_before_checkpoint(tmp_path):
    with closing(sqlite_session(database=tmp_path / "records.sqlite3")) as session:
        journal = session.commit_history
        for step in range(1, 4):
            session.records.append(record(f"record-{step}"))
            journal.append(commit(step))

        head = session.recover(checkpoint=commit(2))

        assert head == commit(3)
        assert session.records.count("math") == 3
        assert len(session.records.audit_page("math")) == 3
        session.append_commit(expected_commit_number=3, commit=commit(4))


@pytest.mark.parametrize(
    "steps,checkpoint_commit_number,message", [([2], 0, "resumes at commit 2"), ([1, 3], 0, "jumps")]
)
def test_recovery_rejects_gaps_after_checkpoint(steps, checkpoint_commit_number, message):
    with closing(sqlite_session()) as session:
        for step in steps:
            session.commit_history.append(commit(step))
        with pytest.raises(ReefError, match=message):
            session.recover(checkpoint=None if checkpoint_commit_number == 0 else commit(checkpoint_commit_number))


def test_recovery_rejects_journal_for_another_scenario():
    with closing(sqlite_session()) as session:
        session.commit_history.append(commit(scenario="code"))
        with pytest.raises(ReefError, match="holds records for 'code'"):
            session.recover(checkpoint=None)


def test_existing_initial_commit_number_is_fenced_without_history():
    with closing(sqlite_session(initial_commit_number=3)) as session:
        with pytest.raises(ScenarioStoreConflictError, match="current commit number is 3"):
            session.append_commit(expected_commit_number=0, commit=commit())
        session.append_commit(expected_commit_number=3, commit=commit(4))


def test_conflicting_sessions_have_only_one_winner(open_durable_storage):
    first_factory = open_durable_storage()
    second_factory = open_durable_storage()
    with closing(first_factory.open("math")) as first, closing(second_factory.open("math")) as second:
        barrier = Barrier(2)

        def try_commit(session, label):
            barrier.wait(timeout=60)
            try:
                return session.append_commit(
                    expected_commit_number=0, commit=replace(commit(), metrics={"writer": label})
                )
            except ScenarioStoreConflictError:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(try_commit, session, label) for label, session in enumerate((first, second))]
            outcomes = [attempt.result(timeout=60) for attempt in attempts]

        assert sum(outcome is not None for outcome in outcomes) == 1
        assert first.history() == second.history()
        assert len(first.history()) == 1
    first_factory.close()
    second_factory.close()


# Fixes: 3f0865076
@settings(max_examples=5, deadline=None)
@given(st.booleans(), st.booleans(), st.integers(0, 5))
@example(False, False, 0)
@example(False, True, 0)
@example(True, False, 0)
@example(True, True, 0)
def test_memory_sessions_wait_for_another_sessions_transaction(write: bool, rollback: bool, prior: int) -> None:
    with (
        closing(SQLiteScenarioStorage()) as storage,
        closing(storage.open("math")) as first,
        closing(storage.open("math")) as second,
    ):
        database = first._database
        assert isinstance(database, SQLiteScenarioDatabase)
        for step in range(1, prior + 1):
            first.append_commit(expected_commit_number=step - 1, commit=commit(step))
        started = Event()

        def append() -> None:
            started.set()
            second.append_commit(expected_commit_number=prior, commit=commit(prior + 1))

        with ThreadPoolExecutor(max_workers=1) as pool:
            outcome = pytest.raises(RuntimeError, match="abort first") if rollback else nullcontext()
            with outcome, database._transaction(write=write) as connection:
                # Shared-cache reads lock the table until their transaction ends.
                connection.exec_driver_sql("SELECT commit_number FROM scenario_commit").fetchall()
                pending = pool.submit(append)
                assert started.wait(60)
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
                if rollback:
                    raise RuntimeError("abort first")
            pending.result(timeout=60)
        assert first.history() == second.history() == tuple(commit(step) for step in range(1, prior + 2))


def test_session_refreshes_cached_history_after_another_writer(open_durable_storage):
    factory = open_durable_storage()
    with closing(factory.open("math")) as first, closing(factory.open("math")) as second:
        first.append_commit(expected_commit_number=0, commit=commit())
        assert first.history() == (commit(),)
        second.append_commit(expected_commit_number=1, commit=commit(2))
        with pytest.raises(ScenarioStoreConflictError, match="conflicts"):
            first.append_commit(expected_commit_number=1, commit=replace(commit(2), metrics={"different": True}))
        assert first.append_commit(expected_commit_number=1, commit=replace(commit(2), recorded_at=9999.0)) == commit(
            2
        )
        first.append_commit(expected_commit_number=2, commit=commit(3))
        assert second.history() == first.history()
    factory.close()


def _commit_in_process(directory, started, ready, results, label):
    factory = SQLiteScenarioStorage(Path(directory))
    with closing(factory.open("math")) as session:
        ready.put(True)
        if not started.wait(timeout=20):
            raise RuntimeError("commit process was not started")
        try:
            session.append_commit(expected_commit_number=0, commit=replace(commit(), metrics={"writer": label}))
            results.put("accepted")
        except ScenarioStoreConflictError:
            results.put("conflict")
    factory.close()


def test_conflicting_processes_have_only_one_winner(tmp_path):
    context = multiprocessing.get_context("spawn")
    started = context.Event()
    ready = context.Queue()
    results = context.Queue()
    # Initialize schema first so this test targets commit fencing specifically.
    factory = SQLiteScenarioStorage(tmp_path)
    factory.open("math").close()
    processes = [
        context.Process(target=_commit_in_process, args=(str(tmp_path), started, ready, results, label))
        for label in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for _ in processes:
            assert ready.get(timeout=30) is True
        started.set()
        assert sorted(results.get(timeout=30) for _ in processes) == ["accepted", "conflict"]
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=60)
        ready.close()
        results.close()
    with closing(factory.open("math")) as session:
        assert len(session.history()) == 1
    factory.close()


def test_storage_preserves_paths_archives_and_opens_the_name_no_more(tmp_path):
    key = hashlib.sha256(b"math").hexdigest()
    factory = SQLiteScenarioStorage(tmp_path)
    with closing(factory.open("math")) as session:
        session.records.append(record("record-1"))
        session.append_commit(expected_commit_number=0, commit=commit())
    assert tmp_path / f"{key}.sqlite3" in factory.state_paths("math")

    first_archive = factory.archive("math")
    assert [Path(location).name for location in first_archive] == [f"{key}.sqlite3"]
    assert all(Path(location).exists() for location in first_archive)
    with pytest.raises(ScenarioDeletedError):
        factory.open("math")
    # A second archive finds nothing more to move.
    assert factory.archive("math") == ()
    assert all(Path(location).exists() for location in first_archive)
    factory.close()


def test_an_archive_skips_a_wal_file_that_sqlite_removed_while_it_moved_the_files(tmp_path, monkeypatch):
    """SQLite removes a WAL file only after it folded its frames into the database. When a reader of another
    service makes it do so while the archive runs, the archive skips the file and the moved database keeps every
    commit."""
    import sqlite3

    import reef.storage.sql.scenario.sqlite as sqlite_module

    factory = SQLiteScenarioStorage(tmp_path)
    reader = factory.open("math")
    reader.append_commit(expected_commit_number=0, commit=commit())
    database, wal, _ = factory.state_paths("math")
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    move = sqlite_module.shutil.move

    def move_after_sqlite_removed_the_wal(source: str, target: str) -> str:
        if source == str(wal):
            wal.unlink()
        return move(source, target)

    monkeypatch.setattr(sqlite_module.shutil, "move", move_after_sqlite_removed_the_wal)
    archived = factory.archive("math")
    monkeypatch.undo()
    reader.close()
    assert [Path(location).name for location in archived] == [database.name, f"{database.name}-shm"]
    with closing(SQLiteScenarioDatabase(Path(archived[0]))) as database:
        assert len(database.commit_history().records()) == 1
    factory.close()


@pytest.mark.parametrize("moved_count", [1, 2], ids=["after-the-database", "after-the-wal-file"])
def test_an_archive_that_stopped_after_the_database_puts_the_wal_files_beside_it(tmp_path, monkeypatch, moved_count):
    """An archive that stops after it moved the database leaves one or both WAL files, which a reader of another
    service can hold open with committed frames. The next archive moves them beside that database, so the archive
    keeps every commit."""
    import reef.storage.sql.scenario.sqlite as sqlite_module

    factory = SQLiteScenarioStorage(tmp_path)
    reader = factory.open("math")
    reader.append_commit(expected_commit_number=0, commit=commit())
    paths = factory.state_paths("math")
    database, wal, shm = paths
    assert wal.exists() and shm.exists()
    move = sqlite_module.shutil.move

    def stop_after_some_files(source: str, target: str) -> str:
        if source not in {str(path) for path in paths[:moved_count]}:
            raise OSError("control stopped")
        return move(source, target)

    monkeypatch.setattr(sqlite_module.shutil, "move", stop_after_some_files)
    with pytest.raises(OSError, match="control stopped"):
        factory.archive("math")
    monkeypatch.undo()
    assert [path.exists() for path in paths] == [False] * moved_count + [True] * (3 - moved_count)

    archived = [Path(location) for location in factory.archive("math")]
    assert [location.name for location in archived] == [path.name for path in paths[moved_count:]]
    # One archive directory holds the database and its WAL files.
    folder = archived[0].parent
    assert list((tmp_path / "archived").iterdir()) == [folder]
    assert sorted(path.name for path in folder.iterdir()) == sorted(path.name for path in paths)
    reader.close()
    with closing(SQLiteScenarioDatabase(archived[0].parent / database.name)) as stored:
        assert len(stored.commit_history().records()) == 1
    factory.close()


def test_storage_close_preserves_existing_session_and_rejects_new_operations():
    factory = SQLiteScenarioStorage()
    with closing(factory.open("math")) as session:
        assert factory.durable is False
        assert factory.archive("math") == ()
        factory.close()
        factory.close()
        session.append_commit(expected_commit_number=0, commit=commit())
        with pytest.raises(RuntimeError, match="storage is closed"):
            factory.open("math")
        with pytest.raises(RuntimeError, match="storage is closed"):
            factory.archive("math")


def test_sqlite_storage_does_not_require_posix_locks(tmp_path):
    code = textwrap.dedent(
        """
        import sys
        from contextlib import closing
        from pathlib import Path

        sys.modules['fcntl'] = None
        import reef
        from reef.storage.data.local_tasks import LocalTaskFileStore

        with closing(LocalTaskFileStore()) as files:
            source = Path(sys.argv[1]) / "demo"
            source.mkdir()
            (source / "test").write_text("payload")
            digest = files.write("scenario", source)
            assert files.reclaim_unused(lambda candidates: set(), now=100, ttl=0) == 0
            assert not files.delete("scenario", digest)
            assert files.path("scenario", digest).is_dir()

        from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

        with closing(SQLiteScenarioStorage()) as factory:
            with closing(factory.open('math')) as store:
                assert store.history() == ()
                assert store.records.count('math') == 0

        with closing(SQLiteScenarioStorage(Path(sys.argv[1]))) as factory:
            with closing(factory.open('math')) as store:
                assert store.history() == ()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("owner", ["math", "acme"])
def test_a_record_that_lands_after_the_archive_makes_no_new_store_of_the_deleted_scenario(
    storage, tmp_path: Path, owner: str
) -> None:
    """An agent call in flight at a delete finishes after the cleanup archived the scenario's storage. Its record
    is refused: no new database and no new data-store generation of the deleted ID (review of the soft delete)."""

    from reef.inference.api.routed import ReplicaRecords

    storage.write_settings("math", ScenarioSettings(owner=owner))
    records = ReplicaRecords(cache=None, storage=storage, scenarios=None)
    accepted = record("i1")
    assert records.accept_record(accepted) == accepted
    ended = storage.data.scenario_generation(owner, "math")
    storage.archive("math")
    with pytest.raises(ScenarioDeletedError):
        records.accept_record(record("i2"))
    with pytest.raises(ScenarioDeletedError):
        storage.write_settings("math", ScenarioSettings(owner=owner))
    assert not list(tmp_path.glob("*.sqlite3"))
    assert storage.data.query(owner, ItemFilter(kind="record", scenario="math")) == ()
    assert [item.item_id for item in storage.data.query(owner, ItemFilter(kind="record"))] == ["math/i1"]
    with pytest.raises(ScenarioArchivedError):
        storage.data.create(owner, [record_item(record("i3"))], generation=ended)
    # Another scenario still opens.
    storage.open("code").close()


class AcceptedRecords(RecordObserver):
    """Keeps the ID of each record that the storage inserted for the first time."""

    def __init__(self) -> None:
        self.accepted: list[str] = []

    def record_accepted(self, item: AgentRecord) -> None:
        self.accepted.append(item.agent_record_id)


def test_records_append_without_a_session_and_read_the_settings_of_an_owned_scenario_once(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    observer = AcceptedRecords()
    storage.observers = (observer,)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    statements: list[str] = []

    def keep(_conn, _cursor, statement: str, _params, _context, _many) -> None:
        statements.append(statement)

    first, second = record("i1"), record("i2")
    with monkeypatch.context() as patched:
        patched.setattr(storage, "open", lambda scenario: pytest.fail("the append opened a session"))
        assert storage.append_record(first) == AppendResult(first, True)
        event.listen(Engine, "before_cursor_execute", keep)
        try:
            assert storage.append_record(second) == AppendResult(second, True)
        finally:
            event.remove(Engine, "before_cursor_execute", keep)
        assert not any("scenario_setting" in statement for statement in statements)
        assert storage.append_record(replace(first, created_at=5.0)) == AppendResult(first, False)
        with pytest.raises(RecordConflictError):
            storage.append_record(replace(first, payload={"text": "other"}))
        with ThreadPoolExecutor(8) as pool:
            parallel = list(pool.map(storage.append_record, [record(f"p{index % 20}") for index in range(40)]))
    assert sum(result.inserted for result in parallel) == 20
    assert sorted(observer.accepted) == sorted(["i1", "i2", *(f"p{index}" for index in range(20))])
    with closing(storage.open("math")) as session:
        assert session.records.count("math") == 22 and session.records.read("math", "i2") == second


def test_a_kept_record_store_reads_the_scenario_again_when_its_generation_ended(storage) -> None:
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    storage.append_record(record("i1"))
    storage.data.delete_scenario("acme", "math")
    assert storage.append_record(record("i2")).inserted
    assert [item.item_id for item in storage.data.query("acme", ItemFilter(kind="record", scenario="math"))] == [
        "math/i2"
    ]


def test_an_append_uses_the_owner_that_another_service_stored(open_durable_storage) -> None:
    with closing(open_durable_storage()) as control, closing(open_durable_storage()) as replica:
        for owner, record_id in ((None, "i1"), ("math", "i2"), ("acme", "i3")):
            control.write_settings("math", ScenarioSettings(owner=owner))
            replica.append_record(record(record_id))
        for owner, record_ids in (("math", ["math/i1", "math/i2"]), ("acme", ["math/i3"])):
            assert [item.item_id for item in control.data.query(owner, ItemFilter(kind="record"))] == record_ids


def test_no_record_lands_after_the_archive_of_another_service_returned(
    open_durable_storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record of a replica can land between the two steps of an archive, the end of the generation and the move of
    the scenario's state. It makes a new generation, which must not admit the records after the archive."""
    with closing(open_durable_storage()) as control, closing(open_durable_storage()) as replica:
        control.write_settings("math", ScenarioSettings(owner="acme"))
        replica.append_record(record("i1"))
        delete_scenario = control.data.delete_scenario

        def delete_then_append(owner: str, scenario: str) -> int:
            deleted = delete_scenario(owner, scenario)
            replica.append_record(record("i2"))
            return deleted

        monkeypatch.setattr(control.data, "delete_scenario", delete_then_append)
        control.archive("math")
        with pytest.raises(ScenarioDeletedError):
            replica.append_record(record("i3"))
        assert control.data.read("acme", "math/i3") is None


def test_an_append_that_starts_during_an_archive_of_its_storage_waits_and_lands_nowhere(
    open_durable_storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The storage kept the record store of the scenario. An append of the same storage that starts while the storage
    archives the scenario waits for the archive, and is then refused, as the append of a session is."""
    appends: list[Future[AppendResult]] = []
    asked = Event()
    with closing(open_durable_storage()) as storage, ThreadPoolExecutor(1) as pool:
        storage.write_settings("math", ScenarioSettings(owner="acme"))
        storage.append_record(record("i1"))
        delete_scenario = storage.data.delete_scenario
        holds_scenario = storage.holds_scenario

        def asked_holds_scenario(scenario: str) -> bool:
            asked.set()
            return holds_scenario(scenario)

        def delete_during_an_append(owner: str, scenario: str) -> int:
            appends.append(pool.submit(storage.append_record, record("i2")))
            # The append with the kept store asks whether the storage holds the scenario, and waits there.
            assert asked.wait(60)
            with suppress(TimeoutError):
                appends[0].result(timeout=0.5)
            assert not appends[0].done(), "the append waits for the archive"
            return delete_scenario(owner, scenario)

        monkeypatch.setattr(storage, "holds_scenario", asked_holds_scenario)
        monkeypatch.setattr(storage.data, "delete_scenario", delete_during_an_append)
        storage.archive("math")
        with pytest.raises(ScenarioDeletedError):
            appends[0].result(timeout=60)
        assert storage.data.read("acme", "math/i2") is None


def test_a_storage_keeps_the_record_stores_of_the_last_scenarios_until_it_closes(
    open_durable_storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(item_storage, "MAX_KEPT_RECORD_STORES", 2)
    with closing(open_durable_storage()) as storage:
        for scenario in ("math", "code", "chat"):
            storage.write_settings(scenario, ScenarioSettings(owner="acme"))
        for scenario in ("math", "code", "math", "chat"):
            assert storage.append_record(record("i1", scenario=scenario)).item.scenario == scenario
        assert list(storage.record_stores) == ["math", "chat"]
        assert not storage.append_record(record("i1", scenario="code")).inserted
    for scenario in ("code", "math"):
        with pytest.raises(RuntimeError, match="closed"):
            storage.append_record(record("i2", scenario=scenario))


class HeldWrites:
    """Holds the first write of the records of a storage until the test sets ``release``, and keeps the number of
    records of each write in ``sizes``: a write of one record or of a call alone (``append_records``), and a write
    of several (``store_new_records``). ``started`` is set when the first write began. With ``fails_groups``, a
    write of several records raises ``OSError``."""

    def __init__(self, storage, monkeypatch: pytest.MonkeyPatch, *, fails_groups: bool = False) -> None:
        self.sizes: list[int] = []
        self.started, self.release = Event(), Event()
        self.fails_groups = fails_groups
        for name in ("append_records", "store_new_records"):
            monkeypatch.setattr(storage, name, partial(self.held, getattr(storage, name)))

    def held(self, write, scenario: str, records: list[AgentRecord]):
        self.sizes.append(len(records))
        if len(self.sizes) == 1:
            self.started.set()
            assert self.release.wait(10)
        if self.fails_groups and len(records) > 1:
            raise OSError("the write of several records failed")
        return write(scenario, records)


def append_while_a_write_is_held(storage, held: HeldWrites, pool: ThreadPoolExecutor, later: list[AgentRecord]):
    """Append ``i0``, and append each record of ``later`` while the write of ``i0`` is held. Each one starts when
    the one before it waits, so they wait in the order of ``later``. Let the write go once every one of them waits,
    and return the future of ``i0`` and the futures of ``later``."""
    first = pool.submit(storage.append_record, record("i0"))
    assert held.started.wait(10)
    waiting: list[Future[AppendResult]] = []
    deadline = time.monotonic() + 10
    for item in later:
        waiting.append(pool.submit(storage.append_record, item))
        while len(storage.record_writes["math"]) < len(waiting):
            assert time.monotonic() < deadline, "the appends did not wait for the write"
            time.sleep(0.005)
    held.release.set()
    return first, waiting


@settings(max_examples=8, deadline=None)
@given(st.lists(st.integers(1, 3), min_size=2, max_size=5))
@example([1, 2])
def test_a_lost_group_reply_still_notifies_once_per_insert(numbers):
    with closing(SQLiteScenarioStorage()) as storage, pytest.MonkeyPatch.context() as patch:
        observer = AcceptedRecords()
        storage.observers = (observer,)
        storage.write_settings("math", ScenarioSettings(owner="acme"))
        write = storage.store_new_records

        def lose_reply(scenario, records):
            write(scenario, records)
            raise OSError("lost reply after commit")

        patch.setattr(storage, "store_new_records", lose_reply)
        held = HeldWrites(storage, patch)
        later = [record(f"i{number}") for number in numbers]
        with ThreadPoolExecutor(len(later) + 1) as pool:
            first, waiting = append_while_a_write_is_held(storage, held, pool, later)
            assert first.result(10).inserted
            assert not any(future.result(10).inserted for future in waiting)
        assert sorted(observer.accepted) == ["i0", *(f"i{number}" for number in sorted(set(numbers)))]


def test_the_appends_that_wait_for_a_write_are_written_together(storage, monkeypatch: pytest.MonkeyPatch) -> None:
    observer = AcceptedRecords()
    storage.observers = (observer,)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch)
    later = [record(f"i{number}") for number in range(1, 6)]
    with ThreadPoolExecutor(6) as pool:
        first, waiting = append_while_a_write_is_held(storage, held, pool, later)
        assert first.result(10).inserted
        # Each call gets the answer for its own record.
        assert [future.result(10) for future in waiting] == [AppendResult(item, True) for item in later]
    assert held.sizes == [1, 5]
    assert storage.record_writes == {}
    assert sorted(observer.accepted) == [f"i{number}" for number in range(6)]
    with closing(storage.open("math")) as session:
        assert session.records.count("math") == 6


def test_one_write_takes_a_limited_number_of_the_waiting_appends(storage, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(item_storage, "MAX_GROUPED_RECORDS", 2)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch)
    with ThreadPoolExecutor(6) as pool:
        first, waiting = append_while_a_write_is_held(
            storage, held, pool, [record(f"i{number}") for number in range(1, 6)]
        )
        assert all(future.result(10).inserted for future in (first, *waiting))
    assert held.sizes == [1, 2, 2, 1]
    assert storage.record_writes == {}


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"text": "other"}, RecordConflictError),
        ({"text": {"no JSON"}}, TypeError),
        (
            {
                "messages": [{"role": "user", "content": "x"}],
                "response": {"choices": [{"message": {"role": "assistant", "content": "y\ud83d"}}]},
            },
            UnicodeEncodeError,
        ),
    ],
)
def test_a_refused_record_of_a_write_of_several_fails_only_its_own_call(
    storage,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    payload: dict[str, object],
    error: type[Exception],
) -> None:
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    stored = record("i1")
    storage.append_record(stored)
    held = HeldWrites(storage, monkeypatch)
    later = [record("i2"), replace(stored, payload=payload), record("i3")]
    with ThreadPoolExecutor(4) as pool:
        first, waiting = append_while_a_write_is_held(storage, held, pool, later)
        assert first.result(10).inserted
        assert waiting[0].result(10) == AppendResult(later[0], True)
        with pytest.raises(error):
            waiting[1].result(10)
        assert waiting[2].result(10) == AppendResult(later[2], True)
    # The write of the three is refused, and then each call appends its own record. The call of the refused record
    # gets the error, so the storage does not log it.
    assert held.sizes == [1, 3, 1, 1, 1]
    assert storage.record_writes == {}
    assert not caplog.records
    with closing(storage.open("math")) as session:
        assert session.records.read("math", "i1") == stored and session.records.count("math") == 4


def test_the_calls_of_a_failed_write_of_several_append_alone(
    storage, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch, fails_groups=True)
    later = [record(f"i{number}") for number in range(1, 4)]
    with ThreadPoolExecutor(4) as pool:
        first, waiting = append_while_a_write_is_held(storage, held, pool, later)
        assert first.result(10).inserted
        # The write of the three fails for no call: each one appends its own record alone, also the call that wrote.
        assert [future.result(10) for future in waiting] == [AppendResult(item, True) for item in later]
    assert held.sizes == [1, 3, 1, 1, 1]
    assert storage.record_writes == {}
    # No call gets the error of the write, so the storage logs it.
    (logged,) = caplog.records
    assert logged.levelname == "WARNING" and "a write of 3 records of scenario 'math' failed" in logged.getMessage()
    assert logged.exc_info is not None and isinstance(logged.exc_info[1], OSError)
    assert storage.append_record(record("i9")).inserted
    with closing(storage.open("math")) as session:
        assert session.records.count("math") == 5


def test_a_failed_read_of_a_retried_record_of_a_write_of_several_fails_only_its_own_call(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    stored = record("i1")
    storage.append_record(stored)
    read_many = storage.data.read_many

    def fails_for_the_stored_record(
        owner: str, item_ids: list[str], *, content: bool = True
    ) -> tuple[StoredItem, ...]:
        if content and "math/i1" in item_ids:
            raise OSError("the stored content cannot be read")
        return read_many(owner, item_ids, content=content)

    monkeypatch.setattr(storage.data, "read_many", fails_for_the_stored_record)
    held = HeldWrites(storage, monkeypatch)
    # The call of ``i2`` writes the three. The write stores ``i2`` and ``i3`` and reads no stored record.
    later = [record("i2"), stored, record("i3")]
    with ThreadPoolExecutor(4) as pool:
        first, waiting = append_while_a_write_is_held(storage, held, pool, later)
        assert first.result(10).inserted
        # Each new record keeps its answer. Only the call of the retried record reads the stored one, alone.
        assert waiting[0].result(10) == AppendResult(later[0], True)
        with pytest.raises(OSError, match="cannot be read"):
            waiting[1].result(10)
        assert waiting[2].result(10) == AppendResult(later[2], True)
    assert held.sizes == [1, 3, 1]
    assert storage.record_writes == {}
    with closing(storage.open("math")) as session:
        assert session.records.count("math") == 4


def test_an_append_of_the_thread_that_writes_does_not_wait_for_itself(storage) -> None:
    class AppendsAnother(RecordObserver):
        """Appends the record ``child`` when the storage accepted the record ``parent``."""

        def __init__(self) -> None:
            self.child: AppendResult | None = None

        def record_accepted(self, item: AgentRecord) -> None:
            if item.agent_record_id == "parent":
                self.child = storage.append_record(record("child"))

    observer = AppendsAnother()
    storage.observers = (observer,)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(storage.append_record, record("parent")).result(10).inserted
    assert observer.child is not None and observer.child.inserted
    assert storage.record_writes == {}


def test_the_observers_of_two_scenarios_can_append_to_the_other_scenario(storage) -> None:
    other = {"math": "code", "code": "math"}

    class AppendsToTheOther(RecordObserver):
        """Appends a record to the other scenario while the threads of both scenarios write a ``parent``."""

        def __init__(self) -> None:
            self.both_write = Barrier(2)

        def record_accepted(self, item: AgentRecord) -> None:
            if item.agent_record_id == "parent":
                self.both_write.wait(10)
                storage.append_record(record("child", scenario=other[item.scenario]))

    storage.observers = (AppendsToTheOther(),)
    for scenario in other:
        storage.write_settings(scenario, ScenarioSettings(owner="acme"))
    # Daemon threads: when they wait for each other, the test fails and the run ends.
    threads = [
        Thread(target=storage.append_record, args=(record("parent", scenario=scenario),), daemon=True)
        for scenario in other
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not any(thread.is_alive() for thread in threads), "the two writes wait for each other"
    for scenario in other:
        with closing(storage.open(scenario)) as session:
            assert session.records.count(scenario) == 2


def test_a_refused_write_of_a_scenario_without_settings_stores_none_of_its_records(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    observer = AcceptedRecords()
    storage.observers = (observer,)
    held = HeldWrites(storage, monkeypatch)
    later = [record("i1"), record("i2"), replace(record("i0"), payload={"text": "other"})]
    with ThreadPoolExecutor(4) as pool:
        first, waiting = append_while_a_write_is_held(storage, held, pool, later)
        assert first.result(10).inserted
        with pytest.raises(RecordConflictError):
            waiting[2].result(10)
        # The refused write stored nothing, so each other call inserts its own record.
        assert [future.result(10) for future in waiting[:2]] == [AppendResult(item, True) for item in later[:2]]
    assert held.sizes == [1, 3, 1, 1, 1]
    assert sorted(observer.accepted) == ["i0", "i1", "i2"]


def test_the_observers_get_the_new_records_of_a_write_that_cannot_read_its_retried_record(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    observer = AcceptedRecords()
    storage.observers = (observer,)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    storage.append_record(record("i1"))

    def fails(owner: str, item_ids: list[str]) -> None:
        raise OSError("the stored content cannot be read")

    monkeypatch.setattr(storage.data, "read_many", fails)
    with pytest.raises(OSError, match="cannot be read"):
        storage.append_records("math", [record("i2"), record("i1")])
    assert observer.accepted == ["i1", "i2"]


class InterruptedWait(Event):
    """An event whose wait raises ``KeyboardInterrupt``: at once, or with ``when_woken`` once the event is set."""

    def __init__(self, *, when_woken: bool) -> None:
        super().__init__()
        self.when_woken = when_woken

    def wait(self, timeout: float | None = None) -> bool:
        if self.when_woken:
            super().wait(10)
        raise KeyboardInterrupt


def interrupt_the_wait_of(monkeypatch: pytest.MonkeyPatch, record_id: str, *, when_woken: bool) -> None:
    """Make the wait of the append of the record ``record_id`` end with ``KeyboardInterrupt``."""
    waiting_record = item_storage.WaitingRecord

    def waiting(item: AgentRecord) -> item_storage.WaitingRecord:
        call = waiting_record(item)
        if item.agent_record_id == record_id:
            call.woken = InterruptedWait(when_woken=when_woken)
        return call

    monkeypatch.setattr(item_storage, "WaitingRecord", waiting)


def wait_for_waiting_appends(storage, count: int) -> None:
    deadline = time.monotonic() + 10
    while len(storage.record_writes["math"]) != count:
        assert time.monotonic() < deadline, "the appends did not wait for the write"
        time.sleep(0.005)


class Append(Thread):
    """An append of ``item`` on a thread of its own. A daemon thread: when the append never ends, the test fails
    and the run still ends."""

    def __init__(self, storage, item: AgentRecord) -> None:
        super().__init__(daemon=True)
        self.storage, self.item = storage, item
        self.outcome: AppendResult | BaseException | None = None
        self.start()

    def run(self) -> None:
        try:
            self.outcome = self.storage.append_record(self.item)
        except BaseException as error:
            self.outcome = error

    def ended(self) -> AppendResult | BaseException | None:
        """What the append returned or raised."""
        self.join(10)
        assert not self.is_alive(), f"the append of {self.item.agent_record_id} did not end"
        return self.outcome


def test_an_append_whose_wait_is_interrupted_leaves_the_appends_that_wait(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch)
    interrupt_the_wait_of(monkeypatch, "interrupted", when_woken=False)
    try:
        first = Append(storage, record("i0"))
        assert held.started.wait(10)
        assert isinstance(Append(storage, record("interrupted")).ended(), KeyboardInterrupt)
        wait_for_waiting_appends(storage, 0)
        second = Append(storage, record("i2"))
        wait_for_waiting_appends(storage, 1)
    finally:
        held.release.set()
    assert first.ended() == AppendResult(first.item, True) and second.ended() == AppendResult(second.item, True)
    assert held.sizes == [1, 1]
    assert storage.record_writes == {}
    with closing(storage.open("math")) as session:
        assert session.records.read("math", "interrupted") is None and session.records.count("math") == 2


def test_an_append_that_is_interrupted_when_it_is_told_to_write_lets_the_next_one_write(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(item_storage, "MAX_GROUPED_RECORDS", 1)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch)
    interrupt_the_wait_of(monkeypatch, "interrupted", when_woken=True)
    try:
        first = Append(storage, record("i0"))
        assert held.started.wait(10)
        interrupted = Append(storage, record("interrupted"))
        wait_for_waiting_appends(storage, 1)
        second = Append(storage, record("i2"))
        wait_for_waiting_appends(storage, 2)
    finally:
        held.release.set()
    assert first.ended() == AppendResult(first.item, True)
    assert isinstance(interrupted.ended(), KeyboardInterrupt)
    # The interrupted call was the next to write. The call behind it writes in its place.
    assert second.ended() == AppendResult(second.item, True)
    assert held.sizes == [1, 1]
    assert storage.record_writes == {}
    with closing(storage.open("math")) as session:
        assert session.records.read("math", "interrupted") is None and session.records.count("math") == 2


def test_the_record_of_an_append_that_is_interrupted_after_a_write_took_it_is_stored(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch)
    interrupt_the_wait_of(monkeypatch, "interrupted", when_woken=True)
    try:
        first = Append(storage, record("i0"))
        assert held.started.wait(10)
        second = Append(storage, record("i1"))
        wait_for_waiting_appends(storage, 1)
        interrupted = Append(storage, record("interrupted"))
        wait_for_waiting_appends(storage, 2)
    finally:
        held.release.set()
    assert first.ended() == AppendResult(first.item, True) and second.ended() == AppendResult(second.item, True)
    assert isinstance(interrupted.ended(), KeyboardInterrupt)
    # The write of the call before it took the record, so the record is stored, and nothing waits for the call.
    assert held.sizes == [1, 2]
    assert storage.record_writes == {}
    with closing(storage.open("math")) as session:
        assert session.records.read("math", "interrupted") is not None and session.records.count("math") == 3


def test_an_append_that_is_interrupted_before_it_writes_leaves_the_scenario_without_a_writer(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    class InterruptedLock:
        """The lock of the waiting appends, whose second taking raises ``KeyboardInterrupt``: the one in which the
        first call of a scenario takes the records to write."""

        def __init__(self, lock) -> None:
            self.lock, self.entered = lock, 0

        def __enter__(self) -> None:
            self.entered += 1
            if self.entered == 2:
                raise KeyboardInterrupt
            self.lock.acquire()

        def __exit__(self, *error: object) -> None:
            self.lock.release()

    storage.write_settings("math", ScenarioSettings(owner="acme"))
    monkeypatch.setattr(storage, "record_writes_lock", InterruptedLock(storage.record_writes_lock))
    assert isinstance(Append(storage, record("interrupted")).ended(), KeyboardInterrupt)
    assert storage.record_writes == {} and storage.writing_threads == set()
    # The scenario has no writer that never writes: the next call writes at once.
    later = Append(storage, record("i1"))
    assert later.ended() == AppendResult(later.item, True)
    with closing(storage.open("math")) as session:
        assert session.records.read("math", "interrupted") is None and session.records.count("math") == 1


@pytest.mark.parametrize("interrupted_step", ["the queue is made", "the call leaves the queue"])
def test_an_append_that_is_interrupted_at_a_step_of_its_queue_leaves_the_scenario_without_a_writer(
    storage, monkeypatch: pytest.MonkeyPatch, interrupted_step: str
) -> None:
    """The two steps around the queue of a scenario's first call: the making of the queue with the call in it, and
    the exit of the call from the queue after it entered its group."""

    class InterruptedQueue(deque):
        """The queue of the waiting appends, interrupted once: when it is made, or at its first ``popleft``."""

        interrupts = 1

        def __init__(self, calls) -> None:
            if interrupted_step == "the queue is made" and InterruptedQueue.interrupts:
                InterruptedQueue.interrupts -= 1
                raise KeyboardInterrupt
            super().__init__(calls)

        def popleft(self):
            if interrupted_step == "the call leaves the queue" and InterruptedQueue.interrupts:
                InterruptedQueue.interrupts -= 1
                raise KeyboardInterrupt
            return super().popleft()

    storage.write_settings("math", ScenarioSettings(owner="acme"))
    monkeypatch.setattr(item_storage, "deque", InterruptedQueue)
    assert isinstance(Append(storage, record("interrupted")).ended(), KeyboardInterrupt)
    assert storage.record_writes == {} and storage.writing_threads == set()
    # No queue is left that makes the next call wait for a writer that is gone.
    later = Append(storage, record("i1"))
    assert later.ended() == AppendResult(later.item, True)
    with closing(storage.open("math")) as session:
        assert session.records.read("math", "interrupted") is None and session.records.count("math") == 1


def test_an_append_of_an_observer_during_an_append_alone_does_not_wait_for_the_writer(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    class AppendsAnother(RecordObserver):
        """Appends the record ``child`` when the storage accepted the record ``parent``."""

        def record_accepted(self, item: AgentRecord) -> None:
            if item.agent_record_id == "parent":
                storage.append_record(record("child"))

    storage.observers = (AppendsAnother(),)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch)
    try:
        writer = Append(storage, record("i0"))
        assert held.started.wait(10)
        # A call that appends alone, as after a refused write of several, while another thread writes the scenario.
        alone = Thread(target=storage.append_alone, args=("math", record("parent")), daemon=True)
        alone.start()
        alone.join(10)
        assert not alone.is_alive(), "the append of the observer waited for the writer of the scenario"
        with closing(storage.open("math")) as session:
            assert session.records.read("math", "child") is not None
    finally:
        held.release.set()
    assert writer.ended() == AppendResult(writer.item, True)
    assert storage.record_writes == {} and storage.writing_threads == set()


def test_an_append_alone_that_is_interrupted_before_its_write_is_no_thread_that_writes(storage) -> None:
    class InterruptedThreads(set):
        """The threads that write, interrupted when a thread is looked up or right after it entered."""

        def __init__(self, threads: set[int], step: str) -> None:
            super().__init__(threads)
            self.step = step

        def __contains__(self, thread: object) -> bool:
            if self.step == "look up":
                raise KeyboardInterrupt
            return super().__contains__(thread)

        def add(self, thread: int) -> None:
            super().add(thread)
            raise KeyboardInterrupt

    storage.writing_threads = InterruptedThreads(set(), "enter")
    with pytest.raises(KeyboardInterrupt):
        storage.append_alone("math", record("i1"))
    assert storage.writing_threads == set()
    # In a thread that writes, the interrupted append leaves the entry of the outer write.
    storage.writing_threads = InterruptedThreads({get_ident()}, "look up")
    with pytest.raises(KeyboardInterrupt):
        storage.append_alone("math", record("i1"))
    assert storage.writing_threads == {get_ident()}


def test_an_interrupted_observer_of_a_write_of_several_ends_only_the_call_that_wrote(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    class InterruptedFor(AcceptedRecords):
        """Raises ``KeyboardInterrupt`` for the record ``i1``, after it kept its ID."""

        def record_accepted(self, item: AgentRecord) -> None:
            super().record_accepted(item)
            if item.agent_record_id == "i1":
                raise KeyboardInterrupt

    observer = InterruptedFor()
    storage.observers = (observer,)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    held = HeldWrites(storage, monkeypatch)
    later = [record("i1"), record("i2"), record("i3")]
    with ThreadPoolExecutor(4) as pool:
        # The call of ``i1`` writes the three and tells the observers.
        first, waiting = append_while_a_write_is_held(storage, held, pool, later)
        assert first.result(10).inserted
        assert isinstance(waiting[0].exception(10), KeyboardInterrupt)
        # The two other calls get the answer of the write for their record, which that write stored.
        assert [future.result(10) for future in waiting[1:]] == [AppendResult(item, True) for item in later[1:]]
    assert held.sizes == [1, 3]
    assert sorted(observer.accepted) == ["i0", "i1", "i2", "i3"]
    assert storage.record_writes == {} and storage.writing_threads == set()


def test_every_new_record_of_a_write_reaches_the_observers_when_an_observer_is_interrupted(storage) -> None:
    class InterruptedOnce(AcceptedRecords):
        """Raises ``KeyboardInterrupt`` for the record ``i1``, after it kept its ID."""

        def record_accepted(self, item: AgentRecord) -> None:
            super().record_accepted(item)
            if item.agent_record_id == "i1":
                raise KeyboardInterrupt

    observer = InterruptedOnce()
    storage.observers = (observer,)
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    with pytest.raises(KeyboardInterrupt):
        storage.append_records("math", [record("i1"), record("i2"), record("i3")])
    assert observer.accepted == ["i1", "i2", "i3"]
