"""Scenario store contracts and the commit history adapter's recovery boundaries."""

from __future__ import annotations

import hashlib
import multiprocessing
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event

import pytest
from tests.support.records import memory_records

from reef.core.errors import ScenarioDeletedError
from reef.core.snapshot import SnapshotRef
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.observer import CommitObserver
from reef.storage.scenario.store import ScenarioStoreConflictError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage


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
    head = session.recover(checkpoint=checkpoint)

    assert head is checkpoint
    assert head.commit_number == 2
    assert head.checkpoint is True
    assert head.operation == "training"
    assert head.operation_verified is True
    assert head.metrics == {"quality": 0.5}
    assert head.consumed_ids == frozenset({"record-2"})
    assert head.consumed_ids == frozenset({"record-2"})
    assert session.records.count("math") == 1
    assert session.history() == (head,)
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


def test_sqlite_storage_closes_observers_and_task_files_when_an_anchor_fails_to_close(monkeypatch):
    closed: list[str] = []

    class RecordingObserver(CommitObserver):
        def close(self) -> None:
            closed.append("observer")

    storage = SQLiteScenarioStorage(observers=(RecordingObserver(),))
    session = storage.open("math")
    session.close()
    monkeypatch.setattr(storage.task_files, "close", lambda: closed.append("task_files"))
    _, anchor = next(iter(storage._memory_anchors.values()))

    def fail_close() -> None:
        raise RuntimeError("anchor close failed")

    monkeypatch.setattr(anchor, "close", fail_close)

    with pytest.raises(RuntimeError, match="anchor close failed"):
        storage.close()
    assert closed == ["task_files", "observer"]


def sqlite_session(*, database=None, initial_commit_number=0):
    opened = SQLiteScenarioDatabase(database)
    files = LocalTaskFileStore()
    tasks = opened.task_storage(files, "math")
    return CommitHistoryScenarioStore(
        "math",
        memory_records(),
        opened.commit_history(),
        tasks=tasks,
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


@pytest.mark.parametrize("written", [False, True])
def test_a_failed_append_stores_no_commit(monkeypatch, written):
    """The append of a commit is one transaction, so a failure after the insert also rolls the insert back."""
    with closing(sqlite_session()) as session:
        journal = session.commit_history
        session.records.append(record("record-1"))
        append = journal.append

        def interrupt_append(value):
            if written:
                append(value)
            raise OSError("interrupted append")

        monkeypatch.setattr(journal, "append", interrupt_append)
        with pytest.raises(OSError, match="interrupted append"):
            session.append_commit(expected_commit_number=0, commit=commit())
        assert session.history() == ()
        assert session.records.count("math") == 1

        monkeypatch.setattr(journal, "append", append)
        session.append_commit(expected_commit_number=0, commit=replace(commit(), recorded_at=9999.0))
        assert len(session.history()) == 1
        assert session.records.count("math") == 1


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
            barrier.wait(timeout=10)
            try:
                return session.append_commit(
                    expected_commit_number=0, commit=replace(commit(), metrics={"writer": label})
                )
            except ScenarioStoreConflictError:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(try_commit, session, label) for label, session in enumerate((first, second))]
            outcomes = [attempt.result(timeout=10) for attempt in attempts]

        assert sum(outcome is not None for outcome in outcomes) == 1
        assert first.history() == second.history()
        assert len(first.history()) == 1
    first_factory.close()
    second_factory.close()


@pytest.mark.parametrize("write", [False, True], ids=["reader", "writer"])
def test_memory_sessions_wait_for_another_sessions_transaction(write: bool) -> None:
    with (
        closing(SQLiteScenarioStorage()) as storage,
        closing(storage.open("math")) as first,
        closing(storage.open("math")) as second,
    ):
        database = first._database
        assert isinstance(database, SQLiteScenarioDatabase)
        started = Event()

        def append() -> None:
            started.set()
            second.append_commit(expected_commit_number=0, commit=commit())

        with ThreadPoolExecutor(max_workers=1) as pool:
            with database._transaction(write=write) as connection:
                # Shared-cache reads lock the table until their transaction ends.
                connection.exec_driver_sql("SELECT commit_number FROM scenario_commit").fetchall()
                pending = pool.submit(append)
                assert started.wait(5)
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
            pending.result(timeout=5)
        assert first.history() == (commit(),)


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
                process.join(timeout=10)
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


@pytest.mark.parametrize("on_disk", [True, False])
def test_a_record_that_lands_after_the_archive_makes_no_new_store_of_the_deleted_scenario(
    tmp_path: Path, on_disk: bool
) -> None:
    """An agent call in flight at a delete finishes after the cleanup archived the scenario's storage. Its record
    is refused: no new database and no new data-store generation of the deleted ID (review of the soft delete)."""

    from reef.inference.api.routed import ReplicaRecords

    directory = tmp_path if on_disk else None
    storage = SQLiteScenarioStorage(directory)
    session = storage.open("math")
    session.records.append_result(
        AgentRecord.create(scenario="math", request_type=RequestType.INFERENCE, payload={}, agent_record_id="i1")
    )
    session.close()
    storage.archive("math")
    late = AgentRecord.create(scenario="math", request_type=RequestType.INFERENCE, payload={}, agent_record_id="i2")
    with pytest.raises(ScenarioDeletedError):
        ReplicaRecords(cache=None, storage=storage).accept_record(late)
    with pytest.raises(ScenarioDeletedError):
        storage.write_settings("math", storage.read_settings("math"))
    assert not list(tmp_path.glob("*.sqlite3"))
    assert storage.data.query("math", ItemFilter(kind="record", scenario="math")) == ()
    # Another scenario still opens.
    storage.open("code").close()
    storage.close()
