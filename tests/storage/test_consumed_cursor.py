"""Tests for incremental consumed-record cursor reads and O(1) record existence checks."""

from pathlib import Path
from unittest.mock import MagicMock

from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.observer import ObservedRecordStore
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.samples import ENDED_RECORD_PREFIX, MemoryTrainingState, SampleStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase


def test_memory_training_state_consumed_cursor_is_incremental_and_isolated() -> None:
    state = MemoryTrainingState()
    ids, cursor = state.consumed_record_ids_after("t1", after_sequence=0)
    assert ids == frozenset() and cursor == 0

    state.consume_records("t1", ["r1", "r2"])
    ids, cursor = state.consumed_record_ids_after("t1", after_sequence=0)
    assert ids == frozenset({"r1", "r2"}) and cursor == 2

    # Re-consuming existing IDs does not advance or duplicate entries.
    state.consume_records("t1", ["r1", "r2"])
    ids, next_cursor = state.consumed_record_ids_after("t1", after_sequence=cursor)
    assert ids == frozenset() and next_cursor == cursor

    # Another trainer's records stay isolated.
    state.consume_records("t2", ["other"])
    ids, next_cursor = state.consumed_record_ids_after("t1", after_sequence=cursor)
    assert ids == frozenset() and next_cursor == cursor

    state.consume_records("t1", ["r3", "r4"])
    ids, next_cursor = state.consumed_record_ids_after("t1", after_sequence=cursor)
    assert ids == frozenset({"r3", "r4"}) and next_cursor > cursor


def test_sql_training_state_consumed_cursor_and_pre_log_backfill(tmp_path: Path) -> None:
    db_path = tmp_path / "scenario.db"
    database = SQLiteScenarioDatabase(db_path)
    try:
        state = database.training_state()
        # Simulate a pre-upgrade row that exists only in stage_record and not in stage_record_log.
        with database._transaction(write=True) as connection:
            database._write_if_absent(
                connection,
                state.consumed.table,
                [{"trainer": "t1", "agent_record_id": "legacy"}],
            )
        # Initial read with after_sequence=0 sees historical rows even without log entries.
        ids, cursor = state.consumed_record_ids_after("t1", after_sequence=0)
        assert ids == frozenset({"legacy"}) and cursor == 0

        # New writes populate both stage_record and stage_record_log atomically.
        state.consume_records("t1", ["r1", "r2", f"{ENDED_RECORD_PREFIX}e1"])
        # Re-consuming existing records must not append duplicate log rows.
        state.consume_records("t1", ["r1", "legacy"])
        ids, cursor_1 = state.consumed_record_ids_after("t1", after_sequence=0)
        assert ids == frozenset({"legacy", "r1", "r2", f"{ENDED_RECORD_PREFIX}e1"})
        assert cursor_1 == 3

        # TrainerSamples filters ended-record prefixes while advancing the cursor.
        samples = SampleStore(data=MagicMock(), owner="o", scenario="s", state=state).for_trainer("t1")
        filtered, samples_cursor = samples.consumed_record_ids_after(after_sequence=0)
        assert filtered == frozenset({"legacy", "r1", "r2"}) and samples_cursor == cursor_1

        # Incremental read with no new records returns empty delta and keeps cursor.
        delta, cursor_2 = state.consumed_record_ids_after("t1", after_sequence=cursor_1)
        assert delta == frozenset() and cursor_2 == cursor_1

        # Incremental read returns only new records after cursor_1.
        state.consume_records("t2", ["other"])
        state.consume_records("t1", ["r3"])
        delta, cursor_3 = state.consumed_record_ids_after("t1", after_sequence=cursor_2)
        assert delta == frozenset({"r3"}) and cursor_3 > cursor_2
    finally:
        database.close()


def test_sql_training_state_without_log_falls_back_to_full_read(tmp_path: Path) -> None:
    database = SQLiteScenarioDatabase(tmp_path / "scenario.db")
    try:
        from reef.storage.sql.scenario.samples import SQLTrainingState
        from reef.storage.sql.scenario.sqlite import COMMIT_TABLE, STAGE_RECORD_TABLE

        state = SQLTrainingState(database, COMMIT_TABLE, STAGE_RECORD_TABLE)
        state.consume_records("t1", ["r1", "r2"])
        ids, cursor = state.consumed_record_ids_after("t1", after_sequence=7)
        assert ids == frozenset({"r1", "r2"}) and cursor == 7
    finally:
        database.close()


def test_item_record_store_has_records_uses_limit_one_metadata_query(tmp_path: Path) -> None:
    data = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(tmp_path / "tasks"))
    try:
        store = ItemRecordStore(data, owner="owner", scenario="scen", generation=None)
        observed = ObservedRecordStore(store, MagicMock())
        assert not store.has_records("scen")
        assert not observed.has_records("scen")
        assert not store.has_records("other")

        record = AgentRecord(
            scenario="scen",
            agent_record_id="rec-1",
            request_type=RequestType.INFERENCE,
            payload={"x": 1},
            created_at=1.0,
        )
        store.append(record)
        assert store.has_records("scen")
        assert observed.has_records("scen", request_type=RequestType.INFERENCE)
        assert not store.has_records("scen", request_type=RequestType.REPORT)
        seq = store.last_sequence("scen")
        assert not store.has_records("scen", after_sequence=seq)
        assert store.has_records("scen", after_sequence=seq - 1)
    finally:
        data.close()
