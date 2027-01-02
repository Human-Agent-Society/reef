"""The data store with a segment store: content of trajectory items and record nodes in JSON Lines segments."""

from __future__ import annotations

import itertools
import json
import os
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from sqlalchemy import event, func, select

from reef.config.settings import ServiceSettings
from reef.deploy.server.startup import build_dispatcher
from reef.protocol.base import ReefError
from reef.storage.data import segments as segments_module
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.data.segments import (
    LocalSegmentStore,
    SegmentLine,
    SegmentNotFoundError,
    SegmentPartition,
    SegmentStore,
    segment_lines,
)
from reef.storage.sql.data import compaction, writes
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from tests.support.conversations import calls

ATIF = {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}}


def trajectory(item_id: str, text: str) -> NewItem:
    return NewItem(item_id, {**ATIF, "steps": [{"step_id": 1, "message": text}]}, {"kind": "trajectory"})


@pytest.fixture(params=["sqlite", "postgres"])
def open_store(request, tmp_path):
    """Open the durable data store of the test; ``segments=False`` opens it without a segment store."""
    task_files = LocalTaskFileStore(tmp_path / "task-files")

    def opened(*, segments: bool = True, segment_store: SegmentStore | None = None):
        if segment_store is None and segments:
            segment_store = LocalSegmentStore(tmp_path / "segments")
        if request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            return PostgresDataStore(url, task_files, schema=schema, segments=segment_store)
        return SQLiteDataStore(tmp_path / "data", task_files, segment_store)

    yield opened
    task_files.close()


@pytest.fixture(autouse=True)
def create_segments(monkeypatch):
    """Each ``create`` call of these tests writes its trajectory items as a segment, whatever their size."""
    monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 0)
    monkeypatch.setattr(compaction, "CREATE_SEGMENT_BYTES", 0)


def waiting_rows(store) -> tuple[int, int]:
    """The trajectory items and the record nodes whose content the database of ``store`` still holds."""
    items, nodes = store.database.items_table, store.database.nodes_table
    with store.database.transaction() as connection:
        return (
            connection.scalar(
                select(func.count()).where(items.c.kind == "trajectory", items.c.content_json.is_not(None))
            ),
            connection.scalar(select(func.count()).where(nodes.c.entries_json.is_not(None))),
        )


def segment_files(tmp_path) -> list:
    return sorted((tmp_path / "segments").glob("*/*.jsonl"))


def test_a_segment_is_json_lines_and_a_reader_reads_only_its_lines(tmp_path):
    store = LocalSegmentStore(tmp_path)
    data, places = segment_lines("s1", ['{"a":1}', '{"b":"二"}'])
    store.write("acme", "s1", data)
    assert [json.loads(line) for line in data.decode().splitlines()] == [{"a": 1}, {"b": "二"}]
    assert store.read("acme", list(reversed(places))) == ('{"b":"二"}'.encode(), b'{"a":1}')
    with pytest.raises(SegmentNotFoundError):
        store.read("other", places)
    with pytest.raises(SegmentNotFoundError):
        store.read("acme", [SegmentLine("s1", places[1].offset, 100)])
    store.delete("acme", "s1")
    store.delete("acme", "s1")
    with pytest.raises(SegmentNotFoundError):
        store.read("acme", places)
    with pytest.raises(ValueError, match="newline"):
        segment_lines("s2", ["{}\n{}"])


def test_new_trajectory_items_go_to_one_segment_and_read_back(open_store, tmp_path):
    with closing(open_store()) as store:
        created = [trajectory("t1", "one"), trajectory("t2", "two")]
        store.create("acme", created)
        assert waiting_rows(store) == (0, 0)
        assert [len(path.read_text().splitlines()) for path in segment_files(tmp_path)] == [2]
        assert store.read("acme", "t2").content == created[1].content
        assert [item.content for item in store.query("acme", ItemFilter())] == [item.content for item in created]
        assert [item.content for item in store.query("acme", ItemFilter(), content=False)] == [None, None]
        # The same content again writes no new segment.
        store.create("acme", [trajectory("t1", "one")])
        assert len(segment_files(tmp_path)) == 1


def test_small_new_trajectory_items_wait_in_the_database_for_one_segment(open_store, monkeypatch, tmp_path):
    created = [trajectory(f"t{number}", str(number)) for number in range(3)]
    size = len(json.dumps(created[0].content, separators=(",", ":")))
    monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 2 * size)
    monkeypatch.setattr(compaction, "CREATE_SEGMENT_BYTES", 2 * size)
    monkeypatch.setattr(compaction, "PACK_BYTES", 3 * size)
    with closing(open_store()) as store:
        # One item for each call, as a stage stores its samples.
        for item in created[:2]:
            store.create("acme", [item])
        store.maintain()
        assert waiting_rows(store) == (2, 0) and segment_files(tmp_path) == []
        store.create("acme", [created[2]])
        store.maintain()
        assert waiting_rows(store) == (0, 0)
        assert [len(path.read_text().splitlines()) for path in segment_files(tmp_path)] == [3]
        assert [item.content for item in store.query("acme", ItemFilter())] == [item.content for item in created]
        # A call with enough content writes its own segment.
        store.create("acme", [trajectory("t3", "3"), trajectory("t4", "4")])
        assert waiting_rows(store) == (0, 0) and len(segment_files(tmp_path)) == 2


def test_a_failed_revision_releases_only_its_unpublished_segments(open_store, monkeypatch, tmp_path):
    old, new = trajectory("old", "first"), trajectory("new", "second")
    with closing(open_store()) as store:
        store.create("acme", [old])
        committed = segment_files(tmp_path)

        def interrupted():
            yield new
            assert len(segment_files(tmp_path)) == 2
            assert [item.item_id for item in store.query("acme", ItemFilter())] == ["old"]
            raise RuntimeError("source interrupted")

        with pytest.raises(RuntimeError, match="source interrupted"):
            store.replace_trajectories("acme", interrupted(), ["old"])
        monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
        store.maintain()
        assert segment_files(tmp_path) == committed
        assert store.read("acme", "old").content == old.content
        assert store.read("acme", "new") is None


def test_a_read_of_many_items_reads_their_segment_lines_together(open_store, monkeypatch):
    with closing(open_store()) as store:
        created = [trajectory(f"t{number}", str(number)) for number in range(5)]
        store.create("acme", created)
        reads = []
        read_text = SegmentPartition.read_text
        monkeypatch.setattr(
            SegmentPartition, "read_text", lambda self, lines: reads.append(lines) or read_text(self, lines)
        )
        found = store.read_many("acme", [item.item_id for item in reversed(created)])
        assert [item.content for item in found] == [item.content for item in reversed(created)]
        assert [len(lines) for lines in reads] == [5]


def test_maintain_moves_waiting_content_into_segments_and_reads_stay_exact(open_store, monkeypatch):
    items = calls(1, 2, 3)
    with closing(open_store(segments=False)) as store:
        created = [*items, trajectory("t1", "kept in the database")]
        store.create("acme", created)
        assert waiting_rows(store) == (1, 3)
    monkeypatch.setattr(compaction, "PACK_BYTES", 1)
    with closing(open_store()) as store:
        store.maintain()
        assert waiting_rows(store) == (0, 0)
        assert [item.content for item in store.query("acme", ItemFilter())] == [item.content for item in created]
        assert store.read("acme", "coding/call-3").content == items[2].content
        # A record that continues a moved node still links to it, and reads back whole.
        later = calls(4)
        read_text = SegmentPartition.read_text

        def refuse(*_):
            raise AssertionError("a create reads no content from a segment, under the scenario's lock")

        monkeypatch.setattr(SegmentPartition, "read_text", refuse)
        store.create("acme", later)
        monkeypatch.setattr(SegmentPartition, "read_text", read_text)
        assert store.read("acme", "coding/call-4").content == later[0].content
        assert store.record_links("acme", ["coding/call-4"])["coding/call-4"].parent == "coding/call-3"


# Fixes: a338e2ca3
def test_maintain_reads_the_waiting_content_of_postgres_a_few_rows_at_a_time(postgres_config, monkeypatch, tmp_path):
    cases = itertools.count()

    @settings(max_examples=3, deadline=None)
    @given(st.integers(2, 7), st.integers(1, 4))
    @example(5, 2)
    def check(number, batch):
        owner = f"client-{next(cases)}"
        url, schema = postgres_config
        task_files = LocalTaskFileStore(tmp_path / "task-files")
        items = [*calls(*range(1, number + 1)), *(trajectory(f"t{i}", str(i)) for i in range(number))]
        with closing(PostgresDataStore(url, task_files, schema=schema)) as store:
            store.create(owner, items)
            assert waiting_rows(store) == (number, number)
        monkeypatch.setattr(compaction, "PACK_BYTES", 1)
        monkeypatch.setattr(compaction, "PACK_READ_ROWS", batch)
        segments = LocalSegmentStore(tmp_path / "segments")
        with closing(PostgresDataStore(url, task_files, schema=schema, segments=segments)) as store:
            content_cursors = []

            @event.listens_for(store.database.engine, "before_cursor_execute")
            def keep_cursor(connection, cursor, statement, parameters, context, executemany):
                if statement.startswith("SELECT") and " AS key" in statement:
                    field = "calls" if "call_json" in statement else "items"
                    content_cursors.append((field, type(cursor).__name__, context.execution_options.get("yield_per")))

            store.maintain()
            # A client-side cursor holds every waiting row of the owner at once, which can be many segments.
            assert set(content_cursors) == {("calls", "ServerCursor", batch), ("items", "ServerCursor", batch)}
            assert waiting_rows(store) == (0, 0)
            assert [item.content for item in store.query(owner, ItemFilter())] == [item.content for item in items]
        task_files.close()

    check()


def test_maintain_merges_the_segments_of_small_writes_and_reads_stay_exact(open_store, monkeypatch, tmp_path):
    created = [trajectory(f"t{number}", str(number)) for number in range(3)]
    size = len(json.dumps(created[0].content, separators=(",", ":")))
    with closing(open_store()) as store:
        # One segment for each item, as a store of an earlier version wrote them.
        for item in created:
            store.create("acme", [item])
        assert [len(path.read_text().splitlines()) for path in segment_files(tmp_path)] == [1, 1, 1]
        monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 2**20)
        monkeypatch.setattr(compaction, "CREATE_SEGMENT_BYTES", 2**20)
        monkeypatch.setattr(compaction, "PACK_BYTES", 2 * size)
        store.maintain()
        # The two oldest fill one segment; the third waits for more. The old segments stay for a reader.
        assert sorted(len(path.read_text().splitlines()) for path in segment_files(tmp_path)) == [1, 1, 1, 2]
        assert [item.content for item in store.query("acme", ItemFilter())] == [item.content for item in created]
        monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
        store.maintain()
        assert sorted(len(path.read_text().splitlines()) for path in segment_files(tmp_path)) == [1, 2]
        assert [item.content for item in store.read_many("acme", ["t2", "t0"])] == [
            created[2].content,
            created[0].content,
        ]


def test_maintain_deletes_only_segments_that_no_row_uses(open_store, monkeypatch, tmp_path):
    monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
    with closing(open_store()) as store:
        (created,) = store.create("acme", [trajectory("t1", "one")])
        store.create("acme", [trajectory("t2", "two"), trajectory("t3", "three")])
        store.maintain()
        assert len(segment_files(tmp_path)) == 2
        store.delete("acme", "t2")
        store.maintain()
        assert len(segment_files(tmp_path)) == 2
        store.delete("acme", "t1")
        store.maintain()
        # A deleted item keeps its segment until the purge, so a restore gives its content back.
        assert len(segment_files(tmp_path)) == 2
        store.deleted_items.restore("acme", ["t1"])
        restored = store.read("acme", "t1")
        assert (restored.content, restored.digest) == (trajectory("t1", "one").content, created.digest)
        store.delete("acme", "t1")
        assert store.deleted_items.purge("acme", "t1")
        store.maintain()
        assert len(segment_files(tmp_path)) == 1
        assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t3"]
        with store.database.transaction() as connection:
            assert connection.scalar(select(func.count()).select_from(store.database.segment_table)) == 1


def test_a_store_without_segments_refuses_to_guess_moved_content(open_store):
    with closing(open_store()) as store:
        store.create("acme", [trajectory("t1", "one")])
    with closing(open_store(segments=False)) as store:
        assert store.query("acme", ItemFilter(), content=False)[0].item_id == "t1"
        with pytest.raises(ReefError, match="segment"):
            store.read("acme", "t1")


def test_the_deployment_gives_its_segment_store_to_the_data_store(tmp_path):
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_repository=str(tmp_path / "artifacts.git"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        task_file_dir=str(tmp_path / "files"),
        segment_backend="local",
    )
    dispatcher = build_dispatcher(settings)
    try:
        dispatcher.data.store.create("acme", [trajectory("t1", "one")])
    finally:
        dispatcher.close()
    assert len(list((tmp_path / "records" / "segments").glob("*/*.jsonl"))) == 1
    with pytest.raises(ValueError, match="segment-backend"):
        ServiceSettings(segment_backend="unknown")


def test_a_replaced_trajectory_goes_to_a_new_segment_and_maintain_deletes_the_old_one(
    open_store, monkeypatch, tmp_path
):
    monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
    with closing(open_store()) as store:
        store.create("acme", [trajectory("t1", "a long copy")])
        (old_segment,) = segment_files(tmp_path)
        replaced = {**ATIF, "steps": [{"step_id": 1, "message": "short"}]}
        store.replace_trajectory("acme", "t1", replaced)
        assert store.read("acme", "t1").content == replaced
        assert waiting_rows(store) == (0, 0)
        store.maintain()
        # No row uses the old segment, so maintain deletes it; the new one stays.
        assert old_segment not in segment_files(tmp_path) and len(segment_files(tmp_path)) == 1
        assert store.read("acme", "t1").content == replaced


def test_a_publication_writes_large_trajectories_to_a_segment(open_store, tmp_path):
    with closing(open_store()) as store:
        store.trajectory_writes.publish("acme", ["s"], [trajectory("t1", "one"), trajectory("t2", "two")], [], [])
        assert waiting_rows(store) == (0, 0) and len(segment_files(tmp_path)) == 1
        found = store.query("acme", ItemFilter(trajectory_set="s"))
        assert [item.content["steps"][0]["message"] for item in found] == ["one", "two"]


def test_maintain_reclaims_the_segment_of_a_refused_content_replacement(open_store, monkeypatch, tmp_path):
    monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
    new = trajectory("t1", "short").content
    with closing(open_store()) as store:
        (item,) = store.create("acme", [trajectory("t1", "a long copy")])
        store.update("acme", ["t1"], {"scenarios": {"coding": "train"}})
        committed = segment_files(tmp_path)

        def replace_content(unused_by):
            return store.trajectory_writes.replace_content(
                "acme", "t1", new, expected_digest=item.digest, unused_by=unused_by
            )

        assert replace_content(["coding"]) == "protected"
        assert len(segment_files(tmp_path)) == 2
        store.maintain()
        assert segment_files(tmp_path) == committed
        assert replace_content([]) == "replaced"
        store.maintain()
        assert store.read("acme", "t1").content == new
        assert waiting_rows(store) == (0, 0) and len(segment_files(tmp_path)) == 1


# Fixes: 3d649e13d
def test_pack_preserves_a_concurrent_trajectory_replacement(open_store, monkeypatch):
    owners = itertools.count()

    @settings(max_examples=4, deadline=None)
    @given(st.integers(1024, 4096), st.text(max_size=32))
    @example(1024, "B")
    def check(size, newer):
        owner = f"client-{next(owners)}"
        original = trajectory("t", "A" * size)
        replacement = trajectory("t", newer)
        monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 8192)
        monkeypatch.setattr(compaction, "CREATE_SEGMENT_BYTES", 8192)
        monkeypatch.setattr(compaction, "PACK_BYTES", 1024)
        with closing(open_store()) as store:
            store.create(owner, [original])
            write = store.database.write_segment

            def replace_before_publish(partition, lines):
                places = write(partition, lines)
                store.replace_trajectory(owner, "t", replacement.content)
                return places

            monkeypatch.setattr(store.database, "write_segment", replace_before_publish)
            assert store.segment_compaction.pack(owner) == 0
            assert store.read(owner, "t").content == replacement.content

    check()


@pytest.mark.parametrize("merge", [False, True])
@settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(held=st.sets(st.sampled_from("abcdef")))
@example(held={"b", "e"})
@example(held=set("abcdef"))
def test_a_compaction_waits_for_no_row_that_another_transaction_holds(postgres_config, tmp_path, merge, held):
    """A delete of several items locks them in the order of their IDs, so a compaction that waits for one of them while
    it holds others can deadlock with the delete. The rows left behind move in the next compaction."""
    url, schema = postgres_config
    owner = uuid.uuid4().hex
    items = [trajectory(name, name * 100) for name in "fedcba"]
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(
            PostgresDataStore(url, files, schema=schema, segments=LocalSegmentStore(tmp_path / "segments"))
        ) as store,
        pytest.MonkeyPatch.context() as patch,
        ThreadPoolExecutor(1) as pool,
    ):
        for module in (writes, compaction):
            patch.setattr(module, "CREATE_SEGMENT_BYTES", 0 if merge else 2**20)
        for item in items:
            store.create(owner, [item])
        patch.setattr(compaction, "CREATE_SEGMENT_BYTES", 2**20)
        # Each segment takes two rows.
        patch.setattr(compaction, "PACK_BYTES", 250)
        compact = store.segment_compaction.merge_small_segments if merge else store.segment_compaction.pack
        with store.database.transaction() as connection:
            store.database.rows(connection, owner, sorted(held), lock=True)
            assert pool.submit(compact, owner).result(timeout=5) == len(items) - len(held)
        assert compact(owner) == len(held) // 2 * 2
        assert [store.read(owner, item.item_id).content for item in items] == [item.content for item in items]


def test_a_compaction_finds_each_row_by_its_key(tmp_path, monkeypatch):
    """The key of a node begins with its owner, so an update without the owner reads the whole table for each row."""
    monkeypatch.setattr(compaction, "PACK_BYTES", 1)
    updates = []
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(SQLiteDataStore(tmp_path / "data", files, LocalSegmentStore(tmp_path / "segments"))) as store,
    ):

        def record_update(connection, cursor, statement, parameters, context, many):
            if statement.startswith("UPDATE data_"):
                updates.append((statement, parameters[0] if many else parameters))

        store.create("acme", calls(1, 2))
        event.listen(store.database.engine, "before_cursor_execute", record_update)
        assert store.segment_compaction.pack("acme") > 0
        event.remove(store.database.engine, "before_cursor_execute", record_update)
        assert any("data_record_node" in statement for statement, _ in updates)
        with store.database.transaction() as connection:
            for statement, parameters in updates:
                rows = connection.exec_driver_sql(f"EXPLAIN QUERY PLAN {statement}", parameters)
                plan = [row[3] for row in rows]
                assert not [step for step in plan if step.startswith("SCAN")], plan


def test_merging_small_segments_counts_only_the_items_still_at_their_old_locations(open_store, tmp_path, monkeypatch):
    with closing(open_store()) as store:
        for item_id in ("first", "second"):
            store.create("acme", [trajectory(item_id, "original")])
        sizes = [path.stat().st_size for path in segment_files(tmp_path)]
        monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", sum(sizes))
        monkeypatch.setattr(compaction, "CREATE_SEGMENT_BYTES", sum(sizes))
        monkeypatch.setattr(compaction, "PACK_BYTES", sum(sizes) - len(sizes))
        write = store.database.write_segment

        def delete_before_publish(partition, lines):
            places = write(partition, lines)
            assert store.delete("acme", "first")
            return places

        monkeypatch.setattr(store.database, "write_segment", delete_before_publish)
        assert store.segment_compaction.merge_small_segments("acme") == 1
        assert store.read("acme", "second").content == trajectory("second", "original").content


# Fixes: 3d649e13d
@settings(max_examples=12, deadline=None)
@given(st.binary(max_size=1024))
@example(b"payload")
def test_failed_segment_sync_leaves_no_staged_file(payload) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        store = LocalSegmentStore(tmp_path)
        target = store.path("acme", "s")
        target.parent.mkdir()

        def fail_sync(descriptor):
            raise OSError("disk error")

        monkeypatch.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="disk error"):
            store.write("acme", "s", payload)
        assert list(target.parent.iterdir()) == []

        events = []

        def sync_data(descriptor):
            assert not target.exists()
            assert target.with_name(".s.partial").read_bytes() == payload
            events.append("data")

        def sync_directory(directory):
            assert directory == target.parent
            assert target.read_bytes() == payload
            events.append("directory")

        monkeypatch.setattr(os, "fsync", sync_data)
        monkeypatch.setattr(segments_module, "fsync_dir", sync_directory)
        store.write("acme", "s", payload)
        assert events == ["data", "directory"]
        assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("interrupted", [False, True])
def test_create_refuses_a_staged_segment_that_cleanup_reclaimed(open_store, monkeypatch, interrupted):
    with closing(open_store()) as store:
        write = store.database.write_segment

        def reclaim_before_publish(partition, lines):
            places = write(partition, lines)
            if interrupted:
                remove = partition.store.delete

                def unlink_then_fail(owner, segment_id):
                    remove(owner, segment_id)
                    raise OSError("interrupted after unlink")

                monkeypatch.setattr(partition.store, "delete", unlink_then_fail)
                with pytest.raises(OSError, match="after unlink"):
                    store.segment_compaction.delete_unused_segments()
            else:
                assert store.segment_compaction.delete_unused_segments() == 1
            return places

        monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
        monkeypatch.setattr(store.database, "write_segment", reclaim_before_publish)
        with pytest.raises(SegmentNotFoundError):
            store.create("acme", [trajectory("t", "A")])
        assert store.read("acme", "t") is None


class FirstByteCacheStore(LocalSegmentStore):
    """A local store behind a cache of first bytes: ``read`` gives the first byte of a segment that it gave before,
    also after the segment is gone. ``check_readable`` reads the files."""

    def __init__(self, directory):
        super().__init__(directory)
        self.first_bytes = {}

    def read(self, partition, lines):
        first = [line for line in lines if (line.offset, line.length) == (0, 1)]
        if len(first) == len(lines) and all((partition, line.segment_id) in self.first_bytes for line in lines):
            return tuple(self.first_bytes[partition, line.segment_id] for line in lines)
        found = super().read(partition, lines)
        if len(first) == len(lines):
            self.first_bytes.update(
                {(partition, line.segment_id): data for line, data in zip(lines, found, strict=True)}
            )
        return found

    def check_readable(self, partition, segment_ids):
        super().read(partition, [SegmentLine(segment_id, 0, 1) for segment_id in segment_ids])


def test_publication_refuses_a_reclaimed_segment_that_a_cache_still_serves(open_store, tmp_path):
    segments = FirstByteCacheStore(tmp_path / "segments")
    with closing(open_store(segment_store=segments)) as store:
        (kept,) = store.database.write_segment(SegmentPartition(segments, "acme"), ["{}"])
        (reclaimed,) = store.database.write_segment(SegmentPartition(segments, "acme"), ["{}"])
        first_byte = [SegmentLine(reclaimed.segment_id, 0, 1)]
        # A reader fills the cache. Cleanup then removes the file and loses its transaction, so the row stays.
        assert segments.read("acme", first_byte) == (b"{",)
        segments.delete("acme", reclaimed.segment_id)
        assert segments.read("acme", first_byte) == (b"{",)

        with store.database.transaction() as connection:
            store.database.check_segments(connection, "acme", [kept.segment_id])
            with pytest.raises(SegmentNotFoundError):
                store.database.check_segments(connection, "acme", [kept.segment_id, reclaimed.segment_id])


class FixedReplyStore(LocalSegmentStore):
    """A store whose ``read`` gives ``replies`` for each call, as a store outside this repository can."""

    def __init__(self, directory, replies):
        super().__init__(directory)
        self.replies = replies

    def read(self, partition, lines):
        return self.replies


def test_the_default_check_refuses_a_missing_segment_and_a_short_reply(tmp_path):
    store = LocalSegmentStore(tmp_path)
    store.write("acme", "kept", b"{}\n")
    store.check_readable("acme", ["kept"])
    store.check_readable("acme", [])
    with pytest.raises(SegmentNotFoundError):
        store.check_readable("acme", ["kept", "gone"])
    # Fewer replies than segments, and an empty reply.
    for replies, segment_ids in (((), ["kept"]), ((b"",), ["kept"]), ((b"{", b""), ["kept", "other"])):
        with pytest.raises(SegmentNotFoundError):
            FixedReplyStore(tmp_path, replies).check_readable("acme", segment_ids)


def test_cleanup_waits_for_a_postgres_reader_of_a_replaced_segment(postgres_config, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event

    url, schema = postgres_config
    files = LocalTaskFileStore(tmp_path / "tasks")
    segments = LocalSegmentStore(tmp_path / "segments")
    with (
        closing(PostgresDataStore(url, files, schema=schema, segments=segments)) as store,
        ThreadPoolExecutor(2) as pool,
    ):
        selected, fetch = Event(), Event()
        read = segments.read

        def paused_read(partition, lines):
            if not selected.is_set():
                selected.set()
                assert fetch.wait(60)
            return read(partition, lines)

        a, b = trajectory("t", "A"), trajectory("t", "B")
        store.create("acme", [a])
        monkeypatch.setattr(segments, "read", paused_read)
        reader = pool.submit(store.read, "acme", "t")
        try:
            assert selected.wait(60)
            store.replace_trajectory("acme", "t", b.content)
            monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
            cleanup = pool.submit(store.segment_compaction.delete_unused_segments)
            with pytest.raises(TimeoutError):
                cleanup.result(timeout=0.15)
        finally:
            fetch.set()
        assert reader.result(timeout=60).content == a.content
        assert cleanup.result(timeout=60) == 1
        assert store.read("acme", "t").content == b.content


def test_a_local_directory_delete_moves_the_whole_directory_out_of_its_key_or_raises(tmp_path, monkeypatch):
    """A failed delete keeps the directory and the use record of a job directory; a delete never leaves a part."""
    store = LocalSegmentStore(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "job.json").write_text("{}")
    store.directories.write_directory("job-data/kept", source)
    store.directories.write_directory("job-data/gone", source)
    store.directories.delete_directory("job-data/missing")

    def fail(*args, **kwargs):
        raise PermissionError("cannot move the directory")

    with monkeypatch.context() as patch:
        patch.setattr(segments_module.os, "replace", fail)
        with pytest.raises(PermissionError):
            store.directories.delete_directory("job-data/kept")
    assert store.directories.read_directory_uri("job-data/kept") is not None
    store.directories.delete_directory("job-data/gone")
    assert store.directories.read_directory_uri("job-data/gone") is None
    assert list((tmp_path / "directories" / ".deleted").iterdir()) == []


def test_segment_write_and_delete_release_sqlite_lock(tmp_path, monkeypatch):
    import threading

    class LockCheckingStore(LocalSegmentStore):
        def __init__(self, directory, db_lock):
            super().__init__(directory)
            self.db_lock = db_lock
            self.write_lock_held: list[bool] = []
            self.delete_lock_held: list[bool] = []

        def check_unlocked(self, target: list[bool]) -> None:
            result: list[bool] = []

            def probe() -> None:
                acquired = self.db_lock.acquire(blocking=False)
                if acquired:
                    self.db_lock.release()
                result.append(not acquired)

            thread = threading.Thread(target=probe)
            thread.start()
            thread.join(timeout=60)
            target.extend(result)

        def write(self, partition, segment_id, data):
            self.check_unlocked(self.write_lock_held)
            super().write(partition, segment_id, data)

        def delete(self, partition, segment_id):
            self.check_unlocked(self.delete_lock_held)
            super().delete(partition, segment_id)

    task_files = LocalTaskFileStore(tmp_path / "task-files")
    segments = LocalSegmentStore(tmp_path / "segments")
    store = SQLiteDataStore(tmp_path / "data", task_files, segments)
    checked = LockCheckingStore(tmp_path / "segments", store.database.lock)
    store.database.segments = checked
    try:
        (_place,) = store.database.write_segment(SegmentPartition(checked, "acme"), ['{"k":1}'])
        assert checked.write_lock_held == [False]
        monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
        assert store.segment_compaction.delete_unused_segments() == 1
        assert checked.delete_lock_held == [False]
    finally:
        store.close()
        task_files.close()


def test_a_delete_that_stopped_after_its_first_step_ends_in_the_next_call(open_store, monkeypatch, tmp_path):
    monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
    with closing(open_store()) as store:
        segments = store.database.segments
        (place,) = store.database.write_segment(SegmentPartition(segments, "acme"), ['{"k":1}'])
        delete = segments.delete

        def stop(partition, segment_id):
            raise OSError("the process stopped before the bytes were deleted")

        monkeypatch.setattr(segments, "delete", stop)
        with pytest.raises(OSError, match="stopped"):
            store.segment_compaction.delete_unused_segments()
        assert len(segment_files(tmp_path)) == 1
        with store.database.transaction(read_only=True) as connection:
            assert connection.scalar(select(func.count()).select_from(store.database.segment_table)) == 0
            assert connection.scalar(select(func.count()).select_from(store.database.segment_reclaim_table)) == 1
        with store.database.transaction() as connection, pytest.raises(SegmentNotFoundError):
            store.database.check_segments(connection, "acme", [place.segment_id])
        monkeypatch.setattr(segments, "delete", delete)
        assert store.segment_compaction.delete_unused_segments() == 1
        assert segment_files(tmp_path) == []
        with store.database.transaction(read_only=True) as connection:
            assert connection.scalar(select(func.count()).select_from(store.database.segment_reclaim_table)) == 0


def test_a_write_that_a_delete_overtakes_deletes_its_bytes(open_store, monkeypatch, tmp_path):
    """A write that stalls past ``UNUSED_SEGMENT_SECONDS`` can find its row deleted when it ends. It deletes the bytes
    that no row names any more, and fails."""
    with closing(open_store()) as store:
        segments = store.database.segments
        write = segments.write

        def stalled_write(partition, segment_id, data):
            monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
            assert store.segment_compaction.delete_unused_segments() == 1
            write(partition, segment_id, data)

        monkeypatch.setattr(segments, "write", stalled_write)
        with pytest.raises(SegmentNotFoundError, match="reclaimed during its write"):
            store.database.write_segment(SegmentPartition(segments, "acme"), ['{"k":1}'])
        assert segment_files(tmp_path) == []
        with store.database.transaction(read_only=True) as connection:
            assert connection.scalar(select(func.count()).select_from(store.database.segment_table)) == 0
            assert connection.scalar(select(func.count()).select_from(store.database.segment_reclaim_table)) == 0


def test_local_segment_store_read_opens_each_segment_file_once(tmp_path, monkeypatch):
    from pathlib import Path

    store = LocalSegmentStore(tmp_path)
    data, places = segment_lines("s1", ['{"a":1}', '{"b":2}', '{"c":3}'])
    store.write("acme", "s1", data)
    opens = 0
    real_open = Path.open

    def counting_open(self, mode="r", *args, **kwargs):
        nonlocal opens
        if self.name == "s1.jsonl":
            opens += 1
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)
    assert store.read("acme", [places[2], places[0], places[1]]) == (b'{"c":3}', b'{"a":1}', b'{"b":2}')
    assert opens == 1


def test_a_sqlite_segment_read_keeps_another_stores_reclaim_out_until_it_ends(tmp_path):
    # Two stores of one host share the file; only the database lock keeps a reclaim of the one from deleting a
    # segment file that a read of the other has selected but not opened yet.
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    segments = LocalSegmentStore(tmp_path / "segments")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files, segments)) as reader:
        other = sqlite3.connect(tmp_path / "data" / "data-store.sqlite3", timeout=0, isolation_level=None)
        try:
            with (
                reader.database.transaction(segment_access="read"),
                pytest.raises(sqlite3.OperationalError, match="locked"),
            ):
                other.execute("BEGIN IMMEDIATE")
            with reader.database.transaction(read_only=True, segment_access="read"):
                # A read of one snapshot leaves the writers of other stores free.
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
        finally:
            other.close()


# Fixes: 3d649e13d
@settings(max_examples=5, deadline=None)
@given(st.text(min_size=1, max_size=40))
@example("B")
def test_a_sqlite_read_whose_segment_a_cleanup_deletes_reads_the_new_content(text) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        monkeypatch.setattr(compaction, "UNUSED_SEGMENT_SECONDS", -1)
        task_files = LocalTaskFileStore(tmp_path / "task-files")
        segments = LocalSegmentStore(tmp_path / "segments")
        with (
            closing(task_files),
            closing(SQLiteDataStore(tmp_path / "data", task_files, segments)) as store,
            closing(SQLiteDataStore(tmp_path / "data", task_files, LocalSegmentStore(tmp_path / "segments"))) as other,
        ):
            store.create("acme", [trajectory("t", "old-" + text)])
            read = segments.read

            def read_after_cleanup(partition, lines):
                # Replace the item and reclaim its old segment after lookup but before opening the file.
                monkeypatch.setattr(segments, "read", read)
                other.replace_trajectory("acme", "t", trajectory("t", text).content)
                assert other.segment_compaction.delete_unused_segments() == 1
                return read(partition, lines)

            for read_item in (
                lambda: store.read("acme", "t"),
                lambda: store.query("acme", ItemFilter())[0],
            ):
                other.replace_trajectory("acme", "t", trajectory("t", "old-" + text).content)
                other.segment_compaction.delete_unused_segments()
                monkeypatch.setattr(segments, "read", read_after_cleanup)
                assert read_item().content == trajectory("t", text).content
            # A segment that a row still names is lost, not moved.
            for path in segment_files(tmp_path):
                path.unlink()
            with pytest.raises(SegmentNotFoundError):
                store.read("acme", "t")


def test_record_archive_keeps_links_and_versions_across_restart(open_store, tmp_path):
    first, second, third = calls(1, 2, 3)
    with closing(open_store()) as store:
        store.create("acme", [first, second])
        original = store.query("acme", ItemFilter())
        store.record_retention.use_segment_archive()
        assert store.record_retention.prune(1 << 20) == 0
        assert not segment_files(tmp_path)
        assert store.record_retention.prune(0) == 0
        assert waiting_rows(store) == (0, 0)
        assert store.record_retention.loss("acme", "coding").record_count == 0
        files = segment_files(tmp_path)
        assert sum(len(path.read_text().splitlines()) for path in files) == 4
        assert store.record_retention.prune(0) == 0
        assert segment_files(tmp_path) == files
    with closing(open_store()) as store:
        assert store.query("acme", ItemFilter()) == original
        store.create("acme", [third])
        assert store.record_links("acme", [third.item_id])[third.item_id].parent == second.item_id
        assert store.read("acme", third.item_id).content == third.content
        assert store.delete("acme", second.item_id)
        assert store.read("acme", second.item_id) is None
        store.deleted_items.restore("acme", [second.item_id])
        assert store.read("acme", second.item_id) == original[1]


def test_record_archive_retries_failed_publication_without_loss(open_store, monkeypatch):
    with closing(open_store()) as store:
        store.record_retention.use_segment_archive()
        store.create("acme", calls(1, 2))
        original = store.query("acme", ItemFilter())

        def fail(*args, **kwargs):
            raise OSError("unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(store.database.segments, "check_readable", fail)
            with pytest.raises(OSError, match="unavailable"):
                store.record_retention.prune(0)
        assert store.query("acme", ItemFilter()) == original
        assert store.record_retention.loss("acme", "coding").record_count == 0
        assert store.record_retention.prune(0) == 0
        assert waiting_rows(store) == (0, 0)
        assert store.query("acme", ItemFilter()) == original


def test_record_archive_without_segments_never_falls_back_to_deletion(open_store):
    with closing(open_store(segments=False)) as store:
        store.record_retention.use_segment_archive()
        store.create("acme", calls(1))
        assert store.record_retention.prune(1 << 20) == 0
        with pytest.raises(RuntimeError, match="segment store"):
            store.record_retention.prune(0)
        assert store.read("acme", "coding/call-1") is not None


def test_record_archive_does_not_publish_over_a_concurrent_delete(open_store, monkeypatch):
    with closing(open_store()) as store:
        store.record_retention.use_segment_archive()
        first, second = calls(1, 2)
        store.create("acme", [first, second])
        write = store.database.segments.write

        def delete_during_upload(partition, segment_id, data):
            monkeypatch.setattr(store.database.segments, "write", write)
            assert store.delete("acme", second.item_id)
            assert store.deleted_items.purge("acme", second.item_id)
            write(partition, segment_id, data)

        monkeypatch.setattr(store.database.segments, "write", delete_during_upload)
        assert store.record_retention.prune(0) == 0
        assert store.read("acme", second.item_id) is None
        assert store.read("acme", first.item_id).content == first.content
        assert store.record_retention.loss("acme", "coding").record_count == 0
