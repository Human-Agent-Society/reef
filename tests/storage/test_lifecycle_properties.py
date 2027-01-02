"""Persistence and cleanup across restarts, interrupted operations and resource failures."""

import json
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import MetaData, func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError
from sqlalchemy.schema import CreateIndex

from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.records_types import RecordLoss
from reef.protocol.base import canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.deleted_items import ItemLifecycle
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.segments import LocalSegmentStore, SegmentNotFoundError, SegmentPartition
from reef.storage.scenario.evaluations import EvaluationStart
from reef.storage.scenario.observer import CommitObserver, close_observers
from reef.storage.scenario.record_items import record_item
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.coordination.schema import coordination_tables
from reef.storage.sql.data import compaction, writes
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage
from reef.storage.sql.setup import enable_wal, postgres_url


# Fixes: 964287bed
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 2), st.lists(st.booleans(), min_size=1, max_size=5))
def test_resuming_an_archive_keeps_the_last_transaction_with_its_database(stop_after, changes):
    """Keep another connection open so the last write is still in the WAL at interruption."""
    with TemporaryDirectory() as root, closing(SQLiteScenarioStorage(Path(root))) as store:
        paths = store.state_paths("math")
        move = shutil.move

        def interrupted(source, target):
            if source == str(paths[stop_after]):
                raise OSError("interrupted")
            return move(source, target)

        with closing(SQLiteScenarioDatabase(paths[0])) as writer:
            for i, serves in enumerate(changes):
                last = ScenarioSettings(owner=f"owner-{i}", serves=serves)
                writer.write_settings(last)
            with patch.object(shutil, "move", interrupted), pytest.raises(OSError, match="interrupted"):
                store.archive("math")
            moved = store.archive("math")
            folder = Path(moved[0]).parent
            assert all((folder / path.name).exists() for path in paths)
            assert store.archive("math") == ()
        with closing(SQLiteScenarioDatabase(folder / paths[0].name, create=False)) as archived:
            assert archived.read_settings() == last


# Fixes: 44970c807
@settings(deadline=None)
@given(
    st.sampled_from(["sqlite.create_engine", "sqlite.upgrade_schema", "store.JobDirectories"]),
    st.sampled_from([OSError, RuntimeError, SystemExit]),
)
def test_failed_sqlite_open_cleans_up_its_private_job_directory(stage, error):
    with TemporaryDirectory() as root, closing(LocalTaskFileStore()) as files:
        with (
            patch("tempfile.tempdir", root),
            patch(f"reef.storage.sql.data.{stage}", side_effect=error("failed")),
            pytest.raises(error, match="failed"),
        ):
            SQLiteDataStore(None, files)
        assert not list(Path(root).glob("reef-job-directories-*"))


# Fixes: ad7cbd351
@given(st.lists(st.booleans(), min_size=1, max_size=10))
def test_interrupting_observers_never_prevent_later_closes(interrupts):
    closed = []

    class Observer(CommitObserver):
        def __init__(self, position):
            self.position = position

        def close(self):
            closed.append(self.position)
            if interrupts[self.position]:
                raise SystemExit(self.position)

    observers = [Observer(i) for i in range(len(interrupts))]
    if any(interrupts):
        with pytest.raises(SystemExit) as error:
            close_observers(observers)
        assert error.value.code == interrupts.index(True)
    else:
        close_observers(observers)
    assert closed == list(range(len(interrupts)))


# Fixes: 8fab49094
@given(st.lists(st.sampled_from(["locked", "busy", "delete", "truncate"]), max_size=8))
def test_open_retries_busy_and_unchanged_journal_modes_until_wal(contention):
    """SQLite can report a competing opener either by error or by returning the previous journal mode."""
    replies = [
        (
            OperationalError("switch", None, Exception(mode))
            if mode in ("locked", "busy")
            else Mock(fetchone=lambda mode=mode: (mode,))
        )
        for mode in contention
    ]
    connection = Mock()
    connection.exec_driver_sql.side_effect = [*replies, Mock(fetchone=lambda: ("wal",))]
    enable_wal(connection, "db", timeout_seconds=30, retry_seconds=0)
    assert connection.exec_driver_sql.call_count == len(contention) + 1


# Fixes: c15678499
@given(
    st.dictionaries(
        st.sampled_from(
            [
                "connect_timeout",
                "keepalives",
                "keepalives_idle",
                "keepalives_interval",
                "keepalives_count",
                "tcp_user_timeout",
            ]
        ),
        st.integers(1, 30).map(str),
    )
)
def test_postgres_timeouts_fill_only_the_parameters_missing_from_the_url(overrides):
    query = "&".join(f"{key}={value}" for key, value in overrides.items())
    url = postgres_url(f"postgresql://localhost/db?{query}")
    expected = {
        "connect_timeout": "10",
        "keepalives": "1",
        "keepalives_idle": "30",
        "keepalives_interval": "10",
        "keepalives_count": "3",
        "tcp_user_timeout": "60000",
    }
    assert url.query == {**expected, **overrides}


# Fixes: 5c6368f5e
@settings(max_examples=12, deadline=None)
@given(st.lists(st.integers(0, 8), max_size=12))
@example([2, 0, 0, 3, 1])
def test_evaluation_start_ids_ignore_duplicate_or_unknown_evaluations(numbers):
    with closing(SQLiteScenarioDatabase()) as db:
        evaluations = db.evaluation_store()
        request = ArtifactEvaluationRequest("r", "weights", harness={"name": "terminus-2"})
        for i in range(3):
            start = EvaluationStart(f"start-{i}", "0" * 64, "{}")
            evaluations.create(
                evaluation_id=f"e{i}", owner="worker", request=request, created_at=float(i), start=start
            )
        assert evaluations.start_ids([f"e{i}" for i in numbers]) == {f"e{i}": f"start-{i}" for i in numbers if i < 3}


# Fixes: e557fee55
@settings(max_examples=10, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=6))
def test_one_missing_segment_prevents_publication_even_while_the_catalog_entry_survives(reclaimed):
    with TemporaryDirectory() as root, closing(LocalTaskFileStore()) as files:
        segments = LocalSegmentStore(Path(root))
        with closing(SQLiteDataStore(None, files, segments)) as store:
            partition = SegmentPartition(segments, "owner")
            ids = [store.database.write_segment(partition, ["{}"])[0].segment_id for _ in reclaimed]
            for segment_id, gone in zip(ids, reclaimed, strict=True):
                if gone:
                    segments.delete("owner", segment_id)
            with store.database.transaction() as connection:
                if any(reclaimed):
                    with pytest.raises(SegmentNotFoundError):
                        store.database.check_segments(connection, "owner", ids)
                else:
                    store.database.check_segments(connection, "owner", ids)


# Fixes: 4b33acbfa
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 8), st.text(max_size=30))
@example(1, "海")
@example(3, "🌊é")
def test_individual_items_wait_for_a_full_utf8_segment_then_move_together(count, message):
    content = {"schema_version": "ATIF-v1.7", "agent": {}, "steps": [{"source": "user", "message": message}]}
    # Compaction preserves input order because templates render tool arguments in that order.
    wire = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    size = len(wire)
    with TemporaryDirectory() as root, closing(LocalTaskFileStore()) as files:
        segments = LocalSegmentStore(Path(root))
        with (
            closing(SQLiteDataStore(None, files, segments)) as store,
            patch.object(writes, "CREATE_SEGMENT_BYTES", 2 * size),
            patch.object(compaction, "PACK_BYTES", count * size),
        ):
            for i in range(count):
                assert not list(Path(root).glob("*/*.jsonl"))
                store.create("owner", [NewItem(f"t{i}", content, {"kind": "trajectory"})])
                store.maintain()
            (segment,) = Path(root).glob("*/*.jsonl")
            assert segment.read_bytes() == (wire + b"\n") * count
            assert all(store.read("owner", f"t{i}").content == content for i in range(count))


# Fixes: 09114bf0f
@settings(max_examples=12, deadline=None)
@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", max_size=62))
@example("s" * 62)
def test_postgres_coordination_indexes_have_unique_short_names(suffix):
    """Compile PostgreSQL DDL offline for schemas of different lengths."""

    metadata = MetaData(schema="s" + suffix)
    coordination_tables(metadata, sqlite=False)
    dialect = postgresql.dialect()
    names = []
    for table in metadata.sorted_tables:
        for index in table.indexes:
            ddl = str(CreateIndex(index).compile(dialect=dialect))
            name = ddl.split(" INDEX ", 1)[1].split()[0].strip('"')
            assert name == index.name  # The dialect must never truncate a generated name.
            assert 0 < len(name.encode()) <= 63
            names.append(name)
    assert names and len(names) == len(set(names))


@settings(max_examples=8, deadline=None)
@given(st.text(alphabet="abc海🦀é", min_size=1, max_size=15), st.booleans())
@example("海", False)
@example("海", True)
def test_retention_and_archive_charge_the_same_utf8_bytes_as_the_writer(message, archive):
    item = record_item(AgentRecord("a", "math", RequestType.REPORT, {"note": message}, 1.0))
    size = len(canonical_json(item.content).encode("utf-8"))
    with (
        TemporaryDirectory() as root,
        closing(LocalTaskFileStore()) as files,
        closing(SQLiteDataStore(None, files, LocalSegmentStore(Path(root)))) as store,
    ):
        store.create("owner", [item])
        retention = store.record_retention
        if archive:
            retention.use_segment_archive()
        assert retention.prune(size) == 0
        assert not list(Path(root).glob("*/*.jsonl"))
        assert retention.prune(size - 1) == (0 if archive else 1)
        if archive:
            assert len(list(Path(root).glob("*/*.jsonl"))) == 1
            assert store.read("owner", item.item_id).content == item.content
        else:
            assert store.read("owner", item.item_id) is None
            assert retention.loss("owner", "math").body_bytes == size


@settings(max_examples=14, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=6), st.sampled_from(["a", "海", "🦀"]))
@example([True], "a")
@example([False, True, False], "海")
def test_pruning_charges_only_the_scanned_records_and_preserves_reused_ids(replace, character):
    def report(index, note):
        return record_item(AgentRecord(str(index), "math", RequestType.REPORT, {"note": note}, 1.0))

    def size(item):
        return len(canonical_json(item.content).encode("utf-8"))

    replacements = [report(i, character) for i, changed in enumerate(replace) if changed]
    cap = sum(map(size, replacements))
    # Each original exceeds the whole cap so the scan chooses all of them in one page.
    originals = [report(i, character * (cap + 1)) for i in range(len(replace))]
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as store:
        inserted = store.create("owner", originals)
        retention = store.record_retention
        evict = retention.evict_records

        def interleave(owner, rows):
            for replacement in replacements:
                assert store.delete(owner, replacement.item_id)
                store.create(owner, [replacement])
            return evict(owner, rows)

        removed = [i for i, changed in enumerate(replace) if not changed]
        with patch.object(retention, "evict_records", interleave):
            assert retention.prune(cap) == len(removed)
        for item in replacements:
            assert store.read("owner", item.item_id).content == item.content
        for i in removed:
            assert store.read("owner", originals[i].item_id) is None
        assert retention.prune(cap) == 0
        sequences = [inserted[i].sequence for i in removed]
        assert retention.loss("owner", "math") == RecordLoss(
            len(removed),
            sum(size(originals[i]) for i in removed),
            min(sequences, default=0),
            max(sequences, default=0),
        )


def make_inference_record(item_id: str, content: str) -> NewItem:
    return record_item(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.INFERENCE,
            payload={
                "model": "m",
                "messages": [{"role": "user", "content": content}],
                "tools": [],
                "temperature": 0.5,
                "response": {"choices": [{"message": {"role": "assistant", "content": item_id}}]},
            },
            agent_record_id=item_id,
            created_at=123.0,
        )
    )


def make_parent_and_children(count: int, filler: str) -> tuple[NewItem, list[NewItem]]:
    parent = make_inference_record("parent", filler)
    prefix = [*parent.content["payload"]["messages"], parent.content["payload"]["response"]["choices"][0]["message"]]
    children = [
        record_item(
            AgentRecord.create(
                scenario="math",
                request_type=RequestType.INFERENCE,
                payload={
                    "model": "m",
                    "messages": [*prefix, {"role": "user", "content": f"child-{index}"}],
                    "tools": [],
                    "temperature": 0.5,
                    "response": {"choices": [{"message": {"role": "assistant", "content": f"reply-{index}"}}]},
                },
                agent_record_id=f"child-{index}",
                created_at=123.0,
            )
        )
        for index in range(count)
    ]
    return parent, children


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    action=st.sampled_from(["purge_cascaded", "restore_sole", "restore_shared"]),
    extra_live=st.integers(1, 3),
    external_sqlite=st.booleans(),
)
@example(action="purge_cascaded", extra_live=1, external_sqlite=False)
@example(action="purge_cascaded", extra_live=1, external_sqlite=True)
@example(action="restore_sole", extra_live=1, external_sqlite=False)
@example(action="restore_shared", extra_live=1, external_sqlite=False)
def test_pruning_compensates_for_concurrent_restore_or_purge_and_preserves_the_newest_record(
    action, extra_live, external_sqlite
):
    from reef.storage.sql.data import retention as retention_module

    class Policy(ItemLifecycle):
        def __init__(self, target_store):
            self.target_store = target_store

        def archive(self, owner, item_ids):
            return self.target_store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    with (
        TemporaryDirectory() as root,
        pytest.MonkeyPatch.context() as patcher,
        closing(LocalTaskFileStore(Path(root) / "tasks")) as files,
    ):
        patcher.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)
        data_dir = Path(root) / "data" if external_sqlite else None
        with closing(SQLiteDataStore(data_dir, files)) as store:
            peer_ctx = closing(SQLiteDataStore(data_dir, files)) if external_sqlite else closing(store)
            with peer_ctx as actor:
                store.deleted_items.lifecycle = Policy(store)
                extras = [make_inference_record(f"extra-{i}", "e" * 500) for i in range(extra_live)]
                survivor = make_inference_record("survivor", "s" * 100)
                if action == "purge_cascaded":
                    parent, (child_inactive, child_live) = make_parent_and_children(2, "p" * 4000)
                    store.create("acme", [parent, child_inactive, *extras, child_live, survivor])
                    store.deleted_items.lifecycle.archive("acme", [child_inactive.item_id])

                    def mutate():
                        actor.deleted_items.purge("acme", child_inactive.item_id)

                elif action == "restore_sole":
                    restored = make_inference_record("restored", "r" * 4000)
                    store.create("acme", [restored, *extras, survivor])
                    store.deleted_items.lifecycle.archive("acme", [restored.item_id])

                    def mutate():
                        actor.deleted_items.restore("acme", [restored.item_id])

                else:
                    parent, (child_inactive,) = make_parent_and_children(1, "p" * 4000)
                    store.create("acme", [parent, child_inactive, *extras, survivor])
                    store.deleted_items.lifecycle.archive("acme", [parent.item_id, child_inactive.item_id])

                    def mutate():
                        actor.deleted_items.restore("acme", [child_inactive.item_id])

                with store.database.transaction(read_only=True) as connection:
                    items, nodes = store.database.items_table, store.database.nodes_table
                    survivor_bytes = int(
                        connection.execute(
                            select(func.length(items.c.content_json) + nodes.c.body_bytes)
                            .join(nodes, nodes.c.node_sequence == items.c.sequence)
                            .where(items.c.item_id == survivor.item_id)
                        ).scalar_one()
                    )

                original_evict = store.record_retention.evict_records
                mutated = False

                def evict_then_mutate(owner, rows):
                    nonlocal mutated
                    result = original_evict(owner, rows)
                    if not mutated:
                        mutated = True
                        mutate()
                    return result

                patcher.setattr(store.record_retention, "evict_records", evict_then_mutate)
                store.record_retention.prune(survivor_bytes)
                assert mutated is True
                inactive_bytes, _, _ = store.record_retention.deleted_node_bytes()
                assert store.record_retention.held_bytes() - inactive_bytes <= survivor_bytes
                assert store.record_retention.prune(survivor_bytes) == 0
                assert store.read("acme", survivor.item_id) is not None
                assert actor.read("acme", survivor.item_id) is not None
                assert actor.record_retention.prune(survivor_bytes) == 0
                assert actor.record_retention.held_bytes() == store.record_retention.held_bytes()

                # Switch writers. A later page must retire the first survivor exactly once.
                actor.deleted_items.lifecycle = Policy(actor)
                latest = make_inference_record("latest", "l" * 50)
                actor.create("acme", [latest])
                assert actor.record_retention.prune(survivor_bytes) == 1
                assert store.read("acme", survivor.item_id) is None
                assert store.read("acme", latest.item_id) is not None
                assert store.record_retention.prune(survivor_bytes) == 0
