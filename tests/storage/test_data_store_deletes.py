"""Deleted items of a data store: reads, restores, purges and archived scenarios."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
import sqlalchemy
import sqlalchemy.event
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.protocol.base import canonical_json
from reef.storage.data import store as data_module
from reef.storage.data.item_kinds import (
    task_partition,
)
from reef.storage.data.items import (
    DeletedItem,
    ItemConflictError,
    ItemNotFoundError,
    NewItem,
    ScenarioArchivedError,
    StoredItem,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.record_items import (
    record_item,
)
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.data.trajectory_nodes import TrajectoryNodes
from reef.storage.sql.tables import IN_LIST_SIZE
from tests.support.conversations import calls, conversation
from tests.support.data_store import (
    assert_sqlite_writer_excluded,
    inference_record,
    last_use_sequence,
    node_counts,
    trajectory,
    uses_of,
)


def test_a_deleted_item_leaves_every_read_until_a_restore_brings_it_back(store):
    store.create("acme", [trajectory("t0")])
    (kept,) = store.create(
        "acme", [trajectory("t1", "one", trajectory_sets=["week-1"], scenarios={"coding": "train"})]
    )
    store.holds.hold("acme", "review", "trajectory_set", "week-1", "train")
    last_use = last_use_sequence(store, "coding")
    started = time.time()

    assert store.delete("acme", "t1") is True
    assert store.read("acme", "t1") is None
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t0"]
    assert store.sets("acme", "trajectory_set") == ()
    assert uses_of(store, "coding", kind="trajectory") == uses_of(store, "review", kind="trajectory") == []
    assert store.delete("acme", "t1") is False
    (deleted,) = store.deleted_items.page("acme")
    assert deleted.item == replace(kept, inserted=False)
    assert started <= deleted.deleted_at <= time.time()
    assert store.deleted_items.read("acme", ["t1", "t0", "t1"]) == (deleted,)
    assert store.deleted_items.page("globex") == ()

    (restored,) = store.deleted_items.restore("acme", ["t1"])
    assert restored == replace(kept, inserted=False)
    assert store.read("acme", "t1").content["steps"][0]["message"] == "one"
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t0", "t1"]
    assert [group.name for group in store.sets("acme", "trajectory_set")] == ["week-1"]
    # Each use comes back with a new sequence, so a trainer reads the item again.
    assert uses_of(store, "coding", after=last_use, kind="trajectory") == [("t1", "train", None)]
    assert uses_of(store, "review", kind="trajectory") == [("t1", "train", "week-1")]
    assert store.deleted_items.page("acme") == ()


def test_a_delete_of_several_items_is_all_or_none_and_a_restore_brings_them_back(store):
    kept = store.create(
        "acme",
        [
            trajectory("t1", "one", trajectory_sets=["week-1"], scenarios={"coding": "train"}),
            trajectory("t2", "two", trajectory_sets=["week-1"]),
            trajectory("t3", "three"),
        ],
    )
    store.holds.hold("acme", "review", "trajectory_set", "week-1", "train")
    with pytest.raises(ItemNotFoundError, match="'gone'"):
        store.delete_many("acme", ["t1", "gone"])
    with pytest.raises(ItemNotFoundError):
        store.delete_many("globex", ["t1"])
    assert store.deleted_items.page("acme") == ()

    deleted = store.delete_many("acme", ["t2", "t1", "t2"])
    assert deleted == (replace(kept[1], inserted=False), replace(kept[0], inserted=False))
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t3"]
    assert store.sets("acme", "trajectory_set") == ()
    assert uses_of(store, "coding", kind="trajectory") == uses_of(store, "review", kind="trajectory") == []
    assert [found.item.item_id for found in store.deleted_items.page("acme")] == ["t2", "t1"]

    store.deleted_items.restore("acme", ["t1", "t2"])
    assert store.read("acme", "t1").content["steps"][0]["message"] == "one"
    assert uses_of(store, "coding", kind="trajectory") == [("t1", "train", None)]
    assert sorted(uses_of(store, "review", kind="trajectory")) == [
        ("t1", "train", "week-1"),
        ("t2", "train", "week-1"),
    ]


def test_a_delete_of_more_items_than_one_statement_takes_deletes_each(store):
    ids = [f"t{index}" for index in range(IN_LIST_SIZE + 1)]
    store.create("acme", [trajectory(item_id) for item_id in ids])
    assert len(store.delete_many("acme", ids)) == len(ids)
    assert store.query("acme", ItemFilter()) == ()
    assert len(store.deleted_items.read("acme", ids)) == len(ids)


def test_a_restore_is_all_or_none_and_refuses_an_id_without_a_deleted_item_or_with_a_stored_item(store):
    store.create("acme", [trajectory("t1", "one"), trajectory("t2", "two")])
    store.delete("acme", "t1")
    store.delete("acme", "t2")
    with pytest.raises(ItemNotFoundError, match="no deleted item 'gone'"):
        store.deleted_items.restore("acme", ["t1", "gone"])
    with pytest.raises(ItemNotFoundError):
        store.deleted_items.restore("globex", ["t1"])
    # A create can use the ID of a deleted item, and the deleted item cannot come back then.
    store.create("acme", [trajectory("t2", "new")])
    with pytest.raises(ItemConflictError, match="'t2'"):
        store.deleted_items.restore("acme", ["t1", "t2"])
    assert store.read("acme", "t1") is None
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme")] == ["t2", "t1"]
    # A second delete of an ID keeps only the newer deleted item.
    store.delete("acme", "t2")
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme")] == ["t2", "t1"]
    store.deleted_items.restore("acme", ["t2"])
    assert store.read("acme", "t2").content["steps"][0]["message"] == "new"


def test_deleted_items_page_newest_first_by_kind(store):
    (made,) = calls(1)
    store.create("acme", [trajectory("t1"), made, trajectory("t2"), trajectory("t3")])
    for item_id in ("t2", made.item_id, "t1", "t3"):
        store.delete("acme", item_id)
    listed = store.deleted_items.page("acme")
    assert [deleted.item.item_id for deleted in listed] == ["t3", "t2", made.item_id, "t1"]
    assert all(isinstance(deleted, DeletedItem) and deleted.item.content is None for deleted in listed)
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme", kind="record")] == [made.item_id]
    page = store.deleted_items.page("acme", kind="trajectory", limit=2)
    assert [deleted.item.item_id for deleted in page] == ["t3", "t2"]
    after = store.deleted_items.page("acme", kind="trajectory", before=page[-1].item.sequence)
    assert [deleted.item.item_id for deleted in after] == ["t1"]
    for arguments in ({"kind": "note"}, {"before": 0}, {"limit": 0}, {"limit": 1001}):
        with pytest.raises(ValueError):
            store.deleted_items.page("acme", **arguments)


def test_maintain_deletes_the_files_of_a_purged_task(store, tmp_path, monkeypatch):
    """A purged task's files go with it, once no live or deleted item names the digest."""
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    task = tmp_path / "fix-bug"
    task.mkdir()
    (task / "instruction.md").write_text("Fix the bug.\n")
    (item,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
    assert store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")
    store.delete("acme", "fix-bug")
    # A deleted item can come back, so its files stay until the purge.
    store.maintain()
    assert store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")
    assert store.deleted_items.purge("acme", "fix-bug")
    store.maintain()
    assert not store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")


def test_maintain_keeps_the_files_of_a_digest_a_live_item_still_uses(store, tmp_path, monkeypatch):
    """A deleted item and a live item with the same ID and files share one digest; purging the deleted one
    keeps the files for the live item."""
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    task = tmp_path / "fix-bug"
    task.mkdir()
    (task / "instruction.md").write_text("Fix the bug.\n")
    (first,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
    store.delete("acme", "fix-bug")
    (second,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
    assert second.digest == first.digest
    assert store.deleted_items.purge("acme", "fix-bug")
    store.maintain()
    assert store.task_files.contains(task_partition("acme"), second.digest, "fix-bug")
    assert store.task_path(store.read("acme", "fix-bug")).is_dir()


def test_maintain_deletes_the_files_of_a_replaced_task(store, tmp_path, monkeypatch):
    """A replacement leaves the old digest unused; maintain removes it, and keeps the new one."""
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    first = tmp_path / "fix-bug"
    first.mkdir()
    (first / "instruction.md").write_text("Fix the bug.\n")
    (item,) = store.create("acme", [NewItem("fix-bug", first, {"kind": "task"})])
    second = tmp_path / "other" / "fix-bug"
    second.mkdir(parents=True)
    (second / "instruction.md").write_text("Fix the bug, properly.\n")
    replaced = store.replace_task("acme", "fix-bug", second)
    assert replaced.digest != item.digest
    store.maintain()
    assert not store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")
    assert store.task_files.contains(task_partition("acme"), replaced.digest, "fix-bug")


def test_a_purge_ends_a_deleted_item_and_maintain_purges_the_old_ones(store, monkeypatch):
    store.create("acme", [trajectory("t1"), trajectory("t2"), trajectory("t3")])
    for item_id in ("t1", "t2", "t3"):
        store.delete("acme", item_id)
    assert store.deleted_items.purge("acme", "t1") is True
    assert store.deleted_items.purge("acme", "t1") is False
    assert store.deleted_items.purge("globex", "t2") is False
    with pytest.raises(ItemNotFoundError):
        store.deleted_items.restore("acme", ["t1"])
    assert store.deleted_items.purge_before(time.time() - 3600) == 0
    store.maintain()
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme")] == ["t3", "t2"]
    monkeypatch.setattr(data_module, "DELETED_ITEM_TTL_SECONDS", -1.0)
    store.maintain()
    assert store.deleted_items.page("acme") == ()


@pytest.mark.parametrize("scenario", ["coding", "数学"])
def test_the_archive_of_a_scenario_removes_it_from_deleted_items(store, scenario):
    store.create("acme", [trajectory("t1", scenarios={scenario: "train", "review": "train"})])
    store.delete("acme", "t1")
    assert store.delete_scenario("acme", scenario) == 0
    (deleted,) = store.deleted_items.page("acme")
    assert deleted.item.scenarios == {"review": "train"}
    store.deleted_items.restore("acme", ["t1"])
    assert uses_of(store, scenario, kind="trajectory") == []
    assert uses_of(store, "review", kind="trajectory") == [("t1", "train", None)]


def test_a_deleted_item_is_checked_at_construction():
    item = StoredItem(1, "acme", "t1", {"kind": "trajectory"}, "d" * 64)
    assert DeletedItem(item, 2.5).deleted_at == 2.5
    for deleted_at in (True, "1", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="deleted_at"):
            DeletedItem(item, deleted_at)
    with pytest.raises(ValueError, match="without its content"):
        DeletedItem(replace(item, content={}), 1.0)


def test_a_write_of_an_ended_generation_stores_nothing(store):
    generation = store.scenario_generation("acme", "coding")
    assert store.scenario_generation("acme", "coding") == generation
    assert store.scenario_generation("globex", "coding") != generation
    first, second = calls(1, 2)
    assert store.create("acme", [first], generation=generation)[0].inserted
    with pytest.raises(ScenarioArchivedError, match="no longer current"):
        store.create("acme", [second], generation="other")

    store.delete_scenario("acme", "coding")
    with pytest.raises(ScenarioArchivedError):
        store.create("acme", [second], generation=generation)
    assert store.read("acme", second.item_id) is None
    renewed = store.scenario_generation("acme", "coding")
    assert renewed != generation
    assert store.create("acme", [second], generation=renewed)[0].inserted

    review = record_item(conversation("other", 1, scenario="review"))
    for items in ([trajectory("t1")], [first, review]):
        with pytest.raises(ValueError, match="one origin scenario"):
            store.create("acme", items, generation=renewed)


def test_archiving_a_scenario_never_moves_an_owners_task_files(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(SQLiteDataStore(None, task_files)) as store:
        task = tmp_path / "fix-bug"
        task.mkdir()
        (task / "instruction.md").write_text("Fix the bug.\n")
        (item,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
        # Scenarios named after the owner, or after its partition without the separator, have other partitions.
        for scenario in ("acme", "data-acme", "data:acme", "data-owner:acme"):
            task_files.archive(scenario)
        assert (store.task_path(item) / "instruction.md").read_text() == "Fix the bug.\n"


def test_restore_returns_locked_reread_metadata_revision(store, monkeypatch):
    store.create("acme", [trajectory("t1", note="same")])
    assert store.delete("acme", "t1")
    original_deleted_rows = store.deleted_items.deleted_rows
    lock_calls: list[bool] = []

    def deleted_rows_with_concurrent_revision_bump(connection, owner, item_ids, *, lock=False):
        lock_calls.append(lock)
        if lock:
            deleted = store.database.deleted_table
            connection.execute(
                sqlalchemy.update(deleted)
                .where(deleted.c.owner == owner, deleted.c.item_id == "t1")
                .values(metadata_revision=3)
            )
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    monkeypatch.setattr(store.deleted_items, "deleted_rows", deleted_rows_with_concurrent_revision_bump)
    (restored,) = store.deleted_items.restore("acme", ["t1"])
    monkeypatch.undo()
    assert lock_calls == [False, True]
    assert restored.metadata_revision == 3
    assert store.read("acme", "t1").metadata_revision == 3
    (updated,) = store.update("acme", ["t1"], {"note": "after"}, expected_revisions={"t1": restored.metadata_revision})
    assert updated.metadata_revision == 4


def test_purge_locks_deleted_rows_after_scenarios_and_counts_locked_rows(store, monkeypatch):
    first, second = calls(1, 2)
    store.create("acme", [first, second, trajectory("t1", scenarios={"s1": "train"})])
    created = {item_id: store.read("acme", item_id) for item_id in (first.item_id, second.item_id, "t1")}
    for item_id in (first.item_id, second.item_id, "t1"):
        assert store.delete("acme", item_id)

    original_lock_scenarios = store.deleted_items.database.lock_scenarios
    original_deleted_rows = store.deleted_items.deleted_rows
    original_release = TrajectoryNodes.release
    events: list[tuple] = []
    released_sequences: list[list[int]] = []
    vanish_ids: set[str] = set()
    simulating_vanish = False

    def record_lock_scenarios(connection, owner, scenarios, *, shared=(), **options):
        events.append(("lock_scenarios", sorted(scenarios)))
        return original_lock_scenarios(connection, owner, scenarios, shared=shared, **options)

    def record_deleted_rows(connection, owner, item_ids, *, lock=False):
        nonlocal simulating_vanish
        events.append(("deleted_rows", lock, sorted(item_ids)))
        if lock and vanish_ids:
            deleted = store.database.deleted_table
            simulating_vanish = True
            try:
                connection.execute(
                    sqlalchemy.delete(deleted).where(deleted.c.owner == owner, deleted.c.item_id.in_(vanish_ids))
                )
            finally:
                simulating_vanish = False
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    def record_release(self, connection, node_sequences):
        released_sequences.append(list(node_sequences))
        return original_release(self, connection, node_sequences)

    def record_delete(conn, cursor, statement, parameters, context, executemany):
        if (
            not simulating_vanish
            and statement.lstrip().upper().startswith("DELETE ")
            and "data_deleted_item" in statement
        ):
            events.append(("delete",))

    monkeypatch.setattr(store.deleted_items.database, "lock_scenarios", record_lock_scenarios)
    monkeypatch.setattr(store.deleted_items, "deleted_rows", record_deleted_rows)
    monkeypatch.setattr(TrajectoryNodes, "release", record_release)
    sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", record_delete)
    try:
        # purge_before locks scenarios, then locks deleted rows, deletes only locked rows, and returns locked count.
        vanish_ids.add(second.item_id)
        purged = store.deleted_items.purge_before(time.time() + 60)
        assert purged == 2
        assert events == [
            ("deleted_rows", False, sorted((first.item_id, second.item_id, "t1"))),
            ("lock_scenarios", ["coding", "s1"]),
            ("deleted_rows", True, sorted((first.item_id, second.item_id, "t1"))),
            ("delete",),
        ]
        assert released_sequences == [[created[first.item_id].sequence]]
        assert store.deleted_items.page("acme") == ()

        # purge also acquires scenarios then locks the row, and returns False if the row vanished before the lock.
        store.create("acme", [trajectory("gone", scenarios={"s1": "train"})])
        assert store.delete("acme", "gone")
        events.clear()
        released_sequences.clear()
        vanish_ids.clear()
        vanish_ids.add("gone")
        assert store.deleted_items.purge("acme", "gone") is False
        assert events == [
            ("deleted_rows", False, ["gone"]),
            ("lock_scenarios", ["s1"]),
            ("deleted_rows", True, ["gone"]),
        ]
        assert released_sequences == []
    finally:
        sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", record_delete)


def test_purge_before_keeps_row_restored_and_redeleted_before_locked_reread(store, monkeypatch):
    (first,) = calls(1)
    store.create("acme", [first])
    assert store.delete("acme", first.item_id)
    cutoff = time.time() - 10.0
    deleted = store.database.deleted_table
    with store.database.transaction() as connection:
        connection.execute(
            sqlalchemy.update(deleted)
            .where(deleted.c.owner == "acme", deleted.c.item_id == first.item_id)
            .values(deleted_at=cutoff - 60.0)
        )
    original_row = store.deleted_items.read("acme", [first.item_id])[0]
    original_deleted_rows = store.deleted_items.deleted_rows
    original_release = TrajectoryNodes.release
    released_sequences: list[list[int]] = []
    next_deleted_at: list[float] = []

    def redelete_before_lock(connection, owner, item_ids, *, lock=False):
        if lock and next_deleted_at:
            connection.execute(
                sqlalchemy.update(deleted)
                .where(deleted.c.owner == owner, deleted.c.item_id == first.item_id)
                .values(deleted_at=next_deleted_at.pop())
            )
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    def record_release(self, connection, node_sequences):
        released_sequences.append(list(node_sequences))
        return original_release(self, connection, node_sequences)

    monkeypatch.setattr(store.deleted_items, "deleted_rows", redelete_before_lock)
    monkeypatch.setattr(TrajectoryNodes, "release", record_release)

    # Same sequence re-deleted after the cutoff: retention keeps it and releases nothing.
    newer_after_cutoff = cutoff + 60.0
    next_deleted_at.append(newer_after_cutoff)
    assert store.deleted_items.purge_before(cutoff) == 0
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == original_row.item.sequence
    assert kept.deleted_at == newer_after_cutoff
    assert released_sequences == []

    # Same sequence re-deleted with a newer timestamp still below the cutoff: deleted_at mismatch skips it.
    with store.database.transaction() as connection:
        connection.execute(
            sqlalchemy.update(deleted)
            .where(deleted.c.owner == "acme", deleted.c.item_id == first.item_id)
            .values(deleted_at=cutoff - 60.0)
        )
    newer_before_cutoff = cutoff - 10.0
    next_deleted_at.append(newer_before_cutoff)
    assert store.deleted_items.purge_before(cutoff) == 0
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == original_row.item.sequence
    assert kept.deleted_at == newer_before_cutoff
    assert released_sequences == []


def test_purge_skips_replacement_row_from_another_scenario_without_releasing_node(store, monkeypatch):
    first = record_item(conversation("call-1", 1, scenario="coding"))
    other = record_item(conversation("call-1", 1, scenario="review"))
    store.create("acme", [first, other])
    assert store.delete("acme", first.item_id)
    assert store.delete("acme", other.item_id)
    deleted = store.database.deleted_table
    with store.database.transaction() as connection:
        first_row = store.deleted_items.deleted_rows(connection, "acme", [first.item_id])[first.item_id]
        other_row = store.deleted_items.deleted_rows(connection, "acme", [other.item_id])[other.item_id]
        connection.execute(
            sqlalchemy.delete(deleted).where(deleted.c.owner == "acme", deleted.c.item_id == other.item_id)
        )
    original_lock_scenarios = store.deleted_items.database.lock_scenarios
    original_deleted_rows = store.deleted_items.deleted_rows
    original_release = TrajectoryNodes.release
    locked_scenarios: list[list[str]] = []
    released_sequences: list[list[int]] = []
    replacement: dict | None = None

    def record_lock_scenarios(connection, owner, scenarios, *, shared=(), **options):
        locked_scenarios.append(sorted(scenarios))
        return original_lock_scenarios(connection, owner, scenarios, shared=shared, **options)

    def replace_before_lock(connection, owner, item_ids, *, lock=False):
        nonlocal replacement
        if lock and replacement is not None:
            row = replacement
            replacement = None
            connection.execute(
                sqlalchemy.update(deleted)
                .where(deleted.c.owner == owner, deleted.c.item_id == first.item_id)
                .values(
                    sequence=int(row["sequence"]),
                    metadata_json=row["metadata_json"],
                    message_field=row["message_field"],
                    deleted_at=float(row["deleted_at"]),
                )
            )
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    def record_release(self, connection, node_sequences):
        released_sequences.append(list(node_sequences))
        return original_release(self, connection, node_sequences)

    monkeypatch.setattr(store.deleted_items.database, "lock_scenarios", record_lock_scenarios)
    monkeypatch.setattr(store.deleted_items, "deleted_rows", replace_before_lock)
    monkeypatch.setattr(TrajectoryNodes, "release", record_release)

    # purge locks only "coding", sees the replacement from "review", skips it, and does not release its node.
    replacement = dict(other_row)
    assert store.deleted_items.purge("acme", first.item_id) is False
    assert locked_scenarios == [["coding"]]
    assert released_sequences == []
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == int(other_row["sequence"])
    assert kept.item.metadata == json.loads(other_row["metadata_json"])

    # purge_before locks only "review", sees the replacement from "coding", skips it, and does not release its node.
    locked_scenarios.clear()
    replacement = dict(first_row)
    assert store.deleted_items.purge_before(time.time() + 60) == 0
    assert locked_scenarios == [["review"]]
    assert released_sequences == []
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == int(first_row["sequence"])
    assert kept.item.metadata == json.loads(first_row["metadata_json"])


def test_replace_task_returns_metadata_and_revision_from_locked_reread(store, tmp_path, monkeypatch):
    first, second = tmp_path / "first" / "fix-bug", tmp_path / "second" / "fix-bug"
    for directory, text in ((first, "Fix the bug.\n"), (second, "Fix the bug in parse.\n")):
        directory.mkdir(parents=True)
        (directory / "instruction.md").write_text(text)
    (created,) = store.create(
        "acme", [NewItem("fix-bug", first, {"kind": "task", "note": "v1", "scenarios": {"coding": "train"}})]
    )
    patched_metadata = {**created.metadata, "note": "v2"}
    original_rows = store.database.rows
    lock_calls: list[bool] = []

    def rows_with_concurrent_note_patch(connection, owner, item_ids, *, lock=False, content=True):
        lock_calls.append(lock)
        if lock:
            items = store.database.items_table
            connection.execute(
                sqlalchemy.update(items)
                .where(items.c.owner == owner, items.c.item_id == "fix-bug")
                .values(metadata_json=canonical_json(patched_metadata), metadata_revision=2)
            )
        return original_rows(connection, owner, item_ids, lock=lock, content=content)

    monkeypatch.setattr(store.database, "rows", rows_with_concurrent_note_patch)
    replaced = store.replace_task("acme", "fix-bug", second)
    monkeypatch.undo()
    assert lock_calls == [False, True]
    assert replaced.metadata["note"] == "v2"
    assert replaced.metadata_revision == 2
    current = store.read("acme", "fix-bug")
    assert current.metadata["note"] == "v2"
    assert current.metadata_revision == 2


def test_delete_generation_tracks_committed_deletes_and_ignores_rollbacks_and_evictions(store):
    first = inference_record("first", "f" * 200)
    second = inference_record("second", "s" * 200)
    store.create("acme", [first, second])
    initial = store.database.delete_generation

    with pytest.raises(RuntimeError, match="abort"), store.database.transaction() as connection:
        rows = store.database.rows(connection, "acme", [first.item_id], content=False)
        assert store.deleted_items.delete_rows(connection, "acme", rows, permanent=True)
        raise RuntimeError("abort")
    assert store.database.delete_generation == initial
    assert store.read("acme", first.item_id) is not None

    assert store.record_retention.prune(0) == 2
    assert store.database.delete_generation == initial

    store.create("acme", [first])
    assert store.delete("acme", first.item_id) is True
    assert store.database.delete_generation == initial + 1


def test_finish_delete_mark_skips_info_on_invalidated_connection(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files)) as store:
        first = inference_record("first", "f" * 200)
        store.create("acme", [first])
        initial = store.database.delete_generation

        class InvalidatedConnection:
            invalidated = True

            @property
            def info(self):
                raise AssertionError("connection.info must not be accessed on an invalidated connection")

        store.database.finish_delete_mark(InvalidatedConnection(), committed=False)
        store.database.finish_delete_mark(InvalidatedConnection(), committed=True)
        assert store.database.delete_generation == initial

        connect_attempts = 0

        def fail_connect(dialect, conn_rec, cargs, cparams):
            nonlocal connect_attempts
            connect_attempts += 1
            raise RuntimeError("unexpected reconnect")

        sqlalchemy.event.listen(store.database.engine, "do_connect", fail_connect)
        try:
            with pytest.raises(RuntimeError, match="disconnect"), store.database.transaction() as connection:
                rows = store.database.rows(connection, "acme", [first.item_id], content=False)
                assert store.deleted_items.delete_rows(connection, "acme", rows, permanent=True)
                connection.invalidate()
                raise RuntimeError("disconnect")
        finally:
            sqlalchemy.event.remove(store.database.engine, "do_connect", fail_connect)

        assert connect_attempts == 0
        assert store.database.connection.invalidated is True
        assert store.database.delete_generation == initial


def test_purge_rows_matches_sequence_and_cutoff_and_releases_once(store):
    first, second, third = calls(1, 2, 3)
    store.create("acme", [first, second, third])
    assert node_counts(store) == (3, 5)
    store.delete("acme", first.item_id)
    with store.database.transaction() as connection:
        row = store.deleted_items.deleted_rows(connection, "acme", [first.item_id])[first.item_id]
        # Duplicate entries in one call and a replayed call release call-1's node only once.
        assert store.deleted_items.purge_rows(connection, "acme", [row, row]) == 1
        assert store.deleted_items.purge_rows(connection, "acme", [row]) == 0
    assert node_counts(store) == (3, 4)
    assert store.read("acme", second.item_id).content == second.content
    assert store.read("acme", third.item_id).content == third.content

    # A stale sequence does not delete a newer deleted item with the same ID.
    store.create("acme", [first])
    store.delete("acme", first.item_id)
    with store.database.transaction() as connection:
        assert store.deleted_items.purge_rows(connection, "acme", [row]) == 0
        newer = store.deleted_items.deleted_rows(connection, "acme", [first.item_id])[first.item_id]
        # A row deleted at or after the cutoff is left in place when ``before`` is given.
        assert store.deleted_items.purge_rows(connection, "acme", [newer], before=float(newer["deleted_at"])) == 0
    assert len(store.deleted_items.read("acme", [first.item_id])) == 1
    with store.database.transaction() as connection:
        assert (
            store.deleted_items.purge_rows(connection, "acme", [newer], before=float(newer["deleted_at"]) + 1.0) == 1
        )
    assert store.deleted_items.read("acme", [first.item_id]) == ()
    assert store.read("acme", second.item_id).content == second.content


def test_purge_rows_batches_more_than_half_in_list_size(store):
    count = IN_LIST_SIZE // 2 + 5
    items = [trajectory(f"b-{index}") for index in range(count)]
    store.create("acme", items)
    store.delete_many("acme", [item.item_id for item in items])
    with store.database.transaction() as connection:
        rows = list(store.deleted_items.deleted_rows(connection, "acme", [item.item_id for item in items]).values())
        assert store.deleted_items.purge_rows(connection, "acme", rows) == count
    assert store.deleted_items.page("acme") == ()


def test_purge_rows_compiles_for_postgresql():
    from sqlalchemy import MetaData, delete, tuple_
    from sqlalchemy.dialects import postgresql

    from reef.storage.sql.data.tables import data_tables

    deleted = data_tables(MetaData(), sqlite=False)[10]
    statement = (
        delete(deleted)
        .where(deleted.c.owner == "acme", tuple_(deleted.c.item_id, deleted.c.sequence).in_([("a", 1), ("b", 2)]))
        .returning(deleted.c.sequence, deleted.c.message_field)
    )
    compiled = str(statement.compile(dialect=postgresql.dialect()))
    assert "(data_deleted_item.item_id, data_deleted_item.sequence) IN" in compiled
    assert "RETURNING data_deleted_item.sequence, data_deleted_item.message_field" in compiled


def test_overlapping_purge_restore_and_delete_keep_live_nodes_readable(open_durable_store, monkeypatch):
    first, second, third = calls(1, 2, 3)
    with closing(open_durable_store()) as store:
        if isinstance(store, SQLiteDataStore):
            with closing(open_durable_store()) as other:
                check_serialized_purge_and_restore(store, other, monkeypatch, first, second, third)
        else:
            check_overlapping_purge_restore_and_delete(store, monkeypatch, first, second, third)


def check_serialized_purge_and_restore(store, other, monkeypatch, first, second, third):
    # SQLite excludes a second writer already at the first read of the deleted item. Exercise both commit orders.
    lock = store.database.lock_scenarios

    def check_write_lock(*args, **kwargs):
        assert_sqlite_writer_excluded(other)
        return lock(*args, **kwargs)

    store.create("acme", [first, second, third])
    for restore_first in (True, False):
        assert store.delete("acme", first.item_id)
        with monkeypatch.context() as patch:
            probe = Mock(side_effect=check_write_lock)
            patch.setattr(store.database, "lock_scenarios", probe)
            if restore_first:
                store.deleted_items.restore("acme", [first.item_id])
            else:
                assert store.deleted_items.purge("acme", first.item_id)
            probe.assert_called()
        if restore_first:
            assert not other.deleted_items.purge("acme", first.item_id)
            assert other.read("acme", first.item_id).content == first.content
            assert node_counts(other) == (3, 5)
        else:
            with pytest.raises(ItemNotFoundError):
                other.deleted_items.restore("acme", [first.item_id])
            assert node_counts(other) == (3, 4)
        assert [other.read("acme", item.item_id).content for item in (second, third)] == [
            second.content,
            third.content,
        ]


def check_overlapping_purge_restore_and_delete(store, monkeypatch, first, second, third):

    def reset():
        for item_id in (first.item_id, second.item_id, third.item_id):
            if store.read("acme", item_id) is not None:
                store.delete("acme", item_id)
            store.deleted_items.purge("acme", item_id)
        store.create("acme", [first, second, third])
        store.delete("acme", first.item_id)

    # Restore wins before purge acquires the scenario lock: purge returns False and leaves every call readable.
    reset()
    original_lock = store.database.lock_scenarios

    def restore_then_lock(connection, owner, scenarios, **modes):
        monkeypatch.undo()
        store.deleted_items.restore("acme", [first.item_id])
        return original_lock(connection, owner, scenarios, **modes)

    monkeypatch.setattr(store.database, "lock_scenarios", restore_then_lock)
    assert store.deleted_items.purge("acme", first.item_id) is False
    assert node_counts(store) == (3, 5)
    assert [store.read("acme", item.item_id).content for item in (first, second, third)] == [
        item.content for item in (first, second, third)
    ]
    # Deleting and purging call-1 afterwards must still keep call-2 and call-3 readable.
    store.delete("acme", first.item_id)
    assert store.deleted_items.purge("acme", first.item_id) is True
    assert [store.read("acme", item.item_id).content for item in (second, third)] == [second.content, third.content]

    # Purge wins before restore acquires its locks: restore raises ItemNotFoundError.
    reset()
    original_lock_uses = store.uses.lock_uses

    def purge_then_lock_uses(connection, owner, metadata):
        monkeypatch.undo()
        assert store.deleted_items.purge("acme", first.item_id) is True
        return original_lock_uses(connection, owner, metadata)

    monkeypatch.setattr(store.uses, "lock_uses", purge_then_lock_uses)
    with pytest.raises(ItemNotFoundError):
        store.deleted_items.restore("acme", [first.item_id])
    assert node_counts(store) == (3, 4)
    assert store.read("acme", second.item_id).content == second.content

    # Purge + recreate + re-delete with identical metadata before restore finishes: restore raises ItemConflictError.
    reset()
    original_lock_uses = store.uses.lock_uses

    def replace_then_lock_uses(connection, owner, metadata):
        monkeypatch.undo()
        assert store.deleted_items.purge("acme", first.item_id) is True
        store.create("acme", [first])
        store.delete("acme", first.item_id)
        return original_lock_uses(connection, owner, metadata)

    monkeypatch.setattr(store.uses, "lock_uses", replace_then_lock_uses)
    with pytest.raises(ItemConflictError, match="changed while it was being restored"):
        store.deleted_items.restore("acme", [first.item_id])
    assert store.read("acme", first.item_id) is None

    # Restore + re-delete with newer timestamp before purge_before acquires lock: purge_before leaves it intact.
    reset()
    cutoff = time.time() - 10.0
    with store.database.transaction() as connection:
        deleted = store.database.deleted_table
        connection.execute(
            sqlalchemy.update(deleted)
            .where(deleted.c.owner == "acme", deleted.c.item_id == first.item_id)
            .values(deleted_at=cutoff - 60.0)
        )
    original_lock = store.database.lock_scenarios

    def redelete_then_lock(connection, owner, scenarios, **modes):
        monkeypatch.undo()
        store.deleted_items.restore("acme", [first.item_id])
        store.delete("acme", first.item_id)
        return original_lock(connection, owner, scenarios, **modes)

    monkeypatch.setattr(store.database, "lock_scenarios", redelete_then_lock)
    assert store.deleted_items.purge_before(cutoff) == 0
    assert len(store.deleted_items.read("acme", [first.item_id])) == 1
    assert node_counts(store) == (3, 5)


def test_overlapping_purges_and_restore_on_postgres(postgres_config, tmp_path):
    from sqlalchemy import text

    from reef.storage.sql.setup import advisory_lock_key

    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as first_store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as second_store,
    ):
        key = advisory_lock_key(
            "reef-data-use", "acme", "coding", namespace=first_store.database.advisory_lock_namespace
        )
        high, low = (key >> 32) & 0xFFFFFFFF, key & 0xFFFFFFFF

        def wait_until_blocked(expected: int) -> None:
            deadline = time.monotonic() + 30
            with first_store.database.engine.connect() as observer:
                while True:
                    count = observer.scalar(
                        text(
                            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                            "AND classid::bigint = :high AND objid::bigint = :low"
                        ),
                        {"high": high, "low": low},
                    )
                    if int(count or 0) >= expected:
                        return
                    assert time.monotonic() < deadline
                    time.sleep(0.02)

        def run_overlap(target: str, actions: tuple):
            items = calls(1, 2, 3)
            for item in items:
                if first_store.read("acme", item.item_id) is not None:
                    first_store.delete("acme", item.item_id)
                first_store.deleted_items.purge("acme", item.item_id)
            first_store.create("acme", items)
            first_store.delete("acme", target)
            with first_store.database.transaction() as connection:
                deleted = first_store.database.deleted_table
                connection.execute(
                    sqlalchemy.update(deleted)
                    .where(deleted.c.owner == "acme", deleted.c.item_id == target)
                    .values(deleted_at=time.time() - 31 * 86400)
                )
            with ThreadPoolExecutor(2) as pool, first_store.database.transaction() as holder:
                first_store.database.lock_scenarios(holder, "acme", ["coding"])
                futures = []
                for count, (replica, action) in enumerate(zip((first_store, second_store), actions, strict=True), 1):
                    futures.append(pool.submit(action, replica, target))
                    wait_until_blocked(count)
            results = []
            for future in futures:
                try:
                    results.append(future.result(timeout=60))
                except ItemNotFoundError:
                    results.append("not-found")
            for item in items:
                if first_store.read_many("acme", [item.item_id], content=False):
                    assert first_store.read_many("acme", [item.item_id])[0].content == item.content
            first_store.query("acme", ItemFilter(scenario="coding"))
            return results

        # Two overlapping purges of ancestor call-1.
        results = run_overlap(
            "coding/call-1",
            (lambda s, i: s.deleted_items.purge("acme", i), lambda s, i: s.deleted_items.purge("acme", i)),
        )
        assert sorted(results) == [False, True]
        first_store.create("acme", calls(4))
        assert first_store.read_many("acme", ["coding/call-4"])[0].content == calls(4)[0].content
        first_store.delete("acme", "coding/call-4")
        first_store.deleted_items.purge("acme", "coding/call-4")

        # Two overlapping purge_before calls on ancestor call-1.
        cutoff = time.time() - 30 * 86400
        results = run_overlap(
            "coding/call-1",
            (lambda s, _: s.deleted_items.purge_before(cutoff), lambda s, _: s.deleted_items.purge_before(cutoff)),
        )
        assert sorted(results) == [0, 1]

        # Overlapping restore and purge on leaf call-3.
        results = run_overlap(
            "coding/call-3",
            (
                lambda s, i: [item.item_id for item in s.deleted_items.restore("acme", [i])],
                lambda s, i: s.deleted_items.purge("acme", i),
            ),
        )
        assert results in ([["coding/call-3"], False], ["not-found", True])


def test_restore_refuses_removed_or_replaced_deleted_row(store, monkeypatch):
    (first,) = calls(1)
    store.create("acme", [first])
    store.delete("acme", first.item_id)
    original_deleted_rows = store.deleted_items.deleted_rows

    def vanished_on_recheck(connection, owner, item_ids, *, lock=False):
        nonlocal seen
        seen += 1
        if seen == 2:
            return {}
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    seen = 0
    monkeypatch.setattr(store.deleted_items, "deleted_rows", vanished_on_recheck)
    with pytest.raises(ItemNotFoundError, match="no deleted item"):
        store.deleted_items.restore("acme", [first.item_id])
    assert store.read("acme", first.item_id) is None

    def replaced_sequence_on_recheck(connection, owner, item_ids, *, lock=False):
        nonlocal seen
        seen += 1
        rows = original_deleted_rows(connection, owner, item_ids, lock=lock)
        if seen == 2:
            return {key: {**value, "sequence": int(value["sequence"]) + 1} for key, value in rows.items()}
        return rows

    seen = 0
    monkeypatch.setattr(store.deleted_items, "deleted_rows", replaced_sequence_on_recheck)
    with pytest.raises(ItemConflictError, match="changed while it was being restored"):
        store.deleted_items.restore("acme", [first.item_id])
    assert store.read("acme", first.item_id) is None


# Fixes: 650260b9a
@settings(max_examples=10, deadline=None)
@given(st.text("é数学猫δab", min_size=1, max_size=9))
def test_restoring_after_archive_cannot_resurrect_a_unicode_scenario(suffix):
    name = "数" + suffix
    peer = name + "b"
    with (
        TemporaryDirectory() as root,
        closing(LocalTaskFileStore(Path(root))) as files,
        closing(SQLiteDataStore(None, files)) as database,
    ):
        database.create("acme", [trajectory("t", scenarios={name: "train", peer: "train"})])
        database.delete("acme", "t")
        database.delete_scenario("acme", name)
        database.deleted_items.restore("acme", ["t"])
        assert uses_of(database, name, kind="trajectory") == []
        assert uses_of(database, peer, kind="trajectory") == [("t", "train", None)]
