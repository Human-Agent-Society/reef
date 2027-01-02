"""The data store prunes its oldest record items down to a limit, and counts what it lost."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import sqlalchemy
import sqlalchemy.event
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select

from reef.core.records_types import RecordLoss
from reef.protocol.base import canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.items import (
    NewItem,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.data.store import DataStore
from reef.storage.scenario.record_items import (
    record_item,
)
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from tests.support.conversations import calls, conversation
from tests.support.data_store import ATIF, inference_record, install_external_retention, node_counts, trajectory


def test_pruning_deletes_the_oldest_record_items_and_counts_the_loss(store):
    reports = [
        record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.REPORT,
                payload={"score": 1.0},
                agent_record_id=f"r{index}",
                created_at=1.0,
            )
        )
        for index in range(3)
    ]
    created = [store.create(owner, [item])[0] for owner, item in zip(("acme", "globex", "acme"), reports, strict=True)]
    store.create("acme", [trajectory("t1")])
    size = len(canonical_json(reports[0].content))
    assert store.record_retention.prune(3 * size) == 0
    assert store.record_retention.prune(2 * size) == 1
    assert store.read("acme", "coding/r0") is None
    assert store.record_retention.loss("acme", "coding") == RecordLoss(
        1, size, created[0].sequence, created[0].sequence
    )
    assert store.record_retention.loss("globex", "coding") == RecordLoss()

    store.create("acme", calls(1, 2, 3))
    assert store.record_retention.prune(0) == 5
    assert store.query("acme", ItemFilter(kind="record")) == () and store.query("globex", ItemFilter()) == ()
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t1"]
    assert store.record_retention.loss("acme", "coding").record_count == 5
    assert node_counts(store)[0] == 0


def test_the_record_watermarks_are_the_last_record_sequence_of_each_scenario(store):
    assert store.uses.record_watermarks("acme") == {}
    first, second = store.create("acme", calls(1, 2))
    store.create("acme", [NewItem("t", ATIF, {"kind": "trajectory", "scenarios": {"coding": "train"}})])
    assert store.uses.record_watermarks("acme") == {"coding": second.sequence}
    # A new use of an older item moves no watermark past the item: ``query`` pages by item sequence.
    store.update("acme", ["coding/call-1"], {"scenarios": {"reader": "train"}})
    watermarks = store.uses.record_watermarks("acme")
    assert watermarks == {"coding": second.sequence, "reader": first.sequence}
    assert watermarks == {
        scenario: store.last_sequence("acme", ItemFilter(kind="record", scenario=scenario)) for scenario in watermarks
    }
    assert store.query("acme", ItemFilter(kind="record", scenario="reader"), after=watermarks["reader"]) == ()
    assert store.uses.record_watermarks("globex") == {}


def held_record_bytes(store: DataStore) -> int:
    return store.record_retention.held_bytes()


def test_pruning_purges_soft_deleted_records_before_evicting_live_records(store):
    body = "x" * 2000
    old = [inference_record(f"old-{index}", body) for index in range(5)]
    store.create("acme", old)
    cap = held_record_bytes(store)
    store.delete_many("acme", [item.item_id for item in old])
    assert node_counts(store)[0] == 5

    # Within budget, soft-deleted records stay intact for restore.
    assert store.record_retention.prune(cap) == 0
    assert len(store.deleted_items.page("acme")) == 5

    # Adding new live records pushes usage over the cap: purge oldest deleted records first, keeping new live ones.
    new_items = [inference_record(f"new-{index}", body) for index in range(3)]
    store.create("acme", new_items)
    assert store.record_retention.prune(cap) == 0
    assert store.record_retention.loss("acme", "coding") == RecordLoss()
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
        item.item_id for item in new_items
    ]
    assert [store.read("acme", item.item_id).content for item in new_items] == [item.content for item in new_items]
    assert held_record_bytes(store) <= cap
    remaining_deleted = {deleted.item.item_id for deleted in store.deleted_items.page("acme")}
    assert "coding/old-0" not in remaining_deleted
    assert len(remaining_deleted) < 5

    # When deleted records alone cannot clear the excess, purge all deleted records before evicting oldest live ones.
    live_cap = held_record_bytes(store)
    extra = [inference_record(f"extra-{index}", body) for index in range(4)]
    store.create("acme", extra)
    evicted = store.record_retention.prune(live_cap)
    assert evicted > 0
    assert store.deleted_items.page("acme") == ()
    assert store.record_retention.loss("acme", "coding").record_count == evicted
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))][-len(extra) :] == [
        item.item_id for item in extra
    ]
    assert held_record_bytes(store) <= live_cap


def test_pruning_purges_deleted_parent_without_breaking_live_child(store):
    parent, child = calls(1, 2)
    other = inference_record("other", "y" * 2000)
    store.create("acme", [parent, child, other])
    cap = held_record_bytes(store)
    store.delete("acme", parent.item_id)
    store.delete("acme", other.item_id)

    # Purging the deleted parent frees 0 node bytes because call-2 still needs it; other clears the excess.
    extra = inference_record("extra", "z" * 1000)
    store.create("acme", [extra])
    assert store.record_retention.prune(cap) == 0
    assert store.deleted_items.page("acme") == ()
    assert store.read("acme", child.item_id).content == child.content
    assert store.read("acme", extra.item_id).content == extra.content
    assert store.record_retention.loss("acme", "coding") == RecordLoss()

    assert store.record_retention.prune(0) == 2
    assert node_counts(store) == (0, 0)


def test_pruning_with_external_lifecycle_keeps_inactive_and_live_records(store):
    install_external_retention(store)
    body = "x" * 2000
    inactive = [inference_record(f"inactive-{index}", body) for index in range(4)]
    store.create("acme", inactive)
    cap = held_record_bytes(store)
    store.deleted_items.lifecycle.archive("acme", [item.item_id for item in inactive])

    fresh = [inference_record(f"fresh-{index}", body) for index in range(2)]
    store.create("acme", fresh)
    assert store.record_retention.prune(cap) == 0
    assert store.record_retention.loss("acme", "coding") == RecordLoss()
    assert [store.read_reference("acme", item.item_id).content for item in inactive] == [
        item.content for item in inactive
    ]
    assert [store.read("acme", item.item_id).content for item in fresh] == [item.content for item in fresh]

    # A shared ancestor kept inactive does not cause over-eviction of unrelated live records.
    store.delete_many("acme", [item.item_id for item in fresh])
    parent = record_item(conversation("shared-parent", 1, scenario="coding", filler="p" * 2000))
    child = record_item(conversation("shared-child", 2, scenario="coding", filler="p" * 2000))
    unrelated = inference_record("unrelated", "u" * 100)
    store.create("acme", [parent, child, unrelated])
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])
    assert store.record_retention.prune(len(canonical_json(unrelated.content)) + 1000) == 1
    assert store.read("acme", child.item_id) is None
    assert store.read("acme", unrelated.item_id).content == unrelated.content
    assert store.read_reference("acme", parent.item_id).content == parent.content


def shared_parent_and_children(count: int, filler: str) -> tuple[NewItem, list[NewItem]]:
    parent_record = conversation("shared-parent", 1, scenario="coding", filler=filler)
    prefix = [*parent_record.payload["messages"], parent_record.payload["response"]["choices"][0]["message"]]
    children = [
        record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={
                    "model": "m",
                    "messages": [*prefix, {"role": "user", "content": f"q-{index}"}],
                    "tools": parent_record.payload["tools"],
                    "temperature": 0.5,
                    "response": {"choices": [{"message": {"role": "assistant", "content": f"a-{index}"}}]},
                },
                agent_record_id=f"child-{index}",
                created_at=123.0,
            )
        )
        for index in range(count)
    ]
    return record_item(parent_record), children


def test_pruning_resets_sizes_across_pages_with_shared_parent(store):
    from reef.storage.sql.data.retention import PRUNE_PAGE_SIZE

    parent, children = shared_parent_and_children(PRUNE_PAGE_SIZE + 1, "p" * 2000)
    store.create("acme", [parent, *children])
    assert node_counts(store) == (1 + len(children), 1 + 2 * len(children))
    with store.database.transaction(read_only=True) as connection:
        nodes = store.database.nodes_table
        items = store.database.items_table
        parent_node_bytes = int(
            connection.execute(select(nodes.c.body_bytes).where(nodes.c.parent_sequence.is_(None))).scalar_one()
        )
        child_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(items, items.c.sequence == nodes.c.node_sequence)
                .where(items.c.item_id == children[-1].item_id)
            ).scalar_one()
        )
        child_row_bytes = int(
            connection.execute(
                select(func.length(items.c.content_json)).where(items.c.item_id == children[-1].item_id)
            ).scalar_one()
        )
    assert parent_node_bytes > child_node_bytes > 0

    store.delete("acme", parent.item_id)
    store.delete_many("acme", [item.item_id for item in children])
    before_live = held_record_bytes(store)
    live = inference_record("live", "u" * 100)
    store.create("acme", [live])
    live_bytes = held_record_bytes(store) - before_live

    # Cap lands so double-crediting the parent on the first row of page 2 stops purge early and evicts ``live``.
    assert store.record_retention.prune(live_bytes + child_node_bytes) == 0
    assert store.deleted_items.page("acme") == ()
    assert store.record_retention.loss("acme", "coding") == RecordLoss()
    assert store.read("acme", live.item_id).content == live.content
    assert held_record_bytes(store) == live_bytes

    # Same multi-page shared-parent pattern for live eviction (without lifecycle).
    store.delete("acme", live.item_id)
    store.deleted_items.purge("acme", live.item_id)
    store.create("acme", [parent, *children, live])
    held_before_eviction = held_record_bytes(store)
    assert store.record_retention.prune(live_bytes + child_row_bytes + child_node_bytes) == 1 + len(children)
    assert store.record_retention.loss("acme", "coding").record_count == 1 + len(children)
    assert store.record_retention.loss("acme", "coding").body_bytes == held_before_eviction - live_bytes
    assert store.read("acme", live.item_id).content == live.content
    assert held_record_bytes(store) == live_bytes

    # Same multi-page shared-parent pattern for live eviction with an external lifecycle retaining the parent.
    store.delete("acme", live.item_id)
    store.deleted_items.purge("acme", live.item_id)

    install_external_retention(store)
    parent_lc, children_lc = shared_parent_and_children(PRUNE_PAGE_SIZE + 2, "p" * 2000)
    store.create("acme", [parent_lc, *children_lc, live])
    store.deleted_items.lifecycle.archive("acme", [parent_lc.item_id])
    # Evicting all 258 live children leaves the parent retained by its inactive row; live must survive.
    assert store.record_retention.prune(live_bytes + child_row_bytes + child_node_bytes) == len(children_lc)
    assert store.read("acme", live.item_id).content == live.content
    assert store.read_reference("acme", parent_lc.item_id).content == parent_lc.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [live.item_id]


def test_pruning_with_lifecycle_scans_deleted_items_once_across_live_pages(store, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 2)

    def make_record(agent_record_id: str, messages: list[dict], tools: list, reply: str) -> NewItem:
        return record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={
                    "model": "m",
                    "messages": messages,
                    "tools": tools,
                    "temperature": 0.5,
                    "response": {"choices": [{"message": {"role": "assistant", "content": reply}}]},
                },
                agent_record_id=agent_record_id,
                created_at=123.0,
            )
        )

    parent_record = conversation("shared-parent", 1, scenario="coding", filler="p" * 4000)
    tools = parent_record.payload["tools"]
    parent_prefix = [*parent_record.payload["messages"], parent_record.payload["response"]["choices"][0]["message"]]
    parent = record_item(parent_record)

    child_1_messages = [*parent_prefix, {"role": "user", "content": "q-1"}]
    child_1_reply = {"role": "assistant", "content": "c" * 3000}
    child_1 = make_record("child-1", child_1_messages, tools, child_1_reply["content"])
    child_1_prefix = [*child_1_messages, child_1_reply]

    child_2 = make_record("child-2", [*parent_prefix, {"role": "user", "content": "q-2"}], tools, "a-2")
    grandchild_1 = make_record("grandchild-1", [*child_1_prefix, {"role": "user", "content": "g-1"}], tools, "ga-1")
    grandchild_2 = make_record("grandchild-2", [*child_1_prefix, {"role": "user", "content": "g-2"}], tools, "ga-2")
    child_3 = make_record("child-3", [*parent_prefix, {"role": "user", "content": "q-3"}], tools, "a-3")
    child_4 = make_record("child-4", [*parent_prefix, {"role": "user", "content": "q-4"}], tools, "a-4")
    live = inference_record("live", "u" * 100)

    # Order spans 3 live pages of size 2: [child_1, child_2], [grandchild_1, grandchild_2], [child_3, child_4],
    # followed by surviving ``live``. Both ``parent`` and ``child_1`` are seen on an earlier page and still referenced
    # when later pages load their descendants.
    store.create("acme", [parent, child_1, child_2, grandchild_1, grandchild_2, child_3, child_4, live])
    assert node_counts(store) == (8, 14)
    with store.database.transaction(read_only=True) as connection:
        items = store.database.items_table
        nodes = store.database.nodes_table
        item_sequences = {
            row["item_id"]: int(row["sequence"])
            for row in connection.execute(select(items.c.item_id, items.c.sequence)).mappings()
        }
        parent_of = {
            int(row["node_sequence"]): None if row["parent_sequence"] is None else int(row["parent_sequence"])
            for row in connection.execute(select(nodes.c.node_sequence, nodes.c.parent_sequence)).mappings()
        }
        child_4_row_bytes = int(
            connection.execute(
                select(func.length(items.c.content_json)).where(items.c.item_id == child_4.item_id)
            ).scalar_one()
        )
        child_4_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes).where(nodes.c.node_sequence == item_sequences[child_4.item_id])
            ).scalar_one()
        )
    assert parent_of[item_sequences[child_1.item_id]] == item_sequences[parent.item_id]
    assert parent_of[item_sequences[child_2.item_id]] == item_sequences[parent.item_id]
    assert parent_of[item_sequences[grandchild_1.item_id]] == item_sequences[child_1.item_id]
    assert parent_of[item_sequences[grandchild_2.item_id]] == item_sequences[child_1.item_id]
    assert parent_of[item_sequences[child_3.item_id]] == item_sequences[parent.item_id]
    assert parent_of[item_sequences[child_4.item_id]] == item_sequences[parent.item_id]

    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])
    held_before = held_record_bytes(store)
    with store.database.transaction(read_only=True) as connection:
        live_row_bytes = int(
            connection.execute(
                select(func.length(store.database.items_table.c.content_json)).where(
                    store.database.items_table.c.item_id == live.item_id
                )
            ).scalar_one()
        )
        live_node_bytes = int(
            connection.execute(
                select(store.database.nodes_table.c.body_bytes).where(
                    store.database.nodes_table.c.node_sequence == item_sequences[live.item_id]
                )
            ).scalar_one()
        )
    live_bytes = live_row_bytes + live_node_bytes

    deleted_table_name = store.database.deleted_table.name.lower()
    deleted_selects: list[str] = []

    def record_select(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.lstrip().upper().startswith("SELECT") and deleted_table_name in statement.lower():
            deleted_selects.append(statement)

    sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", record_select)
    try:
        evicted = store.record_retention.prune(live_bytes + child_4_row_bytes + child_4_node_bytes)
    finally:
        sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", record_select)

    assert evicted == 6
    assert len(deleted_selects) <= 2
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 6
    assert loss.body_bytes == held_before - live_bytes
    assert store.read("acme", live.item_id).content == live.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [live.item_id]


def live_record_sizes(connection, items, nodes):
    """Measure the retained row and node bytes independently of the pruning counters."""
    return {
        row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
        for row in connection.execute(
            select(
                items.c.item_id,
                func.length(items.c.content_json).label("row_bytes"),
                nodes.c.body_bytes.label("node_bytes"),
            ).join(nodes, nodes.c.node_sequence == items.c.sequence)
        ).mappings()
    }


@pytest.mark.parametrize("children", [2, 3], ids=["orphaned-parent", "remaining-sibling"])
def test_pruning_with_lifecycle_handles_concurrent_delete_of_sibling(store, monkeypatch, children):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    parent, (first, second, *remaining) = shared_parent_and_children(children, "p" * 4000)
    unrelated = inference_record("unrelated", "u" * 100)
    store.create("acme", [parent, first, second, *remaining, unrelated])
    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.database.transaction(read_only=True) as connection:
        items, deleted, nodes = store.database.items_table, store.database.deleted_table, store.database.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        sizes_by_id = live_record_sizes(connection, items, nodes)
    sibling_bytes = sum(sizes_by_id[item.item_id] for item in remaining)
    assert parent_node_bytes > sibling_bytes
    if remaining:
        assert sibling_bytes > 0

    original_evict = store.record_retention.evict_records
    deleted_sibling = False
    deleting_sibling = False

    def evict_then_delete_sibling(owner, rows):
        nonlocal deleted_sibling, deleting_sibling
        result = original_evict(owner, rows)
        if not deleted_sibling:
            deleted_sibling = True
            deleting_sibling = True
            try:
                assert store.delete("acme", second.item_id) is True
            finally:
                deleting_sibling = False
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_sibling)
    deleted_table_name = store.database.deleted_table.name.lower()
    deleted_selects: list[str] = []

    def record_select(_conn, _cursor, statement, _parameters, _context, _executemany):
        if (
            not deleting_sibling
            and statement.lstrip().upper().startswith("SELECT")
            and deleted_table_name in statement.lower()
        ):
            deleted_selects.append(statement)

    sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", record_select)
    try:
        # Deleting the second child either orphans the parent immediately or leaves one
        # sibling to evict. In both cases a stale count would cost the unrelated record.
        evicted = store.record_retention.prune(sizes_by_id[unrelated.item_id] + sibling_bytes)
    finally:
        sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", record_select)

    assert deleted_sibling is True
    assert evicted == children - 1
    assert len(deleted_selects) <= 2
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == children - 1
    assert loss.body_bytes == sizes_by_id[first.item_id] + sibling_bytes + (parent_node_bytes if remaining else 0)
    assert store.read("acme", unrelated.item_id).content == unrelated.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [unrelated.item_id]


def test_pruning_with_lifecycle_skips_held_bytes_while_shared_parent_unchanged(store, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
    after_parent = inference_record("after-parent", "a" * 100)
    unrelated = inference_record("unrelated", "u" * 100)
    store.create("acme", [parent, first, second, third, fourth, after_parent, unrelated])
    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.database.transaction(read_only=True) as connection:
        items, nodes = store.database.items_table, store.database.nodes_table
        sizes_by_id = live_record_sizes(connection, items, nodes)

    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    calls_at_eviction: list[int] = []

    def spy_evict(owner, rows):
        calls_at_eviction.append(held_bytes_calls)
        return original_evict(owner, rows)

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", spy_evict)
    sum_queries: list[str] = []

    def record_sum(_conn, _cursor, statement, _parameters, _context, _executemany):
        upper = statement.lstrip().upper()
        if upper.startswith("SELECT") and "SUM(" in upper:
            sum_queries.append(statement)

    sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", record_sum)
    try:
        evicted = store.record_retention.prune(sizes_by_id[unrelated.item_id])
    finally:
        sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", record_sum)

    assert evicted == 5
    if store.database.data_version() is None and not store.database.in_memory:
        # Backends without an external-commit counter (PostgreSQL) recheck ``held_bytes`` while ``touched_shared``
        # is non-empty, once per intervening page plus the initial read and the promoting page.
        assert calls_at_eviction == [1, 2, 3, 4, 5]
        assert held_bytes_calls == 5
        assert len(sum_queries) == 10
    else:
        # Intervening pages for ``second``, ``third``, and ``fourth`` keep ``parent`` shared and must not recompute
        # ``held_bytes()``; only the initial read and the page that promotes ``parent`` run it.
        assert calls_at_eviction == [1, 1, 1, 1, 2]
        assert held_bytes_calls == 2
        assert len(sum_queries) == 4
    assert store.read("acme", unrelated.item_id).content == unrelated.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [unrelated.item_id]


def test_pruning_with_lifecycle_drops_credit_of_concurrently_purged_inactive_node(store, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    parent, (first, second, third) = shared_parent_and_children(3, "p" * 4000)
    large_unrelated = inference_record("large-unrelated", "l" * 2000)
    survivor = inference_record("survivor", "s" * 100)
    inactive_only = inference_record("inactive-only", "i" * 4000)
    store.create("acme", [parent, first, second, third, large_unrelated, survivor, inactive_only])
    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [parent.item_id, inactive_only.item_id])

    with store.database.transaction(read_only=True) as connection:
        items, deleted, nodes = store.database.items_table, store.database.deleted_table, store.database.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        inactive_only_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == inactive_only.item_id)
            ).scalar_one()
        )
        sizes_by_id = live_record_sizes(connection, items, nodes)
    assert inactive_only_node_bytes > sizes_by_id[large_unrelated.item_id] > 0

    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    purged_inactive = False
    calls_at_eviction: list[int] = []

    def evict_then_purge_inactive(owner, rows):
        nonlocal purged_inactive
        calls_at_eviction.append(held_bytes_calls)
        result = original_evict(owner, rows)
        if not purged_inactive:
            purged_inactive = True
            assert store.deleted_items.purge("acme", inactive_only.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_purge_inactive)

    # After ``first`` is evicted and ``inactive_only`` is purged, ``delete_generation`` advances so the next page
    # drops ``inactive_only``'s stale credit and reconciles ``held_bytes()`` immediately; ``third`` leaves ``parent``
    # shared (skipping ``held_bytes()``), and the final page promotes ``parent`` and evicts ``large_unrelated``.
    max_bytes = sizes_by_id[survivor.item_id]
    evicted = store.record_retention.prune(max_bytes)

    assert purged_inactive is True
    assert evicted == 4
    if store.database.data_version() is None and not store.database.in_memory:
        # On PostgreSQL, the page for ``third`` also rechecks ``held_bytes()`` because ``parent`` is in
        # ``touched_shared`` and the backend exposes no external-commit counter.
        assert calls_at_eviction == [1, 2, 3, 4]
        assert held_bytes_calls == 4
    else:
        assert calls_at_eviction == [1, 2, 2, 3]
        assert held_bytes_calls == 3
    assert store.record_retention.held_bytes() - parent_node_bytes == max_bytes
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 4
    assert loss.body_bytes == (
        sum(sizes_by_id[item.item_id] for item in (first, second, third, large_unrelated)) + parent_node_bytes
    )
    assert store.read("acme", survivor.item_id).content == survivor.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [survivor.item_id]


def test_pruning_with_lifecycle_drops_credit_of_purged_promoted_node(store, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    def parent_with_two_children(prefix_id: str, scenario: str, filler: str) -> tuple[NewItem, list[NewItem]]:
        parent_record = conversation(prefix_id, 1, scenario=scenario, filler=filler)
        prefix = [*parent_record.payload["messages"], parent_record.payload["response"]["choices"][0]["message"]]
        children = [
            record_item(
                AgentRecord.create(
                    scenario=scenario,
                    request_type=RequestType.INFERENCE,
                    payload={
                        "model": "m",
                        "messages": [*prefix, {"role": "user", "content": f"{prefix_id}-q-{index}"}],
                        "tools": parent_record.payload["tools"],
                        "temperature": 0.5,
                        "response": {
                            "choices": [{"message": {"role": "assistant", "content": f"{prefix_id}-a-{index}"}}]
                        },
                    },
                    agent_record_id=f"{prefix_id}-child-{index}",
                    created_at=123.0,
                )
            )
            for index in range(2)
        ]
        return record_item(parent_record), children

    parent_one, (one_a, one_b) = parent_with_two_children("p1", "s1", "a" * 4000)
    parent_two, (two_a, two_b) = parent_with_two_children("p2", "s2", "b" * 4000)
    large_unrelated = inference_record("large-unrelated", "l" * 2000, scenario="s3")
    survivor = inference_record("survivor", "s" * 100, scenario="s3")
    store.create("acme", [parent_one, one_a, one_b, parent_two, two_a, two_b, large_unrelated, survivor])
    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [parent_one.item_id, parent_two.item_id])

    with store.database.transaction(read_only=True) as connection:
        items, deleted, nodes = store.database.items_table, store.database.deleted_table, store.database.nodes_table
        parent_one_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent_one.item_id)
            ).scalar_one()
        )
        parent_two_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent_two.item_id)
            ).scalar_one()
        )
        sizes_by_id = live_record_sizes(connection, items, nodes)
    assert parent_one_node_bytes > sizes_by_id[large_unrelated.item_id] > 0

    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    purged_parent_one = False
    calls_at_eviction: list[int] = []

    def evict_then_purge_promoted(owner, rows):
        nonlocal purged_parent_one
        calls_at_eviction.append(held_bytes_calls)
        result = original_evict(owner, rows)
        if not purged_parent_one and any(row["item_id"] == two_a.item_id for row, _ in rows):
            purged_parent_one = True
            assert store.deleted_items.purge("acme", parent_one.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_purge_promoted)

    # ``parent_one`` is promoted mid-sweep on the page for ``two_a`` and purged immediately after. On ``two_b``,
    # ``delete_generation`` triggers reconciliation to drop ``parent_one``'s vanished credit immediately; when
    # ``parent_two`` is promoted on the next page, ``large_unrelated`` is evicted and live bytes stay within
    # ``max_bytes``.
    max_bytes = sizes_by_id[survivor.item_id]
    evicted = store.record_retention.prune(max_bytes)

    assert purged_parent_one is True
    assert evicted == 5
    if store.database.data_version() is None and not store.database.in_memory:
        # On PostgreSQL, the page for ``one_b`` also rechecks ``held_bytes()`` because ``parent_one`` is in
        # ``touched_shared`` and the backend exposes no external-commit counter.
        assert calls_at_eviction == [1, 2, 3, 4, 5]
        assert held_bytes_calls == 5
    else:
        assert calls_at_eviction == [1, 1, 2, 3, 4]
        assert held_bytes_calls == 4
    assert store.record_retention.held_bytes() - parent_two_node_bytes == max_bytes
    assert store.read("acme", survivor.item_id).content == survivor.content
    assert store.read_reference("acme", parent_two.item_id).content == parent_two.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [survivor.item_id]


def check_delete_stops_lifecycle_prune(store, monkeypatch, *, other=None):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
    unrelated = inference_record("unrelated", "u" * 2000)
    store.create("acme", [parent, first, second, third, fourth, unrelated])
    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.database.transaction(read_only=True) as connection:
        items, deleted, nodes = store.database.items_table, store.database.deleted_table, store.database.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        sizes_by_id = live_record_sizes(connection, items, nodes)

    # Budget equals the three surviving children plus their shared archived parent, so deleting ``unrelated`` after
    # ``first`` is evicted brings held bytes exactly to ``max_bytes`` while ``parent`` still has three live children.
    max_bytes = parent_node_bytes + sum(sizes_by_id[item.item_id] for item in (second, third, fourth))
    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    deleted_unrelated = False

    def evict_then_delete_unrelated(owner, rows):
        nonlocal deleted_unrelated
        result = original_evict(owner, rows)
        if not deleted_unrelated:
            deleted_unrelated = True
            if other is None:
                assert store.delete("acme", unrelated.item_id) is True
            else:
                assert other.deleted_items.delete("acme", unrelated.item_id, permanent=True) is True
        return result

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_unrelated)

    evicted = store.record_retention.prune(max_bytes)

    assert deleted_unrelated is True
    assert evicted == 1
    assert held_bytes_calls == 2
    assert store.record_retention.held_bytes() == max_bytes
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 1
    assert loss.body_bytes == sizes_by_id[first.item_id]
    assert store.read("acme", unrelated.item_id) is None
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
        second.item_id,
        third.item_id,
        fourth.item_id,
    ]


def test_pruning_with_lifecycle_stops_after_concurrent_unrelated_delete(store, monkeypatch):
    check_delete_stops_lifecycle_prune(store, monkeypatch)


def test_pruning_with_lifecycle_stops_after_external_sqlite_delete(tmp_path, monkeypatch):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data_dir = tmp_path / "data"
    with (
        closing(task_files),
        closing(SQLiteDataStore(data_dir, task_files)) as store,
        closing(SQLiteDataStore(data_dir, task_files)) as other,
    ):
        check_delete_stops_lifecycle_prune(store, monkeypatch, other=other)


def test_pruning_with_lifecycle_stops_after_external_delete_without_data_version(tmp_path, monkeypatch):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data_dir = tmp_path / "data"
    with (
        closing(task_files),
        closing(SQLiteDataStore(data_dir, task_files)) as store,
        closing(SQLiteDataStore(data_dir, task_files)) as other,
    ):
        assert store.database.in_memory is False
        monkeypatch.setattr(store.database, "data_version", lambda: None)
        assert store.database.data_version() is None
        check_delete_stops_lifecycle_prune(store, monkeypatch, other=other)


def test_pruning_with_lifecycle_stops_after_external_postgres_delete(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
    ):
        assert store.database.in_memory is False
        assert store.database.data_version() is None
        check_delete_stops_lifecycle_prune(store, monkeypatch, other=other)


def test_pruning_with_lifecycle_observes_delete_committed_during_data_version(tmp_path, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files)) as store:
        parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
        unrelated = inference_record("unrelated", "u" * 2000)
        store.create("acme", [parent, first, second, third, fourth, unrelated])
        install_external_retention(store)
        store.deleted_items.lifecycle.archive("acme", [parent.item_id])

        with store.database.transaction(read_only=True) as connection:
            items, deleted, nodes = (
                store.database.items_table,
                store.database.deleted_table,
                store.database.nodes_table,
            )
            parent_node_bytes = int(
                connection.execute(
                    select(nodes.c.body_bytes)
                    .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                    .where(deleted.c.item_id == parent.item_id)
                ).scalar_one()
            )
            sizes_by_id = live_record_sizes(connection, items, nodes)

        max_bytes = parent_node_bytes + sum(sizes_by_id[item.item_id] for item in (second, third, fourth))
        original_held_bytes = store.record_retention.held_bytes
        held_bytes_calls = 0

        def spy_held_bytes(*args, **kwargs):
            nonlocal held_bytes_calls
            held_bytes_calls += 1
            return original_held_bytes(*args, **kwargs)

        original_data_version = store.database.data_version
        data_version_calls = 0
        deleted_during_wait = False
        generation_before = store.database.delete_generation
        version_before: int | None = None
        version_after: int | None = None

        def delete_inside_data_version():
            nonlocal data_version_calls, deleted_during_wait, version_before, version_after
            data_version_calls += 1
            if data_version_calls == 2:
                # Commit a same-process delete while pruning is in ``data_version()`` on page 2 (after ``first`` was
                # evicted and ``parent`` entered ``touched_shared``). The same connection's commit leaves SQLite's
                # ``PRAGMA data_version`` unchanged, so only reading ``delete_generation`` after ``data_version()``
                # catches it before selecting ``second``.
                version_before = original_data_version()
                assert store.delete("acme", unrelated.item_id) is True
                deleted_during_wait = True
                version_after = original_data_version()
                return version_after
            return original_data_version()

        monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
        monkeypatch.setattr(store.database, "data_version", delete_inside_data_version)

        evicted = store.record_retention.prune(max_bytes)

        assert data_version_calls == 2
        assert deleted_during_wait is True
        assert version_after == version_before
        assert store.database.delete_generation == generation_before + 1
        assert evicted == 1
        assert held_bytes_calls == 2
        assert store.record_retention.held_bytes() == max_bytes
        assert store.read("acme", unrelated.item_id) is None
        assert store.read_reference("acme", parent.item_id).content == parent.content
        assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
            second.item_id,
            third.item_id,
            fourth.item_id,
        ]


def test_pruning_with_lifecycle_stops_after_concurrent_delete_without_shared_parent(store, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    first = inference_record("first", "f" * 500)
    second = inference_record("second", "s" * 500)
    unrelated = inference_record("unrelated", "u" * 2000)
    store.create("acme", [first, second, unrelated])
    install_external_retention(store)

    with store.database.transaction(read_only=True) as connection:
        items, nodes = store.database.items_table, store.database.nodes_table
        sizes_by_id = live_record_sizes(connection, items, nodes)

    max_bytes = sizes_by_id[second.item_id]
    original_evict = store.record_retention.evict_records
    deleted_unrelated = False

    def evict_then_delete_unrelated(owner, rows):
        nonlocal deleted_unrelated
        result = original_evict(owner, rows)
        if not deleted_unrelated:
            deleted_unrelated = True
            assert store.delete("acme", unrelated.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_unrelated)

    evicted = store.record_retention.prune(max_bytes)

    assert deleted_unrelated is True
    assert evicted == 1
    assert store.read("acme", second.item_id).content == second.content
    assert store.read("acme", unrelated.item_id) is None
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [second.item_id]


# Fixes: cb7a75598
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 5), st.integers(1, 4), st.sampled_from(["a", "猫", "🎯"]))
def test_prune_can_reclaim_deleted_nodes_without_losing_older_live_rows(removed, kept, character):
    with (
        TemporaryDirectory() as root,
        closing(LocalTaskFileStore(Path(root))) as files,
        closing(SQLiteDataStore(None, files)) as database,
    ):
        live = [inference_record(f"keep-{i}", character * 128) for i in range(kept)]
        database.create("acme", live)
        cap = held_record_bytes(database)
        expired = [inference_record(f"drop-{i}", character * 256) for i in range(removed)]
        database.create("acme", expired)
        database.delete_many("acme", [item.item_id for item in expired])
        assert held_record_bytes(database) > cap
        assert database.record_retention.prune(cap) == 0
        assert database.deleted_items.page("acme") == ()
        assert held_record_bytes(database) == cap
        assert [database.read("acme", item.item_id).content for item in live] == [item.content for item in live]
        assert database.record_retention.loss("acme", "coding") == RecordLoss()


@settings(max_examples=12, deadline=None)
@given(st.integers(0, 4), st.integers(1, 4), st.integers(0, 3), st.sampled_from(["a", "海", "🦀"]))
@example(0, 1, 0, "a")
@example(1, 2, 1, "海")
def test_pruning_charges_a_shared_parent_only_when_its_last_child_leaves(first, second, kept, character):
    parent, children = shared_parent_and_children(first + second + kept, character * 128)
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as store:
        store.create("acme", [parent, *children])
        retention = store.record_retention
        before = retention.held_bytes()
        nodes, items = store.database.nodes_table, store.database.items_table
        with store.database.transaction(read_only=True) as connection:
            # The parent row can go immediately. Its node must survive while any child still needs it.
            sizes = connection.execute(
                select(retention.item_bytes(), nodes.c.body_bytes)
                .join(nodes, items.c.sequence == nodes.c.node_sequence)
                .order_by(items.c.sequence)
            ).all()
        assert len(sizes) == len(children) + 1
        for dropped, batch in ((first, 1 + first), (first + second, second)):
            survivors = sizes[1 + dropped :]
            cap = sum(row + node for row, node in survivors) + (sizes[0][1] if survivors else 0)
            assert retention.prune(cap) == batch
            assert retention.held_bytes() == cap
            assert retention.loss("acme", "coding").body_bytes == before - cap
            assert node_counts(store) == (len(survivors) + bool(survivors), 2 * len(survivors))
            for child in children[dropped:]:
                assert store.read("acme", child.item_id).content == child.content


def test_pruning_with_lifecycle_clears_cascaded_parent_count_after_concurrent_purge(store, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    parent, (child_inactive, child_live) = shared_parent_and_children(2, "p" * 4000)
    first_live = inference_record("first-live", "f" * 500)
    survivor = inference_record("survivor", "s" * 100)
    # Put ``first_live`` before ``child_live`` so page 1 evicts ``first_live`` before ``child_inactive`` is purged.
    store.create("acme", [parent, child_inactive, first_live, child_live, survivor])
    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [child_inactive.item_id])

    with store.database.transaction(read_only=True) as connection:
        items, nodes = store.database.items_table, store.database.nodes_table
        sizes_by_id = live_record_sizes(connection, items, nodes)

    original_evict = store.record_retention.evict_records
    purged_child = False

    def evict_then_purge_inactive_child(owner, rows):
        nonlocal purged_child
        result = original_evict(owner, rows)
        if not purged_child:
            purged_child = True
            assert store.deleted_items.purge("acme", child_inactive.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_purge_inactive_child)
    max_bytes = sizes_by_id[survivor.item_id]
    # ``parent`` starts with one inactive child (``child_inactive``) and one live child (``child_live``).
    # After ``first_live`` is evicted, purging ``child_inactive`` drops ``parent.record_count`` to 1 while
    # ``data_deleted_item`` is empty; ``parent`` must not be wrongly promoted into ``inactive_only_bytes``.
    evicted = store.record_retention.prune(max_bytes)

    assert purged_child is True
    assert evicted == 3
    assert store.record_retention.held_bytes() == max_bytes
    assert store.record_retention.prune(max_bytes) == 0
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [survivor.item_id]


def test_pruning_with_lifecycle_drops_credit_after_concurrent_restore(store, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    restored = inference_record("restored", "r" * 4000)
    first_live = inference_record("first-live", "f" * 500)
    second_live = inference_record("second-live", "m" * 500)
    survivor = inference_record("survivor", "s" * 100)
    store.create("acme", [restored, first_live, second_live, survivor])
    install_external_retention(store)
    store.deleted_items.lifecycle.archive("acme", [restored.item_id])

    with store.database.transaction(read_only=True) as connection:
        items, nodes = store.database.items_table, store.database.nodes_table
        sizes_by_id = live_record_sizes(connection, items, nodes)

    original_evict = store.record_retention.evict_records
    did_restore = False

    def evict_then_restore(owner, rows):
        nonlocal did_restore
        result = original_evict(owner, rows)
        if not did_restore:
            did_restore = True
            store.deleted_items.restore("acme", [restored.item_id])
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_restore)
    max_bytes = sizes_by_id[survivor.item_id]
    store.record_retention.prune(max_bytes)

    assert did_restore is True
    assert store.record_retention.held_bytes() <= max_bytes
    assert store.record_retention.prune(max_bytes) == 0


def test_pruning_with_lifecycle_reconciles_external_sqlite_restore(tmp_path, monkeypatch):
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data_dir = tmp_path / "data"
    with (
        closing(task_files),
        closing(SQLiteDataStore(data_dir, task_files)) as store,
        closing(SQLiteDataStore(data_dir, task_files)) as other,
    ):
        restored = inference_record("restored", "r" * 4000)
        first_live = inference_record("first-live", "f" * 500)
        second_live = inference_record("second-live", "m" * 500)
        survivor = inference_record("survivor", "s" * 100)
        store.create("acme", [restored, first_live, second_live, survivor])
        install_external_retention(store)
        store.deleted_items.lifecycle.archive("acme", [restored.item_id])

        with store.database.transaction(read_only=True) as connection:
            items, nodes = store.database.items_table, store.database.nodes_table
            sizes_by_id = live_record_sizes(connection, items, nodes)

        original_evict = store.record_retention.evict_records
        did_restore = False

        def evict_then_restore_externally(owner, rows):
            nonlocal did_restore
            result = original_evict(owner, rows)
            if not did_restore:
                did_restore = True
                other.deleted_items.restore("acme", [restored.item_id])
            return result

        monkeypatch.setattr(store.record_retention, "evict_records", evict_then_restore_externally)
        max_bytes = sizes_by_id[survivor.item_id]
        store.record_retention.prune(max_bytes)

        assert did_restore is True
        assert store.record_retention.held_bytes() <= max_bytes
        assert store.record_retention.prune(max_bytes) == 0
