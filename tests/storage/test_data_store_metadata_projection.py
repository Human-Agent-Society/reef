"""Verify metadata-only data store reads skip content and segment columns."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import pytest
from sqlalchemy import event

from reef.storage.data.items import ItemConflictError, NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.sql.data.store import SQLiteDataStore

_SKIPPED_COLUMNS = ("content_json", "segment_id", "segment_offset", "segment_length", "message_field")


def _new_trajectory(item_id: str, note: str) -> NewItem:
    return NewItem(
        item_id,
        {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1, "message": item_id}]},
        {"kind": "trajectory", "note": note},
    )


def test_metadata_only_reads_and_restore_skip_content_columns() -> None:
    with closing(SQLiteDataStore(None, LocalTaskFileStore(None))) as store:
        store.create("owner", [_new_trajectory("t1", "first"), _new_trajectory("t2", "second")])
        store.update("owner", ["t1"], {"scenarios": {"math": "train"}})

        statements: list[str] = []

        def record(conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: Any) -> None:
            statements.append(statement)

        event.listen(store.database.engine, "before_cursor_execute", record)
        try:
            statements.clear()
            meta_many = store.read_many("owner", ["t1", "t2"], content=False)
            assert [(item.item_id, item.content, item.metadata["note"]) for item in meta_many] == [
                ("t1", None, "first"),
                ("t2", None, "second"),
            ]
            assert statements
            assert all(column not in stmt for stmt in statements for column in _SKIPPED_COLUMNS)

            statements.clear()
            meta_query = store.query("owner", ItemFilter(kind="trajectory"), content=False)
            assert [(item.item_id, item.content) for item in meta_query] == [("t1", None), ("t2", None)]
            assert statements
            assert all(column not in stmt for stmt in statements for column in _SKIPPED_COLUMNS)

            statements.clear()
            (use,) = store.uses.page("owner", "math", kinds=("trajectory",), content=False)
            assert use.item == meta_many[0] and use.split == "train"
            assert use.item.content is None
            assert statements
            assert all(column not in stmt for stmt in statements for column in _SKIPPED_COLUMNS)

            # With content=True, the content column is loaded and returned.
            statements.clear()
            full_many = store.read_many("owner", ["t1"], content=True)
            assert full_many[0].content is not None and full_many[0].content["steps"] == [
                {"step_id": 1, "message": "t1"}
            ]
            assert any("content_json" in stmt for stmt in statements)

            statements.clear()
            full_query = store.query("owner", ItemFilter(kind="trajectory"), content=True)
            assert len(full_query) == 2
            assert full_query[1].content is not None and full_query[1].content["steps"] == [
                {"step_id": 1, "message": "t2"}
            ]
            assert any("content_json" in stmt for stmt in statements)

            statements.clear()
            (full_use,) = store.uses.page("owner", "math", kinds=("trajectory",), content=True)
            assert full_use.item == full_many[0]
            assert full_use.item.content == full_many[0].content
            assert any("content_json" in stmt for stmt in statements)

            # restore() existence check uses rows(..., content=False) without selecting content_json.
            assert store.delete("owner", "t1") is True
            store.create("owner", [_new_trajectory("t1", "replacement")])
            statements.clear()
            with pytest.raises(ItemConflictError):
                store.deleted_items.restore("owner", ["t1"])
            assert any("FROM data_item" in stmt for stmt in statements)
            selects_on_items = [stmt for stmt in statements if "SELECT" in stmt and "FROM data_item " in stmt]
            assert selects_on_items
            assert all(column not in stmt for stmt in selects_on_items for column in _SKIPPED_COLUMNS)
        finally:
            event.remove(store.database.engine, "before_cursor_execute", record)
