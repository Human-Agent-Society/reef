"""Pages of items with a limit on the bytes of their content (RFC #1542)."""

from __future__ import annotations

import itertools
from contextlib import closing
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.operations.data import query_items
from reef.protocol.base import canonical_json
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.data.segments import LocalSegmentStore
from reef.storage.data.store import DataStore
from reef.storage.sql.data import reads, writes
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from tests.support.data_store import trajectory

TRAJECTORIES = ItemFilter(kind="trajectory")


@pytest.fixture(params=["sqlite-memory", "sqlite", "postgres"])
def store(request, tmp_path):
    segments = LocalSegmentStore(tmp_path / "segments")
    with closing(LocalTaskFileStore(tmp_path / "task-files")) as files:
        if request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            opened: DataStore = PostgresDataStore(url, files, schema=schema, segments=segments)
        elif request.param == "sqlite":
            opened = SQLiteDataStore(tmp_path / "data", files, segments=segments)
        else:
            opened = SQLiteDataStore(None, files)
        with closing(opened):
            yield opened


def content_bytes(item: NewItem) -> int:
    assert isinstance(item.content, dict)
    return len(canonical_json(item.content).encode("utf-8"))


def pages(store: DataStore, owner: str, limit: int, max_bytes: int, *, newest_first: bool) -> list[list[dict]]:
    """Every page of a reader that follows ``next`` until it is null."""
    data = SimpleNamespace(require_store=lambda: store)
    found: list[list[dict]] = []
    after, before = 0, 2**62 if newest_first else None
    while True:
        page = query_items(
            data, owner, TRAJECTORIES, after=after, limit=limit, content=True, before=before, max_bytes=max_bytes
        )
        found.append(page["items"])
        if page["next"] is None:
            return found
        assert page["items"]
        after, before = (after, page["next"]) if newest_first else (page["next"], None)


@pytest.mark.property
def test_a_reader_gets_each_item_once_in_the_largest_pages_within_the_limit(store, monkeypatch):
    owners = itertools.count()

    @settings(max_examples=25, deadline=None)
    @given(
        texts=st.lists(st.text(st.characters(codec="utf-8", exclude_characters="\0"), max_size=60), max_size=8),
        packed=st.integers(0, 8),
        limit=st.integers(1, 9),
        max_bytes=st.integers(1, 900),
        newest_first=st.booleans(),
    )
    @example(texts=["é" * 50, "a", "b"], packed=1, limit=9, max_bytes=400, newest_first=False)
    @example(texts=["a", "b"], packed=0, limit=2, max_bytes=10**6, newest_first=True)
    def check(texts, packed, limit, max_bytes, newest_first):
        owner = f"reader-{next(owners)}"
        items = [trajectory(f"t{index}", text) for index, text in enumerate(texts)]
        for part, segment_bytes in ((items[:packed], 1), (items[packed:], 2**20)):
            # A create writes content of at least this size into a segment, and smaller content into the rows.
            monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", segment_bytes)
            if part:
                store.create(owner, part)
        expected = list(reversed(items)) if newest_first else items
        sizes = {item.item_id: content_bytes(item) for item in items}

        found = pages(store, owner, limit, max_bytes, newest_first=newest_first)
        assert [(item["id"], item["content"]) for page in found for item in page] == [
            (item.item_id, item.content) for item in expected
        ]
        remaining = [item.item_id for item in expected]
        for page in found:
            total = sum(sizes[item["id"]] for item in page)
            assert len(page) <= 1 or total <= max_bytes
            del remaining[: len(page)]
            # A page ends early only at an item that does not fit.
            if remaining and len(page) < limit:
                assert total + sizes[remaining[0]] > max_bytes

    check()


def test_a_small_page_reads_only_the_segment_lines_that_it_returns(store, monkeypatch):
    monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 1)
    monkeypatch.setattr(reads, "BYTE_PAGE_ROWS", 2)
    store.create("acme", [trajectory(f"t{index}") for index in range(20)])
    texts = []
    item_texts = store.database.item_texts
    monkeypatch.setattr(
        store.database,
        "item_texts",
        lambda connection, owner, rows: texts.append(len(rows)) or item_texts(connection, owner, rows),
    )
    assert [item.item_id for item in store.query("acme", TRAJECTORIES, max_bytes=1)] == ["t0"]
    assert texts == [1]


@pytest.mark.parametrize(
    ("item_filter", "content", "max_bytes", "reason"),
    [
        (TRAJECTORIES, True, 0, "positive int"),
        (TRAJECTORIES, True, True, "positive int"),
        (TRAJECTORIES, False, 1, "needs content"),
        (ItemFilter(kind="record"), True, 1, "other than record"),
        (ItemFilter(), True, 1, "other than record"),
    ],
)
def test_a_byte_limit_without_a_size_for_every_item_is_refused(store, item_filter, content, max_bytes, reason):
    with pytest.raises(ValueError, match=reason):
        store.query("acme", item_filter, content=content, max_bytes=max_bytes)
