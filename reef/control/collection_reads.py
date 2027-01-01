"""Read-only helpers for task benchmarks and collections in the data store.

``benchmark_task_items`` and ``collection_tasks`` read stored task items
without modifying them. Control's evaluation admission and collection
operations share these helpers so evaluation code does not import
``reef.control.operations``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping

from reef.core.work.data import MAX_QUERY_LIMIT
from reef.storage.data.items import StoredItem
from reef.storage.data.queries import ItemFilter
from reef.storage.data.store import DataStore
from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection, collection_benchmarks


def benchmark_task_items(store: DataStore, owner: str, benchmark: str) -> Iterator[StoredItem]:
    """The task items of ``benchmark`` that ``owner`` stores, without their content, in the order stored."""
    after = 0
    tasks = ItemFilter(kind="task", benchmark=benchmark)
    while page := store.query(owner, tasks, after=after, limit=MAX_QUERY_LIMIT, content=False):
        yield from page
        after = page[-1].sequence


def collection_revision(owner: str, collection: TaskCollection, tasks: Mapping[str, tuple[str, ...]]) -> str:
    """Bind the effective collection to its owner, including order, overlaps and empty benchmarks."""
    expansion = [owner, collection.name, collection.average, list(tasks.items())]
    return hashlib.sha256(json.dumps(expansion, separators=(",", ":")).encode()).hexdigest()


def collection_tasks(
    store: DataStore, owner: str, name: str, *, require_snapshot: bool = False
) -> tuple[TaskCollection, dict[str, tuple[str, ...]]]:
    """The collection and its ordered benchmark membership. Only an unconditional request can use
    the two independent reads of an older storage plugin."""
    try:
        return store.task_collections.read_expanded(owner, name)
    except NotImplementedError:
        if require_snapshot:
            raise
    stored = {collection.name: collection for collection in store.task_collections.read_all(owner)}
    if name not in stored:
        raise CollectionNotFoundError(f"{owner!r} stores no collection {name!r}")
    return stored[name], store.benchmark_item_ids(owner, collection_benchmarks(stored, name))


__all__ = [
    "benchmark_task_items",
    "collection_revision",
    "collection_tasks",
]
