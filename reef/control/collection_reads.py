"""Read-only helpers for task benchmarks and collections in the data store.

``benchmark_task_items`` and ``collection_tasks`` read stored task items
without modifying them. Control's evaluation admission and collection
operations share these helpers so evaluation code does not import
``reef.control.operations``.
"""

from __future__ import annotations

from collections.abc import Iterator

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


def collection_tasks(store: DataStore, owner: str, name: str) -> tuple[TaskCollection, dict[str, tuple[str, ...]]]:
    """The collection ``name`` of ``owner``, and the item IDs of the tasks of each of its benchmarks
    (``collection_benchmarks``) in the order stored; ``CollectionNotFoundError`` for an unknown name. One query
    reads the tasks of all the benchmarks (``DataStore.benchmark_item_ids``)."""
    stored = {collection.name: collection for collection in store.task_collections.read_all(owner)}
    if name not in stored:
        raise CollectionNotFoundError(f"{owner!r} stores no collection {name!r}")
    return stored[name], store.benchmark_item_ids(owner, collection_benchmarks(stored, name))


__all__ = [
    "benchmark_task_items",
    "collection_tasks",
]
