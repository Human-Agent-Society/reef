"""Transport-independent handling of the collection routes (RFC #1312) and of a scenario's holds (RFC #1420).

A collection names benchmarks and other collections of one owner (``reef.storage.data.task_collections``). A client
stores, lists, reads and deletes the collections of an owner. A scenario holds sets of items: benchmarks, each in one
split, and trajectory sets. It then uses the items of the set, and no item changes (``ScenarioHolds.hold``). A
scenario can also hold a collection in one split (RFC #2658): it then holds each benchmark that the collection has,
also after a change to the collection. A client holds and releases a set or a collection. It lists the holds of a
scenario, and the holds of a set by the scenarios of its owner. No aiohttp types appear here.
``reef.control.api.routes.data`` adapts it to HTTP.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from typing import Any

from reef.control.data_access import DataAccess
from reef.control.operations.data import Use, check_uses, sync_touched
from reef.core.work.data import MAX_QUERY_LIMIT, check_owner
from reef.storage.data.items import StoredItem
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import ScenarioHold, check_hold
from reef.storage.data.store import DataStore
from reef.storage.data.task_collections import (
    CollectionNotFoundError,
    TaskCollection,
    collection_benchmarks,
    containing_collections,
)
from reef.storage.data.tasks import SPLIT_NAMES

logger = logging.getLogger(__name__)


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


def save_collection(data: DataAccess, owner: str, name: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Store ``body``, ``{"benchmarks", "collections", "average"}``, as the collection ``name`` of ``owner``, in
    place of one with the name, then sync each scenario that holds it or a collection above it; return ``{owner,
    name, benchmarks, collections, average, synced}``. ``synced`` is True when no scenario holds the collection.

    Raise ``ValueError`` for a body that ``TaskCollection`` refuses, one that names a collection that ``owner``
    does not store, and one that makes a cycle (``TaskCollectionStore.write``).
    """
    check_owner(owner)
    if "name" in body:
        raise ValueError("the path gives the name of a collection, not the body")
    collection = TaskCollection.from_json({**body, "name": name})
    store = data.require_store()
    existing = {other.name: other for other in store.task_collections.read_all(owner)}
    changed = {**existing, name: collection}
    # Validate missing child collections and cycles before checking the scenarios that hold this collection.
    after_benchmarks = set(collection_benchmarks(changed, name))
    before_benchmarks = set(collection_benchmarks(existing, name)) if name in existing else set()
    affected_before = set(containing_collections(existing, name)) if name in existing else set()
    affected = set(containing_collections(changed, name))
    before_holders = store.holds.holders(owner, "collection", sorted(affected_before)) if affected_before else ()
    # Genuine additions fail before writing. When no benchmark looks new, a refusing train holder disables new
    # benchmarks under the write lock so removal-only edits succeed without allowing stale-snapshot additions.
    allow_new_benchmarks = True
    if after_benchmarks:
        holders = store.holds.holders(owner, "collection", sorted(affected))
        train_uses = {
            scenario: [Use(False, True)]
            for scenario in holders
            if any(
                hold.kind == "collection" and hold.name in affected and hold.split == "train"
                for hold in store.holds.of_scenario(owner, scenario)
            )
        }
        if train_uses:
            if after_benchmarks - before_benchmarks:
                check_uses(data, owner, train_uses)
            else:
                try:
                    check_uses(data, owner, train_uses)
                except ValueError:
                    allow_new_benchmarks = False
    store.task_collections.write(owner, collection, allow_new_benchmarks=allow_new_benchmarks)
    stored = {other.name: other for other in store.task_collections.read_all(owner)}
    after_holders = store.holds.holders(owner, "collection", containing_collections(stored, name))
    scenarios = sorted(set(before_holders) | set(after_holders))
    if scenarios:
        logger.info(
            "the collection %r of %r changed: syncing the %d scenarios that hold it", name, owner, len(scenarios)
        )
    return {"owner": owner, **collection.to_json(), "synced": sync_touched(data, owner, scenarios)}


def list_collections(data: DataAccess, owner: str, *, counts: bool = False) -> dict[str, Any]:
    """The collections of ``owner``, by name: ``{owner, collections}``.

    With ``counts``, add the distinct benchmark and task counts to each collection.
    """
    store = data.require_store()
    stored = {collection.name: collection for collection in store.task_collections.read_all(owner)}
    records = [collection.to_json() for collection in stored.values()]
    if counts:
        expanded = {name: collection_benchmarks(stored, name) for name in stored}
        benchmarks = tuple({benchmark for names in expanded.values() for benchmark in names})
        tasks = store.benchmark_item_ids(owner, benchmarks)
        for record in records:
            names = expanded[record["name"]]
            record["benchmark_count"] = len(names)
            record["task_count"] = len(set().union(*(tasks[name] for name in names)))
    return {"owner": owner, "collections": records}


def read_collection(data: DataAccess, owner: str, name: str) -> dict[str, Any]:
    """The collection ``name`` of ``owner`` with its task counts; ``CollectionNotFoundError`` for an unknown name.

    ``benchmark_task_counts`` gives ``{benchmark, task_count}`` for each benchmark of the collection and of the
    collections under it. ``task_count`` counts each task once.
    """
    collection, tasks = collection_tasks(data.require_store(), owner, name)
    return {
        "owner": owner,
        **collection.to_json(),
        "benchmark_task_counts": [
            {"benchmark": benchmark, "task_count": len(item_ids)} for benchmark, item_ids in tasks.items()
        ],
        "task_count": len({item_id for item_ids in tasks.values() for item_id in item_ids}),
    }


def delete_collection(data: DataAccess, owner: str, name: str) -> dict[str, Any]:
    """Delete the collection ``name`` of ``owner``; no task item changes. ``CollectionNotFoundError`` if unknown.

    Raise ``ValueError`` while another collection of ``owner`` names it, or a scenario holds it
    (``TaskCollectionStore.delete``).
    """
    if not data.require_store().task_collections.delete(owner, name):
        raise CollectionNotFoundError(f"{owner!r} stores no collection {name!r}")
    return {"owner": owner, "name": name, "deleted": True}


def checked_hold(data: DataAccess, owner: str, scenario: str, kind: str, split: object) -> str:
    """``split`` when ``scenario`` of ``owner`` can hold a set of ``kind`` in it; ``ValueError`` for another value,
    for a scenario of another owner, and for a hold that the scenario's recipe cannot train: a ``train`` hold of a
    benchmark or a collection needs a recipe that trains imported tasks, and a hold of a trajectory set one that
    takes uploaded trajectories."""
    check_owner(owner)
    if split not in SPLIT_NAMES:
        raise ValueError(f"split is one of {', '.join(SPLIT_NAMES)}")
    check_hold(scenario, kind, "set", split)
    trains_tasks = kind in ("benchmark", "collection") and split == "train"
    check_uses(data, owner, {scenario: [Use(kind == "trajectory_set", trains_tasks)]})
    return str(split)


def hold_set(
    data: DataAccess, owner: str, scenario: str, kind: str, name: str, body: Mapping[str, Any]
) -> dict[str, Any]:
    """Make ``scenario`` of ``owner`` hold the set or collection ``name`` of ``kind``, then sync the scenario;
    return ``{owner, scenario, kind, name, split, item_count, synced}``.

    The body of a benchmark or a collection is ``{"split"}``. The body of a trajectory set is ``{}`` or
    ``{"split": "train"}``: a trajectory always trains. The scenario uses each item of the set from then on, also an
    item that joins it later. A collection gives the items of each of its benchmarks, also of a benchmark that joins
    it later. No item changes. A scenario can hold one benchmark or collection in both splits, by two calls. Raise
    ``ValueError`` for another body, and as ``checked_hold`` does, and ``CollectionNotFoundError`` for an unknown
    collection.
    """
    if kind == "trajectory_set":
        if body not in ({}, {"split": "train"}):
            raise ValueError("a trajectory set is held for training: the body holds only 'split', which is train")
        split = checked_hold(data, owner, scenario, kind, "train")
    else:
        if body.keys() != {"split"}:
            raise ValueError("the body holds only 'split'")
        split = checked_hold(data, owner, scenario, kind, body["split"])
    hold = data.require_store().holds.hold(owner, scenario, kind, name, split)
    return {"owner": owner, **hold.to_json(), "synced": sync_touched(data, owner, [scenario])}


def release_set(
    data: DataAccess, owner: str, scenario: str, kind: str, name: str, split: str | None
) -> dict[str, Any]:
    """End the hold of the set or collection ``name`` of ``kind`` in ``split`` by ``scenario`` of ``owner``, then
    sync the scenario; return ``{owner, scenario, kind, name, split, released, synced}``. ``released`` is False when
    the scenario did not hold the set in that split. The scenario keeps the uses of a benchmark that another of its
    holds gives.

    ``split`` is ``train`` or ``eval`` for a benchmark or a collection. For a trajectory set it is None or ``train``. Raise
    ``ValueError`` for another value.
    """
    if kind == "trajectory_set" and split is None:
        split = "train"
    if split not in SPLIT_NAMES:
        raise ValueError(f"split is one of {', '.join(SPLIT_NAMES)}")
    released = data.require_store().holds.release(owner, scenario, kind, name, split)
    synced = sync_touched(data, owner, [scenario]) if released else True
    return {
        "owner": owner,
        "scenario": scenario,
        "kind": kind,
        "name": name,
        "split": split,
        "released": released,
        "synced": synced,
    }


def list_holds(data: DataAccess, owner: str, scenario: str, kind: str) -> dict[str, Any]:
    """The sets or collections of ``kind`` that ``scenario`` of ``owner`` holds itself, by name: ``{owner, scenario,
    kind, holds}``, each ``{scenario, kind, name, split, item_count, via}`` with ``via`` null. The benchmarks of a held
    collection are not benchmark holds."""
    holds = [hold for hold in data.require_store().holds.of_scenario(owner, scenario) if hold.kind == kind]
    return {"owner": owner, "scenario": scenario, "kind": kind, "holds": [hold.to_json() for hold in holds]}


def list_holders(data: DataAccess, owner: str, kind: str, name: str) -> dict[str, Any]:
    """The holds of the set or collection ``name`` of ``kind`` by the scenarios of ``owner``: ``{owner, kind, name,
    holds}``, each hold ``{scenario, kind, name, split, item_count, via}`` (``ScenarioHolds.holds_of_set``). A
    benchmark hold through a held collection has the collection as ``via``; a direct hold has ``via`` null. A set
    that no scenario holds gives no hold. Raise ``ValueError`` for an invalid owner, kind or name."""
    holds = data.require_store().holds.holds_of_set(owner, kind, name)
    return {"owner": owner, "kind": kind, "name": name, "holds": [hold.to_json() for hold in holds]}


def add_to_scenario(data: DataAccess, owner: str, name: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Make one scenario hold the collection ``name`` of ``owner`` in one split, from ``{"scenario", "split"}``;
    return ``{owner, name, scenario, split, holds, task_count, synced}``.

    The scenario then holds each benchmark that the collection has, now and after a change to the collection
    (``ScenarioHolds``), so a collection without a benchmark can be held too. ``holds`` is the benchmark holds that
    the collection gives after the call, each ``{scenario, kind, name, split, item_count, via}`` with ``name`` as
    ``via``. ``task_count`` counts
    each task of the collection once, as the hold counted it. A second call changes nothing. Raise
    ``CollectionNotFoundError`` for an unknown name, and ``ValueError`` as ``checked_hold`` does.
    """
    scenario = body.get("scenario")
    if body.keys() != {"scenario", "split"} or not isinstance(scenario, str) or not scenario:
        raise ValueError("the body holds only 'scenario' and 'split', two strings")
    split = checked_hold(data, owner, scenario, "collection", body["split"])
    store = data.require_store()
    held = store.holds.hold(owner, scenario, "collection", name, split)
    # The benchmark holds are read after the hold. ``task_count`` comes from the hold, which counted the tasks
    # under the lock that kept the collection from changing.
    # A concurrent release and delete can remove the collection after the hold commits; still sync the scenario.
    try:
        _, tasks = collection_tasks(store, owner, name)
    except CollectionNotFoundError:
        tasks = {}
    holds = [
        ScenarioHold(scenario, "benchmark", benchmark, split, len(item_ids), via=name)
        for benchmark, item_ids in tasks.items()
    ]
    return {
        "owner": owner,
        "name": name,
        "scenario": scenario,
        "split": split,
        "holds": [hold.to_json() for hold in holds],
        "task_count": held.item_count,
        "synced": sync_touched(data, owner, [scenario]),
    }


__all__ = [
    "add_to_scenario",
    "benchmark_task_items",
    "collection_tasks",
    "delete_collection",
    "hold_set",
    "list_collections",
    "list_holders",
    "list_holds",
    "read_collection",
    "release_set",
    "save_collection",
]
