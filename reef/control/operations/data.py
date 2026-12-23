"""Transport-independent handling of the data routes (RFC #1028).

A client creates, reads, queries, updates and deletes the data items of one owner. A delete keeps the item as a
deleted item, which a client lists, restores or purges; the store purges it after ``DELETED_ITEM_TTL_SECONDS``. Each write that adds an item
to a scenario, or removes one, follows the same order:

1. Check the scenarios that the items are to use: each existing one must have the owner, and must be able to train
   on its new items (``Dispatcher.check_use``). A scenario that does not exist yet is checked when it opens.
2. Write the data store.
3. Ask control to sync each scenario that the write touched (``request_data_sync``), and wait up to
   ``SYNC_WAIT_SECONDS`` for the syncs to end. The response says whether they ended (``synced``); a sync that did
   not end runs when control takes it, or when the scenario opens.

No aiohttp types appear here. ``reef.control.api.routes.data`` adapts it to HTTP.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from harbor.models.task.task import Task as HarborTaskLoader

from reef.control.data_access import DataAccess
from reef.control.operations.tasks import MAX_TASKS_PER_UPLOAD, unpack_task_archive
from reef.core.tasks.harbor import TASK_NAME_PATTERN
from reef.core.work.data import DATA_SYNC_QUEUE, ITEM_KINDS, MAX_QUERY_LIMIT, ItemKind, check_owner
from reef.protocol.base import require_text
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.images import check_training_image, has_image_content, image_parts
from reef.storage.data.item_kinds import TaskFilesReference
from reef.storage.data.items import DeletedItem, ItemNotFoundError, NewItem, StoredItem
from reef.storage.data.metadata import (
    ListChange,
    changed_lists,
    check_item_id,
    check_scenarios,
    created_metadata,
    patched_metadata,
)
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import SET_KEYS, SetNotFoundError, StoredSet, held_sets
from reef.storage.data.store import DELETED_ITEM_TTL_SECONDS, DataStore
from reef.storage.data.sync import request_data_sync
from reef.storage.data.tasks import SPLIT_NAMES, SplitName

#: The most items in one create call: the most trajectories of one upload before RFC #1028.
MAX_ITEMS_PER_CREATE = 1000
#: The item kinds by name, so that a query parameter becomes an ``ItemKind``.
KINDS: dict[str, ItemKind] = {kind: kind for kind in ITEM_KINDS}
#: The splits by name, so that a query parameter becomes a ``SplitName``.
SPLITS: dict[str, SplitName] = {split: split for split in SPLIT_NAMES}
#: The fields of the filter of a data request (``requested_filter``).
FILTER_FIELDS = (
    "kind",
    "scenario",
    "split",
    "request_type",
    "group_key",
    "group_value",
    "benchmark",
    "trajectory_set",
    "id_prefix",
)
#: The longest time a write waits for control to sync the scenarios that it touched.
SYNC_WAIT_SECONDS = 30.0
#: The wait between two looks at the sync items.
SYNC_POLL_SECONDS = 0.05


def item_json(item: StoredItem, *, content: bool) -> dict[str, Any]:
    """An item as JSON: ``{id, sequence, digest, metadata}``, and ``content`` when asked (null for a task)."""
    metadata = dict(item.metadata)
    value: dict[str, Any] = {
        "id": item.item_id,
        "sequence": item.sequence,
        "digest": item.digest,
        "metadata": metadata,
    }
    if content:
        value["content"] = None if item.content is None else dict(item.content)
    return value


@dataclass(frozen=True)
class Use:
    """One item that one scenario is to use in a split other than before.

    Values: ``trajectory`` is True exactly for a trajectory item. ``train_task`` is True exactly for a task item in
    the ``train`` split.

    Purpose: a write collects the new uses of each scenario, and ``check_uses`` checks them before the write.
    """

    trajectory: bool
    train_task: bool


def new_use(kind: str, split: str) -> Use:
    return Use(kind == "trajectory", kind == "task" and split == "train")


def using_scenarios(store: DataStore, owner: str, metadata: Iterable[Mapping[str, Any]]) -> set[str]:
    """The scenarios that use an item with one of ``metadata``: those of its ``scenarios``, and those that hold one
    of its sets (``held_sets``, RFC #1420). A write of such an item syncs them."""
    values = list(metadata)
    scenarios = {scenario for value in values for scenario in value.get("scenarios", {})}
    sets: dict[str, set[str]] = {}
    for value in values:
        kind, names = held_sets(value) or ("", ())
        sets.setdefault(kind, set()).update(names)
    for set_kind, set_names in sorted(sets.items()):
        if set_names:
            scenarios.update(store.holds.holders(owner, set_kind, sorted(set_names)))
    return scenarios


def sync_touched(data: DataAccess, owner: str, scenarios: Iterable[str], *, wait: bool = True) -> bool:
    """Ask control to sync each scenario in ``scenarios`` with the items of ``owner``; return whether every sync
    ended, within ``SYNC_WAIT_SECONDS`` when ``wait``, or at once otherwise."""
    queue = data.queue
    pending = {request_data_sync(queue, owner, scenario).id for scenario in sorted(set(scenarios))}
    deadline = time.monotonic() + (SYNC_WAIT_SECONDS if wait else 0.0)
    while pending:
        # A sync item that is gone or final has ended.
        pending = {
            item_id
            for item_id in pending
            if (item := queue.read(DATA_SYNC_QUEUE, item_id)) is not None and not item.final
        }
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(SYNC_POLL_SECONDS)
    return not pending


def check_uses(data: DataAccess, owner: str, uses: Mapping[str, list[Use]]) -> None:
    """Check the new uses of each scenario, step 1 of every write.

    Raise ``ValueError`` for an existing scenario of another owner, or one that cannot train on its new items.
    """
    for scenario, scenario_uses in sorted(uses.items()):
        scenario_owner = data.scenarios.scenario_owner(scenario)
        if scenario_owner is None:
            continue
        if scenario_owner != owner:
            raise ValueError(f"scenario {scenario!r} has the owner {scenario_owner!r}, not {owner!r}")
        data.scenarios.check_use(
            scenario, any(use.trajectory for use in scenario_uses), any(use.train_task for use in scenario_uses)
        )


def create_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Create record and artifact items from ``{"items": [{"id", "content", "metadata"}]}``; return them.

    1 to ``MAX_ITEMS_PER_CREATE`` items, whose content follows the rules of their kind
    (``reef.storage.data.item_kinds``). A trajectory comes as JSON Lines (``create_trajectory_items``), and a task needs its files
    (``create_task_items``), so this call refuses both. The response is ``{owner, items, synced}``, without content.
    """
    check_owner(owner)
    entries = body.get("items")
    if body.keys() != {"items"} or not isinstance(entries, list):
        raise ValueError("the body holds only 'items', an array of {id, content, metadata} objects")
    items: list[NewItem] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or entry.keys() != {"id", "content", "metadata"}:
            raise ValueError("each item holds only 'id', 'content' and 'metadata'")
        item_id, content, metadata = check_item_id(entry["id"]), entry["content"], entry["metadata"]
        if not isinstance(content, Mapping):
            raise ValueError(f"item {item_id!r} needs a JSON object as its content")
        kind = created_metadata(owner, metadata)["kind"]
        if kind == "trajectory":
            raise ValueError("trajectories come as JSON Lines: upload them with POST .../data/trajectories")
        if kind == "task":
            raise ValueError("a task item needs its files: create it with POST .../data/tasks")
        items.append(NewItem(item_id, content, metadata))
    return store_items(data, owner, items)


def jsonl_trajectories(texts: Iterable[tuple[str, Iterable[str]]]) -> Iterator[tuple[str, Mapping[str, Any], int]]:
    """The ATIF documents of the JSON Lines ``texts``, each ``(source, lines)``, in order: for each line, its item ID
    (its ``session_id``), its document and its count of characters. The direct upload and the import both read
    trajectories with it.

    A blank line is skipped. Raise ``ValueError``, naming the source and the line, for a line that is not a JSON
    object or not an ATIF document, a document without a ``session_id`` that ``check_item_id`` takes, or a
    ``session_id`` that an earlier line of any source has.
    """
    # The source of each session_id so far, to name it when a later line of another source repeats the session_id.
    sources_by_id: dict[str, str] = {}
    for source, lines in texts:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
                TrajectorySample(document)
                item_id = check_item_id(document.get("session_id"))
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{source} line {number}: {exc}") from exc
            if item_id in sources_by_id:
                earlier = sources_by_id[item_id]
                of_source = "" if earlier == source else f" of {earlier}"
                raise ValueError(f"{source} line {number}: session_id {item_id!r} is on an earlier line{of_source}")
            sources_by_id[item_id] = source
            yield item_id, document, len(line)


def create_trajectory_items(
    data: DataAccess,
    owner: str,
    documents: Sequence[tuple[str, Mapping[str, Any]]],
    metadata: Mapping[str, Any],
    *,
    wait: bool = True,
) -> dict[str, Any]:
    """Create a trajectory item for each ATIF document of ``documents`` (``jsonl_trajectories``), each with
    ``metadata``, whose ``kind`` is ``trajectory``; return ``{owner, items, synced}`` as ``store_items`` does."""
    check_owner(owner)
    if not isinstance(metadata, Mapping) or metadata.get("kind", "trajectory") != "trajectory":
        raise ValueError("the metadata of trajectory items is an object whose kind is trajectory")
    items = [NewItem(item_id, document, {**metadata, "kind": "trajectory"}) for item_id, document in documents]
    return store_items(data, owner, items, wait=wait)


def store_items(data: DataAccess, owner: str, items: Sequence[NewItem], *, wait: bool = True) -> dict[str, Any]:
    """Check and store 1 to ``MAX_ITEMS_PER_CREATE`` trajectory, record and artifact items of ``owner`` in one
    transaction, then sync the scenarios that they name; return ``{owner, items, synced}``, without content.

    Each item's metadata passes ``created_metadata``, and its content follows the rules of its kind
    (``reef.storage.data.item_kinds``), which the store checks. ``wait`` is as in ``sync_touched``.
    """
    if not 1 <= len(items) <= MAX_ITEMS_PER_CREATE:
        raise ValueError(f"a create call holds 1 to {MAX_ITEMS_PER_CREATE} items")
    uses: dict[str, list[Use]] = {}
    created = [created_metadata(owner, item.metadata) for item in items]
    if data.trained_modalities is not None:
        for item, checked in zip(items, created, strict=True):
            # A record item holds the record's payload; the store checks the shape of its content.
            content = (
                item.content.get("payload")
                if checked["kind"] == "record" and isinstance(item.content, Mapping)
                else item.content
            )
            if (
                checked["kind"] in ("trajectory", "record")
                and isinstance(content, Mapping)
                and has_image_content(content)
            ):
                trains_images = "image" in data.trained_modalities
                if checked["kind"] == "record" or not trains_images:
                    raise ValueError(
                        f"item {item.item_id!r} holds an image, and the deployment does not train on images"
                        + (" of records" if trains_images else "")
                    )
                for part in image_parts(content):
                    try:
                        check_training_image(part)
                    except ValueError as exc:
                        raise ValueError(f"item {item.item_id!r} holds an image that cannot train: {exc}") from exc
    for checked in created:
        for scenario, split in checked["scenarios"].items():
            uses.setdefault(scenario, []).append(new_use(checked["kind"], split))
    check_uses(data, owner, uses)
    store = data.require_store()
    stored = store.create(owner, list(items))
    # A scenario that holds the trajectory set of a new trajectory uses it too.
    synced = sync_touched(data, owner, using_scenarios(store, owner, created), wait=wait)
    return {"owner": owner, "items": [item_json(item, content=False) for item in stored], "synced": synced}


def create_task_items(data: DataAccess, owner: str, archive: Path, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Create a task item for each Harbor task of the tar.gz ``archive``, each with ``metadata``; return them.

    Raise ``ValueError`` for an archive that ``unpack_task_archive`` refuses, and as ``create_task_directories``.
    """
    with tempfile.TemporaryDirectory(prefix="reef-task-items-") as work:
        return create_task_directories(data, owner, unpack_task_archive(archive, Path(work)), metadata)


def create_task_references(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Create task items by reference from ``{"tasks": [{"name", "digest"}], "metadata": {...}}``; return them.

    The client wrote each task directory, named ``name``, into the owner's partition of the task file store itself.
    Each item gets the directory's ``digest`` (``TaskFilesReference``), and the store copies no file. ``metadata``
    is optional and is as in ``create_task_directories``. Harbor's task loader does not read the directories: the
    client that wrote the files checked them. The response is ``{owner, items, synced}``, in name order, as for an
    archive.

    Raise ``ValueError`` for a body of another form, for 0 or more than ``MAX_TASKS_PER_UPLOAD`` tasks, for a name
    that is not a task name or a digest that is not a files digest, and as ``store_task_items``. Raise
    ``TaskFilesNotFoundError`` for a task that the owner's partition does not hold. Nothing is stored then.
    """
    tasks = body.get("tasks")
    if not body.keys() <= {"tasks", "metadata"} or not isinstance(tasks, list):
        raise ValueError("the body holds 'tasks', an array of {name, digest} objects, and optionally 'metadata'")
    if not 1 <= len(tasks) <= MAX_TASKS_PER_UPLOAD:
        raise ValueError(f"a create by reference holds 1 to {MAX_TASKS_PER_UPLOAD} tasks")
    references: list[tuple[str, TaskFilesReference]] = []
    for task in tasks:
        if not isinstance(task, Mapping) or task.keys() != {"name", "digest"}:
            raise ValueError("each task holds only 'name' and 'digest'")
        name = task["name"]
        if not isinstance(name, str) or not TASK_NAME_PATTERN.fullmatch(name):
            raise ValueError(f"{name!r} is not a task name: it must match {TASK_NAME_PATTERN.pattern}")
        try:
            references.append((name, TaskFilesReference(task["digest"])))
        except ValueError as exc:
            raise ValueError(f"task {name!r}: {exc}") from exc
    return store_task_items(data, owner, sorted(references), body.get("metadata", {}))


def replace_task_item(data: DataAccess, owner: str, item_id: str, archive: Path) -> dict[str, Any]:
    """Replace the files of the task item ``item_id`` of ``owner`` with the one task directory of the tar.gz
    ``archive``, then sync the scenarios that use it; return ``{owner, item, synced}``, without content.

    Each evaluation attempt reads the item's current files, so a retry and a new evaluation run the new ones.
    ``ItemNotFoundError`` for an unknown item; ``ValueError`` for an archive of no task or of several, for a directory
    that is not named ``item_id`` or that Harbor cannot load, and for an item of another kind. Nothing changes then.
    """
    with tempfile.TemporaryDirectory(prefix="reef-task-replace-") as work:
        directories = unpack_task_archive(archive, Path(work))
        if len(directories) != 1:
            raise ValueError(f"a task replace holds one task directory, not {len(directories)}")
        (directory,) = directories
        check_task_directories(directories)
        return replace_task_files(data, owner, item_id, directory)


def replace_task_reference(data: DataAccess, owner: str, item_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Replace the files of the task item ``item_id`` of ``owner`` by reference, from ``{"digest": ...}``; return
    ``{owner, item, synced}`` as ``replace_task_item`` does.

    The client wrote the new task directory, named ``item_id``, into the owner's partition of the task file store
    itself, and ``digest`` is its files digest. Harbor's task loader does not read it. ``ItemNotFoundError`` for an
    unknown item; ``TaskFilesNotFoundError`` for a directory that the partition does not hold; ``ValueError`` for a
    body of another form, a digest that is not a files digest, or an item of another kind. Nothing changes then.
    """
    if body.keys() != {"digest"}:
        raise ValueError("the body holds only 'digest', the files digest of the task directory")
    return replace_task_files(data, owner, item_id, TaskFilesReference(body["digest"]))


def replace_task_files(data: DataAccess, owner: str, item_id: str, files: Path | TaskFilesReference) -> dict[str, Any]:
    """Give the task item ``item_id`` of ``owner`` the files ``files`` (``DataStore.replace_task``), then sync the
    scenarios that use it; return ``{owner, item, synced}``, without content."""
    store = data.require_store()
    item = store.replace_task(owner, item_id, files)
    synced = sync_touched(data, owner, using_scenarios(store, owner, [item.metadata]))
    return {"owner": owner, "item": item_json(item, content=False), "synced": synced}


def check_task_directories(directories: Iterable[Path]) -> None:
    """Raise ``ValueError`` for a directory of ``directories`` that Harbor cannot load, naming it."""
    for directory in directories:
        try:
            HarborTaskLoader(directory)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{directory.name} is not a Harbor task: {exc}") from exc


def create_task_directories(
    data: DataAccess,
    owner: str,
    directories: Sequence[Path],
    metadata: Mapping[str, Any],
    *,
    wait: bool = True,
) -> dict[str, Any]:
    """Create a task item for each Harbor task directory of ``directories``, named after it, each with ``metadata``;
    return ``{owner, items, synced}`` as ``create_items`` does.

    Raise ``ValueError`` for a directory that Harbor cannot load, and as ``store_task_items``; nothing is stored
    then.
    """
    check_task_directories(directories)
    return store_task_items(
        data, owner, [(directory.name, directory) for directory in directories], metadata, wait=wait
    )


def store_task_items(
    data: DataAccess,
    owner: str,
    tasks: Sequence[tuple[str, Path | TaskFilesReference]],
    metadata: Mapping[str, Any],
    *,
    wait: bool = True,
) -> dict[str, Any]:
    """Create a task item for each ``(name, files)`` of ``tasks``, with the ID ``name``, the files ``files`` and
    ``metadata``; then sync the scenarios that use them. Return ``{owner, items, synced}`` as ``create_items`` does.

    ``metadata`` is the client's metadata for every task; its ``kind`` is ``task``. Raise ``ValueError`` for other
    metadata, for a scenario that cannot use the tasks (``check_uses``), and as ``DataStore.create``; nothing is
    stored then. ``wait`` is as in ``sync_touched``.
    """
    check_owner(owner)
    if not isinstance(metadata, Mapping) or metadata.get("kind", "task") != "task":
        raise ValueError("the metadata of task items is an object whose kind is task")
    scenarios = check_scenarios(metadata.get("scenarios", {}), "task")
    new_uses = {scenario: [new_use("task", split) for _ in tasks] for scenario, split in scenarios.items()}
    check_uses(data, owner, new_uses)
    store = data.require_store()
    stored = store.create(owner, [NewItem(name, files, {**metadata, "kind": "task"}) for name, files in tasks])
    used = using_scenarios(store, owner, [{**metadata, "kind": "task", "scenarios": scenarios}])
    synced = sync_touched(data, owner, used, wait=wait)
    return {"owner": owner, "items": [item_json(item, content=False) for item in stored], "synced": synced}


def requested_filter(fields: Mapping[str, object]) -> ItemFilter:
    """The ``ItemFilter`` of the filter fields of a data request: the query of ``GET data`` or the body of
    ``POST data/count``. Each key of ``FILTER_FIELDS`` is optional, and every other key of ``fields`` is a
    ``ValueError``.

    ``kind``, ``scenario``, ``split``, ``request_type``, ``benchmark``, ``trajectory_set`` and ``id_prefix`` are
    strings, the fields of the same name; empty strings for those fields are omitted. ``group_key`` and ``group_value``
    are kept as given and give ``group``: ``(group_key, group_value)``, with None when ``group_value`` is left out or
    null. Raise ``ValueError`` for a value that is not a string, ``group_value`` without ``group_key``, and a filter
    that ``ItemFilter`` refuses.
    """
    unknown = sorted(set(fields) - set(FILTER_FIELDS))
    if unknown:
        raise ValueError(f"unknown filter fields {unknown}; a filter has {', '.join(FILTER_FIELDS)}")
    for key, value in fields.items():
        if not isinstance(value, str) and not (key == "group_value" and value is None):
            raise ValueError(f"{key} must be a string")
    values = {
        key: value
        for key, value in fields.items()
        if isinstance(value, str) and (value or key in ("group_key", "group_value"))
    }
    kind, split = values.get("kind"), values.get("split")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLIT_NAMES)}, got {split!r}")
    group_key = values.get("group_key")
    if group_key is None and "group_value" in fields:
        raise ValueError("group_value needs group_key")
    return ItemFilter(
        kind=None if kind is None else KINDS[kind],
        scenario=values.get("scenario"),
        split=None if split is None else SPLITS[split],
        request_type=values.get("request_type"),
        group=None if group_key is None else (group_key, values.get("group_value")),
        benchmark=values.get("benchmark"),
        trajectory_set=values.get("trajectory_set"),
        id_prefix=values.get("id_prefix"),
    )


def query_items(
    data: DataAccess,
    owner: str,
    item_filter: ItemFilter,
    *,
    after: int,
    limit: int,
    content: bool,
    before: int | None = None,
) -> dict[str, Any]:
    """The items of ``owner`` in ``item_filter`` after ``after``, at most ``limit`` (``DataStore.query``):
    ``{owner, items, next}``, each item with its content when ``content`` (``item_json``), else without. With
    ``before``, the items come newest first, from the one just before ``before``.

    ``next`` is the ``after`` of the next page, or with ``before`` the ``before`` of the next page: the sequence of
    the page's last item. It is null after the last item.
    """
    found = data.require_store().query(owner, item_filter, after=after, limit=limit, content=content, before=before)
    return {
        "owner": owner,
        "items": [item_json(item, content=content) for item in found],
        "next": found[-1].sequence if len(found) == limit else None,
    }


def count_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """The number of items of ``owner`` in the filter of ``body`` (``requested_filter``): ``{owner, count}``. It is
    the number of items that a reader gets when it pages through ``GET data`` with the same filter to the end
    (``DataStore.count``)."""
    check_owner(owner)
    return {"owner": owner, "count": data.require_store().count(owner, requested_filter(body))}


def read_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """The items of ``owner`` that ``{"ids": [...], "content": false}`` names: ``{owner, items, missing}``.

    ``ids`` holds 1 to ``MAX_QUERY_LIMIT`` distinct item IDs, each a non-empty string. ``content``, a boolean that is
    false when left out, adds each item's content (``item_json``). ``items`` has each stored item once, in the order
    of ``ids``. ``missing`` has the IDs that name no item of ``owner``, in the order of ``ids``. So each ID is in
    exactly one of the two lists. Raise ``ValueError`` for another body.
    """
    check_owner(owner)
    ids, content = body.get("ids"), body.get("content", False)
    if not body.keys() <= {"ids", "content"} or not isinstance(ids, list) or not isinstance(content, bool):
        raise ValueError("the body holds 'ids', an array of item IDs, and optionally 'content', a boolean")
    if not 1 <= len(ids) <= MAX_QUERY_LIMIT:
        raise ValueError(f"a read names 1 to {MAX_QUERY_LIMIT} items")
    if any(not isinstance(item_id, str) or not item_id for item_id in ids):
        raise ValueError("each item ID is a non-empty string")
    repeated = sorted(item_id for item_id, count in Counter(ids).items() if count > 1)
    if repeated:
        raise ValueError(f"a read names each item once; repeated: {repeated}")
    found = data.require_store().read_many(owner, ids, content=content)
    stored = {item.item_id for item in found}
    return {
        "owner": owner,
        "items": [item_json(item, content=content) for item in found],
        "missing": [item_id for item_id in ids if item_id not in stored],
    }


def group_items(
    data: DataAccess, owner: str, *, kind: str | None, key: str, scenario: str | None, before: int | None, limit: int
) -> dict[str, Any]:
    """The groups of the items of ``owner`` and ``kind`` by the metadata key ``key`` (``DataStore.groups``), only of
    the items that ``scenario`` uses if it is given, newest first: ``{owner, groups, next}``. Each group is
    ``{value, item_count, first_sequence, last_sequence, metadata}``.

    ``next`` is the ``before`` of the next page, or null after the last group.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    found = data.require_store().groups(
        owner, kind=KINDS[kind], key=key, scenario=scenario, before=before, limit=limit
    )
    return {
        "owner": owner,
        "groups": [
            {
                "value": group.value,
                "item_count": group.item_count,
                "first_sequence": group.first_sequence,
                "last_sequence": group.last_sequence,
                "metadata": dict(group.metadata),
            }
            for group in found
        ],
        "next": found[-1].first_sequence if len(found) == limit else None,
    }


def set_listing(
    data: DataAccess,
    owner: str,
    *,
    kind: str,
    scenario: str | None,
    before: int | None,
    before_name: str | None,
    limit: int,
) -> dict[str, Any]:
    """The sets of ``kind`` that have an item of ``owner`` (``DataStore.sets``), with only the items that
    ``scenario`` uses when it is given, newest first: ``{owner, sets, next, next_name}``. Each set is ``{kind, name,
    item_count, first_sequence, last_sequence, metadata, source_key, attributes, created_at}``, where ``metadata`` is
    the metadata of its first item. ``source_key``, ``attributes`` and ``created_at`` are those of the stored set
    (``StoredSet``), or null for a set that has none.

    ``next`` and ``next_name`` are the ``before`` and the ``before_name`` of the next page, or null after the last
    set. A caller that gives both gets each set once. A caller that gives only ``next`` misses each other set that
    begins with the same item as the last set of the page.
    """
    store = data.require_store()
    found = store.sets(owner, kind, scenario=scenario, before=before, before_name=before_name, limit=limit)
    names = [group.value for group in found if group.value is not None]
    stored = {each.name: each for each in store.stored_sets.read(owner, kind, names=names)} if names else {}
    no_object: dict[str, Any] = {"source_key": None, "attributes": None, "created_at": None}
    return {
        "owner": owner,
        "sets": [
            {
                "kind": kind,
                "name": group.value,
                "item_count": group.item_count,
                "first_sequence": group.first_sequence,
                "last_sequence": group.last_sequence,
                "metadata": dict(group.metadata),
                **(stored_set_fields(stored[group.value]) if group.value in stored else no_object),
            }
            for group in found
        ],
        "next": found[-1].first_sequence if len(found) == limit else None,
        "next_name": found[-1].value if len(found) == limit else None,
    }


def stored_set_fields(stored: StoredSet) -> dict[str, Any]:
    """The fields of ``stored`` that a set of a listing shows beside its name: ``{source_key, attributes,
    created_at}``."""
    return {"source_key": stored.source_key, "attributes": dict(stored.attributes), "created_at": stored.created_at}


def create_stored_set(data: DataAccess, owner: str, kind: str, body: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Make a stored set of ``kind`` for ``owner`` from the body ``{name?, source_key?, attributes?}``
    (``StoredSets.create``). Return ``{owner, kind, name, source_key, attributes, created_at}`` and
    whether the call made the set: False when the owner had a set with this name or this source key, which the
    answer then is. ``ValueError`` for another key, or for a value that ``create_set`` refuses."""
    unknown = sorted(set(body) - {"name", "source_key", "attributes"})
    if unknown:
        raise ValueError(f"a set is {{name, source_key, attributes}}, got {', '.join(unknown)}")
    stored, created = data.require_store().stored_sets.create(
        owner, kind, name=body.get("name"), source_key=body.get("source_key"), attributes=body.get("attributes")
    )
    return {"owner": owner, **stored.to_json()}, created


def read_stored_sets(
    data: DataAccess, owner: str, kind: str, *, source_key: str | None = None, names: Sequence[str] = ()
) -> dict[str, Any]:
    """The stored sets of ``kind`` of ``owner`` (``create_stored_set``), as ``{owner, sets, next, next_name}``: the one
    set with ``source_key``, or the sets among ``names``. A source key or a name without a stored set gives no entry.
    The answer has every set, so ``next`` and ``next_name``, the keys of ``set_listing``, are None. ``ValueError`` for
    more than ``MAX_QUERY_LIMIT`` names."""
    if len(names) > MAX_QUERY_LIMIT:
        raise ValueError(f"a read of sets names at most {MAX_QUERY_LIMIT} sets")
    store = data.require_store()
    found = (
        store.stored_sets.read(owner, kind, source_key=source_key)
        if source_key
        else store.stored_sets.read(owner, kind, names=list(names))
    )
    return {"owner": owner, "sets": [stored.to_json() for stored in found], "next": None, "next_name": None}


def read_stored_set(data: DataAccess, owner: str, kind: str, name: str) -> dict[str, Any]:
    """The stored set ``name`` of ``kind`` of ``owner`` (``create_stored_set``); ``SetNotFoundError`` when the owner
    has no stored set of this name, also when items name it."""
    found = data.require_store().stored_sets.read(owner, kind, names=[name])
    if not found:
        raise SetNotFoundError(f"{owner} has no stored {kind} {name!r}")
    return {"owner": owner, **found[0].to_json()}


def update_stored_set(data: DataAccess, owner: str, kind: str, name: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Replace the attributes of the stored set ``name`` of ``kind`` of ``owner`` with ``attributes`` of the body
    ``{attributes}`` (``StoredSets.update``), and return the set (``create_stored_set``). ``SetNotFoundError``
    for an unknown set, and ``ValueError`` for another body."""
    if set(body) != {"attributes"}:
        raise ValueError("an update of a set is {attributes}")
    stored = data.require_store().stored_sets.update(owner, kind, name, body["attributes"])
    if stored is None:
        raise SetNotFoundError(f"{owner} has no stored {kind} {name!r}")
    return {"owner": owner, **stored.to_json()}


def read_item(data: DataAccess, owner: str, item_id: str) -> dict[str, Any]:
    """One item of ``owner`` with its content; ``ItemNotFoundError`` for an unknown ID."""
    item = data.require_store().read(owner, item_id)
    if item is None:
        raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
    return {"owner": owner, **item_json(item, content=True)}


def update_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Apply ``{"ids": [...], "patch": {...}, "wait": bool}``, one JSON merge patch on each item's metadata; return
    the items. ``wait`` is optional, true by default, and is as in ``sync_touched``.

    The scenarios that the patch adds to an item, or moves to another split, are checked first. Each scenario named in
    ``patch["scenarios"]``, each scenario whose use of an item changes, and each scenario that holds a set named in
    ``patch`` or that an item joins or leaves syncs (``changed_use_scenarios``). Raise ``ItemNotFoundError`` for an
    unknown ID and ``ValueError`` for another body or for a patch that ``patched_metadata`` refuses.
    """
    check_owner(owner)
    ids, patch, wait = body.get("ids"), body.get("patch"), body.get("wait", True)
    if (
        body.keys() - {"wait"} != {"ids", "patch"}
        or not isinstance(ids, list)
        or not isinstance(patch, Mapping)
        or not isinstance(wait, bool)
    ):
        raise ValueError(
            "the body holds only 'ids', an array of item IDs, 'patch', a JSON merge patch, and an optional 'wait', "
            "a boolean"
        )
    if not 1 <= len(ids) <= MAX_QUERY_LIMIT:
        raise ValueError(f"an update names 1 to {MAX_QUERY_LIMIT} items")
    store = data.require_store()
    current = touched_items(store, owner, ids)
    uses: dict[str, list[Use]] = {}
    preview: list[StoredItem] = []
    for item in current:
        patched = patched_metadata(item.metadata, patch)
        preview.append(replace(item, metadata=patched))
        after = patched["scenarios"]
        for scenario, split in after.items():
            if item.scenarios.get(scenario) != split:
                uses.setdefault(scenario, []).append(new_use(item.kind, split))
    check_uses(data, owner, uses)
    # Validate named scenarios before writing so an invalid key cannot commit metadata without syncing.
    scenarios_patch = patch.get("scenarios")
    named_scenarios = (
        {require_text(scenario, "scenario") for scenario in scenarios_patch}
        if isinstance(scenarios_patch, Mapping)
        else set()
    )
    named_sets = {
        set_kind: {name for name in values if isinstance(name, str)}
        for set_kind, key in SET_KEYS.items()
        if isinstance(values := patch.get(key), list)
    }
    # Look up holders before writing so a lookup failure leaves the write unapplied, and union any extra transition
    # observed in the committed rows.
    touched = changed_use_scenarios(store, owner, current, preview, named_sets, named_scenarios)
    updated = store.update(owner, ids, patch)
    written = {item.item_id: item for item in updated}
    if any(
        item.scenarios != written[item.item_id].scenarios
        or held_sets(item.metadata) != held_sets(written[item.item_id].metadata)
        for item in preview
    ):
        touched |= changed_use_scenarios(store, owner, preview, updated)
    synced = sync_touched(data, owner, touched, wait=wait)
    return {"owner": owner, "items": [item_json(item, content=False) for item in updated], "synced": synced}


def update_item_lists(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Apply ``{"ids": [...], "lists": {key: {add, remove}}, "wait": bool}``: add values to the list under each key
    of each item's metadata, and remove values from it, in one transaction (``DataStore.update_lists``, RFC #1843);
    return the items. ``wait`` is optional, true by default, and is as in ``sync_touched``.

    Each value of ``lists`` is a ``ListChange`` (``ListChange.from_json``). The other keys of the metadata stay. Only
    the scenarios whose uses the write changes sync (``changed_use_scenarios``), as after ``update_items``. Raise
    ``ItemNotFoundError`` for an unknown ID, and ``ValueError`` for another body, for a key whose value is not a list,
    or for a list that ``patched_metadata`` refuses.
    """
    check_owner(owner)
    ids, lists, wait = body.get("ids"), body.get("lists"), body.get("wait", True)
    if (
        body.keys() - {"wait"} != {"ids", "lists"}
        or not isinstance(ids, list)
        or not isinstance(lists, Mapping)
        or not lists
        or not isinstance(wait, bool)
    ):
        raise ValueError(
            "the body holds only 'ids', an array of item IDs, 'lists', an object from metadata key to {add, remove}, "
            "and an optional 'wait', a boolean"
        )
    if not 1 <= len(ids) <= MAX_QUERY_LIMIT:
        raise ValueError(f"an update names 1 to {MAX_QUERY_LIMIT} items")
    changes = {key: ListChange.from_json(change) for key, change in lists.items()}
    store = data.require_store()
    current = touched_items(store, owner, ids)
    for item in current:
        # Refuse a change that gives metadata that a change may not give before the write.
        patched_metadata(item.metadata, changed_lists(item.metadata, changes))
    # Each named set counts as changed, so that its holders sync also when another writer changes the item between
    # the read above and the write.
    named = {
        set_kind: {*changes[key].added, *changes[key].removed} for set_kind, key in SET_KEYS.items() if key in changes
    }
    updated = store.update_lists(owner, ids, changes)
    touched = changed_use_scenarios(store, owner, current, updated, named)
    synced = sync_touched(data, owner, touched, wait=wait)
    return {"owner": owner, "items": [item_json(item, content=False) for item in updated], "synced": synced}


def changed_use_scenarios(
    store: DataStore,
    owner: str,
    before: Sequence[StoredItem],
    after: Sequence[StoredItem],
    named: Mapping[str, Iterable[str]] | None = None,
    named_scenarios: Iterable[str] = (),
) -> set[str]:
    """The scenarios whose uses a metadata change of items of ``owner`` changes, from each item in ``before``, read
    before the write, and the same item in ``after``, as the write returns it. ``after`` holds each item of
    ``before``. ``named`` maps a set kind (a key of ``SET_KEYS``) to more sets that count as changed, and
    ``named_scenarios`` holds more scenarios that always sync.

    A scenario is in the result when it is in ``named_scenarios``, when an item gets or loses its entry in
    ``scenarios``, or moves to another split, when it holds a set that an item joins or leaves (``held_sets``), and
    when it holds a set of ``named``. A scenario that only keeps its uses of the items is not in the result.
    """
    written = {item.item_id: item for item in after}
    scenarios: set[str] = set(named_scenarios)
    sets: dict[str, set[str]] = {set_kind: set(names) for set_kind, names in (named or {}).items()}
    for item in before:
        new = written[item.item_id]
        changed_splits = item.scenarios.items() ^ new.scenarios.items()
        scenarios.update(scenario for scenario, _ in changed_splits)
        kind, old_names = held_sets(item.metadata) or ("", ())
        _, new_names = held_sets(new.metadata) or ("", ())
        sets.setdefault(kind, set()).update(set(old_names) ^ set(new_names))
    for set_kind, set_names in sorted(sets.items()):
        if set_names:
            scenarios.update(store.holds.holders(owner, set_kind, sorted(set_names)))
    return scenarios


def delete_item(data: DataAccess, owner: str, item_id: str) -> dict[str, Any]:
    """Delete one item of ``owner``; the scenarios that used it lose its upload. ``ItemNotFoundError`` if unknown.

    The item becomes a deleted item of ``owner`` (``DataStore.delete``): ``restore_items`` brings it back until
    ``purge_item`` or the store's purge after ``DELETED_ITEM_TTL_SECONDS`` removes it.

    Raise ``ValueError`` for the artifact item of an artifact that a scenario of ``owner`` made while the scenario
    exists: the next artifact copy would make the item again (``reef.storage.data.artifact_items``).
    """
    store = data.require_store()
    items = touched_items(store, owner, [item_id])
    check_deletes(data, owner, items)
    touched = using_scenarios(store, owner, [item.metadata for item in items])
    store.delete(owner, item_id)
    synced = sync_touched(data, owner, touched)
    return {"owner": owner, "id": item_id, "deleted": True, "synced": synced}


def delete_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Delete the items of ``{"ids": [...]}`` as ``delete_item`` does, all or none, and sync each scenario that used
    one of them once. Return ``{owner, deleted, synced}``, with the number of deleted items.

    Raise ``ItemNotFoundError`` for an unknown ID, and ``ValueError`` for another body or for an artifact item that
    ``delete_item`` refuses.
    """
    check_owner(owner)
    ids = body.get("ids")
    if body.keys() != {"ids"} or not isinstance(ids, list):
        raise ValueError("the body holds only 'ids', an array of item IDs")
    if not 1 <= len(ids) <= MAX_QUERY_LIMIT:
        raise ValueError(f"a delete names 1 to {MAX_QUERY_LIMIT} items")
    store = data.require_store()
    items = touched_items(store, owner, ids)
    check_deletes(data, owner, items)
    # Read the holders before the write, so that a failed read leaves the items. Add those of the deleted metadata,
    # which another writer can have changed.
    touched = using_scenarios(store, owner, [item.metadata for item in items])
    deleted = store.delete_many(owner, [item.item_id for item in items])
    touched |= using_scenarios(store, owner, [item.metadata for item in deleted])
    return {"owner": owner, "deleted": len(deleted), "synced": sync_touched(data, owner, touched)}


def check_deletes(data: DataAccess, owner: str, items: Iterable[StoredItem]) -> None:
    """Raise ``ValueError`` when ``items`` has the artifact item of an artifact that an existing scenario of
    ``owner`` made."""
    for item in items:
        if item.kind != "artifact" or "origin" not in item.metadata:
            continue
        made_by = item.metadata["origin"]["scenario"]
        if data.scenarios.scenario_owner(made_by) == owner:
            raise ValueError(
                f"artifact item {item.item_id!r} lists an artifact of scenario {made_by!r}, which still exists"
            )


def deleted_item_json(deleted: DeletedItem) -> dict[str, Any]:
    """A deleted item as JSON: ``item_json`` of its item without content, and ``deleted_at`` and ``purge_at``, in
    seconds since the epoch."""
    return {
        **item_json(deleted.item, content=False),
        "deleted_at": deleted.deleted_at,
        "purge_at": deleted.deleted_at + DELETED_ITEM_TTL_SECONDS,
    }


def deleted_listing(
    data: DataAccess, owner: str, *, kind: str | None, before: int | None, limit: int
) -> dict[str, Any]:
    """The deleted items of ``owner`` (``DataStore.deleted_items``), of ``kind`` when it is given, newest item
    first: ``{owner, items, next}``. Each item is ``deleted_item_json``. ``next`` is the ``before`` of the next
    page, or null after the last item."""
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    found = data.require_store().deleted_items.page(
        owner, kind=None if kind is None else KINDS[kind], before=before, limit=limit
    )
    return {
        "owner": owner,
        "items": [deleted_item_json(deleted) for deleted in found],
        "next": found[-1].item.sequence if len(found) == limit else None,
    }


def restore_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Restore the deleted items of ``{"ids": [...]}``, all or none; return them, without content.

    The scenarios that the items name in ``scenarios`` are checked as for an update, and each scenario that uses a
    restored item, also by the hold of one of its sets, syncs. Raise ``ItemNotFoundError`` for an ID without a
    deleted item, and ``ItemConflictError`` for an ID that the owner stores as an item.
    """
    check_owner(owner)
    ids = body.get("ids")
    if body.keys() != {"ids"} or not isinstance(ids, list):
        raise ValueError("the body holds only 'ids', an array of item IDs")
    if not 1 <= len(ids) <= MAX_QUERY_LIMIT:
        raise ValueError(f"a restore names 1 to {MAX_QUERY_LIMIT} items")
    item_ids: list[str] = []
    for item_id in dict.fromkeys(ids):
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("an item ID is a non-empty string")
        item_ids.append(item_id)
    store = data.require_store()
    found = {deleted.item.item_id: deleted.item for deleted in store.deleted_items.read(owner, item_ids)}
    missing = [item_id for item_id in item_ids if item_id not in found]
    if missing:
        raise ItemNotFoundError(f"{owner!r} has no deleted item {missing[0]!r}")
    uses: dict[str, list[Use]] = {}
    for item in found.values():
        for scenario, split in item.scenarios.items():
            uses.setdefault(scenario, []).append(new_use(item.kind, split))
    check_uses(data, owner, uses)
    restored = store.deleted_items.restore(owner, item_ids)
    synced = sync_touched(data, owner, using_scenarios(store, owner, [item.metadata for item in restored]))
    return {"owner": owner, "items": [item_json(item, content=False) for item in restored], "synced": synced}


def purge_item(data: DataAccess, owner: str, item_id: str) -> dict[str, Any]:
    """Remove the deleted item ``item_id`` of ``owner`` for good; ``ItemNotFoundError`` when there is none."""
    if not data.require_store().deleted_items.purge(owner, item_id):
        raise ItemNotFoundError(f"{owner!r} has no deleted item {item_id!r}")
    return {"owner": owner, "id": item_id, "purged": True}


def touched_items(store: DataStore, owner: str, ids: Sequence[object]) -> list[StoredItem]:
    """The stored items of ``ids``, without content, each once, in the order given, from one read; ``ValueError``
    for a bad ID, ``ItemNotFoundError`` if unknown."""
    # The check comes before the removal of repeated IDs, which hashes each ID.
    item_ids = [item_id for item_id in ids if isinstance(item_id, str) and item_id]
    if len(item_ids) != len(ids):
        raise ValueError("an item ID is a non-empty string")
    item_ids = list(dict.fromkeys(item_ids))
    found = {item.item_id: item for item in store.read_many(owner, item_ids, content=False)}
    missing = [item_id for item_id in item_ids if item_id not in found]
    if missing:
        raise ItemNotFoundError(f"{owner!r} stores no item {missing[0]!r}")
    return [found[item_id] for item_id in item_ids]


def parsed_metadata(text: str | None) -> Mapping[str, Any]:
    """The JSON object of the ``metadata`` query parameter of a task create call; ``{}`` when it is not given."""
    if text is None:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"metadata is not JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("metadata must be a JSON object")
    return value


__all__ = [
    "FILTER_FIELDS",
    "MAX_ITEMS_PER_CREATE",
    "SYNC_WAIT_SECONDS",
    "check_task_directories",
    "count_items",
    "create_items",
    "create_stored_set",
    "create_task_directories",
    "create_task_items",
    "create_task_references",
    "create_trajectory_items",
    "delete_item",
    "delete_items",
    "deleted_item_json",
    "deleted_listing",
    "item_json",
    "jsonl_trajectories",
    "parsed_metadata",
    "purge_item",
    "query_items",
    "read_item",
    "read_items",
    "read_stored_set",
    "read_stored_sets",
    "replace_task_files",
    "replace_task_item",
    "replace_task_reference",
    "requested_filter",
    "restore_items",
    "set_listing",
    "store_items",
    "update_item_lists",
    "update_items",
    "update_stored_set",
]
