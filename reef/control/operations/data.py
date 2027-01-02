"""Transport-independent handling of the data routes (RFC #1028).

A client creates, reads, queries, updates and deletes the data items of one owner. Task-item operations live in
``reef.control.operations.data_tasks``; stored-set and deleted-item recovery operations live in
``reef.control.operations.data_sets``. No aiohttp types appear here. ``reef.control.api.routes.data`` adapts it to
HTTP.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from reef.control.data_access import DataAccess
from reef.control.operations.item_ends import ItemEnds
from reef.core.values import finite_json_number, reject_json_constant
from reef.core.work.data import (
    ITEM_KINDS,
    MAX_ITEMS_PER_CREATE,
    MAX_QUERY_LIMIT,
    ItemKind,
    check_owner,
    check_set_instances,
)
from reef.protocol.base import require_text
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.images import check_training_image, has_image_content, image_parts
from reef.storage.data.items import (
    ItemNotFoundError,
    ItemRevisionConflictError,
    NewItem,
    StoredItem,
    check_expected_revisions,
)
from reef.storage.data.metadata import ListChange, changed_lists, check_item_id, created_metadata, patched_metadata
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import SET_KEYS, check_expected_instances, held_sets
from reef.storage.data.store import DataStore
from reef.storage.data.sync import request_data_sync
from reef.storage.data.tasks import SPLIT_NAMES, SplitName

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


def item_json(item: StoredItem, *, content: bool) -> dict[str, Any]:
    """An item as JSON: ``{id, sequence, digest, metadata, metadata_revision}``, and ``content`` when asked (null for
    a task)."""
    metadata = dict(item.metadata)
    value: dict[str, Any] = {
        "id": item.item_id,
        "sequence": item.sequence,
        "digest": item.digest,
        "metadata": metadata,
        "metadata_revision": item.metadata_revision,
    }
    if content:
        value["content"] = None if item.content is None else dict(item.content)
    return value


@dataclass(frozen=True)
class Use:
    """One item that one scenario is to use in a split other than before.

    Values: ``trajectory`` is True exactly for a trajectory item.

    Purpose: a write collects the new uses of each scenario, and ``check_uses`` checks them before the write.
    """

    trajectory: bool


def new_use(kind: str) -> Use:
    return Use(kind == "trajectory")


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


@dataclass(frozen=True)
class DataWrite:
    """A committed data write, whose syncs control may still run.

    Values: ``receipt`` is the answer of the write without ``synced``. ``sync_ids`` has the ``data_sync`` items that the
    write asked for (``sync_touched``). ``wait`` is whether the client wants to wait for them.

    Purpose: the data operations return it from their thread, and the route finishes it on the event loop.
    """

    receipt: Mapping[str, Any]
    sync_ids: frozenset[str] = frozenset()
    wait: bool = True

    async def answer(self, syncs: ItemEnds) -> dict[str, Any]:
        """The answer of the write, with ``synced``: whether every sync ended, within ``SYNC_WAIT_SECONDS`` when
        ``wait``, or at once otherwise. ``syncs`` waits for the items of ``DATA_SYNC_QUEUE``."""
        if self.wait:
            ended = await syncs.wait(self.sync_ids, SYNC_WAIT_SECONDS)
        else:
            ended = await syncs.ended_now(self.sync_ids)
        # A sync item that is gone has ended.
        return {**self.receipt, "synced": self.sync_ids <= ended.keys()}


def sync_touched(data: DataAccess, owner: str, scenarios: Iterable[str]) -> frozenset[str]:
    """Ask control to sync each scenario in ``scenarios`` with the items of ``owner``; return the IDs of the
    ``data_sync`` items that run the syncs. Do not wait for them on this thread: control can need it."""
    return frozenset(request_data_sync(data.queue, owner, scenario).id for scenario in sorted(set(scenarios)))


def repair_sync(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Queue a wake for one known scenario without loading it or modifying any data."""
    check_owner(owner)
    store = data.require_store()
    if body.keys() != {"scenario"}:
        raise ValueError("a sync names one scenario")
    scenario = check_owner(body["scenario"])
    if data.scenarios.scenario_owner(scenario) != owner:
        raise ItemNotFoundError("no such scenario for this owner")
    recorded = store.uses.request_sync(owner, scenario)
    item = request_data_sync(data.queue, owner, scenario)
    return {"owner": owner, "scenario": scenario, "sync_id": item.id, "recorded": recorded}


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
        data.scenarios.check_use(scenario, any(use.trajectory for use in scenario_uses))


def create_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> DataWrite:
    """Create record and artifact items from ``{"items": [{"id", "content", "metadata"}], "set_instances"?}``;
    return them.

    1 to ``MAX_ITEMS_PER_CREATE`` items, whose content follows the rules of their kind
    (``reef.storage.data.item_kinds``). A trajectory comes as JSON Lines (``create_trajectory_items``), and a task needs its files
    (``create_task_items``), so this call refuses both. ``set_instances`` is as in ``store_items``. The response is
    ``{owner, items, synced}``, without content.
    """
    check_owner(owner)
    entries = body.get("items")
    if body.keys() - {"set_instances"} != {"items"} or not isinstance(entries, list):
        raise ValueError(
            "the body holds 'items', an array of {id, content, metadata} objects, and optionally 'set_instances'"
        )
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
    # A key with null is refused: only a missing key checks nothing.
    set_instances = check_set_instances(body["set_instances"]) if "set_instances" in body else None
    return store_items(data, owner, items, set_instances=set_instances)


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
                document = json.loads(line, parse_float=finite_json_number, parse_constant=reject_json_constant)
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
    set_instances: Mapping[str, Mapping[str, str]] | None = None,
) -> DataWrite:
    """Create a trajectory item for each ATIF document of ``documents`` (``jsonl_trajectories``), each with
    ``metadata``, whose ``kind`` is ``trajectory``; return ``{owner, items, synced}`` as ``store_items`` does.
    ``set_instances`` is as in ``store_items``."""
    check_owner(owner)
    if not isinstance(metadata, Mapping) or metadata.get("kind", "trajectory") != "trajectory":
        raise ValueError("the metadata of trajectory items is an object whose kind is trajectory")
    items = [NewItem(item_id, document, {**metadata, "kind": "trajectory"}) for item_id, document in documents]
    return store_items(data, owner, items, set_instances=set_instances)


def check_items(
    data: DataAccess,
    owner: str,
    items: Sequence[NewItem],
    set_instances: Mapping[str, Mapping[str, str]] | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]] | None]:
    """Check uses, image support and set instance inputs for uploads and worker publications alike."""
    if not 1 <= len(items) <= MAX_ITEMS_PER_CREATE:
        raise ValueError(f"a create call holds 1 to {MAX_ITEMS_PER_CREATE} items")
    uses: dict[str, list[Use]] = {}
    created = [created_metadata(owner, item.metadata) for item in items]
    expected = None if set_instances is None else check_expected_instances(set_instances, created)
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
        for scenario in checked["scenarios"]:
            uses.setdefault(scenario, []).append(new_use(checked["kind"]))
    check_uses(data, owner, uses)
    return created, expected


def store_items(
    data: DataAccess,
    owner: str,
    items: Sequence[NewItem],
    *,
    set_instances: Mapping[str, Mapping[str, str]] | None = None,
) -> DataWrite:
    """Check and store 1 to ``MAX_ITEMS_PER_CREATE`` trajectory, record and artifact items of ``owner`` in one
    transaction, then sync the scenarios that they name; return ``{owner, items, synced}``, without content.

    Each item's metadata passes ``created_metadata``, and its content follows the rules of its kind
    (``reef.storage.data.item_kinds``), which the store checks. ``set_instances`` is None, or the instance ID that the
    client read for each of some stored sets of the items (``check_expected_instances``, RFC #2953): the store then
    stores the items only while each set has that instance, else ``SetRevisionConflictError``.
    """
    created, expected = check_items(data, owner, items, set_instances)
    store = data.require_store()
    # A store plugin whose create lacks the keyword still serves a create without set_instances.
    if expected is None:
        stored = store.create(owner, list(items))
    else:
        stored = store.create(owner, list(items), expected_instance_ids=expected)
    # A scenario that holds the trajectory set of a new trajectory uses it too.
    syncs = sync_touched(data, owner, using_scenarios(store, owner, created))
    return DataWrite({"owner": owner, "items": [item_json(item, content=False) for item in stored]}, syncs)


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
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """The items of ``owner`` in ``item_filter`` after ``after``, at most ``limit`` (``DataStore.query``):
    ``{owner, items, next}``, each item with its content when ``content`` (``item_json``), else without. With
    ``before``, the items come newest first, from the one just before ``before``.

    ``next`` is the ``after`` of the next page, or with ``before`` the ``before`` of the next page: the sequence of
    the page's last item. It is null after the last item. ``max_bytes`` ends the page before the item that would pass
    it (``DataStore.query``). Then a page shorter than ``limit`` can have a ``next``, and the store tells whether an
    item follows.
    """
    store = data.require_store()
    # A store plugin whose query lacks max_bytes still serves a page without it.
    if max_bytes is None:
        found = store.query(owner, item_filter, after=after, limit=limit, content=content, before=before)
    else:
        found = store.query(
            owner, item_filter, after=after, limit=limit, content=content, before=before, max_bytes=max_bytes
        )
    last = found[-1].sequence if found else None
    more = len(found) == limit
    if max_bytes is not None and last is not None and not more:
        start, end = (last, None) if before is None else (after, last)
        more = bool(store.query(owner, item_filter, after=start, limit=1, content=False, before=end))
    return {
        "owner": owner,
        "items": [item_json(item, content=content) for item in found],
        "next": last if more else None,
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


def read_item(data: DataAccess, owner: str, item_id: str, *, reference: bool = False) -> dict[str, Any]:
    """One item of ``owner`` with its content; ``ItemNotFoundError`` for an unknown ID."""
    store = data.require_store()
    item = store.read_reference(owner, item_id) if reference else store.read(owner, item_id)
    if item is None:
        raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
    return {"owner": owner, **item_json(item, content=True)}


def update_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> DataWrite:
    """Apply ``{"ids": [...], "patch": {...}, "wait": bool, "expected_revisions": {...}}``, one JSON merge patch on
    each item's metadata; return the items. ``wait`` is optional, true by default, and is as in ``DataWrite``.
    ``expected_revisions`` is optional (RFC #3475): when present, each named item's current ``metadata_revision`` must
    match or the whole batch fails with ``ItemRevisionConflictError`` (HTTP 412).

    The scenarios that the patch adds to an item, or moves to another split, are checked first. Each scenario named in
    ``patch["scenarios"]``, each scenario whose use of an item changes, and each scenario that holds a set named in
    ``patch`` or that an item joins or leaves syncs (``changed_use_scenarios``). Raise ``ItemNotFoundError`` for an
    unknown ID and ``ValueError`` for another body or for a patch that ``patched_metadata`` refuses.
    """
    check_owner(owner)
    ids, patch, wait = body.get("ids"), body.get("patch"), body.get("wait", True)
    if (
        body.keys() - {"wait", "expected_revisions"} != {"ids", "patch"}
        or not isinstance(ids, list)
        or not isinstance(patch, Mapping)
        or not isinstance(wait, bool)
    ):
        raise ValueError(
            "the body holds only 'ids', an array of item IDs, 'patch', a JSON merge patch, and optional 'wait' "
            "and 'expected_revisions'"
        )
    if not 1 <= len(ids) <= MAX_QUERY_LIMIT:
        raise ValueError(f"an update names 1 to {MAX_QUERY_LIMIT} items")
    item_ids = validated_item_ids(ids)
    expected_revisions = (
        check_expected_revisions(item_ids, body["expected_revisions"]) if "expected_revisions" in body else None
    )
    store = data.require_store()
    current = (
        touched_items(store, owner, item_ids, expected_revisions=expected_revisions)
        if expected_revisions is not None
        else touched_items(store, owner, item_ids)
    )
    uses: dict[str, list[Use]] = {}
    preview: list[StoredItem] = []
    for item in current:
        patched = patched_metadata(item.metadata, patch)
        preview.append(replace(item, metadata=patched))
        after = patched["scenarios"]
        for scenario, split in after.items():
            if item.scenarios.get(scenario) != split:
                uses.setdefault(scenario, []).append(new_use(item.kind))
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
    # A store plugin whose update lacks the keyword still serves an unconditional update.
    if expected_revisions is not None:
        updated = store.update(owner, item_ids, patch, expected_revisions=expected_revisions)
    else:
        updated = store.update(owner, item_ids, patch)
    written = {item.item_id: item for item in updated}
    if any(
        item.scenarios != written[item.item_id].scenarios
        or held_sets(item.metadata) != held_sets(written[item.item_id].metadata)
        for item in preview
    ):
        touched |= changed_use_scenarios(store, owner, preview, updated)
    receipt = {"owner": owner, "items": [item_json(item, content=False) for item in updated]}
    return DataWrite(receipt, sync_touched(data, owner, touched), wait)


def update_item_lists(data: DataAccess, owner: str, body: Mapping[str, Any]) -> DataWrite:
    """Apply ``{"ids": [...], "lists": {key: {add, remove}}, "wait": bool, "expected_revisions": {...}}``: add values
    to the list under each key of each item's metadata, and remove values from it, in one transaction
    (``DataStore.update_lists``, RFC #1843); return the items. ``wait`` is optional, true by default, and is as in
    ``DataWrite``. ``expected_revisions`` is optional (RFC #3475), checked atomically as in ``update_items``.

    Each value of ``lists`` is a ``ListChange`` (``ListChange.from_json``). The other keys of the metadata stay. Only
    the scenarios whose uses the write changes sync (``changed_use_scenarios``), as after ``update_items``. Raise
    ``ItemNotFoundError`` for an unknown ID, and ``ValueError`` for another body, for a key whose value is not a list,
    or for a list that ``patched_metadata`` refuses.
    """
    check_owner(owner)
    ids, lists, wait = body.get("ids"), body.get("lists"), body.get("wait", True)
    if (
        body.keys() - {"wait", "expected_revisions"} != {"ids", "lists"}
        or not isinstance(ids, list)
        or not isinstance(lists, Mapping)
        or not lists
        or not isinstance(wait, bool)
    ):
        raise ValueError(
            "the body holds only 'ids', an array of item IDs, 'lists', an object from metadata key to {add, remove}, "
            "and optional 'wait' and 'expected_revisions'"
        )
    if not 1 <= len(ids) <= MAX_QUERY_LIMIT:
        raise ValueError(f"an update names 1 to {MAX_QUERY_LIMIT} items")
    item_ids = validated_item_ids(ids)
    expected_revisions = (
        check_expected_revisions(item_ids, body["expected_revisions"]) if "expected_revisions" in body else None
    )
    changes = {key: ListChange.from_json(change) for key, change in lists.items()}
    store = data.require_store()
    current = (
        touched_items(store, owner, item_ids, expected_revisions=expected_revisions)
        if expected_revisions is not None
        else touched_items(store, owner, item_ids)
    )
    for item in current:
        # Refuse a change that gives metadata that a change may not give before the write.
        patched_metadata(item.metadata, changed_lists(item.metadata, changes))
    # Each named set counts as changed, so that its holders sync also when another writer changes the item between
    # the read above and the write.
    named = {
        set_kind: {*changes[key].added, *changes[key].removed} for set_kind, key in SET_KEYS.items() if key in changes
    }
    # A store plugin whose update_lists lacks the keyword still serves an unconditional update.
    if expected_revisions is not None:
        updated = store.update_lists(owner, item_ids, changes, expected_revisions=expected_revisions)
    else:
        updated = store.update_lists(owner, item_ids, changes)
    touched = changed_use_scenarios(store, owner, current, updated, named)
    receipt = {"owner": owner, "items": [item_json(item, content=False) for item in updated]}
    return DataWrite(receipt, sync_touched(data, owner, touched), wait)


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


def delete_item(data: DataAccess, owner: str, item_id: str) -> DataWrite:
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
    policy = store.deleted_items.lifecycle
    deleted = bool(policy.archive(owner, [item_id])) if policy else store.delete(owner, item_id)
    # A delete that another delete overlapped still syncs the scenarios that it read: the other one can end before its
    # sync.
    syncs = sync_touched(data, owner, touched)
    if not deleted:
        raise ItemNotFoundError(f"another write deleted or replaced item {item_id!r} of {owner!r}")
    return DataWrite({"owner": owner, "id": item_id, "deleted": True}, syncs)


def delete_items(data: DataAccess, owner: str, body: Mapping[str, Any]) -> DataWrite:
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
    try:
        policy = store.deleted_items.lifecycle
        remove = policy.archive if policy else store.delete_many
        deleted = remove(owner, [item.item_id for item in items])
    except ItemNotFoundError:
        # Another write deleted or replaced an item since the read, and this one deleted nothing. That write can end
        # before its sync, so sync the scenarios that the read found.
        sync_touched(data, owner, touched)
        raise
    touched |= using_scenarios(store, owner, [item.metadata for item in deleted])
    return DataWrite({"owner": owner, "deleted": len(deleted)}, sync_touched(data, owner, touched))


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


def validated_item_ids(ids: Sequence[object]) -> list[str]:
    """Return distinct non-empty item IDs in their first-seen order; raise ``ValueError`` for any other value."""
    item_ids = [item_id for item_id in ids if isinstance(item_id, str) and item_id]
    if len(item_ids) != len(ids):
        raise ValueError("an item ID is a non-empty string")
    return list(dict.fromkeys(item_ids))


def touched_items(
    store: DataStore,
    owner: str,
    ids: Sequence[object],
    *,
    expected_revisions: Mapping[str, int] | None = None,
) -> list[StoredItem]:
    """The stored items of ``ids``, without content, each once, in the order given, from one read; ``ValueError``
    for a bad ID, ``ItemRevisionConflictError`` if an item in ``expected_revisions`` is unknown, ``ItemNotFoundError``
    for another unknown ID."""
    # The check comes before the removal of repeated IDs, which hashes each ID.
    item_ids = validated_item_ids(ids)
    found = {item.item_id: item for item in store.read_many(owner, item_ids, content=False)}
    if expected_revisions is not None:
        for item_id in expected_revisions:
            if item_id not in found:
                raise ItemRevisionConflictError(f"{owner!r} stores no item {item_id!r}")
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


def parsed_set_instances(text: str | None) -> dict[str, dict[str, str]] | None:
    """The value of the ``set_instances`` query parameter of a trajectory or task upload (``check_set_instances``),
    or None when it is not given. Raise ``ValueError`` for text that is not JSON or not of that form, null too."""
    if text is None:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"set_instances is not JSON: {exc}") from exc
    return check_set_instances(value)


__all__ = [
    "FILTER_FIELDS",
    "SYNC_WAIT_SECONDS",
    "DataWrite",
    "count_items",
    "create_items",
    "create_trajectory_items",
    "delete_item",
    "delete_items",
    "item_json",
    "jsonl_trajectories",
    "parsed_metadata",
    "parsed_set_instances",
    "query_items",
    "read_item",
    "read_items",
    "repair_sync",
    "requested_filter",
    "store_items",
    "update_item_lists",
    "update_items",
]
