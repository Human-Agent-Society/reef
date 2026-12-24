"""Transport-independent stored-set management and deleted-item recovery (RFC #1028).

Shared item helpers and scenario-use checks live in ``reef.control.operations.data``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from reef.control.data_access import DataAccess
from reef.control.operations.data import KINDS, Use, check_uses, item_json, new_use, sync_touched, using_scenarios
from reef.core.work.data import ITEM_KINDS, MAX_QUERY_LIMIT, check_owner
from reef.storage.data.items import DeletedItem, ItemNotFoundError
from reef.storage.data.sets import SetNotFoundError, StoredSet
from reef.storage.data.store import DELETED_ITEM_TTL_SECONDS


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
