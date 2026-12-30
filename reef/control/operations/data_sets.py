"""Transport-independent stored-set management and deleted-item recovery (RFC #1028).

Shared item helpers and scenario-use checks live in ``reef.control.operations.data``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from reef.control.data_access import DataAccess
from reef.control.operations.data import KINDS, Use, check_uses, item_json, new_use, sync_touched, using_scenarios
from reef.core.work.data import ITEM_KINDS, MAX_QUERY_LIMIT, check_owner
from reef.storage.data.deleted_items import ItemLifecycle
from reef.storage.data.items import DeletedItem, ItemNotFoundError
from reef.storage.data.sets import SetNotFoundError
from reef.storage.data.store import DELETED_ITEM_TTL_SECONDS


def set_listing(
    data: DataAccess,
    owner: str,
    *,
    kind: str,
    scenario: str | None,
    names: Sequence[str],
    source_key: str | None,
    after_name: str | None,
    limit: int,
) -> dict[str, Any]:
    """The sets of ``kind`` of ``owner`` in name order (``DataStore.sets``): each set that has an item and each
    stored set, as ``{owner, sets, next_name}``. Each set is ``ListedSet.to_json``. A stored set without an item has
    ``item_count`` 0 and null ``first_sequence``, ``last_sequence`` and ``metadata``. A set that no create made has
    null ``source_key``, ``attributes``, ``created_at`` and ``revision``.

    ``names``, when not empty, keeps only the sets of these names, and ``source_key`` only the stored set with it.
    ``scenario`` counts only the items that the scenario uses, and leaves out a set without one. ``next_name`` is
    the ``after_name`` of the next page, or null after the last set. ``ValueError`` for an argument that
    ``check_sets`` refuses.
    """
    found = data.require_store().sets(
        owner,
        kind,
        scenario=scenario,
        names=list(names) if names else None,
        source_key=source_key,
        after_name=after_name,
        limit=limit,
    )
    return {
        "owner": owner,
        "sets": [listed.to_json() for listed in found],
        "next_name": found[-1].name if len(found) == limit else None,
    }


def create_stored_set(
    data: DataAccess, owner: str, kind: str, body: Mapping[str, Any]
) -> tuple[dict[str, Any], bool, str]:
    """Make a stored set of ``kind`` for ``owner`` from the body ``{name?, source_key?, attributes?}``
    (``StoredSets.create``). Return ``{owner, kind, name, source_key, attributes, created_at, revision}``, whether
    the call made the set, and its ``StoredSet.etag``: False when the owner had a set with this name or this source
    key, which the answer then is. ``ValueError`` for another key, or for a value that ``create_set`` refuses."""
    unknown = sorted(set(body) - {"name", "source_key", "attributes"})
    if unknown:
        raise ValueError(f"a set is {{name, source_key, attributes}}, got {', '.join(unknown)}")
    stored, created = data.require_store().stored_sets.create(
        owner, kind, name=body.get("name"), source_key=body.get("source_key"), attributes=body.get("attributes")
    )
    return {"owner": owner, **stored.to_json()}, created, stored.etag


def read_stored_set(data: DataAccess, owner: str, kind: str, name: str) -> tuple[dict[str, Any], str]:
    """The stored set ``name`` of ``kind`` of ``owner`` and its ``StoredSet.etag`` (``create_stored_set``);
    ``SetNotFoundError`` when the owner has no stored set of this name, also when items name it."""
    found = data.require_store().stored_sets.read(owner, kind, names=[name])
    if not found:
        raise SetNotFoundError(f"{owner} has no stored {kind} {name!r}")
    return {"owner": owner, **found[0].to_json()}, found[0].etag


def update_stored_set(
    data: DataAccess,
    owner: str,
    kind: str,
    name: str,
    body: Mapping[str, Any],
    *,
    expected_revision: int | None = None,
    expected_instance_id: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Replace the attributes of the stored set ``name`` of ``kind`` of ``owner`` with ``attributes`` of the body
    ``{attributes}`` (``StoredSets.update``), and return the set and its ``StoredSet.etag`` (``create_stored_set``).
    ``SetNotFoundError`` on an unconditional update for an unknown set, ``SetRevisionConflictError`` when the supplied
    validator does not match or the set is absent, and ``ValueError`` for another body or an invalid precondition."""
    if set(body) != {"attributes"}:
        raise ValueError("an update of a set is {attributes}")
    stored = data.require_store().stored_sets.update(
        owner,
        kind,
        name,
        body["attributes"],
        expected_revision=expected_revision,
        expected_instance_id=expected_instance_id,
    )
    if stored is None:
        raise SetNotFoundError(f"{owner} has no stored {kind} {name!r}")
    return {"owner": owner, **stored.to_json()}, stored.etag


def delete_stored_set(
    data: DataAccess,
    owner: str,
    kind: str,
    name: str,
    *,
    expected_revision: int | None = None,
    expected_instance_id: str | None = None,
) -> dict[str, Any]:
    """Delete the stored set ``name`` of ``kind`` of ``owner`` (``StoredSets.delete``) and return
    ``{owner, kind, name, deleted: True}``. ``SetNotFoundError`` on an unconditional delete when the owner has no
    stored set, item, hold, or collection reference for it, ``SetRevisionConflictError`` when the supplied validator
    does not match or the set is absent, ``SetInUseError`` when items, holds, collections, or a Reef workflow still
    use it, and ``ValueError`` for an invalid argument."""
    if not data.require_store().stored_sets.delete(
        owner,
        kind,
        name,
        expected_revision=expected_revision,
        expected_instance_id=expected_instance_id,
    ):
        raise SetNotFoundError(f"{owner} has no stored {kind} {name!r}")
    return {"owner": owner, "kind": kind, "name": name, "deleted": True}


def deleted_item_json(deleted: DeletedItem, policy: ItemLifecycle | None = None) -> dict[str, Any]:
    """A deleted item as JSON: ``item_json`` of its item without content, and ``deleted_at`` and ``purge_at``, in
    seconds since the epoch."""
    return {
        **item_json(deleted.item, content=False),
        "deleted_at": deleted.deleted_at,
        "purge_at": policy.purge_at(deleted) if policy else deleted.deleted_at + DELETED_ITEM_TTL_SECONDS,
    }


def deleted_listing(
    data: DataAccess, owner: str, *, kind: str | None, before: int | None, limit: int
) -> dict[str, Any]:
    """The deleted items of ``owner`` (``DataStore.deleted_items``), of ``kind`` when it is given, newest item
    first: ``{owner, items, next}``. Each item is ``deleted_item_json``. ``next`` is the ``before`` of the next
    page, or null after the last item."""
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    inactive = data.require_store().deleted_items
    found = inactive.page(owner, kind=None if kind is None else KINDS[kind], before=before, limit=limit)
    return {
        "owner": owner,
        "items": [deleted_item_json(deleted, inactive.lifecycle) for deleted in found],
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
        for scenario in item.scenarios:
            uses.setdefault(scenario, []).append(new_use(item.kind))
    check_uses(data, owner, uses)
    restored = store.deleted_items.restore(owner, item_ids)
    synced = sync_touched(data, owner, using_scenarios(store, owner, [item.metadata for item in restored]))
    return {"owner": owner, "items": [item_json(item, content=False) for item in restored], "synced": synced}


def purge_item(data: DataAccess, owner: str, item_id: str) -> dict[str, Any]:
    """Remove the deleted item ``item_id`` of ``owner`` for good; ``ItemNotFoundError`` when there is none."""
    if not data.require_store().deleted_items.purge(owner, item_id):
        raise ItemNotFoundError(f"{owner!r} has no deleted item {item_id!r}")
    return {"owner": owner, "id": item_id, "purged": True}
