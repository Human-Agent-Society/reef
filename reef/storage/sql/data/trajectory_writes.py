"""The writes of trajectories and their sets in one transaction of the SQL data store."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Connection

from reef.storage.data.item_writes import replaced_trajectory_digest
from reef.storage.data.items import ItemConflictError, ItemNotFoundError, NewItem, StoredItem
from reef.storage.data.metadata import ListChange, changed_lists
from reef.storage.data.sets import StoredSet
from reef.storage.data.trajectory_writes import (
    TRAJECTORY_SETS_KEY,
    ContentReplacement,
    TrajectoryPublication,
    TrajectoryWrites,
    check_publication,
    check_replacement_condition,
    joining_items,
)
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.sets import HOLDS_LOCK
from reef.storage.sql.data.stored_sets import SQLStoredSets, checked_set
from reef.storage.sql.data.writes import ItemWrites, PendingCreate, UnlockedRowError
from reef.storage.sql.tables import batches

#: The kind of the sets that this module writes.
TRAJECTORY_SET = "trajectory_set"


class SQLTrajectoryWrites(TrajectoryWrites):
    """The ``TrajectoryWrites`` of a SQL data store.

    Values: ``database`` is the data store's database, ``item_writes`` the writes of its items, whose uses, sets and
    deletes this class shares, and ``stored_sets`` its stored sets.

    Purpose: ``SQLDataStore`` gives it as ``DataStore.trajectory_writes``.
    """

    def __init__(self, database: SQLDataDatabase, item_writes: ItemWrites, stored_sets: SQLStoredSets) -> None:
        self.database = database
        self.item_writes = item_writes
        self.stored_sets = stored_sets

    def publish(
        self,
        owner: str,
        sets: Sequence[str],
        items: Sequence[NewItem],
        add_ids: Sequence[str],
        retire_ids: Sequence[str],
        *,
        expected_instance_ids: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[StoredItem, ...]:
        publication = check_publication(owner, sets, items, add_ids, retire_ids, expected_instance_ids)
        writes = self.item_writes
        pending = writes.prepare_create(owner, publication.items, None)
        has_segments = any(row["segment_id"] is not None for row in pending.values.values())
        while True:
            try:
                with self.database.transaction(segment_access="read" if has_segments else None) as connection:
                    return self.write_publication(connection, owner, publication, pending)
            except UnlockedRowError:
                # Rows are locked in ID order, so end the transaction and lock them all again.
                continue

    def write_publication(
        self, connection: Connection, owner: str, publication: TrajectoryPublication, pending: PendingCreate
    ) -> tuple[StoredItem, ...]:
        """Lock in the order of ``ItemWrites.write_creates``: the segments, ``HOLDS_LOCK``, every scenario in one
        call, then the stored items in ID order. The steps after that take these locks again and no new one, or
        ``UnlockedRowError`` ends the transaction."""
        writes = self.item_writes
        join = {TRAJECTORY_SETS_KEY: ListChange(added=publication.sets)}
        leave = {TRAJECTORY_SETS_KEY: ListChange(removed=publication.sets)}
        named = [*pending.values, *publication.add_ids, *publication.retire_ids]
        # Under this lock no other write changes a hold, a stored set or the sets of an item.
        self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
        writes.item_sets.check_instances(connection, owner, publication.expected_instance_ids)
        rows = self.database.rows(connection, owner, named, content=False)
        metadata = {item_id: json.loads(row["metadata_json"]) for item_id, row in rows.items()}
        missing = [item_id for item_id in publication.add_ids if item_id not in rows]
        if missing:
            raise ItemNotFoundError(f"{owner!r} stores no item {missing[0]!r}")
        for item_id in (*publication.add_ids, *publication.retire_ids):
            if item_id in metadata and metadata[item_id]["kind"] != "trajectory":
                raise ValueError(f"item {item_id!r} is a {metadata[item_id]['kind']} item, not a trajectory")
        # A delete also locks the scenarios of an earlier deleted item with the same ID, which it purges.
        earlier = writes.item_deletes.deleted_rows(connection, owner, publication.retire_ids)
        writes.item_uses.lock_uses(
            connection,
            owner,
            [
                *(value for _, value, _ in pending.prepared),
                *({**value, **changed_lists(value, join)} for value in metadata.values()),
                *(json.loads(row["metadata_json"]) for row in earlier.values()),
            ],
        )
        locked = self.database.rows(connection, owner, sorted(rows), lock=True, content=False)
        stored: tuple[StoredItem, ...] = ()
        if pending.prepared:
            (stored,) = writes.write_creates(owner, [pending], nullcontext(connection))
        joining = [*(item.item_id for item in stored if not item.inserted), *publication.add_ids]
        if any(item_id not in locked for item_id in joining):
            raise UnlockedRowError
        joined = {item.item_id: item for item in writes.update_lists(owner, joining, join, connection=connection)}
        # An item whose every set is in ``sets`` goes to the deleted items as it is, so a restore finds its sets.
        left = set(publication.sets)
        current = {
            item_id: names
            for item_id in publication.retire_ids
            if item_id in locked and (names := set(metadata[item_id].get(TRAJECTORY_SETS_KEY, ()))) & left
        }
        writes.update_lists(
            owner, [item_id for item_id, names in current.items() if names - left], leave, connection=connection
        )
        last = {item_id: rows[item_id] for item_id, names in current.items() if not names - left}
        if last:
            writes.item_deletes.delete_rows(connection, owner, last)
        return tuple(joined.get(item.item_id, item) for item in stored)

    def create_set(
        self, owner: str, name: str, source_key: str, attributes: Mapping[str, Any], items: Sequence[NewItem]
    ) -> tuple[StoredSet, bool]:
        checked = checked_set(owner, TRAJECTORY_SET, name, source_key, attributes)
        pending = self.item_writes.prepare_create(owner, joining_items([name], items), None)
        has_segments = any(row["segment_id"] is not None for row in pending.values.values())
        # The locks come in the order of ``write_publication``: the segments, ``HOLDS_LOCK``, then those of the items.
        with self.database.transaction(segment_access="read" if has_segments else None) as connection:
            stored, made = self.stored_sets.create_within(connection, owner, TRAJECTORY_SET, name, source_key, checked)
            if made and pending.prepared:
                for item in self.item_writes.write_creates_within(connection, owner, pending):
                    if not item.inserted:
                        # It would keep its metadata, which does not name the set.
                        raise ItemConflictError(f"item {item.item_id!r} of {owner!r} is stored already")
            return stored, made

    def replace_content(
        self,
        owner: str,
        item_id: str,
        content: Mapping[str, Any],
        *,
        expected_digest: str,
        unused_by: Sequence[str],
    ) -> ContentReplacement:
        protected = check_replacement_condition(expected_digest, unused_by)
        writes = self.item_writes
        with self.database.transaction(read_only=True) as connection:
            found = writes.stored(connection, owner, item_id)
        digest = replaced_trajectory_digest(found, content, self.database.task_files)
        if found.digest == digest:
            return "unchanged"
        if found.digest != expected_digest:
            return "conflict"
        text, place = writes.staged_content(owner, content)

        def write(connection: Connection, current: StoredItem) -> ContentReplacement:
            if current.digest == digest:
                return "unchanged"
            if current.digest != expected_digest:
                return "conflict"
            if self.used_by(connection, owner, item_id, protected):
                return "protected"
            writes.write_content(connection, owner, current, digest, text, place)
            return "replaced"

        return writes.replace_locked(owner, item_id, write, segments=place is not None)

    def used_by(self, connection: Connection, owner: str, item_id: str, scenarios: Sequence[str]) -> bool:
        """Whether a scenario of ``scenarios`` uses the item, directly or through a set that it holds."""
        uses = self.database.uses_table
        return any(
            connection.execute(
                select(uses.c.scenario)
                .where(uses.c.owner == owner, uses.c.item_id == item_id, uses.c.scenario.in_(names))
                .limit(1)
            ).first()
            is not None
            for names in batches(scenarios)
        )
