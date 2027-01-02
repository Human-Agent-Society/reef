"""The writes of trajectories and their sets in one transaction of the SQL data store."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Connection

from reef.storage.data.item_writes import replaced_trajectory_digest
from reef.storage.data.items import ItemNotFoundError, NewItem, StoredItem
from reef.storage.data.metadata import ListChange, changed_lists
from reef.storage.data.trajectory_writes import (
    TRAJECTORY_SETS_KEY,
    ContentReplacement,
    TrajectoryWrites,
    check_publication,
    check_replacement_condition,
)
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.deletes import stored_item
from reef.storage.sql.data.sets import HOLDS_LOCK
from reef.storage.sql.data.uses import scenarios_of
from reef.storage.sql.data.writes import ItemWrites
from reef.storage.sql.tables import batches


class SQLTrajectoryWrites(TrajectoryWrites):
    """The ``TrajectoryWrites`` of a SQL data store.

    Values: ``database`` is the data store's database, and ``item_writes`` the writes of its items, whose uses, sets
    and deletes this class shares.

    Purpose: ``SQLDataStore`` gives it as ``DataStore.trajectory_writes``.
    """

    def __init__(self, database: SQLDataDatabase, item_writes: ItemWrites) -> None:
        self.database = database
        self.item_writes = item_writes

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
        """Lock in the order of ``ItemWrites.write_creates``: the segments, ``HOLDS_LOCK``, every scenario in one
        call, then the stored items in ID order. The steps after that take these locks again and no new one."""
        publication = check_publication(owner, sets, items, add_ids, retire_ids, expected_instance_ids)
        writes = self.item_writes
        pending = writes.prepare_create(owner, publication.items, None)
        has_segments = any(row["segment_id"] is not None for row in pending.values.values())
        join = {TRAJECTORY_SETS_KEY: ListChange(added=publication.sets)}
        leave = {TRAJECTORY_SETS_KEY: ListChange(removed=publication.sets)}
        named = [*pending.values, *publication.add_ids, *publication.retire_ids]
        with self.database.transaction(segment_access="read" if has_segments else None) as connection:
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
            self.database.rows(connection, owner, sorted(rows), lock=True, content=False)
            stored: tuple[StoredItem, ...] = ()
            if pending.prepared:
                (stored,) = writes.write_creates(owner, [pending], nullcontext(connection))
            joining = [*(item.item_id for item in stored if not item.inserted), *publication.add_ids]
            joined = {item.item_id: item for item in writes.update_lists(owner, joining, join, connection=connection)}
            # An item whose every set is in ``sets`` goes to the deleted items as it is, so a restore finds its sets.
            left = set(publication.sets)
            current = {
                item_id: names
                for item_id in publication.retire_ids
                if (names := set(metadata.get(item_id, {}).get(TRAJECTORY_SETS_KEY, ()))) & left
            }
            writes.update_lists(
                owner, [item_id for item_id, names in current.items() if names - left], leave, connection=connection
            )
            last = {item_id: rows[item_id] for item_id, names in current.items() if not names - left}
            if last:
                writes.item_deletes.delete_rows(connection, owner, last)
            return tuple(joined.get(item.item_id, item) for item in stored)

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
        with self.database.transaction(read_only=True) as connection:
            found = self.stored(connection, owner, item_id)
        digest = replaced_trajectory_digest(found, content, self.database.task_files)
        if found.digest == digest:
            return "unchanged"
        if found.digest != expected_digest:
            return "conflict"
        text, place = self.item_writes.staged_content(owner, content)
        while True:
            with self.database.transaction(segment_access="read" if place is not None else None) as connection:
                # Under this lock no hold begins, and the sets of the item stay those of the next read.
                self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
                metadata = self.stored(connection, owner, item_id).metadata
                self.item_writes.item_uses.lock_uses(connection, owner, [metadata])
                current = self.stored(connection, owner, item_id, lock=True)
                if not scenarios_of([current.metadata]) <= scenarios_of([metadata]):
                    # A scenario began to use the item directly before its row was locked. A use gets its sequence
                    # under the lock of its scenario, and locks are taken in one order, so start again.
                    continue
                if current.digest == digest:
                    return "unchanged"
                if current.digest != expected_digest:
                    return "conflict"
                if self.used_by(connection, owner, item_id, protected):
                    return "protected"
                self.item_writes.write_content(connection, owner, current, digest, text, place)
                return "replaced"

    def stored(self, connection: Connection, owner: str, item_id: str, *, lock: bool = False) -> StoredItem:
        """The item ``item_id`` of ``owner`` without content, or ``ItemNotFoundError``. With ``lock``, the transaction
        holds its row until it ends."""
        row = self.database.rows(connection, owner, [item_id], lock=lock, content=False).get(item_id)
        if row is None:
            raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
        return stored_item(row)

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
