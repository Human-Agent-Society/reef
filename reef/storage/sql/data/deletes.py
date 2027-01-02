"""The deletes of the SQL data store: of items, which it keeps until a purge, and of scenarios."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager

from sqlalchemy import Float, Text, any_, bindparam, delete, exists, insert, literal, select, tuple_, update
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.engine import Connection, RowMapping

from reef.core.work.data import MAX_QUERY_LIMIT, ItemKind, check_owner
from reef.protocol.base import canonical_json
from reef.storage.data.deleted_items import DeletedItems
from reef.storage.data.items import DeletedItem, ItemConflictError, ItemNotFoundError, StoredItem
from reef.storage.data.queries import check_deleted_listing
from reef.storage.sql.data.call_totals import CallTotals
from reef.storage.sql.data.database import SQLDataDatabase, stored_items
from reef.storage.sql.data.sets import HOLDS_LOCK, ItemSets
from reef.storage.sql.data.uses import SQLItemUses, scenarios_of
from reef.storage.sql.tables import IN_LIST_SIZE, batches


def stored_item(row: RowMapping) -> StoredItem:
    """The ``StoredItem`` of a row of ``data_item`` or ``data_deleted_item``, without content."""
    return StoredItem(
        row["sequence"],
        row["owner"],
        row["item_id"],
        json.loads(row["metadata_json"]),
        row["digest"],
        metadata_revision=int(row["metadata_revision"]),
    )


def deleted_item(row: RowMapping) -> DeletedItem:
    """The ``DeletedItem`` of a row of ``data_deleted_item``, without content."""
    return DeletedItem(stored_item(row), float(row["deleted_at"]))


class ItemDeletes(DeletedItems):
    """The deletes, restores and purges of the items of a data store, and the delete of a scenario.

    Values: ``database`` is the data store's database; ``item_uses``, ``item_sets`` and ``call_totals`` are the uses,
    sets and call totals that a delete or a restore changes in its transaction. ``data_deleted_item`` has one row for
    each deleted item: the row that it had in ``data_item`` and the time of the delete.

    Purpose: ``SQLDataStore`` delegates ``delete``, ``delete_many`` and ``delete_scenario`` of ``DataStore`` to it,
    and gives it as ``DataStore.deleted_items``. ``ItemWrites.replace_trajectories`` deletes the previous items with
    ``delete_item`` in its own transaction.
    """

    def __init__(
        self, database: SQLDataDatabase, item_uses: SQLItemUses, item_sets: ItemSets, call_totals: CallTotals
    ) -> None:
        self.database = database
        self.item_uses = item_uses
        self.item_sets = item_sets
        self.call_totals = call_totals

    def delete_scenario(self, owner: str, scenario: str) -> int:
        check_owner(owner)
        items, uses = self.database.items_table, self.database.uses_table
        with self.database.transaction() as connection:
            # No write of an item's benchmarks gives the scenario a use while its holds end.
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            self.database.lock_scenarios(connection, owner, [scenario])
            generations = self.database.generations_table
            connection.execute(
                delete(generations).where(generations.c.owner == owner, generations.c.scenario == scenario)
            )
            holds = self.database.holds_table
            connection.execute(delete(holds).where(holds.c.owner == owner, holds.c.scenario == scenario))
            # The rows stay locked, so that a concurrent patch of another scenario reads after this one commits.
            rows = connection.execute(
                select(items.c.item_id, items.c.metadata_json)
                .where(
                    items.c.owner == owner,
                    exists().where(
                        uses.c.owner == owner,
                        uses.c.item_id == items.c.item_id,
                        uses.c.scenario == scenario,
                        uses.c.held_set == "",
                    ),
                )
                .order_by(items.c.item_id)
                .with_for_update(of=items)
            ).all()
            connection.execute(delete(uses).where(uses.c.owner == owner, uses.c.scenario == scenario))
            deleted = self.database.deleted_table
            # Match the name as stored in metadata_json, including unescaped Unicode.
            named = connection.execute(
                select(deleted.c.item_id, deleted.c.metadata_json).where(
                    deleted.c.owner == owner,
                    deleted.c.metadata_json.contains(canonical_json(scenario), autoescape=True),
                )
            ).all()
            rewritten = []
            for item_id, text in named:
                metadata = json.loads(text)
                if metadata["scenarios"].pop(scenario, None) is not None:
                    rewritten.append({"row_item_id": item_id, "metadata_json": canonical_json(metadata)})
            if rewritten:
                connection.execute(
                    update(deleted)
                    .where(deleted.c.owner == owner, deleted.c.item_id == bindparam("row_item_id"))
                    .values(
                        metadata_json=bindparam("metadata_json"),
                        metadata_revision=deleted.c.metadata_revision + 1,
                    ),
                    rewritten,
                )
            revisions = self.database.sync_revisions_table
            connection.execute(delete(revisions).where(revisions.c.owner == owner, revisions.c.scenario == scenario))
            if not rows:
                return 0
            values = []
            for item_id, text in rows:
                metadata = json.loads(text)
                metadata["scenarios"].pop(scenario, None)
                values.append({"row_owner": owner, "row_item_id": item_id, "metadata_json": canonical_json(metadata)})
            connection.execute(
                update(items)
                .where(items.c.owner == bindparam("row_owner"), items.c.item_id == bindparam("row_item_id"))
                .values(
                    metadata_json=bindparam("metadata_json"),
                    metadata_revision=items.c.metadata_revision + 1,
                ),
                values,
            )
            return len(rows)

    def reference(self, owner: str, item_id: str) -> StoredItem | None:
        check_owner(owner)

        def selected(connection: Connection) -> list[RowMapping]:
            return list(self.deleted_rows(connection, owner, [item_id]).values())

        items = stored_items(*self.database.read_rows(owner, selected, content=True))
        return items[0] if items else None

    def delete(self, owner: str, item_id: str, *, permanent: bool = False) -> bool:
        return self.delete_item(owner, item_id, self.database.transaction(), permanent=permanent)

    def delete_item(
        self, owner: str, item_id: str, transaction: AbstractContextManager[Connection], *, permanent: bool = False
    ) -> bool:
        check_owner(owner)
        with transaction as connection:
            rows = self.database.rows(connection, owner, [item_id], content=False)
            deleted = self.delete_rows(connection, owner, rows, permanent=permanent)
        return bool(deleted)

    def delete_many(self, owner: str, item_ids: Sequence[str], *, permanent: bool = False) -> tuple[StoredItem, ...]:
        check_owner(owner)
        wanted = list(dict.fromkeys(item_ids))
        with self.database.transaction() as connection:
            rows = self.database.rows(connection, owner, wanted, content=False)
            missing = [item_id for item_id in wanted if item_id not in rows]
            if missing:
                raise ItemNotFoundError(f"{owner!r} stores no item {missing[0]!r}")
            deleted = self.delete_rows(connection, owner, rows, permanent=permanent)
            replaced = [item_id for item_id in wanted if item_id not in deleted]
            if replaced:
                # The error ends the transaction, so that no item is deleted.
                raise ItemNotFoundError(f"another write deleted or replaced item {replaced[0]!r} of {owner!r}")
        return tuple(stored_item(deleted[item_id]) for item_id in wanted)

    def delete_rows(
        self, connection: Connection, owner: str, rows: Mapping[str, RowMapping], *, permanent: bool = False
    ) -> dict[str, RowMapping]:
        """Move the items ``rows`` of ``owner``, by item ID, to ``data_deleted_item``, and end their uses and sets.

        ``rows`` was read without a lock. An item that another write deleted since then is left out, and so is a new
        item with its ID: the caller did not check that one. Return the rows of the items that it deleted."""
        items, deleted = self.database.items_table, self.database.deleted_table
        # A deleted item with the same ID goes for good, and its record's node is released under its lock too.
        earlier = list(self.deleted_rows(connection, owner, list(rows)).values())
        self.item_uses.lock_uses(
            connection, owner, [json.loads(row["metadata_json"]) for row in (*rows.values(), *earlier)]
        )
        # Every delete locks its items before it writes a deleted item, so two deletes of one item do not deadlock.
        locked = self.database.rows(connection, owner, list(rows), lock=True, content=False)
        kept = {item_id: row for item_id, row in locked.items() if row["sequence"] == rows[item_id]["sequence"]}
        metadata = {item_id: json.loads(row["metadata_json"]) for item_id, row in kept.items()}
        if not permanent:
            kept_earlier = [row for row in earlier if row["item_id"] in kept]
            if self.lifecycle is not None:
                if kept_earlier and self.deleted_rows(connection, owner, [row["item_id"] for row in kept_earlier]):
                    raise ItemConflictError("an inactive item already has this ID")
            else:
                self.purge_rows(connection, owner, kept_earlier)
        names = [column.name for column in items.columns]
        released: list[int] = []
        deleted_at = time.time()
        for batch in batches(kept):
            uses, sets = self.database.uses_table, self.database.item_sets_table
            ended = delete(uses).where(uses.c.owner == owner, uses.c.item_id.in_(batch)).returning(uses.c.scenario)
            self.database.mark_sync(connection, owner, connection.execute(ended).scalars())
            connection.execute(delete(sets).where(sets.c.owner == owner, sets.c.item_id.in_(batch)))
            chosen = (items.c.owner == owner, items.c.item_id.in_(batch))
            if not permanent:
                connection.execute(
                    insert(deleted).from_select(
                        [*names, "deleted_at"], select(*items.columns, literal(deleted_at, Float)).where(*chosen)
                    )
                )
                connection.execute(delete(items).where(*chosen))
            else:
                removed = connection.execute(
                    delete(items).where(*chosen).returning(items.c.sequence, items.c.message_field)
                )
                released.extend(int(sequence) for sequence, field in removed if field is not None)
        if released:
            self.database.trajectory_nodes(owner).release(connection, released)
        records = [
            (int(row["sequence"]), metadata[item_id])
            for item_id, row in kept.items()
            if metadata[item_id]["kind"] == "record"
        ]
        counted = self.call_totals.counted_metadata(connection, records)
        if counted:
            self.call_totals.add_call_totals(connection, owner, counted, sign=-1)
        if kept:
            if permanent:
                self.database.mark_delete(connection)
            else:
                self.database.mark_inactive_change(connection)
        return kept

    def deleted_rows(
        self, connection: Connection, owner: str, item_ids: Sequence[str], *, lock: bool = False
    ) -> dict[str, RowMapping]:
        """The rows of ``data_deleted_item`` of ``item_ids`` by item ID. With ``lock``, the transaction holds them
        until it ends, in item ID order, so that two transactions that lock the same rows do not deadlock."""
        deleted = self.database.deleted_table
        unique_ids = list(dict.fromkeys(item_ids))
        if lock and connection.dialect.name != "sqlite":
            statement = (
                select(deleted)
                .where(
                    deleted.c.owner == owner,
                    deleted.c.item_id == any_(bindparam("lock_deleted_ids", type_=ARRAY(Text), value=unique_ids)),
                )
                .order_by(deleted.c.item_id)
                .with_for_update()
            )
            return {row["item_id"]: row for row in connection.execute(statement).mappings()}
        found: dict[str, RowMapping] = {}
        for batch in batches(unique_ids):
            statement = select(deleted).where(deleted.c.owner == owner, deleted.c.item_id.in_(batch))
            found.update({row["item_id"]: row for row in connection.execute(statement).mappings()})
        return found

    def purge_rows(
        self, connection: Connection, owner: str, rows: Sequence[RowMapping], *, before: float | None = None
    ) -> int:
        """Delete the rows ``rows`` of ``data_deleted_item`` of ``owner`` whose ``(sequence, deleted_at)`` still match
        (and whose ``deleted_at < before`` when ``before`` is given), and release their trajectory nodes.

        The caller holds the locks of the scenarios of their metadata (``scenarios_of``). This method then locks the
        still-present deleted rows in item ID order (matching ``restore``), keeps only rows matching the supplied
        ``(sequence, deleted_at)`` (and ``before`` when given), deletes them atomically with ``RETURNING`` in item ID
        order, releases only the trajectory nodes of the rows removed by this ``DELETE``, and returns their count."""
        if not rows:
            return 0
        expected = {str(row["item_id"]): (int(row["sequence"]), float(row["deleted_at"])) for row in rows}
        locked = self.deleted_rows(connection, owner, list(expected), lock=True)
        keys = sorted(
            (item_id, int(row["sequence"]))
            for item_id, row in locked.items()
            if (int(row["sequence"]), float(row["deleted_at"])) == expected[item_id]
            and (before is None or float(row["deleted_at"]) < before)
        )
        if not keys:
            return 0
        deleted = self.database.deleted_table
        purged = 0
        released: list[int] = []
        # Two values per tuple, so half the list size keeps each statement below SQLite's bind-variable limit.
        for batch in batches(keys, IN_LIST_SIZE // 2):
            conditions = [deleted.c.owner == owner, tuple_(deleted.c.item_id, deleted.c.sequence).in_(batch)]
            if before is not None:
                conditions.append(deleted.c.deleted_at < before)
            removed = connection.execute(
                delete(deleted).where(*conditions).returning(deleted.c.sequence, deleted.c.message_field)
            ).all()
            purged += len(removed)
            released.extend(int(sequence) for sequence, field in removed if field is not None)
        if released:
            self.database.trajectory_nodes(owner).release(connection, released)
        if purged:
            self.database.mark_inactive_change(connection)
        return purged

    def page(
        self, owner: str, *, kind: ItemKind | None = None, before: int | None = None, limit: int = MAX_QUERY_LIMIT
    ) -> tuple[DeletedItem, ...]:
        check_deleted_listing(owner, kind, before, limit)
        deleted = self.database.deleted_table
        statement = select(
            deleted.c.sequence,
            deleted.c.owner,
            deleted.c.item_id,
            deleted.c.metadata_json,
            deleted.c.metadata_revision,
            deleted.c.digest,
            deleted.c.deleted_at,
        ).where(deleted.c.owner == owner)
        if kind is not None:
            statement = statement.where(deleted.c.kind == kind)
        if before is not None:
            statement = statement.where(deleted.c.sequence < before)
        with self.database.transaction(read_only=True) as connection:
            rows = connection.execute(statement.order_by(deleted.c.sequence.desc()).limit(limit)).mappings().all()
        return tuple(deleted_item(row) for row in rows)

    def read(self, owner: str, item_ids: Sequence[str]) -> tuple[DeletedItem, ...]:
        check_owner(owner)
        with self.database.transaction(read_only=True) as connection:
            rows = self.deleted_rows(connection, owner, item_ids)
        return tuple(deleted_item(rows[item_id]) for item_id in dict.fromkeys(item_ids) if item_id in rows)

    def restore(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        check_owner(owner)
        wanted = list(dict.fromkeys(item_ids))
        if not wanted:
            return ()
        items, deleted = self.database.items_table, self.database.deleted_table
        with self.database.transaction() as connection:
            rows = self.deleted_rows(connection, owner, wanted)
            missing = [item_id for item_id in wanted if item_id not in rows]
            if missing:
                raise ItemNotFoundError(f"{owner!r} has no deleted item {missing[0]!r}")
            metadata = {item_id: json.loads(rows[item_id]["metadata_json"]) for item_id in wanted}
            holds = self.item_uses.lock_uses(connection, owner, metadata.values())
            # The archive of a scenario rewrites the metadata of deleted items under the scenario's lock; a purge
            # and recreate can also replace the row with another sequence.
            locked_rows = self.deleted_rows(connection, owner, wanted, lock=True)
            gone = [item_id for item_id in wanted if item_id not in locked_rows]
            if gone:
                raise ItemNotFoundError(f"{owner!r} has no deleted item {gone[0]!r}")
            if {
                item_id: (int(row["sequence"]), json.loads(row["metadata_json"]))
                for item_id, row in locked_rows.items()
            } != {item_id: (int(rows[item_id]["sequence"]), metadata[item_id]) for item_id in wanted}:
                raise ItemConflictError("a deleted item changed while it was being restored; try again")
            taken = [
                item_id
                for batch in batches(wanted)
                for item_id in self.database.rows(connection, owner, batch, content=False)
            ]
            if taken:
                raise ItemConflictError(f"{owner!r} stores an item {taken[0]!r}, so its deleted item cannot come back")
            names = [column.name for column in items.columns]
            keys = sorted((item_id, int(locked_rows[item_id]["sequence"])) for item_id in wanted)
            for batch in batches(keys, IN_LIST_SIZE // 2):
                chosen = (deleted.c.owner == owner, tuple_(deleted.c.item_id, deleted.c.sequence).in_(batch))
                # A create inserts in ID order too, so the two do not deadlock.
                item_id = deleted.c.item_id if connection.dialect.name == "sqlite" else deleted.c.item_id.collate("C")
                returning = select(*(deleted.c[name] for name in names)).where(*chosen).order_by(item_id)
                connection.execute(insert(items).from_select(names, returning))
                removed = connection.execute(delete(deleted).where(*chosen).returning(deleted.c.item_id)).all()
                if len(removed) != len(batch):
                    raise ItemConflictError("a deleted item changed while it was being restored; try again")
            restored = {item_id: (int(locked_rows[item_id]["sequence"]), metadata[item_id]) for item_id in wanted}
            self.item_uses.write_uses(connection, owner, restored, holds)
            self.item_sets.insert_sets(connection, owner, restored)
            records = [(sequence, value) for sequence, value in restored.values() if value["kind"] == "record"]
            counted = self.call_totals.counted_metadata(connection, records)
            self.call_totals.add_call_totals(connection, owner, counted)
            self.database.mark_inactive_change(connection)
        return tuple(deleted_item(locked_rows[item_id]).item for item_id in wanted)

    def purge(self, owner: str, item_id: str) -> bool:
        check_owner(owner)
        with self.database.transaction() as connection:
            row = self.deleted_rows(connection, owner, [item_id]).get(item_id)
            if row is None:
                return False
            self.database.lock_scenarios(connection, owner, scenarios_of([json.loads(row["metadata_json"])]))
            return bool(self.purge_rows(connection, owner, [row]))

    def purge_before(self, time: float) -> int:
        deleted = self.database.deleted_table
        with self.database.transaction(read_only=True) as connection:
            found = connection.execute(
                select(deleted.c.owner, deleted.c.item_id).where(deleted.c.deleted_at < time).order_by(deleted.c.owner)
            ).all()
        by_owner: dict[str, list[str]] = {}
        for owner, item_id in found:
            by_owner.setdefault(owner, []).append(item_id)
        purged = 0
        for owner, item_ids in by_owner.items():
            for batch in batches(item_ids):
                with self.database.transaction() as connection:
                    # A restore or a purge can take a row first.
                    rows = [
                        row for row in self.deleted_rows(connection, owner, batch).values() if row["deleted_at"] < time
                    ]
                    if not rows:
                        continue
                    self.database.lock_scenarios(
                        connection, owner, scenarios_of(json.loads(row["metadata_json"]) for row in rows)
                    )
                    purged += self.purge_rows(connection, owner, rows, before=time)
        return purged
