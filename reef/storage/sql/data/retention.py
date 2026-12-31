"""The record retention of the SQL data store: the prune of the oldest record items, and their losses."""

from __future__ import annotations

import json
from collections.abc import Sequence

from sqlalchemy import and_, delete, func, insert, literal, or_, select, update
from sqlalchemy.engine import Connection, RowMapping

from reef.core.records_types import RecordLoss
from reef.core.work.data import check_owner
from reef.storage.data.record_retention import RecordRetentionStore
from reef.storage.sql.data.compaction import SegmentCompaction
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.deletes import ItemDeletes
from reef.storage.sql.data.schema import item_is_inference, node_of_scenario_call
from reef.storage.sql.data.trajectory_nodes import EvictionSizes
from reef.storage.sql.data.uses import scenarios_of

#: The record items that one page of ``prune`` reads.
PRUNE_PAGE_SIZE = 256


class RecordRetention(RecordRetentionStore):
    """The retention of the record items of a data store.

    Values: ``database`` is the data store's database; ``item_deletes`` purges soft-deleted inference records before
    live eviction when no ``ItemLifecycle`` owns them, and exposes ``lifecycle`` when one does; ``archive`` is ``True``
    after ``use_segment_archive`` selects non-destructive archiving to segments instead of deletion, else ``False``.
    ``data_record_loss`` has the ``RecordLoss`` of each origin scenario of an owner whose live record items ``prune``
    deleted.

    Purpose: it is the ``RecordRetentionStore`` of ``SQLDataStore`` (``DataStore.record_retention``).
    """

    def __init__(self, database: SQLDataDatabase, item_deletes: ItemDeletes) -> None:
        self.database = database
        self.item_deletes = item_deletes
        self.archive = False

    def use_segment_archive(self) -> None:
        self.archive = True

    def held_bytes(self) -> int:
        """The inference row bytes in ``data_item`` plus all scenario-call node bytes in ``data_record_node``.

        An evaluation call is not pruned, so neither its row nor its node counts. Its node is in a scope of its own
        (``record_link_scope``), so no node of an inference record needs it. Both counts read the rows of a partial
        index (``data_item_of_inference``, ``data_record_node_scenario_bytes``).
        """
        items, nodes = self.database.items_table, self.database.nodes_table
        with self.database.transaction(read_only=True) as connection:
            held = connection.execute(
                select(
                    func.coalesce(
                        func.sum(func.coalesce(func.length(items.c.content_json), items.c.segment_length)), 0
                    )
                ).where(self.database.is_inference())
            ).scalar_one()
            held += connection.execute(
                select(func.coalesce(func.sum(nodes.c.body_bytes), 0)).where(node_of_scenario_call(nodes))
            ).scalar_one()
        return int(held)

    def purge_deleted_records(self, excess: int, max_bytes: int) -> None:
        """Purge the oldest soft-deleted inference records until ``excess`` is cleared or none remain."""
        deleted, nodes = self.database.deleted_table, self.database.nodes_table
        eligible = (
            item_is_inference(deleted, sqlite=self.database.sqlite),
            deleted.c.message_field.is_not(None),
        )
        after: tuple[float, int] | None = None
        while excess > 0:
            # Rebuild per page because the previous commit reduced ancestor reference counts in the database.
            sizes = EvictionSizes(nodes, ("owner",))
            conditions = list(eligible)
            if after is not None:
                after_time, after_sequence = after
                conditions.append(
                    or_(
                        deleted.c.deleted_at > after_time,
                        and_(deleted.c.deleted_at == after_time, deleted.c.sequence > after_sequence),
                    )
                )
            with self.database.transaction(read_only=True) as connection:
                page = (
                    connection.execute(
                        select(
                            deleted.c.sequence,
                            deleted.c.owner,
                            deleted.c.item_id,
                            deleted.c.message_field,
                            deleted.c.metadata_json,
                            deleted.c.deleted_at,
                            literal(0).label("body_bytes"),
                        )
                        .where(*conditions)
                        .order_by(deleted.c.deleted_at, deleted.c.sequence)
                        .limit(PRUNE_PAGE_SIZE)
                    )
                    .mappings()
                    .all()
                )
                sizes.read(connection, page)
            if not page:
                break
            chosen: list[RowMapping] = []
            for row in page:
                chosen.append(row)
                excess -= sizes.count(row)
                if excess <= 0:
                    break
            last = chosen[-1]
            after = (float(last["deleted_at"]), int(last["sequence"]))
            by_owner: dict[str, list[RowMapping]] = {}
            for row in chosen:
                by_owner.setdefault(row["owner"], []).append(row)
            purged = 0
            for owner, rows in by_owner.items():
                with self.database.transaction() as connection:
                    self.database.lock_scenarios(
                        connection, owner, scenarios_of(json.loads(row["metadata_json"]) for row in rows)
                    )
                    purged += self.item_deletes.purge_rows(connection, owner, rows)
            if purged < len(chosen):
                # A concurrent restore or purge took a row before ours; recheck actual bytes before continuing.
                excess = self.held_bytes() - max_bytes
            elif excess <= 0:
                break

    def deleted_node_bytes(self, sizes: EvictionSizes) -> int:
        """Return scenario-call node bytes held only by inactive inference records, keeping their counts in ``sizes``
        so live eviction does not over-evict around shared ancestors."""
        with self.database.transaction(read_only=True) as connection:
            return self.read_deleted_node_bytes(connection, sizes)

    def read_deleted_node_bytes(self, connection: Connection, sizes: EvictionSizes) -> int:
        deleted = self.database.deleted_table
        freed = 0
        after = 0
        while True:
            page = (
                connection.execute(
                    select(
                        deleted.c.sequence,
                        deleted.c.owner,
                        deleted.c.message_field,
                        literal(0).label("body_bytes"),
                    )
                    .where(
                        item_is_inference(deleted, sqlite=self.database.sqlite),
                        deleted.c.message_field.is_not(None),
                        deleted.c.sequence > after,
                    )
                    .order_by(deleted.c.sequence)
                    .limit(PRUNE_PAGE_SIZE)
                )
                .mappings()
                .all()
            )
            if not page:
                break
            sizes.read(connection, page)
            for row in page:
                freed += sizes.count(row)
            after = int(page[-1]["sequence"])
        return freed

    def prune(self, max_bytes: int) -> int:
        if self.archive:
            SegmentCompaction(self.database).archive_records(max_bytes)
            return 0
        items, nodes = self.database.items_table, self.database.nodes_table
        excess = self.held_bytes() - max_bytes
        if excess <= 0:
            return 0
        sizes = EvictionSizes(nodes, ("owner",))
        if self.item_deletes.lifecycle is None:
            self.purge_deleted_records(excess, max_bytes)
            excess = self.held_bytes() - max_bytes
            if excess <= 0:
                return 0
        else:
            # The deployment owns inactive rows in ``data_deleted_item``: never purge them, and exclude nodes only
            # they retain from live eviction.
            excess -= self.deleted_node_bytes(sizes)
            if excess <= 0:
                return 0
        evicted, after = 0, 0
        first_page = True
        while excess > 0:
            if not first_page:
                # Rebuild per page because the previous commit reduced ancestor reference counts in the database.
                sizes = EvictionSizes(nodes, ("owner",))
            with self.database.transaction(read_only=True) as connection:
                page = (
                    connection.execute(
                        select(
                            items.c.sequence,
                            items.c.owner,
                            items.c.item_id,
                            items.c.message_field,
                            items.c.metadata_json,
                            func.coalesce(func.length(items.c.content_json), items.c.segment_length, 0).label(
                                "body_bytes"
                            ),
                        )
                        .where(self.database.is_inference(), items.c.sequence > after)
                        .order_by(items.c.sequence)
                        .limit(PRUNE_PAGE_SIZE)
                    )
                    .mappings()
                    .all()
                )
                if not page:
                    break
                if not first_page and self.item_deletes.lifecycle is not None:
                    self.read_deleted_node_bytes(connection, sizes)
                sizes.read(connection, page)
            first_page = False
            chosen: list[tuple[RowMapping, int]] = []
            for row in page:
                size = sizes.count(row)
                chosen.append((row, size))
                excess -= size
                if excess <= 0:
                    break
            after = int(chosen[-1][0]["sequence"])
            by_owner: dict[str, list[tuple[RowMapping, int]]] = {}
            for row, size in chosen:
                by_owner.setdefault(row["owner"], []).append((row, size))
            for owner, rows in by_owner.items():
                evicted += self.evict_records(owner, rows)
        return evicted

    def evict_records(self, owner: str, rows: Sequence[tuple[RowMapping, int]]) -> int:
        """Delete the record items of ``owner`` in ``rows``, each with the bytes that deleting it frees, and add them
        to the losses of their origins. Return the number that it deleted: another writer can delete one first."""
        items, uses, losses = self.database.items_table, self.database.uses_table, self.database.losses_table
        metadata = {row["item_id"]: json.loads(row["metadata_json"]) for row, _ in rows}
        with self.database.transaction() as connection:
            self.database.lock_scenarios(connection, owner, scenarios_of(metadata.values()))
            present = set(
                connection.execute(
                    select(items.c.item_id).where(items.c.owner == owner, items.c.item_id.in_(list(metadata)))
                ).scalars()
            )
            kept = [(row, size) for row, size in rows if row["item_id"] in present]
            if not kept:
                return 0
            ids = [row["item_id"] for row, _ in kept]
            connection.execute(delete(uses).where(uses.c.owner == owner, uses.c.item_id.in_(ids)))
            connection.execute(delete(items).where(items.c.owner == owner, items.c.item_id.in_(ids)))
            self.database.trajectory_nodes(owner).release(
                connection, [int(row["sequence"]) for row, _ in kept if row["message_field"] is not None]
            )
            by_origin: dict[str, list[tuple[RowMapping, int]]] = {}
            for row, size in kept:
                by_origin.setdefault(metadata[row["item_id"]]["origin"]["scenario"], []).append((row, size))
            for scenario, members in by_origin.items():
                sequences = [int(row["sequence"]) for row, _ in members]
                added = RecordLoss(len(members), sum(size for _, size in members), min(sequences), max(sequences))
                mine = (losses.c.owner == owner, losses.c.scenario == scenario)
                previous = connection.execute(select(losses).where(*mine)).mappings().first()
                if previous is None:
                    connection.execute(
                        insert(losses).values(
                            owner=owner,
                            scenario=scenario,
                            record_count=added.record_count,
                            body_bytes=added.body_bytes,
                            first_sequence=added.first_sequence,
                            last_sequence=added.last_sequence,
                        )
                    )
                else:
                    connection.execute(
                        update(losses)
                        .where(*mine)
                        .values(
                            record_count=losses.c.record_count + added.record_count,
                            body_bytes=losses.c.body_bytes + added.body_bytes,
                            first_sequence=min(int(previous["first_sequence"]), added.first_sequence),
                            last_sequence=max(int(previous["last_sequence"]), added.last_sequence),
                        )
                    )
            return len(kept)

    def loss(self, owner: str, scenario: str) -> RecordLoss:
        check_owner(owner)
        losses = self.database.losses_table
        with self.database.transaction(read_only=True) as connection:
            row = (
                connection.execute(select(losses).where(losses.c.owner == owner, losses.c.scenario == scenario))
                .mappings()
                .first()
            )
        if row is None:
            return RecordLoss()
        return RecordLoss(
            *(int(row[name]) for name in ("record_count", "body_bytes", "first_sequence", "last_sequence"))
        )
