"""The record retention of the SQL data store: the prune of the oldest record items, and their losses."""

from __future__ import annotations

import json
from collections.abc import Sequence

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import RowMapping

from reef.core.records_types import RecordLoss
from reef.core.work.data import check_owner
from reef.storage.data.record_retention import RecordRetentionStore
from reef.storage.sql.data.compaction import SegmentCompaction
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.schema import node_of_scenario_call
from reef.storage.sql.data.trajectory_nodes import EvictionSizes
from reef.storage.sql.data.uses import scenarios_of

#: The record items that one page of ``prune`` reads.
PRUNE_PAGE_SIZE = 256


class RecordRetention(RecordRetentionStore):
    """The retention of the record items of a data store.

    Values: ``database`` is the data store's database. ``data_record_loss`` has the ``RecordLoss`` of each origin
    scenario of an owner whose record items ``prune`` deleted.

    Purpose: it is the ``RecordRetentionStore`` of ``SQLDataStore`` (``DataStore.record_retention``).
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database
        self.archive = False

    def use_segment_archive(self) -> None:
        self.archive = True

    def prune(self, max_bytes: int) -> int:
        if self.archive:
            SegmentCompaction(self.database).archive_records(max_bytes)
            return 0
        items, nodes = self.database.items_table, self.database.nodes_table
        # An evaluation call is not pruned, so neither its row nor its node counts. Its node is in a scope of its own
        # (``record_link_scope``), so no node of an inference record needs it. Both counts read the rows of a partial
        # index (``data_item_of_inference``, ``data_record_node_scenario_bytes``).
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
        excess = int(held) - max_bytes
        sizes = EvictionSizes(nodes, ("owner",))
        evicted, after = 0, 0
        while excess > 0:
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
                sizes.read(connection, page)
            if not page:
                break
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
