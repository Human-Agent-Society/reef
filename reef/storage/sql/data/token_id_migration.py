"""The one-time migration of the calls that an earlier Reef stored with all their token IDs (``token_id_step``)."""

from __future__ import annotations

import json
import logging

from sqlalchemy import and_, bindparam, inspect, or_, select, update
from sqlalchemy.engine import Connection, RowMapping

from reef.protocol.base import JsonValue, ReefError
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.token_id_step import MIGRATION_TABLE, migration_table
from reef.storage.sql.data.token_ids import CallTokenIds, StoredTokenIds, attach_token_ids, detach_token_ids
from reef.storage.sql.data.trajectory_nodes import (
    SEGMENT_COLUMNS,
    NodeTexts,
    TrajectoryNodes,
    resolved_token_ids,
    token_columns,
    trajectory_json,
)

logger = logging.getLogger(__name__)

#: The nodes and the content bytes that one transaction converts. A larger node has a transaction of its own.
MIGRATION_ROWS = 256
MIGRATION_BYTES = 16 * 2**20


class TokenIdMigration:
    """Converts the nodes of an open database, and then lets other stores open it.

    Each transaction converts the next nodes and moves the row of ``MIGRATION_TABLE`` past them. So a migration that
    stopped at any point goes on from its last commit when it runs again. Before a transaction commits, it reads its
    nodes back and compares each call with the one that it read before the change: it changes no call, or it raises.

    The content of a converted node in a segment moves into its row, and ``SegmentCompaction`` packs it later. The old
    segments stay until then. No service can use the database meanwhile.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database
        self.progress = migration_table(database.nodes_table.schema)

    def run(self) -> None:
        """Convert all nodes that are left. Nothing for a database that needs no migration."""
        with self.database.transaction(read_only=True) as connection:
            if not inspect(connection).has_table(MIGRATION_TABLE, schema=self.progress.schema):
                logger.info("token ID migration: the data store has no calls of an earlier Reef")
                return
        done = 0
        while converted := self.convert_next():
            done += converted
            logger.info("token ID migration: %d calls read and compared", done)

    def convert_next(self) -> int:
        """Convert the next nodes in one transaction and return their number. Without one, drop ``MIGRATION_TABLE`` and
        return 0."""
        with self.database.transaction() as connection:
            reached = connection.execute(select(self.progress).with_for_update()).mappings().one()
            owner, sequences = self.next_nodes(connection, reached)
            if not sequences:
                self.progress.drop(connection)
                return 0
            self.convert(connection, self.database.trajectory_nodes(owner), sequences)
            connection.execute(update(self.progress).values(owner=owner, node_sequence=sequences[-1]))
        return len(sequences)

    def next_nodes(self, connection: Connection, reached: RowMapping) -> tuple[str, list[int]]:
        """The owner and the sequences of the nodes of one transaction, after the node ``reached``."""
        table = self.database.nodes_table
        after = or_(
            table.c.owner > reached["owner"],
            and_(table.c.owner == reached["owner"], table.c.node_sequence > reached["node_sequence"]),
        )
        rows = connection.execute(
            select(table.c.owner, table.c.node_sequence, table.c.body_bytes)
            .where(after)
            .order_by(table.c.owner, table.c.node_sequence)
            .limit(MIGRATION_ROWS)
        ).all()
        sequences: list[int] = []
        size = 0
        for owner, sequence, body_bytes in rows:
            size += int(body_bytes)
            if owner != rows[0].owner or (sequences and size > MIGRATION_BYTES):
                break
            sequences.append(int(sequence))
        return (str(rows[0].owner) if rows else "", sequences)

    def convert(self, connection: Connection, nodes: TrajectoryNodes, sequences: list[int]) -> None:
        """Convert the nodes ``sequences`` of one owner. The parent of each is among them or converted already."""
        table = self.database.nodes_table
        query = select(table).where(nodes.nodes.condition(), table.c.node_sequence.in_(sequences))
        rows = connection.execute(query.order_by(table.c.node_sequence)).mappings().all()
        before = nodes.texts(connection, rows)
        calls: dict[int, tuple[int | None, CallTokenIds]] = {}
        texts: dict[int, NodeTexts] = {}
        for row in rows:
            sequence = int(row["node_sequence"])
            call: JsonValue = json.loads(before[sequence].call_json)
            detached = detach_token_ids(call)
            if detached is None:
                continue
            parent = row["parent_sequence"]
            calls[sequence] = (None if parent is None else int(parent), detached[1])
            texts[sequence] = before[sequence]._replace(call_json=trajectory_json(detached[0]))
        if not calls:
            return
        stored = nodes.stored_token_ids(connection, calls)
        values = [self.changed_columns(sequence, texts[sequence], stored[sequence]) for sequence in calls]
        connection.execute(
            update(table)
            .where(nodes.nodes.condition(), table.c.node_sequence == bindparam("row_sequence"))
            .values({name: bindparam(f"new_{name}") for name in values[0] if name != "row_sequence"}),
            [
                {name if name == "row_sequence" else f"new_{name}": value for name, value in row.items()}
                for row in values
            ],
        )
        self.compare(connection, nodes, {sequence: before[sequence] for sequence in calls})

    def changed_columns(self, sequence: int, texts: NodeTexts, token_ids: StoredTokenIds) -> dict[str, object]:
        """The columns of a converted node, whose content is in its row, and its key as ``row_sequence``."""
        return {
            "row_sequence": sequence,
            **texts._asdict(),
            **token_columns(texts, token_ids),
            **dict.fromkeys(SEGMENT_COLUMNS),
        }

    def compare(self, connection: Connection, nodes: TrajectoryNodes, before: dict[int, NodeTexts]) -> None:
        """``ReefError`` unless the stored nodes give the content ``before``, which they had before the change."""
        rows = nodes.paths(connection, before, *nodes.content_columns())
        after = nodes.texts(connection, rows)
        token_ids = resolved_token_ids(rows, after, before)
        for sequence, old in before.items():
            new = after[sequence]
            call = trajectory_json(attach_token_ids(json.loads(new.call_json), token_ids[sequence]))
            # The same text is the same call. Another text can differ in its spaces or escapes only.
            if (call != old.call_json and call != trajectory_json(json.loads(old.call_json))) or (
                new.entries_json,
                new.shape_json,
            ) != (old.entries_json, old.shape_json):
                raise ReefError(
                    f"the migration would change the call of trajectory node {sequence}, so it stopped before it"
                )


__all__ = ["TokenIdMigration"]
