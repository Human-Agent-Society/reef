"""The moves of the digests of the task items of the SQL data store, and their cursor."""

from __future__ import annotations

import json
import time

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection

from reef.storage.data.store import StoredItem, TaskDigestMove
from reef.storage.sql.data.database import SQLDataDatabase


class TaskDigests:
    """The moves of the digests of the task items of a data store.

    Values: ``database`` is the data store's database. ``data_task_digest_move`` has one row for each
    ``TaskDigestMove``, with its time, and ``data_task_digest_cursor`` has at most one row, ``id`` 1, with the cursor
    of ``DataStore.move_task_digests``.

    Purpose: ``SQLDataStore`` delegates the task digest operations of ``DataStore`` to it.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def start_task_digest_cursor(self, connection: Connection) -> None:
        """Give ``data_task_digest_cursor`` its row, at sequence 0, when it has none. The caller holds the lock of the
        stores that open the database together."""
        cursor = self.database.task_digest_cursor_table
        if connection.execute(select(cursor.c.id)).first() is None:
            connection.execute(insert(cursor).values(id=1, through_sequence=0))

    def task_items_after(self, sequence: int, limit: int) -> tuple[StoredItem, ...]:
        items = self.database.items_table
        with self.database.transaction() as connection:
            rows = connection.execute(
                select(items.c.sequence, items.c.owner, items.c.item_id, items.c.metadata_json, items.c.digest)
                .where(items.c.kind == "task", items.c.sequence > sequence)
                .order_by(items.c.sequence)
                .limit(limit)
            ).all()
        return tuple(
            StoredItem(row.sequence, row.owner, row.item_id, json.loads(row.metadata_json), row.digest) for row in rows
        )

    def move_task_digest(self, owner: str, item_id: str, older_digest: str, digest: str) -> bool:
        move = TaskDigestMove(owner, item_id, older_digest, digest)
        items = self.database.items_table
        with self.database.transaction() as connection:
            changed = connection.execute(
                update(items)
                .where(
                    items.c.owner == owner,
                    items.c.item_id == item_id,
                    items.c.kind == "task",
                    items.c.digest == older_digest,
                )
                .values(digest=digest)
            ).rowcount
            if changed != 1:
                return False
            connection.execute(
                insert(self.database.task_digest_moves_table).values(
                    owner=move.owner,
                    item_id=move.item_id,
                    older_digest=move.older_digest,
                    digest=move.digest,
                    moved_at=time.time(),
                )
            )
        return True

    def task_digest_moves(self) -> tuple[TaskDigestMove, ...]:
        moves = self.database.task_digest_moves_table
        with self.database.transaction() as connection:
            rows = connection.execute(
                select(moves.c.owner, moves.c.item_id, moves.c.older_digest, moves.c.digest).order_by(
                    moves.c.moved_at, moves.c.owner, moves.c.item_id
                )
            ).all()
        return tuple(TaskDigestMove(row.owner, row.item_id, row.older_digest, row.digest) for row in rows)

    def task_digest_cursor(self) -> int:
        cursor = self.database.task_digest_cursor_table
        with self.database.transaction() as connection:
            return int(connection.execute(select(cursor.c.through_sequence).where(cursor.c.id == 1)).scalar_one())

    def advance_task_digest_cursor(self, sequence: int) -> None:
        cursor = self.database.task_digest_cursor_table
        with self.database.transaction() as connection:
            connection.execute(
                update(cursor)
                .where(cursor.c.id == 1, cursor.c.through_sequence < sequence)
                .values(through_sequence=sequence)
            )
