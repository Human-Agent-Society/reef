"""The log lines of the attempts of ``SQLWorkQueue`` items, in the ``work_log`` table (``SQLWorkLogs``)."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from reef.core.work.queue import WorkLogLine
from reef.storage.coordination.work_queue import WorkConflictError, WorkLogs, check_log_page
from reef.storage.sql.coordination.database import CoordinationDatabase
from reef.storage.sql.coordination.work_queue_rows import SQLWorkPart, queue_operation


class SQLWorkLogs(WorkLogs, SQLWorkPart):
    """The log lines of the attempts in the ``work_log`` table of a coordination database.

    Values: ``database`` is the coordination database of one ``SQLWorkQueue``. A line names its item by queue and ID;
    the item row is in the ``work_item`` table of the same database.

    Purpose: ``SQLWorkQueue.logs``.
    """

    def __init__(self, database: CoordinationDatabase) -> None:
        self.database = database

    @queue_operation
    def append(
        self,
        queue: str,
        item_id: str,
        attempt: int,
        lines: Sequence[WorkLogLine],
        *,
        created_sequence: int | None = None,
        refuse_conflicts: bool = False,
    ) -> None:
        """``WorkLogs.append``; with ``refuse_conflicts``, ``WorkConflictError`` when a stored line of a number of
        ``lines`` differs from the new one, checked in the transaction of the write, so none of ``lines`` is kept."""
        if not lines:
            return
        log = self.database.tables.work_log
        rows = [
            {
                "queue": queue,
                "item_id": item_id,
                "attempt": attempt,
                "number": line.number,
                "at": line.at,
                "level": line.level,
                "logger": line.logger,
                "message": line.message,
            }
            for line in lines
        ]
        items = self.database.tables.work_item
        batch_size = 100
        with self.database.connection(write=True) as connection:
            # The lock makes a delete of the item wait for these lines, so that it deletes them with the item.
            current = connection.scalar(
                select(items.c.created_sequence)
                .where(items.c.queue == queue, items.c.item_id == item_id)
                .with_for_update(read=True)
            )
            if current is None or (created_sequence is not None and current != created_sequence):
                return
            insert = sqlite_insert if connection.dialect.name == "sqlite" else postgresql_insert
            for start in range(0, len(rows), batch_size):
                connection.execute(
                    insert(log)
                    .values(rows[start : start + batch_size])
                    .on_conflict_do_nothing(index_elements=["queue", "item_id", "attempt", "number"])
                )
            if refuse_conflicts:
                numbers = [line.number for line in lines]
                stored = {
                    int(row["number"]): WorkLogLine(
                        int(row["number"]), float(row["at"]), row["level"], row["logger"], row["message"]
                    )
                    for row in connection.execute(
                        select(log).where(
                            log.c.queue == queue,
                            log.c.item_id == item_id,
                            log.c.attempt == attempt,
                            log.c.number >= min(numbers),
                            log.c.number <= max(numbers),
                        )
                    ).mappings()
                }
                if any(stored.get(line.number, line) != line for line in lines):
                    raise WorkConflictError("log number already has different content")

    @queue_operation
    def read(
        self, queue: str, item_id: str, attempt: int, *, after: int = -1, limit: int = 500
    ) -> tuple[WorkLogLine, ...]:
        check_log_page(after, limit)
        log = self.database.tables.work_log
        query = (
            select(log)
            .where(log.c.queue == queue, log.c.item_id == item_id, log.c.attempt == attempt, log.c.number > after)
            .order_by(log.c.number)
            .limit(limit)
        )
        with self.database.read() as connection:
            return tuple(
                WorkLogLine(int(row["number"]), float(row["at"]), row["level"], row["logger"], row["message"])
                for row in connection.execute(query).mappings().all()
            )


__all__ = ["SQLWorkLogs"]
