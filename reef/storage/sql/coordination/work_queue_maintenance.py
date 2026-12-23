"""The sweeps over the items of one ``SQLWorkQueue``: expired leases and old final items (``SQLWorkMaintenance``)."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from functools import cached_property

from sqlalchemy import Select, and_, bindparam, delete, exists, not_, select

from reef.core.work.inference import SERVING_KIND, SERVING_QUEUE
from reef.core.work.queue import FINAL_STATES, HELD_STATES, WorkItem
from reef.storage.coordination.work_queue import LEASE_EXPIRED_ERROR, WorkMaintenance, clock
from reef.storage.sql.coordination.database import WORK_SEQUENCE
from reef.storage.sql.coordination.work_queue_rows import SQLWorkPart, SQLWorkQueueBase, item_from_row, queue_operation


class SQLWorkMaintenance(WorkMaintenance, SQLWorkPart):
    """The sweeps over the items of one ``SQLWorkQueue``.

    Values: ``work_queue`` is the queue that holds this part; ``database`` and ``table`` are its database and its item
    table. Each numbered change holds the ``WORK_SEQUENCE`` counter row, as the changes of ``work_queue`` do.

    Purpose: ``SQLWorkQueue.maintenance``.
    """

    def __init__(self, work_queue: SQLWorkQueueBase) -> None:
        self.work_queue = work_queue
        self.database = work_queue.database
        self.table = work_queue.table

    @cached_property
    def any_expired(self) -> Select[tuple[str]]:
        """The query of an item whose lease ended before ``look_moment``. Each look of an idle worker runs it."""
        return (
            select(self.table.c.item_id)
            .where(
                self.table.c.state.in_(sorted(HELD_STATES)), self.table.c.lease_expires_at < bindparam("look_moment")
            )
            .limit(1)
        )

    @queue_operation
    def requeue_expired(self, *, now: float | None = None, limit: int | None = None) -> tuple[WorkItem, ...]:
        """Recover expired leases, optionally bounding the transaction for a REST response."""
        if limit is not None and limit < 1:
            raise ValueError("the recovery limit must be positive")
        moment = clock(now)
        # As in ``take``: no write lock when no lease expired.
        with self.database.read() as connection:
            if connection.execute(self.any_expired, {"look_moment": moment}).first() is None:
                return ()
        query = select(self.table).where(
            self.table.c.state.in_(sorted(HELD_STATES)), self.table.c.lease_expires_at < moment
        )
        if limit is not None:
            query = query.order_by(self.table.c.lease_expires_at, self.table.c.created_sequence).limit(limit)
        if self.database.locks_rows:
            query = query.with_for_update(skip_locked=True)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            expired = [item_from_row(row) for row in connection.execute(query).mappings().all()]
            changed = []
            for item in expired:
                again = self.work_queue.has_attempts_left(item)
                changed.append(
                    self.work_queue.write_item(
                        connection,
                        counter,
                        item,
                        moment,
                        state="queued" if again else "failed",
                        error=LEASE_EXPIRED_ERROR,
                        worker_id=None,
                        lease_expires_at=None,
                        ended_at=None if again else moment,
                    )
                )
            return tuple(changed)

    @queue_operation
    def delete_final(self, *, finished_before: float, keep: Mapping[str, Collection[str]] | None = None) -> int:
        newer = self.table.alias("newer_serving")
        latest_serving = and_(
            self.table.c.queue == SERVING_QUEUE,
            self.table.c.kind == SERVING_KIND,
            not_(
                exists(
                    select(newer.c.item_id).where(
                        newer.c.queue == SERVING_QUEUE,
                        newer.c.kind == SERVING_KIND,
                        newer.c.scenario == self.table.c.scenario,
                        newer.c.created_sequence > self.table.c.created_sequence,
                    )
                )
            ),
        )
        statement = delete(self.table).where(
            self.table.c.state.in_(sorted(FINAL_STATES)), self.table.c.ended_at < finished_before, not_(latest_serving)
        )
        for queue, item_ids in (keep or {}).items():
            if item_ids:
                statement = statement.where(
                    not_(and_(self.table.c.queue == queue, self.table.c.item_id.in_(sorted(item_ids))))
                )
        log = self.database.tables.work_log
        orphan_lines = delete(log).where(
            not_(
                exists(
                    select(self.table.c.item_id).where(
                        self.table.c.queue == log.c.queue, self.table.c.item_id == log.c.item_id
                    )
                )
            )
        )
        with self.database.write(WORK_SEQUENCE) as (connection, _counter):
            deleted = int(connection.execute(statement).rowcount or 0)
            connection.execute(orphan_lines)
            return deleted


__all__ = ["SQLWorkMaintenance"]
