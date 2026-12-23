"""The sweeps over the items of one ``SQLWorkQueue``: expired leases and old final items (``SQLWorkMaintenance``)."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from sqlalchemy import and_, delete, exists, not_, select

from reef.core.work.inference import SERVING_KIND, SERVING_QUEUE
from reef.core.work.queue import FINAL_STATES, HELD_STATES, WorkItem
from reef.storage.coordination.work_queue import LEASE_EXPIRED_ERROR, WorkMaintenance, clock
from reef.storage.sql.coordination.database import WORK_SEQUENCE
from reef.storage.sql.coordination.work_queue_rows import SQLWorkPart, SQLWorkQueueBase, item_from_row, queue_operation
from reef.storage.sql.tables import batches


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

    def has_expired(self, *, now: float | None = None) -> bool:
        """Whether at least one held work item's lease has expired, checked without acquiring ``WORK_SEQUENCE``."""
        moment = clock(now)
        query = (
            select(self.table.c.item_id)
            .where(self.table.c.state.in_(sorted(HELD_STATES)), self.table.c.lease_expires_at < moment)
            .limit(1)
        )
        with self.database.read() as connection:
            return connection.execute(query).first() is not None

    @queue_operation
    def requeue_expired(self, *, now: float | None = None, limit: int | None = None) -> tuple[WorkItem, ...]:
        """Recover expired leases, optionally bounding the transaction for a REST response."""
        moment = clock(now)
        query = select(self.table).where(
            self.table.c.state.in_(sorted(HELD_STATES)), self.table.c.lease_expires_at < moment
        )
        if limit is not None:
            if limit < 1:
                raise ValueError("the recovery limit must be positive")
            query = query.order_by(self.table.c.lease_expires_at, self.table.c.created_sequence).limit(limit)
        # As in ``take``: no write lock when no lease expired.
        with self.database.read() as connection:
            if connection.execute(query.limit(1)).first() is None:
                return ()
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
        candidates = select(self.table.c.queue, self.table.c.item_id).where(
            self.table.c.state.in_(sorted(FINAL_STATES)), self.table.c.ended_at < finished_before, not_(latest_serving)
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
        keep_sets = {queue: set(item_ids) for queue, item_ids in (keep or {}).items() if item_ids}
        with self.database.write(WORK_SEQUENCE) as (connection, _counter):
            if not keep_sets:
                deleted = int(
                    connection.execute(
                        delete(self.table).where(
                            self.table.c.state.in_(sorted(FINAL_STATES)),
                            self.table.c.ended_at < finished_before,
                            not_(latest_serving),
                        )
                    ).rowcount
                    or 0
                )
            else:
                to_delete: dict[str, list[str]] = {}
                for queue_name, item_id in connection.execute(candidates).all():
                    if item_id not in keep_sets.get(queue_name, ()):
                        to_delete.setdefault(queue_name, []).append(item_id)
                deleted = 0
                for queue_name, ids in to_delete.items():
                    for batch in batches(ids):
                        deleted += int(
                            connection.execute(
                                delete(self.table).where(
                                    self.table.c.queue == queue_name,
                                    self.table.c.item_id.in_(batch),
                                )
                            ).rowcount
                            or 0
                        )
            connection.execute(orphan_lines)
            return deleted


__all__ = ["SQLWorkMaintenance"]
