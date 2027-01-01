"""The sweeps over the items of one ``SQLWorkQueue``: expired leases and old final items (``SQLWorkMaintenance``)."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import replace
from functools import cached_property

from sqlalchemy import Select, and_, bindparam, delete, exists, not_, select, update

from reef.core.work.inference import SERVING_KIND, SERVING_QUEUE
from reef.core.work.queue import FINAL_STATES, HELD_STATES, WorkItem
from reef.core.work.training import JOBS_QUEUE
from reef.storage.coordination.work_queue import LEASE_EXPIRED_ERROR, WorkMaintenance
from reef.storage.sql.coordination.database import WORK_SEQUENCE
from reef.storage.sql.coordination.work_queue_rows import (
    SQLWorkPart,
    SQLWorkQueueBase,
    item_from_row,
    queue_operation,
    settle_training_stops,
)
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

    def has_expired(self, *, now: float | None = None) -> bool:
        """Whether at least one held work item's lease has expired, checked without acquiring ``WORK_SEQUENCE``."""
        moment = self.database.moment(now)
        with self.database.read() as connection:
            return connection.execute(self.any_expired, {"look_moment": moment}).first() is not None

    @queue_operation
    def requeue_expired(self, *, now: float | None = None, limit: int | None = None) -> tuple[WorkItem, ...]:
        """Recover expired leases, optionally bounding the transaction for a REST response."""
        if limit is not None and limit < 1:
            raise ValueError("the recovery limit must be positive")
        moment = self.database.moment(now)
        # As in ``take``: no write lock when no lease expired.
        with self.database.read() as connection:
            if connection.execute(self.any_expired, {"look_moment": moment}).first() is None:
                return ()
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            # The estimate of the time can have changed while this call waited for the counter.
            moment = self.database.moment(now)
            query = select(self.table).where(
                self.table.c.state.in_(sorted(HELD_STATES)), self.table.c.lease_expires_at < moment
            )
            if limit is not None:
                query = query.order_by(self.table.c.lease_expires_at, self.table.c.created_sequence).limit(limit)
            if self.database.locks_rows:
                query = query.with_for_update(skip_locked=True)
            requeue_item = (
                update(self.table)
                .where(
                    self.table.c.queue == bindparam("expired_queue"),
                    self.table.c.item_id == bindparam("expired_item_id"),
                )
                .values(
                    changed_sequence=bindparam("requeue_sequence"),
                    changed_at=moment,
                    state=bindparam("next_state"),
                    error=LEASE_EXPIRED_ERROR,
                    worker_id=None,
                    lease_expires_at=None,
                    ended_at=bindparam("end_time"),
                )
            )
            changed = []
            for row in connection.execute(query).mappings().all():
                item = item_from_row(row)
                again = self.work_queue.has_attempts_left(item)
                changed.append(
                    replace(
                        item,
                        changed_sequence=counter.next(),
                        state="queued" if again else "failed",
                        error=LEASE_EXPIRED_ERROR,
                        worker_id=None,
                        lease_expires_at=None,
                        ended_at=None if again else moment,
                    )
                )
            if changed:
                connection.execute(
                    requeue_item,
                    [
                        {
                            "expired_queue": item.queue,
                            "expired_item_id": item.id,
                            "requeue_sequence": item.changed_sequence,
                            "next_state": item.state,
                            "end_time": item.ended_at,
                        }
                        for item in changed
                    ],
                )
                exhausted = [item.id for item in changed if item.queue == JOBS_QUEUE and item.final]
                for batch in batches(exhausted):
                    settle_training_stops(
                        connection, self.database.tables.training_stop, JOBS_QUEUE, batch, failed=True, now=moment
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
        deletable = (
            self.table.c.state.in_(sorted(FINAL_STATES)),
            self.table.c.ended_at < finished_before,
            not_(latest_serving),
        )
        # As in ``take``: no write lock when there is nothing to delete.
        with self.database.read() as connection:
            candidates = connection.execute(select(self.table.c.queue, self.table.c.item_id).where(*deletable)).all()
        keep_sets = {queue: set(item_ids) for queue, item_ids in (keep or {}).items()}
        to_delete: dict[str, list[str]] = {}
        for queue_name, item_id in candidates:
            if item_id not in keep_sets.get(queue_name, ()):
                to_delete.setdefault(queue_name, []).append(item_id)
        if not to_delete:
            return 0
        log = self.database.tables.work_log
        deleted = 0
        # One transaction for all the items: a resume of an evaluation runs its missing rollouts, so it must find all
        # of them or none.
        with self.database.write(WORK_SEQUENCE) as (connection, _counter):
            for queue_name, item_ids in to_delete.items():
                for batch in batches(item_ids):
                    # Check the conditions again: a producer can have queued an item again since the read.
                    deleted_ids = (
                        connection.execute(
                            delete(self.table)
                            .where(self.table.c.queue == queue_name, self.table.c.item_id.in_(batch), *deletable)
                            .returning(self.table.c.item_id)
                        )
                        .scalars()
                        .all()
                    )
                    # The items go first: ``SQLWorkLogs.append`` locks its item, so no line comes after this delete.
                    connection.execute(delete(log).where(log.c.queue == queue_name, log.c.item_id.in_(deleted_ids)))
                    deleted += len(deleted_ids)
        return deleted


__all__ = ["SQLWorkMaintenance"]
