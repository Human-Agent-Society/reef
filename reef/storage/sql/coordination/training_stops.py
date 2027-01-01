"""Durable stop delivery for training attempts that can outlive their workers."""

from __future__ import annotations

from sqlalchemy import ColumnElement, and_, delete, func, insert, select, update

from reef.core.training_jobs import TrainingAttempt
from reef.core.work.queue import WorkItem
from reef.core.work.training import JOBS_QUEUE
from reef.storage.coordination.work_queue import TrainingStops, WorkLeaseLostError
from reef.storage.sql.coordination.work_queue_rows import SQLWorkPart, SQLWorkQueueBase, queue_operation


class SQLTrainingStops(TrainingStops, SQLWorkPart):
    """Stop intents in the coordination database of the jobs queue.

    Values: a null due time marks a possible dispatch. A non-null time is the first or next
    permitted delivery. Retention of the queue item has no effect on this table.

    Purpose: serialize dispatch with cancellation, then deliver without holding a lock across a backend call.
    """

    def __init__(self, queue: SQLWorkQueueBase) -> None:
        self.queue = queue
        self.database = queue.database
        self.table = self.database.tables.training_stop

    def key(self, attempt: TrainingAttempt) -> ColumnElement[bool]:
        """Identify a dispatch even after the job ID has been reused."""
        columns = self.table.c
        return and_(
            columns.job_id == attempt.job_id,
            columns.created_sequence == attempt.created_sequence,
            columns.attempt == attempt.attempt_count,
        )

    @queue_operation
    def record(self, item: WorkItem) -> TrainingAttempt:
        if item.queue != JOBS_QUEUE or item.worker_id is None or not item.run_scope:
            raise WorkLeaseLostError("a recoverable dispatch requires a held job with a run scope")
        with self.database.connection(write=True) as connection:
            held = self.queue.held(
                connection, JOBS_QUEUE, item.id, item.worker_id, self.database.current_time(), claim=item
            )
            now = self.database.current_time()
            if (
                held.run_scope != item.run_scope
                or held.kind != item.kind
                or (held.lease_expires_at is not None and held.lease_expires_at < now)
            ):
                raise WorkLeaseLostError(f"lost the dispatch of job {item.id}")
            attempt = TrainingAttempt(held.id, held.created_sequence, held.attempt_count)
            columns = self.table.c
            # A different scope cannot adopt the previous backend's run.
            connection.execute(
                update(self.table)
                .where(columns.job_id == held.id, columns.scope != held.run_scope, columns.due_at.is_(None))
                .values(due_at=now)
            )
            if connection.execute(select(columns.job_id).where(self.key(attempt))).first() is None:
                connection.execute(
                    insert(self.table).values(
                        job_id=held.id,
                        created_sequence=held.created_sequence,
                        attempt=held.attempt_count,
                        kind=held.kind,
                        scope=held.run_scope,
                        deliveries=0,
                    )
                )
            return attempt

    @queue_operation
    def request_stop(self, item: WorkItem) -> None:
        if item.queue != JOBS_QUEUE or item.worker_id is None:
            raise WorkLeaseLostError("a checkpoint refusal requires a held job")
        with self.database.connection(write=True) as connection:
            held = self.queue.held(
                connection, JOBS_QUEUE, item.id, item.worker_id, self.database.current_time(), claim=item
            )
            now = self.database.current_time()
            if held.lease_expires_at is not None and held.lease_expires_at < now:
                raise WorkLeaseLostError(f"lost the dispatch of job {item.id}")
            attempt = TrainingAttempt(held.id, held.created_sequence, held.attempt_count)
            connection.execute(
                update(self.table).where(self.key(attempt), self.table.c.due_at.is_(None)).values(due_at=now)
            )

    def pending(self, attempt: TrainingAttempt) -> bool:
        columns = self.table.c
        with self.database.read() as connection:
            query = select(columns.job_id).where(self.key(attempt), columns.due_at.is_not(None))
            return connection.execute(query).first() is not None

    @queue_operation
    def take(self, kind: str, scope: str) -> TrainingAttempt | None:
        columns = self.table.c
        query = (
            select(self.table)
            .where(columns.kind == kind, columns.scope == scope, columns.due_at <= self.database.current_time())
            .order_by(columns.due_at, columns.created_sequence, columns.attempt)
            .limit(1)
        )
        # Avoid taking SQLite's writer lock on every idle poll. Recheck inside the write transaction.
        if self.database.locks_rows:
            query = query.with_for_update(skip_locked=True)
        else:
            with self.database.read() as connection:
                if connection.execute(query).first() is None:
                    return None
        with self.database.connection(write=True) as connection:
            row = connection.execute(query).mappings().first()
            if row is None:
                return None
            attempt = TrainingAttempt(row["job_id"], row["created_sequence"], row["attempt"])
            delay = min(60, 2 ** min(row["deliveries"], 6))
            connection.execute(
                update(self.table)
                .where(self.key(attempt))
                .values(deliveries=columns.deliveries + 1, due_at=self.database.current_time() + delay)
            )
            return attempt

    @queue_operation
    def acknowledge(self, kind: str, scope: str, attempt: TrainingAttempt) -> None:
        columns = self.table.c
        with self.database.connection(write=True) as connection:
            connection.execute(
                delete(self.table).where(
                    self.key(attempt), columns.kind == kind, columns.scope == scope, columns.deliveries > 0
                )
            )

    def counts(self, kind: str, scope: str) -> tuple[int, int]:
        columns = self.table.c
        with self.database.read() as connection:
            counts = connection.execute(
                select(func.count(), func.count().filter(columns.deliveries > 1)).where(
                    columns.kind == kind, columns.scope == scope, columns.due_at.is_not(None)
                )
            ).one()
            return counts[0], counts[1]
