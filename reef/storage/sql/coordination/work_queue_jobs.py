"""What a SQL work queue keeps for training jobs only: the selected records (``SQLJobRecords``) and the locks of the
jobs (``SQLJobLocks``)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import delete, insert, select
from sqlalchemy.engine import Connection

from reef.core.work.queue import WorkItem
from reef.core.work.training import JOBS_QUEUE, job_records_content, record_uploads
from reef.storage.coordination.work_queue import JobLocks, JobRecords, WorkLeaseLostError
from reef.storage.sql.coordination.database import CoordinationDatabase
from reef.storage.sql.coordination.work_queue_rows import SQLWorkPart, SQLWorkRows, queue_operation


class SQLJobRecords(JobRecords, SQLWorkPart):
    """The record selections in the coordination database of the jobs queue.

    Values: ``database`` is the database of the queue and ``table`` its table of selections. ``select`` runs in the
    transaction that ends the job.

    Purpose: ``SQLWorkQueue.job_records``.
    """

    def __init__(self, database: CoordinationDatabase) -> None:
        self.database = database
        self.table = database.tables.job_record_selection

    @queue_operation
    def retained(self, scenario: str, job_id: str) -> str | None:
        with self.database.read() as connection:
            selected = connection.execute(
                select(self.table.c.content).where(self.table.c.scenario == scenario, self.table.c.job_id == job_id)
            ).first()
        return job_records_content(job_id) if selected is None else selected.content

    @queue_operation
    def forget(self, scenario: str) -> None:
        with self.database.write_queues((JOBS_QUEUE,)) as (connection, _):
            connection.execute(delete(self.table).where(self.table.c.scenario == scenario))

    def select(self, connection: Connection, item: WorkItem, claim: WorkItem | None) -> None:
        """Select a confirmed upload or explicit absence under the same queue lock as the terminal claim.

        An interrupted upload selects absence. Attempts without a registration preserve the legacy lookup.
        """
        if item.queue != JOBS_QUEUE:
            return
        state = record_uploads(item).get(str(item.attempt_count))
        if state is None:
            return
        if claim is None:
            raise WorkLeaseLostError("selecting job records requires the current claim")
        content = None
        if state == "stored":
            content = job_records_content(item.id, created_sequence=item.created_sequence, attempt=item.attempt_count)
        connection.execute(
            delete(self.table).where(self.table.c.scenario == item.scenario, self.table.c.job_id == item.id)
        )
        connection.execute(insert(self.table).values(scenario=item.scenario, job_id=item.id, content=content))


class SQLJobLocks(JobLocks):
    """The locks of the job rows of one ``SQLWorkQueue``.

    Values: ``rows`` are the rows of the queue. ``hold`` keeps the write transaction open across the caller's block.

    Purpose: ``SQLWorkQueue.job_locks``.
    """

    def __init__(self, rows: SQLWorkRows) -> None:
        self.rows = rows

    @contextmanager
    def hold(self, job_id: str) -> Iterator[WorkItem | None]:
        database = self.rows.database
        while True:
            # The caller acts on the item outside the database while it holds the lock, so the item must be on disk by then.
            # The end of a read waits for that, and the lock must find the same item.
            with database.read() as connection:
                read = self.rows.row(connection, JOBS_QUEUE, job_id)
            with database.connection(write=True) as connection:
                item = self.rows.row(connection, JOBS_QUEUE, job_id, lock=True)
                if (item and item.changed_sequence) == (read and read.changed_sequence):
                    yield item
                    return


__all__ = ["SQLJobLocks", "SQLJobRecords"]
