"""Publish a batch of trajectories under the row lock of the work item that produced it (RFC #1525)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from sqlalchemy import func, insert, select
from sqlalchemy.engine import Connection, RowMapping

from reef.core.work.data import MAX_ITEMS_PER_CREATE, check_owner
from reef.core.work.queue import WorkItem
from reef.protocol.base import canonical_json, require_integer
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue
from reef.storage.data.item_kinds import json_digest
from reef.storage.data.items import ItemConflictError, NewItem
from reef.storage.data.store import DataStore
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.postgres import PostgresDataDatabase
from reef.storage.sql.data.store import SQLDataStore


@dataclass(frozen=True)
class TrajectoryReceipt:
    """One committed group of a work item, as returned by ``TrajectoryPublisher``.

    Values: ``group_number`` is the producer's nonnegative group ID across attempts of that work item.
    ``worker_id`` and ``attempt`` identify the original publisher. Each entry of ``items`` is the trajectory ID,
    insertion sequence and content digest at publication, in input order.

    Purpose: a worker can recover the exact versions it committed, even after cancellation or later data edits.
    """

    group_number: int
    worker_id: str
    attempt: int
    items: tuple[tuple[str, int, str], ...]


def saved_receipt(row: RowMapping) -> TrajectoryReceipt:
    """Read the immutable receipt, without consulting the current contents of any trajectory."""
    items = tuple((name, sequence, digest) for name, sequence, digest in json.loads(row["items_json"]))
    return TrajectoryReceipt(row["group_number"], row["worker_id"], row["attempt"], items)


def server_time(connection: Connection) -> float:
    """PostgreSQL's time after a lock wait, independent of when the transaction started."""
    return float(connection.execute(select(func.extract("epoch", func.clock_timestamp()))).scalar_one())


class TrajectoryPublisher:
    """Publish trajectories from an owner-scoped queue on the same PostgreSQL database as the data store.

    Values: ``store`` and ``queue`` are open local stores with the same PostgreSQL URL. Their schemas may differ.
    A producer names the data owner in the work payload's top-level ``owner`` field.

    Purpose: a worker with a claim from ``take`` publishes one bounded group at a time. A reader with access to the
    owner's queue can recover the receipts by work incarnation until work retention removes the item.
    """

    @staticmethod
    def supported(store: DataStore, queue: WorkQueue) -> bool:
        """Only offer a shared transaction for the same PostgreSQL connection settings."""
        return (
            isinstance(store, SQLDataStore)
            and isinstance(store.database, PostgresDataDatabase)
            and isinstance(queue, SQLWorkQueue)
            and isinstance(queue.database, PostgresCoordinationDatabase)
            and store.database.engine is not None
            and queue.database.engine is not None
            and store.database.engine.url == queue.database.engine.url
        )

    def __init__(self, store: DataStore, queue: WorkQueue) -> None:
        if not self.supported(store, queue):
            raise ValueError("trajectory publication requires local stores on the same PostgreSQL database")
        self.store = cast(SQLDataStore, store)
        self.database = cast(PostgresDataDatabase, self.store.database)
        self.queue = cast(SQLWorkQueue, queue)
        self.queue_database = cast(PostgresCoordinationDatabase, self.queue.database)
        self.table = self.queue.database.tables.trajectory_publication

    def receipts(
        self, owner: str, work: WorkItem, *, after: int = -1, limit: int = 100
    ) -> tuple[TrajectoryReceipt, ...]:
        """Committed groups of ``work`` for ``owner``, across attempts, in group number order after ``after``.

        Pass a fresh queue read, including a cancelled or finished item, or an earlier claim. The creation sequence
        separates a new item with the same ID. Resume after the last group number of a page of at most 100 groups.
        """
        check_owner(owner)
        require_integer(after, "after", minimum=-1)
        require_integer(limit, "limit", minimum=1)
        if limit > 100:
            raise ValueError("a receipt page holds at most 100 groups")
        columns = self.table.c
        query = (
            select(self.table)
            .where(
                columns.queue == work.queue,
                columns.item_id == work.id,
                columns.created_sequence == work.created_sequence,
                columns.owner == owner,
                columns.data_schema == self.database.schema,
                columns.group_number > after,
            )
            .order_by(columns.group_number)
            .limit(limit)
        )
        with self.database.transaction(single_read=True) as connection:
            return tuple(saved_receipt(row) for row in connection.execute(query).mappings())

    def publish(
        self,
        owner: str,
        claim: WorkItem,
        group_number: int,
        items: Sequence[NewItem],
        *,
        expected_instance_ids: Mapping[str, Mapping[str, str]] | None = None,
    ) -> TrajectoryReceipt:
        """Commit one group under a live claim, using the checks and membership rules of ``DataStore.create``.

        The same ordered group returns its first receipt, even after the claim ends. A different input for the
        same number raises ``ItemConflictError``. A new group under an expired or superseded claim raises
        ``WorkLeaseLostError``. Only the original work incarnation can have this receipt.
        """
        require_integer(group_number, "group_number")
        if not 1 <= len(items) <= MAX_ITEMS_PER_CREATE or any(
            item.metadata.get("kind") != "trajectory" for item in items
        ):
            raise ValueError(f"a group holds 1 to {MAX_ITEMS_PER_CREATE} trajectories")
        worker = claim.worker_id
        if worker is None:
            raise WorkLeaseLostError("a trajectory publication requires a claimed work item")

        # Validation and any segment I/O precede the work row lock. Unused segments follow normal reclamation.
        writes = self.store.item_writes
        pending = writes.prepare_create(owner, items, None, expected_instance_ids)
        fingerprint = json_digest(
            {
                "items": [[item.item_id, metadata, digest] for item, metadata, digest in pending.prepared],
                "set_instances": pending.expected_instance_ids,
            }
        )
        key = {
            "queue": claim.queue,
            "item_id": claim.id,
            "created_sequence": claim.created_sequence,
            "group_number": group_number,
        }
        with self.queue_database.refusals_on_disk(), self.database.transaction() as connection:
            # Staged files have fresh IDs. Pin them against reclaim on this connection before the
            # work row so a slow backing store cannot block lease renewal or cancellation.
            held_segments = frozenset(row["segment_id"] for row in pending.values.values() if row["segment_id"])
            receipt = select(self.table).filter_by(**key)
            # A retry after a purge can stage a replacement file it will never publish. This unlocked
            # lookup only skips that read. The locked checks below still decide every replay.
            replay = (
                bool(held_segments)
                and connection.scalar(receipt.with_only_columns(self.table.c.group_number)) is not None
            )
            if not replay:
                self.database.check_segments(connection, owner, held_segments)
            # The work row precedes shared data writes. Never take a queue counter here.
            current = self.queue.rows.row(connection, claim.queue, claim.id, lock=True)
            if current is None or current.created_sequence != claim.created_sequence:
                raise WorkLeaseLostError("the claimed work item no longer exists")
            if current.payload.get("owner") != owner:
                raise ValueError("the stored work payload must name the trajectory owner")
            previous = connection.execute(receipt).mappings().first()
            if previous is not None:
                if (
                    previous["data_schema"] != self.database.schema
                    or previous["owner"] != owner
                    or previous["input_digest"] != fingerprint
                ):
                    raise ItemConflictError(f"trajectory group {group_number} was already published with other input")
                return saved_receipt(previous)
            if replay:
                raise WorkLeaseLostError("the publication receipt was removed during replay")

            self.queue.rows.check_holder(current, claim.queue, claim.id, worker, server_time(connection), claim=claim)
            stored = writes.write_creates_within(
                connection, owner, pending, lock_existing=True, held_segments=held_segments
            )
            versions = tuple((item.item_id, item.sequence, item.digest) for item in stored)
            connection.execute(
                insert(self.table).values(
                    **key,
                    owner=owner,
                    data_schema=self.database.schema,
                    worker_id=worker,
                    attempt=current.attempt_count,
                    input_digest=fingerprint,
                    items_json=canonical_json(versions),
                )
            )
            # A data lock may have outlasted the lease. Renewal and takeover also require our locked work row.
            self.queue.rows.check_holder(current, claim.queue, claim.id, worker, server_time(connection), claim=claim)
            return TrajectoryReceipt(group_number, worker, current.attempt_count, versions)
