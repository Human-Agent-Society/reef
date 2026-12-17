"""Atomic Recipe transitions on the scenario's state documents.

The journal is separate from the store a recipe reads. Its snapshot is the public procedure,
not the private runner state. PostgreSQL keeps the coordination schema in the record database.
SQLite uses two files. Hold its coordination write lock across the scenario commit, with no
changes to the coordination file. A later work acknowledgement is safe to lose.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Connection

from reef.core.values import JsonValue
from reef.core.work.commands import RECIPE_COMMANDS
from reef.protocol.recipe.commands import RecipeCommandResult
from reef.protocol.recipe.snapshot import RecipeRevision
from reef.storage.coordination.control_lease import ControlLease
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkItem, WorkLeaseLostError
from reef.storage.data.tasks import TaskStorage
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.scenario.postgres import PostgresScenarioDatabase
from reef.storage.sql.scenario.tasks import SQLTaskStore


def journal_name(store: SQLTaskStore) -> str:
    """Reserve one journal per trainer, including component namespaces."""
    prefix, separator, _ = store.name.rpartition("/")
    return f"{prefix}{separator}recipe-journal"


def open_journal(
    storage: TaskStorage, name: str, lease: ControlLease, owner: str, epoch: int, digest: str
) -> RecipeJournal | None:
    """Only the SQL scenario store and a local lease support fenced transitions."""
    if not isinstance(lease, SQLControlLease):
        return None
    store = storage.open(name)
    if not isinstance(store, SQLTaskStore):
        return None
    if lease.database.locks_rows != isinstance(store.database, PostgresScenarioDatabase):
        # Mixed stores keep the synchronous API. Never run lease SQL in an unrelated database.
        return None
    return RecipeJournal(store, lease, owner, epoch, digest)


def read_document(store: SQLTaskStore, connection: Connection, key: str) -> dict[str, Any] | None:
    table = store.tables.state_documents
    row = connection.execute(
        select(table.c.document).where(store.matching(table, document_key=key, store_name=journal_name(store)))
    ).scalar_one_or_none()
    if row is None:
        return None
    value: dict[str, Any] = json.loads(row)
    return value


def read_journal(store: SQLTaskStore, key: str) -> dict[str, Any] | None:
    """Read a committed journal entry without loading or executing a recipe."""
    with store.database._transaction(write=False) as connection:
        return read_document(store, connection, key)


@dataclass(frozen=True)
class RecipeJournal:
    """The state store and Control fence for one loaded trainer.

    The owner is the unique process that took the Control lease. The receipt key is
    the queue item ID. The outbox holds the outstanding call for the running step.
    A version counts committed state changes and accepted commands, not heartbeats.
    """

    store: SQLTaskStore
    lease: SQLControlLease
    owner: str
    epoch: int
    digest: str

    @contextmanager
    def transaction(self) -> Iterator[tuple[Connection, Connection]]:
        """Lock the scenario and keep the lease and claim checks valid through commit."""
        if self.lease.database.locks_rows:
            with self.store.database._transaction(write=True) as connection:
                yield connection, connection
        else:
            with (
                self.lease.database.connection(write=True) as coordination,
                self.store.database._transaction(write=True) as connection,
            ):
                yield connection, coordination

    def obsolete_receipts(self, connection: Connection, coordination: Connection) -> set[str]:
        """Drop redundant copies once the queue holds the result or has swept the item.

        A lost final acknowledgement can leave a failed item with a committed transition.
        Keep its receipt while that item is readable, including through subsequent commands.
        """
        documents = self.store.tables.state_documents
        keys = set(
            connection.scalars(
                select(documents.c.document_key)
                .where(
                    self.store.matching(documents, store_name=journal_name(self.store)),
                    documents.c.document_key.not_in(("snapshot", "outbox")),
                )
                .limit(64)
            )
        )
        if not keys:
            return keys
        work = self.lease.database.tables.work_item
        needed = coordination.scalars(
            select(work.c.item_id).where(
                work.c.queue == RECIPE_COMMANDS, work.c.item_id.in_(keys), work.c.state != "finished"
            )
        )
        return keys.difference(needed)

    def check_owner(self, connection: Connection, item: WorkItem | None) -> None:
        claim = None
        if item is not None:
            queue = SQLWorkQueue(self.lease.database)
            claim = queue.held(connection, item.queue, item.id, item.worker_id or "", time.time(), claim=item)
        current = self.lease.held(connection)
        # Either lock can block. Check both deadlines after the wait, including any renewal of the claim.
        now = time.time()
        if claim is not None and (claim.lease_expires_at is None or claim.lease_expires_at <= now):
            raise WorkLeaseLostError(f"the claim for {claim.queue}/{claim.id} expired before commit")
        if (
            current is None
            or current.instance_id != self.owner
            or current.number != self.epoch
            or current.expires_at <= now
        ):
            raise ControlLeaseConflictError("only the active Control instance can commit a recipe transition")

    def commit(
        self,
        *,
        changes: Mapping[str, JsonValue],
        state: dict[str, JsonValue],
        outbox: dict[str, JsonValue] | None,
        item: WorkItem | None,
        expected_version: int,
    ) -> int:
        """Commit all state, the public projection, the pending call and the command reply together."""
        table = self.store.tables.state_documents
        with self.transaction() as (connection, coordination):
            document = read_document(self.store, connection, "snapshot")
            previous = None if document is None else RecipeRevision.from_json(document)
            version = 0 if previous is None else previous.version
            if version != expected_version:
                raise RuntimeError("recipe state changed before commit")
            changed = (
                previous is None
                or previous.state != state
                or previous.recipe_sha256 != self.digest
                or item is not None
            )
            if changed:
                version += 1
            updated_at = time.time() if changed or previous is None else previous.updated_at
            revision = RecipeRevision(version, updated_at, state, self.digest)
            snapshot: dict[str, JsonValue] = {**revision.to_json(), "epoch": self.epoch}
            entries: dict[str, JsonValue] = {"snapshot": snapshot, "outbox": outbox}
            if item is not None:
                for expired in self.obsolete_receipts(connection, coordination):
                    entries[expired] = None
                entries[item.id] = RecipeCommandResult.applied(version, item.scenario, state).to_json()
            for name, documents in ((self.store.name, changes), (journal_name(self.store), entries)):
                if not documents:
                    continue
                scope = {**self.store.key, "store_name": name}
                connection.execute(
                    table.delete().where(
                        *(table.c[key] == value for key, value in scope.items()),
                        table.c.document_key.in_(list(documents)),
                    )
                )
                rows = [
                    {**scope, "document_key": key, "document": json.dumps(value, allow_nan=False)}
                    for key, value in documents.items()
                    if value is not None
                ]
                if rows:
                    connection.execute(table.insert(), rows)
            # Check after preparing all writes. No network calls or user code while holding these locks.
            self.check_owner(coordination, item)
        return version
