"""The commit history in the record database of a scenario, for each SQL backend.

The commit table is in the same database as the samples. Each
operation uses one transaction of the scenario database. The adapters build
the table with :func:`commit_table` and supply their namespace.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from threading import RLock

from sqlalchemy import BigInteger, Column, ForeignKey, Integer, MetaData, String, Table, Text, select
from sqlalchemy.engine import Connection

from reef.storage.scenario.automatic import NewArtifact
from reef.storage.scenario.commit_history import CommitHistory, commit_at, same_commit
from reef.storage.scenario.commits import CommitHistoryError, CommitRecord, encode_commit
from reef.storage.sql.scenario.database import SQLScenarioDatabase
from reef.storage.sql.scenario.state_documents import SQLStateStore
from reef.storage.sql.tables import ScopedTable

#: The store of state documents that names the writer of the commits, and its one key.
COMMIT_WRITERS = "commit_writers"
COMMIT_WRITER_KEY = "control"


def commit_table(metadata: MetaData, *, foreign_key: str | None = None) -> Table:
    """Define the ``scenario_commit`` table in ``metadata``: one row per commit.

    ``commit_json`` holds the canonical JSON object of ``CommitRecord.to_dict``.
    If ``foreign_key`` names a column, the table also has the column
    ``storage_id``, which refers to it. The adapter then gives ``storage_id``
    in ``ScopedTable.scope``. Commit numbers are unique in each namespace.
    """
    if foreign_key is None:
        return Table(
            "scenario_commit",
            metadata,
            Column("commit_number", Integer, primary_key=True, autoincrement=False),
            Column("commit_json", Text, nullable=False),
        )
    return Table(
        "scenario_commit",
        metadata,
        Column("storage_id", String(32), ForeignKey(foreign_key), primary_key=True),
        Column("commit_number", BigInteger, primary_key=True),
        Column("commit_json", Text, nullable=False),
    )


class SQLCommitHistory(CommitHistory):
    """The commits of one scenario generation, as the rows of its namespace in the commit table.

    Values: ``database`` is the open scenario database whose transactions the
    history uses. ``table`` is the commit table and the namespace of this
    generation. ``label`` names the table for error messages, and ``durable``
    is true when the database outlives the process. ``records()`` is the rows
    of the namespace in commit number order, decoded. The cached records are always a
    prefix of those rows, so a read fetches only the commits after them; a
    locked block that rolls back clears the cache. A row deleted by anything
    but this class is outside the contract.

    ``append`` stores a new commit. An append of a commit that is already
    stored changes nothing. The train counts of the scenario's samples are a
    count over these rows (``SQLTrainingState``), so a retry counts no sample
    twice.

    Purpose: a SQL scenario database makes it in ``commit_history()``.
    ``CommitHistoryScenarioStore`` reads and appends through it.

    ``locked`` holds one write transaction of the scenario database: ``BEGIN
    IMMEDIATE`` in SQLite, the row lock on the store generation in PostgreSQL.
    The reads and appends of the locking thread use that transaction, so an
    append is durable when the locked block ends, and an exception in the
    block stores nothing. Outside a locked block, each call uses its own
    transaction. Once a PostgreSQL store generation is archived, every
    operation raises ``RuntimeError``, as the record operations of the same
    session do.

    ``writers`` is the store of state documents whose document ``COMMIT_WRITER_KEY`` holds the writer.
    Each write of it and each append hold the same write transaction lock, so they have one order.
    """

    def __init__(
        self,
        database: SQLScenarioDatabase,
        table: ScopedTable,
        *,
        pending: SQLStateStore,
        writers: SQLStateStore,
        label: str,
        durable: bool,
    ) -> None:
        self.database = database
        self.table = table
        self.pending = pending
        self.writers = writers
        self._label = label
        self._durable = durable
        self._lock = RLock()
        self._connection: Connection | None = None
        self._cached: tuple[CommitRecord, ...] = ()

    @property
    def label(self) -> str:
        return self._label

    @property
    def durable(self) -> bool:
        return self._durable

    @contextmanager
    def locked(self) -> Iterator[None]:
        with self._lock:
            try:
                with self.database._transaction(write=True) as connection:
                    self._connection = connection
                    try:
                        yield
                    finally:
                        self._connection = None
            except BaseException:
                # The transaction rolled back, so the cache may hold a commit that was never stored.
                self._cached = ()
                raise

    def write_connection(self) -> Connection:
        """The connection of the locked block that runs."""
        if self._connection is None:
            raise RuntimeError("the commit history is not locked")
        return self._connection

    def records(self) -> tuple[CommitRecord, ...]:
        with self._lock, self._transaction(write=False) as connection:
            return self._read(connection)

    def writer(self) -> str | None:
        with self._lock, self._transaction(write=False) as connection:
            writer: str | None = connection.scalar(
                select(self.writers.table.c.document).where(self.writers.matching(document_key=COMMIT_WRITER_KEY))
            )
        return writer

    def replace_writer(self, old: str | None, new: str) -> bool:
        with self.locked():
            if self.writer() != old:
                return False
            self.writers.write_document_in(self.write_connection(), key=COMMIT_WRITER_KEY, document=new)
        return True

    def append(self, record: CommitRecord) -> None:
        encoded = encode_commit(record)
        with self._lock, self._transaction(write=True) as connection:
            records = self._read(connection)
            existing = commit_at(records, record.commit_number)
            if existing is not None:
                if same_commit(existing, record):
                    return
                raise CommitHistoryError(f"commit {record.commit_number} conflicts with its existing record")
            if records and record.commit_number < records[-1].commit_number:
                raise CommitHistoryError(
                    f"commit {record.commit_number} precedes existing commit {records[-1].commit_number}"
                )
            connection.execute(
                self.table.table.insert().values(
                    **self.table.scope, commit_number=record.commit_number, commit_json=encoded
                )
            )

            # The observer is only a wakeup. Commit the setting and publication
            # together so a stop before notification cannot lose the evaluation.
            if self.durable and record.trained_artifact and not record.isolated:
                settings = self.database.evaluation_settings_in(connection)
                if settings is not None:
                    for artifact in NewArtifact.published(record):
                        document = json.dumps({"new": asdict(artifact), "settings": json.loads(settings)})
                        connection.execute(
                            self.pending.table.insert().values(
                                **self.pending.key, document_key=artifact.key, document=document
                            )
                        )

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[Connection]:
        if self._connection is not None:
            yield self._connection
            return
        with self.database._transaction(write=write) as connection:
            yield connection

    def _read(self, connection: Connection) -> tuple[CommitRecord, ...]:
        table = self.table.table
        last_commit_number = self._cached[-1].commit_number if self._cached else 0
        rows = connection.execute(
            select(table.c.commit_json)
            .where(self.table.condition(), table.c.commit_number > last_commit_number)
            .order_by(table.c.commit_number)
        ).scalars()
        added = tuple(CommitRecord.from_dict(json.loads(row)) for row in rows)
        if added:
            self._cached = (*self._cached, *added)
        return self._cached
