"""The database that holds the coordination tables, and its transactions, for SQLite and PostgreSQL.

``coordination_sequence`` holds two counters: ``WORK_SEQUENCE`` numbers the changes of the work queues, and
``SERVED_SEQUENCE`` the changes of ``served_models`` and its stops.

A write that numbers its change takes its counter's row first. So the writes of one counter are serialized, and
the sequence order of their changes is the order in which they commit: a reader that reads the changes after a
sequence never misses a later commit. A write that numbers nothing (a lease extension) takes no counter, so
the counter does not delay it. It can still wait for the write of another transaction: for the writer lock
of a SQLite database, or for a row that a numbered write holds in PostgreSQL.
"""

from __future__ import annotations

import logging
import time
from abc import abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock, RLock, Thread

import sqlalchemy
from sqlalchemy import URL, ColumnElement, MetaData, create_engine, func, insert, select, update
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateSchema

from reef.protocol.base import ReefError
from reef.storage.coordination.clock import HostClock
from reef.storage.coordination.store import CoordinationResource
from reef.storage.sql.coordination.schema import (
    ADDED_INDEXES,
    BACKLOG_VIEW,
    CoordinationTables,
    backlog_view_query,
    coordination_tables,
)
from reef.storage.sql.setup import (
    POSTGRES_POOL_SIZE,
    advisory_lock_key,
    advisory_lock_namespace_of,
    configure_sqlite_wal,
    optimize_sqlite,
    postgres_url,
    validate_postgres_schema,
)

logger = logging.getLogger(__name__)

#: How long the earlier sample of the server's time serves after a sample that failed.
SAMPLE_RETRY_SECONDS = 5.0


#: The counter row that numbers the changes of the work queues.
WORK_SEQUENCE = 1


#: The counter row that numbers the changes of ``served_models`` and its scheduled stops.
SERVED_SEQUENCE = 2


class CoordinationDatabase(CoordinationResource):
    """One database that holds the coordination tables, and its transactions.

    Values: ``tables`` are the coordination tables in this database; the one row of the ``coordination_sequence``
    table holds the last change number. A subclass gives transactions (``connection``) and whether a read must
    lock rows to serialize writers (``locks_rows``).

    Purpose: ``SQLServedModels``, ``SQLWorkQueue`` and ``SQLControlLease`` share one database object, so a
    deployment opens one engine for all three.
    """

    def __init__(self, tables: CoordinationTables) -> None:
        self.tables = tables

    @abstractmethod
    @contextmanager
    def connection(self, *, write: bool = False, repeatable_read: bool = False) -> Iterator[Connection]:
        """One transaction: commit when the block ends, roll back when it raises. ``write`` says that the
        transaction writes, so a database without row locks takes its write lock at the start. ``repeatable_read``
        requests a consistent multi-statement snapshot for read-only transactions."""

    @property
    @abstractmethod
    def locks_rows(self) -> bool:
        """Whether ``SELECT ... FOR UPDATE`` is needed to serialize transactions (it is for PostgreSQL)."""

    def current_time(self) -> float:
        """The time that the work items of this database are compared with, in seconds since the epoch. The default is
        this process's clock, for a database that one host uses."""
        return time.time()

    def moment(self, now: float | None) -> float:
        """``now``, or ``current_time`` when it is None."""
        return self.current_time() if now is None else float(now)

    @contextmanager
    def write(self, sequence: int) -> Iterator[tuple[Connection, SequenceCounter]]:
        """A write transaction that holds the counter ``sequence`` (``WORK_SEQUENCE`` or ``SERVED_SEQUENCE``) until
        it ends."""
        with self.connection(write=True) as connection, self.counter(connection, sequence) as counter:
            yield connection, counter

    @contextmanager
    def counter(self, connection: Connection, sequence: int) -> Iterator[SequenceCounter]:
        """Hold one change counter in ``connection``. Transactions using both counters take work before serving."""
        query = select(self.tables.sequence.c.value).where(self.tables.sequence.c.id == sequence)
        if self.locks_rows:
            query = query.with_for_update()
        value = connection.execute(query).scalar_one()
        counter = SequenceCounter(int(value))
        yield counter
        if counter.value != value:
            connection.execute(
                update(self.tables.sequence).where(self.tables.sequence.c.id == sequence).values(value=counter.value)
            )

    @contextmanager
    def read(self) -> Iterator[Connection]:
        with self.connection() as connection:
            yield connection

    def create(self, connection: Connection, metadata: MetaData) -> None:
        metadata.create_all(connection)
        columns = sqlalchemy.inspect(connection).get_columns("work_item", schema=self.tables.work_item.schema)
        table_name = connection.dialect.identifier_preparer.format_table(self.tables.work_item)
        if not any(column["name"] == "cancelled" for column in columns):
            connection.exec_driver_sql(f"ALTER TABLE {table_name} ADD COLUMN cancelled BOOLEAN NOT NULL DEFAULT FALSE")
        if not any(column["name"] == "submission_mode" for column in columns):
            # Old rows have no reliable admission origin; do not make append work coalescible.
            connection.exec_driver_sql(
                f"ALTER TABLE {table_name} ADD COLUMN submission_mode VARCHAR(8) NOT NULL DEFAULT 'append'"
            )
        if not any(column["name"] == "queue_sequence" for column in columns):
            connection.exec_driver_sql(f"ALTER TABLE {table_name} ADD COLUMN queue_sequence BIGINT")
        # Create the expression index with IF NOT EXISTS because SQLAlchemy skips expression-based indexes during
        # SQLite reflection.
        connection.exec_driver_sql(
            f"CREATE INDEX IF NOT EXISTS work_item_by_queue_order ON {table_name} "
            "(queue, state, coalesce(queue_sequence, created_sequence))"
        )
        # ``create_all`` makes the missing tables only: a work_item table that an earlier Reef made gets the later
        # indexes here.
        for index in self.tables.work_item.indexes:
            if index.name in ADDED_INDEXES:
                index.create(connection, checkfirst=True)
        present = set(connection.execute(select(self.tables.sequence.c.id)).scalars())
        for sequence in (WORK_SEQUENCE, SERVED_SEQUENCE):
            if sequence not in present:
                connection.execute(insert(self.tables.sequence).values(id=sequence, value=0))

    @abstractmethod
    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        """``column`` in code point order, the order of the indexes that find a range of its values
        (``prefix_range``)."""

    @abstractmethod
    def close(self) -> None:
        """Release the connections."""


class SequenceCounter:
    """The change counter during one write transaction.

    Values: ``value`` is a non-negative integer, the last change number that the transaction has given out; it
    starts at the stored counter and increases by one at each ``next``.

    Purpose: ``CoordinationDatabase.write`` makes one per transaction and stores ``value`` when the transaction
    ends; the stores number each change with ``next``, so the change order is the commit order.
    """

    def __init__(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("a change counter is a non-negative integer")
        self.value = value

    def next(self) -> int:
        self.value += 1
        return self.value


class TransactionCoordinationDatabase(CoordinationDatabase):
    """A queue's view of one open transaction, with its already-locked work counter.

    ``opened`` is the parent's active connection and ``work_counter`` is its WORK_SEQUENCE counter.
    ``active`` is true only inside SQLWorkQueue.transaction; every operation then reuses that connection.
    ``served_counter`` is None outside a serving-counter context, or that context's shared counter inside it.
    Serving writes acquire their counter after the work counter and reuse it for nested operations.
    An exception in a nested operation sets ``failed`` and prevents a caller from committing partial work.
    This view never begins, commits, closes or borrows another connection.
    """

    def __init__(self, parent: CoordinationDatabase, opened: Connection, work_counter: SequenceCounter) -> None:
        super().__init__(parent.tables)
        if not opened.in_transaction():
            raise ValueError("a queue transaction requires an open database transaction")
        self.parent = parent
        self.opened = opened
        self.work_counter = work_counter
        self.served_counter: SequenceCounter | None = None
        self.active = True
        self.failed = False

    @property
    def locks_rows(self) -> bool:
        return self.parent.locks_rows

    @contextmanager
    def connection(self, *, write: bool = False, repeatable_read: bool = False) -> Iterator[Connection]:
        if not self.active:
            raise ReefError("the queue transaction has ended")
        try:
            yield self.opened
        except BaseException:
            self.failed = True
            raise

    @contextmanager
    def counter(self, connection: Connection, sequence: int) -> Iterator[SequenceCounter]:
        if connection is not self.opened or not self.active:
            raise ValueError("the counter requires the active transaction's connection")
        if sequence == WORK_SEQUENCE:
            yield self.work_counter
        elif sequence != SERVED_SEQUENCE:
            raise ValueError("unknown coordination counter")
        elif self.served_counter is not None:
            yield self.served_counter
        else:
            # The transaction already holds the work counter. Acquire the serving counter
            # second and reuse it across nested domain operations on this connection.
            with self.parent.counter(connection, sequence) as counter:
                self.served_counter = counter
                try:
                    yield counter
                finally:
                    self.served_counter = None

    def current_time(self) -> float:
        return self.parent.current_time()

    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        return self.parent.code_point_order(column)

    def close(self) -> None:
        self.active = False


class ReadTransactionCoordinationDatabase(CoordinationDatabase):
    """A read-only view of one open snapshot connection, refusing writes and counters.

    Values: ``parent`` is the underlying ``CoordinationDatabase``; ``opened`` is its active read-only
    connection; ``active`` is true only inside ``SQLWorkQueue.read_transaction``.
    Purpose: ``SQLWorkQueue.read_transaction`` yields a queue bound to one snapshot (for example
    ``GET /read-logs``) without holding ``WORK_SEQUENCE``.
    """

    def __init__(self, parent: CoordinationDatabase, opened: Connection) -> None:
        super().__init__(parent.tables)
        self.parent = parent
        self.opened = opened
        self.active = True

    @property
    def locks_rows(self) -> bool:
        return self.parent.locks_rows

    @contextmanager
    def connection(self, *, write: bool = False, repeatable_read: bool = False) -> Iterator[Connection]:
        if not self.active:
            raise ReefError("the read transaction has ended")
        if write:
            raise ReefError("cannot write inside a read-only queue transaction")
        yield self.opened

    @contextmanager
    def counter(self, connection: Connection, sequence: int) -> Iterator[SequenceCounter]:
        raise ReefError("cannot acquire a coordination counter inside a read-only queue transaction")

    def current_time(self) -> float:
        return self.parent.current_time()

    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        return self.parent.code_point_order(column)

    def close(self) -> None:
        self.active = False


class SQLiteCoordinationDatabase(CoordinationDatabase):
    """The coordination tables in a SQLite file, ``<directory>/coordination.sqlite3``, or in memory without a
    directory. It holds one connection and serializes its use with a lock."""

    def __init__(self, directory: Path | None) -> None:
        metadata = MetaData()
        super().__init__(coordination_tables(metadata, sqlite=True))
        if directory is None:
            database = ":memory:"
        else:
            directory.mkdir(parents=True, exist_ok=True)
            database = str(directory / "coordination.sqlite3")
        self.engine = create_engine(
            URL.create("sqlite+pysqlite", database=database),
            connect_args={"timeout": 30, "check_same_thread": False},
            poolclass=NullPool,
            hide_parameters=True,
        )
        self.lock = RLock()
        self.open: Connection | None = self.engine.connect()
        try:
            if database != ":memory:":
                # Several processes of one host open the same file at once; the first switches it to WAL.
                configure_sqlite_wal(self.open, database, timeout_seconds=30.0, retry_seconds=0.01)
                self.open.commit()
            with self.open.begin():
                # Serialize the table creation of concurrent openers.
                self.open.exec_driver_sql("BEGIN IMMEDIATE")
                self.create(self.open, metadata)
                optimize_sqlite(self.open)
        except BaseException:
            self.close()
            raise

    @property
    def locks_rows(self) -> bool:
        return False

    @contextmanager
    def connection(self, *, write: bool = False, repeatable_read: bool = False) -> Iterator[Connection]:
        with self.lock:
            if self.open is None:
                raise ReefError("the coordination database is closed")
            with self.open.begin():
                if write:
                    # Another process can hold the file: take the write lock now, within the busy timeout, so a
                    # read never has to upgrade to a write, which SQLite refuses at once under contention.
                    self.open.exec_driver_sql("BEGIN IMMEDIATE")
                elif repeatable_read:
                    # The driver begins no transaction for a SELECT: without BEGIN, each read sees its own snapshot.
                    self.open.exec_driver_sql("BEGIN")
                yield self.open

    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        return column

    def close(self) -> None:
        with self.lock:
            if self.open is not None:
                self.open.close()
                self.open = None
                self.engine.dispose()


class PostgresCoordinationDatabase(CoordinationDatabase):
    """The coordination tables in a PostgreSQL schema. All services of a deployment name the same schema.

    ``clock`` estimates the database server's clock, so the services on every host use the same time for the work items
    (``current_time``). ``clock_engine`` gives the connection of each sample after the first: a new one, outside the pool
    of ``engine``. ``clock_lock`` is held while a thread takes a sample, so at most one runs. ``next_sample_at`` is the
    earliest time of this process's monotonic clock for the next sample, ``SAMPLE_RETRY_SECONDS`` after the last attempt.
    ``advisory_lock_namespace`` scopes the advisory lock keys (``advisory_lock_namespace_of``).
    """

    def __init__(
        self, database_url: str, *, schema: str = "reef_coordination", advisory_lock_namespace: str | None = None
    ) -> None:
        validate_postgres_schema(schema)
        self.advisory_lock_namespace = advisory_lock_namespace_of(schema, advisory_lock_namespace)
        self.clock = HostClock()
        self.clock_lock = Lock()
        self.next_sample_at = 0.0
        metadata = MetaData(schema=schema)
        super().__init__(coordination_tables(metadata, sqlite=False))
        try:
            self.engine: Engine | None = create_engine(
                postgres_url(database_url),
                pool_pre_ping=True,
                hide_parameters=True,
                pool_size=POSTGRES_POOL_SIZE,
                max_overflow=0,
            )
            self.clock_engine = create_engine(postgres_url(database_url), poolclass=NullPool, hide_parameters=True)
        except ModuleNotFoundError:
            raise ReefError("the PostgreSQL coordination database requires the reef-infra[postgres] extra") from None
        key = advisory_lock_key("reef-coordination-schema", namespace=self.advisory_lock_namespace)
        try:
            with self.engine.begin() as connection:
                # Serialize the check-then-create of the schema across services that start together.
                connection.execute(select(func.pg_advisory_xact_lock(key)))
                connection.execute(CreateSchema(schema, if_not_exists=True))
                self.create(connection, metadata)
                self.sample_clock(connection)
                # To replace the view waits for each open transaction that read it, so only the first start makes it.
                if not sqlalchemy.inspect(connection).has_table(BACKLOG_VIEW, schema=schema):
                    query = backlog_view_query(self.tables.work_item).compile(
                        dialect=connection.dialect, compile_kwargs={"literal_binds": True}
                    )
                    view_name = f"{connection.dialect.identifier_preparer.quote_schema(schema)}.{BACKLOG_VIEW}"
                    connection.exec_driver_sql(f"CREATE VIEW {view_name} AS {query}")
        except BaseException:
            self.close()
            raise

    @property
    def locks_rows(self) -> bool:
        return True

    def current_time(self) -> float:
        """The database server's time by the last sample. When the next sample is due, a thread takes it, and no caller
        waits for it: the caller can hold a lock or a lease. The earlier sample is wrong by little more meanwhile,
        because it moves on with the monotonic clock."""
        if self.clock.due and time.monotonic() >= self.next_sample_at and self.clock_lock.acquire(blocking=False):
            # The next attempt comes later also when this sample fails, or says too little (``HostClock.record``).
            self.next_sample_at = time.monotonic() + SAMPLE_RETRY_SECONDS
            try:
                Thread(target=self.refresh_clock, name="reef-coordination-clock", daemon=True).start()
            except RuntimeError as error:
                self.clock_lock.release()
                logger.warning(
                    "could not start the thread that reads the time of the coordination database: %s", error
                )
        return self.clock.current_time()

    def refresh_clock(self) -> None:
        """Sample the server's time over a connection of its own, and release ``clock_lock``, which the caller of the
        thread holds. A failure leaves the earlier sample in use."""
        try:
            with self.clock_engine.connect() as connection:
                self.sample_clock(connection)
        except SQLAlchemyError as error:
            logger.warning("could not read the time of the coordination database: %s", error)
        finally:
            self.clock_lock.release()

    def sample_clock(self, connection: Connection) -> None:
        """Read the database server's time over ``connection`` into ``clock``."""
        asked = time.monotonic()
        host_time = connection.execute(select(func.extract("epoch", func.clock_timestamp()))).scalar_one()
        self.clock.record(asked, time.monotonic(), float(host_time))

    @contextmanager
    def connection(self, *, write: bool = False, repeatable_read: bool = False) -> Iterator[Connection]:
        if self.engine is None:
            raise ReefError("the coordination database is closed")
        if write:
            with self.engine.begin() as connection:
                yield connection
            return
        # Independent READ COMMITTED lookups already see one snapshot per statement. Keep explicit snapshots
        # for read transactions that must see a consistent generation across their statements.
        isolation = "REPEATABLE READ" if repeatable_read else "AUTOCOMMIT"
        with self.engine.connect() as raw:
            yield raw.execution_options(isolation_level=isolation)

    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        return column.collate("C")

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
            self.engine = None


__all__ = ["CoordinationDatabase", "PostgresCoordinationDatabase", "SQLiteCoordinationDatabase"]
