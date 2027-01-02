"""The database that holds the coordination tables, and its transactions, for SQLite and PostgreSQL.

``work_queue_sequence`` holds one counter for each work queue (``QueueCounters``), and the ``SERVED_SEQUENCE`` row of
``coordination_sequence`` numbers the changes of ``served_models`` and its stops.

A write that numbers its change takes its counter's row first. So the writes of one counter are serialized, and
the sequence order of their changes is the order in which they commit: a reader that reads the changes after a
sequence never misses a later commit. The changes of two queues have no common order. A write that numbers nothing
(a lease extension) takes no counter, so the counter does not delay it. It can still wait for the write of another
transaction: for the writer lock of a SQLite database, or for a row that a numbered write holds in PostgreSQL.

On PostgreSQL, a change of one item is one statement, which takes the next number and writes the item if the item did
not change since an earlier read without a lock. So the queue waits for that statement only, and not for the reads and
the client. A number whose statement wrote nothing belongs to no change: readers must accept gaps.

There the queue does not wait for the disk either. A commit that holds a queue's counter frees it once the commit is in
the log of the database in memory (``COMMIT_BEFORE_FLUSH``), so other connections can see a change that a crash still
undoes. Nobody may act on such a change outside this database, so each ``connection`` of ``PostgresCoordinationDatabase``
ends with ``FLUSH_LOG``, before its caller gets an answer: a writer knows that its change stays, and a reader that what it
saw stays. The flush of one connection covers all commits before it, so many changes share one.

A transaction takes its locks in one order, so no two wait for each other: the counters of its queues by name, the
rows of work items, the served counter, and then the control lease.

An earlier Reef numbered the changes of all queues from the ``RETIRED_WORK_SEQUENCE`` row. ``create`` makes that value
negative, which an earlier Reef refuses: each queue write of a process that still runs it fails and stores nothing.
"""

from __future__ import annotations

import logging
import time
from abc import abstractmethod
from collections.abc import Callable, Collection, Hashable, Iterator
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from threading import Lock, RLock, Thread
from typing import cast

import sqlalchemy
from sqlalchemy import (
    URL,
    ColumnElement,
    Executable,
    MetaData,
    String,
    bindparam,
    create_engine,
    delete,
    func,
    insert,
    literal_column,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import InternalError, NotSupportedError, ProgrammingError, SQLAlchemyError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateIndex, CreateSchema
from sqlalchemy.sql.dml import ReturningUpdate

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
from reef.storage.sql.postgres_engine import FlushingConnection, postgres_engine
from reef.storage.sql.setup import (
    advisory_lock_key,
    advisory_lock_namespace_of,
    configure_sqlite_wal,
    optimize_sqlite,
    postgres_url,
    validate_postgres_schema,
)

#: In the statement that takes a queue's counter on PostgreSQL: this transaction commits without a wait for the disk.
COMMIT_BEFORE_FLUSH: ColumnElement[str] = literal_column("set_config('synchronous_commit', 'off', true)", String)

#: Wait until every commit that an earlier statement of the connection could see is on disk. It is a commit of its own,
#: with the ``synchronous_commit`` of the server, and only a transaction that wrote to the log waits at its commit: hence
#: the message, which nothing reads. A log that is on disk already needs none, but this cannot tell that a synchronous
#: standby has it too. The message of a statement, or of a COMMIT, takes it along (``postgres_engine``).
FLUSH_LOG = (
    "SELECT CASE WHEN pg_current_wal_insert_lsn() > pg_current_wal_flush_lsn() "
    "OR current_setting('synchronous_standby_names') <> '' "
    "THEN pg_logical_emit_message(true, 'reef', '') END"
)

logger = logging.getLogger(__name__)

#: How long the earlier sample of the server's time serves after a sample that failed.
SAMPLE_RETRY_SECONDS = 5.0


#: The row that numbered the changes of all work queues in an earlier Reef. Its value is now ``-1 - n``, where ``n`` is
#: the last number that it gave: the counter of a queue starts after ``n``.
RETIRED_WORK_SEQUENCE = 1


#: The counter row that numbers the changes of ``served_models`` and its scheduled stops.
SERVED_SEQUENCE = 2


class CoordinationDatabase(CoordinationResource):
    """One database that holds the coordination tables, and its transactions.

    Values: ``tables`` are the coordination tables in this database. ``open_queues`` is None, or in a transaction of
    ``SQLWorkQueue.transaction`` the queues whose counters it holds. A subclass gives transactions (``connection``) and whether a read must
    lock rows to serialize writers (``locks_rows``). ``statements`` keeps each statement that ``statement`` built; the
    view of a transaction shares those of its parent. ``receipts_written`` counts the request receipts of this process
    (``request_transaction``).

    Purpose: ``SQLServedModels``, ``SQLWorkQueue`` and ``SQLControlLease`` share one database object, so a
    deployment opens one engine for all three.
    """

    open_queues: frozenset[str] | None = None
    #: The file that the holder of the control lease keeps locked, when every control instance runs on one machine.
    holder_lock_path: Path | None = None

    def __init__(
        self, tables: CoordinationTables, statements: dict[tuple[Hashable, ...], Executable] | None = None
    ) -> None:
        self.tables = tables
        self.statements = {} if statements is None else statements
        self.receipts_written = count()

    def statement[E: Executable](self, form: tuple[Hashable, ...], build: Callable[[], E]) -> E:
        """The statement ``form``, which ``build`` makes at its first use: to build a statement takes longer than to
        run it. So ``build`` must read no value of one call, and give each of them a ``bindparam``. ``form`` starts with
        a name of its own and holds all that changes the SQL. Two threads can build it at once, and both are right."""
        found = self.statements.get(form)
        if found is None:
            found = self.statements[form] = build()
        return cast(E, found)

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

    @property
    def commits_statements(self) -> bool:
        """Whether each statement of ``connection()`` is a transaction of its own, which can change rows while other
        connections write. Then a change of one item can hold its counter for one statement only."""
        return False

    @property
    def releases_before_flush(self) -> bool:
        """Whether the commit of a queue's change frees its counter before the change is on disk. Then each
        ``connection`` waits for the disk at its end."""
        return False

    def step_counter(self) -> ReturningUpdate[int]:
        """The statement that locks the counter of the queue ``step_queue`` and takes its next number, ``value``."""
        table = self.tables.queue_sequence
        step = update(table).where(table.c.queue == bindparam("step_queue")).values(value=table.c.value + 1)
        return step.returning(table.c.value, *([COMMIT_BEFORE_FLUSH] if self.releases_before_flush else []))

    def current_time(self) -> float:
        """The time that the work items of this database are compared with, in seconds since the epoch. The default is
        this process's clock, for a database that one host uses."""
        return time.time()

    def moment(self, now: float | None) -> float:
        """``now``, or ``current_time`` when it is None."""
        return self.current_time() if now is None else float(now)

    def forgo_disk(self, connection: Connection) -> None:
        """Let ``connection`` end without the wait that makes what it read stay after a crash. The default has none."""
        return

    @contextmanager
    def write_queues(self, queues: Collection[str]) -> Iterator[tuple[Connection, QueueCounters]]:
        """A write transaction that holds the counter of each of ``queues`` until it ends."""
        with self.connection(write=True) as connection:
            counters = QueueCounters(connection, self, queues)
            yield connection, counters
            counters.store()

    @contextmanager
    def write_served(self) -> Iterator[tuple[Connection, SequenceCounter]]:
        """A write transaction that holds the counter of ``served_models`` until it ends."""
        with self.connection(write=True) as connection, self.served_counter(connection) as counter:
            yield connection, counter

    @contextmanager
    def served_counter(self, connection: Connection) -> Iterator[SequenceCounter]:
        """Hold the counter of ``served_models`` in ``connection``, after the counters of its queues."""
        query = select(self.tables.sequence.c.value).where(self.tables.sequence.c.id == SERVED_SEQUENCE)
        if self.locks_rows:
            query = query.with_for_update()
        value = connection.execute(query).scalar_one()
        counter = SequenceCounter(int(value))
        yield counter
        if counter.value != value:
            connection.execute(
                update(self.tables.sequence)
                .where(self.tables.sequence.c.id == SERVED_SEQUENCE)
                .values(value=counter.value)
            )

    @contextmanager
    def read(self) -> Iterator[Connection]:
        with self.connection() as connection:
            yield connection

    def create(self, connection: Connection, metadata: MetaData) -> None:
        # First, before this transaction locks ``work_item``: a write of an earlier Reef holds the old counter while it
        # waits for that table.
        self.create_counters(connection, metadata)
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
                # The database looks whether it is there: SQLAlchemy does not see an index on an expression in SQLite.
                connection.execute(CreateIndex(index, if_not_exists=True))

    def create_counters(self, connection: Connection, metadata: MetaData) -> None:
        """Make the tables of the counters and retire the one of an earlier Reef (``RETIRED_WORK_SEQUENCE``)."""
        metadata.create_all(connection, tables=[self.tables.sequence, self.tables.queue_sequence])
        sequence = self.tables.sequence
        present = set(connection.execute(select(sequence.c.id)).scalars())
        for row, value in ((RETIRED_WORK_SEQUENCE, -1), (SERVED_SEQUENCE, 0)):
            if row not in present:
                connection.execute(insert(sequence).values(id=row, value=value))
        # The update waits for the open writes of an earlier Reef, and its later ones read the negative value.
        retire = (
            update(sequence)
            .where(sequence.c.id == RETIRED_WORK_SEQUENCE, sequence.c.value >= 0)
            .values(value=-1 - sequence.c.value)
        )
        if connection.execute(retire).rowcount:
            # Counters from before a return to an earlier Reef are behind the changes that it made.
            connection.execute(delete(self.tables.queue_sequence))

    @abstractmethod
    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        """``column`` in code point order, the order of the indexes that find a range of its values
        (``prefix_range``)."""

    @abstractmethod
    def close(self) -> None:
        """Release the connections."""


class QueueCounters:
    """The change counters of some work queues during one write transaction, which holds their rows.

    Values: ``stored`` maps each of the queues to the value of its row, and ``values`` to the last number given out
    for it. They start one apart: the row already holds the first number. ``next`` refuses a queue that the
    transaction did not open, so a change cannot have a number whose order is not its commit order.

    Purpose: ``CoordinationDatabase.write_queues`` makes one. The queue numbers each change of an item with ``next``.
    """

    def __init__(self, connection: Connection, database: CoordinationDatabase, queues: Collection[str]) -> None:
        self.connection = connection
        self.table = database.tables.queue_sequence
        self.sequence = database.tables.sequence
        self.step_statement = database.statement(("step counter",), database.step_counter)
        # One order for all transactions: two that need the same two queues cannot wait for each other. The step
        # comes with the lock, so that a transaction with one change, the usual one, needs no other statement.
        self.stored = {queue: self.step(queue) for queue in sorted(set(queues))}
        self.values = {queue: value - 1 for queue, value in self.stored.items()}

    def step(self, queue: str) -> int:
        """Lock the counter of ``queue``, add one to it and return it. Make the counter for the first change."""
        table = self.table
        value = self.connection.execute(self.step_statement, {"step_queue": queue}).scalar()
        if value is None:
            insert_row = sqlite_insert if self.connection.dialect.name == "sqlite" else postgresql_insert
            last = select(sqlalchemy.literal(queue), -1 - self.sequence.c.value).where(
                self.sequence.c.id == RETIRED_WORK_SEQUENCE
            )
            self.connection.execute(insert_row(table).from_select(["queue", "value"], last).on_conflict_do_nothing())
            value = self.connection.execute(self.step_statement, {"step_queue": queue}).scalar_one()
        return int(value)

    def next(self, queue: str) -> int:
        """The number of the next change of ``queue``."""
        if queue not in self.values:
            raise ReefError(f"the transaction did not open the queue {queue!r}")
        self.values[queue] += 1
        return self.values[queue]

    def store(self) -> None:
        """Store the last number of each queue, at the end of the transaction, where the row does not hold it: after
        several changes, or after none."""
        for queue, value in self.values.items():
            if value != self.stored[queue]:
                self.connection.execute(update(self.table).where(self.table.c.queue == queue).values(value=value))


class SequenceCounter:
    """The change counter of ``served_models`` during one write transaction.

    Values: ``value`` is a non-negative integer, the last change number that the transaction has given out; it
    starts at the stored counter and increases by one at each ``next``.

    Purpose: ``CoordinationDatabase.write_served`` makes one per transaction and stores ``value`` when the transaction
    ends; the stores number each change with ``next``, so the change order is the commit order.
    """

    def __init__(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("a change counter is a non-negative integer")
        self.value = value

    def next(self) -> int:
        self.value += 1
        return self.value


class UndecidedChangeError(ReefError):
    """A transaction without a counter cannot decide this change. Nothing is stored: decide it under the counter."""


class TransactionCoordinationDatabase(CoordinationDatabase):
    """A queue's view of one open transaction, with the counters of its queues already locked.

    ``opened`` is the parent's active connection, and ``counters`` holds the counters of ``open_queues``, the only
    queues that an operation can change here. ``counters`` is None in a transaction without them, for changes of one
    statement each (``commits_statements``): there an operation that needs a counter raises ``UndecidedChangeError``.
    ``active`` is true only inside SQLWorkQueue.transaction; every operation then reuses that connection.
    ``held_served_counter`` is None outside a serving-counter context, or that context's shared counter inside it.
    Serving writes acquire their counter after the queue counters and reuse it for nested operations.
    An exception in a nested operation sets ``failed`` and prevents a caller from committing partial work.
    This view never begins, commits, closes or borrows another connection.
    """

    def __init__(self, parent: CoordinationDatabase, opened: Connection, counters: QueueCounters | None) -> None:
        super().__init__(parent.tables, parent.statements)
        if not opened.in_transaction():
            raise ValueError("a queue transaction requires an open database transaction")
        self.parent = parent
        self.opened = opened
        self.counters = counters
        self.open_queues = frozenset(() if counters is None else counters.values)
        self.held_served_counter: SequenceCounter | None = None
        self.active = True
        self.failed = False

    @property
    def locks_rows(self) -> bool:
        return self.parent.locks_rows

    @property
    def commits_statements(self) -> bool:
        return self.counters is None

    @property
    def releases_before_flush(self) -> bool:
        return self.parent.releases_before_flush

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
    def write_queues(self, queues: Collection[str]) -> Iterator[tuple[Connection, QueueCounters]]:
        with self.connection(write=True) as connection:
            if self.counters is None:
                raise UndecidedChangeError("the change needs the counter of its queue")
            if unopened := set(queues) - self.counters.values.keys():
                # To lock another counter now could wait for a transaction that waits for this one.
                raise ReefError(f"the transaction did not open the queues {sorted(unopened)}")
            yield connection, self.counters

    @contextmanager
    def served_counter(self, connection: Connection) -> Iterator[SequenceCounter]:
        if connection is not self.opened or not self.active:
            raise ValueError("the counter requires the active transaction's connection")
        if self.held_served_counter is not None:
            yield self.held_served_counter
            return
        # The transaction already holds the queue counters. Acquire the serving counter
        # second and reuse it across nested domain operations on this connection.
        with self.parent.served_counter(connection) as counter:
            self.held_served_counter = counter
            try:
                yield counter
            finally:
                self.held_served_counter = None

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
    ``GET /read-logs``) without holding a counter.
    """

    def __init__(self, parent: CoordinationDatabase, opened: Connection) -> None:
        super().__init__(parent.tables, parent.statements)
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
    def served_counter(self, connection: Connection) -> Iterator[SequenceCounter]:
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
            self.holder_lock_path = directory / "control-holder.lock"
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
    ``flush_log`` is ``FLUSH_LOG``, or None on a server that cannot run it (``can_flush_log``).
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
            self.clock_engine = create_engine(postgres_url(database_url), poolclass=NullPool, hide_parameters=True)
            self.flush_log = FLUSH_LOG if self.can_flush_log() else None
            self.engine: Engine | None = postgres_engine(postgres_url(database_url), flush_log=self.flush_log)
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

    def can_flush_log(self) -> bool:
        """Whether the server has the functions of ``FLUSH_LOG``. A service that is compatible with PostgreSQL but has
        another log can refuse them: there each commit waits for the disk, and holds its queue until then."""
        with self.clock_engine.connect() as connection:
            try:
                connection.exec_driver_sql(FLUSH_LOG)
            except (NotSupportedError, ProgrammingError, InternalError) as error:
                logger.warning("the coordination database keeps a queue locked while it writes to disk: %s", error)
                return False
        return True

    @property
    def locks_rows(self) -> bool:
        return True

    @property
    def commits_statements(self) -> bool:
        return True

    @property
    def releases_before_flush(self) -> bool:
        return self.flush_log is not None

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
        # Independent READ COMMITTED lookups already see one snapshot per statement. Keep explicit snapshots
        # for read transactions that must see a consistent generation across their statements.
        isolation = "REPEATABLE READ" if repeatable_read else "AUTOCOMMIT"
        options = {} if write else {"isolation_level": isolation, "postgresql_readonly": repeatable_read}
        with self.engine.connect().execution_options(**options) as connection:
            try:
                with connection.begin():
                    yield connection
            except (ReefError, ValueError):
                # A refusal is an answer too, and can come from a change that is not on disk yet.
                self.wait_for_disk(connection)
                raise
            self.wait_for_disk(connection)

    @contextmanager
    def read(self) -> Iterator[Connection]:
        with self.connection() as connection:
            yield connection.execution_options(flush="with")

    @contextmanager
    def refusals_on_disk(self) -> Iterator[None]:
        """For a transaction of another engine that reads the tables of this database: what a refusal was decided from is
        on disk when it leaves the context. A commit that writes waits for the disk itself."""
        try:
            yield
        except (ReefError, ValueError):
            with self.read() as connection:
                connection.exec_driver_sql("SELECT 1")
            raise

    def forgo_disk(self, connection: Connection) -> None:
        cast(FlushingConnection, connection.connection.driver_connection).reads_unflushed = False

    def wait_for_disk(self, connection: Connection) -> None:
        """Wait until all that ``connection`` read and committed is on disk, unless its last message did that."""
        if cast(FlushingConnection, connection.connection.driver_connection).reads_unflushed:
            connection.execution_options(isolation_level="AUTOCOMMIT", flush="with").exec_driver_sql("SELECT 1")

    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        return column.collate("C")

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
            self.engine = None


__all__ = ["CoordinationDatabase", "PostgresCoordinationDatabase", "SQLiteCoordinationDatabase"]
