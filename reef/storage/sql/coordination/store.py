"""The coordination tables of a deployment in a SQL database, for SQLite and PostgreSQL.

The services of a deployment hand work to each other through these tables:

- ``served_model`` and ``scheduled_stop`` hold ``served_models`` (``reef.storage.coordination.served_models``);
- ``control_lease`` holds the control lease (``reef.storage.coordination.control_lease``);
- ``work_item`` holds the work queues (``reef.storage.coordination.work_queue``);
- ``coordination_sequence`` holds two counters: ``WORK_SEQUENCE`` numbers the changes of the work queues, and
  ``SERVED_SEQUENCE`` the changes of ``served_models`` and its stops.

A write that numbers its change takes its counter's row first. So the writes of one counter are serialized, and
the sequence order of their changes is the order in which they commit: a reader that reads the changes after a
sequence never misses a later commit. A write that numbers nothing (a lease extension) takes no counter, so
it never waits behind the writes of a counter.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import time
from abc import abstractmethod
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import Concatenate, Literal, cast

import sqlalchemy
from sqlalchemy import (
    URL,
    BigInteger,
    Column,
    ColumnElement,
    Float,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    Select,
    String,
    Table,
    Text,
    and_,
    bindparam,
    case,
    create_engine,
    delete,
    exists,
    func,
    insert,
    literal,
    not_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection, Engine, RowMapping
from sqlalchemy.exc import IntegrityError, InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateSchema

from reef.core.errors import ReefError
from reef.core.messages import EmptyMessage, read_text
from reef.core.served_models import ScenarioModel, ScheduledStop, ServedArtifact
from reef.core.values import canonical_json, require_integer, require_text
from reef.storage.coordination.control_lease import ControlLease, ControlLeaseState
from reef.storage.coordination.served_models import (
    AUTOMATIC_RETRIES,
    INFERENCE_OWNER_QUEUE,
    RECOVERY,
    REPLACED,
    SERVE_KIND_CONTRACT,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    ControlLeaseConflictError,
    ServedModelsWriter,
    ServePayload,
    ServeResult,
    serving_serial_key,
)
from reef.storage.coordination.store import Coordination, CoordinationResource
from reef.storage.coordination.work_queue import (
    DEFERRED_ATTEMPTS,
    FINAL_STATES,
    HELD_STATES,
    RUN_SCOPE,
    WORK_STATES,
    JsonValue,
    NewWork,
    WorkConflictError,
    WorkItem,
    WorkLeaseLostError,
    WorkLogLine,
    WorkQueue,
    check_id_prefix,
    check_log_page,
    check_page,
    check_prefix_state_counts,
    clock,
    is_finite_time,
)
from reef.storage.sql.setup import enable_wal, postgres_url, prefix_range, validate_postgres_schema
from reef.storage.sql.tables import batches


@dataclass(frozen=True)
class CoordinationTables:
    """The tables of one coordination database.

    Values: ten ``Table`` objects of one ``MetaData``, defined by ``coordination_tables``.

    Purpose: a ``CoordinationDatabase`` makes it; the coordination stores query it.
    """

    sequence: Table
    served_model: Table
    serving_config: Table
    traffic_weights: Table
    scheduled_stop: Table
    control_lease: Table
    work_item: Table
    work_log: Table
    work_request: Table
    work_signing_key: Table


#: The indexes of ``work_item`` that a database of an earlier Reef can lack (``CoordinationDatabase.create``).
ADDED_INDEXES = frozenset({"work_item_by_state", "work_item_by_lease", "work_item_by_scenario", "work_item_by_id"})


def coordination_tables(metadata: MetaData, *, sqlite: bool) -> CoordinationTables:
    """Define the coordination tables in ``metadata``, for SQLite when ``sqlite``, else for PostgreSQL. Times are
    seconds since the epoch; JSON is text."""
    sequence = Table(
        "coordination_sequence",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("value", BigInteger, nullable=False),
    )
    served_model = Table(
        "served_model",
        metadata,
        Column("scenario", Text, nullable=False),
        Column("name", Text, nullable=False),
        Column("artifact_id", Text, nullable=False),
        Column("url", Text, nullable=False),
        Column("model_name", Text, nullable=False),
        PrimaryKeyConstraint("scenario", "name"),
    )
    # The override of the served component that each scenario's routes serve with (RFC #1097); no row is no field.
    serving_config = Table(
        "serving_config",
        metadata,
        Column("scenario", Text, primary_key=True),
        Column("value_json", Text, nullable=False),
    )
    # The weight of each artifact in each scenario's traffic split; no row is no split.
    traffic_weights = Table(
        "traffic_weights",
        metadata,
        Column("scenario", Text, primary_key=True),
        Column("value_json", Text, nullable=False),
    )
    scheduled_stop = Table(
        "scheduled_stop",
        metadata,
        Column("artifact_id", Text, nullable=False),
        Column("url", Text, nullable=False),
        Column("model_name", Text, nullable=False),
        Column("stop_after", Float, nullable=False),
        PrimaryKeyConstraint("artifact_id", "url", "model_name"),
    )
    control_lease = Table(
        "control_lease",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("instance_id", Text, nullable=False),
        Column("number", BigInteger, nullable=False),
        Column("expires_at", Float, nullable=False),
    )
    work_item = Table(
        "work_item",
        metadata,
        Column("queue", Text, nullable=False),
        Column("item_id", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("kind", Text, nullable=False),
        Column("payload_json", Text, nullable=False),
        Column("state", String(16), nullable=False),
        Column("cancelled", sqlalchemy.Boolean, nullable=False, server_default=sqlalchemy.false()),
        Column("submission_mode", String(8), nullable=False, server_default="append"),
        Column("serial_key", Text, nullable=True, index=True),
        Column("available_at", Float, nullable=False),
        Column("created_at", Float, nullable=False),
        Column("changed_at", Float, nullable=False),
        Column("started_at", Float, nullable=True),
        Column("ended_at", Float, nullable=True),
        Column("attempt_count", Integer, nullable=False),
        Column("stopped_attempt_count", Integer, nullable=False, server_default="0"),
        Column("worker_id", Text, nullable=True),
        Column("lease_expires_at", Float, nullable=True),
        Column("progress_json", Text, nullable=False),
        Column("result_json", Text, nullable=True),
        Column("error", Text, nullable=True),
        Column("metadata_json", Text, nullable=False, server_default="{}"),
        Column("created_sequence", BigInteger, nullable=False, index=True),
        Column("changed_sequence", BigInteger, nullable=False, index=True),
        PrimaryKeyConstraint("queue", "item_id"),
        # Each idle worker looks for a queued item (``take``) and for an expired lease (``requeue_expired``) several
        # times a second. Without these indexes each look reads every item of the queue, ended ones too.
        Index("work_item_by_state", "queue", "state", "created_sequence"),
        Index("work_item_by_lease", "state", "lease_expires_at"),
        # The items of one scenario of a queue, newest first (``page``), and their counts by state (``counts``).
        Index("work_item_by_scenario", "queue", "scenario", "created_sequence"),
    )
    if not sqlite:
        # The items of an ID prefix are a range of IDs in code point order (``WorkQueue.items``). The primary key has
        # the database's collation, whose order is another one; SQLite's is that order already.
        Index("work_item_by_id", work_item.c.queue, work_item.c.item_id.collate("C"))
    work_log = Table(
        "work_log",
        metadata,
        Column("queue", Text, nullable=False),
        Column("item_id", Text, nullable=False),
        Column("attempt", Integer, nullable=False),
        Column("number", Integer, nullable=False),
        Column("at", Float, nullable=False),
        Column("level", String(16), nullable=False),
        Column("logger", Text, nullable=False),
        Column("message", Text, nullable=False),
        PrimaryKeyConstraint("queue", "item_id", "attempt", "number"),
    )
    work_request = Table(
        "work_request",
        metadata,
        Column("request_id", String(64), primary_key=True),
        Column("fingerprint", String(64), nullable=False),
        Column("reply_json", Text, nullable=False),
        Column("expires_at", Float, nullable=False, index=True),
    )
    work_signing_key = Table(
        "work_signing_key",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("secret", String(64), nullable=False),
    )
    return CoordinationTables(
        sequence,
        served_model,
        serving_config,
        traffic_weights,
        scheduled_stop,
        control_lease,
        work_item,
        work_log,
        work_request,
        work_signing_key,
    )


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
    def connection(self, *, write: bool = False) -> Iterator[Connection]:
        """One transaction: commit when the block ends, roll back when it raises. ``write`` says that the
        transaction writes, so a database without row locks takes its write lock at the start."""

    @property
    @abstractmethod
    def locks_rows(self) -> bool:
        """Whether ``SELECT ... FOR UPDATE`` is needed to serialize transactions (it is for PostgreSQL)."""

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
    def connection(self, *, write: bool = False) -> Iterator[Connection]:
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

    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        return self.parent.code_point_order(column)

    def close(self) -> None:
        self.active = False


class WorkRequestConflictError(WorkConflictError):
    """An idempotency key in one principal/method/path scope names another request fingerprint."""


class SQLiteCoordinationDatabase(CoordinationDatabase):
    """The coordination tables in a SQLite file, ``<directory>/coordination.sqlite3``, or in memory without a
    directory. It holds one connection and serializes its use with a lock, as the SQLite data store does."""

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
                enable_wal(self.open, database, timeout_seconds=30.0, retry_seconds=0.01)
                self.open.commit()
            with self.open.begin():
                # Serialize the table creation of concurrent openers.
                self.open.exec_driver_sql("BEGIN IMMEDIATE")
                self.create(self.open, metadata)
        except BaseException:
            self.close()
            raise

    @property
    def locks_rows(self) -> bool:
        return False

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[Connection]:
        with self.lock:
            if self.open is None:
                raise ReefError("the coordination database is closed")
            with self.open.begin():
                if write:
                    # Another process can hold the file: take the write lock now, within the busy timeout, so a
                    # read never has to upgrade to a write, which SQLite refuses at once under contention.
                    self.open.exec_driver_sql("BEGIN IMMEDIATE")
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
    """The coordination tables in a PostgreSQL schema. All services of a deployment name the same schema."""

    def __init__(self, database_url: str, *, schema: str = "reef_coordination") -> None:
        validate_postgres_schema(schema)
        metadata = MetaData(schema=schema)
        super().__init__(coordination_tables(metadata, sqlite=False))
        try:
            self.engine: Engine | None = create_engine(
                postgres_url(database_url), pool_pre_ping=True, hide_parameters=True
            )
        except ModuleNotFoundError:
            raise ReefError("the PostgreSQL coordination database requires the reef-infra[postgres] extra") from None
        key = int.from_bytes(
            hashlib.sha256(f"reef-coordination-schema:{schema}".encode()).digest()[:8], "big", signed=True
        )
        try:
            with self.engine.begin() as connection:
                # Serialize the check-then-create of the schema across services that start together.
                connection.execute(select(func.pg_advisory_xact_lock(key)))
                connection.execute(CreateSchema(schema, if_not_exists=True))
                self.create(connection, metadata)
        except BaseException:
            self.close()
            raise

    @property
    def locks_rows(self) -> bool:
        return True

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[Connection]:
        if self.engine is None:
            raise ReefError("the coordination database is closed")
        with self.engine.begin() as connection:
            yield connection

    def code_point_order(self, column: ColumnElement[str]) -> ColumnElement[str]:
        return column.collate("C")

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
            self.engine = None


def served_from_row(row: RowMapping) -> ServedArtifact:
    return ServedArtifact(row["artifact_id"], row["url"], row["model_name"])


class SQLServedModels(ServedModelsWriter):
    """Serving work and routes in one database. Each write checks its control or work lease in its transaction."""

    def __init__(self, database: CoordinationDatabase, lease: SQLControlLease) -> None:
        self.database = database
        self.tables = database.tables
        self.lease = lease
        self.work = SQLWorkQueue(database)

    def request_in(self, connection: Connection, scenario: str) -> WorkItem | None:
        table = self.tables.work_item
        row = (
            connection.execute(
                select(table)
                .where(table.c.queue == SERVING_QUEUE, table.c.kind == SERVING_KIND, table.c.scenario == scenario)
                .order_by(table.c.created_sequence.desc())
                .limit(1)
            )
            .mappings()
            .first()
        )
        return None if row is None else item_from_row(row)

    def current_request(self, scenario: str) -> WorkItem | None:
        with self.database.read() as connection:
            return self.request_in(connection, scenario)

    def request(
        self,
        scenario: str,
        payload: ServePayload,
        *,
        control_lease_number: int,
        stop_delay_seconds: float = 0.0,
        retry_failed: bool = False,
        automatic_retries: int = 0,
        now: float | None = None,
    ) -> WorkItem:
        require_text(scenario, "scenario")
        if not math.isfinite(stop_delay_seconds) or stop_delay_seconds < 0:
            raise ValueError("stop_delay_seconds must be finite and non-negative")
        if isinstance(automatic_retries, bool) or not isinstance(automatic_retries, int) or automatic_retries < 0:
            raise ValueError("automatic_retries must be a non-negative integer")
        moment = clock(now)
        table = self.tables.work_item
        with (
            self.database.write(WORK_SEQUENCE) as (connection, counter),
            self.database.counter(connection, SERVED_SEQUENCE) as served_counter,
        ):
            self.checked(connection, control_lease_number)
            current = self.request_in(connection, scenario)
            # Whether the new item retries the failed current item of the same payload.
            retried = False
            if (
                current is not None
                and payload.redeploy is None
                and canonical_json(SERVE_KIND_CONTRACT.payload_of(current).without_redeploy().to_json())
                == canonical_json(payload.to_json())
            ):
                if not (retry_failed and current.state == "failed"):
                    return current
                retried = True
            waiting = connection.execute(
                select(table).where(
                    table.c.queue == SERVING_QUEUE,
                    table.c.kind == SERVING_KIND,
                    table.c.scenario == scenario,
                    table.c.state == "queued",
                )
            ).mappings()
            for row in waiting.all():
                self.work.write_item(
                    connection,
                    counter,
                    item_from_row(row),
                    moment,
                    state="failed",
                    error=REPLACED,
                    ended_at=moment,
                )
            sequence = counter.next()
            item = self.work.append_item(
                connection,
                SERVE_KIND_CONTRACT.new_work(
                    SERVING_QUEUE,
                    f"serve:{sequence}",
                    scenario,
                    SERVING_KIND,
                    payload,
                    serial_key=serving_serial_key(scenario),
                ),
                sequence,
                moment,
            )
            if retried and automatic_retries:
                metadata = canonical_json({AUTOMATIC_RETRIES: automatic_retries})
                item = self.work.write_item(connection, counter, item, moment, metadata_json=metadata)
            if payload.request is not None:
                return item
            self.write_routes(connection, served_counter, scenario, {}, moment + stop_delay_seconds)
            self.write_serving_config(connection, served_counter, scenario, {})
            traffic = self.tables.traffic_weights
            connection.execute(delete(traffic).where(traffic.c.scenario == scenario))
            return self.work.write_item(
                connection, counter, item, moment, state="finished", result=ServeResult({}).to_json(), ended_at=moment
            )

    def write_routes(
        self,
        connection: Connection,
        counter: SequenceCounter,
        scenario: str,
        models: Mapping[str, ServedArtifact],
        stop_after: float,
    ) -> None:
        """Replace a scenario's routes and schedule unreferenced old routes in the caller's transaction."""
        table = self.tables.served_model
        rows = connection.execute(select(table).where(table.c.scenario == scenario)).mappings().all()
        previous = {row["name"]: served_from_row(row) for row in rows}
        if previous == models:
            return
        connection.execute(delete(table).where(table.c.scenario == scenario))
        for name, served in models.items():
            connection.execute(
                insert(table).values(scenario=scenario, name=require_text(name, "model name"), **served.to_json())
            )
        self.schedule_unreferenced(connection, counter, set(previous.values()) - set(models.values()), stop_after)
        counter.next()

    def write_serving_config(
        self, connection: Connection, counter: SequenceCounter, scenario: str, serving_config: Mapping[str, JsonValue]
    ) -> None:
        """Make ``serving_config`` the scenario's override in the caller's transaction; an empty one removes it."""
        table = self.tables.serving_config
        stored = connection.execute(select(table.c.value_json).where(table.c.scenario == scenario)).scalar()
        value_json = canonical_json(dict(serving_config)) if serving_config else None
        if stored == value_json:
            return
        connection.execute(delete(table).where(table.c.scenario == scenario))
        if value_json is not None:
            connection.execute(insert(table).values(scenario=scenario, value_json=value_json))
        counter.next()

    def schedule_unreferenced(
        self,
        connection: Connection,
        counter: SequenceCounter,
        models: set[ServedArtifact],
        stop_after: float,
    ) -> None:
        """Schedule stops for ``models`` that no published route names."""
        table = self.tables.served_model
        for served in models:
            referenced = connection.execute(
                select(table.c.scenario)
                .where(
                    table.c.url == served.url,
                    table.c.model_name == served.model_name,
                )
                .limit(1)
            ).first()
            if referenced is None:
                stops = self.tables.scheduled_stop
                connection.execute(delete(stops).where(*self.stop_condition(served)))
                connection.execute(insert(stops).values(stop_after=stop_after, **served.to_json()))
                counter.next()

    def complete_request(
        self,
        item: WorkItem,
        worker_id: str,
        models: Mapping[str, ServedArtifact],
        *,
        serving_config: Mapping[str, JsonValue],
        stop_delay_seconds: float,
        owner: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        if item.queue != SERVING_QUEUE or item.kind != SERVING_KIND:
            raise ValueError("only serving work can publish routes")
        if not math.isfinite(stop_delay_seconds) or stop_delay_seconds < 0:
            raise ValueError("stop_delay_seconds must be finite and non-negative")
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            if owner is not None:
                self.checked_owner(connection, owner, worker_id, moment)
            held = self.work.held(connection, item.queue, item.id, worker_id, moment, claim=item)
            current = self.request_in(connection, item.scenario)
            result = ServeResult({})
            with self.database.counter(connection, SERVED_SEQUENCE) as served_counter:
                if current is not None and current.id == item.id:
                    self.write_routes(connection, served_counter, item.scenario, models, moment + stop_delay_seconds)
                    self.write_serving_config(connection, served_counter, item.scenario, serving_config)
                    result = ServeResult(models)
                else:
                    self.schedule_unreferenced(
                        connection, served_counter, set(models.values()), moment + stop_delay_seconds
                    )
            return self.work.write_item(
                connection,
                counter,
                held,
                moment,
                state="finished",
                result=result.to_json(),
                worker_id=None,
                lease_expires_at=None,
                ended_at=moment,
            )

    def complete_stop(
        self,
        item: WorkItem,
        worker_id: str,
        stop: ScheduledStop,
        *,
        owner: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        if item.queue != SERVING_QUEUE or item.kind != STOP_SERVING_KIND:
            raise ValueError("only serving cleanup work can complete a stop")
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            if owner is not None:
                self.checked_owner(connection, owner, worker_id, moment)
            held = self.work.held(connection, item.queue, item.id, worker_id, moment, claim=item)
            with self.database.counter(connection, SERVED_SEQUENCE) as served_counter:
                deleted = connection.execute(
                    delete(self.tables.scheduled_stop).where(
                        *self.stop_condition(stop.served), self.tables.scheduled_stop.c.stop_after == stop.stop_after
                    )
                ).rowcount
                if deleted:
                    served_counter.next()
                return self.work.write_item(
                    connection,
                    counter,
                    held,
                    moment,
                    state="finished",
                    result=EmptyMessage().to_json(),
                    worker_id=None,
                    lease_expires_at=None,
                    ended_at=moment,
                )

    def checked_owner(self, connection: Connection, owner: WorkItem, worker_id: str, now: float) -> None:
        """Check the inference owner's lease and attempt inside the serving transaction."""
        if owner.queue != INFERENCE_OWNER_QUEUE or owner.kind != INFERENCE_OWNER_QUEUE:
            raise ValueError("the inference owner must hold an inference-owner item")
        self.work.held(connection, owner.queue, owner.id, worker_id, now, claim=owner)

    def recover_completed(
        self,
        owner: WorkItem,
        worker_id: str,
        *,
        stop_delay_seconds: float,
        kept: Collection[ServedArtifact],
        now: float | None = None,
    ) -> None:
        if not math.isfinite(stop_delay_seconds) or stop_delay_seconds < 0:
            raise ValueError("stop_delay_seconds must be finite and non-negative")
        moment = clock(now)
        table = self.tables.work_item
        newer = table.alias("newer_serving")
        latest = select(table).where(
            table.c.queue == SERVING_QUEUE,
            table.c.kind == SERVING_KIND,
            not_(
                exists(
                    select(newer.c.item_id).where(
                        newer.c.queue == SERVING_QUEUE,
                        newer.c.kind == SERVING_KIND,
                        newer.c.scenario == table.c.scenario,
                        newer.c.created_sequence > table.c.created_sequence,
                    )
                )
            ),
        )
        with (
            self.database.write(WORK_SEQUENCE) as (connection, counter),
            self.database.counter(connection, SERVED_SEQUENCE) as served_counter,
        ):
            self.checked_owner(connection, owner, worker_id, moment)
            for row in connection.execute(latest).mappings().all():
                current = item_from_row(row)
                served = self.tables.served_model
                routes = connection.execute(select(served).where(served.c.scenario == current.scenario)).mappings()
                staying = {row["name"]: route for row in routes if (route := served_from_row(row)) in kept}
                self.write_routes(connection, served_counter, current.scenario, staying, moment + stop_delay_seconds)
                if current.state != "finished":
                    continue
                selected = SERVE_KIND_CONTRACT.payload_of(current)
                if selected.request is None:
                    continue
                sequence = counter.next()
                recovery = self.work.append_item(
                    connection,
                    SERVE_KIND_CONTRACT.new_work(
                        SERVING_QUEUE,
                        f"serve:{sequence}",
                        current.scenario,
                        SERVING_KIND,
                        selected.without_redeploy(),
                        serial_key=serving_serial_key(current.scenario),
                    ),
                    sequence,
                    moment,
                )
                self.work.write_item(
                    connection, counter, recovery, moment, metadata_json=canonical_json({RECOVERY: True})
                )

    def checked(self, connection: Connection, control_lease_number: int) -> None:
        current = self.lease.number_in(connection)
        if current != control_lease_number:
            raise ControlLeaseConflictError(
                f"control lease number {control_lease_number} is not the current number {current}"
            )

    def read(self, key: ScenarioModel) -> ServedArtifact | None:
        table = self.tables.served_model
        with self.database.read() as connection:
            row = (
                connection.execute(select(table).where(table.c.scenario == key.scenario, table.c.name == key.name))
                .mappings()
                .first()
            )
        return None if row is None else served_from_row(row)

    def read_scenario(self, scenario: str) -> Mapping[str, ServedArtifact]:
        table = self.tables.served_model
        with self.database.read() as connection:
            rows = connection.execute(select(table).where(table.c.scenario == scenario)).mappings().all()
        return {row["name"]: served_from_row(row) for row in rows}

    def read_serving_config(self, scenario: str) -> Mapping[str, JsonValue]:
        table = self.tables.serving_config
        with self.database.read() as connection:
            value_json = connection.execute(select(table.c.value_json).where(table.c.scenario == scenario)).scalar()
        return {} if value_json is None else cast(dict[str, JsonValue], json.loads(value_json))

    def read_traffic_weights(self, scenario: str) -> Mapping[str, int]:
        table = self.tables.traffic_weights
        with self.database.read() as connection:
            value_json = connection.execute(select(table.c.value_json).where(table.c.scenario == scenario)).scalar()
        return {} if value_json is None else cast(dict[str, int], json.loads(value_json))

    def write_traffic_weights(self, scenario: str, weights: Mapping[str, int], *, control_lease_number: int) -> None:
        table = self.tables.traffic_weights
        with self.database.write(SERVED_SEQUENCE) as (connection, counter):
            self.checked(connection, control_lease_number)
            connection.execute(delete(table).where(table.c.scenario == scenario))
            if weights:
                connection.execute(insert(table).values(scenario=scenario, value_json=canonical_json(dict(weights))))
            counter.next()

    def changed_sequence(self) -> int:
        with self.database.read() as connection:
            return int(
                connection.execute(
                    select(self.tables.sequence.c.value).where(self.tables.sequence.c.id == SERVED_SEQUENCE)
                ).scalar_one()
            )

    def write(self, key: ScenarioModel, served: ServedArtifact, *, control_lease_number: int) -> None:
        table = self.tables.served_model
        with self.database.write(SERVED_SEQUENCE) as (connection, counter):
            self.checked(connection, control_lease_number)
            connection.execute(delete(table).where(table.c.scenario == key.scenario, table.c.name == key.name))
            connection.execute(insert(table).values(scenario=key.scenario, name=key.name, **served.to_json()))
            counter.next()

    def delete(self, key: ScenarioModel, *, control_lease_number: int) -> ServedArtifact | None:
        table = self.tables.served_model
        condition = and_(table.c.scenario == key.scenario, table.c.name == key.name)
        with self.database.write(SERVED_SEQUENCE) as (connection, counter):
            self.checked(connection, control_lease_number)
            row = connection.execute(select(table).where(condition)).mappings().first()
            if row is None:
                return None
            connection.execute(delete(table).where(condition))
            counter.next()
            return served_from_row(row)

    def schedule_stop(self, stop: ScheduledStop, *, control_lease_number: int) -> None:
        table = self.tables.scheduled_stop
        served = stop.served
        with self.database.write(SERVED_SEQUENCE) as (connection, counter):
            self.checked(connection, control_lease_number)
            connection.execute(delete(table).where(*self.stop_condition(served)))
            connection.execute(insert(table).values(stop_after=stop.stop_after, **served.to_json()))
            counter.next()

    def stop_condition(self, served: ServedArtifact) -> tuple[ColumnElement[bool], ...]:
        table = self.tables.scheduled_stop
        return (
            table.c.artifact_id == served.artifact_id,
            table.c.url == served.url,
            table.c.model_name == served.model_name,
        )

    def due_stops(self, now: float) -> tuple[ScheduledStop, ...]:
        table = self.tables.scheduled_stop
        with self.database.read() as connection:
            rows = (
                connection.execute(select(table).where(table.c.stop_after <= now).order_by(table.c.stop_after))
                .mappings()
                .all()
            )
        return tuple(ScheduledStop(served_from_row(row), float(row["stop_after"])) for row in rows)

    def delete_stop(self, served: ServedArtifact, *, control_lease_number: int) -> None:
        with self.database.write(SERVED_SEQUENCE) as (connection, counter):
            self.checked(connection, control_lease_number)
            if connection.execute(delete(self.tables.scheduled_stop).where(*self.stop_condition(served))).rowcount:
                counter.next()

    def all_served(self) -> frozenset[ServedArtifact]:
        with self.database.read() as connection:
            rows = connection.execute(select(self.tables.served_model)).mappings().all()
        return frozenset(served_from_row(row) for row in rows)


class SQLControlLease(ControlLease):
    """The control lease as the one row of ``control_lease``."""

    def __init__(self, database: CoordinationDatabase, *, lease_seconds: float = 30.0) -> None:
        super().__init__(lease_seconds=lease_seconds)
        self.database = database
        self.table = database.tables.control_lease

    def held(self, connection: Connection) -> ControlLeaseState | None:
        query = select(self.table).where(self.table.c.id == 1)
        if self.database.locks_rows:
            query = query.with_for_update()
        row = connection.execute(query).mappings().first()
        if row is None:
            return None
        return ControlLeaseState(row["instance_id"], int(row["number"]), float(row["expires_at"]))

    def write_state(self, connection: Connection, state: ControlLeaseState, *, existed: bool) -> ControlLeaseState:
        values = {"instance_id": state.instance_id, "number": state.number, "expires_at": state.expires_at}
        if existed:
            connection.execute(update(self.table).where(self.table.c.id == 1).values(**values))
        else:
            connection.execute(insert(self.table).values(id=1, **values))
        return state

    def acquire(self, instance_id: str, *, now: float | None = None) -> ControlLeaseState | None:
        require_text(instance_id, "instance_id")
        moment = clock(now)
        try:
            with self.database.connection(write=True) as connection:
                held = self.held(connection)
                if held is not None and held.instance_id == instance_id and held.expires_at >= moment:
                    number = held.number
                elif held is None or held.expires_at < moment:
                    number = 1 if held is None else held.number + 1
                else:
                    return None
                state = ControlLeaseState(instance_id, number, moment + self.lease_seconds)
                return self.write_state(connection, state, existed=held is not None)
        except IntegrityError:
            # Another instance took the first lease in the same moment: its row is there now, so this take lost.
            return None

    def extend(self, instance_id: str, *, now: float | None = None) -> ControlLeaseState | None:
        moment = clock(now)
        with self.database.connection(write=True) as connection:
            held = self.held(connection)
            if held is None or held.instance_id != instance_id or held.expires_at < moment:
                return None
            return self.write_state(
                connection, ControlLeaseState(instance_id, held.number, moment + self.lease_seconds), existed=True
            )

    def release(self, instance_id: str, *, now: float | None = None) -> bool:
        moment = clock(now)
        with self.database.connection(write=True) as connection:
            held = self.held(connection)
            if held is None or held.instance_id != instance_id or held.expires_at < moment:
                return False
            self.write_state(connection, ControlLeaseState(instance_id, held.number, moment), existed=True)
            return True

    def number_in(self, connection: Connection) -> int:
        """The current lease number, held against takeover until this transaction ends; 0 before the first take."""
        query = select(self.table.c.number).where(self.table.c.id == 1)
        if self.database.locks_rows:
            query = query.with_for_update()
        number = connection.execute(query).scalar()
        return 0 if number is None else int(number)

    def current(self) -> ControlLeaseState | None:
        with self.database.read() as connection:
            row = connection.execute(select(self.table).where(self.table.c.id == 1)).mappings().first()
        if row is None:
            return None
        return ControlLeaseState(row["instance_id"], int(row["number"]), float(row["expires_at"]))


def item_columns(table: Table, payload: bool) -> Select[tuple[object, ...]]:
    """The read of the columns of ``table`` that ``item_from_row`` reads. Without ``payload``, the read gives an
    empty JSON object for each payload, so the database does not read the stored payloads."""
    if payload:
        return select(*table.c)
    others = (column for column in table.c if column.name != "payload_json")
    return select(*others, literal("{}").label("payload_json"))


def item_from_row(row: RowMapping) -> WorkItem:
    return WorkItem(
        queue=row["queue"],
        id=row["item_id"],
        scenario=row["scenario"],
        kind=row["kind"],
        payload=json.loads(row["payload_json"]),
        state=row["state"],
        serial_key=row["serial_key"],
        available_at=float(row["available_at"]),
        created_at=float(row["created_at"]),
        started_at=None if row["started_at"] is None else float(row["started_at"]),
        ended_at=None if row["ended_at"] is None else float(row["ended_at"]),
        attempt_count=int(row["attempt_count"]),
        stopped_attempt_count=int(row["stopped_attempt_count"]),
        worker_id=row["worker_id"],
        lease_expires_at=None if row["lease_expires_at"] is None else float(row["lease_expires_at"]),
        progress=tuple(json.loads(row["progress_json"])),
        result=None if row["result_json"] is None else json.loads(row["result_json"]),
        error=row["error"],
        metadata=json.loads(row["metadata_json"]),
        created_sequence=int(row["created_sequence"]),
        changed_sequence=int(row["changed_sequence"]),
        submission_mode=row["submission_mode"],
        cancelled=row["cancelled"],
    )


def queue_operation[
    **P, R
](operation: Callable[Concatenate[SQLWorkQueue, P], R],) -> Callable[Concatenate[SQLWorkQueue, P], R]:
    """Abort the enclosing request even if its callback catches a pre-SQL validation failure."""

    @wraps(operation)
    def guarded(queue: SQLWorkQueue, /, *args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return operation(queue, *args, **kwargs)
        except BaseException:
            if isinstance(queue.database, TransactionCoordinationDatabase):
                queue.database.failed = True
            raise

    return guarded


class SQLWorkQueue(WorkQueue):
    """Work queues in a coordination database.

    Every numbered change holds the ``WORK_SEQUENCE`` counter row, so those changes across all queues are serialized:
    two workers that take at once never get the same item. Lease-only extensions (``extend_lease``) lock only the
    item row and take no counter. ``take`` selects the oldest item that the worker can take.
    """

    unavailable_errors = (*WorkQueue.unavailable_errors, OperationalError, InterfaceError, PoolTimeoutError)

    def __init__(
        self,
        database: CoordinationDatabase,
        *,
        lease_seconds: float = 60.0,
        max_attempts: Mapping[str, int] | None = None,
        default_attempts: int = 3,
    ) -> None:
        super().__init__(lease_seconds=lease_seconds, max_attempts=max_attempts, default_attempts=default_attempts)
        self.database = database
        self.table = database.tables.work_item

    @contextmanager
    def transaction(self) -> Iterator[SQLWorkQueue]:
        """Run queue operations and their preconditions on one connection under the work counter lock.

        The yielded queue has this queue's settings and is valid only in the context. Exceptions roll back
        every operation, including a caught failure inside a nested queue operation. No network work belongs here.
        """
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            database = TransactionCoordinationDatabase(self.database, connection, counter)
            bound = SQLWorkQueue(
                database,
                lease_seconds=self.lease_seconds,
                max_attempts=self.max_attempts,
                default_attempts=self.default_attempts,
            )
            try:
                yield bound
                if database.failed:
                    raise ReefError("a failed queue operation cannot commit its request transaction")
            finally:
                database.close()

    @queue_operation
    def signing_key(self) -> str:
        """The deployment's persistent server-only HMAC key: 32 random bytes encoded as 64 hex characters.

        Create it lazily under the work lock. HTTP authentication credentials and issued lease tokens are not stored.
        """
        table = self.database.tables.work_signing_key
        with self.database.write(WORK_SEQUENCE) as (connection, _counter):
            existing = connection.execute(select(table.c.secret).where(table.c.id == 1)).scalar_one_or_none()
            if existing is not None:
                return str(existing)
            secret = secrets.token_hex(32)
            connection.execute(insert(table).values(id=1, secret=secret))
            return secret

    @queue_operation
    def request_transaction(
        self,
        principal: str,
        method: str,
        path: str,
        key: str,
        fingerprint: str,
        operation: Callable[[SQLWorkQueue], dict[str, JsonValue]],
        *,
        now: float | None = None,
        retention_seconds: float = 604800,
    ) -> tuple[dict[str, JsonValue], bool]:
        """Commit an operation and its token-free JSON reply together, or replay a retained reply.

        The database identifies the deployment. The key scope is principal, uppercase HTTP method and canonical
        path; the caller authorizes every request before this call. ``fingerprint`` is the normalized request's
        lowercase SHA-256 hex digest. A different fingerprint raises WorkRequestConflictError before execution.
        ``operation`` receives a transaction-bound queue. Exceptions leave neither its effects nor a receipt.
        A true second result means replay; mutation preconditions are not rechecked by replay.
        Receipts expire after positive finite ``retention_seconds``; prune at most 100 expired receipts per call.
        The caller derives claim tokens after this method returns, including on replay.
        """
        for value, name in ((principal, "principal"), (method, "method"), (path, "path"), (key, "key")):
            require_text(value, name)
        if method != method.upper() or not path.startswith("/"):
            raise ValueError("request scope requires an uppercase method and an absolute canonical path")
        if len(fingerprint) != 64 or any(character not in "0123456789abcdef" for character in fingerprint):
            raise ValueError("fingerprint must be a lowercase SHA-256 hex digest")
        if not is_finite_time(retention_seconds) or retention_seconds <= 0:
            raise ValueError("retention_seconds must be positive and finite")
        moment = clock(now)
        expires_at = moment + retention_seconds
        if not math.isfinite(expires_at):
            raise ValueError("request expiry must be finite")
        request_id = hashlib.sha256(canonical_json([principal, method, path, key]).encode()).hexdigest()
        table = self.database.tables.work_request
        with self.transaction() as bound, bound.database.connection(write=True) as connection:
            existing = connection.execute(select(table).where(table.c.request_id == request_id)).mappings().first()
            if existing is not None and existing["expires_at"] > moment:
                if existing["fingerprint"] != fingerprint:
                    raise WorkRequestConflictError("the idempotency key already names a different request")
                return cast(dict[str, JsonValue], json.loads(existing["reply_json"])), True
            cleanup_limit = 100
            if existing is not None:
                connection.execute(delete(table).where(table.c.request_id == request_id))
                cleanup_limit -= 1
            expired = (
                select(table.c.request_id)
                .where(table.c.expires_at <= moment)
                .order_by(table.c.expires_at)
                .limit(cleanup_limit)
            )
            connection.execute(delete(table).where(table.c.request_id.in_(expired)))
            reply = operation(bound)
            if not isinstance(reply, dict):
                raise TypeError("a request receipt must be a JSON object")
            pending: list[JsonValue] = [reply]
            while pending:
                receipt_value = pending.pop()
                if isinstance(receipt_value, dict):
                    for name, child in receipt_value.items():
                        if (
                            name in {"lease", "claim", "owner_claim", "control_claim"}
                            and isinstance(child, dict)
                            and "token" in child
                        ):
                            raise ValueError("request receipts must not contain lease tokens")
                        if name not in {"payload", "message", "result", "progress", "metadata"}:
                            pending.append(child)
                elif isinstance(receipt_value, list):
                    pending.extend(receipt_value)
            reply_json = json.dumps(reply, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            connection.execute(
                insert(table).values(
                    request_id=request_id,
                    fingerprint=fingerprint,
                    reply_json=reply_json,
                    expires_at=expires_at,
                )
            )
            return cast(dict[str, JsonValue], json.loads(reply_json)), False

    def key(self, queue: str, item_id: str) -> tuple[ColumnElement[bool], ...]:
        return (self.table.c.queue == queue, self.table.c.item_id == item_id)

    def row(self, connection: Connection, queue: str, item_id: str, *, lock: bool = False) -> WorkItem | None:
        query = select(self.table).where(*self.key(queue, item_id))
        if lock and self.database.locks_rows:
            query = query.with_for_update()
        found = connection.execute(query).mappings().first()
        return None if found is None else item_from_row(found)

    def write_item(
        self, connection: Connection, counter: SequenceCounter, item: WorkItem, moment: float, **changes: object
    ) -> WorkItem:
        """Write ``changes`` to ``item`` as the change ``moment``, with the next change sequence."""
        values: dict[str, object] = {"changed_sequence": counter.next(), "changed_at": moment}
        for name, value in changes.items():
            if name == "progress":
                values["progress_json"] = canonical_json(list(cast(Sequence[object], value)))
            elif name == "result":
                values["result_json"] = None if value is None else canonical_json(value)
            else:
                values[name] = value
        connection.execute(update(self.table).where(*self.key(item.queue, item.id)).values(**values))
        saved = self.row(connection, item.queue, item.id)
        if saved is None:
            raise ReefError(f"work item {item.queue}/{item.id} disappeared")
        return saved

    def held(
        self,
        connection: Connection,
        queue: str,
        item_id: str,
        worker_id: str,
        now: float,
        attempt: int | None = None,
        claim: WorkItem | None = None,
    ) -> WorkItem:
        item = self.row(connection, queue, item_id, lock=True)
        if (
            item is None
            or item.state not in HELD_STATES
            or item.worker_id != worker_id
            or (attempt is not None and item.attempt_count != attempt)
            or (item.lease_expires_at is not None and item.lease_expires_at < now)
        ):
            raise WorkLeaseLostError(f"worker {worker_id!r} does not hold {queue}/{item_id}")
        if claim is not None and (claim.created_sequence, claim.attempt_count) != (
            item.created_sequence,
            item.attempt_count,
        ):
            raise WorkLeaseLostError(f"a later attempt holds {queue}/{item_id}")
        return item

    @queue_operation
    def append(self, work: NewWork, *, now: float | None = None) -> WorkItem:
        moment = clock(now)
        payload = canonical_json(dict(work.payload))
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            existing = self.row(connection, work.queue, work.id)
            if existing is not None:
                if canonical_json(dict(existing.payload)) != payload:
                    raise WorkConflictError(f"{work.queue}/{work.id} exists with a different payload")
                return existing
            return self.append_item(connection, work, counter.next(), moment)

    @queue_operation
    def request(
        self,
        queue: str,
        scenario: str,
        kind: str,
        serial_key: str,
        payload: Mapping[str, JsonValue],
        *,
        available_at: float | None = None,
        now: float | None = None,
    ) -> WorkItem:
        moment = clock(now)
        waiting = (
            select(self.table)
            .where(
                self.table.c.queue == queue,
                self.table.c.serial_key == serial_key,
                self.table.c.state == "queued",
                self.table.c.submission_mode == "coalesce",
                self.table.c.scenario == scenario,
                self.table.c.kind == kind,
            )
            .order_by(self.table.c.created_sequence)
            .limit(1)
        )
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            if kind == "data_sync":
                owner = read_text(payload, "owner")
                if connection.dialect.name == "sqlite":
                    waiting = waiting.where(func.json_extract(self.table.c.payload_json, "$.owner") == owner)
                else:
                    waiting = waiting.where(
                        sqlalchemy.cast(self.table.c.payload_json, JSONB).contains({"owner": owner})
                    )
            found = connection.execute(waiting).mappings().first()
            if found is not None:
                queued = item_from_row(found)
                wanted = moment if available_at is None else available_at
                if queued.available_at <= wanted:
                    return queued
                return self.write_item(connection, counter, queued, moment, available_at=wanted)
            sequence = counter.next()
            work = NewWork(
                queue,
                f"{serial_key}:{sequence}",
                scenario,
                kind,
                payload,
                serial_key=serial_key,
                available_at=available_at,
            )
            return self.append_item(connection, work, sequence, moment, submission_mode="coalesce")

    def append_item(
        self,
        connection: Connection,
        work: NewWork,
        sequence: int,
        moment: float,
        *,
        submission_mode: Literal["append", "coalesce"] = "append",
    ) -> WorkItem:
        """Insert ``work`` as a queued item created at ``moment`` with the change sequence ``sequence``."""
        connection.execute(
            insert(self.table).values(
                queue=require_text(work.queue, "queue"),
                item_id=require_text(work.id, "id"),
                scenario=require_text(work.scenario, "scenario"),
                kind=require_text(work.kind, "kind"),
                payload_json=canonical_json(dict(work.payload)),
                state="queued",
                submission_mode=submission_mode,
                serial_key=work.serial_key,
                available_at=moment if work.available_at is None else work.available_at,
                created_at=moment,
                changed_at=moment,
                attempt_count=0,
                progress_json="[]",
                metadata_json="{}",
                created_sequence=sequence,
                changed_sequence=sequence,
            )
        )
        added = self.row(connection, work.queue, work.id)
        if added is None:
            raise ReefError(f"work item {work.queue}/{work.id} was not added")
        return added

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

    @queue_operation
    def take(
        self,
        queue: str,
        worker_id: str,
        kinds: Sequence[str],
        *,
        now: float | None = None,
        run_scope: str | None = None,
        after_created_sequence: int = 0,
    ) -> WorkItem | None:
        """Claim after a cursor, keeping earlier serial predecessors in the blocking query."""
        require_text(worker_id, "worker_id")
        if run_scope is not None:
            require_text(run_scope, "run_scope")
        if not kinds:
            return None
        moment = clock(now)
        item = self.table
        earlier = self.table.alias("earlier")
        blocked = exists(
            select(earlier.c.item_id).where(
                earlier.c.queue == item.c.queue,
                earlier.c.serial_key == item.c.serial_key,
                earlier.c.created_sequence < item.c.created_sequence,
                earlier.c.state.not_in(sorted(FINAL_STATES)),
            )
        )
        query = (
            select(item)
            .where(
                item.c.queue == queue,
                item.c.created_sequence > after_created_sequence,
                item.c.state == "queued",
                item.c.kind.in_(list(kinds)),
                item.c.available_at <= moment,
                not_(and_(item.c.serial_key.is_not(None), blocked)),
            )
            .order_by(item.c.created_sequence)
            .limit(1)
        )
        # Most looks find nothing: read first, so that an idle worker takes no write lock. The write runs the query
        # again, so an item that another worker took meanwhile is not taken twice.
        with self.database.read() as connection:
            if connection.execute(query).first() is None:
                return None
        if self.database.locks_rows:
            query = query.with_for_update(skip_locked=True, of=item)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            found = connection.execute(query).mappings().first()
            if found is None:
                return None
            chosen = item_from_row(found)
            metadata = dict(chosen.metadata)
            if run_scope is not None:
                metadata[RUN_SCOPE] = {"attempt": chosen.attempt_count + 1, "scope": run_scope}
            else:
                metadata.pop(RUN_SCOPE, None)
            return self.write_item(
                connection,
                counter,
                chosen,
                moment,
                state="assigned",
                worker_id=worker_id,
                lease_expires_at=moment + self.lease_seconds,
                attempt_count=chosen.attempt_count + 1,
                metadata_json=canonical_json(metadata),
                started_at=moment if chosen.started_at is None else chosen.started_at,
                error=None,
            )

    @queue_operation
    def extend_lease(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        moment = clock(now)
        lease_expires_at = moment + self.lease_seconds
        # A lease extension numbers no change, so it takes no counter. ``held`` locks the item's row (PostgreSQL) or
        # the database (SQLite), so no other write changes the item between the check and the update.
        with self.database.connection(write=True) as connection:
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
            connection.execute(
                update(self.table).where(*self.key(item.queue, item.id)).values(lease_expires_at=lease_expires_at)
            )
            return replace(item, lease_expires_at=lease_expires_at)

    @queue_operation
    def start(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
            return (
                item
                if item.state == "running"
                else self.write_item(connection, counter, item, moment, state="running")
            )

    @queue_operation
    def append_progress(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        progress: Mapping[str, JsonValue],
        *,
        number: int,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, attempt, claim)
            if number < len(item.progress):
                return item
            if number != len(item.progress):
                raise ValueError(f"progress number {number} skips {len(item.progress)}")
            return self.write_item(connection, counter, item, moment, progress=(*item.progress, dict(progress)))

    @queue_operation
    def finish(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        result: Mapping[str, JsonValue],
        *,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="finished",
                result=dict(result),
                worker_id=None,
                lease_expires_at=None,
                ended_at=moment,
            )

    @queue_operation
    def fail(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        error: str,
        *,
        retryable: bool,
        now: float | None = None,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem:
        require_text(error, "error")
        if metadata is not None and RUN_SCOPE in metadata:
            raise ValueError(f"{RUN_SCOPE} is reserved for queue assignments")
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, attempt, claim)
            again = retryable and self.has_attempts_left(item)
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="queued" if again else "failed",
                error=error,
                worker_id=None,
                lease_expires_at=None,
                ended_at=None if again else moment,
                metadata_json=canonical_json({**item.metadata, **(metadata or {})}),
            )

    @queue_operation
    def give_back(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        *,
        now: float | None = None,
        available_at: float | None = None,
        error: str = "the worker stopped",
        deferred: bool = False,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        final: bool = False,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem:
        require_text(error, "error")
        if available_at is not None and not is_finite_time(available_at):
            raise ValueError("available_at is a finite time or None")
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, attempt, claim)
            # The count grows from the stored row in the give-back's own change, so a deferral counts once, and an
            # attempt that no longer holds the item counts none.
            written = {**item.metadata, **(metadata or {})}
            if deferred:
                written[DEFERRED_ATTEMPTS] = item.deferred_attempt_count + 1
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="failed" if final else "queued",
                error=error,
                worker_id=None,
                lease_expires_at=None,
                ended_at=moment if final else None,
                available_at=moment if available_at is None else available_at,
                stopped_attempt_count=item.stopped_attempt_count + 1,
                metadata_json=canonical_json(written),
            )

    @queue_operation
    def retry(
        self,
        queue: str,
        item_id: str,
        *,
        now: float | None = None,
        keep_deferrals: bool = False,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem | None:
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.row(connection, queue, item_id, lock=True)
            if item is None or not item.final:
                return item
            # The retry waits for capacity as a new item does: an item that failed after its last deferral would
            # otherwise fail again at the first refusal.
            written = {
                name: value for name, value in item.metadata.items() if keep_deferrals or name != DEFERRED_ATTEMPTS
            }
            written.update(metadata or {})
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="queued",
                cancelled=False,
                result=None,
                ended_at=None,
                available_at=moment,
                metadata_json=canonical_json(written),
            )

    @queue_operation
    def relabel_failed(
        self, queue: str, item_id: str, error: str, metadata: Mapping[str, JsonValue]
    ) -> WorkItem | None:
        require_text(error, "error")
        if RUN_SCOPE in metadata:
            raise ValueError(f"{RUN_SCOPE} is reserved for queue assignments")
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.row(connection, queue, item_id, lock=True)
            if item is None or item.state != "failed":
                return item
            return self.write_item(
                connection,
                counter,
                item,
                time.time(),
                error=error,
                metadata_json=canonical_json({**item.metadata, **metadata}),
            )

    @queue_operation
    def cancel(self, queue: str, item_id: str, error: str) -> WorkItem | None:
        require_text(error, "error")
        moment = time.time()
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.row(connection, queue, item_id, lock=True)
            if item is None or item.final:
                return item
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="failed",
                cancelled=True,
                error=error,
                worker_id=None,
                lease_expires_at=None,
                ended_at=moment,
            )

    @queue_operation
    def cancel_items(self, queue: str, item_ids: Sequence[str], error: str) -> int:
        require_text(error, "error")
        open_items = select(self.table.c.item_id).where(
            self.table.c.queue == queue, self.table.c.state.not_in(sorted(FINAL_STATES))
        )
        if self.database.locks_rows:
            open_items = open_items.with_for_update()
        cancel_item = (
            update(self.table)
            .where(self.table.c.queue == queue, self.table.c.item_id == bindparam("cancelled_item_id"))
            .values(
                changed_sequence=bindparam("cancel_sequence"),
                changed_at=bindparam("cancel_time"),
                cancelled=True,
                state="failed",
                error=error,
                worker_id=None,
                lease_expires_at=None,
                ended_at=bindparam("cancel_time"),
            )
        )
        cancelled_count = 0
        # One transaction for each batch: the counter row, which every numbered change waits for, is held for one
        # batch of items and not for all of them.
        for batch in batches(dict.fromkeys(item_ids)):
            moment = time.time()
            with self.database.write(WORK_SEQUENCE) as (connection, counter):
                found = set(connection.execute(open_items.where(self.table.c.item_id.in_(batch))).scalars())
                changes = [
                    {"cancelled_item_id": item_id, "cancel_sequence": counter.next(), "cancel_time": moment}
                    for item_id in batch
                    if item_id in found
                ]
                if changes:
                    connection.execute(cancel_item, changes)
                cancelled_count += len(changes)
        return cancelled_count

    @queue_operation
    def write_metadata(
        self, queue: str, item_id: str, name: str, value: JsonValue, *, lease: WorkItem | tuple[str, int] | None = None
    ) -> WorkItem | None:
        require_text(name, "name")
        if name == RUN_SCOPE:
            raise ValueError(f"{name} is reserved for queue assignments")
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            moment = time.time()
            if lease is None:
                item = self.row(connection, queue, item_id, lock=True)
            elif isinstance(lease, WorkItem):
                if lease.worker_id is None:
                    raise WorkLeaseLostError(f"no worker holds the claim for {queue}/{item_id}")
                item = self.held(connection, queue, item_id, lease.worker_id, moment, claim=lease)
            else:
                worker_id, attempt = lease
                item = self.held(connection, queue, item_id, worker_id, moment, attempt)
            if item is None or (
                name in item.metadata and canonical_json(item.metadata[name]) == canonical_json(value)
            ):
                return item
            return self.write_item(
                connection, counter, item, moment, metadata_json=canonical_json({**item.metadata, name: value})
            )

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
                again = self.has_attempts_left(item)
                changed.append(
                    self.write_item(
                        connection,
                        counter,
                        item,
                        moment,
                        state="queued" if again else "failed",
                        error="the worker's lease expired",
                        worker_id=None,
                        lease_expires_at=None,
                        ended_at=None if again else moment,
                    )
                )
            return tuple(changed)

    @queue_operation
    def read(self, queue: str, item_id: str) -> WorkItem | None:
        with self.database.read() as connection:
            return self.row(connection, queue, item_id)

    @contextmanager
    def locked_item(self, queue: str, item_id: str) -> Iterator[WorkItem | None]:
        with self.database.connection(write=True) as connection:
            yield self.row(connection, queue, item_id, lock=True)

    @queue_operation
    def read_items(self, queue: str, item_ids: Sequence[str], *, payload: bool = True) -> tuple[WorkItem, ...]:
        if not item_ids:
            return ()
        found = {}
        query = item_columns(self.table, payload).where(self.table.c.queue == queue)
        with self.database.read() as connection:
            for batch in batches(dict.fromkeys(item_ids)):
                rows = connection.execute(query.where(self.table.c.item_id.in_(batch))).mappings()
                for row in rows:
                    item = item_from_row(row)
                    found[item.id] = item
        return tuple(found[item_id] for item_id in item_ids if item_id in found)

    @queue_operation
    def read_changes(self, queue: str, after_sequence: int, *, limit: int = 1000) -> tuple[WorkItem, ...]:
        query = (
            select(self.table)
            .where(self.table.c.queue == queue, self.table.c.changed_sequence > after_sequence)
            .order_by(self.table.c.changed_sequence)
            .limit(limit)
        )
        with self.database.read() as connection:
            return tuple(item_from_row(row) for row in connection.execute(query).mappings().all())

    @queue_operation
    def items(
        self,
        queue: str,
        *,
        scenario: str | None = None,
        kind: str | None = None,
        id_prefix: str | None = None,
        payload: bool = True,
        after_sequence: int = 0,
        limit: int | None = None,
    ) -> tuple[WorkItem, ...]:
        """Read matching items in creation order, optionally after a creation sequence and with a positive limit.

        The default reads every match. Resume a bounded read after its last item's ``created_sequence``;
        changes to an existing item do not move it between pages. These are live reads, not a snapshot.
        """
        require_integer(after_sequence, "after_sequence", minimum=0)
        if limit is not None:
            require_integer(limit, "limit", minimum=1)
        conditions = [self.table.c.queue == queue, self.table.c.created_sequence > after_sequence]
        if scenario is not None:
            conditions.append(self.table.c.scenario == scenario)
        if kind is not None:
            conditions.append(self.table.c.kind == kind)
        if id_prefix is not None:
            check_id_prefix(id_prefix)
            conditions.append(prefix_range(self.database.code_point_order(self.table.c.item_id), id_prefix))
        query = item_columns(self.table, payload).where(*conditions).order_by(self.table.c.created_sequence)
        if limit is not None:
            query = query.limit(limit)
        with self.database.read() as connection:
            return tuple(item_from_row(row) for row in connection.execute(query).mappings().all())

    @queue_operation
    def prefix_state_counts(
        self, queue: str, *, scenario: str, kind: str, id_prefix: str, marker: str
    ) -> dict[str, tuple[int, str, bool]]:
        check_prefix_state_counts(queue, scenario, kind, id_prefix, marker)
        item_id = self.database.code_point_order(self.table.c.item_id)
        with self.database.read() as connection:
            marked: ColumnElement[bool]
            if connection.dialect.name == "sqlite":
                keys = func.json_each(self.table.c.metadata_json).table_valued("key", "type")
                marked = exists(select(1).select_from(keys).where(keys.c.key == marker, keys.c.type == "true"))
            else:
                marked = sqlalchemy.cast(self.table.c.metadata_json, JSONB).contains({marker: True})
            query = (
                select(self.table.c.state, func.count(), func.max(item_id), func.max(case((marked, 1), else_=0)))
                .where(
                    self.table.c.queue == queue,
                    self.table.c.scenario == scenario,
                    self.table.c.kind == kind,
                    prefix_range(item_id, id_prefix),
                )
                .group_by(self.table.c.state)
            )
            return {
                state: (count, largest, bool(has_marker))
                for state, count, largest, has_marker in connection.execute(query)
            }

    @queue_operation
    def page(
        self,
        queue: str,
        *,
        scenario: str,
        state: str | None = None,
        before_sequence: int | None = None,
        limit: int = 50,
        kind: str | None = None,
    ) -> tuple[WorkItem, ...]:
        check_page(state, before_sequence, limit)
        conditions = [self.table.c.queue == queue, self.table.c.scenario == scenario]
        if state is not None:
            conditions.append(self.table.c.state == state)
        if kind is not None:
            conditions.append(self.table.c.kind == kind)
        if before_sequence is not None:
            conditions.append(self.table.c.created_sequence < before_sequence)
        query = select(self.table).where(*conditions).order_by(self.table.c.created_sequence.desc()).limit(limit)
        with self.database.read() as connection:
            return tuple(item_from_row(row) for row in connection.execute(query).mappings().all())

    @queue_operation
    def counts(self, queue: str, *, scenario: str, kind: str | None = None) -> Mapping[str, int]:
        conditions = [self.table.c.queue == queue, self.table.c.scenario == scenario]
        if kind is not None:
            conditions.append(self.table.c.kind == kind)
        query = select(self.table.c.state, func.count()).where(*conditions).group_by(self.table.c.state)
        counts: dict[str, int] = dict.fromkeys(WORK_STATES, 0)
        with self.database.read() as connection:
            counts.update(connection.execute(query).tuples().all())
        return counts

    @queue_operation
    def append_log(
        self,
        queue: str,
        item_id: str,
        attempt: int,
        lines: Sequence[WorkLogLine],
        *,
        created_sequence: int | None = None,
    ) -> None:
        if not lines:
            return
        log = self.database.tables.work_log
        rows = [
            {
                "queue": queue,
                "item_id": item_id,
                "attempt": attempt,
                "number": line.number,
                "at": line.at,
                "level": line.level,
                "logger": line.logger,
                "message": line.message,
            }
            for line in lines
        ]
        with self.database.connection(write=True) as connection:
            if created_sequence is not None:
                current = connection.scalar(
                    select(self.table.c.created_sequence).where(*self.key(queue, item_id)).with_for_update(read=True)
                )
                if current != created_sequence:
                    return
            connection.execute(insert(log), rows)

    @queue_operation
    def read_log(
        self, queue: str, item_id: str, attempt: int, *, after: int = -1, limit: int = 500
    ) -> tuple[WorkLogLine, ...]:
        check_log_page(after, limit)
        log = self.database.tables.work_log
        query = (
            select(log)
            .where(log.c.queue == queue, log.c.item_id == item_id, log.c.attempt == attempt, log.c.number > after)
            .order_by(log.c.number)
            .limit(limit)
        )
        with self.database.read() as connection:
            return tuple(
                WorkLogLine(int(row["number"]), float(row["at"]), row["level"], row["logger"], row["message"])
                for row in connection.execute(query).mappings().all()
            )


def open_coordination_database(
    backend: str, *, directory: Path | None, database_url: str | None = None, schema: str | None = None
) -> CoordinationDatabase:
    """The coordination database of a deployment: ``sqlite`` in ``directory`` (in memory when it is None), or
    ``postgres`` at ``database_url`` in ``schema``."""
    if backend == "sqlite":
        return SQLiteCoordinationDatabase(directory)
    if backend == "postgres":
        if not database_url:
            raise ValueError("the postgres coordination database needs a database URL")
        return PostgresCoordinationDatabase(database_url, schema=schema or "reef_coordination")
    raise ValueError(f"coordination backend must be sqlite or postgres, not {backend!r}")


def open_coordination(
    backend: str,
    *,
    agent_record_dir: str,
    record_database_url: str | None,
    record_database_schema: str = "reef_records",
    lease_seconds: float = 60.0,
    default_attempts: int = 3,
) -> Coordination:
    """The coordination store of a deployment on ``backend``: ``postgres`` uses ``record_database_url`` with the
    schema ``<record_database_schema>_coordination``, so that deployments with their own record schemas keep their
    own coordination tables; ``sqlite`` uses a SQLite file in ``<agent_record_dir>/coordination``. A worker takes
    one item at most ``default_attempts`` times. Raise ``ValueError`` for another backend."""
    if backend not in ("sqlite", "postgres"):
        raise ValueError(f"the coordination backend is sqlite or postgres, not {backend!r}")
    if backend == "postgres":
        database = open_coordination_database(
            "postgres",
            directory=None,
            database_url=record_database_url,
            schema=f"{record_database_schema}_coordination",
        )
    else:
        database = open_coordination_database("sqlite", directory=Path(agent_record_dir) / "coordination")
    return coordination_on(database, lease_seconds=lease_seconds, default_attempts=default_attempts)


def coordination_on(
    database: CoordinationDatabase, *, lease_seconds: float = 60.0, default_attempts: int = 3
) -> Coordination:
    """The coordination store whose tables ``database`` holds; ``lease_seconds`` is the lease of a work item, and
    ``default_attempts`` how many times a worker takes one item."""
    lease = SQLControlLease(database)
    return Coordination(
        database,
        SQLWorkQueue(database, lease_seconds=lease_seconds, default_attempts=default_attempts),
        SQLServedModels(database, lease),
        lease,
    )


def memory_coordination(*, lease_seconds: float = 60.0) -> Coordination:
    """A coordination store in an in-memory SQLite database of this process, for a process that runs every service
    and keeps no state across restarts, such as a test or an embedded dispatcher. ``lease_seconds`` is the lease of
    a work item."""
    return coordination_on(SQLiteCoordinationDatabase(None), lease_seconds=lease_seconds)


__all__ = [
    "CoordinationDatabase",
    "CoordinationTables",
    "PostgresCoordinationDatabase",
    "SQLControlLease",
    "SQLServedModels",
    "SQLWorkQueue",
    "SQLiteCoordinationDatabase",
    "coordination_on",
    "coordination_tables",
    "memory_coordination",
    "open_coordination",
    "open_coordination_database",
]
