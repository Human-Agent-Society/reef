"""The PostgreSQL database of the data store (``PostgresDataDatabase``): its transactions and its advisory locks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Literal

from sqlalchemy import MetaData, case, cast, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.schema import CreateSchema
from sqlalchemy.sql.elements import ColumnElement

from reef.protocol.base import ReefError
from reef.storage.data.segments import SegmentStore
from reef.storage.data.tasks import TaskFileStore
from reef.storage.sql.data.call_totals import start_call_total_fill
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.schema import DATA_SCHEMA_STEPS, VERSION_TABLE
from reef.storage.sql.data.tables import data_tables
from reef.storage.sql.data.token_id_migration import TokenIdMigration
from reef.storage.sql.data.token_id_step import refuse_unmigrated
from reef.storage.sql.pool_holders import PoolHolders
from reef.storage.sql.postgres_engine import NO_ANSWER, postgres_engine
from reef.storage.sql.schema_upgrades import upgrade_schema
from reef.storage.sql.setup import (
    advisory_lock_key,
    advisory_lock_namespace_of,
    postgres_url,
    validate_postgres_schema,
)


class PostgresDataDatabase(SQLDataDatabase):
    """The database of a data store in a PostgreSQL schema.

    ``engine`` is None once the database is closed. ``advisory_lock_namespace`` scopes the advisory lock keys
    (``advisory_lock_namespace_of``)."""

    sqlite = False

    def __init__(
        self,
        database_url: str,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        *,
        schema: str,
        advisory_lock_namespace: str | None,
        migrate: bool = False,
    ) -> None:
        validate_postgres_schema(schema)
        self.advisory_lock_namespace = advisory_lock_namespace_of(schema, advisory_lock_namespace)
        metadata = MetaData(schema=schema)
        super().__init__(data_tables(metadata, sqlite=self.sqlite), task_files, segments)
        try:
            self.engine: Engine | None = postgres_engine(postgres_url(database_url))
        except ModuleNotFoundError:
            raise ReefError("the PostgreSQL data store requires the reef-infra[postgres] extra") from None
        key = advisory_lock_key("reef-data-schema", namespace=self.advisory_lock_namespace)
        self.schema = schema
        #: The threads in a transaction, for the report of a pool with no free connection.
        self.holders = PoolHolders(f"the data store {schema}")
        with self.engine.begin() as connection:
            # Serialize the check-then-create of the schema across deployments that start together.
            connection.execute(select(func.pg_advisory_xact_lock(key)))
            connection.execute(CreateSchema(schema, if_not_exists=True))
            upgrade_schema(
                connection, metadata, DATA_SCHEMA_STEPS, version_table=VERSION_TABLE, first_table="data_item"
            )
            if not migrate:
                refuse_unmigrated(connection, schema)
            start_call_total_fill(connection, self)
        if migrate:
            TokenIdMigration(self).run()

    @contextmanager
    def transaction(
        self,
        *,
        read_only: bool = False,
        single_read: bool = False,
        segment_access: Literal["read", "reclaim"] | None = None,
    ) -> Iterator[Connection]:
        if self.engine is None:
            raise ReefError("the data store is closed")
        if single_read and segment_access is not None:
            raise ValueError("a segment lock needs a transaction")
        isolation = "AUTOCOMMIT" if single_read else "REPEATABLE READ" if read_only else "READ COMMITTED"
        try:
            pooled = self.engine.connect()
        except PoolTimeoutError:
            # This caller waited in vain: the log names the threads that hold the connections.
            self.holders.report()
            raise
        with (
            self.holders.holding(),
            pooled.execution_options(isolation_level=isolation, postgresql_readonly=read_only) as connection,
        ):
            committed = False
            try:
                with connection.begin():
                    if self.segments is not None and segment_access is not None:
                        # LOCK precedes the first snapshot. Readers and publishers can overlap. Only reclamation waits.
                        mode = "EXCLUSIVE" if segment_access == "reclaim" else "ROW SHARE"
                        table = connection.dialect.identifier_preparer.format_table(self.segment_table)
                        connection.exec_driver_sql(f"LOCK TABLE {table} IN {mode} MODE")
                    yield connection
                    if not read_only and not single_read:
                        self.write_sync_revisions(connection)
                committed = True
            finally:
                self.finish_delete_mark(connection, committed=committed)

    def reserve_sequences(self, connection: Connection, item_ids: Sequence[str]) -> dict[str, int]:
        # An insert waits for another transaction that inserted the same ID, until that one ends. So two transactions
        # that insert the same IDs must take them in one order, which is the ID order.
        ordered = sorted(item_ids)
        if ordered == list(item_ids):
            return {}
        table = connection.dialect.identifier_preparer.format_table(self.items_table)
        next_sequence = func.nextval(func.pg_get_serial_sequence(table, self.items_table.c.sequence.name))
        reserved = sorted(connection.scalars(select(next_sequence).select_from(func.generate_series(1, len(ordered)))))
        sequences = dict(zip(item_ids, reserved, strict=True))
        return {item_id: sequences[item_id] for item_id in ordered}

    def savepoint(self, connection: Connection) -> AbstractContextManager[object]:
        return connection.begin_nested()

    def metadata_string(self, key: str) -> ColumnElement[str]:
        metadata = cast(self.items_table.c.metadata_json, JSONB)
        return case((func.jsonb_typeof(metadata[key]) == "string", metadata[key].astext))

    @contextmanager
    def pack_lock(self, owner: str) -> Iterator[bool]:
        # A session lock on its own connection: a pack runs several transactions and writes segments between them.
        if self.engine is None:
            raise ReefError("the data store is closed")
        key = advisory_lock_key("reef-data-pack", owner, namespace=self.advisory_lock_namespace)
        with self.engine.connect() as connection:
            locked = bool(connection.scalar(select(func.pg_try_advisory_lock(key))))
            connection.commit()
            try:
                yield locked
            finally:
                if locked:
                    connection.execute(select(func.pg_advisory_unlock(key)))
                    connection.commit()

    def lock_scenarios(
        self,
        connection: Connection,
        owner: str,
        scenarios: Iterable[str],
        *,
        shared: Iterable[str] = (),
        held_now: bool = True,
    ) -> None:
        # Identity values are given at insert time, not at commit time. A lock per scenario makes the two orders the
        # same within the scenario, also across deployments that share the schema. A commit makes its rows visible
        # before it releases the lock, so a reader of one scenario misses none. A sequence means nothing across
        # scenarios, so no reader may keep one cursor over several (RFC #1219). The items of a shared write are in
        # no listing of the scenario, so their order does not matter to such a reader.
        alone = set(scenarios)
        names = sorted(alone | set(shared))
        for scenario in names:
            key = advisory_lock_key("reef-data-use", owner, scenario, namespace=self.advisory_lock_namespace)
            lock = func.pg_advisory_xact_lock(key) if scenario in alone else func.pg_advisory_xact_lock_shared(key)
            # The answer to the last lock says that the transaction holds all of them.
            waits = held_now and scenario == names[-1]
            connection.execute(select(lock), execution_options={} if waits else NO_ANSWER)

    def close(self) -> bool:
        if self.engine is None:
            return False
        self.engine.dispose()
        self.engine = None
        return True


__all__ = ["PostgresDataDatabase"]
