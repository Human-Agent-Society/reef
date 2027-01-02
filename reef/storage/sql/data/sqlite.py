"""The SQLite database of the data store (``SQLiteDataDatabase``): its connections, its transactions and its WAL."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from queue import LifoQueue
from threading import Lock, RLock
from typing import Literal

from sqlalchemy import URL, MetaData, case, create_engine, func
from sqlalchemy.engine import Connection
from sqlalchemy.pool import NullPool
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
from reef.storage.sql.schema_upgrades import upgrade_schema
from reef.storage.sql.setup import configure_sqlite_wal, optimize_sqlite

#: The most connections that the reads of one SQLite data store use at once. A further read waits for one of them.
READ_CONNECTIONS = 4
#: The size of a SQLite data store's WAL file at which the next write empties it first. SQLite empties it only when no
#: read is running, so reads that always overlap would let it grow without limit.
WAL_LIMIT_BYTES = 32 * 2**20
#: The most milliseconds that emptying the WAL waits for the running reads. Writes wait with it.
WAL_WAIT_MS = 1000


class SQLiteDataDatabase(SQLDataDatabase):
    """The database of a data store in a SQLite file, ``<directory>/data-store.sqlite3``, or in memory without a directory.

    ``connection`` runs the write transactions, one at a time under ``lock``; it is None once the database is closed. In
    a file, each read-only transaction runs on another connection, so with WAL it neither waits for a write nor delays
    one. ``read_connections`` holds ``READ_CONNECTIONS`` entries while no read runs, each an idle read connection, or
    None for a connection that is not open yet. A read takes an entry and gives its connection back. It holds
    ``read_turn`` while it waits for the entry, so a thread that reads without a pause cannot take each free entry
    before the threads that wait. In memory, a second connection would open another database, so there the reads also
    use ``connection`` under ``lock``.
    ``wal_file`` is the absolute path of the WAL of the file, or None in memory. A write empties it first when it has
    at least ``wal_limit_bytes`` bytes (``empty_large_wal``). A read that has its entry takes ``read_start`` while it
    begins its transaction and takes its snapshot, so no read gets a snapshot while a write holds it, and the write
    does not wait for a read that has no entry or no snapshot.
    """

    sqlite = True

    def __init__(
        self,
        directory: Path | None,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        *,
        migrate: bool = False,
    ) -> None:
        metadata = MetaData()
        super().__init__(data_tables(metadata, sqlite=self.sqlite), task_files, segments)
        self.wal_file = None if directory is None else directory.absolute() / "data-store.sqlite3-wal"
        if directory is None:
            database = ":memory:"
        else:
            directory.mkdir(parents=True, exist_ok=True)
            database = str(directory / "data-store.sqlite3")
        self.engine = create_engine(
            URL.create("sqlite+pysqlite", database=database),
            connect_args={"timeout": 30, "check_same_thread": False},
            poolclass=NullPool,
            hide_parameters=True,
        )
        self.lock = RLock()
        self.connection: Connection | None = self.open_connection()
        # Last in, first out: reads that follow each other share one connection, and the others stay unopened.
        self.read_connections: LifoQueue[Connection | None] = LifoQueue()
        for _ in range(READ_CONNECTIONS):
            self.read_connections.put(None)
        self.read_turn = Lock()
        self.read_start = Lock()
        self.wal_limit_bytes = WAL_LIMIT_BYTES
        with self.connection.begin():
            # Serialize the table creation of concurrent openers.
            self.connection.exec_driver_sql("BEGIN IMMEDIATE")
            upgrade_schema(
                self.connection, metadata, DATA_SCHEMA_STEPS, version_table=VERSION_TABLE, first_table="data_item"
            )
            if not migrate:
                refuse_unmigrated(self.connection, metadata.schema)
            start_call_total_fill(self.connection, self)
            optimize_sqlite(self.connection)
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
        read_only = read_only or single_read
        if read_only and self.wal_file is not None:
            with self.read_connection() as connection:
                yield connection
        else:
            with self.lock:
                if self.connection is None:
                    raise ReefError("the data store is closed")
                if self.wal_file is not None:
                    self.empty_large_wal(self.connection, self.wal_file)
                committed = False
                try:
                    with self.connection.begin():
                        # Another process can hold the file: take the write lock now, within the busy timeout, so a read
                        # never has to upgrade to a write, which SQLite refuses at once under contention.
                        self.connection.exec_driver_sql("BEGIN" if read_only else "BEGIN IMMEDIATE")
                        yield self.connection
                        if not read_only and not single_read:
                            self.write_sync_revisions(self.connection)
                    committed = True
                finally:
                    self.finish_delete_mark(self.connection, committed=committed)

    @property
    def in_memory(self) -> bool:
        """Whether this SQLite store uses an in-memory database with no other connections."""
        return self.wal_file is None

    def data_version(self) -> int | None:
        """SQLite's ``PRAGMA data_version`` on the write connection of a file-backed store, or ``None`` in memory.

        It advances when another connection commits a write to the database file and does not change for commits made
        on this store's own write connection.
        """
        if self.wal_file is None:
            return None
        with self.lock:
            if self.connection is None:
                raise ReefError("the data store is closed")
            return int(self.connection.connection.execute("PRAGMA data_version").fetchone()[0])

    def open_connection(self) -> Connection:
        """A new connection to the database. The services of one host open the same file at once; the first switches
        it to WAL."""
        connection = self.engine.connect()
        if self.wal_file is not None:
            try:
                configure_sqlite_wal(
                    connection, str(self.engine.url.database), timeout_seconds=30.0, retry_seconds=0.01
                )
                connection.commit()
            except BaseException:
                connection.close()
                raise
        return connection

    @contextmanager
    def read_connection(self) -> Iterator[Connection]:
        """A read connection of the file for the block, which the block has alone, in a read-only transaction that
        already has its snapshot. It waits while ``READ_CONNECTIONS`` reads run. Raise ``ReefError`` when the store is
        closed."""
        with self.read_turn:
            connection = self.read_connections.get()
        try:
            with self.read_start:
                if self.connection is None:
                    raise ReefError("the data store is closed")
            if connection is None:
                connection = self.open_connection()
                connection.exec_driver_sql("PRAGMA query_only = ON")
                connection.commit()
            with connection.begin():
                with self.read_start:
                    # The store can close while the connection opens.
                    if self.connection is None:
                        raise ReefError("the data store is closed")
                    # The driver begins no transaction for a SELECT: without BEGIN, each read sees its own snapshot.
                    connection.exec_driver_sql("BEGIN")
                    # SQLite takes the snapshot at the first read, so read once while no write empties the WAL.
                    connection.exec_driver_sql("SELECT 1 FROM sqlite_master LIMIT 1").all()
                yield connection
        finally:
            self.read_connections.put(connection)

    def empty_large_wal(self, connection: Connection, wal_file: Path) -> None:
        """Move a WAL of at least ``wal_limit_bytes`` bytes into the database file and empty it. No read of this store
        begins meanwhile, so it waits only for the reads that run. When a read outlasts ``WAL_WAIT_MS``, such as one
        of another process, the WAL grows by ``WAL_LIMIT_BYTES`` more before the next attempt. The caller holds
        ``lock``, with no transaction on ``connection``."""
        size = wal_file.stat().st_size
        if size < self.wal_limit_bytes:
            return
        with self.read_start:
            busy_timeout_ms = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()
            connection.exec_driver_sql(f"PRAGMA busy_timeout = {WAL_WAIT_MS}")
            try:
                # The first column of the row is 1 when a read or another checkpoint blocked this one.
                blocked = connection.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)").scalar_one()
            finally:
                connection.exec_driver_sql(f"PRAGMA busy_timeout = {busy_timeout_ms}")
                connection.commit()
        self.wal_limit_bytes = size + WAL_LIMIT_BYTES if blocked else WAL_LIMIT_BYTES

    def savepoint(self, connection: Connection) -> AbstractContextManager[object]:
        return connection.begin_nested()

    def metadata_string(self, key: str) -> ColumnElement[str]:
        path = f"$.{key}"
        metadata = self.items_table.c.metadata_json
        return case((func.json_type(metadata, path) == "text", func.json_extract(metadata, path)))

    def close(self) -> bool:
        with self.lock:
            if self.connection is None:
                return False
            connection, self.connection = self.connection, None
            # Take every entry, so that each running read ends first. Then give them back empty, so that a read
            # that still waits for one finds the store closed.
            for reader in [self.read_connections.get() for _ in range(READ_CONNECTIONS)]:
                if reader is not None:
                    reader.close()
                self.read_connections.put(None)
            connection.close()
            self.engine.dispose()
            return True


__all__ = ["SQLiteDataDatabase"]
