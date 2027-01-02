"""The psycopg connection of the PostgreSQL stores. Only ``postgres_engine`` imports this module, because the driver is an
optional dependency."""

from __future__ import annotations

import select
from typing import Any

import psycopg
from psycopg import IsolationLevel, generators
from psycopg.pq import TransactionStatus
from psycopg.pq.abc import PGconn
from psycopg.rows import RowFactory, tuple_row

from reef.storage.sql.postgres_engine import FlushingConnection

#: A statement, its parameters, and whether these are a list for ``executemany``.
type Statement = tuple[str, Any, bool]


def execute(cursor: psycopg.Cursor[Any], statement: Statement) -> None:
    sql, parameters, many = statement
    if many:
        cursor.executemany(sql, parameters)
    else:
        cursor.execute(sql, parameters)


class TransactionConnection(psycopg.Connection[Any], FlushingConnection):
    """A connection that sends BEGIN, and the statements whose answers nobody reads, with the next message.

    Values: ``starts_transactions`` is the opposite of the ``autocommit`` that the caller set. For psycopg, the
    connection is always in autocommit mode, in which it sends no BEGIN of its own: it waits for the answer to that
    one. ``isolation_level`` and ``read_only`` are what its BEGIN asks for. ``unsent`` holds the statements of the open
    transaction that wait for the next one (``NO_ANSWER``). ``read_ends`` is true from the COMMIT of a read-only
    transaction, which nobody waits for because nothing depends on its answer, until ``finish_read`` takes that answer
    before the next message. ``flush_log`` is that of ``postgres_engine``, and ``reads_unflushed`` is true from a statement
    until the next ``flush_log``.

    Purpose: ``postgres_engine`` connects with this class and sends each statement with ``send``. A statement that goes
    to a cursor directly begins no transaction.
    """

    flush_log: str | None = None
    isolation_level: IsolationLevel | None = None
    read_only: bool | None = None

    def __init__(self, pgconn: PGconn, row_factory: RowFactory[Any] = tuple_row) -> None:
        super().__init__(pgconn, row_factory)
        self.starts_transactions = True
        self.unsent: list[Statement] = []
        self.read_ends = False
        self.reads_unflushed = False

    @property
    def autocommit(self) -> bool:
        return not self.starts_transactions

    @autocommit.setter
    def autocommit(self, value: bool) -> None:
        if self.unsent or not (self.read_ends or self.info.transaction_status == TransactionStatus.IDLE):
            raise psycopg.ProgrammingError("autocommit cannot change inside a transaction")
        self.starts_transactions = not value

    def commit(self) -> None:
        if self.info.transaction_status == TransactionStatus.INERROR:
            # The server would roll back and report no error. The caller can have taken the error of an unsent
            # statement for that of a later one, and gone on.
            raise psycopg.errors.InFailedSqlTransaction("a statement of the transaction failed")
        if self.flush_log is not None:
            if self.unsent or self.info.transaction_status != TransactionStatus.IDLE:
                with self.pipeline():
                    self.send_owed()
                    self.send_commit()
        elif self.read_only and self.info.transaction_status == TransactionStatus.INTRANS:
            self.pgconn.send_query(b"COMMIT")
            self.pgconn.flush()
            self.read_ends = True
        elif self.unsent:
            # The server skips the rest of a pipeline after an error, so it cannot commit without one of them.
            with self.pipeline():
                self.send_owed()
                self.send_commit()
        else:
            super().commit()

    def rollback(self) -> None:
        self.unsent.clear()
        if not self.read_ends:
            super().rollback()

    def check(self) -> None:
        """Raise an error when the connection ended. Its end arrives on the socket, so only a connection with something
        to read is asked for an answer."""
        self.finish_read()
        arrivals = select.poll()
        arrivals.register(self.fileno(), select.POLLIN)
        if arrivals.poll(0):
            psycopg.Cursor(self).execute("SELECT 1")

    def finish_read(self) -> None:
        """Take the answer to the COMMIT of the last read. An error says that the connection ended."""
        if self.read_ends:
            self.read_ends = False
            self.wait(generators.fetch_many(self.pgconn))

    def send_commit(self) -> None:
        """Send COMMIT, and then ``flush_log``, which has a transaction of its own, in the open pipeline."""
        psycopg.Cursor(self).execute("COMMIT")
        self.send_flush()

    def send_flush(self) -> None:
        if self.flush_log is not None:
            psycopg.Cursor(self).execute(self.flush_log)
            self.reads_unflushed = False

    def send(self, cursor: psycopg.Cursor[Any], statement: Statement, flush: str | None = None) -> None:
        """Run ``statement`` with ``cursor``, after what the connection owes the server, in one message. Outside a
        transaction, ``flush`` sends ``flush_log`` in that message too: "with" in the transaction of a read, which began
        before it, and "after" in a transaction of its own, which waits for the commit of a write."""
        if statement[0].startswith("ROLLBACK TO SAVEPOINT"):
            # The statement of a savepoint sends the earlier ones, so these belong to what is rolled back.
            self.unsent.clear()
        self.finish_read()
        self.reads_unflushed = self.flush_log is not None
        if flush is not None and not self.starts_transactions:
            self.send_flushed(cursor, statement, after=flush == "after")
        elif not self.unsent and not self.begin_is_due:
            execute(cursor, statement)
        elif isinstance(cursor, psycopg.ServerCursor):
            # A cursor of the server, for a long read, cannot be in a pipeline.
            with self.pipeline():
                self.send_owed()
            execute(cursor, statement)
        else:
            # A pipeline sends its messages without a wait between them, and has all the answers when it ends.
            with self.pipeline():
                self.send_owed()
                execute(cursor, statement)

    def send_flushed(self, cursor: psycopg.Cursor[Any], statement: Statement, *, after: bool) -> None:
        try:
            with self.pipeline():
                if after:
                    psycopg.Cursor(self).execute("BEGIN")
                execute(cursor, statement)
                if after:
                    self.send_commit()
                else:
                    self.send_flush()
        except psycopg.Error:
            self.reads_unflushed = True
            if not self.closed:
                super().rollback()
            raise

    @property
    def begin_is_due(self) -> bool:
        return self.starts_transactions and self.info.transaction_status == TransactionStatus.IDLE

    def send_owed(self) -> None:
        """Send BEGIN, when the transaction needs one, and then ``unsent``, in the open pipeline."""
        if self.begin_is_due:
            level = self.isolation_level
            name = "" if level is None else f" ISOLATION LEVEL {level.name.replace('_', ' ')}"
            psycopg.Cursor(self).execute(f"BEGIN{name}{' READ ONLY' if self.read_only else ''}")
        unsent, self.unsent = self.unsent, []
        for statement in unsent:
            execute(psycopg.Cursor(self), statement)


__all__ = ["TransactionConnection"]
