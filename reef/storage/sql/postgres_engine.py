"""The PostgreSQL connection pools of the stores, which spend no network round trip on anything but the statements.

With SQLAlchemy and psycopg alone, a transaction of one statement takes four round trips: a check of the connection,
BEGIN, the statement and COMMIT. Here the check looks at the socket, BEGIN goes in one message with the first statement,
and a write whose answer nobody reads goes with the statement after it, or with COMMIT (``NO_ANSWER``).
"""

from __future__ import annotations

from abc import ABC
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, Dialect, Engine
from sqlalchemy.engine.interfaces import ExecutionContext
from sqlalchemy.exc import DisconnectionError

from reef.storage.sql.setup import POSTGRES_POOL_SIZE

#: The execution option of a statement in a transaction whose answer, its row count included, nobody reads. PostgreSQL gets
#: it with the next statement or with COMMIT, which then also raises its error. So in a savepoint whose error the caller handles, a statement with an answer must come last.
#: SQLite runs it at once.
NO_ANSWER = {"no_answer": True}

#: The execution option of a write outside a transaction, for an engine with ``flush_log``: that statement follows the commit
#: of the write in the same message. The option ``flush="with"`` is for a read, whose commit needs no message of its own.
FLUSH_AFTER = {"flush": "after"}


class FlushingConnection(ABC):
    """What a user of an engine with ``flush_log`` can see of its connections. ``reads_unflushed`` is true from a statement
    until the next ``flush_log``."""

    reads_unflushed: bool


def postgres_engine(url: URL, *, flush_log: str | None = None) -> Engine:
    """A pool of ``POSTGRES_POOL_SIZE`` connections to the database at ``url``, a ``postgres_url``.

    A connection whose server went is replaced when it is borrowed. The end of a connection arrives on its socket: from the
    server when it stops, and from the keepalive of the system (``DEAD_SERVER_PARAMETERS``) when the server's host is gone.
    So only a connection with something to read is asked whether it works. ``ModuleNotFoundError`` without the driver.

    ``flush_log`` is a statement that waits until what the connection read and committed is on disk, for a database in
    which a change can be seen earlier. Each COMMIT takes it along, and a statement with ``FLUSH_AFTER``.
    ``FlushingConnection.reads_unflushed`` says whether something was read since.
    """
    engine = create_engine(url, hide_parameters=True, pool_size=POSTGRES_POOL_SIZE, max_overflow=0)
    # The driver is an optional dependency.
    from psycopg import Cursor

    from reef.storage.sql.postgres_connection import TransactionConnection

    @event.listens_for(engine, "do_connect")
    def connect(
        dialect: Dialect, record: object, arguments: tuple[Any, ...], options: dict[str, Any]
    ) -> TransactionConnection:
        connection = TransactionConnection.connect(*arguments, autocommit=True, **options)
        connection.flush_log = flush_log
        return connection

    @event.listens_for(engine, "checkout")
    def check(connection: TransactionConnection, record: object, borrowed: object) -> None:
        try:
            connection.check()
        except TransactionConnection.Error as error:
            raise DisconnectionError("the server closed the connection") from error

    def send(cursor: Cursor[Any], statement: str, parameters: object, context: ExecutionContext, many: bool) -> bool:
        connection = cursor.connection
        if not isinstance(connection, TransactionConnection):
            return False
        if context.execution_options.get("no_answer") and connection.starts_transactions:
            connection.unsent.append((statement, parameters, many))
        else:
            flush = context.execution_options.get("flush") if flush_log else None
            connection.send(cursor, (statement, parameters, many), flush)
        return True

    @event.listens_for(engine, "do_execute")
    def execute(cursor: Cursor[Any], statement: str, parameters: object, context: ExecutionContext) -> bool:
        return send(cursor, statement, parameters, context, many=False)

    @event.listens_for(engine, "do_executemany")
    def executemany(cursor: Cursor[Any], statement: str, parameters: object, context: ExecutionContext) -> bool:
        return send(cursor, statement, parameters, context, many=True)

    return engine


__all__ = ["FLUSH_AFTER", "NO_ANSWER", "FlushingConnection", "postgres_engine"]
