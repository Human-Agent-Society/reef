"""Connection setup shared by the SQL stores: SQLite's WAL mode, PostgreSQL URLs and schema names, and the range of
the strings that start with a prefix."""

from __future__ import annotations

import hashlib
import re
import time

from sqlalchemy import ColumnElement, and_
from sqlalchemy.engine import URL, Connection, make_url
from sqlalchemy.exc import ArgumentError, OperationalError
from sqlalchemy.sql.expression import UnaryExpression
from sqlalchemy.sql.operators import custom_op

from reef.protocol.base import ReefError

#: Keep each service's existing peak of 5 pooled and 10 overflow connections. Open lazily and reuse all 15
#: instead of disconnecting every checkout beyond the fifth during bursts.
POSTGRES_POOL_SIZE = 15


def sqlite_filter(column: ColumnElement[str]) -> ColumnElement[str]:
    """A text condition SQLite checks after the index lookup. Unary + disqualifies this column as an index key.

    Use only when comparing stored text to text. Removing the column's affinity then changes no comparison.
    """
    return UnaryExpression(column, operator=custom_op("+"), type_=column.type)


def optimize_sqlite(connection: Connection) -> None:
    """Refresh missing or stale planner statistics on a long-lived writer, including tables read by other connections."""
    if (connection.dialect.server_version_info or ()) >= (3, 46):
        # Explicit masks replace the defaults. Include 0x10 to bound ANALYZE and 0x10000 for unread tables.
        connection.exec_driver_sql("PRAGMA optimize = 0x10012")
        return
    # Older SQLite only optimizes tables already read on this connection. Sample main directly on startup.
    previous = connection.exec_driver_sql("PRAGMA analysis_limit").scalar_one()
    limit = min(previous or 1000, 1000)
    connection.exec_driver_sql(f"PRAGMA analysis_limit = {limit}")
    try:
        connection.exec_driver_sql("ANALYZE main")
    finally:
        connection.exec_driver_sql(f"PRAGMA analysis_limit = {previous}")


def prefix_upper_bound(prefix: str) -> str | None:
    """The least string that is greater than every string that starts with ``prefix``, in code point order; None when
    no string is (``prefix`` is empty or has only U+10FFFF, the largest code point).

    Code point order is the byte order of UTF-8: the order of SQLite's BINARY collation and of PostgreSQL's "C"
    collation.
    """
    kept = prefix.rstrip(chr(0x10FFFF))
    if not kept:
        return None
    following = ord(kept[-1]) + 1
    # The surrogates U+D800 to U+DFFF are not characters: the code point after U+D7FF is U+E000.
    return kept[:-1] + chr(0xE000 if following == 0xD800 else following)


def prefix_range(column: ColumnElement[str], prefix: str) -> ColumnElement[bool]:
    """The condition that ``column``, a string in code point order (SQLite's BINARY collation, PostgreSQL's "C"
    collation), starts with ``prefix``: it is from ``prefix`` to ``prefix_upper_bound(prefix)``. An index of the
    column in that order finds the rows of the range."""
    upper = prefix_upper_bound(prefix)
    if upper is None:
        return column >= prefix
    return and_(column >= prefix, column < upper)


def enable_wal(connection: Connection, database: str, *, timeout_seconds: float, retry_seconds: float) -> None:
    """Switch the SQLite ``database`` of ``connection`` to WAL, waiting out a concurrent opener.

    SQLite takes an exclusive lock to change the journal mode and answers
    SQLITE_BUSY immediately instead of running the busy handler, so the
    connection timeout does not cover this statement. Openers that race to
    upgrade a database still in rollback mode therefore have to retry: the
    first one converts it and the rest read back ``wal`` on a later attempt.
    A database already in WAL answers on the first try, so the steady state
    costs nothing. Raise ``ReefError`` when the switch does not happen within ``timeout_seconds``.
    """
    deadline = time.monotonic() + timeout_seconds
    observed = None
    while True:
        # A contended switch shows up either way: as SQLITE_BUSY, or as the
        # unchanged mode read back, which SQLite returns instead of raising.
        try:
            row = connection.exec_driver_sql("PRAGMA journal_mode = WAL").fetchone()
        except OperationalError as exc:
            if "locked" not in str(exc.orig) and "busy" not in str(exc.orig):
                raise
        else:
            observed = None if row is None else str(row[0]).lower()
            if observed == "wal":
                return
        if time.monotonic() >= deadline:
            raise ReefError(
                f"could not switch {database} to WAL within {timeout_seconds:g}s; "
                f"another connection held the database (journal mode is {observed or 'unknown'})"
            )
        time.sleep(retry_seconds)


def configure_sqlite_wal(
    connection: Connection, database: str, *, timeout_seconds: float, retry_seconds: float
) -> None:
    """Enable WAL mode and low-latency SQLite pragmas on ``connection``. ``synchronous`` stays ``FULL``: with
    ``NORMAL``, WAL can lose a committed transaction to an OS crash or a power loss, and the stores promise durable
    writes."""
    enable_wal(connection, database, timeout_seconds=timeout_seconds, retry_seconds=retry_seconds)
    for pragma in (
        "PRAGMA synchronous = FULL",
        "PRAGMA busy_timeout = 30000",
        "PRAGMA temp_store = MEMORY",
        "PRAGMA cache_size = -16384",
        "PRAGMA mmap_size = 67108864",
    ):
        connection.exec_driver_sql(pragma)


#: The libpq parameters that end a connection to a server that stopped answering, as when the server restarts. Without
#: them, a call waits for its answer forever and holds what its thread holds. A connect waits up to 10 s. A connection
#: that waits for an answer sends a keepalive after 30 s idle, and fails after 3 probes 10 s apart. Data that the server
#: does not acknowledge in 60 s fails the connection. A URL that sets a parameter keeps its value.
DEAD_SERVER_PARAMETERS = {
    "connect_timeout": "10",
    "keepalives": "1",
    "keepalives_idle": "30",
    "keepalives_interval": "10",
    "keepalives_count": "3",
    "tcp_user_timeout": "60000",
}


def postgres_url(database_url: str, setting: str = "record_database_url") -> URL:
    """Validate a PostgreSQL URL and select psycopg 3 without exposing credentials. The URL gets each
    ``DEAD_SERVER_PARAMETERS`` value that it does not set. An invalid URL raises ``ValueError``, which names
    ``setting`` and not the URL."""
    try:
        url = make_url(database_url)
        if url.drivername not in {"postgres", "postgresql", "postgresql+psycopg"}:
            raise ValueError
        # Force validation here; malformed ports otherwise fail during engine setup.
        if url.port is not None and not 0 < url.port < 65536:
            raise ValueError
    except (TypeError, ValueError, AttributeError, ArgumentError):
        raise ValueError(f"{setting} must be a PostgreSQL URL using psycopg 3") from None
    defaults = {name: value for name, value in DEAD_SERVER_PARAMETERS.items() if name not in url.query}
    return url.set(drivername="postgresql+psycopg").update_query_dict(defaults)


def validate_postgres_schema(schema: str, setting: str = "record_database_schema") -> None:
    """Require a dedicated, portable SQL schema name for deployment isolation. An invalid name raises ``ValueError``,
    which names ``setting``."""
    if not isinstance(schema, str) or re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema) is None:
        raise ValueError(f"{setting} must be a lowercase SQL identifier of at most 63 characters")
    if schema == "public" or schema == "information_schema" or schema.startswith("pg_"):
        raise ValueError(f"{setting} must be a dedicated Reef schema")


def advisory_lock_namespace_of(schema: str, advisory_lock_namespace: str | None) -> str:
    """The namespace of a store's advisory lock keys: ``advisory_lock_namespace``, or ``schema`` when it is None. An
    empty name raises ``ValueError``.

    An advisory lock belongs to the whole database, not to a schema. Every process that shares ``schema`` must use the
    same namespace. Otherwise their locks do not exclude each other."""
    if advisory_lock_namespace is None:
        return schema
    if not isinstance(advisory_lock_namespace, str) or not advisory_lock_namespace.strip():
        raise ValueError("advisory_lock_namespace must be a non-empty string")
    return advisory_lock_namespace


def advisory_lock_key(prefix: str, *parts: str, namespace: str) -> int:
    """The signed 64-bit key of the PostgreSQL advisory lock ``prefix`` of ``parts`` in ``namespace``."""
    name = ":".join((prefix, namespace, *parts))
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big", signed=True)
