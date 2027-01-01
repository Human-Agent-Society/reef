"""The coordination store of a deployment in a SQL database (``open_coordination``): the SQL implementation of
``reef.storage.coordination.store``."""

from __future__ import annotations

from pathlib import Path

from reef.storage.coordination.store import Coordination
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import (
    CoordinationDatabase,
    PostgresCoordinationDatabase,
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


def open_coordination_database(
    backend: str,
    *,
    directory: Path | None,
    database_url: str | None = None,
    schema: str | None = None,
    advisory_lock_namespace: str | None = None,
) -> CoordinationDatabase:
    """The coordination database of a deployment: ``sqlite`` in ``directory`` (in memory when it is None), or
    ``postgres`` at ``database_url`` in ``schema``, with the advisory lock keys of ``advisory_lock_namespace``."""
    if backend == "sqlite":
        return SQLiteCoordinationDatabase(directory)
    if backend == "postgres":
        if not database_url:
            raise ValueError("the postgres coordination database needs a database URL")
        return PostgresCoordinationDatabase(
            database_url, schema=schema or "reef_coordination", advisory_lock_namespace=advisory_lock_namespace
        )
    raise ValueError(f"coordination backend must be sqlite or postgres, not {backend!r}")


def open_coordination(
    backend: str,
    *,
    agent_record_dir: str,
    record_database_url: str | None,
    record_database_schema: str = "reef_records",
    lease_seconds: float = 60.0,
    default_attempts: int = 3,
    advisory_lock_namespace: str | None = None,
) -> Coordination:
    """The coordination store of a deployment on ``backend``: ``postgres`` uses ``record_database_url`` with the
    schema ``<record_database_schema>_coordination``, so that deployments with their own record schemas keep their
    own coordination tables, and the advisory lock keys of ``<advisory_lock_namespace>_coordination`` when a namespace
    is given; ``sqlite`` uses a SQLite file in ``<agent_record_dir>/coordination``. A worker takes
    one item at most ``default_attempts`` times. Raise ``ValueError`` for another backend."""
    if backend not in ("sqlite", "postgres"):
        raise ValueError(f"the coordination backend is sqlite or postgres, not {backend!r}")
    if backend == "postgres":
        database = open_coordination_database(
            "postgres",
            directory=None,
            database_url=record_database_url,
            schema=f"{record_database_schema}_coordination",
            advisory_lock_namespace=(
                None if advisory_lock_namespace is None else f"{advisory_lock_namespace}_coordination"
            ),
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
    queue = SQLWorkQueue(database, lease_seconds=lease_seconds, default_attempts=default_attempts)
    serving = SQLServedModels(queue, lease)
    return Coordination(
        database,
        queue,
        serving,
        lease,
        serving_requests=serving,
    )


__all__ = ["coordination_on", "open_coordination", "open_coordination_database"]
