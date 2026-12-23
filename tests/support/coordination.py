"""A coordination store in memory, for a test that runs every service in its own process."""

from __future__ import annotations

from reef.storage.coordination.store import Coordination
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.store import coordination_on


def memory_coordination(*, lease_seconds: float = 60.0) -> Coordination:
    """A coordination store in an in-memory SQLite database of this process, which keeps no state across
    restarts. ``lease_seconds`` is the lease of
    a work item."""
    return coordination_on(SQLiteCoordinationDatabase(None), lease_seconds=lease_seconds)
