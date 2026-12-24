"""Real Data Service business resources and role credentials for HTTP contract tests."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from pathlib import Path

from aiohttp.test_utils import TestServer
from sqlalchemy import update

from reef.core.http.web import service_application
from reef.core.work.queue import WorkItem
from reef.data.client import RemoteWorkQueue
from reef.data.routes import register_internal_routes
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

TOKENS = {
    role: f"{role}-secret" for role in ("control", "training", "samples", "evaluation", "inference", "data", "harness")
}
DEPLOYMENT = "queue-test"


@asynccontextmanager
async def queue_server(
    path: Path, *, port: int = 0, lease_seconds: float = 60
) -> AsyncIterator[tuple[TestServer, SQLWorkQueue]]:
    """Serve business resources over a file-backed SQLite store; close server and store on exit."""
    with closing(SQLiteCoordinationDatabase(path)) as database:
        queue = SQLWorkQueue(database, lease_seconds=lease_seconds, max_attempts={"jobs": 3})
        app = service_application("public-secret")
        register_internal_routes(app, queue, deployment=DEPLOYMENT, tokens=TOKENS)
        async with TestServer(app, port=port) as server:
            yield server, queue


def remote(server: TestServer, role: str, **options) -> RemoteWorkQueue:
    """A synchronous client authorized as one service; its caller closes it."""
    return RemoteWorkQueue(str(server.make_url("")), token=TOKENS[role], deployment=DEPLOYMENT, **options)


def headers(role: str = "control", key: str = "request-1") -> dict[str, str]:
    """Deployment, role and idempotency headers for one raw HTTP request."""
    return {
        "Authorization": f"Bearer {TOKENS[role]}",
        "X-Reef-Deployment": DEPLOYMENT,
        "Idempotency-Key": key,
    }


def expire_lease(local: SQLWorkQueue, item: WorkItem) -> WorkItem:
    """``item`` as the queue keeps it once its lease ended a second ago. So the test needs no short lease, which a
    slow machine loses before the test means it to."""
    expired = replace(item, lease_expires_at=time.time() - 1)
    # No operation shortens a lease, so the row is written directly.
    with local.database.connection(write=True) as connection:
        connection.execute(
            update(local.table)
            .where(local.table.c.queue == item.queue, local.table.c.item_id == item.id)
            .values(lease_expires_at=expired.lease_expires_at)
        )
    return expired
