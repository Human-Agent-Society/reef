"""The idempotency keys of data transfers (RFC #2674): the queue that runs a transfer keeps its key."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from reef.control.data_access import DataAccess
from reef.control.operations.data_transfer import start_transfer
from reef.core.errors import RequestStatusError
from reef.core.work.data import DATA_QUEUE
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase, SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.queue_transport import queue_server, remote

IMPORT = {"uri": "s3://bucket/tasks", "metadata": {"kind": "task"}}
OTHER_IMPORT = {"uri": "s3://bucket/other", "metadata": {"kind": "task"}}


def start_import(queue: WorkQueue, body: dict[str, object] = IMPORT) -> dict[str, object]:
    return start_transfer(DataAccess(None, queue, None), "acme", "imports", body, key="nightly")


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_key_returns_the_first_import_after_a_restart_and_from_concurrent_requests(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    def opened() -> PostgresCoordinationDatabase | SQLiteCoordinationDatabase:
        if backend == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            return PostgresCoordinationDatabase(url, schema=schema)
        return SQLiteCoordinationDatabase(tmp_path / "queue")

    with closing(opened()) as database, ThreadPoolExecutor(4) as pool:
        queue = SQLWorkQueue(database)
        first, *repeats = pool.map(lambda _: start_import(queue), range(4))
        assert repeats == [first] * 3
    with closing(opened()) as database:
        queue = SQLWorkQueue(database)
        assert start_import(queue) == first
        with pytest.raises(RequestStatusError) as refused:
            start_import(queue, OTHER_IMPORT)
        assert (refused.value.status, refused.value.code) == (409, "idempotency_conflict")
        assert [item.id for item in queue.items(DATA_QUEUE)] == [first["id"]]


def test_a_remote_queue_keeps_the_key(tmp_path: Path) -> None:
    async def run() -> None:
        async with queue_server(tmp_path) as (server, _):
            with closing(remote(server, "control")) as queue:
                first = await asyncio.to_thread(start_import, queue)
                assert await asyncio.to_thread(start_import, queue) == first
                with pytest.raises(RequestStatusError, match="already started another import"):
                    await asyncio.to_thread(start_import, queue, OTHER_IMPORT)

    asyncio.run(run())
