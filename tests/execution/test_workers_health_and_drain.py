"""Tests for QueueWorker health reporting and bounded graceful drain."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.core.http.web import service_application
from reef.execution.workers import QueueWorker, ServiceWorkers
from reef.storage.coordination.work_queue import JsonValue, NewWork, WorkItem
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


class _NoopQueueWorker(QueueWorker):
    def __init__(self, queue: SQLWorkQueue, *, worker_id: str = "w1", slots: int = 1, poll_seconds: float = 0.02):
        super().__init__(
            queue, "evaluations", ("rollout",), worker_id=worker_id, poll_seconds=poll_seconds, slots=slots
        )
        self.started_item = threading.Event()
        self.release_item = threading.Event()
        self.finished_items: list[str] = []

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        self.started_item.set()
        self.release_item.wait(timeout=5.0)
        self.finished_items.append(item.id)
        return {"ok": True}


class _DeadThread:
    def is_alive(self) -> bool:
        return False

    def join(self, timeout: float | None = None) -> None:
        return None


def _make_worker(tmp_path, *, slots: int = 1) -> _NoopQueueWorker:
    database = SQLiteCoordinationDatabase(tmp_path / f"work-{time.monotonic_ns()}.sqlite3")
    queue = SQLWorkQueue(database, max_attempts={"evaluations": 2})
    return _NoopQueueWorker(queue, slots=slots)


def test_worker_health_tracks_poll_lease_and_thread_liveness(tmp_path) -> None:
    worker = _make_worker(tmp_path)
    assert worker.is_healthy()
    assert worker.health_snapshot()["started"] is False

    worker.queue.append(NewWork("evaluations", "item-1", "scenario-1", "rollout", {"task": "t1"}))
    worker.release_item.set()
    assert worker.run_once() is True
    assert worker.last_poll_at is not None
    assert worker.last_lease_at is not None

    worker.thread = _DeadThread()  # type: ignore[assignment]
    assert worker.is_healthy() is False
    snapshot = worker.health_snapshot()
    assert snapshot["alive"] is False
    assert snapshot["healthy"] is False

    # Stopping clears the unhealthy signal so shutdown probes do not flap.
    worker.begin_stop()
    assert worker.is_healthy() is True

    # Stale poll age is flagged while running.
    worker2 = _make_worker(tmp_path)
    worker2.start()
    try:
        assert worker2.is_healthy(max_poll_age_seconds=5.0) is True
        worker2.last_poll_at = time.monotonic() - 10.0
        assert worker2.is_healthy(max_poll_age_seconds=1.0) is False
    finally:
        worker2.stop()


def test_graceful_drain_waits_within_deadline_and_validates_argument(tmp_path) -> None:
    worker = _make_worker(tmp_path, slots=2)
    worker.queue.append(NewWork("evaluations", "item-1", "scenario-1", "rollout", {"task": "t1"}))
    group = ServiceWorkers()
    group.add(worker)

    with pytest.raises(ValueError):
        worker.drain(-1.0)
    with pytest.raises(ValueError):
        worker.drain(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        group.stop(grace_seconds=float("nan"))

    assert worker.run_once() is True
    assert worker.started_item.wait(timeout=2.0)

    def release_soon() -> None:
        time.sleep(0.05)
        worker.release_item.set()

    releaser = threading.Thread(target=release_soon, daemon=True)
    releaser.start()
    group.stop(grace_seconds=2.0)
    releaser.join(timeout=2.0)
    assert len(worker.finished_items) == 1
    assert worker.item_threads == []


def test_service_application_healthz_reflects_worker_health(tmp_path) -> None:
    worker = _make_worker(tmp_path)
    group = ServiceWorkers()
    group.add(worker)
    app = service_application(None, health_check=group.health)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/healthz")
            assert resp.status == 200
            data = await resp.json()
            assert data["ok"] is True

            worker.thread = _DeadThread()  # type: ignore[assignment]
            resp = await client.get("/healthz")
            assert resp.status == 503
            data = await resp.json()
            assert data["ok"] is False
            assert data["workers"][0]["healthy"] is False

    asyncio.run(run())
