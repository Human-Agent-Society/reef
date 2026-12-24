"""Tests for QueueWorker health reporting and bounded graceful drain."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.core.http.web import service_application
from reef.core.work.queue import NewWork, WorkItem
from reef.execution.workers import QueueWorker, ServiceWorkers
from reef.protocol.base import JsonValue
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


class _LiveThread:
    def is_alive(self) -> bool:
        return True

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

    # Stale poll age is flagged while running (use a stub live thread to avoid poll-loop races).
    worker2 = _make_worker(tmp_path)
    worker2.thread = _LiveThread()  # type: ignore[assignment]
    worker2.last_poll_at = time.monotonic()
    assert worker2.is_healthy(max_poll_age_seconds=5.0) is True
    worker2.last_poll_at = time.monotonic() - 10.0
    assert worker2.is_healthy(max_poll_age_seconds=1.0) is False
    # Busy single-slot work is excluded from stale-poll detection.
    worker2._active_items = worker2.slots
    assert worker2.is_healthy(max_poll_age_seconds=1.0) is True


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


def test_drain_calls_begin_stop_and_retains_timed_out_workers(tmp_path) -> None:
    class _TrackingWorker(_NoopQueueWorker):
        def __init__(self, queue: SQLWorkQueue):
            super().__init__(queue, slots=2)
            self.begin_stop_calls = 0

        def begin_stop(self) -> None:
            self.begin_stop_calls += 1
            super().begin_stop()

    worker = _TrackingWorker(
        SQLWorkQueue(
            SQLiteCoordinationDatabase(tmp_path / f"work-{time.monotonic_ns()}.sqlite3"),
            max_attempts={"evaluations": 2},
        )
    )
    worker.queue.append(NewWork("evaluations", "item-1", "scenario-1", "rollout", {"task": "t1"}))
    group = ServiceWorkers()
    group.add(worker)

    # Direct drain() invokes begin_stop() before waiting.
    assert worker.drain(0.1) is True
    assert worker.begin_stop_calls == 1

    # Reset and run a blocked item so drain times out.
    worker.stopped.clear()
    assert worker.run_once() is True
    assert worker.started_item.wait(timeout=2.0)

    with pytest.raises(TimeoutError, match="did not drain"):
        group.stop(grace_seconds=0.05)
    assert worker in group.workers

    # Unblocking lets a subsequent stop() finish cleanup and empty the group.
    worker.release_item.set()
    group.stop()
    assert group.workers == []
    assert worker.item_threads == []


def test_drain_error_retains_worker_for_cleanup(tmp_path, monkeypatch) -> None:
    worker = _make_worker(tmp_path)
    group = ServiceWorkers()
    group.add(worker)

    def fail_drain(grace_seconds: float) -> bool:
        raise RuntimeError("drain boom")

    monkeypatch.setattr(worker, "drain", fail_drain)
    with pytest.raises(RuntimeError, match="drain boom"):
        group.stop(grace_seconds=0.1)
    assert worker in group.workers

    monkeypatch.undo()
    group.stop()
    assert group.workers == []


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


def test_queue_worker_clears_finished_threads_and_signals_slot_freed(tmp_path) -> None:
    worker = _make_worker(tmp_path, slots=1)
    worker.queue.append(NewWork("evaluations", "item-1", "scenario-1", "rollout", {"task": "t1"}))
    worker.release_item.set()
    assert worker.run_once() is True
    wait_deadline = time.monotonic() + 2.0
    while worker.finished_items != ["item-1"] and time.monotonic() < wait_deadline:
        time.sleep(0.01)
    assert worker.slot_freed.wait(timeout=2.0)
    assert worker.item_threads == []

    worker.slot_freed.clear()
    worker.begin_stop()
    assert worker.slot_freed.is_set()
