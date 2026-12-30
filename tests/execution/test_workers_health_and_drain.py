"""Tests for QueueWorker health reporting and bounded graceful drain."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.polling import wait_until

from reef.core.http.web import service_application
from reef.core.work.queue import NewWork, WorkItem
from reef.execution.workers import IntervalWorker, QueueWorker, ServiceWorker, ServiceWorkers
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


class SlotEvent(threading.Event):
    """The event of a freed slot; ``waited`` is set when the worker begins to wait for it."""

    def __init__(self) -> None:
        super().__init__()
        self.waited = threading.Event()

    def wait(self, timeout: float | None = None) -> bool:
        self.waited.set()
        return super().wait(timeout)


@contextmanager
def worker_with_busy_slots(tmp_path, *, items: int) -> Iterator[_NoopQueueWorker]:
    """A running worker that waits for one of its two busy slots, and looks at the queue by itself only every minute."""
    worker = _make_worker(tmp_path, slots=2)
    worker.poll_seconds = 60.0
    worker.slot_freed = SlotEvent()
    for number in range(items):
        worker.queue.append(NewWork("evaluations", f"item-{number}", "scenario-1", "rollout", {}))
    try:
        # Both items run before the thread starts, so its first look finds each slot busy.
        assert worker.run_once() and worker.run_once()
        wait_until(lambda: len(worker.queue.items("evaluations", states=("running",))) == 2)
        worker.start()
        assert worker.slot_freed.waited.wait(5.0)
        yield worker
    finally:
        worker.release_item.set()
        worker.stop()


@contextmanager
def idle_worker(tmp_path, monkeypatch) -> Iterator[tuple[_NoopQueueWorker, list[int]]]:
    """A running worker that found no item and waits, and looks at the queue by itself only every minute. The list
    gets one entry each time a look found no item and the worker begins to wait: the count that it read before."""
    worker = _make_worker(tmp_path)
    worker.poll_seconds = 60.0
    worker.release_item.set()
    waits: list[int] = []
    wait_for_work = worker.queue.wait_for_work

    def recorded_wait(queue_name: str, seen: int, seconds: float) -> None:
        waits.append(seen)
        wait_for_work(queue_name, seen, seconds)

    monkeypatch.setattr(worker.queue, "wait_for_work", recorded_wait)
    worker.start()
    try:
        wait_until(lambda: len(waits) == 1)
        yield worker, waits
    finally:
        worker.stop()


def test_a_waiting_worker_takes_an_item_that_its_process_adds_at_once(tmp_path, monkeypatch) -> None:
    with idle_worker(tmp_path, monkeypatch) as (worker, waits):
        worker.queue.append(NewWork("evaluations", "item-1", "scenario-1", "rollout", {}))
        wait_until(lambda: worker.finished_items == ["item-1"], timeout_seconds=10.0)
        # The worker looks and waits again after the item, and takes the next one in the same way.
        wait_until(lambda: len(waits) == 2, timeout_seconds=10.0)
        worker.queue.append(NewWork("evaluations", "item-2", "scenario-1", "rollout", {}))
        wait_until(lambda: worker.finished_items == ["item-1", "item-2"], timeout_seconds=10.0)


@pytest.mark.parametrize("stop", ["begin_stop", "stopped.set"])
def test_a_stop_ends_the_wait_of_a_worker_without_an_item(tmp_path, monkeypatch, stop) -> None:
    with idle_worker(tmp_path, monkeypatch) as (worker, _waits):
        polls = worker.thread
        # A subclass can set the event itself, without ``QueueWorker.begin_stop``.
        if stop == "begin_stop":
            worker.begin_stop()
        else:
            worker.stopped.set()
        polls.join(timeout=4.0)
        assert not polls.is_alive()


def test_a_stop_between_two_looks_ends_the_worker_without_a_wait(tmp_path, monkeypatch) -> None:
    worker = _make_worker(tmp_path)
    worker.poll_seconds = 60.0
    read_count = worker.queue.announcements

    def stop_then_read(queue_name: str) -> int:
        worker.stopped.set()
        return read_count(queue_name)

    # The stop comes just before the worker reads the count, so the count already holds the stop's announcement.
    monkeypatch.setattr(worker.queue, "announcements", stop_then_read)
    polls = threading.Thread(target=worker.run, daemon=True)
    polls.start()
    polls.join(timeout=4.0)
    stopped_at_once = not polls.is_alive()
    worker.queue.announce(worker.queue_name)
    polls.join(timeout=4.0)
    assert stopped_at_once


def test_a_worker_takes_the_next_item_as_soon_as_a_slot_is_free(tmp_path) -> None:
    with worker_with_busy_slots(tmp_path, items=3) as worker:
        worker.release_item.set()
        wait_until(lambda: len(worker.finished_items) == 3, timeout_seconds=10.0)


def test_a_stop_ends_the_polls_of_a_worker_whose_slots_are_busy(tmp_path) -> None:
    with worker_with_busy_slots(tmp_path, items=2) as worker:
        polls = worker.thread
        worker.begin_stop()
        polls.join(timeout=4.0)
        assert not polls.is_alive()
        assert worker.finished_items == []


class PlainWorker(ServiceWorker):
    """A direct subclass that keeps the default ``drain``; it records each call in ``calls``."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def start(self) -> None:
        self.calls.append("start")

    def begin_stop(self) -> None:
        self.calls.append("begin_stop")

    def stop(self) -> None:
        self.calls.append("stop")


class BlockedRounds(IntervalWorker):
    """Each round sets ``running``, waits for ``release`` and then adds "round ended" to ``calls``. ``grace_periods``
    holds the seconds that each ``drain`` got."""

    def __init__(self, calls: list[str]) -> None:
        super().__init__(thread_name="test-blocked", interval_seconds=60.0, round_error="the round failed")
        self.calls = calls
        self.grace_periods: list[float] = []
        self.running = threading.Event()
        self.release = threading.Event()

    def run_round(self) -> None:
        self.running.set()
        self.release.wait(10.0)
        self.calls.append("round ended")

    def drain(self, grace_seconds: float) -> bool:
        self.grace_periods.append(grace_seconds)
        return super().drain(grace_seconds)


def test_the_default_drain_begins_to_stop_and_cannot_tell_whether_work_runs() -> None:
    worker = PlainWorker()
    assert worker.drain(5.0) is False
    assert worker.calls == ["begin_stop"]


@pytest.mark.parametrize("grace_seconds", [-1, float("nan"), float("inf"), True, "1"])
def test_a_refused_grace_period_stops_nothing(grace_seconds) -> None:
    worker = PlainWorker()
    group = ServiceWorkers()
    group.add(worker)
    for operation in (worker.drain, group.drain, lambda value: group.stop(grace_seconds=value)):
        with pytest.raises(ValueError, match="grace_seconds"):
            operation(grace_seconds)
    assert worker.calls == [] and group.snapshot() == (worker,)


@pytest.mark.parametrize("slots", [1, 3])
def test_a_group_drains_all_workers_within_one_time_and_keeps_them(tmp_path, slots) -> None:
    items = _make_worker(tmp_path, slots=slots)
    rounds = BlockedRounds([])
    for number in range(slots + 2):
        items.queue.append(NewWork("evaluations", f"item-{number}", "scenario-1", "rollout", {}))
    group = ServiceWorkers()
    group.add(rounds)
    group.add(items)
    group.start()
    try:
        assert rounds.running.wait(5.0)
        wait_until(lambda: len(items.queue.items("evaluations", states=("running", "assigned"))) == slots)
        assert group.drain(0.2) is False
        # The workers share the time: the first one used all of it.
        assert rounds.grace_periods == [0.0]
        items.release_item.set()
        assert items.drain(5.0) is True
        assert group.drain(0) is False
        assert [worker for worker in group.snapshot() if not worker.drain(0)] == [rounds]
        rounds.release.set()
        assert group.drain(5.0) is True
        assert group.snapshot() == (rounds, items)
        # The drain took none of the items that waited.
        assert len(items.queue.items("evaluations", states=("queued",))) == 2
    finally:
        items.release_item.set()
        rounds.release.set()
        group.stop()
    assert group.snapshot() == ()


def test_a_worker_whose_drain_raises_did_not_drain_and_the_others_still_drain(tmp_path, monkeypatch, caplog) -> None:
    items, broken = _make_worker(tmp_path), PlainWorker()
    group = ServiceWorkers()
    group.add(items)
    group.add(broken)
    group.start()

    def fail_drain(grace_seconds: float) -> bool:
        raise RuntimeError("drain boom")

    monkeypatch.setattr(broken, "drain", fail_drain)
    assert group.drain(5.0) is False
    assert items.thread is None
    assert "a service worker could not drain" in caplog.text and "drain boom" in caplog.text
    group.stop()


def test_a_group_stop_raises_the_first_error_and_logs_the_later_one(monkeypatch, caplog) -> None:
    group = ServiceWorkers()
    workers = [PlainWorker(), PlainWorker()]
    for number, worker in enumerate(workers):

        def fail_stop(number: int = number) -> None:
            raise RuntimeError(f"stop {number} failed")

        monkeypatch.setattr(worker, "stop", fail_stop)
        group.add(worker)
    # The worker added last stops first.
    with pytest.raises(RuntimeError, match="stop 1 failed"):
        group.stop()
    assert [str(record.exc_info[1]) for record in caplog.records if record.exc_info] == ["stop 0 failed"]
    assert group.snapshot() == ()


def test_an_empty_group_is_drained() -> None:
    assert ServiceWorkers().drain(0) is True


def test_a_limited_stop_ends_a_round_before_it_stops_the_worker_added_first() -> None:
    # The control lease's publisher relies on this: its stop must not release the lease while a round still runs.
    first = PlainWorker()
    rounds = BlockedRounds(first.calls)
    group = ServiceWorkers()
    group.add(first)
    group.add(rounds)
    group.start()
    assert rounds.running.wait(5.0)
    releaser = threading.Timer(0.2, rounds.release.set)
    releaser.start()
    group.stop(grace_seconds=0.05)
    releaser.join()
    assert first.calls == ["start", "begin_stop", "round ended", "stop"]
    assert group.snapshot() == ()


@pytest.mark.parametrize("grace_seconds", [2 * threading.TIMEOUT_MAX, 10**400])
def test_a_drain_accepts_every_finite_grace_period(grace_seconds) -> None:
    rounds = BlockedRounds([])
    rounds.start()
    assert rounds.running.wait(5.0)
    releaser = threading.Timer(0.05, rounds.release.set)
    releaser.start()
    assert rounds.drain(grace_seconds) is True
    releaser.join()


def test_a_group_drain_still_waits_for_workers_that_a_stop_takes_out_of_the_group() -> None:
    group = ServiceWorkers()

    class StoppedMeanwhile(BlockedRounds):
        """The group is empty once this worker began to stop, as after a stop on another thread."""

        def begin_stop(self) -> None:
            super().begin_stop()
            group.workers = []

    rounds = StoppedMeanwhile([])
    group.add(rounds)
    group.start()
    try:
        assert rounds.running.wait(5.0)
        assert group.drain(0) is False
    finally:
        rounds.release.set()
        rounds.stop()
