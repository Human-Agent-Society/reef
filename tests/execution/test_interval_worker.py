"""An IntervalWorker runs its rounds on one thread until it stops, and a round that raises does not end it."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, wait

import pytest

from reef.execution.workers import IntervalWorker


class CountingWorker(IntervalWorker):
    """Counts its rounds; the first round raises, and each round sets ``ran``."""

    def __init__(self, interval_seconds: float) -> None:
        super().__init__(thread_name="test-rounds", interval_seconds=interval_seconds, round_error="the round failed")
        self.rounds = 0
        self.ran = threading.Event()

    def run_round(self) -> None:
        self.rounds += 1
        self.ran.set()
        if self.rounds == 1:
            raise RuntimeError("first round")


def test_a_failed_round_is_logged_and_wake_runs_the_next_round_at_once(caplog: pytest.LogCaptureFixture) -> None:
    worker = CountingWorker(interval_seconds=60.0)
    with caplog.at_level(logging.ERROR, logger=__name__):
        worker.start()
        try:
            assert worker.ran.wait(5.0)
            worker.ran.clear()
            # The interval is a minute: only wake starts the second round within the wait.
            worker.wake()
            assert worker.ran.wait(5.0)
        finally:
            worker.stop()
    assert worker.rounds == 2 and worker.thread is None
    assert [record.getMessage() for record in caplog.records if record.name == __name__] == ["the round failed"]


def test_the_interval_is_positive() -> None:
    with pytest.raises(ValueError, match="interval_seconds is positive"):
        CountingWorker(interval_seconds=0)


def test_a_restart_waits_its_interval_after_the_first_round() -> None:
    worker = CountingWorker(interval_seconds=60.0)
    worker.start()
    assert worker.ran.wait(5.0)
    # begin_stop ends the thread; the later stop leaves a wake that no thread takes.
    worker.begin_stop()
    worker.stop()
    worker.ran.clear()
    worker.start()
    try:
        assert worker.ran.wait(5.0)
        worker.ran.clear()
        assert not worker.ran.wait(0.2)
    finally:
        worker.stop()
    assert worker.rounds == 2


class BlockedWorker(IntervalWorker):
    """Each round sets ``running`` and then waits for ``release``."""

    def __init__(self) -> None:
        super().__init__(thread_name="test-blocked", interval_seconds=60.0, round_error="the round failed")
        self.running = threading.Event()
        self.release = threading.Event()

    def run_round(self) -> None:
        self.running.set()
        self.release.wait(10.0)


def test_a_drain_waits_a_limited_time_for_the_round_and_can_repeat() -> None:
    worker = BlockedWorker()
    assert worker.drain(0) is True  # It never started, so no round runs.
    worker.start()
    try:
        assert worker.running.wait(5.0)
        assert worker.drain(0) is False
        assert worker.drain(0.02) is False
        worker.release.set()
        assert worker.drain(5.0) is True
        assert worker.thread is None
        assert worker.drain(0) is True
    finally:
        worker.release.set()
        worker.stop()


def test_a_stop_during_a_drain_on_another_thread_waits_for_the_round() -> None:
    worker = BlockedWorker()
    worker.start()
    assert worker.running.wait(5.0)
    with ThreadPoolExecutor(2) as threads:
        drain = threads.submit(worker.drain, 10.0)
        stop = threads.submit(worker.stop)
        try:
            assert wait([drain, stop], timeout=0.1).done == set()
        finally:
            worker.release.set()
        assert drain.result(timeout=5.0) is True
        stop.result(timeout=5.0)
    assert worker.thread is None
