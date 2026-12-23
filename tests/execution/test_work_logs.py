"""The log of each attempt of a work item that a worker keeps."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import closing

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError

from reef.core.work.queue import MAX_LOG_LINES, NewWork
from reef.execution import work_logs
from reef.execution.jobs import BackgroundJobRunner, BackgroundJobWorker, SupportsReceipt
from reef.execution.workers import QueueWorker
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

logger = logging.getLogger("reef.test.work_logs")


class LoggingWorker(QueueWorker):
    """Logs ``lines`` lines, one line from another thread, and then raises ``error`` when it is set."""

    keeps_log = True

    def __init__(self, queue, *, lines: int = 2, error: Exception | None = None) -> None:
        super().__init__(queue, "jobs", ["job"], worker_id="w")
        self.lines = lines
        self.error = error

    def run_item(self, item, lease_lost):
        for number in range(self.lines):
            logger.info("line %d", number)
        other = threading.Thread(target=lambda: logger.info("from another thread"))
        other.start()
        other.join()
        if self.error is not None:
            raise self.error
        return {}


@pytest.fixture
def queue():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={"jobs": 2})
        queue.append(NewWork("jobs", "a", "s", "job"))
        yield queue


@pytest.mark.unit
def test_a_worker_keeps_the_lines_that_its_work_logs_in_each_attempt(queue, caplog):
    with caplog.at_level(logging.INFO, logger="reef"):
        assert LoggingWorker(queue, error=RuntimeError("judge down")).run_once()
        assert LoggingWorker(queue).run_once()
    first = queue.logs.read("jobs", "a", 1)
    assert [line.message for line in first[:2]] == ["line 0", "line 1"]
    assert first[-1].level == "ERROR" and "RuntimeError: judge down" in first[-1].message
    assert "Traceback" in first[-1].message
    assert all("another thread" not in line.message for line in first)
    second = queue.logs.read("jobs", "a", 2)
    assert [line.message for line in second] == ["line 0", "line 1"]


@pytest.mark.unit
def test_an_attempt_keeps_at_most_the_line_limit_and_says_that_it_cut_the_log(queue, caplog, monkeypatch):
    monkeypatch.setattr(work_logs, "MAX_LOG_LINES", 5)
    with caplog.at_level(logging.INFO, logger="reef"):
        assert LoggingWorker(queue, lines=9).run_once()
    lines = queue.logs.read("jobs", "a", 1)
    assert [line.number for line in lines] == list(range(6))
    assert lines[-1].message == "the log was cut after 5 lines"


@pytest.mark.unit
def test_a_worker_without_a_log_keeps_nothing(queue, caplog):
    class Quiet(LoggingWorker):
        keeps_log = False

    with caplog.at_level(logging.INFO, logger="reef"):
        assert Quiet(queue).run_once()
    assert queue.logs.read("jobs", "a", 1) == ()
    assert MAX_LOG_LINES == 2000


class Judge(BackgroundJobRunner):
    """Logs one line when its job runs, after ``release`` is set."""

    def __init__(self) -> None:
        self.release = threading.Event()

    async def run(self, job):
        await asyncio.to_thread(self.release.wait, 5)
        logger.info("judged %s", job.receipt)
        return job


@pytest.mark.unit
def test_a_background_job_logs_to_the_attempt_that_submitted_it_also_after_the_attempt(queue, caplog):
    judge = Judge()
    background = BackgroundJobWorker(judge, thread_name="judge", concurrency=1)

    class Submitting(LoggingWorker):
        def run_item(self, item, lease_lost):
            logger.info("submit")
            assert background.submit(SupportsReceipt("r1"))
            return {}

    try:
        with caplog.at_level(logging.INFO, logger="reef"):
            assert Submitting(queue).run_once()
            assert [line.message for line in queue.logs.read("jobs", "a", 1)] == ["submit"]
            judge.release.set()
            while not background.poll():
                time.sleep(0.01)
            # The job ended after its attempt: the flusher writes its line to that attempt.
            work_logs.FLUSHER.flush()
    finally:
        background.close()
    assert [line.message for line in queue.logs.read("jobs", "a", 1)] == ["submit", "judged r1"]


def make_log_record(message: str) -> logging.LogRecord:
    return logging.LogRecord("reef.test.work_logs", logging.INFO, __file__, 1, message, (), None)


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        WorkLeaseLostError("lease lost"),
        ReefError("the coordination database is closed"),
        ValueError("invalid log payload"),
        IntegrityError("INSERT INTO work_log ...", {}, Exception("duplicate")),
    ],
)
def test_attempt_log_drops_permanent_failure_after_one_log(queue, caplog, monkeypatch, error):
    item = queue.take("jobs", "w", ["job"])
    assert item is not None
    flusher = work_logs.Flusher()
    monkeypatch.setattr(work_logs, "FLUSHER", flusher)
    calls = 0

    def fail_append(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr(queue.logs, "append", fail_append)
    log = work_logs.AttemptLog(queue, item)
    log.add(make_log_record("hello"))
    assert log in flusher.held

    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        flusher.flush()
        flusher.flush()

    assert calls == 1
    assert flusher.held == set()
    assert log.pending == []
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.records[0].exc_info is None
    assert "dropped 1 log lines" in caplog.records[0].message


@pytest.mark.unit
def test_direct_flush_on_permanent_failure_removes_log_from_flusher(queue, caplog, monkeypatch):
    item = queue.take("jobs", "w", ["job"])
    assert item is not None
    flusher = work_logs.Flusher()
    monkeypatch.setattr(work_logs, "FLUSHER", flusher)
    monkeypatch.setattr(
        queue.logs, "append", lambda *args, **kwargs: (_ for _ in ()).throw(WorkLeaseLostError("lost"))
    )
    log = work_logs.AttemptLog(queue, item)
    log.add(make_log_record("hello"))
    assert log in flusher.held

    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        log.flush()

    assert flusher.held == set()
    assert log.pending == []
    assert len(caplog.records) == 1


@pytest.mark.unit
def test_attempt_log_retries_transient_errors_with_exponential_backoff_then_drops(queue, caplog, monkeypatch):
    item = queue.take("jobs", "w", ["job"])
    assert item is not None
    flusher = work_logs.Flusher()
    monkeypatch.setattr(work_logs, "FLUSHER", flusher)
    clock = [100.0]
    monkeypatch.setattr(work_logs.time, "monotonic", lambda: clock[0])
    calls: list[float] = []

    def fail_append(*args, **kwargs):
        calls.append(clock[0])
        raise OperationalError("INSERT INTO work_log ...", {}, Exception("database is locked"))

    monkeypatch.setattr(queue.logs, "append", fail_append)
    log = work_logs.AttemptLog(queue, item)
    log.add(make_log_record("hello"))

    expected_delays = [
        min(work_logs.FLUSH_RETRY_MAX_SECONDS, work_logs.FLUSH_RETRY_BASE_SECONDS * (2**attempt))
        for attempt in range(work_logs.MAX_FLUSH_RETRIES)
    ]
    expected_times = [100.0]
    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        flusher.flush()
        assert len(calls) == 1
        assert log in flusher.held
        for delay in expected_delays:
            clock[0] += delay - 0.1
            flusher.flush()
            assert len(calls) == len(expected_times)
            assert log in flusher.held
            clock[0] += 0.1
            expected_times.append(clock[0])
            flusher.flush()
            assert len(calls) == len(expected_times)
        clock[0] += 120.0
        flusher.flush()

    assert calls == expected_times
    assert len(calls) == work_logs.MAX_FLUSH_RETRIES + 1
    assert flusher.held == set()
    assert log.pending == []
    assert log.retry_count == 0
    assert log.next_flush_at is None
    assert caplog.records[-1].levelno == logging.ERROR
    assert f"after {work_logs.MAX_FLUSH_RETRIES} retries" in caplog.records[-1].message


@pytest.mark.unit
def test_attempt_log_recovers_after_transient_error_and_resets_backoff(queue, caplog, monkeypatch):
    item = queue.take("jobs", "w", ["job"])
    assert item is not None
    flusher = work_logs.Flusher()
    monkeypatch.setattr(work_logs, "FLUSHER", flusher)
    clock = [50.0]
    monkeypatch.setattr(work_logs.time, "monotonic", lambda: clock[0])
    real_append = queue.logs.append
    failures_remaining = 1

    def flaky_append(*args, **kwargs):
        nonlocal failures_remaining
        if failures_remaining:
            failures_remaining -= 1
            raise OSError("temporary network error")
        return real_append(*args, **kwargs)

    monkeypatch.setattr(queue.logs, "append", flaky_append)
    log = work_logs.AttemptLog(queue, item)
    log.add(make_log_record("first"))

    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        flusher.flush()
        assert log in flusher.held
        assert log.retry_count == 1
        clock[0] += work_logs.FLUSH_RETRY_BASE_SECONDS
        flusher.flush()

    assert flusher.held == set()
    assert log.pending == []
    assert log.retry_count == 0
    assert log.next_flush_at is None
    assert [line.message for line in queue.logs.read("jobs", "a", 1)] == ["first"]
