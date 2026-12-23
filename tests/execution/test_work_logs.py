"""The log of each attempt of a work item that a worker keeps."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import closing

import pytest

from reef.core.work.queue import MAX_LOG_LINES, NewWork
from reef.execution import work_logs
from reef.execution.jobs import BackgroundJobRunner, BackgroundJobWorker, SupportsReceipt
from reef.execution.workers import QueueWorker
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


@pytest.mark.unit
def test_permanent_flush_failure_drops_batch_and_drains_flusher(queue, caplog):
    from reef.storage.coordination.work_queue import WorkLeaseLostError

    item = queue.take("jobs", "w", ["job"])
    assert item is not None
    log = work_logs.AttemptLog(queue, item)
    attempts = 0

    def fail_permanently(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise WorkLeaseLostError("lease lost")

    queue.logs.append = fail_permanently
    record = logging.LogRecord("reef.test", logging.INFO, __file__, 1, "hello", (), None)
    log.add(record)
    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        work_logs.FLUSHER.flush()
    assert attempts == 1
    assert log not in work_logs.FLUSHER.held
    assert log.pending == []
    assert "permanent flush failure" in caplog.text


@pytest.mark.unit
def test_transient_flush_failure_retries_with_backoff_then_drops(queue, caplog):
    item = queue.take("jobs", "w", ["job"])
    assert item is not None
    log = work_logs.AttemptLog(queue, item)
    calls = 0

    def fail_transiently(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise OSError("db unreachable")

    queue.logs.append = fail_transiently
    record = logging.LogRecord("reef.test", logging.INFO, __file__, 1, "transient", (), None)
    log.add(record)
    now = 100.0
    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        for retry in range(work_logs.MAX_FLUSH_RETRIES):
            work_logs.FLUSHER.flush(now=now)
            assert calls == retry + 1
            assert log in work_logs.FLUSHER.held
            # Flushing before the backoff expires does not hit the store again.
            work_logs.FLUSHER.flush(now=now + 0.5)
            assert calls == retry + 1
            now += 60.0
        work_logs.FLUSHER.flush(now=now)
    assert calls == work_logs.MAX_FLUSH_RETRIES + 1
    assert log not in work_logs.FLUSHER.held
    assert log.pending == []
    assert "transient flush failures" in caplog.text


@pytest.mark.unit
def test_sql_work_logs_append_is_idempotent(queue):
    from reef.core.work.queue import WorkLogLine

    lines = [WorkLogLine(0, 1.0, "INFO", "reef.test", "first"), WorkLogLine(1, 2.0, "INFO", "reef.test", "second")]
    queue.logs.append("jobs", "a", 1, lines)
    queue.logs.append("jobs", "a", 1, lines)
    stored = queue.logs.read("jobs", "a", 1)
    assert [line.message for line in stored] == ["first", "second"]
