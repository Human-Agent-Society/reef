"""The log of each attempt of a work item that a worker keeps."""

from __future__ import annotations

import logging
import threading
from contextlib import closing, contextmanager

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy.exc import IntegrityError, OperationalError

from reef.core import threads
from reef.core.work.queue import NewWork
from reef.execution import work_logs
from reef.execution.workers import QueueWorker
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkLogLine
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.threads import FailingThread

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


@contextmanager
def logged_queue():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={"jobs": 2})
        queue.append(NewWork("jobs", "a", "s", "job"))
        yield queue


@pytest.fixture
def queue():
    with logged_queue() as queue:
        yield queue


@pytest.mark.integration
def test_a_worker_keeps_the_lines_that_its_work_logs_in_each_attempt(queue, caplog):
    with caplog.at_level(logging.INFO, logger="reef"):
        assert LoggingWorker(queue, error=RuntimeError("judge down")).run_once()
        assert LoggingWorker(queue).run_once()
    finished = queue.read("jobs", "a")
    assert finished is not None and finished.state == "finished" and finished.attempt_count == 2
    first = queue.logs.read("jobs", "a", 1)
    assert [line.message for line in first[:2]] == ["line 0", "line 1"]
    assert first[-1].level == "ERROR" and "RuntimeError: judge down" in first[-1].message
    assert "Traceback" in first[-1].message
    assert all("another thread" not in line.message for line in first)
    second = queue.logs.read("jobs", "a", 2)
    assert [line.message for line in second] == ["line 0", "line 1"]


@pytest.mark.integration
def test_log_policy_is_scoped_to_the_worker_even_when_the_queue_and_worker_id_are_reused(queue, caplog, monkeypatch):
    class Quiet(LoggingWorker):
        keeps_log = False

    with caplog.at_level(logging.INFO, logger="reef"):
        assert Quiet(queue).run_once()
    assert queue.logs.read("jobs", "a", 1) == ()
    queue.append(NewWork("jobs", "b", "s", "job"))
    monkeypatch.setattr(work_logs, "MAX_LOG_LINES", 5)
    with caplog.at_level(logging.INFO, logger="reef"):
        assert LoggingWorker(queue, lines=9).run_once()
    lines = queue.logs.read("jobs", "b", 1)
    assert [line.number for line in lines] == list(range(6))
    assert lines[-1].message == "the log was cut after 5 lines"
    assert [line.message for line in lines[:-1]] == [f"line {i}" for i in range(5)]
    assert queue.logs.read("jobs", "a", 1) == ()


@pytest.fixture
def item(queue):
    """The attempt that a worker took; its log is empty."""
    item = queue.take("jobs", "w", ["job"])
    assert item is not None
    return item


def manual_flusher(monkeypatch):
    """The flusher that the module uses. It has a thread already, so it starts none: only the test flushes."""
    flusher = work_logs.Flusher()
    flusher.thread = threading.current_thread()
    monkeypatch.setattr(work_logs, "FLUSHER", flusher)
    return flusher


@pytest.fixture
def flusher(monkeypatch):
    return manual_flusher(monkeypatch)


def fail_first_append(monkeypatch, queue, error: Exception) -> None:
    """Raise ``error`` from the next write of log lines; the writes after it reach the queue."""
    real_append = queue.logs.append

    def fail(*args, **kwargs):
        monkeypatch.setattr(queue.logs, "append", real_append)
        raise error

    monkeypatch.setattr(queue.logs, "append", fail)


def make_log_record(message: str) -> logging.LogRecord:
    return logging.LogRecord("reef.test.work_logs", logging.INFO, __file__, 1, message, (), None)


@pytest.mark.integration
def test_next_record_starts_the_flusher_after_a_refused_start(queue, item, monkeypatch):
    flusher = work_logs.Flusher()
    monkeypatch.setattr(work_logs, "FLUSHER", flusher)
    # Run one round on a real thread, without a permanent background worker.
    monkeypatch.setattr(flusher, "run", flusher.flush)
    log = work_logs.AttemptLog(queue, item)

    with monkeypatch.context() as blocked:
        blocked.setattr(threads, "Thread", FailingThread)
        with pytest.raises(RuntimeError, match="cannot start thread"):
            log.add(make_log_record("first"))

    log.add(make_log_record("second"))
    assert flusher.thread is not None
    flusher.thread.join(timeout=5)
    assert not flusher.thread.is_alive()
    assert [line.message for line in queue.logs.read("jobs", "a", 1)] == ["first", "second"]


@pytest.mark.property
@settings(deadline=None)
@example(1)
@given(st.integers(1, 5))
def test_work_ends_with_its_log_while_the_flusher_cannot_start(lines):
    with logged_queue() as queue, pytest.MonkeyPatch.context() as patch:
        flusher = work_logs.Flusher()
        patch.setattr(work_logs, "FLUSHER", flusher)
        patch.setattr(threads, "Thread", FailingThread)
        patch.setattr(logging, "raiseExceptions", False)
        patch.setattr(logger, "level", logging.INFO)
        assert LoggingWorker(queue, lines=lines).run_once()
        ended = queue.read("jobs", "a")
        assert ended is not None and ended.state == "finished" and flusher.thread is None
        assert [line.message for line in queue.logs.read("jobs", "a", 1)] == [f"line {n}" for n in range(lines)]


@pytest.mark.property
@settings(deadline=None)
@example(1)
@given(st.integers(1, 5))
def test_a_failed_last_write_keeps_the_log_while_the_flusher_cannot_start(lines):
    with logged_queue() as queue, pytest.MonkeyPatch.context() as patch:
        flusher = work_logs.Flusher()
        patch.setattr(work_logs, "FLUSHER", flusher)
        patch.setattr(threads, "Thread", FailingThread)
        patch.setattr(logging, "raiseExceptions", False)
        patch.setattr(logger, "level", logging.INFO)
        fail_first_append(patch, queue, OperationalError("INSERT INTO work_log ...", {}, Exception("locked")))
        assert LoggingWorker(queue, lines=lines).run_once()
        assert queue.logs.read("jobs", "a", 1) == ()
        (log,) = flusher.held
        log.flush(force=True)
        assert [line.message for line in queue.logs.read("jobs", "a", 1)] == [f"line {n}" for n in range(lines)]


@pytest.mark.integration
@pytest.mark.parametrize(
    "error",
    [
        WorkLeaseLostError("lease lost"),
        ReefError("the coordination database is closed"),
        ValueError("invalid log payload"),
        IntegrityError("INSERT INTO work_log ...", {}, Exception("duplicate")),
        OperationalError("INSERT INTO work_log ...", {}, Exception("database is locked")),
        WorkConflictError("log batch skips a line"),
    ],
)
def test_failed_uploads_exhaust_only_their_own_retry_budget_then_resume_on_the_same_attempt(
    queue, item, flusher, caplog, monkeypatch, error
):
    real_append = queue.logs.append
    clock = [100.0]
    monkeypatch.setattr(work_logs.time, "monotonic", lambda: clock[0])
    calls: list[float] = []

    def fail_append(*args, **kwargs):
        calls.append(clock[0])
        raise error

    monkeypatch.setattr(queue.logs, "append", fail_append)
    log = work_logs.AttemptLog(queue, item)
    log.add(make_log_record("hello"))
    assert log in flusher.held

    if isinstance(error, (OperationalError, WorkConflictError)):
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
        # The next failure starts with the first delay again.
        assert log.retry_count == 0
        assert caplog.records[-1].levelno == logging.ERROR
        assert f"after {work_logs.MAX_FLUSH_RETRIES} retries" in caplog.records[-1].message
    else:
        with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
            # The first flush is the log's own, as at the end of an attempt: the log must leave the flusher itself.
            log.flush()
            assert flusher.held == set()
            flusher.flush()

        assert calls == [100.0]
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.WARNING
        assert caplog.records[0].exc_info is None
        assert "dropped 1 log lines" in caplog.records[0].message
    assert log.pending == []
    monkeypatch.setattr(queue.logs, "append", real_append)
    fail_first_append(monkeypatch, queue, OSError("temporary network error"))
    log.add(make_log_record("first"))

    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        flusher.flush()
        assert log in flusher.held
        assert log.retry_count == 1
        clock[0] += work_logs.FLUSH_RETRY_BASE_SECONDS
        flusher.flush()

    assert flusher.held == set()
    assert log.retry_count == 0
    assert [line.message for line in queue.logs.read("jobs", "a", 1)] == ["first"]


@pytest.mark.integration
def test_a_replaced_task_drops_the_batch_without_a_retry(queue, item, flusher, caplog, monkeypatch):
    def refuse_read(*args, **kwargs):
        raise WorkConflictError("task incarnation changed")

    log = work_logs.AttemptLog(queue, item)
    log.add(make_log_record("hello"))
    fail_first_append(monkeypatch, queue, WorkConflictError("log batch skips a line"))
    monkeypatch.setattr(queue.logs, "read", refuse_read)
    with caplog.at_level(logging.WARNING, logger="reef.execution.work_logs"):
        flusher.flush()

    assert flusher.held == set()
    assert (log.pending, log.retry_count) == ([], 0)
    assert ["permanent error" in record.message for record in caplog.records] == [True]


@pytest.mark.integration
def test_flush_serializes_uploads_then_final_capture_bypasses_backoff(queue, item, flusher, caplog, monkeypatch):
    real_append = queue.logs.append
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def blocked_fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(timeout=5)
        raise OSError("transient")

    monkeypatch.setattr(queue.logs, "append", blocked_fail)
    log = work_logs.AttemptLog(queue, item)
    log.retry_count = work_logs.MAX_FLUSH_RETRIES
    log.add(make_log_record("hello"))

    first = threading.Thread(target=log.flush)
    second = threading.Thread(target=lambda: log.flush(force=True))
    first.start()
    assert entered.wait(timeout=5)
    second.start()
    # Second flush must block on flush_lock rather than seeing empty pending and resetting retry_count.
    second.join(timeout=0.05)
    assert second.is_alive()
    assert log.retry_count == work_logs.MAX_FLUSH_RETRIES
    release.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    assert calls == 1
    assert flusher.held == set()
    assert log.pending == []
    assert log.count == 0
    monkeypatch.setattr(queue.logs, "append", real_append)
    clock = [200.0]
    monkeypatch.setattr(work_logs.time, "monotonic", lambda: clock[0])
    fail_first_append(monkeypatch, queue, OSError("temporary disconnect"))
    with caplog.at_level(logging.INFO, logger="reef"), work_logs.capture_log(queue, item):
        logger.info("final line")
        flusher.flush()
        assert work_logs.CURRENT_LOG.get() is not None
        assert work_logs.CURRENT_LOG.get().retry_count == 1
        # Do not advance clock; exiting capture_log must force the final flush.
        logger.info("after backoff")
    assert work_logs.CURRENT_LOG.get() is None
    assert flusher.held == set()
    # flusher.flush() ran on this thread inside capture_log, so its warning also entered the attempt log.
    messages = [line.message for line in queue.logs.read("jobs", "a", 1)]
    assert messages[0] == "final line"
    assert messages[-1] == "after backoff" and messages.count("final line") == 1


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@example([("missing", 1), ("committed", 1), ("sql", 1)])
@given(
    st.lists(st.tuples(st.sampled_from(["missing", "committed", "sql"]), st.integers(1, 5)), min_size=1, max_size=6)
)
def test_log_positions_reconcile_lost_batches_and_lost_acknowledgements_after_every_upload(history):
    with logged_queue() as queue, pytest.MonkeyPatch.context() as monkeypatch:
        flusher = manual_flusher(monkeypatch)
        item = queue.take("jobs", "w", ["job"])
        assert item is not None
        real_append = queue.logs.append
        real_read = queue.logs.read

        def strict_append(q_name, item_id, attempt, lines, *, created_sequence=None):
            existing = {line.number: line for line in real_read(q_name, item_id, attempt, after=-1, limit=1000)}
            if lines and lines[0].number and lines[0].number - 1 not in existing:
                raise WorkConflictError("log batch skips a line")
            for line in lines:
                stored = existing.get(line.number)
                if stored is not None and stored != line:
                    raise WorkConflictError("log number already has different content")
            return real_append(q_name, item_id, attempt, lines, created_sequence=created_sequence)

        log = work_logs.AttemptLog(queue, item)
        expected = []
        for index, (failure, size) in enumerate(history):

            def drop(*args, mode=failure, **kwargs):
                if mode == "missing":
                    raise ValueError("bad payload")
                real_append(*args, **kwargs)
                raise OSError("timed out after commit")

            monkeypatch.setattr(queue.logs, "append", drop)
            if failure != "missing":
                log.retry_count = work_logs.MAX_FLUSH_RETRIES
            batch = [f"{index}-{i}" for i in range(size)]
            for message in batch:
                log.add(make_log_record(message))
            flusher.flush()
            assert log.count == len(expected) and log.needs_resync
            assert flusher.held == set()
            if failure != "missing":
                expected.extend(batch)

            monkeypatch.setattr(queue.logs, "append", real_append if failure == "sql" else strict_append)
            expected.append(f"recovered-{index}")
            log.add(make_log_record(expected[-1]))
            flusher.flush()
            assert not log.needs_resync and log.count == len(expected)
            assert [(line.number, line.message) for line in real_read("jobs", "a", 1)] == list(enumerate(expected))


@pytest.mark.integration
def test_failed_inflight_flush_reopens_capacity_and_persists_one_cut_marker(queue, item, flusher, monkeypatch):
    monkeypatch.setattr(work_logs, "MAX_LOG_LINES", 4)
    log = work_logs.AttemptLog(queue, item)
    original = queue.logs.append

    def drop_upload(*args, **kwargs):
        monkeypatch.setattr(queue.logs, "append", original)
        for idx in range(2, 6):
            log.add(make_log_record(f"line-{idx}"))
        raise ValueError("dropped in flight")

    monkeypatch.setattr(queue.logs, "append", drop_upload)
    for idx in range(2):
        log.add(make_log_record(f"line-{idx}"))
    log.flush(force=True)
    assert log.count == 2
    for idx in range(3):
        log.add(make_log_record(f"after-rewind-{idx}"))
    log.flush(force=True)
    stored = queue.logs.read("jobs", item.id, item.attempt_count)
    assert [(line.number, line.message) for line in stored] == list(
        enumerate(["line-2", "line-3", "after-rewind-0", "after-rewind-1", "the log was cut after 4 lines"])
    )


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@example(2, True)
@example(2, False)
@given(st.integers(1, 7), st.booleans())
def test_rebase_preserves_the_stored_prefix_and_emits_exactly_one_cut_marker(limit, via_conflict):
    with logged_queue() as queue, pytest.MonkeyPatch.context() as monkeypatch:
        manual_flusher(monkeypatch)
        item = queue.take("jobs", "w", ["job"])
        assert item is not None
        monkeypatch.setattr(work_logs, "MAX_LOG_LINES", limit)
        prefix = [WorkLogLine(i, i + 1.0, "INFO", "test", f"line-{i}") for i in range(limit)]
        queue.logs.append("jobs", item.id, item.attempt_count, prefix, created_sequence=item.created_sequence)
        log = work_logs.AttemptLog(queue, item)
        log.add(make_log_record(f"line-{limit}"))
        if via_conflict:
            fail_first_append(monkeypatch, queue, WorkConflictError("row already committed"))
        else:
            log.needs_resync = True
        log.flush(force=True)
        log.add(make_log_record("beyond the cut"))
        log.flush(force=True)
        stored = queue.logs.read("jobs", item.id, item.attempt_count, after=-1, limit=10)
        assert list(stored[:-1]) == prefix
        assert stored[-1].number == limit and stored[-1].message == f"the log was cut after {limit} lines"
        assert log.count == limit + 1


@pytest.mark.integration
def test_attempt_log_persists_sanitized_text_across_every_escape_boundary(queue, item, flusher):
    log = work_logs.AttemptLog(queue, item)
    limit = work_logs.MAX_LOG_MESSAGE
    samples = [("", "no message"), ("  \n\t", "no message"), ("line. ", "line.")]
    for original, escaped in (("\x00", r"\x00"), ("\udce9", r"\udce9"), ("\x00\udce9", r"\x00\udce9")):
        for remaining in range(len(escaped) + 2):
            prefix = "é" * (limit - remaining)
            samples.append((prefix + original + "x", prefix + (escaped + "x")[:remaining]))
    for message, _ in samples:
        log.add(make_log_record(message))
    log.flush(force=True)
    stored = queue.logs.read("jobs", item.id, item.attempt_count, after=-1, limit=len(samples) + 1)
    assert [line.message for line in stored] == [expected for _, expected in samples]
