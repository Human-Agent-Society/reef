"""Check failure, deferral and retry across the queue/worker boundary without a live process."""

import logging
from contextlib import closing
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.queue import MAX_LOG_LINES, NewWork, WorkItem, WorkLogLine
from reef.execution import work_logs
from reef.execution.workers import QueueWorker
from reef.protocol.base import failure_text
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


class ClaimWorker(QueueWorker):
    """Only the disposition of an already claimed item is exercised here."""

    def run_item(self, item, lease_lost):
        raise AssertionError("claim tests do not run the item")


def make_log_record(message: str) -> logging.LogRecord:
    return logging.LogRecord(__name__, logging.INFO, __file__, 1, message, (), None)


# Fixes: b0df9901e, 21dfa16f4, 4d7e48e4d
@pytest.mark.unit
@settings(max_examples=32, deadline=None)
@example("\n exhausted\r\n")
@example("   ")
@example("\0")
@given(st.text(max_size=64))
def test_refusals_release_the_claim_and_leave_the_item_readable(reason):
    now = 100.0
    with closing(SQLiteCoordinationDatabase(None)) as db, patch.object(db, "current_time", return_value=now):
        queue = SQLWorkQueue(db, max_attempts={"jobs": 1})
        worker = ClaimWorker(queue, "jobs", ["job"], worker_id="w")
        for action in ("fail", "defer"):
            queue.append(NewWork("jobs", action, "s", "job"))
            claim = queue.take("jobs", "w", ["job"])
            assert claim.id == action
            if action == "defer":
                worker.defer(claim, reason)
            else:
                worker.fail(claim, reason, retryable=False)
            row = queue.read("jobs", action)
            assert row.worker_id is None and row.lease_expires_at is None
            if action == "defer":
                assert row.error == failure_text(reason, default="waiting for capacity")
                assert row.state == "queued" and row.deferred_attempt_count == 1
                assert row.available_at == now + worker.first_deferral_seconds
            else:
                assert row.error == failure_text(reason, default="the work item failed")
                assert row.state == "failed" and row.deferred_attempt_count == 0


# Fixes: c41055275
@pytest.mark.unit
@given(st.integers(0, MAX_LOG_LINES + 1), st.integers(0, 50), st.booleans())
@example(MAX_LOG_LINES - 1, 2, True)
@example(MAX_LOG_LINES, 1, False)
def test_rebase_preserves_every_line_that_fits_and_marks_truncation_once(start, size, prior_marker):
    original = [WorkLogLine(i, float(i), "INFO", "test", str(i)) for i in range(size)]
    lines = [*original, work_logs.cut_marker_line(100.0)] if prior_marker else original
    result, cursor = work_logs.rebase_log_lines(lines, start)
    assert [row.number for row in result] == list(range(start, cursor))
    assert cursor == min(start + size, MAX_LOG_LINES + 1)
    kept = [row for row in result if row.number < MAX_LOG_LINES]
    assert [row.message for row in kept] == [str(i) for i in range(len(kept))]
    if start <= MAX_LOG_LINES < start + size:
        assert result[-1] == work_logs.cut_marker_line(original[len(kept)].at)
    else:
        assert result == kept


# Fixes: c41055275
@pytest.mark.unit
@given(st.integers(0, work_logs.MAX_FLUSH_RETRIES + 2), st.booleans())
def test_flush_drops_permanent_failures_and_bounds_transient_retries(failures, permanent):
    queue = Mock(unavailable_errors=(TimeoutError,))
    error = ValueError() if permanent else TimeoutError()
    queue.logs.append.side_effect = [error] * failures + [None]
    queue.logs.read.return_value = []
    item = WorkItem("jobs", "j", "s", "job", {}, attempt_count=1)
    with patch.object(work_logs, "FLUSHER"):
        log = work_logs.AttemptLog(queue, item)
        log.add(make_log_record("a"))
        limit = 1 if permanent else work_logs.MAX_FLUSH_RETRIES + 1
        for _ in range(limit + 2):
            log.flush(force=True)
        assert queue.logs.append.call_count == min(failures + 1, limit)
        assert log.retry_count == 0 and log.next_flush_at is None and not log.pending
        assert log.needs_resync == (failures >= limit)
        assert log.count == int(failures < limit)
        queue.logs.append.side_effect = None
        log.add(make_log_record("b"))
        log.flush(force=True)
        batch = queue.logs.append.call_args.args[3]
        assert [(row.number, row.message) for row in batch] == [(int(failures < limit), "b")]
