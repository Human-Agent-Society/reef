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
@pytest.mark.property
@settings(max_examples=32, deadline=None)
@example("\n exhausted\r\n")
@example("   ")
@example("\0")
@given(st.text(max_size=64))
@example("bad\udce9")
def test_failed_and_deferred_claims_release_their_leases_and_only_reenter_on_retry_or_deadline(reason):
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
        assert queue.take("jobs", "other", ["job"], now=now) is None
        queue.retry("jobs", "fail", now=now)
        retry = queue.take("jobs", "other", ["job"], now=now)
        assert retry.id == "fail"
        queue.finish("jobs", retry.id, "other", {}, now=now)
        deadline = now + worker.first_deferral_seconds
        assert queue.take("jobs", "other", ["job"], now=deadline - 0.01) is None
        resumed = queue.take("jobs", "other", ["job"], now=deadline)
        assert resumed.id == "defer" and resumed.worker_id == "other"
        queue.finish("jobs", resumed.id, "other", {}, now=deadline)
        assert queue.take("jobs", "w", ["job"], now=deadline) is None


# Fixes: c41055275
@pytest.mark.property
@given(st.integers(0, MAX_LOG_LINES + 1), st.integers(0, 50), st.booleans())
@example(MAX_LOG_LINES - 1, 2, True)
@example(MAX_LOG_LINES, 1, False)
def test_rebasing_split_batches_and_a_single_batch_keeps_the_same_lines_and_cut_timestamp(start, size, prior_marker):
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
    split = size // 2
    prefix, next_index = work_logs.rebase_log_lines(lines[:split], start)
    suffix, end = work_logs.rebase_log_lines(lines[split:], next_index)
    assert (prefix + suffix, end) == (result, cursor)


# Fixes: c41055275
@pytest.mark.property
@given(st.integers(0, work_logs.MAX_FLUSH_RETRIES + 2), st.booleans())
def test_forced_flush_retry_budget_resets_and_the_next_batch_does_not_duplicate_stored_lines(failures, permanent):
    queue = Mock(unavailable_errors=(TimeoutError,))
    error = ValueError() if permanent else TimeoutError()
    stored = []

    def append(*args, **kwargs):
        if queue.logs.append.call_count <= failures:
            raise error
        stored.extend(args[3])

    queue.logs.append.side_effect = append
    queue.logs.read.side_effect = lambda *args, after, limit: stored[after + 1 : after + 1 + limit]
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
        kept = failures < limit
        failures = 0
        log.add(make_log_record("b"))
        log.flush(force=True)
        batch = queue.logs.append.call_args.args[3]
        assert [(row.number, row.message) for row in batch] == [(int(kept), "b")]
        log.add(make_log_record("c"))
        log.flush(force=True)
        expected = ["a", "b", "c"] if kept else ["b", "c"]
        assert [(line.number, line.message) for line in stored] == list(enumerate(expected))
