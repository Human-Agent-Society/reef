"""State transitions of a job claimed repeatedly by one worker using a deterministic clock."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.queue import NewWork
from reef.storage.coordination.work_leases import LeaseExtender
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


# Fixes: 9fd01852a, 45944bf8a, d7ba2fb7c
@settings(max_examples=25, deadline=None)
@given(st.lists(st.sampled_from(["defer", "stop", "fail"]), min_size=1, max_size=9), st.integers(2, 30))
@example(["defer", "stop", "fail", "defer", "stop"], 10)
def test_only_failed_attempts_spend_retries_and_anchor_started_at(history, wait):
    """Allow exactly one more failure than the generated history contains."""
    with closing(SQLiteCoordinationDatabase(None)) as db:
        queue = SQLWorkQueue(db, lease_seconds=30, max_attempts={"jobs": history.count("fail") + 1})
        queue.append(NewWork("jobs", "j", "math", "train", {}), now=0)
        first_run, previous = None, None
        for i, action in enumerate([*history, "fail"]):
            now = 1 + i * wait
            held = queue.take("jobs", "w", ["train"], now=now)
            assert held.attempt_count == i + 1
            assert held.attempt_started_at == now
            assert held.started_at == (now if first_run is None else first_run)
            if previous is not None:
                with pytest.raises(WorkLeaseLostError):
                    queue.finish("jobs", "j", "w", {}, claim=previous, now=now)
                assert queue.read("jobs", "j") == held
            previous = held
            if action == "fail":
                if first_run is None:
                    first_run = now
                item = queue.fail("jobs", "j", "w", "retry", retryable=True, claim=held, now=now + 1)
            else:
                item = queue.give_back("jobs", "j", "w", deferred=action == "defer", claim=held, now=now + 1)
            prefix = history[: i + 1]
            assert item.stopped_attempt_count == prefix.count("defer") + prefix.count("stop")
            assert item.deferred_attempt_count == prefix.count("defer")
            assert item.started_at == first_run
            assert item.attempt_started_at == now
            assert item.state == ("failed" if i == len(history) else "queued")


# Fixes: 1eb1cc1bf, cd1435213
@settings(max_examples=15, deadline=None)
@given(st.lists(st.integers(-50, 25), min_size=1, max_size=10))
@example([-10, 10, -30])
def test_lease_renewal_never_shortens_a_claim_or_locks_the_change_counter(offsets):
    """The clock may move backwards. All renewals are within the initial lease."""

    with closing(SQLiteCoordinationDatabase(None)) as db:
        queue = SQLWorkQueue(db, lease_seconds=30)
        queue.append(NewWork("jobs", "j", "math", "train", {}), now=100)
        claim = queue.take("jobs", "w", ["train"], now=100)
        expiry = 130
        with patch.object(db, "write", side_effect=AssertionError("renewal took a sequence counter")):
            for offset in offsets:
                renewed = queue.extend_lease("jobs", "j", "w", claim=claim, now=100 + offset)
                expiry = max(expiry, 130 + offset)
                assert renewed == replace(claim, lease_expires_at=expiry) == queue.read("jobs", "j")


# Fixes: 8f68c686e
@given(st.integers(1, 120), st.lists(st.booleans(), min_size=1, max_size=8))
@example(30, [True, True, False])
def test_transient_failures_shorten_only_the_next_renewal_wait(lease, failures):
    """Drive the worker loop synchronously until loss of the current claim."""

    queue = Mock(lease_seconds=lease)
    queue.extend_lease.side_effect = [
        *(OSError() if failed else None for failed in failures),
        WorkLeaseLostError("lost"),
    ]
    extender = LeaseExtender(queue, Mock(id="j", queue="jobs"), "worker")
    with (
        patch.object(extender.done, "wait", side_effect=[False] * (len(failures) + 1)) as wait,
        patch("reef.storage.coordination.work_leases.logger"),
    ):
        extender.run()
        assert [call.args[0] for call in wait.call_args_list] == [
            lease / 3,
            *(min(2.0, lease / 10) if failed else lease / 3 for failed in failures),
        ]
    assert extender.lease_lost.is_set()
