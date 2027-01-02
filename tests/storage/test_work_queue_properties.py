"""State transitions of a job claimed repeatedly by one worker using a deterministic clock."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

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
        with patch.object(db, "write_queues", side_effect=AssertionError("renewal took a sequence counter")):
            for offset in offsets:
                renewed = queue.extend_lease("jobs", "j", "w", claim=claim, now=100 + offset)
                expiry = max(expiry, 130 + offset)
                assert renewed == replace(claim, lease_expires_at=expiry) == queue.read("jobs", "j")


# Fixes: 8f68c686e
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 120), st.lists(st.booleans(), min_size=1, max_size=8), st.booleans())
@example(30, [True, True, False], True)
@example(60, [True, True, False], False)
@example(6, [True, True, False], False)
@example(6, [], True)
def test_transient_failures_shorten_only_the_next_renewal_wait(lease, failures, cancel):
    """Drive real renewals synchronously until the caller stops or control cancels the job."""

    with closing(SQLiteCoordinationDatabase(None)) as db:
        queue = SQLWorkQueue(db, lease_seconds=lease)
        queue.append(NewWork("jobs", "j", "math", "train", {}), now=0)
        held = queue.take("jobs", "worker", ["train"], now=0)
        extender = LeaseExtender(queue, held, "worker")
        renew = queue.extend_lease
        attempts = iter([*failures, False])

        def interrupted(*args, **kwargs):
            if next(attempts):
                raise OSError("transient")
            return renew(*args, **kwargs, now=lease / 2)

        waits = []

        def wait(seconds):
            waits.append(seconds)
            if len(waits) == len(failures) + 1:
                if cancel:
                    queue.cancel("jobs", "j", "stopped")
                else:
                    extender.stop()
            if len(waits) > len(failures) + 1:
                raise AssertionError("retried after lease loss")
            return extender.done.is_set()

        with (
            patch.object(extender.done, "wait", side_effect=wait),
            patch.object(queue, "extend_lease", side_effect=interrupted) as calls,
            patch("reef.storage.coordination.work_leases.logger"),
        ):
            extender.run()
        assert waits == [lease / 3, *(min(2.0, lease / 10) if failed else lease / 3 for failed in failures)]
        assert calls.call_count == len(failures) + int(cancel)
        assert extender.lease_lost.is_set() == cancel
        item = queue.read("jobs", "j")
        if cancel:
            assert item.state == "failed" and item.worker_id is None
        else:
            expiry = lease if all(failures) else lease * 1.5
            assert item == replace(held, lease_expires_at=expiry)
