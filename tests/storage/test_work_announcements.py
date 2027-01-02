"""A work queue tells the workers of its process when a stored change can give a queue an item to take."""

from __future__ import annotations

import threading
import time
from collections import Counter
from contextlib import closing, nullcontext

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.serving import ServedArtifact
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import NewWork
from reef.protocol.base import ReefError
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.serving import serve_payload, take_inference_owner


@pytest.fixture
def queue():
    database = SQLiteCoordinationDatabase(None)
    try:
        yield SQLWorkQueue(database, lease_seconds=10, max_attempts={"jobs": 2})
    finally:
        database.close()


def work(item_id: str, queue_name: str = "jobs", **fields) -> NewWork:
    return NewWork(queue_name, item_id, "scenario", "kind", {}, **fields)


@pytest.mark.integration
def test_conflicting_append_is_silent_then_committed_serial_transitions_only_wake_their_queue(queue) -> None:
    assert queue.announcements("jobs") == 0
    queue.append(work("a", serial_key="serial"))
    with pytest.raises(ReefError):
        queue.append(NewWork("jobs", "a", "scenario", "kind", {"other": "payload"}))
    assert queue.announcements("jobs") == 1
    queue.append_many((work("b", serial_key="serial"), work("c", "other")))
    assert (queue.announcements("jobs"), queue.announcements("other")) == (2, 1)
    queue.request("jobs", "scenario", "kind", "requests", {})
    assert queue.announcements("jobs") == 3

    # A take, a start, a lease extension and metadata give no worker an item.
    taken = queue.take("jobs", "w1", ["kind"])
    assert taken is not None and taken.id == "a"
    queue.start("jobs", "a", "w1")
    queue.extend_lease("jobs", "a", "w1")
    queue.write_metadata("jobs", "a", "note", "kept")
    assert queue.announcements("jobs") == 3
    # New progress is announced: control commits the checkpoint of a job.
    queue.append_progress("jobs", "a", "w1", {"step": 1}, number=0)
    assert queue.announcements("jobs") == 4

    # The end of an item lets the next item of its serial key run.
    queue.finish("jobs", "a", "w1", {})
    assert queue.announcements("jobs") == 5
    taken = queue.take("jobs", "w1", ["kind"])
    assert taken is not None and taken.id == "b"
    queue.give_back("jobs", "b", "w1")
    assert queue.announcements("jobs") == 6
    assert queue.take("jobs", "w1", ["kind"]) is not None
    queue.fail("jobs", "b", "w1", "failed", retryable=False)
    assert queue.announcements("jobs") == 7
    queue.retry("jobs", "b")
    assert queue.announcements("jobs") == 8
    queue.cancel("jobs", "b", "cancelled")
    assert queue.announcements("jobs") == 9
    assert queue.cancel_items("other", ["c"], "cancelled") == 1
    assert queue.announcements("other") == 2
    assert queue.announcements("jobs") == 9
    assert queue.read("jobs", "a").state == "finished"
    assert queue.read("jobs", "b").cancelled and queue.read("other", "c").cancelled


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.lists(
        st.tuples(st.booleans(), st.lists(st.sampled_from(("jobs", "other")), min_size=1, max_size=4)),
        min_size=1,
        max_size=6,
    )
)
@example([(True, ["jobs", "other"]), (False, ["jobs"]), (True, ["other", "other"])])
def test_transactions_announce_once_per_changed_queue_only_after_commit(history: list[tuple[bool, list[str]]]) -> None:
    with closing(SQLiteCoordinationDatabase(None)) as db:
        queue = SQLWorkQueue(db)
        expected: Counter[str] = Counter()

        def observed():
            return {name: queue.announcements(name) for name in ("jobs", "other")}

        for index, (commit, names) in enumerate(history):
            before = observed()
            items = [work(f"{index}-{n}", name) for n, name in enumerate(names)]
            outcome = nullcontext() if commit else pytest.raises(RuntimeError, match="undone")
            with outcome, queue.transaction("jobs", "other") as bound:
                for item in items:
                    bound.append(item)
                    assert observed() == before
                if not commit:
                    raise RuntimeError("undone")
            if commit:
                expected.update(set(names))
            assert observed() == {name: expected[name] for name in ("jobs", "other")}
            for item in items:
                assert (queue.read(item.queue, item.id) is not None) == commit


@pytest.mark.integration
def test_serving_recovery_and_rollback_preserve_the_owner_and_announce_only_the_next_committed_request(queue) -> None:
    lease = SQLControlLease(queue.database)
    control = lease.acquire("control")
    assert control is not None
    serving = SQLServedModels(queue, lease)
    serving.request("demo", serve_payload("a"), control_lease_number=control.number)
    assert queue.announcements(SERVING_QUEUE) == 1

    owner = take_inference_owner(queue, "worker")
    item = queue.take(SERVING_QUEUE, "worker", ["serve"])
    assert item is not None
    route = ServedArtifact("a", "http://engine:8000", "demo-a")
    # The end of a serving item lets the next item of its serial key run.
    serving.complete_request(item, "worker", {"active": route}, serving_config={}, stop_delay_seconds=0, owner=owner)
    assert queue.announcements(SERVING_QUEUE) == 2
    serving.recover_completed(owner, "worker", stop_delay_seconds=0, kept=(route,))
    assert queue.announcements(SERVING_QUEUE) == 3

    with pytest.raises(RuntimeError, match="rollback"), queue.transaction(SERVING_QUEUE) as bound:
        pending = SQLServedModels(bound, SQLControlLease(bound.database))
        pending.request("other", serve_payload("lost"), control_lease_number=control.number)
        raise RuntimeError("rollback")
    assert queue.announcements(SERVING_QUEUE) == 3
    recovered = queue.take(SERVING_QUEUE, "worker", ["serve"])
    assert recovered is not None and recovered.scenario == "demo" and recovered.metadata["recovery"]
    assert queue.take(SERVING_QUEUE, "worker", ["serve"]) is None
    with queue.transaction(SERVING_QUEUE) as bound:
        bound_serving = SQLServedModels(bound, SQLControlLease(bound.database))
        bound_serving.request("other", serve_payload("b"), control_lease_number=control.number)
        assert queue.announcements(SERVING_QUEUE) == 3, "nothing is stored yet"
    assert queue.announcements(SERVING_QUEUE) == 4
    next_item = queue.take(SERVING_QUEUE, "worker", ["serve"])
    assert next_item is not None and next_item.scenario == "other"
    assert queue.announcements("jobs") == 0


@pytest.mark.integration
def test_waiters_ignore_uncommitted_changes_rollback_and_other_queues_but_observe_a_commit(queue) -> None:
    seen = queue.announcements("jobs")
    started = time.monotonic()
    queue.wait_for_work("jobs", seen, 0.05)
    assert time.monotonic() - started >= 0.05, "no announcement: the wait takes its whole time"

    # An announcement for another queue does not end the wait.
    queue.announce("other")
    started = time.monotonic()
    queue.wait_for_work("jobs", seen, 0.05)
    assert time.monotonic() - started >= 0.05

    waiting = threading.Thread(target=queue.wait_for_work, args=("jobs", seen, 60.0))
    waiting.start()
    with pytest.raises(RuntimeError), queue.transaction("jobs") as bound:
        bound.append(work("aborted"))
        raise RuntimeError
    assert queue.announcements("jobs") == seen
    with queue.transaction("jobs") as bound:
        bound.append(work("a"))
        assert waiting.is_alive()
    waiting.join(timeout=5.0)
    assert not waiting.is_alive()

    # An announcement between the read of the count and the wait is not lost.
    started = time.monotonic()
    queue.wait_for_work("jobs", seen, 60.0)
    assert time.monotonic() - started < 5.0
