"""A work queue tells the workers of its process when a stored change can give a queue an item to take."""

from __future__ import annotations

import threading
import time

import pytest
from tests.support.serving import serve_payload, take_inference_owner

from reef.core.serving import ServedArtifact
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import NewWork
from reef.protocol.base import ReefError
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

pytestmark = pytest.mark.integration


@pytest.fixture
def queue():
    database = SQLiteCoordinationDatabase(None)
    try:
        yield SQLWorkQueue(database, lease_seconds=10, max_attempts={"jobs": 2})
    finally:
        database.close()


def work(item_id: str, queue_name: str = "jobs", **fields) -> NewWork:
    return NewWork(queue_name, item_id, "scenario", "kind", {}, **fields)


def test_each_stored_change_that_can_give_a_queue_an_item_is_announced_for_that_queue(queue) -> None:
    assert queue.announcements("jobs") == 0
    queue.append(work("a", serial_key="serial"))
    queue.append_many((work("b", serial_key="serial"), work("c", "other")))
    assert (queue.announcements("jobs"), queue.announcements("other")) == (2, 1)
    queue.request("jobs", "scenario", "kind", "requests", {})
    assert queue.announcements("jobs") == 3

    # A take, a start, a lease extension, progress and metadata give no worker an item.
    taken = queue.take("jobs", "w1", ["kind"])
    assert taken is not None and taken.id == "a"
    queue.start("jobs", "a", "w1")
    queue.extend_lease("jobs", "a", "w1")
    queue.append_progress("jobs", "a", "w1", {"step": 1}, number=0)
    queue.write_metadata("jobs", "a", "note", "kept")
    assert queue.announcements("jobs") == 3

    # The end of an item lets the next item of its serial key run.
    queue.finish("jobs", "a", "w1", {})
    assert queue.announcements("jobs") == 4
    taken = queue.take("jobs", "w1", ["kind"])
    assert taken is not None and taken.id == "b"
    queue.give_back("jobs", "b", "w1")
    assert queue.announcements("jobs") == 5
    assert queue.take("jobs", "w1", ["kind"]) is not None
    queue.fail("jobs", "b", "w1", "failed", retryable=False)
    assert queue.announcements("jobs") == 6
    queue.retry("jobs", "b")
    assert queue.announcements("jobs") == 7
    queue.cancel("jobs", "b", "cancelled")
    assert queue.announcements("jobs") == 8
    assert queue.cancel_items("other", ["c"], "cancelled") == 1
    assert queue.announcements("other") == 2


def test_a_change_that_is_not_stored_is_not_announced(queue) -> None:
    queue.append(work("a"))
    with pytest.raises(ReefError):
        queue.append(NewWork("jobs", "a", "scenario", "kind", {"other": "payload"}))
    assert queue.announcements("jobs") == 1


def test_a_transaction_announces_its_changes_when_it_is_stored(queue) -> None:
    with queue.transaction() as bound:
        bound.append(work("a"))
        bound.append(work("b", "other"))
        assert (queue.announcements("jobs"), queue.announcements("other")) == (0, 0), "nothing is stored yet"
    assert (queue.announcements("jobs"), queue.announcements("other")) == (1, 1)

    with pytest.raises(RuntimeError, match="undone"), queue.transaction() as bound:
        bound.append(work("c"))
        raise RuntimeError("undone")
    assert queue.read("jobs", "c") is None
    assert queue.announcements("jobs") == 1


def test_the_serving_requests_announce_their_changes_of_the_serving_queue(queue) -> None:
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

    with queue.transaction() as bound:
        bound_serving = SQLServedModels(bound, SQLControlLease(bound.database))
        bound_serving.request("other", serve_payload("b"), control_lease_number=control.number)
        assert queue.announcements(SERVING_QUEUE) == 3, "nothing is stored yet"
    assert queue.announcements(SERVING_QUEUE) == 4


def test_a_wait_for_work_ends_at_an_announcement_of_its_queue_and_at_its_time_limit(queue) -> None:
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
    queue.append(work("a"))
    waiting.join(timeout=5.0)
    assert not waiting.is_alive()

    # An announcement between the read of the count and the wait is not lost.
    started = time.monotonic()
    queue.wait_for_work("jobs", seen, 60.0)
    assert time.monotonic() - started < 5.0
