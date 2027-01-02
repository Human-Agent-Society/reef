"""Changes of one item on PostgreSQL, which read without a lock and write in one statement: what another change between
the two does to them."""

import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from sqlalchemy import delete

from reef.core.work.queue import NewWork
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase
from reef.storage.sql.coordination.work_queue import UNLOCKED_TRIES, SQLWorkQueue
from reef.storage.sql.coordination.work_queue_claims import (
    CANDIDATES,
    MAX_CLAIM_WAIT,
    UNLOCKED_CLAIMS,
    ClaimRequest,
)


def work(item_id: str, **values) -> NewWork:
    return NewWork("q", item_id, "s", "task", {}, **values)


@pytest.fixture
def queue(postgres_config):
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        yield SQLWorkQueue(database, lease_seconds=10)


def before_each(monkeypatch, queue, name, interfere):
    """Run ``interfere`` before each call of the method ``name`` of ``queue``, which comes after the unlocked read."""
    method = getattr(queue, name)
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(name)
        # The changes of ``interfere`` itself run to their end.
        monkeypatch.setattr(queue, name, method)
        interfere(len(calls))
        monkeypatch.setattr(queue, name, interrupted)
        return method(*args, **kwargs)

    monkeypatch.setattr(queue, name, interrupted)
    return calls


def test_the_usual_changes_open_no_transaction(queue, monkeypatch):
    queue.append_many([work("a"), work("b"), work("c")])
    monkeypatch.setattr(queue.database, "write_queues", lambda queues: pytest.fail(f"a transaction on {queues}"))
    for fair_group in (None, "id_prefix", "scenario"):
        taken = queue.take("q", "w", ["task"], fair_group=fair_group)
        queue.start("q", taken.id, "w", claim=taken)
        queue.append_progress("q", taken.id, "w", {"step": 1}, number=0, claim=taken)
        queue.write_metadata("q", taken.id, "note", 1)
        queue.finish("q", taken.id, "w", {}, claim=taken)
        queue.retry("q", taken.id)
        queue.cancel("q", taken.id, "stop")
    changes = queue.read_changes("q", 0)
    assert [(item.state, item.progress, item.metadata["note"]) for item in changes] == [
        ("failed", ({"step": 1},), 1)
    ] * 3


@pytest.mark.parametrize("times", [1, UNLOCKED_TRIES + 1])
def test_no_change_between_the_read_and_the_write_is_lost(queue, monkeypatch, times):
    queue.append(work("a"))

    def interfere(call):
        if call <= times:
            queue.write_metadata("q", "a", f"other{call}", call)

    calls = before_each(monkeypatch, queue.rows, "write_unchanged_item", interfere)
    saved = queue.write_metadata("q", "a", "mine", 0)
    # After its last try the change holds the counter, so nothing comes between.
    tries = min(times + 1, UNLOCKED_TRIES)
    assert len(calls) == tries
    assert saved.metadata == {"mine": 0, **{f"other{n}": n for n in range(1, min(times, tries) + 1)}}
    assert queue.read("q", "a") == saved


def test_a_worker_that_loses_its_item_after_the_read_cannot_finish_it(queue, monkeypatch):
    queue.append(work("a"))
    taken = queue.take("q", "w", ["task"])
    before_each(monkeypatch, queue.rows, "write_unchanged_item", lambda _: queue.cancel("q", "a", "stop"))
    with pytest.raises(WorkLeaseLostError):
        queue.finish("q", "a", "w", {}, claim=taken)
    assert (queue.read("q", "a").state, queue.read("q", "a").result) == ("failed", None)


@pytest.mark.parametrize("fair_group", [None, "id_prefix"])
def test_a_claim_takes_the_next_item_when_another_worker_took_the_first(queue, monkeypatch, fair_group):
    queue.append_many([work(name) for name in "abc"])
    before_each(
        monkeypatch,
        queue.claims,
        "claim_candidate",
        lambda _: queue.take("q", "other", ["task"], fair_group=fair_group),
    )
    taken = queue.take("q", "w", ["task"], fair_group=fair_group)
    assert (taken.id, taken.worker_id, taken.attempt_count) == ("b", "w", 1)
    assert queue.read("q", "a").worker_id == "other"


def test_a_claim_that_finds_each_item_taken_looks_under_the_lock(queue, monkeypatch):
    queue.append_many([work(f"{number:04}") for number in range((UNLOCKED_CLAIMS + 1) * CANDIDATES)])

    def take_all_read(_):
        for _ in range(CANDIDATES):
            queue.take("q", "other", ["task"])

    calls = before_each(monkeypatch, queue.claims, "claim_candidate", take_all_read)
    taken = queue.take("q", "w", ["task"])
    assert len(calls) == UNLOCKED_CLAIMS
    assert taken.id == f"{UNLOCKED_CLAIMS * CANDIDATES:04}"


def test_a_claim_sees_an_earlier_item_of_the_serial_key_that_was_queued_again(queue, monkeypatch):
    queue.append_many([work("first", serial_key="k"), work("second", serial_key="k")])
    queue.cancel("q", "first", "stop")
    before_each(monkeypatch, queue.claims, "take_locked", lambda _: queue.retry("q", "first"))
    assert queue.take("q", "w", ["task"]).id == "first"
    assert queue.take("q", "w", ["task"]) is None


@pytest.mark.parametrize("fair_group", [None, "scenario", "id_prefix"])
@pytest.mark.parametrize("seed", range(4))
def test_the_candidates_are_in_the_order_of_successive_claims(queue, fair_group, seed):
    rnd = random.Random(seed)
    for number in range(30):
        name = f"run:{rnd.randrange(4)}:{number}"
        queue.append(NewWork("q", name, f"s{rnd.randrange(3)}", "task", {}))
    for _ in range(rnd.randrange(12)):
        taken = queue.take("q", "w", ["task"])
        if rnd.random() < 0.4:
            queue.fail("q", taken.id, "w", "again", retryable=True, requeue_at_back=rnd.random() < 0.5)
    claim = ClaimRequest("q", "w", ["task"], None, None, (), fair_group, None)
    look = queue.claims.look(claim, queue.current_time())
    with queue.database.connection() as connection:
        expected = [row.item_id for row in connection.execute(queue.claims.candidates(claim), look)]
    # Under the lock, each claim reads the items again.
    taken_ids = []
    while (taken := queue.claims.take_locked(claim)) is not None:
        taken_ids.append(taken.id)
    assert expected == taken_ids


def while_the_counter_is_held(queue, seconds, operation):
    """Start ``operation``, hold the counter for ``seconds``, and return the time of the release and the result."""
    with ThreadPoolExecutor(1) as pool:
        with queue.transaction("q"):
            waiting = pool.submit(operation)
            time.sleep(seconds)
            assert not waiting.done()
            released = queue.current_time()
        return released, waiting.exception(10) or waiting.result()


def test_an_attempt_and_its_lease_start_after_a_long_wait_for_the_counter(queue):
    queue.append(work("a"))
    released, taken = while_the_counter_is_held(queue, MAX_CLAIM_WAIT + 0.3, lambda: queue.take("q", "w", ["task"]))
    # The estimate of the server's time can change by a little.
    assert min(taken.started_at, taken.attempt_started_at) >= released - 0.1
    assert taken.lease_expires_at >= released + queue.lease_seconds - 0.1


def test_a_lease_that_ends_during_the_wait_for_the_counter_writes_no_metadata(queue):
    then = queue.current_time() - queue.lease_seconds + 0.4
    queue.append(work("a"), now=then)
    taken = queue.take("q", "w", ["task"], now=then)
    _, error = while_the_counter_is_held(queue, 0.6, lambda: queue.write_metadata("q", "a", "note", 1, lease=taken))
    assert isinstance(error, WorkLeaseLostError)
    assert "note" not in queue.read("q", "a").metadata


def test_an_item_of_a_queue_without_a_counter_can_change(queue):
    queue.append(work("a"))
    with queue.database.connection(write=True) as connection:
        connection.execute(delete(queue.database.tables.queue_sequence))
    assert queue.take("q", "w", ["task"]).id == "a"
