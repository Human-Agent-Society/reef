"""The work queue: submission, claims, serial keys, retries, cancels, deletion and the backlog."""

import dataclasses
import hashlib
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import count, product
from pathlib import Path

import pytest
import sqlalchemy
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.queue import (
    ATTEMPT_STARTED_AT,
    DEFERRED_ATTEMPTS,
    HELD_STATES,
    OPEN_STATES,
    RUN_SCOPE,
    NewWork,
    WorkItem,
    WorkLogLine,
)
from reef.execution.workers import (
    ItemAttemptFailedError,
    ItemDeferredError,
)
from reef.storage.coordination.work_queue import (
    PrefixChanges,
    WorkBacklog,
    WorkConflictError,
    WorkLeaseLostError,
    WorkQueue,
)
from reef.storage.sql.coordination.database import (
    PostgresCoordinationDatabase,
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.schema import id_prefix
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.coordination.work_queue_claims import ClaimRequest
from reef.storage.sql.tables import IN_LIST_SIZE
from tests.support.guide_code_blocks import code_blocks
from tests.support.work_queue import FAILURE_MESSAGES, CapacityWorker, FailingWorker, job, stored_message, warnings_of


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_work_queue_that_an_earlier_reef_made_gets_the_later_indexes(backend, request, tmp_path):
    def opened():
        if backend == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            return PostgresCoordinationDatabase(url, schema=schema)
        return SQLiteCoordinationDatabase(tmp_path / "c")

    def index_names(database) -> set[str]:
        # Not the inspector of SQLAlchemy, which leaves out the indexes on expressions in SQLite.
        names, schema = "SELECT name FROM sqlite_master", database.tables.work_item.schema
        if schema is not None:
            names = f"SELECT indexname FROM pg_indexes WHERE schemaname = '{schema}'"
        with database.connection() as connection:
            return set(connection.exec_driver_sql(names).scalars())

    with closing(opened()) as database:
        SQLWorkQueue(database).append(job("j1"))
        # The tables of an earlier Reef: the same work_item, without the later indexes. SQLite has no index of the IDs
        # in code point order: its primary key is in that order.
        added = {"work_item_by_state", "work_item_by_lease", "work_item_by_scenario", "work_item_active_by_serial"}
        added |= {"work_item_held_by_serial", "work_item_fair_by_id_prefix", "work_item_fair_by_scenario"}
        if backend == "postgres":
            added.add("work_item_by_id")
        prefix = "" if database.tables.work_item.schema is None else f"{database.tables.work_item.schema}."
        with database.connection(write=True) as connection:
            for name in sorted(added):
                connection.exec_driver_sql(f"DROP INDEX {prefix}{name}")
        assert not added & index_names(database)
    with closing(opened()) as database:
        assert index_names(database) >= added
        assert SQLWorkQueue(database).take("jobs", "w1", ["training_job:tinker"]).id == "j1"


@pytest.mark.integration
def test_a_sqlite_read_transaction_keeps_one_snapshot_while_another_process_commits(tmp_path) -> None:
    with (
        closing(SQLiteCoordinationDatabase(tmp_path / "c")) as reading,
        closing(SQLiteCoordinationDatabase(tmp_path / "c")) as writing,
    ):
        SQLWorkQueue(writing).append(job("j1"))
        with SQLWorkQueue(reading).read_transaction() as snapshot:
            assert snapshot.read("jobs", "j1") is not None
            SQLWorkQueue(writing).append(job("j2"))
            assert snapshot.read("jobs", "j2") is None
        assert SQLWorkQueue(reading).read("jobs", "j2") is not None


@pytest.mark.integration
def test_prefix_changes_update_the_same_items_as_state_counts(open_coordination):
    queue = open_coordination().queue
    for item_id, scenario, kind in (
        ("e:1", "s", "rollout"),
        ("e:2", "s", "rollout"),
        ("e:3", "s", "rollout"),
        ("e:4", "other", "rollout"),
        ("e:5", "s", "template"),
        ("other:1", "s", "rollout"),
    ):
        queue.append(NewWork("q", item_id, scenario, kind, {"input": item_id}))
    queue.write_metadata("q", "e:2", "nested", {"waits": True})
    asked = {"scenario": "s", "kind": "rollout", "id_prefix": "e:"}
    for reader in (SQLWorkQueue, WorkQueue):
        first = reader.prefix_changes(queue, "q", 0, **asked)
        assert (first.count, [item.id for item in first.items]) == (3, ["e:1", "e:2", "e:3"])
        assert all(item.payload == {} for item in first.items)
        assert first.sequence == max(item.changed_sequence for item in first.items)
        assert reader.prefix_state_counts(queue, "q", **asked, marker="waits") == {"queued": (3, "e:3", False)}

    # Changes outside the selected scenario, kind or prefix do not advance this cursor.
    for key in ("e:4", "e:5", "other:1"):
        queue.write_metadata("q", key, "waits", True)
    seen = first.sequence
    assert queue.prefix_changes("q", seen, **asked) == PrefixChanges(3, (), seen)
    # Update in reverse order. Only the top-level boolean marker counts.
    queue.write_metadata("q", "e:3", "waits", 1)
    queue.take("q", "worker", ["rollout"])
    finished = queue.finish("q", "e:1", "worker", {})
    queue.write_metadata("q", "e:1", "waits", True)
    for reader in (SQLWorkQueue, WorkQueue):
        later = reader.prefix_changes(queue, "q", seen, **asked)
        assert (later.count, [item.id for item in later.items]) == (3, ["e:1", "e:3"])
        assert later.items[0].metadata == {**finished.metadata, "waits": True}
        assert later.items[1].metadata == {"waits": 1}
        assert all(item.payload == {} and item.changed_sequence > seen for item in later.items)
        assert later.sequence == max(item.changed_sequence for item in later.items)
        cached = {item.id: item for item in (*first.items, *later.items)}
        assert tuple(cached.values()) == queue.items("q", **asked, payload=False)
        assert reader.prefix_state_counts(queue, "q", **asked, marker="waits") == {
            "finished": (1, "e:1", True),
            "queued": (2, "e:3", False),
        }


@settings(max_examples=16, deadline=None)
@given(
    st.text(" \t\n\u2002", min_size=1, max_size=5),
    st.one_of(st.none(), st.integers(), st.binary(max_size=8)),
    st.one_of(st.booleans(), st.integers(max_value=-1), st.floats(), st.none()),
)
@example(" ", None, -1)
@example("\t", 1, True)
def test_prefix_queries_validate_each_field_but_allow_literal_spaces_in_a_prefix(space, invalid, cursor):
    prefix = "run" + space
    item_id = prefix + "1"
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        queue.append(NewWork("q", item_id, "s", "job"))
        queue.append(NewWork("q", "run2", "s", "job"))
        with pytest.raises(ValueError, match="id"):
            queue.append(NewWork("q", space + "bad-id" + space, "s", "job"))

        fields = {"queue": "q", "scenario": "s", "kind": "job", "id_prefix": prefix}
        for reader in (SQLWorkQueue, WorkQueue):
            assert reader.prefix_state_counts(queue, **fields, marker="waits") == {"queued": (1, item_id, False)}
            changed = reader.prefix_changes(queue, **fields, after_sequence=0)
            assert [item.id for item in changed.items] == [item_id]
            for field, value in product(fields, ("", invalid, space + "bad", "bad" + space)):
                if field == "id_prefix" and isinstance(value, str) and value:
                    continue
                bad = {**fields, field: value}
                with pytest.raises(ValueError, match=field):
                    reader.prefix_state_counts(queue, **bad, marker="waits")
                with pytest.raises(ValueError, match=field):
                    reader.prefix_changes(queue, **bad, after_sequence=0)
            with pytest.raises(ValueError, match="marker"):
                reader.prefix_state_counts(queue, **fields, marker=invalid)
            with pytest.raises(ValueError, match="after_sequence"):
                reader.prefix_changes(queue, **fields, after_sequence=cursor)


@pytest.mark.integration
def test_bulk_reads_preserve_order_and_duplicates_and_skip_missing_items(open_coordination):
    queue = open_coordination().queue
    first = queue.append(NewWork("jobs", "a", "s", "rollout", {"tree": {"files": {"a.md": "x" * 1000}}}))
    second = queue.append(NewWork("jobs", "b", "s", "rollout", {"task_index": 4}))
    queue.append(NewWork("other", "missing", "s", "rollout", {}))

    def check(items: tuple[WorkItem, WorkItem]) -> None:
        for payload in (True, False):
            stored = {item.id: item if payload else dataclasses.replace(item, payload={}) for item in items}
            assert queue.items("jobs", payload=payload) == tuple(stored.values())
            assert queue.items("jobs", id_prefix="b", payload=payload) == (stored["b"],)
            for ids in ([], ["missing"], ["b", "missing", "a", "b"], ["a", "a", "b"]):
                expected = tuple(stored[key] for key in ids if key in stored)
                assert queue.read_items("jobs", ids, payload=payload) == expected
                assert WorkQueue.read_items(queue, "jobs", ids, payload=payload) == expected
        assert queue.read_items("jobs", ["b", "a"]) == items[::-1]

    check((first, second))
    claimed = queue.take("jobs", "worker", ["rollout"])
    assert claimed is not None and claimed.id == "a"
    cancelled = queue.cancel("jobs", "b", "superseded")
    assert cancelled is not None and (cancelled.state, cancelled.error) == ("failed", "superseded")
    check((claimed, cancelled))
    finished = queue.finish("jobs", "a", "worker", {"score": 0.75}, claim=claimed)
    assert (finished.state, finished.result) == ("finished", {"score": 0.75})
    check((finished, cancelled))


def test_the_items_of_an_id_prefix_are_the_items_whose_id_starts_with_it(open_coordination):
    queue = open_coordination().queue
    for item_id in ("rollout:e1:0", "rollout:e1:1", "rollout:e10:0", "rollout:e1;0", "Rollout:e1:2"):
        queue.append(job(item_id, serial_key=None))
    assert [item.id for item in queue.items("jobs", id_prefix="rollout:e1:")] == ["rollout:e1:0", "rollout:e1:1"]
    assert [item.id for item in queue.items("jobs", scenario="other", id_prefix="rollout:e1:")] == []
    with pytest.raises(ValueError, match="id_prefix"):
        queue.items("jobs", id_prefix="")


@pytest.mark.property
def test_queue_views_agree_with_creation_and_change_order_across_page_boundaries(open_coordination):
    queue = open_coordination().queue
    states = ("queued", "assigned", "running", "finished", "failed")
    cases = count()

    @settings(max_examples=8, deadline=None)
    @given(st.lists(st.sampled_from(states), min_size=1, max_size=7), st.integers(1, 4))
    @example(["finished", "assigned", "queued"], 2)
    @example(["failed", "queued"], 1)
    def check(history, size):
        name = f"jobs-{next(cases)}"
        # Leave the unclaimed items at the tail so each earlier take has a known target.
        expected = sorted(history, key=lambda state: state == "queued")
        ids = [f"rollout:{i}" for i in range(len(expected))]
        for index, (key, state) in enumerate(zip(ids, expected, strict=True)):
            queue.append(NewWork(name, key, "s", "rollout", {"value": index}), now=0)
            if state == "failed":
                cancelled = queue.cancel(name, key, "stopped")
                assert cancelled.started_at is None and cancelled.ended_at is not None
            elif state != "queued":
                assert queue.take(name, "worker", ["rollout"], now=1).id == key
                if state == "running":
                    queue.start(name, key, "worker", now=2)
                elif state == "finished":
                    queue.finish(name, key, "worker", {"ok": True}, now=2)
        other = queue.append(NewWork(name, "rollout:other", "other", "rollout", {}))
        queue.append(NewWork(name, "rollout:train", "s", "train", {}))
        queue.append(NewWork(name, "other", "s", "rollout", {}))

        filters = {"scenario": "s", "kind": "rollout", "id_prefix": "rollout:"}
        rows = queue.items(name, **filters)
        assert [(row.id, row.state) for row in rows] == list(zip(ids, expected, strict=True))
        assert [row.payload for row in rows] == [{"value": i} for i in range(len(ids))]
        for selected in (("assigned", "assigned"), ("queued", "finished"), ("running",)):
            assert queue.items(name, **filters, states=selected) == tuple(r for r in rows if r.state in selected)
        # Metadata on a row already seen must only move its change cursor.
        after = 0
        for start in range(0, len(rows), size):
            page = queue.items(name, **filters, payload=False, limit=size, after_sequence=after)
            assert page == tuple(dataclasses.replace(r, payload={}) for r in rows[start : start + size])
            after = page[-1].created_sequence
            if start == 0:
                queue.write_metadata(name, ids[0], "observed", True)
        assert queue.items(name, **filters, after_sequence=after) == ()
        changes = queue.read_changes(name, 0)
        assert [r.id for r in changes] == [*ids[1:], other.id, "rollout:train", "other", ids[0]]
        assert queue.read_changes(name, rows[-1].changed_sequence) == changes[-4:]
        assert queue.read_changes(name, changes[-1].changed_sequence) == ()

        scoped = {"scenario": "s", "kind": "rollout"}
        assert queue.counts(name, **scoped) == {s: expected.count(s) + (s == "queued") for s in states}
        assert [r.id for r in queue.page(name, **scoped, state="failed")] == [
            key for key, state in reversed(list(zip(ids, expected, strict=True))) if state == "failed"
        ]
        newest = ["other", *reversed(ids)]
        before = None
        for start in range(0, len(newest), size):
            page = queue.page(name, **scoped, before_sequence=before, limit=size)
            assert [r.id for r in page] == newest[start : start + size]
            before = page[-1].created_sequence
        assert queue.page(name, **scoped, before_sequence=before) == ()

    check()
    for bad in ((), "queued", b"queued", ("queued", "unknown"), [["queued"]]):
        with pytest.raises(ValueError):
            queue.items("jobs", states=bad)
    with pytest.raises(ValueError, match="after_sequence"):
        queue.items("jobs", after_sequence=-1)
    with pytest.raises(ValueError, match="limit"):
        queue.items("jobs", limit=0)
    for kwargs in ({"state": "missing"}, {"limit": 0}, {"before_sequence": 0}):
        with pytest.raises(ValueError):
            queue.page("jobs", scenario="s", **kwargs)


@pytest.mark.property
def test_restarts_delay_work_without_spending_retries_or_run_time(open_coordination):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    cases = count()

    @settings(max_examples=8, deadline=None)
    @given(st.lists(st.integers(0, 60), max_size=5), st.booleans())
    @example([0, 0, 0], True)
    @example([59], False)
    @example([], False)
    def check(delays, expire):
        key = f"job-{next(cases)}"
        added = queue.append(job(key), now=1)
        assert (added.created_at, added.started_at, added.ended_at) == (1, None, None)
        take = partial(queue.take, "jobs", kinds=[added.kind])
        now = 2
        for number, delay in enumerate(delays, 1):
            worker = f"worker-{number}"
            held = take(worker, now=now)
            assert (held.id, held.attempt_count, held.started_at) == (key, number, now)
            if delay:
                reason = "waiting for capacity"
                returned = queue.give_back("jobs", key, worker, now=now, available_at=now + delay, error=reason)
                assert returned.available_at == now + delay
                assert take(worker, now=now + delay - 1) is None
            else:
                reason = "the worker stopped"
                returned = queue.give_back("jobs", key, worker, now=now)
            assert (returned.state, returned.error, returned.started_at, returned.ended_at) == (
                "queued",
                reason,
                None,
                None,
            )
            assert (returned.attempt_count, returned.stopped_attempt_count) == (number, number)
            with pytest.raises(WorkLeaseLostError):
                queue.give_back("jobs", key, worker, now=now)
            now += max(1, delay)

        first = take("first", now=now)
        assert (first.attempt_count, first.started_at) == (len(delays) + 1, now)
        with pytest.raises(ValueError):
            queue.give_back("jobs", key, "first", now=now, available_at=math.inf)
        assert queue.read("jobs", key) == first
        failed = queue.fail("jobs", key, "first", "transient", retryable=True, now=now + 1)
        assert (failed.state, failed.started_at, failed.ended_at) == ("queued", now, None)
        last = take("last", now=now + 2)
        assert (last.attempt_count, last.started_at, last.attempt_started_at) == (len(delays) + 2, now, now + 2)
        if expire:
            end = last.lease_expires_at + 1
            (done,) = queue.maintenance.requeue_expired(now=end)
            assert done.state == "failed"
        else:
            end = now + 3
            done = queue.finish("jobs", key, "last", {}, now=end)
            assert done.state == "finished"
        assert (done.id, done.started_at, done.ended_at) == (key, now, end)

    check()


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.booleans(), min_size=2, max_size=6), st.integers(1, 4))
def test_replaying_old_retry_plans_preserves_each_newer_success_or_failure(outcomes, replays):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        row = queue.append(job("work"))
        for attempt, success in enumerate(outcomes, 1):
            taken = queue.take("jobs", "worker", [row.kind])
            assert taken.attempt_count == attempt
            if success:
                ended = queue.finish("jobs", row.id, "worker", {"attempt": attempt})
            else:
                ended = queue.fail("jobs", row.id, "worker", "failure", retryable=False)
            for previous in range(1, attempt):
                assert queue.retry("jobs", row.id, expected_attempt=previous, metadata={"stale": True}) == ended
            assert queue.read("jobs", row.id) == ended
            if attempt < len(outcomes):
                for _ in range(replays):
                    queued = queue.retry("jobs", row.id, expected_attempt=attempt)
                    assert queued.state == "queued"
                    assert queued.attempt_count == attempt


def test_retry_replays_only_the_expected_attempt(open_coordination):
    queue = open_coordination().queue
    row = queue.append(job("work"))
    for attempt in (1, 2):
        taken = queue.take("jobs", "worker", [row.kind])
        assert taken.attempt_count == attempt
        finished = queue.finish("jobs", row.id, "worker", {"attempt": attempt})
        replay = queue.retry("jobs", row.id, expected_attempt=1, metadata={"selected": attempt})
        if attempt == 1:
            assert replay.state == "queued"
        else:
            assert replay == finished == queue.read("jobs", row.id)
            assert replay.metadata["selected"] == 1


@pytest.mark.property
def test_deferred_claims_are_fenced_across_expiry_and_producer_retry(open_coordination, monkeypatch):
    queue = open_coordination().queue
    assert WorkItem("jobs", "b", "s", "k", {}, attempt_count=3, stopped_attempt_count=3).deferred_attempt_count == 0
    cases = count()

    @settings(max_examples=6, deadline=None)
    @given(st.lists(st.booleans(), min_size=1, max_size=5), st.integers(1, 100))
    @example([True, False], 30)
    def check(refusals, wait):
        key = f"job-{next(cases)}"
        job_row = queue.append(job(key), now=0)
        take = partial(queue.take, "jobs", "w", [job_row.kind])
        give_back = partial(queue.give_back, "jobs", key, "w")
        now = 1
        deferred = 0
        for i, refused in enumerate(refusals, 1):
            attempt = take(now=now)
            if refused:
                item = give_back(
                    now=now,
                    available_at=now + wait,
                    error="waiting for capacity",
                    deferred=True,
                    attempt=attempt.attempt_count,
                )
                deferred += 1
            else:
                item = give_back(now=now)
            assert (item.stopped_attempt_count, item.deferred_attempt_count) == (i, deferred)
            assert item.started_at is None and item.attempt_started_at == now
            if deferred:
                assert item.metadata == {DEFERRED_ATTEMPTS: deferred, ATTEMPT_STARTED_AT: {"attempt": i, "at": now}}
            now += wait

        expired = take(now=now)
        queue.maintenance.requeue_expired(now=now + 11)
        monkeypatch.setattr(queue.database, "current_time", lambda: now + 12)
        newer = take()
        with pytest.raises(WorkLeaseLostError):
            give_back(deferred=True, attempt=expired.attempt_count)
        FailingWorker(queue, ItemDeferredError("waiting for capacity")).defer(expired, "waiting for capacity")
        assert queue.read("jobs", key) == newer
        assert (newer.stopped_attempt_count, newer.deferred_attempt_count) == (len(refusals), deferred)
        parked = give_back(available_at=now + 100, error="parked", deferred=True, final=True, metadata={"x": True})
        assert (parked.state, parked.ended_at, parked.available_at) == ("failed", now + 12, now + 100)
        assert (parked.stopped_attempt_count, parked.deferred_attempt_count, parked.metadata["x"]) == (
            len(refusals) + 1,
            deferred + 1,
            True,
        )
        relabelled = queue.relabel_failed("jobs", key, "stopped", {"x": False})
        assert (relabelled.state, relabelled.error, relabelled.metadata["x"]) == ("failed", "stopped", False)
        assert relabelled.ended_at == now + 12 and queue.relabel_failed("jobs", "missing", "stopped", {}) is None
        with pytest.raises(ValueError, match=RUN_SCOPE):
            queue.relabel_failed("jobs", key, "stopped", {RUN_SCOPE: None})
        queue.write_metadata("jobs", key, "x", True)

        retried = queue.retry("jobs", key, keep_deferrals=True, metadata={"x": False})
        assert (retried.state, retried.deferred_attempt_count, retried.metadata["x"]) == (
            "queued",
            deferred + 1,
            False,
        )
        assert queue.relabel_failed("jobs", key, "stopped", {"x": True}) == retried == queue.read("jobs", key)
        take()
        queue.fail("jobs", key, "w", "failed", retryable=False)
        assert queue.retry("jobs", key).deferred_attempt_count == 0
        claim = take()
        assert DEFERRED_ATTEMPTS not in claim.metadata
        queue.finish("jobs", key, "w", {}, claim=claim)

    check()


@pytest.mark.property
def test_only_the_current_claim_can_set_attempt_scope_and_run_clocks(open_coordination):
    queue = open_coordination().queue
    cases = count()

    @settings(max_examples=6, deadline=None)
    @given(st.lists(st.booleans(), min_size=2, max_size=5), st.integers(3, 1000))
    @example([True, False], 40)
    def check(deferrals, delay):
        key = f"job-{next(cases)}"
        item = queue.append(job(key), now=0)
        take = partial(queue.take, "jobs", "w", [item.kind])
        give_back = partial(queue.give_back, "jobs", key, "w")
        fail = partial(queue.fail, "jobs", key, "w", "failed")

        previous = item
        now = 10
        for i, deferred in enumerate([*deferrals, True]):
            scope = None if i % 2 else f"directory-{i}"
            held = take(now=now, run_scope=scope)
            assert held.run_scope == scope
            assert (held.started_at, held.attempt_started_at) == (now, now)
            if scope is None:
                # A legacy worker might leave the preceding claim's metadata in place.
                assert dataclasses.replace(held, metadata=previous.metadata).run_scope is None
            else:
                with pytest.raises(ValueError, match="reserved"):
                    fail(now=now, retryable=True, claim=held, metadata={RUN_SCOPE: "other"})
                assert queue.read("jobs", key) == held
            previous = held
            final = i == len(deferrals)
            returned = give_back(now=now + 2, available_at=now + delay, deferred=deferred, final=final)
            assert (returned.started_at, returned.attempt_started_at) == (None, now)
            assert (returned.state, returned.ended_at) == (("failed", now + 2) if final else ("queued", None))
            now += delay

        queue.retry("jobs", key, now=now, keep_deferrals=True)
        anchor = now + delay
        assert take(now=anchor).started_at == anchor
        failed = fail(now=anchor + 1, retryable=True)
        assert (failed.state, failed.started_at, failed.attempt_started_at) == ("queued", anchor, anchor)
        later = take(now=anchor + delay)
        assert (later.started_at, later.attempt_started_at) == (anchor, anchor + delay)
        deferred_again = give_back(now=anchor + delay + 1, deferred=True)
        assert (deferred_again.started_at, deferred_again.attempt_started_at) == (anchor, anchor + delay)
        now = anchor + 2 * delay
        last = take(now=now)
        assert (last.started_at, last.attempt_started_at) == (anchor, now)
        done = queue.finish("jobs", key, "w", {"ok": True}, now=now + 1)
        assert (done.started_at, done.attempt_started_at, done.ended_at) == (anchor, now, now + 1)
        protected = {RUN_SCOPE: "other", ATTEMPT_STARTED_AT: {"attempt": last.attempt_count, "at": 1}}
        for field, value in protected.items():
            with pytest.raises(ValueError, match="reserved"):
                queue.write_metadata("jobs", key, field, value)
            with pytest.raises(ValueError, match="reserved"):
                queue.retry("jobs", key, now=now + 2, metadata={field: value})
            with pytest.raises(ValueError, match="reserved"):
                ItemAttemptFailedError(RuntimeError("failed"), {field: value})
            assert queue.read("jobs", key) == done
        queue.retry("jobs", key, now=now + 2)
        current = take(now=now + 3)
        for field in protected:
            with pytest.raises(ValueError, match="reserved"):
                fail(retryable=True, claim=current, metadata={field: None})
            with pytest.raises(ValueError, match="reserved"):
                give_back(claim=current, metadata={field: None})
            assert queue.read("jobs", key) == current
        ended = fail(retryable=False, claim=current, now=now + 4)
        for field in protected:
            with pytest.raises(ValueError, match="reserved"):
                queue.relabel_failed("jobs", key, "stopped", {field: None})
            assert queue.read("jobs", key) == ended

        legacy = dataclasses.replace(last, metadata={})
        assert legacy.attempt_started_at is None and item.attempt_started_at is None
        assert dataclasses.replace(legacy, attempt_count=1, stopped_attempt_count=0).attempt_started_at == anchor

    check()


@pytest.mark.property
def test_workers_take_the_oldest_eligible_job_and_serialize_shared_keys(open_coordination):
    queue = open_coordination().queue
    kinds = ["training_job:tinker", "training_job:slime"]
    cases = count()

    @settings(max_examples=8, deadline=None)
    @given(st.lists(st.sampled_from(["s", "t", None]), min_size=1, max_size=7), st.booleans())
    @example(["s", "s", "t"], False)
    @example(["s", None], True)
    def check(keys, mixed):
        name = f"jobs-{next(cases)}"
        pending = {}
        for i, key in enumerate(keys):
            kind = kinds[i % 2] if mixed else kinds[0]
            queue.append(NewWork(name, str(i), key or "s", kind, {}, serial_key=key), now=0)
            pending[str(i)] = key
        assert queue.take(name, "worker", ["training_job:other"], now=1) is None
        while pending:
            active = {}
            for item_id, key in list(pending.items()):
                if key is not None and key in active.values():
                    continue
                worker = f"w-{item_id}"
                held = queue.take(name, worker, kinds, now=1)
                assert (held.id, held.state, held.worker_id) == (item_id, "assigned", worker)
                assert (held.lease_expires_at, held.attempt_count) == (11, 1)
                queue.start(name, item_id, worker, now=2)
                active[item_id] = pending.pop(item_id)
            assert queue.take(name, "extra", kinds, now=2) is None
            for item_id in reversed(active):
                worker = f"w-{item_id}"
                step = {"step": 1, "job": item_id}
                record = partial(queue.append_progress, name, item_id, worker, now=2)
                current = record(step, number=0)
                assert record(step, number=0) == current
                with pytest.raises(ValueError, match="skips"):
                    record({"step": 3}, number=2)
                with pytest.raises(WorkLeaseLostError):
                    queue.finish(name, item_id, "wrong", {}, now=3)
                assert queue.read(name, item_id) == current
                done = queue.finish(name, item_id, worker, {"ok": True}, now=3)
                assert done.final and done.state == "finished" and done.result == {"ok": True}
                assert done.worker_id is None and done.progress == (step,)
        assert queue.counts(name, scenario="s")["finished"] == len(keys) - keys.count("t")
        assert queue.take(name, "extra", kinds, now=4) is None

    check()


@pytest.mark.integration
def test_idempotent_replays_preserve_the_current_claim_and_terminal_result(open_coordination):
    queue = open_coordination().queue
    work = job("a")

    def check_replay(current):
        assert queue.append(work) == current
        with pytest.raises(WorkConflictError):
            queue.append(dataclasses.replace(work, payload={"input": "other"}))
        assert queue.read("jobs", "a") == current

    check_replay(queue.append(work))
    claim = queue.take("jobs", "w", [work.kind])
    check_replay(claim)
    finished = queue.finish("jobs", work.id, "w", {"value": 1}, claim=claim)
    check_replay(finished)
    assert queue.take("jobs", "w", [work.kind]) is None


@pytest.mark.property
def test_renewal_moves_only_expiry_then_reassignment_fences_the_expired_attempt(open_coordination, monkeypatch):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    cases = count()

    def refuse_counter(queues):
        raise AssertionError(f"renewal locked the counters of {queues}")

    @settings(max_examples=8, deadline=None)
    @given(st.lists(st.integers(-2, 9), min_size=1, max_size=5), st.sampled_from(["worker", "replacement"]))
    @example([5], "worker")
    @example([5, -1, 8], "replacement")
    def check(intervals, worker):
        key = f"job-{next(cases)}"
        item = queue.append(job(key), now=0)
        first = queue.take("jobs", "worker", [item.kind], now=0)
        now, expiry = 0, 10
        with monkeypatch.context() as patch:
            patch.setattr(queue.database, "write_queues", refuse_counter)
            for interval in intervals:
                now += interval
                expiry = max(expiry, now + 10)
                extended = queue.extend_lease("jobs", key, "worker", now=now)
                assert extended == dataclasses.replace(first, lease_expires_at=expiry) == queue.read("jobs", key)
                assert queue.read_changes("jobs", first.changed_sequence) == ()

        assert not queue.maintenance.requeue_expired(now=expiry)
        (returned,) = queue.maintenance.requeue_expired(now=expiry + 1)
        assert (returned.id, returned.state, returned.ended_at) == (key, "queued", None)
        with pytest.raises(WorkLeaseLostError):
            queue.extend_lease("jobs", key, "worker", now=expiry + 1)
        monkeypatch.setattr(queue.database, "current_time", lambda: expiry + 2)
        new = queue.take("jobs", worker, [item.kind])
        assert (new.worker_id, new.attempt_count, new.attempt_started_at) == (worker, 2, expiry + 2)
        with pytest.raises(WorkLeaseLostError):
            queue.write_metadata("jobs", key, "content", "old", lease=("worker", first.attempt_count))
        with pytest.raises(WorkLeaseLostError):
            queue.append_progress("jobs", key, "worker", {"content": "old"}, number=0, attempt=first.attempt_count)
        assert queue.read("jobs", key) == new
        saved = queue.write_metadata("jobs", key, "content", "new", lease=(worker, new.attempt_count))
        assert saved.metadata["content"] == "new"
        saved = queue.append_progress("jobs", key, worker, {"content": "new"}, number=0, attempt=new.attempt_count)
        assert saved.progress == ({"content": "new"},)
        (ended,) = queue.maintenance.requeue_expired(now=expiry + 13)
        assert (ended.id, ended.state, ended.ended_at) == (key, "failed", expiry + 13)
        assert ended.progress == saved.progress and ended.metadata["content"] == "new"

    check()


def test_the_expired_items_of_all_queues_return_in_one_update(open_coordination):
    queue = open_coordination(max_attempts={"checks": 1}).queue
    # Both queues have an item "a": the queue and the ID together name an item.
    queue.append_many([job(item_id, serial_key=None) for item_id in ("a", "b", "live")], now=0)
    queue.append(NewWork("checks", "a", "s", "check", {"text": "input"}), now=0)
    for name, kind in (("jobs", "training_job:tinker"), ("jobs", "training_job:tinker"), ("checks", "check")):
        queue.take(name, "w1", [kind], now=0, run_scope="scope")
    queue.append_progress("jobs", "a", "w1", {"step": 1}, number=0, now=1)
    live = queue.take("jobs", "w2", ["training_job:tinker"], now=10)
    updates: list[str] = []

    def record_update(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("UPDATE") and "work_item" in statement:
            updates.append(statement)

    engine = queue.database.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", record_update)
    try:
        requeued = queue.maintenance.requeue_expired(now=16)
        assert queue.maintenance.requeue_expired(now=16) == ()
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", record_update)

    assert len(updates) == 1
    assert {(item.queue, item.id): (item.state, item.ended_at) for item in requeued} == {
        ("jobs", "a"): ("queued", None),
        ("jobs", "b"): ("queued", None),
        ("checks", "a"): ("failed", 16),
    }
    # Each returned item is the stored one, and the changes of a queue have consecutive numbers.
    assert all(queue.read(item.queue, item.id) == item for item in requeued)
    first = live.changed_sequence + 1
    assert [item.changed_sequence for item in requeued if item.queue == "jobs"] == [first, first + 1]
    assert queue.read("jobs", "live") == live


@pytest.mark.integration
def test_retryable_failures_requeue_exactly_until_each_attempt_limit(open_coordination):
    for limit in (1, 2, 4):
        queue = open_coordination(max_attempts={"jobs": limit}).queue
        work = job(f"job-{limit}")
        queue.append(work, now=0)
        for attempt in range(1, limit + 1):
            worker = f"w-{attempt}"
            claim = queue.take("jobs", worker, [work.kind], now=2 * attempt)
            assert claim.id == work.id and claim.attempt_count == attempt
            result = queue.fail("jobs", work.id, worker, "transient", retryable=True, now=2 * attempt + 1)
            assert result.state == ("failed" if attempt == limit else "queued")
            assert result.error == "transient"
        assert queue.take("jobs", "late", [work.kind], now=1000) is None


@pytest.mark.property
def test_request_generations_coalesce_until_claim_and_retention_uses_the_finish_time(open_coordination):
    queue = open_coordination().queue
    cases = count()

    @settings(max_examples=7, deadline=None)
    @given(st.lists(st.integers(1, 4), min_size=2, max_size=5), st.integers(-1000, 1000))
    @example([2, 1], 1)
    def check(bursts, run):
        name = f"data-{next(cases)}"
        key = "record_copy:s"
        request = partial(queue.request, name, "s", "record_copy", key, {})
        current = request(now=0)
        assert current.serial_key == key and current.id.startswith(key + ":")
        seen = {current.id}
        for i, size in enumerate(bursts):
            now = 10 * i
            for n in range(size):
                assert request(now=now + n).id == current.id
            held = queue.take(name, "worker", ["record_copy"], now=now + 4)
            assert held.id == current.id
            following = request(now=now + 5)
            assert following.id not in seen and following.state == "queued"
            assert queue.take(name, "other", ["record_copy"], now=now + 5) is None
            seen.add(following.id)
            done = queue.finish(name, held.id, "worker", {"ok": True}, now=now + 6)
            note = partial(queue.write_metadata, name, held.id, "experiment", {"run_id": run})
            noted = note()
            assert noted.metadata == {"experiment": {"run_id": run}, ATTEMPT_STARTED_AT: {"attempt": 1, "at": now + 4}}
            assert noted.changed_sequence > done.changed_sequence
            assert note() == noted
            tagged = queue.write_metadata(name, held.id, "other", i)
            assert tagged.metadata == {**noted.metadata, "other": i}
            assert (tagged.state, tagged.result, tagged.ended_at) == ("finished", {"ok": True}, now + 6)
            assert queue.maintenance.delete_final(finished_before=now + 6) == 0
            assert queue.read(name, held.id) == tagged
            assert queue.maintenance.delete_final(finished_before=now + 7) == 1
            assert queue.read(name, held.id) is None and note() is None
            assert queue.items(name) == (following,)
            current = following

    check()


@pytest.mark.integration
def test_repeated_requests_only_write_to_advance_the_deadline(open_coordination, monkeypatch):
    queue = open_coordination().queue
    request = partial(queue.request, "data", "s", "record_copy", "record_copy:s", {})
    queue.append(NewWork("data", "pass-2", "s", "record_copy", {}, available_at=60), now=0)
    plans = []
    if isinstance(queue.database, SQLiteCoordinationDatabase):

        @sqlalchemy.event.listens_for(queue.database.engine, "before_cursor_execute")
        def explain(connection, cursor, statement, parameters, context, executemany):
            if statement.startswith("SELECT") and "work_item.serial_key =" in statement:
                plan = cursor.execute("EXPLAIN QUERY PLAN " + statement, parameters).fetchall()
                plans.append(" ".join(row[-1] for row in plan))

    first = request(available_at=60, now=0)
    assert first.available_at == 60
    assert queue.take("data", "w", ["record_copy"], now=1) is None

    def forbid_write(*args, **kwargs):
        raise AssertionError("a queued item already covers the requested time")

    with monkeypatch.context() as patch:
        patch.setattr(queue.database, "write_queues", forbid_write)
        assert request(available_at=90, now=1) == request(available_at=60, now=1) == first
    earlier = request(available_at=5, now=2)
    assert (earlier.id, earlier.available_at) == (first.id, 5)
    moved = request(now=3)
    assert (moved.id, moved.available_at) == (first.id, 3)
    if isinstance(queue.database, SQLiteCoordinationDatabase):
        assert plans and all("work_item_active_by_serial" in plan for plan in plans)
    assert queue.take("data", "w", ["record_copy"], now=3).id == first.id
    assert queue.take("data", "w", ["record_copy"], now=59) is None
    assert queue.take("data", "w", ["record_copy"], now=60).id == "pass-2"


@pytest.mark.property
def test_expiry_sweep_warns_once_for_exhausted_jobs_and_reclaims_only_eligible_work(caplog):
    @settings(max_examples=6, deadline=None)
    @given(st.lists(st.sampled_from(["exhausted", "retry", "live"]), min_size=1, max_size=7))
    @example(["exhausted"])
    @example(["retry", "live", "exhausted", "exhausted"])
    def check(states):
        caplog.clear()
        with closing(SQLiteCoordinationDatabase(None)) as database:
            queue = SQLWorkQueue(database, lease_seconds=10, max_attempts={"jobs": 2})
            for i, state in enumerate(states):
                item = queue.append(job(str(i), serial_key=None), now=0)
                if state == "exhausted":
                    queue.take("jobs", "first", [item.kind], now=0)
                    queue.fail("jobs", item.id, "first", "retry", retryable=True, now=1)
                held = queue.take("jobs", "other", [item.kind], now=time.time() if state == "live" else 2)
                assert held.id == item.id
            worker = CapacityWorker(queue, frozenset())
            with caplog.at_level(logging.WARNING, logger="reef.execution.workers"):
                for _ in range(states.count("retry")):
                    assert worker.run_once()
                assert not worker.run_once()
                worker.requeue_expired()
            expected = {"retry": "finished", "live": "assigned", "exhausted": "failed"}
            assert [item.state for item in queue.items("jobs")] == [expected[state] for state in states]
            assert sorted(warnings_of(caplog)) == [
                f"work item jobs/{i} of scenario s failed: the worker's lease expired"
                for i, state in enumerate(states)
                if state == "exhausted"
            ]

    check()


@pytest.mark.integration
def test_bulk_cancel_resumes_after_a_partial_commit_without_renumbering_or_touching_final_items(open_coordination):
    queue = open_coordination().queue
    ids = [f"item-{index:04d}" for index in range(IN_LIST_SIZE + 3)]
    queue.append_many([job(item_id, serial_key=None) for item_id in ids], now=0)
    queue.take("jobs", "w1", ["training_job:tinker"], now=1)
    done = queue.finish("jobs", ids[0], "w1", {"ok": True}, now=2)
    held = queue.take("jobs", "w2", ["training_job:tinker"], now=3)
    other = queue.append(NewWork("other", ids[2], "s", "training_job:tinker", {}), now=4)
    requested = [*reversed(ids), ids[5], "missing"]
    updates = count()

    def interrupt(connection, cursor, statement, parameters, context, executemany):
        if context.isupdate and "work_item" in statement and next(updates) == 1:
            raise OSError("second batch interrupted")

    engine = queue.database.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", interrupt)
    try:
        with pytest.raises(OSError, match="second batch interrupted"):
            queue.cancel_items("jobs", requested, "cancelled")
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", interrupt)
    committed = queue.read_changes("jobs", held.changed_sequence, limit=len(ids))
    assert [item.id for item in committed] == requested[:IN_LIST_SIZE]
    assert queue.read("jobs", held.id) == held
    assert queue.cancel_items("jobs", requested, "cancelled") == len(ids) - 1 - len(committed)
    assert queue.read("jobs", ids[0]) == done and queue.read("other", ids[2]) == other
    cancelled = queue.read_items("jobs", ids[1:])
    assert {(item.state, item.error, item.worker_id, item.lease_expires_at) for item in cancelled} == {
        ("failed", "cancelled", None, None)
    }
    assert all(item.ended_at is not None and item.cancelled for item in cancelled)
    changes = queue.read_changes("jobs", held.changed_sequence, limit=len(ids))
    assert changes[: len(committed)] == committed
    assert [item.id for item in changes] == list(reversed(ids[1:]))
    assert [item.changed_sequence for item in changes] == list(
        range(held.changed_sequence + 1, held.changed_sequence + len(ids))
    )
    with pytest.raises(WorkLeaseLostError):
        queue.extend_lease("jobs", held.id, "w2", now=5)
    assert queue.cancel_items("jobs", requested, "again") == 0
    assert queue.cancel_items("jobs", [], "cancelled") == 0
    assert queue.cancel_items("jobs", ids, "") == 0
    with pytest.raises(ValueError):
        queue.write_metadata("jobs", ids[0], "", "v")
    assert not queue.read_changes("jobs", changes[-1].changed_sequence)


@pytest.mark.integration
def test_bulk_cancel_sets_its_metadata_only_on_the_items_that_it_changes(open_coordination):
    queue = open_coordination().queue
    queue.append_many([job(item_id, serial_key=None) for item_id in ("done", "marked", "plain")], now=0)
    queue.take("jobs", "w", ["training_job:tinker"], now=1)
    done = queue.finish("jobs", "done", "w", {}, now=2)
    queue.write_metadata("jobs", "marked", "kept", 1)
    queue.write_metadata("jobs", "marked", "why", "old")
    with pytest.raises(ValueError):
        queue.cancel_items("jobs", ["marked"], "stop", metadata={RUN_SCOPE: "r"})
    assert queue.cancel_items("jobs", ["done", "marked", "plain"], "stop", metadata={"why": "new"}) == 2
    marked, plain = queue.read_items("jobs", ["marked", "plain"])
    assert (marked.metadata, plain.metadata) == ({"kept": 1, "why": "new"}, {"why": "new"})
    assert queue.read("jobs", "done") == done


@pytest.mark.property
def test_a_work_item_has_a_worker_exactly_while_it_is_held():
    for state in ("queued", "assigned", "running", "finished", "failed"):
        final = state in ("finished", "failed")
        for worker, lease, result, end in product((None, "w"), (None, 2.0), (None, {}), (None, 1.0)):
            fields = {
                "worker_id": worker,
                "lease_expires_at": lease,
                "result": result,
                "ended_at": end,
                "error": "failed" if state == "failed" else None,
            }
            held = state in ("assigned", "running")
            valid = (
                (worker is not None) == held == (lease is not None)
                and (result is not None) == (state == "finished")
                and (end is not None) == final
            )
            if valid:
                assert WorkItem("jobs", "a", "s", "k", {}, state=state, **fields).final == final
            else:
                with pytest.raises(ValueError):
                    WorkItem("jobs", "a", "s", "k", {}, state=state, **fields)
    with pytest.raises(ValueError, match="worker and a lease"):
        WorkItem("jobs", "a", "s", "k", {}, state="running")
    with pytest.raises(ValueError, match="result exactly"):
        WorkItem("jobs", "a", "s", "k", {}, state="finished")
    with pytest.raises(ValueError, match="ended_at exactly"):
        WorkItem("jobs", "a", "s", "k", {}, state="finished", result={})
    with pytest.raises(ValueError, match="no started_at"):
        WorkItem("jobs", "a", "s", "k", {}, started_at=1.0)


@pytest.mark.integration
def test_concurrent_workers_complete_each_rollout_once_and_reject_competing_writers(open_coordination):
    queue = open_coordination().queue
    ids = [f"rollout-{index}" for index in range(20)]
    queue.append_many(
        [NewWork("evaluations", key, "s", "evaluation_rollout", {"k": i}) for i, key in enumerate(ids)], now=0
    )
    barrier = threading.Barrier(4)

    def worker(name):
        barrier.wait(timeout=10)
        claims = []
        while (item := queue.take("evaluations", name, ["evaluation_rollout"], now=1)) is not None:
            claims.append(item)
        barrier.wait(timeout=10)
        for held in claims:
            with pytest.raises(WorkLeaseLostError):
                queue.finish("evaluations", held.id, "other", {}, now=2)
            queue.finish("evaluations", held.id, name, {"owner": name, **held.payload}, claim=held, now=2)
        return claims

    with ThreadPoolExecutor(max_workers=4) as pool:
        claims = [item for batch in pool.map(worker, [f"w{i}" for i in range(4)]) for item in batch]
    assert sorted(c.id for c in claims) == sorted(ids)
    owners = {c.id: c.worker_id for c in claims}
    assert [(item.id, item.state, item.result) for item in queue.items("evaluations")] == [
        (key, "finished", {"owner": owners[key], "k": i}) for i, key in enumerate(ids)
    ]


@pytest.mark.property
def test_overlapping_log_batches_page_exactly_once_per_attempt_and_cannot_cross_recreation(open_coordination):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    cases = count()

    @settings(max_examples=7, deadline=None)
    @given(st.integers(2, 9), st.integers(1, 5), st.integers(1, 4))
    @example(3, 2, 1)
    def check(length, size, overlap):
        key = f"item-{next(cases)}"
        queue.append(job(key, serial_key=None), now=0)
        lines = tuple(WorkLogLine(n, 1.0 + n, "INFO", "reef.test", f"line {n}") for n in range(length))
        second = WorkLogLine(0, 9.0, "ERROR", "reef.test", "second attempt")
        claim = queue.take("jobs", "w", ["training_job:tinker"], now=1)
        write = partial(queue.logs.append, "jobs", key, 1, created_sequence=claim.created_sequence)
        cut = min(overlap, length - 1)
        write(lines[:cut])
        queue.fail("jobs", key, "w", "retry", retryable=True, now=2)
        assert queue.take("jobs", "w", ["training_job:tinker"], now=3).attempt_count == 2
        queue.logs.append("jobs", key, 2, [second])
        write(
            [*(dataclasses.replace(line, level="ERROR", message="replacement") for line in lines[:cut]), *lines[cut:]]
        )
        read = partial(queue.logs.read, "jobs", key, 1)
        after = -1
        for start in range(0, length, size):
            page = read(after=after, limit=size)
            assert page == lines[start : start + size]
            after = page[-1].number
        assert read(after=after) == ()
        assert queue.logs.read("jobs", key, 2) == (second,)
        with pytest.raises(ValueError):
            read(limit=0)

        queue.finish("jobs", key, "w", {}, now=4)
        assert queue.maintenance.delete_final(finished_before=5) == 1
        queue.logs.append("jobs", key, 1, lines)
        recreated = queue.append(job(key, serial_key=None), now=6)
        write(lines)
        assert read() == queue.logs.read("jobs", key, 2) == ()
        queue.logs.append("jobs", key, 1, [second], created_sequence=recreated.created_sequence)
        assert read() == (second,)
        queue.cancel("jobs", key, "done")

    check()


def test_a_producer_queues_a_final_item_again_and_it_gets_one_more_attempt(open_coordination):
    queue = open_coordination(max_attempts={"jobs": 1}).queue
    queue.append(job("a"), now=0)
    queue.append(job("b", serial_key=None), now=0)
    queue.take("jobs", "w", ["training_job:tinker"], now=1)
    failed = queue.fail("jobs", "a", "w", "the sandbox stopped", retryable=False, now=2)

    again = queue.retry("jobs", "a", now=5)
    assert (again.state, again.error, again.ended_at, again.attempt_count) == (
        "queued",
        "the sandbox stopped",
        None,
        1,
    )
    assert (again.available_at, again.started_at, again.payload) == (5, 1, failed.payload)
    assert again.changed_sequence > failed.changed_sequence
    # The queue allows one attempt, and the item still gets the one that its producer asked for.
    assert queue.take("jobs", "w", ["training_job:tinker"], now=6).attempt_count == 2
    assert queue.fail("jobs", "a", "w", "transient", retryable=True, now=7).state == "failed"

    queue.take("jobs", "w", ["training_job:tinker"], now=8)
    queue.finish("jobs", "b", "w", {"score": 1}, now=9)
    rerun = queue.retry("jobs", "b", now=10)
    assert (rerun.state, rerun.result, rerun.error, rerun.ended_at) == ("queued", None, None, None)
    # An item that is not final stays as it is, and an unknown item is None.
    assert queue.retry("jobs", "b", now=11) == rerun
    assert queue.retry("jobs", "missing") is None


@pytest.mark.parametrize("recreate", [False, True])
def test_old_claim_cannot_mutate_an_item_retaken_by_the_same_worker(open_coordination, recreate, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 6)
    queue = open_coordination().queue
    work = NewWork("jobs", "j", "s", "train", {})
    queue.append(work, now=0)
    old = queue.take("jobs", "worker", ["train"], now=1)
    if recreate:
        queue.finish("jobs", "j", "worker", {}, claim=old, now=2)
        queue.maintenance.delete_final(finished_before=3)
        queue.append(work, now=4)
    else:
        queue.give_back("jobs", "j", "worker", claim=old, now=2)
    current = queue.take("jobs", "worker", ["train"], now=5)
    for mutation in (queue.start, queue.extend_lease):
        with pytest.raises(WorkLeaseLostError):
            mutation("jobs", "j", "worker", claim=old, now=6)
    with pytest.raises(WorkLeaseLostError):
        queue.finish("jobs", "j", "worker", {}, claim=old, now=6)
    with pytest.raises(WorkLeaseLostError):
        queue.write_metadata("jobs", "j", "progress", 1, lease=old)
    with pytest.raises(WorkLeaseLostError):
        queue.give_back("jobs", "j", "worker", claim=current, attempt=current.attempt_count + 1, now=6)
    assert queue.read("jobs", "j") == current
    assert queue.finish("jobs", "j", "worker", {}, claim=current, now=6).state == "finished"


def test_append_many_inserts_in_order_is_idempotent_and_rejects_conflicts(open_coordination):
    queue = open_coordination().queue
    assert queue.append_many(()) == ()
    items = [
        NewWork("jobs", "batch-1", "s1", "job", {"n": 1}),
        NewWork("jobs", "batch-2", "s1", "job", {"n": 2}),
        NewWork("jobs", "batch-1", "s1", "job", {"n": 1}),
    ]
    added = queue.append_many(items, now=10)
    assert [item.id for item in added] == ["batch-1", "batch-2", "batch-1"]
    assert added[0].created_sequence == added[2].created_sequence
    assert added[0].created_sequence < added[1].created_sequence
    replayed = queue.append_many(items[:2], now=20)
    assert [item.created_sequence for item in replayed] == [added[0].created_sequence, added[1].created_sequence]
    with pytest.raises(WorkConflictError):
        queue.append_many([NewWork("jobs", "batch-1", "s1", "job", {"n": 99})], now=30)
    with pytest.raises(WorkConflictError):
        queue.append_many(
            [NewWork("jobs", "batch-3", "s1", "job", {"n": 3}), NewWork("jobs", "batch-3", "s1", "job", {"n": 4})],
            now=30,
        )
    assert queue.read("jobs", "batch-3") is None


def test_fail_supports_retry_delay_and_requeue_at_back(open_coordination):
    queue = open_coordination().queue
    first = queue.append(NewWork("jobs", "first", "s1", "job", {}), now=0)
    second = queue.append(NewWork("jobs", "second", "s1", "job", {}), now=1)
    taken = queue.take("jobs", "w1", ["job"], now=2)
    assert taken is not None and taken.id == "first"
    failed = queue.fail(
        "jobs",
        "first",
        "w1",
        "temporary",
        retryable=True,
        now=3,
        claim=taken,
        available_at=33,
        requeue_at_back=True,
    )
    assert failed.state == "queued"
    assert failed.available_at == 33
    assert failed.created_sequence == first.created_sequence
    # Pending attempt logs still match the item's stable created_sequence after requeue_at_back.
    line = WorkLogLine(0, 3.0, "ERROR", "worker", "temporary failure")
    queue.logs.append("jobs", "first", taken.attempt_count, [line], created_sequence=taken.created_sequence)
    assert queue.logs.read("jobs", "first", taken.attempt_count) == (line,)
    # Before available_at, only second is eligible.
    next_item = queue.take("jobs", "w1", ["job"], now=10)
    assert next_item is not None and next_item.id == "second"
    assert queue.take("jobs", "w1", ["job"], now=10) is None
    # After available_at, first becomes eligible again.
    retry_item = queue.take("jobs", "w1", ["job"], now=33)
    assert retry_item is not None and retry_item.id == "first"
    assert first.created_sequence < second.created_sequence

    # Even when both items are eligible at the same time, requeue_at_back moves the failed item behind newer work.
    queue.append(NewWork("jobs", "third", "s1", "job", {}), now=40)
    queue.append(NewWork("jobs", "fourth", "s1", "job", {}), now=41)
    taken_third = queue.take("jobs", "w1", ["job"], now=42)
    assert taken_third is not None and taken_third.id == "third"
    failed_third = queue.fail(
        "jobs", "third", "w1", "transient", retryable=True, now=43, claim=taken_third, requeue_at_back=True
    )
    assert failed_third.created_sequence == taken_third.created_sequence
    assert queue.take("jobs", "w1", ["job"], now=44).id == "fourth"
    assert queue.take("jobs", "w1", ["job"], now=45).id == "third"


def test_requeue_at_back_preserves_serial_key_precedence(open_coordination):
    queue = open_coordination().queue
    first = queue.append(NewWork("jobs", "ser-1", "s1", "job", {}, serial_key="k"), now=0)
    second = queue.append(NewWork("jobs", "ser-2", "s1", "job", {}, serial_key="k"), now=1)
    independent = queue.append(NewWork("jobs", "other", "s1", "job", {}), now=2)
    taken = queue.take("jobs", "w1", ["job"], now=3)
    assert taken is not None and taken.id == "ser-1"
    failed = queue.fail("jobs", "ser-1", "w1", "retry", retryable=True, now=4, claim=taken, requeue_at_back=True)
    assert failed.created_sequence == first.created_sequence
    assert first.created_sequence < second.created_sequence
    # Independent work jumps ahead of the requeued item, while ser-2 remains blocked behind ser-1.
    taken_other = queue.take("jobs", "w1", ["job"], now=5)
    assert taken_other is not None and taken_other.id == independent.id
    taken_retry = queue.take("jobs", "w1", ["job"], now=6)
    assert taken_retry is not None and taken_retry.id == "ser-1"
    queue.finish("jobs", "ser-1", "w1", {}, claim=taken_retry, now=7)
    taken_second = queue.take("jobs", "w1", ["job"], now=8)
    assert taken_second is not None and taken_second.id == "ser-2"


def test_take_fair_group_handles_empty_active_set_prefixes_states_and_queue_isolation(open_coordination):
    queue = open_coordination().queue
    # With no active items, both fair_group modes order by sequence.
    queue.append(NewWork("jobs", "plain", "s1", "job", {}), now=0)
    queue.append(NewWork("jobs", ":leading0", "s2", "job", {}), now=1)
    queue.append(NewWork("jobs", ":leading1", "s2", "job", {}), now=2)
    queue.append(NewWork("jobs", "alpha:sub:0", "s3", "job", {}), now=3)
    queue.append(NewWork("jobs", "alpha:sub:1", "s3", "job", {}), now=4)
    queue.append(NewWork("jobs", "plain2", "s1", "job", {}), now=5)

    # Final and other-queue held items must not affect active counts in "jobs".
    queue.append(NewWork("jobs", "plain:done", "s1", "job", {}), now=6)
    done_item = queue.take(
        "jobs",
        "wf",
        ["job"],
        now=7,
        exclude_item_ids=("plain", ":leading0", ":leading1", "alpha:sub:0", "alpha:sub:1", "plain2"),
    )
    assert done_item is not None and done_item.id == "plain:done"
    queue.finish("jobs", done_item.id, "wf", {}, now=8)
    queue.append(NewWork("other", "alpha:other", "s3", "job", {}), now=9)
    other_item = queue.take("other", "wo", ["job"], now=10)
    assert other_item is not None and other_item.id == "alpha:other"

    # Empty active set in "jobs": "plain" wins by sequence.
    first = queue.take("jobs", "w1", ["job"], now=11, fair_group="id_prefix")
    assert first is not None and first.id == "plain"
    # Move "plain" to running so both assigned and running items are counted.
    queue.start("jobs", first.id, "w1", now=12)
    # Next zero-active prefix is "" (":leading0"), then "alpha" ("alpha:sub:0"), then "plain2".
    second = queue.take("jobs", "w1", ["job"], now=13, fair_group="id_prefix")
    assert second is not None and second.id == ":leading0"
    third = queue.take("jobs", "w1", ["job"], now=14, fair_group="id_prefix")
    assert third is not None and third.id == "alpha:sub:0"
    fourth = queue.take("jobs", "w1", ["job"], now=15, fair_group="id_prefix")
    assert fourth is not None and fourth.id == "plain2"
    # Both "" and "alpha" have 1 active item; tie breaks by order_sequence (":leading1" before "alpha:sub:1").
    fifth = queue.take("jobs", "w1", ["job"], now=16, fair_group="id_prefix")
    assert fifth is not None and fifth.id == ":leading1"
    sixth = queue.take("jobs", "w1", ["job"], now=17, fair_group="id_prefix")
    assert sixth is not None and sixth.id == "alpha:sub:1"

    # Verify scenario fairness with running + assigned active items and an unheld scenario.
    queue.append(NewWork("scen", "a0", "sA", "job", {}), now=20)
    queue.append(NewWork("scen", "a1", "sA", "job", {}), now=21)
    queue.append(NewWork("scen", "a2", "sA", "job", {}), now=22)
    queue.append(NewWork("scen", "b0", "sB", "job", {}), now=23)
    queue.append(NewWork("scen", "c0", "sC", "job", {}), now=24)
    taken_a0 = queue.take("scen", "w2", ["job"], now=25, fair_group="scenario")
    assert taken_a0 is not None and taken_a0.id == "a0"
    queue.start("scen", taken_a0.id, "w2", now=26)
    taken_b0 = queue.take("scen", "w2", ["job"], now=27, fair_group="scenario")
    assert taken_b0 is not None and taken_b0.id == "b0"
    taken_c0 = queue.take("scen", "w2", ["job"], now=28, fair_group="scenario")
    assert taken_c0 is not None and taken_c0.id == "c0"
    taken_a1 = queue.take("scen", "w2", ["job"], now=29, fair_group="scenario")
    assert taken_a1 is not None and taken_a1.id == "a1"


@pytest.mark.property
def test_the_fair_group_of_an_id_is_its_first_two_parts_when_it_has_three(open_coordination):
    queue = open_coordination().queue
    groups = {
        "kind:e1:0:0": "kind:e1",
        "kind:e1:0:1": "kind:e1",
        "kind:e2:0:0": "kind:e2",
        "kind::0": "kind:",
        "::": ":",
        ":a": "",
        "a:b": "a",
        "a:": "a",
        "a": "a",
        "é:ü:0": "é:ü",
    }
    with queue.database.read() as connection:
        sqlite = connection.dialect.name == "sqlite"
        for item_id, group in groups.items():
            key = id_prefix(sqlalchemy.literal(item_id), sqlite=sqlite)
            assert connection.execute(sqlalchemy.select(key)).scalar_one() == group, item_id


@pytest.mark.property
def test_a_claim_reads_the_first_items_of_the_order_of_its_groups(open_coordination):
    """The order by its definition: the item at place ``n`` of its group comes when the group holds ``n`` items more."""
    queue = open_coordination().queue
    table = queue.database.tables.work_item
    cases = count()
    item = st.tuples(
        st.sampled_from(["a", "a:", "b:", "B:", "é:", "a:x:", "a:y:", ":", "::"]),
        st.sampled_from(["s1", "s2", "S1"]),
        st.sampled_from(["queued", "queued", "queued", "assigned", "running", "finished"]),
        st.sampled_from(["job", "job", "other"]),
        st.sampled_from([0.0, 0.0, 99.0]),
        st.sampled_from([None, None, "k1", "k2"]),
        st.sampled_from([False, False, True]),
    )

    def group_of(item_id, scenario, fair_group):
        parts = item_id.split(":", 2)
        groups = {None: "", "scenario": scenario, "id_prefix": ":".join(parts[: max(1, len(parts) - 1)])}
        return groups[fair_group]

    @settings(max_examples=60, deadline=None)
    @given(
        st.lists(item, max_size=12),
        st.randoms(use_true_random=False),
        st.sampled_from([None, "scenario", "id_prefix"]),
        st.integers(1, 5),
        st.booleans(),
    )
    def check(drawn, rnd, fair_group, size, named):
        name = f"fair-{next(cases)}"
        rows = [(f"{prefix}{number}", *rest) for number, (prefix, *rest) in enumerate(drawn)]
        # The place in the queue: a retried item can come before an earlier one.
        turns = rnd.sample(range(100), len(rows))
        queue.append_many([NewWork(name, row[0], row[1], row[3], {}, serial_key=row[5]) for row in rows], now=0)
        with queue.database.connection(write=True) as connection:
            for (item_id, _, state, _, available, _, _), turn in zip(rows, turns, strict=True):
                connection.execute(
                    sqlalchemy.update(table)
                    .where(table.c.queue == name, table.c.item_id == item_id)
                    .values(state=state, available_at=available, queue_sequence=turn)
                )
        held = [row for row in rows if row[2] in HELD_STATES]
        levels = {}
        for row in held:
            key = group_of(row[0], row[1], fair_group)
            levels[key] = levels.get(key, 0) + 1
        taken = []
        for number in sorted(range(len(rows)), key=turns.__getitem__):
            item_id, scenario, state, kind, available, serial, chosen = rows[number]
            blocked = serial is not None and (
                any(row[5] == serial for row in held)
                or any(row[5] == serial and row[2] in OPEN_STATES for row in rows[:number])
            )
            if state != "queued" or kind != "job" or available > 5 or blocked or chosen is not named:
                continue
            key = group_of(item_id, scenario, fair_group)
            levels[key] = levels.get(key, 0) + 1
            taken.append((0 if fair_group is None else levels[key], turns[number], item_id))
        picked = [row[0] for row in rows if row[6]]
        claim = ClaimRequest(
            name, "w", ["job"], None, None, () if named else picked, fair_group, picked if named else None
        )
        query = queue.claims.in_order(fair_group, named, sqlalchemy.select(table.c.item_id), size)
        with queue.database.read() as connection:
            found = connection.execute(query, queue.claims.look(claim, 5.0)).scalars().all()
        assert found == [item_id for _, _, item_id in sorted(taken)[:size]]
        first = queue.take(
            name,
            "w",
            ["job"],
            now=5.0,
            fair_group=fair_group,
            exclude_item_ids=claim.exclude_item_ids,
            item_ids=claim.item_ids,
        )
        assert (None if first is None else first.id) == (found[0] if found else None)

    check()


def test_take_fair_group_order_and_query_plan():
    final_count = 50
    active_count = 100
    queued_count = 250
    group_count = 50
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        works = [
            NewWork("jobs", f"g{index % group_count}:{index}", f"s{index % group_count}", "job", {"index": index})
            for index in range(final_count + active_count + queued_count)
        ]
        queue.append_many(works, now=0.0)
        table = database.tables.work_item
        with database.connection(write=True) as connection:
            connection.execute(
                sqlalchemy.update(table)
                .where(table.c.created_sequence <= final_count)
                .values(state="finished", ended_at=1.0)
            )
            # Leave groups 0..9 with 0 active items, 10..29 with 1 active, and 30..49 with 4 active (100 total).
            active_ids: list[str] = []
            for group in range(10, 30):
                active_ids.append(f"g{group}:{final_count + group}")
            for group in range(30, 50):
                for offset in range(4):
                    active_ids.append(f"g{group}:{final_count + group + offset * group_count}")
            assert len(active_ids) == active_count
            connection.execute(
                sqlalchemy.update(table)
                .where(table.c.item_id.in_(active_ids[:50]))
                .values(state="assigned", worker_id="w-init", lease_expires_at=99999.0, attempt_count=1)
            )
            connection.execute(
                sqlalchemy.update(table)
                .where(table.c.item_id.in_(active_ids[50:]))
                .values(state="running", worker_id="w-init", lease_expires_at=99999.0, attempt_count=1)
            )

        captured: list[tuple[str, tuple[object, ...]]] = []

        def record_statement(conn, cursor, statement, parameters, context, executemany):
            if "active_counts" in statement:
                captured.append((statement, tuple(parameters)))

        sqlalchemy.event.listen(database.engine, "before_cursor_execute", record_statement)
        try:
            for fair_group in ("id_prefix", "scenario"):
                captured.clear()
                taken_items: list[WorkItem] = []
                # First 10 takes must hit groups 0..9 (0 active), then group 0 again (tied at 1 active).
                for step in range(11):
                    taken = queue.take("jobs", f"bench-{fair_group}-{step}", ["job"], now=4.0, fair_group=fair_group)
                    assert taken is not None
                    taken_items.append(taken)
                if fair_group == "id_prefix":
                    assert [item.id.split(":", 1)[0] for item in taken_items] == [
                        *(f"g{group}" for group in range(10)),
                        "g0",
                    ]
                else:
                    assert [item.scenario for item in taken_items] == [
                        *(f"s{group}" for group in range(10)),
                        "s0",
                    ]
                # Return the 11 items so both fair_group modes observe the same starting state.
                for step, taken in enumerate(taken_items):
                    queue.give_back("jobs", taken.id, f"bench-{fair_group}-{step}", now=4.0)
                assert captured
                statement, parameters = captured[0]
                with database.read() as connection:
                    plan_rows = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters).fetchall()
                plan_text = "\n".join(str(row) for row in plan_rows)
                # It steps through the groups and reads the first items of each, in the index of the groups.
                index = f"work_item_fair_by_{fair_group}"
                group = "scenario" if fair_group == "scenario" else "<expr>"
                assert f"{index} (queue=? AND state=? AND {group}>?)" in plan_text
                assert plan_text.count(f"{index} (queue=? AND state=? AND {group}=?)") == 2
                # By state it reads only the held items, in the two parts of ``active_counts``.
                assert "MATERIALIZE active_counts" in plan_text
                assert plan_text.count("work_item_by_queue_order (queue=? AND state=?)") == 2
                assert "work_item_by_scenario" not in plan_text
                assert "SCAN work_item" not in plan_text
                assert "work_item_active_by_serial (queue=? AND serial_key=? AND created_sequence<?)" in plan_text
        finally:
            sqlalchemy.event.remove(database.engine, "before_cursor_execute", record_statement)


def test_delete_final_handles_over_one_thousand_kept_and_deleted_ids(open_coordination):
    queue = open_coordination().queue
    kept, dropped = ([f"{name}-{index}" for index in range(1050)] for name in ("kept", "dropped"))
    queue.append_many([NewWork("jobs", item_id, "s", "job", {}) for item_id in (*kept, *dropped)], now=0)
    table = queue.database.tables.work_item
    with queue.database.connection(write=True) as connection:
        connection.execute(sqlalchemy.update(table).values(state="finished", ended_at=2))

    assert queue.maintenance.delete_final(finished_before=10, keep={"jobs": kept}) == len(dropped)
    with queue.database.read() as connection:
        assert set(connection.execute(sqlalchemy.select(table.c.item_id)).scalars()) == set(kept)


def end_with_log_lines(queue: SQLWorkQueue, item_ids: list[str], logged_ids: list[str]) -> None:
    """Add a job for each ID and end them all, with one log line for each of ``logged_ids``."""
    queue.append_many([job(item_id, serial_key=None) for item_id in item_ids])
    for item_id in logged_ids:
        queue.logs.append("jobs", item_id, 1, [WorkLogLine(0, 1.0, "INFO", "reef.test", "line")])
    queue.cancel_items("jobs", item_ids, "cancelled")


def test_delete_final_deletes_the_items_and_their_log_lines_together(open_coordination):
    queue = open_coordination().queue
    # More items than one batch of the store.
    ids = [f"item-{index:04d}" for index in range(IN_LIST_SIZE + 3)]
    kept = [ids[0], ids[-1]]
    logged = [*ids[:3], *ids[-3:]]
    end_with_log_lines(queue, ids, logged)
    log = queue.database.tables.work_log
    deletes: list[str] = []

    def stored_ids() -> tuple[list[str], list[str]]:
        with queue.database.read() as connection:
            logged_items = sorted(connection.execute(sqlalchemy.select(log.c.item_id)).scalars())
        return [item.id for item in queue.items("jobs")], logged_items

    def fail_second_batch(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("DELETE") and "work_item" in statement:
            deletes.append(statement)
            if len(deletes) == 2:
                raise RuntimeError("the store failed")

    engine = queue.database.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", fail_second_batch)
    try:
        # A resume of an evaluation runs its missing rollouts, so a failed sweep must not leave some of them.
        with pytest.raises(RuntimeError, match="the store failed"):
            queue.maintenance.delete_final(finished_before=time.time() + 1, keep={"jobs": kept})
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", fail_second_batch)
    assert stored_ids() == (ids, logged)

    assert queue.maintenance.delete_final(finished_before=time.time() + 1, keep={"jobs": kept}) == len(ids) - 2
    assert stored_ids() == (kept, kept)


def test_delete_final_takes_no_write_lock_when_no_item_can_go(open_coordination, monkeypatch):
    queue = open_coordination().queue
    end_with_log_lines(queue, ["a"], ["a"])

    def refuse_write(queues):
        raise AssertionError("delete_final must not take the write lock when no item can go")

    monkeypatch.setattr(queue.database, "write_queues", refuse_write)
    assert queue.maintenance.delete_final(finished_before=2) == 0
    assert queue.maintenance.delete_final(finished_before=time.time() + 1, keep={"jobs": ["a"]}) == 0


def test_delete_final_keeps_an_item_that_is_queued_again_after_the_look(open_coordination, monkeypatch):
    queue = open_coordination().queue
    end_with_log_lines(queue, ["a", "b"], ["a", "b"])
    write = queue.database.write_queues

    def retry_first(queues):
        monkeypatch.setattr(queue.database, "write_queues", write)
        queue.retry("jobs", "a")
        return write(queues)

    monkeypatch.setattr(queue.database, "write_queues", retry_first)
    assert queue.maintenance.delete_final(finished_before=time.time() + 1) == 1
    assert [(item.id, item.state) for item in queue.items("jobs")] == [("a", "queued")]
    assert len(queue.logs.read("jobs", "a", 1)) == 1 and queue.logs.read("jobs", "b", 1) == ()


@given(
    st.integers(1, 10_000),
    st.integers(0, 10_000),
    st.integers(0, 10_000),
    st.floats(min_value=0, allow_infinity=False),
    st.one_of(st.integers(max_value=-1), st.booleans(), st.floats()),
)
@example(1, 0, 0, 0.0, -1)
@example(1, 0, 0, 1.0, True)
def test_backlogs_require_nonnegative_integer_counts_and_an_age_exactly_when_ready(ready, waiting, held, age, bad):
    active = WorkBacklog(ready, waiting, held, age)
    idle = WorkBacklog(0, waiting, held, None)
    for field in ("ready", "waiting", "held"):
        with pytest.raises(ValueError, match=field):
            dataclasses.replace(active, **{field: bad})
    with pytest.raises(ValueError, match="oldest_ready_age_seconds"):
        dataclasses.replace(idle, oldest_ready_age_seconds=age)
    for invalid_age in (None, -age - 1, math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="oldest_ready_age_seconds"):
            dataclasses.replace(active, oldest_ready_age_seconds=invalid_age)


@pytest.mark.property
@settings(max_examples=150, deadline=None)
@given(
    keys=st.lists(st.sampled_from([None, "serial-1", "serial-2"]), min_size=1, max_size=5),
    steps=st.lists(
        st.tuples(st.sampled_from(["take", "finish", "fail", "give_back", "retry", "expire"]), st.integers(0, 4)),
        max_size=16,
    ),
)
@example(keys=["serial-1"] * 2, steps=[("take", 0), ("fail", 0), ("take", 0), ("retry", 0), ("take", 0)])
@example(keys=["serial-1"] * 2, steps=[("take", 0), ("finish", 0), ("retry", 0), ("take", 0), ("expire", 0)])
def test_a_serial_key_never_has_two_held_items_and_no_item_waits_for_good(keys, steps):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=10)
        names = [f"item-{number}" for number in range(len(keys))]
        for name, key in zip(names, keys, strict=True):
            queue.append(NewWork("jobs", name, "math", "job", {}, key), now=0.0)
        now = 1.0

        def take():
            ready = queue.backlog("jobs", now=now)
            assert ready == WorkQueue.backlog(queue, "jobs", now=now)
            taken = queue.take("jobs", "w", ["job"], now=now)
            assert (taken is not None) == (ready.ready > 0)
            held = [item.serial_key for item in queue.items("jobs", states=HELD_STATES) if item.serial_key]
            assert len(held) == len(set(held))
            return taken

        for step, number in steps:
            name = names[number % len(names)]
            held = queue.read("jobs", name).state in HELD_STATES
            if step == "take":
                take()
            elif step == "finish" and held:
                queue.finish("jobs", name, "w", {}, now=now)
            elif step == "fail" and held:
                queue.fail("jobs", name, "w", "broken", retryable=False, now=now)
            elif step == "give_back" and held:
                queue.give_back("jobs", name, "w", now=now)
            elif step == "retry":
                queue.retry("jobs", name, now=now)
            elif step == "expire":
                now += 11
                queue.maintenance.requeue_expired(now=now)
        for item in queue.items("jobs", states=HELD_STATES):
            queue.finish("jobs", item.id, "w", {}, now=now)
        # The workers that are left reach every item.
        while (taken := take()) is not None:
            queue.finish("jobs", taken.id, "w", {}, now=now)
        assert not queue.items("jobs", states=OPEN_STATES)


@pytest.mark.parametrize("seed", range(4))
def test_the_ready_items_of_a_backlog_are_those_that_workers_can_take(open_coordination, seed) -> None:
    queue = open_coordination().queue
    choices = random.Random(seed)
    now = 1000.0
    for number in range(60):
        if choices.random() < 0.6:
            queue.append(
                NewWork(
                    choices.choice(["jobs", "other"]),
                    f"item-{number}",
                    choices.choice(["math", "code"]),
                    choices.choice(["first", "second"]),
                    {},
                    choices.choice([None, "serial-1", "serial-2"]),
                    choices.choice([None, now - 5, now + 50]),
                ),
                now=now,
            )
        else:
            item = queue.take("jobs", "w", ["first", "second"], now=now)
            if item is not None and choices.random() < 0.5:
                queue.finish("jobs", item.id, "w", {}, now=now)
    for kinds in (None, ["first"], ["second", "first"], []):
        found = queue.backlog("jobs", kinds=kinds, now=now)
        # The default of the base class reads the items, so it checks the counts of the query.
        assert found == WorkQueue.backlog(queue, "jobs", kinds=kinds, now=now)
        open_items = [item for item in queue.items("jobs", states=OPEN_STATES) if kinds is None or item.kind in kinds]
        assert found.ready + found.waiting + found.held == len(open_items)
    before = queue.backlog("jobs", now=now)
    taken = 0
    while queue.take("jobs", "w", ["first", "second"], now=now) is not None:
        taken += 1
    assert taken == before.ready
    assert queue.backlog("jobs", now=now) == WorkBacklog(0, before.waiting, before.held + taken, None)


def test_a_backlog_follows_the_serial_order_the_time_and_the_lease(open_coordination) -> None:
    queue = open_coordination(lease_seconds=10).queue
    assert queue.backlog("jobs", now=0) == WorkBacklog(0, 0, 0, None)
    with pytest.raises(ValueError, match="not a string"):
        queue.backlog("jobs", kinds="job")
    queue.append(job("a", kind="first"), now=0)
    queue.append(job("b", kind="second"), now=0)
    # An earlier item of another kind also blocks the serial key.
    assert queue.backlog("jobs", kinds=["second"], now=4) == WorkBacklog(0, 1, 0, None)
    assert queue.backlog("jobs", now=4) == WorkBacklog(1, 1, 0, 4.0)
    queue.take("jobs", "w", ["first"], now=5)
    # An expired lease still holds its item until a worker returns it.
    assert queue.backlog("jobs", now=100) == WorkBacklog(0, 1, 1, None)
    queue.maintenance.requeue_expired(now=100)
    assert queue.backlog("jobs", now=100).ready == 1


@pytest.mark.integration
def test_the_upgrade_query_finds_older_payloads_even_after_work_finishes(open_coordination) -> None:
    guide = Path(__file__).resolve().parents[2] / "docs/user-guide/production.rst"
    [query] = [sql for sql in code_blocks(guide.read_text(encoding="utf-8"), "sql") if "FROM work_item" in sql]
    queue = open_coordination().queue

    def remaining():
        with queue.database.read() as connection:
            table = connection.dialect.identifier_preparer.format_table(queue.database.tables.work_item)
            return connection.exec_driver_sql(query.replace("FROM work_item", f"FROM {table}")).all()

    old = {"environment": "e2b"}
    current = {"sandbox": "e2b"}
    check = {"check": "job", "job": {"parameters": {"rollout": old}}}
    queue.append_many(
        [
            NewWork("jobs", "j", "s", "training_job:harness", {"previous_job_id": "p", "parameters": {}}),
            NewWork("jobs", "k", "s", "training_job:slime", {"parameters": {"harbor": current, "extra": old}}),
            NewWork("training_checks", "c", "s", "training_check:harness", {"check": "archive"}),
            NewWork("data", "other", "s", "custom", {"parameters": {"harbor": old}}),
        ]
    )
    assert remaining() == []
    older = [
        NewWork("evaluations", "e", "s", "evaluation_rollout", old),
        NewWork("jobs", "h", "s", "training_job:harness", {"parameters": {"previous_job": "p"}}),
        NewWork("jobs", "t", "s", "training_job:slime", {"parameters": {"harbor": old}}),
        NewWork("training_checks", "v", "s", "training_check:tinker", check),
        NewWork("training_requests", "r", "s", "training_request:s", {"parameters": {"rollout": old}}),
    ]
    queue.append_many(older, now=1)
    claim = queue.take("evaluations", "worker", ["evaluation_rollout"], now=2)
    queue.finish("evaluations", "e", "worker", {}, now=3, claim=claim)
    assert queue.maintenance.delete_final(finished_before=10, keep={"evaluations": {"e"}}) == 0
    assert queue.backlog("evaluations").ready == 0
    assert remaining() == [
        ("evaluations", "finished", 1),
        ("jobs", "queued", 2),
        ("training_checks", "queued", 1),
        ("training_requests", "queued", 1),
    ]
    for work in older[1:]:
        queue.cancel(work.queue, work.id, "withdrawn")
    assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == len(older)
    assert remaining() == []


def test_the_postgres_backlog_view_gives_the_backlog_of_each_queue_at_the_database_s_time(postgres_config) -> None:
    url, schema = postgres_config
    choices = random.Random(7)
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        queue = SQLWorkQueue(database)
        with database.read() as connection:
            now = float(connection.exec_driver_sql("SELECT extract(epoch FROM clock_timestamp())").scalar_one())
        for number in range(60):
            name = choices.choice(["jobs", "other"])
            serial_key = choices.choice([None, "serial-1", "serial-2"])
            available_at = choices.choice([now - 5, now - 90, now + 3600])
            queue.append(NewWork(name, f"item-{number}", "math", "job", {}, serial_key, available_at), now=now - 100)
        for _ in range(4):
            assert queue.take("jobs", "w", ["job"], now=now) is not None
        # An ended item, alone in its queue, gives no row.
        queue.append(NewWork("ended", "item", "math", "job", {}), now=now)
        assert queue.take("ended", "w", ["job"], now=now) is not None
        queue.finish("ended", "item", "w", {}, now=now)
        with database.read() as connection:
            query = f"SELECT * FROM {schema}.reef_queue_backlog_v1 ORDER BY queue"
            rows = connection.exec_driver_sql(query).mappings().all()
            # Another service starts while this reader's transaction is open, and does not wait for it.
            limited = sqlalchemy.make_url(url).update_query_dict({"options": "-c lock_timeout=2000"})
            limited_url = limited.render_as_string(hide_password=False)
            with closing(PostgresCoordinationDatabase(limited_url, schema=schema)):
                pass
        assert [row["queue"] for row in rows] == ["jobs", "other"]
        for row in rows:
            expected = queue.backlog(row["queue"], now=now)
            assert expected.ready and expected.waiting
            assert (row["ready"], row["waiting"], row["held"]) == (expected.ready, expected.waiting, expected.held)
            assert expected.oldest_ready_age_seconds is not None
            assert row["oldest_ready_age_seconds"] == pytest.approx(expected.oldest_ready_age_seconds, abs=30)


def test_a_backlog_reads_only_the_open_items_of_its_queue() -> None:
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        queue.append(job("a"), now=0)
        captured: list[tuple[str, tuple[object, ...]]] = []

        def record_statement(conn, cursor, statement, parameters, context, executemany):
            captured.append((statement, tuple(parameters)))

        sqlalchemy.event.listen(database.engine, "before_cursor_execute", record_statement)
        try:
            queue.backlog("jobs", now=1)
        finally:
            sqlalchemy.event.remove(database.engine, "before_cursor_execute", record_statement)
        [(statement, parameters)] = [entry for entry in captured if "work_item" in entry[0]]
        with database.read() as connection:
            plan = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters).fetchall()
        steps = "\n".join(str(row) for row in plan)
        assert "work_item_by_queue_order (queue=? AND state=?)" in steps
        assert "work_item_active_by_serial (queue=? AND serial_key=? AND created_sequence<?)" in steps
        assert "work_item_held_by_serial (queue=? AND serial_key=?)" in steps
        assert "SCAN" not in steps


@pytest.mark.integration
def test_every_error_write_round_trips_through_the_queue(open_coordination):
    queue = open_coordination().queue
    cases = count()

    @settings(max_examples=12, deadline=None)
    @given(FAILURE_MESSAGES)
    @example("")
    @example("   \n\t")
    @example("Stderr: None. ")
    @example("bad\x00record")
    @example("caf\udce9")
    @example(" \ud800🚀\x00\udfff\n  next line\t")
    def check(raw):
        # Each draw gets its own queue, including replays during shrinking.
        name = f"jobs-{next(cases)}"
        expected = stored_message(raw)
        queue.append_many([NewWork(name, key, "s", "job") for key in ("retry", "single", "a", "b")], now=0)
        first = queue.take(name, "w1", ["job"], now=1)
        returned = queue.give_back(name, first.id, "w1", error=raw, claim=first, now=2)
        assert (returned.id, returned.state, returned.error) == ("retry", "queued", expected)
        assert queue.read(name, "retry") == returned

        claim = queue.take(name, "w2", ["job"], now=3)
        assert claim.error is None
        failed = queue.fail(name, claim.id, "w2", raw, retryable=False, claim=claim, now=4)
        assert (failed.id, failed.state, failed.error) == ("retry", "failed", expected)
        assert queue.read(name, "retry") == failed
        # A no-op relabel must not pass merely because the failure already had the expected text.
        assert queue.relabel_failed(name, "retry", "previous error", {}).error == "previous error"
        relabelled = queue.relabel_failed(name, "retry", raw, {"note": "updated"})
        assert relabelled.error == expected and relabelled.metadata["note"] == "updated"
        assert queue.read(name, "retry") == relabelled

        single = queue.cancel(name, "single", raw)
        assert single.cancelled and single.error == expected
        assert queue.cancel_items(name, ["a", "b", "a", "single", "retry"], raw) == 2
        rows = queue.items(name)
        assert [item.id for item in rows if item.cancelled] == ["single", "a", "b"]
        assert all((item.state, item.error) == ("failed", expected) for item in rows)
        assert rows[:2] == (relabelled, single)

    check()


@settings(max_examples=12, deadline=None)
@given(st.one_of(st.integers(), st.none(), st.binary(max_size=8), st.booleans()))
@example(123)
def test_invalid_error_types_do_not_release_a_claim_or_partially_cancel_a_batch(invalid):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        queue.append_many([job("held"), job("next")], now=0)
        claim = queue.take("jobs", "w", ["training_job:tinker"], now=1)
        before = queue.items("jobs")
        with pytest.raises(ValueError, match="string"):
            queue.fail("jobs", "held", "w", invalid, claim=claim, retryable=False, now=2)
        with pytest.raises(ValueError, match="string"):
            queue.cancel_items("jobs", ["held", "next"], invalid)
        assert queue.items("jobs") == before
        assert queue.finish("jobs", "held", "w", {}, claim=claim, now=3).state == "finished"


@pytest.mark.property
def test_only_the_current_import_claim_can_install_a_snapshot_once(open_coordination):
    from reef.core.work.data import DATA_IMPORT_KIND, DATA_QUEUE, IMPORT_SNAPSHOT

    queue = open_coordination(lease_seconds=120).queue
    payload = {"owner": "acme", "uri": "file:///example", "metadata": {"kind": "trajectory"}}
    cases = count()

    @settings(max_examples=8, deadline=None)
    @given(st.lists(st.sampled_from(("one", "two")), min_size=2, max_size=5), st.binary(min_size=1, max_size=16))
    @example(["one", "one"], b"same worker")
    @example(["one", "two", "one"], b"returning worker")
    def history(workers, data):
        name = f"transfer-{next(cases)}"
        queue.append(NewWork(DATA_QUEUE, name, "acme", DATA_IMPORT_KIND, payload))
        previous = []
        for worker in workers[:-1]:
            claim = queue.take(DATA_QUEUE, worker, [DATA_IMPORT_KIND])
            assert claim.id == name
            queue.write_metadata(DATA_QUEUE, name, IMPORT_SNAPSHOT, {}, lease=claim)
            queue.give_back(DATA_QUEUE, name, worker)
            previous.append(claim)

        worker = workers[-1]
        current = queue.take(DATA_QUEUE, worker, [DATA_IMPORT_KIND])
        assert current.id == name
        candidate = {"digest": hashlib.sha256(data).hexdigest()}
        for stale in (None, *previous, (worker, current.attempt_count)):
            with pytest.raises(WorkLeaseLostError):
                queue.write_metadata(DATA_QUEUE, name, IMPORT_SNAPSHOT, candidate, lease=stale)
        winner = queue.write_metadata(DATA_QUEUE, name, IMPORT_SNAPSHOT, candidate, lease=current)
        other = {"digest": hashlib.sha256(data + b"!").hexdigest()}
        assert queue.write_metadata(DATA_QUEUE, name, IMPORT_SNAPSHOT, other, lease=current) == winner
        with pytest.raises(ValueError):
            queue.give_back(DATA_QUEUE, name, worker, metadata={IMPORT_SNAPSHOT: other})
        assert queue.read(DATA_QUEUE, name).metadata[IMPORT_SNAPSHOT] == candidate
        queue.give_back(DATA_QUEUE, name, worker)
        successor = queue.take(DATA_QUEUE, "last", [DATA_IMPORT_KIND])
        assert successor.id == name and successor.metadata[IMPORT_SNAPSHOT] == candidate
        queue.finish(DATA_QUEUE, name, "last", {})

    history()


def test_a_dropped_payload_leaves_the_rest_of_a_final_item_and_no_open_item_loses_its_own(open_coordination):
    queue = open_coordination().queue
    sent = queue.append(job("a"), now=0)
    queue.append(job("b", serial_key=None), now=0)
    assert not queue.maintenance.drop_payload("jobs", "a") and not queue.maintenance.drop_payload("jobs", "missing")
    queue.take("jobs", "w", ["training_job:tinker"], now=1)
    assert not queue.maintenance.drop_payload("jobs", "a")
    assert queue.read("jobs", "a").payload == sent.payload != {}

    finished = queue.finish("jobs", "a", "w", {"score": 1}, now=2)
    assert queue.maintenance.drop_payload("jobs", "a")
    dropped = queue.read("jobs", "a")
    assert (
        dataclasses.replace(dropped, payload=finished.payload, changed_sequence=finished.changed_sequence) == finished
    )
    assert dropped.payload == {}
    # A reader that follows the changes sees it, and a repeat changes nothing.
    assert queue.read_changes("jobs", finished.changed_sequence) == (dropped,)
    assert not queue.maintenance.drop_payload("jobs", "a")
    assert queue.read("jobs", "a") == dropped
    assert queue.read("jobs", "b").payload != {}
