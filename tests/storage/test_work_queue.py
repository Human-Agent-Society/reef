import dataclasses
import hashlib
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from dataclasses import dataclass
from functools import partial
from itertools import count, product
from pathlib import Path

import pytest
import sqlalchemy
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.errors import RuntimeConfigError
from reef.core.plugins import PluginConfigError
from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    AUTOMATIC_RETRIES,
    INFERENCE_OWNER_QUEUE,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    WITHDRAWAL,
    ScenarioModel,
    ScheduledStop,
)
from reef.core.work.queue import (
    ATTEMPT_STARTED_AT,
    DEFERRED_ATTEMPTS,
    OPEN_STATES,
    RUN_SCOPE,
    NewWork,
    WorkItem,
    WorkLogLine,
)
from reef.core.work.training import RECORD_UPLOADS_KEY, job_records_content
from reef.execution import workers
from reef.execution.workers import (
    ItemAttemptFailedError,
    ItemDeferredError,
    ItemFailedError,
    QueueWorker,
    WorkerStoppedError,
)
from reef.protocol.base import ReefError
from reef.storage.coordination.control_lease import ControlLease
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_leases import LeaseExtender
from reef.storage.coordination.work_queue import (
    PrefixChanges,
    WorkBacklog,
    WorkConflictError,
    WorkLeaseLostError,
    WorkQueue,
)
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import (
    WORK_SEQUENCE,
    PostgresCoordinationDatabase,
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.request_receipts import WorkRequestConflictError, request_transaction, signing_key
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.tables import IN_LIST_SIZE
from tests.support.guide_code_blocks import code_blocks
from tests.support.polling import wait_until
from tests.support.serving import serve_payload, take_inference_owner


@dataclass
class Coordination:
    queue: WorkQueue
    served: SQLServedModels
    lease: ControlLease


@pytest.fixture(params=["sqlite-memory", "sqlite", "postgres"])
def open_coordination(request, tmp_path):
    """Open the coordination stores of one backend with the given lease and attempt settings."""
    databases = []

    def opened(*, lease_seconds: float = 10, max_attempts: dict[str, int] | None = None) -> Coordination:
        if request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            database = PostgresCoordinationDatabase(url, schema=schema)
        else:
            database = SQLiteCoordinationDatabase(None if request.param == "sqlite-memory" else tmp_path / "c")
        databases.append(database)
        lease = SQLControlLease(database, lease_seconds=lease_seconds)
        queue = SQLWorkQueue(database, lease_seconds=lease_seconds, max_attempts=max_attempts)
        return Coordination(queue, SQLServedModels(queue, lease), lease)

    yield opened
    for database in databases:
        with closing(database):
            pass


@pytest.fixture
def queue():
    """A work queue in memory, for a test of the workers and their leases that does not depend on the backend."""
    with closing(SQLiteCoordinationDatabase(None)) as database:
        yield SQLWorkQueue(database, lease_seconds=10)


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_work_queue_that_an_earlier_reef_made_gets_the_later_indexes(backend, request, tmp_path):
    def opened():
        if backend == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            return PostgresCoordinationDatabase(url, schema=schema)
        return SQLiteCoordinationDatabase(tmp_path / "c")

    def index_names(database) -> set[str]:
        with database.connection() as connection:
            schema = database.tables.work_item.schema
            return {index["name"] for index in sqlalchemy.inspect(connection).get_indexes("work_item", schema=schema)}

    with closing(opened()) as database:
        SQLWorkQueue(database).append(job("j1"))
        # The tables of an earlier Reef: the same work_item, without the later indexes. SQLite has no index of the IDs
        # in code point order: its primary key is in that order.
        added = {"work_item_by_state", "work_item_by_lease", "work_item_by_scenario", "work_item_active_by_serial"}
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


def job(
    item_id: str, *, scenario: str = "s", kind: str = "training_job:tinker", serial_key: str | None = "s"
) -> NewWork:
    return NewWork("jobs", item_id, scenario, kind, {"input": item_id}, serial_key=serial_key)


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

    def refuse_counter(connection, sequence):
        raise AssertionError(f"renewal locked counter {sequence}")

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
            patch.setattr(queue.database, "counter", refuse_counter)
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


@pytest.mark.integration
def test_background_renewal_recovers_then_exits_on_cancellation_and_retry_can_stop(monkeypatch):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=1.5)
        queue.append(job("a"))
        taken = queue.take("jobs", "w1", ["training_job:tinker"])
        renew = queue.extend_lease
        recovered = threading.Event()
        attempts = []

        def interrupted(*args, **kwargs):
            attempts.append(kwargs["claim"])
            if len(attempts) == 1:
                raise RuntimeError("transient")
            extended = renew(*args, **kwargs)
            recovered.set()
            return extended

        monkeypatch.setattr(queue, "extend_lease", interrupted)
        with LeaseExtender(queue, taken, "w1") as extender:
            assert recovered.wait(10)
            assert not extender.lease_lost.is_set()
            assert queue.read("jobs", "a").lease_expires_at > taken.lease_expires_at
            assert queue.maintenance.requeue_expired() == ()
            cancelled = queue.cancel("jobs", "a", "cancelled")
            assert extender.lease_lost.wait(10)
            extender.thread.join(timeout=2)
            assert not extender.thread.is_alive()
            assert queue.read("jobs", "a") == cancelled
            assert attempts == [taken] * len(attempts) and len(attempts) >= 3

        # A clean shutdown must wake a blocked wait even on long leases and leave the new claim live.
        replacement = SQLWorkQueue(database, lease_seconds=60)
        replacement.retry("jobs", "a")
        retried = replacement.take("jobs", "w1", ["training_job:tinker"])
        extender = LeaseExtender(replacement, retried, "w1")
        sleeping = threading.Event()
        wait = extender.done.wait

        def signal_wait(timeout):
            sleeping.set()
            return wait(timeout)

        monkeypatch.setattr(extender.done, "wait", signal_wait)
        with extender:
            assert sleeping.wait(5)
            started = time.monotonic()
        assert time.monotonic() - started < 2
        assert not extender.thread.is_alive() and not extender.lease_lost.is_set()
        assert replacement.read("jobs", "a") == retried
        assert replacement.finish("jobs", "a", "w1", {}, claim=retried).state == "finished"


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
    # Each returned item is the stored one, and the changes have consecutive numbers.
    assert all(queue.read(item.queue, item.id) == item for item in requeued)
    first = live.changed_sequence + 1
    assert [item.changed_sequence for item in requeued] == [first, first + 1, first + 2]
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
        patch.setattr(queue.database, "write", forbid_write)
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


class FailingWorker(QueueWorker):
    """A worker whose every item ends with ``error``."""

    def __init__(self, queue: WorkQueue, error: Exception, worker_id: str = "w") -> None:
        super().__init__(queue, "jobs", ["training_job:tinker"], worker_id=worker_id)
        self.error = error

    def run_item(self, item, lease_lost):
        raise self.error


class CapacityWorker(QueueWorker):
    """A worker whose items with an ID in ``refused`` find no capacity, and whose other items finish."""

    def __init__(self, queue: WorkQueue, refused: frozenset[str], *, worker_id="w", poll_seconds=0.2) -> None:
        super().__init__(queue, "jobs", ["training_job:tinker"], worker_id=worker_id, poll_seconds=poll_seconds)
        self.refused = refused

    def run_item(self, item, lease_lost):
        if item.id in self.refused:
            raise ItemDeferredError("waiting for sandbox capacity")
        return {}


def warnings_of(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


# Include malformed UTF-8 decoded with surrogateescape, as well as ordinary Unicode and embedded NUL.
FAILURE_MESSAGES = st.text(
    st.one_of(st.characters(), st.sampled_from("\x00 \r\n\t"), st.integers(0xD800, 0xDFFF).map(chr)), max_size=64
)


def stored_message(message: str, default: str = "no message") -> str:
    """An independent character-by-character oracle for the error column."""

    def escaped(char: str) -> str:
        if char == "\x00":
            return r"\x00"
        if "\ud800" <= char <= "\udfff":
            return f"\\u{ord(char):04x}"
        return char

    return "".join(escaped(char) for char in message.strip()) or default


@pytest.mark.integration
def test_a_worker_warns_once_with_the_persisted_failure_after_its_last_attempt(caplog, monkeypatch):
    # Keep the raw exception trace in this process. The xdist report channel can only carry UTF-8.
    monkeypatch.setattr(workers.logger, "handlers", [caplog.handler])
    monkeypatch.setattr(workers.logger, "propagate", False)

    @settings(max_examples=12, deadline=None)
    @given(
        st.sampled_from([ItemFailedError, ValueError, PluginConfigError, RuntimeConfigError, RuntimeError]),
        FAILURE_MESSAGES,
        st.integers(1, 4),
    )
    @example(ItemFailedError, " ", 2)
    @example(ItemFailedError, "bad\x00record\udfff", 1)
    @example(ValueError, "bad input", 2)
    @example(PluginConfigError, "bad plugin config", 2)
    @example(RuntimeConfigError, "bad runtime config", 2)
    @example(RuntimeError, "modal run failed:\n  the export failed\n", 2)
    @example(RuntimeError, "", 1)
    @example(RuntimeError, "retry\udb6d", 2)
    def check(error_type, message, limit):
        caplog.clear()
        terminal_attempt = limit if error_type in (RuntimeError, RuntimeConfigError) else 1
        text = message if error_type is ItemFailedError else f"{error_type.__name__}: {message}"
        expected = stored_message(text, default="the work item failed")
        with closing(SQLiteCoordinationDatabase(None)) as database:
            queue = SQLWorkQueue(database, max_attempts={"jobs": limit})
            queue.append(job("a"))
            # A stop hands the item to another worker without spending even the last attempt.
            assert FailingWorker(queue, WorkerStoppedError(), "stopping").run_once()
            assert queue.read("jobs", "a").state == "queued"
            assert warnings_of(caplog) == []
            for attempt in range(1, terminal_attempt + 1):
                worker = FailingWorker(queue, error_type(message))
                assert worker.run_once()
                item = queue.read("jobs", "a")
                assert item.error == expected and item.worker_id is None
                assert item.attempt_count - item.stopped_attempt_count == attempt
                if attempt < terminal_attempt:
                    assert item.state == "queued" and warnings_of(caplog) == []
            assert item.state == "failed"
            assert not worker.run_once()
            assert warnings_of(caplog) == [f"work item jobs/a of scenario s failed: {expected}"]
            errors = [record.exc_info[1] for record in caplog.records if record.levelno == logging.ERROR]
            assert len(errors) == (0 if error_type is ItemFailedError else terminal_attempt)
            assert all(type(error) is error_type and str(error) == message for error in errors)

    with caplog.at_level(logging.WARNING, logger=workers.__name__):
        check()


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


class WaitingWorker(QueueWorker):
    """A worker whose items run until ``release`` is set, or until the worker stops."""

    def __init__(self, queue: WorkQueue, slots: int) -> None:
        super().__init__(queue, "jobs", ["training_job:tinker"], worker_id="w", poll_seconds=0.01, slots=slots)
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.running: set[str] = set()
        self.most_running = 0

    def run_item(self, item, lease_lost):
        with self.lock:
            self.running.add(item.id)
            self.most_running = max(self.most_running, len(self.running))
        try:
            while not self.release.wait(0.01):
                if self.stopped.is_set():
                    raise WorkerStoppedError
            return {}
        finally:
            with self.lock:
                self.running.discard(item.id)


@pytest.mark.integration
@pytest.mark.parametrize("slots", [1, 2, 3, 5])
def test_worker_slots_bound_inflight_jobs_and_return_claims_for_the_next_process(tmp_path, slots):
    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as database:
        queue = SQLWorkQueue(database, lease_seconds=10)
        ids = "abcde"
        for item_id in ids:
            queue.append(job(item_id, serial_key=None))
        for invalid in (0, True, 1.5, -slots):
            with pytest.raises(ValueError, match="slots"):
                WaitingWorker(queue, slots=invalid)
        assert all(queue.read("jobs", key).state == "queued" for key in ids)
        worker = WaitingWorker(queue, slots=slots)
        worker.start()
        try:
            wait_until(lambda: len(worker.running) == slots)
            assert all(queue.read("jobs", key).state == "queued" for key in ids[slots:])
        finally:
            worker.stop()
        assert worker.most_running == slots and worker.item_threads == []
        assert [r.state for r in queue.items("jobs")] == ["queued"] * len(ids)

    # Reopen the store and drain every returned item with one spent attempt per job.
    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as reopened:
        queue = SQLWorkQueue(reopened, lease_seconds=10)
        worker = WaitingWorker(queue, slots=slots)
        worker.start()
        try:
            wait_until(lambda: len(worker.running) == slots)
            worker.release.set()
            wait_until(lambda: all(queue.read("jobs", key).state == "finished" for key in ids))
        finally:
            worker.stop()
        assert worker.most_running == slots and worker.item_threads == []
        assert [r.attempt_count for r in queue.items("jobs")] == [2 if i < slots else 1 for i in range(len(ids))]
        assert all(r.attempt_count - r.stopped_attempt_count == 1 for r in queue.items("jobs"))


@pytest.mark.integration
def test_capacity_backoff_survives_worker_replacement_without_spending_an_attempt(monkeypatch):
    # AgentENV's 503 ends with a newline. The cleaned reason must survive every handoff.
    refusal = 'waiting for sandbox capacity: AgentENV refused a sandbox (HTTP 503): {"code":503}\n'
    now = 1000.0
    monkeypatch.setattr(workers.time, "time", lambda: now)
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={"jobs": 1})
        queue.append(job("a"))
        stops = 0
        for count_refused, delay in enumerate((30, 60, 120, 240, 480, 600, 600), 1):
            if count_refused == 2:
                # An unrelated stop is a give-back, but must not advance the capacity backoff.
                queue.take("jobs", "stopping", ["training_job:tinker"])
                queue.give_back("jobs", "a", "stopping")
                stops += 1
            worker = FailingWorker(queue, ItemDeferredError(refusal), worker_id=f"w{count_refused}")
            assert worker.run_once()
            item = queue.read("jobs", "a")
            assert (item.state, item.worker_id, item.error) == ("queued", None, refusal.strip())
            assert item.available_at == now + delay
            assert item.attempt_count == item.stopped_attempt_count == count_refused + stops
            assert item.deferred_attempt_count == count_refused and queue.has_attempts_left(item)
            assert not worker.run_once()
            now += delay
        # Even on a one-attempt queue, the item can still finish when a sandbox becomes available.
        assert CapacityWorker(queue, frozenset()).run_once()
        assert queue.read("jobs", "a").state == "finished"


@pytest.mark.property
def test_fresh_capacity_backoff_after_retry_leaves_other_jobs_runnable():
    @settings(max_examples=7, deadline=None)
    @given(st.integers(1, 6), st.lists(st.integers(0, 3), min_size=1, max_size=3))
    @example(2, [1])
    def check(refusals, batches):
        now = 1000.0
        with closing(SQLiteCoordinationDatabase(None)) as database:
            database.current_time = lambda: now
            queue = SQLWorkQueue(database, max_attempts={"jobs": 1})
            queue.append(job("large", serial_key=None))
            queue.write_metadata("jobs", "large", "run", "r1")
            refused = CapacityWorker(queue, frozenset({"large"}))
            for i in range(refusals):
                assert refused.run_once()
                now += min(600, 30 * 2**i)
            assert FailingWorker(queue, ItemFailedError("the sandbox stopped")).run_once()
            failed = queue.read("jobs", "large")
            assert (failed.state, failed.deferred_attempt_count) == ("failed", refusals)
            again = queue.retry("jobs", "large")
            assert (again.attempt_count, again.stopped_attempt_count, again.deferred_attempt_count) == (
                refusals + 1,
                refusals,
                0,
            )
            assert DEFERRED_ATTEMPTS not in again.metadata and again.metadata["run"] == "r1"
            for i, size in enumerate(batches):
                small = [f"small-{i}-{j}" for j in range(size)]
                for name in small:
                    queue.append(job(name, serial_key=None))
                assert refused.run_once()
                waiting = queue.read("jobs", "large")
                assert (waiting.state, waiting.error) == ("queued", "waiting for sandbox capacity")
                assert waiting.available_at == now + 30 * 2**i
                assert (waiting.stopped_attempt_count, waiting.deferred_attempt_count) == (refusals + i + 1, i + 1)
                for name in small:
                    assert refused.run_once()
                    assert queue.read("jobs", name).state == "finished"
                assert not refused.run_once()
                now = waiting.available_at
            queue.append(job("newer", serial_key=None))
            assert CapacityWorker(queue, frozenset()).run_once()
            assert queue.read("jobs", "large").state == "finished" and queue.read("jobs", "newer").state == "queued"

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
    committed = queue.read_changes("jobs", other.changed_sequence, limit=len(ids))
    assert [item.id for item in committed] == requested[:IN_LIST_SIZE]
    assert queue.read("jobs", held.id) == held
    assert queue.cancel_items("jobs", requested, "cancelled") == len(ids) - 1 - len(committed)
    assert queue.read("jobs", ids[0]) == done and queue.read("other", ids[2]) == other
    cancelled = queue.read_items("jobs", ids[1:])
    assert {(item.state, item.error, item.worker_id, item.lease_expires_at) for item in cancelled} == {
        ("failed", "cancelled", None, None)
    }
    assert all(item.ended_at is not None and item.cancelled for item in cancelled)
    changes = queue.read_changes("jobs", other.changed_sequence, limit=len(ids))
    assert changes[: len(committed)] == committed
    assert [item.id for item in changes] == list(reversed(ids[1:]))
    assert [item.changed_sequence for item in changes] == list(
        range(other.changed_sequence + 1, other.changed_sequence + len(ids))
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
def test_control_takeover_serializes_publication_and_fences_all_earlier_generations(open_coordination, monkeypatch):
    stores = open_coordination(lease_seconds=10)
    lease, table = stores.lease, stores.served
    first = lease.acquire("control-a", now=0)
    assert first.number == 1 and lease.acquire("control-b", now=5) is None
    assert lease.extend("control-a", now=6).expires_at == 16
    checked, release, taking, taken = (threading.Event() for _ in range(4))
    check = table.checked

    def pause_after_check(connection, number):
        check(connection, number)
        checked.set()
        assert release.wait(5)

    def take_over():
        taking.set()
        value = lease.acquire("control-b", now=17)
        taken.set()
        return value

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as executor:
        patch.setattr(table, "checked", pause_after_check)
        writing = executor.submit(table.request, "s", serve_payload("a"), control_lease_number=first.number, now=7)
        try:
            assert checked.wait(2)
            takeover = executor.submit(take_over)
            assert taking.wait(2)
            assert not taken.wait(0.05)
        finally:
            release.set()
        published = writing.result(2)
        assert published.state == "queued"
        second = takeover.result(2)
    assert second.instance_id == "control-b" and second.number == 2
    assert lease.extend("control-a", now=17) is None and lease.current() == second
    assert not lease.release("control-a", now=18)
    assert lease.release("control-b", now=18)
    current = lease.acquire("control-a", now=19)
    assert current.number == 3

    served = ServedArtifact("artifact-1", "http://engine:8000/", "artifact-1")
    assert served.url == "http://engine:8000"
    before = table.changed_sequence()
    model = ScenarioModel("s")
    stop = ScheduledStop(served, 30)
    for stale in (first, second):
        with pytest.raises(ControlLeaseConflictError):
            table.request("s", serve_payload("b"), control_lease_number=stale.number, now=20)
        with pytest.raises(ControlLeaseConflictError):
            table.write(model, served, control_lease_number=stale.number)
        with pytest.raises(ControlLeaseConflictError):
            table.schedule_stop(stop, control_lease_number=stale.number)
    assert table.changed_sequence() == before and table.current_request("s") == published
    assert table.read_scenario("s") == {} and table.due_stops(30) == ()

    table.write(model, served, control_lease_number=current.number)
    assert table.read(model) == served and table.read_scenario("s") == {"active": served}
    assert table.read(ScenarioModel("s", "judge")) is None
    assert table.is_referenced(served) and table.changed_sequence() > before
    table.schedule_stop(stop, control_lease_number=current.number)
    assert table.due_stops(29) == () and table.due_stops(30) == (stop,)
    with pytest.raises(ControlLeaseConflictError):
        table.delete(model, control_lease_number=first.number)
    assert table.delete(model, control_lease_number=current.number) == served
    assert not table.is_referenced(served)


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
def test_a_served_artifact_is_reachable_and_names_one_model():
    with pytest.raises(ValueError, match="HTTP"):
        ServedArtifact("a", "ftp://engine", "a")
    with pytest.raises(ValueError, match="credentials"):
        ServedArtifact("a", "http://user:secret@engine", "a")
    for scheme, host, model in product(("http", "https"), ("e", "e:9990"), ("m", "owner/model")):
        served = ServedArtifact("a", f"{scheme}://{host}", model)
        assert ServedArtifact.from_json(served.to_json()) == served


@pytest.mark.integration
def test_matching_control_numbers_do_not_allow_cross_database_publication():
    with closing(SQLiteCoordinationDatabase(None)) as first, closing(SQLiteCoordinationDatabase(None)) as second:
        q1, q2 = SQLWorkQueue(first), SQLWorkQueue(second)
        lease1, lease2 = SQLControlLease(first), SQLControlLease(second)
        number = lease1.acquire("control", now=0).number
        assert lease2.acquire("control", now=0).number == number
        with pytest.raises(ValueError, match="share a coordination database"):
            SQLServedModels(q1, lease2)
        table1 = SQLServedModels(q1, lease1)
        table2 = SQLServedModels(q2, lease2)
        table1.request("s", serve_payload("a"), control_lease_number=number, now=0)
        assert table2.current_request("s") is None and q2.items(SERVING_QUEUE) == ()
        held = q1.take(SERVING_QUEUE, "w", [SERVING_KIND], now=1)
        with pytest.raises(WorkLeaseLostError):
            table2.complete_request(
                held,
                "w",
                {},
                owner=take_inference_owner(q2, "w", now=1),
                serving_config={},
                stop_delay_seconds=0,
                now=2,
            )
        assert table1.current_request("s") == held and table2.read_scenario("s") == {}


@pytest.mark.property
def test_serving_publication_is_atomic_across_reassignment_invalid_routes_and_retention(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    cases = count()

    @settings(max_examples=5, deadline=None)
    @given(st.integers(1, 5), st.booleans())
    @example(1, False)
    @example(2, True)
    def check(aliases, expire):
        scenario = f"scenario-{next(cases)}"
        assert table.current_request(scenario) is None
        request = partial(table.request, scenario, serve_payload("a"), control_lease_number=lease.number)
        requested = request(now=0)
        assert requested.state == "queued" and requested.started_at is None
        assert request(now=1) == requested
        assert table.read_scenario(scenario) == {}
        first = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        now = 2
        if expire:
            queue.maintenance.requeue_expired(now=12)
            now = 13
        owner = take_inference_owner(queue, "worker", now=now)
        held = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=now) if expire else first
        served = ServedArtifact("a", "http://engine-a", "model-a")
        routes = {"active": served, **{f"alias-{i}": served for i in range(aliases)}}
        complete = partial(
            table.complete_request,
            worker_id="worker",
            owner=owner,
            serving_config={"temperature": 0.3},
            stop_delay_seconds=10,
            now=now + 1,
        )
        before = table.changed_sequence()
        if expire:
            with pytest.raises(WorkLeaseLostError, match="later attempt"):
                complete(first, models=routes)
        # The invalid alias follows valid writes, so a partial commit would leak a live route.
        with pytest.raises(ValueError, match="model name"):
            complete(held, models={**routes, "": served})
        assert table.changed_sequence() == before and table.read_scenario(scenario) == {}
        assert table.read_serving_config(scenario) == {} and table.current_request(scenario) == held
        done = complete(held, models=routes)
        assert done.state == "finished" and done.result == {key: served.to_json() for key in routes}
        assert table.current_request(scenario) == done
        assert table.read_scenario(scenario) == routes
        assert table.read_serving_config(scenario) == {"temperature": 0.3}
        assert queue.maintenance.delete_final(finished_before=100) == 0
        assert table.current_request(scenario) == done
        queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=now + 2)
        assert queue.maintenance.delete_final(finished_before=100) == 1

    check()


@pytest.mark.integration
def test_supersession_withdrawal_and_reselection_keep_only_the_latest_routes_and_weights(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "first", now=0)
    request = partial(table.request, "s", control_lease_number=lease.number, stop_delay_seconds=10)
    take = partial(queue.take, SERVING_QUEUE, "first", [SERVING_KIND])
    complete = partial(table.complete_request, worker_id="first", owner=owner, stop_delay_seconds=10)
    request(serve_payload("a"), now=0)
    old = take(now=1)
    waiting = request(serve_payload("b"), now=2)
    newest = request(serve_payload("c"), now=3)
    assert queue.read(SERVING_QUEUE, waiting.id).state == "failed"
    assert queue.read(SERVING_QUEUE, old.id) == old
    assert queue.take(SERVING_QUEUE, "second", [SERVING_KIND], now=4) is None
    abandoned = ServedArtifact("a", "http://old", "a")
    obsolete = complete(old, models={"active": abandoned}, serving_config={}, now=4)
    assert obsolete.state == "finished" and obsolete.result == {}
    assert table.read_scenario("s") == {}
    first_stop = ScheduledStop(abandoned, 14)
    assert table.due_stops(14) == (first_stop,)
    current = take(now=5)
    assert current.id == newest.id and queue.maintenance.delete_final(finished_before=100) == 2
    assert table.current_request("s") == current

    served = ServedArtifact("c", "http://engine", "c")
    before = table.changed_sequence()
    complete(current, models={"active": served}, serving_config={"temperature": 0.3}, now=6)
    assert table.read_serving_config("s") == {"temperature": 0.3}
    assert table.changed_sequence() > before
    for weights in ({"a": 50, "b": 25, "c": 25}, {"active": 100, "absent": 0}):
        before = table.changed_sequence()
        table.write_traffic_weights("s", weights, control_lease_number=lease.number)
        assert table.read_traffic_weights("s") == weights and table.changed_sequence() > before

    queue.extend_lease(INFERENCE_OWNER_QUEUE, owner.id, "first", now=7)
    request(serve_payload("b"), now=7)
    running = take(now=8)
    withdrawn = request(WITHDRAWAL, now=9)
    assert withdrawn.state == "finished" and withdrawn.payload == {}
    assert table.read_scenario("s") == table.read_serving_config("s") == table.read_traffic_weights("s") == {}
    assert table.due_stops(18) == (first_stop,)
    assert table.due_stops(19) == (first_stop, ScheduledStop(served, 19))
    late = complete(running, models={"active": served}, serving_config={"temperature": 0.9}, now=10)
    assert late.result == {} and table.current_request("s") == withdrawn
    assert table.read_scenario("s") == table.read_serving_config("s") == table.read_traffic_weights("s") == {}
    again = request(serve_payload("c"), now=11)
    assert again.id not in {current.id, running.id, withdrawn.id}
    assert table.current_request("s") == again
    restored = complete(take(now=12), models={"active": served}, serving_config={}, now=13)
    assert table.current_request("s") == restored
    assert table.read_scenario("s") == {"active": served}
    assert table.is_referenced(served) and not table.is_referenced(abandoned)
    assert table.due_stops(20) == (first_stop, ScheduledStop(served, 20))


@pytest.mark.property
def test_serving_replays_are_read_only_except_for_explicit_retries_under_current_control(
    open_coordination, monkeypatch
):
    stores = open_coordination(lease_seconds=10)
    table, queue = stores.served, stores.queue
    cases = count()
    real_write = table.database.write
    writes = []

    def tracked_write(sequence):
        writes.append(sequence)
        return real_write(sequence)

    monkeypatch.setattr(table.database, "write", tracked_write)

    @settings(max_examples=5, deadline=None)
    @given(st.lists(st.integers(0, 9), min_size=1, max_size=4))
    @example([0, 2])
    def check(retries):
        case = next(cases)
        scenario = f"scenario-{case}"
        clock = 30 * case
        control = stores.lease.acquire(f"control-{case}", now=clock)
        payload = serve_payload("a")
        request = partial(table.request, scenario, control_lease_number=control.number, now=clock + 1)
        current = request(payload)
        with pytest.raises(ControlLeaseConflictError):
            table.request("empty", payload, control_lease_number=control.number + 1)
        for count_retries in retries:
            writes.clear()
            assert request(payload) == current
            with pytest.raises(ControlLeaseConflictError):
                table.request(scenario, payload, control_lease_number=control.number + 1)
            assert writes == []
            item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=clock + 2)
            assert item.id == current.id
            writes.clear()
            assert request(payload) == item and writes == []
            failed = queue.fail(SERVING_QUEUE, item.id, "worker", "cannot start", retryable=False, now=clock + 3)
            writes.clear()
            assert request(payload) == failed
            with pytest.raises(ValueError, match="automatic_retries"):
                request(payload, retry_failed=True, automatic_retries=-1)
            assert writes == []
            current = request(payload, retry_failed=True, automatic_retries=count_retries)
            assert current.id != item.id and current.state == "queued" and writes == [WORK_SEQUENCE]
            assert current.metadata == ({AUTOMATIC_RETRIES: count_retries} if count_retries else {})
        other = request(serve_payload("b"), automatic_retries=3)
        assert other.metadata == {}
        successor = stores.lease.acquire(f"next-{case}", now=clock + 11)
        with pytest.raises(ControlLeaseConflictError):
            request(WITHDRAWAL, now=clock + 12)
        assert table.current_request(scenario) == other
        table.request(scenario, WITHDRAWAL, control_lease_number=successor.number, now=clock + 12)
        assert queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=clock + 13) is None

    check()


@pytest.mark.integration
def test_endpoint_calls_outlive_routes_and_cleanup_failures_respect_the_stop_deadline(
    open_coordination, monkeypatch, caplog
):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table = stores.served
    assert table.due_or_idle_stops(10) == ()
    due = ScheduledStop(ServedArtifact("due", "http://one", "m1"), 10)
    busy = ScheduledStop(ServedArtifact("busy", "http://two", "m2"), 20)
    idle = ScheduledStop(ServedArtifact("idle", "http://one", "m2"), 30)
    alias = ScheduledStop(ServedArtifact("alias", "http://two", "m2"), 40)
    other_idle = ScheduledStop(ServedArtifact("other", "http://two", "m1"), 50)
    for stop in (other_idle, alias, idle, busy, due):
        table.schedule_stop(stop, control_lease_number=lease.number)
    for scenario, stop in (("s", busy), ("t", alias), ("u", due)):
        table.write(ScenarioModel(scenario), stop.served, control_lease_number=lease.number)
    sequence = table.changed_sequence()
    first = table.begin_request("s", busy.served)
    second = table.begin_request("t", alias.served)
    due_calls = [table.begin_request("u", due.served) for _ in range(2)]
    assert first and second and all(due_calls) and len({first, second, *due_calls}) == 4
    assert table.begin_request("s", alias.served) is None and table.changed_sequence() == sequence
    harness = table.begin_request("s", alias.served, require_artifact=False)
    assert harness
    table.end_request(harness)
    assert not table.has_requests(other_idle.served)
    for scenario in ("s", "t", "u"):
        table.delete(ScenarioModel(scenario), control_lease_number=lease.number)
    assert table.begin_request("s", busy.served) is None

    statements = []

    def record_statement(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    engine = table.database.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", record_statement)
    try:
        found = table.due_or_idle_stops(10)
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", record_statement)
    assert len(statements) == 1 and found == (due, idle, other_idle)
    table.end_request(second)
    table.end_request(second)
    assert table.has_requests(alias.served) and table.due_or_idle_stops(10) == found

    def unavailable(*, write):
        raise OSError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(table.database, "connection", unavailable)
        table.end_request(first)
    assert "stop deadline still applies" in caplog.text
    assert table.has_requests(busy.served)
    assert table.due_or_idle_stops(19) == found
    assert table.due_or_idle_stops(20) == (due, busy, idle, other_idle)
    table.end_request(first)
    assert not table.has_requests(alias.served)
    assert table.due_or_idle_stops(10) == (due, busy, idle, alias, other_idle)
    for call in due_calls:
        table.end_request(call)


@pytest.mark.integration
def test_withdrawal_waits_for_rechecked_admission_and_cleanup_observes_the_last_call(open_coordination, monkeypatch):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table = stores.served
    served = ServedArtifact("a", "http://engine", "model")
    table.write(ScenarioModel("s"), served, control_lease_number=lease.number)
    inserting, release, withdrawing, withdrawn = (threading.Event() for _ in range(4))

    def before_insert(conn, cursor, statement, params, context, many):
        if context.isinsert and context.compiled.statement.table.name == "serving_request":
            inserting.set()
            assert release.wait(10)

    def withdraw():
        withdrawing.set()
        table.request("s", WITHDRAWAL, control_lease_number=lease.number, stop_delay_seconds=10, now=1)
        withdrawn.set()

    # Consume the first locking SELECT to model a binding replaced during admission.
    def miss_old_row(conn, clause, multiparams, params, execution_options, result):
        assert result.fetchone() is not None

    engine = table.database.engine
    with monkeypatch.context() as patch:
        patch.setattr(type(table.database), "locks_rows", True)
        sqlalchemy.event.listen(engine, "after_execute", miss_old_row, once=True)
        try:
            admitted = table.begin_request("s", served)
            assert admitted and table.has_requests(served)
        finally:
            sqlalchemy.event.remove(engine, "after_execute", miss_old_row)
    sqlalchemy.event.listen(engine, "before_cursor_execute", before_insert)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            admission = executor.submit(table.begin_request, "s", served)
            try:
                assert inserting.wait(5)
                retirement = executor.submit(withdraw)
                assert withdrawing.wait(5)
                assert not withdrawn.wait(0.05)
            finally:
                release.set()
            concurrent = admission.result(5)
            assert concurrent and admitted != concurrent
            retirement.result(5)
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", before_insert)
    stop = ScheduledStop(served, 11)
    assert table.due_stops(11) == (stop,)
    assert table.has_requests(served) and table.begin_request("s", served) is None
    table.end_request(admitted)
    assert table.has_requests(served) and table.due_or_idle_stops(10) == ()
    table.end_request(concurrent)
    assert not table.has_requests(served) and table.due_or_idle_stops(10) == (stop,)


@pytest.mark.integration
def test_endpoint_aliases_survive_replacement_until_last_withdrawal_and_fence_stale_cleanup(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    previous = ServedArtifact("old", "http://engine", "shared-model")
    current = ServedArtifact("new", previous.url, previous.model_name)
    request = partial(table.request, control_lease_number=lease.number, stop_delay_seconds=10)
    for i, (scenario, served) in enumerate((("s", previous), ("s", current), ("t", current))):
        request(scenario, serve_payload(served.artifact_id), now=i)
        item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=i)
        table.complete_request(
            item, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=i
        )
        assert table.read_scenario(scenario) == {"active": served}
        assert table.is_referenced(previous) and table.due_stops(100) == ()
    request("s", WITHDRAWAL, now=3)
    assert table.is_referenced(previous) and table.due_stops(100) == ()
    request("t", WITHDRAWAL, now=4)
    stop = ScheduledStop(current, 14)
    assert not table.is_referenced(previous) and table.due_stops(14) == (stop,)
    queue.extend_lease(INFERENCE_OWNER_QUEUE, owner.id, "worker", now=9)
    queue.append(NewWork(SERVING_QUEUE, "stop-1", "t", STOP_SERVING_KIND, {}, serial_key=SERVING_QUEUE), now=14)
    item = queue.take(SERVING_QUEUE, "worker", [STOP_SERVING_KIND], now=14)
    table.schedule_stop(ScheduledStop(current, 30), control_lease_number=lease.number)
    done = table.complete_stop(item, "worker", stop, owner=owner, now=15)
    assert done.state == "finished" and table.due_stops(30) == (ScheduledStop(current, 30),)
    assert table.current_request("t").payload == {}


@pytest.mark.integration
def test_recovery_requeues_completed_selections_once_and_keeps_only_adopted_engines(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    live, gone = ServedArtifact("a", "http://live", "a"), ServedArtifact("b", "http://gone", "b")
    request = partial(table.request, control_lease_number=lease.number)
    completed = {}
    for scenario, served in (("live", live), ("gone", gone)):
        request(scenario, serve_payload(served.artifact_id), now=0)
        running = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        completed[scenario] = table.complete_request(
            running, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=2
        )
    failed = request("failed", serve_payload("b"), now=0)
    queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    failed = queue.fail(SERVING_QUEUE, failed.id, "worker", "cannot load", retryable=False, now=2)
    unchanged = {
        "failed": failed,
        "queued": request("queued", serve_payload("c"), now=3),
        "withdrawn": request("withdrawn", WITHDRAWAL, now=3),
    }
    previous = ServedArtifact("previous-c", "http://engine", "previous-c")
    table.write(ScenarioModel("queued"), previous, control_lease_number=lease.number)
    table.write(ScenarioModel("failed"), previous, control_lease_number=lease.number)
    queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=3)
    new = take_inference_owner(queue, "worker", now=3)

    with pytest.raises(WorkLeaseLostError):
        table.recover_completed(owner, "worker", stop_delay_seconds=10, kept=(), now=4)
    assert table.current_requests(list(completed)) == completed and table.due_stops(14) == ()
    recover = partial(table.recover_completed, new, "worker", stop_delay_seconds=10)
    recover(kept=(live,), now=4)
    recovery = table.current_requests(list(completed))
    for name, original in completed.items():
        retried = recovery[name]
        assert retried.id != original.id and retried.payload == original.payload
        assert retried.state == "queued" and retried.metadata == {"recovery": True}
    assert table.read_scenario("live") == {"active": live}
    assert table.read_scenario("gone") == table.read_scenario("queued") == table.read_scenario("failed") == {}
    assert set(table.due_stops(14)) == {ScheduledStop(gone, 14), ScheduledStop(previous, 14)}
    assert table.current_requests(list(unchanged)) == unchanged

    # If adoption fails after startup, the next pass removes the remaining route without another retry.
    recover(kept=(), now=5)
    assert table.read_scenario("live") == {}
    assert set(table.due_stops(15)) == {ScheduledStop(gone, 14), ScheduledStop(previous, 14), ScheduledStop(live, 15)}
    with pytest.raises(WorkLeaseLostError):
        recover(kept=(), now=14)
    expected = {**recovery, **unchanged}
    assert table.current_requests(list(expected)) == expected


@pytest.mark.property
def test_only_latest_owner_can_publish_and_stop_across_repeated_expiry_and_recreation(open_coordination):
    stores = open_coordination(max_attempts={INFERENCE_OWNER_QUEUE: 6})
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    cases = count()

    @settings(max_examples=5, deadline=None)
    @given(st.lists(st.booleans(), min_size=1, max_size=4))
    @example([False])
    @example([True])
    @example([True, False, True])
    def check(recreations):
        scenario = f"case-{next(cases)}"
        served = ServedArtifact("a", "http://engine", "a")
        owner_job = NewWork(INFERENCE_OWNER_QUEUE, scenario, "runtime", INFERENCE_OWNER_QUEUE)
        queue.append(owner_job, now=0)
        take_owner = partial(queue.take, INFERENCE_OWNER_QUEUE, "worker", [INFERENCE_OWNER_QUEUE])
        owner = take_owner(now=0)
        table.request(scenario, serve_payload("a"), control_lease_number=lease.number, now=0)
        startup = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        publish = partial(
            table.complete_request, startup, "worker", {"active": served}, serving_config={}, stop_delay_seconds=10
        )
        stale = []
        now = 0
        for recreate in recreations:
            stale.append(owner)
            renewed = queue.extend_lease(SERVING_QUEUE, startup.id, "worker", now=now + 7)
            with pytest.raises(WorkLeaseLostError):
                publish(owner=owner, now=now + 11)
            assert table.read_scenario(scenario) == {} and table.current_request(scenario) == renewed
            if recreate:
                queue.cancel(INFERENCE_OWNER_QUEUE, owner.id, "shutdown")
                queue.maintenance.delete_final(finished_before=time.time() + 1)
                queue.append(owner_job, now=now + 11)
            else:
                queue.maintenance.requeue_expired(now=now + 11)
            now += 12
            owner = take_owner(now=now)
            assert (owner.created_sequence != stale[-1].created_sequence) == recreate
            assert owner.attempt_count == (1 if recreate else stale[-1].attempt_count + 1)
            queue.extend_lease(SERVING_QUEUE, startup.id, "worker", now=now)
        for old in stale:
            with pytest.raises(WorkLeaseLostError, match="later attempt"):
                publish(owner=old, now=now + 1)
        assert not table.read_scenario(scenario)
        assert publish(owner=owner, now=now + 1).state == "finished"
        assert table.read_scenario(scenario) == {"active": served}

        stop = ScheduledStop(ServedArtifact("old", "http://engine", "old"), now + 2)
        table.schedule_stop(stop, control_lease_number=lease.number)
        queue.append(
            NewWork(SERVING_QUEUE, f"stop-{scenario}", scenario, STOP_SERVING_KIND, serial_key=SERVING_QUEUE),
            now=now + 2,
        )
        cleanup = queue.take(SERVING_QUEUE, "worker", [STOP_SERVING_KIND], now=now + 2)
        for old in stale:
            with pytest.raises(WorkLeaseLostError, match="later attempt"):
                table.complete_stop(cleanup, "worker", stop, owner=old, now=now + 3)
            assert table.due_stops(now + 3) == (stop,) and queue.read(SERVING_QUEUE, cleanup.id) == cleanup
        assert table.complete_stop(cleanup, "worker", stop, owner=owner, now=now + 3).state == "finished"
        assert table.due_stops(now + 3) == ()
        queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=now + 4)

    check()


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


@pytest.mark.parametrize("outcome", ["finish", "fail", "absent"])
def test_terminal_job_selects_only_its_own_completed_record_upload(open_coordination, outcome):
    queue = open_coordination().queue
    original = queue.append(job("one"))
    old = queue.take("jobs", "worker", [original.kind])
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "uploading"}, lease=old)
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "stored"}, lease=old)
    assert queue.maintenance.requeue_expired(now=queue.current_time() + 60)
    current = queue.take("jobs", "worker", [original.kind])
    assert current.attempt_count == 2
    with pytest.raises(WorkLeaseLostError):
        queue.finish("jobs", "one", "worker", {}, claim=old)
    with pytest.raises(ValueError, match="current attempt"):
        queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"2": "uploading"}, lease=current)
    uploads = {"1": "stored", "2": "absent" if outcome == "absent" else "uploading"}
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=current)
    if outcome != "absent":
        uploads["2"] = "stored"
        queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=current)
    expected = (
        None
        if outcome == "absent"
        else job_records_content("one", created_sequence=original.created_sequence, attempt=2)
    )

    def complete(target):
        if outcome == "fail":
            target.fail("jobs", "one", "worker", "failed", retryable=False, claim=current)
        else:
            target.finish("jobs", "one", "worker", {}, claim=current)

    with pytest.raises(WorkLeaseLostError):
        queue.finish("jobs", "one", "worker", {})
    with pytest.raises(ValueError, match="current claim"):
        queue.retry("jobs", "one", metadata={RECORD_UPLOADS_KEY: {}})
    # Neither side of the selection survives a transaction failure.
    with pytest.raises(InterruptedError), queue.transaction() as transaction:
        complete(transaction)
        assert transaction.retained_job_records("s", "one") == expected
        raise InterruptedError
    assert not queue.read("jobs", "one").final
    assert queue.retained_job_records("s", "one") == job_records_content("one")
    complete(queue)
    assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
    assert queue.read("jobs", "one") is None
    assert queue.retained_job_records("s", "one") == expected
    assert queue.retained_job_records("other", "one") == job_records_content("one")
    queue.forget_job_records("other")
    assert queue.retained_job_records("s", "one") == expected
    queue.forget_job_records("s")
    assert queue.retained_job_records("s", "one") == job_records_content("one")


@pytest.mark.parametrize("interruption", ["expiry", "cancel", "retry", "upload"])
def test_unconfirmed_job_outcome_selects_no_records(queue, interruption):
    original = queue.append(job("one"))
    claim = queue.take("jobs", "worker", [original.kind])
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "uploading"}, lease=claim)
    if interruption != "upload":
        queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "stored"}, lease=claim)
    if interruption == "expiry":
        assert queue.maintenance.requeue_expired(now=queue.current_time() + 60)
    elif interruption == "cancel":
        queue.cancel("jobs", "one", "cancelled")
    else:
        queue.fail("jobs", "one", "worker", "failed", retryable=interruption == "retry", claim=claim)
    expected = None if interruption == "upload" else job_records_content("one")
    assert queue.retained_job_records("s", "one") == expected


@settings(max_examples=12, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=4))
@example([False])
@example([False, True, False])
def test_a_terminal_retry_selects_only_its_own_confirmed_upload(retries):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        original = queue.append(job("one"))
        uploads = {}
        previous = None
        expected = job_records_content("one")
        for attempt, confirmed in enumerate([True, *retries], start=1):
            if previous is not None:
                queue.retry("jobs", "one")
            claim = queue.take("jobs", "worker", [original.kind])
            uploads[str(attempt)] = "uploading"
            queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=claim)
            if previous is not None:
                with pytest.raises(WorkLeaseLostError):
                    queue.fail("jobs", "one", "worker", "late", retryable=False, claim=previous)
                assert queue.retained_job_records("s", "one") == expected
            if confirmed:
                uploads[str(attempt)] = "stored"
                queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=claim)
            failed = queue.fail("jobs", "one", "worker", "failed", retryable=False, claim=claim)
            assert failed.metadata[RECORD_UPLOADS_KEY] == uploads
            expected = (
                job_records_content("one", created_sequence=original.created_sequence, attempt=attempt)
                if confirmed
                else None
            )
            assert queue.retained_job_records("s", "one") == expected
            previous = claim
        assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
        assert queue.retained_job_records("s", "one") == expected


REQUEST_FINGERPRINT = hashlib.sha256(b"request-body").hexdigest()


def test_queue_request_commits_multiple_steps_and_replays_once(open_coordination):
    queue = open_coordination().queue
    calls = []
    leaked = []

    def operation(transaction):
        calls.append(True)
        leaked.append(transaction)
        transaction.append(job("first"), now=0)
        transaction.append(job("second"), now=0)
        claim = transaction.take("jobs", "worker", ["training_job:tinker"], now=1)
        transaction.start("jobs", claim.id, "worker", claim=claim, now=1)
        transaction.append_progress("jobs", claim.id, "worker", {"checkpoint": 1}, number=0, claim=claim, now=2)
        finished = transaction.finish("jobs", claim.id, "worker", {"done": True}, claim=claim, now=3)
        return {"id": finished.id, "revision": finished.changed_sequence}

    first = request_transaction(queue, "worker", "POST", "/tasks", "request-1", REQUEST_FINGERPRINT, operation, now=0)
    replay = request_transaction(
        queue, "worker", "POST", "/tasks", "request-1", REQUEST_FINGERPRINT, operation, now=10
    )
    assert first == ({"id": "first", "revision": 6}, False)
    assert replay == (first[0], True)
    assert calls == [True]
    assert queue.read("jobs", "first").state == "finished"
    assert queue.read("jobs", "second").changed_sequence == 2
    with pytest.raises(ReefError, match="transaction has ended"):
        leaked[0].read("jobs", "first")


def test_queue_request_rolls_back_effects_and_receipt_on_failure(open_coordination):
    queue = open_coordination().queue

    def failed(transaction):
        transaction.append(job("rollback"), now=0)
        raise ValueError("response construction failed")

    with pytest.raises(ValueError, match="response construction failed"):
        request_transaction(queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, failed, now=0)
    assert queue.read("jobs", "rollback") is None

    def succeeded(transaction):
        return {"sequence": transaction.append(job("rollback"), now=0).created_sequence}

    assert request_transaction(
        queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, succeeded, now=0
    ) == (
        {"sequence": 1},
        False,
    )


def test_queue_request_cannot_commit_a_caught_nested_queue_failure(open_coordination):
    queue = open_coordination().queue

    def operation(transaction):
        transaction.append(job("rollback"), now=0)
        with suppress(WorkLeaseLostError):
            transaction.finish("jobs", "rollback", "not-owner", {}, now=0)
        return {"ignored": True}

    with pytest.raises(ReefError, match="failed queue operation"):
        request_transaction(queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, operation, now=0)
    assert queue.read("jobs", "rollback") is None


def test_queue_request_refuses_to_persist_lease_tokens(open_coordination):
    queue = open_coordination().queue

    def operation(credential_field, transaction):
        transaction.append(job("secret"), now=0)
        return {"body": {credential_field: {"token": "must-not-persist"}}}

    for credential_field in ("claim", "lease", "owner_claim", "control_claim"):
        with pytest.raises(ValueError, match="must not contain lease tokens"):
            request_transaction(
                queue,
                "worker",
                "POST",
                "/tasks",
                "request",
                REQUEST_FINGERPRINT,
                partial(operation, credential_field),
                now=0,
            )
    assert queue.read("jobs", "secret") is None
    with queue.database.read() as connection:
        assert (
            connection.execute(
                sqlalchemy.select(sqlalchemy.func.count()).select_from(queue.database.tables.work_request)
            ).scalar_one()
            == 0
        )


def test_queue_request_scope_and_fingerprint_prevent_ambiguous_replay(open_coordination):
    queue = open_coordination().queue
    calls = []

    def operation(transaction):
        calls.append(True)
        return {"call": len(calls)}

    scopes = [
        ("first", "POST", "/tasks", "same"),
        ("second", "POST", "/tasks", "same"),
        ("first", "PUT", "/tasks", "same"),
        ("first", "POST", "/other", "same"),
        ("first", "POST", "/tasks", "other"),
    ]
    for number, scope in enumerate(scopes, start=1):
        assert request_transaction(queue, *scope, REQUEST_FINGERPRINT, operation, now=0) == ({"call": number}, False)
    with pytest.raises(WorkRequestConflictError):
        request_transaction(queue, *scopes[0], hashlib.sha256(b"changed").hexdigest(), operation, now=1)
    assert len(calls) == len(scopes)
    assert request_transaction(queue, *scopes[0], REQUEST_FINGERPRINT, operation, now=1) == ({"call": 1}, True)


def test_queue_request_concurrent_replays_allocate_one_attempt(open_coordination):
    queue = open_coordination().queue
    queue.append(job("concurrent"), now=0)
    barrier = threading.Barrier(8)

    def operation(transaction):
        claim = transaction.take("jobs", "worker", ["training_job:tinker"], now=1)
        return {"id": claim.id, "attempt": claim.attempt_count}

    def request():
        barrier.wait(timeout=10)
        return request_transaction(queue, "worker", "POST", "/claims", "same", REQUEST_FINGERPRINT, operation, now=1)

    with ThreadPoolExecutor(max_workers=8) as executor:
        replies = list(executor.map(lambda _: request(), range(8)))
    assert [reply for reply, replayed in replies if not replayed] == [{"id": "concurrent", "attempt": 1}]
    assert all(reply == {"id": "concurrent", "attempt": 1} for reply, _ in replies)
    assert queue.read("jobs", "concurrent").attempt_count == 1


def test_coalescing_requires_admission_mode_scenario_kind_and_data_owner(open_coordination):
    queue = open_coordination().queue
    appended = queue.append(
        NewWork("data_sync", "append", "s", "data_sync", {"owner": "a"}, serial_key="shared"), now=0
    )
    first = queue.request("data_sync", "s", "data_sync", "shared", {"owner": "a"}, available_at=10, now=1)
    other_owner = queue.request("data_sync", "s", "data_sync", "shared", {"owner": "b"}, now=2)
    other_scenario = queue.request("data_sync", "other", "data_sync", "shared", {"owner": "a"}, now=3)
    other_kind = queue.request("data_sync", "s", "other", "shared", {}, now=4)
    repeated = queue.request("data_sync", "s", "data_sync", "shared", {"owner": "a"}, available_at=5, now=5)
    assert len({appended.id, first.id, other_owner.id, other_scenario.id, other_kind.id}) == 5
    assert appended.submission_mode == "append"
    assert first.submission_mode == repeated.submission_mode == "coalesce"
    assert first.id == repeated.id and repeated.available_at == 5
    assert queue.read("data_sync", appended.id).payload == {"owner": "a"}
    spaced = queue.request("data_sync", "s", "data_sync", "shared", {"owner": " a"}, now=6)
    assert spaced.id != first.id
    assert queue.request("data_sync", "s", "data_sync", "shared", {"owner": " a"}, now=7).id == spaced.id


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_request_receipt_and_signing_key_survive_reopen_and_mode_upgrade(backend, request, tmp_path):
    if backend == "postgres":
        url, schema = request.getfixturevalue("postgres_config")

    def opened():
        if backend == "postgres":
            return PostgresCoordinationDatabase(url, schema=schema)
        return SQLiteCoordinationDatabase(tmp_path / "coordination")

    with closing(opened()) as database:
        queue = SQLWorkQueue(database)
        secret = signing_key(queue)
        assert len(bytes.fromhex(secret)) == 32
        request_transaction(
            queue,
            "worker",
            "POST",
            "/tasks",
            "same",
            REQUEST_FINGERPRINT,
            lambda transaction: {"id": transaction.append(job("saved")).id},
            now=0,
        )
        table_name = database.tables.work_item.name if backend == "sqlite" else f"{schema}.work_item"
        with database.connection(write=True) as connection:
            connection.exec_driver_sql(f"ALTER TABLE {table_name} DROP COLUMN submission_mode")
            connection.exec_driver_sql(f"ALTER TABLE {table_name} DROP COLUMN cancelled")
    with closing(opened()) as database:
        queue = SQLWorkQueue(database)
        assert signing_key(queue) == secret
        assert queue.read("jobs", "saved").submission_mode == "append"
        assert queue.read("jobs", "saved").cancelled is False
        assert request_transaction(
            queue,
            "worker",
            "POST",
            "/tasks",
            "same",
            REQUEST_FINGERPRINT,
            lambda transaction: {"unexpected": True},
            now=1,
        ) == ({"id": "saved"}, True)


def test_queue_request_prunes_expired_receipts_in_bounded_batches(open_coordination):
    queue = open_coordination().queue
    table = queue.database.tables.work_request
    with queue.database.connection(write=True) as connection:
        connection.execute(
            sqlalchemy.insert(table),
            [
                {
                    "request_id": hashlib.sha256(str(number).encode()).hexdigest(),
                    "fingerprint": REQUEST_FINGERPRINT,
                    "reply_json": "{}",
                    "expires_at": 1,
                }
                for number in range(205)
            ],
        )
    request_transaction(
        queue,
        "worker",
        "POST",
        "/tasks",
        "fresh",
        REQUEST_FINGERPRINT,
        lambda transaction: {"new": True},
        now=2,
        retention_seconds=1,
    )
    with queue.database.read() as connection:
        remaining = connection.execute(sqlalchemy.select(sqlalchemy.func.count()).select_from(table)).scalar_one()
    assert remaining == 205 - 100 + 1
    assert request_transaction(
        queue, "worker", "POST", "/tasks", "fresh", REQUEST_FINGERPRINT, lambda transaction: {"expired": True}, now=3
    ) == ({"expired": True}, False)


def test_caught_validation_before_opening_sql_aborts_receipt_and_work(open_coordination):
    queue = open_coordination().queue

    def operation(transaction):
        transaction.append(job("rollback-validation"), now=0)
        with suppress(ValueError):
            transaction.write_metadata("jobs", "rollback-validation", "", "v")
        return {"ignored": True}

    with pytest.raises(ReefError, match="failed queue operation"):
        request_transaction(queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, operation, now=0)
    assert queue.read("jobs", "rollback-validation") is None
    response, replayed = request_transaction(
        queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, lambda transaction: {"new": True}, now=1
    )
    assert not replayed and response == {"new": True}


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
            if "WITH active_counts" in statement:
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
                assert "MATERIALIZE active_counts" in plan_text
                assert "work_item_by_queue_order (queue=? AND state=?)" in plan_text
                assert "work_item_by_scenario" not in plan_text
                assert "work_item_active_by_serial (queue=? AND serial_key=? AND created_sequence<?)" in plan_text
                assert "SCAN active_counts" not in plan_text
                assert "AUTOMATIC COVERING INDEX (group_key=?) LEFT-JOIN" in plan_text
        finally:
            sqlalchemy.event.remove(database.engine, "before_cursor_execute", record_statement)


def test_queue_worker_exponential_retry_delay_and_requeue_at_back(queue):
    class FailingWorker(QueueWorker):
        retry_delay_seconds = 10.0
        retry_delay_max_seconds = 25.0
        requeue_failed_at_back = True
        fair_group = "id_prefix"

        def run_item(self, item, lease_lost):
            raise RuntimeError("transient")

    first = queue.append(NewWork("jobs", "e1:0", "s1", "job", {}), now=0)
    queue.append(NewWork("jobs", "e2:0", "s1", "job", {}), now=1)
    worker = FailingWorker(queue, "jobs", ["job"], worker_id="w1")
    before = time.time()
    assert worker.run_once() is True
    after_first = queue.read("jobs", "e1:0")
    assert after_first is not None and after_first.state == "queued"
    assert after_first.available_at >= before + 9.0
    assert after_first.created_sequence == first.created_sequence
    assert queue.take("jobs", "w2", ["job"], now=before + 60).id == "e2:0"
    assert queue.take("jobs", "w2", ["job"], now=before + 60).id == "e1:0"
    assert worker.retry_delay(dataclasses.replace(after_first, attempt_count=1)) == 10.0
    assert worker.retry_delay(dataclasses.replace(after_first, attempt_count=2)) == 20.0
    assert worker.retry_delay(dataclasses.replace(after_first, attempt_count=3)) == 25.0


def test_delete_final_handles_over_one_thousand_kept_and_deleted_ids(open_coordination):
    queue = open_coordination().queue
    kept, dropped = ([f"{name}-{index}" for index in range(1050)] for name in ("kept", "dropped"))
    queue.append_many([NewWork("jobs", item_id, "s", "job", {}) for item_id in (*kept, *dropped)], now=0)
    table = queue.database.tables.work_item
    with queue.database.write(WORK_SEQUENCE) as (connection, _counter):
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

    def refuse_write(sequence):
        raise AssertionError("delete_final must not take the write lock when no item can go")

    monkeypatch.setattr(queue.database, "write", refuse_write)
    assert queue.maintenance.delete_final(finished_before=2) == 0
    assert queue.maintenance.delete_final(finished_before=time.time() + 1, keep={"jobs": ["a"]}) == 0


def test_delete_final_keeps_an_item_that_is_queued_again_after_the_look(open_coordination, monkeypatch):
    queue = open_coordination().queue
    end_with_log_lines(queue, ["a", "b"], ["a", "b"])
    write = queue.database.write

    def retry_first(sequence):
        monkeypatch.setattr(queue.database, "write", write)
        queue.retry("jobs", "a")
        return write(sequence)

    monkeypatch.setattr(queue.database, "write", retry_first)
    assert queue.maintenance.delete_final(finished_before=time.time() + 1) == 1
    assert [(item.id, item.state) for item in queue.items("jobs")] == [("a", "queued")]
    assert len(queue.logs.read("jobs", "a", 1)) == 1 and queue.logs.read("jobs", "b", 1) == ()


@pytest.mark.integration
def test_shared_renewal_survives_transient_errors_cancellation_and_replacement_during_close(queue, monkeypatch):
    from contextlib import ExitStack

    from reef.storage.coordination.work_leases import LeasePool

    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    monkeypatch.setattr(queue.database, "current_time", lambda: 10.0)
    queue.append_many([NewWork("jobs", key, "s", "job", {}) for key in ("flaky", "live", "lost")])
    first, second, third = [queue.take("jobs", "w", ["job"]) for _ in range(3)]
    renew = queue.extend_lease
    transient = threading.Event()
    extended = set()

    def interrupted(name, key, worker, *, claim=None, now=None):
        if key == "flaky" and not transient.is_set():
            transient.set()
            raise OSError("transient")
        result = renew(name, key, worker, claim=claim, now=11)
        extended.add(key)
        return result

    monkeypatch.setattr(queue, "extend_lease", interrupted)
    pool = LeasePool(queue, "w")
    with ExitStack() as active, ExitStack() as replacement:
        first_lost = active.enter_context(pool.extend(first))
        scheduler = pool.thread
        assert scheduler.is_alive()
        second_lost = active.enter_context(pool.extend(second))
        third_lost = active.enter_context(pool.extend(third))
        assert pool.thread is scheduler
        cancelled = queue.cancel("jobs", third.id, "cancelled")
        assert third_lost.wait(10)
        wait_until(lambda: extended == {first.id, second.id})
        assert transient.is_set() and not first_lost.is_set() and not second_lost.is_set()
        assert queue.read("jobs", third.id) == cancelled
        assert queue.maintenance.requeue_expired(now=12) == ()
        assert queue.finish("jobs", first.id, "w", {}, claim=first, now=12).state == "finished"

        # Permit a second real scheduler to start between join() and close()'s ownership check.
        join = scheduler.join

        def join_and_replace(timeout=None):
            active.close()
            join(timeout)
            assert not scheduler.is_alive()
            extended.clear()
            assert not replacement.enter_context(pool.extend(second)).is_set()

        monkeypatch.setattr(scheduler, "join", join_and_replace)
        assert not pool.close(timeout=10)
        assert pool.thread is not scheduler and pool.thread.is_alive()
        wait_until(lambda: second.id in extended)
    assert pool.close(timeout=10) and pool.thread is None
    assert queue.finish("jobs", second.id, "w", {}, claim=second, now=12).state == "finished"

    # Reuse after a complete close must start a clean scheduler too.
    queue.retry("jobs", third.id)
    retried = queue.take("jobs", "w", ["job"])
    with pool.extend(retried) as lost:
        assert not lost.is_set()
    assert pool.close(timeout=10) and pool.thread is None
    assert queue.finish("jobs", retried.id, "w", {}, claim=retried).state == "finished"


@pytest.mark.integration
def test_sibling_workers_retry_failed_scans_and_recover_expired_work_at_the_shared_deadline(queue, monkeypatch):
    from types import SimpleNamespace

    tick = 100.0
    monkeypatch.setattr(workers, "time", SimpleNamespace(monotonic=lambda: tick, time=time.time))
    monkeypatch.setattr(queue, "lease_seconds", 0.4)
    slow = CapacityWorker(queue, frozenset(), worker_id="slow", poll_seconds=60.0)
    fast = CapacityWorker(queue, frozenset(), worker_id="fast", poll_seconds=0.05)
    entered, release = threading.Event(), threading.Event()
    scan = queue.maintenance.requeue_expired
    scans = []

    def interrupt_first_scan():
        scans.append(tick)
        if len(scans) == 1:
            entered.set()
            assert release.wait(10)
            raise OSError("the scan failed")
        return scan()

    def abandoned(key):
        item = queue.append(job(key), now=0)
        assert queue.take("jobs", "gone", [item.kind], now=1).id == key

    monkeypatch.setattr(queue.maintenance, "requeue_expired", interrupt_first_scan)
    abandoned("first")
    with ThreadPoolExecutor(max_workers=1) as pool:
        attempt = pool.submit(slow.run_once)
        try:
            assert entered.wait(5)
            assert not fast.run_once() and scans == [tick]
        finally:
            release.set()
        with pytest.raises(OSError, match="the scan failed"):
            attempt.result(5)
    slow.stop()
    assert fast.run_once() and scans == [100, 100]
    assert queue.read("jobs", "first").state == "finished"
    assert not fast.run_once() and scans == [100, 100]
    # A slow poller can initiate the next scan without setting its own poll delay on siblings.
    slow = CapacityWorker(queue, frozenset(), worker_id="slow", poll_seconds=60.0)
    tick = 101.0
    assert not slow.run_once()
    abandoned("second")
    tick = 101.09
    assert not fast.run_once() and scans == [100, 100, 101]
    tick = 101.1
    assert fast.run_once() and scans == [100, 100, 101, 101.1]
    assert queue.read("jobs", "second").state == "finished"
    slow.stop()
    fast.stop()


@pytest.mark.integration
def test_requeue_schedules_follow_the_identity_of_an_unhashable_maintenance() -> None:
    import gc

    from reef.execution.workers import REQUEUE_SCHEDULES, requeue_schedule_for
    from reef.storage.coordination.work_queue import WorkMaintenance

    class EqualMaintenance(WorkMaintenance):
        # Equal objects with no hash, as a plugin can define them.
        __hash__ = None  # type: ignore[assignment]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, EqualMaintenance)

        def requeue_expired(self, *, now=None):
            return ()

        def delete_final(self, *, finished_before, keep=None):
            return 0

    first = EqualMaintenance()
    second = EqualMaintenance()
    first_schedule = requeue_schedule_for(first)
    second_schedule = requeue_schedule_for(second)
    assert first_schedule is not second_schedule
    assert requeue_schedule_for(first) is first_schedule
    assert requeue_schedule_for(second) is second_schedule
    key = id(first)
    owners = [first]
    del first

    def collect_inside_lock():
        # Force a real finalizer to acquire the registry lock recursively.
        with workers.REQUEUE_SCHEDULES_LOCK:
            owners.clear()
            gc.collect()

    thread = threading.Thread(target=collect_inside_lock, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert key not in REQUEUE_SCHEDULES
    assert requeue_schedule_for(second) is second_schedule


@pytest.mark.integration
@pytest.mark.parametrize("slots", [1, 2, 5])
def test_stalled_renewals_hold_their_slots_while_free_renewals_and_subsequent_work_finish(queue, monkeypatch, slots):
    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    # Freeze the storage clock so scheduler delays cannot expire and reclaim a blocked job.
    monkeypatch.setattr(queue.database, "current_time", lambda: 10.0)
    ids = [f"job-{i}" for i in range(slots)]
    queue.append_many([NewWork("jobs", key, "s", "job", {}) for key in [*ids, "next"]])
    blocked = set(ids[: max(1, slots - 1)])
    started = {key: threading.Event() for key in ids}
    returned = {key: threading.Event() for key in ids}
    renewed = {key: threading.Event() for key in [*ids, "next"]}
    release = threading.Event()
    renew = queue.extend_lease

    def gated(name, key, worker, *, claim=None, now=None):
        if key in blocked:
            started[key].set()
            assert release.wait(10)
        result = renew(name, key, worker, claim=claim, now=11)
        renewed[key].set()
        return result

    class Worker(QueueWorker):
        def run_item(self, item, lease_lost):
            if item.id in blocked:
                assert started[item.id].wait(10)
                returned[item.id].set()
            else:
                assert renewed[item.id].wait(10)
                if item.id != "next":
                    assert release.wait(10)
            return {"done": item.id}

    monkeypatch.setattr(queue, "extend_lease", gated)
    worker = Worker(queue, "jobs", ["job"], worker_id="worker", slots=slots)
    assert worker.lease_pool.max_concurrency == slots
    with ThreadPoolExecutor(max_workers=1) as pool:
        # A one-slot worker runs its handler synchronously in run_once.
        first = pool.submit(worker.run_once)
        try:
            if slots > 1:
                assert first.result(10)
                for _ in range(slots - 1):
                    assert worker.run_once()
            for key in blocked:
                assert returned[key].wait(10)
            if slots > 1:
                assert renewed[ids[-1]].wait(10)
                assert queue.read("jobs", ids[-1]).lease_expires_at == 12.5
            assert not worker.run_once()
            assert queue.read("jobs", "next").state == "queued"
            assert not worker.lease_pool.close(timeout=0.05)
        finally:
            release.set()
        assert first.result(10)
    wait_until(lambda: all(queue.read("jobs", key).state == "finished" for key in ids))
    assert worker.run_once()
    assert renewed["next"].wait(10)
    assert worker.drain(grace_seconds=10)
    assert worker.lease_pool.in_flight_count == 0 and worker.lease_pool.thread is None
    assert [(row.attempt_count, row.result) for row in queue.items("jobs")] == [
        (1, {"done": key}) for key in [*ids, "next"]
    ]


@pytest.mark.integration
def test_worker_completes_after_executor_failures_and_late_dispatch_does_not_renew_new_work(queue, monkeypatch):
    from reef.storage.coordination import work_leases as work_leases_module

    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    monkeypatch.setattr(queue.database, "current_time", lambda: 10.0)
    queue.append(job("r-1"))

    real_executor_cls = work_leases_module.ThreadPoolExecutor
    constructor_calls = 0
    submit_calls = 0
    queued_dispatches: list[tuple] = []
    renewed = threading.Event()
    original_extend = queue.extend_lease

    def tracked_extend(queue_name, item_id, worker_id, *, claim=None, now=None):
        result = original_extend(queue_name, item_id, worker_id, claim=claim, now=11)

        renewed.set()
        return result

    monkeypatch.setattr(queue, "extend_lease", tracked_extend)

    class FlakyExecutor:
        def __init__(self, *args, **kwargs) -> None:
            self.inner = real_executor_cls(*args, **kwargs)

        def submit(self, fn, *args, **kwargs):
            nonlocal submit_calls
            submit_calls += 1
            if submit_calls == 1:
                raise RuntimeError("can't start new thread")
            if submit_calls == 2:
                # Simulate CPython queueing the callable before raising on thread start.
                queued_dispatches.append((fn, args, kwargs))
                raise RuntimeError("queued before failure")
            return self.inner.submit(fn, *args, **kwargs)

        def shutdown(self, wait: bool = True) -> None:
            self.inner.shutdown(wait=wait)

    def flaky_executor_factory(*args, **kwargs):
        nonlocal constructor_calls
        constructor_calls += 1
        if constructor_calls == 1:
            raise RuntimeError("executor init failed")
        return FlakyExecutor(*args, **kwargs)

    monkeypatch.setattr(work_leases_module, "ThreadPoolExecutor", flaky_executor_factory)
    worker = WaitingWorker(queue, slots=2)
    pool = worker.lease_pool
    try:
        assert worker.run_once()
        assert renewed.wait(timeout=10)
        assert constructor_calls >= 2 and submit_calls >= 3
        assert queue.read("jobs", "r-1").lease_expires_at == 12.5
        assert len(queued_dispatches) == 1
        fn, args, kwargs = queued_dispatches[0]
        fn(*args, **kwargs)
        worker.release.set()
        wait_until(lambda: queue.read("jobs", "r-1").state == "finished")
    finally:
        worker.stop()
    assert pool.close(timeout=10) and pool.in_flight_count == 0 and pool.thread is None

    queue.retry("jobs", "r-1")
    current = queue.take("jobs", "w", ["training_job:tinker"])
    fn(*args, **kwargs)
    assert queue.read("jobs", "r-1") == current
    assert pool.in_flight_count == 0 and pool.thread is None
    assert queue.finish("jobs", current.id, "w", {}, claim=current).state == "finished"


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
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(("cancel", "give_back", "finish")), min_size=1, max_size=7))
@example(["give_back", "finish", "cancel"])
def test_training_stops_keep_only_unconfirmed_dispatches_after_a_job_ends(history):
    from reef.plugins import training_backend, work_queue

    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=60)
        stops = queue.training_stops
        assert isinstance(stops, work_queue.TrainingStops)
        assert work_queue.TrainingAttempt is training_backend.TrainingAttempt
        kind = "training_job:external"
        queue.append(NewWork("jobs", "job", "s", kind, {}))
        active = []
        pending = []
        for action in history:
            item = queue.take("jobs", "worker", [kind], run_scope="scope")
            dispatched = stops.record(item)
            assert dispatched == work_queue.TrainingAttempt(item.id, item.created_sequence, item.attempt_count)
            active.append(dispatched)
            if action == "give_back":
                queue.give_back("jobs", "job", "worker", claim=item)
            else:
                if action == "cancel":
                    queue.cancel("jobs", "job", "cancel")
                    pending.extend(active)
                else:
                    queue.finish("jobs", "job", "worker", {}, claim=item)
                    pending.extend(active[:-1])
                active.clear()
                queue.retry("jobs", "job")
            assert stops.counts(kind, "scope") == (len(pending), 0)
        for attempt in pending:
            assert stops.take(kind, "scope") == attempt
            stops.acknowledge(kind, "scope", attempt)
        assert stops.take(kind, "scope") is None


@pytest.mark.property
def test_training_stops_follow_dispatch_ownership_across_replacements(open_coordination, monkeypatch):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    stops = queue.training_stops
    kind = "training_job:external"
    now = 100
    monkeypatch.setattr(queue.database, "current_time", lambda: now)
    queue.append(job("undispatched", kind=kind))
    stale = queue.take("jobs", "w", [kind], run_scope="one")
    queue.cancel("jobs", stale.id, "cancel")
    with pytest.raises(WorkLeaseLostError):
        stops.record(stale)
    assert stops.counts(kind, "one") == (0, 0)
    cases = count()

    def drain(scope, attempts):
        assert stops.counts(kind, scope) == (len(attempts), 0)
        for attempt in attempts:
            assert stops.take(kind, scope) == attempt
            stops.acknowledge(kind, scope, attempt)
        assert stops.counts(kind, scope) == (0, 0)

    @settings(max_examples=6, deadline=None)
    @given(
        st.lists(st.sampled_from(("one", "two", "three")), min_size=2, max_size=5),
        st.sampled_from(("refused", "expired", "finished")),
    )
    @example(["one", "one"], "refused")
    @example(["one", "one"], "expired")
    @example(["one", "two"], "finished")
    @example(["one", "one", "two", "one"], "refused")
    def check(scopes, outcome):
        nonlocal now
        key = f"job-{next(cases)}"
        queue.append(job(key, kind=kind))
        active = []
        previous = None
        for index, scope in enumerate(scopes):
            current = queue.take("jobs", "w", [kind], run_scope=scope)
            attempt = stops.record(current)
            assert attempt.attempt_count == index + 1
            if previous is not None:
                for operation in (stops.record, stops.request_stop):
                    with pytest.raises(WorkLeaseLostError):
                        operation(previous)
            if previous is not None and scope != previous.run_scope:
                # A different backend cannot adopt any earlier dispatch in the previous scope.
                drain(previous.run_scope, active)
                active.clear()
            active.append(attempt)
            assert stops.take(kind, scope) is None
            assert not any(stops.pending(old) for old in active)
            if index == len(scopes) - 1:
                break
            if outcome == "expired" and index == len(scopes) - 2:
                now = current.lease_expires_at + 1
                assert queue.maintenance.requeue_expired()[0].state == "queued"
            else:
                queue.give_back("jobs", key, "w", claim=current)
            assert stops.take(kind, scope) is None
            previous = current

        if outcome == "refused":
            stops.request_stop(current)
            assert stops.pending(attempt)
            assert stops.take(kind, scope) == attempt
            stops.request_stop(current)
            assert stops.counts(kind, scope) == (1, 0)
            assert stops.take(kind, scope) is None
            stops.acknowledge(kind, scope, attempt)
            assert not stops.pending(attempt)
            queue.fail("jobs", key, "w", "refused", retryable=False, claim=current)
            active.pop()
        elif outcome == "finished":
            queue.finish("jobs", key, "w", {}, claim=current)
            active.pop()
        else:
            now = current.lease_expires_at + 1
            assert queue.maintenance.requeue_expired()[0].final
            assert stops.counts(kind, scope) == (len(active), 0)
            queue.retry("jobs", key)
            retry = queue.take("jobs", "w", [kind], run_scope=scope)
            winner = stops.record(retry)
            assert winner.attempt_count == attempt.attempt_count + 1
            queue.finish("jobs", key, "w", {}, claim=retry)
            assert not stops.pending(winner)
        assert stops.pending(attempt) is (outcome == "expired")
        drain(scope, active)

    check()


@pytest.mark.property
def test_training_stop_redelivery_survives_job_reuse_and_replacement_success(open_coordination, monkeypatch):
    queue = open_coordination().queue
    kind, scope = "training_job:external", "one"
    work = job("reused", kind=kind)
    now = 100
    monkeypatch.setattr(queue.database, "current_time", lambda: now)

    @settings(max_examples=5, deadline=None)
    @given(st.booleans(), st.booleans(), st.integers(1, 8))
    @example(False, False, 1)
    @example(True, False, 2)
    @example(False, True, 8)
    def check(bulk, success, losses):
        nonlocal now
        queue.append(work)
        old = queue.take("jobs", "w", [kind], run_scope=scope)
        stops = queue.training_stops
        retained = stops.record(old)
        assert stops.record(old) == retained
        assert stops.take(kind, scope) is None
        if bulk:
            assert queue.cancel_items("jobs", [work.id, work.id], "cancel") == 1
        else:
            assert queue.cancel("jobs", work.id, "cancel").cancelled
        assert queue.maintenance.delete_final(finished_before=now + 1) == 1

        queue.append(work)
        first = queue.take("jobs", "w", [kind], run_scope=scope)
        assert first.attempt_count == old.attempt_count
        with pytest.raises(WorkLeaseLostError):
            stops.record(old)
        later = stops.record(first)
        assert later.created_sequence != retained.created_sequence
        with pytest.raises(WorkLeaseLostError):
            stops.request_stop(old)
        assert stops.pending(retained) and not stops.pending(later)
        if success:
            now = first.lease_expires_at + 1
            assert queue.maintenance.requeue_expired()[0].state == "queued"
            current = queue.take("jobs", "replacement", [kind], run_scope=scope)
            winner = stops.record(current)
            assert not stops.pending(later)

        # A premature acknowledgement cannot discharge the old obligation.
        stops.acknowledge(kind, scope, retained)
        assert stops.take(kind, "other") is None
        assert stops.take("other", scope) is None
        assert stops.take(kind, scope) == retained
        assert stops.take(kind, scope) is None
        stops.acknowledge(kind, "other", retained)
        stops.acknowledge("other", scope, retained)
        assert stops.counts(kind, scope) == (1, 0)
        if success:
            queue.finish("jobs", work.id, "replacement", {}, claim=current)
            assert stops.pending(retained) and not stops.pending(winner)
            assert stops.take(kind, scope) == later
            stops.acknowledge(kind, scope, later)

        # A new consumer sees each lost delivery at its exact deadline, up to the one-minute cap.
        for delay in (1, 2, 4, 8, 16, 32, 60, 60)[:losses]:
            with pytest.raises(InterruptedError), queue.transaction() as tx:
                tx.training_stops.acknowledge(kind, scope, retained)
                assert not tx.training_stops.pending(retained)
                raise InterruptedError
            stops = SQLWorkQueue(queue.database).training_stops
            assert stops.take(kind, scope) is None
            now += delay - 0.5
            assert stops.take(kind, scope) is None
            now += 0.5
            assert stops.take(kind, scope) == retained
            assert stops.counts(kind, scope) == (1, 1)
        if not success:
            queue.cancel("jobs", work.id, "cancel")
            assert stops.take(kind, scope) == later
        stops.acknowledge(kind, scope, retained)
        stops.acknowledge(kind, scope, retained)
        assert stops.counts(kind, scope) == (int(not success), 0)
        stops.acknowledge(kind, scope, later)
        assert stops.counts(kind, scope) == (0, 0)
        assert queue.maintenance.delete_final(finished_before=now + 1) == 1

    check()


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
