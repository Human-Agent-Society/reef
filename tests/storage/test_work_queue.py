import dataclasses
import hashlib
import logging
import math
import random
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from dataclasses import dataclass
from functools import partial
from itertools import count, product

import pytest
import sqlalchemy
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.polling import wait_until
from tests.support.serving import serve_payload, take_inference_owner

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
from reef.storage.coordination.work_leases import LEASE_RETRY_MAX_SECONDS, LeaseExtender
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

    for payload in (True, False):
        stored = {item.id: item if payload else dataclasses.replace(item, payload={}) for item in (first, second)}
        assert queue.items("jobs", payload=payload) == tuple(stored.values())
        assert queue.items("jobs", id_prefix="b", payload=payload) == (stored["b"],)
        for ids in ([], ["missing"], ["b", "missing", "a", "b"], ["a", "a", "b"]):
            expected = tuple(stored[key] for key in ids if key in stored)
            assert queue.read_items("jobs", ids, payload=payload) == expected
            assert WorkQueue.read_items(queue, "jobs", ids, payload=payload) == expected
    assert queue.read_items("jobs", ["b", "a"]) == (second, first)


def test_the_items_of_an_id_prefix_are_the_items_whose_id_starts_with_it(open_coordination):
    queue = open_coordination().queue
    for item_id in ("rollout:e1:0", "rollout:e1:1", "rollout:e10:0", "rollout:e1;0", "Rollout:e1:2"):
        queue.append(job(item_id, serial_key=None))
    assert [item.id for item in queue.items("jobs", id_prefix="rollout:e1:")] == ["rollout:e1:0", "rollout:e1:1"]
    assert [item.id for item in queue.items("jobs", scenario="other", id_prefix="rollout:e1:")] == []
    with pytest.raises(ValueError, match="id_prefix"):
        queue.items("jobs", id_prefix="")


@pytest.mark.unit
def test_items_filter_by_states_and_validate_states(open_coordination):
    queue = open_coordination().queue
    first = queue.append(job("rollout:e1:0", serial_key=None), now=0)
    second = queue.append(job("rollout:e1:1", serial_key=None), now=0)
    third = queue.append(job("rollout:e1:2", serial_key=None), now=0)
    queue.append(job("other:e1:3", serial_key=None), now=0)
    taken = queue.take("jobs", "w1", ["training_job:tinker"], now=1)
    assert taken is not None
    queue.finish("jobs", taken.id, "w1", {"ok": True}, now=2)
    assigned = queue.take("jobs", "w1", ["training_job:tinker"], now=3)
    assert assigned is not None

    assert [item.id for item in queue.items("jobs", id_prefix="rollout:e1:", states=("assigned", "assigned"))] == [
        assigned.id
    ]
    assert {item.id for item in queue.items("jobs", id_prefix="rollout:e1:", states=("queued", "finished"))} == {
        item.id for item in (first, second, third) if item.id != assigned.id
    }
    assert [item.id for item in queue.items("jobs", id_prefix="rollout:e1:", states=("running",))] == []
    for bad in ((), "queued", b"queued", ("queued", "unknown"), [["queued"]]):
        with pytest.raises(ValueError):
            queue.items("jobs", states=bad)


def test_item_pages_resume_by_creation_sequence_with_filters_and_without_payload(open_coordination):
    queue = open_coordination().queue
    first = queue.append(NewWork("jobs", "rollout:1", "s", "rollout", {"value": 1}))
    queue.append(NewWork("jobs", "rollout:other", "other", "rollout", {}))
    second = queue.append(NewWork("jobs", "rollout:2", "s", "rollout", {"value": 2}))
    third = queue.append(NewWork("jobs", "rollout:3", "s", "rollout", {"value": 3}))
    filters = {"scenario": "s", "kind": "rollout", "id_prefix": "rollout:"}
    assert queue.items("jobs", **filters) == (first, second, third)
    page = queue.items("jobs", **filters, payload=False, limit=2)
    assert page == (dataclasses.replace(first, payload={}), dataclasses.replace(second, payload={}))
    queue.write_metadata("jobs", first.id, "observed", True)
    following = queue.items("jobs", **filters, after_sequence=page[-1].created_sequence, limit=2)
    assert following == (third,)
    assert queue.items("jobs", **filters, after_sequence=third.created_sequence, limit=2) == ()
    with pytest.raises(ValueError, match="after_sequence"):
        queue.items("jobs", after_sequence=-1)
    with pytest.raises(ValueError, match="limit"):
        queue.items("jobs", limit=0)


def job(
    item_id: str, *, scenario: str = "s", kind: str = "training_job:tinker", serial_key: str | None = "s"
) -> NewWork:
    return NewWork("jobs", item_id, scenario, kind, {"input": item_id}, serial_key=serial_key)


@pytest.mark.unit
def test_an_attempt_that_its_worker_gave_back_does_not_count(open_coordination):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    queue.append(job("a"), now=0)
    # A service that restarts three times gives the item back three times.
    for restart in range(3):
        queue.take("jobs", f"w{restart}", ["training_job:tinker"], now=restart)
        given_back = queue.give_back("jobs", "a", f"w{restart}", now=restart)
        assert (given_back.state, given_back.error, given_back.ended_at) == ("queued", "the worker stopped", None)
        assert (given_back.attempt_count, given_back.stopped_attempt_count) == (restart + 1, restart + 1)
    with pytest.raises(WorkLeaseLostError):
        queue.give_back("jobs", "a", "w2", now=3)
    # The item still has its two attempts.
    queue.take("jobs", "w", ["training_job:tinker"], now=4)
    assert queue.fail("jobs", "a", "w", "transient", retryable=True, now=5).state == "queued"
    queue.take("jobs", "w", ["training_job:tinker"], now=6)
    assert [item.state for item in queue.maintenance.requeue_expired(now=100)] == ["failed"]


@pytest.mark.unit
def test_an_item_given_back_with_a_time_and_a_reason_waits_until_that_time(open_coordination):
    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    queue.take("jobs", "w", ["training_job:tinker"], now=1)
    waiting = queue.give_back("jobs", "a", "w", now=1, available_at=60, error="waiting for capacity")
    assert (waiting.state, waiting.error, waiting.available_at) == ("queued", "waiting for capacity", 60)
    assert queue.take("jobs", "w", ["training_job:tinker"], now=59) is None
    assert queue.take("jobs", "w", ["training_job:tinker"], now=60).attempt_count == 2
    with pytest.raises(ValueError):
        queue.give_back("jobs", "a", "w", now=61, available_at=math.inf)


@pytest.mark.unit
def test_a_deferred_give_back_counts_apart_and_only_for_the_attempt_that_holds_the_item(
    open_coordination, monkeypatch
):
    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    first = queue.take("jobs", "w", ["training_job:tinker"], now=1)
    deferred = queue.give_back(
        "jobs",
        "a",
        "w",
        now=1,
        available_at=31,
        error="waiting for capacity",
        deferred=True,
        attempt=first.attempt_count,
    )
    assert (deferred.stopped_attempt_count, deferred.deferred_attempt_count) == (1, 1)
    assert deferred.started_at is None and deferred.attempt_started_at == 1.0
    assert deferred.metadata == {DEFERRED_ATTEMPTS: 1, ATTEMPT_STARTED_AT: {"attempt": 1, "at": 1.0}}
    # A worker that stops gives the item back too; that is no refusal of capacity. An item without the key, such as
    # one that an earlier Reef gave back, has the count 0.
    queue.take("jobs", "w", ["training_job:tinker"], now=31)
    stopped = queue.give_back("jobs", "a", "w", now=32)
    assert (stopped.stopped_attempt_count, stopped.deferred_attempt_count) == (2, 1)
    assert WorkItem("jobs", "b", "s", "k", {}, attempt_count=3, stopped_attempt_count=3).deferred_attempt_count == 0
    # An attempt whose lease expired cannot give back the item that a newer attempt of the same worker holds.
    expired = queue.take("jobs", "w", ["training_job:tinker"], now=33)
    queue.maintenance.requeue_expired(now=100)
    newer = queue.take("jobs", "w", ["training_job:tinker"], now=101)
    with pytest.raises(WorkLeaseLostError):
        queue.give_back("jobs", "a", "w", now=102, deferred=True, attempt=expired.attempt_count)
    # A late refusal at the retry cutoff must also leave the new lease with its worker.
    monkeypatch.setattr(queue.database, "current_time", lambda: 102.0)
    worker = FailingWorker(queue, ItemDeferredError("waiting for capacity"))
    worker.defer(expired, "waiting for capacity")
    held = queue.read("jobs", "a")
    assert (held.state, held.attempt_count) == ("assigned", newer.attempt_count)
    assert (held.stopped_attempt_count, held.deferred_attempt_count) == (2, 1)
    # A final give-back ends the item in the same change: it waits for its producer, until ``available_at``.
    parked = queue.give_back(
        "jobs", "a", "w", now=102, available_at=200, error="parked", deferred=True, final=True, metadata={"x": True}
    )
    assert (parked.state, parked.ended_at, parked.available_at) == ("failed", 102, 200)
    assert (parked.stopped_attempt_count, parked.deferred_attempt_count, parked.metadata["x"]) == (3, 2, True)
    # Its producer can give the failed item another error and metadata in one change.
    relabelled = queue.relabel_failed("jobs", "a", "stopped", {"x": False})
    assert (relabelled.state, relabelled.error, relabelled.metadata["x"]) == ("failed", "stopped", False)
    assert relabelled.ended_at == 102 and queue.relabel_failed("jobs", "missing", "stopped", {}) is None
    with pytest.raises(ValueError, match=RUN_SCOPE):
        queue.relabel_failed("jobs", "a", "stopped", {RUN_SCOPE: None})
    queue.write_metadata("jobs", "a", "x", True)
    # A retry resets the count, unless its producer keeps the deferrals of an item that waited for capacity. It sets
    # the metadata that its producer gives in the same change.
    retried = queue.retry("jobs", "a", now=103, keep_deferrals=True, metadata={"x": False})
    assert (retried.state, retried.deferred_attempt_count, retried.metadata["x"]) == ("queued", 2, False)
    # An item that is not failed keeps its error and metadata.
    assert queue.relabel_failed("jobs", "a", "stopped", {"x": True}) == queue.read("jobs", "a")
    assert queue.read("jobs", "a").metadata["x"] is False
    queue.take("jobs", "w", ["training_job:tinker"], now=104)
    queue.fail("jobs", "a", "w", "failed", retryable=False)
    assert queue.retry("jobs", "a", now=105).deferred_attempt_count == 0


@pytest.mark.unit
def test_assignment_records_the_current_attempts_run_scope(open_coordination):
    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    scoped = queue.take("jobs", "w", ["training_job:tinker"], now=1, run_scope="directory")
    assert scoped.run_scope == "directory"
    with pytest.raises(ValueError, match="reserved"):
        queue.write_metadata("jobs", "a", RUN_SCOPE, "other")
    # A failure cannot replace the scope that the training worker checks for lost runs.
    with pytest.raises(ValueError, match="reserved"):
        queue.fail("jobs", "a", "w", "failed", retryable=True, claim=scoped, metadata={RUN_SCOPE: "other"})
    with pytest.raises(ValueError, match="reserved"):
        ItemAttemptFailedError(RuntimeError("failed"), {RUN_SCOPE: "other"})
    assert queue.read("jobs", "a").run_scope == "directory"
    queue.give_back("jobs", "a", "w", now=2)
    unscoped = queue.take("jobs", "w", ["training_job:tinker"], now=3)
    assert unscoped.run_scope is None
    # A worker from a release without run scopes leaves the previous metadata in place on take.
    assert dataclasses.replace(unscoped, metadata=scoped.metadata).run_scope is None


@pytest.mark.unit
def test_give_back_clears_started_at_until_an_attempt_runs_and_attempt_started_at_tracks_each_take(open_coordination):
    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    # Pure deferral and worker-stop waits clear started_at so wait time does not count as run time.
    first = queue.take("jobs", "w", ["training_job:tinker"], now=10)
    assert (first.started_at, first.attempt_started_at) == (10.0, 10.0)
    deferred = queue.give_back("jobs", "a", "w", now=12, available_at=50, error="waiting for capacity", deferred=True)
    assert (deferred.state, deferred.started_at, deferred.attempt_started_at) == ("queued", None, 10.0)
    second = queue.take("jobs", "w", ["training_job:tinker"], now=50)
    assert (second.started_at, second.attempt_started_at) == (50.0, 50.0)
    stopped = queue.give_back("jobs", "a", "w", now=55, available_at=100)
    assert (stopped.state, stopped.started_at, stopped.attempt_started_at) == ("queued", None, 50.0)
    # A final deferred give-back when every attempt was deferred also leaves started_at as None.
    third = queue.take("jobs", "w", ["training_job:tinker"], now=100)
    assert (third.started_at, third.attempt_started_at) == (100.0, 100.0)
    parked = queue.give_back("jobs", "a", "w", now=102, error="waiting for capacity", deferred=True, final=True)
    assert (parked.state, parked.started_at, parked.attempt_started_at, parked.ended_at) == (
        "failed",
        None,
        100.0,
        102.0,
    )
    queue.retry("jobs", "a", now=200, keep_deferrals=True)
    # The first attempt that actually runs (and fails) anchors started_at across subsequent deferrals and retries.
    fourth = queue.take("jobs", "w", ["training_job:tinker"], now=5000)
    assert (fourth.started_at, fourth.attempt_started_at) == (5000.0, 5000.0)
    failed = queue.fail("jobs", "a", "w", "transient", retryable=True, now=5005)
    assert (failed.state, failed.started_at, failed.attempt_started_at) == ("queued", 5000.0, 5000.0)
    fifth = queue.take("jobs", "w", ["training_job:tinker"], now=6000)
    assert (fifth.started_at, fifth.attempt_started_at) == (5000.0, 6000.0)
    # A deferral after a real attempt keeps the earlier started_at.
    later_deferred = queue.give_back("jobs", "a", "w", now=6005, error="waiting for capacity", deferred=True)
    assert (later_deferred.started_at, later_deferred.attempt_started_at) == (5000.0, 6000.0)
    sixth = queue.take("jobs", "w", ["training_job:tinker"], now=7000)
    assert (sixth.started_at, sixth.attempt_started_at) == (5000.0, 7000.0)
    done = queue.finish("jobs", "a", "w", {"ok": True}, now=7008)
    assert (done.started_at, done.attempt_started_at, done.ended_at) == (5000.0, 7000.0, 7008.0)

    # Callers cannot overwrite ATTEMPT_STARTED_AT through metadata mutations.
    with pytest.raises(ValueError, match="reserved"):
        queue.write_metadata("jobs", "a", ATTEMPT_STARTED_AT, {"attempt": 6, "at": 1.0})
    with pytest.raises(ValueError, match="reserved"):
        queue.retry("jobs", "a", now=7070, metadata={ATTEMPT_STARTED_AT: {"attempt": 6, "at": 1.0}})
    with pytest.raises(ValueError, match="reserved"):
        ItemAttemptFailedError(RuntimeError("failed"), {ATTEMPT_STARTED_AT: {"attempt": 6, "at": 1.0}})
    queue.retry("jobs", "a", now=7070)
    seventh = queue.take("jobs", "w", ["training_job:tinker"], now=7080)
    with pytest.raises(ValueError, match="reserved"):
        queue.fail("jobs", "a", "w", "failed", retryable=True, claim=seventh, metadata={ATTEMPT_STARTED_AT: None})
    with pytest.raises(ValueError, match="reserved"):
        queue.give_back("jobs", "a", "w", claim=seventh, metadata={ATTEMPT_STARTED_AT: None})
    queue.fail("jobs", "a", "w", "failed", retryable=False, claim=seventh, now=7085)
    with pytest.raises(ValueError, match="reserved"):
        queue.relabel_failed("jobs", "a", "stopped", {ATTEMPT_STARTED_AT: None})

    # Older rows without ATTEMPT_STARTED_AT fall back to started_at on attempt 1 only.
    legacy_first = WorkItem("jobs", "legacy-1", "s", "k", {}, attempt_count=1, started_at=42.0)
    assert legacy_first.attempt_started_at == 42.0
    legacy_second = WorkItem("jobs", "legacy-2", "s", "k", {}, attempt_count=2, started_at=42.0)
    assert legacy_second.attempt_started_at is None
    assert WorkItem("jobs", "unstarted", "s", "k", {}).attempt_started_at is None


@pytest.mark.unit
def test_a_worker_takes_the_oldest_item_it_accepts_and_finishes_it_under_its_lease(open_coordination):
    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    queue.append(job("b", kind="training_job:slime", serial_key=None), now=0)

    assert queue.take("jobs", "w1", ["training_job:other"], now=1) is None
    taken = queue.take("jobs", "w1", ["training_job:tinker", "training_job:slime"], now=1)
    assert taken is not None and taken.id == "a" and taken.state == "assigned"
    assert taken.worker_id == "w1" and taken.lease_expires_at == 11 and taken.attempt_count == 1

    queue.start("jobs", "a", "w1", now=2)
    queue.append_progress("jobs", "a", "w1", {"step": 1}, number=0, now=2)
    queue.append_progress("jobs", "a", "w1", {"step": 1}, number=0, now=2)  # a continuing worker reports again safely
    with pytest.raises(ValueError, match="skips"):
        queue.append_progress("jobs", "a", "w1", {"step": 3}, number=2, now=2)
    with pytest.raises(WorkLeaseLostError):
        queue.finish("jobs", "a", "w2", {"ok": True}, now=3)
    done = queue.finish("jobs", "a", "w1", {"ok": True}, now=3)
    assert done.state == "finished" and done.final and done.result == {"ok": True}
    assert done.worker_id is None and done.progress == ({"step": 1},)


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


@pytest.mark.unit
def test_items_with_one_serial_key_run_one_at_a_time_in_order(open_coordination):
    queue = open_coordination().queue
    queue.append(job("first"), now=0)
    queue.append(job("second"), now=0)
    queue.append(job("other", scenario="t", serial_key="t"), now=0)

    taken = [queue.take("jobs", "w", ["training_job:tinker"], now=1) for _ in range(3)]
    assert [item.id if item else None for item in taken] == ["first", "other", None]
    queue.finish("jobs", "first", "w", {}, now=2)
    assert queue.take("jobs", "w", ["training_job:tinker"], now=2).id == "second"


@pytest.mark.unit
def test_an_expired_lease_returns_the_item_and_a_late_worker_loses_it(open_coordination):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    queue.append(job("a"), now=0)
    queue.take("jobs", "w1", ["training_job:tinker"], now=0)
    assert queue.extend_lease("jobs", "a", "w1", now=5).lease_expires_at == 15

    assert [item.state for item in queue.maintenance.requeue_expired(now=16)] == ["queued"]
    with pytest.raises(WorkLeaseLostError):
        queue.extend_lease("jobs", "a", "w1", now=16)
    again = queue.take("jobs", "w2", ["training_job:tinker"], now=17)
    assert again.worker_id == "w2" and again.attempt_count == 2
    # The last attempt expires too: no attempts are left, so the item fails.
    assert [item.state for item in queue.maintenance.requeue_expired(now=100)] == ["failed"]


class FlakyLeaseWorkQueue(SQLWorkQueue):
    """A work queue whose ``extend_lease`` raises scripted errors before delegating to ``SQLWorkQueue``.

    Values: ``outcomes`` is a list of optional exceptions popped from the front on each ``extend_lease`` call;
    ``None`` or an exhausted list delegates to ``SQLWorkQueue.extend_lease``. ``call_count`` counts every
    ``extend_lease`` call and ``success_count`` counts completed delegations, both guarded by ``lock``.

    Purpose: unit tests of ``LeaseExtender`` inject transient errors and lease-loss errors cleanly.
    """

    def __init__(
        self,
        database: SQLiteCoordinationDatabase,
        *,
        lease_seconds: float,
        outcomes: list[Exception | None],
    ) -> None:
        super().__init__(database, lease_seconds=lease_seconds)
        self.outcomes: list[Exception | None] = list(outcomes)
        self.call_count = 0
        self.success_count = 0
        self.lock = threading.Lock()

    def extend_lease(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        with self.lock:
            self.call_count += 1
            outcome = self.outcomes.pop(0) if self.outcomes else None
        if outcome is not None:
            raise outcome
        extended = super().extend_lease(queue, item_id, worker_id, claim=claim, now=now)
        with self.lock:
            self.success_count += 1
        return extended


class RecordingStopEvent(threading.Event):
    """A ``threading.Event`` that records each ``wait`` timeout and sets itself after ``max_waits`` calls.

    Values: ``max_waits`` is a positive integer; ``waits`` records each ``timeout`` passed to ``wait``. Calling
    ``wait`` appends ``timeout`` to ``waits``, calls ``set()`` once ``len(waits) > max_waits`` if the event is not yet
    set, and returns ``is_set()``.

    Purpose: deterministic unit tests inspect the exact wait intervals of ``LeaseExtender.run`` without sleeping.
    """

    def __init__(self, max_waits: int) -> None:
        if isinstance(max_waits, bool) or max_waits < 1:
            raise ValueError("max_waits must be at least 1")
        super().__init__()
        self.max_waits = max_waits
        self.waits: list[float | None] = []

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        if not self.is_set() and len(self.waits) > self.max_waits:
            self.set()
        return self.is_set()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lease_seconds", "expected_waits"),
    [
        (60.0, [20.0, LEASE_RETRY_MAX_SECONDS, LEASE_RETRY_MAX_SECONDS, 20.0]),
        (6.0, [2.0, 0.6, 0.6, 2.0]),
    ],
)
def test_lease_extender_retries_with_bounded_short_wait_and_resets_after_recovery(
    lease_seconds: float, expected_waits: list[float]
):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = FlakyLeaseWorkQueue(
            database,
            lease_seconds=lease_seconds,
            outcomes=[RuntimeError("pool timeout"), RuntimeError("db restart"), None],
        )
        queue.append(job("a"))
        taken = queue.take("jobs", "w1", ["training_job:tinker"])
        extender = LeaseExtender(queue, taken, "w1")
        recorder = RecordingStopEvent(max_waits=3)
        extender.done = recorder
        extender.run()

        assert recorder.waits == expected_waits
        assert recorder.is_set()
        assert queue.call_count == 3
        assert not extender.lease_lost.is_set()
        assert queue.read("jobs", "a").lease_expires_at >= taken.lease_expires_at


@pytest.mark.unit
def test_lease_extender_recovers_before_lease_expiry_on_transient_error():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = FlakyLeaseWorkQueue(database, lease_seconds=1.5, outcomes=[RuntimeError("transient"), None])
        queue.append(job("a"))
        taken = queue.take("jobs", "w1", ["training_job:tinker"])
        with LeaseExtender(queue, taken, "w1") as extender:
            wait_until(lambda: queue.success_count >= 1)
            refreshed = queue.read("jobs", "a")
            assert not extender.lease_lost.is_set()
            assert queue.call_count >= 2
            assert refreshed.lease_expires_at > taken.lease_expires_at
            assert queue.maintenance.requeue_expired() == ()


@pytest.mark.unit
def test_lease_extender_exits_immediately_on_lease_lost_without_retrying():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = FlakyLeaseWorkQueue(database, lease_seconds=0.06, outcomes=[WorkLeaseLostError("lost")])
        queue.append(job("a"))
        taken = queue.take("jobs", "w1", ["training_job:tinker"])
        with LeaseExtender(queue, taken, "w1") as extender:
            assert extender.lease_lost.wait(60)
            extender.thread.join(timeout=60)
            assert not extender.thread.is_alive()
            assert queue.call_count == 1


@pytest.mark.unit
def test_lease_extender_stop_wakes_promptly_during_wait():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = FlakyLeaseWorkQueue(database, lease_seconds=60.0, outcomes=[])
        queue.append(job("a"))
        taken = queue.take("jobs", "w1", ["training_job:tinker"])
        extender = LeaseExtender(queue, taken, "w1")
        extender.thread.start()
        started = time.monotonic()
        extender.stop()
        elapsed = time.monotonic() - started
        assert elapsed < 2.0
        assert not extender.thread.is_alive()
        assert not extender.lease_lost.is_set()


@pytest.mark.unit
def test_extending_a_lease_refreshes_expiry_without_taking_the_sequence_counter(open_coordination, monkeypatch):
    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    taken = queue.take("jobs", "w1", ["training_job:tinker"], now=0)

    def refuse_counter(connection, sequence):
        raise AssertionError(f"extend_lease must not acquire sequence counter {sequence}")

    monkeypatch.setattr(queue.database, "counter", refuse_counter)
    extended = queue.extend_lease("jobs", "a", "w1", now=5)

    assert extended.lease_expires_at == 15
    assert extended.changed_sequence == taken.changed_sequence
    assert queue.read("jobs", "a") == extended
    assert queue.read_changes("jobs", taken.changed_sequence) == ()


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


@pytest.mark.unit
def test_a_new_attempt_with_the_same_worker_id_fences_checkpoint_writes(open_coordination):
    queue = open_coordination().queue
    queue.append(job("a"))
    first = queue.take("jobs", "worker", ["training_job:tinker"])
    queue.maintenance.requeue_expired(now=time.time() + 60)
    replacement = queue.take("jobs", "worker", ["training_job:tinker"])

    with pytest.raises(WorkLeaseLostError):
        queue.write_metadata("jobs", "a", "content", "first", lease=("worker", first.attempt_count))
    with pytest.raises(WorkLeaseLostError):
        queue.append_progress("jobs", "a", "worker", {"content": "first"}, number=0, attempt=first.attempt_count)
    assert "content" not in queue.read("jobs", "a").metadata
    assert queue.read("jobs", "a").attempt_started_at == replacement.attempt_started_at
    assert queue.read("jobs", "a").progress == ()

    saved = queue.write_metadata("jobs", "a", "content", "new", lease=("worker", replacement.attempt_count))
    assert saved.metadata["content"] == "new"
    saved = queue.append_progress(
        "jobs", "a", "worker", {"content": "new"}, number=0, attempt=replacement.attempt_count
    )
    assert saved.progress == ({"content": "new"},)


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


@pytest.mark.unit
def test_a_request_reuses_the_queued_item_of_its_key_and_ended_items_go_after_the_retention(open_coordination):
    queue = open_coordination().queue
    first = queue.request("data", "s", "record_copy", "record_copy:s", {}, now=0)
    assert first.serial_key == "record_copy:s" and first.id.startswith("record_copy:s:")
    # A queued item covers every request while it waits.
    assert queue.request("data", "s", "record_copy", "record_copy:s", {}, now=1).id == first.id
    queue.take("data", "w1", ["record_copy"], now=2)
    second = queue.request("data", "s", "record_copy", "record_copy:s", {}, now=3)
    assert second.id != first.id and second.state == "queued"
    queue.finish("data", first.id, "w1", {}, now=4)

    assert queue.maintenance.delete_final(finished_before=4) == 0
    assert queue.maintenance.delete_final(finished_before=5) == 1
    assert queue.read("data", first.id) is None and queue.read("data", second.id) is not None
    # The next request after a deletion gets a new ID: no ID is used twice.
    queue.take("data", "w1", ["record_copy"], now=6)
    third = queue.request("data", "s", "record_copy", "record_copy:s", {}, now=7)
    assert third.id not in (first.id, second.id)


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

    def __init__(self, queue: WorkQueue, refused: frozenset[str]) -> None:
        super().__init__(queue, "jobs", ["training_job:tinker"], worker_id="w")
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


@pytest.mark.unit
def test_a_worker_logs_an_expired_item_that_has_no_attempts_left(caplog):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=10, max_attempts={"jobs": 1})
        queue.append(job("a"), now=0)
        queue.take("jobs", "stopped-worker", ["training_job:tinker"], now=0)
        with caplog.at_level(logging.WARNING, logger="reef.execution.workers"):
            assert not FailingWorker(queue, ItemFailedError("unused")).run_once()
        assert queue.read("jobs", "a").state == "failed"
        assert warnings_of(caplog) == ["work item jobs/a of scenario s failed: the worker's lease expired"]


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
def test_only_valid_slot_counts_start_workers_and_bound_the_number_of_in_flight_jobs(tmp_path, slots):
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
            worker.release.set()
            wait_until(lambda: all(queue.read("jobs", key).state == "finished" for key in ids))
        finally:
            worker.stop()
        assert worker.most_running == slots


@pytest.mark.unit
def test_a_stopped_worker_returns_every_item_in_progress_to_the_queue(tmp_path):
    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as database:
        queue = SQLWorkQueue(database, lease_seconds=10)
        for item_id in "ab":
            queue.append(job(item_id, serial_key=None))
        worker = WaitingWorker(queue, slots=2)
        worker.start()
        try:
            wait_until(lambda: len(worker.running) == 2)
        finally:
            worker.stop()
        assert worker.item_threads == []
        assert [queue.read("jobs", item_id).state for item_id in "ab"] == ["queued", "queued"]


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


@pytest.mark.unit
def test_a_retried_item_waits_for_capacity_as_a_new_item_does(monkeypatch):
    clock = {"wall": 1000.0}
    monkeypatch.setattr(workers.time, "time", lambda: clock["wall"])
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={"jobs": 1})
        queue.append(job("a"))
        queue.write_metadata("jobs", "a", "run", "r1")
        refused = FailingWorker(queue, ItemDeferredError("waiting for sandbox capacity"))
        for delay_seconds in (30, 60):
            assert refused.run_once()
            clock["wall"] += delay_seconds
        # An attempt that found capacity fails the item for another reason.
        assert FailingWorker(queue, ItemFailedError("the sandbox stopped")).run_once()
        failed = queue.read("jobs", "a")
        assert (failed.state, failed.deferred_attempt_count) == ("failed", 2)

        again = queue.retry("jobs", "a")
        # The retry keeps the attempt counts and the other metadata, and counts the refusals from zero.
        assert (again.attempt_count, again.stopped_attempt_count, again.deferred_attempt_count) == (3, 2, 0)
        assert DEFERRED_ATTEMPTS not in again.metadata and again.metadata["run"] == "r1"
        assert refused.run_once()
        item = queue.read("jobs", "a")
        assert (item.state, item.error) == ("queued", "waiting for sandbox capacity")
        assert item.available_at == clock["wall"] + 30
        assert (item.stopped_attempt_count, item.deferred_attempt_count) == (3, 1)


@pytest.mark.unit
def test_a_worker_runs_other_items_while_an_item_without_capacity_waits():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        # A large item finds no capacity, and a small one after it can run.
        queue.append(job("large", serial_key=None))
        queue.append(job("small", serial_key=None))
        worker = CapacityWorker(queue, frozenset({"large"}))
        assert worker.run_once()
        waiting = queue.read("jobs", "large")
        assert waiting.state == "queued"
        # The same worker takes the small item at once: only the large item waits.
        assert worker.run_once()
        assert queue.read("jobs", "small").state == "finished"
        assert not worker.run_once()
        queue.append(job("newer", serial_key=None))
        assert queue.take("jobs", "w", ["training_job:tinker"], now=waiting.available_at).id == "large"


@pytest.mark.unit
def test_an_item_records_when_a_worker_first_took_it_and_when_it_ended(open_coordination):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    added = queue.append(job("a"), now=1)
    assert (added.created_at, added.started_at, added.ended_at) == (1, None, None)
    queue.take("jobs", "w1", ["training_job:tinker"], now=2)
    retried = queue.fail("jobs", "a", "w1", "transient", retryable=True, now=3)
    assert (retried.state, retried.started_at, retried.ended_at) == ("queued", 2, None)
    # A second take keeps the time of the first one.
    assert queue.take("jobs", "w2", ["training_job:tinker"], now=4).started_at == 2
    done = queue.finish("jobs", "a", "w2", {}, now=5)
    assert (done.started_at, done.ended_at) == (2, 5)

    queue.append(job("b", serial_key=None), now=6)
    queue.take("jobs", "w1", ["training_job:tinker"], now=7)
    assert queue.maintenance.requeue_expired(now=100)[0].ended_at is None
    queue.take("jobs", "w1", ["training_job:tinker"], now=101)
    assert queue.maintenance.requeue_expired(now=200)[0].ended_at == 200
    queue.append(job("c", serial_key=None), now=8)
    cancelled = queue.cancel("jobs", "c", "cancelled")
    assert cancelled.started_at is None and cancelled.ended_at is not None


@pytest.mark.unit
def test_a_producer_cancels_many_items_in_one_call_and_final_items_stay(open_coordination):
    queue = open_coordination().queue
    # More items than one batch of the store, so that the cancel takes more than one transaction.
    ids = [f"item-{index:04d}" for index in range(IN_LIST_SIZE + 3)]
    queue.append_many([job(item_id, serial_key=None) for item_id in ids], now=0)
    queue.take("jobs", "w1", ["training_job:tinker"], now=1)
    done = queue.finish("jobs", ids[0], "w1", {"ok": True}, now=2)
    held = queue.take("jobs", "w2", ["training_job:tinker"], now=3)
    queue.append(NewWork("other", ids[2], "s", "training_job:tinker", {}), now=4)
    before = queue.read_changes("jobs", 0, limit=len(ids))[-1].changed_sequence

    # A repeated ID and an ID of no item change nothing, and the item of another queue stays.
    requested = [*reversed(ids), ids[5], "missing"]
    assert queue.cancel_items("jobs", requested, "cancelled") == len(ids) - 1

    assert queue.read("jobs", ids[0]) == done
    assert queue.read("other", ids[2]).state == "queued"
    cancelled = queue.read_items("jobs", ids[1:])
    assert {(item.state, item.error, item.worker_id, item.lease_expires_at) for item in cancelled} == {
        ("failed", "cancelled", None, None)
    }
    assert all(item.ended_at is not None for item in cancelled)
    # The changes are numbered in the order of the IDs, each with its own number.
    changes = queue.read_changes("jobs", before + 1, limit=len(ids))
    assert [item.id for item in changes] == list(reversed(ids[1:]))
    assert [item.changed_sequence for item in changes] == list(range(before + 2, before + 1 + len(ids)))
    # The worker that held an item lost it, and a second cancel changes nothing.
    with pytest.raises(WorkLeaseLostError):
        queue.extend_lease("jobs", held.id, "w2", now=5)
    assert queue.cancel_items("jobs", requested, "again") == 0
    assert queue.cancel_items("jobs", [], "cancelled") == 0
    assert queue.cancel_items("jobs", ids, "") == 0
    with pytest.raises(ValueError):
        queue.write_metadata("jobs", ids[0], "", "v")


@pytest.mark.unit
def test_a_reader_sets_metadata_on_any_item_and_an_equal_value_changes_nothing(open_coordination):
    queue = open_coordination().queue
    assert queue.write_metadata("jobs", "missing", "experiment", {"run_id": "r"}) is None
    queue.append(job("a"), now=0)
    queue.take("jobs", "w", ["training_job:tinker"], now=1)
    done = queue.finish("jobs", "a", "w", {"ok": True}, now=2)

    # A final item takes metadata too; its state, result and times stay.
    noted = queue.write_metadata("jobs", "a", "experiment", {"run_id": "r"})
    assert noted.metadata == {"experiment": {"run_id": "r"}, ATTEMPT_STARTED_AT: {"attempt": 1, "at": 1.0}}
    assert (noted.state, noted.result, noted.ended_at) == ("finished", {"ok": True}, 2)
    assert noted.changed_sequence > done.changed_sequence
    assert queue.write_metadata("jobs", "a", "experiment", {"run_id": "r"}) == noted
    assert queue.write_metadata("jobs", "a", "other", 1).metadata == {
        "experiment": {"run_id": "r"},
        "other": 1,
        ATTEMPT_STARTED_AT: {"attempt": 1, "at": 1.0},
    }
    # Retention counts from the end, not from the last metadata change.
    assert queue.maintenance.delete_final(finished_before=3) == 1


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


@pytest.mark.unit
def test_served_models_writes_need_the_current_control_lease_number(open_coordination):
    coordination = open_coordination(lease_seconds=10)
    lease, table = coordination.lease, coordination.served
    first = lease.acquire("control-a", now=0)
    assert first.number == 1 and lease.acquire("control-b", now=5) is None
    assert lease.extend("control-a", now=6).expires_at == 16
    taken_over = lease.acquire("control-b", now=17)
    assert taken_over.instance_id == "control-b" and taken_over.number == 2
    assert lease.extend("control-a", now=17) is None and lease.current() == taken_over
    # A stopped instance releases the lease; the next one takes it at once, with the next number.
    assert not lease.release("control-a", now=18)
    assert lease.release("control-b", now=18)
    assert lease.acquire("control-a", now=19).number == 3

    served = ServedArtifact("artifact-1", "http://engine:8000/", "artifact-1")
    assert served.url == "http://engine:8000"
    before = table.changed_sequence()
    with pytest.raises(ControlLeaseConflictError):
        table.write(ScenarioModel("s"), served, control_lease_number=taken_over.number)
    table.write(ScenarioModel("s"), served, control_lease_number=3)
    assert table.read(ScenarioModel("s")) == served and table.read_scenario("s") == {"active": served}
    assert table.read(ScenarioModel("s", "judge")) is None
    assert table.is_referenced(served) and table.changed_sequence() > before

    table.schedule_stop(ScheduledStop(served, 30), control_lease_number=3)
    assert table.due_stops(29) == () and table.due_stops(30) == (ScheduledStop(served, 30),)
    assert table.delete(ScenarioModel("s"), control_lease_number=3) == served
    assert not table.is_referenced(served)


@pytest.mark.unit
def test_control_takeover_waits_for_the_serving_request_transaction(open_coordination, monkeypatch):
    coordination = open_coordination(lease_seconds=10)
    lease, table = coordination.lease, coordination.served
    first = lease.acquire("control-a", now=0)
    checked, release, taking, taken = (threading.Event() for _ in range(4))
    check = table.checked

    def pause_after_check(connection, number):
        check(connection, number)
        checked.set()
        assert release.wait(5)

    def take_over():
        taking.set()
        value = lease.acquire("control-b", now=11)
        taken.set()
        return value

    monkeypatch.setattr(table, "checked", pause_after_check)
    with ThreadPoolExecutor(max_workers=2) as executor:
        writing = executor.submit(table.request, "s", serve_payload("a"), control_lease_number=first.number, now=1)
        try:
            assert checked.wait(2)
            takeover = executor.submit(take_over)
            assert taking.wait(2)
            blocked = not taken.wait(0.05)
        finally:
            release.set()
        assert writing.result(2).state == "queued"
        assert takeover.result(2).number == first.number + 1
        assert blocked
    with pytest.raises(ControlLeaseConflictError):
        table.request("s", serve_payload("b"), control_lease_number=first.number, now=12)


@pytest.mark.unit
def test_two_workers_never_hold_one_item(open_coordination):
    queue = open_coordination().queue
    for index in range(20):
        queue.append(NewWork("evaluations", f"rollout-{index}", "s", "evaluation_rollout", {"k": index}), now=0)
    taken: list[str] = []
    lock = threading.Lock()

    def worker(name: str) -> None:
        while (item := queue.take("evaluations", name, ["evaluation_rollout"], now=1)) is not None:
            with lock:
                taken.append(item.id)

    threads = [threading.Thread(target=worker, args=(f"w{n}",)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(taken) == sorted(f"rollout-{index}" for index in range(20))


@pytest.mark.property
def test_a_served_artifact_is_reachable_and_names_one_model():
    with pytest.raises(ValueError, match="HTTP"):
        ServedArtifact("a", "ftp://engine", "a")
    with pytest.raises(ValueError, match="credentials"):
        ServedArtifact("a", "http://user:secret@engine", "a")
    for scheme, host, model in product(("http", "https"), ("e", "e:9990"), ("m", "owner/model")):
        served = ServedArtifact("a", f"{scheme}://{host}", model)
        assert ServedArtifact.from_json(served.to_json()) == served


@pytest.mark.unit
def test_serving_rejects_a_control_lease_from_another_database():
    with (
        closing(SQLiteCoordinationDatabase(None)) as first,
        closing(SQLiteCoordinationDatabase(None)) as second,
        pytest.raises(ValueError, match="share a coordination database"),
    ):
        SQLServedModels(SQLWorkQueue(first), SQLControlLease(second))


@pytest.mark.unit
def test_serving_routes_and_the_finished_request_commit_together_and_survive_retention(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "inference", now=0)
    assert table.current_request("s") is None
    payload = serve_payload("a")
    requested = table.request("s", payload, control_lease_number=lease.number, now=0)
    assert requested.state == "queued" and requested.started_at is None
    assert table.request("s", payload, control_lease_number=lease.number, now=1).id == requested.id
    assert table.read_scenario("s") == {}
    item = queue.take(SERVING_QUEUE, "inference", [SERVING_KIND], now=1)
    served = ServedArtifact("a", "http://engine-a", "model-a")
    done = table.complete_request(
        item,
        "inference",
        {"active": served, "a": served},
        owner=owner,
        serving_config={},
        stop_delay_seconds=10,
        now=2,
    )
    assert done.state == "finished"
    assert done.result == {"active": served.to_json(), "a": served.to_json()}
    assert table.current_request("s").id == done.id
    assert table.read_scenario("s") == {"active": served, "a": served}
    assert queue.maintenance.delete_final(finished_before=100) == 0
    assert table.current_request("s").state == "finished"


@pytest.mark.unit
def test_new_selection_waits_for_held_engine_work_but_rejects_its_obsolete_routes(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "first", now=0)
    table.request("s", serve_payload("a"), control_lease_number=lease.number, now=0)
    old = queue.take(SERVING_QUEUE, "first", [SERVING_KIND], now=1)
    waiting = table.request("s", serve_payload("b"), control_lease_number=lease.number, now=2)
    newest = table.request("s", serve_payload("c"), control_lease_number=lease.number, now=3)
    assert queue.read(SERVING_QUEUE, waiting.id).state == "failed"
    assert queue.read(SERVING_QUEUE, old.id).state == "assigned"
    assert queue.take(SERVING_QUEUE, "second", [SERVING_KIND], now=4) is None
    obsolete = table.complete_request(
        old,
        "first",
        {"active": ServedArtifact("a", "http://old", "a")},
        owner=owner,
        serving_config={},
        stop_delay_seconds=10,
        now=4,
    )
    assert obsolete.state == "finished" and obsolete.result == {}
    assert table.read_scenario("s") == {}
    assert table.due_stops(14) == (ScheduledStop(ServedArtifact("a", "http://old", "a"), 14),)
    assert queue.take(SERVING_QUEUE, "second", [SERVING_KIND], now=5).id == newest.id
    assert queue.maintenance.delete_final(finished_before=100) == 2
    assert table.current_request("s").id == newest.id


@pytest.mark.unit
def test_withdrawal_removes_routes_and_cannot_be_undone_by_a_running_start(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    served = ServedArtifact("a", "http://engine", "a")
    table.request("s", serve_payload("a"), control_lease_number=lease.number, now=0)
    first = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    before = table.changed_sequence()
    table.complete_request(
        first,
        "worker",
        {"active": served},
        owner=owner,
        serving_config={"temperature": 0.3},
        stop_delay_seconds=10,
        now=2,
    )
    assert table.read_serving_config("s") == {"temperature": 0.3}
    assert table.changed_sequence() > before
    # An artifact can have a weight before it has a route.
    before_weights = table.changed_sequence()
    table.write_traffic_weights("s", {"a": 50, "b": 25, "c": 25}, control_lease_number=lease.number)
    assert table.read_traffic_weights("s") == {"a": 50, "b": 25, "c": 25}
    assert table.changed_sequence() > before_weights
    table.write_traffic_weights("s", {"active": 100, "absent": 0}, control_lease_number=lease.number)
    assert table.read_traffic_weights("s") == {"active": 100, "absent": 0}
    table.request("s", serve_payload("b"), control_lease_number=lease.number, now=3)
    running = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=4)
    withdrawn = table.request("s", WITHDRAWAL, control_lease_number=lease.number, stop_delay_seconds=10, now=5)
    assert withdrawn.state == "finished" and withdrawn.payload == {}
    assert table.read_scenario("s") == {} and table.read_serving_config("s") == {}
    assert table.read_traffic_weights("s") == {}
    assert table.due_stops(14) == ()
    assert table.due_stops(15) == (ScheduledStop(served, 15),)
    table.complete_request(
        running,
        "worker",
        {"active": served},
        owner=owner,
        serving_config={"temperature": 0.9},
        stop_delay_seconds=10,
        now=6,
    )
    assert table.read_scenario("s") == {} and table.read_serving_config("s") == {}
    again = table.request("s", serve_payload("a"), control_lease_number=lease.number, now=7)
    assert again.id not in {first.id, running.id, withdrawn.id}
    assert table.current_request("s").id == again.id


@pytest.mark.unit
def test_serving_completion_rejects_old_attempt_and_rolls_back_bad_routes(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    served = ServedArtifact("a", "http://engine", "a")
    table.request("s", serve_payload("a"), control_lease_number=lease.number, now=0)
    old_attempt = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    queue.maintenance.requeue_expired(now=12)
    owner = take_inference_owner(queue, "worker", now=13)
    current = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=13)
    with pytest.raises(WorkLeaseLostError, match="later attempt"):
        table.complete_request(
            old_attempt, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=14
        )
    before = table.changed_sequence()
    with pytest.raises(ValueError, match="model name"):
        table.complete_request(
            current, "worker", {"": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=14
        )
    assert table.changed_sequence() == before and table.read_scenario("s") == {}
    assert table.current_request("s").state == "assigned"
    table.complete_request(
        current, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=15
    )
    assert table.current_request("s").state == "finished"


@pytest.mark.unit
def test_failed_serving_retries_only_on_explicit_request_and_old_control_cannot_select(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    payload = serve_payload("a")
    table.request("s", payload, control_lease_number=lease.number, now=0)
    item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    queue.fail(SERVING_QUEUE, item.id, "worker", "cannot start", retryable=False, now=2)
    assert table.request("s", payload, control_lease_number=lease.number, now=3).state == "failed"
    with pytest.raises(ValueError, match="automatic_retries"):
        table.request("s", payload, control_lease_number=lease.number, retry_failed=True, automatic_retries=-1)
    retried = table.request(
        "s", payload, control_lease_number=lease.number, retry_failed=True, automatic_retries=2, now=4
    )
    assert retried.id != item.id and retried.state == "queued"
    assert retried.metadata == {AUTOMATIC_RETRIES: 2}
    # Only a retry of the same payload records the count.
    other = table.request("s", serve_payload("b"), control_lease_number=lease.number, automatic_retries=3, now=5)
    assert other.metadata == {}
    stores.lease.acquire("new-control", now=11)
    with pytest.raises(ControlLeaseConflictError):
        table.request("s", WITHDRAWAL, control_lease_number=lease.number, now=12)
    assert table.current_request("s").id == other.id


@pytest.mark.unit
def test_unchanged_serving_request_skips_write_lock_and_checks_lease(open_coordination, monkeypatch):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    payload = serve_payload("a")
    first = table.request("s", payload, control_lease_number=lease.number, now=0)
    writes: list[int] = []
    real_write = table.database.write

    def tracked_write(sequence):
        writes.append(sequence)
        return real_write(sequence)

    monkeypatch.setattr(table.database, "write", tracked_write)
    assert table.request("s", payload, control_lease_number=lease.number, now=1).id == first.id
    assert writes == []
    with pytest.raises(ControlLeaseConflictError):
        table.request("s", payload, control_lease_number=lease.number + 1, now=2)
    assert writes == []
    with pytest.raises(ControlLeaseConflictError):
        table.request("empty", payload, control_lease_number=lease.number + 1, now=2)

    item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=3)
    queue.fail(SERVING_QUEUE, item.id, "worker", "cannot start", retryable=False, now=4)
    writes.clear()
    assert table.request("s", payload, control_lease_number=lease.number, now=5).id == first.id
    assert writes == []
    retried = table.request("s", payload, control_lease_number=lease.number, retry_failed=True, now=6)
    assert retried.id != first.id and writes == [WORK_SEQUENCE]


@pytest.mark.unit
def test_registered_calls_survive_withdrawal_and_block_stale_cache_hits(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table = stores.served
    served = ServedArtifact("a", "http://engine", "model")
    other = ServedArtifact("b", served.url, served.model_name)
    table.write(ScenarioModel("s"), served, control_lease_number=lease.number)
    table.write(ScenarioModel("t"), other, control_lease_number=lease.number)
    sequence = table.changed_sequence()
    first = table.begin_request("s", served)
    second = table.begin_request("t", other)
    assert first and second and first != second
    assert table.begin_request("s", other) is None and table.changed_sequence() == sequence
    harness = table.begin_request("s", other, require_artifact=False)
    assert harness
    table.end_request(harness)
    assert not table.has_requests(ServedArtifact("a", served.url, "another-model"))
    table.delete(ScenarioModel("s"), control_lease_number=lease.number)
    assert table.begin_request("s", served) is None
    table.end_request(second)
    table.end_request(second)
    assert table.has_requests(other)
    table.end_request(first)
    assert not table.has_requests(other)


@pytest.mark.unit
def test_one_statement_finds_the_due_stops_and_the_idle_ones(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table = stores.served
    assert table.due_or_idle_stops(10) == ()
    due = ScheduledStop(ServedArtifact("due", "http://one", "m1"), 10)
    busy = ScheduledStop(ServedArtifact("busy", "http://two", "m2"), 20)
    # Each idle endpoint has the URL of one busy endpoint and the model of the other.
    idle = ScheduledStop(ServedArtifact("idle", "http://one", "m2"), 30)
    busy_alias = ScheduledStop(ServedArtifact("alias", "http://two", "m2"), 40)
    other_idle = ScheduledStop(ServedArtifact("other", "http://two", "m1"), 50)
    for stop in (other_idle, busy_alias, idle, busy, due):
        table.schedule_stop(stop, control_lease_number=lease.number)
    calls = []
    for stop in (due, due, busy, busy):
        table.write(ScenarioModel("s"), stop.served, control_lease_number=lease.number)
        calls.append(table.begin_request("s", stop.served))
        table.delete(ScenarioModel("s"), control_lease_number=lease.number)
    assert all(calls)
    statements = []

    def record_statement(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    engine = table.database.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", record_statement)
    try:
        found = table.due_or_idle_stops(10)
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", record_statement)
    assert len(statements) == 1
    assert found == (due, idle, other_idle)
    table.end_request(calls.pop())
    assert table.due_or_idle_stops(10) == found
    table.end_request(calls.pop())
    assert table.due_or_idle_stops(10) == (due, busy, idle, busy_alias, other_idle)


@pytest.mark.unit
def test_admission_rechecks_a_binding_republished_while_waiting_for_the_row(open_coordination, monkeypatch):
    stores = open_coordination()
    table = stores.served
    lease = stores.lease.acquire("control", now=0)
    served = ServedArtifact("a", "http://engine", "model")
    table.write(ScenarioModel("s"), served, control_lease_number=lease.number)
    # Simulate the old row disappearing under PostgreSQL's locking SELECT. Only the next
    # statement sees the identical binding in the new publication.
    monkeypatch.setattr(type(table.database), "locks_rows", True)

    def miss_old_row(conn, clause, multiparams, params, execution_options, result):
        assert result.fetchone() is not None

    engine = table.database.engine
    sqlalchemy.event.listen(engine, "after_execute", miss_old_row, once=True)
    try:
        assert table.begin_request("s", served)
    finally:
        sqlalchemy.event.remove(engine, "after_execute", miss_old_row)
    assert table.has_requests(served)


@pytest.mark.unit
def test_withdrawal_waits_for_an_admission_that_already_read_the_binding(open_coordination):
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

    engine = table.database.engine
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
            assert admission.result(5)
            retirement.result(5)
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", before_insert)
    assert table.due_stops(11) == (ScheduledStop(served, 11),)
    assert table.has_requests(served) and table.begin_request("s", served) is None


@pytest.mark.unit
def test_a_failed_request_cleanup_does_not_fail_the_answer(open_coordination, monkeypatch, caplog):
    table = open_coordination().served

    def unavailable(*, write):
        raise OSError("offline")

    monkeypatch.setattr(table.database, "connection", unavailable)
    table.end_request("request")
    assert "stop deadline still applies" in caplog.text


@pytest.mark.unit
def test_replaced_routes_stop_only_when_unreferenced_and_cleanup_keeps_a_newer_stop(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    served = ServedArtifact("a", "http://engine", "a")
    for scenario in ("s", "t"):
        table.request(scenario, serve_payload("a"), control_lease_number=lease.number, now=0)
        item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        table.complete_request(
            item, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=2
        )
    table.request("s", WITHDRAWAL, control_lease_number=lease.number, stop_delay_seconds=10, now=3)
    assert table.due_stops(100) == ()
    table.request("t", WITHDRAWAL, control_lease_number=lease.number, stop_delay_seconds=10, now=4)
    stop = table.due_stops(14)[0]
    queue.extend_lease(INFERENCE_OWNER_QUEUE, owner.id, "worker", now=9)
    queue.append(NewWork(SERVING_QUEUE, "stop-1", "t", STOP_SERVING_KIND, {}, serial_key=SERVING_QUEUE), now=14)
    item = queue.take(SERVING_QUEUE, "worker", [STOP_SERVING_KIND], now=14)
    table.schedule_stop(ScheduledStop(served, 30), control_lease_number=lease.number)
    table.complete_stop(item, "worker", stop, owner=owner, now=15)
    assert table.due_stops(30) == (ScheduledStop(served, 30),)
    assert table.current_request("t").payload == {}


@pytest.mark.unit
def test_a_new_inference_owner_recovers_only_completed_current_selections(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    served = ServedArtifact("a", "http://engine", "a")
    ready = table.request("ready", serve_payload("a"), control_lease_number=lease.number, now=0)
    running = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    table.complete_request(
        running, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=2
    )
    failed = table.request("failed", serve_payload("b"), control_lease_number=lease.number, now=0)
    queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    queue.fail(SERVING_QUEUE, failed.id, "worker", "cannot load", retryable=False, now=2)
    queued = table.request("queued", serve_payload("c"), control_lease_number=lease.number, now=3)
    withdrawn = table.request("withdrawn", WITHDRAWAL, control_lease_number=lease.number, now=3)
    previous = ServedArtifact("previous-c", "http://engine", "previous-c")
    table.write(ScenarioModel("queued"), previous, control_lease_number=lease.number)
    table.write(ScenarioModel("failed"), previous, control_lease_number=lease.number)
    queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=3)
    owner = take_inference_owner(queue, "worker", now=3)

    table.recover_completed(owner, "worker", stop_delay_seconds=10, kept=(), now=4)
    recovery = table.current_request("ready")
    assert recovery.id != ready.id and recovery.payload == ready.payload and recovery.state == "queued"
    assert recovery.metadata == {"recovery": True}
    assert table.read_scenario("ready") == table.read_scenario("queued") == table.read_scenario("failed") == {}
    assert set(table.due_stops(14)) == {ScheduledStop(served, 14), ScheduledStop(previous, 14)}
    assert table.current_request("queued") == queued
    assert table.current_request("withdrawn") == withdrawn
    assert table.current_request("failed").state == "failed"
    table.recover_completed(owner, "worker", stop_delay_seconds=10, kept=(), now=5)
    assert table.current_request("ready") == recovery
    with pytest.raises(WorkLeaseLostError):
        table.recover_completed(owner, "worker", stop_delay_seconds=10, kept=(), now=14)
    assert table.current_request("ready") == recovery


@pytest.mark.unit
def test_a_new_owner_keeps_the_routes_whose_engines_still_serve_until_it_serves_again(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    live, gone = ServedArtifact("a", "http://live", "a"), ServedArtifact("b", "http://gone", "b")
    for scenario, served in (("live", live), ("gone", gone)):
        table.request(scenario, serve_payload(served.artifact_id), control_lease_number=lease.number, now=0)
        running = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
        table.complete_request(
            running, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=2
        )
    queue.finish(INFERENCE_OWNER_QUEUE, owner.id, "worker", {}, now=3)
    owner = take_inference_owner(queue, "worker", now=3)

    table.recover_completed(owner, "worker", stop_delay_seconds=10, kept=(live,), now=4)
    assert table.current_request("live").metadata == table.current_request("gone").metadata == {"recovery": True}
    assert table.read_scenario("live") == {"active": live}
    assert table.read_scenario("gone") == {}
    assert table.due_stops(14) == (ScheduledStop(gone, 14),)


@pytest.mark.unit
@pytest.mark.parametrize("recreate_owner", [False, True])
def test_startup_and_cleanup_completion_require_the_current_runtime_owner(open_coordination, recreate_owner):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    served = ServedArtifact("a", "http://engine", "a")
    queue.append(NewWork(INFERENCE_OWNER_QUEUE, "owner", "runtime", INFERENCE_OWNER_QUEUE), now=0)
    owner = queue.take(INFERENCE_OWNER_QUEUE, "worker", [INFERENCE_OWNER_QUEUE], now=0)
    table.request("s", serve_payload("a"), control_lease_number=lease.number, now=0)
    startup = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=1)
    queue.extend_lease(SERVING_QUEUE, startup.id, "worker", now=9)
    with pytest.raises(WorkLeaseLostError):
        table.complete_request(
            startup, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=11
        )
    assert table.read_scenario("s") == {} and table.current_request("s").state == "assigned"
    if recreate_owner:
        queue.cancel(INFERENCE_OWNER_QUEUE, "owner", "shutdown")
        queue.maintenance.delete_final(finished_before=time.time() + 1)
        queue.append(NewWork(INFERENCE_OWNER_QUEUE, "owner", "runtime", INFERENCE_OWNER_QUEUE), now=11)
    else:
        queue.maintenance.requeue_expired(now=11)
    current_owner = queue.take(INFERENCE_OWNER_QUEUE, "worker", [INFERENCE_OWNER_QUEUE], now=12)
    with pytest.raises(WorkLeaseLostError, match="later attempt"):
        table.complete_request(
            startup, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=13
        )
    table.complete_request(
        startup, "worker", {"active": served}, owner=current_owner, serving_config={}, stop_delay_seconds=10, now=13
    )

    stop = ScheduledStop(ServedArtifact("old", "http://engine", "old"), 14)
    table.schedule_stop(stop, control_lease_number=lease.number)
    queue.append(NewWork(SERVING_QUEUE, "stop", "s", STOP_SERVING_KIND, serial_key=SERVING_QUEUE), now=14)
    cleanup = queue.take(SERVING_QUEUE, "worker", [STOP_SERVING_KIND], now=14)
    with pytest.raises(WorkLeaseLostError, match="later attempt"):
        table.complete_stop(cleanup, "worker", stop, owner=owner, now=15)
    assert table.due_stops(15) == (stop,)
    table.complete_stop(cleanup, "worker", stop, owner=current_owner, now=15)
    assert table.due_stops(15) == ()


@pytest.mark.unit
def test_replacing_an_artifact_at_the_same_endpoint_does_not_stop_that_endpoint(open_coordination):
    stores = open_coordination()
    lease = stores.lease.acquire("control", now=0)
    table, queue = stores.served, stores.queue
    owner = take_inference_owner(queue, "worker", now=0)
    previous = ServedArtifact("old", "http://engine", "shared-model")
    current = ServedArtifact("new", previous.url, previous.model_name)
    for index, served in enumerate((previous, current)):
        table.request("s", serve_payload(served.artifact_id), control_lease_number=lease.number, now=index)
        item = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND], now=index)
        table.complete_request(
            item, "worker", {"active": served}, owner=owner, serving_config={}, stop_delay_seconds=10, now=index
        )
    assert table.read_scenario("s") == {"active": current}
    assert table.is_referenced(previous) and table.due_stops(100) == ()
    table.request("s", WITHDRAWAL, control_lease_number=lease.number, stop_delay_seconds=10, now=2)
    assert not table.is_referenced(previous) and table.due_stops(12) == (ScheduledStop(current, 12),)


@pytest.mark.unit
def test_queue_pages_and_counts_are_scoped_and_newest_first(open_coordination):
    queue = open_coordination().queue
    first = queue.append(job("a", serial_key=None), now=0)
    second = queue.append(job("b", serial_key=None), now=0)
    queue.append(job("other", scenario="other", serial_key=None), now=0)
    queue.cancel("jobs", "a", "stopped")
    assert [item.id for item in queue.page("jobs", scenario="s", limit=1)] == ["b"]
    assert [item.id for item in queue.page("jobs", scenario="s", before_sequence=second.created_sequence)] == ["a"]
    assert queue.page("jobs", scenario="s", before_sequence=first.created_sequence) == ()
    assert [item.id for item in queue.page("jobs", scenario="s", state="failed")] == ["a"]
    assert queue.counts("jobs", scenario="s") == {"queued": 1, "assigned": 0, "running": 0, "finished": 0, "failed": 1}
    changes = queue.read_changes("jobs", 0)
    assert [item.id for item in changes] == ["b", "other", "a"]
    assert [item.id for item in queue.read_changes("jobs", second.changed_sequence)] == ["other", "a"]
    assert queue.read_changes("jobs", changes[-1].changed_sequence) == ()
    for kwargs in ({"state": "missing"}, {"limit": 0}, {"before_sequence": 0}):
        with pytest.raises(ValueError):
            queue.page("jobs", scenario="s", **kwargs)


@pytest.mark.unit
def test_the_log_of_each_attempt_reads_in_pages_and_goes_with_its_item(open_coordination):
    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    claim = queue.take("jobs", "w", ["training_job:tinker"], now=1)
    queue.logs.append("jobs", "a", 1, [WorkLogLine(n, 1.0 + n, "INFO", "reef.test", f"line {n}") for n in range(3)])
    queue.logs.append("jobs", "a", 2, [WorkLogLine(0, 9.0, "ERROR", "reef.test", "second attempt")])

    first = queue.logs.read("jobs", "a", 1, limit=2)
    assert [line.message for line in first] == ["line 0", "line 1"]
    assert [line.number for line in queue.logs.read("jobs", "a", 1, after=first[-1].number)] == [2]
    assert [line.level for line in queue.logs.read("jobs", "a", 2)] == ["ERROR"]
    with pytest.raises(ValueError):
        queue.logs.read("jobs", "a", 1, limit=0)

    queue.finish("jobs", "a", "w", {}, now=2)
    assert queue.maintenance.delete_final(finished_before=3) == 1
    # Lines without an item are not kept: no later deletion would remove them.
    queue.logs.append("jobs", "a", 1, first)
    queue.append(job("a"), now=4)
    queue.logs.append("jobs", "a", 1, first, created_sequence=claim.created_sequence)
    assert queue.logs.read("jobs", "a", 1) == ()


@pytest.mark.unit
def test_appending_existing_log_line_numbers_is_idempotent(open_coordination):
    from reef.core.work.queue import WorkLogLine

    queue = open_coordination().queue
    queue.append(job("a"), now=0)
    claim = queue.take("jobs", "w", ["training_job:tinker"], now=1)
    assert claim is not None
    first = WorkLogLine(0, 1.0, "INFO", "reef.test", "line 0")
    second = WorkLogLine(1, 2.0, "INFO", "reef.test", "line 1")
    queue.logs.append("jobs", "a", 1, [first], created_sequence=claim.created_sequence)
    queue.logs.append(
        "jobs",
        "a",
        1,
        [WorkLogLine(0, 9.0, "ERROR", "reef.test", "replacement"), second],
        created_sequence=claim.created_sequence,
    )
    assert queue.logs.read("jobs", "a", 1) == (first, second)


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


@pytest.mark.unit
def test_lease_pool_shares_one_thread_and_handles_loss_and_errors(queue, monkeypatch) -> None:
    from reef.storage.coordination.work_leases import LeasePool

    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    items = queue.append_many([NewWork("jobs", f"p-{i}", "s", "job", {}) for i in range(3)])
    claims = [queue.take("jobs", "w1", ["job"]) for _ in items]
    assert all(claim is not None for claim in claims)
    claim_list = [claim for claim in claims if claim is not None]

    extended: list[str] = []
    flaked = False
    original_extend = queue.extend_lease

    def wrapped_extend(queue_name, item_id, worker_id, *, claim=None, now=None):
        nonlocal flaked
        if item_id == claim_list[0].id and not flaked:
            flaked = True
            raise RuntimeError("transient error")
        if item_id == claim_list[2].id:
            raise WorkLeaseLostError("lost")
        result = original_extend(queue_name, item_id, worker_id, claim=claim, now=now)
        extended.append(item_id)
        return result

    monkeypatch.setattr(queue, "extend_lease", wrapped_extend)
    pool = LeasePool(queue, "w1")
    before_threads = threading.active_count()
    try:
        with (
            pool.extend(claim_list[0]) as lost0,
            pool.extend(claim_list[1]) as lost1,
            pool.extend(claim_list[2]) as lost2,
        ):
            assert threading.active_count() == before_threads + 1
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and not (
                lost2.is_set() and claim_list[0].id in extended and claim_list[1].id in extended
            ):
                time.sleep(0.02)
            assert lost2.is_set()
            assert not lost0.is_set()
            assert not lost1.is_set()
            assert claim_list[0].id in extended
            assert claim_list[1].id in extended
    finally:
        assert pool.close(timeout=60) is True
    assert pool.thread is None

    # After all contexts exit and close() runs, the pool can be reused cleanly.
    with pool.extend(claim_list[1]) as lost_again:
        assert not lost_again.is_set()
    assert pool.close(timeout=60) is True
    assert pool.thread is None


@pytest.mark.unit
def test_queue_workers_share_requeue_expired_throttle_and_lease_pool_thread(queue, monkeypatch) -> None:
    from reef.execution.workers import QueueWorker

    class RecordingWorker(QueueWorker):
        def __init__(self, queue, worker_id: str, *, slots: int = 1) -> None:
            super().__init__(queue, "jobs", ("job",), worker_id=worker_id, poll_seconds=0.05, slots=slots)
            self.requeue_calls = 0

        def requeue_expired(self) -> None:
            self.requeue_calls += 1

        def run_item(self, item, lease_lost):
            return {"ok": True}

    first = RecordingWorker(queue, "w-a")
    second = RecordingWorker(queue, "w-b")
    assert first.run_once() is False
    assert second.run_once() is False
    assert first.requeue_calls + second.requeue_calls == 1
    first.stop()
    second.stop()


@pytest.mark.unit
def test_a_failed_requeue_scan_lets_a_sibling_worker_scan_again(queue) -> None:
    from reef.execution.workers import QueueWorker

    class ScanningWorker(QueueWorker):
        def __init__(self, queue, worker_id: str, *, fails: bool) -> None:
            super().__init__(queue, "jobs", ("job",), worker_id=worker_id, poll_seconds=0.05)
            self.fails = fails
            self.requeue_calls = 0

        def requeue_expired(self) -> None:
            self.requeue_calls += 1
            if self.fails:
                raise OSError("the scan failed")

        def run_item(self, item, lease_lost):
            return {"ok": True}

    first = ScanningWorker(queue, "w-a", fails=True)
    second = ScanningWorker(queue, "w-b", fails=False)
    entered = threading.Event()
    release = threading.Event()
    original_requeue = first.requeue_expired

    def blocking_requeue() -> None:
        entered.set()
        release.wait(timeout=60)
        original_requeue()

    first.requeue_expired = blocking_requeue  # type: ignore[method-assign]
    errors: list[BaseException] = []

    def run_first() -> None:
        try:
            first.run_once()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_first)
    thread.start()
    assert entered.wait(timeout=60)
    # Sibling polls while first's scan is still running (so shared next_at is in the future).
    assert second.run_once() is False
    assert second.requeue_calls == 0
    release.set()
    thread.join(timeout=60)
    assert len(errors) == 1 and isinstance(errors[0], OSError)
    first.stop()
    # After first fails and stops, second immediately retries on its very next poll.
    assert second.run_once() is False
    assert (first.requeue_calls, second.requeue_calls) == (1, 1)
    second.stop()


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
    del first
    gc.collect()
    assert key not in REQUEUE_SCHEDULES


@pytest.mark.unit
def test_a_requeue_schedule_finalizer_runs_on_a_thread_that_holds_the_registry_lock() -> None:
    from reef.execution.workers import (
        REQUEUE_SCHEDULES,
        REQUEUE_SCHEDULES_LOCK,
        RequeueSchedule,
        forget_requeue_schedule,
    )

    class Owner:
        pass

    owner = Owner()
    schedule = RequeueSchedule()
    REQUEUE_SCHEDULES[id(owner)] = (weakref.ref(owner), schedule)  # type: ignore[arg-type]

    def collect_inside_the_lock() -> None:
        # The garbage collector can run the finalizer at any allocation inside ``requeue_schedule_for``.
        with REQUEUE_SCHEDULES_LOCK:
            forget_requeue_schedule(id(owner), schedule)

    thread = threading.Thread(target=collect_inside_the_lock, daemon=True)
    thread.start()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert id(owner) not in REQUEUE_SCHEDULES


@pytest.mark.unit
def test_a_slow_polling_worker_does_not_delay_the_requeue_scan_of_a_fast_sibling(queue, monkeypatch) -> None:
    from reef.execution.workers import QueueWorker

    class RecordingWorker(QueueWorker):
        def __init__(self, queue, worker_id: str, *, poll_seconds: float) -> None:
            super().__init__(queue, "jobs", ("job",), worker_id=worker_id, poll_seconds=poll_seconds)
            self.requeue_calls = 0

        def requeue_expired(self) -> None:
            self.requeue_calls += 1

        def run_item(self, item, lease_lost):
            return {"ok": True}

    monkeypatch.setattr(queue, "lease_seconds", 0.4)
    slow = RecordingWorker(queue, "w-slow", poll_seconds=60.0)
    fast = RecordingWorker(queue, "w-fast", poll_seconds=0.05)
    assert slow.run_once() is False
    time.sleep(0.15)
    assert fast.run_once() is False
    assert (slow.requeue_calls, fast.requeue_calls) == (1, 1)
    slow.stop()
    fast.stop()


@pytest.mark.unit
def test_lease_pool_close_is_false_when_an_extend_starts_a_new_scheduler(queue) -> None:
    from contextlib import ExitStack

    from reef.storage.coordination.work_leases import LeasePool

    (item,) = queue.append_many([NewWork("jobs", "close-race", "s", "job", {})])
    claim = queue.take("jobs", "w1", ["job"])
    assert claim is not None and claim.id == item.id
    pool = LeasePool(queue, "w1")
    later_contexts = ExitStack()

    class ExitingScheduler(threading.Thread):
        """A scheduler that exits while ``close()`` joins it, and an ``extend()`` then starts a new one."""

        joined = False

        def is_alive(self) -> bool:
            return not self.joined

        def join(self, timeout: float | None = None) -> None:
            self.joined = True
            with pool.wakeup:
                pool.thread = None
            later_contexts.enter_context(pool.extend(claim))

    pool.thread = ExitingScheduler()
    try:
        assert pool.close(timeout=60) is False
        assert pool.thread is not None and pool.thread.is_alive()
    finally:
        later_contexts.close()
    assert pool.close(timeout=60) is True
    assert pool.thread is None


@pytest.mark.unit
def test_five_slot_worker_renews_fifth_slot_while_four_stalled(queue, monkeypatch) -> None:
    from reef.execution.workers import QueueWorker

    class IdleWorker(QueueWorker):
        def run_item(self, item, lease_lost):
            return {"ok": True}

    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    worker = IdleWorker(queue, "jobs", ("job",), worker_id="w-5", poll_seconds=0.05, slots=5)
    assert worker.lease_pool.max_concurrency == 5
    items = queue.append_many([NewWork("jobs", f"s-{i}", "s", "job", {}) for i in range(5)])
    claims = [queue.take("jobs", "w-5", ["job"]) for _ in items]
    claim_list = [claim for claim in claims if claim is not None]
    assert len(claim_list) == 5

    stalled_ids = {claim.id for claim in claim_list[:4]}
    all_four_blocked = threading.Event()
    blocked_count = 0
    blocked_lock = threading.Lock()
    release_four = threading.Event()
    fifth_renewed = threading.Event()
    original_extend = queue.extend_lease

    def wrapped_extend(queue_name, item_id, worker_id, *, claim=None, now=None):
        nonlocal blocked_count
        if item_id in stalled_ids:
            with blocked_lock:
                blocked_count += 1
                if blocked_count == 4:
                    all_four_blocked.set()
            release_four.wait(timeout=60)
        result = original_extend(queue_name, item_id, worker_id, claim=claim, now=now)
        if item_id == claim_list[4].id:
            fifth_renewed.set()
        return result

    monkeypatch.setattr(queue, "extend_lease", wrapped_extend)
    try:
        with (
            worker.lease_pool.extend(claim_list[0]),
            worker.lease_pool.extend(claim_list[1]),
            worker.lease_pool.extend(claim_list[2]),
            worker.lease_pool.extend(claim_list[3]),
            worker.lease_pool.extend(claim_list[4]),
        ):
            assert all_four_blocked.wait(timeout=60)
            assert fifth_renewed.wait(timeout=60)
    finally:
        release_four.set()
        assert worker.lease_pool.close(timeout=60) is True
        worker.stop()


@pytest.mark.unit
def test_lease_pool_recovers_from_executor_and_submit_failures(queue, monkeypatch) -> None:
    from reef.storage.coordination import work_leases as work_leases_module
    from reef.storage.coordination.work_leases import LeasePool

    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    queue.append(NewWork("jobs", "r-1", "s", "job", {}))
    claim = queue.take("jobs", "w1", ["job"])
    assert claim is not None

    real_executor_cls = work_leases_module.ThreadPoolExecutor
    constructor_calls = 0
    submit_calls = 0
    queued_dispatches: list[tuple] = []
    renewed = threading.Event()
    original_extend = queue.extend_lease

    def tracked_extend(queue_name, item_id, worker_id, *, claim=None, now=None):
        result = original_extend(queue_name, item_id, worker_id, claim=claim, now=now)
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
    pool = LeasePool(queue, "w1", max_concurrency=2)
    with pool.extend(claim):
        assert renewed.wait(timeout=60)
        assert constructor_calls >= 2
        assert submit_calls >= 3
        # Invoking the late-started queued callable after rollback must be a no-op (no double decrement).
        assert len(queued_dispatches) == 1
        fn, args, kwargs = queued_dispatches[0]
        fn(*args, **kwargs)
    assert pool.close(timeout=60) is True
    assert pool.in_flight_count == 0
    assert pool.thread is None


@pytest.mark.unit
def test_one_slot_worker_holds_slot_until_pending_renewal_ends_and_keeps_timed_drain(queue, monkeypatch) -> None:
    from reef.execution.workers import QueueWorker

    # The timed drain is measured by close(), not lease expiry. Leave headroom
    # for a delayed renewal on a loaded runner so item A cannot be reclaimed as B.
    monkeypatch.setattr(queue, "lease_seconds", 9.0)
    queue.append_many([NewWork("jobs", "item-a", "s", "job", {}), NewWork("jobs", "item-b", "s", "job", {})])

    a_heartbeat_started = threading.Event()
    a_handler_done = threading.Event()
    release_a_heartbeat = threading.Event()
    b_started = threading.Event()
    b_renewed = threading.Event()
    original_extend = queue.extend_lease

    def gated_extend(queue_name, item_id, worker_id, *, claim=None, now=None):
        if item_id == "item-a":
            a_heartbeat_started.set()
            release_a_heartbeat.wait(timeout=60)
        result = original_extend(queue_name, item_id, worker_id, claim=claim, now=now)
        if item_id == "item-b":
            b_renewed.set()
        return result

    monkeypatch.setattr(queue, "extend_lease", gated_extend)

    class TwoStepWorker(QueueWorker):
        def run_item(self, item, lease_lost):
            if item.id == "item-a":
                assert a_heartbeat_started.wait(timeout=60)
                a_handler_done.set()
                return {"done": "a"}
            b_started.set()
            assert b_renewed.wait(timeout=60)
            return {"done": "b"}

    worker = TwoStepWorker(queue, "jobs", ("job",), worker_id="w-1", poll_seconds=0.05, slots=1)
    first_thread = threading.Thread(target=worker.run_once)
    first_thread.start()
    try:
        assert a_handler_done.wait(timeout=60)
        # Item A's handler returned, but its renewal still blocks: the slot stays held so B cannot start or starve.
        assert worker.run_once() is False
        assert not b_started.is_set()
        assert worker.lease_pool.close(timeout=0.05) is False
    finally:
        release_a_heartbeat.set()
        first_thread.join(timeout=60)
    assert worker.run_once() is True
    assert b_started.is_set() and b_renewed.is_set()
    assert worker.drain(grace_seconds=60) is True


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
