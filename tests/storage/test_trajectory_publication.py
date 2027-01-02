"""A PostgreSQL work item and its trajectory groups commit on one connection (RFC #1525)."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, suppress
from dataclasses import replace

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.exc import IntegrityError, OperationalError

from reef.artifact.sources import ArtifactSources
from reef.control.data_access import DataAccess
from reef.core.work.data import DATA_IMPORT_KIND, DATA_QUEUE, MAX_ITEMS_PER_CREATE
from reef.core.work.queue import NewWork
from reef.data.client import RemoteWorkQueue
from reef.data.worker import DataImport
from reef.plugins.data_store import (
    ItemConflictError,
    ItemFilter,
    ItemNotFoundError,
    LocalTaskFileStore,
    NewItem,
    PostgresDataStore,
    SetRevisionConflictError,
    SQLiteDataStore,
    TrajectoryPublisher,
    TrajectoryReceipt,
)
from reef.plugins.work_queue import WorkLeaseLostError
from reef.storage.data.segments import LocalSegmentStore
from reef.storage.sql import trajectory_publication
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase, SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data import writes
from tests.support.trajectory_uploads import atif, trajectory_lines


@pytest.fixture
def publishers(postgres_config, tmp_path):
    """Independent engines for writer and observer. The data and coordination schemas differ."""
    url, schema = postgres_config
    with ExitStack() as stack:
        files = stack.enter_context(closing(LocalTaskFileStore(tmp_path)))

        def open_publisher():
            store = stack.enter_context(
                closing(
                    PostgresDataStore(
                        url, files, schema=f"{schema}_data", segments=LocalSegmentStore(tmp_path / "segments")
                    )
                )
            )
            database = stack.enter_context(closing(PostgresCoordinationDatabase(url, schema=schema)))
            return TrajectoryPublisher(store, SQLWorkQueue(database, lease_seconds=60, default_attempts=3))

        yield open_publisher(), open_publisher()


def trajectory(name, *sets):
    return NewItem(name, atif(name), {"kind": "trajectory", "trajectory_sets": list(sets or ["out"])})


def take(queue, *, owner="acme", now=None):
    queue.append(NewWork("produce", "job", "math", "generate", {"owner": owner}), now=now)
    item = queue.take("produce", "worker", ["generate"], now=now)
    assert item is not None
    return item


def visible(publisher, name="out"):
    return tuple(
        (item.item_id, item.sequence, item.digest)
        for item in publisher.store.query("acme", ItemFilter(trajectory_set=name), content=False)
    )


def test_sqlite_cannot_publish_under_a_claim(tmp_path):
    with (
        closing(SQLiteCoordinationDatabase(tmp_path)) as database,
        closing(LocalTaskFileStore(tmp_path / "files")) as files,
        closing(SQLiteDataStore(tmp_path, files)) as store,
    ):
        queue = SQLWorkQueue(database)
        assert not TrajectoryPublisher.supported(store, queue)
        with pytest.raises(ValueError, match="same PostgreSQL database"):
            TrajectoryPublisher(store, queue)


def test_remote_or_distinct_postgres_connections_are_refused(publishers, monkeypatch):
    first, other = publishers
    with (
        closing(RemoteWorkQueue("http://127.0.0.1", token="fixture")) as remote,
        pytest.raises(ValueError, match="same PostgreSQL database"),
    ):
        TrajectoryPublisher(first.store, remote)
    engine = other.queue.database.engine
    monkeypatch.setattr(engine, "url", engine.url.set(database="elsewhere"))
    with pytest.raises(ValueError, match="same PostgreSQL database"):
        TrajectoryPublisher(first.store, other.queue)


@pytest.mark.parametrize("worker", ["worker", "replacement"])
def test_takeover_prevents_publication_even_when_the_worker_id_is_reused(publishers, worker):
    first, other = publishers
    old = take(first.queue)
    renewed = first.queue.extend_lease(old.queue, old.id, old.worker_id, claim=old)
    later = renewed.lease_expires_at + 1
    assert other.queue.maintenance.requeue_expired(now=later)
    current = other.queue.take(old.queue, worker, [old.kind], now=later)
    assert current.attempt_count > old.attempt_count
    reads: list[str] = []
    event.listen(first.queue.database.engine, "before_cursor_execute", lambda *call: reads.append(call[2]))
    with pytest.raises(WorkLeaseLostError):
        first.publish("acme", old, 0, [trajectory("stale")])
    # The refusal waited until the takeover that caused it was on disk.
    assert reads == ["SELECT 1"]
    receipt = other.publish("acme", current, 0, [trajectory("current")])
    other.queue.finish(current.queue, current.id, worker, {}, claim=current, now=later)
    with pytest.raises(WorkLeaseLostError):
        first.publish("acme", old, 1, [trajectory("stale")])
    assert first.receipts("acme", old) == (receipt,)
    assert receipt.items == visible(first) and receipt.items[0][0] == "current"


def test_recovery_skips_the_locked_work_item_and_sees_the_group_after_commit(publishers, monkeypatch):
    first, other = publishers
    claim = take(first.queue)
    later = claim.lease_expires_at + 1
    write = first.store.item_writes.write_creates

    existing = NewItem("a", atif("a"), {"kind": "trajectory"})
    first.store.create("acme", [existing])

    def during_publication(*args, **kwargs):
        result = write(*args, **kwargs)
        # requeue_expired uses SKIP LOCKED. A second connection cannot take the item between check and commit.
        assert other.queue.maintenance.requeue_expired(now=later) == ()
        assert other.queue.read(claim.queue, claim.id) == claim
        assert visible(other) == other.receipts("acme", claim) == ()
        # Even a reused trajectory with no sets or scenario marks must keep its version until the receipt commits.
        with other.store.database.transaction() as connection:
            items = other.store.database.items_table.c
            assert (
                connection.scalar(select(items.sequence).where(items.item_id == "a").with_for_update(skip_locked=True))
                is None
            )
        return result

    monkeypatch.setattr(first.store.item_writes, "write_creates", during_publication)
    receipt = first.publish("acme", claim, 0, [existing, trajectory("b")])
    assert other.queue.maintenance.requeue_expired(now=later)
    next_claim = other.queue.take(claim.queue, "next", [claim.kind], now=later)
    assert receipt.items[1:] == visible(other)
    assert other.publish("acme", next_claim, 0, [existing, trajectory("b")]) == receipt
    assert receipt.worker_id == claim.worker_id and receipt.attempt == claim.attempt_count


@pytest.mark.parametrize("before", [True, False])
def test_lease_expiry_before_or_during_a_group_leaves_no_data_or_receipt(publishers, monkeypatch, before):
    first, other = publishers
    claim = take(first.queue)
    times = iter([claim.lease_expires_at + 1] if before else [claim.created_at, claim.lease_expires_at + 1])
    monkeypatch.setattr(trajectory_publication, "server_time", lambda connection: next(times))
    with pytest.raises(WorkLeaseLostError):
        first.publish("acme", claim, 0, [trajectory("a")])
    assert other.queue.read(claim.queue, claim.id) == claim
    assert visible(other) == other.receipts("acme", claim) == ()


def test_a_failed_commit_and_a_content_conflict_preserve_the_previous_items(publishers):
    first, other = publishers
    claim = take(first.queue)
    (prior,) = first.store.create("acme", [trajectory("shared", "out", "unrelated")])
    tables = first.queue.database.tables
    # Fail on COMMIT, after the data and receipt writes. There is no counter with ID zero.
    with first.store.database.transaction() as connection:
        name = connection.dialect.identifier_preparer.format_table
        connection.exec_driver_sql(
            f"ALTER TABLE {name(first.table)} ADD CONSTRAINT fail_commit FOREIGN KEY (group_number) "
            f"REFERENCES {name(tables.sequence)} (id) DEFERRABLE INITIALLY DEFERRED"
        )
    with pytest.raises(IntegrityError):
        first.publish("acme", claim, 0, [trajectory("new")])
    different = replace(trajectory("shared"), content={**atif("shared"), "agent": {"name": "other"}})
    with pytest.raises(ItemConflictError):
        first.publish("acme", claim, 1, [trajectory("new"), different])
    assert other.receipts("acme", claim) == ()
    assert visible(other) == visible(other, "unrelated") == (("shared", prior.sequence, prior.digest),)
    assert other.queue.read(claim.queue, claim.id) == claim
    receipt = other.publish("acme", claim, 1, [trajectory("shared"), trajectory("new")])
    assert receipt.items == visible(first)
    assert visible(first, "unrelated") == (receipt.items[0],)


def test_publication_requires_the_stored_owner_a_bounded_batch_and_current_sets(publishers):
    first, other = publishers
    claim = take(first.queue)
    with pytest.raises(ValueError, match="owner"):
        first.publish("another", replace(claim, payload={"owner": "another"}), 0, [trajectory("x")])
    for invalid in ([], [trajectory("a")] * (MAX_ITEMS_PER_CREATE + 1), [NewItem("x", {}, {"kind": "artifact"})]):
        with pytest.raises(ValueError, match="trajectories"):
            first.publish("acme", claim, 0, invalid)
    with pytest.raises(SetRevisionConflictError):
        first.publish("acme", claim, 0, [trajectory("x")], expected_instance_ids={"trajectory_set": {"out": "old"}})
    assert visible(other) == other.receipts("acme", claim) == ()


def test_lost_acknowledgement_and_cancel_recover_original_versions_without_recreating_deleted_items(
    publishers, tmp_path, monkeypatch
):
    first, other = publishers
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.jsonl").write_bytes(trajectory_lines("a", "b"))
    items = [trajectory("a"), trajectory("b")]
    payload = {"owner": "acme", "uri": source.as_uri(), "metadata": items[0].metadata}
    first.queue.append(NewWork(DATA_QUEUE, "upload", "acme", DATA_IMPORT_KIND, payload))
    claim = first.queue.take(DATA_QUEUE, "worker", [DATA_IMPORT_KIND])
    job = DataImport(DataAccess(first.store, first.queue, None), ArtifactSources.from_setting(()))

    def lose_response(*args, **kwargs):
        raise InterruptedError

    monkeypatch.setattr(first.queue, "append_progress", lose_response)
    with pytest.raises(InterruptedError):
        job.run(claim)
    cancelled = other.queue.cancel(DATA_QUEUE, claim.id, "stopped")
    assert cancelled.cancelled and not cancelled.progress
    (receipt,) = other.receipts("acme", cancelled)
    assert receipt == TrajectoryReceipt(0, "worker", claim.attempt_count, visible(other))
    assert [name for name, _, _ in receipt.items] == ["a", "b"]
    assert other.receipts("another", cancelled) == ()
    other.store.delete("acme", "a")
    other.store.deleted_items.purge("acme", "a")
    other.store.replace_trajectory("acme", "b", {**atif("b"), "agent": {"name": "updated"}})
    assert other.publish("acme", claim, 0, items) == receipt
    edited = replace(items[0], content={**atif("a"), "agent": {"name": "changed"}})
    for changed in (items[::-1], [trajectory("a", "other"), items[1]], [edited, items[1]], items[:1]):
        with pytest.raises(ItemConflictError):
            other.publish("acme", claim, 0, changed)
    with pytest.raises(WorkLeaseLostError):
        other.publish("acme", claim, 1, items)
    assert len(visible(first)) == 1 and visible(first)[0][2] != receipt.items[1][2]
    assert first.receipts("acme", cancelled) == (receipt,)


def test_retention_forgets_the_old_incarnation_only(publishers):
    first, other = publishers
    claim = take(first.queue)
    a, b = [first.publish("acme", claim, n, [trajectory(str(n))]) for n in range(2)]
    assert other.receipts("acme", claim, limit=1) == (a,)
    assert other.receipts("acme", claim, after=a.group_number) == (b,)
    ended = first.queue.cancel(claim.queue, claim.id, "done")
    assert first.queue.maintenance.delete_final(finished_before=ended.ended_at + 1) == 1
    current = take(other.queue)
    assert current.created_sequence != claim.created_sequence
    assert other.receipts("acme", claim) == other.receipts("acme", current) == ()
    with pytest.raises(WorkLeaseLostError):
        first.publish("acme", claim, 0, [trajectory("0")])
    assert other.publish("acme", current, 0, [trajectory("new")]).items[0][0] == "new"


@pytest.mark.parametrize("operation", ["create", "replace", "replace_many", "publish"])
def test_segment_writers_exclude_reclaim_before_waiting_for_set_holds(publishers, monkeypatch, operation):
    first, other = publishers
    store = first.store
    if operation == "replace":
        store.create("acme", [trajectory("a")])
    monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 0)
    uses = store.item_writes.item_uses
    original = uses.lock_uses
    checked = []

    def check_order(connection, owner, metadata, held_now=True):
        # A queued EXCLUSIVE lock must not get between the advisory lock and a writer's ROW SHARE.
        # Probe from a second session before the writer even asks for the advisory lock.
        table = connection.dialect.identifier_preparer.format_table(store.database.segment_table)
        with pytest.raises(OperationalError) as refused, other.store.database.transaction() as probe:
            probe.exec_driver_sql(f"LOCK TABLE {table} IN EXCLUSIVE MODE NOWAIT")
        assert refused.value.orig.sqlstate == "55P03"
        checked.append(owner)
        return original(connection, owner, metadata)

    monkeypatch.setattr(uses, "lock_uses", check_order)
    if operation == "create":
        store.create("acme", [trajectory("a")])
    elif operation == "replace":
        store.replace_trajectory("acme", "a", atif("replaced"))
    elif operation == "replace_many":
        store.replace_trajectories("acme", [trajectory("a")], [])
    else:
        first.publish("acme", take(first.queue), 0, [trajectory("a")])
    # A replacement takes the locks for all its batches first, and each batch then asks for them again.
    assert set(checked) == {"acme"}
    assert other.store.read("acme", "a").content == atif("replaced" if operation == "replace" else "a")


@pytest.mark.parametrize("operation", ["replace_many", "publish"])
def test_a_publication_locks_its_stored_items_before_it_inserts(publishers, monkeypatch, operation):
    """Another write locks the stored item and then inserts the new one. Both writes meet after their first step."""
    first, other = publishers
    # Without sets and scenarios no other lock keeps the two writes apart.
    new, old = (NewItem(name, atif(name), {"kind": "trajectory"}) for name in ("new", "old"))
    first.store.create("acme", [old])
    claim = take(first.queue)
    first_steps = threading.Barrier(2)

    def meet():
        with suppress(threading.BrokenBarrierError):
            first_steps.wait(1)

    insert, rows = first.store.database.write_new_items, other.store.database.rows

    def meet_after_insert(connection, values):
        written = insert(connection, values)
        meet()
        return written

    def meet_after_lock(connection, owner, item_ids, *, lock=False, content=True):
        found = rows(connection, owner, item_ids, lock=lock, content=content)
        if lock:
            meet()
        return found

    monkeypatch.setattr(first.store.database, "write_new_items", meet_after_insert)
    monkeypatch.setattr(other.store.database, "rows", meet_after_lock)
    with ThreadPoolExecutor(2) as pool:
        published = pool.submit(first.publish, "acme", claim, 0, [new, old])
        if operation == "publish":
            write = pool.submit(other.store.trajectory_writes.publish, "acme", ["s"], [new], ["old"], [])
        else:
            write = pool.submit(other.store.replace_trajectories, "acme", [new], ["old"])
        assert [item[0] for item in published.result(timeout=60).items] == ["new", "old"]
        with suppress(ItemNotFoundError):
            write.result(timeout=60)


@pytest.mark.parametrize("change", ["appears", "vanishes"])
def test_a_write_locks_again_when_an_item_changes_before_its_insert(publishers, monkeypatch, change):
    """Another write commits or deletes the item "a" before the insert, and a third one then locks "a" and waits for
    "b", which the first write holds. The first write must not wait for "a"."""
    first, other = publishers
    a, b = (NewItem(name, atif(name), {"kind": "trajectory"}) for name in ("a", "b"))
    first.store.create("acme", [b if change == "appears" else a])
    claim = take(first.queue)
    insert, third = first.store.database.write_new_items, []

    def change_first(connection, values):
        if third:
            return insert(connection, values)
        if change == "appears":
            other.store.create("acme", [a])
        written = insert(connection, values)
        if change == "appears":
            third.append(pool.submit(other.store.replace_trajectories, "acme", [], ["a", "b"]))
        else:
            other.store.delete("acme", "a")
            third.append(pool.submit(other.store.create, "acme", [a, b]))
        waiting = text(
            "SELECT count(*) FROM pg_locks WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))"
        )
        deadline = time.monotonic() + 30
        while not connection.scalar(waiting):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        return written

    monkeypatch.setattr(first.store.database, "write_new_items", change_first)
    with ThreadPoolExecutor(1) as pool:
        if change == "appears":
            written = first.publish("acme", claim, 0, [a, b]).items
        else:
            written = [(item.item_id,) for item in first.store.create("acme", [a, b])]
        third[0].result(timeout=60)
    assert [item[0] for item in written] == ["a", "b"]


@pytest.mark.parametrize("takeover", [False, True])
def test_reclaim_is_excluded_but_the_claim_can_change_during_segment_io(publishers, monkeypatch, takeover):
    first, other = publishers
    claim = take(first.queue)
    monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 0)
    original = first.store.database.segments.check_readable
    checked = []

    def assert_pinned(segments):
        with other.store.database.transaction() as connection:
            segment = other.store.database.segment_table.c.segment_id
            query = select(segment).where(segment.in_(segments))
            assert set(connection.scalars(query)) == set(segments)
            assert connection.scalar(query.with_for_update(skip_locked=True)) is None

    def check_readable(owner, segments):
        assert_pinned(segments)
        original(owner, segments)
        checked.extend(segments)
        with other.store.database.transaction() as connection:
            work = other.queue.table.c
            row = select(work.item_id).where(work.queue == claim.queue).with_for_update(skip_locked=True)
            assert connection.scalar(row) == claim.id
        if takeover:
            assert other.queue.maintenance.requeue_expired(now=claim.lease_expires_at + 1)

    monkeypatch.setattr(first.store.database.segments, "check_readable", check_readable)
    write = first.store.item_writes.write_creates

    def check_pin(*args, **kwargs):
        result = write(*args, **kwargs)
        assert_pinned(checked)
        return result

    monkeypatch.setattr(first.store.item_writes, "write_creates", check_pin)
    if takeover:
        with pytest.raises(WorkLeaseLostError):
            first.publish("acme", claim, 0, [trajectory("a")])
        assert other.receipts("acme", claim) == visible(other) == ()
    else:
        receipt = first.publish("acme", claim, 0, [trajectory("a")])
        assert receipt.items == visible(other)
        assert other.store.read("acme", "a").content == atif("a")
    assert len(checked) == 1


def test_a_committed_receipt_after_purge_needs_no_new_segment_read(publishers, monkeypatch):
    first, other = publishers
    claim = take(first.queue)
    monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", 0)
    items = [trajectory("a")]
    receipt = first.publish("acme", claim, 0, items)
    other.store.delete("acme", "a")
    other.store.deleted_items.purge("acme", "a")

    def unreadable(owner, segments):
        raise OSError("unavailable staged segment")

    monkeypatch.setattr(first.store.database.segments, "check_readable", unreadable)
    assert first.publish("acme", claim, 0, items) == receipt
    with pytest.raises(ItemConflictError):
        first.publish("acme", claim, 0, [trajectory("changed")])
    with pytest.raises(OSError, match="unavailable staged segment"):
        first.publish("acme", claim, 1, items)
    assert visible(other) == ()
    assert other.receipts("acme", claim) == (receipt,)
