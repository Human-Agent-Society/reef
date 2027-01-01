"""The data store contract (RFC #1028), for every store: items of content and metadata, each in one owner."""

from __future__ import annotations

import itertools
import json
import random
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import closing
from dataclasses import asdict, replace
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from unittest.mock import Mock

import pytest
import sqlalchemy
import sqlalchemy.event
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select
from tests.support.conversations import calls, conversation
from tests.support.job_data import FixedBatches
from tests.support.records import item_records
from tests.support.trajectories import policy_trajectory

from reef.config.settings import ServiceSettings
from reef.core.evaluation.calls import (
    EvaluationCall,
    EvaluationCallSummary,
    EvaluationCallTotals,
    EvaluationTrajectory,
)
from reef.core.http.wire import parse_request_headers, with_request_tags
from reef.core.model_calls import CallSummary
from reef.core.records_types import RecordLoss
from reef.core.trajectory.index import (
    ParentCandidate,
    RecentRequestValues,
    RecordLink,
    TrajectoryIndex,
    call_key,
    declared_parent,
    trajectory_calls,
)
from reef.core.work.data import INSTANCE_ID_PATTERN, ITEM_KINDS, MAX_QUERY_LIMIT
from reef.deploy.server.startup import build_dispatcher
from reef.protocol.base import ReefError, canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data import store as data_module
from reef.storage.data.item_kinds import TaskFilesReference, json_digest, record_digest, run_call_id, task_partition
from reef.storage.data.items import (
    DeletedItem,
    ItemConflictError,
    ItemNotFoundError,
    ItemRevisionConflictError,
    NewItem,
    ScenarioArchivedError,
    StoredItem,
)
from reef.storage.data.job_data import JOB_DATA_PREFIX
from reef.storage.data.local_tasks import LocalTaskFileStore, files_digest
from reef.storage.data.metadata import ListChange, created_metadata, patched_metadata
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import (
    MAX_SET_ATTRIBUTES_BYTES,
    HoldPreconditionError,
    ScenarioHold,
    SetInUseError,
    SetRevisionConflictError,
    StoredSet,
)
from reef.storage.data.store import DataStore
from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection, collection_benchmarks
from reef.storage.data.tasks import TaskFilesNotFoundError
from reef.storage.scenario.record_items import (
    evaluation_call_item,
    evaluation_call_items,
    evaluation_trajectory_item,
    evaluation_trajectory_items,
    record_item,
    run_call_item,
    stored_evaluation_call,
)
from reef.storage.sql.data import store as sql_data
from reef.storage.sql.data.schema import USES_TABLE
from reef.storage.sql.data.store import ITEM_INSERT_ROWS, READ_CONNECTIONS, PostgresDataStore, SQLiteDataStore
from reef.storage.sql.data.trajectory_nodes import PROBED_PREFIXES, TrajectoryNodes
from reef.storage.sql.tables import IN_LIST_SIZE

ATIF = {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1, "message": "hi"}]}
ORIGIN = {"scenario": "coding", "artifact_id": "a1"}


def record_content(record_id: str) -> dict:
    """The content of the record item of the inference ``record_id`` (``reef.storage.scenario.record_items``)."""
    return {
        "agent_record_id": record_id,
        "request_type": "inference",
        "payload": {},
        "created_at": 1.0,
        "references": [],
        "artifact_id": None,
    }


def artifact_content(source_uri: str | None, component: str | None) -> dict:
    return {"source_uri": source_uri, "kind": None, "component": component}


def trajectory(item_id: str, text: str = "hi", **metadata) -> NewItem:
    content = {**ATIF, "steps": [{"step_id": 1, "message": text}]}
    return NewItem(item_id, content, {"kind": "trajectory", **metadata})


@pytest.fixture(params=["sqlite-memory", "sqlite", "postgres"])
def store(request, tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    if request.param == "sqlite-memory":
        opened = SQLiteDataStore(None, task_files)
    elif request.param == "sqlite":
        opened = SQLiteDataStore(tmp_path / "data", task_files)
    else:
        url, schema = request.getfixturevalue("postgres_config")
        opened = PostgresDataStore(url, task_files, schema=schema)
    with closing(task_files), closing(opened):
        yield opened


@pytest.fixture(params=["sqlite", "postgres"])
def open_durable_store(request, tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        yield lambda: PostgresDataStore(url, task_files, schema=schema)
    else:
        yield lambda: SQLiteDataStore(tmp_path / "data", task_files)
    task_files.close()


def test_sync_revisions_follow_direct_marks_holds_and_lost_uses(open_durable_store, monkeypatch):
    scopes = [("acme", "direct"), ("acme", "holder")]
    with closing(open_durable_store()) as store, closing(open_durable_store()) as reader:
        store.holds.hold("acme", "holder", "trajectory_set", "set", "train")
        original = trajectory("t", scenarios={"direct": "train"}, trajectory_sets=["set"], note="original")
        before = reader.uses.sync_revisions(scopes)
        (first,) = store.create("acme", [original])
        created = reader.uses.sync_revisions(scopes)
        assert set(created) == set(scopes)
        assert all(created[key] != before.get(key) for key in scopes)
        assert reader.uses.sync_revisions([("other", "direct")]) == {}

        # No use changed on an idempotent retry.
        store.create("acme", [original])
        assert reader.uses.sync_revisions(scopes) == created
        assert store.delete("acme", "t")
        removed = reader.uses.sync_revisions(scopes)
        assert all(removed[key][0] != created[key][0] for key in scopes)

        # Fail after recording notifications, before commit. Even a subsequent write cannot leak them.
        write = store.write_sync_revisions

        def fail(connection):
            write(connection)
            raise InterruptedError("before commit")

        with monkeypatch.context() as patch:
            patch.setattr(store, "write_sync_revisions", fail)
            with pytest.raises(InterruptedError):
                store.deleted_items.restore("acme", ["t"])
        store.create("acme", [trajectory("unmarked")])
        assert reader.read("acme", "t") is None
        assert reader.uses.sync_revisions(scopes) == removed
        store.deleted_items.restore("acme", ["t"])
        restored = reader.uses.sync_revisions(scopes)
        assert all(restored[key][0] != removed[key][0] for key in scopes)
        assert reader.read("acme", "t").metadata == first.metadata

        store.update("acme", ["t"], {"scenarios": {"direct": None}})
        edited = reader.uses.sync_revisions(scopes)
        assert edited[scopes[0]] != restored[scopes[0]]
        assert edited[scopes[1]] == restored[scopes[1]]
        store.delete_scenario(*scopes[0])
        assert reader.uses.sync_revisions(scopes) == {scopes[1]: edited[scopes[1]]}


@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(["direct", "holder", "other"]), min_size=1, max_size=12))
def test_sync_repairs_change_only_the_requested_scope_and_preserve_uses(names):
    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as store:
        scopes = [("acme", "direct"), ("acme", "holder"), ("other", "direct")]
        store.holds.hold("acme", "holder", "trajectory_set", "held", "train")
        store.create("acme", [trajectory("t", scenarios={"direct": "train"}, trajectory_sets=["held"])])
        original = [store.uses.page(*scope, kinds=["trajectory"]) for scope in scopes]
        previous = store.uses.sync_revisions(scopes)
        for name in names:
            requested = ("other", "direct") if name == "other" else ("acme", name)
            assert store.uses.request_sync(*requested)
            current = store.uses.sync_revisions(scopes)
            assert {scope for scope in scopes if current.get(scope) != previous.get(scope)} == {requested}
            previous = current
        assert [store.uses.page(*scope, kinds=["trajectory"]) for scope in scopes] == original


@settings(deadline=None, max_examples=6)
@given(st.integers(1, MAX_QUERY_LIMIT))
@example(499)
@example(500)
@example(MAX_QUERY_LIMIT)
def test_sync_revision_lookups_bound_the_variables_of_each_scope_pair(count):
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as store:
        with store.transaction(read_only=True) as connection:
            connection.connection.driver_connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        scopes = [("acme", f"s{i}") for i in range(count)]
        # Keep a token in every chunk. Another owner of the same scenario must stay out of the result.
        selected = {*scopes[:: IN_LIST_SIZE // 2], scopes[-1]}
        for scope in sorted(selected):
            store.uses.request_sync(*scope)
        store.uses.request_sync("other", scopes[-1][1])
        expected = store.uses.sync_revisions(sorted(selected))
        assert set(expected) == selected
        assert store.uses.sync_revisions(scopes) == expected
        with pytest.raises(ValueError, match="at most"):
            store.uses.sync_revisions([scopes[0]] * (MAX_QUERY_LIMIT + 1))


def test_created_items_keep_their_content_and_arrival_order(store):
    first, second = store.create("acme", [trajectory("t1", "one"), trajectory("t2", "two", note="kept")])
    assert first.sequence < second.sequence
    assert first.content is None and second.content is None, "a create reads no content back"
    assert store.read("acme", "t1").content["steps"][0]["message"] == "one"
    assert first.digest == json_digest(store.read("acme", "t1").content)
    assert second.metadata == {"kind": "trajectory", "owner": "acme", "scenarios": {}, "note": "kept"}
    assert replace(store.read("acme", "t2"), content=None) == second
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t1", "t2"]
    assert [item.item_id for item in store.query("acme", ItemFilter(), after=first.sequence)] == ["t2"]
    assert [item.item_id for item in store.query("acme", ItemFilter(), limit=1)] == ["t1"]


def test_a_read_of_many_items_gives_each_known_one_once_in_the_order_asked(store):
    store.create("acme", [trajectory("t1", "one"), trajectory("t2", "two"), trajectory("t3", "three")])
    store.create("globex", [trajectory("t4", "globex")])
    found = store.read_many("acme", ["t3", "unknown", "t1", "t3", "t4"])
    assert [item.item_id for item in found] == ["t3", "t1"]
    assert [item.content for item in found] == [store.read("acme", "t3").content, store.read("acme", "t1").content]
    assert store.read_many("acme", []) == ()


def test_the_same_content_again_changes_nothing_and_other_content_is_a_conflict_that_stores_nothing(store):
    (first,) = store.create("acme", [trajectory("t1", "one")])
    assert first.inserted and not store.read("acme", "t1").inserted
    again, second = store.create("acme", [trajectory("t1", "one"), trajectory("t2", "two")])
    assert again == first and (again.inserted, second.inserted) == (False, True)
    with pytest.raises(ItemConflictError):
        store.create("acme", [trajectory("t3", "three"), trajectory("t1", "changed")])
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t1", "t2"]


def test_trajectory_publication_preserves_the_previous_revision_on_interruption_or_conflict(store):
    def ids():
        return [item.item_id for item in store.query("acme", ItemFilter(trajectory_set="tests"), content=False)]

    old = trajectory("old", trajectory_sets=["tests"])
    a = trajectory("a", trajectory_sets=["tests"])
    b = trajectory("b", trajectory_sets=["tests"])
    store.create("acme", [old, trajectory("conflict", "other")])

    def interrupted():
        yield a
        assert ids() == ["old"]
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        store.replace_trajectories("acme", interrupted(), ["old"])
    with pytest.raises(ItemConflictError):
        store.replace_trajectories("acme", iter([a, trajectory("conflict", "changed")]), ["old"])
    assert ids() == ["old"] and store.read("acme", "a") is None

    def revision():
        yield a
        assert ids() == ["old"]
        yield b

    store.replace_trajectories("acme", revision(), previous_ids=["old"])
    assert ids() == ["a", "b"]
    store.replace_trajectories("acme", iter([a, b]), ["old"])
    assert ids() == ["a", "b"] and store.read("acme", "old") is None
    store.replace_trajectories("acme", iter(()), ["a", "b"])
    assert ids() == []
    store.create("acme", calls(1))
    with pytest.raises(ValueError, match="non-trajectory"):
        store.replace_trajectories("acme", iter([trajectory("c")]), ["coding/call-1"])
    assert store.read("acme", "c") is None and store.read("acme", "coding/call-1") is not None


def test_a_concurrent_unrelated_write_survives_trajectory_publication(open_durable_store):
    with closing(open_durable_store()) as writer, closing(open_durable_store()) as other:
        writer.create("acme", [trajectory("old")])
        staged, resume = threading.Event(), threading.Event()

        def revision():
            yield trajectory("new")
            staged.set()
            assert resume.wait(60)

        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(writer.replace_trajectories, "acme", revision(), ["old"])
            try:
                assert staged.wait(60)
                other.create("acme", [trajectory("independent")])
            finally:
                resume.set()
            job.result(timeout=60)
        assert [item.item_id for item in other.query("acme", ItemFilter())] == ["independent", "new"]


def test_a_reader_sees_only_whole_trajectory_revisions(open_durable_store, monkeypatch):
    with closing(open_durable_store()) as writer, closing(open_durable_store()) as reader:
        writer.create("acme", [trajectory("old")])
        inserted, resume = threading.Event(), threading.Event()
        original = writer.write_new_items

        def wait_after_first_insert(connection, values):
            result = original(connection, values)
            if not inserted.is_set():
                inserted.set()
                assert resume.wait(60)
            return result

        monkeypatch.setattr(writer, "write_new_items", wait_after_first_insert)
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(
                writer.replace_trajectories, "acme", iter([trajectory("one"), trajectory("two")]), ["old"]
            )
            try:
                assert inserted.wait(60)
                if isinstance(reader, SQLiteDataStore):
                    # SQLiteDataStore serializes API operations with BEGIN IMMEDIATE. A plain WAL reader
                    # can inspect the previous committed revision while that writer is still running.
                    table = reader.items_table
                    with reader.engine.connect() as connection:
                        assert list(connection.scalars(select(table.c.item_id).where(table.c.owner == "acme"))) == [
                            "old"
                        ]
                else:
                    assert [r.item_id for r in reader.query("acme", ItemFilter(), content=False)] == ["old"]
            finally:
                resume.set()
            job.result(timeout=60)
        assert [r.item_id for r in reader.query("acme", ItemFilter(), content=False)] == ["one", "two"]


def test_a_replacement_deletes_only_the_rows_that_it_checked(open_durable_store, monkeypatch, tmp_path):
    """Another writer cannot put an item of another kind in the place of a previous trajectory before its delete.
    The replacement then publishes nothing, so that the new revision does not stand beside that item."""
    task = tmp_path / "old"
    task.mkdir()
    (task / "task.toml").write_text("[metadata]\n")
    (task / "instruction.md").write_text("hi\n")
    with closing(open_durable_store()) as writer, closing(open_durable_store()) as other:
        writer.create("acme", [trajectory("old")])
        deletes = writer.item_writes.item_deletes
        delete_rows = deletes.delete_rows

        def successor() -> None:
            other.delete("acme", "old")
            other.create("acme", [NewItem("old", task, {"kind": "task"})])

        with ThreadPoolExecutor(1) as pool:
            jobs = []

            def delete_after_successor(connection, owner, rows, *, permanent=False):
                jobs.append(pool.submit(successor))
                # SQLite makes the other writer wait for this transaction.
                if not isinstance(writer, SQLiteDataStore):
                    jobs[0].result(timeout=60)
                return delete_rows(connection, owner, rows)

            monkeypatch.setattr(deletes, "delete_rows", delete_after_successor)
            if isinstance(writer, SQLiteDataStore):
                writer.replace_trajectories("acme", iter([trajectory("new")]), ["old"])
            else:
                with pytest.raises(ItemConflictError, match="replaced previous item 'old'"):
                    writer.replace_trajectories("acme", iter([trajectory("new")]), ["old"])
            jobs[0].result(timeout=60)
        assert other.read("acme", "old").metadata["kind"] == "task"
        # On SQLite the successor comes after the replacement.
        assert (other.read("acme", "new") is not None) == isinstance(writer, SQLiteDataStore)


def assert_sqlite_writer_excluded(store):
    with closing(sqlite3.connect(store.engine.url.database, timeout=0)) as competing:
        with pytest.raises(sqlite3.OperationalError) as locked:
            competing.execute("BEGIN IMMEDIATE")
        assert locked.value.sqlite_errorcode == sqlite3.SQLITE_BUSY


@pytest.mark.parametrize("bulk", [False, True])
def test_a_delete_reports_an_item_that_another_write_replaced(open_durable_store, monkeypatch, bulk):
    with closing(open_durable_store()) as writer, closing(open_durable_store()) as other:
        sqlite = isinstance(writer, SQLiteDataStore)
        writer.create("acme", [trajectory("a"), trajectory("b")])
        deletes = writer.item_writes.item_deletes
        delete_rows = deletes.delete_rows

        def delete_after_successor(connection, owner, rows, *, permanent=False):
            monkeypatch.undo()
            if sqlite:
                # BEGIN IMMEDIATE excludes a competing writer between selection and deletion.
                assert_sqlite_writer_excluded(other)
            else:
                other.delete("acme", "a")
                other.create("acme", [trajectory("a", "successor")])
            return delete_rows(connection, owner, rows, permanent=permanent)

        monkeypatch.setattr(deletes, "delete_rows", delete_after_successor)
        if sqlite:
            if bulk:
                assert len(writer.delete_many("acme", ["a", "b"])) == 2
            else:
                assert writer.delete("acme", "a")
            # Only after commit can the competing writer publish its successor.
            other.create("acme", [trajectory("a", "successor")])
        elif bulk:
            with pytest.raises(ItemNotFoundError, match="replaced item 'a'"):
                writer.delete_many("acme", ["a", "b"])
        else:
            assert writer.delete("acme", "a") is False
        # The successor stays, and a refused request deletes nothing.
        assert other.read("acme", "a").content["steps"][0]["message"] == "successor"
        assert (other.read("acme", "b") is None) == (sqlite and bulk)


def test_concurrent_deletes_of_the_same_items_both_end(open_durable_store):
    ids = [f"t{number}" for number in range(8)]
    with closing(open_durable_store()) as first, closing(open_durable_store()) as second:
        for _ in range(5):
            first.create("acme", [trajectory(item_id) for item_id in ids])
            with ThreadPoolExecutor(2) as pool:
                jobs = [
                    pool.submit(store.replace_trajectories, "acme", iter(()), order)
                    for store, order in ((first, ids), (second, ids[::-1]))
                ]
                for job in jobs:
                    job.result(timeout=60)
            assert first.query("acme", ItemFilter()) == ()


def test_each_owner_sees_only_its_own_items(store):
    store.create("acme", [trajectory("t1", "acme")])
    store.create("globex", [trajectory("t1", "globex")])
    assert store.read("acme", "t1").content["steps"][0]["message"] == "acme"
    assert store.read("globex", "t1").content["steps"][0]["message"] == "globex"
    assert store.read("initech", "t1") is None
    assert [item.owner for item in store.query("globex", ItemFilter())] == ["globex"]
    assert store.delete("globex", "t1") is True
    assert store.read("acme", "t1") is not None


@settings(max_examples=15, deadline=None)
@given(st.none() | st.sampled_from(["a", "b"]), st.none() | st.sampled_from(["a", "b"]))
@example("a", "b")
@example(None, "b")
@example("a", None)
def test_record_creation_requires_one_artifact_identity(origin, content):
    metadata = {"kind": "record", "origin": {**ORIGIN, "artifact_id": origin}}
    item = NewItem("coding/id", {**record_content("id"), "artifact_id": content}, metadata)
    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as store:
        if origin == content:
            assert store.create("acme", [item])[0].inserted
        else:
            with pytest.raises(ValueError, match="artifact_id"):
                store.create("acme", [trajectory("first"), item])
            assert store.count("acme", ItemFilter()) == 0


@settings(max_examples=10, deadline=None)
@given(pair=st.sampled_from([("a", None), (None, "a"), ("a", "b")]), retry_time=st.integers(1, 20))
@example(pair=("a", None), retry_time=1)
def test_upgraded_record_retries_return_only_matching_legacy_receipts(pair, retry_time):
    origin, artifact = pair
    content = {**record_content("id"), "artifact_id": artifact}
    metadata = {"kind": "record", "origin": {**ORIGIN, "artifact_id": artifact}}
    with TemporaryDirectory() as root, closing(LocalTaskFileStore()) as files:
        with closing(SQLiteDataStore(Path(root), files)) as old:
            (receipt,) = old.create("acme", [NewItem("coding/id", content, metadata)])
            # Older releases allowed this mismatched origin. Only content contributes to the digest.
            legacy = {**metadata, "origin": {**ORIGIN, "artifact_id": origin}}
            saved = {**receipt.metadata, "origin": legacy["origin"]}
            with old.transaction() as connection:
                connection.execute(old.items_table.update().values(metadata_json=canonical_json(saved)))

        with closing(SQLiteDataStore(Path(root), files)) as store:
            before = store.read("acme", "coding/id")
            retry = NewItem("coding/id", {**content, "created_at": float(retry_time)}, legacy)
            (kept,) = store.create("acme", [retry])
            assert not kept.inserted and kept == replace(receipt, metadata=saved)
            assert store.read("acme", "coding/id").content == before.content == content
            changed = {**legacy, "origin": {**ORIGIN, "artifact_id": "other"}}
            with pytest.raises(ValueError, match="artifact_id"):
                store.create("acme", [replace(retry, metadata=changed)])
            with pytest.raises(ValueError, match="artifact_id"):
                store.create("acme", [replace(retry, content={**content, "payload": {"answer": "different"}})])
            with pytest.raises(ValueError, match="artifact_id"):
                store.create("other", [retry])
            assert store.count("other", ItemFilter()) == 0


def test_metadata_says_what_an_item_is_and_which_scenarios_use_it(store):
    (record,) = store.create(
        "acme",
        [
            NewItem(
                "coding/r1",
                {**record_content("r1"), "artifact_id": "a1"},
                {"kind": "record", "origin": ORIGIN, "scenarios": {"coding": "train"}},
            )
        ],
    )
    assert record.kind == "record"
    assert record.metadata["origin"] == ORIGIN
    # An imported record names no snapshot and no artifact.
    unserved = {**ORIGIN, "artifact_id": None}
    (imported,) = store.create(
        "acme", [NewItem("coding/r2", record_content("r2"), {"kind": "record", "origin": unserved})]
    )
    assert imported.metadata["origin"] == unserved
    # An artifact item has an origin when a scenario made it, and no scenarios: a scenario imports it.
    made, uploaded = store.create(
        "acme",
        [
            NewItem("coding/a1", artifact_content(None, "weights"), {"kind": "artifact", "origin": ORIGIN}),
            NewItem("upload-1", artifact_content("s3://bucket/u/", None), {"kind": "artifact"}),
        ],
    )
    assert (made.metadata["origin"], made.metadata["scenarios"]) == (ORIGIN, {})
    assert "origin" not in uploaded.metadata
    with pytest.raises(ValueError, match="importing it"):
        store.update("acme", ["upload-1"], {"scenarios": {"coding": "train"}})
    bad = [
        (trajectory("x", kind="dataset"), "metadata.kind"),
        (NewItem("x", ATIF, {"kind": "trajectory", "owner": "globex"}), "metadata.owner"),
        (NewItem("x", {}, {"kind": "record"}), "metadata.origin"),
        (NewItem("x", {}, {"kind": "record", "origin": {**ORIGIN, "artifact_id": ""}}), "origin.artifact_id"),
        (trajectory("x", origin=ORIGIN), "stage sample.s metadata.origin"),
        (NewItem("x", {}, {"kind": "artifact", "scenarios": {"coding": "train"}}), "importing it"),
        (NewItem("x", {}, {"kind": "artifact", "origin": unserved}), "names its artifact_id"),
        (trajectory("x", scenarios={"coding": "eval"}), "always train"),
        (trajectory("x", scenarios={"coding": "dev"}), "train or eval"),
        (NewItem("x", ATIF, {"kind": "task"}), "task directory"),
        # The content of each kind follows its rules (reef.storage.data.item_kinds).
        (NewItem("x", {"steps": []}, {"kind": "trajectory"}), "ATIF"),
        (NewItem("coding/x", {"request": {}}, {"kind": "record", "origin": ORIGIN}), "exactly the keys"),
        (NewItem("other/r1", record_content("r1"), {"kind": "record", "origin": ORIGIN}), "has the ID"),
        (NewItem("x", artifact_content(None, None), {"kind": "artifact"}), "names its source_uri"),
    ]
    for item, reason in bad:
        with pytest.raises(ValueError, match=reason):
            store.create("acme", [item])
    with pytest.raises(ValueError, match="given twice"):
        store.create("acme", [trajectory("y"), trajectory("y")])
    with pytest.raises(ValueError, match="owner"):
        store.create("a/b", [trajectory("y")])


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_content_or_metadata_is_refused(store, number):
    with pytest.raises(ValueError, match="finite numbers"):
        store.create(
            "acme",
            [NewItem("t", {**ATIF, "extra": {"reef": {"reward": number}}}, {"kind": "trajectory"})],
        )
    with pytest.raises(ValueError, match="finite numbers"):
        store.create("acme", [NewItem("t", ATIF, {"kind": "trajectory", "score": number})])
    store.create("acme", [trajectory("plain")])
    with pytest.raises(ValueError, match="finite numbers"):
        store.update("acme", ["plain"], {"score": number})
    assert store.read("acme", "plain").metadata == {"kind": "trajectory", "owner": "acme", "scenarios": {}}
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["plain"]


def test_a_captured_call_with_a_non_finite_number_is_kept(store):
    content = {**record_content("r1"), "artifact_id": "a1"}
    content["payload"] = {**content["payload"], "logprob": float("-inf")}
    store.create("acme", [NewItem("coding/r1", content, {"kind": "record", "origin": ORIGIN})])
    assert store.read("acme", "coding/r1").content["payload"]["logprob"] == float("-inf")


def test_nul_in_metadata_and_ids_is_refused_and_a_nul_read_is_missing(store):
    with pytest.raises(ValueError, match="NUL"):
        store.create("acme", [NewItem("t\0", ATIF, {"kind": "trajectory"})])
    with pytest.raises(ValueError, match="NUL"):
        store.create("acme", [trajectory("t", note="a\0b")])
    with pytest.raises(ValueError, match="NUL"):
        store.create("acme", [trajectory("t", **{"note\0": "x"})])
    (plain,) = store.create("acme", [trajectory("plain")])
    with pytest.raises(ValueError, match="NUL"):
        store.update("acme", ["plain"], {"note": "a\0b"})
    with pytest.raises(ValueError, match="NUL"):
        store.create("owner\0", [trajectory("t")])
    assert store.read("acme", "a\0b") is None
    assert [item.item_id for item in store.read_many("acme", ["plain", "a\0b"])] == [plain.item_id]
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["plain"]


@pytest.mark.parametrize("kind", ["harness", "harness_plugin"])
@pytest.mark.parametrize("adapter", [None, "pi"])
def test_harness_items_store_the_current_kind_and_its_digest(store, kind, adapter):
    content = {"source_uri": "s3://bucket/tree/", "kind": "harness", "component": None}
    metadata = {"kind": "artifact", **({"adapter": adapter} if adapter else {})}
    (made,) = store.create("acme", [NewItem("tree", {**content, "kind": kind}, metadata)])
    assert made.digest == json_digest(content)
    with store.transaction(read_only=True) as connection:
        assert connection.scalar(select(store.items_table.c.content_json)) == canonical_json(content)
    assert store.read("acme", "tree").content == content
    # A retry in either spelling finds the stored item.
    for retry in ("harness_plugin", "harness"):
        (again,) = store.create("acme", [NewItem("tree", {**content, "kind": retry}, metadata)])
        assert not again.inserted and again.digest == made.digest
    with pytest.raises(ItemConflictError):
        store.create("acme", [NewItem("tree", {**content, "source_uri": "s3://bucket/other/"}, metadata)])


def test_changes_to_returned_content_and_metadata_do_not_edit_the_stored_item(store):
    item = trajectory("t", scenarios={"coding": "train"})
    (created,) = store.create("owner", [item])
    created.metadata["scenarios"].clear()
    found = store.read("owner", "t")
    found.content["steps"][0]["message"] = "caller edit"
    (query_item,) = store.query("owner", ItemFilter(scenario="coding"))
    assert query_item.content == item.content
    query_item.metadata["scenarios"].clear()
    (summary,) = store.read_many("owner", ["t"], content=False)
    assert summary.content is None and summary.metadata["scenarios"] == {"coding": "train"}
    summary.metadata["scenarios"].clear()
    (use,) = store.uses.page("owner", "coding", kinds=["trajectory"])
    assert use.item.metadata["scenarios"] == {"coding": "train"}
    assert json_digest(use.item.content) == created.digest


def test_an_update_patches_the_metadata_and_a_scenario_query_follows_it(store):
    store.create("acme", [trajectory("t1"), trajectory("t2"), trajectory("t3", scenarios={"other": "train"})])
    store.update("acme", ["t1", "t2"], {"scenarios": {"coding": "train"}, "label": "week 43"})
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == ["t1", "t2"]
    (patched,) = store.update("acme", ["t2"], {"scenarios": {"coding": None}, "label": None})
    assert patched.metadata == {"kind": "trajectory", "owner": "acme", "scenarios": {}}
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == ["t1"]
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="other"))] == ["t3"]
    assert store.read("acme", "t2").content == store.read("acme", "t1").content


def test_a_scenario_reads_its_items_in_the_order_that_their_uses_began(store, tmp_path):
    store.create("acme", [trajectory("t1", scenarios={"coding": "train"}), trajectory("t2")])
    store.create("acme", [trajectory("t3", "three", scenarios={"coding": "train"})])

    def used(after=0):
        return [
            (item.item_id, sequence)
            for sequence, item in (
                (use.sequence, use.item)
                for use in store.uses.page("acme", "coding", kinds=("trajectory", "task"), after=after)
            )
        ]

    first = used()
    assert [item_id for item_id, _ in first] == ["t1", "t3"]
    assert store.uses.page("acme", "coding", kinds=("task",)) == ()
    assert store.uses.page("acme", "coding", kinds=("trajectory",))[0].item.content == ATIF
    # An older item that joins later is read after the others; a metadata change keeps a use's sequence.
    store.update("acme", ["t2"], {"scenarios": {"coding": "train"}})
    store.update("acme", ["t1"], {"label": "week 43"})
    assert [item_id for item_id, _ in used(after=first[-1][1])] == ["t2"]
    assert used()[:2] == first
    # A use that ends and a use whose split changes: the task's new split is a new use.
    task = tmp_path / "fix-bug"
    task.mkdir()
    (task / "instruction.md").write_text("Fix the bug.\n")
    store.create("acme", [NewItem("fix-bug", task, {"kind": "task", "scenarios": {"coding": "eval"}})])
    before = used()[-1][1]
    store.update("acme", ["fix-bug", "t3"], {"scenarios": {"coding": "train"}})
    store.update("acme", ["t1"], {"scenarios": {"coding": None}})
    assert [item_id for item_id, _ in used(after=before)] == ["fix-bug"]
    assert [item_id for item_id, _ in used()] == ["t3", "t2", "fix-bug"]
    store.delete("acme", "t2")
    assert [item_id for item_id, _ in used()] == ["t3", "fix-bug"]


def test_an_update_never_changes_the_fixed_metadata_and_refuses_as_a_whole(store):
    store.create("acme", [trajectory("t1"), trajectory("t2")])
    for patch, reason in [
        ({"kind": "task"}, "metadata.kind"),
        ({"owner": "globex"}, "metadata.owner"),
        ({"origin": ORIGIN}, "metadata.origin"),
        ({"scenarios": {"coding": "eval"}}, "always train"),
    ]:
        with pytest.raises(ValueError, match=reason):
            store.update("acme", ["t1"], patch)
    with pytest.raises(ItemNotFoundError):
        store.update("acme", ["t1", "missing"], {"scenarios": {"coding": "train"}})
    assert store.query("acme", ItemFilter(scenario="coding")) == ()


def test_a_task_items_files_are_replaced_in_place_and_its_uses_are_read_again(store, tmp_path):
    first, second = tmp_path / "first" / "fix-bug", tmp_path / "second" / "fix-bug"
    for directory, text in ((first, "Fix the bug.\n"), (second, "Fix the bug in parse.\n")):
        directory.mkdir(parents=True)
        (directory / "instruction.md").write_text(text)
    (item,) = store.create("acme", [NewItem("fix-bug", first, {"kind": "task", "scenarios": {"coding": "train"}})])
    old_path = store.task_path(store.read("acme", "fix-bug"))
    used_before = store.uses.page("acme", "coding", kinds=("task",))[0].sequence

    replaced = store.replace_task("acme", "fix-bug", second)
    assert (replaced.sequence, replaced.metadata, replaced.digest) == (
        item.sequence,
        item.metadata,
        files_digest(second),
    )
    assert (store.task_path(store.read("acme", "fix-bug")) / "instruction.md").read_text() == "Fix the bug in parse.\n"
    # A reader that opened the old files can go on, and a trainer reads the task again after its cursor.
    assert (old_path / "instruction.md").read_text() == "Fix the bug.\n"
    assert [use.item.item_id for use in store.uses.page("acme", "coding", kinds=("task",), after=used_before)] == [
        "fix-bug"
    ]
    # The same files again change nothing, not even the use.
    (used_after,) = [use.sequence for use in store.uses.page("acme", "coding", kinds=("task",))]
    assert store.replace_task("acme", "fix-bug", second) == replaced
    assert store.uses.page("acme", "coding", kinds=("task",))[0].sequence == used_after

    with pytest.raises(ItemNotFoundError):
        store.replace_task("acme", "missing", second)
    with pytest.raises(ValueError, match="same name"):
        store.replace_task("acme", "fix-bug", first.parent)
    store.create("acme", [trajectory("t1")])
    trajectory_task = tmp_path / "t1"
    trajectory_task.mkdir()
    with pytest.raises(ValueError, match="only a task's files"):
        store.replace_task("acme", "t1", trajectory_task)
    assert store.read("acme", "fix-bug").digest == replaced.digest


def test_a_task_item_is_created_and_replaced_by_a_reference_to_files_in_the_owners_partition(store, tmp_path):
    digests = {}
    for name, text in (("fix-bug", "Fix the bug.\n"), ("fix-bug-2", "Fix the bug in parse.\n"), ("other", "Other.\n")):
        directory = tmp_path / name / ("fix-bug" if name.startswith("fix-bug") else name)
        directory.mkdir(parents=True)
        (directory / "instruction.md").write_text(text)
        # A client writes the files into the owner's partition itself.
        digests[name] = store.task_files.write(task_partition("acme"), directory)
    metadata = {"kind": "task", "scenarios": {"coding": "train"}}
    (item,) = store.create("acme", [NewItem("fix-bug", TaskFilesReference(digests["fix-bug"]), metadata)])
    assert (item.digest, item.inserted) == (digests["fix-bug"], True)
    assert (store.task_path(item) / "instruction.md").read_text() == "Fix the bug.\n"

    # A digest that the partition does not hold, holds under another name, or holds for another owner stores
    # nothing, also beside a good reference.
    for owner, name, digest in (
        ("acme", "new-task", "0" * 64),
        ("acme", "new-task", digests["other"]),
        ("rival", "fix-bug", digests["fix-bug"]),
    ):
        with pytest.raises(TaskFilesNotFoundError, match="holds no task directory"):
            store.create(
                owner,
                [
                    NewItem("other", TaskFilesReference(digests["other"]), {"kind": "task"}),
                    NewItem(name, TaskFilesReference(digest), {"kind": "task"}),
                ],
            )
    assert store.read("acme", "other") is None and store.read("rival", "fix-bug") is None

    replaced = store.replace_task("acme", "fix-bug", TaskFilesReference(digests["fix-bug-2"]))
    assert (replaced.sequence, replaced.digest) == (item.sequence, digests["fix-bug-2"])
    assert (store.task_path(replaced) / "instruction.md").read_text() == "Fix the bug in parse.\n"
    with pytest.raises(TaskFilesNotFoundError):
        store.replace_task("acme", "fix-bug", TaskFilesReference(digests["other"]))
    with pytest.raises(ItemNotFoundError):
        store.replace_task("acme", "missing", TaskFilesReference(digests["fix-bug"]))
    assert store.read("acme", "fix-bug").digest == digests["fix-bug-2"]
    with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
        TaskFilesReference("../" + digests["fix-bug"])


def test_a_trajectory_items_content_is_replaced_in_place_and_its_uses_are_read_again(store, tmp_path):
    (item,) = store.create("acme", [trajectory("t1", "a long copy", scenarios={"coding": "train"})])
    store.create("acme", [trajectory("t2", "after")])
    used_before = store.uses.page("acme", "coding", kinds=("trajectory",))[0].sequence
    smaller = {**ATIF, "steps": [{"step_id": 1, "message": "short"}]}

    replaced = store.replace_trajectory("acme", "t1", smaller)
    assert (replaced.sequence, replaced.metadata, replaced.digest, replaced.content) == (
        item.sequence,
        item.metadata,
        json_digest(smaller),
        None,
    )
    assert store.read("acme", "t1").content == smaller
    # The item keeps its place in the arrival order, and a trainer reads it again after its cursor.
    assert [found.item_id for found in store.query("acme", ItemFilter(kind="trajectory"))] == ["t1", "t2"]
    assert [
        use.item.item_id for use in store.uses.page("acme", "coding", kinds=("trajectory",), after=used_before)
    ] == ["t1"]
    # The same content again changes nothing, not even the use.
    (used_after,) = [use.sequence for use in store.uses.page("acme", "coding", kinds=("trajectory",))]
    assert store.replace_trajectory("acme", "t1", smaller) == replaced
    assert store.uses.page("acme", "coding", kinds=("trajectory",))[0].sequence == used_after

    with pytest.raises(ItemNotFoundError):
        store.replace_trajectory("acme", "missing", smaller)
    with pytest.raises(ValueError):
        store.replace_trajectory("acme", "t1", {"steps": "not ATIF"})
    task = tmp_path / "fix-bug"
    task.mkdir()
    (task / "instruction.md").write_text("Fix the bug.\n")
    store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
    with pytest.raises(ValueError, match="only a trajectory's content"):
        store.replace_trajectory("acme", "fix-bug", smaller)
    assert store.read("acme", "t1").digest == replaced.digest


def test_a_task_item_keeps_its_directory_in_the_owners_partition(store, tmp_path):
    task = tmp_path / "fix-bug"
    (task / "tests").mkdir(parents=True)
    (task / "instruction.md").write_text("Fix the bug.\n")
    (task / "tests" / "data.bin").write_bytes(bytes(range(256)))
    (item,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task", "scenarios": {"coding": "eval"}})])
    assert item.content is None
    assert item.digest == files_digest(task)
    path = store.task_path(item)
    assert (path / "instruction.md").read_text() == "Fix the bug.\n"
    assert (path / "tests" / "data.bin").read_bytes() == bytes(range(256))
    assert [found.item_id for found in store.query("acme", ItemFilter(kind="task", scenario="coding"))] == ["fix-bug"]
    with pytest.raises(ValueError, match="not a task"):
        store.task_path(store.create("acme", [trajectory("t1")])[0])


def test_a_task_is_derived_from_the_files_of_another_task_with_new_files(store, tmp_path):
    task = tmp_path / "fix-bug"
    (task / "tests").mkdir(parents=True)
    (task / "instruction.md").write_text("Fix the bug.\n")
    (task / "tests" / "data.bin").write_bytes(bytes(range(256)))
    (source,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])

    files = {"extra_instructions.md": "Read the lock file first.", "notes/why.md": "A hint."}
    derived = store.derive_task("acme", "fix-bug", "fix-bug-hinted", files, {"kind": "task", "benchmarks": ["hinted"]})
    path = store.task_path(derived)
    assert path.name == "fix-bug-hinted" and derived.digest == files_digest(path) != source.digest
    assert (path / "instruction.md").read_text() == "Fix the bug.\n"
    assert (path / "tests" / "data.bin").read_bytes() == bytes(range(256))
    assert (path / "extra_instructions.md").read_text() == "Read the lock file first."
    assert (path / "notes" / "why.md").read_text() == "A hint."
    assert derived.metadata["benchmarks"] == ["hinted"]
    # The source keeps its files, and the same request again leaves the derived task as it is.
    assert store.read("acme", "fix-bug").digest == source.digest
    assert not (store.task_path(source) / "extra_instructions.md").exists()
    again = store.derive_task("acme", "fix-bug", "fix-bug-hinted", files, {"kind": "task", "benchmarks": ["hinted"]})
    assert again.sequence == derived.sequence

    replaced = store.derive_task("acme", "fix-bug", "fix-bug-other", {"instruction.md": "Fix it.\n"}, {"kind": "task"})
    assert (store.task_path(replaced) / "instruction.md").read_text() == "Fix it.\n"
    with pytest.raises(ItemConflictError):
        store.derive_task("acme", "fix-bug", "fix-bug-hinted", {"extra_instructions.md": "Other."}, {"kind": "task"})
    with pytest.raises(ItemNotFoundError):
        store.derive_task("acme", "absent", "new", files, {"kind": "task"})
    with pytest.raises(ValueError, match="not a task"):
        store.derive_task("acme", store.create("acme", [trajectory("t2")])[0].item_id, "new", files, {"kind": "task"})
    with pytest.raises(ValueError, match="at least one file"):
        store.derive_task("acme", "fix-bug", "new", {}, {"kind": "task"})
    for name in ("/etc/passwd", "../outside.md", "a//b.md", "", "."):
        with pytest.raises(ValueError, match="plain relative path"):
            store.derive_task("acme", "fix-bug", "new", {name: "text"}, {"kind": "task"})
    # The item ID names the staging directory, so it is one path component and nothing is written outside.
    for item_id in (str(tmp_path / "escaped"), "../escaped", "a/b", "", "."):
        with pytest.raises(ValueError, match="one path component"):
            store.derive_task("acme", "fix-bug", item_id, files, {"kind": "task"})
    assert not (tmp_path / "escaped").exists()


def test_a_task_is_derived_from_a_source_with_read_only_files_and_directories(store, tmp_path):
    task = tmp_path / "locked"
    (task / "tests").mkdir(parents=True)
    (task / "instruction.md").write_text("Fix the bug.\n")
    (task / "tests" / "check.sh").write_text("exit 0\n")
    (task / "instruction.md").chmod(0o444)
    (task / "tests" / "check.sh").chmod(0o555)
    (task / "tests").chmod(0o555)
    try:
        store.create("acme", [NewItem("locked", task, {"kind": "task"})])
        files = {"instruction.md": "Fix it.\n", "tests/notes.md": "A note."}
        path = store.task_path(store.derive_task("acme", "locked", "locked-derived", files, {"kind": "task"}))
    finally:
        (task / "tests").chmod(0o755)
    assert (path / "instruction.md").read_text() == "Fix it.\n"
    assert (path / "tests" / "notes.md").read_text() == "A note."
    assert (path / "tests" / "check.sh").stat().st_mode & 0o111


def test_a_task_names_its_benchmarks_and_a_query_keeps_the_tasks_of_one(store, tmp_path):
    def task(name: str, **metadata) -> NewItem:
        (tmp_path / name).mkdir()
        (tmp_path / name / "instruction.md").write_text(f"Do {name}.\n")
        return NewItem(name, tmp_path / name, {"kind": "task", **metadata})

    store.create(
        "acme",
        [task("add", benchmarks=["lite", "full"]), task("sort", benchmarks=["full"]), task("plain"), trajectory("t1")],
    )
    store.create("globex", [task("other", benchmarks=["full"])])
    assert [item.item_id for item in store.query("acme", ItemFilter(benchmark="full"))] == ["add", "sort"]
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="task", benchmark="lite"))] == ["add"]
    assert store.query("acme", ItemFilter(benchmark="unknown")) == ()
    assert store.query("acme", ItemFilter(kind="trajectory", benchmark="full")) == ()
    assert store.benchmark_item_ids("acme", ()) == {}
    with pytest.raises(ValueError, match="owner"):
        store.benchmark_item_ids("", ())
    # The IDs of each benchmark come in the order of the sequences of the items.
    assert store.benchmark_item_ids("acme", ["full", "lite", "unknown"]) == {
        "full": ("add", "sort"),
        "lite": ("add",),
        "unknown": (),
    }
    # Chunking keeps every benchmark and its sequence order when a call exceeds one SQL IN list.
    many_benchmarks = [f"empty-{index}" for index in range(1005)] + ["full", "lite"]
    many_result = store.benchmark_item_ids("acme", many_benchmarks)
    assert many_result["full"] == ("add", "sort") and many_result["lite"] == ("add",)
    assert many_result["empty-0"] == () and len(many_result) == len(many_benchmarks)
    store.create("acme", [task("abs", benchmarks=["full"])])
    assert store.benchmark_item_ids("acme", ["full"]) == {"full": ("add", "sort", "abs")}
    assert store.delete("acme", "abs")
    # A patch replaces the list, and null removes it.
    store.update("acme", ["sort"], {"benchmarks": ["lite"]})
    store.update("acme", ["add"], {"benchmarks": None})
    assert [item.item_id for item in store.query("acme", ItemFilter(benchmark="lite"))] == ["sort"]
    assert store.query("acme", ItemFilter(benchmark="full")) == ()
    assert store.benchmark_item_ids("acme", ["full", "lite"]) == {"full": (), "lite": ("sort",)}
    assert store.delete("acme", "sort")
    assert store.benchmark_item_ids("acme", ["lite"]) == {"lite": ()}
    assert store.deleted_items.restore("acme", ["sort"])
    assert store.benchmark_item_ids("acme", ["lite"]) == {"lite": ("sort",)}
    for benchmarks in ("lite", ["lite", "lite"], [""], [1]):
        with pytest.raises(ValueError, match="benchmarks"):
            store.update("acme", ["sort"], {"benchmarks": benchmarks})
    with pytest.raises(ValueError, match="benchmarks"):
        store.create("acme", [trajectory("t2", benchmarks=["lite"])])
    with pytest.raises(ValueError, match="benchmark"):
        store.query("acme", ItemFilter(benchmark=""))


def test_an_owner_stores_replaces_and_removes_its_collections(store):
    coding = TaskCollection("coding", benchmarks=("lite", "full"))
    store.task_collections.write("acme", coding)
    store.task_collections.write("acme", TaskCollection("all", collections=("coding",), average="benchmark"))
    assert store.task_collections.read_all("acme") == (TaskCollection("all", (), ("coding",), "benchmark"), coding)
    assert store.task_collections.read_all("globex") == ()
    store.task_collections.write("acme", TaskCollection("coding", benchmarks=("lite",)))
    assert [collection.benchmarks for collection in store.task_collections.read_all("acme")] == [(), ("lite",)]
    # A write keeps the collections without a cycle and without an unknown name, and a named collection stays.
    with pytest.raises(ValueError, match="coding -> all -> coding make a cycle"):
        store.task_collections.write("acme", TaskCollection("coding", collections=("all",)))
    with pytest.raises(ValueError, match="no collection 'missing'"):
        store.task_collections.write("acme", TaskCollection("open", collections=("missing",)))
    with pytest.raises(ValueError, match=r"\['all'\] name the collection 'coding'"):
        store.task_collections.delete("acme", "coding")
    assert store.task_collections.delete("acme", "all") and not store.task_collections.delete("acme", "all")
    assert [collection.name for collection in store.task_collections.read_all("acme")] == ["coding"]


def test_a_collection_has_its_benchmarks_and_those_of_the_collections_it_names():
    stored = {
        collection.name: collection
        for collection in (
            TaskCollection("coding", benchmarks=("lite", "full")),
            TaskCollection("math", benchmarks=("algebra", "lite")),
            TaskCollection("all", benchmarks=("extra",), collections=("coding", "math")),
            TaskCollection("first", collections=("second",)),
            TaskCollection("second", collections=("first",)),
            TaskCollection("open", collections=("missing",)),
        )
    }
    assert collection_benchmarks(stored, "all") == ("extra", "lite", "full", "algebra")
    with pytest.raises(ValueError, match="first -> second -> first make a cycle"):
        collection_benchmarks(stored, "first")
    with pytest.raises(ValueError, match="no collection 'missing'"):
        collection_benchmarks(stored, "open")
    assert TaskCollection.from_json(stored["all"].to_json()) == stored["all"]
    empty = TaskCollection.from_json({"name": "empty"})
    assert (empty.benchmarks, empty.collections) == ((), ())
    assert collection_benchmarks({"empty": empty}, "empty") == ()
    for value in (
        {"name": "a/b", "benchmarks": ["lite"]},
        {"name": "self", "collections": ["self"]},
        {"name": "twice", "benchmarks": ["lite", "lite"]},
        {"name": "mean", "benchmarks": ["lite"], "average": "macro"},
        {"name": "more", "benchmarks": ["lite"], "tasks": []},
        {"benchmarks": ["lite"]},
    ):
        with pytest.raises(ValueError):
            TaskCollection.from_json(value)


def test_groups_count_the_items_of_each_metadata_value_newest_first(store):
    store.create("acme", [trajectory("a1", set_id="a", set_name="A"), trajectory("a2", set_id="a")])
    store.create("acme", [trajectory("n1"), trajectory("b1", set_id="b", set_name="B"), trajectory("x", set_id=7)])
    store.create("acme", calls(1))
    store.create("other", [trajectory("o1", set_id="a")])
    groups = store.groups("acme", kind="trajectory", key="set_id")
    assert [(group.value, group.item_count, group.metadata.get("set_name")) for group in groups] == [
        ("b", 1, "B"),
        (None, 2, None),
        ("a", 2, "A"),
    ]
    assert groups[2].last_sequence == groups[2].first_sequence + 1
    assert store.groups("acme", kind="trajectory", key="set_id", limit=2) == groups[:2]
    assert store.groups("acme", kind="trajectory", key="set_id", before=groups[1].first_sequence) == groups[2:]
    with pytest.raises(ValueError, match="key"):
        store.groups("acme", kind="trajectory", key="set.id")
    # A query reads the items of one group, also of the group without a string value.
    for value, item_ids in [("a", ["a1", "a2"]), (None, ["n1", "x"])]:
        found = store.query("acme", ItemFilter(kind="trajectory", group=("set_id", value)), content=False)
        assert [item.item_id for item in found] == item_ids
    with pytest.raises(ValueError, match="key"):
        store.query("acme", ItemFilter(group=("set.id", "a")))


def test_groups_of_a_scenario_count_only_the_items_it_uses(store):
    store.create("acme", [trajectory("a1", set_id="a"), trajectory("a2", set_id="a", scenarios={"coding": "train"})])
    store.create("acme", [trajectory("b1", set_id="b"), trajectory("a3", set_id="a", scenarios={"coding": "train"})])
    store.create("acme", [trajectory("c1", set_id="c", scenarios={"writing": "train"})])
    (group,) = store.groups("acme", kind="trajectory", key="set_id", scenario="coding")
    assert (group.value, group.item_count) == ("a", 2)
    assert [group.first_sequence, group.last_sequence] == [
        item.sequence for item in store.query("acme", ItemFilter(scenario="coding"))
    ]
    assert store.groups("acme", kind="trajectory", key="set_id", scenario="unused") == ()


def test_query_arguments_are_checked(store):
    for arguments, reason in [({"after": -1}, "after"), ({"limit": 0}, "limit"), ({"before": 0}, "before")]:
        with pytest.raises(ValueError, match=reason):
            store.query("acme", ItemFilter(), **arguments)
    with pytest.raises(ValueError, match="after"):
        store.count("acme", ItemFilter(), after=-1)


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"kind": "dataset"}, "kind"),
        ({"scenario": "a/b"}, "owner"),
        ({"split": "test", "scenario": "coding"}, "split"),
        ({"split": "train"}, "give scenario"),
        ({"origin": "coding"}, "kind='record'"),
        ({"kind": "record", "request_type": "training"}, "request_type"),
        ({"group": ("set.id", "a")}, "key"),
        ({"group": ("set_id", 1)}, "group value"),
        ({"benchmark": ""}, "benchmark"),
        ({"trajectory_set": ""}, "trajectory_set"),
        ({"id_prefix": ""}, "id_prefix"),
    ],
)
def test_an_item_filter_checks_its_fields_at_construction(fields, reason):
    with pytest.raises(ValueError, match=reason):
        ItemFilter(**fields)


def test_count_is_the_length_of_a_full_pagination_of_query_for_each_filter(store, tmp_path):
    def task(name: str, **metadata) -> NewItem:
        (tmp_path / name).mkdir()
        (tmp_path / name / "instruction.md").write_text(f"Do {name}.\n")
        return NewItem(name, tmp_path / name, {"kind": "task", **metadata})

    report = AgentRecord.create(
        scenario="coding", request_type=RequestType.REPORT, payload={"score": 1.0}, agent_record_id="rep"
    )
    store.create(
        "acme",
        [
            task("add", benchmarks=["lite", "full"], scenarios={"coding": "train"}),
            task("sort", benchmarks=["full"]),
            task("plain", scenarios={"coding": "eval"}),
            trajectory("t1", set_id="a", trajectory_sets=["week-1"], scenarios={"coding": "train"}),
            trajectory("t2", set_id="a", trajectory_sets=["week-1", "week-2"]),
            trajectory("t3", scenarios={"review": "train"}),
            *calls(1, 2),
            record_item(report),
            record_item(conversation("other", 1, scenario="review")),
        ],
    )
    store.create("globex", [trajectory("t1", set_id="a", scenarios={"coding": "train"})])
    # The scenario uses "sort" through a hold in both splits, and "add" through its own metadata and a hold.
    store.holds.hold("acme", "coding", "benchmark", "full", "train")
    store.holds.hold("acme", "coding", "benchmark", "full", "eval")
    store.holds.hold("acme", "coding", "trajectory_set", "week-2", "train")
    filters = [
        ItemFilter(),
        ItemFilter(kind="task"),
        ItemFilter(kind="trajectory"),
        ItemFilter(scenario="coding"),
        ItemFilter(scenario="coding", split="train"),
        ItemFilter(scenario="coding", split="eval"),
        ItemFilter(kind="task", scenario="coding", split="eval"),
        ItemFilter(scenario="review"),
        ItemFilter(kind="record", origin="coding"),
        ItemFilter(kind="record", request_type="report"),
        ItemFilter(kind="record", scenario="coding", origin="coding", request_type="inference"),
        ItemFilter(group=("set_id", "a")),
        ItemFilter(kind="trajectory", group=("set_id", None)),
        ItemFilter(benchmark="full"),
        ItemFilter(benchmark="full", scenario="coding", split="eval"),
        ItemFilter(trajectory_set="week-1"),
        ItemFilter(trajectory_set="week-2", scenario="coding"),
        ItemFilter(id_prefix="coding/"),
        ItemFilter(id_prefix="t", group=("set_id", "a")),
        ItemFilter(scenario="unused"),
    ]
    for item_filter in filters:
        for after in (0, store.read("acme", "sort").sequence):
            paged: list[str] = []
            cursor = after
            while page := store.query("acme", item_filter, after=cursor, limit=2, content=False):
                paged.extend(item.item_id for item in page)
                cursor = page[-1].sequence
            assert len(paged) == len(set(paged)), item_filter
            assert store.count("acme", item_filter, after=after) == len(paged), (item_filter, after, paged)
            if after == 0:
                assert store.last_sequence("acme", item_filter) == cursor, item_filter
    evaluated = store.query("acme", ItemFilter(scenario="coding", split="eval"))
    assert [item.item_id for item in evaluated] == ["add", "sort", "plain"]
    trained = store.query("acme", ItemFilter(scenario="coding", split="train"), content=False)
    assert {"add", "sort", "t1", "t2"} <= {item.item_id for item in trained}
    assert store.count("globex", ItemFilter(scenario="coding")) == 1


def test_a_query_before_a_sequence_pages_backward_newest_first(store):
    store.create("acme", [trajectory(f"t{n}", trajectory_sets=["a"] if n != 3 else []) for n in range(1, 6)])
    sequence = {item.item_id: item.sequence for item in store.query("acme", ItemFilter())}
    # The trajectory before t4 in the set a is t2: t3 is in no set.
    assert [
        item.item_id for item in store.query("acme", ItemFilter(trajectory_set="a"), before=sequence["t4"], limit=1)
    ] == ["t2"]
    assert [item.item_id for item in store.query("acme", ItemFilter(), before=sequence["t5"])] == [
        "t4",
        "t3",
        "t2",
        "t1",
    ]
    assert [
        item.item_id for item in store.query("acme", ItemFilter(), after=sequence["t1"], before=sequence["t4"])
    ] == ["t3", "t2"]
    assert store.query("acme", ItemFilter(), before=sequence["t1"]) == ()
    # A scenario's items page backward too: t2 and t4 are the ones that coding uses.
    store.update("acme", ["t2", "t4"], {"scenarios": {"coding": "train"}})
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"), before=sequence["t5"])] == [
        "t4",
        "t2",
    ]
    assert [
        item.item_id for item in store.query("acme", ItemFilter(scenario="coding"), before=sequence["t4"], limit=1)
    ] == ["t2"]
    for before in (0, -1, True, "2"):
        with pytest.raises(ValueError, match="before"):
            store.query("acme", ItemFilter(), before=before)


def test_prefix_queries_and_counts_match_literal_string_prefixes(store):
    # Include SQL wildcards, the gap between Unicode scalar ranges, and prefixes with no finite upper bound.
    prefixes = ("e1:", "e1_", "e1%", "a\ud7ff", "a\U0010ffff\U0010ffff", "\U0010ffff")
    ids = ["e1", "E1:0", "e1;", "e10", "a\ue000", "b"]
    ids.extend(prefix + tail for prefix in prefixes for tail in ("", "é", "\U0010ffff"))
    store.create("acme", [trajectory(item_id) for item_id in ids])
    store.create("other", [trajectory("e1:other")])

    for prefix in (*prefixes, "e1", "absent"):
        expected = [item_id for item_id in ids if item_id.startswith(prefix)]
        query = ItemFilter(id_prefix=prefix)
        assert [item.item_id for item in store.query("acme", query)] == expected, prefix
        assert store.count("acme", query) == len(expected), prefix


def test_record_items_that_share_messages_read_back_exactly(store):
    items = calls(1, 2, 3)
    store.create("acme", items)
    assert [canonical_json(item.content) for item in store.query("acme", ItemFilter())] == [
        canonical_json(item.content) for item in items
    ]
    assert [item.content for item in store.query("acme", ItemFilter(kind="record"))] == [
        item.content for item in items
    ]
    assert store.read("acme", "coding/call-2").content == items[1].content
    assert store.delete("acme", "coding/call-2")
    assert [item.content for item in store.query("acme", ItemFilter())] == [items[0].content, items[2].content]
    store.create("acme", [items[1]])
    assert store.read("acme", "coding/call-2").content == items[1].content


def test_record_links_place_each_call_in_its_trajectory_and_skip_deleted_ancestors(store):
    retry = conversation("retry-2", 2, scenario="coding")
    review = conversation("call-3", 3, scenario="review")
    report = AgentRecord.create(
        scenario="coding",
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": ["call-3"]},
        agent_record_id="report-1",
        references=("call-3",),
    )
    store.create("acme", [*calls(1, 2, 3), record_item(retry), record_item(review), record_item(report)])
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2, 3)}
    ids = [
        "coding/call-1",
        "coding/call-2",
        "coding/call-3",
        "coding/retry-2",
        "review/call-3",
        "coding/report-1",
        "x",
    ]
    links = store.record_links("acme", ids)
    # A retry has its parent's entries; another scenario starts its own tree; a report and an unknown ID have none.
    assert links == {
        "coding/call-1": RecordLink(None, entries[1]),
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
        "coding/call-3": RecordLink("coding/call-2", entries[3]),
        "coding/retry-2": RecordLink("coding/call-2", entries[2]),
        "review/call-3": RecordLink(None, entries[3]),
    }
    path = ["coding/call-1", "coding/call-2", "coding/retry-2"]
    assert trajectory_calls([(item_id, links[item_id].entry_count) for item_id in path]) == (
        "coding/call-1",
        "coding/retry-2",
    )
    assert store.record_links("globex", ids) == {}
    # A deleted ancestor is skipped: the link names the nearest ancestor whose item is stored.
    assert store.delete("acme", "coding/call-2")
    assert store.record_links("acme", ["coding/call-3", "coding/retry-2", "coding/call-2"]) == {
        "coding/call-3": RecordLink("coding/call-1", entries[3]),
        "coding/retry-2": RecordLink("coding/call-1", entries[2]),
    }
    # A restored ancestor is linked again.
    store.deleted_items.restore("acme", ["coding/call-2"])
    assert store.record_links("acme", ["coding/call-3", "coding/call-2"]) == {
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
        "coding/call-3": RecordLink("coding/call-2", entries[3]),
    }


def linked_conversations() -> list[AgentRecord]:
    """Calls of the scenario ``coding`` in every shape that linking decides: one conversation of four calls, a retry of
    its second call, a branch from its second call, a second conversation that opens with the same messages, and a
    conversation with other tools."""
    retry = conversation("retry-2", 2, scenario="coding")
    branch = conversation("branch-3", 3, scenario="coding")
    branch.payload["messages"][-1] = {"role": "assistant", "content": "another answer"}
    again = conversation("again-1", 1, scenario="coding")
    tools = conversation("tools-2", 2, scenario="coding", tools=("search",))
    first = [conversation(f"call-{count}", count, scenario="coding") for count in (1, 2)]
    later = [conversation(f"call-{count}", count, scenario="coding") for count in (3, 4)]
    return [*first, retry, *later, branch, again, tools]


@pytest.mark.parametrize("deleted", [(), ("call-2",), ("call-1", "retry-2")])
def test_a_stores_links_give_the_trajectories_that_the_calls_content_gives(store, deleted):
    """The links that a store makes when it writes the records (``record_links``) link each call as the content of the
    calls does (``TrajectoryIndex`` by content), so a reader of the links reads the same trajectories. After retention
    deletes calls, the links skip them, as the content of the calls that a reader still reads does."""
    records = linked_conversations()
    store.create("acme", [record_item(record) for record in records])
    for record_id in deleted:
        assert store.delete("acme", f"coding/{record_id}")
    kept = [record for record in records if record.agent_record_id not in deleted]
    links = item_records(store, "coding", "acme").links("coding", [record.agent_record_id for record in kept])
    by_content, by_link = TrajectoryIndex(), TrajectoryIndex()
    for record in kept:
        by_content.add(record)
        by_link.add(record, link=links[record.agent_record_id])
    for record in kept:
        record_id = record.agent_record_id
        assert by_link.trajectory(record_id) == by_content.trajectory(record_id), record_id
        assert by_link.is_end(record_id) == by_content.is_end(record_id), record_id
        assert by_link.next_call(record_id) == by_content.next_call(record_id), record_id


def following(record: AgentRecord, parent: str) -> AgentRecord:
    """``record`` with the receipt that its ``x-reef-parent`` header named (``metadata.parent``)."""
    return replace(record, payload={**record.payload, "metadata": {"parent": parent}})


@pytest.mark.parametrize(
    ("named", "linked"),
    [
        (None, "coding/same-1"),
        ("first-1", "coding/first-1"),
        ("other-1", "coding/same-1"),
        ("unknown", "coding/same-1"),
    ],
)
def test_a_call_that_names_the_call_it_follows_is_linked_to_it_when_its_content_continues_it(store, named, linked):
    """Two calls with the same messages, as two users who open alike: by content, the newest is the parent. A call
    that names one (``x-reef-parent``) is linked to that one. A named call whose messages the call does not continue,
    or that does not exist, changes nothing."""
    first, same = conversation("first-1", 1, scenario="coding"), conversation("same-1", 1, scenario="coding")
    other = conversation("other-1", 1, scenario="coding", tools=("search",))
    second = conversation("second-2", 2, scenario="coding")
    if named is not None:
        second = following(second, named)
    store.create("acme", [record_item(record) for record in (first, same, other, second)])
    assert store.record_links("acme", ["coding/second-2"])["coding/second-2"].parent == linked


def long_conversation(
    record_id: str, message_count: int, parent: str | None = None, *, scenario: str = "coding"
) -> AgentRecord:
    """A call of ``scenario`` whose request is the first ``message_count`` messages of one long conversation."""
    messages = [
        {"role": "assistant" if index % 2 else "user", "content": f"message {index}"} for index in range(message_count)
    ]
    record = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"model": "m", "messages": messages, "response": {}},
        agent_record_id=record_id,
    )
    return record if parent is None else following(record, parent)


def test_a_call_finds_its_parent_however_many_messages_it_adds(store):
    """The longest prefixes are looked up first. A parent that is further back is found too, by content and by name."""
    far = PROBED_PREFIXES + 5
    store.create("acme", [record_item(long_conversation(f"call-{count}", count)) for count in (2, 10)])
    store.create("acme", [record_item(long_conversation("far", 10 + far))])
    store.create("acme", [record_item(long_conversation("next", 12 + far))])
    store.create("acme", [record_item(long_conversation("named", 12 + far, parent="call-2"))])
    links = store.record_links("acme", ["coding/far", "coding/next", "coding/named"])
    assert {item_id: link.parent for item_id, link in links.items()} == {
        "coding/far": "coding/call-10",
        "coding/next": "coding/far",
        "coding/named": "coding/call-2",
    }


@pytest.mark.parametrize(("again", "newer"), [(1, False), (3, True)])
def test_a_call_that_names_an_id_of_two_stored_calls_links_to_the_first_of_them(store, again, newer):
    """A record that is written again under the ID of a purged one gives its ID to two nodes, while a child keeps the
    old node. A call that names the ID links to the first of the two in the order of ``best_parent``: the shorter
    request, then the earlier arrival. The other calls that the store holds do not change that."""
    first = [record_item(long_conversation(name, count)) for name, count in (("named", 1), ("child", 2))]
    old, _ = store.create("acme", first)
    store.delete("acme", "coding/named")
    store.deleted_items.purge("acme", "coding/named")
    if newer:
        # A newer call with the request of the old node: the old node is not the newest with its request.
        store.create("acme", [record_item(long_conversation("same", 1))])
    store.create("acme", [record_item(long_conversation("named", again))])
    store.create("acme", [record_item(long_conversation("last", 4, parent="named"))])
    nodes = store.nodes_table
    with store.transaction() as connection:
        parent = connection.scalar(select(nodes.c.parent_sequence).where(nodes.c.agent_record_id == "coding/last"))
    assert parent == old.sequence


def test_the_lookup_of_a_parent_does_not_grow_with_the_conversation(store):
    """A create at two lengths of a conversation runs the same statements with the same number of parameters."""
    statements: list[tuple[str, int]] = []

    def keep(connection, cursor, statement, parameters, context, executemany):
        statements.append((statement, len(parameters)))

    ran = []
    for message_count in (40, 400):
        store.create("acme", [record_item(long_conversation(f"before-{message_count}", message_count))])
        item = record_item(long_conversation(f"after-{message_count}", message_count + 2))
        statements.clear()
        sqlalchemy.event.listen(store.engine, "after_cursor_execute", keep)
        try:
            store.create("acme", [item])
        finally:
            sqlalchemy.event.remove(store.engine, "after_cursor_execute", keep)
        ran.append(list(statements))
    assert ran[0] == ran[1]


def repeated_conversations(seed: int) -> list[AgentRecord]:
    """Calls of ``coding`` that repeat a few requests: each continues, retries or branches off an earlier call, some
    with a reply of two messages, a resent reply that is not the newest, or the name of the call that they follow."""
    chosen = random.Random(seed)
    records: list[AgentRecord] = []
    for number in range(60):
        messages: list[dict[str, object]] = [{"role": "user", "content": f"task {chosen.randrange(2)}"}]
        payload: dict[str, object] = {"model": "m"}
        if records and chosen.random() < 0.7:
            earlier = chosen.choice(records)
            messages = [*earlier.payload["input"]]
            if chosen.random() < 0.8:
                resent = earlier.payload["response"]["output"]
                messages += resent if chosen.random() < 0.8 else [{"role": "assistant", "content": "rewritten"}]
                messages += [{"role": "user", "content": "go on"}] * chosen.randrange(3)
            if chosen.random() < 0.3:
                payload["metadata"] = {"parent": chosen.choice(records).agent_record_id}
        output = [
            {"type": "message", "role": "assistant", "content": f"answer {chosen.randrange(3)}"}
            for _ in range(chosen.randrange(1, 3))
        ]
        records.append(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={**payload, "input": messages, "response": {"output": output}},
                agent_record_id=f"r{number}",
            )
        )
    return records


@pytest.mark.parametrize("batch_size", [1, 7])
@pytest.mark.parametrize("seed", range(6))
def test_repeated_requests_link_as_the_content_of_the_calls_does(store, seed, batch_size):
    """A store reads only the candidates that can win. The parent is the one that ``best_parent`` takes among all."""
    records = repeated_conversations(seed)
    index = TrajectoryIndex()
    for record in records:
        index.add(record, named_parent=declared_parent(record.payload))
    for batch in batched(records, batch_size):
        store.create("acme", [record_item(record) for record in batch])
    links = store.record_links("acme", [f"coding/{record.agent_record_id}" for record in records])
    parents = {item_id.removeprefix("coding/"): link.parent for item_id, link in links.items()}
    assert parents == {
        record_id: None if call.parent is None else f"coding/{call.parent}" for record_id, call in index.calls.items()
    }
    assert [store.read("acme", f"coding/{record.agent_record_id}").content for record in records] == [
        record_item(record).content for record in records
    ]


def test_a_request_that_was_sent_often_reads_as_few_candidates_as_one_that_was_sent_once(store, monkeypatch):
    read: list[int] = []
    candidates = TrajectoryNodes.candidates

    def counted(self, connection, new_nodes):
        found = candidates(self, connection, new_nodes)
        read.append(sum(map(len, found.values())))
        return found

    monkeypatch.setattr(TrajectoryNodes, "candidates", counted)
    for repeats in (1, 40):
        store.create("acme", [record_item(long_conversation(f"first-{repeats}-{n}", 3)) for n in range(repeats)])
        store.create("acme", [record_item(long_conversation(f"next-{repeats}", 5))])
    # The last call also finds the call that sent its request before.
    assert (read[1], read[3]) == (1, 2)


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": []},
        {
            "messages": [{"role": "user", "content": 'é \n " \u2028 \x00 😀'}],
            "é": 1e16,
            "a": [1e-7, None, True, 2**70],
        },
        {"messages": [{"role": "user", "content": "x"}, "no message", 3], "metadata": {"b": 1, "a": 2}},
        {
            "messages": [{"content": [{"type": "text", "text": "x", "cache_control": {}}], "role": "user"}],
            "system": "s",
        },
        {"input": [{"role": "user", "content": "x"}], "instructions": "i", "tools": [{"name": "t"}]},
        {"input": "no list"},
        {"messages": [{"role": "user", "content": {1: "x"}}]},
        # A message without an ATIF form: the digest needs only its JSON.
        {"messages": [{"role": "assistant", "tool_calls": [{"id": "c", "function": "f"}]}]},
    ],
)
def test_the_digest_of_a_record_is_the_digest_of_its_json(payload):
    """The kept encodings of the messages change the work of a digest, not the digest."""
    content = {"agent_record_id": "r", "request_type": "inference", "payload": payload, "created_at": 1.0}
    values = RecentRequestValues()
    digests = {record_digest(content, values) for _ in range(2)}
    assert digests == {json_digest({key: value for key, value in content.items() if key != "created_at"})}


@pytest.mark.parametrize(
    "content",
    [
        {"payload": MappingProxyType({"messages": [{"role": "user", "content": "x"}]})},
        {"payload": {"messages": [{"role": "user", "content": "x"}]}, 1: "a key that is no string"},
    ],
)
def test_a_record_that_json_refuses_or_rewrites_has_the_outcome_of_its_json(content):
    """``canonical_json`` refuses a mapping that is no ``dict`` and writes a key that is no string as a string. A
    digest from kept encodings gives the same outcome."""
    try:
        expected: str | type[TypeError] = json_digest(content)
    except TypeError:
        expected = TypeError
    for values in (None, RecentRequestValues()):
        if expected is TypeError:
            with pytest.raises(TypeError):
                record_digest(content, values)
        else:
            assert record_digest(content, values) == expected


def test_the_digest_of_a_longer_conversation_encodes_only_its_new_messages(monkeypatch):
    """A call resends its conversation. The digest of the next call encodes the messages that the call adds, and not
    again the messages that the store kept, however long the conversation is."""
    encoded: list[str] = []

    def counted(value):
        encoded.append(canonical_json(value))
        return encoded[-1]

    monkeypatch.setattr("reef.core.trajectory.index.canonical_json", counted)
    monkeypatch.setattr("reef.storage.data.item_kinds.canonical_json", counted)
    counts = []
    for message_count in (40, 400):
        values = RecentRequestValues()
        record_digest(record_item(long_conversation("before", message_count)).content, values)
        encoded.clear()
        record_digest(record_item(long_conversation("after", message_count + 2)).content, values)
        assert not any('"message 0"' in text for text in encoded)
        assert any(f'"message {message_count + 1}"' in text for text in encoded)
        counts.append(len(encoded))
    assert counts[0] == counts[1]


def test_writes_of_one_scenario_wait_and_writes_of_another_do_not(postgres_config, tmp_path):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        new = {"kind": "trajectory", "scenarios": {"s1": "train"}}
        with ThreadPoolExecutor(2) as pool, store.transaction() as holder:
            store.lock_scenarios(holder, "acme", ["s1"])
            waits = pool.submit(store.create, "acme", [NewItem("a", ATIF, new)])
            other = {**new, "scenarios": {"s2": "train"}}
            assert pool.submit(store.create, "acme", [NewItem("b", ATIF, other)]).result(timeout=60)
            assert pool.submit(store.create, "globex", [NewItem("c", ATIF, new)]).result(timeout=60)
            with pytest.raises(FutureTimeoutError):
                waits.result(timeout=0.5)
        assert waits.result(timeout=60)


def test_evaluation_calls_of_one_scenario_do_not_wait_for_each_other(postgres_config, tmp_path):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        first, second = (item for _, item in (evaluation_call(1, 1, 0), evaluation_call(2, 1, 1)))
        with ThreadPoolExecutor(1) as pool, store.transaction() as holder:
            # Another process writes evaluation calls of the scenario.
            store.lock_scenarios(holder, "acme", [], shared=["coding"])
            assert pool.submit(store.create, "acme", [first]).result(timeout=60)
            # A call of another run locks the scenario shared too.
            assert pool.submit(store.create, "acme", [run_call(1, "s1", 0)]).result(timeout=60)
            own = pool.submit(store.create, "acme", calls(1))
            with pytest.raises(FutureTimeoutError):
                own.result(timeout=0.5)
        assert own.result(timeout=60), "a write of the scenario's own records waits for the shared lock"
        with ThreadPoolExecutor(1) as pool, store.transaction() as holder:
            # A release of the scenario's nodes, or the end of its generation, locks it alone.
            store.lock_scenarios(holder, "acme", ["coding"])
            waits = pool.submit(store.create, "acme", [second])
            with pytest.raises(FutureTimeoutError):
                waits.result(timeout=0.5)
        assert waits.result(timeout=60)
        assert store.record_links("acme", [first.item_id, second.item_id])[second.item_id].parent == first.item_id


def test_creates_that_wait_for_one_scenario_share_a_transaction(postgres_config, tmp_path):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        new = {"kind": "trajectory", "scenarios": {"s1": "train"}}
        inserts = []

        def listener(conn, cursor, statement, *_):
            if statement.startswith("INSERT INTO") and "data_item " in statement:
                inserts.append(statement)

        def until(waiting_count):
            deadline = time.monotonic() + 60
            while len(store.item_writes.waiting.get(("acme", frozenset({"s1"})), [None])) != waiting_count:
                assert time.monotonic() < deadline
                time.sleep(0.01)

        def held(*item_ids):
            # The first create takes itself from the queue and waits for the lock; the others queue behind it.
            with ThreadPoolExecutor(len(item_ids)) as pool, store.transaction() as holder:
                store.lock_scenarios(holder, "acme", ["s1"])
                futures = [pool.submit(store.create, "acme", [NewItem(item_ids[0], ATIF, new)])]
                until(0)
                for item_id in item_ids[1:]:
                    content = {**ATIF, "agent": {"name": "other"}} if item_id == "a" else ATIF
                    futures.append(pool.submit(store.create, "acme", [NewItem(item_id, content, new)]))
                until(len(item_ids) - 1)
            return futures

        sqlalchemy.event.listen(store.engine, "before_cursor_execute", listener)
        futures = held("a", "b", "c", "d")
        assert [future.result(timeout=60)[0].item_id for future in futures] == ["a", "b", "c", "d"]
        assert len(inserts) == 2
        # A conflict in the shared transaction refuses only its own create.
        futures = held("e", "f", "a", "g")
        assert [future.exception(timeout=60) is None for future in futures] == [True, True, False, True]
        assert isinstance(futures[2].exception(), ItemConflictError)
        assert {item.item_id for item in store.query("acme", ItemFilter())} == set("abcdefg")
        # Two creates of one ID in one transaction: only the first stores it.
        futures = held("h", "i", "i")
        assert sorted(future.result(timeout=60)[0].inserted for future in futures[1:]) == [False, True]
        assert not store.item_writes.waiting


def test_removing_a_scenario_drops_all_its_uses_and_keeps_the_items(store):
    (made,) = calls(1)
    store.create("acme", [made, trajectory("t1", scenarios={"coding": "train", "review": "train"})])
    store.update("acme", [made.item_id], {"scenarios": {"review": "train"}})
    with pytest.raises(ValueError, match="stays in 'coding'"):
        store.update("acme", [made.item_id], {"scenarios": {"coding": None}})

    assert store.delete_scenario("acme", "coding") == 2
    assert store.query("acme", ItemFilter(scenario="coding")) == ()
    assert store.uses.page("acme", "coding", kinds=("record", "trajectory")) == ()
    assert [(item.item_id, dict(item.scenarios)) for item in store.query("acme", ItemFilter())] == [
        (made.item_id, {"review": "train"}),
        ("t1", {"review": "train"}),
    ]
    assert tuple(store.uses.record_watermarks("acme")) == ("review",)
    assert store.delete_scenario("acme", "coding") == 0
    assert store.delete_scenario("globex", "review") == 0


def test_a_deleted_item_leaves_every_read_until_a_restore_brings_it_back(store):
    store.create("acme", [trajectory("t0")])
    (kept,) = store.create(
        "acme", [trajectory("t1", "one", trajectory_sets=["week-1"], scenarios={"coding": "train"})]
    )
    store.holds.hold("acme", "review", "trajectory_set", "week-1", "train")
    last_use = last_use_sequence(store, "coding")
    started = time.time()

    assert store.delete("acme", "t1") is True
    assert store.read("acme", "t1") is None
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t0"]
    assert store.sets("acme", "trajectory_set") == ()
    assert uses_of(store, "coding", kind="trajectory") == uses_of(store, "review", kind="trajectory") == []
    assert store.delete("acme", "t1") is False
    (deleted,) = store.deleted_items.page("acme")
    assert deleted.item == replace(kept, inserted=False)
    assert started <= deleted.deleted_at <= time.time()
    assert store.deleted_items.read("acme", ["t1", "t0", "t1"]) == (deleted,)
    assert store.deleted_items.page("globex") == ()

    (restored,) = store.deleted_items.restore("acme", ["t1"])
    assert restored == replace(kept, inserted=False)
    assert store.read("acme", "t1").content["steps"][0]["message"] == "one"
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t0", "t1"]
    assert [group.name for group in store.sets("acme", "trajectory_set")] == ["week-1"]
    # Each use comes back with a new sequence, so a trainer reads the item again.
    assert uses_of(store, "coding", after=last_use, kind="trajectory") == [("t1", "train", None)]
    assert uses_of(store, "review", kind="trajectory") == [("t1", "train", "week-1")]
    assert store.deleted_items.page("acme") == ()


def test_a_delete_of_several_items_is_all_or_none_and_a_restore_brings_them_back(store):
    kept = store.create(
        "acme",
        [
            trajectory("t1", "one", trajectory_sets=["week-1"], scenarios={"coding": "train"}),
            trajectory("t2", "two", trajectory_sets=["week-1"]),
            trajectory("t3", "three"),
        ],
    )
    store.holds.hold("acme", "review", "trajectory_set", "week-1", "train")
    with pytest.raises(ItemNotFoundError, match="'gone'"):
        store.delete_many("acme", ["t1", "gone"])
    with pytest.raises(ItemNotFoundError):
        store.delete_many("globex", ["t1"])
    assert store.deleted_items.page("acme") == ()

    deleted = store.delete_many("acme", ["t2", "t1", "t2"])
    assert deleted == (replace(kept[1], inserted=False), replace(kept[0], inserted=False))
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t3"]
    assert store.sets("acme", "trajectory_set") == ()
    assert uses_of(store, "coding", kind="trajectory") == uses_of(store, "review", kind="trajectory") == []
    assert [found.item.item_id for found in store.deleted_items.page("acme")] == ["t2", "t1"]

    store.deleted_items.restore("acme", ["t1", "t2"])
    assert store.read("acme", "t1").content["steps"][0]["message"] == "one"
    assert uses_of(store, "coding", kind="trajectory") == [("t1", "train", None)]
    assert sorted(uses_of(store, "review", kind="trajectory")) == [
        ("t1", "train", "week-1"),
        ("t2", "train", "week-1"),
    ]


def test_a_delete_of_more_items_than_one_statement_takes_deletes_each(store):
    ids = [f"t{index}" for index in range(IN_LIST_SIZE + 1)]
    store.create("acme", [trajectory(item_id) for item_id in ids])
    assert len(store.delete_many("acme", ids)) == len(ids)
    assert store.query("acme", ItemFilter()) == ()
    assert len(store.deleted_items.read("acme", ids)) == len(ids)


def test_a_restore_is_all_or_none_and_refuses_an_id_without_a_deleted_item_or_with_a_stored_item(store):
    store.create("acme", [trajectory("t1", "one"), trajectory("t2", "two")])
    store.delete("acme", "t1")
    store.delete("acme", "t2")
    with pytest.raises(ItemNotFoundError, match="no deleted item 'gone'"):
        store.deleted_items.restore("acme", ["t1", "gone"])
    with pytest.raises(ItemNotFoundError):
        store.deleted_items.restore("globex", ["t1"])
    # A create can use the ID of a deleted item, and the deleted item cannot come back then.
    store.create("acme", [trajectory("t2", "new")])
    with pytest.raises(ItemConflictError, match="'t2'"):
        store.deleted_items.restore("acme", ["t1", "t2"])
    assert store.read("acme", "t1") is None
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme")] == ["t2", "t1"]
    # A second delete of an ID keeps only the newer deleted item.
    store.delete("acme", "t2")
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme")] == ["t2", "t1"]
    store.deleted_items.restore("acme", ["t2"])
    assert store.read("acme", "t2").content["steps"][0]["message"] == "new"


def test_deleted_items_page_newest_first_by_kind(store):
    (made,) = calls(1)
    store.create("acme", [trajectory("t1"), made, trajectory("t2"), trajectory("t3")])
    for item_id in ("t2", made.item_id, "t1", "t3"):
        store.delete("acme", item_id)
    listed = store.deleted_items.page("acme")
    assert [deleted.item.item_id for deleted in listed] == ["t3", "t2", made.item_id, "t1"]
    assert all(isinstance(deleted, DeletedItem) and deleted.item.content is None for deleted in listed)
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme", kind="record")] == [made.item_id]
    page = store.deleted_items.page("acme", kind="trajectory", limit=2)
    assert [deleted.item.item_id for deleted in page] == ["t3", "t2"]
    after = store.deleted_items.page("acme", kind="trajectory", before=page[-1].item.sequence)
    assert [deleted.item.item_id for deleted in after] == ["t1"]
    for arguments in ({"kind": "note"}, {"before": 0}, {"limit": 0}, {"limit": 1001}):
        with pytest.raises(ValueError):
            store.deleted_items.page("acme", **arguments)


def test_maintain_deletes_the_files_of_a_purged_task(store, tmp_path, monkeypatch):
    """A purged task's files go with it, once no live or deleted item names the digest."""
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    task = tmp_path / "fix-bug"
    task.mkdir()
    (task / "instruction.md").write_text("Fix the bug.\n")
    (item,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
    assert store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")
    store.delete("acme", "fix-bug")
    # A deleted item can come back, so its files stay until the purge.
    store.maintain()
    assert store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")
    assert store.deleted_items.purge("acme", "fix-bug")
    store.maintain()
    assert not store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")


def test_maintain_keeps_the_files_of_a_digest_a_live_item_still_uses(store, tmp_path, monkeypatch):
    """A deleted item and a live item with the same ID and files share one digest; purging the deleted one
    keeps the files for the live item."""
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    task = tmp_path / "fix-bug"
    task.mkdir()
    (task / "instruction.md").write_text("Fix the bug.\n")
    (first,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
    store.delete("acme", "fix-bug")
    (second,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
    assert second.digest == first.digest
    assert store.deleted_items.purge("acme", "fix-bug")
    store.maintain()
    assert store.task_files.contains(task_partition("acme"), second.digest, "fix-bug")
    assert store.task_path(store.read("acme", "fix-bug")).is_dir()


def test_maintain_deletes_the_files_of_a_replaced_task(store, tmp_path, monkeypatch):
    """A replacement leaves the old digest unused; maintain removes it, and keeps the new one."""
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    first = tmp_path / "fix-bug"
    first.mkdir()
    (first / "instruction.md").write_text("Fix the bug.\n")
    (item,) = store.create("acme", [NewItem("fix-bug", first, {"kind": "task"})])
    second = tmp_path / "other" / "fix-bug"
    second.mkdir(parents=True)
    (second / "instruction.md").write_text("Fix the bug, properly.\n")
    replaced = store.replace_task("acme", "fix-bug", second)
    assert replaced.digest != item.digest
    store.maintain()
    assert not store.task_files.contains(task_partition("acme"), item.digest, "fix-bug")
    assert store.task_files.contains(task_partition("acme"), replaced.digest, "fix-bug")


def test_a_purge_ends_a_deleted_item_and_maintain_purges_the_old_ones(store, monkeypatch):
    store.create("acme", [trajectory("t1"), trajectory("t2"), trajectory("t3")])
    for item_id in ("t1", "t2", "t3"):
        store.delete("acme", item_id)
    assert store.deleted_items.purge("acme", "t1") is True
    assert store.deleted_items.purge("acme", "t1") is False
    assert store.deleted_items.purge("globex", "t2") is False
    with pytest.raises(ItemNotFoundError):
        store.deleted_items.restore("acme", ["t1"])
    assert store.deleted_items.purge_before(time.time() - 3600) == 0
    store.maintain()
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme")] == ["t3", "t2"]
    monkeypatch.setattr(data_module, "DELETED_ITEM_TTL_SECONDS", -1.0)
    store.maintain()
    assert store.deleted_items.page("acme") == ()


@pytest.mark.parametrize("scenario", ["coding", "数学"])
def test_the_archive_of_a_scenario_removes_it_from_deleted_items(store, scenario):
    store.create("acme", [trajectory("t1", scenarios={scenario: "train", "review": "train"})])
    store.delete("acme", "t1")
    assert store.delete_scenario("acme", scenario) == 0
    (deleted,) = store.deleted_items.page("acme")
    assert deleted.item.scenarios == {"review": "train"}
    store.deleted_items.restore("acme", ["t1"])
    assert uses_of(store, scenario, kind="trajectory") == []
    assert uses_of(store, "review", kind="trajectory") == [("t1", "train", None)]


def test_a_deleted_item_is_checked_at_construction():
    item = StoredItem(1, "acme", "t1", {"kind": "trajectory"}, "d" * 64)
    assert DeletedItem(item, 2.5).deleted_at == 2.5
    for deleted_at in (True, "1", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="deleted_at"):
            DeletedItem(item, deleted_at)
    with pytest.raises(ValueError, match="without its content"):
        DeletedItem(replace(item, content={}), 1.0)


def test_a_write_of_an_ended_generation_stores_nothing(store):
    generation = store.scenario_generation("acme", "coding")
    assert store.scenario_generation("acme", "coding") == generation
    assert store.scenario_generation("globex", "coding") != generation
    first, second = calls(1, 2)
    assert store.create("acme", [first], generation=generation)[0].inserted
    with pytest.raises(ScenarioArchivedError, match="no longer current"):
        store.create("acme", [second], generation="other")

    store.delete_scenario("acme", "coding")
    with pytest.raises(ScenarioArchivedError):
        store.create("acme", [second], generation=generation)
    assert store.read("acme", second.item_id) is None
    renewed = store.scenario_generation("acme", "coding")
    assert renewed != generation
    assert store.create("acme", [second], generation=renewed)[0].inserted

    review = record_item(conversation("other", 1, scenario="review"))
    for items in ([trajectory("t1")], [first, review]):
        with pytest.raises(ValueError, match="one origin scenario"):
            store.create("acme", items, generation=renewed)


def test_pruning_deletes_the_oldest_record_items_and_counts_the_loss(store):
    reports = [
        record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.REPORT,
                payload={"score": 1.0},
                agent_record_id=f"r{index}",
                created_at=1.0,
            )
        )
        for index in range(3)
    ]
    created = [store.create(owner, [item])[0] for owner, item in zip(("acme", "globex", "acme"), reports, strict=True)]
    store.create("acme", [trajectory("t1")])
    size = len(canonical_json(reports[0].content))
    assert store.record_retention.prune(3 * size) == 0
    assert store.record_retention.prune(2 * size) == 1
    assert store.read("acme", "coding/r0") is None
    assert store.record_retention.loss("acme", "coding") == RecordLoss(
        1, size, created[0].sequence, created[0].sequence
    )
    assert store.record_retention.loss("globex", "coding") == RecordLoss()

    store.create("acme", calls(1, 2, 3))
    assert store.record_retention.prune(0) == 5
    assert store.query("acme", ItemFilter(kind="record")) == () and store.query("globex", ItemFilter()) == ()
    assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t1"]
    assert store.record_retention.loss("acme", "coding").record_count == 5
    assert node_counts(store)[0] == 0


def test_the_record_watermarks_are_the_last_record_sequence_of_each_scenario(store):
    assert store.uses.record_watermarks("acme") == {}
    first, second = store.create("acme", calls(1, 2))
    store.create("acme", [NewItem("t", ATIF, {"kind": "trajectory", "scenarios": {"coding": "train"}})])
    assert store.uses.record_watermarks("acme") == {"coding": second.sequence}
    # A new use of an older item moves no watermark past the item: ``query`` pages by item sequence.
    store.update("acme", ["coding/call-1"], {"scenarios": {"reader": "train"}})
    watermarks = store.uses.record_watermarks("acme")
    assert watermarks == {"coding": second.sequence, "reader": first.sequence}
    assert watermarks == {
        scenario: store.last_sequence("acme", ItemFilter(kind="record", scenario=scenario)) for scenario in watermarks
    }
    assert store.query("acme", ItemFilter(kind="record", scenario="reader"), after=watermarks["reader"]) == ()
    assert store.uses.record_watermarks("globex") == {}


# Fixes: a4518b4ce
@settings(max_examples=3, deadline=None)
@given(st.integers(601, 740), st.integers(100, 220))
@example(610, 180)
def test_one_call_takes_more_items_than_one_statement_has_variables(number, rollouts_count) -> None:
    """Bound parameters count once per ID in a lookup and once per column of every row in an insert."""
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        task_files = LocalTaskFileStore(tmp_path / "task-files")
        with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files)) as store:
            # The lower bound keeps the test short. A list of 500 IDs fits in a statement, and 500 rows do not.
            for read_only in (False, True):
                with store.transaction(read_only=read_only) as connection:
                    connection.connection.driver_connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 600)
            ids = [f"t{index:04d}" for index in range(number)]
            created = store.create("acme", [trajectory(item_id) for item_id in ids])
            assert [item.item_id for item in created] == ids
            assert [item.sequence for item in created] == sorted(item.sequence for item in created)
            assert [item.item_id for item in store.read_many("acme", ids)] == ids
            patch = {"scenarios": {"math": "train"}, "trajectory_sets": ["large"]}
            assert len(store.update("acme", ids, patch)) == len(ids)
            assert [(found.name, found.item_count) for found in store.sets("acme", "trajectory_set")] == [
                ("large", number)
            ]
            # The totals of a call take several variables for each rollout.
            store.create("acme", [rollout_call(index, 1, 0) for index in range(rollouts_count)])
            rollouts = [(index, 0) for index in range(number)]
            assert len(store.call_totals.read("acme", "coding", "e1", rollouts)) == rollouts_count


def test_one_create_takes_calls_of_more_scenarios_than_one_statement_has_variables(tmp_path):
    """The lookup of the parents sends the scenarios of one create in bounded lists, also for the calls that do not
    resend the reply of the call before them."""
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files)) as store:
        for read_only in (False, True):
            with store.transaction(read_only=read_only) as connection:
                connection.connection.driver_connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 600)
        scenarios = [f"s{index:04d}" for index in range(610)]
        for name, count in (("first", 1), ("next", 3)):
            calls_of_all = [long_conversation(name, count, scenario=scenario) for scenario in scenarios]
            store.create("acme", [record_item(record) for record in calls_of_all])
        links = store.record_links("acme", [f"{scenario}/next" for scenario in scenarios])
        assert [links[f"{scenario}/next"].parent for scenario in scenarios] == [
            f"{scenario}/first" for scenario in scenarios
        ]


def test_the_lookup_of_resent_replies_grows_with_the_number_of_calls(tmp_path):
    """Each call resends a reply of its scenario that is not the newest. The statements that look up the nodes with
    such a reply grow with the number of calls, not with the product of their scenarios, prefixes and replies."""

    def call(record_id: str, scenario: str, resent: str | None) -> AgentRecord:
        messages: list[dict[str, object]] = [{"role": "user", "content": f"task of {scenario}"}]
        if resent is not None:
            messages.append({"type": "message", "role": "assistant", "content": f"{resent} of {scenario}"})
        output = [{"type": "message", "role": "assistant", "content": f"{record_id} of {scenario}"}]
        return AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.INFERENCE,
            payload={"model": "m", "input": messages, "response": {"output": output}},
            agent_record_id=record_id,
        )

    statements: list[str] = []

    def keep(connection, cursor, statement, parameters, context, executemany) -> None:
        statements.append(statement)

    lookups: dict[int, int] = {}
    for scenario_count in (300, 600):
        task_files = LocalTaskFileStore(tmp_path / f"task-files-{scenario_count}")
        with closing(task_files), closing(SQLiteDataStore(tmp_path / f"data-{scenario_count}", task_files)) as store:
            scenarios = [f"s{index:04d}" for index in range(scenario_count)]
            for record_id in ("first", "second"):
                store.create("acme", [record_item(call(record_id, scenario, None)) for scenario in scenarios])
            statements.clear()
            sqlalchemy.event.listen(store.engine, "before_cursor_execute", keep)
            try:
                store.create("acme", [record_item(call("next", scenario, "first")) for scenario in scenarios])
            finally:
                sqlalchemy.event.remove(store.engine, "before_cursor_execute", keep)
            lookups[scenario_count] = sum("reply_sha256 IN" in statement for statement in statements)
            links = store.record_links("acme", [f"{scenario}/next" for scenario in scenarios])
            assert [links[f"{scenario}/next"].parent for scenario in scenarios] == [
                f"{scenario}/first" for scenario in scenarios
            ]
    assert 0 < lookups[600] <= 2 * lookups[300]


def test_a_large_create_numbers_its_new_items_in_input_order(store):
    kept = store.create("acme", [trajectory("t0050"), trajectory("t0000")])
    # Several insert statements, and rows that they skip.
    ids = [f"t{index:04d}" for index in reversed(range(2 * ITEM_INSERT_ROWS + 10))]
    created = store.create("acme", [trajectory(item_id) for item_id in ids])
    assert [item.item_id for item in created] == ids
    new = [item for item in created if item.inserted]
    assert len(new) == len(ids) - 2
    assert [item.sequence for item in new] == sorted(item.sequence for item in new)
    assert [item.item_id for item in store.query("acme", ItemFilter())] == [item.item_id for item in (*kept, *new)]


def test_a_create_of_many_records_takes_as_many_statements_as_a_create_of_one(open_durable_store):
    statements = []

    def counted(store, items):
        statements.clear()

        def listener(conn, cursor, statement, *_):
            statements.append(statement)

        sqlalchemy.event.listen(store.engine, "before_cursor_execute", listener)
        try:
            return store.create("acme", items)
        finally:
            sqlalchemy.event.remove(store.engine, "before_cursor_execute", listener)

    with closing(open_durable_store()) as store:
        store.create("acme", calls(1))
        counted(store, calls(2))
        one = len(statements)
        # Each call continues the one before it, in this create too.
        created = counted(store, calls(*range(3, 13)))
        assert len(statements) == one
        assert [item.sequence for item in created] == sorted(item.sequence for item in created)
        links = store.record_links("acme", [item.item_id for item in created])
        assert [links[item.item_id].parent for item in created] == [f"coding/call-{turn}" for turn in range(2, 12)]
        assert [item.content for item in store.query("acme", ItemFilter())] == [
            item.content for item in calls(*range(1, 13))
        ]


def test_concurrent_updates_of_one_item_keep_every_use(open_durable_store):
    writers = 8
    with closing(open_durable_store()) as store:
        for round_number in range(10):
            item_id = f"trajectory-{round_number}"
            store.create("acme", [NewItem(item_id, ATIF, {"kind": "trajectory"})])
            barrier = threading.Barrier(writers)

            def use(index: int, item_id: str = item_id, barrier: threading.Barrier = barrier) -> None:
                barrier.wait()
                store.update("acme", [item_id], {"scenarios": {f"scenario-{index}": "train"}})

            with ThreadPoolExecutor(writers) as pool:
                list(pool.map(use, range(writers)))
            assert len(store.read("acme", item_id).metadata["scenarios"]) == writers


# Fixes: 3568739c6
@pytest.mark.parametrize("read", ["read", "query", "record_links", "read_many"])
def test_a_read_sees_one_snapshot_while_a_purge_commits(open_durable_store, monkeypatch, read):
    cases = itertools.count()

    @settings(max_examples=3, deadline=None)
    @given(st.integers(2, 8))
    @example(2)
    def check(depth):
        owner = f"client-{next(cases)}"
        with closing(open_durable_store()) as store:
            items = calls(*range(1, depth + 1))
            store.create(owner, items)
            ids = [item.item_id for item in items]
            paths = TrajectoryNodes.paths

            def paths_after_purge(self, connection, node_sequences, *columns):
                # The leaf and its node go between the read's item rows and its node rows.
                assert store.delete(owner, ids[-1])
                assert store.deleted_items.purge(owner, ids[-1])
                return paths(self, connection, node_sequences, *columns)

            with monkeypatch.context() as patch:
                patch.setattr(TrajectoryNodes, "paths", paths_after_purge)
                if read == "read":
                    assert store.read(owner, ids[-1]).content == items[-1].content
                elif read == "query":
                    assert [i.item_id for i in store.query(owner, ItemFilter(kind="record"))] == ids
                elif read == "record_links":
                    assert sorted(store.record_links(owner, ids)) == sorted(ids)
                else:
                    assert [i.item_id for i in store.read_many(owner, ids[::-1])] == ids[::-1]
            assert store.read(owner, ids[-1]) is None
            assert store.read(owner, ids[-2]).content == items[-2].content

    check()


def test_a_create_reads_the_parents_of_its_calls_before_it_takes_the_lock(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        store.create("acme", calls(1))
        steps: list[str] = []
        candidates, lock_scenarios = TrajectoryNodes.candidates, PostgresDataStore.lock_scenarios

        def read(self, connection, new_nodes):
            steps.append("read parents")
            return candidates(self, connection, new_nodes)

        def lock(self, connection, owner, scenarios, **modes):
            steps.append("lock")
            return lock_scenarios(self, connection, owner, scenarios, **modes)

        monkeypatch.setattr(TrajectoryNodes, "candidates", read)
        monkeypatch.setattr(PostgresDataStore, "lock_scenarios", lock)
        store.create("acme", calls(2))
        monkeypatch.undo()
        # Every write of the scenario waits for the lock, so the parents of a long conversation are read before it.
        assert steps == ["read parents", "lock"]
        assert store.read("acme", "coding/call-2").content == calls(2)[0].content
        assert node_counts(store) == (2, 3), "call-2 continues the node of call-1"


def test_a_node_stored_after_the_new_one_took_its_sequence_is_no_parent(store, monkeypatch):
    store.create("acme", calls(1))
    candidates = TrajectoryNodes.candidates

    def with_a_later_node(self, connection, new_nodes):
        found = candidates(self, connection, new_nodes)
        # A writer that took a later sequence stored a node of the same request before this read.
        for found_list in found.values():
            found_list.extend([replace(each, sequence=each.sequence + 1_000_000) for each in found_list])
        return found

    monkeypatch.setattr(TrajectoryNodes, "candidates", with_a_later_node)
    store.create("acme", calls(2))
    monkeypatch.undo()
    assert store.record_links("acme", ["coding/call-2"])["coding/call-2"].parent == "coding/call-1"
    assert store.read("acme", "coding/call-2").content == calls(2)[0].content


def test_a_second_read_of_the_candidates_keeps_the_stored_ones_of_the_first(store, monkeypatch):
    store.create("acme", calls(1))
    candidates = TrajectoryNodes.candidates
    reads = []

    def released_then_hidden(self, connection, new_nodes):
        found = candidates(self, connection, new_nodes)
        reads.append(found)
        if len(reads) == 1:
            # A node of another request that is released before the write: the write reads the candidates again.
            found["coding", "released"] = [ParentCandidate(1_000_000, 1, 0, None, "released")]
            return found
        # In between, a writer that took a later sequence stored a node of the request of call-1. The second read
        # gives the newest node of each request, so it does not have call-1.
        return {
            key: [replace(each, sequence=each.sequence + 2_000_000) for each in found] for key, found in found.items()
        }

    monkeypatch.setattr(TrajectoryNodes, "candidates", released_then_hidden)
    store.create("acme", calls(2))
    monkeypatch.undo()
    assert len(reads) == 2
    assert store.record_links("acme", ["coding/call-2"])["coding/call-2"].parent == "coding/call-1"
    assert store.read("acme", "coding/call-2").content == calls(2)[0].content


def test_a_later_node_of_a_request_does_not_hide_an_older_one_from_a_write(store, monkeypatch):
    """Inside the lock, the new nodes have their sequences. A node of the same request that a writer stored with a
    later sequence is no parent, and the newest node before the write is still a candidate."""
    store.create(
        "acme", [record_item(conversation(name, 1, scenario="coding")) for name in ("older", "newest", "later")]
    )
    nodes, items = store.nodes_table, store.items_table
    with store.transaction() as connection:
        later = connection.execute(
            select(nodes.c.node_sequence)
            .join(items, (items.c.owner == nodes.c.owner) & (items.c.sequence == nodes.c.node_sequence))
            .where(items.c.item_id == "coding/later")
        ).scalar_one()
    read = TrajectoryNodes.candidates
    prepared = []

    def keep_the_new_nodes(self, connection, new_nodes):
        prepared.extend(new_nodes)
        return read(self, connection, new_nodes)

    monkeypatch.setattr(TrajectoryNodes, "candidates", keep_the_new_nodes)
    store.create("acme", [record_item(conversation("next", 2, scenario="coding"))])
    monkeypatch.undo()
    # The same node as if the write had taken the sequence of ``later``, and read its candidates in the lock.
    new_node = replace(prepared[0], node_sequence=later)
    with store.transaction(read_only=True) as connection:
        found = store.trajectory_nodes("acme").candidates(connection, [new_node])
    record_ids = {candidate.record_id for found_list in found.values() for candidate in found_list}
    assert "coding/newest" in record_ids and "coding/later" not in record_ids


def test_a_parent_released_after_the_read_is_no_parent(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
    ):
        store.create("acme", calls(1))
        candidates = TrajectoryNodes.candidates

        def read_then_release(self, connection, new_nodes):
            found = candidates(self, connection, new_nodes)
            # Another writer releases the node of call-1 between this read and the write.
            other.delete("acme", "coding/call-1")
            other.deleted_items.purge("acme", "coding/call-1")
            return found

        monkeypatch.setattr(TrajectoryNodes, "candidates", read_then_release)
        store.create("acme", calls(2))
        monkeypatch.undo()
        assert store.read("acme", "coding/call-2").content == calls(2)[0].content
        assert node_counts(store) == (1, 1), "call-2 is a root: it keeps all of its messages"


def test_a_call_whose_parent_was_released_after_the_read_gets_the_next_one(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    far = PROBED_PREFIXES + 10
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
    ):
        store.create("acme", [record_item(long_conversation(f"call-{count}", count)) for count in (2, far)])
        candidates = TrajectoryNodes.candidates
        released: list[str] = []

        def read_then_release(self, connection, new_nodes):
            found = candidates(self, connection, new_nodes)
            if not released:
                released.append(f"coding/call-{far}")
                other.delete("acme", released[0])
                other.deleted_items.purge("acme", released[0])
            return found

        monkeypatch.setattr(TrajectoryNodes, "candidates", read_then_release)
        store.create("acme", [record_item(long_conversation("last", far + 2))])
        monkeypatch.undo()
        assert store.record_links("acme", ["coding/last"])["coding/last"].parent == "coding/call-2"


def test_a_record_link_is_checked_at_construction():
    for parent, entry_count in (("", 1), ("a", -1), ("a", True), (3, 1)):
        with pytest.raises(ValueError, match="record link"):
            RecordLink(parent, entry_count)


def node_counts(store) -> tuple[int, int]:
    """The number of trajectory nodes that the SQL data store ``store`` keeps, and the sum of their counts."""
    nodes = store.nodes_table
    with store.transaction() as connection:
        count, uses = connection.execute(select(func.count(), func.sum(nodes.c.record_count))).one()
    return count, uses or 0


def test_an_owner_keeps_a_node_while_a_record_item_needs_its_messages(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", calls(1, 2, 3))
        store.create("other", calls(1))
        assert node_counts(store) == (3 + 1, 2 + 2 + 1 + 1)
        # A deleted record keeps its node until the purge.
        store.delete("acme", "coding/call-3")
        assert node_counts(store) == (3 + 1, 2 + 2 + 1 + 1)
        assert store.deleted_items.purge("acme", "coding/call-3")
        assert node_counts(store) == (2 + 1, 2 + 1 + 1)
        # call-2 continues call-1, so call-1's node stays while call-2 is stored.
        store.delete("acme", "coding/call-1")
        store.deleted_items.purge("acme", "coding/call-1")
        assert store.read("acme", "coding/call-2").content == calls(2)[0].content
        store.delete("acme", "coding/call-2")
        store.deleted_items.purge("acme", "coding/call-2")
        assert node_counts(store) == (1, 1)


def test_query_and_count_keep_the_records_of_one_origin_and_request_type(store):
    report = AgentRecord.create(
        scenario="coding", request_type=RequestType.REPORT, payload={"score": 1.0}, agent_record_id="rep"
    )
    other = record_item(conversation("other", 1, scenario="review"))
    store.create("acme", [*calls(1, 2), record_item(report), other, trajectory("t1", scenarios={"coding": "train"})])
    store.update("acme", [other.item_id], {"scenarios": {"coding": "train"}})

    def ids(after=0, **filters):
        records = ItemFilter(kind="record", scenario="coding", **filters)
        found = [item.item_id for item in store.query("acme", records, after=after)]
        assert store.count("acme", records, after=after) == len(found)
        return found

    assert ids() == ["coding/call-1", "coding/call-2", "coding/rep", "review/other"]
    assert ids(origin="coding") == ["coding/call-1", "coding/call-2", "coding/rep"]
    assert ids(origin="coding", request_type="report") == ["coding/rep"]
    assert ids(request_type="inference") == ["coding/call-1", "coding/call-2", "review/other"]
    first = store.read("acme", "coding/call-1").sequence
    assert ids(origin="coding", after=first) == ["coding/call-2", "coding/rep"]
    assert store.count("acme", ItemFilter()) == 5
    newest = store.read("acme", "coding/rep").sequence
    assert store.last_sequence("acme", ItemFilter(kind="record", scenario="coding", origin="coding")) == newest
    assert (
        store.last_sequence("acme", ItemFilter(kind="record", origin="review"))
        == store.read("acme", "review/other").sequence
    )
    assert store.last_sequence("globex", ItemFilter()) == 0
    with pytest.raises(ValueError, match="kind='record'"):
        store.query("acme", ItemFilter(origin="coding"))
    with pytest.raises(ValueError, match="request_type"):
        store.count("acme", ItemFilter(kind="record", request_type="training"))


def test_items_survive_a_restart(open_durable_store):
    with closing(open_durable_store()) as first:
        first.create("acme", [trajectory("t1", scenarios={"coding": "train"})])
    with closing(open_durable_store()) as second:
        assert [item.item_id for item in second.query("acme", ItemFilter(scenario="coding"))] == ["t1"]
        assert second.delete("acme", "t1") is True
        assert second.delete("acme", "t1") is False


def deployment(tmp_path, **storage) -> ServiceSettings:
    return ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_repository=str(tmp_path / "artifacts.git"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        task_file_dir=str(tmp_path / "files"),
        **storage,
    )


@pytest.mark.parametrize("data_store", [None, "sqlite"])
def test_the_deployment_builds_the_data_store_it_names_and_closes_it(tmp_path, data_store):
    dispatcher = build_dispatcher(deployment(tmp_path, data_store=data_store))
    try:
        store = dispatcher.data.store
        assert type(store) is SQLiteDataStore
        store.create("acme", [trajectory("t1")])
        assert [item.item_id for item in store.query("acme", ItemFilter())] == ["t1"]
    finally:
        dispatcher.close()
    assert (tmp_path / "records" / "data" / "data-store.sqlite3").is_file()
    assert store.connection is None


@pytest.mark.parametrize(
    ("data_store", "reason"),
    [
        ("unknown", "storage.data-store must be sqlite or postgres"),
        # Reef keeps the items in its own storage: no class takes its place.
        ("reef.storage.sql.data.store:SQLiteDataStore", "storage.data-store must be sqlite or postgres"),
        ({"module": "reef.storage.sql.data.store:SQLiteDataStore"}, "storage.data-store must be sqlite or postgres"),
        ("postgres", "needs storage.data-database-url, or storage.record-backend: postgres"),
    ],
)
def test_the_deployment_refuses_an_invalid_data_store(data_store, reason):
    with pytest.raises(ValueError, match=reason):
        ServiceSettings(data_store=data_store)


@pytest.mark.parametrize(
    ("storage", "reason"),
    [
        ({"data_database_url": "postgresql:///data"}, "require storage.data-store: postgres"),
        ({"data_database_schema": "other"}, "require storage.data-store: postgres"),
        ({"data_store": "postgres", "data_database_url": "sqlite:///local"}, "data-database-url must be a PostgreSQL"),
        (
            {"data_store": "postgres", "data_database_url": "postgresql:///data", "data_database_schema": "bad;sql"},
            "data-database-schema must be a lowercase SQL identifier",
        ),
    ],
)
def test_the_deployment_refuses_an_invalid_data_database(storage, reason):
    with pytest.raises(ValueError, match=reason):
        ServiceSettings(**storage)


def test_a_postgres_data_store_takes_its_own_database():
    settings = ServiceSettings(
        data_store="postgres", data_database_url="postgresql:///data", data_database_schema="reef_data_acme"
    )
    assert (settings.data_store, settings.data_database_url, settings.data_database_schema) == (
        "postgres",
        "postgresql:///data",
        "reef_data_acme",
    )
    assert "postgresql:///data" not in repr(settings)


def test_archiving_a_scenario_never_moves_an_owners_task_files(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(SQLiteDataStore(None, task_files)) as store:
        task = tmp_path / "fix-bug"
        task.mkdir()
        (task / "instruction.md").write_text("Fix the bug.\n")
        (item,) = store.create("acme", [NewItem("fix-bug", task, {"kind": "task"})])
        # Scenarios named after the owner, or after its partition without the separator, have other partitions.
        for scenario in ("acme", "data-acme", "data:acme", "data-owner:acme"):
            task_files.archive(scenario)
        assert (store.task_path(item) / "instruction.md").read_text() == "Fix the bug.\n"


def test_a_postgres_delete_between_insert_and_read_retries_only_the_missing_rows(
    postgres_config, tmp_path, monkeypatch
):
    url, schema = postgres_config
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(PostgresDataStore(url, files, schema=schema)) as store,
        closing(PostgresDataStore(url, files, schema=schema)) as deleter,
    ):
        store.create("acme", [trajectory("gone"), trajectory("kept")])
        insert = store.write_new_items
        attempts = []

        def delete_conflict(connection, rows):
            result = insert(connection, rows)
            attempts.append([row["item_id"] for row in rows])
            if len(attempts) == 1:
                assert deleter.delete("acme", "gone")
            return result

        monkeypatch.setattr(store, "write_new_items", delete_conflict)
        rows = store.create("acme", [trajectory(name) for name in ("gone", "kept", "new")])
        assert [row.inserted for row in rows] == [True, False, True]
        assert attempts == [["gone", "kept", "new"], ["gone"]]
        assert store.count("acme", ItemFilter()) == 3


@settings(max_examples=6, deadline=None)
@given(st.integers(1, 4))
@example(1)
def test_repeated_creates_recover_when_a_conflicting_row_vanishes(times):
    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as store, pytest.MonkeyPatch.context() as patch:
        # Simulate READ COMMITTED. A skipped ID can disappear before the next statement's snapshot.
        insert = store.write_new_items

        def skip_conflict(connection, rows):
            nonlocal times
            if times:
                times -= 1
                rows = [row for row in rows if row["item_id"] != "gone"]
            return insert(connection, rows) if rows else {}

        patch.setattr(store, "write_new_items", skip_conflict)
        rows = store.create("acme", [trajectory("gone"), trajectory("new")])
        assert len(rows) == 2 and all(row.inserted for row in rows)
        assert store.count("acme", ItemFilter()) == 2


def test_concurrent_creates_of_one_id_end_in_a_no_op_or_a_conflict(open_durable_store):
    stores = [open_durable_store() for _ in range(4)]
    try:

        def create(index: int) -> str:
            text = "changed" if index == 7 else "same"
            try:
                stores[index % len(stores)].create("acme", [trajectory(f"t{n}", text) for n in range(10)])
            except ItemConflictError:
                return "conflict"
            return "created"

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(create, range(8)))
        reader = stores[0]
        assert len(reader.query("acme", ItemFilter())) == 10
        stored_text = reader.read("acme", "t0").content["steps"][0]["message"]
        # Whichever content came first is stored; every other call with that content changed nothing.
        assert outcomes.count("conflict") == (7 if stored_text == "changed" else 1)
    finally:
        for store in stores:
            store.close()


def test_a_record_retry_with_a_new_time_matches(store):
    (item,) = calls(1)
    (created,) = store.create("acme", [item])
    retry = NewItem(item.item_id, {**item.content, "created_at": item.content["created_at"] + 5}, item.metadata)
    assert store.create("acme", [retry]) == (created,)
    stored = store.read("acme", item.item_id)
    changed = {**item.content, "references": ["other"]}
    with pytest.raises(ItemConflictError, match="other content"):
        store.create("acme", [NewItem(item.item_id, changed, item.metadata)])
    assert store.read("acme", item.item_id) == stored


def test_refresh_after_expiration_scan_preserves_delayed_read(store, monkeypatch):
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    monkeypatch.setattr(time, "time", lambda: 10.0)
    written = store.job_directories.write(JobData("first", (sample,)))
    scan = store.job_directories.uses.unused_since
    opened = []

    def refresh_after_scan(cutoff):
        expired = scan(cutoff)
        opened.append(store.job_directories.open(written.to_dict()))
        return expired

    monkeypatch.setattr(time, "time", lambda: 200.0)
    monkeypatch.setattr(store.job_directories.uses, "unused_since", refresh_after_scan)
    assert store.job_directories.delete_unused(100.0) == 0
    assert opened[0].read().samples == (sample,)


@pytest.mark.parametrize("by_rows", [False, True])
def test_a_directory_published_before_an_error_remains_eligible_for_cleanup(store, monkeypatch, by_rows):
    publish = store.job_directories.directories.write_directory
    written = []

    def publish_then_fail(key, source):
        written.append(publish(key, source))
        raise OSError("lost publication acknowledgement")

    monkeypatch.setattr(store.job_directories.directories, "write_directory", publish_then_fail)
    monkeypatch.setattr(time, "time", lambda: 20.0)
    with pytest.raises(OSError, match="publication acknowledgement"):
        if by_rows:
            store.job_directories.write_batches("empty", FixedBatches(()))
        else:
            store.job_directories.write(JobData("empty"))
    assert store.job_directories.job_directory(written[0]).is_dir()
    assert store.job_directories.delete_unused(21) == 1
    with pytest.raises(FileNotFoundError):
        store.job_directories.job_directory(written[0])


# Fixes: 7b7a910b3
@settings(max_examples=5, deadline=None)
@given(st.integers(0, 5), st.integers(1, 4))
@example(0, 2)
def test_a_private_job_directory_ends_with_its_store_and_a_shared_one_survives(size, closes) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
        job = JobData("data", (sample,) * size)
        with closing(LocalTaskFileStore(tmp_path / "tasks")) as files:
            memory = SQLiteDataStore(None, files)
            private = memory.job_directories.write(job).path
            assert private.is_dir()
            for _ in range(closes):
                memory.close()
            assert not private.exists()

            with closing(SQLiteDataStore(tmp_path / "data", files)) as writer:
                saved = writer.job_directories.write(job).to_dict()
            with closing(SQLiteDataStore(tmp_path / "data", files)) as reader:
                assert reader.job_directories.open(saved).read() == job


def test_simultaneous_first_uses_of_one_job_directory_keep_the_latest_time(open_durable_store):
    ready = threading.Barrier(2)
    with closing(open_durable_store()) as first, closing(open_durable_store()) as second:

        def register(store, used_at):
            ready.wait(timeout=60)
            store.job_directories.uses.write_use("key", used_at)

        with ThreadPoolExecutor(2) as pool:
            writes = [pool.submit(register, first, 10.0), pool.submit(register, second, 20.0)]
            for write in writes:
                write.result(timeout=60)
        assert first.job_directories.uses.unused_since(15.0) == ()
        assert second.job_directories.uses.unused_since(25.0) == ("key",)


def test_the_store_keeps_one_job_data_directory_for_the_same_samples_until_no_job_uses_it(store, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 10.0)
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    first = store.job_directories.write(JobData("s:data:1", (sample,)))
    # A job of the same samples, under another data ID, uses the same directory.
    again = store.job_directories.write(JobData("s:request:r1", (sample,)))
    assert (again.uri, again.data_id, again.sample_count, again.kind) == (first.uri, "s:request:r1", 1, "trajectory")
    assert store.job_directories.open(again.to_dict()).read().samples == (sample,)
    monkeypatch.setattr(time, "time", lambda: 200.0)
    other = store.job_directories.write(JobData("s:data:2", (sample, sample)))
    assert other.uri != first.uri
    # A directory that no job used since the time goes; a used one stays.
    store.job_directories.uses.write_use(other.directory_key, 1.0)
    assert store.job_directories.delete_unused(100.0) == 1
    with pytest.raises(FileNotFoundError):
        store.job_directories.open(first.to_dict()).read()
    assert store.job_directories.open(other.to_dict()).read().samples == (sample, sample)
    # The periodic work keeps a directory that a job used within the time to live.
    store.maintain()
    assert store.job_directories.open(other.to_dict()).read().samples == (sample, sample)


def evaluation_call(turns: int, attempt: int, index: int, status: int = 200, response: object = "reply"):
    """The record item of call ``index`` of attempt ``attempt`` of rollout (0, 0) of evaluation ``e1`` of ``coding``:
    the request of a conversation of ``turns`` turns, with its reply, or ``response`` when it is not ``"reply"``."""
    payload = dict(conversation("unused", turns, scenario="coding").payload)
    reply = payload.pop("response")
    summary = EvaluationCallSummary(
        0, 0, attempt, index, "/v1/chat/completions", status, 10.0 + index, 0.5, None, None, None, 0
    )
    call = EvaluationCall(summary, payload, reply if response == "reply" else response)
    return call, evaluation_call_item("coding", "a1", "e1", call)


def earlier_form(item: NewItem) -> NewItem:
    """``item``, an evaluation call, with the form of its origin from before RFC #2246: the same ID and content."""
    origin = dict(item.metadata["origin"])
    run, call = origin.pop("run"), origin.pop("call")
    task_index, repeat, attempt, *caller = run["session"].split(":")
    origin["evaluation"] = {
        "evaluation_id": run["id"],
        "task_index": int(task_index),
        "repeat": int(repeat),
        "attempt": int(attempt),
        **call,
        "caller": caller[0] if caller else "agent",
    }
    return NewItem(item.item_id, item.content, {**item.metadata, "origin": origin})


def test_an_evaluation_call_links_to_the_calls_of_its_attempt_that_have_the_form_before(store):
    first, second = evaluation_call(1, 1, 0), evaluation_call(2, 1, 1)
    agent, _ = evaluation_call(1, 1, 0)
    judged = EvaluationCall(replace(agent.summary, caller="verifier", label="judge"), agent.request, agent.response)
    verifier = evaluation_call_item("coding", "a1", "e1", judged)
    # One attempt holds a call of each form: the new call links to the one that an earlier release stored.
    store.create("acme", [earlier_form(first[1]), second[1], earlier_form(verifier)])
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2)}
    assert store.record_links("acme", [second[1].item_id, verifier.item_id]) == {
        second[1].item_id: RecordLink(first[1].item_id, entries[2]),
        verifier.item_id: RecordLink(None, entries[1]),
    }
    assert stored_evaluation_call(store.read("acme", second[1].item_id)) == second[0]
    assert stored_evaluation_call(store.read("acme", verifier.item_id)) == judged
    found = evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(0, 0))
    assert [item.item_id for item in found] == [first[1].item_id, second[1].item_id, verifier.item_id]
    totals = store.call_totals.read("acme", "coding", "e1", [(0, 0)])
    assert {key: total.count for key, total in totals[(0, 0)].items()} == {(1, "agent"): 2, (1, "verifier"): 1}

    changed = evaluation_call(3, 1, 2)[1]
    for change, message in (
        (lambda origin: {**origin, "run": {**origin["run"], "session": "0:0"}}, "session"),
        (lambda origin: {**origin, "run": {**origin["run"], "session": "0:0:2"}}, "evaluation call has the ID"),
        (lambda origin: {**origin, "run": {**origin["run"], "id": "e2"}}, "evaluation_id"),
        (lambda origin: {**origin, "call": {**origin["call"], "task_index": 0}}, "origin.call"),
        (lambda origin: {**origin, "call": {**origin["call"], "status": 99}}, "status"),
        (lambda origin: {**origin, "evaluation": {}}, "run and call"),
    ):
        metadata = {**changed.metadata, "origin": change(changed.metadata["origin"])}
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem(changed.item_id, changed.content, metadata)])
    assert store.create("acme", [changed])[0].inserted


# Fixes: ab22a8311
def test_a_call_listing_advances_by_indexed_sequence_only_as_each_page_is_consumed(store, monkeypatch):
    items = []
    for index in range(7):
        items.extend([rollout_call(0, 1, index), rollout_call(0, 1, index, scenario="elsewhere")])
    # If every record belongs to e1, SQLite can legitimately choose the equally selective (owner, kind,
    # sequence) index. Give it statistics on records of the same kind spread across many evaluations.
    call, _ = evaluation_call(0, 1, 0)
    store.create("acme", [evaluation_call_item("coding", "a1", f"other-{i}", call) for i in range(64)])
    expected = store.create("acme", items)[::2]
    if isinstance(store, SQLiteDataStore):
        with store.transaction() as connection:
            connection.exec_driver_sql("ANALYZE data_item")
    query = store.query
    starts = []
    statements = []

    @sqlalchemy.event.listens_for(store.engine, "before_cursor_execute")
    def capture(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT") and "ORDER BY" in statement:
            statements.append((statement, parameters))

    @settings(max_examples=7, deadline=None)
    @given(st.integers(1, 10))
    @example(3)
    def check(page_size):
        starts.clear()
        statements.clear()

        def one_page(owner, item_filter, *, after, content):
            assert item_filter.group == ("evaluation_id", "e1") and not content
            starts.append(after)
            return query(owner, item_filter, after=after, limit=page_size, content=content)

        monkeypatch.setattr(store, "query", one_page)
        calls = evaluation_call_items(store, "acme", "coding", "e1", content=False)
        assert not starts
        assert next(calls) == expected[0]
        assert starts == [0]
        assert list(calls) == list(expected[1:])
        assert starts == [0, *(page[-1].sequence for page in batched(expected, page_size))]
        assert len(statements) == len(starts)
        # A literal JSON path makes the equality constraint match the expression in the installed index.
        with store.transaction(read_only=True) as connection:
            if store.engine.dialect.name == "postgresql":
                definition = connection.scalar(
                    sqlalchemy.text(
                        "SELECT indexdef FROM pg_indexes WHERE schemaname = :schema AND indexname = 'data_item_by_evaluation_sequence'"
                    ),
                    {"schema": store.schema},
                )
                assert (
                    "owner," in definition and "'evaluation_id'" in definition and definition.endswith(", sequence)")
                )
                assert all("'evaluation_id'" in statement for statement, _ in statements)
            else:
                for statement, parameters in statements:
                    plan = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters).all()
                    assert any("data_item_by_evaluation_sequence" in row[-1] for row in plan), plan

    check()


def test_the_calls_of_one_rollout_leave_out_the_other_rollouts_of_the_evaluation(store):
    def call_item(task_index: int, repeat: int, caller: str = "agent") -> NewItem:
        summary = EvaluationCallSummary(
            task_index, repeat, 1, 0, "/v1/chat/completions", 200, 10.0, 0.5, None, None, None, 0, caller
        )
        return evaluation_call_item("coding", "a1", "e1", EvaluationCall(summary, None, None))

    store.create(
        "acme",
        [
            call_item(1, 1, "verifier"),
            call_item(1, 10),
            call_item(11, 1),
            call_item(1, 1),
            trajectory("coding/e1:1:1:not-a-call"),
            evaluation_call_item("other", "a1", "e1", evaluation_call(1, 1, 8)[0]),
        ],
    )
    store.create("another-owner", [call_item(1, 1)])
    kept = evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(1, 1))
    assert [item.item_id for item in kept] == ["coding/e1:1:1:1:verifier:0", "coding/e1:1:1:1:0"]
    assert not list(evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(1, 0)))
    assert len(list(evaluation_call_items(store, "acme", "coding", "e1", content=False))) == 4


def rollout_call(
    task_index: int,
    attempt: int,
    index: int,
    *,
    caller: str = "agent",
    status: int = 200,
    tokens: tuple[int | None, int | None] = (3, 2),
    scenario: str = "coding",
) -> NewItem:
    """The record item of call ``index`` of ``caller`` of attempt ``attempt`` of rollout ``(task_index, 0)`` of
    evaluation ``e1`` of ``scenario``, without bodies."""
    summary = EvaluationCallSummary(
        task_index, 0, attempt, index, "/v1/chat/completions", status, 10.0, 0.5, *tokens,
        "stop" if status == 200 else None, 0, caller,
    )  # fmt: skip
    return evaluation_call_item(scenario, "a1", "e1", EvaluationCall(summary, None, None))


def totals(*values: tuple[int, str, int, int, int, int]) -> dict:
    """``RolloutCallTotals`` from ``(attempt, caller, count, failed, prompt_tokens, completion_tokens)`` rows."""
    return {(attempt, caller): EvaluationCallTotals(*counts) for attempt, caller, *counts in values}


def test_the_store_adds_up_the_calls_of_each_rollout_as_they_are_written(store):
    first = [rollout_call(1, 1, 0), rollout_call(1, 1, 1, status=500, tokens=(None, None)), rollout_call(1, 2, 0)]
    store.create("acme", first)
    store.create("acme", [first[0], rollout_call(1, 1, 0, caller="verifier", tokens=(7, None)), rollout_call(2, 1, 0)])
    # Calls of another scenario or owner, and items that are no calls, count in no total of this evaluation.
    store.create("acme", [rollout_call(1, 1, 5, scenario="other"), trajectory("coding/e1:1:0:not-a-call")])
    store.create("another-owner", [rollout_call(1, 1, 9)])
    rollout_one = totals((1, "agent", 2, 1, 3, 2), (2, "agent", 1, 0, 3, 2), (1, "verifier", 1, 0, 7, 0))
    assert store.call_totals.read("acme", "coding", "e1", None) == {
        (1, 0): rollout_one,
        (2, 0): totals((1, "agent", 1, 0, 3, 2)),
    }, "a call that the owner stores already counts once"
    assert store.call_totals.read("acme", "coding", "e1", [(1, 0), (1, 1), (3, 0)]) == {(1, 0): rollout_one}
    assert store.call_totals.read("acme", "coding", "e2", None) == {}
    assert store.delete("acme", first[2].item_id)
    assert store.call_totals.read("acme", "coding", "e1", [(1, 0)]) == {
        (1, 0): totals((1, "agent", 2, 1, 3, 2), (1, "verifier", 1, 0, 7, 0))
    }, "a deleted call leaves its totals, and an attempt without a call has none"
    store.deleted_items.restore("acme", [first[2].item_id])
    assert store.call_totals.read("acme", "coding", "e1", [(1, 0)]) == {(1, 0): rollout_one}


def test_a_store_counts_the_calls_that_it_kept_before_it_kept_their_totals(open_durable_store, monkeypatch):
    monkeypatch.setattr("reef.storage.sql.data.call_totals.CALL_TOTAL_FILL_SEQUENCES", 2)
    with closing(open_durable_store()) as store:
        store.create("acme", [rollout_call(1, 1, index) for index in range(3)])
        store.create("acme", [trajectory("t1"), rollout_call(2, 1, 0), rollout_call(1, 1, 0, scenario="other")])
        # The database of an earlier Reef has the items and no table of totals.
        with store.transaction() as connection:
            store.call_totals_table.drop(connection)
            store.call_total_fill_table.drop(connection)
    with closing(open_durable_store()) as store:
        assert store.call_totals.read("acme", "coding", "e1", None) is None, "the earlier calls are not counted"
        store.call_totals.write("acme", "coding", "e1", (1, 0), totals((1, "agent", 9, 0, 0, 0)))
        # Calls that this Reef writes count at once, and the fill does not count them again.
        later = rollout_call(1, 1, 3)
        store.create("acme", [later])
        assert not store.call_totals.fill_call_totals(0.0), "a fill stops after a page when its time is up"
        assert store.delete("acme", later.item_id) and store.deleted_items.restore("acme", [later.item_id])
        assert store.call_totals.fill_call_totals(60.0)
        assert store.call_totals.read("acme", "coding", "e1", None) == {
            (1, 0): totals((1, "agent", 4, 0, 12, 8)),
            (2, 0): totals((1, "agent", 1, 0, 3, 2)),
        }
        assert store.call_totals.fill_call_totals(60.0), "a complete fill reads nothing"
    with closing(open_durable_store()) as store:
        assert store.call_totals.read("acme", "other", "e1", None) == {(1, 0): totals((1, "agent", 1, 0, 3, 2))}


def test_a_reader_repairs_the_totals_of_one_rollout(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", [rollout_call(1, 1, 0), rollout_call(1, 2, 0), rollout_call(2, 1, 0)])
        repaired = totals((1, "agent", 5, 1, 0, 0), (3, "verifier", 1, 0, 2, 2))
        store.call_totals.write("acme", "coding", "e1", (1, 0), repaired)
        assert store.call_totals.read("acme", "coding", "e1", None) == {
            (1, 0): repaired,
            (2, 0): totals((1, "agent", 1, 0, 3, 2)),
        }
        store.call_totals.write("acme", "coding", "e1", (2, 0), {})
        assert store.call_totals.read("acme", "coding", "e1", [(2, 0)]) == {}


def test_sqlite_probes_sequences_sets_and_evaluations_before_statistics_exist():
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as store:
        plans = []

        @sqlalchemy.event.listens_for(store.engine, "before_cursor_execute")
        def explain(connection, cursor, statement, parameters, context, executemany):
            if statement.startswith("SELECT") and "data_item" in statement:
                plan = cursor.execute("EXPLAIN QUERY PLAN " + statement, parameters).fetchall()
                plans.append(" ".join(row[-1] for row in plan))

        store.query("acme", ItemFilter(kind="record", group=("evaluation_id", "e1"), origin="coding"), content=False)
        store.query("acme", ItemFilter(kind="record", id_prefix="coding/"), content=False)
        store.query("acme", ItemFilter(kind="trajectory", trajectory_set="examples"), content=False)
        with store.transaction(read_only=True) as connection:
            store.metadata_of(connection, "acme", list(range(64)))
        evaluation, prefix, members, sequence = plans
        assert "data_item_by_evaluation_sequence" in evaluation
        assert "item_id>?" in prefix and "item_id<?" in prefix
        assert "name=?" in members and "INTEGER PRIMARY KEY" in members
        assert "INTEGER PRIMARY KEY" in sequence


def test_a_prefix_read_reads_the_index_range_of_the_prefix(postgres_config, tmp_path):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        statements: list[str] = []

        def keep(connection, cursor, statement, parameters, context, executemany):
            if "data_item.item_id" in statement and statement.lstrip().startswith("SELECT"):
                statements.append(statement)

        store.create("acme", [rollout_call(1, 1, 0)])
        sqlalchemy.event.listen(store.engine, "before_cursor_execute", keep)
        try:
            assert [
                item.item_id
                for item in evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(1, 0))
            ]
        finally:
            sqlalchemy.event.remove(store.engine, "before_cursor_execute", keep)
        # An expression of the sequence, which the primary key does not order, so PostgreSQL reads the ID range.
        assert statements and all("ORDER BY reef" in text and ".sequence + " in text for text in statements)


def test_sparse_rollout_reads_do_not_scan_the_other_calls_on_fresh_sqlite(tmp_path):
    def call_item(task_index: int, index: int = 0) -> NewItem:
        summary = EvaluationCallSummary(
            task_index, 0, 1, index, "/v1/chat/completions", 200, 10.0, 0.5, None, None, None, 0
        )
        return evaluation_call_item("coding", "a1", "e1", EvaluationCall(summary, None, None))

    with closing(SQLiteDataStore(None, LocalTaskFileStore(tmp_path))) as store:
        with store.transaction(read_only=True) as connection:
            sqlite = connection.connection.driver_connection
        store.create("acme", [call_item(0), call_item(11)])

        def read_sparse_rollouts() -> int:
            progress = 0

            def count() -> int:
                nonlocal progress
                progress += 1
                return 0

            sqlite.set_progress_handler(count, 100)
            try:
                found = [
                    item.item_id
                    for index in range(12)
                    for item in evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(index, 0))
                ]
                assert found == ["coding/e1:0:0:1:0", "coding/e1:11:0:1:0"]
                return progress
            finally:
                sqlite.set_progress_handler(None, 0)

        sparse = read_sparse_rollouts()
        store.create("acme", [call_item(index) for index in range(12, 512)])
        crowded = read_sparse_rollouts()
        assert crowded <= 2 * sparse + 10

        # One rollout can span several storage pages. The cursor follows insertion order, not ID sort order.
        new_calls = [call_item(0, index) for index in range(MAX_QUERY_LIMIT + 1, 0, -1)]
        store.create("acme", new_calls)
        kept = evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(0, 0))
        assert [item.item_id for item in kept] == ["coding/e1:0:0:1:0", *(call.item_id for call in new_calls)]


def test_an_evaluation_call_links_only_within_its_attempt_and_is_no_scenarios_data(store):
    first, second = evaluation_call(1, 1, 0), evaluation_call(2, 1, 1)
    # A failed call with no reply, and one with an error body, take part in the links as calls without a reply.
    no_reply = evaluation_call(3, 1, 2, status=502, response=None)
    error = evaluation_call(3, 1, 3, status=500, response={"error": {"message": "the engine stopped"}})
    retried = evaluation_call(2, 2, 0)
    store.create("acme", [item for _, item in (first, second, no_reply, error, retried)])
    # The scenario's own calls come later and have the same messages, but they never link to an evaluation call.
    store.create("acme", calls(1, 2))
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2, 3)}
    ids = [item.item_id for _, item in (first, second, no_reply, error, retried)]
    assert store.record_links("acme", [*ids, "coding/call-1", "coding/call-2"]) == {
        "coding/e1:0:0:1:0": RecordLink(None, entries[1]),
        "coding/e1:0:0:1:1": RecordLink("coding/e1:0:0:1:0", entries[2]),
        "coding/e1:0:0:1:2": RecordLink("coding/e1:0:0:1:1", entries[3]),
        # The same request again retries the failed call.
        "coding/e1:0:0:1:3": RecordLink("coding/e1:0:0:1:2", entries[3]),
        "coding/e1:0:0:2:0": RecordLink(None, entries[2]),
        "coding/call-1": RecordLink(None, entries[1]),
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
    }
    for call, item in (first, second, no_reply, error, retried):
        assert stored_evaluation_call(store.read("acme", item.item_id)) == call
    # The node of a continued call keeps only the messages after its parent's.
    nodes, items = store.nodes_table, store.items_table
    with store.transaction() as connection:
        kept = connection.execute(
            select(nodes.c.entries_json)
            .join(items, (items.c.owner == nodes.c.owner) & (items.c.sequence == nodes.c.node_sequence))
            .where(items.c.item_id == "coding/e1:0:0:1:1")
        ).scalar_one()
    assert len(json.loads(kept)) == entries[2] - entries[1]

    found = store.query(
        "acme", ItemFilter(kind="record", origin="coding", group=("evaluation_id", "e1")), content=False
    )
    assert [item.item_id for item in found] == ids
    assert all(item.scenarios == {} for item in found)
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == [
        "coding/call-1",
        "coding/call-2",
    ]
    assert [use.item.item_id for use in store.uses.page("acme", "coding", kinds=("record",))] == [
        "coding/call-1",
        "coding/call-2",
    ]
    with pytest.raises(ValueError, match="no scenario"):
        store.update("acme", [ids[0]], {"scenarios": {"coding": "train"}})
    with pytest.raises(ValueError, match="never changes"):
        store.update("acme", [ids[0]], {"evaluation_id": "e2"})
    # The budget holds the bytes of the scenario's own calls and of their nodes, not of the evaluation calls.
    items, nodes = store.items_table, store.nodes_table
    own = items.c.item_id.in_(["coding/call-1", "coding/call-2"])
    with store.transaction(read_only=True) as connection:
        held = connection.execute(select(func.sum(func.length(items.c.content_json))).where(own)).scalar_one()
        held += connection.execute(
            select(func.sum(nodes.c.body_bytes))
            .join(items, (items.c.owner == nodes.c.owner) & (items.c.sequence == nodes.c.node_sequence))
            .where(own)
        ).scalar_one()
    assert store.record_retention.prune(held) == 0
    # Pruning deletes and counts the scenario's own calls only; evaluation calls stay.
    assert store.record_retention.prune(0) == 2
    assert store.record_retention.loss("acme", "coding").record_count == 2
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == ids


def test_a_verifier_call_links_apart_from_the_agent_calls_and_a_call_kept_before_reads_as_an_agent_call(store):
    agent, _ = evaluation_call(1, 1, 0)
    summary = replace(agent.summary, caller="verifier", label="judge:quality")
    verifier = EvaluationCall(summary, agent.request, agent.response)
    verifier_item = evaluation_call_item("coding", "a1", "e1", verifier)
    assert verifier_item.item_id == "coding/e1:0:0:1:verifier:0"
    # A call kept before RFC #1293 has no caller and no label in its metadata.
    old = earlier_form(evaluation_call_item("coding", "a1", "e1", agent))
    location = {
        key: value for key, value in old.metadata["origin"]["evaluation"].items() if key not in ("caller", "label")
    }
    old = NewItem(
        old.item_id, old.content, {**old.metadata, "origin": {**old.metadata["origin"], "evaluation": location}}
    )
    store.create("acme", [old, verifier_item])
    # The same messages in the same attempt, but a verifier call never links to an agent call.
    assert store.record_links("acme", [verifier_item.item_id])[verifier_item.item_id].parent is None
    assert stored_evaluation_call(store.read("acme", old.item_id)) == agent
    assert stored_evaluation_call(store.read("acme", verifier_item.item_id)) == verifier
    with pytest.raises(ValueError, match="evaluation call has the ID"):
        content = {**verifier_item.content, "agent_record_id": "e1:0:0:1:0"}
        store.create("acme", [NewItem("coding/e1:0:0:1:0", content, verifier_item.metadata)])


def test_a_trajectory_that_a_verifier_wrote_is_no_scenarios_data(store):
    trajectory = EvaluationTrajectory(0, 0, 1, 0, "trajectory.json", ATIF)
    item = evaluation_trajectory_item("coding", "e1", trajectory)
    assert item.item_id == "coding/e1:0:0:1:verifier:trajectory:0"
    store.create("acme", [item])
    [found] = evaluation_trajectory_items(store, "acme", "coding", "e1", content=True)
    assert (found.content, found.scenarios, found.metadata["evaluation"]["name"]) == (ATIF, {}, "trajectory.json")
    assert list(evaluation_trajectory_items(store, "acme", "other", "e1", content=False)) == []
    for metadata, message in (
        ({**item.metadata, "scenarios": {"coding": "train"}}, "empty scenarios"),
        ({**item.metadata, "origin": {"scenario": "coding", "component": "", "records": []}}, "no origin"),
        ({**item.metadata, "evaluation_id": "e2"}, "evaluation_id"),
        ({**item.metadata, "evaluation": {**item.metadata["evaluation"], "attempt": 0}}, "attempt"),
        ({"kind": "task", "evaluation_id": "e1"}, "only an evaluation call"),
    ):
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem("coding/other", ATIF, metadata)])


@given(st.one_of(st.lists(st.integers()), st.dictionaries(st.sampled_from(["a", "b"]), st.booleans())), st.booleans())
@example([], False)
def test_evaluation_reply_policy_compares_the_json_value_of_copied_metadata(legacy, policy):
    field = "evaluation_requires_unique_reply"
    item = evaluation_call(1, 1, 0)[1]
    # Before the policy bit existed, metadata could use the name for any JSON value.
    metadata = created_metadata("acme", {**item.metadata, field: legacy})
    assert patched_metadata(metadata, {}) == metadata
    assert patched_metadata(metadata, {"note": "ok"})[field] == legacy
    current = {**metadata, field: policy}
    assert patched_metadata(current, {field: policy})[field] is policy
    for other in (not policy, int(policy), None):
        with pytest.raises(ValueError, match="reply policy"):
            patched_metadata(current, {field: other})


def test_the_metadata_of_an_evaluation_call_is_checked(store):
    item = earlier_form(evaluation_call(1, 1, 0)[1])
    origin = item.metadata["origin"]
    call = origin["evaluation"]
    for change, message in (
        ({"scenarios": {"coding": "train"}}, "no scenario"),
        ({"evaluation_id": "e2"}, "evaluation_id"),
        ({"origin": {**origin, "source": "replay"}}, "source"),
        ({"origin": {**origin, "source": "inference"}}, "evaluation"),
        ({"origin": {**origin, "evaluation": {**call, "attempt": 0}}}, "attempt"),
        ({"origin": {**origin, "evaluation": {**call, "index": 7}}}, "evaluation call has the ID"),
        ({"origin": {**origin, "evaluation": {**call, "caller": "judge"}}}, "caller"),
        ({"origin": {**origin, "evaluation": {**call, "label": "x"}}}, "an agent call has no label"),
    ):
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem(item.item_id, item.content, {**item.metadata, **change})])
    assert store.create("acme", [item])[0].inserted
    plain = record_item(conversation("call-1", 1, scenario="coding"))
    with pytest.raises(ValueError, match="evaluation_id"):
        store.create("acme", [NewItem(plain.item_id, plain.content, {**plain.metadata, "evaluation_id": "e1"})])
    explicit = {**plain.metadata, "origin": {**plain.metadata["origin"], "source": "inference"}}
    assert store.create("acme", [NewItem(plain.item_id, plain.content, explicit)])[0].inserted


def run_call(turns: int, session: str, index: int, run_id: str = "r1") -> NewItem:
    """The record item of call ``index`` of session ``session`` of the generation run ``run_id`` of ``coding``: a
    conversation of ``turns`` turns."""
    record = conversation(run_call_id("generation", run_id, session, index), turns, scenario="coding")
    summary = CallSummary(index, "/v1/chat/completions", 200, 10.0 + index, 0.5)
    return run_call_item(replace(record, artifact_id="a1"), "generation", run_id, session, asdict(summary))


def test_a_call_of_a_run_links_only_within_its_session_and_is_no_scenarios_data(store):
    first, second, other_session, other_run = (
        run_call(1, "s1", 0),
        run_call(2, "s1", 1),
        run_call(2, "s2", 0),
        run_call(2, "s1", 0, run_id="r2"),
    )
    evaluation = evaluation_call(2, 1, 0)[1]
    store.create("acme", [first, second, other_session, other_run, evaluation, *calls(1, 2)])
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2)}
    ids = [item.item_id for item in (first, second, other_session, other_run)]
    assert ids == [
        "coding/generation:r1:s1:0",
        "coding/generation:r1:s1:1",
        "coding/generation:r1:s2:0",
        "coding/generation:r2:s1:0",
    ]
    assert store.record_links("acme", [*ids, evaluation.item_id, "coding/call-2"]) == {
        ids[0]: RecordLink(None, entries[1]),
        ids[1]: RecordLink(ids[0], entries[2]),
        # The same messages in another session, another run, an evaluation and the scenario's traffic link apart.
        ids[2]: RecordLink(None, entries[2]),
        ids[3]: RecordLink(None, entries[2]),
        evaluation.item_id: RecordLink(None, entries[2]),
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
    }
    assert store.read("acme", ids[1]).content == second.content
    found = store.query("acme", ItemFilter(kind="record", id_prefix="coding/generation:r1:"), content=False)
    assert [item.item_id for item in found] == ids[:3]
    assert all(item.scenarios == {} for item in found)
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == [
        "coding/call-1",
        "coding/call-2",
    ]
    with pytest.raises(ValueError, match="no scenario"):
        store.update("acme", [ids[0]], {"scenarios": {"coding": "train"}})
    # Pruning deletes and counts the scenario's own calls only.
    assert store.record_retention.prune(0) == 2
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [*ids, evaluation.item_id]


def test_the_metadata_of_a_call_of_a_run_is_checked(store):
    item = run_call(1, "s1", 0)
    origin = item.metadata["origin"]
    call = origin["call"]
    other_id = "call of a run is an inference with the ID"
    for change, message in (
        ({"scenarios": {"coding": "train"}}, "no scenario"),
        ({"evaluation_id": "e1"}, "evaluation_id"),
        ({"origin": {**origin, "source": "Generation"}}, "source"),
        ({"origin": {**origin, "source": "g" * 32}}, "source"),
        ({"origin": {**origin, "source": "inference"}}, "run and call"),
        ({"origin": {key: value for key, value in origin.items() if key != "run"}}, "run and call"),
        ({"origin": {key: value for key, value in origin.items() if key != "call"}}, "run and call"),
        ({"origin": {**origin, "call": {**call, "label": "x"}}}, "origin.call"),
        ({"origin": {**origin, "call": {**call, "status": 99}}}, "status"),
        ({"origin": {**origin, "call": {**call, "duration_s": None}}}, "no call summary"),
        ({"origin": {**origin, "call": {**call, "index": 3}}}, other_id),
        ({"origin": {**origin, "run": {"id": "r1"}}}, "origin.run"),
        ({"origin": {**origin, "run": {"id": "r:1", "session": "s1"}}}, "origin.run"),
        ({"origin": {**origin, "run": {"id": "r1", "session": "s/1"}}}, "origin.run"),
        ({"origin": {**origin, "run": {"id": "r1", "session": "s2"}}}, other_id),
        ({"origin": {**origin, "source": "replay"}}, other_id),
    ):
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem(item.item_id, item.content, {**item.metadata, **change})])
    assert store.create("acme", [item])[0].inserted


def benchmark_task(tmp_path, name: str, *benchmarks: str, **metadata) -> NewItem:
    """The task item ``name`` in ``benchmarks``, with a directory of one file."""
    directory = tmp_path / "tasks" / name
    directory.mkdir(parents=True)
    (directory / "instruction.md").write_text(f"Do {name}.\n")
    return NewItem(name, directory, {"kind": "task", "benchmarks": list(benchmarks), **metadata})


def last_use_sequence(store, scenario: str) -> int:
    """The sequence of the newest use by ``scenario`` of an item of acme, or 0 when it has none."""
    uses = store.uses.page("acme", scenario, kinds=ITEM_KINDS, content=False)
    assert len(uses) < MAX_QUERY_LIMIT, "the page holds every use"
    return uses[-1].sequence if uses else 0


def uses_of(store, scenario: str, after: int = 0, kind: str = "task") -> list[tuple[str, str, str | None]]:
    """Each use by ``scenario`` of an item of ``kind`` of acme after ``after``, in use order: item, split, held set."""
    uses = store.uses.page("acme", scenario, kinds=(kind,), after=after, content=False)
    assert [use.sequence for use in uses] == sorted({use.sequence for use in uses}), "each use has its own sequence"
    return [(use.item.item_id, use.split, use.held_set) for use in uses]


# Fixes: b5996e29b
def test_a_task_with_no_benchmark_key_contributes_to_no_hold(store, tmp_path):
    cases = itertools.count()

    @settings(max_examples=4, deadline=None)
    @given(st.lists(st.booleans(), min_size=2, max_size=6), st.sampled_from(["eval", "train"]))
    @example([True, False], "eval")
    def check(omitted, split):
        suffix = next(cases)
        scenario, benchmark = f"coding-{suffix}", f"math-{suffix}"
        tasks = []
        for i, missing in enumerate(omitted):
            empty = benchmark_task(tmp_path, f"plain-{suffix}-{i}")
            tasks.append(replace(empty, metadata={"kind": "task"}) if missing else empty)
        member = benchmark_task(tmp_path, f"member-{suffix}", benchmark)
        store.create("acme", [*tasks, member])
        for task, missing in zip(tasks, omitted, strict=True):
            metadata = store.read("acme", task.item_id).metadata
            if missing:
                assert "benchmarks" not in metadata
        hold = store.holds.hold("acme", scenario, "benchmark", benchmark, split)
        assert store.holds.of_scenario("acme", scenario) == (replace(hold, item_count=1),)
        assert uses_of(store, scenario) == [(member.item_id, split, benchmark)]
        moved = tasks[0].item_id
        store.update("acme", [moved], {"benchmarks": [benchmark]})
        assert store.holds.of_scenario("acme", scenario) == (replace(hold, item_count=2),)
        assert uses_of(store, scenario) == [(member.item_id, split, benchmark), (moved, split, benchmark)]

    check()


def test_a_scenario_that_holds_a_benchmark_uses_its_tasks_without_a_write_to_them(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "math"), benchmark_task(tmp_path, "sub", "math", "old")])
    store.create("acme", [benchmark_task(tmp_path, "sort", "lists")])
    before = {item.item_id: item.metadata for item in store.query("acme", ItemFilter(kind="task"))}

    held = store.holds.hold("acme", "coding", "benchmark", "math", "train")
    assert held.generation is not None and INSTANCE_ID_PATTERN.fullmatch(held.generation)
    assert held == ScenarioHold("coding", "benchmark", "math", "train", 2, generation=held.generation)

    assert uses_of(store, "coding") == [("add", "train", "math"), ("sub", "train", "math")]
    assert {item.item_id: item.metadata for item in store.query("acme", ItemFilter(kind="task"))} == before
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == ["add", "sub"]
    assert store.uses.splits("acme", "coding", ["add", "sort", "none"]) == {"add": frozenset({"train"})}
    assert store.holds.of_scenario("acme", "coding") == (held,)
    assert store.holds.of_scenario("acme", "other") == () and uses_of(store, "other") == []
    assert store.holds.holders("acme", "benchmark", ["math", "lists"]) == ("coding",)
    assert store.holds.holders("acme", "trajectory_set", ["math"]) == ()
    # The same hold again changes nothing, and another owner's scenario holds nothing of acme.
    last = last_use_sequence(store, "coding")
    store.holds.hold("acme", "coding", "benchmark", "math", "train")
    assert last_use_sequence(store, "coding") == last
    assert store.holds.hold("other", "coding", "benchmark", "math", "train").item_count == 0
    for arguments in (
        ("coding", "benchmark", "", "train"),
        ("", "benchmark", "math", "train"),
        ("coding", "benchmark", "math", "test"),
        ("coding", "set", "math", "train"),
        ("coding", "trajectory_set", "day-1", "eval"),
    ):
        with pytest.raises(ValueError, match="a hold"):
            store.holds.hold("acme", *arguments)


def test_a_task_has_one_use_for_its_own_mark_and_one_for_each_held_benchmark_of_it(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "math", "easy", scenarios={"coding": "eval"})])
    store.holds.hold("acme", "coding", "benchmark", "math", "train")
    store.holds.hold("acme", "coding", "benchmark", "easy", "train")
    # A task in two held benchmarks is there twice, and it can train and be evaluated at the same time.
    assert uses_of(store, "coding") == [("add", "eval", None), ("add", "train", "math"), ("add", "train", "easy")]
    assert store.uses.splits("acme", "coding", ["add"]) == {"add": frozenset({"train", "eval"})}
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == ["add"]

    # A scenario can hold one benchmark in both splits: the holds are apart, and each gives its own use.
    last = last_use_sequence(store, "coding")
    assert store.holds.hold("acme", "coding", "benchmark", "easy", "eval").split == "eval"
    assert uses_of(store, "coding", after=last) == [("add", "eval", "easy")]
    assert [(hold.name, hold.split) for hold in store.holds.of_scenario("acme", "coding")] == [
        ("easy", "eval"),
        ("easy", "train"),
        ("math", "train"),
    ]

    assert store.holds.release("acme", "coding", "benchmark", "math", "train")
    assert not store.holds.release("acme", "coding", "benchmark", "math", "train")
    assert not store.holds.release("acme", "coding", "benchmark", "math", "eval")
    assert store.holds.release("acme", "coding", "benchmark", "easy", "train")
    assert uses_of(store, "coding") == [("add", "eval", None), ("add", "eval", "easy")]
    # The end of a scenario ends its holds, so a new scenario of that name uses nothing.
    assert store.delete_scenario("acme", "coding") == 1
    assert uses_of(store, "coding") == [] and store.holds.of_scenario("acme", "coding") == ()
    assert store.holds.holders("acme", "benchmark", ["easy"]) == ()


def test_a_task_that_joins_or_leaves_a_held_benchmark_joins_or_leaves_the_scenario(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "math"), benchmark_task(tmp_path, "sort")])
    store.holds.hold("acme", "coding", "benchmark", "math", "train")
    store.holds.hold("acme", "review", "benchmark", "math", "eval")
    last = last_use_sequence(store, "coding")

    # A patch of the benchmarks and a new item both give the holding scenarios a use, after the earlier uses.
    store.update("acme", ["sort"], {"benchmarks": ["math", "lists"]})
    store.create("acme", [benchmark_task(tmp_path, "mul", "math")])
    assert uses_of(store, "coding", after=last) == [("sort", "train", "math"), ("mul", "train", "math")]
    assert uses_of(store, "review") == [("add", "eval", "math"), ("sort", "eval", "math"), ("mul", "eval", "math")]
    assert store.holds.of_scenario("acme", "coding")[0].item_count == 3
    # One listing counts each held set: a task of two held benchmarks counts in each, and a set with no task has 0.
    # A task without a benchmarks list is in no benchmark.
    store.create("acme", [NewItem("loose", benchmark_task(tmp_path, "loose").content, {"kind": "task"})])
    store.holds.hold("acme", "coding", "benchmark", "lists", "eval")
    store.holds.hold("acme", "coding", "benchmark", "empty", "train")
    assert [(hold.name, hold.split, hold.item_count) for hold in store.holds.of_scenario("acme", "coding")] == [
        ("empty", "train", 0),
        ("lists", "eval", 1),
        ("math", "train", 3),
    ]
    store.holds.release("acme", "coding", "benchmark", "lists", "eval")
    store.holds.release("acme", "coding", "benchmark", "empty", "train")

    # A patch that leaves the benchmarks keeps the uses of the holds and their sequences.
    kept = store.uses.page("acme", "coding", kinds=("task",), content=False)
    store.update("acme", ["add"], {"scenarios": {"coding": "eval"}, "note": "x"})
    after = store.uses.page("acme", "coding", kinds=("task",), content=False)
    assert [(use.sequence, use.held_set) for use in after if use.held_set] == [
        (use.sequence, use.held_set) for use in kept
    ]
    assert ("add", "eval", None) in uses_of(store, "coding")

    store.update("acme", ["add"], {"benchmarks": []})
    assert ("add", "train", "math") not in uses_of(store, "coding")
    assert [use[0] for use in uses_of(store, "review")] == ["sort", "mul"]
    # A deleted item and replaced files: the uses end, or begin again.
    last = last_use_sequence(store, "coding")
    changed = tmp_path / "changed" / "mul"
    changed.mkdir(parents=True)
    (changed / "instruction.md").write_text("Multiply.\n")
    store.replace_task("acme", "mul", changed)
    assert uses_of(store, "coding", after=last) == [("mul", "train", "math")]
    assert store.delete("acme", "sort")
    assert [use[0] for use in uses_of(store, "review")] == ["mul"]


def test_a_patch_of_the_benchmarks_changes_only_the_uses_of_the_sets_that_a_task_joins_or_leaves(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "math")])
    store.holds.hold("acme", "coding", "benchmark", "math", "train")
    store.holds.hold("acme", "review", "benchmark", "lists", "eval")
    kept = [(use.sequence, use.held_set) for use in store.uses.page("acme", "coding", kinds=("task",))]

    # The task joins a second benchmark: the holder of the first keeps its use, with its sequence.
    store.update("acme", ["add"], {"benchmarks": ["math", "lists"]})
    assert [(use.sequence, use.held_set) for use in store.uses.page("acme", "coding", kinds=("task",))] == kept
    assert uses_of(store, "review") == [("add", "eval", "lists")]

    # The task leaves the first benchmark: the use of its holder ends.
    store.update("acme", ["add"], {"benchmarks": ["lists"]})
    assert uses_of(store, "coding") == []
    assert uses_of(store, "review") == [("add", "eval", "lists")]


def test_a_patch_of_the_benchmarks_waits_only_for_the_holders_of_the_sets_that_change(postgres_config, tmp_path):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        store.create("acme", [benchmark_task(tmp_path, "add", "math")])
        store.task_collections.write("acme", TaskCollection("suite", benchmarks=("math",)))
        store.holds.hold("acme", "coding", "benchmark", "math", "train")
        store.holds.hold("acme", "review", "collection", "suite", "eval")
        with ThreadPoolExecutor(1) as pool, store.transaction() as holder:
            # Another write holds the locks of the holders of the benchmark that the task stays in, one through a
            # collection.
            store.lock_scenarios(holder, "acme", ["coding", "review"])
            assert pool.submit(store.update, "acme", ["add"], {"benchmarks": ["math", "lists"]}).result(timeout=60)
            leaves = pool.submit(store.update, "acme", ["add"], {"benchmarks": ["lists"]})
            with pytest.raises(FutureTimeoutError):
                leaves.result(timeout=0.5)
        assert leaves.result(timeout=60)
        assert uses_of(store, "coding") == [] and uses_of(store, "review") == []


def test_a_scenario_that_holds_a_trajectory_set_uses_its_trajectories(store, tmp_path):
    store.create(
        "acme",
        [trajectory("t1", trajectory_sets=["day-1"]), trajectory("t2", trajectory_sets=["day-2"]), trajectory("t3")],
    )
    # A benchmark with the name of the set is another set: its task is no trajectory.
    store.create("acme", [benchmark_task(tmp_path, "add", "day-1")])
    held = store.holds.hold("acme", "coding", "trajectory_set", "day-1", "train")
    assert held.generation is not None and INSTANCE_ID_PATTERN.fullmatch(held.generation)
    assert held == ScenarioHold("coding", "trajectory_set", "day-1", "train", 1, generation=held.generation)
    assert uses_of(store, "coding", kind="trajectory") == [("t1", "train", "day-1")]
    assert uses_of(store, "coding") == [] and store.read("acme", "t1").scenarios == {}

    # A trajectory joins the set by a patch or by its create, and leaves it with another set.
    last = last_use_sequence(store, "coding")
    store.update("acme", ["t3"], {"trajectory_sets": ["day-1"]})
    store.create("acme", [trajectory("t4", "four", trajectory_sets=["day-1"])])
    assert uses_of(store, "coding", after=last, kind="trajectory") == [
        ("t3", "train", "day-1"),
        ("t4", "train", "day-1"),
    ]
    store.update("acme", ["t1"], {"trajectory_sets": ["day-2"]})
    assert [use[0] for use in uses_of(store, "coding", kind="trajectory")] == ["t3", "t4"]
    assert store.holds.holders("acme", "trajectory_set", ["day-1", "day-2"]) == ("coding",)

    # The scenario holds the benchmark of that name too: the release of the set keeps the task's use.
    store.holds.hold("acme", "coding", "benchmark", "day-1", "eval")
    assert [(hold.kind, hold.item_count) for hold in store.holds.of_scenario("acme", "coding")] == [
        ("benchmark", 1),
        ("trajectory_set", 2),
    ]
    assert store.holds.release("acme", "coding", "trajectory_set", "day-1", "train")
    assert uses_of(store, "coding", kind="trajectory") == [] and uses_of(store, "coding") == [("add", "eval", "day-1")]


def test_a_scenario_that_holds_a_collection_follows_the_benchmarks_of_the_collection(store, tmp_path):
    store.create(
        "acme",
        [
            benchmark_task(tmp_path, "add", "lite"),
            benchmark_task(tmp_path, "sort", "full", "lite"),
            benchmark_task(tmp_path, "sum", "extra"),
        ],
    )
    store.task_collections.write("acme", TaskCollection("coding", benchmarks=("lite",)))
    store.task_collections.write("acme", TaskCollection("all", benchmarks=("extra",), collections=("coding",)))

    # The hold of "all" holds its own benchmark and that of the collection under it. A task counts once.
    held = store.holds.hold("acme", "review", "collection", "all", "eval")
    assert held.generation is not None and INSTANCE_ID_PATTERN.fullmatch(held.generation)
    assert held == ScenarioHold("review", "collection", "all", "eval", 3, generation=held.generation)
    assert uses_of(store, "review") == [("sum", "eval", "extra"), ("add", "eval", "lite"), ("sort", "eval", "lite")]
    assert store.holds.of_scenario("acme", "review") == (held,)
    assert store.holds.holders("acme", "benchmark", ["lite"]) == ("review",)
    assert store.holds.holders("acme", "benchmark", ["full"]) == ()
    assert store.holds.holders("acme", "collection", ["all"]) == ("review",)
    assert store.holds.holders("acme", "collection", ["coding"]) == ()

    # A benchmark that joins the collection under it joins the scenario, in the split of the hold.
    last = last_use_sequence(store, "review")
    store.task_collections.write("acme", TaskCollection("coding", benchmarks=("lite", "full")))
    assert uses_of(store, "review", after=last) == [("sort", "eval", "full")]
    # A task that joins a held benchmark joins the scenario too.
    store.create("acme", [benchmark_task(tmp_path, "mul", "full")])
    assert uses_of(store, "review", after=last)[-1] == ("mul", "eval", "full")
    # A benchmark that leaves the collection leaves the scenario.
    store.task_collections.write("acme", TaskCollection("coding", benchmarks=("full",)))
    assert uses_of(store, "review") == [("sum", "eval", "extra"), ("sort", "eval", "full"), ("mul", "eval", "full")]

    # A benchmark that the scenario holds itself and through the collection gives one use. The release of the
    # collection keeps the benchmark that the scenario holds itself, and a hold in the other split is apart.
    last = last_use_sequence(store, "review")
    store.holds.hold("acme", "review", "benchmark", "full", "eval")
    assert last_use_sequence(store, "review") == last
    store.holds.hold("acme", "review", "collection", "coding", "train")
    assert uses_of(store, "review", after=last) == [("sort", "train", "full"), ("mul", "train", "full")]
    assert store.holds.release("acme", "review", "collection", "all", "eval")
    assert not store.holds.release("acme", "review", "collection", "all", "eval")
    assert uses_of(store, "review") == [
        ("sort", "eval", "full"),
        ("mul", "eval", "full"),
        ("sort", "train", "full"),
        ("mul", "train", "full"),
    ]
    assert [(hold.kind, hold.name, hold.split) for hold in store.holds.of_scenario("acme", "review")] == [
        ("benchmark", "full", "eval"),
        ("collection", "coding", "train"),
    ]

    # A held collection stays until its holds end, and a scenario cannot hold an unknown collection.
    assert store.task_collections.delete("acme", "all")
    with pytest.raises(ValueError, match=r"\['review'\] hold the collection 'coding'"):
        store.task_collections.delete("acme", "coding")
    with pytest.raises(CollectionNotFoundError):
        store.holds.hold("acme", "review", "collection", "missing", "eval")
    assert store.holds.release("acme", "review", "collection", "coding", "train")
    assert store.task_collections.delete("acme", "coding")
    assert uses_of(store, "review") == [("sort", "eval", "full"), ("mul", "eval", "full")]


def test_the_task_counts_of_benchmarks_and_collections_count_a_shared_task_once(store, tmp_path, monkeypatch):
    store.create("acme", [benchmark_task(tmp_path, "t1", "b1", "b2"), benchmark_task(tmp_path, "t2", "b2")])
    counts = {"b1": 1, "b2": 2, "missing": 0}
    assert store.benchmark_counts("acme", list(counts)) == counts
    collections = {"all": ["b1", "b2"], "one": ["b1"], "empty": []}
    assert store.collection_task_counts("acme", collections) == {"all": 2, "one": 1, "empty": 0}
    assert store.collection_counts("acme", []) == ({}, 0)
    assert DataStore.collection_counts(store, "acme", list(counts)) == (counts, 2)

    # The counts of the benchmarks and the count of the distinct tasks come from one state, so they agree.
    collection_count = store.holds.collection_count

    def after_a_write(connection, owner, benchmarks):
        # A store in memory has one connection, so no write can commit between its reads.
        if not isinstance(store, SQLiteDataStore) or store.wal_file is not None:
            store.create("acme", [benchmark_task(tmp_path, "t3", "b2")])
        return collection_count(connection, owner, benchmarks)

    monkeypatch.setattr(store.holds, "collection_count", after_a_write)
    assert store.collection_counts("acme", list(counts)) == (counts, 2)


def test_the_holds_of_a_set_list_direct_holds_and_holds_through_a_collection(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "lite"), benchmark_task(tmp_path, "sort", "lite")])
    store.create("acme", [trajectory("t1", trajectory_sets=["day-1"])])
    store.task_collections.write("acme", TaskCollection("inner", benchmarks=("lite",)))
    store.task_collections.write("acme", TaskCollection("outer", collections=("inner",)))
    store.task_collections.write("acme", TaskCollection("other", benchmarks=("full",)))
    math_lite = store.holds.hold("acme", "math", "benchmark", "lite", "eval")
    math_inner = store.holds.hold("acme", "math", "collection", "inner", "eval")
    store.holds.hold("acme", "code", "collection", "outer", "train")
    store.holds.hold("acme", "code", "collection", "other", "train")
    code_day1 = store.holds.hold("acme", "code", "trajectory_set", "day-1", "train")

    # A direct hold comes before a hold through a collection; a nested collection gives the outer one as via.
    assert store.holds.holds_of_set("acme", "benchmark", "lite") == (
        ScenarioHold("code", "benchmark", "lite", "train", 2, via="outer"),
        ScenarioHold("math", "benchmark", "lite", "eval", 2, generation=math_lite.generation),
        ScenarioHold("math", "benchmark", "lite", "eval", 2, via="inner"),
    )
    # A collection has only its direct holds: "outer" holds "inner" but is no hold of it.
    assert store.holds.holds_of_set("acme", "collection", "inner") == (
        ScenarioHold("math", "collection", "inner", "eval", 2, generation=math_inner.generation),
    )
    assert store.holds.holds_of_set("acme", "trajectory_set", "day-1") == (
        ScenarioHold("code", "trajectory_set", "day-1", "train", 1, generation=code_day1.generation),
    )
    # A held benchmark without items, an unknown set and another owner give the holds that exist, or none.
    assert store.holds.holds_of_set("acme", "benchmark", "full") == (
        ScenarioHold("code", "benchmark", "full", "train", 0, via="other"),
    )
    assert store.holds.holds_of_set("acme", "benchmark", "missing") == ()
    assert store.holds.holds_of_set("acme", "collection", "missing") == ()
    assert store.holds.holds_of_set("other", "benchmark", "lite") == ()
    for kind, name in (("set", "lite"), ("benchmark", "")):
        with pytest.raises(ValueError, match="a hold"):
            store.holds.holds_of_set("acme", kind, name)
    with pytest.raises(ValueError, match="only a benchmark hold"):
        ScenarioHold("math", "collection", "inner", "eval", 2, via="outer")

    # The holders of a set, in both splits or in one.
    assert store.holds.holders("acme", "benchmark", ["lite"]) == ("code", "math")
    assert store.holds.holders("acme", "benchmark", ["lite"], split="train") == ("code",)
    with pytest.raises(ValueError, match="split is one of"):
        store.holds.holders("acme", "benchmark", ["lite"], split="test")

    # A release ends the hold through the collection, and the direct hold stays.
    store.holds.release("acme", "math", "collection", "inner", "eval")
    assert [hold.via for hold in store.holds.holds_of_set("acme", "benchmark", "lite")] == ["outer", None]


def test_collection_counts_batch_more_than_1000_benchmarks_and_count_shared_tasks_once(store, tmp_path):
    from reef.storage.sql.tables import IN_LIST_SIZE

    names = tuple(f"b{index:04d}" for index in range(1005))
    store.create("acme", [benchmark_task(tmp_path, "shared", names[0], names[-1])])
    store.task_collections.write("acme", TaskCollection("wide", benchmarks=names))
    param_counts: list[int] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if isinstance(parameters, (tuple, list, dict)):
            param_counts.append(len(parameters))

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", record)
    try:
        held = store.holds.hold("acme", "math", "collection", "wide", "eval")
        expected = ScenarioHold("math", "collection", "wide", "eval", 1, generation=held.generation)
        assert held == expected
        assert store.holds.of_scenario("acme", "math") == (expected,)
        assert store.holds.holds_of_set("acme", "collection", "wide") == (expected,)
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", record)
    assert param_counts and max(param_counts) <= IN_LIST_SIZE + 10
    assert store.holds.holds_of_set("acme", "benchmark", names[0]) == (
        ScenarioHold("math", "benchmark", names[0], "eval", 1, via="wide"),
    )


def test_a_trajectory_is_in_each_of_its_sets_as_a_task_in_each_of_its_benchmarks(store, tmp_path):
    store.create("acme", [trajectory("t0", trajectory_sets=["a"]), trajectory("t1", trajectory_sets=["a", "b"])])
    store.create("acme", [trajectory("t2", set_id="c"), benchmark_task(tmp_path, "add", "lite", "full")])
    store.create("other", [trajectory("o1", trajectory_sets=["a"])])

    def listed(kind, **page):
        return [(found.name, found.item_count) for found in store.sets("acme", kind, **page)]

    # In name order. set_id is no set: it is metadata like any other key.
    assert listed("trajectory_set") == [("a", 2), ("b", 1)]
    assert listed("benchmark") == [("full", 1), ("lite", 1)]
    (first,) = store.sets("acme", "trajectory_set", limit=1)
    assert (first.metadata["trajectory_sets"], listed("trajectory_set", after_name=first.name)) == (["a"], [("b", 1)])
    assert [item.item_id for item in store.query("acme", ItemFilter(trajectory_set="a"))] == ["t0", "t1"]
    assert [item.item_id for item in store.query("acme", ItemFilter(benchmark="full"))] == ["add"]

    # A scenario that holds both sets uses t1 once through each.
    store.holds.hold("acme", "coding", "trajectory_set", "a", "train")
    store.holds.hold("acme", "coding", "trajectory_set", "b", "train")
    assert sorted(uses_of(store, "coding", kind="trajectory")) == [
        ("t0", "train", "a"),
        ("t1", "train", "a"),
        ("t1", "train", "b"),
    ]
    # A listing for a scenario counts only the items that it uses, each once; a set without one is left out.
    store.update("acme", ["t2"], {"scenarios": {"writing": "train"}, "trajectory_sets": ["a"]})
    assert listed("trajectory_set", scenario="coding") == [("a", 3), ("b", 1)]
    assert listed("trajectory_set", scenario="writing") == [("a", 1)]
    assert listed("trajectory_set", scenario="unused") == []
    store.update("acme", ["t2"], {"scenarios": {"writing": None}, "trajectory_sets": None})
    # t1 leaves a and stays in b; a deleted item leaves its sets.
    store.update("acme", ["t1"], {"trajectory_sets": ["b"]})
    assert sorted(uses_of(store, "coding", kind="trajectory")) == [("t0", "train", "a"), ("t1", "train", "b")]
    assert store.delete("acme", "t0")
    assert listed("trajectory_set") == [("b", 1)]
    assert [(hold.name, hold.item_count) for hold in store.holds.of_scenario("acme", "coding")] == [("a", 0), ("b", 1)]

    for metadata in ({"trajectory_sets": "a"}, {"trajectory_sets": ["a", "a"]}, {"trajectory_sets": [""]}):
        with pytest.raises(ValueError, match="trajectory_sets"):
            store.create("acme", [trajectory("bad", **metadata)])
    with pytest.raises(ValueError, match=r"only a trajectory item has metadata\.trajectory_sets"):
        store.create("acme", [benchmark_task(tmp_path, "sub", trajectory_sets=["a"])])
    with pytest.raises(ValueError, match="kind"):
        store.sets("acme", "trajectory")


def test_a_listing_of_sets_gives_each_set_and_each_stored_set_once_in_name_order(store):
    store.create("acme", [trajectory("old", trajectory_sets=["older"])])
    # One trajectory is the first item of six sets. "é" follows "z" by code point.
    tied = ["b", "a", "é", "B", "z", "c"]
    store.create("acme", [trajectory("shared", trajectory_sets=tied)])
    # Stored sets without an item are in the listing too, between the others, and a stored set with items is once.
    for name in ("aa", "y", "older"):
        store.stored_sets.create("acme", "trajectory_set", name=name, source_key=f"source-{name}")
    in_order = sorted([*tied, "older", "aa", "y"])
    listed = store.sets("acme", "trajectory_set")
    assert [found.name for found in listed] == in_order
    empty = listed[in_order.index("aa")]
    assert (empty.item_count, empty.first_sequence, empty.metadata, empty.stored.source_key) == (
        0,
        None,
        None,
        "source-aa",
    )
    older = listed[in_order.index("older")]
    assert (older.item_count, older.stored.source_key) == (1, "source-older")
    assert listed[in_order.index("a")].stored is None

    for limit in (1, 2, 6, 9):
        names, after_name = [], None
        while page := store.sets("acme", "trajectory_set", after_name=after_name, limit=limit):
            names += [found.name for found in page]
            after_name = page[-1].name
        assert names == in_order, limit

    # The filters keep sets by name, by source key, and by the items of a scenario.
    named = store.sets("acme", "trajectory_set", names=["y", "a", "unknown"])
    assert [(found.name, found.item_count) for found in named] == [("a", 1), ("y", 0)]
    assert [found.name for found in store.sets("acme", "trajectory_set", source_key="source-older")] == ["older"]
    assert store.sets("acme", "trajectory_set", source_key="source-older", names=["a"]) == ()
    assert store.sets("acme", "trajectory_set", source_key="unknown") == ()
    store.holds.hold("acme", "coding", "trajectory_set", "older", "train")
    store.holds.hold("acme", "coding", "trajectory_set", "y", "train")
    assert [found.name for found in store.sets("acme", "trajectory_set", scenario="coding")] == ["older"]
    assert store.sets("acme", "benchmark") == ()
    for bad in ({"after_name": ""}, {"names": "a"}, {"names": [""]}, {"source_key": ""}, {"limit": 0}):
        with pytest.raises(ValueError):
            store.sets("acme", "trajectory_set", **bad)
    with pytest.raises(ValueError, match="at most"):
        store.sets("acme", "trajectory_set", names=[f"n{index}" for index in range(1001)])


def test_a_store_upgrades_the_uses_of_version_4_to_the_order_of_their_items(open_durable_store):
    def read(store):
        """What the store gives for the uses of coding: the records and items in item order, their counts, and the
        newest record of coding."""
        return (
            [item.item_id for item in store.query("acme", ItemFilter(kind="record", scenario="coding"))],
            [
                item.item_id
                for item in store.query("acme", ItemFilter(kind="record", scenario="coding", origin="coding"))
            ],
            [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"), content=False)],
            store.count("acme", ItemFilter(scenario="coding")),
            store.count("acme", ItemFilter(kind="record", scenario="coding", origin="coding"), after=1),
            store.last_sequence("acme", ItemFilter(kind="record", scenario="coding", origin="coding")),
        )

    with closing(open_durable_store()) as store:
        store.create("acme", [record_item(conversation("other", 1, scenario="review"))])
        store.create("acme", calls(1, 2))
        # coding uses t1 twice: through its own metadata and through the held set a.
        store.create("acme", [trajectory("t1", scenarios={"coding": "train"}, trajectory_sets=["a"])])
        store.holds.hold("acme", "coding", "trajectory_set", "a", "train")
        store.update("acme", ["review/other"], {"scenarios": {"coding": "train"}})
        before = read(store)
        assert before == (
            ["review/other", "coding/call-1", "coding/call-2"],
            ["coding/call-1", "coding/call-2"],
            ["review/other", "coding/call-1", "coding/call-2", "t1"],
            4,
            2,
            store.read("acme", "coding/call-2").sequence,
        )
        schema = store.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.transaction() as connection:
            # A database of version 4: the uses have no item sequence, retention has no partial index, and a use
            # of an item that no longer exists remains.
            for index in ("data_item_use_by_item", "data_item_of_inference", "data_record_node_scenario_bytes"):
                connection.exec_driver_sql(f"DROP INDEX {prefix}{index}")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_item_use DROP COLUMN item_sequence")
            connection.exec_driver_sql(
                f"INSERT INTO {prefix}data_item_use (owner, item_id, scenario, held_set, split)"
                " VALUES ('acme', 'gone', 'coding', '', 'train')"
            )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 4")
    with closing(open_durable_store()) as store:
        assert read(store) == before
        uses = store.uses_table
        with store.transaction(read_only=True) as connection:
            assert connection.execute(select(func.count()).where(uses.c.item_id == "gone")).scalar_one() == 0
            tables = sqlalchemy.inspect(connection)
            assert "data_item_use_by_item" in {
                index["name"] for index in tables.get_indexes(USES_TABLE, schema=schema)
            }
            nodes = {index["name"] for index in tables.get_indexes("data_record_node", schema=schema)}
            assert "data_record_node_scenario_bytes" in nodes
            versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
            assert versions.fetchall() == [(14,)]
        # A new use after the upgrade has its item's sequence too.
        store.create("acme", calls(3))
        assert read(store)[1] == ["coding/call-1", "coding/call-2", "coding/call-3"]


def test_a_stored_set_has_its_own_id_and_needs_no_item(store):
    made, created = store.stored_sets.create(
        "acme", "trajectory_set", attributes={"title": "Week 43", "source": {"kind": "upload"}}
    )
    assert created and len(made.name) == 36 and made.source_key is None
    assert made.attributes == {"title": "Week 43", "source": {"kind": "upload"}}
    # The set exists with no item, and the listing shows it with no item.
    assert store.stored_sets.read("acme", "trajectory_set") == (made,)
    assert [(found.name, found.item_count, found.stored) for found in store.sets("acme", "trajectory_set")] == [
        (made.name, 0, made)
    ]
    # Another owner and another kind have their own sets.
    assert (
        store.stored_sets.read("other", "trajectory_set") == () and store.stored_sets.read("acme", "benchmark") == ()
    )

    # An item joins the set by its name, as it joins a set that has no stored object.
    store.create("acme", [trajectory("t1", trajectory_sets=[made.name]), trajectory("t2", trajectory_sets=["day-1"])])
    assert [found.name for found in store.sets("acme", "trajectory_set")] == sorted(["day-1", made.name])
    assert store.stored_sets.read("acme", "trajectory_set", names=["day-1", made.name]) == (made,)

    # A create with a name that exists writes nothing and gives the set that exists.
    again, created = store.stored_sets.create("acme", "trajectory_set", name=made.name, attributes={"title": "Other"})
    assert not created and again == made


def test_the_writers_of_one_source_get_one_set(store):
    first, created = store.stored_sets.create(
        "acme", "trajectory_set", source_key="evaluation:e1", attributes={"title": "E1"}
    )
    assert created and first.source_key == "evaluation:e1"
    second, created = store.stored_sets.create(
        "acme", "trajectory_set", source_key="evaluation:e1", attributes={"title": "No"}
    )
    assert not created and second == first
    assert store.stored_sets.read("acme", "trajectory_set", source_key="evaluation:e1") == (first,)
    assert store.stored_sets.read("acme", "trajectory_set", source_key="evaluation:e2") == ()
    # The same source key of another kind or owner is another set, and many sets have no source key.
    other, created = store.stored_sets.create("other", "trajectory_set", source_key="evaluation:e1")
    assert created and other.name != first.name
    assert store.stored_sets.create("acme", "benchmark", source_key="evaluation:e1")[1]
    plain = [store.stored_sets.create("acme", "trajectory_set")[0] for _ in range(2)]
    assert len({first.name, *(each.name for each in plain)}) == 3

    # A set that existed under a name keeps the name when a source takes it.
    named, created = store.stored_sets.create(
        "acme", "trajectory_set", name="samples:coding", source_key="samples:coding"
    )
    assert created and named.name == "samples:coding"
    assert store.stored_sets.create("acme", "trajectory_set", source_key="samples:coding") == (named, False)
    # A name and a source key of two different sets do not make one create.
    with pytest.raises(ValueError, match="two sets"):
        store.stored_sets.create("acme", "trajectory_set", name=plain[0].name, source_key="evaluation:e1")


def test_an_update_replaces_the_attributes_of_a_stored_set(store):
    made, _ = store.stored_sets.create("acme", "trajectory_set", attributes={"title": "Draft", "note": 1})
    assert made.revision == 1
    assert INSTANCE_ID_PATTERN.fullmatch(made.instance_id)
    assert made.etag == f'"{made.instance_id}:1"'
    assert made.to_json()["instance_id"] == made.instance_id
    changed = store.stored_sets.update("acme", "trajectory_set", made.name, {"title": "Final"})
    assert changed == replace(made, attributes={"title": "Final"}, revision=2)
    assert store.stored_sets.read("acme", "trajectory_set") == (changed,)
    # An accepted update increments revision even when attributes are unchanged.
    same = store.stored_sets.update(
        "acme",
        "trajectory_set",
        made.name,
        {"title": "Final"},
        expected_revision=2,
        expected_instance_id=made.instance_id,
    )
    assert same == replace(changed, revision=3)
    with pytest.raises(SetRevisionConflictError, match="revision 3, not 2"):
        store.stored_sets.update("acme", "trajectory_set", made.name, {"title": "Stale"}, expected_revision=2)
    with pytest.raises(SetRevisionConflictError, match=same.etag):
        store.stored_sets.update(
            "acme",
            "trajectory_set",
            made.name,
            {"title": "Stale"},
            expected_revision=3,
            expected_instance_id="other-instance",
        )
    assert store.stored_sets.read("acme", "trajectory_set") == (same,)
    assert store.stored_sets.update("acme", "trajectory_set", "unknown", {}) is None
    with pytest.raises(SetRevisionConflictError, match="is absent, not at revision 1"):
        store.stored_sets.update("acme", "trajectory_set", "unknown", {}, expected_revision=1)
    with pytest.raises(SetRevisionConflictError, match=r'absent, not "other-instance:1"'):
        store.stored_sets.update(
            "acme",
            "trajectory_set",
            "unknown",
            {},
            expected_revision=1,
            expected_instance_id="other-instance",
        )
    assert store.stored_sets.update("acme", "benchmark", made.name, {}) is None
    for invalid in (0, -1, True, "1"):
        with pytest.raises(ValueError, match="revision"):
            StoredSet("trajectory_set", "s", None, {}, 1.0, revision=invalid)
        with pytest.raises(ValueError, match="expected_revision"):
            store.stored_sets.update("acme", "trajectory_set", made.name, {}, expected_revision=invalid)
        with pytest.raises(ValueError, match="expected_revision"):
            store.stored_sets.delete("acme", "trajectory_set", made.name, expected_revision=invalid)
    for bad_instance in ("", "a:b", "a b", "a/b", 123):
        with pytest.raises(ValueError, match="instance_id"):
            StoredSet("trajectory_set", "s", None, {}, 1.0, instance_id=bad_instance)
        with pytest.raises(ValueError, match="expected_instance_id"):
            store.stored_sets.update(
                "acme", "trajectory_set", made.name, {}, expected_revision=3, expected_instance_id=bad_instance
            )
        with pytest.raises(ValueError, match="expected_instance_id"):
            store.stored_sets.delete(
                "acme", "trajectory_set", made.name, expected_revision=3, expected_instance_id=bad_instance
            )
    with pytest.raises(ValueError, match="requires expected_revision"):
        store.stored_sets.update("acme", "trajectory_set", made.name, {}, expected_instance_id=made.instance_id)
    with pytest.raises(ValueError, match="requires expected_revision"):
        store.stored_sets.delete("acme", "trajectory_set", made.name, expected_instance_id=made.instance_id)


def test_deleting_a_stored_set_checks_revision_items_holds_and_collections(store, tmp_path):
    assert store.stored_sets.delete("acme", "benchmark", "missing") is False
    with pytest.raises(SetRevisionConflictError, match="is absent, not at revision 1"):
        store.stored_sets.delete("acme", "benchmark", "missing", expected_revision=1)

    # Empty, unreferenced stored set: stale revision fails with 412, matching validator deletes it.
    empty, _ = store.stored_sets.create("acme", "benchmark", name="empty")
    assert empty.revision == 1
    with pytest.raises(SetRevisionConflictError):
        store.stored_sets.delete("acme", "benchmark", "empty", expected_revision=2)
    assert (
        store.stored_sets.delete(
            "acme", "benchmark", "empty", expected_revision=1, expected_instance_id=empty.instance_id
        )
        is True
    )
    assert store.stored_sets.delete("acme", "benchmark", "empty") is False
    assert store.stored_sets.read("acme", "benchmark", names=["empty"]) == ()

    # Recreating the same name assigns a new instance_id; the deleted incarnation's validator fails.
    recreated, created = store.stored_sets.create("acme", "benchmark", name="empty", attributes={"title": "New"})
    assert created and recreated.revision == 1 and recreated.instance_id != empty.instance_id
    with pytest.raises(SetRevisionConflictError):
        store.stored_sets.update(
            "acme",
            "benchmark",
            "empty",
            {"title": "Old"},
            expected_revision=1,
            expected_instance_id=empty.instance_id,
        )
    with pytest.raises(SetRevisionConflictError):
        store.stored_sets.delete(
            "acme", "benchmark", "empty", expected_revision=1, expected_instance_id=empty.instance_id
        )
    assert store.stored_sets.read("acme", "benchmark", names=["empty"]) == (recreated,)

    # Reef-managed workflow sets cannot be deleted even when empty and unreferenced.
    for protected_name, source_key in (
        ("marker-round", "recipe-round:s:run1:k1"),
        ("marker-run", "recipe-run:s:run1"),
        ("marker-samples", "samples:s"),
    ):
        marker, _ = store.stored_sets.create("acme", "trajectory_set", name=protected_name, source_key=source_key)
        with pytest.raises(SetRevisionConflictError):
            store.stored_sets.delete(
                "acme",
                "trajectory_set",
                protected_name,
                expected_revision=marker.revision + 1,
                expected_instance_id=marker.instance_id,
            )
        with pytest.raises(SetInUseError, match="managed by a Reef workflow"):
            store.stored_sets.delete("acme", "trajectory_set", protected_name)
        assert store.stored_sets.read("acme", "trajectory_set", names=[protected_name]) == (marker,)
    custom, _ = store.stored_sets.create("acme", "trajectory_set", name="custom", source_key="custom:1")
    assert store.stored_sets.delete("acme", "trajectory_set", custom.name) is True

    # Implicit set with items (no stored row): expected_revision fails with 412; unconditional delete raises 409.
    store.create("acme", [benchmark_task(tmp_path, "t1", "implicit")])
    with pytest.raises(SetRevisionConflictError, match="absent"):
        store.stored_sets.delete("acme", "benchmark", "implicit", expected_revision=1)
    with pytest.raises(SetInUseError, match=r"1 item\(s\)"):
        store.stored_sets.delete("acme", "benchmark", "implicit")
    # Soft-deleting the last item of an implicit set still blocks deletion until purged (412 still precedes 409).
    assert store.delete("acme", "t1")
    with pytest.raises(SetRevisionConflictError, match="absent"):
        store.stored_sets.delete("acme", "benchmark", "implicit", expected_revision=1)
    with pytest.raises(SetInUseError, match=r"1 restorable deleted item\(s\) \(purge them first\)"):
        store.stored_sets.delete("acme", "benchmark", "implicit")
    assert store.deleted_items.purge("acme", "t1") is True
    assert store.stored_sets.delete("acme", "benchmark", "implicit") is False

    # Implicit set held directly with no items is still protected.
    store.holds.hold("acme", "coding", "benchmark", "held-only", "eval")
    with pytest.raises(SetInUseError, match="held by scenario"):
        store.stored_sets.delete("acme", "benchmark", "held-only")

    # Stored benchmark blocked by item, direct hold, nested collection hold, and collection reference.
    bench, _ = store.stored_sets.create("acme", "benchmark", name="bench")
    store.create("acme", [benchmark_task(tmp_path, "t2", "bench")])
    store.holds.hold("acme", "direct-s", "benchmark", "bench", "eval")
    store.task_collections.write("acme", TaskCollection("inner", benchmarks=("bench",)))
    store.task_collections.write("acme", TaskCollection("outer", collections=("inner",)))
    store.holds.hold("acme", "indirect-s", "collection", "outer", "eval")
    with pytest.raises(SetRevisionConflictError):
        store.stored_sets.delete("acme", "benchmark", "bench", expected_revision=bench.revision + 1)
    with pytest.raises(SetInUseError) as failure:
        store.stored_sets.delete("acme", "benchmark", "bench", expected_revision=1)
    message = str(failure.value)
    assert "1 item(s)" in message
    assert "direct-s" in message
    assert "indirect-s (via outer)" in message
    assert "inner" in message

    # Soft-deleting the item and removing holds still leave both the deleted item and collection reference blocking.
    assert store.delete("acme", "t2")
    assert store.holds.release("acme", "direct-s", "benchmark", "bench", "eval")
    assert store.holds.release("acme", "indirect-s", "collection", "outer", "eval")
    with pytest.raises(SetInUseError) as blocked:
        store.stored_sets.delete("acme", "benchmark", "bench")
    assert "restorable deleted item" in str(blocked.value)
    assert "named by collection" in str(blocked.value)
    store.task_collections.write("acme", TaskCollection("inner", benchmarks=()))
    with pytest.raises(SetInUseError, match=r"1 restorable deleted item\(s\) \(purge them first\)"):
        store.stored_sets.delete("acme", "benchmark", "bench", expected_revision=1)
    assert store.deleted_items.purge("acme", "t2") is True
    assert store.stored_sets.delete("acme", "benchmark", "bench", expected_revision=1) is True

    # Collections only reference benchmarks, not trajectory sets of the same name.
    store.task_collections.write("acme", TaskCollection("named", benchmarks=("shared",)))
    store.stored_sets.create("acme", "trajectory_set", name="shared")
    assert store.stored_sets.delete("acme", "trajectory_set", "shared") is True

    # ListedSet JSON exposes revision for stored sets and null for implicit sets.
    listed_set, _ = store.stored_sets.create("acme", "trajectory_set", name="rev-set")
    store.stored_sets.update("acme", "trajectory_set", listed_set.name, {"title": "Updated"})
    store.create("acme", [trajectory("tr-implicit", trajectory_sets=["plain"])])
    by_name = {item.name: item.to_json() for item in store.sets("acme", "trajectory_set")}
    assert by_name["rev-set"]["revision"] == 2
    assert by_name["plain"]["revision"] is None


def test_a_stored_set_refuses_what_is_no_set(store):
    for kind, arguments, message in (
        ("group", {}, "kind"),
        ("trajectory_set", {"name": ""}, "name"),
        ("trajectory_set", {"source_key": ""}, "source_key"),
        ("trajectory_set", {"attributes": {"title": ""}}, "title"),
        ("trajectory_set", {"attributes": {"source": {"kind": ""}}}, "source"),
        ("trajectory_set", {"attributes": {"source": "upload"}}, "source"),
        ("trajectory_set", {"attributes": {"text": "x" * 20000}}, "bytes"),
        ("trajectory_set", {"attributes": {"when": {1, 2}}}, "JSON object"),
    ):
        with pytest.raises(ValueError, match=message):
            store.stored_sets.create("acme", kind, **arguments)
    assert store.stored_sets.read("acme", "trajectory_set") == ()


def test_an_item_create_stores_only_while_each_expected_set_instance_is_current(store, tmp_path):
    day, _ = store.stored_sets.create("acme", "trajectory_set", name="day-1")
    math, _ = store.stored_sets.create("acme", "benchmark", name="math")
    current = {"trajectory_set": {"day-1": day.instance_id}}

    # Match: the items are stored.
    stored = store.create("acme", [trajectory("t1", trajectory_sets=["day-1"])], expected_instance_ids=current)
    assert [item.item_id for item in stored] == ["t1"] and stored[0].inserted
    task = benchmark_task(tmp_path, "add", "math")
    store.create("acme", [task], expected_instance_ids={"benchmark": {"math": math.instance_id}})
    assert store.read("acme", "add") is not None

    # Mismatch, an absent set, and a set that was deleted and made again: nothing is stored.
    gone, _ = store.stored_sets.create("acme", "trajectory_set", name="day-2")
    assert store.stored_sets.delete("acme", "trajectory_set", "day-2")
    again, _ = store.stored_sets.create("acme", "trajectory_set", name="day-2")
    assert again.instance_id != gone.instance_id
    for name, instance_id, state in (
        ("day-1", "other", f"instance {day.instance_id!r}"),
        ("day-3", day.instance_id, "absent"),
        ("day-2", gone.instance_id, f"instance {again.instance_id!r}"),
    ):
        expected = {"trajectory_set": {name: instance_id}}
        with pytest.raises(SetRevisionConflictError, match=state) as refused:
            store.create(
                "acme", [trajectory("t2", trajectory_sets=sorted({name, "day-1"}))], expected_instance_ids=expected
            )
        assert refused.value.status == 412 and refused.value.code == "precondition_failed"
        assert not refused.value.retryable and store.read("acme", "t2") is None
    # An item that is stored already is checked too: a retry to a replaced set is refused.
    with pytest.raises(SetRevisionConflictError):
        store.create(
            "acme",
            [trajectory("t1", trajectory_sets=["day-1"])],
            expected_instance_ids={"trajectory_set": {"day-1": "other"}},
        )

    # No expected instance checks nothing, also for a set that only the metadata of its items names.
    store.create("acme", [trajectory("t3", trajectory_sets=["day-3"])])
    assert store.read("acme", "t3") is not None

    # A set that no item of the create is in, and a value of another form, are refused before the write.
    for expected, message in (
        ({"trajectory_set": {"day-9": day.instance_id}}, "no item of the write is in"),
        ({"benchmark": {"day-1": day.instance_id}}, "no item of the write is in"),
        ({}, "at least one set kind"),
        ({"group": {"day-1": day.instance_id}}, "set kind"),
        ({"trajectory_set": {}}, "at least one set"),
        ({"trajectory_set": {"day-1": "a b"}}, "instance ID"),
        ({"trajectory_set": {"": day.instance_id}}, "non-empty string"),
    ):
        with pytest.raises(ValueError, match=message):
            store.create("acme", [trajectory("t4", trajectory_sets=["day-1"])], expected_instance_ids=expected)
    assert store.read("acme", "t4") is None


def test_a_hold_is_made_only_while_its_expected_set_instance_is_current(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "math"), benchmark_task(tmp_path, "sub", "plain")])
    math, _ = store.stored_sets.create("acme", "benchmark", name="math")

    held = store.holds.hold("acme", "coding", "benchmark", "math", "train", expected_instance_id=math.instance_id)
    assert held.generation is not None and INSTANCE_ID_PATTERN.fullmatch(held.generation)
    assert held == ScenarioHold("coding", "benchmark", "math", "train", 1, generation=held.generation)

    # Mismatch, or an absent set: no hold and no use begins.
    for name, instance_id, state in (
        ("math", "other", f"instance {math.instance_id!r}"),
        ("plain", math.instance_id, "absent"),
    ):
        with pytest.raises(SetRevisionConflictError, match=state) as refused:
            store.holds.hold("acme", "coding", "benchmark", name, "eval", expected_instance_id=instance_id)
        assert refused.value.status == 412 and not refused.value.retryable
    assert store.holds.of_scenario("acme", "coding") == (held,)
    assert uses_of(store, "coding") == [("add", "train", "math")]

    # A trajectory set has an instance too; a collection does not.
    day, _ = store.stored_sets.create("acme", "trajectory_set", name="day-1")
    hold = store.holds.hold("acme", "review", "trajectory_set", "day-1", "train", expected_instance_id=day.instance_id)
    assert hold.kind == "trajectory_set"
    store.task_collections.write("acme", TaskCollection("all", ("math",)))
    for kind, name, instance_id, message in (
        ("collection", "all", math.instance_id, "only a hold of a benchmark or a trajectory_set"),
        ("benchmark", "math", "a b", "set_instance_id matches"),
    ):
        with pytest.raises(ValueError, match=message):
            store.holds.hold("acme", "other", kind, name, "train", expected_instance_id=instance_id)
    assert store.holds.of_scenario("acme", "other") == ()

    # No expected instance checks nothing, also for a set that only the metadata of its items names.
    assert store.holds.hold("acme", "coding", "benchmark", "plain", "eval").item_count == 1


def test_ordered_request_lookup_upgrades_existing_nodes_and_preserves_parent_links(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", calls(1, 2))
        schema = store.nodes_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.transaction() as connection:
            connection.exec_driver_sql(f"DROP INDEX {prefix}data_record_node_by_request_sequence")
            connection.exec_driver_sql(f"DROP INDEX {prefix}data_record_node_by_reply_sequence")
            connection.exec_driver_sql(
                f"CREATE INDEX data_record_node_by_prefix ON {prefix}data_record_node (owner,scenario,list_sha256)"
            )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 13")

    for _ in range(2):
        with closing(open_durable_store()) as store:
            with store.transaction(read_only=True) as connection:
                indexes = {
                    index["name"]: index["column_names"]
                    for index in sqlalchemy.inspect(connection).get_indexes("data_record_node", schema=schema)
                }
                assert "data_record_node_by_prefix" not in indexes
                shared = ["owner", "scenario", "list_sha256"]
                assert indexes["data_record_node_by_request_sequence"] == [*shared, "node_sequence"]
                assert indexes["data_record_node_by_reply_sequence"] == [*shared, "reply_sha256", "node_sequence"]
            assert store.record_links("acme", ["coding/call-2"])["coding/call-2"].parent == "coding/call-1"
            assert store.read("acme", "coding/call-2").content == calls(2)[0].content


def test_the_first_request_and_one_resent_reply_take_bounded_sqlite_work_as_retries_grow():
    """Count SQLite VM steps, avoiding wall clock noise and covering a non-newest reply lookup."""
    with closing(LocalTaskFileStore(None)) as files, closing(SQLiteDataStore(None, files)) as store:
        with store.transaction(read_only=True) as connection:
            sqlite = connection.connection.driver_connection

        def retry(index):
            record = conversation(f"try-{index}", 1, scenario="coding")
            record.payload["response"]["choices"][0]["message"]["content"] = f"answer {index}"
            return record_item(record)

        def probes():
            first = retry(0)
            later = conversation("next", 3, scenario="coding")
            later.payload["messages"][2]["content"] = "answer 1"
            steps = 0

            def count():
                nonlocal steps
                steps += 1
                return 0

            sqlite.set_progress_handler(count, 10)
            try:
                for item in (first, record_item(later)):
                    store.item_writes.prepare_create("acme", [item], None)
            finally:
                sqlite.set_progress_handler(None, 0)
            return steps

        store.create("acme", [retry(1), retry(2)])
        sparse = probes()
        store.create("acme", [retry(index) for index in range(3, 1003)])
        crowded = probes()
        assert sparse > 0 and crowded <= 2 * sparse + 10


def test_creates_written_together_find_the_parents_that_each_needs(store):
    """A create read its candidates before two calls of one request were stored; a later create read them after,
    for a call that continues the newest. In the same transaction the first create still finds the older call
    whose reply it resends, and an equal request reuses the first copy."""

    def responses_call(record_id: str, messages: list[dict[str, object]], reply: str) -> NewItem:
        output = [{"type": "message", "role": "assistant", "content": reply}]
        return record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={"model": "m", "input": messages, "response": {"output": output}},
                agent_record_id=record_id,
            )
        )

    task = [{"role": "user", "content": "task"}]
    resent = [*task, {"type": "message", "role": "assistant", "content": "older reply"}, *task]
    writes = store.item_writes
    early = writes.prepare_create("acme", [responses_call("resends", resent, "last")], None)
    store.create("acme", [responses_call("older", task, "older reply")])
    store.create("acme", [responses_call("newest", task, "newest reply")])
    follows = [*task, {"type": "message", "role": "assistant", "content": "newest reply"}, *task]
    late = writes.prepare_create(
        "acme", [responses_call("repeats", task, "again"), responses_call("follows", follows, "last")], None
    )
    group = ("acme", frozenset({"coding"}))
    writes.waiting[group] = [early, late]
    writes.commit_group(group)
    assert not writes.waiting
    links = store.record_links("acme", ["coding/resends", "coding/repeats", "coding/follows"])
    assert links["coding/resends"].parent == "coding/older"
    assert links["coding/repeats"].parent == "coding/older"
    assert links["coding/follows"].parent == "coding/newest"


def test_creates_written_together_do_not_read_the_other_calls_on_fresh_sqlite(tmp_path):
    """The transaction of two creates reads their candidates again, among the nodes before the new ones. It finds
    them by their requests, so its work does not grow with the calls of other conversations."""

    def call(topic: str, message_count: int) -> NewItem:
        messages = [{"role": "user", "content": f"{topic} {index}"} for index in range(message_count)]
        return record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={"model": "m", "messages": messages, "response": {}},
                agent_record_id=f"{topic}-{message_count}",
            )
        )

    with closing(SQLiteDataStore(None, LocalTaskFileStore(tmp_path))) as store:
        with store.transaction(read_only=True) as connection:
            sqlite = connection.connection.driver_connection
        writes = store.item_writes
        group = ("acme", frozenset({"coding"}))

        def write_two_together(topic: str) -> int:
            store.create("acme", [call(topic, 1)])
            writes.waiting[group] = [writes.prepare_create("acme", [call(topic, count)], None) for count in (2, 3)]
            progress = 0

            def count() -> int:
                nonlocal progress
                progress += 1
                return 0

            sqlite.set_progress_handler(count, 100)
            try:
                writes.commit_group(group)
            finally:
                sqlite.set_progress_handler(None, 0)
            links = store.record_links("acme", [f"coding/{topic}-2", f"coding/{topic}-3"])
            assert [link.parent for link in links.values()] == [f"coding/{topic}-1", f"coding/{topic}-2"]
            return progress

        sparse = write_two_together("first")
        store.create("acme", [call(f"other-{index}", 1) for index in range(2000)])
        crowded = write_two_together("second")
        assert crowded <= 2 * sparse + 10


def test_a_stale_set_instance_in_a_shared_transaction_refuses_only_its_own_create(store, monkeypatch):
    day, _ = store.stored_sets.create("acme", "trajectory_set", name="day-1")
    writes = store.item_writes
    batch_sizes = []
    commit_creates = writes.commit_creates

    def counted(owner, batch):
        batch_sizes.append(len(batch))
        return commit_creates(owner, batch)

    monkeypatch.setattr(writes, "commit_creates", counted)
    # Three creates wait in one group, so that one transaction takes them all.
    group = ("acme", frozenset())
    writes.waiting[group] = [
        writes.prepare_create(
            "acme",
            [trajectory(f"t{index}", trajectory_sets=["day-1"])],
            None,
            {"trajectory_set": {"day-1": instance_id}},
        )
        for index, instance_id in enumerate((day.instance_id, "other", day.instance_id))
    ]
    pending = list(writes.waiting[group])
    writes.commit_group(group)

    # The shared transaction fails, and each create is then written alone.
    assert batch_sizes == [3, 1, 1, 1]
    assert isinstance(pending[1].outcome, SetRevisionConflictError)
    assert [item.item_id for item in pending[0].outcome + pending[2].outcome] == ["t0", "t2"]
    assert {item.item_id for item in store.query("acme", ItemFilter(kind="trajectory"))} == {"t0", "t2"}
    assert not writes.waiting


def test_concurrent_creates_of_one_source_make_one_set(open_durable_store):
    with closing(open_durable_store()) as store, ThreadPoolExecutor(max_workers=8) as pool:
        made = list(
            pool.map(
                lambda _: store.stored_sets.create("acme", "trajectory_set", source_key="traffic:coding"), range(16)
            )
        )
        assert len({stored.name for stored, _ in made}) == 1
        assert sum(created for _, created in made) == 1
        assert len(store.stored_sets.read("acme", "trajectory_set")) == 1


def test_items_join_a_set_and_keep_their_other_sets(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "lite"), benchmark_task(tmp_path, "sub"), trajectory("t0")])
    store.holds.hold("acme", "coding", "benchmark", "full", "train")
    joined = store.join_set("acme", "benchmark", "full", ["add", "sub"])
    assert [item.metadata["benchmarks"] for item in joined] == [["lite", "full"], ["full"]]
    assert store.join_set("acme", "benchmark", "full", ["add", "sub"]) == joined
    assert [item.item_id for item in store.query("acme", ItemFilter(benchmark="full"))] == ["add", "sub"]
    assert sorted(uses_of(store, "coding", kind="task")) == [("add", "train", "full"), ("sub", "train", "full")]
    # All or none: an unknown item, or one that no benchmark has.
    with pytest.raises(ItemNotFoundError):
        store.join_set("acme", "benchmark", "third", ["add", "missing"])
    with pytest.raises(ValueError, match="only a task item"):
        store.join_set("acme", "benchmark", "third", ["add", "t0"])
    for kind, name in (("collection", "third"), ("benchmark", "")):
        with pytest.raises(ValueError, match="a set's"):
            store.join_set("acme", kind, name, ["add"])
    assert store.query("acme", ItemFilter(benchmark="third")) == ()


def test_a_list_change_adds_and_removes_values_and_keeps_the_other_metadata(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "lite", "old", note="keep"), trajectory("t0")])
    store.holds.hold("acme", "coding", "benchmark", "full", "train")
    store.holds.hold("acme", "coding", "benchmark", "old", "eval")
    changes = {"benchmarks": ListChange(added=("full", "lite"), removed=("old",)), "tags": ListChange(added=("a",))}
    (changed,) = store.update_lists("acme", ["add"], changes)
    assert changed.metadata["benchmarks"] == ["lite", "full"]
    assert (changed.metadata["tags"], changed.metadata["note"]) == (["a"], "keep")
    # The same change again changes nothing.
    assert store.update_lists("acme", ["add"], changes) == (changed,)
    assert store.read("acme", "add").metadata == changed.metadata
    # The sets and the uses that the holds give follow the change.
    assert [item.item_id for item in store.query("acme", ItemFilter(benchmark="full"))] == ["add"]
    assert store.query("acme", ItemFilter(benchmark="old")) == ()
    assert uses_of(store, "coding") == [("add", "train", "full")]
    # A removal of a value that the list does not have, from a key that the item does not have, adds no key.
    (unchanged,) = store.update_lists("acme", ["t0"], {"labels": ListChange(removed=("x",))})
    assert "labels" not in unchanged.metadata


def test_a_list_change_refuses_a_value_that_is_no_list_and_changes_nothing(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "lite", note="text"), trajectory("t0")])
    before = store.read("acme", "add").metadata
    add = ListChange(added=("x",))
    for item_ids, changes, error, message in (
        (["add"], {"note": add}, ValueError, "metadata.note is not a list"),
        (["add"], {"scenarios": add}, ValueError, "metadata.scenarios is not a list"),
        (["add"], {"kind": add}, ValueError, "metadata.kind is not a list"),
        (["add"], {"origin": add}, ValueError, "metadata.origin is set at creation"),
        (["add", "t0"], {"benchmarks": add}, ValueError, "only a task item"),
        (["add"], {}, ValueError, "at least one key"),
        (["add", "missing"], {"benchmarks": add}, ItemNotFoundError, "missing"),
    ):
        with pytest.raises(error, match=message):
            store.update_lists("acme", item_ids, changes)
    assert store.read("acme", "add").metadata == before
    for added, removed, message in (
        (("x", "x"), (), "distinct"),
        (("",), (), "non-empty"),
        (("x",), ("x",), "adds and removes 'x'"),
    ):
        with pytest.raises(ValueError, match=message):
            ListChange(added, removed)
    # A change keeps its own tuple: a later change of the caller's list does not change it.
    values = ["x"]
    change = ListChange(added=values)  # type: ignore[arg-type]
    values.append("x")
    assert (change.added, change.applied([])) == (("x",), ["x"])
    # Non-string and unhashable entries stay in place in their original order.
    mixed = [{"k": 1}, "old", 3, "keep", "old"]
    assert ListChange(added=("new", "keep"), removed=("old",)).applied(mixed) == [{"k": 1}, 3, "keep", "new"]
    # Empty item IDs return () for update, update_lists and join_set, while keeping owner and change validation.
    assert store.update("acme", [], {"note": "x"}) == ()
    assert store.update_lists("acme", [], {"tags": add}) == ()
    assert store.join_set("acme", "benchmark", "full", []) == ()
    with pytest.raises(ValueError, match="owner"):
        store.update_lists("a/b", [], {"tags": add})
    with pytest.raises(ValueError, match="at least one key"):
        store.update_lists("acme", [], {})


def test_concurrent_list_changes_of_one_item_lose_no_value(open_durable_store, tmp_path):
    with closing(open_durable_store()) as store, ThreadPoolExecutor(max_workers=8) as pool:
        store.create("acme", [benchmark_task(tmp_path, "add", "old-0", "old-1", tags=["old-0", "old-1"])])
        names = [f"set-{index}" for index in range(16)]

        def change(index: int) -> None:
            # Each writer adds its own value; two writers also remove the values that the item started with.
            removed = (f"old-{index}",) if index < 2 else ()
            change = ListChange(added=(names[index],), removed=removed)
            store.update_lists("acme", ["add"], {"benchmarks": change, "tags": change})

        list(pool.map(change, range(len(names))))
        metadata = store.read("acme", "add").metadata
        assert sorted(metadata["benchmarks"]) == sorted(metadata["tags"]) == sorted(names)


# Fixes: 422ae5b61
def test_a_store_makes_the_table_of_the_stored_sets_in_a_database_that_lacks_it(open_durable_store):
    # A Reef before RFC #2047 made the tables of this version without ``data_set``. The version does not change, so
    # that Reef still opens the database beside this one.
    cases = itertools.count()

    @settings(max_examples=3, deadline=None)
    @given(st.integers(1, 6), st.text("abcdef", min_size=1, max_size=7))
    @example(1, "day-1")
    def check(number, name):
        owner = f"client-{next(cases)}"
        ids = [f"t{i + 1}" for i in range(number)]
        with closing(open_durable_store()) as store:
            store.create(owner, [trajectory(item_id, trajectory_sets=[name]) for item_id in ids])
            schema = getattr(store, "schema", None)
            prefix = f'"{schema}".' if schema else ""
            with store.transaction() as connection:
                connection.exec_driver_sql(f"DROP TABLE {prefix}data_set")
        with closing(open_durable_store()) as store:
            # The set of the item stays a name, with no stored object, and a new set gets its row.
            assert [group.name for group in store.sets(owner, "trajectory_set")] == [name]
            assert store.stored_sets.read(owner, "trajectory_set") == ()
            created, fresh = store.stored_sets.create(owner, "trajectory_set", name=name)
            assert fresh
        with closing(open_durable_store()) as store:
            assert store.stored_sets.read(owner, "trajectory_set") == (created,)
            assert store.stored_sets.create(owner, "trajectory_set", name=name) == (created, False)
            assert [item.item_id for item in store.query(owner, ItemFilter(trajectory_set=name))] == ids
            with store.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(14,)]

    check()


def test_a_store_makes_the_table_of_the_segment_reclaims_in_a_database_that_lacks_it(open_durable_store):
    # A Reef before ``data_segment_reclaim`` made the tables of this version without it. The version does not change,
    # so that Reef still opens the database beside this one.
    with closing(open_durable_store()) as store:
        schema = getattr(store, "schema", None)
        prefix = f'"{schema}".' if schema else ""
        with store.transaction() as connection:
            connection.exec_driver_sql(f"DROP TABLE {prefix}data_segment_reclaim")
    with closing(open_durable_store()) as store, store.transaction(read_only=True) as connection:
        assert sqlalchemy.inspect(connection).has_table("data_segment_reclaim", schema=schema)
        versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
        assert versions.fetchall() == [(14,)]


def test_a_store_upgrades_data_set_to_revision_1_from_version_11(open_durable_store):
    with closing(open_durable_store()) as store:
        store.stored_sets.create("acme", "benchmark", name="legacy-a", attributes={"title": "Legacy A"})
        store.stored_sets.create("acme", "benchmark", name="legacy-b", attributes={"title": "Legacy B"})
        schema = store.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.transaction() as connection:
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_set DROP COLUMN revision")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_set DROP COLUMN instance_id")
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 11")
    first_ids: dict[str, str] = {}
    for attempt in range(2):
        with closing(open_durable_store()) as store:
            legacy_a, legacy_b = store.stored_sets.read("acme", "benchmark", names=["legacy-a", "legacy-b"])
            assert legacy_a.revision == 1 and legacy_b.revision == 1
            assert legacy_a.attributes == {"title": "Legacy A"}
            assert legacy_b.attributes == {"title": "Legacy B"}
            assert INSTANCE_ID_PATTERN.fullmatch(legacy_a.instance_id)
            assert INSTANCE_ID_PATTERN.fullmatch(legacy_b.instance_id)
            assert legacy_a.instance_id != "1" and legacy_b.instance_id != "1"
            assert legacy_a.instance_id != legacy_b.instance_id
            if attempt == 0:
                first_ids = {"legacy-a": legacy_a.instance_id, "legacy-b": legacy_b.instance_id}
            else:
                assert {"legacy-a": legacy_a.instance_id, "legacy-b": legacy_b.instance_id} == first_ids
            with store.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(14,)]
    with closing(open_durable_store()) as store:
        updated = store.stored_sets.update(
            "acme",
            "benchmark",
            "legacy-a",
            {"title": "Next"},
            expected_revision=1,
            expected_instance_id=first_ids["legacy-a"],
        )
        assert updated is not None and updated.revision == 2 and updated.instance_id == first_ids["legacy-a"]


def test_a_hold_carries_a_generation_and_releases_only_when_expected_generation_matches(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, "add", "math")])
    store.task_collections.write("acme", TaskCollection("nightly", benchmarks=("math",)))

    first = store.holds.hold("acme", "coding", "benchmark", "math", "train")
    assert first.generation is not None and INSTANCE_ID_PATTERN.fullmatch(first.generation)
    assert first.etag == f'"{first.generation}"'
    # Re-holding an already held set keeps the existing generation unchanged.
    assert store.holds.hold("acme", "coding", "benchmark", "math", "train") == first
    assert store.holds.of_scenario("acme", "coding") == (first,)
    assert store.holds.holds_of_set("acme", "benchmark", "math") == (first,)

    # Collection-derived holds carry no generation of their own.
    collection_hold = store.holds.hold("acme", "review", "collection", "nightly", "eval")
    assert collection_hold.generation is not None
    derived = [hold for hold in store.holds.holds_of_set("acme", "benchmark", "math") if hold.via == "nightly"]
    assert len(derived) == 1 and derived[0].generation is None and derived[0].etag is None
    with pytest.raises(ValueError, match="only a direct hold has a generation"):
        ScenarioHold("review", "benchmark", "math", "eval", 1, via="nightly", generation=first.generation)

    # A stale expected_generation fails with 412 and leaves the hold and uses intact.
    with pytest.raises(HoldPreconditionError, match="generation") as mismatched:
        store.holds.release("acme", "coding", "benchmark", "math", "train", expected_generation="other")
    assert mismatched.value.status == 412 and mismatched.value.code == "precondition_failed"
    assert not mismatched.value.retryable
    assert store.holds.of_scenario("acme", "coding") == (first,)

    # Invalid expected_generation values fail with ValueError.
    for bad in ("", "has space", "a:b"):
        with pytest.raises(ValueError, match="hold generation"):
            store.holds.release("acme", "coding", "benchmark", "math", "train", expected_generation=bad)

    # Matching expected_generation releases the hold; repeating it on the absent hold fails with 412.
    assert store.holds.release("acme", "coding", "benchmark", "math", "train", expected_generation=first.generation)
    assert store.holds.of_scenario("acme", "coding") == ()
    with pytest.raises(HoldPreconditionError, match="does not hold") as absent:
        store.holds.release("acme", "coding", "benchmark", "math", "train", expected_generation=first.generation)
    assert absent.value.status == 412 and not absent.value.retryable

    # Re-creating the hold issues a new generation; the old generation cannot release the new hold.
    second = store.holds.hold("acme", "coding", "benchmark", "math", "train")
    assert second.generation is not None and second.generation != first.generation
    with pytest.raises(HoldPreconditionError):
        store.holds.release("acme", "coding", "benchmark", "math", "train", expected_generation=first.generation)
    assert store.holds.of_scenario("acme", "coding") == (second,)
    assert store.holds.release("acme", "coding", "benchmark", "math", "train", expected_generation=second.generation)


def test_item_metadata_revision_advances_on_changes_and_guards_updates(store, tmp_path):
    t1, t2 = store.create("acme", [trajectory("t1", scenarios={"s1": "train"}), trajectory("t2")])
    assert t1.metadata_revision == 1 and t2.metadata_revision == 1
    assert store.read("acme", "t1").metadata_revision == 1
    assert store.query("acme", ItemFilter(kind="trajectory"), content=False)[0].metadata_revision == 1
    assert store.uses.page("acme", "s1", kinds=("trajectory",), content=False)[0].item.metadata_revision == 1

    # Matching expected_revisions succeeds and increments metadata_revision on changed items only.
    (u1, u2) = store.update("acme", ["t1", "t2"], {"note": "v2"}, expected_revisions={"t1": 1, "t2": 1})
    assert u1.metadata_revision == 2 and u2.metadata_revision == 2
    # A no-op patch with a matching revision leaves metadata_revision unchanged.
    (noop,) = store.update("acme", ["t1"], {"note": "v2"}, expected_revisions={"t1": 2})
    assert noop.metadata_revision == 2

    # A stale revision on one item rejects the entire batch atomically and writes nothing.
    (u1_v3,) = store.update_lists("acme", ["t1"], {"tags": ListChange(added=("gold",))}, expected_revisions={"t1": 2})
    assert u1_v3.metadata_revision == 3
    with pytest.raises(ItemRevisionConflictError, match="metadata_revision 3, expected 2") as conflict:
        store.update("acme", ["t1", "t2"], {"note": "v3"}, expected_revisions={"t1": 2, "t2": 2})
    assert conflict.value.status == 412 and conflict.value.code == "precondition_failed"
    assert not conflict.value.retryable
    assert store.read("acme", "t1").metadata["note"] == "v2"
    assert store.read("acme", "t2").metadata["note"] == "v2"
    assert store.read("acme", "t2").metadata_revision == 2

    with pytest.raises(ItemRevisionConflictError, match="metadata_revision 3, expected 2"):
        store.update_lists(
            "acme", ["t1", "t2"], {"tags": ListChange(added=("silver",))}, expected_revisions={"t1": 2, "t2": 2}
        )
    assert store.read("acme", "t2").metadata.get("tags") is None

    # Soft delete and restore preserve metadata_revision.
    assert store.delete("acme", "t1")
    with pytest.raises(ItemRevisionConflictError, match="stores no item 't1'"):
        store.update("acme", ["t1"], {"note": "ghost"}, expected_revisions={"t1": 3})
    deleted_page = store.deleted_items.page("acme")
    assert deleted_page[0].item.metadata_revision == 3
    assert store.deleted_items.read("acme", ["t1"])[0].item.metadata_revision == 3
    (restored,) = store.deleted_items.restore("acme", ["t1"])
    assert restored.metadata_revision == 3
    assert store.read("acme", "t1").metadata_revision == 3

    # Archiving a scenario rewrites metadata["scenarios"] and advances metadata_revision.
    assert store.delete_scenario("acme", "s1") == 1
    assert store.read("acme", "t1").metadata_revision == 4

    # Invalid expected_revisions values fail with ValueError.
    for bad in ({}, {"other": 1}, {"t1": 0}, {"t1": -1}, {"t1": True}):
        with pytest.raises(ValueError, match="expected_revisions"):
            store.update("acme", ["t1"], {"note": "bad"}, expected_revisions=bad)


def test_restore_returns_locked_reread_metadata_revision(store, monkeypatch):
    store.create("acme", [trajectory("t1", note="same")])
    assert store.delete("acme", "t1")
    original_deleted_rows = store.deleted_items.deleted_rows
    lock_calls: list[bool] = []

    def deleted_rows_with_concurrent_revision_bump(connection, owner, item_ids, *, lock=False):
        lock_calls.append(lock)
        if lock:
            deleted = store.deleted_table
            connection.execute(
                sqlalchemy.update(deleted)
                .where(deleted.c.owner == owner, deleted.c.item_id == "t1")
                .values(metadata_revision=3)
            )
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    monkeypatch.setattr(store.deleted_items, "deleted_rows", deleted_rows_with_concurrent_revision_bump)
    (restored,) = store.deleted_items.restore("acme", ["t1"])
    monkeypatch.undo()
    assert lock_calls == [False, True]
    assert restored.metadata_revision == 3
    assert store.read("acme", "t1").metadata_revision == 3
    (updated,) = store.update("acme", ["t1"], {"note": "after"}, expected_revisions={"t1": restored.metadata_revision})
    assert updated.metadata_revision == 4


def test_purge_locks_deleted_rows_after_scenarios_and_counts_locked_rows(store, monkeypatch):
    first, second = calls(1, 2)
    store.create("acme", [first, second, trajectory("t1", scenarios={"s1": "train"})])
    created = {item_id: store.read("acme", item_id) for item_id in (first.item_id, second.item_id, "t1")}
    for item_id in (first.item_id, second.item_id, "t1"):
        assert store.delete("acme", item_id)

    original_lock_scenarios = store.deleted_items.database.lock_scenarios
    original_deleted_rows = store.deleted_items.deleted_rows
    original_release = TrajectoryNodes.release
    events: list[tuple] = []
    released_sequences: list[list[int]] = []
    vanish_ids: set[str] = set()
    simulating_vanish = False

    def record_lock_scenarios(connection, owner, scenarios, *, shared=()):
        events.append(("lock_scenarios", sorted(scenarios)))
        return original_lock_scenarios(connection, owner, scenarios, shared=shared)

    def record_deleted_rows(connection, owner, item_ids, *, lock=False):
        nonlocal simulating_vanish
        events.append(("deleted_rows", lock, sorted(item_ids)))
        if lock and vanish_ids:
            deleted = store.deleted_table
            simulating_vanish = True
            try:
                connection.execute(
                    sqlalchemy.delete(deleted).where(deleted.c.owner == owner, deleted.c.item_id.in_(vanish_ids))
                )
            finally:
                simulating_vanish = False
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    def record_release(self, connection, node_sequences):
        released_sequences.append(list(node_sequences))
        return original_release(self, connection, node_sequences)

    def record_delete(conn, cursor, statement, parameters, context, executemany):
        if (
            not simulating_vanish
            and statement.lstrip().upper().startswith("DELETE ")
            and "data_deleted_item" in statement
        ):
            events.append(("delete",))

    monkeypatch.setattr(store.deleted_items.database, "lock_scenarios", record_lock_scenarios)
    monkeypatch.setattr(store.deleted_items, "deleted_rows", record_deleted_rows)
    monkeypatch.setattr(TrajectoryNodes, "release", record_release)
    sqlalchemy.event.listen(store.engine, "before_cursor_execute", record_delete)
    try:
        # purge_before locks scenarios, then locks deleted rows, deletes only locked rows, and returns locked count.
        vanish_ids.add(second.item_id)
        purged = store.deleted_items.purge_before(time.time() + 60)
        assert purged == 2
        assert events == [
            ("deleted_rows", False, sorted((first.item_id, second.item_id, "t1"))),
            ("lock_scenarios", ["coding", "s1"]),
            ("deleted_rows", True, sorted((first.item_id, second.item_id, "t1"))),
            ("delete",),
        ]
        assert released_sequences == [[created[first.item_id].sequence]]
        assert store.deleted_items.page("acme") == ()

        # purge also acquires scenarios then locks the row, and returns False if the row vanished before the lock.
        store.create("acme", [trajectory("gone", scenarios={"s1": "train"})])
        assert store.delete("acme", "gone")
        events.clear()
        released_sequences.clear()
        vanish_ids.clear()
        vanish_ids.add("gone")
        assert store.deleted_items.purge("acme", "gone") is False
        assert events == [
            ("deleted_rows", False, ["gone"]),
            ("lock_scenarios", ["s1"]),
            ("deleted_rows", True, ["gone"]),
        ]
        assert released_sequences == []
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", record_delete)


def test_purge_before_keeps_row_restored_and_redeleted_before_locked_reread(store, monkeypatch):
    (first,) = calls(1)
    store.create("acme", [first])
    assert store.delete("acme", first.item_id)
    cutoff = time.time() - 10.0
    deleted = store.deleted_table
    with store.transaction() as connection:
        connection.execute(
            sqlalchemy.update(deleted)
            .where(deleted.c.owner == "acme", deleted.c.item_id == first.item_id)
            .values(deleted_at=cutoff - 60.0)
        )
    original_row = store.deleted_items.read("acme", [first.item_id])[0]
    original_deleted_rows = store.deleted_items.deleted_rows
    original_release = TrajectoryNodes.release
    released_sequences: list[list[int]] = []
    next_deleted_at: list[float] = []

    def redelete_before_lock(connection, owner, item_ids, *, lock=False):
        if lock and next_deleted_at:
            connection.execute(
                sqlalchemy.update(deleted)
                .where(deleted.c.owner == owner, deleted.c.item_id == first.item_id)
                .values(deleted_at=next_deleted_at.pop())
            )
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    def record_release(self, connection, node_sequences):
        released_sequences.append(list(node_sequences))
        return original_release(self, connection, node_sequences)

    monkeypatch.setattr(store.deleted_items, "deleted_rows", redelete_before_lock)
    monkeypatch.setattr(TrajectoryNodes, "release", record_release)

    # Same sequence re-deleted after the cutoff: retention keeps it and releases nothing.
    newer_after_cutoff = cutoff + 60.0
    next_deleted_at.append(newer_after_cutoff)
    assert store.deleted_items.purge_before(cutoff) == 0
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == original_row.item.sequence
    assert kept.deleted_at == newer_after_cutoff
    assert released_sequences == []

    # Same sequence re-deleted with a newer timestamp still below the cutoff: deleted_at mismatch skips it.
    with store.transaction() as connection:
        connection.execute(
            sqlalchemy.update(deleted)
            .where(deleted.c.owner == "acme", deleted.c.item_id == first.item_id)
            .values(deleted_at=cutoff - 60.0)
        )
    newer_before_cutoff = cutoff - 10.0
    next_deleted_at.append(newer_before_cutoff)
    assert store.deleted_items.purge_before(cutoff) == 0
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == original_row.item.sequence
    assert kept.deleted_at == newer_before_cutoff
    assert released_sequences == []


def test_purge_skips_replacement_row_from_another_scenario_without_releasing_node(store, monkeypatch):
    first = record_item(conversation("call-1", 1, scenario="coding"))
    other = record_item(conversation("call-1", 1, scenario="review"))
    store.create("acme", [first, other])
    assert store.delete("acme", first.item_id)
    assert store.delete("acme", other.item_id)
    deleted = store.deleted_table
    with store.transaction() as connection:
        first_row = store.deleted_items.deleted_rows(connection, "acme", [first.item_id])[first.item_id]
        other_row = store.deleted_items.deleted_rows(connection, "acme", [other.item_id])[other.item_id]
        connection.execute(
            sqlalchemy.delete(deleted).where(deleted.c.owner == "acme", deleted.c.item_id == other.item_id)
        )
    original_lock_scenarios = store.deleted_items.database.lock_scenarios
    original_deleted_rows = store.deleted_items.deleted_rows
    original_release = TrajectoryNodes.release
    locked_scenarios: list[list[str]] = []
    released_sequences: list[list[int]] = []
    replacement: dict | None = None

    def record_lock_scenarios(connection, owner, scenarios, *, shared=()):
        locked_scenarios.append(sorted(scenarios))
        return original_lock_scenarios(connection, owner, scenarios, shared=shared)

    def replace_before_lock(connection, owner, item_ids, *, lock=False):
        nonlocal replacement
        if lock and replacement is not None:
            row = replacement
            replacement = None
            connection.execute(
                sqlalchemy.update(deleted)
                .where(deleted.c.owner == owner, deleted.c.item_id == first.item_id)
                .values(
                    sequence=int(row["sequence"]),
                    metadata_json=row["metadata_json"],
                    message_field=row["message_field"],
                    deleted_at=float(row["deleted_at"]),
                )
            )
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    def record_release(self, connection, node_sequences):
        released_sequences.append(list(node_sequences))
        return original_release(self, connection, node_sequences)

    monkeypatch.setattr(store.deleted_items.database, "lock_scenarios", record_lock_scenarios)
    monkeypatch.setattr(store.deleted_items, "deleted_rows", replace_before_lock)
    monkeypatch.setattr(TrajectoryNodes, "release", record_release)

    # purge locks only "coding", sees the replacement from "review", skips it, and does not release its node.
    replacement = dict(other_row)
    assert store.deleted_items.purge("acme", first.item_id) is False
    assert locked_scenarios == [["coding"]]
    assert released_sequences == []
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == int(other_row["sequence"])
    assert kept.item.metadata == json.loads(other_row["metadata_json"])

    # purge_before locks only "review", sees the replacement from "coding", skips it, and does not release its node.
    locked_scenarios.clear()
    replacement = dict(first_row)
    assert store.deleted_items.purge_before(time.time() + 60) == 0
    assert locked_scenarios == [["review"]]
    assert released_sequences == []
    (kept,) = store.deleted_items.read("acme", [first.item_id])
    assert kept.item.sequence == int(first_row["sequence"])
    assert kept.item.metadata == json.loads(first_row["metadata_json"])


def test_replace_task_returns_metadata_and_revision_from_locked_reread(store, tmp_path, monkeypatch):
    first, second = tmp_path / "first" / "fix-bug", tmp_path / "second" / "fix-bug"
    for directory, text in ((first, "Fix the bug.\n"), (second, "Fix the bug in parse.\n")):
        directory.mkdir(parents=True)
        (directory / "instruction.md").write_text(text)
    (created,) = store.create(
        "acme", [NewItem("fix-bug", first, {"kind": "task", "note": "v1", "scenarios": {"coding": "train"}})]
    )
    patched_metadata = {**created.metadata, "note": "v2"}
    original_rows = store.rows
    lock_calls: list[bool] = []

    def rows_with_concurrent_note_patch(connection, owner, item_ids, *, lock=False, content=True):
        lock_calls.append(lock)
        if lock:
            items = store.items_table
            connection.execute(
                sqlalchemy.update(items)
                .where(items.c.owner == owner, items.c.item_id == "fix-bug")
                .values(metadata_json=canonical_json(patched_metadata), metadata_revision=2)
            )
        return original_rows(connection, owner, item_ids, lock=lock, content=content)

    monkeypatch.setattr(store, "rows", rows_with_concurrent_note_patch)
    replaced = store.replace_task("acme", "fix-bug", second)
    monkeypatch.undo()
    assert lock_calls == [False, True]
    assert replaced.metadata["note"] == "v2"
    assert replaced.metadata_revision == 2
    current = store.read("acme", "fix-bug")
    assert current.metadata["note"] == "v2"
    assert current.metadata_revision == 2


def test_a_store_upgrades_data_preconditions_from_version_12(open_durable_store, tmp_path):
    with closing(open_durable_store()) as store:
        store.create("acme", [benchmark_task(tmp_path, "add", "math"), benchmark_task(tmp_path, "gone", "math")])
        assert store.delete("acme", "gone")
        store.holds.hold("acme", "coding", "benchmark", "math", "train")
        store.holds.hold("acme", "coding", "benchmark", "math", "eval")
        schema = store.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.transaction() as connection:
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_scenario_hold DROP COLUMN generation")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_item DROP COLUMN metadata_revision")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_deleted_item DROP COLUMN metadata_revision")
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 12")
    first_generations: dict[str, str] = {}
    for attempt in range(2):
        with closing(open_durable_store()) as store:
            holds = store.holds.of_scenario("acme", "coding")
            assert len(holds) == 2
            by_split = {hold.split: hold.generation for hold in holds}
            assert all(gen is not None and INSTANCE_ID_PATTERN.fullmatch(gen) for gen in by_split.values())
            assert by_split["train"] != by_split["eval"]
            if attempt == 0:
                first_generations = {split: str(gen) for split, gen in by_split.items()}
            else:
                assert by_split == first_generations
            assert store.read("acme", "add").metadata_revision == 1
            assert store.deleted_items.read("acme", ["gone"])[0].item.metadata_revision == 1
            with store.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(14,)]
    with closing(open_durable_store()) as store:
        assert store.holds.release(
            "acme", "coding", "benchmark", "math", "train", expected_generation=first_generations["train"]
        )
        (updated,) = store.update("acme", ["add"], {"note": "upgraded"}, expected_revisions={"add": 1})
        assert updated.metadata_revision == 2


def test_a_store_upgrades_the_tables_of_the_version_before_holds(open_durable_store, tmp_path):
    with closing(open_durable_store()) as store:
        sets = [["day-1"], ["day-1"], []]
        store.create("acme", [trajectory(f"t{n}", trajectory_sets=sets[n - 1]) for n in (1, 2, 3)])
        store.create("acme", [benchmark_task(tmp_path, "add", "lite")])
        # A trajectory that a stage of coding made from its records, before such a sample joined a set.
        made = {"scenario": "coding", "component": "", "records": ["r1"]}
        store.create("acme", [trajectory("t4", origin=made)])
        schema = store.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.transaction() as connection:
            # A database of version 1: the uses are in data_item_scenario, no table records the version,
            # PostgreSQL has no index of the IDs in the "C" collation, retention has no partial index, no table holds
            # the sets of the items, and a trajectory names its one set in set_id. A set_id that is no string is in
            # no set.
            connection.exec_driver_sql(f"DROP TABLE {prefix}data_schema_version")
            for index in ("data_item_by_item_id", "data_item_of_inference", "data_record_node_scenario_bytes"):
                connection.exec_driver_sql(f"DROP INDEX IF EXISTS {prefix}{index}")
            connection.exec_driver_sql(f"DROP TABLE {prefix}data_item_set")
            for item_id, set_id in (("t1", "day-1"), ("t2", "day-1"), ("t3", 7)):
                old = {"kind": "trajectory", "owner": "acme", "scenarios": {}, "set_id": set_id}
                connection.execute(
                    sqlalchemy.text(
                        f"UPDATE {prefix}data_item SET metadata_json = :metadata WHERE item_id = :item_id"
                    ),
                    {"metadata": canonical_json(old), "item_id": item_id},
                )
            connection.exec_driver_sql(
                f"CREATE TABLE {prefix}data_item_scenario (sequence INTEGER PRIMARY KEY, owner TEXT, item_id TEXT,"
                " scenario TEXT, split VARCHAR(8))"
            )
            connection.exec_driver_sql(
                f"INSERT INTO {prefix}data_item_scenario (sequence, owner, item_id, scenario, split) VALUES"
                " (7, 'acme', 't3', 'coding', 'train'), (9, 'acme', 't1', 'coding', 'train')"
            )
    for _ in range(2):
        # The second open finds version 6 and changes nothing.
        with closing(open_durable_store()) as store:
            assert uses_of(store, "coding", kind="trajectory") == [("t3", "train", None), ("t1", "train", None)]
            # A copied use has the sequence of its item, so a query of the scenario's items reads them in item order.
            assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == ["t1", "t3"]
            assert [item.item_id for item in store.query("acme", ItemFilter(id_prefix="t"))] == [
                "t1",
                "t2",
                "t3",
                "t4",
            ]
            assert store.read("acme", "t1").metadata == {
                "kind": "trajectory",
                "owner": "acme",
                "scenarios": {},
                "trajectory_sets": ["day-1"],
            }
            assert store.read("acme", "t3").metadata["set_id"] == 7
            assert store.read("acme", "t4").metadata["trajectory_sets"] == ["samples:coding"]
            assert [(group.name, group.item_count) for group in store.sets("acme", "trajectory_set")] == [
                ("day-1", 2),
                ("samples:coding", 1),
            ]
            assert [(group.name, group.item_count) for group in store.sets("acme", "benchmark")] == [("lite", 1)]
            with store.transaction(read_only=True) as connection:
                tables = sqlalchemy.inspect(connection)
                assert not tables.has_table("data_item_scenario", schema=schema)
                indexes = {index["name"] for index in tables.get_indexes("data_item", schema=schema)}
                assert ("data_item_by_item_id" in indexes) == (connection.dialect.name == "postgresql")
                assert "data_item_task_by_sequence" not in indexes
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(14,)]
    with closing(open_durable_store()) as store, store.transaction() as connection:
        connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 15")
    with pytest.raises(ReefError, match="a later Reef wrote them"):
        open_durable_store()


def test_a_store_drops_the_tables_of_the_task_digest_move(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", [trajectory("t1")])
        schema = store.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.transaction() as connection:
            # A database of version 8 that a Reef of the task digest move (RFC #1918) made.
            connection.exec_driver_sql(
                f"CREATE TABLE {prefix}data_task_digest_move (owner TEXT, item_id TEXT, older_digest VARCHAR(64),"
                " digest VARCHAR(64), moved_at FLOAT, PRIMARY KEY (owner, item_id, older_digest))"
            )
            connection.exec_driver_sql(
                f"CREATE TABLE {prefix}data_task_digest_cursor (id INTEGER PRIMARY KEY, through_sequence BIGINT)"
            )
            connection.exec_driver_sql(
                f"CREATE INDEX data_item_task_by_sequence ON {prefix}data_item (sequence) WHERE kind = 'task'"
            )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 8")
    with closing(open_durable_store()) as store:
        assert store.read("acme", "t1").item_id == "t1"
        with store.transaction(read_only=True) as connection:
            tables = sqlalchemy.inspect(connection)
            assert not tables.has_table("data_task_digest_move", schema=schema)
            assert not tables.has_table("data_task_digest_cursor", schema=schema)
            indexes = {index["name"] for index in tables.get_indexes("data_item", schema=schema)}
            assert "data_item_task_by_sequence" not in indexes
            versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
            assert versions.fetchall() == [(14,)]


def test_a_store_upgrades_the_older_names_of_version_9_to_the_current_ones(open_durable_store):
    current = {"source_uri": "s3://bucket/tree/", "kind": "harness", "component": None}
    older = {**current, "kind": "harness_plugin"}
    with closing(open_durable_store()) as store:
        artifacts = [NewItem(item_id, current, {"kind": "artifact", "adapter": "pi"}) for item_id in ("kept", "gone")]
        store.create("acme", artifacts)
        assert store.delete("acme", "gone")
        # Samples that stages of math and code made before RFC #2047: their set has the source key as its name.
        store.create("acme", [trajectory("old-math", trajectory_sets=["samples:math"])])
        store.create("acme", [trajectory("old-code", trajectory_sets=["samples:code"])])
        assert store.stored_sets.create("acme", "trajectory_set", name="samples:code")[1]
        # A restore puts a deleted sample in its set again.
        store.create("acme", [trajectory("old-eval", trajectory_sets=["samples:eval"])])
        assert store.delete("acme", "old-eval")
        # No stored set can have the attributes of a scenario name this long.
        store.create("acme", [trajectory("old-long", trajectory_sets=["samples:" + "a" * MAX_SET_ATTRIBUTES_BYTES])])
        prefix = "" if store.uses_table.schema is None else f"{store.uses_table.schema}."
        with store.transaction() as connection:
            # A database of version 9: an artifact item stores the older harness kind, with the digest of that content.
            for table in ("data_item", "data_deleted_item"):
                connection.execute(
                    sqlalchemy.text(
                        f"UPDATE {prefix}{table} SET content_json = :content, digest = :digest WHERE kind = 'artifact'"
                    ),
                    {"content": canonical_json(older), "digest": json_digest(older)},
                )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 9")
    for _ in range(2):
        # The second open finds the current version and changes nothing.
        with closing(open_durable_store()) as store:
            assert store.read("acme", "kept").content == current
            assert store.read("acme", "kept").digest == json_digest(current)
            (restored,) = store.deleted_items.restore("acme", ["gone"])
            assert store.read("acme", "gone").content == current
            assert restored.digest == json_digest(current)
            assert store.delete("acme", "gone")
            with store.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(14,)]
            sets = {found.name: found for found in store.stored_sets.read("acme", "trajectory_set")}
            assert sets.keys() == {"samples:math", "samples:code", "samples:eval"}
            assert sets["samples:eval"].source_key == "samples:eval"
            assert sets["samples:math"].source_key == "samples:math"
            assert sets["samples:math"].attributes == {"source": {"kind": "record_samples", "scenario": "math"}}
            assert (sets["samples:code"].source_key, sets["samples:code"].attributes) == ("samples:code", {})


def test_a_closing_sqlite_store_waits_for_its_reads_and_refuses_the_one_that_has_no_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(sql_data, "WAL_WAIT_MS", 1)
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        ThreadPoolExecutor(READ_CONNECTIONS + 2) as pool,
        closing(SQLiteDataStore(tmp_path, files)) as store,
    ):
        store.create("acme", [trajectory("t1")])
        reading, finish = threading.Barrier(READ_CONNECTIONS + 1), threading.Event()
        count = select(func.count()).select_from(store.items_table)

        def slow_read() -> tuple[int, int]:
            with store.transaction(read_only=True) as connection:
                before = connection.scalar(count)
                reading.wait(60)
                assert finish.wait(60)
                return before, connection.scalar(count)

        try:
            running = [pool.submit(slow_read) for _ in range(READ_CONNECTIONS)]
            reading.wait(60)
            waiting = pool.submit(store.count, "acme", ItemFilter())
            time.sleep(0.05)
            # The reads hold every read connection, and one more read waits. A write goes on, also when it first tries
            # to empty the WAL.
            store.wal_limit_bytes = 1
            store.create("acme", [trajectory("t2")])
            closed = pool.submit(store.close)
            deadline = time.monotonic() + 60
            while store.connection is not None:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert not closed.done() and not waiting.done()
        finally:
            finish.set()
        assert [read.result(timeout=60) for read in running] == [(1, 1)] * READ_CONNECTIONS
        closed.result(timeout=60)
        with pytest.raises(ReefError, match="closed"):
            waiting.result(timeout=60)
        # SQLite removes the WAL with the last connection.
        assert not (tmp_path / "data-store.sqlite3-wal").exists()


def test_a_sqlite_read_gets_a_connection_beside_threads_that_read_without_a_pause(tmp_path):
    stop = threading.Event()
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(SQLiteDataStore(tmp_path, files)) as store,
        ThreadPoolExecutor(5 * READ_CONNECTIONS + 1) as pool,
    ):

        def read_until_stop() -> None:
            while not stop.is_set():
                store.count("acme", ItemFilter())

        try:
            readers = [pool.submit(read_until_stop) for _ in range(5 * READ_CONNECTIONS)]
            waiting = pool.submit(lambda: [store.count("acme", ItemFilter()) for _ in range(10)])
            assert waiting.result(timeout=60) == [0] * 10
        finally:
            stop.set()
        for reader in readers:
            reader.result(timeout=60)


def test_a_sqlite_read_has_its_snapshot_when_its_transaction_begins(tmp_path):
    # The block of a read starts with its snapshot, so a write that commits in the block is not visible to it. This
    # test does not observe ``read_start``: ``read_connection`` takes the snapshot while it holds that lock.
    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, closing(SQLiteDataStore(tmp_path, files)) as store:
        count = select(func.count()).select_from(store.items_table)
        with store.transaction(read_only=True) as connection:
            store.create("acme", [trajectory("t1")])
            assert connection.scalar(count) == 0
        assert store.count("acme", ItemFilter()) == 1


def test_a_write_empties_a_large_sqlite_wal_unless_a_read_outlasts_its_wait(tmp_path, monkeypatch):
    wal = tmp_path / "data-store.sqlite3-wal"
    monkeypatch.setattr(sql_data, "WAL_LIMIT_BYTES", 2**20)
    monkeypatch.setattr(sql_data, "WAL_WAIT_MS", 1)
    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, closing(SQLiteDataStore(tmp_path, files)) as store:
        store.create("acme", [trajectory("t1", "x" * 2**20)])
        count = select(func.count()).select_from(store.items_table)
        with store.transaction(read_only=True) as connection:
            assert connection.scalar(count) == 1
            store.create("acme", [trajectory("t2")])
            assert connection.scalar(count) == 1
        assert wal.stat().st_size > 2**20
        # The next attempt comes when the WAL grew by its limit once more.
        store.create("acme", [trajectory("t3", "x" * 2**20)])
        store.create("acme", [trajectory("t4")])
        assert wal.stat().st_size < 2**20
        assert store.count("acme", ItemFilter()) == 4


def test_a_sqlite_store_of_a_relative_directory_goes_on_after_the_process_changes_its_directory(tmp_path, monkeypatch):
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path)
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(SQLiteDataStore(Path("data"), files)) as store,
    ):
        monkeypatch.chdir(tmp_path / "other")
        store.create("acme", [trajectory("t1")])
        assert store.count("acme", ItemFilter()) == 1


def test_a_job_directory_whose_delete_fails_stays_and_does_not_stop_the_others(store, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 10.0)
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    stuck = store.job_directories.write(JobData("s:data:1", (sample,)))
    other = store.job_directories.write(JobData("s:data:2", (sample, sample)))
    delete_directory = store.job_directories.directories.delete_directory

    def fail_once_for_stuck(key):
        if key.endswith(stuck.directory_key):
            raise PermissionError("cannot move the directory")
        delete_directory(key)

    monkeypatch.setattr(store.job_directories.directories, "delete_directory", fail_once_for_stuck)
    assert store.job_directories.delete_unused(100.0) == 1
    held = store.job_directories.directories.read_directory_uri
    assert (
        held(f"{JOB_DATA_PREFIX}/{stuck.directory_key}") is not None
        and held(f"{JOB_DATA_PREFIX}/{other.directory_key}") is None
    )
    # The stuck directory keeps its record, so the next cleanup tries again.
    monkeypatch.setattr(store.job_directories.directories, "delete_directory", delete_directory)
    assert store.job_directories.delete_unused(100.0) == 1
    assert held(f"{JOB_DATA_PREFIX}/{stuck.directory_key}") is None


def test_external_retention_keeps_references_out_of_training(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle

    class Policy(ItemLifecycle):
        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    store.deleted_items.lifecycle = Policy()
    batch = [trajectory("t1", scenarios={"coding": "train"}, trajectory_sets=["week"]), *calls(1, 2)]
    store.create("acme", batch)
    ids = [item.item_id for item in batch]
    before = store.read_many("acme", ids)
    store.holds.hold("acme", "review", "trajectory_set", "week", "train")
    with pytest.raises(ItemNotFoundError):
        store.deactivate_many("acme", [*ids, "missing"])
    assert store.read_many("acme", ids) == before
    store.deleted_items.lifecycle.archive("acme", ids)
    monkeypatch.setattr(data_module, "DELETED_ITEM_TTL_SECONDS", -1.0)
    store.maintain()
    assert store.read_many("acme", ids) == ()
    assert store.query("acme", ItemFilter()) == ()
    assert store.sets("acme", "trajectory_set") == ()
    assert uses_of(store, "coding", kind="trajectory") == uses_of(store, "review", kind="trajectory") == []
    assert [store.read_reference("acme", key) for key in ids] == list(before)
    assert store.read_reference("other", "t1") is None
    with pytest.raises(ItemConflictError):
        store.create("acme", [batch[0]])
    store.deleted_items.restore("acme", ids)
    assert store.read_many("acme", ids) == before
    assert uses_of(store, "review", kind="trajectory") == [("t1", "train", "week")]
    assert store.delete("acme", "t1")
    assert store.read_reference("acme", "t1") is None
    assert store.deleted_items.page("acme") == ()


def use_temporary_directory(tmp_path, monkeypatch):
    """Send the private job directory of a new store to ``tmp_path / "temp"``, and return that folder."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    return temp


def test_a_sqlite_store_that_fails_to_start_releases_its_private_job_directory(tmp_path, monkeypatch):
    # A store that fails to start is never returned, so nothing can close it: its private directory must go.
    temp = use_temporary_directory(tmp_path, monkeypatch)
    monkeypatch.setattr("reef.storage.sql.data.store.upgrade_schema", Mock(side_effect=RuntimeError("schema failed")))
    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, pytest.raises(RuntimeError, match="schema failed"):
        SQLiteDataStore(None, files)
    assert list(temp.glob("reef-job-directories-*")) == []


def test_a_postgres_store_that_fails_to_start_releases_its_private_job_directory(tmp_path, monkeypatch):
    temp = use_temporary_directory(tmp_path, monkeypatch)
    monkeypatch.setattr("reef.storage.sql.data.store.create_engine", Mock(side_effect=RuntimeError("no engine")))
    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, pytest.raises(RuntimeError, match="no engine"):
        PostgresDataStore("postgresql://localhost/reef", files)
    assert list(temp.glob("reef-job-directories-*")) == []


@pytest.mark.parametrize("batch", [True, False])
def test_live_session_matching_in_memory_and_in_storage(store, batch):
    def call(name, turns, session="", caller="one", parent="", reply="", filler=""):
        record = conversation(name, turns, filler=filler)
        headers = {
            "x-reef-scenario": "math",
            "x-reef-session-key": session,
            "x-reef-tag-trajectory-scope": caller,
            "x-reef-parent": parent,
        }
        request = parse_request_headers(headers, RequestType.INFERENCE)
        payload = dict(with_request_tags(record.payload, request))
        if reply:
            payload["response"] = {"choices": [{"message": {"role": "assistant", "content": reply}}]}
        return replace(record, payload=payload)

    cases = [
        (call("a", 1, "alpha"), None),
        (call("b", 1, "beta", parent="a"), None),
        (call("other", 1, "alpha", caller="two"), None),
        (call("follow", 3, "alpha", parent="b"), "a"),
        (call("branch", 5, "alpha", parent="a"), "a"),
        (call("summary", 1, "alpha", filler="compressed"), None),
        (call("omitted", 3), None),
        (call("first", 1), None),
        (call("same", 1), None),
        (call("ambiguous", 3), None),
        (call("explicit", 3, parent="first"), "first"),
        (call("unique", 1, caller="third"), None),
        (call("different", 1, caller="third", reply="different"), None),
        (call("continued", 3, caller="third"), "unique"),
        (call("far", 1 + 2 * PROBED_PREFIXES, caller="third"), "continued"),
        (call("farther", 3 + 2 * PROBED_PREFIXES, caller="third"), "far"),
        (call("wrong", 1, caller="fourth", reply="wrong"), None),
        (call("unrelated", 3, caller="fourth"), None),
    ]
    items = [record_item(record) for record, _ in cases]
    if batch:
        store.create("acme", items)
    else:
        for item in items:
            store.create("acme", [item])
    index = TrajectoryIndex()
    for record, _ in cases:
        index.add(record, named_parent=declared_parent(record.payload))
    links = store.record_links("acme", [item.item_id for item in items])
    for (record, parent), item in zip(cases, items, strict=True):
        assert links[item.item_id].parent == (f"math/{parent}" if parent else None), item.item_id
        assert index.calls[record.agent_record_id].parent == parent, item.item_id
        assert store.read("acme", item.item_id).content == item.content


def inference_record(record_id: str, body: str, *, scenario: str = "coding") -> NewItem:
    return record_item(
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.INFERENCE,
            payload={
                "model": "m",
                "messages": [{"role": "user", "content": f"{record_id}:{body}"}],
                "response": {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            },
            agent_record_id=record_id,
            created_at=1.0,
        )
    )


def held_record_bytes(store: DataStore) -> int:
    return store.record_retention.held_bytes()


def test_pruning_purges_soft_deleted_records_before_evicting_live_records(store):
    body = "x" * 2000
    old = [inference_record(f"old-{index}", body) for index in range(5)]
    store.create("acme", old)
    cap = held_record_bytes(store)
    store.delete_many("acme", [item.item_id for item in old])
    assert node_counts(store)[0] == 5

    # Within budget, soft-deleted records stay intact for restore.
    assert store.record_retention.prune(cap) == 0
    assert len(store.deleted_items.page("acme")) == 5

    # Adding new live records pushes usage over the cap: purge oldest deleted records first, keeping new live ones.
    new_items = [inference_record(f"new-{index}", body) for index in range(3)]
    store.create("acme", new_items)
    assert store.record_retention.prune(cap) == 0
    assert store.record_retention.loss("acme", "coding") == RecordLoss()
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
        item.item_id for item in new_items
    ]
    assert [store.read("acme", item.item_id).content for item in new_items] == [item.content for item in new_items]
    assert held_record_bytes(store) <= cap
    remaining_deleted = {deleted.item.item_id for deleted in store.deleted_items.page("acme")}
    assert "coding/old-0" not in remaining_deleted
    assert len(remaining_deleted) < 5

    # When deleted records alone cannot clear the excess, purge all deleted records before evicting oldest live ones.
    live_cap = held_record_bytes(store)
    extra = [inference_record(f"extra-{index}", body) for index in range(4)]
    store.create("acme", extra)
    evicted = store.record_retention.prune(live_cap)
    assert evicted > 0
    assert store.deleted_items.page("acme") == ()
    assert store.record_retention.loss("acme", "coding").record_count == evicted
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))][-len(extra) :] == [
        item.item_id for item in extra
    ]
    assert held_record_bytes(store) <= live_cap


def test_pruning_purges_deleted_parent_without_breaking_live_child(store):
    parent, child = calls(1, 2)
    other = inference_record("other", "y" * 2000)
    store.create("acme", [parent, child, other])
    cap = held_record_bytes(store)
    store.delete("acme", parent.item_id)
    store.delete("acme", other.item_id)

    # Purging the deleted parent frees 0 node bytes because call-2 still needs it; other clears the excess.
    extra = inference_record("extra", "z" * 1000)
    store.create("acme", [extra])
    assert store.record_retention.prune(cap) == 0
    assert store.deleted_items.page("acme") == ()
    assert store.read("acme", child.item_id).content == child.content
    assert store.read("acme", extra.item_id).content == extra.content
    assert store.record_retention.loss("acme", "coding") == RecordLoss()

    assert store.record_retention.prune(0) == 2
    assert node_counts(store) == (0, 0)


def test_pruning_with_external_lifecycle_keeps_inactive_and_live_records(store):
    from reef.storage.data.deleted_items import ItemLifecycle

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    store.deleted_items.lifecycle = Policy()
    body = "x" * 2000
    inactive = [inference_record(f"inactive-{index}", body) for index in range(4)]
    store.create("acme", inactive)
    cap = held_record_bytes(store)
    store.deleted_items.lifecycle.archive("acme", [item.item_id for item in inactive])

    fresh = [inference_record(f"fresh-{index}", body) for index in range(2)]
    store.create("acme", fresh)
    assert store.record_retention.prune(cap) == 0
    assert store.record_retention.loss("acme", "coding") == RecordLoss()
    assert [store.read_reference("acme", item.item_id).content for item in inactive] == [
        item.content for item in inactive
    ]
    assert [store.read("acme", item.item_id).content for item in fresh] == [item.content for item in fresh]

    # A shared ancestor kept inactive does not cause over-eviction of unrelated live records.
    store.delete_many("acme", [item.item_id for item in fresh])
    parent = record_item(conversation("shared-parent", 1, scenario="coding", filler="p" * 2000))
    child = record_item(conversation("shared-child", 2, scenario="coding", filler="p" * 2000))
    unrelated = inference_record("unrelated", "u" * 100)
    store.create("acme", [parent, child, unrelated])
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])
    assert store.record_retention.prune(len(canonical_json(unrelated.content)) + 1000) == 1
    assert store.read("acme", child.item_id) is None
    assert store.read("acme", unrelated.item_id).content == unrelated.content
    assert store.read_reference("acme", parent.item_id).content == parent.content


def shared_parent_and_children(count: int, filler: str) -> tuple[NewItem, list[NewItem]]:
    parent_record = conversation("shared-parent", 1, scenario="coding", filler=filler)
    prefix = [*parent_record.payload["messages"], parent_record.payload["response"]["choices"][0]["message"]]
    children = [
        record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={
                    "model": "m",
                    "messages": [*prefix, {"role": "user", "content": f"q-{index}"}],
                    "tools": parent_record.payload["tools"],
                    "temperature": 0.5,
                    "response": {"choices": [{"message": {"role": "assistant", "content": f"a-{index}"}}]},
                },
                agent_record_id=f"child-{index}",
                created_at=123.0,
            )
        )
        for index in range(count)
    ]
    return record_item(parent_record), children


def test_pruning_resets_sizes_across_pages_with_shared_parent(store):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data.retention import PRUNE_PAGE_SIZE

    parent, children = shared_parent_and_children(PRUNE_PAGE_SIZE + 1, "p" * 2000)
    store.create("acme", [parent, *children])
    assert node_counts(store) == (1 + len(children), 1 + 2 * len(children))
    with store.transaction(read_only=True) as connection:
        nodes = store.nodes_table
        items = store.items_table
        parent_node_bytes = int(
            connection.execute(select(nodes.c.body_bytes).where(nodes.c.parent_sequence.is_(None))).scalar_one()
        )
        child_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(items, items.c.sequence == nodes.c.node_sequence)
                .where(items.c.item_id == children[-1].item_id)
            ).scalar_one()
        )
        child_row_bytes = int(
            connection.execute(
                select(func.length(items.c.content_json)).where(items.c.item_id == children[-1].item_id)
            ).scalar_one()
        )
    assert parent_node_bytes > child_node_bytes > 0

    store.delete("acme", parent.item_id)
    store.delete_many("acme", [item.item_id for item in children])
    before_live = held_record_bytes(store)
    live = inference_record("live", "u" * 100)
    store.create("acme", [live])
    live_bytes = held_record_bytes(store) - before_live

    # Cap lands so double-crediting the parent on the first row of page 2 stops purge early and evicts ``live``.
    assert store.record_retention.prune(live_bytes + child_node_bytes) == 0
    assert store.deleted_items.page("acme") == ()
    assert store.record_retention.loss("acme", "coding") == RecordLoss()
    assert store.read("acme", live.item_id).content == live.content
    assert held_record_bytes(store) == live_bytes

    # Same multi-page shared-parent pattern for live eviction (without lifecycle).
    store.delete("acme", live.item_id)
    store.deleted_items.purge("acme", live.item_id)
    store.create("acme", [parent, *children, live])
    held_before_eviction = held_record_bytes(store)
    assert store.record_retention.prune(live_bytes + child_row_bytes + child_node_bytes) == 1 + len(children)
    assert store.record_retention.loss("acme", "coding").record_count == 1 + len(children)
    assert store.record_retention.loss("acme", "coding").body_bytes == held_before_eviction - live_bytes
    assert store.read("acme", live.item_id).content == live.content
    assert held_record_bytes(store) == live_bytes

    # Same multi-page shared-parent pattern for live eviction with an external lifecycle retaining the parent.
    store.delete("acme", live.item_id)
    store.deleted_items.purge("acme", live.item_id)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    store.deleted_items.lifecycle = Policy()
    parent_lc, children_lc = shared_parent_and_children(PRUNE_PAGE_SIZE + 2, "p" * 2000)
    store.create("acme", [parent_lc, *children_lc, live])
    store.deleted_items.lifecycle.archive("acme", [parent_lc.item_id])
    # Evicting all 258 live children leaves the parent retained by its inactive row; live must survive.
    assert store.record_retention.prune(live_bytes + child_row_bytes + child_node_bytes) == len(children_lc)
    assert store.read("acme", live.item_id).content == live.content
    assert store.read_reference("acme", parent_lc.item_id).content == parent_lc.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [live.item_id]


def test_pruning_with_lifecycle_scans_deleted_items_once_across_live_pages(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 2)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    def make_record(agent_record_id: str, messages: list[dict], tools: list, reply: str) -> NewItem:
        return record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={
                    "model": "m",
                    "messages": messages,
                    "tools": tools,
                    "temperature": 0.5,
                    "response": {"choices": [{"message": {"role": "assistant", "content": reply}}]},
                },
                agent_record_id=agent_record_id,
                created_at=123.0,
            )
        )

    parent_record = conversation("shared-parent", 1, scenario="coding", filler="p" * 4000)
    tools = parent_record.payload["tools"]
    parent_prefix = [*parent_record.payload["messages"], parent_record.payload["response"]["choices"][0]["message"]]
    parent = record_item(parent_record)

    child_1_messages = [*parent_prefix, {"role": "user", "content": "q-1"}]
    child_1_reply = {"role": "assistant", "content": "c" * 3000}
    child_1 = make_record("child-1", child_1_messages, tools, child_1_reply["content"])
    child_1_prefix = [*child_1_messages, child_1_reply]

    child_2 = make_record("child-2", [*parent_prefix, {"role": "user", "content": "q-2"}], tools, "a-2")
    grandchild_1 = make_record("grandchild-1", [*child_1_prefix, {"role": "user", "content": "g-1"}], tools, "ga-1")
    grandchild_2 = make_record("grandchild-2", [*child_1_prefix, {"role": "user", "content": "g-2"}], tools, "ga-2")
    child_3 = make_record("child-3", [*parent_prefix, {"role": "user", "content": "q-3"}], tools, "a-3")
    child_4 = make_record("child-4", [*parent_prefix, {"role": "user", "content": "q-4"}], tools, "a-4")
    live = inference_record("live", "u" * 100)

    # Order spans 3 live pages of size 2: [child_1, child_2], [grandchild_1, grandchild_2], [child_3, child_4],
    # followed by surviving ``live``. Both ``parent`` and ``child_1`` are seen on an earlier page and still referenced
    # when later pages load their descendants.
    store.create("acme", [parent, child_1, child_2, grandchild_1, grandchild_2, child_3, child_4, live])
    assert node_counts(store) == (8, 14)
    with store.transaction(read_only=True) as connection:
        items = store.items_table
        nodes = store.nodes_table
        item_sequences = {
            row["item_id"]: int(row["sequence"])
            for row in connection.execute(select(items.c.item_id, items.c.sequence)).mappings()
        }
        parent_of = {
            int(row["node_sequence"]): None if row["parent_sequence"] is None else int(row["parent_sequence"])
            for row in connection.execute(select(nodes.c.node_sequence, nodes.c.parent_sequence)).mappings()
        }
        child_4_row_bytes = int(
            connection.execute(
                select(func.length(items.c.content_json)).where(items.c.item_id == child_4.item_id)
            ).scalar_one()
        )
        child_4_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes).where(nodes.c.node_sequence == item_sequences[child_4.item_id])
            ).scalar_one()
        )
    assert parent_of[item_sequences[child_1.item_id]] == item_sequences[parent.item_id]
    assert parent_of[item_sequences[child_2.item_id]] == item_sequences[parent.item_id]
    assert parent_of[item_sequences[grandchild_1.item_id]] == item_sequences[child_1.item_id]
    assert parent_of[item_sequences[grandchild_2.item_id]] == item_sequences[child_1.item_id]
    assert parent_of[item_sequences[child_3.item_id]] == item_sequences[parent.item_id]
    assert parent_of[item_sequences[child_4.item_id]] == item_sequences[parent.item_id]

    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])
    held_before = held_record_bytes(store)
    with store.transaction(read_only=True) as connection:
        live_row_bytes = int(
            connection.execute(
                select(func.length(store.items_table.c.content_json)).where(
                    store.items_table.c.item_id == live.item_id
                )
            ).scalar_one()
        )
        live_node_bytes = int(
            connection.execute(
                select(store.nodes_table.c.body_bytes).where(
                    store.nodes_table.c.node_sequence == item_sequences[live.item_id]
                )
            ).scalar_one()
        )
    live_bytes = live_row_bytes + live_node_bytes

    deleted_table_name = store.deleted_table.name.lower()
    deleted_selects: list[str] = []

    def record_select(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.lstrip().upper().startswith("SELECT") and deleted_table_name in statement.lower():
            deleted_selects.append(statement)

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", record_select)
    try:
        evicted = store.record_retention.prune(live_bytes + child_4_row_bytes + child_4_node_bytes)
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", record_select)

    assert evicted == 6
    assert len(deleted_selects) <= 2
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 6
    assert loss.body_bytes == held_before - live_bytes
    assert store.read("acme", live.item_id).content == live.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [live.item_id]


def test_pruning_with_lifecycle_handles_concurrent_delete_of_sibling(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    parent, (first, second, third) = shared_parent_and_children(3, "p" * 4000)
    unrelated = inference_record("unrelated", "u" * 100)
    store.create("acme", [parent, first, second, third, unrelated])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.transaction(read_only=True) as connection:
        items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }
    assert parent_node_bytes > sizes_by_id[third.item_id] > 0

    original_evict = store.record_retention.evict_records
    deleted_sibling = False
    deleting_sibling = False

    def evict_then_delete_sibling(owner, rows):
        nonlocal deleted_sibling, deleting_sibling
        result = original_evict(owner, rows)
        if not deleted_sibling:
            deleted_sibling = True
            deleting_sibling = True
            try:
                assert store.delete("acme", second.item_id) is True
            finally:
                deleting_sibling = False
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_sibling)
    deleted_table_name = store.deleted_table.name.lower()
    deleted_selects: list[str] = []

    def record_select(_conn, _cursor, statement, _parameters, _context, _executemany):
        if (
            not deleting_sibling
            and statement.lstrip().upper().startswith("SELECT")
            and deleted_table_name in statement.lower()
        ):
            deleted_selects.append(statement)

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", record_select)
    try:
        # After ``first`` is evicted and ``second`` is permanently deleted, ``third`` releases ``parent`` down to its
        # inactive row; a stale cached count on ``parent`` leaves ``excess`` above zero and evicts ``unrelated``.
        evicted = store.record_retention.prune(sizes_by_id[unrelated.item_id] + sizes_by_id[third.item_id])
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", record_select)

    assert deleted_sibling is True
    assert evicted == 2
    assert len(deleted_selects) <= 2
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 2
    assert loss.body_bytes == sizes_by_id[first.item_id] + sizes_by_id[third.item_id] + parent_node_bytes
    assert store.read("acme", unrelated.item_id).content == unrelated.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [unrelated.item_id]


def test_pruning_with_lifecycle_credits_parent_orphaned_by_concurrent_delete(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    parent, (first, second) = shared_parent_and_children(2, "p" * 4000)
    unrelated = inference_record("unrelated", "u" * 100)
    store.create("acme", [parent, first, second, unrelated])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.transaction(read_only=True) as connection:
        items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }
    assert parent_node_bytes > 0

    original_evict = store.record_retention.evict_records
    deleted_sibling = False
    deleting_sibling = False

    def evict_then_delete_sibling(owner, rows):
        nonlocal deleted_sibling, deleting_sibling
        result = original_evict(owner, rows)
        if not deleted_sibling:
            deleted_sibling = True
            deleting_sibling = True
            try:
                assert store.delete("acme", second.item_id) is True
            finally:
                deleting_sibling = False
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_sibling)
    deleted_table_name = store.deleted_table.name.lower()
    deleted_selects: list[str] = []

    def record_select(_conn, _cursor, statement, _parameters, _context, _executemany):
        if (
            not deleting_sibling
            and statement.lstrip().upper().startswith("SELECT")
            and deleted_table_name in statement.lower()
        ):
            deleted_selects.append(statement)

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", record_select)
    try:
        # After ``first`` is evicted and ``second`` is permanently deleted, ``parent`` is held only by its inactive
        # row and is not on ``unrelated``'s path; ``refresh_inactive_shared`` must credit it so ``unrelated`` survives.
        evicted = store.record_retention.prune(sizes_by_id[unrelated.item_id])
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", record_select)

    assert deleted_sibling is True
    assert evicted == 1
    assert len(deleted_selects) <= 2
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 1
    assert loss.body_bytes == sizes_by_id[first.item_id]
    assert store.read("acme", unrelated.item_id).content == unrelated.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [unrelated.item_id]


def test_pruning_with_lifecycle_skips_held_bytes_while_shared_parent_unchanged(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
    after_parent = inference_record("after-parent", "a" * 100)
    unrelated = inference_record("unrelated", "u" * 100)
    store.create("acme", [parent, first, second, third, fourth, after_parent, unrelated])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.transaction(read_only=True) as connection:
        items, nodes = store.items_table, store.nodes_table
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }

    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    calls_at_eviction: list[int] = []

    def spy_evict(owner, rows):
        calls_at_eviction.append(held_bytes_calls)
        return original_evict(owner, rows)

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", spy_evict)
    sum_queries: list[str] = []

    def record_sum(_conn, _cursor, statement, _parameters, _context, _executemany):
        upper = statement.lstrip().upper()
        if upper.startswith("SELECT") and "SUM(" in upper:
            sum_queries.append(statement)

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", record_sum)
    try:
        evicted = store.record_retention.prune(sizes_by_id[unrelated.item_id])
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", record_sum)

    assert evicted == 5
    if store.data_version() is None and not store.in_memory:
        # Backends without an external-commit counter (PostgreSQL) recheck ``held_bytes`` while ``touched_shared``
        # is non-empty, once per intervening page plus the initial read and the promoting page.
        assert calls_at_eviction == [1, 2, 3, 4, 5]
        assert held_bytes_calls == 5
        assert len(sum_queries) == 10
    else:
        # Intervening pages for ``second``, ``third``, and ``fourth`` keep ``parent`` shared and must not recompute
        # ``held_bytes()``; only the initial read and the page that promotes ``parent`` run it.
        assert calls_at_eviction == [1, 1, 1, 1, 2]
        assert held_bytes_calls == 2
        assert len(sum_queries) == 4
    assert store.read("acme", unrelated.item_id).content == unrelated.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [unrelated.item_id]


def test_pruning_with_lifecycle_drops_credit_of_concurrently_purged_inactive_node(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    parent, (first, second, third) = shared_parent_and_children(3, "p" * 4000)
    large_unrelated = inference_record("large-unrelated", "l" * 2000)
    survivor = inference_record("survivor", "s" * 100)
    inactive_only = inference_record("inactive-only", "i" * 4000)
    store.create("acme", [parent, first, second, third, large_unrelated, survivor, inactive_only])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent.item_id, inactive_only.item_id])

    with store.transaction(read_only=True) as connection:
        items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        inactive_only_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == inactive_only.item_id)
            ).scalar_one()
        )
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }
    assert inactive_only_node_bytes > sizes_by_id[large_unrelated.item_id] > 0

    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    purged_inactive = False
    calls_at_eviction: list[int] = []

    def evict_then_purge_inactive(owner, rows):
        nonlocal purged_inactive
        calls_at_eviction.append(held_bytes_calls)
        result = original_evict(owner, rows)
        if not purged_inactive:
            purged_inactive = True
            assert store.deleted_items.purge("acme", inactive_only.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_purge_inactive)

    # After ``first`` is evicted and ``inactive_only`` is purged, ``delete_generation`` advances so the next page
    # drops ``inactive_only``'s stale credit and reconciles ``held_bytes()`` immediately; ``third`` leaves ``parent``
    # shared (skipping ``held_bytes()``), and the final page promotes ``parent`` and evicts ``large_unrelated``.
    max_bytes = sizes_by_id[survivor.item_id]
    evicted = store.record_retention.prune(max_bytes)

    assert purged_inactive is True
    assert evicted == 4
    if store.data_version() is None and not store.in_memory:
        # On PostgreSQL, the page for ``third`` also rechecks ``held_bytes()`` because ``parent`` is in
        # ``touched_shared`` and the backend exposes no external-commit counter.
        assert calls_at_eviction == [1, 2, 3, 4]
        assert held_bytes_calls == 4
    else:
        assert calls_at_eviction == [1, 2, 2, 3]
        assert held_bytes_calls == 3
    assert store.record_retention.held_bytes() - parent_node_bytes == max_bytes
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 4
    assert loss.body_bytes == (
        sum(sizes_by_id[item.item_id] for item in (first, second, third, large_unrelated)) + parent_node_bytes
    )
    assert store.read("acme", survivor.item_id).content == survivor.content
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [survivor.item_id]


def test_pruning_with_lifecycle_drops_credit_of_purged_promoted_node(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    def parent_with_two_children(prefix_id: str, scenario: str, filler: str) -> tuple[NewItem, list[NewItem]]:
        parent_record = conversation(prefix_id, 1, scenario=scenario, filler=filler)
        prefix = [*parent_record.payload["messages"], parent_record.payload["response"]["choices"][0]["message"]]
        children = [
            record_item(
                AgentRecord.create(
                    scenario=scenario,
                    request_type=RequestType.INFERENCE,
                    payload={
                        "model": "m",
                        "messages": [*prefix, {"role": "user", "content": f"{prefix_id}-q-{index}"}],
                        "tools": parent_record.payload["tools"],
                        "temperature": 0.5,
                        "response": {
                            "choices": [{"message": {"role": "assistant", "content": f"{prefix_id}-a-{index}"}}]
                        },
                    },
                    agent_record_id=f"{prefix_id}-child-{index}",
                    created_at=123.0,
                )
            )
            for index in range(2)
        ]
        return record_item(parent_record), children

    parent_one, (one_a, one_b) = parent_with_two_children("p1", "s1", "a" * 4000)
    parent_two, (two_a, two_b) = parent_with_two_children("p2", "s2", "b" * 4000)
    large_unrelated = inference_record("large-unrelated", "l" * 2000, scenario="s3")
    survivor = inference_record("survivor", "s" * 100, scenario="s3")
    store.create("acme", [parent_one, one_a, one_b, parent_two, two_a, two_b, large_unrelated, survivor])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent_one.item_id, parent_two.item_id])

    with store.transaction(read_only=True) as connection:
        items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
        parent_one_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent_one.item_id)
            ).scalar_one()
        )
        parent_two_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent_two.item_id)
            ).scalar_one()
        )
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }
    assert parent_one_node_bytes > sizes_by_id[large_unrelated.item_id] > 0

    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    purged_parent_one = False
    calls_at_eviction: list[int] = []

    def evict_then_purge_promoted(owner, rows):
        nonlocal purged_parent_one
        calls_at_eviction.append(held_bytes_calls)
        result = original_evict(owner, rows)
        if not purged_parent_one and any(row["item_id"] == two_a.item_id for row, _ in rows):
            purged_parent_one = True
            assert store.deleted_items.purge("acme", parent_one.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_purge_promoted)

    # ``parent_one`` is promoted mid-sweep on the page for ``two_a`` and purged immediately after. On ``two_b``,
    # ``delete_generation`` triggers reconciliation to drop ``parent_one``'s vanished credit immediately; when
    # ``parent_two`` is promoted on the next page, ``large_unrelated`` is evicted and live bytes stay within
    # ``max_bytes``.
    max_bytes = sizes_by_id[survivor.item_id]
    evicted = store.record_retention.prune(max_bytes)

    assert purged_parent_one is True
    assert evicted == 5
    if store.data_version() is None and not store.in_memory:
        # On PostgreSQL, the page for ``one_b`` also rechecks ``held_bytes()`` because ``parent_one`` is in
        # ``touched_shared`` and the backend exposes no external-commit counter.
        assert calls_at_eviction == [1, 2, 3, 4, 5]
        assert held_bytes_calls == 5
    else:
        assert calls_at_eviction == [1, 1, 2, 3, 4]
        assert held_bytes_calls == 4
    assert store.record_retention.held_bytes() - parent_two_node_bytes == max_bytes
    assert store.read("acme", survivor.item_id).content == survivor.content
    assert store.read_reference("acme", parent_two.item_id).content == parent_two.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [survivor.item_id]


def test_pruning_with_lifecycle_stops_after_concurrent_unrelated_delete(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
    unrelated = inference_record("unrelated", "u" * 2000)
    store.create("acme", [parent, first, second, third, fourth, unrelated])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.transaction(read_only=True) as connection:
        items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }

    # Budget equals the three surviving children plus their shared archived parent, so deleting ``unrelated`` after
    # ``first`` is evicted brings held bytes exactly to ``max_bytes`` while ``parent`` still has three live children.
    max_bytes = parent_node_bytes + sum(sizes_by_id[item.item_id] for item in (second, third, fourth))
    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    deleted_unrelated = False

    def evict_then_delete_unrelated(owner, rows):
        nonlocal deleted_unrelated
        result = original_evict(owner, rows)
        if not deleted_unrelated:
            deleted_unrelated = True
            assert store.delete("acme", unrelated.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_unrelated)

    evicted = store.record_retention.prune(max_bytes)

    assert deleted_unrelated is True
    assert evicted == 1
    assert held_bytes_calls == 2
    assert store.record_retention.held_bytes() == max_bytes
    loss = store.record_retention.loss("acme", "coding")
    assert loss.record_count == 1
    assert loss.body_bytes == sizes_by_id[first.item_id]
    assert store.read("acme", unrelated.item_id) is None
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
        second.item_id,
        third.item_id,
        fourth.item_id,
    ]


def test_pruning_with_lifecycle_stops_after_external_sqlite_delete(tmp_path, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data_dir = tmp_path / "data"
    with (
        closing(task_files),
        closing(SQLiteDataStore(data_dir, task_files)) as store,
        closing(SQLiteDataStore(data_dir, task_files)) as other,
    ):

        class Policy(ItemLifecycle):
            """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

            def archive(self, owner, item_ids):
                return store.deactivate_many(owner, item_ids)

            def purge_at(self, item):
                return None

        parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
        unrelated = inference_record("unrelated", "u" * 2000)
        store.create("acme", [parent, first, second, third, fourth, unrelated])
        store.deleted_items.lifecycle = Policy()
        store.deleted_items.lifecycle.archive("acme", [parent.item_id])

        with store.transaction(read_only=True) as connection:
            items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
            parent_node_bytes = int(
                connection.execute(
                    select(nodes.c.body_bytes)
                    .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                    .where(deleted.c.item_id == parent.item_id)
                ).scalar_one()
            )
            sizes_by_id = {
                row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
                for row in connection.execute(
                    select(
                        items.c.item_id,
                        func.length(items.c.content_json).label("row_bytes"),
                        nodes.c.body_bytes.label("node_bytes"),
                    ).join(nodes, nodes.c.node_sequence == items.c.sequence)
                ).mappings()
            }

        max_bytes = parent_node_bytes + sum(sizes_by_id[item.item_id] for item in (second, third, fourth))
        original_held_bytes = store.record_retention.held_bytes
        held_bytes_calls = 0

        def spy_held_bytes(*args, **kwargs):
            nonlocal held_bytes_calls
            held_bytes_calls += 1
            return original_held_bytes(*args, **kwargs)

        original_evict = store.record_retention.evict_records
        deleted_externally = False

        def evict_then_delete_externally(owner, rows):
            nonlocal deleted_externally
            result = original_evict(owner, rows)
            if not deleted_externally:
                deleted_externally = True
                assert other.deleted_items.delete("acme", unrelated.item_id, permanent=True) is True
            return result

        monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
        monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_externally)

        evicted = store.record_retention.prune(max_bytes)

        assert deleted_externally is True
        assert evicted == 1
        assert held_bytes_calls == 2
        assert store.record_retention.held_bytes() == max_bytes
        assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
            second.item_id,
            third.item_id,
            fourth.item_id,
        ]


def check_external_delete_stops_lifecycle_prune(store, other, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
    unrelated = inference_record("unrelated", "u" * 2000)
    store.create("acme", [parent, first, second, third, fourth, unrelated])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [parent.item_id])

    with store.transaction(read_only=True) as connection:
        items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
        parent_node_bytes = int(
            connection.execute(
                select(nodes.c.body_bytes)
                .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                .where(deleted.c.item_id == parent.item_id)
            ).scalar_one()
        )
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }

    max_bytes = parent_node_bytes + sum(sizes_by_id[item.item_id] for item in (second, third, fourth))
    original_held_bytes = store.record_retention.held_bytes
    held_bytes_calls = 0

    def spy_held_bytes(*args, **kwargs):
        nonlocal held_bytes_calls
        held_bytes_calls += 1
        return original_held_bytes(*args, **kwargs)

    original_evict = store.record_retention.evict_records
    deleted_externally = False

    def evict_then_delete_externally(owner, rows):
        nonlocal deleted_externally
        result = original_evict(owner, rows)
        if not deleted_externally:
            deleted_externally = True
            assert other.deleted_items.delete("acme", unrelated.item_id, permanent=True) is True
        return result

    monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_externally)

    evicted = store.record_retention.prune(max_bytes)

    assert deleted_externally is True
    assert evicted == 1
    assert held_bytes_calls == 2
    assert store.record_retention.held_bytes() == max_bytes
    assert store.read("acme", unrelated.item_id) is None
    assert store.read_reference("acme", parent.item_id).content == parent.content
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
        second.item_id,
        third.item_id,
        fourth.item_id,
    ]


def test_pruning_with_lifecycle_stops_after_external_delete_without_data_version(tmp_path, monkeypatch):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data_dir = tmp_path / "data"
    with (
        closing(task_files),
        closing(SQLiteDataStore(data_dir, task_files)) as store,
        closing(SQLiteDataStore(data_dir, task_files)) as other,
    ):
        assert store.in_memory is False
        monkeypatch.setattr(store, "data_version", lambda: None)
        assert store.data_version() is None
        check_external_delete_stops_lifecycle_prune(store, other, monkeypatch)


def test_pruning_with_lifecycle_stops_after_external_postgres_delete(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
    ):
        assert store.in_memory is False
        assert store.data_version() is None
        check_external_delete_stops_lifecycle_prune(store, other, monkeypatch)


def test_pruning_with_lifecycle_observes_delete_committed_during_data_version(tmp_path, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files)) as store:

        class Policy(ItemLifecycle):
            """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

            def archive(self, owner, item_ids):
                return store.deactivate_many(owner, item_ids)

            def purge_at(self, item):
                return None

        parent, (first, second, third, fourth) = shared_parent_and_children(4, "p" * 4000)
        unrelated = inference_record("unrelated", "u" * 2000)
        store.create("acme", [parent, first, second, third, fourth, unrelated])
        store.deleted_items.lifecycle = Policy()
        store.deleted_items.lifecycle.archive("acme", [parent.item_id])

        with store.transaction(read_only=True) as connection:
            items, deleted, nodes = store.items_table, store.deleted_table, store.nodes_table
            parent_node_bytes = int(
                connection.execute(
                    select(nodes.c.body_bytes)
                    .join(deleted, deleted.c.sequence == nodes.c.node_sequence)
                    .where(deleted.c.item_id == parent.item_id)
                ).scalar_one()
            )
            sizes_by_id = {
                row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
                for row in connection.execute(
                    select(
                        items.c.item_id,
                        func.length(items.c.content_json).label("row_bytes"),
                        nodes.c.body_bytes.label("node_bytes"),
                    ).join(nodes, nodes.c.node_sequence == items.c.sequence)
                ).mappings()
            }

        max_bytes = parent_node_bytes + sum(sizes_by_id[item.item_id] for item in (second, third, fourth))
        original_held_bytes = store.record_retention.held_bytes
        held_bytes_calls = 0

        def spy_held_bytes(*args, **kwargs):
            nonlocal held_bytes_calls
            held_bytes_calls += 1
            return original_held_bytes(*args, **kwargs)

        original_data_version = store.data_version
        data_version_calls = 0
        deleted_during_wait = False
        generation_before = store.delete_generation
        version_before: int | None = None
        version_after: int | None = None

        def delete_inside_data_version():
            nonlocal data_version_calls, deleted_during_wait, version_before, version_after
            data_version_calls += 1
            if data_version_calls == 2:
                # Commit a same-process delete while pruning is in ``data_version()`` on page 2 (after ``first`` was
                # evicted and ``parent`` entered ``touched_shared``). The same connection's commit leaves SQLite's
                # ``PRAGMA data_version`` unchanged, so only reading ``delete_generation`` after ``data_version()``
                # catches it before selecting ``second``.
                version_before = original_data_version()
                assert store.delete("acme", unrelated.item_id) is True
                deleted_during_wait = True
                version_after = original_data_version()
                return version_after
            return original_data_version()

        monkeypatch.setattr(store.record_retention, "held_bytes", spy_held_bytes)
        monkeypatch.setattr(store, "data_version", delete_inside_data_version)

        evicted = store.record_retention.prune(max_bytes)

        assert data_version_calls == 2
        assert deleted_during_wait is True
        assert version_after == version_before
        assert store.delete_generation == generation_before + 1
        assert evicted == 1
        assert held_bytes_calls == 2
        assert store.record_retention.held_bytes() == max_bytes
        assert store.read("acme", unrelated.item_id) is None
        assert store.read_reference("acme", parent.item_id).content == parent.content
        assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [
            second.item_id,
            third.item_id,
            fourth.item_id,
        ]


def test_pruning_with_lifecycle_stops_after_concurrent_delete_without_shared_parent(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    first = inference_record("first", "f" * 500)
    second = inference_record("second", "s" * 500)
    unrelated = inference_record("unrelated", "u" * 2000)
    store.create("acme", [first, second, unrelated])
    store.deleted_items.lifecycle = Policy()

    with store.transaction(read_only=True) as connection:
        items, nodes = store.items_table, store.nodes_table
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }

    max_bytes = sizes_by_id[second.item_id]
    original_evict = store.record_retention.evict_records
    deleted_unrelated = False

    def evict_then_delete_unrelated(owner, rows):
        nonlocal deleted_unrelated
        result = original_evict(owner, rows)
        if not deleted_unrelated:
            deleted_unrelated = True
            assert store.delete("acme", unrelated.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_delete_unrelated)

    evicted = store.record_retention.prune(max_bytes)

    assert deleted_unrelated is True
    assert evicted == 1
    assert store.read("acme", second.item_id).content == second.content
    assert store.read("acme", unrelated.item_id) is None
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [second.item_id]


def test_delete_generation_tracks_committed_deletes_and_ignores_rollbacks_and_evictions(store):
    first = inference_record("first", "f" * 200)
    second = inference_record("second", "s" * 200)
    store.create("acme", [first, second])
    initial = store.delete_generation

    with pytest.raises(RuntimeError, match="abort"), store.transaction() as connection:
        rows = store.rows(connection, "acme", [first.item_id], content=False)
        assert store.deleted_items.delete_rows(connection, "acme", rows, permanent=True)
        raise RuntimeError("abort")
    assert store.delete_generation == initial
    assert store.read("acme", first.item_id) is not None

    assert store.record_retention.prune(0) == 2
    assert store.delete_generation == initial

    store.create("acme", [first])
    assert store.delete("acme", first.item_id) is True
    assert store.delete_generation == initial + 1


def test_finish_delete_mark_skips_info_on_invalidated_connection(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files)) as store:
        first = inference_record("first", "f" * 200)
        store.create("acme", [first])
        initial = store.delete_generation

        class InvalidatedConnection:
            invalidated = True

            @property
            def info(self):
                raise AssertionError("connection.info must not be accessed on an invalidated connection")

        store.finish_delete_mark(InvalidatedConnection(), committed=False)
        store.finish_delete_mark(InvalidatedConnection(), committed=True)
        assert store.delete_generation == initial

        connect_attempts = 0

        def fail_connect(dialect, conn_rec, cargs, cparams):
            nonlocal connect_attempts
            connect_attempts += 1
            raise RuntimeError("unexpected reconnect")

        sqlalchemy.event.listen(store.engine, "do_connect", fail_connect)
        try:
            with pytest.raises(RuntimeError, match="disconnect"), store.transaction() as connection:
                rows = store.rows(connection, "acme", [first.item_id], content=False)
                assert store.deleted_items.delete_rows(connection, "acme", rows, permanent=True)
                connection.invalidate()
                raise RuntimeError("disconnect")
        finally:
            sqlalchemy.event.remove(store.engine, "do_connect", fail_connect)

        assert connect_attempts == 0
        assert store.connection.invalidated is True
        assert store.delete_generation == initial


def test_purge_rows_matches_sequence_and_cutoff_and_releases_once(store):
    first, second, third = calls(1, 2, 3)
    store.create("acme", [first, second, third])
    assert node_counts(store) == (3, 5)
    store.delete("acme", first.item_id)
    with store.transaction() as connection:
        row = store.deleted_items.deleted_rows(connection, "acme", [first.item_id])[first.item_id]
        # Duplicate entries in one call and a replayed call release call-1's node only once.
        assert store.deleted_items.purge_rows(connection, "acme", [row, row]) == 1
        assert store.deleted_items.purge_rows(connection, "acme", [row]) == 0
    assert node_counts(store) == (3, 4)
    assert store.read("acme", second.item_id).content == second.content
    assert store.read("acme", third.item_id).content == third.content

    # A stale sequence does not delete a newer deleted item with the same ID.
    store.create("acme", [first])
    store.delete("acme", first.item_id)
    with store.transaction() as connection:
        assert store.deleted_items.purge_rows(connection, "acme", [row]) == 0
        newer = store.deleted_items.deleted_rows(connection, "acme", [first.item_id])[first.item_id]
        # A row deleted at or after the cutoff is left in place when ``before`` is given.
        assert store.deleted_items.purge_rows(connection, "acme", [newer], before=float(newer["deleted_at"])) == 0
    assert len(store.deleted_items.read("acme", [first.item_id])) == 1
    with store.transaction() as connection:
        assert (
            store.deleted_items.purge_rows(connection, "acme", [newer], before=float(newer["deleted_at"]) + 1.0) == 1
        )
    assert store.deleted_items.read("acme", [first.item_id]) == ()
    assert store.read("acme", second.item_id).content == second.content


def test_purge_rows_batches_more_than_half_in_list_size(store):
    count = IN_LIST_SIZE // 2 + 5
    items = [trajectory(f"b-{index}") for index in range(count)]
    store.create("acme", items)
    store.delete_many("acme", [item.item_id for item in items])
    with store.transaction() as connection:
        rows = list(store.deleted_items.deleted_rows(connection, "acme", [item.item_id for item in items]).values())
        assert store.deleted_items.purge_rows(connection, "acme", rows) == count
    assert store.deleted_items.page("acme") == ()


def test_purge_rows_compiles_for_postgresql():
    from sqlalchemy import MetaData, delete, tuple_
    from sqlalchemy.dialects import postgresql

    from reef.storage.sql.data.schema import data_tables

    deleted = data_tables(MetaData(), sqlite=False)[10]
    statement = (
        delete(deleted)
        .where(deleted.c.owner == "acme", tuple_(deleted.c.item_id, deleted.c.sequence).in_([("a", 1), ("b", 2)]))
        .returning(deleted.c.sequence, deleted.c.message_field)
    )
    compiled = str(statement.compile(dialect=postgresql.dialect()))
    assert "(data_deleted_item.item_id, data_deleted_item.sequence) IN" in compiled
    assert "RETURNING data_deleted_item.sequence, data_deleted_item.message_field" in compiled


def test_overlapping_purge_restore_and_delete_keep_live_nodes_readable(open_durable_store, monkeypatch):
    first, second, third = calls(1, 2, 3)
    with closing(open_durable_store()) as store:
        if isinstance(store, SQLiteDataStore):
            with closing(open_durable_store()) as other:
                check_serialized_purge_and_restore(store, other, monkeypatch, first, second, third)
        else:
            check_overlapping_purge_restore_and_delete(store, monkeypatch, first, second, third)


def check_serialized_purge_and_restore(store, other, monkeypatch, first, second, third):
    # SQLite excludes a second writer already at the first read of the deleted item. Exercise both commit orders.
    lock = store.lock_scenarios

    def check_write_lock(*args, **kwargs):
        assert_sqlite_writer_excluded(other)
        return lock(*args, **kwargs)

    store.create("acme", [first, second, third])
    for restore_first in (True, False):
        assert store.delete("acme", first.item_id)
        with monkeypatch.context() as patch:
            probe = Mock(side_effect=check_write_lock)
            patch.setattr(store, "lock_scenarios", probe)
            if restore_first:
                store.deleted_items.restore("acme", [first.item_id])
            else:
                assert store.deleted_items.purge("acme", first.item_id)
            probe.assert_called()
        if restore_first:
            assert not other.deleted_items.purge("acme", first.item_id)
            assert other.read("acme", first.item_id).content == first.content
            assert node_counts(other) == (3, 5)
        else:
            with pytest.raises(ItemNotFoundError):
                other.deleted_items.restore("acme", [first.item_id])
            assert node_counts(other) == (3, 4)
        assert [other.read("acme", item.item_id).content for item in (second, third)] == [
            second.content,
            third.content,
        ]


def check_overlapping_purge_restore_and_delete(store, monkeypatch, first, second, third):

    def reset():
        for item_id in (first.item_id, second.item_id, third.item_id):
            if store.read("acme", item_id) is not None:
                store.delete("acme", item_id)
            store.deleted_items.purge("acme", item_id)
        store.create("acme", [first, second, third])
        store.delete("acme", first.item_id)

    # Restore wins before purge acquires the scenario lock: purge returns False and leaves every call readable.
    reset()
    original_lock = store.lock_scenarios

    def restore_then_lock(connection, owner, scenarios, **modes):
        monkeypatch.undo()
        store.deleted_items.restore("acme", [first.item_id])
        return original_lock(connection, owner, scenarios, **modes)

    monkeypatch.setattr(store, "lock_scenarios", restore_then_lock)
    assert store.deleted_items.purge("acme", first.item_id) is False
    assert node_counts(store) == (3, 5)
    assert [store.read("acme", item.item_id).content for item in (first, second, third)] == [
        item.content for item in (first, second, third)
    ]
    # Deleting and purging call-1 afterwards must still keep call-2 and call-3 readable.
    store.delete("acme", first.item_id)
    assert store.deleted_items.purge("acme", first.item_id) is True
    assert [store.read("acme", item.item_id).content for item in (second, third)] == [second.content, third.content]

    # Purge wins before restore acquires its locks: restore raises ItemNotFoundError.
    reset()
    original_lock_uses = store.uses.lock_uses

    def purge_then_lock_uses(connection, owner, metadata):
        monkeypatch.undo()
        assert store.deleted_items.purge("acme", first.item_id) is True
        return original_lock_uses(connection, owner, metadata)

    monkeypatch.setattr(store.uses, "lock_uses", purge_then_lock_uses)
    with pytest.raises(ItemNotFoundError):
        store.deleted_items.restore("acme", [first.item_id])
    assert node_counts(store) == (3, 4)
    assert store.read("acme", second.item_id).content == second.content

    # Purge + recreate + re-delete with identical metadata before restore finishes: restore raises ItemConflictError.
    reset()
    original_lock_uses = store.uses.lock_uses

    def replace_then_lock_uses(connection, owner, metadata):
        monkeypatch.undo()
        assert store.deleted_items.purge("acme", first.item_id) is True
        store.create("acme", [first])
        store.delete("acme", first.item_id)
        return original_lock_uses(connection, owner, metadata)

    monkeypatch.setattr(store.uses, "lock_uses", replace_then_lock_uses)
    with pytest.raises(ItemConflictError, match="changed while it was being restored"):
        store.deleted_items.restore("acme", [first.item_id])
    assert store.read("acme", first.item_id) is None

    # Restore + re-delete with newer timestamp before purge_before acquires lock: purge_before leaves it intact.
    reset()
    cutoff = time.time() - 10.0
    with store.transaction() as connection:
        deleted = store.deleted_table
        connection.execute(
            sqlalchemy.update(deleted)
            .where(deleted.c.owner == "acme", deleted.c.item_id == first.item_id)
            .values(deleted_at=cutoff - 60.0)
        )
    original_lock = store.lock_scenarios

    def redelete_then_lock(connection, owner, scenarios, **modes):
        monkeypatch.undo()
        store.deleted_items.restore("acme", [first.item_id])
        store.delete("acme", first.item_id)
        return original_lock(connection, owner, scenarios, **modes)

    monkeypatch.setattr(store, "lock_scenarios", redelete_then_lock)
    assert store.deleted_items.purge_before(cutoff) == 0
    assert len(store.deleted_items.read("acme", [first.item_id])) == 1
    assert node_counts(store) == (3, 5)


def test_overlapping_purges_and_restore_on_postgres(postgres_config, tmp_path):
    from sqlalchemy import text

    from reef.storage.sql.setup import advisory_lock_key

    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as first_store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as second_store,
    ):
        key = advisory_lock_key("reef-data-use", "acme", "coding", namespace=first_store.advisory_lock_namespace)
        high, low = (key >> 32) & 0xFFFFFFFF, key & 0xFFFFFFFF

        def wait_until_blocked(expected: int) -> None:
            deadline = time.monotonic() + 30
            with first_store.engine.connect() as observer:
                while True:
                    count = observer.scalar(
                        text(
                            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                            "AND classid::bigint = :high AND objid::bigint = :low"
                        ),
                        {"high": high, "low": low},
                    )
                    if int(count or 0) >= expected:
                        return
                    assert time.monotonic() < deadline
                    time.sleep(0.02)

        def run_overlap(target: str, actions: tuple):
            items = calls(1, 2, 3)
            for item in items:
                if first_store.read("acme", item.item_id) is not None:
                    first_store.delete("acme", item.item_id)
                first_store.deleted_items.purge("acme", item.item_id)
            first_store.create("acme", items)
            first_store.delete("acme", target)
            with first_store.transaction() as connection:
                deleted = first_store.deleted_table
                connection.execute(
                    sqlalchemy.update(deleted)
                    .where(deleted.c.owner == "acme", deleted.c.item_id == target)
                    .values(deleted_at=time.time() - 31 * 86400)
                )
            with ThreadPoolExecutor(2) as pool, first_store.transaction() as holder:
                first_store.lock_scenarios(holder, "acme", ["coding"])
                futures = []
                for count, (replica, action) in enumerate(zip((first_store, second_store), actions, strict=True), 1):
                    futures.append(pool.submit(action, replica, target))
                    wait_until_blocked(count)
            results = []
            for future in futures:
                try:
                    results.append(future.result(timeout=60))
                except ItemNotFoundError:
                    results.append("not-found")
            for item in items:
                if first_store.read_many("acme", [item.item_id], content=False):
                    assert first_store.read_many("acme", [item.item_id])[0].content == item.content
            first_store.query("acme", ItemFilter(scenario="coding"))
            return results

        # Two overlapping purges of ancestor call-1.
        results = run_overlap(
            "coding/call-1",
            (lambda s, i: s.deleted_items.purge("acme", i), lambda s, i: s.deleted_items.purge("acme", i)),
        )
        assert sorted(results) == [False, True]
        first_store.create("acme", calls(4))
        assert first_store.read_many("acme", ["coding/call-4"])[0].content == calls(4)[0].content
        first_store.delete("acme", "coding/call-4")
        first_store.deleted_items.purge("acme", "coding/call-4")

        # Two overlapping purge_before calls on ancestor call-1.
        cutoff = time.time() - 30 * 86400
        results = run_overlap(
            "coding/call-1",
            (lambda s, _: s.deleted_items.purge_before(cutoff), lambda s, _: s.deleted_items.purge_before(cutoff)),
        )
        assert sorted(results) == [0, 1]

        # Overlapping restore and purge on leaf call-3.
        results = run_overlap(
            "coding/call-3",
            (
                lambda s, i: [item.item_id for item in s.deleted_items.restore("acme", [i])],
                lambda s, i: s.deleted_items.purge("acme", i),
            ),
        )
        assert results in ([["coding/call-3"], False], ["not-found", True])


def test_restore_refuses_removed_or_replaced_deleted_row(store, monkeypatch):
    (first,) = calls(1)
    store.create("acme", [first])
    store.delete("acme", first.item_id)
    original_deleted_rows = store.deleted_items.deleted_rows

    def vanished_on_recheck(connection, owner, item_ids, *, lock=False):
        nonlocal seen
        seen += 1
        if seen == 2:
            return {}
        return original_deleted_rows(connection, owner, item_ids, lock=lock)

    seen = 0
    monkeypatch.setattr(store.deleted_items, "deleted_rows", vanished_on_recheck)
    with pytest.raises(ItemNotFoundError, match="no deleted item"):
        store.deleted_items.restore("acme", [first.item_id])
    assert store.read("acme", first.item_id) is None

    def replaced_sequence_on_recheck(connection, owner, item_ids, *, lock=False):
        nonlocal seen
        seen += 1
        rows = original_deleted_rows(connection, owner, item_ids, lock=lock)
        if seen == 2:
            return {key: {**value, "sequence": int(value["sequence"]) + 1} for key, value in rows.items()}
        return rows

    seen = 0
    monkeypatch.setattr(store.deleted_items, "deleted_rows", replaced_sequence_on_recheck)
    with pytest.raises(ItemConflictError, match="changed while it was being restored"):
        store.deleted_items.restore("acme", [first.item_id])
    assert store.read("acme", first.item_id) is None


# Fixes: 7b7a910b3
@settings(max_examples=5, deadline=None)
@given(st.integers(10, 1000), st.integers(1, 100), st.booleans())
def test_concurrent_registration_and_reuse_defeat_a_stale_job_expiry_scan(cutoff, delay, reverse):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        with (
            closing(LocalTaskFileStore(root / "tasks")) as files,
            closing(SQLiteDataStore(root / "data", files)) as first,
            closing(SQLiteDataStore(root / "data", files)) as second,
        ):
            stores = (second, first) if reverse else (first, second)
            ready = threading.Barrier(2)

            def register(store, used_at):
                ready.wait(timeout=30)
                store.job_directories.uses.write_use("same-key", used_at)

            with ThreadPoolExecutor(2) as pool:
                writes = [
                    pool.submit(register, store, tick)
                    for store, tick in zip(stores, (cutoff - 1, cutoff + delay), strict=True)
                ]
                for write in writes:
                    write.result(timeout=30)
            uses = first.job_directories.uses
            assert uses.unused_since(cutoff) == ()
            assert uses.unused_since(cutoff + delay + 1) == ("same-key",)

            patch.setattr(time, "time", lambda: cutoff - 1)
            sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
            job = JobData("first", (sample,))
            saved = first.job_directories.write(job)
            scan = uses.unused_since
            opened = []

            def refresh_after_scan(tick):
                expired = scan(tick)
                assert expired == (saved.directory_key,)
                opened.append(second.job_directories.open(saved.to_dict()))
                return expired

            patch.setattr(time, "time", lambda: cutoff + delay)
            patch.setattr(uses, "unused_since", refresh_after_scan)
            assert first.job_directories.delete_unused(cutoff) == 0
            assert opened[0].read() == job


# Fixes: 650260b9a
@settings(max_examples=10, deadline=None)
@given(st.text("é数学猫δab", min_size=1, max_size=9))
def test_restoring_after_archive_cannot_resurrect_a_unicode_scenario(suffix):
    name = "数" + suffix
    peer = name + "b"
    with (
        TemporaryDirectory() as root,
        closing(LocalTaskFileStore(Path(root))) as files,
        closing(SQLiteDataStore(None, files)) as database,
    ):
        database.create("acme", [trajectory("t", scenarios={name: "train", peer: "train"})])
        database.delete("acme", "t")
        database.delete_scenario("acme", name)
        database.deleted_items.restore("acme", ["t"])
        assert uses_of(database, name, kind="trajectory") == []
        assert uses_of(database, peer, kind="trajectory") == [("t", "train", None)]


# Fixes: cb7a75598
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 5), st.integers(1, 4), st.sampled_from(["a", "猫", "🎯"]))
def test_prune_can_reclaim_deleted_nodes_without_losing_older_live_rows(removed, kept, character):
    with (
        TemporaryDirectory() as root,
        closing(LocalTaskFileStore(Path(root))) as files,
        closing(SQLiteDataStore(None, files)) as database,
    ):
        live = [inference_record(f"keep-{i}", character * 128) for i in range(kept)]
        database.create("acme", live)
        cap = held_record_bytes(database)
        expired = [inference_record(f"drop-{i}", character * 256) for i in range(removed)]
        database.create("acme", expired)
        database.delete_many("acme", [item.item_id for item in expired])
        assert held_record_bytes(database) > cap
        assert database.record_retention.prune(cap) == 0
        assert database.deleted_items.page("acme") == ()
        assert held_record_bytes(database) == cap
        assert [database.read("acme", item.item_id).content for item in live] == [item.content for item in live]
        assert database.record_retention.loss("acme", "coding") == RecordLoss()


@settings(max_examples=12, deadline=None)
@given(st.integers(0, 4), st.integers(1, 4), st.integers(0, 3), st.sampled_from(["a", "海", "🦀"]))
@example(0, 1, 0, "a")
@example(1, 2, 1, "海")
def test_pruning_charges_a_shared_parent_only_when_its_last_child_leaves(first, second, kept, character):
    parent, children = shared_parent_and_children(first + second + kept, character * 128)
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as store:
        store.create("acme", [parent, *children])
        retention = store.record_retention
        before = retention.held_bytes()
        nodes, items = store.nodes_table, store.items_table
        with store.transaction(read_only=True) as connection:
            # The parent row can go immediately. Its node must survive while any child still needs it.
            sizes = connection.execute(
                select(retention.item_bytes(), nodes.c.body_bytes)
                .join(nodes, items.c.sequence == nodes.c.node_sequence)
                .order_by(items.c.sequence)
            ).all()
        assert len(sizes) == len(children) + 1
        for dropped, batch in ((first, 1 + first), (first + second, second)):
            survivors = sizes[1 + dropped :]
            cap = sum(row + node for row, node in survivors) + (sizes[0][1] if survivors else 0)
            assert retention.prune(cap) == batch
            assert retention.held_bytes() == cap
            assert retention.loss("acme", "coding").body_bytes == before - cap
            assert node_counts(store) == (len(survivors) + bool(survivors), 2 * len(survivors))
            for child in children[dropped:]:
                assert store.read("acme", child.item_id).content == child.content


def test_task_reclamation_waits_for_an_existing_digest_to_be_published(open_durable_store, tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    source = tmp_path / "task"
    source.mkdir()
    began = threading.Event()
    admitted = threading.Event()
    release = threading.Event()
    with closing(open_durable_store()) as writer, closing(open_durable_store()) as collector:
        digest = writer.task_files.write(task_partition("owner"), source)
        original = writer.item_writes.prepare_create

        def pause_after_resolution(*args, **kwargs):
            create = original(*args, **kwargs)
            admitted.set()
            assert release.wait(timeout=10)
            return create

        def collect():
            began.set()
            collector.maintain()

        monkeypatch.setattr(writer.item_writes, "prepare_create", pause_after_resolution)
        new = NewItem("task", TaskFilesReference(digest), {"kind": "task"})
        with ThreadPoolExecutor(max_workers=2) as threads:
            publish = threads.submit(writer.create, "owner", [new])
            try:
                assert admitted.wait(timeout=10)
                sweep = threads.submit(collect)
                assert began.wait(timeout=10)
                with pytest.raises(FutureTimeoutError):
                    sweep.result(timeout=0.2)
            finally:
                release.set()
            (stored,) = publish.result(timeout=10)
            sweep.result(timeout=10)
        assert collector.task_path(stored).is_dir()


def test_a_retained_job_keeps_its_task_after_purge(store, tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    source = tmp_path / "task"
    source.mkdir()
    (item,) = store.create("owner", [NewItem("task", source, {"kind": "task"})])
    sample = TaskSample(store.task_path(item), files=store.item_task_files(item))
    ref = store.job_directories.write(JobData("job-1", (sample,)))
    assert store.delete("owner", "task")
    assert store.deleted_items.purge("owner", "task")
    store.maintain()
    assert ref.read().samples[0].task_path.is_dir()
    assert store.job_directories.delete_unused(time.time() + 1) == 1
    store.maintain()
    assert not store.task_files.contains(task_partition("owner"), item.digest, "task")


@given(owner=st.text(min_size=1, max_size=16), age=st.integers(1, 2000), ttl=st.integers(1, 50))
@example(owner="acme\nwest", age=360, ttl=30)
@settings(max_examples=20, deadline=None)
def test_task_reclamation_dates_inactivity_from_the_last_reference(owner, age, ttl):
    with TemporaryDirectory() as temp, closing(LocalTaskFileStore()) as files:
        source = Path(temp) / "task"
        source.mkdir()
        partition = task_partition(owner)
        digest = files.write(partition, source)
        (files.partition_directory(partition) / ".partition").unlink()
        # A write of already stored files registers even a partition from before this feature.
        assert files.write(partition, source) == digest
        assert files.digests() == ((partition, digest),)

        def collect(now):
            return files.reclaim_unused(lambda candidates: set(), now=now, ttl=ttl)

        assert collect(100) == 0
        assert files.reclaim_unused(lambda candidates: candidates, now=100 + age, ttl=ttl) == 0
        assert collect(100 + age) == 0
        assert collect(100 + age + ttl - 1) == 0
        with files.hold(files.path(partition, digest)):
            assert collect(100 + age + ttl) == 0
            assert files.contains(partition, digest, "task")
        assert collect(100 + age + ttl) == 0
        assert collect(100 + age + 2 * ttl) == 1
        assert not files.contains(partition, digest, "task")


def test_pruning_with_lifecycle_clears_cascaded_parent_count_after_concurrent_purge(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    parent, (child_inactive, child_live) = shared_parent_and_children(2, "p" * 4000)
    first_live = inference_record("first-live", "f" * 500)
    survivor = inference_record("survivor", "s" * 100)
    # Put ``first_live`` before ``child_live`` so page 1 evicts ``first_live`` before ``child_inactive`` is purged.
    store.create("acme", [parent, child_inactive, first_live, child_live, survivor])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [child_inactive.item_id])

    with store.transaction(read_only=True) as connection:
        items, nodes = store.items_table, store.nodes_table
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }

    original_evict = store.record_retention.evict_records
    purged_child = False

    def evict_then_purge_inactive_child(owner, rows):
        nonlocal purged_child
        result = original_evict(owner, rows)
        if not purged_child:
            purged_child = True
            assert store.deleted_items.purge("acme", child_inactive.item_id) is True
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_purge_inactive_child)
    max_bytes = sizes_by_id[survivor.item_id]
    # ``parent`` starts with one inactive child (``child_inactive``) and one live child (``child_live``).
    # After ``first_live`` is evicted, purging ``child_inactive`` drops ``parent.record_count`` to 1 while
    # ``data_deleted_item`` is empty; ``parent`` must not be wrongly promoted into ``inactive_only_bytes``.
    evicted = store.record_retention.prune(max_bytes)

    assert purged_child is True
    assert evicted == 3
    assert store.record_retention.held_bytes() == max_bytes
    assert store.record_retention.prune(max_bytes) == 0
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [survivor.item_id]


def test_pruning_with_lifecycle_drops_credit_after_concurrent_restore(store, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)

    class Policy(ItemLifecycle):
        """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    restored = inference_record("restored", "r" * 4000)
    first_live = inference_record("first-live", "f" * 500)
    second_live = inference_record("second-live", "m" * 500)
    survivor = inference_record("survivor", "s" * 100)
    store.create("acme", [restored, first_live, second_live, survivor])
    store.deleted_items.lifecycle = Policy()
    store.deleted_items.lifecycle.archive("acme", [restored.item_id])

    with store.transaction(read_only=True) as connection:
        items, nodes = store.items_table, store.nodes_table
        sizes_by_id = {
            row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
            for row in connection.execute(
                select(
                    items.c.item_id,
                    func.length(items.c.content_json).label("row_bytes"),
                    nodes.c.body_bytes.label("node_bytes"),
                ).join(nodes, nodes.c.node_sequence == items.c.sequence)
            ).mappings()
        }

    original_evict = store.record_retention.evict_records
    did_restore = False

    def evict_then_restore(owner, rows):
        nonlocal did_restore
        result = original_evict(owner, rows)
        if not did_restore:
            did_restore = True
            store.deleted_items.restore("acme", [restored.item_id])
        return result

    monkeypatch.setattr(store.record_retention, "evict_records", evict_then_restore)
    max_bytes = sizes_by_id[survivor.item_id]
    store.record_retention.prune(max_bytes)

    assert did_restore is True
    assert store.record_retention.held_bytes() <= max_bytes
    assert store.record_retention.prune(max_bytes) == 0


def test_pruning_with_lifecycle_reconciles_external_sqlite_restore(tmp_path, monkeypatch):
    from reef.storage.data.deleted_items import ItemLifecycle
    from reef.storage.sql.data import retention as retention_module

    monkeypatch.setattr(retention_module, "PRUNE_PAGE_SIZE", 1)
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data_dir = tmp_path / "data"
    with (
        closing(task_files),
        closing(SQLiteDataStore(data_dir, task_files)) as store,
        closing(SQLiteDataStore(data_dir, task_files)) as other,
    ):

        class Policy(ItemLifecycle):
            """Test lifecycle policy that archives items into ``data_deleted_item`` without scheduling automatic purge."""

            def archive(self, owner, item_ids):
                return store.deactivate_many(owner, item_ids)

            def purge_at(self, item):
                return None

        restored = inference_record("restored", "r" * 4000)
        first_live = inference_record("first-live", "f" * 500)
        second_live = inference_record("second-live", "m" * 500)
        survivor = inference_record("survivor", "s" * 100)
        store.create("acme", [restored, first_live, second_live, survivor])
        store.deleted_items.lifecycle = Policy()
        store.deleted_items.lifecycle.archive("acme", [restored.item_id])

        with store.transaction(read_only=True) as connection:
            items, nodes = store.items_table, store.nodes_table
            sizes_by_id = {
                row["item_id"]: int(row["row_bytes"]) + int(row["node_bytes"])
                for row in connection.execute(
                    select(
                        items.c.item_id,
                        func.length(items.c.content_json).label("row_bytes"),
                        nodes.c.body_bytes.label("node_bytes"),
                    ).join(nodes, nodes.c.node_sequence == items.c.sequence)
                ).mappings()
            }

        original_evict = store.record_retention.evict_records
        did_restore = False

        def evict_then_restore_externally(owner, rows):
            nonlocal did_restore
            result = original_evict(owner, rows)
            if not did_restore:
                did_restore = True
                other.deleted_items.restore("acme", [restored.item_id])
            return result

        monkeypatch.setattr(store.record_retention, "evict_records", evict_then_restore_externally)
        max_bytes = sizes_by_id[survivor.item_id]
        store.record_retention.prune(max_bytes)

        assert did_restore is True
        assert store.record_retention.held_bytes() <= max_bytes
        assert store.record_retention.prune(max_bytes) == 0
