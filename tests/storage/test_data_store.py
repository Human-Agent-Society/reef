"""The data store contract (RFC #1028), for every store: items of content and metadata, each in one owner."""

from __future__ import annotations

import itertools
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import sqlalchemy
import sqlalchemy.event
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select

from reef.config.settings import ServiceSettings
from reef.core.http.wire import parse_request_headers, with_request_tags
from reef.core.trajectory.index import (
    TrajectoryIndex,
    declared_parent,
)
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.deploy.server.startup import build_dispatcher
from reef.protocol.base import ReefError, canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data import store as data_module
from reef.storage.data.item_kinds import (
    TaskFilesReference,
    copied_record,
    json_digest,
    task_partition,
)
from reef.storage.data.items import (
    ItemConflictError,
    ItemNotFoundError,
    ItemRevisionConflictError,
    NewItem,
)
from reef.storage.data.local_tasks import LocalTaskFileStore, files_digest
from reef.storage.data.metadata import ListChange
from reef.storage.data.queries import ItemFilter
from reef.storage.data.tasks import TaskFilesNotFoundError
from reef.storage.scenario.record_items import (
    record_item,
)
from reef.storage.sql.data import database as sql_database
from reef.storage.sql.data import sqlite as sql_sqlite
from reef.storage.sql.data import writes as sql_writes
from reef.storage.sql.data.database import ITEM_INSERT_ROWS
from reef.storage.sql.data.sqlite import READ_CONNECTIONS
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.data.trajectory_nodes import PROBED_PREFIXES, TrajectoryNodes
from reef.storage.sql.tables import IN_LIST_SIZE
from tests.support.conversations import calls, conversation
from tests.support.data_store import (
    ATIF,
    ORIGIN,
    assert_sqlite_writer_excluded,
    evaluation_call,
    install_external_retention,
    long_conversation,
    record_content,
    rollout_call,
    run_call,
    trajectory,
    uses_of,
)


def artifact_content(source_uri: str | None, component: str | None) -> dict:
    return {"source_uri": source_uri, "kind": None, "component": component}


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
        write = store.database.write_sync_revisions

        def fail(connection):
            write(connection)
            raise InterruptedError("before commit")

        with monkeypatch.context() as patch:
            patch.setattr(store.database, "write_sync_revisions", fail)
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
        with store.database.transaction(read_only=True) as connection:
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
        original = writer.database.write_new_items

        def wait_after_first_insert(connection, values):
            result = original(connection, values)
            if not inserted.is_set():
                inserted.set()
                assert resume.wait(60)
            return result

        monkeypatch.setattr(writer.database, "write_new_items", wait_after_first_insert)
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(
                writer.replace_trajectories, "acme", iter([trajectory("one"), trajectory("two")]), ["old"]
            )
            try:
                assert inserted.wait(60)
                if isinstance(reader, SQLiteDataStore):
                    # SQLiteDataStore serializes API operations with BEGIN IMMEDIATE. A plain WAL reader
                    # can inspect the previous committed revision while that writer is still running.
                    table = reader.database.items_table
                    with reader.database.engine.connect() as connection:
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
    """Another writer puts an item of another kind in the place of a previous trajectory before its row is locked.
    The replacement then publishes nothing, so that the new revision does not stand beside that item."""
    task = tmp_path / "old"
    task.mkdir()
    (task / "task.toml").write_text("[metadata]\n")
    (task / "instruction.md").write_text("hi\n")
    with closing(open_durable_store()) as writer, closing(open_durable_store()) as other:
        writer.create("acme", [trajectory("old")])
        lock_uses = writer.uses.lock_uses

        def successor() -> None:
            other.delete("acme", "old")
            other.create("acme", [NewItem("old", task, {"kind": "task"})])

        with ThreadPoolExecutor(1) as pool:
            jobs = []

            def lock_after_successor(*args):
                if not jobs:
                    jobs.append(pool.submit(successor))
                    # SQLite makes the other writer wait for this transaction.
                    if not isinstance(writer, SQLiteDataStore):
                        jobs[0].result(timeout=60)
                return lock_uses(*args)

            monkeypatch.setattr(writer.uses, "lock_uses", lock_after_successor)
            if isinstance(writer, SQLiteDataStore):
                writer.replace_trajectories("acme", iter([trajectory("new")]), ["old"])
            else:
                with pytest.raises(ItemConflictError, match="replaced previous item 'old'"):
                    writer.replace_trajectories("acme", iter([trajectory("new")]), ["old"])
            jobs[0].result(timeout=60)
        assert other.read("acme", "old").metadata["kind"] == "task"
        # On SQLite the successor comes after the replacement.
        assert (other.read("acme", "new") is not None) == isinstance(writer, SQLiteDataStore)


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
    with store.database.transaction(read_only=True) as connection:
        assert connection.scalar(select(store.database.items_table.c.content_json)) == canonical_json(content)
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


def test_writes_of_one_scenario_wait_and_writes_of_another_do_not(postgres_config, tmp_path):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        new = {"kind": "trajectory", "scenarios": {"s1": "train"}}
        with ThreadPoolExecutor(2) as pool, store.database.transaction() as holder:
            store.database.lock_scenarios(holder, "acme", ["s1"])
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
        with ThreadPoolExecutor(1) as pool, store.database.transaction() as holder:
            # Another process writes evaluation calls of the scenario.
            store.database.lock_scenarios(holder, "acme", [], shared=["coding"])
            assert pool.submit(store.create, "acme", [first]).result(timeout=60)
            # A call of another run locks the scenario shared too.
            assert pool.submit(store.create, "acme", [run_call(1, "s1", 0)]).result(timeout=60)
            own = pool.submit(store.create, "acme", calls(1))
            with pytest.raises(FutureTimeoutError):
                own.result(timeout=0.5)
        assert own.result(timeout=60), "a write of the scenario's own records waits for the shared lock"
        with ThreadPoolExecutor(1) as pool, store.database.transaction() as holder:
            # A release of the scenario's nodes, or the end of its generation, locks it alone.
            store.database.lock_scenarios(holder, "acme", ["coding"])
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
            with ThreadPoolExecutor(len(item_ids)) as pool, store.database.transaction() as holder:
                store.database.lock_scenarios(holder, "acme", ["s1"])
                futures = [pool.submit(store.create, "acme", [NewItem(item_ids[0], ATIF, new)])]
                until(0)
                for item_id in item_ids[1:]:
                    content = {**ATIF, "agent": {"name": "other"}} if item_id == "a" else ATIF
                    futures.append(pool.submit(store.create, "acme", [NewItem(item_id, content, new)]))
                until(len(item_ids) - 1)
            return futures

        sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", listener)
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
                with store.database.transaction(read_only=read_only) as connection:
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
            with store.database.transaction(read_only=read_only) as connection:
                connection.connection.driver_connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 600)
        scenarios = [f"s{index:04d}" for index in range(610)]
        for name, count in (("first", 1), ("next", 3)):
            calls_of_all = [long_conversation(name, count, scenario=scenario) for scenario in scenarios]
            store.create("acme", [record_item(record) for record in calls_of_all])
        links = store.record_links("acme", [f"{scenario}/next" for scenario in scenarios])
        assert [links[f"{scenario}/next"].parent for scenario in scenarios] == [
            f"{scenario}/first" for scenario in scenarios
        ]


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

        sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", listener)
        try:
            return store.create("acme", items)
        finally:
            sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", listener)

    with closing(open_durable_store()) as store:
        store.create("acme", calls(1))
        counted(store, calls(2))
        one = len(statements)
        # Each call continues the one before it, in this create too.
        created = counted(store, calls(*range(3, 13)))
        # PostgreSQL reserves the sequences of all the items in one statement when their IDs are not in order.
        reserving = [statement for statement in statements if "generate_series" in statement]
        assert len(reserving) == (0 if isinstance(store, SQLiteDataStore) else 1)
        assert len(statements) == one + len(reserving)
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
    assert store.database.connection is None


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


def test_a_postgres_delete_between_insert_and_read_writes_the_create_again(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(PostgresDataStore(url, files, schema=schema)) as store,
        closing(PostgresDataStore(url, files, schema=schema)) as deleter,
    ):
        store.create("acme", [trajectory("gone"), trajectory("kept")])
        insert = store.database.write_new_items
        attempts = []

        def delete_conflict(connection, rows):
            result = insert(connection, rows)
            attempts.append([row["item_id"] for row in rows])
            if len(attempts) == 1:
                assert deleter.delete("acme", "gone")
            return result

        monkeypatch.setattr(store.database, "write_new_items", delete_conflict)
        rows = store.create("acme", [trajectory(name) for name in ("gone", "kept", "new")])
        assert [row.inserted for row in rows] == [True, False, True]
        assert attempts == [["gone", "kept", "new"]] * 2
        assert store.count("acme", ItemFilter()) == 3


@settings(max_examples=6, deadline=None)
@given(st.integers(1, 4))
@example(1)
def test_repeated_creates_recover_when_a_conflicting_row_vanishes(times):
    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as store, pytest.MonkeyPatch.context() as patch:
        # Simulate READ COMMITTED. A skipped ID can disappear before the next statement's snapshot.
        insert = store.database.write_new_items

        def skip_conflict(connection, rows):
            nonlocal times
            if times:
                times -= 1
                rows = [row for row in rows if row["item_id"] != "gone"]
            return insert(connection, rows) if rows else {}

        patch.setattr(store.database, "write_new_items", skip_conflict)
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


def test_item_metadata_revision_advances_on_changes_and_guards_updates(store):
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


def test_a_closing_sqlite_store_waits_for_its_reads_and_refuses_the_one_that_has_no_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(sql_sqlite, "WAL_WAIT_MS", 1)
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        ThreadPoolExecutor(READ_CONNECTIONS + 2) as pool,
        closing(SQLiteDataStore(tmp_path, files)) as store,
    ):
        store.create("acme", [trajectory("t1")])
        reading, finish = threading.Barrier(READ_CONNECTIONS + 1), threading.Event()
        count = select(func.count()).select_from(store.database.items_table)

        def slow_read() -> tuple[int, int]:
            with store.database.transaction(read_only=True) as connection:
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
            store.database.wal_limit_bytes = 1
            store.create("acme", [trajectory("t2")])
            closed = pool.submit(store.close)
            deadline = time.monotonic() + 60
            while store.database.connection is not None:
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
        count = select(func.count()).select_from(store.database.items_table)
        with store.database.transaction(read_only=True) as connection:
            store.create("acme", [trajectory("t1")])
            assert connection.scalar(count) == 0
        assert store.count("acme", ItemFilter()) == 1


def test_a_write_empties_a_large_sqlite_wal_unless_a_read_outlasts_its_wait(tmp_path, monkeypatch):
    wal = tmp_path / "data-store.sqlite3-wal"
    monkeypatch.setattr(sql_sqlite, "WAL_LIMIT_BYTES", 2**20)
    monkeypatch.setattr(sql_sqlite, "WAL_WAIT_MS", 1)
    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, closing(SQLiteDataStore(tmp_path, files)) as store:
        store.create("acme", [trajectory("t1", "x" * 2**20)])
        count = select(func.count()).select_from(store.database.items_table)
        with store.database.transaction(read_only=True) as connection:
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


def test_external_retention_keeps_references_out_of_training(store, monkeypatch):
    install_external_retention(store)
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


@pytest.mark.parametrize("explicit", [None, "new"])
def test_prior_record_payloads_keep_their_original_artifact_fallback_and_digest(explicit):
    content = {**record_content("legacy"), "artifact_id": explicit, "payload": {"artifact_id": "fallback"}}
    before = canonical_json(content)
    record = copied_record("coding/legacy", content, "coding", "destination")
    assert record.artifact_id == (explicit or "fallback")
    assert canonical_json(content) == before


def test_postgres_finds_listed_items_and_their_uses_by_the_code_point_index(postgres_config):
    """The unique indexes on ``item_id`` have the collation of the database, which compares long IDs slowly."""
    url, schema = postgres_config
    with closing(LocalTaskFileStore()) as files, closing(PostgresDataStore(url, files, schema=schema)) as store:
        stored = [f"processing/run/evaluation/rollout:{number:04}" for number in range(300)]
        store.create("acme", [trajectory(item_id, scenarios={"coding": "train"}) for item_id in stored])
        # In a small table without statistics, each index of the owner costs the same, and PostgreSQL can choose any.
        with store.database.engine.begin() as connection:
            for table in ("data_item", "data_item_use"):
                connection.exec_driver_sql(f'ANALYZE "{schema}".{table}')
        ids = stored[:3]
        plans = []

        @sqlalchemy.event.listens_for(store.database.engine, "before_cursor_execute")
        def explain(connection, cursor, statement, parameters, context, executemany):
            if statement.startswith("SELECT") and "data_item" in statement:
                cursor.execute("SET LOCAL enable_seqscan = off")
                plans.append(" ".join(row[0] for row in cursor.execute("EXPLAIN " + statement, parameters).fetchall()))

        assert [item.item_id for item in store.read_many("acme", ids, content=False)] == ids
        assert store.uses.splits("acme", "coding", ids) == dict.fromkeys(ids, frozenset({"train"}))
        read, splits = plans
        assert "data_item_by_item_id" in read
        assert "data_item_by_item_id" in splits
        assert "data_item_use_owner_item_id" not in splits


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.permutations("abcd"), st.sets(st.sampled_from("abcd")))
@example(["d", "c", "b", "a"], {"b"})
def test_a_create_inserts_in_id_order_and_numbers_in_the_order_given(postgres_config, names, stored):
    """Two creates that insert the same new IDs in different orders deadlock, and the sequences are the order in which
    readers page the items and the uses."""
    url, schema = postgres_config
    with closing(PostgresDataStore(url, LocalTaskFileStore(), schema=schema)) as store:
        owner = uuid.uuid4().hex
        if stored:
            store.create(owner, [trajectory(name) for name in sorted(stored)])
        statements = []

        def record_ids(connection, cursor, statement, parameters, *args):
            if "INSERT INTO" in statement and "data_item " in statement.replace('"', ""):
                statements.append([value for key, value in parameters.items() if key.startswith("item_id")])

        sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", record_ids)
        created = store.create(owner, [trajectory(name, scenarios={"coding": "train"}) for name in names])
        sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", record_ids)
        assert statements == [sorted(names)]
        assert [item.item_id for item in created] == list(names)
        new = [name for name in names if name not in stored]
        assert [item.item_id for item in store.query(owner, ItemFilter())] == [*sorted(stored), *new]
        # A scenario reads its new items in the order given too.
        assert [use.item.item_id for use in store.uses.page(owner, "coding", kinds=("trajectory",))] == new


def test_creates_of_the_same_new_ids_in_opposite_orders_do_not_deadlock(postgres_config, tmp_path, monkeypatch):
    monkeypatch.setattr(sql_database, "ITEM_INSERT_ROWS", 1)
    url, schema = postgres_config
    first_rows = threading.Barrier(2)
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(PostgresDataStore(url, files, schema=schema)) as one,
        closing(PostgresDataStore(url, files, schema=schema)) as two,
        ThreadPoolExecutor(2) as pool,
    ):

        def meet_after_first_row(connection, cursor, statement, *args):
            # Without a common order each create holds the row that the other one inserts next.
            if "INSERT INTO" in statement and "data_item " in statement.replace('"', ""):
                with suppress(threading.BrokenBarrierError):
                    first_rows.wait(1)

        for store in (one, two):
            sqlalchemy.event.listen(store.database.engine, "after_cursor_execute", meet_after_first_row)
        jobs = [
            pool.submit(store.create, "acme", [trajectory(name) for name in names])
            for store, names in ((one, "ab"), (two, "ba"))
        ]
        results = [job.result(timeout=60) for job in jobs]
        assert [[item.item_id for item in result] for result in results] == [["a", "b"], ["b", "a"]]
        assert sum(item.inserted for result in results for item in result) == 2


@pytest.mark.parametrize("conflict", ["items", "scenarios", "previous"])
def test_replacements_in_several_batches_do_not_deadlock(postgres_config, tmp_path, monkeypatch, conflict):
    """Each batch writes one trajectory. Another write takes the same items, scenarios or previous item in the other
    order, and both writes meet after their first insert."""
    monkeypatch.setattr(sql_writes, "GROUP_COMMIT_ITEMS", 1)
    url, schema = postgres_config
    first_writes = threading.Barrier(2)

    def named(name: str) -> NewItem:
        return trajectory(name, scenarios={name[0]: "train"} if conflict == "scenarios" else {})

    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(PostgresDataStore(url, files, schema=schema)) as one,
        closing(PostgresDataStore(url, files, schema=schema)) as two,
        ThreadPoolExecutor(2) as pool,
    ):
        one.create("acme", [trajectory("old")])
        for store in (one, two):
            insert = store.database.write_new_items

            def meet_after_first_insert(connection, values, insert=insert):
                written = insert(connection, values)
                with suppress(threading.BrokenBarrierError):
                    first_writes.wait(1)
                return written

            monkeypatch.setattr(store.database, "write_new_items", meet_after_first_insert)
        if conflict == "previous":
            rows = two.database.rows

            def meet_after_lock(connection, owner, item_ids, *, lock=False, content=True):
                found = rows(connection, owner, item_ids, lock=lock, content=content)
                if lock:
                    with suppress(threading.BrokenBarrierError):
                        first_writes.wait(1)
                return found

            monkeypatch.setattr(two.database, "rows", meet_after_lock)
            jobs = [
                pool.submit(one.replace_trajectories, "acme", [named("a")], ["old"]),
                pool.submit(two.trajectory_writes.publish, "acme", ["s"], [named("a")], ["old"], []),
            ]
        else:
            suffixes = ("", "") if conflict == "items" else ("1", "2")
            jobs = [
                pool.submit(store.replace_trajectories, "acme", [named(name + suffix) for name in names], [])
                for store, names, suffix in zip((one, two), ("ab", "ba"), suffixes, strict=True)
            ]
        for job in jobs:
            # The publication can find that the replacement removed its item.
            with suppress(ItemNotFoundError):
                job.result(timeout=60)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.permutations(["a", "b", "B", "c"]))
@example(["b", "a", "B", "c"])
def test_a_restore_inserts_in_id_order(postgres_config, names):
    """A create can insert the same IDs at the same time, so both writes need one order."""
    url, schema = postgres_config
    with closing(PostgresDataStore(url, LocalTaskFileStore(), schema=schema)) as store:
        owner = uuid.uuid4().hex
        store.create(owner, [trajectory(name) for name in names])
        for name in names:
            store.delete(owner, name)
        store.deleted_items.restore(owner, names)
        with store.database.transaction(read_only=True) as connection:
            rows = connection.scalars(
                sqlalchemy.select(store.database.items_table.c.item_id)
                .where(store.database.items_table.c.owner == owner)
                .order_by(sqlalchemy.literal_column("ctid"))
            )
            assert list(rows) == sorted(names)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.permutations("abcd"), st.integers(1, 4))
@example(["d", "c", "b", "a"], 1)
def test_a_replacement_inserts_in_id_order_and_numbers_in_the_order_given(postgres_config, names, batch_items):
    url, schema = postgres_config
    with (
        closing(PostgresDataStore(url, LocalTaskFileStore(), schema=schema)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr(sql_writes, "GROUP_COMMIT_ITEMS", batch_items)
        owner = uuid.uuid4().hex
        inserted, insert = [], store.database.write_new_items

        def record_rows(connection, values):
            inserted.extend(row["item_id"] for row in values)
            return insert(connection, values)

        patch.setattr(store.database, "write_new_items", record_rows)
        # A repeated trajectory keeps its use. One with a set gets a second use from the hold.
        store.create(owner, [trajectory("b", scenarios={"coding": "train"})])
        inserted.clear()
        store.holds.hold(owner, "held", "trajectory_set", "s", "train")
        new = [trajectory(name, scenarios={"coding": "train"}, trajectory_sets=["s"]) for name in names if name != "b"]
        repeated = trajectory("b", scenarios={"coding": "train"})
        place = names.index("b")
        store.replace_trajectories(owner, [*new[:place], repeated, *new[place:]], [])
        assert inserted == sorted(names)
        order = [name for name in names if name != "b"]
        assert [item.item_id for item in store.query(owner, ItemFilter())] == ["b", *order]
        for scenario, used in (("coding", ["b", *order]), ("held", order)):
            page = store.uses.page(owner, scenario, kinds=("trajectory",))
            assert [use.item.item_id for use in page] == used
