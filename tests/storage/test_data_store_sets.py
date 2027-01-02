"""The benchmarks, collections and trajectory sets of a data store, and the scenarios that hold them."""

from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import sqlalchemy
import sqlalchemy.event
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.data import INSTANCE_ID_PATTERN
from reef.storage.data.items import (
    ItemNotFoundError,
    NewItem,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.metadata import ListChange
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import (
    HoldPreconditionError,
    ScenarioHold,
    SetInUseError,
    SetRevisionConflictError,
    StoredSet,
)
from reef.storage.data.store import DataStore
from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection, collection_benchmarks
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from tests.support.data_store import benchmark_task, last_use_sequence, trajectory, uses_of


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
        with ThreadPoolExecutor(1) as pool, store.database.transaction() as holder:
            # Another write holds the locks of the holders of the benchmark that the task stays in, one through a
            # collection.
            store.database.lock_scenarios(holder, "acme", ["coding", "review"])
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


def test_expanded_collection_and_its_task_ids_share_one_snapshot(store, tmp_path, monkeypatch):
    store.create("acme", [benchmark_task(tmp_path, "z", "a", "b"), benchmark_task(tmp_path, "x", "a")])
    store.task_collections.write("acme", TaskCollection("inner", ("a", "b")))
    outer = TaskCollection("outer", ("b", "empty"), ("inner",), "benchmark")
    store.task_collections.write("acme", outer)
    with pytest.raises(CollectionNotFoundError):
        store.task_collections.read_expanded("other", "outer")
    read_members = store.holds.benchmark_members

    def edit_between_reads(connection, owner, benchmarks):
        # Only the file-backed stores permit a concurrent write. Make the old expansion stale
        # before a new task joins it. No snapshot should see both the old collection and this task.
        if not isinstance(store, SQLiteDataStore) or store.database.wal_file is not None:
            store.task_collections.write("acme", TaskCollection("inner", ("b",)))
            store.create("acme", [benchmark_task(tmp_path, "new", "a")])
        return read_members(connection, owner, benchmarks)

    monkeypatch.setattr(store.holds, "benchmark_members", edit_between_reads)
    collection, groups = store.task_collections.read_expanded("acme", "outer")
    assert collection == outer
    assert list(groups.items()) == [("b", ("z",)), ("empty", ()), ("a", ("z", "x"))]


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
        if not isinstance(store, SQLiteDataStore) or store.database.wal_file is not None:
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

    sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", record)
    try:
        held = store.holds.hold("acme", "math", "collection", "wide", "eval")
        expected = ScenarioHold("math", "collection", "wide", "eval", 1, generation=held.generation)
        assert held == expected
        assert store.holds.of_scenario("acme", "math") == (expected,)
        assert store.holds.holds_of_set("acme", "collection", "wide") == (expected,)
    finally:
        sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", record)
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


def test_held_tasks_join_with_the_hold_and_a_refused_call_changes_nothing(store, tmp_path):
    store.create("acme", [benchmark_task(tmp_path, name, "lite") for name in ("add", "sub")])
    store.holds.hold("acme", "other", "benchmark", "full", "eval")
    joined = store.task_holds.hold_tasks("acme", "coding", "full", "train", ["add"])
    assert [item.metadata["benchmarks"] for item in joined] == [["lite", "full"]]
    (held,) = store.holds.of_scenario("acme", "coding")
    assert store.task_holds.hold_tasks("acme", "coding", "full", "train", ["add"]) == joined
    assert store.holds.of_scenario("acme", "coding") == (held,)
    assert uses_of(store, "coding") == [("add", "train", "full")]
    assert uses_of(store, "other") == [("add", "eval", "full")]
    for item_ids, error, message in (
        (["sub", "add"], ValueError, "uses the task 'add' in the split train"),
        (["sub", "missing"], ItemNotFoundError, "missing"),
    ):
        with pytest.raises(error, match=message):
            store.task_holds.hold_tasks("acme", "coding", "held-out", "eval", item_ids)
    assert store.holds.of_scenario("acme", "coding") == (held,)
    assert store.query("acme", ItemFilter(benchmark="held-out")) == ()


@given(
    st.lists(st.tuples(st.sampled_from(["train", "eval"]), st.sets(st.sampled_from("abcd"), min_size=1)), max_size=6)
)
@example([("train", {"a", "b"}), ("eval", {"b", "c"}), ("eval", {"c"})])
def test_a_task_keeps_the_split_of_the_first_call_that_holds_it(calls):
    with TemporaryDirectory() as folder, closing(SQLiteDataStore(None, LocalTaskFileStore())) as store:
        store.create("acme", [benchmark_task(Path(folder), name) for name in "abcd"])
        expected: dict[str, frozenset[str]] = {}
        for number, (split, names) in enumerate(calls):
            if all(expected.get(name, {split}) == {split} for name in names):
                store.task_holds.hold_tasks("acme", "coding", f"set-{number}", split, sorted(names))
                expected |= dict.fromkeys(names, frozenset({split}))
            else:
                with pytest.raises(ValueError, match="in the split"):
                    store.task_holds.hold_tasks("acme", "coding", f"set-{number}", split, sorted(names))
        assert store.uses.splits("acme", "coding", list("abcd")) == expected


def test_calls_of_two_stores_at_one_time_give_each_task_one_split(open_durable_store, tmp_path):
    with closing(open_durable_store()) as first, closing(open_durable_store()) as second:
        tasks = [f"t{number}" for number in range(12)]
        first.create("acme", [benchmark_task(tmp_path, name) for name in tasks])

        def hold(call: tuple[DataStore, str, str]) -> bool:
            store, split, name = call
            try:
                store.task_holds.hold_tasks("acme", "coding", f"{split}-{name}", split, [name])
            except ValueError:
                return False
            return True

        calls = [call for name in tasks for call in ((first, "train", name), (second, "eval", name))]
        with ThreadPoolExecutor(max_workers=8) as pool:
            held = list(pool.map(hold, calls))
        assert [held[index] + held[index + 1] for index in range(0, len(held), 2)] == [1] * len(tasks)
        assert all(len(splits) == 1 for splits in first.uses.splits("acme", "coding", tasks).values())
        assert len(first.holds.of_scenario("acme", "coding")) == len(tasks)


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


def hold_as_an_older_reef(store, scenario: str, kind: str, name: str, split: str) -> None:
    """Hold the set, then leave the row as a Reef from before hold generations writes it: without the column's value."""
    store.holds.hold("acme", scenario, kind, name, split)
    holds = store.holds.database.holds_table
    row = {"owner": "acme", "scenario": scenario, "kind": kind, "name": name, "split": split}
    with store.holds.database.transaction() as connection:
        connection.execute(sqlalchemy.delete(holds).where(*(holds.c[key] == value for key, value in row.items())))
        connection.execute(sqlalchemy.insert(holds).values(row))


HELD = (
    ("benchmark", "math", "eval"),
    ("benchmark", "math", "train"),
    ("collection", "nightly", "eval"),
    ("collection", "nightly", "train"),
    ("trajectory_set", "tickets", "train"),
)


@settings(deadline=None, max_examples=25)
@given(st.dictionaries(st.sampled_from(HELD), st.booleans(), min_size=1))
@example(dict.fromkeys(HELD, True))
def test_a_hold_that_an_older_reef_made_is_listed_and_gets_a_generation_when_it_is_held_again(older):
    with TemporaryDirectory() as folder, closing(SQLiteDataStore(None, LocalTaskFileStore())) as store:
        listed = hold_list_and_repair(store, Path(folder), older)
        assert {held: hold.generation is None for held, hold in listed.items()} == older


def test_each_database_lists_and_repairs_the_holds_of_an_older_reef(store, tmp_path):
    listed = hold_list_and_repair(store, tmp_path, dict.fromkeys(HELD, True))
    assert listed.keys() == set(HELD) and all(hold.generation is None for hold in listed.values())


def hold_list_and_repair(store, folder, older):
    """Make the holds of ``older``, by an older Reef where the value is True, then hold each again and release it with
    its generation, and check each step. Return the holds that the scenario's list gave before the second hold."""
    store.create("acme", [benchmark_task(folder, "add", "math"), trajectory("t", trajectory_sets=["tickets"])])
    store.task_collections.write("acme", TaskCollection("nightly", benchmarks=("math",)))
    for held, is_older in older.items():
        if is_older:
            hold_as_an_older_reef(store, "coding", *held)
        else:
            store.holds.hold("acme", "coding", *held)

    listed = {(hold.kind, hold.name, hold.split): hold for hold in store.holds.of_scenario("acme", "coding")}
    for held, hold in listed.items():
        direct = [found for found in store.holds.holds_of_set("acme", *held[:2]) if found.via is None]
        assert hold in direct
        if older[held]:
            with pytest.raises(HoldPreconditionError):
                store.holds.release("acme", "coding", *held, expected_generation="other")

    uses = uses_of(store, "coding"), uses_of(store, "coding", kind="trajectory")
    repaired = {held: store.holds.hold("acme", "coding", *held) for held in older}
    assert (uses_of(store, "coding"), uses_of(store, "coding", kind="trajectory")) == uses
    assert all(hold.generation is not None for hold in repaired.values())
    assert len({hold.generation for hold in repaired.values()}) == len(older)
    assert all(repaired[held] == hold for held, hold in listed.items() if not older[held])
    assert set(store.holds.of_scenario("acme", "coding")) == set(repaired.values())
    for held, hold in repaired.items():
        assert store.holds.hold("acme", "coding", *held) == hold
        assert store.holds.release("acme", "coding", *held, expected_generation=hold.generation)
    assert store.holds.of_scenario("acme", "coding") == ()
    return listed
