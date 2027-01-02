"""The optional writes of trajectories and their sets in one transaction (``TrajectoryWrites``, RFCs #1519 and #3386)."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import closing, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.data import MAX_ITEMS_PER_CREATE
from reef.storage.data.items import ItemConflictError, ItemNotFoundError, NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.data.segments import LocalSegmentStore
from reef.storage.data.sets import SetRevisionConflictError
from reef.storage.data.store import DataStore
from reef.storage.sql.data import writes
from reef.storage.sql.data.sets import HOLDS_LOCK
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore


def trajectory(item_id: str, text: str = "hi", **metadata) -> NewItem:
    content = {
        "schema_version": "ATIF-v1.4",
        "agent": {"name": "fixture"},
        "steps": [{"step_id": 1, "message": text}],
    }
    return NewItem(item_id, content, {"kind": "trajectory", **metadata})


@pytest.fixture(params=["sqlite-memory", "sqlite", "postgres"])
def open_store(request, tmp_path):
    """Open the store again over the same data, except in memory, where each call gives the one store."""
    with closing(LocalTaskFileStore(tmp_path / "task-files")) as task_files:
        segments = LocalSegmentStore(tmp_path / "segments")
        if request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            yield lambda: PostgresDataStore(url, task_files, schema=schema, segments=segments)
        elif request.param == "sqlite":
            yield lambda: SQLiteDataStore(tmp_path / "data", task_files, segments=segments)
        else:
            memory = SQLiteDataStore(None, task_files, segments=segments)
            yield lambda: memory


@pytest.fixture
def store(open_store):
    with closing(open_store()) as opened:
        yield opened


def members(store: DataStore, name: str = "s") -> set[str]:
    return {item.item_id for item in store.query("acme", ItemFilter(trajectory_set=name), content=False)}


def state(store: DataStore) -> list[tuple]:
    """Everything that a write without an effect leaves as it is."""
    items = store.query("acme", ItemFilter())
    uses = store.uses.page("acme", "coding", kinds=("trajectory",))
    return [
        *((item.item_id, item.sequence, item.digest, item.metadata, item.metadata_revision) for item in items),
        *((use.sequence, use.item.item_id) for use in uses),
        *((deleted.item.item_id, deleted.deleted_at) for deleted in store.deleted_items.page("acme")),
    ]


@pytest.mark.parametrize("replace_first", [True, False])
def test_a_replacement_and_an_addition_keep_each_others_change_in_both_orders(store, replace_first):
    store.create("acme", [trajectory(name, trajectory_sets=["s"]) for name in ("a", "b")])
    store.holds.hold("acme", "coding", "trajectory_set", "s", "train")

    def replace() -> None:
        store.trajectory_writes.publish("acme", ["s"], [trajectory("c")], [], ["a"])

    def add() -> None:
        store.trajectory_writes.publish("acme", ["s"], [trajectory("d")], [], [])

    writes = [replace, add] if replace_first else [add, replace]
    for write in writes:
        write()
    assert members(store) == {"b", "c", "d"}
    after = state(store)
    for write in writes:
        write()
    assert state(store) == after


def test_concurrent_publications_of_one_set_all_stay(open_store):
    with closing(open_store()) as first, closing(open_store()) as second:
        first.create("acme", [trajectory(f"old-{number}", trajectory_sets=["s", "other"]) for number in range(12)])
        start = threading.Barrier(4)

        def publish(worker: int) -> None:
            writes = (first, second)[worker % 2].trajectory_writes
            start.wait(60)
            for number in range(worker, 12, 4):
                writes.publish("acme", ["s"], [trajectory(f"new-{number}")], [], [f"old-{number}"])

        with ThreadPoolExecutor(4) as pool:
            for job in [pool.submit(publish, worker) for worker in range(4)]:
                job.result(timeout=60)
        assert members(first) == {f"new-{number}" for number in range(12)}
        assert members(first, "other") == {f"old-{number}" for number in range(12)}


def test_a_publication_takes_every_scenario_lock_in_one_call(store, monkeypatch):
    """A later call for another scenario could wait for a writer that waits for this one: a deadlock."""
    store.create(
        "acme",
        [
            trajectory("gone", trajectory_sets=["s"], scenarios={"z": "train"}),
            trajectory("kept", trajectory_sets=["s", "other"], scenarios={"y": "train"}),
            trajectory("added", trajectory_sets=["other"], scenarios={"x": "train"}),
            trajectory("again", scenarios={"w": "train"}),
        ],
    )
    store.create("acme", [trajectory("earlier", scenarios={"v": "train"})])
    store.delete("acme", "earlier")
    store.create("acme", [trajectory("earlier", trajectory_sets=["s"])])
    for scenario, name in (("coding", "s"), ("math", "other")):
        store.holds.hold("acme", scenario, "trajectory_set", name, "train")
    lock_scenarios = store.database.lock_scenarios
    locked = []

    def record(connection, owner, scenarios, *, shared=(), **options):
        names = set(scenarios)
        assert not set(shared)
        locked.append(names)
        lock_scenarios(connection, owner, names, **options)

    monkeypatch.setattr(store.database, "lock_scenarios", record)
    new = trajectory("new", scenarios={"u": "train"})
    store.trajectory_writes.publish("acme", ["s"], [new, trajectory("again")], ["added"], ["gone", "kept", "earlier"])
    calls = [names - {HOLDS_LOCK} for names in locked if names != {HOLDS_LOCK}]
    assert locked[0] == {HOLDS_LOCK}
    assert calls[0] == {"u", "v", "w", "x", "y", "z", "coding", "math"}
    assert all(names <= calls[0] for names in calls)


def test_a_retired_trajectory_leaves_only_the_named_sets_and_one_without_a_set_can_be_restored(store):
    store.create(
        "acme",
        [
            trajectory("only", trajectory_sets=["s"], scenarios={"direct": "train"}),
            trajectory("shared", trajectory_sets=["s", "other"]),
            trajectory("elsewhere", trajectory_sets=["other"]),
            trajectory("loose"),
        ],
    )
    store.holds.hold("acme", "coding", "trajectory_set", "s", "train")
    retired = ["only", "shared", "elsewhere", "loose", "never-stored"]
    assert store.trajectory_writes.publish("acme", ["s"], [], [], retired) == ()
    assert members(store) == set()
    assert members(store, "other") == {"shared", "elsewhere"}
    assert store.uses.page("acme", "coding", kinds=("trajectory",)) == ()
    assert store.read("acme", "loose") is not None
    assert [deleted.item.item_id for deleted in store.deleted_items.page("acme")] == ["only"]
    store.deleted_items.restore("acme", ["only"])
    assert members(store) == {"only"}
    assert store.uses.splits("acme", "direct", ["only"]) == {"only": frozenset({"train"})}


def test_new_and_stored_trajectories_join_every_named_set_and_keep_their_others(store):
    store.create("acme", [trajectory("stored", trajectory_sets=["other"]), trajectory("again", note="kept")])
    store.holds.hold("acme", "coding", "trajectory_set", "t", "train")
    result = store.trajectory_writes.publish(
        "acme", ["s", "t"], [trajectory("new", trajectory_sets=["own", "t"]), trajectory("again")], ["stored"], []
    )
    assert [(item.item_id, item.metadata["trajectory_sets"]) for item in result] == [
        ("new", ["own", "t", "s"]),
        ("again", ["s", "t"]),
    ]
    assert members(store) == members(store, "t") == {"new", "again", "stored"}
    assert members(store, "other") == {"stored"}
    assert store.read("acme", "again").metadata["note"] == "kept"
    used = store.uses.page("acme", "coding", kinds=("trajectory",))
    assert {use.item.item_id for use in used} == {"new", "again", "stored"}


def test_a_refused_publication_changes_nothing(store, tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text("[metadata]\n")
    (task / "instruction.md").write_text("hi\n")
    store.create("acme", [trajectory("a", trajectory_sets=["s"]), NewItem("task", task, {"kind": "task"})])
    store.create("other", [trajectory("theirs")])
    before = state(store)
    publish = store.trajectory_writes.publish
    with pytest.raises(ItemConflictError):
        publish("acme", ["s"], [trajectory("new"), trajectory("a", "changed")], [], [])
    for missing in ("missing", "theirs"):
        with pytest.raises(ItemNotFoundError, match=missing):
            publish("acme", ["s"], [trajectory("new")], [missing], ["a"])
    for added, retired in ((["task"], ["a"]), ([], ["a", "task"])):
        with pytest.raises(ValueError, match="'task' is a task item"):
            publish("acme", ["s"], [trajectory("new")], added, retired)
    assert state(store) == before


def test_a_failure_in_the_last_step_rolls_the_whole_publication_back(store, monkeypatch):
    store.create("acme", [trajectory("a", trajectory_sets=["s"]), trajectory("b")])
    before = state(store)

    def fail(*args, **kwargs):
        raise RuntimeError("the delete failed")

    monkeypatch.setattr(store.deleted_items, "delete_rows", fail)
    with pytest.raises(RuntimeError, match="the delete failed"):
        store.trajectory_writes.publish("acme", ["s"], [trajectory("new")], ["b"], ["a"])
    assert state(store) == before


def test_a_recreated_set_refuses_a_publication_that_expects_the_earlier_one(store):
    made, _ = store.stored_sets.create("acme", "trajectory_set", name="s")
    store.stored_sets.delete("acme", "trajectory_set", "s")
    again, _ = store.stored_sets.create("acme", "trajectory_set", name="s")
    store.create("acme", [trajectory("a", trajectory_sets=["s"])])
    before = state(store)
    for items in ([trajectory("new")], []):
        with pytest.raises(SetRevisionConflictError):
            store.trajectory_writes.publish(
                "acme", ["s"], items, [], ["a"], expected_instance_ids={"trajectory_set": {"s": made.instance_id}}
            )
    assert state(store) == before
    store.trajectory_writes.publish(
        "acme",
        ["s"],
        [trajectory("new")],
        [],
        ["a"],
        expected_instance_ids={"trajectory_set": {"s": again.instance_id}},
    )
    assert members(store) == {"new"}


@pytest.mark.parametrize(
    ("sets", "items", "add_ids", "retire_ids", "expected", "reason"),
    [
        ([], [trajectory("a")], [], [], None, "at least one trajectory set"),
        ("s", [trajectory("a")], [], [], None, "the sets of a publication"),
        (["s"], [], [], [], None, "1 to"),
        (["s"], [], [str(number) for number in range(MAX_ITEMS_PER_CREATE)], ["one-more"], None, "1 to"),
        (["s"], [trajectory("a")], [], ["a"], None, "once"),
        (["s"], [], ["a"], ["a"], None, "once"),
        (["s"], [NewItem("a", {}, {"kind": "record"})], [], [], None, "not a trajectory"),
        (["s"], [trajectory("a")], [], [], {"trajectory_set": {"other": "1"}}, "other"),
    ],
)
def test_publication_arguments_are_checked(store, sets, items, add_ids, retire_ids, expected, reason):
    with pytest.raises(ValueError, match=reason):
        store.trajectory_writes.publish("acme", sets, items, add_ids, retire_ids, expected_instance_ids=expected)
    assert state(store) == []


def test_a_store_without_the_interface_says_so():
    assert DataStore.trajectory_writes is None


def test_a_reader_sees_the_set_before_or_after_a_publication(open_store, monkeypatch):
    with closing(open_store()) as writer, closing(open_store()) as reader:
        if isinstance(writer, SQLiteDataStore) and writer.database.in_memory:
            pytest.skip("the in-memory store runs one operation at a time")
        writer.create("acme", [trajectory("a", trajectory_sets=["s"])])
        delete_rows = writer.deleted_items.delete_rows
        seen = []

        def read_before_delete(*args, **kwargs):
            # The new item is written, and the old one is not deleted yet. Another store handle reads beside it.
            seen.append(members(reader))
            return delete_rows(*args, **kwargs)

        monkeypatch.setattr(writer.deleted_items, "delete_rows", read_before_delete)
        writer.trajectory_writes.publish("acme", ["s"], [trajectory("b")], [], ["a"])
        assert seen == [{"a"}]
        assert members(reader) == {"b"}


def digest_of(store: DataStore, item_id: str = "t") -> str:
    return store.read("acme", item_id).digest


def replace_content(store: DataStore, text: str, expected_digest: str, unused_by=("trainer",)) -> str:
    content = trajectory("t", text).content
    return store.trajectory_writes.replace_content(
        "acme", "t", content, expected_digest=expected_digest, unused_by=unused_by
    )


def begin_use(store: DataStore, use: str) -> None:
    """Make the scenario ``trainer`` use the trajectory ``t`` in one of the ways that a use can begin."""
    if use == "first hold":
        store.holds.hold("acme", "trainer", "trajectory_set", "s", "train")
    elif use == "join":
        store.join_set("acme", "trajectory_set", "held", ["t"])
    else:
        store.update("acme", ["t"], {"scenarios": {"trainer": "train"}})


USES = ["first hold", "join", "mark"]


@pytest.mark.parametrize("use", USES)
def test_a_use_that_begins_before_the_replacement_protects_the_content_and_the_cursor(open_store, monkeypatch, use):
    """The use commits after ``replace_content`` read the item, and before its transaction."""
    with closing(open_store()) as store, closing(open_store()) as trainer:
        store.create("acme", [trajectory("t", "long", trajectory_sets=["s"])])
        store.holds.hold("acme", "trainer", "trajectory_set", "held", "train")
        source = digest_of(store)
        staged_content = store.item_writes.staged_content
        cursor = []

        def use_after_read(owner, content):
            begin_use(trainer, use)
            cursor.extend(each.sequence for each in trainer.uses.page("acme", "trainer", kinds=("trajectory",)))
            return staged_content(owner, content)

        monkeypatch.setattr(store.item_writes, "staged_content", use_after_read)
        assert replace_content(store, "short", source) == "protected"
        assert len(cursor) == 1
        assert trainer.uses.page("acme", "trainer", kinds=("trajectory",), after=cursor[0]) == ()
        assert digest_of(store) == source


@pytest.mark.parametrize("use", USES)
def test_a_use_that_begins_during_the_replacement_waits_and_reads_the_new_content(open_store, monkeypatch, use):
    with closing(open_store()) as store, closing(open_store()) as trainer, ThreadPoolExecutor(1) as pool:
        store.create("acme", [trajectory("t", "long", trajectory_sets=["s"])])
        store.holds.hold("acme", "trainer", "trajectory_set", "held", "train")
        used_by = store.trajectory_writes.used_by
        jobs = []

        def use_after_check(*args):
            result = used_by(*args)
            jobs.append(pool.submit(begin_use, trainer, use))
            # The use waits for the replacement: no lock or a wrong one would let it finish here.
            with pytest.raises(FutureTimeoutError):
                jobs[0].result(timeout=0.3)
            return result

        monkeypatch.setattr(store.trajectory_writes, "used_by", use_after_check)
        assert replace_content(store, "short", digest_of(store)) == "replaced"
        jobs[0].result(timeout=60)
        (read,) = trainer.uses.page("acme", "trainer", kinds=("trajectory",))
        assert read.item.content["steps"][0]["message"] == "short"


def test_a_mark_that_commits_while_the_replacement_takes_its_locks_is_seen(open_store, monkeypatch):
    """The transaction read the item before the mark, so it has no lock of the new scenario and starts again."""
    with closing(open_store()) as store, closing(open_store()) as other:
        if isinstance(store, SQLiteDataStore):
            pytest.skip("SQLite runs one write transaction at a time")
        store.create("acme", [trajectory("t", "long")])
        lock_uses = store.uses.lock_uses
        marked = []

        def mark_before_locks(*args):
            if not marked:
                marked.append(other.update("acme", ["t"], {"scenarios": {"user": "train"}}))
            return lock_uses(*args)

        monkeypatch.setattr(store.uses, "lock_uses", mark_before_locks)
        assert replace_content(store, "short", digest_of(store), ["user"]) == "protected"
        assert replace_content(store, "short", digest_of(store)) == "replaced"


def test_a_replacement_reports_a_changed_source_and_a_replay(store):
    store.create("acme", [trajectory("t", "long", scenarios={"coding": "train"})])
    store.create("other", [trajectory("t", "long", scenarios={"trainer": "train"})])
    source = digest_of(store)
    assert replace_content(store, "short", source) == "replaced"
    (use,) = store.uses.page("acme", "coding", kinds=("trajectory",))
    assert use.item.content["steps"][0]["message"] == "short"
    after = state(store)
    assert replace_content(store, "short", source) == "unchanged"
    # A replay stays a replay when a protected scenario uses the item by now.
    assert replace_content(store, "short", source, ["coding"]) == "unchanged"
    assert replace_content(store, "other", source) == "conflict"
    assert replace_content(store, "other", digest_of(store), ["trainer", "coding"]) == "protected"
    assert state(store) == after
    # The digest names the source, also of an item that was deleted and created again.
    short = digest_of(store)
    store.delete("acme", "t")
    with pytest.raises(ItemNotFoundError):
        replace_content(store, "other", short)
    store.create("acme", [trajectory("t", "short")])
    assert replace_content(store, "other", short, []) == "replaced"


@pytest.mark.parametrize("edit", ["edited", "short"])
def test_an_edit_between_the_read_and_the_transaction_decides_the_result(open_store, monkeypatch, edit):
    with closing(open_store()) as store, closing(open_store()) as other:
        store.create("acme", [trajectory("t", "long", scenarios={"coding": "train"})])
        staged_content = store.item_writes.staged_content
        edited = []

        def edit_after_read(owner, content):
            monkeypatch.undo()
            other.replace_trajectory("acme", "t", trajectory("t", edit).content)
            edited.extend(state(other))
            return staged_content(owner, content)

        source = digest_of(store)
        monkeypatch.setattr(store.item_writes, "staged_content", edit_after_read)
        assert replace_content(store, "short", source) == ("unchanged" if edit == "short" else "conflict")
        assert state(other) == edited


def test_replacement_arguments_are_checked(store):
    store.create("acme", [trajectory("t")])
    before = state(store)
    for unused_by in ("trainer", ["a", "a"], [""]):
        with pytest.raises(ValueError, match="unused_by"):
            replace_content(store, "short", digest_of(store), unused_by)
    with pytest.raises(ValueError, match="expected_digest"):
        replace_content(store, "short", "")
    assert state(store) == before


@settings(max_examples=15, deadline=None)
@given(st.sets(st.sampled_from("abcd")), st.sets(st.sampled_from("abcd"), min_size=1))
@example(set(), {"a"})
def test_a_replacement_numbers_each_use_under_the_lock_of_its_scenario(before, marked):
    """A scenario can begin to use the trajectory after ``replace_trajectory`` read it. A use that gets its new
    sequence without the lock of its scenario can commit after a later sequence, and a trainer then skips it."""
    with (
        TemporaryDirectory() as directory,
        closing(LocalTaskFileStore(Path(directory) / "task-files")) as task_files,
        closing(SQLiteDataStore(None, task_files)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        store.create("acme", [trajectory("t", "long", scenarios=dict.fromkeys(before, "train"))])
        digest, lock_scenarios, begin_uses_again = (
            writes.replaced_trajectory_digest,
            store.database.lock_scenarios,
            store.uses.begin_uses_again,
        )
        locked, used = set(), set()

        def mark_after_read(*args):
            store.update("acme", ["t"], {"scenarios": dict.fromkeys(marked, "train")})
            locked.clear()
            return digest(*args)

        def record_locks(connection, owner, scenarios, *, shared=(), **options):
            names = list(scenarios)
            locked.update(names)
            lock_scenarios(connection, owner, names, shared=shared, **options)

        def record_uses(connection, owner, stored):
            used.update(stored.metadata["scenarios"])
            begin_uses_again(connection, owner, stored)

        patch.setattr(writes, "replaced_trajectory_digest", mark_after_read)
        patch.setattr(store.database, "lock_scenarios", record_locks)
        patch.setattr(store.uses, "begin_uses_again", record_uses)
        store.replace_trajectory("acme", "t", trajectory("t", "short").content)
        assert used == before | marked
        assert used <= locked


@pytest.mark.parametrize("operation", ["replace_trajectory", "replace_content", "replace_task"])
def test_a_trainer_reads_an_item_that_it_marked_while_a_replacement_began(
    postgres_config, tmp_path, monkeypatch, operation
):
    """The mark commits between the replacement's read and its locks, and another item of the scenario is stored
    while the replacement holds its new use sequences. A trainer that reads in between must not pass the item."""
    url, schema = postgres_config
    for name, text in (("first", "old"), ("second", "new")):
        (tmp_path / name / "t").mkdir(parents=True)
        (tmp_path / name / "t" / "task.toml").write_text("[metadata]\n")
        (tmp_path / name / "t" / "instruction.md").write_text(text)
    task = operation == "replace_task"
    with (
        closing(LocalTaskFileStore(tmp_path / "task-files")) as task_files,
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
        ThreadPoolExecutor(1) as pool,
    ):
        kinds = ("trajectory", "task")
        item = NewItem("t", tmp_path / "first" / "t", {"kind": "task"}) if task else trajectory("t", "long")
        store.create("acme", [item])
        source = digest_of(store)
        lock_uses, begin_uses_again = store.uses.lock_uses, store.uses.begin_uses_again
        read, jobs = [], []

        def mark_before_locks(*args):
            if not read:
                other.update("acme", ["t"], {"scenarios": {"trainer": "train"}})
                read.extend(other.uses.page("acme", "trainer", kinds=kinds))
            return lock_uses(*args)

        def store_another_item(*args):
            begin_uses_again(*args)
            jobs.append(pool.submit(other.create, "acme", [trajectory("later", scenarios={"trainer": "train"})]))
            with suppress(FutureTimeoutError):
                jobs[0].result(timeout=0.3)
            read.extend(other.uses.page("acme", "trainer", kinds=kinds, after=read[-1].sequence))

        monkeypatch.setattr(store.uses, "lock_uses", mark_before_locks)
        monkeypatch.setattr(store.uses, "begin_uses_again", store_another_item)
        if task:
            store.replace_task("acme", "t", tmp_path / "second" / "t")
        elif operation == "replace_trajectory":
            store.replace_trajectory("acme", "t", trajectory("t", "short").content)
        else:
            assert replace_content(store, "short", source, []) == "replaced"
        jobs[0].result(timeout=60)
        read.extend(other.uses.page("acme", "trainer", kinds=kinds, after=read[-1].sequence))
        assert digest_of(store) != source
        assert [use.item.digest for use in read if use.item.item_id == "t"] == [source, digest_of(store)]


@settings(max_examples=25, deadline=None)
@given(
    st.sets(st.sampled_from("abcd"), min_size=1),
    st.sets(st.sampled_from("abcd")),
    st.sets(st.sampled_from("wxyz")),
)
@example({"a"}, {"a"}, {"z"})
def test_a_publication_locks_every_stored_item_in_one_call(items, late, retired):
    """Another write can store an item of ``items`` after the publication looked for it. A row that is locked after
    the rows of later IDs can deadlock with a write that locks the same rows in ID order."""
    with (
        TemporaryDirectory() as directory,
        closing(LocalTaskFileStore(Path(directory) / "task-files")) as task_files,
        closing(SQLiteDataStore(None, task_files)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        store.create("acme", [trajectory(name, trajectory_sets=["s"]) for name in sorted(retired)])
        store.create("acme", [trajectory(name) for name in sorted(late)])
        rows, transaction = store.database.rows, store.database.transaction
        looked = False
        locks: list[set[str]] = []

        def begin(**options):
            locks.clear()
            return transaction(**options)

        def rows_before_late(connection, owner, item_ids, *, lock=False, content=True):
            nonlocal looked
            found = rows(connection, owner, item_ids, lock=lock, content=content)
            if lock:
                locks.append(set(found))
            elif not looked:
                looked = True
                return {item_id: row for item_id, row in found.items() if item_id not in late}
            return found

        patch.setattr(store.database, "transaction", begin)
        patch.setattr(store.database, "rows", rows_before_late)
        published = [trajectory(name) for name in sorted(items)]
        store.trajectory_writes.publish("acme", ["s"], published, [], sorted(retired))
        assert all(later <= locks[0] for later in locks[1:])
        patch.undo()
        assert members(store) == items


def test_a_publication_does_not_deadlock_with_an_update_of_an_item_that_it_just_found(
    postgres_config, tmp_path, monkeypatch
):
    url, schema = postgres_config
    with (
        closing(LocalTaskFileStore(tmp_path / "task-files")) as task_files,
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
        ThreadPoolExecutor(1) as pool,
    ):
        store.create("acme", [trajectory("b", trajectory_sets=["s"])])
        item_writes = store.trajectory_writes.item_writes
        lock_uses, write_creates = store.uses.lock_uses, item_writes.write_creates
        jobs = []

        def store_before_locks(*args):
            if not jobs:
                other.create("acme", [trajectory("a")])
            return lock_uses(*args)

        def update_both(*args):
            if not jobs:
                jobs.append(pool.submit(other.update, "acme", ["a", "b"], {"note": "n"}))
                with suppress(FutureTimeoutError):
                    jobs[0].result(timeout=0.3)
            return write_creates(*args)

        monkeypatch.setattr(store.uses, "lock_uses", store_before_locks)
        monkeypatch.setattr(item_writes, "write_creates", update_both)
        store.trajectory_writes.publish("acme", ["s"], [trajectory("a")], [], ["b"])
        # The update runs before the publication, or after it, when ``b`` is deleted.
        with suppress(ItemNotFoundError):
            jobs[0].result(timeout=60)
        assert members(store) == {"a"}


@settings(max_examples=25, deadline=None)
@given(st.sets(st.sampled_from("abcd"), min_size=1), st.sets(st.sampled_from("abcd")))
@example({"a", "b"}, {"a"})
def test_a_retired_item_that_is_deleted_meanwhile_changes_nothing(retired, deleted):
    """A delete that read an item before it joined a set holds no lock of the sets, so it can commit after the
    publication read the item and before the publication locked its row."""
    with (
        TemporaryDirectory() as directory,
        closing(LocalTaskFileStore(Path(directory) / "task-files")) as task_files,
        closing(SQLiteDataStore(None, task_files)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        store.create("acme", [trajectory(name, trajectory_sets=["s", "other"]) for name in sorted(retired)])
        rows, delete_rows = store.database.rows, store.trajectory_writes.item_writes.item_deletes.delete_rows

        def rows_after_delete(connection, owner, item_ids, *, lock=False, content=True):
            if lock:
                patch.undo()
                if gone := rows(connection, owner, sorted(deleted & retired), content=False):
                    delete_rows(connection, owner, gone)
            return rows(connection, owner, item_ids, lock=lock, content=content)

        patch.setattr(store.database, "rows", rows_after_delete)
        store.trajectory_writes.publish("acme", ["s"], [trajectory("new")], [], sorted(retired))
        assert members(store) == {"new"}
        assert members(store, "other") == retired - deleted


def test_a_new_set_has_all_its_items_or_does_not_exist(store):
    store.holds.hold("acme", "coding", "trajectory_set", "s", "train")
    made, created = store.trajectory_writes.create_set(
        "acme", "s", "source", {"title": "S"}, [trajectory("a", scenarios={"math": "train"}), trajectory("b")]
    )
    assert created and store.stored_sets.read("acme", "trajectory_set", source_key="source") == (made,)
    assert members(store) == {"a", "b"}
    # The scenario that holds the set uses its items, and so does the one that an item names.
    assert {use.item.item_id for use in store.uses.page("acme", "coding", kinds=("trajectory",))} == {"a", "b"}
    assert {use.item.item_id for use in store.uses.page("acme", "math", kinds=("trajectory",))} == {"a"}

    # An item that the owner stores with other content: neither the set nor another item is stored.
    before = state(store)
    with pytest.raises(ItemConflictError):
        store.trajectory_writes.create_set("acme", "t", "other", {}, [trajectory("c"), trajectory("a", "changed")])
    with pytest.raises(ValueError, match="not a trajectory"):
        store.trajectory_writes.create_set("acme", "t", "other", {}, [NewItem("x", {}, {"kind": "task"})])
    assert state(store) == before and store.stored_sets.read("acme", "trajectory_set") == (made,)
    # A stored trajectory keeps its metadata, so it would not join the set.
    with pytest.raises(ItemConflictError, match="stored already"):
        store.trajectory_writes.create_set("acme", "t", "other", {}, [trajectory("c"), trajectory("a")])
    assert state(store) == before and store.stored_sets.read("acme", "trajectory_set") == (made,)
    empty, created = store.trajectory_writes.create_set("acme", "t", "other", {}, [])
    assert created and members(store, empty.name) == set()
    # A set can have more trajectories than one create takes.
    many = [trajectory(f"many/{index}") for index in range(MAX_ITEMS_PER_CREATE + 1)]
    assert store.trajectory_writes.create_set("acme", "many", "many", {}, many)[1]
    assert store.count("acme", ItemFilter(kind="trajectory", trajectory_set="many")) == len(many)


@pytest.mark.parametrize("bytes_for_segment", [1, 1 << 30])
def test_of_several_writers_of_one_source_one_writes_its_whole_set(
    open_store, monkeypatch, tmp_path, bytes_for_segment
):
    """Each writer has a store of its own, as the control instances of two processes do."""
    monkeypatch.setattr(writes, "CREATE_SEGMENT_BYTES", bytes_for_segment)
    stores = [open_store() for _ in range(4)]
    start = threading.Barrier(len(stores))

    def write(number: int) -> tuple[str, bool]:
        items = [trajectory(f"{number}/{index}", f"{number}") for index in range(number + 1)]
        start.wait(20)
        made, created = stores[number].trajectory_writes.create_set("acme", f"set-{number}", "source", {}, items)
        return made.name, created

    try:
        with ThreadPoolExecutor(len(stores)) as pool:
            answers = list(pool.map(write, range(len(stores))))
        (winner,) = {name for name, _ in answers}
        assert [created for _, created in answers].count(True) == 1
        number = int(winner.removeprefix("set-"))
        expected = {f"{number}/{index}" for index in range(number + 1)}
        assert members(stores[0], winner) == expected
        stored = stores[0].query("acme", ItemFilter(kind="trajectory"))
        assert {item.item_id: item.content["steps"][0]["message"] for item in stored} == dict.fromkeys(
            expected, str(number)
        )
        in_segments = any(path.is_file() for path in (tmp_path / "segments").rglob("*"))
        assert in_segments == (bytes_for_segment == 1)
    finally:
        for opened in {id(opened): opened for opened in stores}.values():
            opened.close()
