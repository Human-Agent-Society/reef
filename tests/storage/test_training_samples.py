"""The training samples of a scenario (RFC #1140): the items of a data store that it uses, and its training state."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.support.samples import made_task
from tests.support.task_service_stubs import task_for

from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import write_harbor_task
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import SampleStore, consumed_sample_id, stage_item_id
from reef.storage.scenario.store import ScenarioStore
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def trajectory(text: str, **fields) -> TrajectorySample:
    return TrajectorySample(
        {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1, "message": text}]},
        **fields,
    )


def upload(item_id: str, text: str = "", **scenarios: str) -> NewItem:
    return NewItem(item_id, trajectory(text or item_id).trajectory, {"kind": "trajectory", "scenarios": scenarios})


@dataclass
class Scenario:
    """The session of the scenario ``math`` and its samples: the items of ``acme`` in ``data`` that it uses.
    ``root`` holds the task directories to import."""

    session: ScenarioStore
    data: DataStore
    samples: SampleStore
    root: Path

    def task(self, name: str, split: str, port: int = 9000) -> None:
        directory = write_harbor_task(task_for(name, "record-1", port), self.root / "tasks" / str(port))
        self.data.create("acme", [NewItem(name, directory, {"kind": "task", "scenarios": {"math": split}})])

    def ids(self, trainer: str | None = None, **page) -> list[str]:
        samples = self.samples if trainer is None else self.samples.for_trainer(trainer)
        return [stored.sample_id for stored in samples.page(**page)]


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def scenario(request, tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        storage = PostgresScenarioStorage(url, tmp_path, schema=schema, task_files=task_files)
        data = PostgresDataStore(url, task_files, schema=schema)
    elif request.param == "sqlite":
        storage = SQLiteScenarioStorage(tmp_path, task_files=task_files)
        data = SQLiteDataStore(tmp_path / "data", task_files)
    else:
        storage = SQLiteScenarioStorage(task_files=task_files)
        data = SQLiteDataStore(None, task_files)
    with closing(storage), closing(data), closing(storage.open("math")) as session:
        yield Scenario(session, data, SampleStore(data, "acme", "math", session.training_state), tmp_path)


def test_a_scenario_reads_the_items_that_it_uses_in_use_order(scenario):
    data = scenario.data
    data.create("acme", [upload("t1", math="train"), upload("t2"), upload("t3", other="train")])
    scenario.task("task-a", "eval")
    assert scenario.ids() == ["t1", "task-a"]
    first, task = scenario.samples.page()
    assert (first.sample, first.split, first.component, first.group) == (trajectory("t1"), "train", None, None)
    assert (task.kind, task.split) == ("task", "eval")

    # An older item that joins later reads after the others; a split change is a new use, which reads again.
    data.update("acme", ["t2"], {"scenarios": {"math": "train"}})
    assert scenario.ids() == ["t1", "task-a", "t2"]
    data.update("acme", ["task-a"], {"scenarios": {"math": "train"}})
    assert scenario.ids() == ["t1", "t2", "task-a"]
    assert scenario.ids(after_sequence=first.sequence, limit=1) == ["t2"]
    assert scenario.ids(kind="trajectory") == ["t1", "t2"]
    assert scenario.ids(after_sequence=scenario.samples.page()[-1].sequence) == []


def test_a_listing_shows_the_samples_without_reading_their_content(scenario, monkeypatch):
    scenario.data.create("acme", [upload("t1", math="train")])
    scenario.task("task-a", "eval")
    stored = scenario.samples.page()
    read = scenario.data.uses.page

    def without_content(*args, **options):
        assert options["content"] is False
        return read(*args, **options)

    monkeypatch.setattr(scenario.data.uses, "page", without_content)
    listed = scenario.samples.listing()
    assert [(row.sequence, row.sample_id, row.kind, row.split, row.component, row.group) for row in listed] == [
        (row.sequence, row.sample_id, row.kind, row.split, row.component, row.group) for row in stored
    ]
    assert scenario.samples.listing(after_sequence=listed[-1].sequence) == ()


def test_a_stage_saves_its_trajectory_samples_in_one_create_and_keeps_the_others_when_one_conflicts(
    scenario, monkeypatch
):
    samples, data = scenario.samples.for_trainer("a"), scenario.data
    create, read_many, create_sizes = data.create, data.read_many, []

    def counted(owner, items):
        create_sizes.append(len(items))
        return create(owner, items)

    monkeypatch.setattr(data, "create", counted)
    grid = tuple((f"a:r{index}:0", trajectory(f"t{index}")) for index in range(5))
    assert samples.write_record_samples(None, (), grid) == 5
    assert create_sizes == [5]
    assert scenario.ids(trainer="a") == [stage_item_id("math", name) for name, _ in grid]

    # Another process saves one of the samples, with other content, after the read: its item wins.
    raced_id = stage_item_id("math", "a:r6:0")
    others = [upload(raced_id, "first", math="train")]

    def raced(owner, item_ids, **options):
        found = read_many(owner, item_ids, **options)
        if others:
            create("acme", [others.pop()])
        return found

    monkeypatch.setattr(data, "read_many", raced)
    late = (("a:r5:0", trajectory("t5")), ("a:r6:0", trajectory("other")), ("a:r7:0", trajectory("t7")))
    assert samples.write_record_samples(None, (), late) == 2
    assert create_sizes == [5, 3, 1, 1, 1]
    assert scenario.samples.read((raced_id,))[0].sample == trajectory("first")
    assert set(scenario.ids(trainer="a")) >= {stage_item_id("math", "a:r5:0"), stage_item_id("math", "a:r7:0")}


def test_a_stage_saves_trajectory_samples_in_bounded_lists_around_a_task_sample(scenario, monkeypatch):
    samples, data = scenario.samples.for_trainer("a"), scenario.data
    create, create_sizes = data.create, []
    monkeypatch.setattr("reef.storage.scenario.samples.MAX_QUERY_LIMIT", 2)

    def counted(owner, items):
        create_sizes.append(len(items))
        return create(owner, items)

    monkeypatch.setattr(data, "create", counted)
    grid = (
        ("a:r0:0", trajectory("t0")),
        ("a:r1:0", trajectory("t1")),
        ("a:r2:0", trajectory("t2")),
        ("a:task", made_task("x", metadata={"task": {"name": "x"}})),
        ("a:r3:0", trajectory("t3")),
        ("a:r4:0", trajectory("t4")),
        ("a:r5:0", trajectory("t5")),
    )
    assert samples.write_record_samples(None, (), grid) == 7
    # Each run of trajectories goes in lists of at most two, and the task sample goes in its own create.
    assert create_sizes == [2, 1, 1, 2, 1]
    item_ids = [stage_item_id("math", name) for name, _ in grid]
    stored = scenario.data.read_many("acme", item_ids)
    assert [item.item_id for item in sorted(stored, key=lambda item: item.sequence)] == item_ids


def test_a_trajectory_replaced_during_a_page_read_comes_once_under_its_new_use(scenario, monkeypatch):
    data, samples = scenario.data, scenario.samples
    samples.for_trainer("a").write_record_samples(None, (), (("a:r1:0", trajectory("a1")),))
    item_id = stage_item_id("math", "a:r1:0")
    read_many, reads = data.read_many, []

    def raced(owner, item_ids, **values):
        reads.append(item_ids)
        if len(reads) == 1:
            replacement = {**read_many(owner, item_ids)[0].content, "reward": 0.5}
            data.replace_trajectory(owner, item_id, replacement)
        return read_many(owner, item_ids, **values)

    monkeypatch.setattr(data, "read_many", raced)
    [stored] = samples.page(trainer="a")
    assert stored.sample != trajectory("a1")
    assert samples.page(trainer="a", after_sequence=stored.sequence) == ()


def test_get_reads_the_samples_of_the_ids_that_the_scenario_uses_in_item_order(scenario):
    scenario.data.create("acme", [upload("t1", math="train"), upload("t2"), upload("t3", math="train")])
    assert [stored.sample_id for stored in scenario.samples.read(("t3", "t1", "t2", "missing"))] == ["t1", "t3"]


def test_stage_samples_become_items_of_their_trainer_and_consume_their_records(scenario):
    samples = scenario.samples
    scenario.data.create("acme", [upload("upload", math="train")])
    made = trajectory("a1", group_id="g", source_agent_record_ids=("r1",))
    task = made_task("x", source_agent_record_ids=("r2",), metadata={"task": {"name": "x"}})
    grid = (("a:r1:0", made), ("generated-tasks/x", task))
    assert samples.for_trainer("a").write_record_samples("a:r1", ("r1", "i1", "r2"), grid) == 2
    assert samples.for_trainer("a").write_record_samples("a:r1", ("r1", "i1", "r2"), grid) == 0
    samples.for_trainer("b").write_record_samples(None, ("r3",), (("b:r3:0", trajectory("b")),))

    item_id = stage_item_id("math", "a:r1:0")
    assert (item_id, stage_item_id("math", "generated-tasks/x")) == ("math.a:r1:0", "math.generated-tasks.x")
    metadata = scenario.data.read("acme", item_id).metadata
    # The scenario's set is a stored set that its source key finds: its name says nothing about the scenario.
    (samples_set,) = scenario.data.stored_sets.read("acme", "trajectory_set", source_key="samples:math")
    assert len(samples_set.name) == 36
    assert samples_set.attributes == {"source": {"kind": "record_samples", "scenario": "math"}}
    assert {key: metadata[key] for key in ("kind", "scenarios", "origin", "group", "group_id", "trajectory_sets")} == {
        "kind": "trajectory",
        "scenarios": {"math": "train"},
        "origin": {"scenario": "math", "component": "a", "records": ["r1"]},
        "group": "a:r1",
        "group_id": "g",
        "trajectory_sets": [samples_set.name],
    }
    # The trajectory samples of the scenario are one trajectory set; a task sample is in no set.
    assert [(found.name, found.item_count) for found in scenario.data.sets("acme", "trajectory_set")] == [
        (samples_set.name, 2)
    ]
    assert scenario.ids(trainer="a") == ["upload", item_id, "math.generated-tasks.x"]
    assert scenario.ids(trainer="b") == ["upload", "math.b:r3:0"]
    assert len(scenario.ids()) == 4
    _, stored, stored_task = samples.for_trainer("a").page()
    assert (stored.sample, stored.component, stored.group) == (made, "a", "a:r1")
    assert isinstance(stored_task.sample, TaskSample) and stored_task.component == "a"
    assert stored_task.sample.metadata == {"task": {"name": "x"}}
    assert stored_task.sample.source_agent_record_ids == ("r2",)
    assert (stored_task.sample.task_path / "instruction.md").read_text() == "Solve x.\n"
    (other,) = samples.for_trainer("b").page()[1:]
    assert (other.component, other.group, other.sample.source_agent_record_ids) == ("b", None, ())

    # An item that exists stays as it is.
    assert samples.for_trainer("a").write_record_samples(None, ("r4",), (("a:r1:0", trajectory("other")),)) == 0
    assert samples.read((item_id,))[0].sample == made
    state = samples.state
    assert state.consumed_record_ids("a") == {"r1", "i1", "r2", "r4"}
    assert state.consumed_record_ids("b") == {"r3"} and state.consumed_record_ids("") == frozenset()


def training_commit(step: int, *consumed: str, component: str | None = None) -> CommitRecord:
    return CommitRecord(
        scenario="math",
        commit_number=step,
        snapshot=SnapshotRef(f"snapshot:{step}", "base"),
        checkpoint=True,
        algorithm_state={"step": step},
        high_water_sequence=step,
        high_water_offset=step,
        consumed_ids=frozenset(consumed),
        recorded_at=1000.0 + step,
        component=component,
    )


def train_counts(samples: SampleStore) -> dict[str, dict[str, int]]:
    return {stored.sample_id: dict(stored.train_counts) for stored in samples.page()}


def test_a_commit_counts_each_sample_it_consumed_once_for_its_trainer(scenario):
    session = scenario.session
    scenario.data.create("acme", [upload("t1", math="train"), upload("t2", math="train")])
    session.append_commit(expected_commit_number=0, commit=training_commit(1, consumed_sample_id("t1"), "record-1"))
    assert train_counts(scenario.samples) == {"t1": {"": 1}, "t2": {}}
    # A retry of the stored commit counts nothing again; a later commit counts again.
    session.append_commit(expected_commit_number=0, commit=training_commit(1, consumed_sample_id("t1"), "record-1"))
    session.append_commit(
        expected_commit_number=1, commit=training_commit(2, consumed_sample_id("t1"), consumed_sample_id("t2"))
    )
    assert train_counts(scenario.samples) == {"t1": {"": 2}, "t2": {"": 1}}
    # The commit of one component of several counts for that component only.
    session.append_commit(expected_commit_number=2, commit=training_commit(3, consumed_sample_id("t2"), component="b"))
    _, second = scenario.samples.page()
    assert second.train_counts == {"": 1, "b": 1}
    assert (second.train_count(""), second.train_count("b"), second.train_count("c")) == (1, 1, 0)


def test_a_commit_counts_more_samples_than_one_statement_can_name(scenario):
    # PostgreSQL takes at most 65535 parameters in one statement, and each count row has several.
    sample_ids = [f"t{index}" for index in range(20_000)]
    commit = training_commit(1, *(consumed_sample_id(sample_id) for sample_id in sample_ids))
    scenario.session.append_commit(expected_commit_number=0, commit=commit)
    counts = scenario.session.training_state.train_counts(sample_ids)
    assert len(counts) == len(sample_ids) and counts["t19999"] == {"": 1}


def test_train_counts_survive_an_item_that_leaves_and_comes_back(scenario):
    scenario.data.create("acme", [upload("t1", math="train"), upload("t2", math="train")])
    scenario.session.append_commit(
        expected_commit_number=0, commit=training_commit(1, consumed_sample_id("t1"), component="a")
    )
    last = scenario.samples.page()[-1].sequence
    scenario.data.update("acme", ["t1"], {"scenarios": {"math": None}})
    assert scenario.ids() == ["t2"]
    scenario.data.update("acme", ["t1"], {"scenarios": {"math": "train"}})
    (again,) = scenario.samples.read(("t1",))
    assert again.train_counts == {"a": 1}
    assert scenario.samples.page()[-1].sample_id == "t1" and scenario.samples.page()[-1].sequence > last


@pytest.mark.unit
def test_a_trainer_deletes_its_own_samples_from_the_scenario_and_no_other_sample(scenario):
    samples = scenario.samples
    scenario.data.create("acme", [upload("upload", math="train")])
    samples.for_trainer("a").write_record_samples(
        None, (), (("a:r1:0", trajectory("a1")), ("a:r2:0", trajectory("a2")))
    )
    samples.for_trainer("b").write_record_samples(None, (), (("b:r3:0", trajectory("b")),))
    deleted, kept, other = (stage_item_id("math", name) for name in ("a:r1:0", "a:r2:0", "b:r3:0"))
    for refused in ("upload", other):
        with pytest.raises(ValueError, match="did not make the samples"):
            samples.for_trainer("a").delete_samples([deleted, refused])
    assert scenario.ids() == ["upload", deleted, kept, other], "a refused call changes nothing"
    samples.for_trainer("a").delete_samples([deleted, "missing"])
    assert scenario.ids() == ["upload", kept, other]
    assert scenario.data.read("acme", deleted).metadata["scenarios"] == {}, "the item stays in the data store"
    samples.for_trainer("a").delete_samples([deleted])
    assert scenario.ids() == ["upload", kept, other]


@pytest.mark.unit
def test_a_deletion_of_more_samples_than_one_read_takes_is_one_update(scenario, monkeypatch):
    samples = scenario.samples
    names = [f"a:r{number}:0" for number in range(3)]
    samples.for_trainer("a").write_record_samples(None, (), [(name, trajectory("a1")) for name in names])
    monkeypatch.setattr("reef.storage.scenario.samples.MAX_QUERY_LIMIT", 2)
    update, updates = scenario.data.update, []

    def counted(owner, item_ids, patch):
        updates.append(len(item_ids))
        return update(owner, item_ids, patch)

    monkeypatch.setattr(scenario.data, "update", counted)
    samples.for_trainer("a").delete_samples([stage_item_id("math", name) for name in names])
    # A failure then leaves no part of the samples for a job.
    assert updates == [3] and scenario.ids() == []


def test_a_commit_that_fails_stores_nothing_and_a_retry_counts_once(scenario, monkeypatch):
    session = scenario.session
    scenario.data.create("acme", [upload("t1", math="train")])
    history = session.commit_history
    append = history.append

    def append_then_fail(record: CommitRecord) -> None:
        append(record)
        raise RuntimeError("fails after the counts")

    monkeypatch.setattr(history, "append", append_then_fail)
    commit = training_commit(1, consumed_sample_id("t1"))
    with pytest.raises(RuntimeError, match="after the counts"):
        session.append_commit(expected_commit_number=0, commit=commit)
    assert train_counts(scenario.samples) == {"t1": {}}
    assert session.history() == ()

    monkeypatch.setattr(history, "append", append)
    session.append_commit(expected_commit_number=0, commit=commit)
    assert train_counts(scenario.samples) == {"t1": {"": 1}}
    assert len(session.history()) == 1


def test_imported_tasks_are_the_tasks_that_no_stage_made_and_their_listing_reads_no_files(scenario, monkeypatch):
    samples = scenario.samples
    scenario.data.create("acme", [upload("t1", math="train")])
    scenario.task("task-a", "train")
    scenario.task("held", "eval", 9001)
    samples.for_trainer("").write_record_samples(
        None, (), (("generated-tasks/g", made_task("g", metadata={"task": {"name": "g"}})),)
    )
    assert [(task.sample_id, task.split) for task in samples.imported_tasks()] == [
        ("task-a", "train"),
        ("held", "eval"),
    ]
    (held,) = samples.imported_tasks(split="eval")
    assert held.sample_id == "held" and (held.sample.task_path / "instruction.md").is_file()
    train = scenario.data.read("acme", "task-a")
    (imported,) = samples.imported_tasks(split="train")
    assert imported.sample.metadata == {"task": {"name": "task-a", "files_digest": train.digest, "split": "train"}}
    assert scenario.ids(kind="task") == ["task-a", "held", "math.generated-tasks.g"]
    tasks = samples.imported_tasks()

    def refuse(item):
        raise AssertionError(f"the listing read the files of {item.item_id}")

    monkeypatch.setattr(scenario.data, "task_path", refuse)
    assert [
        (task.sample_id, task.split, task.digest, task.train_counts) for task in samples.listed_imported_tasks()
    ] == [
        (task.sample_id, task.split, task.sample.metadata["task"]["files_digest"], task.train_counts) for task in tasks
    ]


def test_a_restart_counts_the_trained_samples_from_the_commits(open_durable_storage):
    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        consumed = (consumed_sample_id("upload"), consumed_sample_id("a:r1:0"))
        session.append_commit(expected_commit_number=0, commit=training_commit(1, *consumed, component="a"))

    with closing(open_durable_storage()) as storage, closing(storage.open("math")) as session:
        state = session.training_state
        assert state.train_counts(["upload", "a:r1:0", "untrained"]) == {"upload": {"a": 1}, "a:r1:0": {"a": 1}}
        # A later commit of the same trainer counts again, and one of another trainer counts for that trainer.
        session.append_commit(
            expected_commit_number=1, commit=training_commit(2, consumed_sample_id("upload"), component="a")
        )
        session.append_commit(
            expected_commit_number=2, commit=training_commit(3, consumed_sample_id("upload"), component="b")
        )
        assert state.train_counts(["upload"]) == {"upload": {"a": 2, "b": 1}}


def test_a_task_that_the_scenario_uses_through_benchmarks_is_listed_for_each_use_and_read_once(scenario):
    samples = scenario.samples
    scenario.task("task-a", "eval")
    scenario.data.update("acme", ["task-a"], {"benchmarks": ["suite", "more"]})
    scenario.data.holds.hold("acme", "math", "benchmark", "suite", "train")
    scenario.data.holds.hold("acme", "math", "benchmark", "more", "train")
    uses = [("task-a", "eval", None), ("task-a", "train", "suite"), ("task-a", "train", "more")]
    assert [(stored.sample_id, stored.split, stored.held_set) for stored in samples.page(kind="task")] == uses
    assert [(task.sample_id, task.split, task.held_set) for task in samples.listed_imported_tasks()] == uses
    assert [task.held_set for task in samples.imported_tasks(split="eval")] == [None]
    # A reader of the ID gets the item once: it trains when one of its uses trains.
    (read,) = samples.read(["task-a", "task-a"])
    assert (read.sample_id, read.split, read.held_set) == ("task-a", "train", None)

    for benchmark in ("suite", "more"):
        assert scenario.data.holds.release("acme", "math", "benchmark", benchmark, "train")
    assert [stored.split for stored in samples.read(["task-a"])] == ["eval"]
    scenario.data.update("acme", ["task-a"], {"scenarios": {"math": None}})
    assert samples.read(["task-a"]) == ()


def test_imported_tasks_skips_materializing_other_split_and_ended_uses_prefix(scenario, monkeypatch):
    samples = scenario.samples
    scenario.task("train-task", "train")
    scenario.task("eval-task", "eval")
    opened: list[str] = []
    real_task_path = scenario.data.task_path

    def tracked_task_path(item):
        opened.append(item.item_id)
        return real_task_path(item)

    monkeypatch.setattr(scenario.data, "task_path", tracked_task_path)
    assert [task.sample_id for task in samples.imported_tasks(split="eval")] == ["eval-task"]
    assert opened == ["eval-task"]

    trainer = samples.for_trainer("t")
    trainer.end_records(["rec-1"])
    seen_prefixes: list[str | None] = []
    real_consumed = samples.state.consumed_record_ids

    def tracked_consumed(name: str, *, prefix: str | None = None):
        seen_prefixes.append(prefix)
        return real_consumed(name, prefix=prefix)

    monkeypatch.setattr(samples.state, "consumed_record_ids", tracked_consumed)
    assert trainer.ended_record_ids() == frozenset({"rec-1"})
    assert seen_prefixes == ["ended:"]


def test_train_counts_rejects_non_string_consumed_ids_entry(tmp_path: Path) -> None:
    import json
    from contextlib import closing

    from reef.storage.scenario.commits import RECORD_KIND, CommitHistoryError
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase

    with closing(SQLiteScenarioDatabase(tmp_path / "scenario.sqlite3")) as db:
        state = db.training_state()
        with db._transaction(write=True) as connection:
            connection.execute(
                state.commits.table.insert().values(
                    commit_number=1,
                    commit_json=json.dumps(
                        {"record": RECORD_KIND, "component": "t", "record_progress": {"consumed_ids": ["sample:a", 1]}}
                    ),
                )
            )
        with pytest.raises(CommitHistoryError):
            state.train_counts(["a"])


def test_page_skips_trajectory_replaced_with_same_id_during_hydration(scenario, monkeypatch):
    samples = scenario.samples
    samples.for_trainer("a").write_record_samples(None, (), (("a:r1:0", trajectory("from-a")),))
    replaced_id = stage_item_id("math", "a:r1:0")
    real_read_many = scenario.data.read_many
    swapped = False

    def swap_during_hydrate(owner, item_ids, *, content=True):
        nonlocal swapped
        if content and not swapped and replaced_id in item_ids:
            swapped = True
            scenario.data.delete_many(owner, [replaced_id])
            samples.for_trainer("b").write_record_samples(None, (), (("a:r1:0", trajectory("from-b")),))
        return real_read_many(owner, item_ids, content=content)

    monkeypatch.setattr(scenario.data, "read_many", swap_during_hydrate)
    assert samples.for_trainer("a").page() == ()
    assert swapped is True
    (stored_b,) = samples.for_trainer("b").page()
    assert stored_b.sample_id == replaced_id
    assert stored_b.sample == trajectory("from-b")
