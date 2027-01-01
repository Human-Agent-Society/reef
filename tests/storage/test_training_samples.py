"""The training samples of a scenario (RFC #1140): the items of a data store that it uses, and its training state."""

from __future__ import annotations

import itertools
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import write_harbor_task
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import SampleStore, consumed_sample_id
from reef.storage.scenario.store import ScenarioStore
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage
from tests.support.harbor_tasks import task_for
from tests.support.samples import made_task, store_older_samples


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

    def ids(self, **page) -> list[str]:
        return [listed.sample_id for listed in self.samples.listing(**page)]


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
    first, task = scenario.samples.listing()
    assert (first.split, first.component, first.group) == ("train", None, None)
    assert [stored.sample for stored in scenario.samples.read(("t1",))] == [trajectory("t1")]
    assert (task.kind, task.split) == ("task", "eval")

    # An older item that joins later reads after the others; a split change is a new use, which reads again.
    data.update("acme", ["t2"], {"scenarios": {"math": "train"}})
    assert scenario.ids() == ["t1", "task-a", "t2"]
    data.update("acme", ["task-a"], {"scenarios": {"math": "train"}})
    assert scenario.ids() == ["t1", "t2", "task-a"]
    assert scenario.ids(after_sequence=first.sequence, limit=1) == ["t2"]
    assert scenario.ids(kind="trajectory") == ["t1", "t2"]
    assert scenario.ids(after_sequence=scenario.samples.listing()[-1].sequence) == []


def test_a_listing_shows_the_samples_without_reading_their_content(scenario, monkeypatch):
    scenario.data.create("acme", [upload("t1", math="train")])
    scenario.task("task-a", "eval")
    read = scenario.data.uses.page

    def without_content(*args, **options):
        assert options["content"] is False
        return read(*args, **options)

    monkeypatch.setattr(scenario.data.uses, "page", without_content)
    listed = scenario.samples.listing()
    assert [(row.sample_id, row.kind, row.split, row.component, row.group) for row in listed] == [
        ("t1", "trajectory", "train", None, None),
        ("task-a", "task", "eval", None, None),
    ]
    assert scenario.samples.listing(after_sequence=listed[-1].sequence) == ()


def test_get_reads_the_samples_of_the_ids_that_the_scenario_uses_in_item_order(scenario):
    scenario.data.create("acme", [upload("t1", math="train"), upload("t2"), upload("t3", math="train")])
    assert [stored.sample_id for stored in scenario.samples.read(("t3", "t1", "t2", "missing"))] == ["t1", "t3"]


def test_the_samples_that_a_trainer_of_an_older_reef_made_read_as_that_trainers(scenario):
    samples = scenario.samples
    scenario.data.create("acme", [upload("upload", math="train")])
    made = trajectory("a1", group_id="g", source_agent_record_ids=("r1",))
    task = made_task("math.generated-tasks.x", source_agent_record_ids=("r2",), metadata={"task": {"name": "x"}})
    store_older_samples(samples, "a", {"math.a:r1:0": made, "math.generated-tasks.x": task}, group="a:r1")
    store_older_samples(samples, "b", {"math.b:r3:0": trajectory("b")})

    assert [(listed.sample_id, listed.component, listed.group) for listed in samples.listing()] == [
        ("upload", None, None),
        ("math.a:r1:0", "a", "a:r1"),
        ("math.generated-tasks.x", "a", "a:r1"),
        ("math.b:r3:0", "b", None),
    ]
    _, stored, stored_task, other = samples.read(scenario.ids())
    assert (stored.sample, stored.component, stored.group) == (made, "a", "a:r1")
    assert isinstance(stored_task.sample, TaskSample) and stored_task.component == "a"
    assert stored_task.sample.metadata == {"task": {"name": "x"}}
    assert stored_task.sample.source_agent_record_ids == ("r2",)
    assert (stored_task.sample.task_path / "instruction.md").read_text() == "Solve math.generated-tasks.x.\n"
    assert (other.component, other.group, other.sample.source_agent_record_ids) == ("b", None, ())


def test_the_records_that_a_trainer_of_an_older_reef_consumed_tell_whose_the_unnamed_data_is(tmp_path):
    with closing(SQLiteScenarioDatabase(tmp_path / "scenario.sqlite3")) as database:
        state = database.training_state()
        with closing(SQLiteDataStore(None, LocalTaskFileStore(None))) as data:
            samples = SampleStore(data, "acme", "math", state)
            assert not samples.holds_unnamed()
            with database._transaction(write=True) as connection:
                rows = [
                    {"trainer": trainer, "agent_record_id": record} for trainer, record in (("a", "r1"), ("", "r2"))
                ]
                connection.execute(state.consumed.table.insert(), rows)
            assert state.consumed_record_ids("a") == {"r1"} and state.consumed_record_ids("") == {"r2"}
            assert state.consumed_record_ids("b") == frozenset()
            assert samples.holds_unnamed()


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
    return {stored.sample_id: dict(stored.train_counts) for stored in samples.listing()}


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
    _, second = scenario.samples.listing()
    assert second.train_counts == {"": 1, "b": 1}


# Fixes: 2cc36233f
def test_a_commit_counts_more_samples_than_one_statement_can_name(scenario):
    # PostgreSQL takes at most 65535 parameters in one statement, and each count row has several.
    # Give each generated commit its own disjoint sample IDs and replay it against the same session.
    commits = itertools.count(1)

    @settings(max_examples=3, deadline=None)
    @given(st.integers(20_000, 22_100), st.sampled_from([None, "a", "b"]))
    @example(20_003, None)
    def check(number, component):
        step = next(commits)
        sample_ids = [f"t{step}-{index}" for index in range(number)]
        commit = training_commit(
            step, *(consumed_sample_id(sample_id) for sample_id in sample_ids), component=component
        )
        scenario.session.append_commit(expected_commit_number=step - 1, commit=commit)
        # Replaying a durable commit must not repeat any batch, including the last partial batch.
        scenario.session.append_commit(expected_commit_number=step - 1, commit=commit)
        counts = scenario.session.training_state.train_counts(sample_ids)
        assert counts == {sample_id: {component or "": 1} for sample_id in sample_ids}

    check()


def test_train_counts_survive_an_item_that_leaves_and_comes_back(scenario):
    scenario.data.create("acme", [upload("t1", math="train"), upload("t2", math="train")])
    scenario.session.append_commit(
        expected_commit_number=0, commit=training_commit(1, consumed_sample_id("t1"), component="a")
    )
    last = scenario.samples.listing()[-1].sequence
    scenario.data.update("acme", ["t1"], {"scenarios": {"math": None}})
    assert scenario.ids() == ["t2"]
    scenario.data.update("acme", ["t1"], {"scenarios": {"math": "train"}})
    (again,) = scenario.samples.read(("t1",))
    assert again.train_counts == {"a": 1}
    assert scenario.samples.listing()[-1].sample_id == "t1" and scenario.samples.listing()[-1].sequence > last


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


# Fixes: f468d33a9
def test_imported_tasks_are_the_tasks_that_no_trainer_made_and_their_listing_reads_no_files(scenario, monkeypatch):
    samples = scenario.samples
    scenario.data.create("acme", [upload("t1", math="train")])
    scenario.task("task-a", "train")
    scenario.task("held", "eval", 9001)
    generated = made_task("math.generated-tasks.g", metadata={"task": {"name": "g"}})
    store_older_samples(samples, "", {"math.generated-tasks.g": generated})
    assert scenario.ids(kind="task") == ["task-a", "held", "math.generated-tasks.g"]
    train = scenario.data.read("acme", "task-a")
    (imported, held) = samples.read(["task-a", "held"])
    assert imported.sample.metadata == {"task": {"name": "task-a", "files_digest": train.digest, "split": "train"}}
    assert (held.sample.task_path / "instruction.md").is_file()

    def refuse(item):
        raise AssertionError(f"the listing read the files of {item.item_id}")

    @settings(max_examples=4, deadline=None)
    @given(st.integers(1, 12))
    @example(1)
    @example(2)
    @example(10)
    def check(page_size):
        with monkeypatch.context() as patch:
            patch.setattr("reef.storage.scenario.samples.MAX_QUERY_LIMIT", page_size)
            patch.setattr(scenario.data, "task_path", refuse)
            assert [
                (task.sample_id, task.split, task.digest, task.train_counts)
                for task in samples.listed_imported_tasks()
            ] == [
                ("task-a", "train", train.digest, {}),
                ("held", "eval", held.sample.metadata["task"]["files_digest"], {}),
            ]

    check()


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
    assert [(listed.sample_id, listed.split, listed.held_set) for listed in samples.listing(kind="task")] == uses
    assert [(task.sample_id, task.split, task.held_set) for task in samples.listed_imported_tasks()] == uses
    # A reader of the ID gets the item once: it trains when one of its uses trains.
    (read,) = samples.read(["task-a", "task-a"])
    assert (read.sample_id, read.split, read.held_set) == ("task-a", "train", None)

    for benchmark in ("suite", "more"):
        assert scenario.data.holds.release("acme", "math", "benchmark", benchmark, "train")
    assert [stored.split for stored in samples.read(["task-a"])] == ["eval"]
    scenario.data.update("acme", ["task-a"], {"scenarios": {"math": None}})
    assert samples.read(["task-a"]) == ()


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
