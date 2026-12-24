"""Focused tests for SampleStore filter-before-hydrate, consumed_record_ids prefix ranges, and delete batching."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import event
from tests.support.samples import made_task
from tests.support.task_service_stubs import task_for

from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.samples import TrajectorySample
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.samples import (
    ENDED_RECORD_PREFIX,
    MemoryTrainingState,
    SampleStore,
    TrainingState,
    stage_item_id,
)
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.samples import SQLTrainingState
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage


def trajectory(text_value: str) -> TrajectorySample:
    return TrajectorySample(
        {
            "schema_version": "ATIF-v1.4",
            "agent": {"name": "fixture"},
            "steps": [{"step_id": 1, "message": text_value}],
        }
    )


def upload(item_id: str, text_value: str = "", **scenarios: str) -> NewItem:
    return NewItem(
        item_id,
        trajectory(text_value or item_id).trajectory,
        {"kind": "trajectory", "scenarios": scenarios},
    )


def stage_trajectory(scenario: str, component: str, item_id: str, text_value: str) -> NewItem:
    return NewItem(
        item_id,
        trajectory(text_value).trajectory,
        {
            "kind": "trajectory",
            "scenarios": {scenario: "train"},
            "origin": {"scenario": scenario, "component": component, "records": []},
        },
    )


def imported_task_item(root: Path, name: str, split: str, port: int) -> NewItem:
    directory = write_harbor_task(task_for(name, "record-1", port), root / "tasks" / str(port))
    return NewItem(name, directory, {"kind": "task", "scenarios": {"math": split}})


@pytest.fixture(params=["sqlite", "postgres"])
def sample_env(request, tmp_path: Path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        storage = PostgresScenarioStorage(url, tmp_path, schema=schema, task_files=task_files)
        data = PostgresDataStore(url, task_files, schema=schema)
    else:
        storage = SQLiteScenarioStorage(tmp_path, task_files=task_files)
        data = SQLiteDataStore(tmp_path / "data", task_files)
    with closing(storage), closing(data), closing(storage.open("math")) as session:
        yield data, SampleStore(data, "acme", "math", session.training_state), tmp_path


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def training_state(request, tmp_path: Path):
    if request.param == "memory":
        yield MemoryTrainingState()
        return
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        storage = PostgresScenarioStorage(url, tmp_path, schema=schema)
    else:
        storage = SQLiteScenarioStorage(tmp_path)
    with closing(storage), closing(storage.open("math")) as session:
        yield session.training_state


def test_sample_store_page_filters_with_content_false_before_hydrating_matches(sample_env, monkeypatch):
    data, samples, root = sample_env
    data.create(
        "acme",
        [
            stage_trajectory("math", "b", "math.b:1", "b1"),
            stage_trajectory("math", "b", "math.b:2", "b2"),
        ],
    )
    samples.for_trainer("b").write_record_samples(
        None, (), (("generated-tasks/b-task", made_task("b-task", metadata={"task": {"name": "b-task"}})),)
    )
    data.create(
        "acme",
        [
            imported_task_item(root, "task-a", "train", 9101),
            stage_trajectory("math", "a", "math.a:1", "a1"),
            upload("shared", "shared-body", math="train"),
        ],
    )
    data.update("acme", ["shared"], {"trajectory_sets": ["extra"]})
    data.holds.hold("acme", "math", "trajectory_set", "extra", "train")
    # Trailing trainer-b item verifies an unmatched tail returns () without hydrating.
    data.create("acme", [stage_trajectory("math", "b", "math.b:3", "b3")])

    content_flags: list[bool] = []
    hydrated_batches: list[list[str]] = []
    task_paths_read: list[str] = []
    real_uses_page = data.uses.page
    real_read_many = data.read_many
    real_task_path = data.task_path

    def tracked_uses_page(*args, **kwargs):
        content_flags.append(kwargs.get("content", True))
        return real_uses_page(*args, **kwargs)

    def tracked_read_many(owner: str, item_ids, *, content: bool = True):
        if content:
            hydrated_batches.append(list(item_ids))
        return real_read_many(owner, item_ids, content=content)

    def tracked_task_path(item):
        task_paths_read.append(item.item_id)
        return real_task_path(item)

    monkeypatch.setattr(data.uses, "page", tracked_uses_page)
    monkeypatch.setattr(data, "read_many", tracked_read_many)
    monkeypatch.setattr(data, "task_path", tracked_task_path)

    # First window holds only trainer b's trajectories; page skips it with content=False and zero hydration.
    first_page = samples.page(limit=2, trainer="a")
    assert [entry.sample_id for entry in first_page] == ["task-a"]
    assert content_flags == [False, False]
    assert hydrated_batches == []
    assert task_paths_read == ["task-a"]

    # Collect remaining pages for trainer a; only matched items are hydrated and both uses of "shared" stay intact.
    collected = list(first_page)
    after = first_page[-1].sequence
    while chunk := samples.page(after_sequence=after, limit=2, trainer="a"):
        collected.extend(chunk)
        after = chunk[-1].sequence

    assert [(entry.sample_id, entry.held_set) for entry in collected] == [
        ("task-a", None),
        ("math.a:1", None),
        ("shared", None),
        ("shared", "extra"),
    ]
    assert all(flag is False for flag in content_flags)
    assert [item_id for batch in hydrated_batches for item_id in batch] == ["math.a:1", "shared", "shared"]
    assert task_paths_read == ["task-a"]


def test_sample_store_page_skips_matched_trajectory_deleted_before_hydration(sample_env, monkeypatch):
    data, samples, _ = sample_env
    data.create(
        "acme",
        [
            upload("gone", "gone-body", math="train"),
            upload("kept", "kept-body", math="train"),
        ],
    )
    real_read_many = data.read_many

    def drop_gone(owner: str, item_ids, *, content: bool = True):
        return real_read_many(owner, [item_id for item_id in item_ids if item_id != "gone"], content=content)

    monkeypatch.setattr(data, "read_many", drop_gone)
    found = samples.page(limit=1, trainer="a")
    assert [entry.sample_id for entry in found] == ["kept"]


def test_imported_tasks_filters_with_content_false_before_hydrating_matches(sample_env, monkeypatch):
    data, samples, root = sample_env
    samples.for_trainer("a").write_record_samples(
        None,
        (),
        (
            ("generated-tasks/g1", made_task("g1", metadata={"task": {"name": "g1"}})),
            ("generated-tasks/g2", made_task("g2", metadata={"task": {"name": "g2"}})),
        ),
    )
    data.create(
        "acme",
        [
            imported_task_item(root, "train-task", "train", 9201),
            imported_task_item(root, "eval-task", "eval", 9202),
        ],
    )

    content_flags: list[bool] = []
    task_paths_read: list[str] = []
    real_uses_page = data.uses.page
    real_task_path = data.task_path

    def tracked_uses_page(*args, **kwargs):
        content_flags.append(kwargs.get("content", True))
        return real_uses_page(*args, **kwargs)

    def tracked_task_path(item):
        task_paths_read.append(item.item_id)
        return real_task_path(item)

    monkeypatch.setattr(data.uses, "page", tracked_uses_page)
    monkeypatch.setattr(data, "task_path", tracked_task_path)
    monkeypatch.setattr("reef.storage.scenario.samples.MAX_QUERY_LIMIT", 2)

    tasks = samples.imported_tasks(split="eval")
    assert [(task.sample_id, task.split) for task in tasks] == [("eval-task", "eval")]
    assert content_flags == [False, False, False]
    assert task_paths_read == ["eval-task"]


def test_consumed_record_ids_prefix_and_ended_record_ids_match_exact_boundaries(
    training_state: TrainingState, tmp_path: Path
) -> None:
    ended_records = [
        "",
        ":",
        ";",
        "%_\\literal",
        "a_b%c\\d",
        "unicode-λ-🚀",
        "\U0010ffff",
        chr(0xD7FF),
        chr(0xE000),
    ]
    other_records = [
        "ended",
        "ended9",
        "ended;",
        "ended;after",
        "ended<",
        "normal-1",
        "other:%_\\",
        "\U0010ffff-top",
        f"{chr(0xD7FF)}-before-surrogate",
        f"{chr(0xE000)}-after-surrogate",
    ]
    stored = [f"{ENDED_RECORD_PREFIX}{record_id}" for record_id in ended_records] + other_records
    training_state.consume_records("a", stored)
    training_state.consume_records("b", [f"{ENDED_RECORD_PREFIX}other-trainer", "other-b"])

    assert training_state.consumed_record_ids("a") == frozenset(stored)
    assert training_state.consumed_record_ids("a", prefix=None) == frozenset(stored)
    assert training_state.consumed_record_ids("a", prefix="") == frozenset(stored)
    assert training_state.consumed_record_ids("a", prefix=ENDED_RECORD_PREFIX) == frozenset(
        f"{ENDED_RECORD_PREFIX}{record_id}" for record_id in ended_records
    )
    assert training_state.consumed_record_ids("a", prefix=f"{ENDED_RECORD_PREFIX}%_\\") == frozenset(
        {f"{ENDED_RECORD_PREFIX}%_\\literal"}
    )
    assert training_state.consumed_record_ids("a", prefix="\U0010ffff") == frozenset({"\U0010ffff-top"})
    assert training_state.consumed_record_ids("a", prefix=chr(0xD7FF)) == frozenset(
        {f"{chr(0xD7FF)}-before-surrogate"}
    )
    assert training_state.consumed_record_ids("a", prefix="missing:") == frozenset()

    recorded_prefixes: list[str | None] = []

    class RecordingState(TrainingState):
        def train_counts(self, sample_ids):
            return training_state.train_counts(sample_ids)

        def consumed_record_ids(self, trainer: str, prefix: str | None = None) -> frozenset[str]:
            recorded_prefixes.append(prefix)
            return training_state.consumed_record_ids(trainer, prefix=prefix)

        def consume_records(self, trainer: str, record_ids) -> None:
            training_state.consume_records(trainer, record_ids)

    samples = SampleStore(
        data=SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "unused")),
        owner="o",
        scenario="s",
        state=RecordingState(),
    )
    try:
        assert samples.for_trainer("a").ended_record_ids() == frozenset(ended_records)
        assert recorded_prefixes == [ENDED_RECORD_PREFIX]
    finally:
        samples.data.close()


def test_sql_training_state_prefix_query_uses_sqlite_primary_key_range(tmp_path: Path) -> None:
    database = SQLiteScenarioDatabase(tmp_path / "scenario.db")
    captured: list[tuple[str, tuple[object, ...]]] = []

    def record_query(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            captured.append((statement, tuple(parameters)))

    try:
        state: SQLTrainingState = database.training_state()
        event.listen(database._engine, "before_cursor_execute", record_query)
        try:
            assert state.consumed_record_ids("a", prefix=ENDED_RECORD_PREFIX) == frozenset()
        finally:
            event.remove(database._engine, "before_cursor_execute", record_query)
        assert len(captured) == 1
        statement, parameters = captured[0]
        assert "LIKE" not in statement.upper()
        with database._transaction(write=False) as connection:
            plan = " ".join(
                str(row[-1]) for row in connection.exec_driver_sql(f"EXPLAIN QUERY PLAN {statement}", parameters).all()
            )
        assert "SEARCH" in plan and "agent_record_id>?" in plan and "agent_record_id<?" in plan
    finally:
        database.close()


def test_delete_samples_batches_reads_and_updates_and_validates_all_batches_first(sample_env, monkeypatch):
    data, samples, _ = sample_env
    total = MAX_QUERY_LIMIT + 2
    items = [
        stage_trajectory("math", "a", stage_item_id("math", f"a:r{index}"), f"body-{index}") for index in range(total)
    ]
    items.append(stage_trajectory("math", "b", stage_item_id("math", "b:other"), "other-body"))
    data.create("acme", items)

    read_sizes: list[int] = []
    update_sizes: list[int] = []
    real_read_many = data.read_many
    real_update = data.update

    def tracked_read_many(owner: str, item_ids, *, content: bool = True):
        read_sizes.append(len(item_ids))
        return real_read_many(owner, item_ids, content=content)

    def tracked_update(owner: str, item_ids, patch):
        update_sizes.append(len(item_ids))
        return real_update(owner, item_ids, patch)

    monkeypatch.setattr(data, "read_many", tracked_read_many)
    monkeypatch.setattr(data, "update", tracked_update)

    own_ids = [stage_item_id("math", f"a:r{index}") for index in range(total)]
    other_id = stage_item_id("math", "b:other")

    # A disallowed sample in the second batch must fail without modifying items in the first batch.
    with pytest.raises(ValueError, match="did not make the samples"):
        samples.for_trainer("a").delete_samples([*own_ids, other_id])
    assert read_sizes == [MAX_QUERY_LIMIT, 3]
    assert update_sizes == []
    assert data.uses.splits("acme", "math", [own_ids[0]]) == {own_ids[0]: frozenset({"train"})}

    read_sizes.clear()
    # Duplicates are deduplicated and both read and update respect MAX_QUERY_LIMIT.
    samples.for_trainer("a").delete_samples([*own_ids, own_ids[0]])
    assert read_sizes == [MAX_QUERY_LIMIT, 2]
    assert update_sizes == [MAX_QUERY_LIMIT, 2]
    assert data.uses.splits("acme", "math", own_ids) == {}
    assert data.uses.splits("acme", "math", [other_id]) == {other_id: frozenset({"train"})}
