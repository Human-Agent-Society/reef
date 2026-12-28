"""The import of a deployment's Harbor tasks as task items that each scenario uses (RFC #1028)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.harbor_tasks import task_for
from tests.support.samples import sample_store
from tests.support.task_split import write_split_manifest

from reef.core.tasks.harbor import write_harbor_task
from reef.core.tasks.split import TaskSplit, TaskSplitError
from reef.protocol.samples import TaskSample
from reef.storage.data.items import ItemConflictError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.task_import import TaskImport, TaskImportError
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

IMAGE = bytes(range(256))


def harbor_task(root: Path, name: str, port: int, *, instruction: str = "") -> Path:
    """A Harbor task directory with a binary file added after Reef wrote it, which Reef's own task reader refuses."""
    task = task_for(name, "record-1", port)
    if instruction:
        task = replace(task, files={**task.files, "instruction.md": instruction})
    directory = write_harbor_task(task, root)
    (directory / "environment" / "image.png").write_bytes(IMAGE)
    return directory


def manifest(path: Path, train: tuple[str, ...], eval_: tuple[str, ...]) -> Path:
    write_split_manifest(path, TaskSplit(train=train, eval=eval_, seed=0, eval_fraction=0.5))
    return path


@contextmanager
def data_storage(tmp_path: Path, task_import: TaskImport | None) -> Iterator[SQLiteScenarioStorage]:
    """Scenario storage that runs ``task_import`` when it prepares a scenario, with its records and samples in a SQLite
    data store; the scenario storage owns the task files."""
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(tmp_path / "data", task_files)
    storage = SQLiteScenarioStorage(tmp_path / "records", task_files=task_files, data=data, task_import=task_import)
    try:
        yield storage
    finally:
        data.close()
        storage.close()


def imported(storage: SQLiteScenarioStorage) -> list[tuple[str, str]]:
    """Prepare the scenario, as control does when it loads it, and list its imported tasks."""
    storage.prepare_scenario("math")
    with closing(storage.open("math")) as session:
        return [
            (task.sample_id, task.split) for task in sample_store(storage, "math", session).listed_imported_tasks()
        ]


def test_each_load_imports_the_manifest_as_items_that_the_scenario_uses(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    for port, name in enumerate(("b-task", "a-task", "c-task")):
        harbor_task(root, name, 9000 + port)
    path = manifest(tmp_path / "split.json", ("b-task", "a-task"), ("c-task",))
    task_import = TaskImport(path, root)
    with data_storage(tmp_path, task_import) as storage:
        assert imported(storage) == [("a-task", "train"), ("b-task", "train"), ("c-task", "eval")]
        items = storage.data.query("math", ItemFilter(kind="task"))
        assert [(item.item_id, item.scenarios) for item in items] == [
            ("a-task", {"math": "train"}),
            ("b-task", {"math": "train"}),
            ("c-task", {"math": "eval"}),
        ]
        with closing(storage.open("math")) as session:
            (evaluated,) = sample_store(storage, "math", session).read(["c-task"])
            assert isinstance(evaluated.sample, TaskSample)
            assert (evaluated.sample.task_path / "environment" / "image.png").read_bytes() == IMAGE

        # The next load imports what the operator added and leaves the published tasks as they are.
        harbor_task(root, "d-task", 9010)
        manifest(path, ("b-task", "a-task"), ("c-task", "d-task"))
        assert imported(storage)[-1] == ("d-task", "eval") and len(imported(storage)) == 4

    with data_storage(tmp_path, task_import) as storage:
        assert len(imported(storage)) == 4, "a restart imports nothing new"


def test_a_task_that_changed_or_cannot_load_stops_the_load(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    harbor_task(root, "a-task", 9000)
    path = manifest(tmp_path / "split.json", ("a-task",), ())
    with data_storage(tmp_path, TaskImport(path, root)) as storage:
        assert imported(storage) == [("a-task", "train")]

        instruction = root / "a-task" / "instruction.md"
        original = instruction.read_text()
        instruction.write_text("Solve another problem.\n")
        with pytest.raises(ItemConflictError, match="other content"):
            storage.prepare_scenario("math")
        instruction.write_text(original)
        # The split is the item's metadata, so a task that the manifest moves moves in the scenario.
        manifest(path, (), ("a-task",))
        assert imported(storage) == [("a-task", "eval")]

        manifest(path, ("a-task", "missing-task"), ())
        with pytest.raises(TaskImportError, match="missing-task is not a Harbor task"):
            storage.prepare_scenario("math")

        path.write_text("{}")
        with pytest.raises(TaskSplitError, match="split manifest"):
            storage.prepare_scenario("math")
