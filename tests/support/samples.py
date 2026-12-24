"""Training samples for tests (RFC #1140): the sample store of an open scenario, and task samples with a directory."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from reef.protocol.samples import TaskSample
from reef.storage.scenario.samples import SampleStore
from reef.storage.scenario.store import ScenarioStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

#: The directories of ``made_task``; they last as long as the test process.
TASKS = tempfile.TemporaryDirectory(prefix="reef-test-tasks-")


def sample_store(storage: SQLiteScenarioStorage, scenario: str, session: ScenarioStore) -> SampleStore:
    """The sample store of ``scenario``, whose session ``storage`` opened."""
    items = storage.sample_store(scenario, session)
    assert items is not None
    return items


def open_sample_store(directory: Path | None, scenario: str) -> tuple[ScenarioStore, SampleStore]:
    """Prepare and open ``scenario`` in SQLite scenario storage in ``directory`` (in memory without one); return its
    session and its sample store."""
    storage = SQLiteScenarioStorage(directory)
    storage.prepare_scenario(scenario)
    session = storage.open(scenario)
    return session, sample_store(storage, scenario, session)


def made_task(name: str, **fields: Any) -> TaskSample:
    """A task sample whose directory, named ``name``, holds one instruction; ``fields`` are the sample's other
    fields, such as ``metadata``."""
    path = Path(TASKS.name) / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "instruction.md").write_text(f"Solve {name}.\n")
    return TaskSample(path, **fields)


__all__ = ["made_task", "open_sample_store", "sample_store"]
