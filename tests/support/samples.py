"""Training samples for tests (RFC #1140): the sample store of an open scenario, and task samples with a directory."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.protocol.samples import Sample, TaskSample, TrajectorySample
from reef.storage.data.items import NewItem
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


def store_older_samples(
    samples: SampleStore, trainer: str, made: Mapping[str, Sample], *, group: str | None = None
) -> None:
    """Store ``made``, by item ID, as the trainer with the key ``trainer`` of an older Reef stored the samples that it
    made from records. The directory of a task has the name of its item. No trainer makes samples now, and a
    scenario still reads these."""
    items = []
    for item_id, sample in made.items():
        records = list(sample.source_agent_record_ids)
        metadata: dict[str, Any] = {
            "scenarios": {samples.scenario: "train"},
            "origin": {"scenario": samples.scenario, "component": trainer, "records": records},
            **({} if group is None else {"group": group}),
        }
        if isinstance(sample, TrajectorySample):
            metadata.update(kind="trajectory", **({} if sample.group_id is None else {"group_id": sample.group_id}))
            items.append(NewItem(item_id, sample.trajectory, metadata))
        else:
            metadata.update(kind="task", task_metadata=dict(sample.metadata))
            items.append(NewItem(item_id, sample.task_path, metadata))
    samples.data.create(samples.owner, items)


__all__ = ["made_task", "open_sample_store", "sample_store", "store_older_samples"]
