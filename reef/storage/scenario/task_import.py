"""The deployment's task import: the tasks of a split manifest as items of each scenario (RFC #1028, RFC #1140).

The deployment's ``task-import`` section names a split manifest and a directory of Harbor tasks. When control loads a
scenario (``ItemScenarioStorage.prepare_scenario``), the import adds each task of the manifest as an item of the
scenario's owner that the scenario uses in the manifest's split. The scenario trains on the items of the owner that
it uses (``SampleStore``), also on the record items of another scenario.

An identical import changes nothing, so the import runs again at each load and picks up the tasks that the operator
added to the manifest. A task that conflicts with a stored item stops the load.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from harbor.models.task.task import Task as HarborTaskLoader

from reef.core.tasks.split import read_split_manifest
from reef.protocol.base import ReefError
from reef.storage.data.items import NewItem
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import SplitName


class TaskImportError(ReefError):
    """A task of the manifest is missing, or Harbor cannot load it."""


@dataclass(frozen=True)
class TaskImport:
    """The tasks that a deployment imports into each scenario.

    Values: ``(manifest, tasks_root)`` is a task import if and only if
    ``manifest`` is the path of a split manifest (:mod:`reef.core.tasks.split`)
    and ``tasks_root`` is the directory that holds a Harbor task directory for
    each task name of the manifest. The files can change between imports.

    Purpose: deployment assembly makes it from the ``task-import`` section.
    ``ItemScenarioStorage.prepare_scenario`` runs it when control loads a scenario.
    """

    manifest: Path
    tasks_root: Path

    def run(self, data: DataStore, owner: str, scenario: str) -> None:
        """Save each task of the manifest as a task item of ``owner`` that ``scenario`` uses in its split.

        The train tasks come first, then the eval tasks, each in name order.
        Raises ``TaskSplitError`` if the manifest cannot be read,
        ``TaskImportError`` if a task directory is missing or is not a Harbor
        task, and ``ItemConflictError`` if ``owner`` stores a task of the same name
        with other files.
        """
        manifest = read_split_manifest(self.manifest)
        splits: tuple[tuple[SplitName, tuple[str, ...]], ...] = (("train", manifest.train), ("eval", manifest.eval))
        for split, names in splits:
            directories = tuple(self.tasks_root / name for name in names)
            for directory in directories:
                try:
                    HarborTaskLoader(directory)
                except (ValueError, OSError) as exc:
                    raise TaskImportError(f"{directory} is not a Harbor task: {exc}") from exc
            data.create(owner, [NewItem(directory.name, directory, {"kind": "task"}) for directory in directories])
            if directories:
                data.update(owner, [directory.name for directory in directories], {"scenarios": {scenario: split}})
