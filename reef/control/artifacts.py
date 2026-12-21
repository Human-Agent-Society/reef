"""Import, publish, and select artifacts under the scenario lock."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact
from reef.artifact.sources import SourceFiles
from reef.control.scenario.committer_artifacts import ComponentArtifact
from reef.control.workers.store_changes import ScenarioWork
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ScenarioNotFoundError
from reef.core.snapshot import ItemIdentity


class ArtifactOperations:
    """Change a scenario's artifacts and queue copies on the deployment that owns its registry.

    Dispatcher builds this service for scenario routes, manager actions and artifact operations.
    Its work is the deployment's ScenarioWork. Its registry is always work.access.registry,
    so locks, commit notifications and copy requests belong to the same deployment.
    Imports leave serving and training unchanged until an explicit activation or training request.
    """

    def __init__(self, work: ScenarioWork) -> None:
        self.work = work
        self.registry = work.access.registry

    def train_from(self, scenario: str, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Start ``component``'s trainer of ``scenario`` from ``artifact_id``; what serves stays."""
        with self.registry.lock_for(scenario):
            return self.registry.require(scenario).committer.train_from(artifact_id, component)

    def import_target(self, scenario: str, component: str | None) -> str:
        """The component of ``scenario`` an import into ``component`` lands in; raise as ``import_artifact`` does.

        Raise ``ScenarioNotFoundError`` for an unknown scenario, and ``ValueError`` for an unknown component or one
        that takes no import. An unknown scenario is refused before its lock is made, so a request for any name adds
        none.
        """
        if not self.registry.has(scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        with self.registry.lock_for(scenario):
            return self.registry.require(scenario).import_target(component)

    def import_artifact(
        self,
        scenario: str,
        files: SourceFiles,
        component: str | None,
        *,
        source: Mapping[str, str],
        directory: Path,
        item: ItemIdentity | None = None,
    ) -> ComponentArtifact:
        """Publish ``files`` as an artifact of ``component`` in ``scenario``, stored in the empty ``directory``.

        Nothing serves or trains it yet; see :meth:`ScenarioCommitter.import_artifact`.
        """
        with self.registry.lock_for(scenario):
            imported = self.registry.require(scenario).committer.import_artifact(
                files, component, source=source, directory=directory, item=item
            )
        self.work.request_artifact_copy(scenario, artifact_ids=(imported.artifact_id,))
        return imported

    def sync_artifact(
        self,
        scenario: str,
        artifact: Artifact,
        *,
        component: str,
        expected_selection: ArtifactSelection,
        metrics: Mapping[str, Any],
    ) -> ComponentArtifact:
        """Make a person's merged ``component`` tree ``scenario``'s active selection and training start, under the
        scenario's lock, and write what the scenario serves now; see :meth:`ScenarioCommitter.sync_artifact`."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            published = current.committer.sync_artifact(
                artifact, component=component, expected_selection=expected_selection, metrics=metrics
            )
            self.registry.lifecycle.scenario_committed(current)
            return published

    def current_artifact(self, scenario: str) -> Artifact:
        current = self.registry.get_or_create(scenario)
        if current is None:
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        return Artifact(current.repository.require_current_artifact(), current.repository)
