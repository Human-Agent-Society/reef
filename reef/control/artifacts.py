"""Import, publish, and select artifacts under the scenario lock."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact
from reef.artifact.sources import SourceFiles
from reef.control.scenario.commit_artifacts import ComponentArtifact
from reef.control.workers.store_changes import ScenarioWork
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ScenarioDeletedError, ScenarioNotFoundError
from reef.core.snapshot import ItemIdentity
from reef.protocol.base import JsonValue


class ArtifactOperations:
    """Read and change a scenario's artifacts and queue copies on the deployment that owns its registry.

    Dispatcher builds this service for scenario routes, manager actions and artifact operations.
    Its work is the deployment's ScenarioWork. Its registry is always work.access.registry,
    so locks, commit notifications and copy requests belong to the same deployment.
    Imports leave serving and training unchanged until an explicit activation or training request.
    """

    def __init__(self, work: ScenarioWork) -> None:
        self.work = work
        self.registry = work.access.registry

    def list_artifacts(self, scenario: str) -> tuple[dict[str, Any], ...]:
        """Each component's artifacts of ``scenario``, newest first, with each component's active one marked."""
        with self.work.access.locked(scenario) as current:
            return current.artifact_catalog.artifacts()

    def serving_artifacts(self, scenario: str) -> tuple[tuple[dict[str, Any], ...], dict[str, JsonValue]] | None:
        """Read the artifact list and serving override under one scenario lock.

        Return None for an unknown or deleted scenario. Check registration before allocating a
        per-name lock. A deletion between the check and the locked read also counts as missing.
        A reader without a runtime reports the stored override. A runtime that refuses the
        settings serves with deployment defaults, so its override is empty.
        """
        if not self.registry.directory.has(scenario) or self.registry.was_deleted(scenario):
            return None
        try:
            with self.work.access.locked(scenario) as current:
                # Serving settings can change without a commit. A remote instance can also outlive
                # its registration until the deletion follower catches up.
                component = current.components.loaded_component
                config = self.registry.storage.read_settings(scenario).serving_config
                override = {} if component is None else config.component(component)
                if override and current.runtime is not None:
                    try:
                        current.effective_serving_config(config)
                    except ValueError:
                        override = {}
                listed = current.artifact_catalog.artifacts()
                if self.registry.was_deleted(scenario):
                    return None
                return listed, override
        except (ScenarioNotFoundError, ScenarioDeletedError):
            return None

    def train_from(self, scenario: str, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Start ``component``'s trainer of ``scenario`` from ``artifact_id``; what serves stays."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            selected = current.artifact_changes.train_from(artifact_id, component)
            # Samples can already be ready when the trainer gets its first start.
            self.work.local_workers.wake(current)
            return selected

    def import_target(self, scenario: str, component: str | None) -> str:
        """The component of ``scenario`` an import into ``component`` lands in; raise as ``import_artifact`` does.

        Raise ``ScenarioNotFoundError`` for an unknown scenario, and ``ValueError`` for an unknown component or one
        that takes no import. An unknown scenario is refused before its lock is made, so a request for any name adds
        none.
        """
        if not self.registry.directory.has(scenario):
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

        Nothing serves or trains it yet; see :meth:`ArtifactChanges.import_artifact`.
        """
        with self.registry.lock_for(scenario):
            imported = self.registry.require(scenario).artifact_changes.import_artifact(
                files, component, source=source, directory=directory, item=item
            )
        self.work.request_artifact_copy(scenario, artifact_ids=(imported.artifact_id,))
        return imported

    def publish_import(
        self,
        scenario: str,
        imported: Artifact,
        component: str,
        *,
        source: Mapping[str, str],
        parent_artifact_id: str,
    ) -> ComponentArtifact:
        """Publish ``imported``, files that were edited from ``component``'s artifact ``parent_artifact_id`` and that
        the caller checked and wrote to a local directory; see :meth:`ArtifactChanges.publish_import`."""
        with self.registry.lock_for(scenario):
            published = self.registry.require(scenario).artifact_changes.publish_import(
                imported, component, source=source, parent_artifact_id=parent_artifact_id
            )
        self.work.request_artifact_copy(scenario, artifact_ids=(published.artifact_id,))
        return published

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
        scenario's lock, and write what the scenario serves now; see :meth:`ArtifactChanges.sync_artifact`."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            published = current.artifact_changes.sync_artifact(
                artifact, component=component, expected_selection=expected_selection, metrics=metrics
            )
            self.registry.lifecycle.scenario_committed(current)
            return published

    def current_artifact(self, scenario: str) -> Artifact:
        current = self.registry.get_or_create(scenario)
        if current is None:
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        return Artifact(current.repository.require_current_artifact(), current.repository)
