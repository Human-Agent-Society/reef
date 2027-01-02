"""Import, publish, and select artifacts under the scenario lock."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactError
from reef.artifact.sources import SourceFiles
from reef.control.scenario.commit_artifacts import ComponentArtifact
from reef.control.workers.store_changes import ScenarioWork
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ResourceConflictError, ScenarioDeletedError, ScenarioNotFoundError
from reef.core.snapshot import ItemIdentity
from reef.protocol.base import JsonValue

logger = logging.getLogger(__name__)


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
        item_owner: str | None = None,
    ) -> ComponentArtifact:
        """Publish ``files``, which an import's URI names, as a new artifact of ``component`` in ``scenario``, and
        return it. Nothing serves or trains it yet.

        ``component`` may be left out when the scenario has one component. The component's layout
        (``ComponentSpec.layout``) checks ``files`` and stores them in the empty ``directory``, while the scenario's
        lock is free. ``publish_import`` then publishes them with ``source``, the ``{"uri", "version"}`` that they were
        read from.

        The artifact receives an independent ID, also when its bytes match an existing artifact, unless the files are
        those of the artifact item ``item`` with an artifact ID (RFC #1218). The artifact keeps that ID then, and when
        ``component`` lists the ID already, this call returns the listed artifact and reads nothing. ``item_owner`` is
        the owner that the caller read the item from, given exactly with ``item``. When the scenario's owner is not
        ``item_owner``, under the scenario's lock before a listed artifact is returned or at the commit
        (``publish_import``), the call raises ``ResourceConflictError``.

        Raise ``ValueError`` for an unknown component, a component that takes no import, or files that the layout or
        the admission check refuses; ``ArtifactSourceError`` when the copy fails; and the errors of
        ``publish_import``. Nothing changes then.
        """
        if (item is None) != (item_owner is None):
            raise ValueError("an import of an item names the owner of the item, and only such an import does")
        with self.registry.lock_for(scenario):
            changes = self.registry.require(scenario).artifact_changes
            listed = changes.listed_import(component, item)
            if listed is not None:
                self.check_item_owner(scenario, item_owner)
        if listed is not None:
            self.work.request_artifact_copy(scenario, artifact_ids=(listed.artifact_id,))
            return listed
        component, local = changes.read_import(files, component, directory=directory, item=item)
        return self.publish_import(scenario, local, component, source=source, item_owner=item_owner)

    def publish_import(
        self,
        scenario: str,
        imported: Artifact,
        component: str,
        *,
        source: Mapping[str, str],
        parent_artifact_id: str | None = None,
        item_owner: str | None = None,
    ) -> ComponentArtifact:
        """Publish ``imported``, an unpublished local artifact that ``component``'s layout or the caller checked, in
        ``scenario``, and return it as ``component``'s artifact, with the ID that ``imported`` has.

        ``parent_artifact_id`` is the artifact of ``component`` that the files were edited from, or None for files
        from outside the scenario. The record keeps it, and the artifact list names it as the artifact's parent. The
        caller checks that the scenario lists it.

        The snapshot binds the artifact as ``component``, and every other component as the active selection binds it.
        Its parent is the chain tip, and it is published beside the chain. An ``"import"`` record lands at the next
        commit number with ``source``, ``{"uri", "version"}``, as its metrics. The active selection, the chain tip,
        every training start and the activation rule are left alone.

        The artifact store gets the files while this call does not hold the scenario's lock, so other calls of the
        scenario do not wait for them. A caller that holds the lock keeps it during the store: the recipe import
        (``reef.control.operations.recipe_artifacts.import_artifact``) does, so that its check of the import key and
        the publication are one step. The lock is then held for the refs of the snapshot and the record. The
        scenario can be reloaded meanwhile: its loaded instance then makes the commit. It can also be deleted: the
        call raises ``ScenarioNotFoundError``. Raise ``CommitPendingError`` when a training result waits for its
        commit after the files are stored.

        ``item_owner`` is the owner that the files came from, for files of an item, else None. When the scenario has
        another owner before the store or at the commit, raise ``ResourceConflictError``: the item does not belong to
        the scenario's owner. Before the store, nothing is written then.

        On each of these errors the call discards the content that it stored. When the discard fails, or the process
        ends before it, the next control instance that loads the scenario discards the content
        (``TemporaryContents.discard_abandoned``).
        """
        with self.registry.lock_for(scenario):
            changes = self.registry.require(scenario).artifact_changes
            # An owner change before the store refuses the import before it writes the former owner's files.
            self.check_item_owner(scenario, item_owner)
        directory = changes.check_import(imported, component)
        with self.registry.lock_for(scenario):
            stored = self.registry.require(scenario).artifact_changes.name_import(imported)
        try:
            try:
                changes.store_import(stored, directory)
                with self.registry.lock_for(scenario):
                    current = self.registry.require(scenario)
                    self.check_item_owner(scenario, item_owner)
                    published = current.artifact_changes.commit_import(
                        stored, component, source=source, parent_artifact_id=parent_artifact_id
                    )
            finally:
                if changes.discard_import(stored):
                    with self.registry.lock_for(scenario):
                        loaded = self.registry.get_optional(scenario)
                        if loaded is not None:
                            loaded.artifact_changes.forget_import(stored)
        except (ArtifactError, OSError, ScenarioNotFoundError, ScenarioDeletedError) as exc:
            # A delete can remove the local state of the artifact store under the store, which then fails.
            if self.discard_deleted_content(scenario):
                raise ScenarioNotFoundError(f"scenario {scenario!r} was deleted during the import") from exc
            raise
        self.work.request_artifact_copy(scenario, artifact_ids=(published.artifact_id,))
        return published

    def check_item_owner(self, scenario: str, item_owner: str | None) -> None:
        """Raise ``ResourceConflictError`` when ``item_owner``, the owner that an import read its item from, is not
        the owner of ``scenario``; None, for an import of no item, passes. The caller holds the scenario's lock, under
        which an owner changes (``DispatcherSettings.set_scenario_owner``)."""
        if item_owner is None:
            return
        owner = self.registry.storage.read_settings(scenario).owner or scenario
        if owner != item_owner:
            raise ResourceConflictError(
                f"scenario {scenario!r} changed its owner from {item_owner!r} during the import"
            )

    def discard_deleted_content(self, scenario: str) -> bool:
        """Return whether ``scenario`` is known to be deleted, and discard every stored content of a deleted one. A
        delete discards what it finds, so an import that stored files afterwards does it again. An error is logged,
        because the caller has its own error to raise."""
        is_deleted = False
        try:
            is_deleted = self.registry.was_deleted(scenario)
            if is_deleted:
                backends = self.registry.factory.backend_factory
                try:
                    backends.open_deleted(scenario).contents.discard_all()
                finally:
                    backends.forget_scenario(scenario)
        except (ArtifactError, OSError):
            logger.exception("scenario %r: could not clean up after an import that failed", scenario)
        return is_deleted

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
