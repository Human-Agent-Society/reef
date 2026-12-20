"""Artifact lookup, component manifest checks, and snapshot metadata helpers for ``ScenarioCommitter``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from reef.artifact.artifact import Artifact, ArtifactNotFoundError, SnapshotRef
from reef.artifact.components import ArtifactLayout
from reef.artifact.snapshot_chain import ArtifactSnapshotChain, SnapshotNotRestorableError
from reef.control.scenario.binding import ScenarioBinding
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.core.components import COMPONENTS_METADATA_KEY, ComponentEntry, SnapshotComponents, validate_component_name
from reef.core.errors import CommitPendingError, ReefError
from reef.core.snapshot import RootSource
from reef.storage.scenario.commits import (
    SCENARIO_METADATA_KEY,
    CommitRecord,
    RecordProgress,
    active_record,
    scenario_metadata_for,
)
from reef.storage.scenario.store import ScenarioStore
from reef.train.types import PreparedCommit


@dataclass(frozen=True)
class ComponentArtifact:
    """The selected artifact of one component, returned by scenario operations.

    ``component`` is a valid component name; ``artifact_id`` is a nonempty
    immutable artifact identity. The service returns these values to callers
    without exposing the storage snapshot used to materialize their files.
    """

    component: str
    artifact_id: str

    def __post_init__(self) -> None:
        validate_component_name(self.component)
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id must be a nonempty string")


@dataclass(frozen=True)
class ArtifactHeadSync:
    """The result of synchronizing the backend head with committed scenario state.

    ``state`` is synchronized, pending, or conflict. ``error`` is None on
    success, otherwise failure text. The committer produces this status;
    the service exposes it without leaking a storage locator.
    """

    state: Literal["synchronized", "pending", "conflict"]
    error: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ("synchronized", "pending", "conflict"):
            raise ValueError("unknown snapshot synchronization state")
        if self.state == "synchronized":
            if self.error is not None:
                raise ValueError("a synchronized snapshot has no error")
        elif not isinstance(self.error, str):
            raise ValueError("an unsynchronized snapshot requires error text")


class CommitterArtifactMixin:
    """Component resolution, artifact status, and snapshot metadata methods of ``ScenarioCommitter``."""

    name: str
    trainers: tuple[ComponentTrainer, ...]
    root_source: RootSource
    snapshot_queries: ScenarioSnapshots
    _binding: ScenarioBinding
    _artifacts: ArtifactSnapshotChain
    _commit_number: int
    _store: ScenarioStore

    def component_trainer(self, component: str | None) -> ComponentTrainer:
        """Return the component trainer of ``component``. ``None`` selects the first, for scenario-wide operations."""
        if component is None:
            return self.trainers[0]
        for component_trainer in self.trainers:
            if component_trainer.component == component:
                return component_trainer
        raise ReefError(f"scenario {self.name!r} has no trainer for component {component!r}")

    def trainer_for(self, component: str | None) -> Trainer:
        return self.component_trainer(component).trainer

    def component_on_record(self, component: str | None) -> str | None:
        """The trainer a record or receipt names: ``component`` with several, none with one.

        A scenario of one trainer writes its commit records, snapshot metadata,
        consumption receipts and tracking as it did before components, so
        every write path names no component for it.
        """
        return component if len(self.trainers) > 1 else None

    def own_record(self, record: CommitRecord, component: str | None) -> bool:
        """Whether ``component``'s trainer made the training record ``record``; one naming no trainer is the lone trainer's.

        ``component`` is the name on record (``component_on_record``). An
        activation or a new training start is no trainer's own record: it
        carries no trainer state.
        """
        return record.operation == "training" and record.component == component

    def starts_trainer(self, record: CommitRecord, component: str) -> bool:
        """Whether ``record`` sets the training start of ``component``'s trainer.

        It does when it ``sets_training_start`` and names that trainer: a
        training or ``"train_from"`` record names it as
        ``component_on_record`` does, and a ``"sync"`` record names
        ``component`` or, in a scenario of one component, no component.
        """
        if not record.sets_training_start:
            return False
        if record.operation == "sync":
            return record.component in (None, component)
        return record.component == self.component_on_record(component)

    def artifact_status(self) -> dict[str, dict[str, str | None]]:
        """Each component's active artifact and training start, by ``artifact_id``; ``None`` where none is known.

        The active artifact is the component's artifact in the active
        selection. A trainer's training start is the artifact of its newest
        record that sets it (``starts_trainer``): a ``"train_from"`` or
        ``"sync"`` record, or the newest artifact it made, and the creation's
        artifact before any of them. A component whose
        artifact the records do not name, or that no trainer trains, reads
        ``None``.
        """
        names = self.component_names()
        queries = self.snapshot_queries
        records = queries.records()
        creation = queries.creation_artifact.revision

        def bound(revision: str, name: str) -> str | None:
            """The ``artifact_id`` of ``name`` in the snapshot ``revision``, as the records name it."""
            return queries.bound_artifact_ids(revision, names, self._commit_number).get(name)

        active = active_record(records)
        active_revision = creation if active is None else active.snapshot.revision
        recovered_active: Mapping[str, str] = {}
        if active is None and self._artifacts.current != queries.creation_artifact:
            repository = self._artifacts.repository
            recovered_active = repository.selection(self._artifacts.current, names).artifact_ids
        trainers = {component_trainer.component: component_trainer for component_trainer in self.trainers}
        status: dict[str, dict[str, str | None]] = {}
        for name in names:
            start: str | None = None
            if name in trainers:
                latest = next((record for record in reversed(records) if self.starts_trainer(record, name)), None)
                start = bound(creation if latest is None else latest.snapshot.revision, name)
            status[name] = {
                "active": recovered_active.get(name, bound(active_revision, name)),
                "training_start": start,
            }
        return status

    def last_record_for(self, component: str | None) -> CommitRecord | None:
        """The newest durable training commit made by ``component``'s trainer."""
        records = self._store.history() if self._store.durable else ()
        name = self.component_on_record(self.component_trainer(component).component)
        return next((record for record in reversed(records) if self.own_record(record, name)), None)

    def snapshot_manifest(self, artifact: Artifact) -> SnapshotComponents:
        """The manifest a snapshot carries: its own, or the one-component manifest a flat snapshot implies."""
        manifest = artifact.components
        if manifest is not None:
            return manifest
        components = self._binding.components
        if not components.single:
            raise ReefError(
                f"scenario {self.name!r} serves components {list(components.names)} but snapshot "
                f"{artifact.ref.revision!r} carries no component manifest"
            )
        name = components.names[0] if components.names else self.trainers[0].component
        return SnapshotComponents({name: ComponentEntry(artifact.artifact_id)})

    def require_components(self, artifact: Artifact) -> None:
        """Refuse a snapshot that does not bind every component this scenario serves.

        Reading such a snapshot as composed would hand the whole tree, or
        nothing, to each component; every snapshot a composed scenario
        registers or publishes carries a full manifest, so this is a
        misdirected repository, not a supported input.
        """
        components = self._binding.components
        if components.single:
            return
        manifest = self.snapshot_manifest(artifact)
        missing = [name for name in components.names if name not in manifest.entries]
        if missing:
            raise ReefError(
                f"scenario {self.name!r} serves components {list(components.names)} but snapshot "
                f"{artifact.ref.revision!r} binds {list(manifest.names)}"
            )

    def recorded_components(self, artifact: Artifact, revision: str) -> dict[str, str] | None:
        """The ``artifact_id`` of each component that ``artifact``, published as ``revision``, binds; ``None`` for a scenario of one component."""
        if self._binding.components.single:
            return None
        return self.snapshot_manifest(artifact).artifact_ids(revision)

    def import_target(self, component: str | None) -> tuple[str, ArtifactLayout]:
        """The component an import into ``component`` lands in, and the layout that checks its directory
        (``ScenarioComponents.import_target``). Purpose: the import service calls it before it downloads anything."""
        return self._binding.components.import_target(component)

    def component_names(self) -> tuple[str, ...]:
        """The components whose artifacts this scenario names: the declared ones, or the lone trainer's when it serves none."""
        return self._binding.components.names or (self.trainers[0].component,)

    def require_no_pending_commit(self, action: str) -> None:
        """Raise ``CommitPendingError`` while any trainer's result waits for its commit. ``action`` names what
        waits."""
        if any(component_trainer.trainer.has_pending_commit for component_trainer in self.trainers):
            raise CommitPendingError(f"cannot {action} while a training result waits for its commit")

    def artifact_snapshot(self, artifact_id: str, component: str | None) -> tuple[str, SnapshotRef]:
        """The component that ``artifact_id`` names, and the ref of the durable snapshot that minted it.

        It reads the commit history alone and does not materialize the snapshot. ``component`` and ``artifact_id``
        are as for :meth:`resolve_artifact`, which raises the same errors, except for the check of the snapshot's
        components.
        """
        names = self.component_names()
        if component is None:
            if len(names) > 1:
                raise ValueError(f"scenario {self.name!r} has components {list(names)}: name the component")
            component = names[0]
        if component not in names:
            raise ValueError(f"scenario {self.name!r} has no component {component!r}")
        listed = self.snapshot_queries.artifacts(self._commit_number, names)
        row = next((row for row in listed if (row["artifact_id"], row["component"]) == (artifact_id, component)), None)
        if row is None:
            raise ArtifactNotFoundError(
                f"scenario {self.name!r} has no artifact {artifact_id!r} of component {component!r}"
            )
        found = self.snapshot_queries.find_snapshot(row["snapshot"].revision)
        if found is None or not found[1]:
            raise SnapshotNotRestorableError(f"scenario {self.name!r} artifact {artifact_id!r} has no durable bytes")
        return component, found[0]

    def resolve_artifact(self, artifact_id: str, component: str | None) -> tuple[ComponentArtifact, Artifact]:
        """The artifact ``artifact_id`` names as ``component``'s content, and the resolved snapshot that minted it.

        With one component, ``component`` may be ``None``. With several,
        ``component`` is required. ``artifact_id`` is an opaque identity from
        ``ScenarioSnapshots.artifacts``, independent of its storage revision. Raise
        ``ValueError`` for a missing or unknown component,
        ``ArtifactNotFoundError`` for an ``artifact_id`` the scenario does not
        list, and ``SnapshotNotRestorableError`` for a snapshot without durable
        bytes or without every component the scenario serves.
        """
        component, ref = self.artifact_snapshot(artifact_id, component)
        # The snapshot carries its metadata; a reader makes local the component that it reads.
        snapshot = self._artifacts.repository.snapshot(ref)
        try:
            self.require_components(snapshot)
        except ReefError as exc:
            raise SnapshotNotRestorableError(str(exc)) from exc
        return ComponentArtifact(component, artifact_id), snapshot

    def snapshot_metadata(
        self,
        artifact: Artifact,
        prepared: PreparedCommit,
        commit_number: int,
        *,
        component: str | None = None,
        active_artifact: SnapshotRef | None = None,
    ) -> dict[str, Any]:
        """The metadata a committed snapshot carries.

        It is the staged snapshot's own metadata (the publication's own for a
        flat snapshot), the manifest naming its components, and the scenario
        metadata of the commit ``prepared`` describes.
        """
        scenario_metadata = scenario_metadata_for(
            name=self.name,
            source=self.root_source,
            start_artifact=self._artifacts.start,
            commit_number=commit_number,
            algorithm_state=prepared.algorithm_state,
            record_progress=RecordProgress(
                high_water_sequence=prepared.high_water_sequence,
                high_water_offset=prepared.high_water_offset,
                consumed_ids=prepared.consumed_ids,
            ),
            metrics=prepared.metrics,
            training_job_id=prepared.training_job_id,
            train_from=prepared.train_from,
            isolated=prepared.isolated,
            component=self.component_on_record(component),
            active_artifact=active_artifact,
            active_selection=(
                None
                if active_artifact is None
                else self._artifacts.repository.selections.get(active_artifact.revision)
            ),
        )
        return {
            **dict(artifact.metadata),
            COMPONENTS_METADATA_KEY: self.snapshot_manifest(artifact).to_dict(),
            SCENARIO_METADATA_KEY: scenario_metadata,
        }
