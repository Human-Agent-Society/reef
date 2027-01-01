"""Artifact resolution and staging for scenario changes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.artifact.artifact import (
    Artifact,
    ArtifactConflictError,
    ArtifactNotFoundError,
    SnapshotNotRestorableError,
    training_starts_of,
    with_training_starts,
)
from reef.artifact.backend import StoredFiles
from reef.artifact.components import ArtifactLayout, ScenarioComponents
from reef.artifact.repository import Repository
from reef.control.scenario.binding import ScenarioBinding
from reef.control.scenario.commit_sequence import CommitSequence
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.control.trainers.trainer import ComponentTrainer
from reef.control.trainers.trainer_types import checkpoint_step, owns_record
from reef.core.artifact_selection import ArtifactSelection, validate_component_name
from reef.core.components import COMPONENTS_METADATA_KEY, RECORDS_COMPONENT, ComponentEntry, SnapshotComponents
from reef.core.errors import CommitPendingError
from reef.core.snapshot import SCENARIO_METADATA_KEY, SnapshotRef
from reef.core.trainer_stores import TrainerStores
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import (
    CommitHistoryError,
    CommitRecord,
    RecordProgress,
    active_record,
    scenario_metadata_for,
)
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import SavedArtifactPublication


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


def snapshot_manifest_of(
    name: str, components: ScenarioComponents, artifact: Artifact, *, fallback_component: str = RECORDS_COMPONENT
) -> SnapshotComponents:
    """The manifest a snapshot carries: its own, or the one-component manifest a flat snapshot implies."""
    manifest = artifact.components
    if manifest is not None:
        return manifest
    if not components.single:
        raise ReefError(
            f"scenario {name!r} serves components {list(components.names)} but snapshot "
            f"{artifact.ref.revision!r} carries no component manifest"
        )
    component = components.names[0] if components.names else fallback_component
    return SnapshotComponents({component: ComponentEntry(artifact.artifact_id)})


def require_snapshot_components(name: str, components: ScenarioComponents, artifact: Artifact) -> None:
    """Refuse a snapshot that does not bind every component ``name`` serves."""
    if components.single:
        return
    manifest = snapshot_manifest_of(name, components, artifact)
    missing = [component for component in components.names if component not in manifest.entries]
    if missing:
        raise ReefError(
            f"scenario {name!r} serves components {list(components.names)} but snapshot "
            f"{artifact.ref.revision!r} binds {list(manifest.names)}"
        )


def find_artifact_snapshot(
    name: str,
    queries: ScenarioSnapshots,
    commit_number: int,
    names: tuple[str, ...],
    artifact_id: str,
    component: str | None,
    *,
    records: tuple[CommitRecord, ...] | None = None,
) -> tuple[str, SnapshotRef]:
    """Return the resolved component and durable snapshot ref of ``artifact_id`` without materializing it."""
    if component is None:
        if len(names) > 1:
            raise ValueError(f"scenario {name!r} has components {list(names)}: name the component")
        component = names[0]
    if component not in names:
        raise ValueError(f"scenario {name!r} has no component {component!r}")
    history = queries.projection_records(commit_number) if records is None else records
    listed = queries.artifacts(commit_number, names, records=history)
    row = next((row for row in listed if (row["artifact_id"], row["component"]) == (artifact_id, component)), None)
    if row is None:
        raise ArtifactNotFoundError(f"scenario {name!r} has no artifact {artifact_id!r} of component {component!r}")
    found = queries.find_snapshot(row["snapshot"].revision, commit_number=commit_number, records=history)
    if found is None or not found[1]:
        raise SnapshotNotRestorableError(f"scenario {name!r} artifact {artifact_id!r} has no durable bytes")
    return component, found[0]


def resolve_snapshot_artifact(
    name: str,
    components: ScenarioComponents,
    repository: Repository,
    queries: ScenarioSnapshots,
    commit_number: int,
    names: tuple[str, ...],
    artifact_id: str,
    component: str | None,
    *,
    records: tuple[CommitRecord, ...] | None = None,
) -> tuple[ComponentArtifact, Artifact]:
    """Resolve ``artifact_id`` of ``component`` to its ``ComponentArtifact`` and snapshot metadata."""
    resolved_component, ref = find_artifact_snapshot(
        name, queries, commit_number, names, artifact_id, component, records=records
    )
    snapshot = repository.snapshot(ref)
    try:
        require_snapshot_components(name, components, snapshot)
    except ReefError as exc:
        raise SnapshotNotRestorableError(str(exc)) from exc
    return ComponentArtifact(resolved_component, artifact_id), snapshot


class CommitArtifacts:
    """Resolve artifacts and report training starts for the component trainers of one scenario.

    Binding defines the components of the nonempty trainer tuple. The commit sequence
    supplies the matching repository, source snapshots and current publication number. ``stores`` says which component
    owns the commits that name none; it is None in a scenario of one component.
    """

    def __init__(
        self,
        commits: CommitSequence,
        binding: ScenarioBinding,
        trainers: tuple[ComponentTrainer, ...],
        stores: TrainerStores | None = None,
    ) -> None:
        if not trainers:
            raise ValueError("a scenario commits through at least one trainer")
        self.commits = commits
        self.binding = binding
        self.trainers = trainers
        self.stores = stores

    def component_trainer(self, component: str | None) -> ComponentTrainer:
        """Return the component trainer of ``component``. ``None`` selects the first, for scenario-wide operations."""
        if component is None:
            return self.trainers[0]
        for component_trainer in self.trainers:
            if component_trainer.component == component:
                return component_trainer
        raise ReefError(f"scenario {self.commits.name!r} has no trainer for component {component!r}")

    def component_on_record(self, component: str | None) -> str | None:
        """The component that the training records, the snapshot metadata and the receipts of ``component``'s trainer
        name: the trainer's key (``ComponentTrainer.key``), or none for the key ``""``. ``None`` is the only trainer,
        and names none in a scenario of several."""
        if component is None and len(self.trainers) > 1:
            return None
        return self.component_trainer(component).key or None

    def owns(self, record: CommitRecord, component: str) -> bool:
        """Whether the training commit or the training start ``record`` belongs to ``component``'s trainer: in a
        scenario of several components, whether ``component`` is the record's (``owns_record``). In any other
        scenario, and for a trainer of no served component, a record without a component is the only trainer's."""
        return owns_record(record, component, self.binding.components.names, self.stores)

    def own_records(self, records: Sequence[CommitRecord], component: str) -> list[CommitRecord]:
        """The training records of the commit history ``records`` that ``component``'s trainer made, oldest first.

        An activation or a new training start is no trainer's own record: it
        carries no trainer state.
        """
        return [record for record in records if record.operation == "training" and self.owns(record, component)]

    def start_record(self, records: Sequence[CommitRecord], component: str) -> CommitRecord | None:
        """The newest record of the commit history ``records`` that set the training start of ``component``'s trainer
        (``CommitRecord.sets_training_start``), or None when none did."""
        return next(
            (record for record in reversed(records) if record.sets_training_start and self.owns(record, component)),
            None,
        )

    def artifact_status(self, records: tuple[CommitRecord, ...] | None = None) -> dict[str, dict[str, str | None]]:
        """Each component's active artifact and training start, by ``artifact_id``; ``None`` where none is known.
        ``records`` is the durable commit history when the caller has it; else it is read.

        The active artifact is the component's artifact in the active
        selection. A trainer's training start is the artifact of its newest
        record that sets it (``start_record``): a ``"train_from"`` or
        ``"sync"`` record, or the newest artifact it made, and the creation's
        artifact before any of them. A component whose
        artifact the records do not name, or that no trainer trains, reads
        ``None``.
        """
        names = self.component_names()
        queries = self.commits.snapshot_queries
        if records is None:
            records = queries.records()
        creation = queries.creation_artifact.revision

        def bound(revision: str, name: str) -> str | None:
            """The ``artifact_id`` of ``name`` in the snapshot ``revision``, as the records name it."""
            return queries.bound_artifact_ids(revision, names, self.commits.commit_number).get(name)

        active = active_record(records)
        active_revision = creation if active is None else active.snapshot.revision
        recovered_active: Mapping[str, str] = {}
        current = self.commits.repository.require_current_artifact()
        if active is None and current != queries.creation_artifact:
            recovered = self.commits.repository.selection(current, names).artifact_ids
            if queries.binds_empty_weights(recovered):
                recovered.pop("weights", None)
            recovered_active = recovered
        trainers = {component_trainer.component: component_trainer for component_trainer in self.trainers}
        status: dict[str, dict[str, str | None]] = {}
        for name in names:
            start: str | None = None
            if name in trainers:
                latest = self.start_record(records, name)
                start = bound(creation if latest is None else latest.snapshot.revision, name)
            status[name] = {
                "active": recovered_active.get(name, bound(active_revision, name)),
                "training_start": start,
            }
        return status

    def late_checkpoint_parent(self, component: str, job_id: str, step: int) -> str:
        """A late checkpoint branches from the greatest already published lower step, or the job's original start.

        Existing artifacts keep their recorded parent. Only the late branch needs to consult earlier commits.
        """
        records = self.commits.store.history()
        first: int | None = None
        previous: dict[int, CommitRecord] = {}
        for index, record in enumerate(records):
            if not record.trained_artifact or record.training_job_id != job_id or not self.owns(record, component):
                continue
            if first is None:
                first = index
            saved = checkpoint_step(record)
            if saved < step:
                previous[saved] = record
        if previous:
            parent = previous[max(previous)]
            bound = parent.artifact_ids or self.commits.snapshot_queries.bound_artifact_ids(
                parent.snapshot.revision, self.component_names(), self.commits.commit_number
            )
            artifact_id = bound.get(component)
        elif first is not None:
            # A prior job may have made this start. Its snapshot is no longer the active selection.
            start = self.start_record(records[:first], component)
            if start is not None and start.artifact_ids is not None:
                artifact_id = start.artifact_ids.get(component)
            else:
                artifact_id = self.artifact_status(records[:first])[component]["training_start"]
        else:
            artifact_id = None
        if artifact_id is None:
            raise CommitHistoryError(f"cannot find training parent of late checkpoint {job_id}:{step}")
        return artifact_id

    def was_active(self, artifact_id: str, component: str, commit_number: int, last: int | None = None) -> bool:
        """Whether ``artifact_id`` was the active artifact of ``component`` right after the commit ``commit_number`` or
        after a later one, as the commit history tells. ``last`` is the last commit that counts, None for each one of
        the history. False when the store keeps no history: nothing proves it then,
        and an empty history does not say that the creation artifact is active."""
        if not self.commits.store.durable:
            return False
        queries = self.commits.snapshot_queries
        records = [record for record in queries.records() if last is None or record.commit_number <= last]
        before = active_record([record for record in records if record.commit_number <= commit_number])
        revisions = [queries.creation_artifact.revision if before is None else before.snapshot.revision]
        revisions += [r.snapshot.revision for r in records if r.commit_number > commit_number and r.activates]
        names = self.component_names()
        return any(
            queries.bound_artifact_ids(revision, names, self.commits.commit_number).get(component) == artifact_id
            for revision in revisions
        )

    def snapshot_manifest(self, artifact: Artifact) -> SnapshotComponents:
        """The manifest a snapshot carries: its own, or the one-component manifest a flat snapshot implies."""
        return snapshot_manifest_of(
            self.commits.name,
            self.binding.components,
            artifact,
            fallback_component=self.trainers[0].component,
        )

    def require_components(self, artifact: Artifact) -> None:
        """Refuse a snapshot that does not bind every component this scenario serves.

        Reading such a snapshot as composed would hand the whole tree, or
        nothing, to each component; every snapshot a composed scenario
        registers or publishes carries a full manifest, so this is a
        misdirected repository, not a supported input.
        """
        require_snapshot_components(self.commits.name, self.binding.components, artifact)

    def recorded_components(self, artifact: Artifact, revision: str) -> dict[str, str] | None:
        """The ``artifact_id`` of each component that ``artifact``, published as ``revision``, binds; ``None`` for a scenario of one component."""
        if self.binding.components.single:
            return None
        return self.snapshot_manifest(artifact).artifact_ids(revision)

    def import_target(self, component: str | None) -> tuple[str, ArtifactLayout]:
        """The component an import into ``component`` lands in, and the layout that checks its directory
        (``ScenarioComponents.import_target``). Purpose: the import service calls it before it downloads anything."""
        return self.binding.components.import_target(component)

    def component_names(self) -> tuple[str, ...]:
        """The components whose artifacts this scenario names: the declared ones, or the lone trainer's when it serves none."""
        return self.binding.components.names or (self.trainers[0].component,)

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
        return find_artifact_snapshot(
            self.commits.name,
            self.commits.snapshot_queries,
            self.commits.commit_number,
            self.component_names(),
            artifact_id,
            component,
        )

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
        return resolve_snapshot_artifact(
            self.commits.name,
            self.binding.components,
            self.commits.repository,
            self.commits.snapshot_queries,
            self.commits.commit_number,
            self.component_names(),
            artifact_id,
            component,
        )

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
            name=self.commits.name,
            source=self.commits.snapshot_queries.root_source,
            start_artifact=self.commits.repository.start_artifact,
            commit_number=commit_number,
            algorithm_state=prepared.algorithm_state,
            record_progress=RecordProgress(
                high_water_sequence=0,
                high_water_offset=0,
                consumed_ids=prepared.consumed_ids,
            ),
            metrics=prepared.metrics,
            training_job_id=prepared.training_job_id,
            train_from=prepared.train_from,
            isolated=prepared.isolated,
            component=self.component_on_record(component),
            active_artifact=active_artifact,
            active_selection=(
                None if active_artifact is None else self.commits.repository.selections.get(active_artifact.revision)
            ),
        )
        return {
            **dict(artifact.metadata),
            COMPONENTS_METADATA_KEY: self.snapshot_manifest(artifact).to_dict(),
            SCENARIO_METADATA_KEY: scenario_metadata,
        }

    def snapshot_with(self, active: Artifact, selected: ComponentArtifact, snapshot: Artifact) -> Artifact:
        """A view of ``active`` with one existing artifact replaced; publish nothing. The view has no file until a
        reader asks (``Repository.select``). No check runs: each artifact was admitted when it was stored, and a
        snapshot of several components has no check of its own (``ScenarioComponents``)."""
        if self.binding.components.single:
            return snapshot
        repository = self.commits.repository
        artifact_ids = dict(repository.selection(active.ref, self.component_names()).components)
        artifact_ids[selected.component] = selected.artifact_id
        return repository.select(ArtifactSelection(artifact_ids))

    def training_start_snapshot(self, start: str, component: str) -> SnapshotRef:
        """Resolve the parent of a publication, including an inactive checkpoint retained in memory.

        Public projections expose only the creation and current selection without a durable store. A late step
        can still descend from an earlier checkpoint of this trainer in the same process.
        """
        if not self.commits.store.durable:
            for record in self.commits.store.history():
                if (
                    record.trained_artifact
                    and self.owns(record, component)
                    and (record.artifact_ids or {}).get(component) == start
                ):
                    return record.snapshot
        return self.artifact_snapshot(start, component)[1]

    def with_training_starts(
        self, publication: SavedArtifactPublication, train_from: str | None
    ) -> SavedArtifactPublication:
        """``publication``, whose artifact names its training starts (``training_starts_of``): ``train_from``, the
        start that its job named, or else its trainer's training start, then that start's own training starts
        (RFC #1263). An inference runtime serves a training artifact
        as the nearest of them that has a serving setting. A publication without a start stays as it is.
        """
        component = publication.component
        if component is None:
            return publication
        # A component that the scenario does not serve has no start; ``stage_publication`` refuses it.
        start = train_from or self.artifact_status().get(component, {}).get("training_start")
        if start is None:
            return publication
        # The start's own metadata names its starts; its files stay in the artifact store.
        ref = self.training_start_snapshot(start, component)
        metadata = self.commits.repository.snapshot_metadata(ref)
        if not self.binding.components.single:
            snapshot = Artifact(ref, None, metadata=metadata)
            try:
                self.require_components(snapshot)
            except ReefError as exc:
                raise SnapshotNotRestorableError(str(exc)) from exc
            metadata = self.snapshot_manifest(snapshot).entries[component].metadata
        starts = (start, *training_starts_of(Artifact(ref, None, metadata=metadata)))
        return SavedArtifactPublication(with_training_starts(publication.artifact, starts), component)

    def published_attempt(self, publication: SavedArtifactPublication, checkpoint: SnapshotRef) -> SnapshotRef | None:
        """The snapshot that an earlier attempt of ``publication`` stored, or None when no attempt stored one.

        A retry after a failed commit names the same artifact, so it publishes nothing new, and the artifact ID
        names exactly one snapshot. Raise ``ArtifactConflictError`` when that snapshot has another parent: then it is
        no attempt of this publication.
        """
        artifact_id = publication.artifact.artifact_id
        try:
            stored = self.commits.repository.backend.artifact_snapshot(artifact_id)
        except ArtifactNotFoundError:
            return None
        if stored.parent_revision != checkpoint.revision:
            raise ArtifactConflictError(f"artifact {artifact_id!r} is already in snapshot {stored.revision!r}")
        return stored

    def stage_publication(
        self, next_commit_number: int, publication: SavedArtifactPublication, checkpoint: SnapshotRef
    ) -> Artifact:
        """Stage the snapshot that the published component belongs to, with ``checkpoint`` as its parent.

        An artifact of stored content, which a training job's checkpoint is, is staged by name
        (``stage_stored_publication``). An artifact with local files, such as a person's synced tree, is admitted
        here (``ScenarioComponents.validate``) and staged from them:
        a flat scenario stages the artifact as published. A multi-component
        scenario binds the named component to the publication and carries
        every other component from the active selection
        (:meth:`stage_combination`), so a step changes one component and
        never brings back what an activation replaced.
        """
        components = self.binding.components
        component = publication.component
        if component is None:
            raise ReefError(f"scenario {self.commits.name!r}: a publication names the component it replaces")
        if components.names and component not in components.names:
            raise ReefError(f"scenario {self.commits.name!r} serves no component {component!r}")
        if publication.artifact.content is not None:
            return self.stage_stored_publication(next_commit_number, publication.artifact, component, checkpoint)
        local_path = publication.artifact.local_path
        if local_path is None:
            raise ReefError(f"scenario {self.commits.name!r}: a published component has stored content or local files")
        components.validate(local_path, component)
        if components.single:
            return self.commits.repository.stage(next_commit_number, publication.artifact, parent=checkpoint)
        return self.stage_combination(next_commit_number, component, publication.artifact)

    def stage_stored_publication(
        self, next_commit_number: int, content: Artifact, component: str, checkpoint: SnapshotRef
    ) -> Artifact:
        """Stage the snapshot of ``content``, an artifact of stored content, by name: this process reads no file.

        A flat scenario stages the content as the snapshot. A scenario of several components binds ``component``
        to the content (``stage_stored_combination``). No check runs here: the training service admitted the
        checkpoint before it stored it (``reef.train.service.worker.TrainingJobWorker``).
        """
        if self.binding.components.single:
            return self.commits.repository.stage(next_commit_number, content, parent=checkpoint)
        return self.stage_stored_combination(next_commit_number, content, component)

    def stage_stored_combination(
        self, next_commit_number: int, content: Artifact, component: str, *, owned: bool = False
    ) -> Artifact:
        """Stage, on the chain tip as its parent, the snapshot of a scenario of several components that binds
        ``component`` to the stored content of ``content`` and every other component as the active selection binds
        it.

        The other components are named by their artifact IDs, with each artifact's own metadata, so this process
        fetches none of their files; the backend composes the snapshot (``RepositoryBackend.publish_stored``).
        Each component was admitted alone, and the snapshot has no check of its own. With ``owned``, the content
        belongs to the staged snapshot and is discarded with it.
        """
        components = self.binding.components
        repository = self.commits.repository
        active = repository.selection(repository.require_current_artifact(), components.names).artifact_ids
        entries: dict[str, ComponentEntry] = {}
        files: dict[str, StoredFiles] = {}
        for name in components.names:
            if name == component:
                own = {key: value for key, value in content.metadata.items() if key != COMPONENTS_METADATA_KEY}
                entries[name] = ComponentEntry(content.artifact_id, own)
                files[name] = StoredFiles(content=content.content)
            else:
                entries[name] = repository.stored_entry(active[name])
                files[name] = StoredFiles(artifact_id=active[name])
        return self.commits.repository.stage_stored(
            next_commit_number,
            files,
            {COMPONENTS_METADATA_KEY: SnapshotComponents(entries).to_dict()},
            parent=repository.require_checkpoint_artifact(),
            owned_content=content.content if owned else None,
        )

    def stage_combination(self, next_commit_number: int, component: str, content: Artifact) -> Artifact:
        """Stage the snapshot of a scenario of several components with ``component`` bound to ``content``, whose
        files this process holds in a local directory: an import, or a person's synced tree.

        The files are stored as content of the artifact store, and the snapshot is staged by name
        (``stage_stored_combination``), so the other components' files are not fetched to compose it. The content
        is discarded with the staged snapshot: when it is published, and when the staging fails.
        """
        if content.local_path is None:
            raise ReefError(f"scenario {self.commits.name!r}: a staged component needs its local files")
        name = f"staged:{content.artifact_id}"
        backend = self.commits.repository.backend
        backend.contents.store(name, content.local_path)
        try:
            stored = Artifact(content.ref, None, metadata=content.storage_metadata, content=name)
            return self.stage_stored_combination(next_commit_number, stored, component, owned=True)
        except BaseException:
            backend.contents.discard(name)
            raise

    def recorded_selection(self, ref: SnapshotRef) -> ArtifactSelection | None:
        """Record component identities for durable artifacts independently of storage snapshot identities."""
        if ref.local:
            return None
        return self.commits.repository.selection(ref, self.component_names())
