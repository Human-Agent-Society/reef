"""Commit snapshot resolution, registration checks, and trainer recovery state for ``ScenarioFactory``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactNotFoundError, artifact_components
from reef.artifact.backend import RepositoryBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository, selection_digest
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import SnapshotComponents
from reef.core.snapshot import SELECTION_VIEW_PREFIX, SnapshotRef
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import (
    UNLOCATED_SNAPSHOT,
    CommitHistoryError,
    CommitRecord,
    CommitSnapshots,
    active_snapshot,
)
from reef.storage.scenario.store import ScenarioStore


class RepositoryCommitSnapshots(CommitSnapshots):
    """Finds each record's snapshot from its selection and the backend's bindings of artifact IDs.

    Values: ``backend`` is the scenario's backend, and ``start`` is its root snapshot. Bindings never change, so one
    lookup per artifact ID is enough. The ``snapshot`` of a record without one is:

    - a step or import that made an artifact: the binding of the artifact that this record names first;
    - a training step that made none: the snapshot that was active then;
    - any other record of one component, or a new training start: the binding of its artifact;
    - any other record of several components: the local view of its selection.
    """

    def __init__(self, backend: RepositoryBackend, start: SnapshotRef) -> None:
        self.backend = backend
        self.start = start
        self.bindings: dict[str, SnapshotRef] = {}
        self.start_ids: frozenset[str] | None = None
        self.prefix_len = 0
        self.prefix_tail: CommitRecord | None = None
        self.prefix_seen: set[str] = set()
        self.prefix_active = start

    def binding(self, artifact_id: str) -> SnapshotRef:
        if artifact_id not in self.bindings:
            self.bindings[artifact_id] = self.backend.artifact_snapshot(artifact_id)
        return self.bindings[artifact_id]

    def made_artifact(self, record: CommitRecord, seen: set[str]) -> str:
        """The artifact that ``record`` made. A lone trainer of several components names no component."""
        artifact_ids = record.artifact_ids or {}
        if record.component is not None:
            return artifact_ids[record.component]
        if len(artifact_ids) == 1:
            return next(iter(artifact_ids.values()))
        if self.start_ids is None:
            start = Artifact(self.start, None, metadata=self.backend.snapshot_metadata(self.start))
            self.start_ids = frozenset(artifact_components(start))
        made = [id_ for id_ in artifact_ids.values() if id_ not in seen and id_ not in self.start_ids]
        if not made:
            raise CommitHistoryError(f"commit {record.commit_number} made an artifact, but names no new artifact ID")
        return made[0]

    def snapshot(self, record: CommitRecord, seen: set[str], active: SnapshotRef) -> SnapshotRef:
        selection = record.selection
        if selection is None:
            raise CommitHistoryError(f"commit {record.commit_number} has no selection")
        if record.checkpoint:
            return self.binding(self.made_artifact(record, seen))
        if record.operation == "training":
            return active
        if len(selection.artifact_ids) == 1:
            return self.binding(next(iter(selection.artifact_ids.values())))
        if record.operation == "train_from" and record.component is not None:
            return self.binding(selection.artifact_ids[record.component])
        return SnapshotRef(f"{SELECTION_VIEW_PREFIX}{selection_digest(selection)}", None)

    def locate(self, records: Sequence[CommitRecord]) -> tuple[CommitRecord, ...]:
        can_resume = (
            self.prefix_len > 0
            and len(records) >= self.prefix_len
            and records[self.prefix_len - 1] is self.prefix_tail
        )
        start_index = self.prefix_len if can_resume else 0
        tail = records[start_index:]
        wanted = {
            artifact_id
            for record in tail
            if record.snapshot == UNLOCATED_SNAPSHOT and (record.checkpoint or record.operation != "training")
            for artifact_id in (record.artifact_ids or {}).values()
            if artifact_id not in self.bindings
        }
        if wanted:
            self.bindings.update(self.backend.artifact_snapshots(wanted))
        if can_resume:
            seen = set(self.prefix_seen)
            active = self.prefix_active
            located = list(records[:start_index])
        else:
            seen = set()
            active = self.start
            located = []
        for record in tail:
            if record.snapshot == UNLOCATED_SNAPSHOT:
                try:
                    record = record.with_snapshot(self.snapshot(record, seen, active))
                except ArtifactNotFoundError as exc:
                    raise CommitHistoryError(f"commit {record.commit_number} names a missing artifact: {exc}") from exc
            seen.update((record.artifact_ids or {}).values())
            if record.activates:
                active = record.snapshot
            located.append(record)
        result = tuple(located)
        self.prefix_len = len(result)
        self.prefix_tail = result[-1] if result else None
        self.prefix_seen = seen
        self.prefix_active = active
        return result


def committed_records(store: ScenarioStore, head_record: CommitRecord | None) -> tuple[CommitRecord, ...]:
    """The commit history of ``store``: its durable log, else the recovered ``head_record`` alone, else none."""
    records = store.history()
    if not records and head_record is not None:
        # No durable log: the head adopted from checkpoint metadata is the
        # only commit there is.
        records = (head_record,)
    return records


def check_registered_components(
    name: str, components: ScenarioComponents, registered_components: SnapshotComponents | None
) -> None:
    """Refuse to reopen the scenario ``name`` when its registration's component manifest ``registered_components``
    does not match the components ``components`` that the deployment serves.

    A deployment of several components needs a manifest with exactly its components. A deployment of one
    component needs no manifest, or a manifest of one component. Raise ``ReefError`` for any other pair.
    """
    if components.single:
        if registered_components is not None and not registered_components.single:
            # A flat recipe would serve the composed root as its one tree, and its next step would publish a head
            # without the other components.
            raise ReefError(
                f"scenario {name!r} was registered with components {list(registered_components.names)}; "
                "a deployment that serves one component cannot reopen it"
            )
        return
    # A registration names the components that its snapshots bind. A registration of one component, or of none,
    # has snapshots with no component directories to carry forward: refuse it, and do not compose the whole flat
    # tree into every component.
    if registered_components is None:
        raise ReefError(
            f"scenario {name!r} was registered without a component manifest; a deployment serving components "
            f"{list(components.names)} needs a scenario registered with that layout"
        )
    missing = [component for component in components.names if component not in registered_components.entries]
    if missing:
        raise ReefError(
            f"scenario {name!r} was registered with components {list(registered_components.names)}; "
            f"the recipe also serves {missing}"
        )
    unserved = [component for component in registered_components.names if component not in components.names]
    if unserved:
        # A step carries forward the components that the recipe serves. A component that it does not serve would
        # be missing from every later snapshot, and the head would then refuse the recipe that registered it.
        raise ReefError(
            f"scenario {name!r} was registered with components {list(registered_components.names)}; "
            f"the recipe does not serve {unserved}"
        )


@dataclass(frozen=True)
class RecoveredTrainerState:
    """What one component's trainer recovers from its own commits: state and consumed rows.

    ``committed_ids`` holds the IDs that its commits named. ``consumed_ids`` holds those and the records that
    its stored samples consumed.
    """

    algorithm_state: Mapping[str, Any] | None
    consumed_ids: frozenset[str]
    committed_ids: frozenset[str]


def recovered_trainer_states(
    store: ScenarioStore, records: Sequence[CommitRecord], trainers: tuple[str, ...]
) -> dict[str, RecoveredTrainerState]:
    """What each trainer of the scenario recovers from its own commits in ``records`` (``committed_records``), by
    the component that the trainer binds (``trainers``: one name for each trainer).

    The only trainer of a recipe that is no composite owns every training commit, whichever component it binds and
    whether the commit names it or no component.
    Activations and new training starts carry no trainer state, so no
    trainer recovers from them. The records that a trainer's stored samples
    consumed (``TrainingState.consumed_record_ids``) count as consumed too, so a
    replay never makes their samples again.

    Rehydration must skip consumed rows: retention may keep a consumed row
    stored (audit-only retention is contract-legal), and pushing one again would
    train it twice. Consumption is permanent, so the union over the whole log
    is the exclusion set; with several trainers each keeps its own share, the rows
    of its own commits.
    """
    consumed_by_component: dict[str | None, set[str]] = {}
    for record in records:
        consumed_by_component.setdefault(record.component, set()).update(record.consumed_ids)
    alone = len(trainers) == 1
    states: dict[str, RecoveredTrainerState] = {}
    for component in trainers:
        own = tuple(
            record for record in records if record.operation == "training" and (alone or record.component == component)
        )
        last = own[-1] if own else None
        # The records that the trainer's stages consumed: its key is "" when it is alone.
        stored = store.training_state.consumed_record_ids("" if alone else component)
        committed = (
            frozenset().union(*consumed_by_component.values())
            if alone
            else frozenset(consumed_by_component.get(component, ()))
        )
        states[component] = RecoveredTrainerState(
            algorithm_state=None if last is None else last.algorithm_state,
            consumed_ids=stored | committed,
            committed_ids=committed,
        )
    return states


def recovered_repository(
    local_dir: Path | None,
    backend: RepositoryBackend,
    store: ScenarioStore,
    registration: Mapping[str, Any],
    records: tuple[CommitRecord, ...],
    *,
    start_artifact: SnapshotRef,
    checkpoint_head: SnapshotRef,
    served_at_head: SnapshotRef,
    checkpoint: CommitRecord | None,
) -> Repository:
    """The artifact repository of a recovered scenario, as its commit history ``records`` leaves it.

    ``registration`` is the scenario's registration metadata, and ``start_artifact`` its root snapshot.
    ``checkpoint_head`` is the backend's head, ``served_at_head`` the snapshot that served at it
    (``served_snapshot``), and ``checkpoint`` the commit that the head names (``parse_scenario_metadata``), or
    None.

    - The chain tip, the parent of the next publication, is the newest checkpoint. Publication stores the bytes
      before the commit record is durable, and the backend's head only follows the record. So a crash between
      the two leaves a durable log's newest checkpoint ahead of the backend's head: the log wins.
    - The active artifact is the newest activation in the log, else ``served_at_head``.
    - The repository knows the artifact selection of each recorded snapshot, and of the snapshot that served at
      the backend's head.

    The backend's head is then moved to the chain tip (``Repository.synchronize_checkpoint``), which raises
    the artifact errors of that move.
    """
    if store.durable:
        checkpoint_commit_number = 0 if checkpoint is None else checkpoint.commit_number
        checkpoints = [
            record
            for record in store.history()
            if record.trained_artifact and record.commit_number >= checkpoint_commit_number
        ]
        if checkpoints:
            checkpoint_head = checkpoints[-1].snapshot
    repository = Repository(
        backend,
        start_artifact,
        current_artifact=active_snapshot(records, served_at_head),
        checkpoint_artifact=checkpoint_head,
        local_dir=local_dir,
    )
    active_selection = registration.get("active_selection")
    if active_selection is not None:
        repository.remember_selection(served_at_head, ArtifactSelection.from_dict(active_selection))
    for record in records:
        if record.selection is not None:
            repository.remember_selection(record.snapshot, record.selection)
    repository.synchronize_checkpoint()
    return repository
