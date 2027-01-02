"""Commit snapshot resolution, registration checks, and trainer recovery state for ``ScenarioFactory``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactNotFoundError, artifact_components
from reef.artifact.backend import RepositoryBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository, selection_digest
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer_types import checkpoint_step, job_component, record_component
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import RECORDS_COMPONENT, WEIGHTS_COMPONENT, SnapshotComponents
from reef.core.snapshot import SELECTION_VIEW_PREFIX, SnapshotRef
from reef.core.trainer_stores import TrainerStores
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

    The prefix fields describe the result of the last ``locate`` that succeeded: ``prefix_len`` is its number of
    records, ``prefix_tail`` its last record, ``prefix_seen`` the artifact IDs that its records name, and
    ``prefix_active`` the snapshot that is active after them. Without records they are 0, None, the empty set and
    ``start``. ``locate`` continues after these records when its argument holds ``prefix_tail`` itself, the same object,
    at the place ``prefix_len - 1``. Otherwise it starts at the first record.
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
            # A flat deployment would serve the composed root as its one tree, and its next step would publish a head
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
            f"the deployment also serves {missing}"
        )
    unserved = [component for component in registered_components.names if component not in components.names]
    if unserved:
        # A step carries forward the components that the deployment serves. A component that it does not serve
        # would be missing from every later snapshot, and the head would then refuse the deployment that registered it.
        raise ReefError(
            f"scenario {name!r} was registered with components {list(registered_components.names)}; "
            f"the deployment does not serve {unserved}"
        )


@dataclass(frozen=True)
class RecoveredTrainerState:
    """What one component's trainer recovers from its own commits: state and consumed rows.

    ``consumed_ids`` holds the IDs that its commits named: requests, and ``sample:<id>`` for each sample.
    """

    algorithm_state: Mapping[str, Any] | None
    consumed_ids: frozenset[str]


def decided_trainer_stores(
    records: Sequence[CommitRecord], trained: tuple[str, ...], *, unnamed_data: bool
) -> tuple[TrainerStores, bool]:
    """The ``TrainerStores`` of a scenario of several components that stored none, and whether they are certain.

    ``records`` is its commit history, and ``trained`` the components that its trainers train now. ``unnamed_data`` is
    whether a trainer with the key ``""`` left samples or consumed records (``SampleStore.holds_unnamed``). It counts
    only without a history that tells the owner (``told_owner``).

    - When the history tells the owner, it is that one. It keeps the key that its newest training commit used, or
      ``""`` without such a commit.
    - Otherwise, when a commit or ``unnamed_data`` has no component, the owner is unknown: the trainers of now do not
      tell which earlier trainer left it. The value is not certain, so control does not store it.
    - Otherwise nothing is unnamed, so no trainer can get the data of another one: the owner is the one component that
      the scenario trains, or ``weights``. Its key is ``""``, or the name when its commits name it.
      The value is certain when a trainer trains: a process without the training backends stores nothing.
    """
    owner = told_owner(records)
    certain = True
    if owner is None:
        if unnamed_data or any(
            record.component is None and record.operation in ("training", "train_from") for record in records
        ):
            return TrainerStores(None), False
        certain = bool(trained)
        owner = trained[0] if trained and WEIGHTS_COMPONENT not in trained else WEIGHTS_COMPONENT
    stores = TrainerStores(owner)
    for record in reversed(records):
        if record.operation == "training" and record_component(record, stores) == owner:
            return TrainerStores(owner, record.component or ""), certain
    return TrainerStores(owner), certain


def told_owner(records: Sequence[CommitRecord]) -> str | None:
    """The component of the newest unnamed commit of the history ``records`` that tells one, or None without such a
    commit: the backend of its job (``job_component``), or for a training start the component of the record that made
    the artifact."""
    for index in reversed(range(len(records))):
        if (component := unnamed_owner(records, index)) is not None:
            return component
    return None


def unnamed_owner(records: Sequence[CommitRecord], index: int) -> str | None:
    """The component that the unnamed record ``records[index]`` shows by itself, or None when it names a component or
    shows none."""
    record = records[index]
    if record.component is not None:
        return None
    if record.operation != "train_from":
        return job_component(record)
    for made in reversed(records[:index]):
        if made.made_artifact and made.artifact_ids == record.artifact_ids:
            return made.component or job_component(made)
    return None


def recovered_checkpoint_state(
    state: Mapping[str, Any] | None, records: Sequence[CommitRecord]
) -> Mapping[str, Any] | None:
    """Recover each positive legacy count once, from this trainer's own checkpoint commits.

    Missing, contradictory or duplicate checkpoint events cannot safely identify what remains to publish. Leave
    the committed job intact for repair. A current state and a zero count need no scan of history.
    """
    if not state or not (state.get("jobs") or state.get("job")):
        return state
    loop = JobLoopState.from_dict(state)
    pending = {job.job_id: set[int]() for job in loop.jobs if job.checkpoints_handled and not job.checkpoint_steps}
    if not pending:
        return state
    for record in records:
        job_id = record.training_job_id
        if job_id is None or job_id not in pending or not record.trained_artifact:
            continue
        step = checkpoint_step(record)
        if step in pending[job_id]:
            raise CommitHistoryError(f"duplicate checkpoint {job_id}:{step} during recovery")
        pending[job_id].add(step)
    jobs = []
    for job in loop.jobs:
        if job.job_id in pending:
            steps = pending[job.job_id]
            if len(steps) != job.checkpoints_handled:
                raise CommitHistoryError(
                    f"cannot recover checkpoint steps of job {job.job_id}: "
                    f"expected {job.checkpoints_handled}, found {len(steps)}"
                )
            job = replace(job, checkpoint_steps=tuple(sorted(steps)))
        jobs.append(job)
    return replace(loop, jobs=tuple(jobs)).to_dict()


def recovered_trainer_states(
    records: Sequence[CommitRecord],
    trained: Iterable[str],
    stores: TrainerStores | None,
) -> dict[str, RecoveredTrainerState]:
    """What each trainer of the scenario recovers from its own commits in ``records`` (``committed_records``), by
    the component that the trainer binds. ``trained`` holds the component of each trainer, and ``stores`` says which component owns the commits that name none.

    In a scenario of one component, where ``stores`` is None, the only trainer owns every training commit. In a
    scenario of several, a trainer continues the state of its own component's commits alone, also after another
    trainer trained the scenario (``record_component``). A trainer of no served component (``RECORDS_COMPONENT``)
    only reads the records, and takes the newest state.
    Activations and new training starts carry no trainer state, so no
    trainer recovers from them.

    A request in ``consumed_ids`` never trains again. Consumption is permanent, so the union over the whole log
    is the exclusion set. In a scenario of several components each trainer keeps
    its own share, the IDs of its own commits, also while it is the only trainer.
    """
    states: dict[str, RecoveredTrainerState] = {}
    for component in trained:
        own = [
            record
            for record in records
            if stores is None or component == RECORDS_COMPONENT or record_component(record, stores) == component
        ]
        # What a commit of an unknown trainer consumed counts for each trainer: no request may train twice.
        committed = frozenset(
            consumed
            for record in records
            if stores is None
            or component == RECORDS_COMPONENT
            or record_component(record, stores) in (None, component)
            for consumed in record.consumed_ids
        )
        last = next((record for record in reversed(own) if record.operation == "training"), None)
        states[component] = RecoveredTrainerState(
            algorithm_state=None if last is None else recovered_checkpoint_state(last.algorithm_state, own),
            consumed_ids=committed,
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
    repairs_head: bool,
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

    With ``repairs_head``, the backend's head is then moved to the chain tip (``Repository.synchronize_checkpoint``),
    which raises the artifact errors of that move. Only control moves it: control can be between a record and its
    own move, and a move of another process then fails one of the two.
    """
    backend_head = checkpoint_head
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
    repository.backend_head = backend_head
    active_selection = registration.get("active_selection")
    if active_selection is not None:
        repository.remember_selection(served_at_head, ArtifactSelection.from_dict(active_selection))
    for record in records:
        if record.selection is not None:
            repository.remember_selection(record.snapshot, record.selection)
    if repairs_head:
        repository.synchronize_checkpoint()
    return repository
