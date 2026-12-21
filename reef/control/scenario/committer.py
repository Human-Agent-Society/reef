"""Scenario committer coordinating training and artifact publication.

Artifact storage and head movement live in ``reef.artifact``; the durable
record values and checkpoint metadata formats live in ``commits``. This
module owns the scenario-specific ordering across trainer state, store
settlement, runtime activation, and artifact operations.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from threading import RLock
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactNotFoundError
from reef.artifact.repository import Repository
from reef.artifact.sources import SourceFiles
from reef.control.recipe.activation import ScenarioActivation
from reef.control.scenario.binding import ScenarioBinding
from reef.control.scenario.committer_artifacts import (
    ArtifactHeadSync,
    CommitterArtifacts,
    CommitterArtifactsHost,
    ComponentArtifact,
)
from reef.control.scenario.committer_commits import CommitterCommits, CommitterCommitsHost
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.control.trainers.trainer import ComponentTrainer
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import COMPONENTS_METADATA_KEY
from reef.core.snapshot import ItemIdentity, RootSource
from reef.core.work.inference import ServedBesideArtifact
from reef.observability.commits import CommitExperimentObserver
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import CommitRecord, active_record
from reef.storage.scenario.store import ScenarioStore
from reef.train.types import SavedArtifactPublication, TrainingCommit

logger = logging.getLogger(__name__)


class ScenarioCommitter(CommitterArtifactsHost, CommitterCommitsHost):
    """Order one scenario's commits, activations, new training starts, imports, syncs and retries; delegate snapshot
    queries.

    Values: ``name`` names the scenario, and its records and errors carry it. ``trainers`` is the non-empty tuple
    of the scenario's component trainers; the first one serves scenario-wide operations (``component_trainer``).
    ``commit_number`` is the non-negative number of the last recorded operation, 0 before any. The constructor
    refuses an empty tuple and a negative commit number.

    Purpose: the scenario runs each change through its committer, which keeps the changes in one order. An
    operation that changes the scenario holds ``lock`` and then the publication lock. It appends one record at
    ``commit_number`` + 1, and the store refuses a record whose expected commit number is stale
    (``ScenarioStore.append_commit``). It then changes the published state when the operation does, and advances
    ``commit_number`` to the record's number (``advance_to``). Readers (``snapshot_queries``) take only the
    publication lock, so they see the state before or after an operation. ``commit_status`` reads the commit
    number and the last training outcome without a lock.
    """

    def __init__(
        self,
        *,
        name: str,
        binding: ScenarioBinding,
        repository: Repository,
        trainers: tuple[ComponentTrainer, ...],
        root_source: RootSource,
        commit_number: int = 0,
        store: ScenarioStore,
        recovered_head_record: CommitRecord | None = None,
        experiment_observer: CommitExperimentObserver | None = None,
    ) -> None:
        if not isinstance(commit_number, int) or commit_number < 0:
            raise ValueError("commit_number must be non-negative")
        if not trainers:
            raise ValueError("a scenario commits through at least one trainer")
        #: The name of the scenario whose commits this committer orders; its errors name it.
        self.name = name
        self._binding = binding
        #: Decides whether a training step's artifact serves, through events. It starts with the binding's rule.
        self.activation = ScenarioActivation(binding.activation_rule)
        self._repository = repository
        #: Where the scenario's root snapshot came from; every snapshot that a training step makes records it.
        self.root_source = root_source
        self.trainers = trainers
        self._commit_number = commit_number
        self._store = store
        self.experiment_observer = experiment_observer
        self._lock = RLock()
        # A lone trainer's preparation holds the operation lock across proposer
        # calls and evaluation rollouts, neither of which changes committed
        # snapshots. With several trainers a preparation runs outside it; the
        # dispatcher still runs one step of the scenario at a time.
        # Readers share only the publication lock with commit and activation.
        # Writers must acquire the operation lock first; readers never take it.
        self._publication_lock = RLock()
        #: Read-only snapshot queries. They share the publication lock with commit and activation.
        self.snapshot_queries = ScenarioSnapshots(
            name=name,
            repository=repository,
            store=store,
            publication_lock=self._publication_lock,
            root_source=root_source,
        )
        records = (
            (() if recovered_head_record is None else (recovered_head_record,))
            if not store.durable
            else store.history()
        )
        self._latest_training_record = next(
            (record for record in reversed(records) if record.operation == "training"),
            None,
        )
        self._artifact_head_sync = ArtifactHeadSync("synchronized")
        self.artifacts = CommitterArtifacts(self)
        self.training = CommitterCommits(self, self.artifacts)
        self.record_commit_status()

    @property
    def lock(self) -> RLock:
        return self._lock

    @property
    def commit_number(self) -> int:
        return self._commit_number

    @property
    def commit_status(self) -> Mapping[str, Any]:
        """Current commit number and latest training outcome read without blocking."""
        commit_number, record, head_sync = self._commit_status
        return {
            "commit_number": commit_number,
            "artifact_head_sync": asdict(head_sync),
            "last_training_commit": (
                None
                if record is None
                else {
                    "commit_number": record.commit_number,
                    "recorded_at": record.recorded_at,
                    "metrics": None if record.metrics is None else deepcopy(record.metrics),
                }
            ),
        }

    def advance_to(self, commit_number: int) -> None:
        if commit_number != self._commit_number + 1:
            raise ValueError(f"commit number must advance from {self._commit_number} to {self._commit_number + 1}")
        self._commit_number = commit_number
        self.record_commit_status()

    def record_commit_status(self) -> None:
        """Copy the commit number, the latest training record and the head's sync state to ``commit_status``.

        ``commit_status`` reads the three values without a lock, so they change together, in one assignment."""
        self._commit_status = (self._commit_number, self._latest_training_record, self._artifact_head_sync)

    def commit(self, result: TrainingCommit, *, component: str | None = None) -> Mapping[str, object] | None:
        """Commit ``component``'s pending training result ``result`` as one record at the next commit number; return
        ``result.state``.

        The steps, under the operation lock:

        1. Ask the experiment tracker for the commit's correlation fields (``prepare_experiment``), unless the
           commit history holds the record already: then this call retries after a lost acknowledgment.
        2. The trainer prepares the commit (``Trainer.prepare_commit``). The recipe's activation decides whether
           the step's artifact serves (``activates``).
        3. A record that an earlier attempt left settles again (``recorded_retry``, ``finish_recorded_retry``).
        4. Else, a durable store first moves the backend's head to the chain tip (``synchronize_checkpoint``).
           A step without an artifact records the active snapshot. A step with an artifact publishes and records
           it (``commit_saved_artifact``). ``finish_commit`` then completes the commit.

        The trainers of one scenario run one step at a time, so no other trainer's commit lands while this step
        runs. The head is the snapshot that the step was prepared against. Raise ``ScenarioStoreConflictError``
        when the record on file at the next commit number is not this commit's.
        """
        with self._lock:
            with self._publication_lock:
                component_trainer = self.artifacts.component_trainer(component)
                trainer, component = component_trainer.trainer, component_trainer.component
                next_commit_number = self._commit_number + 1
                # A commit that is in the commit history already is a retry after a lost acknowledgment.
                records = self._store.history()
                retrying = bool(records) and records[-1].commit_number == next_commit_number
            # The operation lock keeps the commit number and source stable while tracker
            # I/O runs; published artifact readers need only the publication lock.
            correlation_metrics = (
                None if retrying else self.training.prepare_experiment(trainer, next_commit_number, component, result)
            )
            with self._publication_lock:
                self.training.settle(trainer, component, result, next_commit_number, correlation_metrics)
                return result.state

    def activate(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Make ``artifact_id`` the active artifact of ``component``; return its component and ID.

        The selected artifact replaces only its component in the scenario's
        active selection. No artifact is published. The checkpoint and every
        training start stay. Inference loads the snapshot after the commit.
        The ``"activate"`` record lands at the next commit number, then the active selection moves.
        A crash before the record leaves the active selection that the log names. Activating the active artifact
        changes nothing. Raise as :meth:`CommitterArtifacts.resolve_artifact` does, and
        ``CommitPendingError`` while a training result waits for its commit.
        """
        with self._lock, self._publication_lock:
            selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
            components = self._binding.components
            current_ref = self._repository.require_current_artifact()
            served = Artifact(current_ref, self._repository)
            # The active selection is read from metadata: selecting fetches no file.
            active = self._repository.selection(current_ref, self.artifacts.component_names())
            if active.components[selected.component] == selected.artifact_id:
                return selected
            self.artifacts.require_no_pending_commit("activate an artifact")
            target = self.artifacts.snapshot_with(served, selected, snapshot)
            record = self.training.append_operation_record(
                "activate",
                target.ref,
                component=None if components.single else selected.component,
                components=self.artifacts.recorded_components(target, target.ref.revision),
            )
            self._repository.activate(target.ref, expected=current_ref)
            self.advance_to(record.commit_number)
            return selected

    def restore(self, commit_number: int) -> Mapping[str, str]:
        """Restore the complete active component mapping after ``commit_number`` without changing artifacts or training starts.

        Zero selects the scenario's creation. Other commit numbers require enough operation history to reconstruct their
        active selection. No check runs, as at an activation (``snapshot_with``). The new restore record lands
        before the active selection moves; recovery reads that record's complete selection.
        """
        with self._lock, self._publication_lock:
            if not isinstance(commit_number, int) or isinstance(commit_number, bool) or commit_number < 0:
                raise ValueError("restore commit number must be a non-negative integer")
            records = self.snapshot_queries.records()
            if commit_number and not any(record.commit_number == commit_number for record in records):
                raise ValueError(f"scenario {self.name!r} has no operation at commit {commit_number}")
            self.artifacts.require_no_pending_commit("restore a selection")
            preceding = tuple(record for record in records if record.commit_number <= commit_number)
            previous = active_record(preceding)
            if commit_number and previous is None and preceding[0].commit_number > 1:
                raise ValueError(f"cannot restore commit {commit_number}: earlier operation history is unavailable")
            ref = self.snapshot_queries.creation_artifact if previous is None else previous.snapshot
            selection = (
                previous.selection
                if previous is not None and previous.selection is not None
                else self._repository.selection(ref, self.artifacts.component_names())
            )
            current_ref = self._repository.require_current_artifact()
            if (
                self._repository.selection(current_ref, self.artifacts.component_names()).artifact_ids
                == selection.artifact_ids
            ):
                return selection.artifact_ids
            target = self._repository.select(selection)
            record = self.training.append_operation_record(
                "restore", target.ref, component=None, components=selection.artifact_ids, selection=selection
            )
            self._repository.activate(target.ref, expected=current_ref)
            self.advance_to(record.commit_number)
            return selection.artifact_ids

    def serve(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Serve ``artifact_id`` as ``component`` beside the active selection; return it with the snapshot that serves it.

        The snapshot that serves it is the active selection with the artifact in
        its component (:meth:`CommitterArtifacts.snapshot_with`).
        Then the ``"serve"`` record lands at the next commit number. The active
        selection, the chain tip and every training start stay. Serving a
        served artifact changes nothing. An artifact of the active selection can
        be served too, so that it keeps serving after another activation.

        Raise as :meth:`CommitterArtifacts.resolve_artifact` does, and ``CommitPendingError`` while a
        training result waits for its commit. Raise ``ReefError`` when the
        scenario keeps no durable commit history. Raise it also when the
        scenario has a loaded component and its runtime cannot answer for the
        artifact beside the active selection. A runtime that answers each call
        from the artifact that the call names
        (``InferenceRuntime.serves_any_artifact``) serves every artifact. Any
        other runtime serves only an artifact of the loaded component, which it
        loads beside the active one, and only when it keeps more than one
        loaded at once (``InferenceRuntime.served_artifact_capacity`` is not 1).

        The call does not count the artifacts that serve already.
        ``ScenarioServing.set_served`` serves the new artifacts of a mapping before
        it stops the old ones, so it compares the count of the whole mapping
        with the capacity first. The runtime finds a free engine itself when
        the inference worker loads the artifact, and that load fails while
        every engine still holds another artifact.
        """
        with self._lock, self._publication_lock:
            if not self._store.durable:
                raise ReefError(
                    f"scenario {self.name!r} keeps no durable commit history, so it serves its active selection alone"
                )
            selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
            served = self.snapshot_queries.served_beside(self._commit_number, self.artifacts.component_names()).get(
                selected.artifact_id
            )
            if served is not None:
                return selected
            self.artifacts.require_no_pending_commit("serve an artifact")
            components = self._binding.components
            current = Artifact(self._repository.require_current_artifact(), self._repository)
            loaded = components.loaded_component
            runtime = self._binding.runtime
            # The calls use the artifact's own weights, or the active selection's weights for an artifact of another
            # component. The runtime must answer each call from the snapshot that the call names, or load the
            # artifact's weights beside the active ones.
            if loaded is not None and runtime is not None and not runtime.serves_any_artifact:
                if runtime.served_artifact_capacity == 1:
                    raise ReefError(
                        f"scenario {self.name!r}'s runtime answers only from the snapshot it has loaded, so it "
                        f"cannot serve artifact {selected.artifact_id!r} beside the active selection"
                    )
                if selected.component != loaded:
                    raise ReefError(
                        f"scenario {self.name!r}'s runtime answers only from the artifacts of component "
                        f"{loaded!r} that it has loaded, so it cannot serve artifact {selected.artifact_id!r} of "
                        f"component {selected.component!r} beside the active selection"
                    )
            target = self.artifacts.snapshot_with(current, selected, snapshot)
            record = self.training.append_operation_record(
                "serve",
                target.ref,
                component=None if components.single else selected.component,
                components=self.artifacts.recorded_components(target, target.ref.revision),
            )
            self.advance_to(record.commit_number)
            return selected

    def stop_serving(self, artifact_id: str) -> ServedBesideArtifact:
        """Stop serving ``artifact_id`` beside the active selection; return it with the snapshot that served it.

        The ``"stop_serving"`` record names the snapshot, the component and the
        manifest of the ``"serve"`` record that it ends. The active selection
        stays, so an artifact that it binds still answers. Raise
        ``ArtifactNotFoundError`` when the scenario does not serve ``artifact_id``
        beside its active selection. Raise ``CommitPendingError`` while a training
        result waits for its commit.
        """
        with self._lock, self._publication_lock:
            served = self.snapshot_queries.served_beside(self._commit_number, self.artifacts.component_names()).get(
                artifact_id
            )
            if served is None:
                raise ArtifactNotFoundError(
                    f"scenario {self.name!r} does not serve artifact {artifact_id!r} beside its active selection"
                )
            self.artifacts.require_no_pending_commit("stop serving an artifact")
            if self._binding.components.single:
                recorded_component, components = None, None
            else:
                recorded_component = served.component
                components = served.selection.artifact_ids
            view = self._repository.select(served.selection)
            record = self.training.append_operation_record(
                "stop_serving",
                view.ref,
                component=recorded_component,
                components=components,
                selection=served.selection,
            )
            self.advance_to(record.commit_number)
            return served

    def train_from(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Set ``component``'s training start to ``artifact_id``; return the artifact.

        The trainer's running job that continues the start before is cancelled, and its next job that names no
        start begins from the artifact. The jobs with their own start keep running. The active selection does not
        change.
        ``component`` may be left out when the scenario has one component.
        The trainer takes the start first, then the ``"train_from"`` record
        lands at the next commit number; a restart before the trainer's next training
        commit takes the start again from that record. Raise as
        :meth:`CommitterArtifacts.resolve_artifact` does, ``TrainingStartRefusedError`` when the
        trainer cannot start from the artifact, and ``CommitPendingError`` while
        a training result waits for its commit.
        """
        # The start can import weights for minutes: readers of the snapshots wait only for the record.
        with self._lock:
            selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
            component_trainer = self.artifacts.component_trainer(selected.component)
            self.artifacts.require_no_pending_commit("set the training start")
            self.training.start_trainer(component_trainer, snapshot)
            with self._publication_lock:
                record = self.training.append_operation_record(
                    "train_from",
                    snapshot.ref,
                    component=self.artifacts.component_on_record(component_trainer.component),
                )
                self.advance_to(record.commit_number)
            return selected

    def import_artifact(
        self,
        files: SourceFiles,
        component: str | None,
        *,
        source: Mapping[str, str],
        directory: Path,
        item: ItemIdentity | None = None,
    ) -> ComponentArtifact:
        """Publish ``files``, which an import's URI names, as a new artifact of ``component``; return it.

        ``component`` may be left out when the scenario has one component.
        The component's layout (``ComponentSpec.layout``) checks ``files``
        and stores them in the empty ``directory``, outside the locks, since
        the check can ask a remote service (``ArtifactLayout.stored``). The
        component's admission checks (``ScenarioComponents.validate``) run on
        what this process stored there. The imported artifact receives an independent ID,
        including when its bytes match an existing artifact, unless
        the files are those of the artifact item ``item`` with an artifact ID (RFC #1218): the artifact
        keeps that ID, and when ``component`` lists that ID already, this call
        returns it and reads nothing. The snapshot binds the artifact as ``component`` and every other
        component as the active selection binds it; its parent is the chain tip,
        and it is published beside the chain. An ``"import"`` record lands at
        the next commit number with ``source``, the ``{"uri", "version"}`` that the
        files were read from (and the ``item`` of an artifact item's import), as its metrics. The active selection, the chain
        tip, every training start and the activation rule are left alone.
        Raise ``ValueError`` for an unknown component, a component that takes
        no import, or files that the layout or the admission check refuses;
        ``ArtifactSourceError`` when the copy fails; ``CommitPendingError`` while a
        training result waits for its commit. Nothing changes then.
        """
        component, layout = self.artifacts.import_target(component)
        artifact_id = None if item is None else item.artifact_id
        if artifact_id is not None:
            with self._publication_lock:
                listed = self.snapshot_queries.artifacts(self._commit_number, self.artifacts.component_names())
            if any((row["artifact_id"], row["component"]) == (artifact_id, component) for row in listed):
                return ComponentArtifact(component, artifact_id)
        components = self._binding.components
        imported = layout.stored(files, directory, artifact_id=artifact_id)
        with self._lock, self._publication_lock:
            self.artifacts.require_no_pending_commit("import an artifact")
            next_commit_number = self._commit_number + 1
            components.validate(directory, component)
            if components.single:
                staged = self._repository.stage(
                    next_commit_number, imported, parent=self._repository.require_checkpoint_artifact()
                )
                metadata = dict(staged.metadata)
            else:
                staged = self.artifacts.stage_combination(next_commit_number, component, imported)
                metadata = {
                    **dict(staged.metadata),
                    COMPONENTS_METADATA_KEY: self.artifacts.snapshot_manifest(staged).to_dict(),
                }
            # Published beside the chain: the chain tip, the backend head and the active selection stay.
            published_ref = self._repository.publish(
                staged,
                expected_parent=self._repository.require_checkpoint_artifact(),
                metadata=metadata,
                advance_heads=False,
            )
            # The record needs the snapshot's metadata, not its files.
            published = self._repository.snapshot(published_ref)
            record = self.training.append_operation_record(
                "import",
                published_ref,
                component=None if components.single else component,
                components=self.artifacts.recorded_components(published, published_ref.revision),
                metrics={"source": dict(source)},
            )
            self.advance_to(record.commit_number)
            return ComponentArtifact(
                component,
                self.artifacts.snapshot_manifest(published).artifact_id(component, published_ref.revision),
            )

    def sync_artifact(
        self, artifact: Artifact, *, component: str, expected_selection: ArtifactSelection, metrics: Mapping[str, Any]
    ) -> ComponentArtifact:
        """Publish ``artifact``, a person's merged tree of ``component``, as the active selection and its training start.

        The snapshot binds ``artifact`` as ``component`` and every other
        component as the active selection binds it. Its parent is the chain
        tip, and it is published beside the chain, as an import is. The
        component's admission checks run on the local tree first. The
        component's trainer then takes the snapshot as its training start (``Trainer.start_from``).
        The ``"sync"`` record lands with ``metrics``, and inference loads the snapshot after it. The active selection
        moves to it last; a crash before the record leaves the active selection
        that the log names. The chain tip and the activation rule stay.

        ``expected_selection`` names every active component artifact used for the merge. Raise ``ArtifactConflictError``, and change nothing, while
        a step holds job data or a training job runs (the step was prepared
        against the training start that the sync replaces) or when the active
        selection no longer equals ``expected_selection``. Raise ``ReefError`` when no trainer
        trains ``component``, the admission check's error when it refuses the
        tree, and ``TrainingStartRefusedError`` when the trainer cannot start from
        it.
        """
        with self._lock, self._publication_lock:
            if any(
                component_trainer.trainer.has_pending_commit or component_trainer.trainer.job_running
                for component_trainer in self.trainers
            ):
                raise ArtifactConflictError(f"scenario {self.name!r} is running a step; sync again when it ends")
            current_ref, checkpoint = (
                self._repository.require_current_artifact(),
                self._repository.require_checkpoint_artifact(),
            )
            current_selection = self._repository.selection(current_ref, self.artifacts.component_names())
            if current_selection != expected_selection:
                raise ArtifactConflictError(
                    f"scenario {self.name!r} changed its active artifacts during the sync; sync again"
                )
            component_trainer = self.artifacts.component_trainer(component)
            next_commit_number = self._commit_number + 1
            staged = self.artifacts.stage_publication(
                next_commit_number, SavedArtifactPublication(artifact, component), checkpoint
            )
            try:
                # Published beside the chain: the chain tip and the backend head stay.
                published_ref = self._repository.publish(
                    staged,
                    expected_parent=checkpoint,
                    metadata={
                        **dict(staged.metadata),
                        COMPONENTS_METADATA_KEY: self.artifacts.snapshot_manifest(staged).to_dict(),
                    },
                    advance_heads=False,
                )
                # The trainer reads its own component of the snapshot, and no other component's files.
                published = self._repository.snapshot(published_ref)
                self.training.start_trainer(component_trainer, published)
                record = self.training.append_operation_record(
                    "sync",
                    published_ref,
                    component=None if self._binding.components.single else component,
                    components=self.artifacts.recorded_components(published, published_ref.revision),
                    metrics=metrics,
                )
            except Exception:
                # A lost append acknowledgment can leave the record on file: its bytes must survive for the retry.
                if not any(row.snapshot == staged.ref for row in self._store.history()):
                    self._repository.discard(staged)
                raise
            self._repository.activate(published_ref, expected=current_ref)
            self.advance_to(record.commit_number)
            return ComponentArtifact(
                component,
                self.artifacts.snapshot_manifest(published).artifact_id(component, published_ref.revision),
            )

    def resume_training_starts(self) -> None:
        """After a restart, give each trainer its newest ``"train_from"`` or ``"sync"`` start that its training
        records do not hold.

        The trainer's next training commit records the start in its state;
        a restart before that commit recovers the state of the earlier
        commit, so the start is taken again here.
        """
        records = self._store.history() if self._store.durable else ()
        for component_trainer in self.trainers:
            last = self.artifacts.last_record_for(component_trainer.component)
            last_commit_number = 0 if last is None else last.commit_number
            start = next(
                (
                    record
                    for record in reversed(records)
                    if record.commit_number > last_commit_number
                    and record.operation in ("train_from", "sync")
                    and self.artifacts.starts_trainer(record, component_trainer.component)
                ),
                None,
            )
            if start is not None:
                self.training.start_trainer(component_trainer, self._repository.snapshot(start.snapshot))

    def training_start(self, component_trainer: ComponentTrainer, snapshot: Artifact) -> str:
        """The start of a job of ``component_trainer`` that trains from its component of ``snapshot``: the name of
        the snapshot, after the backend's facts checked the component (``Trainer.import_start``). Only the files
        that the check reads are made local (``Trainer.start_files``). The training service imports it when it
        takes the job. Raise ``TrainingStartRefusedError`` when the trainer cannot start from it."""
        trainer = component_trainer.trainer
        name = None if self._binding.components.single else component_trainer.component
        return trainer.data.import_start(snapshot.component_files(name, trainer.data.start_files))

    def request_start(self, artifact_id: str, component: str) -> str:
        """The start of a job of ``component``'s trainer that trains from ``artifact_id`` (``training_start``). Raise
        as :meth:`CommitterArtifacts.resolve_artifact` does, and ``TrainingStartRefusedError``."""
        selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
        return self.training_start(self.artifacts.component_trainer(selected.component), snapshot)


__all__ = ["ScenarioCommitter"]
