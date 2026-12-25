"""Publish, select and restore artifacts under the scenario's commit locks."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactNotFoundError
from reef.artifact.sources import SourceFiles
from reef.control.scenario.commit_artifacts import CommitArtifacts, ComponentArtifact
from reef.control.scenario.training_starts import training_start
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import COMPONENTS_METADATA_KEY
from reef.core.snapshot import ItemIdentity, SnapshotRef
from reef.core.work.inference import ServedBesideArtifact
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import CommitOperation, CommitRecord, active_record
from reef.train.types.results import SavedArtifactPublication

logger = logging.getLogger(__name__)


class ArtifactChanges:
    """Apply nontraining changes in the same sequence as training commits.

    The artifact resolver supplies one scenario's commit sequence. Each operation
    checks its preconditions under the operation lock and publishes under the publication
    lock. A completed change advances the sequence by exactly one record.
    """

    def __init__(self, artifacts: CommitArtifacts) -> None:
        self.artifacts = artifacts
        self.commits = artifacts.commits

    def activate(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Make ``artifact_id`` the active artifact of ``component``; return its component and ID.

        The selected artifact replaces only its component in the scenario's
        active selection. No artifact is published. The checkpoint and every
        training start stay. Inference loads the snapshot after the commit.
        The ``"activate"`` record lands at the next commit number, then the active selection moves.
        A crash before the record leaves the active selection that the log names. Activating the active artifact
        changes nothing. Raise as :meth:`CommitArtifacts.resolve_artifact` does, and
        ``CommitPendingError`` while a training result waits for its commit.
        """
        with self.commits.lock, self.commits.publication_lock:
            selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
            components = self.artifacts.binding.components
            current_ref = self.commits.repository.require_current_artifact()
            served = Artifact(current_ref, self.commits.repository)
            # The active selection is read from metadata: selecting fetches no file.
            active = self.commits.repository.selection(current_ref, self.artifacts.component_names())
            if active.components[selected.component] == selected.artifact_id:
                return selected
            self.artifacts.require_no_pending_commit("activate an artifact")
            target = self.artifacts.snapshot_with(served, selected, snapshot)
            record = self.append_operation_record(
                "activate",
                target.ref,
                component=None if components.single else selected.component,
                components=self.artifacts.recorded_components(target, target.ref.revision),
            )
            self.commits.repository.activate(target.ref, expected=current_ref)
            self.commits.advance_to(record)
            return selected

    def restore(self, commit_number: int) -> Mapping[str, str]:
        """Restore the complete active component mapping after ``commit_number`` without changing artifacts or training starts.

        Zero selects the scenario's creation. Other commit numbers require enough operation history to reconstruct their
        active selection. No check runs, as at an activation (``snapshot_with``). The new restore record lands
        before the active selection moves; recovery reads that record's complete selection.
        """
        with self.commits.lock, self.commits.publication_lock:
            if not isinstance(commit_number, int) or isinstance(commit_number, bool) or commit_number < 0:
                raise ValueError("restore commit number must be a non-negative integer")
            records = self.commits.snapshot_queries.records()
            if commit_number and not any(record.commit_number == commit_number for record in records):
                raise ValueError(f"scenario {self.commits.name!r} has no operation at commit {commit_number}")
            self.artifacts.require_no_pending_commit("restore a selection")
            preceding = tuple(record for record in records if record.commit_number <= commit_number)
            previous = active_record(preceding)
            if commit_number and previous is None and preceding[0].commit_number > 1:
                raise ValueError(f"cannot restore commit {commit_number}: earlier operation history is unavailable")
            ref = self.commits.snapshot_queries.creation_artifact if previous is None else previous.snapshot
            selection = (
                previous.selection
                if previous is not None and previous.selection is not None
                else self.commits.repository.selection(ref, self.artifacts.component_names())
            )
            if self.commits.snapshot_queries.binds_empty_weights(selection.components):
                raise ValueError("there are no weights to restore at this commit")
            current_ref = self.commits.repository.require_current_artifact()
            if (
                self.commits.repository.selection(current_ref, self.artifacts.component_names()).artifact_ids
                == selection.artifact_ids
            ):
                return selection.artifact_ids
            target = self.commits.repository.select(selection)
            record = self.append_operation_record(
                "restore", target.ref, component=None, components=selection.artifact_ids, selection=selection
            )
            self.commits.repository.activate(target.ref, expected=current_ref)
            self.commits.advance_to(record)
            return selection.artifact_ids

    def serve(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Serve ``artifact_id`` as ``component`` beside the active selection; return it with the snapshot that serves it.

        The snapshot that serves it is the active selection with the artifact in
        its component (:meth:`CommitArtifacts.snapshot_with`).
        Then the ``"serve"`` record lands at the next commit number. The active
        selection, the chain tip and every training start stay. Serving a
        served artifact changes nothing. An artifact of the active selection can
        be served too, so that it keeps serving after another activation.

        Raise as :meth:`CommitArtifacts.resolve_artifact` does, and ``CommitPendingError`` while a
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
        with self.commits.lock, self.commits.publication_lock:
            if not self.commits.store.durable:
                raise ReefError(
                    f"scenario {self.commits.name!r} keeps no durable commit history, so it serves its active selection alone"
                )
            selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
            served = self.commits.snapshot_queries.served_beside(
                self.commits.commit_number, self.artifacts.component_names()
            ).get(selected.artifact_id)
            if served is not None:
                return selected
            self.artifacts.require_no_pending_commit("serve an artifact")
            components = self.artifacts.binding.components
            current = Artifact(self.commits.repository.require_current_artifact(), self.commits.repository)
            loaded = components.loaded_component
            runtime = self.artifacts.binding.runtime
            # The calls use the artifact's own weights, or the active selection's weights for an artifact of another
            # component. The runtime must answer each call from the snapshot that the call names, or load the
            # artifact's weights beside the active ones.
            if loaded is not None and runtime is not None and not runtime.serves_any_artifact:
                if runtime.served_artifact_capacity == 1:
                    raise ReefError(
                        f"scenario {self.commits.name!r}'s runtime answers only from the snapshot it has loaded, so it "
                        f"cannot serve artifact {selected.artifact_id!r} beside the active selection"
                    )
                if selected.component != loaded:
                    raise ReefError(
                        f"scenario {self.commits.name!r}'s runtime answers only from the artifacts of component "
                        f"{loaded!r} that it has loaded, so it cannot serve artifact {selected.artifact_id!r} of "
                        f"component {selected.component!r} beside the active selection"
                    )
            target = self.artifacts.snapshot_with(current, selected, snapshot)
            record = self.append_operation_record(
                "serve",
                target.ref,
                component=None if components.single else selected.component,
                components=self.artifacts.recorded_components(target, target.ref.revision),
            )
            self.commits.advance_to(record)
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
        with self.commits.lock, self.commits.publication_lock:
            served = self.commits.snapshot_queries.served_beside(
                self.commits.commit_number, self.artifacts.component_names()
            ).get(artifact_id)
            if served is None:
                raise ArtifactNotFoundError(
                    f"scenario {self.commits.name!r} does not serve artifact {artifact_id!r} beside its active selection"
                )
            self.artifacts.require_no_pending_commit("stop serving an artifact")
            if self.artifacts.binding.components.single:
                recorded_component, components = None, None
            else:
                recorded_component = served.component
                components = served.selection.artifact_ids
            view = self.commits.repository.select(served.selection)
            record = self.append_operation_record(
                "stop_serving",
                view.ref,
                component=recorded_component,
                components=components,
                selection=served.selection,
            )
            self.commits.advance_to(record)
            return served

    def train_from(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Set ``component``'s training start to ``artifact_id``; return the artifact.

        The trainer's running job that continues the start before is cancelled, and its next job that names no
        start begins from the artifact. The jobs with their own start keep running. The active selection does not
        change.
        ``component`` may be left out when the scenario has one component.
        The ``"train_from"`` record lands at the next commit number first, then the trainer takes the start. A
        call that stores no record changes nothing: the trainer keeps its start and its jobs. When the component
        does not cancel the running job, the trainer still takes the start, the job stays marked cancelled, and the
        call raises the component's error: the cancel of the scenario's jobs can stop the job again. When the
        trainer fails to take the start after the record, the call raises and the record stays: the same call
        again, or a restart before the trainer's next training commit, takes the start from the record. Raise as
        :meth:`CommitArtifacts.resolve_artifact` does, ``TrainingStartRefusedError`` when the
        trainer cannot start from the artifact, and ``CommitPendingError`` while
        a training result waits for its commit.
        """
        # The start can import weights for minutes: readers of the snapshots wait only for the record
        # and the trainer's change.
        with self.commits.lock:
            selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
            component_trainer = self.artifacts.component_trainer(selected.component)
            self.artifacts.require_no_pending_commit("set the training start")
            start = training_start(component_trainer, snapshot, single=self.artifacts.binding.components.single)
            # The record is stored before the trainer changes: the change cancels a running job, and a cancelled job
            # cannot run again when the store refuses the record. The trainer stays held from its check of a pending
            # result to its change, so no job result becomes pending in between. Its lock comes after the
            # publication lock, as in a training commit.
            record: CommitRecord | None = None
            try:
                with self.commits.publication_lock, component_trainer.trainer.data.starting_from(start):
                    record = self.append_operation_record(
                        "train_from",
                        snapshot.ref,
                        component=self.artifacts.component_on_record(component_trainer.component),
                    )
                    self.commits.advance_to(record)
            except Exception:
                if record is not None:
                    logger.exception(
                        "scenario %s: the change of the trainer to the training start of commit %d did not end",
                        self.commits.name,
                        record.commit_number,
                    )
                raise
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
            with self.commits.publication_lock:
                listed = self.commits.snapshot_queries.artifacts(
                    self.commits.commit_number, self.artifacts.component_names()
                )
            if any((row["artifact_id"], row["component"]) == (artifact_id, component) for row in listed):
                return ComponentArtifact(component, artifact_id)
        imported = layout.stored(files, directory, artifact_id=artifact_id)
        return self.publish_import(imported, component, source=source)

    def publish_import(
        self,
        imported: Artifact,
        component: str,
        *,
        source: Mapping[str, str],
        parent_artifact_id: str | None = None,
    ) -> ComponentArtifact:
        """Publish ``imported``, an unpublished artifact that ``component``'s layout checked, beside the chain; return
        it as ``component``'s artifact, with the ID that ``imported`` has.

        The snapshot, the ``"import"`` record and the errors are those of ``import_artifact``, which publishes with
        this method. ``source`` says where the files come from, ``{"uri", "version"}``. ``parent_artifact_id`` is the
        artifact of ``component`` that the files were edited from, or None for files from outside the scenario: the
        record keeps it, and the artifact list names it as the artifact's parent. The caller checks that the scenario
        lists the parent, and that it does not list the ID of ``imported``.
        """
        directory = imported.local_path
        if directory is None:
            raise ReefError(f"scenario {self.commits.name!r}: an import needs its local files")
        components = self.artifacts.binding.components
        with self.commits.lock, self.commits.publication_lock:
            self.artifacts.require_no_pending_commit("import an artifact")
            next_commit_number = self.commits.commit_number + 1
            components.validate(directory, component)
            if components.single:
                staged = self.commits.repository.stage(
                    next_commit_number, imported, parent=self.commits.repository.require_checkpoint_artifact()
                )
                metadata = dict(staged.metadata)
            else:
                staged = self.artifacts.stage_combination(next_commit_number, component, imported)
                metadata = {
                    **dict(staged.metadata),
                    COMPONENTS_METADATA_KEY: self.artifacts.snapshot_manifest(staged).to_dict(),
                }
            # Published beside the chain: the chain tip, the backend head and the active selection stay.
            published_ref = self.commits.repository.publish(
                staged,
                expected_parent=self.commits.repository.require_checkpoint_artifact(),
                metadata=metadata,
                advance_heads=False,
            )
            # The record needs the snapshot's metadata, not its files.
            published = self.commits.repository.snapshot(published_ref)
            record = self.append_operation_record(
                "import",
                published_ref,
                component=None if components.single else component,
                components=self.artifacts.recorded_components(published, published_ref.revision),
                metrics={
                    "source": dict(source),
                    **({} if parent_artifact_id is None else {"parent_artifact_id": parent_artifact_id}),
                },
            )
            self.commits.advance_to(record)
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
        with self.commits.lock, self.commits.publication_lock:
            if any(
                component_trainer.trainer.has_pending_commit or component_trainer.trainer.job_running
                for component_trainer in self.artifacts.trainers
            ):
                raise ArtifactConflictError(
                    f"scenario {self.commits.name!r} is running a step; sync again when it ends"
                )
            current_ref, checkpoint = (
                self.commits.repository.require_current_artifact(),
                self.commits.repository.require_checkpoint_artifact(),
            )
            current_selection = self.commits.repository.selection(current_ref, self.artifacts.component_names())
            if current_selection != expected_selection:
                raise ArtifactConflictError(
                    f"scenario {self.commits.name!r} changed its active artifacts during the sync; sync again"
                )
            component_trainer = self.artifacts.component_trainer(component)
            next_commit_number = self.commits.commit_number + 1
            staged = self.artifacts.stage_publication(
                next_commit_number, SavedArtifactPublication(artifact, component), checkpoint
            )
            try:
                # Published beside the chain: the chain tip and the backend head stay.
                published_ref = self.commits.repository.publish(
                    staged,
                    expected_parent=checkpoint,
                    metadata={
                        **dict(staged.metadata),
                        COMPONENTS_METADATA_KEY: self.artifacts.snapshot_manifest(staged).to_dict(),
                    },
                    advance_heads=False,
                )
                # The trainer reads its own component of the snapshot, and no other component's files.
                published = self.commits.repository.snapshot(published_ref)
                component_trainer.trainer.data.start_from(
                    training_start(component_trainer, published, single=self.artifacts.binding.components.single)
                )
                record = self.append_operation_record(
                    "sync",
                    published_ref,
                    component=None if self.artifacts.binding.components.single else component,
                    components=self.artifacts.recorded_components(published, published_ref.revision),
                    metrics=metrics,
                )
            except Exception:
                # A lost append acknowledgment can leave the record on file: its bytes must survive for the retry.
                if not any(row.snapshot == staged.ref for row in self.commits.store.history()):
                    self.commits.repository.discard(staged)
                raise
            self.commits.repository.activate(published_ref, expected=current_ref)
            self.commits.advance_to(record)
            return ComponentArtifact(
                component,
                self.artifacts.snapshot_manifest(published).artifact_id(component, published_ref.revision),
            )

    def append_operation_record(
        self,
        operation: CommitOperation,
        snapshot: SnapshotRef,
        *,
        component: str | None,
        components: Mapping[str, str] | None = None,
        metrics: Mapping[str, Any] | None = None,
        selection: ArtifactSelection | None = None,
    ) -> CommitRecord:
        """Append a record that carries no trainer state at the next commit number: an ``"activate"``, ``"train_from"``,
        ``"import"``, ``"sync"``, ``"serve"`` or ``"stop_serving"`` record.

        ``components`` is the manifest of a snapshot that an activation, an import, a sync or a serve published.
        ``component`` then names the component that it activated, imported, synced or served. ``metrics`` is an
        import's source or a sync's own metrics.
        """
        record = CommitRecord(
            scenario=self.commits.name,
            commit_number=self.commits.commit_number + 1,
            snapshot=snapshot,
            checkpoint=operation in ("import", "sync"),
            metrics=metrics,
            algorithm_state=None,
            high_water_sequence=0,
            high_water_offset=0,
            operation=operation,
            component=component,
            components=components,
            selection=selection or self.artifacts.recorded_selection(snapshot),
        )
        return self.commits.append(record)
