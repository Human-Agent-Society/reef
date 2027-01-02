"""Publish, select and restore artifacts under the scenario's commit locks."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactError, ArtifactNotFoundError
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
            selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
            served = self.commits.snapshot_queries.served_beside(
                self.commits.commit_number, self.artifacts.component_names()
            ).get(selected.artifact_id)
            if served is not None:
                return selected
            self.artifacts.require_no_pending_commit("serve an artifact")
            self.require_serves_beside(selected)
            components = self.artifacts.binding.components
            current = Artifact(self.commits.repository.require_current_artifact(), self.commits.repository)
            target = self.artifacts.snapshot_with(current, selected, snapshot)
            record = self.append_operation_record(
                "serve",
                target.ref,
                component=None if components.single else selected.component,
                components=self.artifacts.recorded_components(target, target.ref.revision),
            )
            self.commits.advance_to(record)
            return selected

    def require_serves_beside(self, selected: ComponentArtifact) -> None:
        """Raise ``ReefError`` when the scenario cannot serve ``selected`` beside its active selection, for the
        reasons that :meth:`serve` names: no durable commit history, or a runtime that cannot answer for it."""
        if not self.commits.store.durable:
            raise ReefError(
                f"scenario {self.commits.name!r} keeps no durable commit history, so it serves its active selection alone"
            )
        loaded = self.artifacts.binding.components.loaded_component
        runtime = self.artifacts.binding.runtime
        # The calls use the artifact's own weights, or the active selection's weights for an artifact of another
        # component. The runtime must answer each call from the snapshot that the call names, or load the
        # artifact's weights beside the active ones.
        if loaded is None or runtime is None or runtime.serves_any_artifact:
            return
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
                with self.commits.publication_lock, component_trainer.trainer.starting_from(start):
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

    def listed_import(self, component: str | None, item: ItemIdentity | None) -> ComponentArtifact | None:
        """The artifact of ``item`` that ``component`` lists already, or None. ``component`` None is the scenario's
        one component. The caller holds the scenario's lock, so that a reload does not close the records meanwhile."""
        component, _ = self.artifacts.import_target(component)
        if item is None or item.artifact_id is None:
            return None
        with self.commits.publication_lock:
            return ComponentArtifact(component, item.artifact_id) if self.lists(component, item.artifact_id) else None

    def read_import(
        self, files: SourceFiles, component: str | None, *, directory: Path, item: ItemIdentity | None
    ) -> tuple[str, Artifact]:
        """The first step of an import (``ArtifactOperations.import_artifact``), without a lock of the scenario.

        Return the component that ``files`` go to, and the unpublished artifact that its layout checked and stored in
        the empty ``directory`` (``ArtifactLayout.stored``). ``component`` None is the scenario's one component."""
        component, layout = self.artifacts.import_target(component)
        return component, layout.stored(files, directory, artifact_id=None if item is None else item.artifact_id)

    def lists(self, component: str, artifact_id: str) -> bool:
        """Whether ``component`` lists the artifact ``artifact_id``. The caller holds the publication lock."""
        listed = self.commits.snapshot_queries.artifacts(self.commits.commit_number, self.artifacts.component_names())
        return any((row["artifact_id"], row["component"]) == (artifact_id, component) for row in listed)

    def check_import(self, imported: Artifact, component: str) -> Path:
        """The second step of an import, without a lock of the scenario: admit ``imported``, a local artifact that
        ``component``'s layout checked (``ScenarioComponents.validate``). Return the directory of its files."""
        if imported.local_path is None:
            raise ReefError(f"scenario {self.commits.name!r}: an import needs its local files")
        self.artifacts.binding.components.validate(imported.local_path, component)
        return imported.local_path

    def name_import(self, imported: Artifact) -> Artifact:
        """The third step of an import, under the scenario's lock: the artifact of the content that will hold the files
        of ``imported`` (``Artifact.content``), which has the ID of ``imported``.

        The name is noted (``TemporaryContents``), so the next control instance discards the content when this one ends
        before ``discard_import``. Raise ``CommitPendingError`` while a training result waits for its commit, so a
        refused import writes nothing; ``commit_import`` checks this again."""
        self.artifacts.require_no_pending_commit("import an artifact")
        name = f"staged:{imported.artifact_id}:{uuid.uuid4().hex}"
        self.commits.repository.temporary_contents.note(name)
        return Artifact(imported.ref, None, metadata=imported.storage_metadata, content=name)

    def store_import(self, stored: Artifact, directory: Path) -> None:
        """The fourth step of an import, without a lock of the scenario: store the files of ``directory`` as the content
        of ``stored``, which ``name_import`` returned. The content is for one ``commit_import``. The caller discards it
        afterwards, also when this call fails: a store that fails can still have made the content, as when the answer
        of a push is lost."""
        self.commits.repository.backend.contents.store(str(stored.content), directory)

    def discard_import(self, stored: Artifact) -> bool:
        """Discard the content of ``store_import``, without a lock of the scenario; a snapshot made of it keeps its
        files. Return whether the content is gone: a failure is logged. Then ``forget_import`` removes the note."""
        try:
            self.commits.repository.backend.contents.discard(str(stored.content))
        except (ArtifactError, OSError):
            logger.warning("scenario %s: could not discard the stored content %s", self.commits.name, stored.content)
            return False
        return True

    def forget_import(self, stored: Artifact) -> None:
        """Remove the note of ``name_import``, under the scenario's lock, after the discard of the content."""
        self.commits.repository.temporary_contents.forget(str(stored.content))

    def commit_import(
        self, stored: Artifact, component: str, *, source: Mapping[str, str], parent_artifact_id: str | None = None
    ) -> ComponentArtifact:
        """The last step of an import: publish ``stored``, whose files ``store_import`` stored, beside the
        chain, and append the ``"import"`` record (``ArtifactOperations.publish_import``). The snapshot takes the
        files by the name of the content, so none is read or sent while the locks are held.

        When ``component`` lists the ID of ``stored`` already, as after another import of the same item meanwhile,
        return that artifact and change nothing. Raise ``CommitPendingError`` while a training result waits for its
        commit."""
        components = self.artifacts.binding.components
        with self.commits.lock, self.commits.publication_lock:
            if self.lists(component, stored.artifact_id):
                return ComponentArtifact(component, stored.artifact_id)
            self.artifacts.require_no_pending_commit("import an artifact")
            staged = self.artifacts.stage_stored_publication(
                self.commits.commit_number + 1,
                stored,
                component,
                self.commits.repository.require_checkpoint_artifact(),
            )
            metadata = dict(staged.metadata)
            if not components.single:
                metadata[COMPONENTS_METADATA_KEY] = self.artifacts.snapshot_manifest(staged).to_dict()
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
        ``"sync"`` record lands with ``metrics`` first, then inference loads
        the snapshot, the active selection moves to it, and the component's
        trainer takes it as its training start (``Trainer.start_from``); a
        crash or failed store before the record leaves both the active
        selection and the training start unchanged. The chain tip and the
        activation rule stay.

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
            record: CommitRecord | None = None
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
                start = training_start(component_trainer, published, single=self.artifacts.binding.components.single)
                # Hold the trainer lock across record persistence and activation so reserve_job cannot interleave.
                with component_trainer.trainer.starting_from(start):
                    record = self.append_operation_record(
                        "sync",
                        published_ref,
                        component=None if self.artifacts.binding.components.single else component,
                        components=self.artifacts.recorded_components(published, published_ref.revision),
                        metrics=metrics,
                    )
                    self.commits.repository.activate(published_ref, expected=current_ref)
                    self.commits.advance_to(record)
            except Exception:
                if record is not None:
                    logger.exception(
                        "scenario %s: the change of the trainer to the training start of commit %d did not end",
                        self.commits.name,
                        record.commit_number,
                    )
                # A lost append acknowledgment can leave the record on file: its bytes must survive for the retry.
                elif not any(row.snapshot == staged.ref for row in self.commits.store.history()):
                    self.commits.repository.discard(staged)
                raise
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
        try:
            return self.commits.append(record)
        except OSError:
            if operation not in ("train_from", "sync"):
                raise
            # The write can land before the store notifies observers. Retry only that exact durable record.
            # The idempotent append delivers the notification and returns the original record.
            history = self.commits.store.history()
            if not history or not history[-1].same_fields(record, include_recorded_at=False):
                raise
            return self.commits.append(record)
