"""Commit execution, retry settlement, and checkpoint synchronization mixin for ``ScenarioCommitter``.

Split out from ``reef.control.scenario.committer`` with zero back-references.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import suppress
from threading import RLock
from typing import Any

from reef.artifact.artifact import (
    Artifact,
    ArtifactConflictError,
    ArtifactError,
    ArtifactPublicationError,
    SnapshotRef,
)
from reef.artifact.snapshot_chain import ArtifactSnapshotChain
from reef.control.recipe.activation import ScenarioActivation
from reef.control.recipe.interface import Activate, ArtifactMade
from reef.control.scenario.committer_artifacts import ArtifactHeadSync
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.core.activation import MadeArtifact
from reef.core.artifact_selection import ArtifactSelection
from reef.observability.base import TrainingExperimentContext
from reef.observability.commits import CommitExperimentObserver
from reef.storage.scenario.commits import CommitOperation, CommitRecord, active_snapshot, to_json_value
from reef.storage.scenario.store import ScenarioStore, ScenarioStoreConflictError
from reef.train.types import NoArtifactPublication, PreparedCommit, SavedArtifactPublication, TrainingCommit

logger = logging.getLogger("reef.control.scenario.committer")


class _CommitterCommitsBase:
    """Typed attributes and hooks that ``ScenarioCommitter`` and ``CommitterArtifactMixin`` provide to
    ``CommitterCommitsMixin``."""

    name: str
    activation: ScenarioActivation
    experiment_observer: CommitExperimentObserver | None
    snapshot_queries: ScenarioSnapshots
    _lock: RLock
    _publication_lock: RLock
    _store: ScenarioStore
    _artifacts: ArtifactSnapshotChain
    _commit_number: int
    _latest_training_record: CommitRecord | None
    _artifact_head_sync: ArtifactHeadSync

    def component_trainer(self, component: str | None) -> ComponentTrainer:
        raise NotImplementedError

    def component_on_record(self, component: str | None) -> str | None:
        raise NotImplementedError

    def own_record(self, record: CommitRecord, component: str | None) -> bool:
        raise NotImplementedError

    def with_training_starts(
        self, publication: SavedArtifactPublication, train_from: str | None
    ) -> SavedArtifactPublication:
        raise NotImplementedError

    def stage_publication(
        self, next_commit_number: int, publication: SavedArtifactPublication, checkpoint: SnapshotRef
    ) -> Artifact:
        raise NotImplementedError

    def published_attempt(self, publication: SavedArtifactPublication, checkpoint: SnapshotRef) -> SnapshotRef | None:
        raise NotImplementedError

    def snapshot_metadata(
        self,
        artifact: Artifact,
        prepared: PreparedCommit,
        commit_number: int,
        *,
        component: str | None,
        active_artifact: SnapshotRef | None,
    ) -> Mapping[str, object]:
        raise NotImplementedError

    def recorded_components(self, artifact: Artifact, revision: str) -> dict[str, str] | None:
        raise NotImplementedError

    def recorded_selection(self, ref: SnapshotRef) -> ArtifactSelection | None:
        raise NotImplementedError

    def training_start(self, component_trainer: ComponentTrainer, snapshot: Artifact) -> str:
        raise NotImplementedError

    def advance_to(self, commit_number: int) -> None:
        raise NotImplementedError

    def record_commit_status(self) -> None:
        raise NotImplementedError


class CommitterCommitsMixin(_CommitterCommitsBase):
    """Training commit execution, retry settlement, and commit record appends for ``ScenarioCommitter``."""

    def start_trainer(self, component_trainer: ComponentTrainer, snapshot: Artifact) -> None:
        """Start ``component_trainer`` from its component of ``snapshot``."""
        component_trainer.trainer.start_from(self.training_start(component_trainer, snapshot))

    def commit(self, result: TrainingCommit, *, component: str | None = None) -> Any:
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
                component_trainer = self.component_trainer(component)
                trainer, component = component_trainer.trainer, component_trainer.component
                next_commit_number = self._commit_number + 1
                # A commit that is in the commit history already is a retry after a lost acknowledgment.
                records = self._store.history()
                retrying = bool(records) and records[-1].commit_number == next_commit_number
            # The operation lock keeps the commit number and source stable while tracker
            # I/O runs; published artifact readers need only the publication lock.
            correlation_metrics = (
                None if retrying else self.prepare_experiment(trainer, next_commit_number, component, result)
            )
            with self._publication_lock:
                prepared = trainer.prepare_commit(result, correlation_metrics)
                # The recipe's activation decides whether the step's artifact serves. The training record keeps the
                # result. The artifact has no ID yet, so the event names the commit.
                activated = (
                    not prepared.isolated
                    and not isinstance(result.publication, NoArtifactPublication)
                    and self.activates(
                        ArtifactMade(
                            f"{self.name}:commit:{next_commit_number}", MadeArtifact(component, result.changed_kinds)
                        )
                    )
                )
                recorded = self.recorded_retry(prepared, next_commit_number, activated=activated, component=component)
                if recorded is not None:
                    self.finish_recorded_retry(recorded, prepared, trainer)
                    return result.state

                if self._store.durable:
                    self.synchronize_checkpoint()
                publication = result.publication
                if isinstance(publication, NoArtifactPublication):
                    record = self.append_training_record(
                        commit_number=next_commit_number,
                        snapshot=self._artifacts.current,
                        checkpoint=False,
                        prepared=prepared,
                        component=component,
                    )
                    self.finish_commit(
                        prepared,
                        record,
                        trainer,
                        expected=self._artifacts.current,
                        expected_checkpoint=self._artifacts.checkpoint,
                    )
                else:
                    self.commit_saved_artifact(publication, prepared, trainer, component, activated=activated)
                return result.state

    def prepare_experiment(
        self, trainer: Trainer, commit_number: int, component: str | None, result: TrainingCommit
    ) -> Mapping[str, Any] | None:
        """The experiment tracker's correlation fields for the commit of ``result``, or None without a tracker."""
        observer = self.experiment_observer
        if observer is None:
            return None
        job_loop = trainer.job_loop
        backend_config: dict[str, Any] | None = None
        if job_loop is not None:
            # A non-secret description of the jobs: their parameters, which control holds.
            parameters = trainer.pipeline.context.job_parameters
            backend_config = {"job_parameters": {kind: dict(values) for kind, values in parameters.items()}}
        backend_name = None if job_loop is None else job_loop.component.facts.name
        context = TrainingExperimentContext(
            scenario=self.name,
            recipe=observer.recipe,
            commit_number=commit_number,
            source_artifacts=observer.start_artifacts,
            run_segment=observer.run_segment,
            run_step=observer.run_step,
            backend=backend_name,
            backend_config=backend_config,
            component=self.component_on_record(component),
        )
        return observer.prepare(context, repository=None if result.artifact is None else self._artifacts.repository)

    def activates(self, made: ArtifactMade) -> bool:
        """Whether the recipe's activation answers ``made`` with ``Activate`` of its artifact. ``ValueError``: the
        answer names another artifact."""
        decision = self.activation.handle(made)
        if decision.artifact_id != made.artifact_id:
            raise ValueError(f"the activation answered {made.artifact_id!r} with {decision.artifact_id!r}")
        return isinstance(decision, Activate)

    def commit_saved_artifact(
        self,
        publication: SavedArtifactPublication,
        prepared: PreparedCommit,
        trainer: Trainer,
        component: str | None,
        *,
        activated: bool,
    ) -> None:
        """Publish and record a training artifact. When ``activated`` is true, select it for serving too.

        Every artifact that training makes becomes the chain tip, the parent of the next publication. Only an
        ``activated`` artifact becomes the active artifact. Any other artifact stays inactive until an activation.

        An artifact of stored content is published by name: the backend makes the snapshot of the files that it
        holds, and this process reads none of them. The content stays stored until the commit's record landed, so
        a retry after a failure, also after a restart, finds it; then it is discarded.
        """
        artifacts = self._artifacts
        next_commit_number = self._commit_number + 1
        checkpoint = artifacts.checkpoint
        head = artifacts.current
        durable = self._store.durable
        if publication.component is None:
            publication = SavedArtifactPublication(publication.artifact, component)
        publication = self.with_training_starts(publication, prepared.train_from)
        local_artifact = self.stage_publication(next_commit_number, publication, checkpoint)
        try:
            # The durable snapshot must exist before inference can take the committed selection.
            published_ref = self.published_attempt(publication, checkpoint) if durable else None
            if published_ref is None:
                published_ref = artifacts.publish(
                    local_artifact,
                    expected_parent=checkpoint,
                    metadata=self.snapshot_metadata(
                        local_artifact,
                        prepared,
                        next_commit_number,
                        component=component,
                        active_artifact=None if activated else head,
                    ),
                    advance_heads=not durable,
                    activate=False,
                )
            else:
                artifacts.discard(local_artifact)
            record = self.append_training_record(
                commit_number=next_commit_number,
                snapshot=published_ref,
                checkpoint=True,
                prepared=prepared,
                activated=activated,
                component=component,
                components=self.recorded_components(local_artifact, published_ref.revision),
            )
        except Exception:
            # A lost append acknowledgment can leave a committed local snapshot.
            # Its bytes must survive so retry can settle that exact record.
            if not any(row.snapshot == local_artifact.ref for row in self._store.history()):
                artifacts.discard(local_artifact)
            raise

        self.finish_commit(prepared, record, trainer, expected=head, expected_checkpoint=checkpoint)
        content = publication.artifact.content
        if content is not None:
            # The snapshot keeps the files. Content that stays is removed with its job's item
            # (``reef.train.service.worker.discard_ended_content``), so a failure here loses nothing.
            try:
                artifacts.repository.backend.contents.discard(content)
            except ArtifactError:
                logger.warning("scenario %s: could not discard the stored content %s", self.name, content)

    def synchronize_checkpoint(self) -> None:
        """Move the backend's head to the chain tip (``Repository.synchronize_checkpoint``), and keep the result in
        ``commit_status``: ``"synchronized"``, or ``"conflict"`` or ``"pending"`` with the error, which is raised
        again."""
        try:
            self._artifacts.repository.synchronize_checkpoint()
        except ArtifactConflictError as exc:
            self._artifact_head_sync = ArtifactHeadSync("conflict", str(exc))
            raise
        except ArtifactPublicationError as exc:
            self._artifact_head_sync = ArtifactHeadSync("pending", str(exc))
            raise
        else:
            self._artifact_head_sync = ArtifactHeadSync("synchronized")
        finally:
            self.record_commit_status()

    def finish_commit(
        self,
        prepared: PreparedCommit,
        record: CommitRecord,
        trainer: Trainer,
        *,
        expected: SnapshotRef,
        expected_checkpoint: SnapshotRef,
    ) -> None:
        """Complete the commit of ``record``, which is on file already; callers hold both commit locks.

        Move the heads, settle the trainer's ``prepared`` commit, then advance the commit number. ``expected`` and
        ``expected_checkpoint`` are the active snapshot and the chain tip before the commit. A failed completion
        retries the same record. A step that made no artifact records the active one and moves no head. A made
        artifact becomes the chain tip. It also becomes the active artifact when the record is ``activated``.
        """
        if record.trained_artifact:
            installed = self._artifacts.checkpoint != record.snapshot
            if installed:
                self._artifacts.install_checkpoint(
                    record.snapshot,
                    expected=expected,
                    expected_checkpoint=expected_checkpoint,
                    activate=record.activated,
                )
            if installed or self._store.durable:
                # The commit is on file. A failure to move the backend's head shows in commit_status, and the
                # caller does not repeat a step that succeeded. The next commit synchronizes first and raises.
                with suppress(ArtifactPublicationError, ArtifactConflictError):
                    self.synchronize_checkpoint()
            elif record.activated:
                # Publication moved the chain tip alone; the snapshot serves now that its record landed.
                self._artifacts.activate(record.snapshot, expected=expected)
        trainer.settle_commit(prepared)
        if not self._store.durable:
            self._artifact_head_sync = ArtifactHeadSync("synchronized")
        if record.operation == "training":
            self._latest_training_record = record
        self.advance_to(record.commit_number)

    def finish_recorded_retry(self, record: CommitRecord, prepared: PreparedCommit, trainer: Trainer) -> None:
        """Append ``record`` again, which an earlier attempt left on file, so that the store settles it; then
        complete the commit of its snapshot (``finish_commit``)."""
        record = self._store.append_commit(expected_commit_number=self._commit_number, commit=record)
        previous = active_snapshot(self._store.history()[:-1], self.snapshot_queries.creation_artifact)
        self.finish_commit(
            prepared, record, trainer, expected=previous, expected_checkpoint=self._artifacts.checkpoint
        )

    def recorded_retry(
        self,
        prepared: PreparedCommit,
        next_commit_number: int,
        *,
        activated: bool,
        component: str | None = None,
    ) -> CommitRecord | None:
        """The training record an earlier attempt of this commit left at ``next_commit_number``, or ``None`` when there is none."""
        records = self._store.history()
        if not records or records[-1].commit_number != next_commit_number:
            return None
        record = records[-1]
        if (
            record.activated != activated
            or not self.own_record(record, self.component_on_record(component))
            or not record_matches_prepared(record, prepared)
        ):
            raise ScenarioStoreConflictError(f"commit {next_commit_number} conflicts with the pending training commit")
        return record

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
            scenario=self.name,
            commit_number=self._commit_number + 1,
            snapshot=snapshot,
            checkpoint=operation in ("import", "sync"),
            metrics=metrics,
            algorithm_state=None,
            high_water_sequence=0,
            high_water_offset=0,
            operation=operation,
            component=component,
            components=components,
            selection=selection or self.recorded_selection(snapshot),
        )
        return self._store.append_commit(expected_commit_number=self._commit_number, commit=record)

    def append_training_record(
        self,
        *,
        commit_number: int,
        snapshot: SnapshotRef,
        checkpoint: bool,
        prepared: PreparedCommit,
        activated: bool = False,
        component: str | None = None,
        components: Mapping[str, str] | None = None,
    ) -> CommitRecord:
        """Append the training record of the trainer's ``prepared`` commit at ``commit_number``, the next commit
        number. ``snapshot`` is the published artifact when ``checkpoint`` is true, else the active snapshot."""
        record = CommitRecord(
            scenario=self.name,
            commit_number=commit_number,
            snapshot=snapshot,
            checkpoint=checkpoint,
            activated=activated,
            algorithm_state=prepared.algorithm_state,
            high_water_sequence=prepared.high_water_sequence,
            high_water_offset=prepared.high_water_offset,
            consumed_ids=prepared.consumed_ids,
            metrics=prepared.metrics,
            training_job_id=prepared.training_job_id,
            train_from=prepared.train_from if checkpoint else None,
            isolated=prepared.isolated,
            component=self.component_on_record(component),
            components=components,
            selection=self.recorded_selection(snapshot),
        )
        return self._store.append_commit(expected_commit_number=self._commit_number, commit=record)


def record_matches_prepared(record: CommitRecord, prepared: PreparedCommit) -> bool:
    """Whether the training record ``record`` holds the trainer state of the prepared commit ``prepared``.

    A record holds JSON values, where the prepared commit can hold tuples: the state and the metrics are compared
    as JSON values."""
    return (
        record.algorithm_state == to_json_value(prepared.algorithm_state)
        and record.high_water_sequence == prepared.high_water_sequence
        and record.high_water_offset == prepared.high_water_offset
        and record.consumed_ids == prepared.consumed_ids
        and record.metrics == to_json_value(prepared.metrics)
        and record.training_job_id == prepared.training_job_id
        and record.isolated == prepared.isolated
        and record.train_from == prepared.train_from
    )
