"""Settle training jobs and recover training starts for one scenario."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactError, ArtifactPublicationError
from reef.control.recipe.activation import ScenarioActivation
from reef.control.recipe.interface.decisions import Activate
from reef.control.recipe.interface.events import ArtifactMade
from reef.control.scenario.commit_artifacts import CommitArtifacts
from reef.control.scenario.commit_sequence import ArtifactHeadSync
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.core.activation import MadeArtifact
from reef.core.snapshot import SnapshotRef
from reef.observability.base import TrainingExperimentContext
from reef.observability.commits import CommitExperimentObserver
from reef.storage.scenario.commits import CommitRecord, active_snapshot, to_json_value
from reef.storage.scenario.store import ScenarioStoreConflictError
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import NoArtifactPublication, SavedArtifactPublication, TrainingCommit

logger = logging.getLogger("reef.control.scenario.training_commits")


class TrainingCommits:
    """Commit one pending job at a time and recover starts after a restart.

    Artifacts supplies the scenario's trainers and commit sequence. Activation determines
    whether a new training artifact serves. An optional observer supplies experiment fields.
    """

    def __init__(
        self,
        artifacts: CommitArtifacts,
        activation: ScenarioActivation,
        experiment_observer: CommitExperimentObserver | None,
    ) -> None:
        self.artifacts = artifacts
        self.commits = artifacts.commits
        self.activation = activation
        self.experiment_observer = experiment_observer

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
        with self.commits.lock:
            with self.commits.publication_lock:
                component_trainer = self.artifacts.component_trainer(component)
                trainer, component = component_trainer.trainer, component_trainer.component
                next_commit_number = self.commits.commit_number + 1
                # A commit that is in the commit history already is a retry after a lost acknowledgment.
                records = self.commits.store.history()
                retrying = bool(records) and records[-1].commit_number == next_commit_number
            # The operation lock keeps the commit number and source stable while tracker
            # I/O runs; published artifact readers need only the publication lock.
            correlation_metrics = (
                None if retrying else self.prepare_experiment(trainer, next_commit_number, component, result)
            )
            with self.commits.publication_lock:
                self.settle(component_trainer, result, correlation_metrics)
                return result.state

    def resume_training_starts(self) -> None:
        """After a restart, give each trainer its newest ``"train_from"`` or ``"sync"`` start that its training
        records do not hold.

        The trainer's next training commit records the start in its state;
        a restart before that commit recovers the state of the earlier
        commit, so the start is taken again here.
        """
        records = self.commits.store.history() if self.commits.store.durable else ()
        for component_trainer in self.artifacts.trainers:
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
                self.start_trainer(component_trainer, self.commits.repository.snapshot(start.snapshot))

    def training_start(self, component_trainer: ComponentTrainer, snapshot: Artifact) -> str:
        """The start of a job of ``component_trainer`` that trains from its component of ``snapshot``: the name of
        the snapshot, after the backend's facts checked the component (``Trainer.import_start``). Only the files
        that the check reads are made local (``Trainer.start_files``). The training service imports it when it
        takes the job. Raise ``TrainingStartRefusedError`` when the trainer cannot start from it."""
        trainer = component_trainer.trainer
        name = None if self.artifacts.binding.components.single else component_trainer.component
        return trainer.data.import_start(snapshot.component_files(name, trainer.data.start_files))

    def request_start(self, artifact_id: str, component: str) -> str:
        """The start of a job of ``component``'s trainer that trains from ``artifact_id`` (``training_start``). Raise
        as :meth:`CommitArtifacts.resolve_artifact` does, and ``TrainingStartRefusedError``."""
        selected, snapshot = self.artifacts.resolve_artifact(artifact_id, component)
        return self.training_start(self.artifacts.component_trainer(selected.component), snapshot)

    def start_trainer(self, component_trainer: ComponentTrainer, snapshot: Artifact) -> None:
        """Start ``component_trainer`` from its component of ``snapshot``."""
        component_trainer.trainer.data.start_from(self.training_start(component_trainer, snapshot))

    def settle(
        self,
        component_trainer: ComponentTrainer,
        result: TrainingCommit,
        correlation_metrics: Mapping[str, Any] | None,
    ) -> None:
        """Settle the pending result of one of this scenario's component trainers.

        TrainingCommits.commit holds the operation and publication locks. It supplies the
        component trainer selected from this scenario, that trainer's pending result and the
        tracker's fields for this attempt, or None when absent or retrying a recorded commit.

        The next number is the scenario's current commit number plus one. A matching record at
        that number completes a retry without another publication. A different record raises
        ScenarioStoreConflictError. Otherwise publish any saved artifact and append the record.
        On success the sequence advances to that number and the trainer adopts the committed state.
        """
        trainer, component = component_trainer.trainer, component_trainer.component
        next_commit_number = self.commits.commit_number + 1
        prepared = trainer.jobs.prepare_commit(result, correlation_metrics)
        # The recipe's activation decides whether the step's artifact serves. The training record keeps the
        # result. The artifact has no ID yet, so the event names the commit.
        activated = (
            not prepared.isolated
            and not isinstance(result.publication, NoArtifactPublication)
            and self.activates(
                ArtifactMade(
                    f"{self.commits.name}:commit:{next_commit_number}",
                    MadeArtifact(component, result.changed_kinds),
                )
            )
        )
        recorded = self.recorded_retry(prepared, next_commit_number, activated=activated, component=component)
        if recorded is not None:
            self.finish_recorded_retry(recorded, prepared, trainer)
            return

        if self.commits.store.durable:
            self.synchronize_checkpoint()
        publication = result.publication
        if isinstance(publication, NoArtifactPublication):
            record = self.append_training_record(
                commit_number=next_commit_number,
                snapshot=self.commits.repository.require_current_artifact(),
                checkpoint=False,
                prepared=prepared,
                component=component,
            )
            self.finish_commit(
                prepared,
                record,
                trainer,
                expected=self.commits.repository.require_current_artifact(),
                expected_checkpoint=self.commits.repository.require_checkpoint_artifact(),
            )
        else:
            self.commit_saved_artifact(publication, prepared, trainer, component, activated=activated)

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
            scenario=self.commits.name,
            recipe=observer.recipe,
            commit_number=commit_number,
            source_artifacts=observer.start_artifacts,
            run_segment=observer.run_segment,
            run_step=observer.run_step,
            backend=backend_name,
            backend_config=backend_config,
            component=self.artifacts.component_on_record(component),
        )
        return observer.prepare(context, repository=None if result.artifact is None else self.commits.repository)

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
        repository = self.commits.repository
        next_commit_number = self.commits.commit_number + 1
        checkpoint = repository.require_checkpoint_artifact()
        head = repository.require_current_artifact()
        durable = self.commits.store.durable
        if publication.component is None:
            publication = SavedArtifactPublication(publication.artifact, component)
        publication = self.artifacts.with_training_starts(publication, prepared.train_from)
        local_artifact = self.artifacts.stage_publication(next_commit_number, publication, checkpoint)
        try:
            # The durable snapshot must exist before inference can take the committed selection.
            published_ref = self.artifacts.published_attempt(publication, checkpoint) if durable else None
            if published_ref is None:
                published_ref = repository.publish(
                    local_artifact,
                    expected_parent=checkpoint,
                    metadata=self.artifacts.snapshot_metadata(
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
                repository.discard(local_artifact)
            record = self.append_training_record(
                commit_number=next_commit_number,
                snapshot=published_ref,
                checkpoint=True,
                prepared=prepared,
                activated=activated,
                component=component,
                components=self.artifacts.recorded_components(local_artifact, published_ref.revision),
            )
        except Exception:
            # A lost append acknowledgment can leave a committed local snapshot.
            # Its bytes must survive so retry can settle that exact record.
            if not any(row.snapshot == local_artifact.ref for row in self.commits.store.history()):
                repository.discard(local_artifact)
            raise

        self.finish_commit(prepared, record, trainer, expected=head, expected_checkpoint=checkpoint)
        content = publication.artifact.content
        if content is not None:
            # The snapshot keeps the files. Content that stays is removed with its job's item
            # (``reef.train.service.worker.discard_ended_content``), so a failure here loses nothing.
            try:
                repository.backend.contents.discard(content)
            except ArtifactError:
                logger.warning("scenario %s: could not discard the stored content %s", self.commits.name, content)

    def synchronize_checkpoint(self) -> None:
        """Move the backend's head to the chain tip (``Repository.synchronize_checkpoint``), and keep the result in
        ``commit_status``: ``"synchronized"``, or ``"conflict"`` or ``"pending"`` with the error, which is raised
        again."""
        try:
            self.commits.repository.synchronize_checkpoint()
        except ArtifactConflictError as exc:
            self.commits.record_head_sync(ArtifactHeadSync("conflict", str(exc)))
            raise
        except ArtifactPublicationError as exc:
            self.commits.record_head_sync(ArtifactHeadSync("pending", str(exc)))
            raise
        else:
            self.commits.record_head_sync(ArtifactHeadSync("synchronized"))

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
            installed = self.commits.repository.require_checkpoint_artifact() != record.snapshot
            if installed:
                self.commits.repository.install_checkpoint(
                    record.snapshot,
                    expected=expected,
                    expected_checkpoint=expected_checkpoint,
                    activate=record.activated,
                )
            if installed or self.commits.store.durable:
                # The commit is on file. A failure to move the backend's head shows in commit_status, and the
                # caller does not repeat a step that succeeded. The next commit synchronizes first and raises.
                with suppress(ArtifactPublicationError, ArtifactConflictError):
                    self.synchronize_checkpoint()
            elif record.activated:
                # Publication moved the chain tip alone; the snapshot serves now that its record landed.
                self.commits.repository.activate(record.snapshot, expected=expected)
        trainer.jobs.settle_commit(prepared)
        self.commits.advance_to(record)

    def finish_recorded_retry(self, record: CommitRecord, prepared: PreparedCommit, trainer: Trainer) -> None:
        """Append ``record`` again, which an earlier attempt left on file, so that the store settles it; then
        complete the commit of its snapshot (``finish_commit``)."""
        record = self.commits.append(record)
        previous = active_snapshot(self.commits.store.history()[:-1], self.commits.snapshot_queries.creation_artifact)
        self.finish_commit(
            prepared,
            record,
            trainer,
            expected=previous,
            expected_checkpoint=self.commits.repository.require_checkpoint_artifact(),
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
        records = self.commits.store.history()
        if not records or records[-1].commit_number != next_commit_number:
            return None
        record = records[-1]
        if (
            record.activated != activated
            or not self.artifacts.own_record(record, self.artifacts.component_on_record(component))
            or not record_matches_prepared(record, prepared)
        ):
            raise ScenarioStoreConflictError(f"commit {next_commit_number} conflicts with the pending training commit")
        return record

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
            scenario=self.commits.name,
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
            component=self.artifacts.component_on_record(component),
            components=components,
            selection=self.artifacts.recorded_selection(snapshot),
        )
        return self.commits.append(record)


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
