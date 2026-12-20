"""Artifact catalog, snapshot selection, and commit forwarding methods for ``Scenario``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, SnapshotRef
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository
from reef.artifact.snapshot_chain import ArtifactSnapshotChain
from reef.artifact.sources import SourceFiles
from reef.control.scenario.committer import ScenarioCommitter
from reef.control.scenario.committer_artifacts import ComponentArtifact
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.control.trainers.trainer import ComponentTrainer
from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import ItemIdentity
from reef.core.work.inference import ServedBesideArtifact
from reef.protocol.records import AgentRecord
from reef.storage.scenario.commits import CommitRecord, active_record
from reef.storage.scenario.store import ScenarioStore
from reef.train.types import TrainingCommit

#: The keys of a ``Scenario.harness_snapshot_rows`` row that hold private storage locators.
SNAPSHOT_ROW_KEYS = frozenset({"snapshot", "artifact_snapshot", "parent_snapshot"})


class _ScenarioArtifactsBase:
    """Host attributes and hooks required by ``ScenarioArtifactsMixin``."""

    _artifact_chain: ArtifactSnapshotChain
    _committer: ScenarioCommitter
    snapshot_queries: ScenarioSnapshots

    @property
    def components(self) -> ScenarioComponents:
        raise NotImplementedError

    @property
    def repository(self) -> Repository:
        raise NotImplementedError

    @property
    def store(self) -> ScenarioStore:
        raise NotImplementedError

    def stepping_trainers(self) -> tuple[ComponentTrainer, ...]:
        raise NotImplementedError


class ScenarioArtifactsMixin(_ScenarioArtifactsBase):
    """Artifact catalog queries, snapshot selection, and committer delegation for ``Scenario``."""

    @property
    def commit_status(self) -> Mapping[str, Any]:
        """The non-blocking commit number, training outcome, and artifact-head sync status."""
        return self._committer.commit_status

    def last_commit_for(self, component: str | None) -> CommitRecord | None:
        """The newest durable commit made by ``component``'s trainer, read from the commit history without waiting on a commit."""
        return self._committer.artifact_ops.last_record_for(component)

    def artifact_rows(self) -> tuple[dict[str, Any], ...]:
        """Internal artifact catalog, including the storage locators needed to materialize each artifact."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.artifacts(
                self._committer.commit_number, self._committer.artifact_ops.component_names()
            )

    def isolated_artifact(self, artifact_id: str) -> bool:
        """Whether an isolated job published this artifact. A multi-component checkpoint also carries unchanged
        components whose activation rules still apply."""
        for record in reversed(self.store.history()):
            if not record.isolated or not (ids := record.artifact_ids):
                continue
            if record.component is None:
                if artifact_id in ids.values():
                    return True
            elif ids.get(record.component) == artifact_id:
                return True
        return False

    def artifact_commit_number(self, artifact_id: str, component: str | None = None) -> int | None:
        """Return the earliest commit number that bound ``artifact_id`` for ``component``, or ``None``.

        Root artifacts from scenario creation have no commit record and resolve to commit ``0`` so a later
        ``restore(0)`` record is not mistaken for their creation commit.
        """
        creation = self.snapshot_queries.creation_components(self._committer.commit_number)
        if creation:
            if component is not None and component in creation:
                if creation[component] == artifact_id:
                    return 0
            elif artifact_id in creation.values():
                return 0
        elif self.snapshot_queries.creation_artifact.revision == artifact_id:
            return 0
        for record in self.store.history():
            ids = record.artifact_ids
            if not ids:
                continue
            if component is not None and component in ids:
                if ids[component] == artifact_id:
                    return record.commit_number
            elif artifact_id in ids.values():
                return record.commit_number
        return None

    def active_commit_number(self, component: str | None = None) -> int | None:
        """Return the creation commit number of the active artifact for ``component``, or ``None``."""
        active = active_record(self.store.history())
        if active is None or not (ids := active.artifact_ids):
            return None
        if component is not None and component in ids:
            active_artifact_id = ids[component]
        elif len(ids) == 1:
            active_artifact_id = next(iter(ids.values()))
        else:
            return None
        return self.artifact_commit_number(active_artifact_id, component)

    def artifacts(self) -> tuple[dict[str, Any], ...]:
        """Public artifact catalog, with opaque artifact identities and component-specific parent links."""
        with self.snapshot_queries.publication_lock:
            parents = self.snapshot_queries.artifact_parents(
                self._committer.commit_number, self._committer.artifact_ops.component_names()
            )
            return tuple(
                {
                    **{key: value for key, value in row.items() if key != "snapshot"},
                    "parent_artifact_id": parents.get(row["artifact_id"]),
                }
                for row in self.artifact_rows()
            )

    def harness_rows(self) -> list[dict[str, Any]]:
        """Public harness history, newest first: ``harness_snapshot_rows`` without ``SNAPSHOT_ROW_KEYS``."""
        return [
            {key: value for key, value in row.items() if key not in SNAPSHOT_ROW_KEYS}
            for row in self.harness_snapshot_rows()
        ]

    def harness_snapshot_rows(self) -> list[dict[str, Any]]:
        """Internal harness history, newest first: publication and training rows with private storage locators.

        Each row identifies its harness artifact and its component parent. Other
        components' publications and job-submission events do not add harness rows.
        The locators (``SNAPSHOT_ROW_KEYS``) serve the legacy HTTP catalog only, as ``artifact_rows`` does.
        """
        with self.snapshot_queries.publication_lock:
            component = self.components.files_component
            harness = [row for row in self.artifact_rows() if self.components.single or row["component"] == component]
            by_snapshot = {row["snapshot"].revision: row for row in harness}
            by_artifact = {row["artifact_id"]: row for row in harness}
            manifests = self.snapshot_queries.manifests(self._committer.commit_number)

            def artifact_of(revision: str | None) -> dict[str, Any] | None:
                if revision is None or revision in by_snapshot:
                    return None if revision is None else by_snapshot[revision]
                return by_artifact.get((manifests.get(revision) or {}).get(str(component)))

            parents = {row["artifact_id"]: row["parent_artifact_id"] for row in self.artifacts()}
            kept: list[dict[str, Any]] = []
            for row in self.snapshot_queries.snapshot_rows(self._committer.commit_number):
                metrics = row.get("metrics") or {}
                job = metrics.get("training_job")
                if isinstance(job, Mapping) and (
                    job.get("event") == "submitted" or not set(metrics) - {"training_job", "training_request"}
                ):
                    continue
                if row["checkpoint"] and row["snapshot"].revision not in by_snapshot:
                    continue
                if not row["checkpoint"] and row.get("component") not in (None, component):
                    continue
                artifact = artifact_of(row["snapshot"].revision)
                if artifact is None:
                    continue
                parent = artifact_of(artifact["snapshot"].parent_revision)
                kept.append(
                    {
                        **row,
                        "artifact_id": artifact["artifact_id"],
                        "parent_artifact_id": parents[artifact["artifact_id"]],
                        "component": artifact["component"],
                        "active": row["checkpoint"] and artifact["active"],
                        "activated": artifact["activated"],
                        "artifact_snapshot": artifact["snapshot"],
                        "parent_snapshot": None if parent is None else parent["snapshot"],
                    }
                )
            return kept

    def current_snapshot(self) -> SnapshotRef:
        """The private storage or local-view locator of the current component selection."""
        return self._artifact_chain.current

    def artifact_selection(self, ref: SnapshotRef | None = None) -> ArtifactSelection:
        """Return the complete component-to-artifact-ID mapping for independent serving workers."""
        with self.snapshot_queries.publication_lock:
            return self.repository.selection(
                self.current_snapshot() if ref is None else ref, self._committer.artifact_ops.component_names()
            )

    def resume_training_starts(self) -> None:
        """Give each trainer the training start of a ``train_from`` record that its own training commits do not hold yet."""
        with self._committer.lock:
            self._committer.resume_training_starts()

    def activate(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Make ``artifact_id`` serve as ``component``; see :meth:`ScenarioCommitter.activate`."""
        return self._committer.activate(artifact_id, component)

    def restore(self, commit_number: int) -> Mapping[str, str]:
        """Restore the full component selection after ``commit_number`` without changing training starts."""
        return self._committer.restore(commit_number)

    def serve(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Serve ``artifact_id`` beside the active selection; see :meth:`ScenarioCommitter.serve`."""
        return self._committer.serve(artifact_id, component)

    def stop_serving(self, artifact_id: str) -> ServedBesideArtifact:
        """Stop serving ``artifact_id`` beside the active selection; see :meth:`ScenarioCommitter.stop_serving`."""
        return self._committer.stop_serving(artifact_id)

    def served_beside(self) -> Mapping[str, ServedBesideArtifact]:
        """The artifacts that the scenario serves beside its active selection, by ``artifact_id``; see
        :meth:`ScenarioSnapshots.served_beside`."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.served_beside(
                self._committer.commit_number, self._committer.artifact_ops.component_names()
            )

    def train_from(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Start ``component``'s trainer from ``artifact_id``; see :meth:`ScenarioCommitter.train_from`."""
        return self._committer.train_from(artifact_id, component)

    def import_target(self, component: str | None) -> str:
        """The component an import into ``component`` lands in; see :meth:`CommitterArtifacts.import_target`."""
        return self._committer.artifact_ops.import_target(component)[0]

    def import_artifact(
        self,
        files: SourceFiles,
        component: str | None,
        *,
        source: Mapping[str, str],
        directory: Path,
        item: ItemIdentity | None = None,
    ) -> ComponentArtifact:
        """Publish ``files`` as an artifact of ``component``; see :meth:`ScenarioCommitter.import_artifact`."""
        return self._committer.import_artifact(files, component, source=source, directory=directory, item=item)

    def used_record(self, record_id: str) -> AgentRecord | None:
        """The record item of another scenario that this scenario uses, read as its record, or None."""
        return self.stepping_trainers()[0].trainer.used_record(record_id)

    def artifact_status(self) -> dict[str, dict[str, str | None]]:
        """Each component's active artifact and training start; see :meth:`CommitterArtifacts.artifact_status`."""
        with self.snapshot_queries.publication_lock:
            return self._committer.artifact_ops.artifact_status()

    def artifact_snapshot(self, artifact_id: str, component: str | None = None) -> tuple[str, SnapshotRef]:
        """The component that ``artifact_id`` names and the ref of the snapshot that minted it, without materializing
        the snapshot; see :meth:`CommitterArtifacts.artifact_snapshot`."""
        with self.snapshot_queries.publication_lock:
            return self._committer.artifact_ops.artifact_snapshot(artifact_id, component)

    def resolve_artifact(self, artifact_id: str, component: str | None = None) -> tuple[ComponentArtifact, Artifact]:
        """The artifact ``artifact_id`` names and a snapshot that binds it; see :meth:`CommitterArtifacts.resolve_artifact`."""
        with self.snapshot_queries.publication_lock:
            return self._committer.artifact_ops.resolve_artifact(artifact_id, component)

    def sync_artifact(
        self, artifact: Artifact, *, component: str, expected_selection: ArtifactSelection, metrics: Mapping[str, Any]
    ) -> ComponentArtifact:
        """Make a person's merged ``component`` tree active and the training start; see
        :meth:`ScenarioCommitter.sync_artifact`."""
        return self._committer.sync_artifact(
            artifact, component=component, expected_selection=expected_selection, metrics=metrics
        )

    def commit(self, result: TrainingCommit, *, component: str | None = None) -> Any:
        """Commit ``component``'s pending result as one atomic version record."""
        return self._committer.commit_ops.commit(result, component=component)
