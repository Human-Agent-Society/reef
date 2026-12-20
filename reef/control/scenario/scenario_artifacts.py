"""Artifact catalog, harness history, and snapshot selection queries for ``Scenario``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.artifact.artifact import SnapshotRef
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository
from reef.artifact.snapshot_chain import ArtifactSnapshotChain
from reef.control.scenario.committer import ScenarioCommitter
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.core.artifact_selection import ArtifactSelection
from reef.core.work.inference import ServedBesideArtifact
from reef.storage.scenario.commits import active_record
from reef.storage.scenario.store import ScenarioStore

#: The keys of a ``ScenarioArtifactCatalog.harness_snapshot_rows`` row that hold private storage locators.
SNAPSHOT_ROW_KEYS = frozenset({"snapshot", "artifact_snapshot", "parent_snapshot"})


class ScenarioArtifactCatalog:
    """Artifact catalog, harness history, and snapshot selection queries for a scenario.

    Values: ``store`` is the scenario's commit history store, ``components`` is its component layout,
    ``repository`` is its artifact repository, ``artifact_chain`` tracks the current snapshot ref,
    ``committer`` provides commit numbers and component names, and ``snapshot_queries`` reads published snapshots.

    Purpose: ``Scenario`` owns one as ``artifact_catalog`` to answer catalog, history, and selection queries
    without mixin inheritance.
    """

    def __init__(
        self,
        *,
        store: ScenarioStore,
        components: ScenarioComponents,
        repository: Repository,
        artifact_chain: ArtifactSnapshotChain,
        committer: ScenarioCommitter,
        snapshot_queries: ScenarioSnapshots,
    ) -> None:
        self.store = store
        self.components = components
        self.repository = repository
        self.artifact_chain = artifact_chain
        self.committer = committer
        self.snapshot_queries = snapshot_queries

    def artifact_rows(self) -> tuple[dict[str, Any], ...]:
        """Internal artifact catalog, including the storage locators needed to materialize each artifact."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.artifacts(
                self.committer.commit_number, self.committer.artifact_ops.component_names()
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
        creation = self.snapshot_queries.creation_components(self.committer.commit_number)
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
                self.committer.commit_number, self.committer.artifact_ops.component_names()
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
            manifests = self.snapshot_queries.manifests(self.committer.commit_number)

            def artifact_of(revision: str | None) -> dict[str, Any] | None:
                if revision is None or revision in by_snapshot:
                    return None if revision is None else by_snapshot[revision]
                return by_artifact.get((manifests.get(revision) or {}).get(str(component)))

            parents = {row["artifact_id"]: row["parent_artifact_id"] for row in self.artifacts()}
            kept: list[dict[str, Any]] = []
            for row in self.snapshot_queries.snapshot_rows(self.committer.commit_number):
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
        return self.artifact_chain.current

    def artifact_selection(self, ref: SnapshotRef | None = None) -> ArtifactSelection:
        """Return the complete component-to-artifact-ID mapping for independent serving workers."""
        with self.snapshot_queries.publication_lock:
            return self.repository.selection(
                self.current_snapshot() if ref is None else ref, self.committer.artifact_ops.component_names()
            )

    def served_beside(self) -> Mapping[str, ServedBesideArtifact]:
        """The artifacts that the scenario serves beside its active selection, by ``artifact_id``; see
        :meth:`ScenarioSnapshots.served_beside`."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.served_beside(
                self.committer.commit_number, self.committer.artifact_ops.component_names()
            )
