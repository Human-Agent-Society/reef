"""Artifact catalog, harness history, and served artifacts for ``Scenario``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.artifact.components import ScenarioComponents
from reef.control.scenario.commit_artifacts import CommitArtifacts
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.control.trainers.trainer_types import committed_jobs, record_component
from reef.core.work.inference import ServedBesideArtifact
from reef.storage.scenario.commits import CommitRecord, active_record
from reef.storage.scenario.store import ScenarioStore

#: The keys of a ``ScenarioArtifactCatalog.harness_snapshot_rows`` row that hold private storage locators.
SNAPSHOT_ROW_KEYS = frozenset({"snapshot", "artifact_snapshot", "parent_snapshot"})


class ScenarioArtifactCatalog:
    """Artifact catalog, harness history, and served artifacts for a scenario.

    Values: ``store`` is the scenario's commit history store, ``components`` is its component layout,
    ``artifacts`` provides commit numbers and component names, and ``snapshot_queries`` reads published snapshots.

    Purpose: ``Scenario`` uses this catalog to list artifacts and read their commit history.
    """

    def __init__(
        self,
        *,
        store: ScenarioStore,
        components: ScenarioComponents,
        artifacts: CommitArtifacts,
        snapshot_queries: ScenarioSnapshots,
    ) -> None:
        self.store = store
        self.components = components
        self.commit_artifacts = artifacts
        self.snapshot_queries = snapshot_queries

    def artifact_rows(self, *, records: tuple[CommitRecord, ...] | None = None) -> tuple[dict[str, Any], ...]:
        """Internal artifact catalog, including the storage locators needed to materialize each artifact."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.artifacts(
                self.commit_artifacts.commits.commit_number,
                self.commit_artifacts.component_names(),
                records=records,
            )

    def making_record(
        self, artifact_id: str, *, history: tuple[CommitRecord, ...] | None = None
    ) -> CommitRecord | None:
        """The commit that made ``artifact_id``: the first one that bound it, as each later commit only carries it on.
        None for an artifact of the scenario's creation, and for one that no commit bound."""
        records = self.store.history() if history is None else history
        number = self.artifact_commit_number(artifact_id, history=records)
        return next((record for record in records if record.commit_number == number), None)

    def isolated_artifact(self, artifact_id: str) -> bool:
        """Whether an isolated job published this artifact."""
        record = self.making_record(artifact_id)
        return record is not None and record.isolated

    def training_request_id(self, artifact_id: str) -> str | None:
        """The ID of the training request whose job made ``artifact_id``, or None for an artifact of an automatic job or
        of no job, such as an import."""
        records = self.store.history()
        record = self.making_record(artifact_id, history=records)
        if record is None or record.training_job_id is None:
            return None
        job_id = record.training_job_id
        return committed_jobs(commit for commit in records if commit.training_job_id == job_id)[job_id].request_id

    def source_uri(self, artifact_id: str) -> str | None:
        """The URI from which ``artifact_id`` was imported, or None for an artifact of no import."""
        record = self.making_record(artifact_id)
        if record is None or record.operation != "import" or record.metrics is None:
            return None
        return str(record.metrics["source"]["uri"])

    def artifact_commit_number(
        self,
        artifact_id: str,
        component: str | None = None,
        *,
        history: tuple[CommitRecord, ...] | None = None,
    ) -> int | None:
        """Return the earliest commit number that bound ``artifact_id`` for ``component``, or ``None``.

        Root artifacts from scenario creation have no commit record and resolve to commit ``0`` so a later
        ``restore(0)`` record is not mistaken for their creation commit.
        """
        creation = self.snapshot_queries.creation_components(self.commit_artifacts.commits.commit_number)
        if creation:
            if component is not None and component in creation:
                if creation[component] == artifact_id:
                    return 0
            elif artifact_id in creation.values():
                return 0
        elif self.snapshot_queries.creation_artifact.revision == artifact_id:
            return 0
        records = self.store.history() if history is None else history
        for record in records:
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
        records = self.store.history()
        active = active_record(records)
        if active is None or not (ids := active.artifact_ids):
            return None
        if component is not None and component in ids:
            active_artifact_id = ids[component]
        elif len(ids) == 1:
            active_artifact_id = next(iter(ids.values()))
        else:
            return None
        return self.artifact_commit_number(active_artifact_id, component, history=records)

    def artifacts(self, *, records: tuple[CommitRecord, ...] | None = None) -> tuple[dict[str, Any], ...]:
        """Public artifact catalog, with opaque artifact identities and component-specific parent links."""
        with self.snapshot_queries.publication_lock:
            commit_number = self.commit_artifacts.commits.commit_number
            components = self.commit_artifacts.component_names()
            history = self.snapshot_queries.projection_records(commit_number) if records is None else records
            parents = self.snapshot_queries.artifact_parents(commit_number, components, records=history)
            rows = self.snapshot_queries.artifacts(commit_number, components, records=history)
            return tuple(
                {
                    **{key: value for key, value in row.items() if key != "snapshot"},
                    "parent_artifact_id": parents.get(row["artifact_id"]),
                }
                for row in rows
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
            commit_number = self.commit_artifacts.commits.commit_number
            components = self.commit_artifacts.component_names()
            history = self.snapshot_queries.projection_records(commit_number)
            component = self.components.files_component
            rows = self.snapshot_queries.artifacts(commit_number, components, records=history)
            harness = [row for row in rows if self.components.single or row["component"] == component]
            by_snapshot = {row["snapshot"].revision: row for row in harness}
            by_artifact = {row["artifact_id"]: row for row in harness}
            manifests = self.snapshot_queries.manifests(commit_number, records=history)
            parents = self.snapshot_queries.artifact_parents(commit_number, components, records=history)

            def artifact_of(revision: str | None) -> dict[str, Any] | None:
                if revision is None or revision in by_snapshot:
                    return None if revision is None else by_snapshot[revision]
                return by_artifact.get((manifests.get(revision) or {}).get(str(component)))

            stores = self.commit_artifacts.stores
            # A training commit that names no component made no harness step when another component owns it.
            owners = {
                record.commit_number: record_component(record, stores)
                for record in history
                if stores is not None and record.operation == "training"
            }
            kept: list[dict[str, Any]] = []
            for row in self.snapshot_queries.snapshot_rows(commit_number, records=history):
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
                if owners.get(row["commit_number"]) not in (None, component):
                    continue
                artifact = artifact_of(row["snapshot"].revision)
                if artifact is None:
                    continue
                parent = artifact_of(artifact["snapshot"].parent_revision)
                kept.append(
                    {
                        **row,
                        "artifact_id": artifact["artifact_id"],
                        "parent_artifact_id": parents.get(artifact["artifact_id"]),
                        "component": artifact["component"],
                        "active": row["checkpoint"] and artifact["active"],
                        "activated": artifact["activated"],
                        "artifact_snapshot": artifact["snapshot"],
                        "parent_snapshot": None if parent is None else parent["snapshot"],
                    }
                )
            return kept

    def served_beside(self) -> Mapping[str, ServedBesideArtifact]:
        """The artifacts that the scenario serves beside its active selection, by ``artifact_id``; see
        :meth:`ScenarioSnapshots.served_beside`."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.served_beside(
                self.commit_artifacts.commits.commit_number, self.commit_artifacts.component_names()
            )
