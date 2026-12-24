"""Read scenario snapshots and their committed training metadata.

Snapshot queries share the committer's publication lock. They never acquire
its operation lock, so long-running training preparation cannot block serving.
"""

from __future__ import annotations

from collections.abc import Mapping
from threading import RLock
from typing import Any

from reef.artifact.artifact import ArtifactError
from reef.artifact.repository import Repository
from reef.control.trainers.trainer_types import record_component
from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import RootSource, SnapshotRef
from reef.core.trainer_stores import TrainerStores
from reef.core.work.inference import ServedBesideArtifact
from reef.storage.scenario.commits import CommitRecord, active_record
from reef.storage.scenario.store import ScenarioStore


class ScenarioSnapshots:
    """Query committed snapshots against one scenario's artifact chain."""

    def __init__(
        self,
        *,
        name: str,
        repository: Repository,
        store: ScenarioStore,
        publication_lock: RLock,
        root_source: RootSource,
        root_artifacts: ArtifactSelection,
        stores: TrainerStores | None = None,
    ) -> None:
        #: Which component owns the training commits and starts that name none; None in a scenario of one component.
        self.stores = stores
        self._name = name
        self._repository = repository
        self._store = store
        self.publication_lock = publication_lock
        #: Where the creation artifact, the scenario's root snapshot, came from; its row lists it as ``source``.
        self.root_source = root_source
        # The factory read this identity at load. A later failure to fetch the manifest must not stop serving.
        self.empty_weights_id = root_artifacts.components.get("weights") if root_source.empty_weights else None
        self.recorded_creation_components: Mapping[str, str] | None = None
        self.creation_components_read = False
        self.creation_read_failed_at: int | None = None
        #: The commit number that ``served_beside`` last read, and what it returned then.
        self.served_read: tuple[int, Mapping[str, ServedBesideArtifact]] | None = None
        #: The commit number and current revision that ``manifests`` last read, and what it returned then.
        self.manifests_read: tuple[int, str, dict[str, Mapping[str, str]]] | None = None
        self.history_read: tuple[int, str, tuple[CommitRecord, ...]] | None = None
        self.snapshot_rows_cache: tuple[int, str, tuple[dict[str, Any], ...]] | None = None
        self.active_components_cache: tuple[int, str, Mapping[str, str] | None] | None = None
        self.activated_cache: tuple[int, str, tuple[str, ...], dict[str, set[str]]] | None = None
        self.artifact_parents_cache: tuple[int, str, tuple[str, ...], dict[str, str | None]] | None = None
        self.artifacts_cache: tuple[int, str, tuple[str, ...], tuple[dict[str, Any], ...]] | None = None
        self.snapshot_index_cache: tuple[int, str, dict[str, tuple[SnapshotRef, bool]]] | None = None

    @property
    def creation_artifact(self) -> SnapshotRef:
        """The scenario's root snapshot, which the scenario was created with."""
        return self._repository.start_artifact

    def creation_components(self, commit_number: int, *, retry: bool = False) -> Mapping[str, str] | None:
        """The ``artifact_id`` of each component the creation artifact binds; ``None`` without a manifest or when it cannot be read.

        The creation artifact has no commit record to carry its manifest, so
        it is read from the snapshot once and kept. A read that failed is
        asked again after the next commit, or at once when ``retry`` says so:
        on a remote backend a read is a fetch, which a page polled every few
        seconds must not repeat while the remote is away.
        """
        if not self.creation_components_read:
            if self.creation_read_failed_at == commit_number and not retry:
                return None
            try:
                manifest = self._repository.snapshot(self.creation_artifact).components
            except ArtifactError:
                self.creation_read_failed_at = commit_number
                return None
            self.creation_components_read = True
            if manifest is not None:
                self.recorded_creation_components = manifest.artifact_ids(self.creation_artifact.revision)
        return self.recorded_creation_components

    def records(self) -> tuple[CommitRecord, ...]:
        """The durable commit history; empty for a store that keeps none."""
        return self._store.history() if self._store.durable else ()

    def projection_records(self, commit_number: int) -> tuple[CommitRecord, ...]:
        """The durable commit history cached by ``(commit_number, current_revision)`` for projection queries."""
        if not self._store.durable:
            return ()
        current_revision = self._repository.require_current_artifact().revision
        if self.history_read is not None and self.history_read[:2] == (commit_number, current_revision):
            return self.history_read[2]
        history = self._store.history()
        self.history_read = (commit_number, current_revision, history)
        return history

    def snapshot_rows(
        self, commit_number: int, *, records: tuple[CommitRecord, ...] | None = None
    ) -> tuple[dict[str, Any], ...]:
        """List the creation, every training step, every import and every sync, newest first; activations and new
        training starts are not listed. The creation row is the scenario's root snapshot, with its ``source``.

        ``active`` is true on the row that made the active selection (see
        :func:`active_record`), and ``activated`` on each row whose snapshot
        has been active at some point; the creation always has been. A step
        that made no artifact names the snapshot it ran on. Without a durable
        log a scenario past commit number zero lists its creation and a ``recovery``
        row for the active selection.
        """
        with self.publication_lock:
            current_revision = self._repository.require_current_artifact().revision
            if self.snapshot_rows_cache is not None and self.snapshot_rows_cache[:2] == (
                commit_number,
                current_revision,
            ):
                return tuple(dict(row) for row in self.snapshot_rows_cache[2])
            history = self.records() if records is None else records
            # Without a durable log nothing names the active selection but the chain: a recovery row stands for it.
            recovered = not history and commit_number > 0
            activating = [record for record in history if record.activates]
            active_id = activating[-1].snapshot.revision if activating else current_revision
            activated = {self.creation_artifact.revision, active_id} | {
                record.snapshot.revision for record in activating
            }
            creation = self.snapshot_row(
                commit_number=0,
                snapshot=self.creation_artifact,
                checkpoint=True,
                recorded_at=None,
                operation="creation",
                active=not recovered and active_id == self.creation_artifact.revision,
                activated=True,
            )
            rows = [{**creation, "source": self.root_source.to_dict()}]
            rows.extend(
                self.snapshot_row(
                    commit_number=record.commit_number,
                    snapshot=record.snapshot,
                    checkpoint=record.checkpoint,
                    recorded_at=record.recorded_at,
                    operation=record.operation,
                    active=record.checkpoint and record.snapshot.revision == active_id,
                    activated=record.snapshot.revision in activated,
                    high_water_sequence=record.high_water_sequence,
                    high_water_offset=record.high_water_offset,
                    metrics=record.metrics,
                    isolated=record.isolated,
                    component=record.component,
                    components=record.components,
                )
                for record in history
                if record.operation in ("training", "import", "sync")
            )
            if recovered:
                rows.append(
                    self.snapshot_row(
                        commit_number=commit_number,
                        snapshot=self._repository.require_current_artifact(),
                        checkpoint=True,
                        recorded_at=None,
                        operation="recovery",
                        active=True,
                        activated=True,
                    )
                )
            result = tuple(reversed(rows))
            self.snapshot_rows_cache = (commit_number, current_revision, result)
            return tuple(dict(row) for row in result)

    def manifests(
        self, commit_number: int, *, records: tuple[CommitRecord, ...] | None = None
    ) -> dict[str, Mapping[str, str]]:
        """The ``artifact_id`` of each component, by snapshot revision, for every snapshot whose manifest is known.

        A training record that made a snapshot and an activation that
        published one carry their manifest; the creation's is read from the
        snapshot. Without a durable journal, the current snapshot supplies its own manifest.
        Each ``commit_number`` and current revision is read once.
        """
        current_revision = self._repository.require_current_artifact().revision
        if self.manifests_read is not None and self.manifests_read[:2] == (commit_number, current_revision):
            return self.manifests_read[2]
        known: dict[str, Mapping[str, str]] = {}
        creation = self.creation_components(commit_number)
        if creation is not None:
            known[self.creation_artifact.revision] = creation
        history = self.records() if records is None else records
        for record in history:
            if record.artifact_ids is not None:
                known[record.snapshot.revision] = record.artifact_ids
        if not self._store.durable and current_revision not in known:
            current = self._repository.snapshot(self._repository.require_current_artifact())
            if current.components is not None:
                known[current.ref.revision] = current.components.artifact_ids(current.ref.revision)
        self.manifests_read = (commit_number, current_revision, known)
        return known

    def active_components(
        self, commit_number: int, *, records: tuple[CommitRecord, ...] | None = None
    ) -> Mapping[str, str] | None:
        """The ``artifact_id`` of each component the active selection binds; ``None`` for a flat snapshot or when unknown."""
        current_revision = self._repository.require_current_artifact().revision
        if self.active_components_cache is not None and self.active_components_cache[:2] == (
            commit_number,
            current_revision,
        ):
            return self.active_components_cache[2]
        history = self.records() if records is None else records
        record = active_record(history)
        if record is None:
            if self._repository.require_current_artifact() != self.creation_artifact:
                artifact = self._repository.snapshot(self._repository.require_current_artifact())
                manifest = artifact.components
                result: Mapping[str, str] | None = (
                    None if manifest is None else manifest.artifact_ids(artifact.ref.revision)
                )
            else:
                result = self.creation_components(commit_number)
        else:
            result = record.artifact_ids
        self.active_components_cache = (commit_number, current_revision, result)
        return result

    def artifact_parents(
        self,
        commit_number: int,
        components: tuple[str, ...],
        *,
        records: tuple[CommitRecord, ...] | None = None,
    ) -> dict[str, str | None]:
        """The parent artifact of each output, derived from that component's training start or synced active tree.

        Creation and external imports have no local parent. An import of an edited artifact follows the artifact that
        its record names (``metrics.parent_artifact_id``). Training follows the start that its job named
        (``CommitRecord.train_from``), or else its component's training start, including explicit ``train_from``
        operations. A sync follows its previously active artifact. Storage
        commit ancestry never substitutes for these component relationships.
        """
        current_revision = self._repository.require_current_artifact().revision
        if self.artifact_parents_cache is not None and self.artifact_parents_cache[:3] == (
            commit_number,
            current_revision,
            components,
        ):
            return dict(self.artifact_parents_cache[3])
        history = self.records() if records is None else records
        manifests = self.manifests(commit_number, records=history)
        active = self.bound_artifact_ids(
            self.creation_artifact.revision, components, commit_number, manifests=manifests
        )
        starts = dict(active)
        parents: dict[str, str | None] = dict.fromkeys(active.values())
        for record in history:
            bound = record.artifact_ids or self.bound_artifact_ids(
                record.snapshot.revision, components, commit_number, manifests=manifests
            )
            changed = components if record.component is None else (record.component,)
            if self.stores is not None and record.operation in ("training", "train_from"):
                owner = record_component(record, self.stores)
                changed = components if owner is None else (owner,)
            if record.made_artifact:
                for name in changed:
                    artifact_id = bound.get(name)
                    if artifact_id is None or artifact_id in parents:
                        continue
                    if record.operation == "training":
                        parent = record.train_from or starts.get(name)
                    elif record.operation == "sync":
                        parent = active.get(name)
                    else:
                        parent = (record.metrics or {}).get("parent_artifact_id")
                    parents[artifact_id] = parent
            if record.sets_training_start:
                starts.update({name: bound[name] for name in changed if name in bound})
            if record.activates:
                active = dict(bound)
        self.artifact_parents_cache = (commit_number, current_revision, components, parents)
        return dict(parents)

    def artifacts(
        self,
        commit_number: int,
        components: tuple[str, ...],
        *,
        records: tuple[CommitRecord, ...] | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """List the artifacts of each component in ``components``, newest first, with each component's active one.

        Each artifact appears once, at the first retained publication that
        names it. Later snapshots carrying that component do not create another
        row. Creation and import rows retain their source information.

        ``activated`` marks an artifact that has been active at some time, and
        ``served`` one that the scenario serves beside its active selection. An
        import's row has ``source``: where its content was read from.
        """
        with self.publication_lock:
            current_revision = self._repository.require_current_artifact().revision
            if self.artifacts_cache is not None and self.artifacts_cache[:3] == (
                commit_number,
                current_revision,
                components,
            ):
                return tuple(dict(row) for row in self.artifacts_cache[3])
            history = self.records() if records is None else records
            manifests = self.manifests(commit_number, records=history)
            made = [row for row in self.snapshot_rows(commit_number, records=history) if row["checkpoint"]]
            beside = self.served_beside(commit_number, components, records=history, manifests=manifests)
            active = self.active_components(commit_number, records=history) or self.bound_artifact_ids(
                current_revision, components, commit_number, manifests=manifests
            )
            activated = self.activated_artifacts(commit_number, components, records=history, manifests=manifests)
            seen: set[tuple[str, str]] = set()
            listed: list[dict[str, Any]] = []
            for row in reversed(made):
                bound = self.bound_artifact_ids(
                    row["snapshot"].revision, components, commit_number, manifests=manifests
                )
                for component in components:
                    artifact_id = bound.get(component)
                    if artifact_id is None or (component, artifact_id) in seen:
                        continue
                    seen.add((component, artifact_id))
                    listed.append(
                        self.artifact_row(
                            row,
                            component,
                            artifact_id,
                            active.get(component) == artifact_id,
                            artifact_id in activated[component],
                            artifact_id in beside,
                        )
                    )
            result = tuple(reversed(listed))
            self.artifacts_cache = (commit_number, current_revision, components, result)
            return tuple(dict(row) for row in result)

    def bound_artifact_ids(
        self,
        revision: str,
        components: tuple[str, ...],
        commit_number: int,
        *,
        manifests: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict[str, str]:
        """The ``artifact_id`` of each of ``components`` that the snapshot ``revision`` binds, as the records name it.

        ``components`` are all the components of the scenario. A snapshot with a known manifest gives its entries;
        a component that the manifest does not name is left out. Otherwise, the result is empty.
        """
        known = self.manifests(commit_number) if manifests is None else manifests
        manifest = known.get(revision)
        if manifest is None:
            return {}
        bound = {name: manifest[name] for name in components if name in manifest}
        if self.binds_empty_weights(bound):
            bound.pop("weights", None)
        return bound

    def binds_empty_weights(self, components: Mapping[str, str]) -> bool:
        """A harness change can carry the empty weights of creation into another snapshot."""
        return self.empty_weights_id is not None and components.get("weights") == self.empty_weights_id

    def served_history(
        self,
        commit_number: int,
        component: str,
        components: tuple[str, ...],
        *,
        records: tuple[CommitRecord, ...] | None = None,
    ) -> tuple[str, ...]:
        """The artifacts of ``component`` that the active snapshots of the scenario bound, oldest first, with no two
        neighbors equal: the creation's, then each activating record's. Empty for a store without a durable history."""
        history_records = self.records() if records is None else records
        if not history_records:
            return ()
        manifests = self.manifests(commit_number, records=history_records)
        history: list[str] = []
        revisions = (self.creation_artifact.revision, *(r.snapshot.revision for r in history_records if r.activates))
        for revision in revisions:
            artifact_id = self.bound_artifact_ids(revision, components, commit_number, manifests=manifests).get(
                component
            )
            if artifact_id is not None and (not history or history[-1] != artifact_id):
                history.append(artifact_id)
        return tuple(history)

    def served_beside(
        self,
        commit_number: int,
        components: tuple[str, ...],
        *,
        records: tuple[CommitRecord, ...] | None = None,
        manifests: Mapping[str, Mapping[str, str]] | None = None,
    ) -> Mapping[str, ServedBesideArtifact]:
        """The artifacts that the scenario serves beside its active selection, by ``artifact_id``.

        The result is the fold of the commit history. A ``"serve"`` record adds its artifact, and a
        ``"stop_serving"`` record removes it. An activation changes nothing here, so the result can hold an
        artifact of the active selection. A store without a durable history serves none. Each ``commit_number``
        is read once.
        """
        if self.served_read is not None and self.served_read[0] == commit_number:
            return self.served_read[1]
        history = self.records() if records is None else records
        known = self.manifests(commit_number, records=history) if manifests is None else manifests
        served: dict[str, ServedBesideArtifact] = {}
        for record in history:
            if record.operation in ("serve", "stop_serving"):
                component = components[0] if record.component is None else record.component
                bound = record.components or self.bound_artifact_ids(
                    record.snapshot.revision, components, commit_number, manifests=known
                )
                artifact_id = bound[component]
                if record.operation == "serve":
                    served[artifact_id] = ServedBesideArtifact(component, artifact_id, ArtifactSelection(bound))
                else:
                    served.pop(artifact_id, None)
        self.served_read = (commit_number, served)
        return served

    def activated_artifacts(
        self,
        commit_number: int,
        components: tuple[str, ...],
        *,
        records: tuple[CommitRecord, ...] | None = None,
        manifests: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict[str, set[str]]:
        """The ``artifact_id`` values that each of ``components`` has served.

        These are the creation's, each activating record's, and the active ones. ``components`` are all the
        components of the scenario, so a one-component tuple means a flat scenario.
        """
        current_revision = self._repository.require_current_artifact().revision
        if self.activated_cache is not None and self.activated_cache[:3] == (
            commit_number,
            current_revision,
            components,
        ):
            return {name: set(values) for name, values in self.activated_cache[3].items()}
        history = self.records() if records is None else records
        known = self.manifests(commit_number, records=history) if manifests is None else manifests
        served: dict[str, set[str]] = {name: set() for name in components}
        selections = [
            self.creation_components(commit_number) or {},
            self.active_components(commit_number, records=history) or {},
        ]
        selections.extend(
            self.bound_artifact_ids(record.snapshot.revision, components, commit_number, manifests=known)
            for record in history
            if record.activates
        )
        for selection in selections:
            for name, artifact_id in selection.items():
                if name in served:
                    served[name].add(artifact_id)
        self.activated_cache = (commit_number, current_revision, components, served)
        return {name: set(values) for name, values in served.items()}

    @staticmethod
    def artifact_row(
        row: Mapping[str, Any],
        component: str,
        artifact_id: str,
        active: bool,
        activated: bool,
        served: bool,
    ) -> dict[str, Any]:
        """One artifact row: the snapshot row's fields that describe the step that made it, under its own identity.

        ``served`` is true when the scenario serves the artifact beside its active selection (``served_beside``).
        """
        listed: dict[str, Any] = {
            "artifact_id": artifact_id,
            "component": component,
            "snapshot": row["snapshot"],
            "operation": row["operation"],
            "recorded_at": row["recorded_at"],
            "active": active,
            "activated": activated,
            "served": served,
        }
        if row["operation"] == "training":
            listed["record_progress"] = dict(row["record_progress"])
            if row.get("isolated") and row.get("component") in (None, component):
                listed["isolated"] = True
        if row["operation"] == "import":
            # An import's metrics hold where its content was read from, and the parent that ``artifact_parents`` gives.
            listed["source"] = row["metrics"]["source"]
        elif row["operation"] == "creation":
            listed["source"] = row["source"]
        elif "metrics" in row:
            listed["metrics"] = dict(row["metrics"])
        return listed

    def find_snapshot(
        self,
        revision: str,
        *,
        commit_number: int | None = None,
        records: tuple[CommitRecord, ...] | None = None,
    ) -> tuple[SnapshotRef, bool] | None:
        """The snapshot that ``revision`` names and whether it has durable bytes; ``None`` when no record names it.

        A training step that made the artifact, or the creation, gives it
        durable bytes. Other records (a step that made nothing, an
        activation, a new training start) only name an artifact, so the
        newest of them answers without bytes when nothing made it.
        """
        current = self._repository.require_current_artifact()
        if commit_number is not None:
            if self.snapshot_index_cache is not None and self.snapshot_index_cache[:2] == (
                commit_number,
                current.revision,
            ):
                return self.snapshot_index_cache[2].get(revision)
            history = self.records() if records is None else records
            index: dict[str, tuple[SnapshotRef, bool]] = {}
            for record in reversed(history):
                existing = index.get(record.snapshot.revision)
                if record.made_artifact:
                    if existing is None or not existing[1]:
                        index[record.snapshot.revision] = (record.snapshot, True)
                elif existing is None:
                    index[record.snapshot.revision] = (record.snapshot, False)
            index.setdefault(current.revision, (current, current.durable))
            existing_creation = index.get(self.creation_artifact.revision)
            if existing_creation is None or not existing_creation[1]:
                index[self.creation_artifact.revision] = (self.creation_artifact, True)
            self.snapshot_index_cache = (commit_number, current.revision, index)
            return index.get(revision)
        history = self.records() if records is None else records
        found: tuple[SnapshotRef, bool] | None = None
        for record in reversed(history):
            if record.snapshot.revision == revision:
                if record.made_artifact:
                    return record.snapshot, True
                if found is None:
                    found = (record.snapshot, False)
        if self.creation_artifact.revision == revision:
            # A first step that made nothing records the creation without a checkpoint; the creation has its own bytes.
            return self.creation_artifact, True
        if found is not None:
            return found
        if current.revision == revision:
            # A logless scenario still publishes durable snapshots; local selection views have no stored bytes.
            return current, current.durable
        return None

    @staticmethod
    def snapshot_row(
        *,
        commit_number: int,
        snapshot: SnapshotRef,
        checkpoint: bool,
        recorded_at: float | None,
        operation: str,
        active: bool,
        activated: bool,
        high_water_sequence: int = 0,
        high_water_offset: int = 0,
        metrics: Mapping[str, Any] | None = None,
        isolated: bool = False,
        component: str | None = None,
        components: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "commit_number": commit_number,
            "snapshot": snapshot,
            "checkpoint": checkpoint,
            "restorable": checkpoint,
            "recorded_at": recorded_at,
            "operation": operation,
            "active": active,
            "activated": activated,
            "record_progress": {
                "high_water_sequence": high_water_sequence,
                "high_water_offset": high_water_offset,
            },
        }
        if metrics is not None:
            row["metrics"] = dict(metrics)
        if isolated:
            row["isolated"] = True
        if component is not None:
            row["component"] = component
        if components is not None:
            row["components"] = dict(components)
        return row
