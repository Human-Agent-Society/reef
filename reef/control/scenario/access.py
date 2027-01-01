"""The loaded scenarios of a process, each read or changed under its lock at its newest commit."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from contextlib import closing, contextmanager
from dataclasses import dataclass
from threading import Lock, RLock, Thread, current_thread
from typing import Any

from reef.artifact.artifact import Artifact
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository
from reef.control.scenario.commit_artifacts import ComponentArtifact, resolve_snapshot_artifact
from reef.control.scenario.factory_recovery import RepositoryCommitSnapshots, check_registered_components
from reef.control.scenario.live_objects import scenario_components
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import RECORDS_COMPONENT, snapshot_components
from reef.core.errors import ScenarioNotFoundError
from reef.core.snapshot import SCENARIO_METADATA_KEY
from reef.storage.scenario.commits import (
    UNLOCATED_SNAPSHOT,
    CommitRecord,
    active_snapshot,
    parse_scenario_metadata,
    served_snapshot,
)
from reef.storage.scenario.evaluations import EvaluationStore

logger = logging.getLogger(__name__)

#: Commit operations that a follower process can apply in place without rebuilding the Scenario.
INCREMENTAL_FOLLOW_OPERATIONS = frozenset({"activate", "serve", "stop_serving"})


@dataclass(frozen=True)
class ScenarioArtifacts:
    """Read-only view of one scenario's artifact catalog, repository, and component layout.

    Values: ``name`` is the scenario name, ``components`` its ``ScenarioComponents``, ``repository`` its
    ``Repository``, ``snapshot_queries`` its ``ScenarioSnapshots``, ``commit_number`` the newest commit number in
    this view, ``component_names`` the component names that the catalog lists, and ``records`` the fixed commit
    history when read directly from the stores (or None for a loaded scenario whose live cache is used).

    Purpose: ``ScenarioAccess.artifacts`` yields it under the scenario's lock so background readers such as
    ``ArtifactCopy`` inspect and resolve artifacts without loading an idle scenario.
    """

    name: str
    components: ScenarioComponents
    repository: Repository
    snapshot_queries: ScenarioSnapshots
    commit_number: int
    component_names: tuple[str, ...]
    records: tuple[CommitRecord, ...] | None = None

    def rows(self) -> tuple[dict[str, Any], ...]:
        """Return the internal artifact catalog rows, including storage locators."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.artifacts(self.commit_number, self.component_names, records=self.records)

    def resolve_artifact(self, artifact_id: str, component: str | None = None) -> tuple[ComponentArtifact, Artifact]:
        """Resolve ``artifact_id`` of ``component`` to its durable snapshot without loading the scenario."""
        with self.snapshot_queries.publication_lock:
            return resolve_snapshot_artifact(
                self.name,
                self.components,
                self.repository,
                self.snapshot_queries,
                self.commit_number,
                self.component_names,
                artifact_id,
                component,
                records=self.records,
            )


class ScenarioAccess:
    """Hold one loaded scenario under its lock, loaded again when it was unloaded.

    The dispatcher creates one access manager for its ``registry``, the loaded scenarios and
    their locks. Its services use ``locked`` to hold an instance during a read or change.
    ``runs_control`` is true when this process owns the newest commits. Other processes check
    for newer commits and share one pending load per scenario.

    Under ``lock``, ``loads`` maps a scenario name to its pending future and ``threads`` tracks
    workers through cleanup. Both start empty. A worker removes the name before completing
    the future with success or an exception. It leaves the thread set only after any replaced
    instance has been closed. ``closed`` starts false. Closing prevents new loads and waits
    for all remaining workers.
    """

    def __init__(self, registry: ScenarioRegistry, *, runs_control: bool) -> None:
        self.registry = registry
        self.runs_control = runs_control
        self.lock = Lock()
        self.loads: dict[str, Future[None]] = {}
        self.threads: set[Thread] = set()
        self.closed = False

    @staticmethod
    def is_current(current: Scenario) -> bool:
        """Whether ``current`` is already at the newest commit in its store."""
        history = current.store.history()
        return not history or history[-1].commit_number <= current.commit_number

    @contextmanager
    def evaluations(self, scenario: str) -> Iterator[EvaluationStore]:
        """Borrow ``scenario``'s evaluation store under its lock without loading the scenario.

        Uses the loaded instance when one is in memory; otherwise opens the scenario's storage session and closes it
        on exit. Writes nothing and takes no load slot. Raise ``ScenarioNotFoundError`` when the scenario does not
        exist.
        """
        with self.registry.lock_for(scenario):
            current = self.registry.get_optional(scenario)
            if current is not None:
                yield current.store.evaluations
                return
            if not self.registry.directory.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            with closing(self.registry.storage.open(scenario)) as store:
                yield store.evaluations

    @contextmanager
    def artifacts(self, scenario: str) -> Iterator[ScenarioArtifacts]:
        """Read ``scenario``'s artifacts, repository, and component layout under its lock without loading it.

        Uses the loaded instance when it is at the newest commit (always true when this process runs control).
        Otherwise reads the registration, backend metadata, and scenario store without taking a load slot, building
        trainers, or writing any state. Raise ``ScenarioNotFoundError`` when the scenario does not exist.
        """
        with self.registry.lock_for(scenario):
            current = self.registry.get_optional(scenario)
            if current is not None and (self.runs_control or self.is_current(current)):
                yield ScenarioArtifacts(
                    name=current.name,
                    components=current.components,
                    repository=current.repository,
                    snapshot_queries=current.snapshot_queries,
                    commit_number=current.commit_number,
                    component_names=current.commit_artifacts.component_names(),
                )
                return
            factory = self.registry.factory
            if not factory.backend_factory.has_registration(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            backend = factory.backend_factory(scenario)
            metadata = backend.metadata()
            registration = None if metadata is None else metadata.get(SCENARIO_METADATA_KEY)
            if registration is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            if not isinstance(registration, Mapping):
                raise ValueError(f"invalid scenario metadata for {scenario!r}")
            components = scenario_components(factory.live)
            registered_components = snapshot_components(metadata)
            check_registered_components(scenario, components, registered_components)
            checkpoint_head = backend.current()
            registered_name, start_artifact, root_source, checkpoint = parse_scenario_metadata(
                registration,
                checkpoint_head=checkpoint_head,
                components=(
                    None
                    if registered_components is None
                    else registered_components.artifact_ids(checkpoint_head.revision)
                ),
            )
            if registered_name != scenario:
                raise ValueError(f"scenario metadata is for {registered_name!r}, not {scenario!r}")
            served_at_head = served_snapshot(registration, checkpoint_head=checkpoint_head)
            start_artifact = backend.resolve_snapshot(start_artifact.revision)
            with closing(factory.storage.open(scenario)) as store:
                store.use_snapshots(RepositoryCommitSnapshots(backend, start_artifact))
                records = store.history() if store.durable else ()
                if checkpoint is not None and (not records or checkpoint.commit_number > records[-1].commit_number):
                    records = (*records, checkpoint)
                commit_number = records[-1].commit_number if records else 0
                checkpoint_artifact = checkpoint_head
                if store.durable:
                    checkpoint_commit_number = 0 if checkpoint is None else checkpoint.commit_number
                    checkpoints = [
                        record
                        for record in records
                        if record.trained_artifact and record.commit_number >= checkpoint_commit_number
                    ]
                    if checkpoints:
                        checkpoint_artifact = checkpoints[-1].snapshot
                repository = Repository(
                    backend,
                    start_artifact,
                    current_artifact=active_snapshot(records, served_at_head),
                    checkpoint_artifact=checkpoint_artifact,
                    local_dir=factory.local_artifact_dir,
                )
                active_selection = registration.get("active_selection")
                if active_selection is not None:
                    repository.remember_selection(served_at_head, ArtifactSelection.from_dict(active_selection))
                for record in records:
                    if record.selection is not None:
                        repository.remember_selection(record.snapshot, record.selection)
                component_names = components.names or (RECORDS_COMPONENT,)
                root_artifacts = repository.selection(start_artifact, component_names)
                snapshot_queries = ScenarioSnapshots(
                    name=scenario,
                    repository=repository,
                    store=store,
                    publication_lock=RLock(),
                    root_source=root_source,
                    root_artifacts=root_artifacts,
                )
                yield ScenarioArtifacts(
                    name=scenario,
                    components=components,
                    repository=repository,
                    snapshot_queries=snapshot_queries,
                    commit_number=commit_number,
                    component_names=component_names,
                    records=records,
                )

    @contextmanager
    def locked(self, scenario: str, *, wait_for_newest_commit: bool = True) -> Iterator[Scenario]:
        """The loaded scenario ``scenario``, loaded again when it was unloaded, held under its lock.

        A process that runs control holds the newest commit. In any other process, control's commits make the
        loaded instance fall behind, and this process loads a new one on its own thread. With
        ``wait_for_newest_commit``, the block waits for that load without the lock and gets the new instance. Without
        it, the block gets the loaded instance at once: a read that no commit changes, such as an evaluation read,
        does not wait for a load.

        Raise ``ScenarioNotFoundError`` when the scenario does not exist, and the load's error when the load that the
        block waits for fails. The caller must not keep the scenario, or its storage session, after the block: an
        unload or a newer instance closes the session. Its ``records`` stay readable (``RecordStore``).
        """

        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            load = None if self.runs_control else self.newer(current)
            if load is None or not wait_for_newest_commit:
                yield current
                return
        # Wait without the lock, so that the reads that do not wait go on meanwhile.
        load.result()
        with self.registry.lock_for(scenario):
            yield self.registry.require(scenario)

    def newer(self, current: Scenario) -> Future[None] | None:
        """The load of the instance of ``current``'s scenario at its newest commit: the one that runs, else
        one that starts now. None when ``current`` is at the newest commit, or after ``close``.

        Call it under the scenario's lock, so that nothing closes ``current`` meanwhile. The future ends when the
        new instance is in the registry's table, or when ``current`` left the table, and raises the load's error.
        """
        history = current.store.history()
        if not history or history[-1].commit_number <= current.commit_number:
            return None
        if current.store.durable:
            new_records = tuple(record for record in history if record.commit_number > current.commit_number)
            contiguous = bool(new_records) and all(
                record.commit_number == current.commit_number + offset + 1 for offset, record in enumerate(new_records)
            )
            incremental = contiguous and all(
                record.operation in INCREMENTAL_FOLLOW_OPERATIONS
                and not record.sets_training_start
                and not record.consumed_ids
                and record.algorithm_state is None
                and record.snapshot != UNLOCATED_SNAPSHOT
                for record in new_records
            )
            if incremental:
                settings = self.registry.storage.read_settings(current.name)
                with current.commits.publication_lock:
                    for record in new_records:
                        if record.selection is not None:
                            current.repository.remember_selection(record.snapshot, record.selection)
                        if record.activates or record.trained_artifact:
                            current.repository.follow_commit(
                                record.snapshot,
                                activates=record.activates,
                                trained_artifact=record.trained_artifact,
                            )
                        current.commits.advance_to(record)
                    self.registry.apply_stored_settings_in_place(current, settings)
                return None
        with self.lock:
            if self.closed:
                return None
            if current.name in self.loads:
                return self.loads[current.name]
            load: Future[None] = Future()
            # A worker may have swapped out current and cleared its future during the history read.
            # Waiting readers must fetch the replacement, without starting another worker.
            if self.registry.get_optional(current.name) is not current:
                load.set_result(None)
                return load
            thread = Thread(target=self.load, args=(current, load), name=f"reef-follow-{current.name}", daemon=True)
            # The worker takes this same lock before completing. Register only a successful start.
            thread.start()
            self.loads[current.name] = load
            self.threads.add(thread)
            return load

    def load(self, current: Scenario, load: Future[None]) -> None:
        """Put the newer instance in place of ``current`` and end ``load``. Then close ``current`` once no request
        holds the scenario's lock."""
        try:
            try:
                replaced = self.registry.load_newer(current)
            except BaseException as exc:
                logger.exception("scenario %r: the load of its newest commit failed", current.name)
                with self.lock:
                    self.loads.pop(current.name)
                load.set_exception(exc)
                return
            with self.lock:
                self.loads.pop(current.name)
            # End the load before the close: a request that waits for the load may hold the scenario's lock.
            load.set_result(None)
            if replaced:
                with self.registry.lock_for(current.name):
                    self.registry.lifecycle.close_replaced(current)
        finally:
            with self.lock:
                self.threads.discard(current_thread())

    def close(self) -> None:
        """Start no load any more, and wait for the loads that run."""
        with self.lock:
            self.closed = True
            threads = tuple(self.threads)
        for thread in threads:
            thread.join()


__all__ = ["ScenarioAccess", "ScenarioArtifacts"]
