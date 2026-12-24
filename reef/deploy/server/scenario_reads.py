"""Reads of the stored state of a deployment's scenarios.

``ScenarioReads`` either opens the stores named by a deployment's settings (``open``) for a process that runs no
control service, or borrows a live dispatcher's stores, directory, and settings (``from_dispatcher``) inside a
process that embeds Reef. It lists registered (and, in-process, loaded) scenarios matching ``GET /reef/scenarios``,
gives the owner of a scenario, reads stored evaluations, and exposes the data store that keeps the scenarios' items.
It adds and changes no record or evaluation. ``open`` runs the same upgrades of stored data as a service open, and
delays building the artifact backend until ``has_scenario`` or ``list_scenarios`` is called.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from threading import Lock

from reef.artifact.backend import ArtifactBackend
from reef.config.settings import ServiceSettings
from reef.control.dispatcher import Dispatcher
from reef.control.dispatcher_settings import DispatcherSettings
from reef.control.scenario.registry import ScenarioDirectory
from reef.deploy.server.startup import build_artifact_backend, open_scenario_storage
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import EvaluationSource, EvaluationStore, StoredEvaluation
from reef.storage.scenario.store import ScenarioStorage


class ScenarioReads(EvaluationSource):
    """Read-only access to the scenarios of one deployment.

    Values:
    - ``_storage`` is the scenario storage for reading scenario settings and, without ``dispatcher_settings``,
      opening evaluation sessions.
    - ``data`` is the deployment's data store, which keeps the items of each scenario's owner.
    - ``owns_stores`` is a boolean. When true, ``close`` closes ``data`` and then ``_storage``; when false,
      both stores are borrowed and ``close`` leaves them open.
    - ``directory`` is a live dispatcher's ``ScenarioDirectory`` or ``None``. When set, ``has_scenario`` and
      ``list_scenarios`` read registered and loaded scenarios from it without opening scenario storage.
    - ``dispatcher_settings`` is a live dispatcher's ``DispatcherSettings`` or ``None``. When set,
      ``evaluation_store`` delegates to it instead of opening a fresh session from ``_storage``.
    - ``settings`` is the deployment's ``ServiceSettings`` or ``None``. When ``directory`` and ``backend_factory``
      are both ``None`` and ``settings`` is set, the first ``has_scenario`` or ``list_scenarios`` call builds
      ``backend_factory`` lazily with ``build_artifact_backend(settings)``.
    - ``backend_factory`` is the ``ArtifactBackend`` used by ``has_scenario`` and ``list_scenarios`` when
      ``directory`` is ``None``, or ``None`` until built. Reef calls no ``close`` method on ``ArtifactBackend``.
    - ``backend_lock`` guards lazy construction of ``backend_factory`` from ``settings``.

    Invariants: ``owns_stores`` is a ``bool``. When both ``directory`` and ``dispatcher_settings`` are set, they
    must share the same ``ScenarioRegistry``.

    Purpose: a standalone worker opens stores with ``open(settings)``; an embedding process borrows a live
    dispatcher with ``from_dispatcher(dispatcher)``. Call ``close`` once when finished. ``has_scenario`` and
    ``list_scenarios`` report registered (and, for ``from_dispatcher``, loaded) scenarios matching
    ``GET /reef/scenarios``; they do not report unregistered storage files written directly via ``scenario_session``.
    """

    def __init__(
        self,
        storage: ScenarioStorage,
        data: DataStore,
        *,
        owns_stores: bool = True,
        directory: ScenarioDirectory | None = None,
        dispatcher_settings: DispatcherSettings | None = None,
        settings: ServiceSettings | None = None,
        backend_factory: ArtifactBackend | None = None,
    ) -> None:
        if not isinstance(owns_stores, bool):
            raise TypeError("owns_stores must be a boolean")
        if (
            directory is not None
            and dispatcher_settings is not None
            and directory.registry is not dispatcher_settings.work.access.registry
        ):
            raise ValueError("directory and dispatcher_settings must use the same scenario registry")
        self._storage = storage
        self.data = data
        self.owns_stores = owns_stores
        self.directory = directory
        self.dispatcher_settings = dispatcher_settings
        self.settings = settings
        self.backend_factory = backend_factory
        self.backend_lock = Lock()

    @classmethod
    def open(cls, settings: ServiceSettings) -> ScenarioReads:
        """Open the scenario storage and the data store that ``settings`` name.

        Does not build the artifact backend until ``has_scenario`` or ``list_scenarios`` is called.
        """
        storage, data = open_scenario_storage(settings)
        return cls(storage, data, owns_stores=True, settings=settings)

    @classmethod
    def from_dispatcher(cls, dispatcher: Dispatcher) -> ScenarioReads:
        """Borrow a live dispatcher's stores, directory, and settings without taking ownership of them.

        Raise ``DataStoreUnavailableError`` when the dispatcher has no data store.
        """
        return cls(
            dispatcher.storage,
            dispatcher.data.require_store(),
            owns_stores=False,
            directory=dispatcher.scenarios,
            dispatcher_settings=dispatcher.settings,
        )

    def scenario_backend(self) -> ArtifactBackend:
        """Return ``backend_factory``, building it lazily from ``settings`` once under ``backend_lock``.

        Raise ``RuntimeError`` when neither ``backend_factory`` nor ``settings`` is set.
        """
        if self.backend_factory is not None:
            return self.backend_factory
        if self.settings is None:
            raise RuntimeError(
                "ScenarioReads requires open(settings) or from_dispatcher(dispatcher) to list scenarios"
            )
        with self.backend_lock:
            if self.backend_factory is None:
                self.backend_factory = build_artifact_backend(self.settings)
            return self.backend_factory

    def has_scenario(self, scenario: str) -> bool:
        """Return whether ``scenario`` is registered or, for ``from_dispatcher``, loaded.

        Matches ``GET /reef/scenarios``. Does not open or create scenario storage.
        """
        if self.directory is not None:
            return self.directory.has(scenario)
        return self.scenario_backend().has_registration(scenario)

    def list_scenarios(self) -> tuple[str, ...]:
        """Return the sorted names of registered and, for ``from_dispatcher``, loaded scenarios.

        Matches ``GET /reef/scenarios``. Does not open or create scenario storage.
        """
        if self.directory is not None:
            return self.directory.names()
        return tuple(sorted(self.scenario_backend().list_registrations()))

    def scenario_owner(self, scenario: str) -> str:
        """The owner of ``scenario``: the owner in its settings, or the scenario's own name when it has none."""
        return self._storage.read_settings(scenario).owner or scenario

    @contextmanager
    def evaluation_store(self, scenario: str) -> Iterator[EvaluationStore]:
        """Open one session for an existing scenario, or borrow the dispatcher's session, and release it on exit."""
        if self.dispatcher_settings is not None:
            with self.dispatcher_settings.evaluation_store(scenario) as store:
                yield store
        else:
            with closing(self._storage.open(scenario)) as session:
                yield session.evaluations

    def evaluation(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None:
        """The stored evaluation ``evaluation_id`` of ``scenario``, or None when the scenario has none of that ID.

        Ask only for a scenario that exists: without ``dispatcher_settings``, the read opens the scenario as control
        does and makes the empty storage of a scenario that has none.
        """
        with self.evaluation_store(scenario) as store:
            return store.read(evaluation_id)

    def close(self) -> None:
        """Close the data store and then the scenario storage when ``owns_stores`` is true.

        When ``owns_stores`` is false, leave the borrowed stores open.
        """
        if not self.owns_stores:
            return
        try:
            self.data.close()
        finally:
            self._storage.close()


__all__ = ["ScenarioReads"]
