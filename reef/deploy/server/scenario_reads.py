"""Reads of the stored state of a deployment's scenarios, for a process of the deployment that runs no control service.

``ScenarioReads`` opens the stores that the deployment's settings name, as each Reef service does, so a read sees what
the services see. It gives the owner of a scenario, one stored evaluation of a scenario, and the data store that keeps
the items of the scenarios. It adds and changes no record or evaluation. It opens the stores as a service does, so the
open runs the same upgrades of stored data (such as the move of recipe settings of an older form), and a read of an
evaluation opens the scenario as control opens it, which makes the empty storage of a scenario that has none.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager

from reef.config.settings import ServiceSettings
from reef.deploy.server.startup import open_scenario_storage
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import EvaluationSource, EvaluationStore, StoredEvaluation
from reef.storage.scenario.store import ScenarioStorage


class ScenarioReads(EvaluationSource):
    """The stored state of the scenarios of one deployment.

    Values: ``data`` is the deployment's data store, which keeps the items of each scenario's owner.
    Purpose: a worker of the deployment outside the control service, such as one that retires the servers of ended
    evaluations, reads scenarios with it. ``close`` closes the stores; use it once.
    """

    def __init__(self, storage: ScenarioStorage, data: DataStore) -> None:
        self._storage = storage
        self.data = data

    @classmethod
    def open(cls, settings: ServiceSettings) -> ScenarioReads:
        """Open the scenario storage and the data store that ``settings`` name."""
        return cls(*open_scenario_storage(settings))

    def scenario_owner(self, scenario: str) -> str:
        """The owner of ``scenario``: the owner in its settings, or the scenario's own name when it has none."""
        return self._storage.read_settings(scenario).owner or scenario

    @contextmanager
    def evaluation_store(self, scenario: str) -> Iterator[EvaluationStore]:
        """Open one session for an existing scenario and close it even when a query fails."""
        with closing(self._storage.open(scenario)) as session:
            yield session.evaluations

    def evaluation(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None:
        """The stored evaluation ``evaluation_id`` of ``scenario``, or None when the scenario has none of that ID. Ask
        only for a scenario that exists: the read opens it, as control does, and so makes the empty storage of a
        scenario that has none."""
        with self.evaluation_store(scenario) as store:
            return store.read(evaluation_id)

    def close(self) -> None:
        """Close the data store, and then the scenario storage, which shares the data store's task file store."""
        try:
            self.data.close()
        finally:
            self._storage.close()


__all__ = ["ScenarioReads"]
