"""Scenario storage that keeps each scenario's records as record items of the deployment's data store.

``ItemScenarioStorage`` is the base of the two bundled storages, ``SQLiteScenarioStorage`` and
``PostgresScenarioStorage``. It holds what both give each scenario: the data store, the observers of the
deployment's storage events, and the deployment's task import.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import replace

from reef.storage.data.store import DataStore
from reef.storage.scenario.observer import CommitObserver, RecordObserver, close_observers
from reef.storage.scenario.samples import SampleStore
from reef.storage.scenario.store import ScenarioStorage, ScenarioStore
from reef.storage.scenario.task_import import TaskImport


class ItemScenarioStorage(ScenarioStorage, ABC):
    """Scenario storage whose records are record items of ``data`` (RFC #1219).

    Values: ``data`` is the deployment's data store. ``observers`` is a tuple of zero or more commit observers, in
    notification order; each session gives them its commits, and gives its records that were inserted for the first
    time to those that are ``RecordObserver`` (``record_observers``). ``task_import`` is the deployment's task
    import, or None.

    Operations:

    - ``prepare_scenario(scenario)`` sets the owner of a scenario that has none to the scenario's name, then runs
      ``task_import`` for the owner, when it is set. An identical import changes nothing.
    - ``sample_store(scenario, session)`` is the store of the items of the scenario's owner that the scenario uses,
      with the training state of ``session``.
    - ``close_observers()`` closes each observer once, in order, even when an earlier close fails.

    Purpose: the bundled storages subclass it, and give ``observers`` to each session that ``open`` makes. Deployment
    assembly builds one with its observers and its task import (``open_scenario_storage``).
    """

    def __init__(self, data: DataStore, observers: tuple[CommitObserver, ...], task_import: TaskImport | None) -> None:
        self.data = data
        self.observers = observers
        self.task_import = task_import

    @property
    def data_store(self) -> DataStore:
        return self.data

    @property
    def record_observers(self) -> tuple[RecordObserver, ...]:
        return tuple(observer for observer in self.observers if isinstance(observer, RecordObserver))

    def prepare_scenario(self, scenario: str) -> None:
        settings = self.read_settings(scenario)
        owner = settings.owner
        if owner is None:
            owner = scenario
            self.write_settings(scenario, replace(settings, owner=owner))
        if self.task_import is not None:
            self.task_import.run(self.data, owner, scenario)

    def sample_store(self, scenario: str, session: ScenarioStore) -> SampleStore | None:
        owner = self.read_settings(scenario).owner or scenario
        return SampleStore(self.data, owner, scenario, session.training_state)

    def close_observers(self) -> None:
        close_observers(self.observers)


__all__ = ["ItemScenarioStorage"]
