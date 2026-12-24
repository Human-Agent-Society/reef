"""Scenario storage that keeps each scenario's records as record items of the deployment's data store.

``ItemScenarioStorage`` is the base of the two bundled storages, ``SQLiteScenarioStorage`` and
``PostgresScenarioStorage``. It holds what both give each scenario: the data store, the observers of the
deployment's storage events, and the deployment's task import.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from contextlib import suppress
from dataclasses import replace
from threading import Lock

from reef.protocol.records import AgentRecord
from reef.storage.data.items import ScenarioArchivedError
from reef.storage.data.store import DataStore
from reef.storage.scenario.observer import CommitObserver, RecordObserver, close_observers
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.records import AppendResult
from reef.storage.scenario.samples import SampleStore
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore
from reef.storage.scenario.task_import import TaskImport

#: The most scenarios whose record store ``ItemScenarioStorage.append_record`` keeps. An entry holds no connection.
MAX_KEPT_RECORD_STORES = 1024


class ItemScenarioStorage(ScenarioStorage, ABC):
    """Scenario storage whose records are record items of ``data`` (RFC #1219).

    Values: ``data`` is the deployment's data store. ``observers`` is a tuple of zero or more commit observers, in
    notification order; each session gives them its commits, and gives its records that were inserted for the first
    time to those that are ``RecordObserver`` (``record_observers``). ``task_import`` is the deployment's task
    import, or None. ``record_stores`` maps a scenario to its ``ItemRecordStore``, at most ``MAX_KEPT_RECORD_STORES``
    entries from the least to the most recently used, for scenarios with an owner other than their own name;
    ``record_stores_lock`` guards it.

    Operations:

    - ``prepare_scenario(scenario)`` sets the owner of a scenario that has none to the scenario's name, then runs
      ``task_import`` for the owner, when it is set. An identical import changes nothing.
    - ``sample_store(scenario, session)`` is the store of the items of the scenario's owner that the scenario uses,
      with the training state of ``session``.
    - ``append_record(record)`` appends without a session: the record store needs only the scenario's owner and
      generation (``stored_records``).
    - ``close_observers()`` closes each observer once, in order, even when an earlier close fails.

    Purpose: the bundled storages subclass it, and give ``observers`` to each session that ``open`` makes. Deployment
    assembly builds one with its observers and its task import (``open_scenario_storage``).
    """

    def __init__(self, data: DataStore, observers: tuple[CommitObserver, ...], task_import: TaskImport | None) -> None:
        self.data = data
        self.observers = observers
        self.task_import = task_import
        self.record_stores: OrderedDict[str, ItemRecordStore] = OrderedDict()
        self.record_stores_lock = Lock()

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

    @abstractmethod
    def holds_scenario(self, scenario: str) -> bool:
        """Whether the storage holds settings of ``scenario`` now. It does not before the first write of them and after
        an archive, also one of another process. An ``archive`` of the scenario in this storage ends first, so an
        append does not land during it. ``RuntimeError`` after ``close``."""

    @abstractmethod
    def stored_records(self, scenario: str) -> ItemRecordStore | None:
        """The ``item_records`` of ``scenario`` with its stored settings, or None when the storage holds none
        (``holds_scenario``). ``archive`` of this storage waits until the read ends, because ``item_records`` can make
        a generation."""

    def item_records(self, scenario: str, settings: ScenarioSettings) -> ItemRecordStore:
        """The records of ``scenario`` with ``settings`` in its current generation. The data store makes a generation
        when the scenario has none, so the caller first checks that the scenario is not archived."""
        owner = settings.owner or scenario
        generation = self.data.scenario_generation(owner, scenario)
        return ItemRecordStore(self.data, owner, scenario, generation, self.record_observers)

    def append_record(self, record: AgentRecord) -> AppendResult:
        """``ScenarioStorage.append_record`` without a session.

        It keeps the record store of a scenario with an owner other than its own name: such an owner does not change
        (``ScenarioRegistry.check_owner_change``). The default owner can still change, so each append reads it.

        The data store checks the generation of a kept record store. When the generation ended, the append reads the
        scenario again, once. That check does not find each archived scenario: an append of another process during the
        archive can make a new generation, which nothing ends. So each append also asks ``holds_scenario``."""
        scenario = record.scenario
        with self.record_stores_lock:
            kept = self.record_stores.get(scenario)
            if kept is not None:
                self.record_stores.move_to_end(scenario)
        if kept is not None and self.holds_scenario(scenario):
            with suppress(ScenarioArchivedError):
                return kept.append_result(record)
        records = self.stored_records(scenario)
        if records is None:
            return super().append_record(record)
        if records.owner != scenario:
            with self.record_stores_lock:
                self.record_stores[scenario] = records
                self.record_stores.move_to_end(scenario)
                if len(self.record_stores) > MAX_KEPT_RECORD_STORES:
                    self.record_stores.popitem(last=False)
        return records.append_result(record)

    def close_observers(self) -> None:
        close_observers(self.observers)


__all__ = ["ItemScenarioStorage"]
