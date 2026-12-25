"""Scenario storage that keeps each scenario's records as record items of the deployment's data store.

``ItemScenarioStorage`` is the base of the two bundled storages, ``SQLiteScenarioStorage`` and
``PostgresScenarioStorage``. It holds what both give each scenario: the data store, the observers of the
deployment's storage events, and the deployment's task import.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from threading import Event, Lock, get_ident

from reef.protocol.records import AgentRecord
from reef.storage.data.items import ScenarioArchivedError
from reef.storage.data.store import DataStore
from reef.storage.scenario.observer import CommitObserver, RecordObserver, close_observers
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.records import AppendResult, RecordConflictError
from reef.storage.scenario.samples import SampleStore
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore
from reef.storage.scenario.task_import import TaskImport

#: The most scenarios whose record store ``ItemScenarioStorage.append_record`` keeps. An entry holds no connection.
MAX_KEPT_RECORD_STORES = 1024
#: The most records of one scenario that ``ItemScenarioStorage.append_record`` writes at once.
MAX_GROUPED_RECORDS = 32


@dataclass
class WaitingRecord:
    """One call of ``ItemScenarioStorage.append_record`` that waits for a write of its scenario.

    Values: ``record`` is the record of the call. ``woken`` is set once, by the thread that wrote before it.
    ``result`` is then what the store answered for ``record``, when that thread wrote it. Else ``leads`` says what
    the call does: with True it writes the waiting records, its own first; with False it appends its own record
    alone, because the write that held it failed.
    """

    record: AgentRecord
    woken: Event = field(default_factory=Event)
    result: AppendResult | None = None
    leads: bool = False


@dataclass
class RecordWrites:
    """The appends of one scenario while a thread writes its records.

    Values: ``writer`` is the identifier of the thread that writes now (``threading.get_ident``), or 0 between the
    end of a write and the start of the next. ``waiting`` holds the calls that wait for the next write, the oldest
    first. The oldest writes next, and takes its own record and those behind it.

    Purpose: ``ItemScenarioStorage.append_record`` makes one when a scenario has no writer and removes it when no
    call waits.
    """

    writer: int
    waiting: deque[WaitingRecord] = field(default_factory=deque)


class ItemScenarioStorage(ScenarioStorage, ABC):
    """Scenario storage whose records are record items of ``data`` (RFC #1219).

    Values: ``data`` is the deployment's data store. ``observers`` is a tuple of zero or more commit observers, in
    notification order; each session gives them its commits, and gives its records that were inserted for the first
    time to those that are ``RecordObserver`` (``record_observers``). ``task_import`` is the deployment's task
    import, or None. ``record_stores`` maps a scenario to its ``ItemRecordStore``, at most ``MAX_KEPT_RECORD_STORES``
    entries from the least to the most recently used, for scenarios with an owner other than their own name;
    ``record_stores_lock`` guards it. ``record_writes`` maps a scenario to the appends that wait while one thread
    writes its records; ``record_writes_lock`` guards it.

    Operations:

    - ``prepare_scenario(scenario)`` sets the owner of a scenario that has none to the scenario's name, then runs
      ``task_import`` for the owner, when it is set. An identical import changes nothing.
    - ``sample_store(scenario, session)`` is the store of the items of the scenario's owner that the scenario uses,
      with the training state of ``session``.
    - ``append_record(record)`` appends without a session: the record store needs only the scenario's owner and
      generation (``stored_records``). Calls for one scenario that come while a thread writes are written together
      by the next write (``append_records``).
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
        self.record_writes: dict[str, RecordWrites] = {}
        self.record_writes_lock = Lock()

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
        """``ScenarioStorage.append_record`` without a session, for all the calls of a scenario that wait.

        One thread at a time writes the records of a scenario. A call that comes meanwhile waits, and the next
        write takes every waiting record, at most ``MAX_GROUPED_RECORDS``, in one ``append_records``: one read of
        the scenario and one transaction for all of them. A call alone waits for no other call, and each call
        returns only after its record is stored.

        When the store refuses a record of a write of several (``RecordConflictError``, ``ValueError``), each of
        their calls appends its own record alone, so that only the call of the refused record fails. When the
        write fails otherwise, the call that wrote raises the error and the others append alone. A call from the
        thread that writes, such as one of an observer, appends alone and does not wait for itself.
        """
        scenario = record.scenario
        mine = WaitingRecord(record)
        with self.record_writes_lock:
            writes = self.record_writes.get(scenario)
            if writes is not None and writes.writer == get_ident():
                writes = None
                leads = False
            elif writes is None:
                writes = self.record_writes[scenario] = RecordWrites(get_ident())
                writes.waiting.append(mine)
                leads = True
            else:
                writes.waiting.append(mine)
                leads = False
        if writes is None:
            return self.append_records(scenario, [record])[0]
        if not leads:
            mine.woken.wait()
            if mine.result is not None:
                return mine.result
            if not mine.leads:
                return self.append_records(scenario, [record])[0]
        # This thread writes. Its own call is the oldest that waits.
        with self.record_writes_lock:
            writes.writer = get_ident()
            group = [writes.waiting.popleft() for _ in range(min(len(writes.waiting), MAX_GROUPED_RECORDS))]
        results: tuple[AppendResult, ...] | None = None
        try:
            try:
                results = self.append_records(scenario, [waiting.record for waiting in group])
            except (RecordConflictError, ValueError):
                if len(group) == 1:
                    raise
        finally:
            with self.record_writes_lock:
                writes.writer = 0
                if writes.waiting:
                    writes.waiting[0].leads = True
                    writes.waiting[0].woken.set()
                else:
                    self.record_writes.pop(scenario)
            for index, waiting in enumerate(group):
                if waiting is not mine:
                    waiting.result = None if results is None else results[index]
                    waiting.woken.set()
        if results is None:
            return self.append_records(scenario, [record])[0]
        return results[0]

    def append_records(self, scenario: str, records: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
        """Append ``records``, which are records of ``scenario``, in one write, and return the answer of the store for
        each, in their order (``ItemRecordStore.append_many``).

        It keeps the record store of a scenario with an owner other than its own name: such an owner does not change
        (``ScenarioRegistry.check_owner_change``). The default owner can still change, so each write reads it.

        The data store checks the generation of a kept record store. When the generation ended, the write reads the
        scenario again, once. That check does not find each archived scenario: an append of another process during the
        archive can make a new generation, which nothing ends. So each write also asks ``holds_scenario``."""
        with self.record_stores_lock:
            kept = self.record_stores.get(scenario)
            if kept is not None:
                self.record_stores.move_to_end(scenario)
        if kept is not None and self.holds_scenario(scenario):
            with suppress(ScenarioArchivedError):
                return kept.append_many(records)
        stored = self.stored_records(scenario)
        if stored is None:
            # The storage holds no settings of the scenario: each record goes the way of a session.
            return tuple(ScenarioStorage.append_record(self, record) for record in records)
        if stored.owner != scenario:
            with self.record_stores_lock:
                self.record_stores[scenario] = stored
                self.record_stores.move_to_end(scenario)
                if len(self.record_stores) > MAX_KEPT_RECORD_STORES:
                    self.record_stores.popitem(last=False)
        return stored.append_many(records)

    def close_observers(self) -> None:
        close_observers(self.observers)


__all__ = ["ItemScenarioStorage"]
