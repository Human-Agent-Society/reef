"""Scenario storage that keeps each scenario's records as record items of the deployment's data store.

``ItemScenarioStorage`` is the base of the two bundled storages, ``SQLiteScenarioStorage`` and
``PostgresScenarioStorage``. It holds what both give each scenario: the data store, the observers of the
deployment's storage events, and the deployment's task import.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from collections.abc import Sequence
from contextlib import closing, suppress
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
#: What an append raises for the record itself: other content for its ID, or a value that is no JSON or that the parse
#: of its messages does not take. In a write of several records, such an error can come from the record of any call.
#: The call of that record gets it again when it appends alone, so the failed write of several is not logged.
REFUSED_RECORD_ERRORS = (
    RecordConflictError,
    ValueError,
    TypeError,
    AttributeError,
    LookupError,
    RecursionError,
)

logger = logging.getLogger(__name__)


class GroupWriteError(Exception):
    """A write of several records of one scenario that failed.

    Values: the message names the scenario and the number of records. ``__cause__`` is the error of the write.

    Purpose: ``ItemScenarioStorage.append_group`` raises it, and ``append_record`` takes it in the same call. Each
    call of the write then appends its own record alone, so an error reaches only the call whose record gives it.
    """


@dataclass(eq=False)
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


class ItemScenarioStorage(ScenarioStorage, ABC):
    """Scenario storage whose records are record items of ``data`` (RFC #1219).

    Values: ``data`` is the deployment's data store. ``observers`` is a tuple of zero or more commit observers, in
    notification order; each session gives them its commits, and gives its records that were inserted for the first
    time to those that are ``RecordObserver`` (``record_observers``). ``task_import`` is the deployment's task
    import, or None. ``record_stores`` maps a scenario to its ``ItemRecordStore``, at most ``MAX_KEPT_RECORD_STORES``
    entries from the least to the most recently used, for scenarios with an owner other than their own name;
    ``record_stores_lock`` guards it. ``record_writes`` has a key for each scenario whose records a thread
    writes, or is about to write: the calls that wait for the next write, the oldest first. ``writing_threads`` holds
    the identifiers (``threading.get_ident``) of the threads that write now. ``record_writes_lock`` guards both.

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
        self.record_writes: dict[str, deque[WaitingRecord]] = {}
        self.writing_threads: set[int] = set()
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

        When a write of several fails, each of its calls appends its own record alone, also the call that wrote. So
        each call gets the outcome of its own record: a record that the store refuses (``REFUSED_RECORD_ERRORS``), or
        a retried record whose stored content cannot be read, fails only its own call. Another error of the write is
        logged. A record that the failed write stored is then a retry for its call, which gets ``inserted=False``.
        A call from a thread that writes, such as one of an observer, appends alone, whatever its scenario: two
        threads that write cannot wait for each other. A call whose wait is interrupted, as by
        ``KeyboardInterrupt``, leaves the calls that wait (``leave_record_write``).
        """
        scenario = record.scenario
        mine = WaitingRecord(record)
        with self.record_writes_lock:
            is_nested = get_ident() in self.writing_threads
            leads = not is_nested and scenario not in self.record_writes
            if not is_nested:
                self.record_writes.setdefault(scenario, deque()).append(mine)
        if is_nested:
            return self.append_records(scenario, [record])[0]
        if not leads:
            try:
                mine.woken.wait()
            except BaseException:
                # The wait was interrupted. The call must not stay where a write would give it the lead.
                self.leave_record_write(scenario, mine)
                raise
            if mine.result is not None:
                return mine.result
            if not mine.leads:
                return self.append_records(scenario, [record])[0]
        # This thread writes. Its own call is the oldest that waits.
        with self.record_writes_lock:
            waiting = self.record_writes[scenario]
            group = [waiting.popleft() for _ in range(min(len(waiting), MAX_GROUPED_RECORDS))]
            self.writing_threads.add(get_ident())
        results: tuple[AppendResult, ...] | None = None
        try:
            results = self.append_group(scenario, [call.record for call in group])
        except GroupWriteError as failed:
            if not isinstance(failed.__cause__, REFUSED_RECORD_ERRORS):
                logger.warning("%s; each of its calls appends alone", failed, exc_info=failed.__cause__)
        finally:
            with self.record_writes_lock:
                self.writing_threads.discard(get_ident())
                if waiting:
                    waiting[0].leads = True
                    waiting[0].woken.set()
                else:
                    self.record_writes.pop(scenario)
            for index, call in enumerate(group):
                if call is not mine:
                    call.result = None if results is None else results[index]
                    call.woken.set()
        if results is None:
            return self.append_records(scenario, [record])[0]
        return results[0]

    def leave_record_write(self, scenario: str, call: WaitingRecord) -> None:
        """Take ``call``, whose wait was interrupted, out of the calls that wait for a write of ``scenario``.

        A call that a write already took stays in that write: its record is stored, and nothing waits for the call.
        A call that still waits leaves the queue. When it was told to write next, the next waiting call writes in
        its place, or the scenario has no writer again.
        """
        with self.record_writes_lock:
            waiting = self.record_writes.get(scenario)
            if waiting is None or not any(entry is call for entry in waiting):
                return
            waiting.remove(call)
            if not call.leads:
                return
            if waiting:
                waiting[0].leads = True
                waiting[0].woken.set()
            else:
                self.record_writes.pop(scenario)

    def append_group(self, scenario: str, records: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
        """``append_records`` for the calls that one write takes. A failed write of one record raises its error. A
        failed write of several raises ``GroupWriteError`` from its error: that error can be the error of the record
        of any call, also after the store wrote the records."""
        try:
            return self.append_records(scenario, records)
        except Exception as error:
            if len(records) == 1:
                raise
            raise GroupWriteError(f"a write of {len(records)} records of scenario {scenario!r} failed") from error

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
            # The storage holds no settings of the scenario: the records go the way of a session, all or none.
            with closing(self.open(scenario)) as session:
                return session.records.append_many(records)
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
