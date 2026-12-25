"""Scenario storage that keeps each scenario's records as record items of the deployment's data store.

``ItemScenarioStorage`` is the base of the two bundled storages, ``SQLiteScenarioStorage`` and
``PostgresScenarioStorage``. It holds what both give each scenario: the data store, the observers of the
deployment's storage events, and the deployment's task import.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from threading import Event, Lock, get_ident
from typing import TypeVar

from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord
from reef.storage.data.items import ScenarioArchivedError
from reef.storage.data.store import DataStore
from reef.storage.scenario.observer import CommitObserver, RecordObserver, close_observers, notify_accepted
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.records import AppendResult, RecordConflictError, RecordStore
from reef.storage.scenario.samples import SampleStore
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore
from reef.storage.scenario.task_import import TaskImport

#: What a write to the record store of a scenario returns (``ItemScenarioStorage.written_records``).
Written = TypeVar("Written")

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


class GroupWriteError(ReefError):
    """A write of several records of one scenario that failed.

    Values: the message names the scenario and the number of records. ``__cause__`` is the error of the write.

    Purpose: ``ItemScenarioStorage.append_group`` raises it, and ``append_record`` takes it in the same call. Each
    call of the write then appends its own record alone, so an error reaches only the call whose record gives it.
    """


@dataclass(eq=False)
class WaitingRecord:
    """One call of ``ItemScenarioStorage.append_record`` among the calls of its scenario.

    Values: ``record`` is the record of the call. ``leads`` is whether the call writes the waiting records, its own
    first: the first call of a scenario does, and the others wait until ``woken`` is set, by the call that wrote
    before them, or that an interruption ended before it wrote. ``result`` is then what the store answered for
    ``record``, when that call stored it. Else ``leads`` says what the call does: with True it writes next; with
    False it appends its own record alone, because the write that took it did not store it.
    """

    record: AgentRecord
    woken: Event = field(default_factory=Event)
    result: AppendResult | None = None
    leads: bool = False


def appended_many(store: RecordStore, records: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
    """What ``store`` answers for the append of ``records`` in one write."""
    return store.append_many(records)


def stored_new(store: RecordStore, records: Sequence[AgentRecord]) -> tuple[AppendResult | None, ...]:
    """What ``store`` answers for each of ``records`` that one write stored, and None for each other one
    (``ItemRecordStore.store_new``). Only the record store of items stores records without a read of the stored
    ones and without a word to the observers; ``TypeError`` for another store."""
    if not isinstance(store, ItemRecordStore):
        raise TypeError(f"a write of several records needs the record store of items, not {type(store).__name__}")
    return store.store_new(records)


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
      by the next write (``store_new_records``).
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
        write takes every waiting record, at most ``MAX_GROUPED_RECORDS``, in one ``store_new_records``: one read
        of the scenario and one transaction for all of them. A call alone waits for no other call, and each call
        returns only after its record is stored.

        A write of several stores the new records and reads no stored one. The call of a record that the write did
        not store, a retry, appends it alone and so reads the stored record itself: what that read does cannot reach
        another call. The call that wrote gives the stored records to the observers once it kept the answers of
        the store, so an interruption of an observer ends that call alone, and each other call still gets the
        answer for its record.

        When a write of several fails, each of its calls appends its own record alone, also the call that wrote.
        So each call gets the outcome of its own record: a record that the store refuses
        (``REFUSED_RECORD_ERRORS``) fails only its own call. Another error of the write is logged, because the
        calls that append alone need not meet it again.

        A call from a thread that writes, such as one of an observer, appends alone, whatever its scenario: two
        threads that write cannot wait for each other. A call that ends early, as by ``KeyboardInterrupt``, at any
        point after it joined the waiting calls, leaves them and passes on what it owed them (``end_record_write``).
        """
        scenario = record.scenario
        mine = WaitingRecord(record)
        group: list[WaitingRecord] = []
        results: tuple[AppendResult | None, ...] = ()
        waits = False
        try:
            with self.record_writes_lock:
                is_nested = get_ident() in self.writing_threads
                if not is_nested:
                    waiting = self.record_writes.get(scenario)
                    if waiting is None:
                        mine.leads = True
                        # One step puts the queue with the call in it: no queue is ever there without a call.
                        self.record_writes[scenario] = deque([mine])
                    else:
                        waiting.append(mine)
                        waits = True
            if is_nested:
                return self.append_alone(scenario, record)
            if waits:
                mine.woken.wait()
                if mine.result is not None:
                    return mine.result
                if not mine.leads:
                    return self.append_alone(scenario, record)
            # This thread writes. Its own call is the oldest that waits.
            with self.record_writes_lock:
                waiting = self.record_writes[scenario]
                while waiting and len(group) < MAX_GROUPED_RECORDS:
                    # In the group first: a call that an interruption leaves in both is woken, and none is lost.
                    group.append(waiting[0])
                    waiting.popleft()
                self.writing_threads.add(get_ident())
            if len(group) == 1:
                results = self.append_records(scenario, [record])
            else:
                try:
                    results = self.append_group(scenario, [call.record for call in group])
                except GroupWriteError as failed:
                    # Each call of the group appends its own record alone. The call of a refused record gets its
                    # error then; another error of the write may reach no call.
                    if not isinstance(failed.__cause__, REFUSED_RECORD_ERRORS):
                        logger.warning("%s; each of its calls appends alone", failed, exc_info=failed.__cause__)
                # After the answers are kept: an interruption of an observer then ends this call alone, and each
                # other call of the group still gets the answer for its record.
                notify_accepted(self.record_observers, [result for result in results if result is not None])
        finally:
            self.end_record_write(scenario, mine, group, results)
        stored = results[0] if results else None
        return self.append_alone(scenario, record) if stored is None else stored

    def end_record_write(
        self,
        scenario: str,
        mine: WaitingRecord,
        group: Sequence[WaitingRecord],
        results: Sequence[AppendResult | None],
    ) -> None:
        """End the part of the call ``mine`` in the writes of ``scenario``, however the call ends.

        ``group`` holds the calls whose records the call took to write, its own first, and ``results`` what the
        write answered for each; it is empty when the write failed or did not run. A call that took
        a group is no writer any more, gives each other call of the group its result and wakes it, and lets the
        oldest waiting call write next. A call that still waits, because an interruption ended it, leaves the
        queue first, and when it was the one to write, the call behind it writes in its place. A call that another
        write took, or that never waited, owes nothing.
        """
        with self.record_writes_lock:
            waiting = self.record_writes.get(scenario)
            # The call ends, so it must not stay in the queue: not when its wait was interrupted, and not when an
            # interruption came between its entry into the group and its exit from the queue.
            still_waits = waiting is not None and any(call is mine for call in waiting)
            if waiting is not None and still_waits:
                waiting.remove(mine)
            hands_over = bool(group) or (still_waits and mine.leads)
            if group:
                self.writing_threads.discard(get_ident())
            if hands_over and waiting is not None:
                if waiting:
                    waiting[0].leads = True
                    waiting[0].woken.set()
                else:
                    self.record_writes.pop(scenario)
        for index, call in enumerate(group):
            if call is not mine:
                call.result = results[index] if index < len(results) else None
                call.woken.set()

    def append_alone(self, scenario: str, record: AgentRecord) -> AppendResult:
        """Append ``record`` of ``scenario`` by itself (``append_records``), as a thread that writes: an append that
        an observer makes meanwhile does not wait."""
        writer = get_ident()
        # True until the look: a call that ends before it must not take out what an outer write put in.
        is_nested = True
        try:
            with self.record_writes_lock:
                is_nested = writer in self.writing_threads
                self.writing_threads.add(writer)
            return self.append_records(scenario, [record])[0]
        finally:
            if not is_nested:
                with self.record_writes_lock:
                    self.writing_threads.discard(writer)

    def append_group(self, scenario: str, records: Sequence[AgentRecord]) -> tuple[AppendResult | None, ...]:
        """``store_new_records`` for the calls that one write of several takes. A failed write raises
        ``GroupWriteError`` from its error: that error can be the error of the record of any call."""
        try:
            return self.store_new_records(scenario, records)
        except Exception as error:
            raise GroupWriteError(f"a write of {len(records)} records of scenario {scenario!r} failed") from error

    def append_records(self, scenario: str, records: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
        """Append ``records``, which are records of ``scenario``, in one write, and return the answer of the store for
        each, in their order (``RecordStore.append_many``, in ``written_records``)."""
        return self.written_records(scenario, partial(appended_many, records=records))

    def store_new_records(self, scenario: str, records: Sequence[AgentRecord]) -> tuple[AppendResult | None, ...]:
        """Store those of ``records``, which are records of ``scenario``, that the scenario does not hold, in one
        write. Return for each record the answer of the store when this write stored it, and None when it did not:
        the scenario held a record of its ID, or an earlier one of ``records`` has it
        (``ItemRecordStore.store_new``, in ``written_records``). No stored record is read, and the observers are
        not told: the caller tells them once it kept the answers."""
        return self.written_records(scenario, partial(stored_new, records=records))

    def written_records(self, scenario: str, write: Callable[[RecordStore], Written]) -> Written:
        """What ``write`` returns for the record store of ``scenario``.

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
                return write(kept)
        stored = self.stored_records(scenario)
        if stored is None:
            # The storage holds no settings of the scenario: the records go the way of a session, all or none.
            with closing(self.open(scenario)) as session:
                return write(session.records)
        if stored.owner != scenario:
            with self.record_stores_lock:
                self.record_stores[scenario] = stored
                self.record_stores.move_to_end(scenario)
                if len(self.record_stores) > MAX_KEPT_RECORD_STORES:
                    self.record_stores.popitem(last=False)
        return write(stored)

    def close_observers(self) -> None:
        close_observers(self.observers)


__all__ = ["ItemScenarioStorage"]
