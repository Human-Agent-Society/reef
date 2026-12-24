"""Work queues: the one protocol through which control gives work to the samples, training and evaluation services.

A producer submits ``NewWork``. The queue stores a ``WorkItem`` (see ``reef.core.work.queue``).
A worker takes the oldest item it can take, holds a lease on it while it works,
extends the lease, adds progress, and finishes or fails it. An item whose lease expires goes back to the queue,
so another worker continues it. A worker that stops gives its items back (``give_back``); such an attempt does not
count toward the attempts that the queue allows, so restarts of a service do not fail a long item. Readers find changes by ``changed_sequence``. The item ID is a function of the
item's inputs, so work that runs again writes the same result.

Two fields order the work:

- Items with the same ``serial_key`` run one at a time, in ``created_sequence`` order: a worker can take one only
  when every earlier item with that key is final. The training jobs of one trainer use this.
- A worker can take an item only at or after its ``available_at`` time. A polling item uses this to wait.

A worker can also keep the log lines of each attempt of an item (``WorkQueue.logs``). They go with the item when
``WorkQueue.maintenance`` deletes it.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import ClassVar, Literal

FairGroup = Literal["scenario", "id_prefix"]

from reef.core.work.queue import HELD_STATES, OPEN_STATES, WORK_STATES, NewWork, WorkItem, WorkLogLine
from reef.protocol.base import JsonValue, ReefError, require_integer, require_text

logger = logging.getLogger(__name__)


class WorkConflictError(ReefError):
    """An item with the same ID exists with a different payload."""


class WorkLeaseLostError(ReefError):
    """The worker no longer holds the lease of the item, so it must stop work on it."""


class WorkLogs(ABC):
    """The log lines of the attempts of the items in one store's work queues.

    Values: the state is a finite set of ``WorkLogLine`` values. Each line belongs to one attempt (from 1) of one
    item ``(queue, id)``, and no two lines of one attempt have the same ``number``. The lines of an item go when
    ``WorkMaintenance.delete_final`` deletes the item.

    Purpose: a worker keeps the lines of the attempt that it runs (``append``, through ``reef.execution.work_logs``);
    readers read them (``read``).
    """

    @abstractmethod
    def append(
        self,
        queue: str,
        item_id: str,
        attempt: int,
        lines: Sequence[WorkLogLine],
        *,
        created_sequence: int | None = None,
    ) -> None:
        """Keep ``lines`` as log lines of attempt ``attempt`` (from 1) of the item. A line whose number already exists
        in the attempt keeps the stored line, so retrying a timed-out write is safe; the Data Service raises
        ``WorkConflictError`` if the new line differs. A flush can follow completion. Discard lines for a deleted
        item and, with a creation sequence, for a replaced one.
        """

    @abstractmethod
    def read(
        self, queue: str, item_id: str, attempt: int, *, after: int = -1, limit: int = 500
    ) -> tuple[WorkLogLine, ...]:
        """Up to ``limit`` log lines of attempt ``attempt`` of the item with a number above ``after``, in number
        order. ``limit`` is 1 to 1000 and ``after`` is from -1; ``ValueError`` otherwise."""


#: The error of an item whose lease expired (``WorkMaintenance.requeue_expired``). A reader of a failed item compares
#: its error with it to know that the item's last worker stopped holding it.
LEASE_EXPIRED_ERROR = "the worker's lease expired"


class WorkMaintenance(ABC):
    """The two sweeps over all the queues of one store: return expired work, and delete old final items.

    Values: an instance changes the items of the one ``WorkQueue`` that holds it (``WorkQueue.maintenance``). It
    uses the attempt settings of that queue.

    Purpose: a worker returns expired work before it takes an item (``requeue_expired``); control deletes old final
    items (``delete_final``).
    """

    @abstractmethod
    def requeue_expired(self, *, now: float | None = None) -> tuple[WorkItem, ...]:
        """Return each held item whose lease expired to ``queued``, or make it ``failed``, ended at ``now``, when it
        has no attempts left; return the changed items. Each changed item has the error ``LEASE_EXPIRED_ERROR``."""

    @abstractmethod
    def delete_final(self, *, finished_before: float, keep: Mapping[str, Collection[str]] | None = None) -> int:
        """Delete final items whose ``ended_at`` is before ``finished_before``, and their log lines; return how many
        items. ``keep`` maps a queue to the IDs of its items that stay, for a caller that could not yet finish what
        it does before an item goes.

        A reader of a final item, such as the trainer of a job, reads it within the retention that control keeps,
        so a deleted item is one that no reader needs.
        Keep each scenario's newest serving request: its status remains readable until another selection replaces it.
        """


@dataclass(frozen=True)
class WorkBacklog:
    """The open items of one queue at one moment, by whether a worker can take them.

    Values: ``ready``, ``waiting`` and ``held`` are ints from 0. Each item that is not final is in exactly one of them.

    - ``ready`` items are those that ``WorkQueue.take`` can assign at that moment. No two of them have the same
      ``serial_key``, so workers with enough free slots can hold all of them at once.
    - ``waiting`` items are the other queued items: their ``available_at`` is later, or an earlier item with their
      ``serial_key`` is not final.
    - ``held`` items are ``assigned`` or ``running``. An item whose lease expired is held until a worker returns it
      (``WorkMaintenance.requeue_expired``).

    ``oldest_ready_age_seconds`` is the longest time that a ready item has been available, a finite number from 0. It
    is None exactly when ``ready`` is 0.

    Work that its producer holds back is not open and not counted, such as an evaluation rollout that waits for sandbox
    capacity.

    Purpose: ``WorkQueue.backlog`` makes it. A deployment reads it to choose its number of workers: ``ready + held`` is
    the number of slots that have work now.
    """

    ready: int
    waiting: int
    held: int
    oldest_ready_age_seconds: float | None

    def __post_init__(self) -> None:
        for count, name in ((self.ready, "ready"), (self.waiting, "waiting"), (self.held, "held")):
            require_integer(count, name, minimum=0)
        age = self.oldest_ready_age_seconds
        if (age is None) != (self.ready == 0):
            raise ValueError("oldest_ready_age_seconds is None exactly when ready is 0")
        if age is not None and (not math.isfinite(age) or age < 0):
            raise ValueError("oldest_ready_age_seconds is a finite number from 0")


class WorkQueue(ABC):
    """A set of work queues in one store.

    Values: the state is a finite set of ``WorkItem`` values with distinct ``(queue, id)`` pairs, and a sequence
    counter that numbers every change across the store except lease-only extensions (``extend_lease``).
    ``lease_seconds`` is the lease length that ``take`` and ``extend_lease`` give. A worker can take one item of a
    queue ``max_attempts[queue]`` times, or ``default_attempts`` times for a queue that ``max_attempts`` does not
    name; each is a positive int. An attempt that its worker gave back (``give_back``) is not one of these times.

    ``logs`` keeps the log lines of the attempts. ``maintenance`` returns expired work and deletes old final items.

    Purpose: control and the services add work (``append``, ``request``); workers take, extend, progress, finish,
    fail and give it back; readers follow it (``read_changes``, ``read``) and record facts about it
    (``write_metadata``); a producer queues a final item again (``retry``).

    A held mutation requires an assigned or running item held by the given worker through the operation's time.
    With ``claim=None``, only the worker's lease and any supplied ``attempt`` constrain the mutation.
    With the item returned by ``take`` as ``claim``, its creation sequence and attempt must also match.
    When an operation accepts both ``claim`` and ``attempt``, both constraints apply. The queue checks them under
    the write lock. A missing item, invalid lease, or mismatch raises ``WorkLeaseLostError`` without mutation.
    """

    #: Store access failures that can also prevent cleanup after a queue operation failed.
    unavailable_errors: ClassVar[tuple[type[Exception], ...]] = (OSError,)
    #: The log lines of the attempts of the items.
    logs: WorkLogs
    #: The sweeps that return expired work and delete old final items.
    maintenance: WorkMaintenance

    def __init__(
        self,
        *,
        lease_seconds: float = 60.0,
        max_attempts: Mapping[str, int] | None = None,
        default_attempts: int = 3,
    ) -> None:
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds is a positive number")
        self.lease_seconds = float(lease_seconds)
        self.max_attempts: dict[str, int] = dict(max_attempts or {})
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in self.max_attempts.values()):
            raise ValueError("max_attempts maps queue names to positive integers")
        if isinstance(default_attempts, bool) or not isinstance(default_attempts, int) or default_attempts < 1:
            raise ValueError("default_attempts is a positive integer")
        self.default_attempts = default_attempts

    def attempts_allowed(self, queue: str) -> int:
        """How many times a worker can take one item of ``queue``, without the attempts that a worker gave back."""
        return self.max_attempts.get(queue, self.default_attempts)

    def has_attempts_left(self, item: WorkItem) -> bool:
        """Whether a worker can take ``item`` again: fewer of its attempts than ``attempts_allowed`` of its queue
        ended otherwise than by ``give_back``. The attempt that holds a held item counts."""
        return item.attempt_count - item.stopped_attempt_count < self.attempts_allowed(item.queue)

    def current_time(self) -> float:
        """The time that this queue compares ``available_at`` and the leases with, in seconds since the epoch.

        A caller that delays an item adds the delay to this time, not to its own clock: the clocks of two hosts can
        differ. Each operation uses it when its ``now`` is None. The default is this process's clock.
        """
        return time.time()

    @abstractmethod
    def append(self, work: NewWork, *, now: float | None = None) -> WorkItem:
        """Add ``work`` as a queued item and return it. When an item with the same queue and ID exists, return it
        unchanged if its payload equals ``work.payload``, else raise ``WorkConflictError``."""

    def append_many(self, works: Sequence[NewWork], *, now: float | None = None) -> tuple[WorkItem, ...]:
        """Add each item of ``works`` as ``append`` does and return the stored items in the same order."""
        moment = self.current_time() if now is None else float(now)
        return tuple(self.append(work, now=moment) for work in works)

    @abstractmethod
    def request(
        self,
        queue: str,
        scenario: str,
        kind: str,
        serial_key: str,
        payload: Mapping[str, JsonValue],
        *,
        available_at: float | None = None,
        now: float | None = None,
    ) -> WorkItem:
        """Ask for one run of the work that ``serial_key`` names; return the item that will do it.

        The items of ``serial_key`` share it, so they run one at a time, in order. An item reads the state that it
        works on when it runs. A queued coalescing item in the same queue, scenario, kind and serial key covers
        this request; append-mode items never do. A ``data_sync`` item must also name the same payload owner.
        Return a matching item with its ``available_at`` moved to this request's (``now`` when None) if earlier. Otherwise add a
        queued item with the ID ``<serial_key>:<n>``, where ``n`` is the store's next change sequence, which no
        earlier item used, and return it. The look and the add are one change, so two requests at once add one item.
        """

    @abstractmethod
    def take(
        self,
        queue: str,
        worker_id: str,
        kinds: Sequence[str],
        *,
        now: float | None = None,
        run_scope: str | None = None,
        fair_group: FairGroup | None = None,
        item_ids: Collection[str] | None = None,
    ) -> WorkItem | None:
        """Assign a queued item of ``queue`` that ``worker_id`` can take and return it, or None when there is none.

        A worker can take an item when its ``kind`` is in ``kinds``, its ``available_at`` is not after ``now``,
        and every item with the same ``serial_key`` and a lower ``created_sequence`` is final. With ``item_ids``,
        its ``id`` must also be one of them. When ``fair_group``
        is None, takes the eligible item with the lowest queue order (``created_sequence``, or the requeue sequence
        set by ``requeue_at_back``). When ``fair_group`` is ``"scenario"``
        or ``"id_prefix"`` (the substring before the first ``":"`` of ``item_id``), prefers the group with the fewest
        ``assigned`` or ``running`` items in ``queue``, breaking ties by lowest queue order. The item becomes
        ``assigned``, with ``worker_id``, ``lease_expires_at = now + lease_seconds``, and one more attempt. Its
        ``started_at`` becomes ``now`` when it has none, so it stays the time of the first take. A nonempty run_scope
        identifies the worker's local runs in this assignment (WorkItem.run_scope).
        """

    @abstractmethod
    def extend_lease(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        """Set ``lease_expires_at`` to the later of its value and ``now + lease_seconds`` when ``worker_id`` holds the
        item, without changing ``changed_sequence``; else raise ``WorkLeaseLostError``. So an extension never shortens
        a lease, also when the clock was set back."""

    @abstractmethod
    def start(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        """Change the held item from ``assigned`` to ``running``; ``WorkLeaseLostError`` when ``worker_id`` does not
        hold it. A running item stays running."""

    @abstractmethod
    def append_progress(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        progress: Mapping[str, JsonValue],
        *,
        number: int,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        """Append ``progress`` as progress number ``number`` (0-based) of the held item. Adding a number that the
        item already has changes nothing, so a worker that continues the item can report again safely; a number
        beyond the next one raises ``ValueError``. Raise ``WorkLeaseLostError`` unless ``worker_id`` holds the item
        and, if specified, ``attempt`` equals its attempt count."""

    @abstractmethod
    def finish(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        result: Mapping[str, JsonValue],
        *,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        """Make the held item ``finished`` with ``result``, ended at ``now``; ``WorkLeaseLostError`` when ``worker_id``
        does not hold it."""

    @abstractmethod
    def fail(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        error: str,
        *,
        retryable: bool,
        now: float | None = None,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
        available_at: float | None = None,
        requeue_at_back: bool = False,
    ) -> WorkItem:
        """End the held attempt with ``error``: the item becomes ``queued`` when ``retryable`` and it has attempts
        left, else ``failed``, ended at ``now``. When requeued, ``available_at`` (a finite time) delays the next take
        and ``requeue_at_back=True`` moves the item to the back of the queue order without changing
        ``created_sequence``. ``metadata``
        sets those keys in the same change, in either state, so no other end of the attempt sets them. The queue
        reserves RUN_SCOPE for take: a ``metadata`` with it raises ValueError. Raise ``WorkLeaseLostError`` unless
        ``worker_id`` holds the item and, if specified, ``attempt`` equals its attempt count."""

    @abstractmethod
    def give_back(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        *,
        now: float | None = None,
        available_at: float | None = None,
        error: str = "the worker stopped",
        deferred: bool = False,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        final: bool = False,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem:
        """End the held attempt without a result: the item becomes ``queued`` with ``error``, a non-empty text, and one
        more ``stopped_attempt_count``. A worker takes it again from ``available_at``, a finite time, or at once when
        it is None. The attempt does not count toward the attempts that the queue allows. A worker that stops gives
        an item back with the defaults. With ``deferred``, the work found no capacity, and the same change also adds
        one to ``metadata[DEFERRED_ATTEMPTS]`` (``WorkItem.deferred_attempt_count``). With ``final``, the item becomes
        ``failed`` and ended now in place of ``queued``, and keeps ``available_at``: no worker takes it until its
        producer queues it again (``retry``). ``metadata`` sets those keys in the same change. Raise
        ``WorkLeaseLostError`` unless ``worker_id`` holds the item and, if specified, ``attempt`` equals its attempt
        count."""

    @abstractmethod
    def cancel(self, queue: str, item_id: str, error: str) -> WorkItem | None:
        """Make an item that is not final ``failed`` with ``error``, ended now, for the producer that added it. A
        worker that held it gets ``WorkLeaseLostError`` at its next call and stops. Return the item, or None when it
        does not exist; a final item does not change."""

    @abstractmethod
    def cancel_items(self, queue: str, item_ids: Sequence[str], error: str) -> int:
        """Cancel each item of ``item_ids`` in ``queue`` as ``cancel`` does, and return the number of items that
        changed. The changes get their numbers in the order of ``item_ids``. An ID that names no item, a final item
        and a repeated ID change nothing. The call is not atomic: an error can leave some of the items cancelled, and
        a second call cancels the rest. A producer with many items calls it in place of one ``cancel`` for each
        item, which takes one transaction for each item."""

    @abstractmethod
    def relabel_failed(
        self, queue: str, item_id: str, error: str, metadata: Mapping[str, JsonValue]
    ) -> WorkItem | None:
        """Give a ``failed`` item ``error``, a non-empty text, and set the keys of ``metadata`` in its metadata, in one
        change, for the producer that added it: the producer learns later what ended the item. The state, payload,
        progress, result, attempt counts and times do not change. Return the item, or None when it does not exist;
        an item that is not ``failed`` does not change. The queue reserves RUN_SCOPE for take: a ``metadata`` with it
        raises ValueError."""

    @abstractmethod
    def retry(
        self,
        queue: str,
        item_id: str,
        *,
        now: float | None = None,
        keep_deferrals: bool = False,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem | None:
        """Make a final item ``queued`` again, for the producer that added it, so that a worker takes it once more.

        The item keeps its payload, its progress, its ``started_at``, its attempt counts and its metadata except
        ``metadata[DEFERRED_ATTEMPTS]``: the retry can wait for capacity as often as a new item
        (``WorkItem.deferred_attempt_count`` is 0 again). With ``keep_deferrals``, it keeps that key too, in the same
        change: a producer that queues again an item that waited for capacity keeps its waits growing. ``metadata``
        sets those keys in the same change. It loses its result and its ``ended_at``, keeps the error
        of a failed item as its last error, and is available at ``now``. A worker can take it whatever its ``attempt_count`` is, so the item gets at least one more attempt;
        a retryable failure of that attempt queues it again only while ``has_attempts_left``. Return the item, or
        None when it does not exist; an item that is not final does not change.
        """

    @abstractmethod
    def write_metadata(
        self, queue: str, item_id: str, name: str, value: JsonValue, *, lease: WorkItem | tuple[str, int] | None = None
    ) -> WorkItem | None:
        """Set ``metadata[name]`` of the item to ``value``, whatever the item's state, and return the item; None
        when it does not exist.

        A reader of the item uses it to record a fact about the work that it learns after the item exists, such as
        the experiment run that records a training job (``reef.train.service.worker``). If ``lease`` gives a worker
        ID and an attempt count, or the work item of the claim, raise ``WorkLeaseLostError`` unless that attempt holds
        the item. The state, payload,
        progress, result, error and times do not change. When ``metadata[name]`` already equals
        ``value``, nothing changes; otherwise the change gets the next change sequence. ``name`` is a non-empty
        string.

        The queue reserves RUN_SCOPE for take. Setting it here raises ValueError.
        """

    @abstractmethod
    def read(self, queue: str, item_id: str) -> WorkItem | None:
        """The item, or None."""

    @abstractmethod
    @contextmanager
    def locked_item(self, queue: str, item_id: str) -> Iterator[WorkItem | None]:
        """Yield the current item or None. An existing row cannot change until the block exits.

        The caller may act on local state after checking the current item. The block must not call the queue. Keep
        it short: a database without row locks, such as SQLite, holds its write lock until the block exits.
        """

    def read_items(self, queue: str, item_ids: Sequence[str], *, payload: bool = True) -> tuple[WorkItem, ...]:
        """The items in ``queue`` in the order of ``item_ids``.

        Include one result per occurrence of an ID that exists in the queue. Skip missing IDs. Without ``payload``,
        each item has an empty payload, as for ``items``.
        """
        found = (self.read(queue, item_id) for item_id in item_ids)
        return tuple(item if payload else replace(item, payload={}) for item in found if item is not None)

    @abstractmethod
    def read_changes(
        self, queue: str, after_sequence: int, *, limit: int = 1000, payload: bool = True
    ) -> tuple[WorkItem, ...]:
        """The items of ``queue`` with ``changed_sequence > after_sequence``, in that order, at most ``limit``.
        Without ``payload``, each item has an empty payload, as for ``items``."""

    @abstractmethod
    def items(
        self,
        queue: str,
        *,
        scenario: str | None = None,
        kind: str | None = None,
        id_prefix: str | None = None,
        states: Collection[str] | None = None,
        payload: bool = True,
    ) -> tuple[WorkItem, ...]:
        """The items of ``queue``, optionally of one scenario and kind, in ``created_sequence`` order. ``id_prefix``,
        a non-empty string, keeps only the items whose ID starts with it; a store reads only those. ``states``, a
        non-empty collection of known work states, keeps only items in those states. Raise ``ValueError`` for another
        ``id_prefix`` or ``states``.

        Without ``payload``, each item has an empty payload: a store does not read the stored payloads. A reader of
        the states or the results of many items asks for this, so the read does not grow with the payloads. Such an
        item is not the stored one: do not add it to a queue again."""

    def prefix_state_counts(
        self, queue: str, *, scenario: str, kind: str, id_prefix: str, marker: str
    ) -> dict[str, tuple[int, str, bool]]:
        """Count items of the given queue, scenario, and kind whose IDs start with ``id_prefix``.

        For each state with matching items, return the count and the largest ID in code point order.
        The third field is true if a matching item in that state has the top-level metadata key
        ``marker`` with the Boolean value true.

        All arguments are non-empty strings. Only ``id_prefix`` can have surrounding spaces.
        Raise ValueError for an invalid argument.
        """
        check_prefix_state_counts(queue, scenario, kind, id_prefix, marker)
        counts: dict[str, tuple[int, str, bool]] = {}
        for item in self.items(queue, scenario=scenario, kind=kind, id_prefix=id_prefix):
            count, greatest, marked = counts.get(item.state, (0, "", False))
            counts[item.state] = (count + 1, max(greatest, item.id), marked or item.metadata.get(marker) is True)
        return counts

    def page(
        self,
        queue: str,
        *,
        scenario: str,
        state: str | None = None,
        before_sequence: int | None = None,
        limit: int = 50,
        kind: str | None = None,
    ) -> tuple[WorkItem, ...]:
        """Return up to ``limit`` items, newest first, of one scenario and optional state and kind.

        Exclude sequences at or above ``before_sequence`` when given. The limit is 1 to 1000;
        the cursor is positive. Raise ValueError for an invalid state, limit, or cursor.
        """
        check_page(state, before_sequence, limit)
        rows = self.items(queue, scenario=scenario, kind=kind)
        return tuple(
            item
            for item in reversed(rows)
            if (state is None or item.state == state)
            and (before_sequence is None or item.created_sequence < before_sequence)
        )[:limit]

    def counts(self, queue: str, *, scenario: str, kind: str | None = None) -> Mapping[str, int]:
        """Return each work state's non-negative item count for this queue and scenario, and of ``kind`` when given,
        including zero counts."""
        counts: dict[str, int] = dict.fromkeys(WORK_STATES, 0)
        for item in self.items(queue, scenario=scenario, kind=kind, payload=False):
            counts[item.state] += 1
        return counts

    def backlog(self, queue: str, *, kinds: Sequence[str] | None = None, now: float | None = None) -> WorkBacklog:
        """Count the open items of ``queue`` in every scenario, and of ``kinds`` only when given, at ``now``.

        An item is ready exactly when ``take`` with its kind can assign it at ``now``, so the clock and the serial
        order are those of ``take``. An earlier item of another kind also blocks its serial key. Without ``kinds``,
        count every kind; an empty ``kinds`` counts nothing, as ``take`` takes nothing. Raise ``ValueError`` for a
        string in place of a sequence. This default reads each open item without its payload; a store overrides it
        with one query.
        """
        check_kinds(kinds)
        moment = self.current_time() if now is None else float(now)
        ready = waiting = held = 0
        ages: list[float] = []
        open_serial_keys: set[str] = set()
        # In creation order, so an earlier open item of the same serial key comes first.
        for item in self.items(queue, states=OPEN_STATES, payload=False):
            blocked = item.serial_key in open_serial_keys
            if item.serial_key is not None:
                open_serial_keys.add(item.serial_key)
            if kinds is not None and item.kind not in kinds:
                continue
            if item.state in HELD_STATES:
                held += 1
            elif blocked or item.available_at > moment:
                waiting += 1
            else:
                ready += 1
                ages.append(moment - item.available_at)
        return WorkBacklog(
            ready=ready, waiting=waiting, held=held, oldest_ready_age_seconds=max(ages) if ages else None
        )


def check_kinds(kinds: object) -> None:
    """Raise ValueError for a string in place of a sequence of kinds (``WorkQueue.backlog``)."""
    if isinstance(kinds, str):
        raise ValueError("kinds is a sequence of kinds, not a string")


def check_id_prefix(id_prefix: object) -> None:
    """Raise ValueError unless ``id_prefix`` is a non-empty string."""
    if not isinstance(id_prefix, str) or not id_prefix:
        raise ValueError("id_prefix must be a non-empty string")


def check_states(states: object) -> tuple[str, ...]:
    """Raise ValueError unless ``states`` is a non-empty collection of known work states."""
    if isinstance(states, (str, bytes)) or not isinstance(states, Collection):
        raise ValueError("states must be a non-empty collection of work states")
    seen: list[str] = []
    for state in states:
        if not isinstance(state, str) or state not in WORK_STATES:
            raise ValueError("unknown work state")
        if state not in seen:
            seen.append(state)
    if not seen:
        raise ValueError("states must be a non-empty collection of work states")
    return tuple(seen)


def check_prefix_state_counts(queue: str, scenario: str, kind: str, id_prefix: str, marker: str) -> None:
    """Check the inputs of ``WorkQueue.prefix_state_counts``."""
    for value, name in ((queue, "queue"), (scenario, "scenario"), (kind, "kind"), (marker, "marker")):
        require_text(value, name)
    check_id_prefix(id_prefix)


def check_page(state: str | None, before_sequence: int | None, limit: int) -> None:
    """Raise ValueError for an unknown state, a limit outside 1 to 1000, or a cursor below 1 (``WorkQueue.page``)."""
    if state is not None and state not in WORK_STATES:
        raise ValueError("unknown work state")
    if not 1 <= limit <= 1000 or (before_sequence is not None and before_sequence < 1):
        raise ValueError("limit must be 1 to 1000 and before must be positive")


def check_log_page(after: int, limit: int) -> None:
    """Raise ValueError for ``after`` below -1 or ``limit`` outside 1 to 1000 (``WorkLogs.read``)."""
    if after < -1 or not 1 <= limit <= 1000:
        raise ValueError("after must be -1 or more and limit must be 1 to 1000")


def clock(now: float | None) -> float:
    """``now``, or the current time when it is None."""
    return time.time() if now is None else float(now)


#: The longest wait before retrying a lease extension after a transient failure, in seconds.
LEASE_RETRY_MAX_SECONDS = 2.0


class LeaseExtender:
    """Extends the lease of one held item every third of the lease, on a background thread, while its work runs.

    Values: ``queue`` holds the item; ``item`` is the item that ``worker_id`` holds; ``done`` ends the extension.
    The thread ends at ``stop`` or when the worker no longer holds the item, and then sets ``lease_lost``.
    After a transient failure that is not ``WorkLeaseLostError``, it logs the error and retries after
    ``min(LEASE_RETRY_MAX_SECONDS, queue.lease_seconds / 10)`` seconds until extension succeeds, ``stop`` runs,
    or the lease is lost.

    Purpose: a worker opens one around work that can take longer than the lease (``with LeaseExtender(...)``).
    """

    def __init__(self, queue: WorkQueue, item: WorkItem, worker_id: str) -> None:
        self.queue = queue
        self.item = item
        self.worker_id = worker_id
        self.done = threading.Event()
        #: Set when the worker no longer holds the item: another worker took it, or control cancelled it.
        self.lease_lost = threading.Event()
        self.thread = threading.Thread(target=self.run, name=f"reef-lease-{item.id}", daemon=True)

    def __enter__(self) -> LeaseExtender:
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def stop(self) -> None:
        self.done.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join()

    def run(self) -> None:
        normal_wait_seconds = self.queue.lease_seconds / 3
        retry_wait_seconds = min(LEASE_RETRY_MAX_SECONDS, self.queue.lease_seconds / 10)
        wait_seconds = normal_wait_seconds
        while not self.done.wait(wait_seconds):
            try:
                self.queue.extend_lease(self.item.queue, self.item.id, self.worker_id, claim=self.item)
            except WorkLeaseLostError:
                self.lease_lost.set()
                return
            except Exception:
                logger.exception("could not extend the lease of %s", self.item.id)
                wait_seconds = retry_wait_seconds
            else:
                wait_seconds = normal_wait_seconds


@dataclass
class LeaseEntry:
    """One active work item managed by ``LeasePool``.

    Values: ``token`` is a unique monotonically assigned integer key inside its ``LeasePool``; ``item`` is the
    claimed ``WorkItem``; ``lease_lost`` is set when ``extend_lease`` raises ``WorkLeaseLostError``; ``next_due``
    is the monotonic timestamp (seconds) for the next extension attempt; ``in_flight`` is True while a renewal
    call for this entry is executing.
    Purpose: ``LeasePool`` stores one entry per active item while ``extend()`` is open.
    """

    token: int
    item: WorkItem
    lease_lost: threading.Event
    next_due: float
    in_flight: bool = False


@dataclass
class RenewalDispatch:
    """One scheduled lease renewal handed to ``ThreadPoolExecutor.submit``.

    Values: ``entry`` is the ``LeaseEntry`` marked in flight. ``claimed`` becomes True once ``run_dispatch`` starts
    executing. ``aborted`` becomes True if ``submit()`` raises before ``run_dispatch`` claims execution.
    Purpose: ``LeasePool`` coordinates failure rollback so a raised ``submit()`` that still queued the callable
    in CPython never double-decrements ``in_flight_count``.
    """

    entry: LeaseEntry
    claimed: bool = False
    aborted: bool = False


class LeasePool:
    """Extends the leases of all active items for one worker with bounded concurrent renewal I/O.

    Values: ``queue`` holds the items; ``worker_id`` owns the leases; ``max_concurrency`` is a positive integer
    capping simultaneous ``extend_lease`` calls (1 runs inline on the scheduler thread; > 1 dispatches to a
    lazily created ``ThreadPoolExecutor`` of that size). ``lock`` and ``wakeup`` coordinate ``entries``,
    ``in_flight_count``, ``thread``, and ``executor``. On transient errors other than ``WorkLeaseLostError``, an
    entry retries after ``min(LEASE_RETRY_MAX_SECONDS, queue.lease_seconds / 10)`` seconds. On
    ``WorkLeaseLostError``, ``entry.lease_lost`` is set and the entry leaves ``entries``. The scheduler thread
    exits automatically whenever no entries are registered and no renewal is in flight, and restarts lazily on
    later reuse.
    Purpose: ``QueueWorker`` opens ``with self.lease_pool.extend(item) as lease_lost:`` for every claimed item
    and calls ``close()`` during drain/stop.
    """

    def __init__(self, queue: WorkQueue, worker_id: str, *, max_concurrency: int = 1) -> None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError(f"max_concurrency must be a positive integer, got {max_concurrency!r}")
        self.queue = queue
        self.worker_id = worker_id
        self.max_concurrency = max_concurrency
        self.lock = threading.Lock()
        self.wakeup = threading.Condition(self.lock)
        self.thread: threading.Thread | None = None
        self.executor: ThreadPoolExecutor | None = None
        self.entries: dict[int, LeaseEntry] = {}
        self.in_flight_count = 0
        self.next_token = 0

    @contextmanager
    def extend(self, item: WorkItem, *, wait_on_exit: bool = False) -> Iterator[threading.Event]:
        """Keep ``item``'s lease alive until the context exits; yield an event set if the lease is lost.

        When ``wait_on_exit`` is True, exiting waits until any in-flight renewal call for ``item`` finishes so
        a caller cannot release its worker slot while that item's renewal still occupies pool capacity.
        """
        normal_wait_seconds = self.queue.lease_seconds / 3
        with self.wakeup:
            token = self.next_token
            self.next_token += 1
            entry = LeaseEntry(
                token=token,
                item=item,
                lease_lost=threading.Event(),
                next_due=time.monotonic() + normal_wait_seconds,
            )
            self.entries[token] = entry
            if self.thread is None:
                thread = threading.Thread(target=self.run, name=f"reef-leases-{self.worker_id}", daemon=True)
                self.thread = thread
                try:
                    thread.start()
                except BaseException:
                    self.entries.pop(token, None)
                    self.thread = None
                    raise
            self.wakeup.notify_all()
        try:
            yield entry.lease_lost
        finally:
            with self.wakeup:
                self.entries.pop(token, None)
                self.wakeup.notify_all()
                if wait_on_exit:
                    while entry.in_flight:
                        self.wakeup.wait()

    def close(self, *, timeout: float | None = None) -> bool:
        """Wait for the scheduler thread and any in-flight renewals up to ``timeout`` seconds.

        Returns True when no scheduler thread or renewal call remains active; returns False when the deadline
        expires first while keeping state intact for a later cleanup call.
        """
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self.wakeup:
            thread = self.thread
            self.wakeup.notify_all()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            if deadline is None:
                thread.join()
            else:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                return False
        with self.wakeup:
            if self.thread is thread:
                self.thread = None
            elif self.thread is not None and self.thread is not threading.current_thread():
                # A concurrent ``extend()`` started a new scheduler: it owns the executor, so leave both.
                return False
            while self.in_flight_count > 0:
                if deadline is None:
                    self.wakeup.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return False
                    self.wakeup.wait(timeout=remaining)
            executor = self.executor
            self.executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        return True

    def renew(self, entry: LeaseEntry) -> None:
        """Execute one renewal call for ``entry`` and update its schedule or loss flag."""
        normal_wait_seconds = self.queue.lease_seconds / 3
        retry_wait_seconds = min(LEASE_RETRY_MAX_SECONDS, self.queue.lease_seconds / 10)
        try:
            with self.wakeup:
                if entry.token not in self.entries:
                    return
            try:
                self.queue.extend_lease(entry.item.queue, entry.item.id, self.worker_id, claim=entry.item)
            except WorkLeaseLostError:
                entry.lease_lost.set()
                with self.wakeup:
                    self.entries.pop(entry.token, None)
            except Exception:
                logger.exception("could not extend the lease of %s", entry.item.id)
                with self.wakeup:
                    if entry.token in self.entries:
                        entry.next_due = time.monotonic() + retry_wait_seconds
            else:
                with self.wakeup:
                    if entry.token in self.entries:
                        entry.next_due = time.monotonic() + normal_wait_seconds
        finally:
            with self.wakeup:
                entry.in_flight = False
                self.in_flight_count -= 1
                self.wakeup.notify_all()

    def run_dispatch(self, dispatch: RenewalDispatch) -> None:
        """Run one submitted renewal unless failure rollback already aborted it before start."""
        with self.wakeup:
            if dispatch.aborted:
                return
            dispatch.claimed = True
        self.renew(dispatch.entry)

    def run(self) -> None:
        current = threading.current_thread()
        retry_wait_seconds = min(LEASE_RETRY_MAX_SECONDS, self.queue.lease_seconds / 10)
        detached: ThreadPoolExecutor | None = None
        own_executor: ThreadPoolExecutor | None = None
        try:
            while True:
                due: list[LeaseEntry] = []
                executor: ThreadPoolExecutor | None = None
                need_executor = False
                with self.wakeup:
                    if not self.entries and self.in_flight_count == 0:
                        if self.thread is current:
                            self.thread = None
                        detached = self.executor
                        self.executor = None
                        break
                    if not self.entries:
                        self.wakeup.wait()
                        continue
                    now = time.monotonic()
                    waiting_entries = [entry for entry in self.entries.values() if not entry.in_flight]
                    if not waiting_entries:
                        self.wakeup.wait()
                        continue
                    earliest = min(entry.next_due for entry in waiting_entries)
                    if earliest > now:
                        self.wakeup.wait(timeout=earliest - now)
                        continue
                    for entry in waiting_entries:
                        if entry.next_due <= now:
                            entry.in_flight = True
                            self.in_flight_count += 1
                            due.append(entry)
                    if self.max_concurrency > 1 and due:
                        if self.executor is None:
                            need_executor = True
                        else:
                            executor = self.executor
                if need_executor:
                    try:
                        created = ThreadPoolExecutor(
                            max_workers=self.max_concurrency,
                            thread_name_prefix=f"reef-lease-io-{self.worker_id}",
                        )
                    except Exception:
                        logger.exception("could not create lease renewal executor for %s", self.worker_id)
                        retry_due = time.monotonic() + retry_wait_seconds
                        with self.wakeup:
                            for entry in due:
                                entry.in_flight = False
                                self.in_flight_count -= 1
                                if entry.token in self.entries:
                                    entry.next_due = retry_due
                            self.wakeup.notify_all()
                        continue
                    extra: ThreadPoolExecutor | None = None
                    with self.wakeup:
                        if self.executor is None:
                            self.executor = created
                            own_executor = created
                            executor = created
                        else:
                            executor = self.executor
                            extra = created
                    if extra is not None:
                        extra.shutdown(wait=False)
                if executor is None:
                    for entry in due:
                        self.renew(entry)
                else:
                    for entry in due:
                        dispatch = RenewalDispatch(entry=entry)
                        try:
                            executor.submit(self.run_dispatch, dispatch)
                        except Exception:
                            logger.exception("could not schedule lease renewal for %s", entry.item.id)
                            with self.wakeup:
                                if not dispatch.claimed:
                                    dispatch.aborted = True
                                    entry.in_flight = False
                                    self.in_flight_count -= 1
                                    if entry.token in self.entries:
                                        entry.next_due = time.monotonic() + retry_wait_seconds
                                    self.wakeup.notify_all()
        finally:
            with self.wakeup:
                if self.thread is current:
                    self.thread = None
                if detached is None and own_executor is not None and self.executor is own_executor:
                    detached = self.executor
                    self.executor = None
                self.wakeup.notify_all()
            if detached is not None:
                detached.shutdown(wait=False)


__all__ = [
    "LEASE_EXPIRED_ERROR",
    "LEASE_RETRY_MAX_SECONDS",
    "FairGroup",
    "LeaseEntry",
    "LeaseExtender",
    "LeasePool",
    "WorkBacklog",
    "WorkConflictError",
    "WorkLeaseLostError",
    "WorkLogs",
    "WorkMaintenance",
    "WorkQueue",
    "check_kinds",
    "check_log_page",
    "check_page",
    "check_states",
    "clock",
]
