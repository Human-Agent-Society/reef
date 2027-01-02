"""Work queues: the one protocol through which control gives work to the samples, training and evaluation services.

A producer submits ``NewWork``. The queue stores a ``WorkItem`` (see ``reef.core.work.queue``).
A worker takes the oldest item it can take, holds a lease on it while it works,
extends the lease, adds progress, and finishes or fails it. An item whose lease expires goes back to the queue,
so another worker continues it. A worker that stops gives its items back (``give_back``); such an attempt does not
count toward the attempts that the queue allows, so restarts of a service do not fail a long item. Readers find changes by ``changed_sequence``. The item ID is a function of the
item's inputs, so work that runs again writes the same result.

Two fields order the work:

- Items with the same ``serial_key`` run one at a time, in ``created_sequence`` order: a worker can take one only
  when every earlier item with that key is final and no later one is held. A later one can be held when ``retry``
  queued an earlier item again. The training jobs of one trainer use this.
- A worker can take an item only at or after its ``available_at`` time. A polling item uses this to wait.

A worker can also keep the log lines of each attempt of an item (``WorkQueue.logs``). They go with the item when
``WorkQueue.maintenance`` deletes it.

A worker that found no item waits and looks again. A change that its own process stored ends the wait at once
(``WorkQueue.announce``). A change of another process does not: the worker finds it at its next look.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import ClassVar, Literal

FairGroup = Literal["scenario", "id_prefix"]

from reef.core.training_jobs import TrainingAttempt
from reef.core.work.queue import HELD_STATES, OPEN_STATES, WORK_STATES, NewWork, WorkItem, WorkLogLine, WorkOutcome
from reef.protocol.base import JsonValue, ReefError, require_integer, require_text

logger = logging.getLogger(__name__)


class WorkConflictError(ReefError):
    """An item with the same ID exists with a different payload."""


class WorkLeaseLostError(ReefError):
    """The worker no longer holds the lease of the item, so it must stop work on it."""


class WorkRefusedError(ReefError, ValueError):
    """The service that keeps the queue refused the content of a request, such as a message of another release."""


class TrainingStops(ABC):
    """Durable dispatch and stop delivery for external training attempts.

    Values: possible dispatches and undelivered stops in this coordination store, scoped by job kind and run scope.

    Purpose: the training worker registers under the job lease. Cancellation promotes the dispatches
    to stops in its own transaction. A compatible worker claims each stop until confirmed.
    """

    @abstractmethod
    def record(self, item: WorkItem) -> TrainingAttempt:
        """Record possible dispatch only while the given attempt still holds the job."""

    @abstractmethod
    def request_stop(self, item: WorkItem) -> None:
        """Make the recorded attempt's stop due under its current claim, preserving any earlier delivery."""

    @abstractmethod
    def pending(self, attempt: TrainingAttempt) -> bool:
        """Whether a requested stop still awaits acknowledgement."""

    @abstractmethod
    def take(self, kind: str, scope: str) -> TrainingAttempt | None:
        """Claim one due stop for a bounded interval, or return None."""

    @abstractmethod
    def acknowledge(self, kind: str, scope: str, attempt: TrainingAttempt) -> None:
        """Forget only the confirmed stop. Repeated acknowledgement is harmless."""

    @abstractmethod
    def counts(self, kind: str, scope: str) -> tuple[int, int]:
        """Count pending stops and the subset delivered more than once."""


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


class JobRecords(ABC):
    """Which stored records belong to each training job.

    Values: a selection for each job that ended after it registered an upload. A worker's terminal finish or failure
    selects the records of its own attempt in the same transaction. The selection stays until the scenario is deleted,
    even after the job expires.

    Purpose: ``WorkQueue.job_records``. Control reads the records of a step through it, and the training worker finds
    the records that no step uses.
    """

    @abstractmethod
    def retained(self, scenario: str, job_id: str) -> str | None:
        """The name of the selected job records, None for explicit absence, or the legacy name for old history."""

    @abstractmethod
    def forget(self, scenario: str) -> None:
        """Forget the selected job records of a deleted scenario after its jobs have been cancelled."""


class JobLocks(ABC):
    """The locks of the jobs in the jobs queue, for a worker that shares the database of the queue.

    Purpose: ``WorkQueue.job_locks``. The training worker cancels a run or releases its resources while no other worker
    can claim the job.
    """

    @abstractmethod
    def hold(self, job_id: str) -> AbstractContextManager[WorkItem | None]:
        """A context that gives the current item of the job, or None. An existing item cannot change until the block
        exits.

        The caller may act on local state after checking the current item. The block must not call the queue. Keep
        it short: a database without row locks, such as SQLite, holds its write lock until the block exits.
        """


#: The error of an item whose lease expired (``WorkMaintenance.requeue_expired``). A reader of a failed item compares
#: its error with it to know that the item's last worker stopped holding it.
LEASE_EXPIRED_ERROR = "the worker's lease expired"


class WorkMaintenance(ABC):
    """The upkeep of the queues of one store: return expired work, delete old final items, and drop payloads that no one
    reads again.

    Values: an instance changes the items of the one ``WorkQueue`` that holds it (``WorkQueue.maintenance``). It
    uses the attempt settings of that queue.

    Purpose: a worker returns expired work before it takes an item (``requeue_expired``); control deletes old final
    items (``delete_final``), and drops the payload of a recipe round that ended (``drop_payload``).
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

    @abstractmethod
    def drop_payload(self, queue: str, item_id: str) -> bool:
        """Make the payload of a final item empty, as a numbered change that keeps everything else of it, such as its
        result; return whether it changed. An item that is missing, not final or already empty stays as it is.

        The caller is the producer of the item, and knows that nobody reads the payload again and that it never queues
        the item again (``WorkQueue.retry``): the item would run without its message."""


@dataclass(frozen=True)
class PrefixChanges:
    """The answer of ``WorkQueue.prefix_changes``: how a set of items, those of one queue, scenario and kind whose IDs
    start with one prefix, changed since an earlier read.

    Values: ``count`` is the number of items in the set, an int from 0. ``items`` holds each item of the set whose
    ``changed_sequence`` is above the ``after_sequence`` of the read, in ``created_sequence`` order, each with an
    empty payload as for ``WorkQueue.items``; it can hold others of the set too, up to all of them. ``sequence`` is
    the ``after_sequence`` of the next read, an int from the one of this read: ``items`` holds every change of the
    set up to it. A queue sets ``complete`` when it explicitly read the entire prefix. Equal counts
    alone cannot identify a complete response when retention runs between the changes and the count.

    A reader that keeps the items of the set replaces those in ``items`` by ID. When it then holds another number
    of items than ``count``, an item was removed, or one came between the two parts of the read: it reads the whole
    set again (``WorkQueue.items``), and keeps ``sequence``. A queue that does not read ``items`` and ``count`` from
    one state counts last, so that an item that comes or goes in between makes the numbers differ. A queue that
    reads the set in parts at different times gives as ``sequence`` a change that it read before the first part.

    Purpose: a ``WorkQueue`` makes it. ``EvaluationWork.running_rollouts`` reads the rollouts of a running
    evaluation with it, whose status a client asks for again and again while few of them change.
    """

    count: int
    items: tuple[WorkItem, ...]
    sequence: int
    complete: bool = False


@dataclass(frozen=True)
class WorkBacklog:
    """The open items of one queue at one moment, by whether a worker can take them.

    Values: ``ready``, ``waiting`` and ``held`` are ints from 0. Each item that is not final is in exactly one of them.

    - ``ready`` items are those that ``WorkQueue.take`` can assign at that moment. No two of them have the same
      ``serial_key``, so workers with enough free slots can hold all of them at once.
    - ``waiting`` items are the other queued items: their ``available_at`` is later, or of the items with their
      ``serial_key``, an earlier one is not final or a later one is held.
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


class QueueOutcomes(ABC):
    """Optional read capability for ranking without reading entire work items.

    One snapshot of the matching prefix, including nonfinal items. As with prefix_changes,
    later insertions and replacements advance the change sequence. Retention reduces the count.
    Queues without a single-statement read keep their normal change feed.
    """

    @abstractmethod
    def prefix_outcomes(self, queue: str, *, scenario: str, kind: str, id_prefix: str) -> tuple[WorkOutcome, ...]:
        """Read the outcome of each matching item once. The caller supplies the ordering."""


class ScenarioPages(ABC):
    """Optional read capability for one page over the items of several scenarios, which ``WorkQueue.page`` gives for one.

    A queue that has it also extends this class; a caller checks with ``isinstance``.
    """

    @abstractmethod
    def scenarios_page(
        self,
        queue: str,
        scenarios: Collection[str],
        *,
        state: str | None = None,
        before_sequence: int | None = None,
        limit: int = 50,
    ) -> tuple[WorkItem, ...]:
        """Up to ``limit`` items of ``scenarios``, newest ``created_sequence`` first, from one snapshot. The arguments
        are those of ``WorkQueue.page``. An item keeps its ``created_sequence``, and a new item gets a higher one than
        every stored item, so pages that follow each other repeat and skip no item."""


class Arrivals:
    """Counts the announcements of each queue in this process, and wakes the threads that wait for one.

    Purpose: ``WorkQueue.announce`` counts here. A worker that follows several queues waits for all of them at once.
    """

    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.announced: dict[str, int] = {}

    def announce(self, queue: str) -> None:
        with self.changed:
            self.announced[queue] = self.announced.get(queue, 0) + 1
            self.changed.notify_all()

    def counts(self, queues: Collection[str]) -> dict[str, int]:
        """How many announcements each of ``queues`` had. Read it before a look, for ``wait_beyond``."""
        with self.changed:
            return {queue: self.announced.get(queue, 0) for queue in queues}

    def wait_beyond(self, seen: Mapping[str, int], seconds: float) -> None:
        """Wait until a queue of ``seen`` had another count of announcements than there, at most ``seconds``."""
        with self.changed:
            self.changed.wait_for(
                lambda: any(self.announced.get(queue, 0) != count for queue, count in seen.items()), timeout=seconds
            )


class WorkQueue(ABC):
    """A set of work queues in one store.

    Values: the state is a finite set of ``WorkItem`` values with distinct ``(queue, id)`` pairs, and a sequence
    counter that numbers every change across the store except lease-only extensions (``extend_lease``).
    ``lease_seconds`` is the lease length that ``take`` and ``extend_lease`` give. A worker can take one item of a
    queue ``max_attempts[queue]`` times, or ``default_attempts`` times for a queue that ``max_attempts`` does not
    name; each is a positive int. An attempt that its worker gave back (``give_back``) is not one of these times.

    ``logs`` keeps the log lines of the attempts. ``maintenance`` returns expired work and deletes old final items.
    ``job_records`` keeps which records belong to a training job.

    Purpose: control and the services add work (``append``, ``request``); workers take, extend, progress, finish,
    fail and give it back; readers follow it (``read_changes``, ``read``) and record facts about it
    (``write_metadata``); a producer queues a final item again (``retry``).

    A held mutation requires an assigned or running item held by the given worker through the operation's time.
    With ``claim=None``, only the worker's lease and any supplied ``attempt`` constrain the mutation.
    With the item returned by ``take`` as ``claim``, its creation sequence and attempt must also match.
    When an operation accepts both ``claim`` and ``attempt``, both constraints apply. The queue checks them under
    the write lock. A missing item, invalid lease, or mismatch raises ``WorkLeaseLostError`` without mutation.
    """

    #: The stops of training attempts, or None when the queue cannot keep them.
    training_stops: TrainingStops | None = None
    #: The locks of training jobs, or None when the queue does not share a database with this process.
    job_locks: JobLocks | None = None
    #: Which stored records belong to each training job.
    job_records: JobRecords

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
        #: The announcements of this process (``announce``).
        self.arrivals = Arrivals()

    def announce(self, queue: str) -> None:
        """Tell the workers of this process that ``queue`` can have an item to take, so that they look now.

        An implementation calls it after it stored a change that can give ``queue`` such an item, and after new
        progress of an item, which control waits for. It reaches no other process, and a call for a queue without such
        an item costs each waiting worker one look.
        """
        self.arrivals.announce(queue)

    def announcements(self, queue: str) -> int:
        """How many times ``announce`` ran for ``queue``. A worker reads it before a look, for ``wait_for_work``."""
        return self.arrivals.counts((queue,))[queue]

    def wait_for_work(self, queue: str, seen: int, seconds: float) -> None:
        """Wait until ``announce`` ran for ``queue`` after ``announcements`` gave ``seen``, at most ``seconds``.

        A worker waits here between two looks that found no item. The limit finds the items that no call
        announced: one that another process added, and one whose ``available_at`` time came.
        """
        self.arrivals.wait_beyond({queue: seen}, seconds)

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
        and, of the items with the same ``serial_key``, every one with a lower ``created_sequence`` is final and none
        is held. With ``item_ids``, its ``id`` must also be one of them. An item that becomes one that the worker can take during the call, such as
        a requeued item, can wait for the next call although its order is lower. When ``fair_group``
        is None, takes the eligible item with the lowest queue order (``created_sequence``, or the requeue sequence
        set by ``requeue_at_back``). When ``fair_group`` is ``"scenario"``
        or ``"id_prefix"`` (the first two parts of an ``item_id`` with three or more parts between ``":"``, such as
        the kind and the evaluation of ``evaluation_rollout:<evaluation>:<task>:<repeat>``; else the text before its
        first ``":"``), prefers the group with the fewest
        ``assigned`` or ``running`` items in ``queue``, breaking ties by lowest queue order. The item becomes
        ``assigned``, with ``worker_id``, ``lease_expires_at = now + lease_seconds``, and one more attempt. Its
        ``started_at`` becomes ``now`` when it has none or when every earlier attempt was given back
        (``attempt_count == stopped_attempt_count``), so pure deferral or stop waits do not count as execution time.
        ``ATTEMPT_STARTED_AT`` always records ``now`` for the taken attempt (``WorkItem.attempt_started_at``). A
        nonempty run_scope identifies the worker's local runs in this assignment (WorkItem.run_scope).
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
        """End the held attempt with ``error`` (cleaned with ``failure_text``): the item becomes ``queued`` when
        ``retryable`` and it has attempts left, else ``failed``, ended at ``now``. When requeued, ``available_at`` (a
        finite time) delays the next take and ``requeue_at_back=True`` moves the item to the back of the queue order
        without changing ``created_sequence``. ``metadata``
        sets those keys in the same change, in either state, so no other end of the attempt sets them. The queue
        reserves ``TAKE_RESERVED_METADATA`` for take: a ``metadata`` with one raises ValueError. Raise
        ``WorkLeaseLostError`` unless ``worker_id`` holds the item and, if specified, ``attempt`` equals its attempt
        count."""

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
        """End the held attempt without a result: the item becomes ``queued`` with ``error`` (cleaned with
        ``failure_text``), and one
        more ``stopped_attempt_count``. A worker takes it again from ``available_at``, a finite time, or at once when
        it is None. The attempt does not count toward the attempts that the queue allows. A worker that stops gives
        an item back with the defaults. With ``deferred``, the work found no capacity, and the same change also adds
        one to ``metadata[DEFERRED_ATTEMPTS]`` (``WorkItem.deferred_attempt_count``). With ``final``, the item becomes
        ``failed`` and ended now in place of ``queued``, and keeps ``available_at``: no worker takes it until its
        producer queues it again (``retry``). When every attempt so far has been given back
        (``stopped_attempt_count == attempt_count``), ``started_at`` is cleared to None so wait time is not counted
        as run time.
        ``metadata`` sets those keys in the same change and cannot contain ``TAKE_RESERVED_METADATA``. Raise
        ``WorkLeaseLostError`` unless ``worker_id`` holds the item and, if specified, ``attempt`` equals its attempt
        count."""

    @abstractmethod
    def cancel(self, queue: str, item_id: str, error: str) -> WorkItem | None:
        """Make an item that is not final ``failed`` with ``error`` (cleaned with ``failure_text``), ended now, for
        the producer that added it. A
        worker that held it gets ``WorkLeaseLostError`` at its next call and stops. Return the item, or None when it
        does not exist; a final item does not change."""

    @abstractmethod
    def cancel_items(
        self, queue: str, item_ids: Sequence[str], error: str, *, metadata: Mapping[str, JsonValue] | None = None
    ) -> int:
        """Cancel each item of ``item_ids`` in ``queue`` as ``cancel`` does, and return the number of items that
        changed. The changes get their numbers in the order of ``item_ids``. An ID that names no item, a final item
        and a repeated ID change nothing. The call is not atomic: an error can leave some of the items cancelled, and
        a second call cancels the rest. A producer with many items calls it in place of one ``cancel`` for each
        item, which takes one transaction for each item. ``metadata`` sets its keys in the metadata of each item that
        changes, in the same change, such as the reason of the cancel. The queue reserves ``TAKE_RESERVED_METADATA``
        for take: a ``metadata`` with one raises ValueError."""

    @abstractmethod
    def relabel_failed(
        self, queue: str, item_id: str, error: str, metadata: Mapping[str, JsonValue]
    ) -> WorkItem | None:
        """Give a ``failed`` item ``error`` (cleaned with ``failure_text``), and set the keys of ``metadata`` in its
        metadata, in one
        change, for the producer that added it: the producer learns later what ended the item. The state, payload,
        progress, result, attempt counts and times do not change. Return the item, or None when it does not exist;
        an item that is not ``failed`` does not change. The queue reserves ``TAKE_RESERVED_METADATA`` for take: a
        ``metadata`` with one raises ValueError."""

    @abstractmethod
    def retry(
        self,
        queue: str,
        item_id: str,
        *,
        now: float | None = None,
        keep_deferrals: bool = False,
        expected_attempt: int | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem | None:
        """Make a final item ``queued`` again, for the producer that added it, so that a worker takes it once more.

        The item keeps its payload, its progress, its ``started_at``, its attempt counts and its metadata except
        ``metadata[DEFERRED_ATTEMPTS]`` and ``metadata[ATTEMPT_DEADLINE]``: the retry can wait for capacity as often
        as a new item (``WorkItem.deferred_attempt_count`` is 0 again), and a worker gives it a new deadline
        (``WorkItem.attempt_deadline``). With ``keep_deferrals``, it keeps those keys too, in the same
        change: a producer that queues again an item that waited for capacity keeps its waits growing. ``metadata``
        sets those keys in the same change and cannot contain ``TAKE_RESERVED_METADATA``. It loses its result and its ``ended_at``, keeps the error
        of a failed item as its last error, and is available at ``now``. A worker can take it whatever its ``attempt_count`` is, so the item gets at least one more attempt;
        a retryable failure of that attempt queues it again only while ``has_attempts_left``. Return the item, or
        None when it does not exist. Leave a nonfinal item unchanged. With ``expected_attempt``, compare the
        attempt count in the same transaction and leave a different attempt unchanged.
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

        The queue reserves ``TAKE_RESERVED_METADATA`` for take. Setting one here raises ValueError.
        Registering a record upload requires the current jobs claim, including its creation sequence.
        Only an import claim can write ``IMPORT_SNAPSHOT``. An empty object marks a new transfer. The first
        nonempty snapshot wins, and later proposals return the stored item unchanged. An unmarked retry of a
        legacy import cannot select a source retroactively. Settlement metadata cannot change the snapshot.
        """

    @abstractmethod
    def read(self, queue: str, item_id: str) -> WorkItem | None:
        """The item, or None."""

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

    def prefix_changes(
        self, queue: str, after_sequence: int, *, scenario: str, kind: str, id_prefix: str
    ) -> PrefixChanges:
        """What changed among the items of the given queue, scenario and kind whose IDs start with ``id_prefix``,
        since the read that gave ``after_sequence`` (``PrefixChanges``). The first read passes 0.

        ``after_sequence`` is an integer from 0; the other arguments are non-empty strings, and only ``id_prefix``
        can have surrounding spaces. Raise ValueError for an invalid argument.

        This default reads the set with ``items``, and gives as ``sequence`` the newest change that the read shows. A
        queue whose ``items`` reads the set in parts at different times gives another ``sequence``.
        """
        check_prefix_changes(queue, after_sequence, scenario, kind, id_prefix)
        items = self.items(queue, scenario=scenario, kind=kind, id_prefix=id_prefix, payload=False)
        changed = tuple(item for item in items if item.changed_sequence > after_sequence)
        return PrefixChanges(
            len(items), changed, max((item.changed_sequence for item in changed), default=after_sequence)
        )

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
        items = self.items(queue, states=OPEN_STATES, payload=False)
        held_serial_keys = {item.serial_key for item in items if item.serial_key and item.state in HELD_STATES}
        for item in items:
            blocked = item.serial_key in open_serial_keys or item.serial_key in held_serial_keys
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


def check_prefix_changes(queue: str, after_sequence: int, scenario: str, kind: str, id_prefix: str) -> None:
    """Check the inputs of ``WorkQueue.prefix_changes``."""
    for value, name in ((queue, "queue"), (scenario, "scenario"), (kind, "kind")):
        require_text(value, name)
    require_integer(after_sequence, "after_sequence", minimum=0)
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


__all__ = [
    "LEASE_EXPIRED_ERROR",
    "FairGroup",
    "JobLocks",
    "JobRecords",
    "PrefixChanges",
    "ScenarioPages",
    "WorkBacklog",
    "WorkConflictError",
    "WorkLeaseLostError",
    "WorkLogs",
    "WorkMaintenance",
    "WorkQueue",
    "WorkRefusedError",
    "check_kinds",
    "check_log_page",
    "check_page",
    "check_states",
    "clock",
]
