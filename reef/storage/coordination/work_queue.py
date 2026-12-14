"""Work queues: the one protocol through which control gives work to the samples, training and evaluation services.

A producer adds a ``WorkItem``. A worker takes the oldest item it can take, holds a lease on it while it works,
extends the lease, adds progress, and finishes or fails it. An item whose lease expires goes back to the queue,
so another worker continues it. A worker that stops gives its items back (``give_back``); such an attempt does not
count toward the attempts that the queue allows, so restarts of a service do not fail a long item. Readers find changes by ``changed_sequence``. The item ID is a function of the
item's inputs, so work that runs again writes the same result.

Two fields order the work:

- Items with the same ``serial_key`` run one at a time, in ``created_sequence`` order: a worker can take one only
  when every earlier item with that key is final. The training jobs of one trainer use this.
- A worker can take an item only at or after its ``available_at`` time. A polling item uses this to wait.

A worker can also keep the log lines of each attempt of an item (``append_log``, ``read_log``). They go with the item
when ``delete_final`` deletes it.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import ClassVar, Literal

from reef.core.errors import ReefError
from reef.core.values import JsonValue, require_text

logger = logging.getLogger(__name__)

#: The state of a work item. ``finished`` and ``failed`` are final.
WorkState = Literal["queued", "assigned", "running", "finished", "failed"]
WORK_STATES: tuple[WorkState, ...] = ("queued", "assigned", "running", "finished", "failed")
FINAL_STATES: frozenset[str] = frozenset({"finished", "failed"})
HELD_STATES: frozenset[str] = frozenset({"assigned", "running"})
#: The metadata key of a work item that a worker gave back because its work found no capacity of a service that it
#: needs (``WorkQueue.give_back`` with ``deferred``): the number of such give-backs, a positive int. An item without
#: the key, such as one that an earlier Reef gave back, has the count 0.
DEFERRED_ATTEMPTS = "deferred_attempts"
#: The metadata key of the run scope of the current attempt (``WorkQueue.take``, ``WorkItem.run_scope``): a JSON
#: object ``{"attempt": the attempt count, "scope": a non-empty string}``. Only ``take`` writes it.
RUN_SCOPE = "reef_worker_run_scope"


class WorkConflictError(ReefError):
    """An item with the same ID exists with a different payload."""


class WorkLeaseLostError(ReefError):
    """The worker no longer holds the lease of the item, so it must stop work on it."""


@dataclass(frozen=True)
class WorkItem:
    """One item of work in a queue.

    Values:

    - ``queue`` and ``id`` are non-empty strings; ``id`` is unique in its queue and is a function of the inputs.
    - ``scenario`` names the scenario the work belongs to. ``kind`` is a non-empty string that workers filter on.
    - ``payload`` is a JSON object, the input of the work.
    - ``serial_key`` is None or a non-empty string (see the module docstring).
    - ``submission_mode`` records ``append`` or ``coalesce`` admission. Coalescing requires a ``serial_key``;
      the mode stays unchanged across claims, release and retry.
    - ``available_at`` and ``created_at`` are finite times in seconds.
    - ``started_at`` is None or a finite time: when a worker first took the item. It is None while
      ``attempt_count`` is 0, and also for an item that a store took before it recorded this time.
    - ``cancelled`` marks a failure caused by an explicit cancellation. Retry clears it.
    - ``ended_at`` is a finite time set exactly when ``state`` is final: when the item finished or failed.
    - ``state`` is one of ``WORK_STATES``. ``worker_id`` and ``lease_expires_at`` are set exactly when ``state`` is
      ``assigned`` or ``running``.
    - ``attempt_count`` is the number of times a worker took the item, an integer from 0.
    - ``stopped_attempt_count`` is the number of those attempts that the worker gave back (``WorkQueue.give_back``),
      because it stopped or because the work found no capacity, an integer from 0 to ``attempt_count``.
    - ``progress`` is a tuple of JSON objects in the order a worker added them.
    - ``result`` is set exactly when ``state`` is ``finished``; ``error`` is a non-empty string set exactly when
      ``state`` is ``failed``, or the last retryable error of a ``queued`` item.
    - The item's metadata holds facts outside its input payload. Readers can add annotations with write_metadata,
      such as the experiment run for a training job. The store records retry counts for serving requests,
      deferrals for lack of capacity, and the optional run scope of the current attempt.
    - ``created_sequence`` and ``changed_sequence`` are positive integers; ``changed_sequence`` increases at each
      change except lease-only extensions (``WorkQueue.extend_lease``).

    Purpose: a ``WorkQueue`` makes it; workers read the payload and progress, and readers read the result, the
    times and the metadata.
    """

    queue: str
    id: str
    scenario: str
    kind: str
    payload: Mapping[str, JsonValue]
    state: WorkState = "queued"
    serial_key: str | None = None
    available_at: float = 0.0
    created_at: float = 0.0
    started_at: float | None = None
    ended_at: float | None = None
    attempt_count: int = 0
    stopped_attempt_count: int = 0
    worker_id: str | None = None
    lease_expires_at: float | None = None
    progress: tuple[Mapping[str, JsonValue], ...] = ()
    result: Mapping[str, JsonValue] | None = None
    error: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)
    created_sequence: int = 1
    changed_sequence: int = 1
    submission_mode: Literal["append", "coalesce"] = "append"
    cancelled: bool = False

    def __post_init__(self) -> None:
        for value, name in ((self.queue, "queue"), (self.id, "id"), (self.scenario, "scenario"), (self.kind, "kind")):
            require_text(value, name)
        if not isinstance(self.payload, Mapping):
            raise TypeError("a work item's payload is a JSON object")
        if not isinstance(self.cancelled, bool) or (self.cancelled and self.state != "failed"):
            raise ValueError("only a failed work item can be cancelled")
        if self.state not in WORK_STATES:
            raise ValueError(f"a work item's state is one of {WORK_STATES}, not {self.state!r}")
        if self.serial_key is not None:
            require_text(self.serial_key, "serial_key")
        if self.submission_mode not in ("append", "coalesce"):
            raise ValueError("submission_mode is append or coalesce")
        if self.submission_mode == "coalesce" and self.serial_key is None:
            raise ValueError("coalescing work requires a serial_key")
        for time_value, name in ((self.available_at, "available_at"), (self.created_at, "created_at")):
            if not is_finite_time(time_value):
                raise ValueError(f"{name} is a finite time")
        for optional_time, name in ((self.started_at, "started_at"), (self.ended_at, "ended_at")):
            if optional_time is not None and not is_finite_time(optional_time):
                raise ValueError(f"{name} is a finite time or None")
        if isinstance(self.attempt_count, bool) or not isinstance(self.attempt_count, int) or self.attempt_count < 0:
            raise ValueError("attempt_count is an integer from 0")
        stopped = self.stopped_attempt_count
        if isinstance(stopped, bool) or not isinstance(stopped, int) or not 0 <= stopped <= self.attempt_count:
            raise ValueError("stopped_attempt_count is an integer from 0 to attempt_count")
        if self.attempt_count == 0 and self.started_at is not None:
            raise ValueError("a work item that no worker took has no started_at")
        held = self.state in HELD_STATES
        if (self.worker_id is not None) != held or (self.lease_expires_at is not None) != held:
            raise ValueError("a work item has a worker and a lease exactly while it is assigned or running")
        if (self.result is not None) != (self.state == "finished"):
            raise ValueError("a work item has a result exactly when it finished")
        if self.state == "failed" and not self.error:
            raise ValueError("a failed work item has an error")
        if self.state in ("finished", "assigned", "running") and self.error is not None:
            raise ValueError("only a queued or failed work item carries an error")
        if (self.ended_at is not None) != (self.state in FINAL_STATES):
            raise ValueError("a work item has an ended_at exactly when it is final")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("a work item's metadata is a JSON object")
        if self.created_sequence < 1 or self.changed_sequence < self.created_sequence:
            raise ValueError("sequences are positive and changed_sequence is not before created_sequence")

    @property
    def final(self) -> bool:
        """Whether the item finished or failed. After that only its ``metadata`` changes, until its producer queues
        it again (``WorkQueue.retry``)."""
        return self.state in FINAL_STATES

    @property
    def run_scope(self) -> str | None:
        """The local run scope recorded for this attempt, or None when its worker supplied none."""
        recorded = self.metadata.get(RUN_SCOPE)
        if isinstance(recorded, dict) and recorded.get("attempt") == self.attempt_count:
            scope = recorded.get("scope")
            if isinstance(scope, str) and scope:
                return scope
        return None

    @property
    def deferred_attempt_count(self) -> int:
        """The number of the ``stopped_attempt_count`` attempts that a worker gave back because the work found no
        capacity: ``metadata[DEFERRED_ATTEMPTS]``, or 0 without the key. The other give-backs are those of a worker
        that stopped. Raise ``ValueError`` for a value that is no int from 0 to ``stopped_attempt_count``."""
        count = self.metadata.get(DEFERRED_ATTEMPTS, 0)
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= self.stopped_attempt_count:
            raise ValueError(f"work item {self.queue}/{self.id} has an invalid {DEFERRED_ATTEMPTS} {count!r}")
        return count


def is_finite_time(value: object) -> bool:
    """Whether ``value`` is a finite int or float that is not a bool: a time in seconds."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


#: The most log lines that one attempt of a work item keeps.
MAX_LOG_LINES = 2000
#: The most characters of one log line's message.
MAX_LOG_MESSAGE = 4096


@dataclass(frozen=True)
class WorkLogLine:
    """One log line of one attempt of a work item.

    Values: ``number`` is the line's position in the attempt, an integer from 0, unique in the attempt. ``at`` is
    the finite time in seconds when the line was logged. ``level`` is the name of a ``logging`` level, such as
    ``INFO``. ``logger`` is the name of the logger. ``message`` is the text, at most ``MAX_LOG_MESSAGE`` characters.

    Purpose: a worker writes the lines of the attempt that it runs (``WorkQueue.append_log``); readers read them
    (``WorkQueue.read_log``).
    """

    number: int
    at: float
    level: str
    logger: str
    message: str

    def __post_init__(self) -> None:
        if isinstance(self.number, bool) or not isinstance(self.number, int) or self.number < 0:
            raise ValueError("a log line's number is an integer from 0")
        if not is_finite_time(self.at):
            raise ValueError("a log line's time is a finite time")
        if len(self.message) > MAX_LOG_MESSAGE:
            raise ValueError(f"a log line's message has at most {MAX_LOG_MESSAGE} characters")


@dataclass(frozen=True)
class NewWork:
    """The inputs of ``WorkQueue.append``: an item that is not in a queue yet.

    Values: as the same fields of ``WorkItem``; ``available_at`` None means at once.

    Purpose: producers make it; ``append`` turns it into a queued ``WorkItem``.
    """

    queue: str
    id: str
    scenario: str
    kind: str
    payload: Mapping[str, JsonValue] = field(default_factory=dict)
    serial_key: str | None = None
    available_at: float | None = None

    def __post_init__(self) -> None:
        for value, name in ((self.queue, "queue"), (self.id, "id"), (self.scenario, "scenario"), (self.kind, "kind")):
            require_text(value, name)
        if not isinstance(self.payload, Mapping):
            raise TypeError("a work item's payload is a JSON object")
        if self.serial_key is not None:
            require_text(self.serial_key, "serial_key")
        if self.available_at is not None and not is_finite_time(self.available_at):
            raise ValueError("available_at is a finite time or None")


class WorkQueue(ABC):
    """A set of work queues in one store.

    Values: the state is a finite set of ``WorkItem`` values with distinct ``(queue, id)`` pairs, and a sequence
    counter that numbers every change across the store except lease-only extensions (``extend_lease``).
    ``lease_seconds`` is the lease length that ``take`` and ``extend_lease`` give. A worker can take one item of a
    queue ``max_attempts[queue]`` times, or ``default_attempts`` times for a queue that ``max_attempts`` does not
    name; each is a positive int. An attempt that its worker gave back (``give_back``) is not one of these times.

    Purpose: control and the services add work (``append``, ``request``); workers take, extend, progress, finish,
    fail and give it back; any service returns expired work (``requeue_expired``); readers follow it (``read_changes``, ``read``)
    and record facts about it (``write_metadata``); a producer queues a final item again (``retry``); control deletes
    old final items (``delete_final``).

    A held mutation requires an assigned or running item held by the given worker through the operation's time.
    With ``claim=None``, only the worker's lease and any supplied ``attempt`` constrain the mutation.
    With the item returned by ``take`` as ``claim``, its creation sequence and attempt must also match.
    When an operation accepts both ``claim`` and ``attempt``, both constraints apply. The queue checks them under
    the write lock. A missing item, invalid lease, or mismatch raises ``WorkLeaseLostError`` without mutation.
    """

    #: Store access failures that can also prevent cleanup after a queue operation failed.
    unavailable_errors: ClassVar[tuple[type[Exception], ...]] = (OSError,)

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

    @abstractmethod
    def append(self, work: NewWork, *, now: float | None = None) -> WorkItem:
        """Add ``work`` as a queued item and return it. When an item with the same queue and ID exists, return it
        unchanged if its payload equals ``work.payload``, else raise ``WorkConflictError``."""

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
    def delete_final(self, *, finished_before: float, keep: Mapping[str, Collection[str]] | None = None) -> int:
        """Delete final items whose ``ended_at`` is before ``finished_before``; return how many. ``keep`` maps a
        queue to the IDs of its items that stay, for a caller that could not yet finish what it does before an
        item goes.

        A reader of a final item, such as the trainer of a job, reads it within the retention that control keeps,
        so a deleted item is one that no reader needs.
        Keep each scenario's newest serving request: its status remains readable until another selection replaces it.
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
    ) -> WorkItem | None:
        """Assign the queued item of ``queue`` that ``worker_id`` can take with the lowest ``created_sequence`` and
        return it, or None when there is none.

        A worker can take an item when its ``kind`` is in ``kinds``, its ``available_at`` is not after ``now``,
        and every item with the same ``serial_key`` and a lower ``created_sequence`` is final. The item becomes
        ``assigned``, with ``worker_id``, ``lease_expires_at = now + lease_seconds``, and one more attempt. Its
        ``started_at`` becomes ``now`` when it has none, so it stays the time of the first take. A nonempty run_scope
        identifies the worker's local runs in this assignment (WorkItem.run_scope).
        """

    @abstractmethod
    def extend_lease(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        """Set ``lease_expires_at = now + lease_seconds`` when ``worker_id`` holds the item, without changing
        ``changed_sequence``; else raise ``WorkLeaseLostError``."""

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
    ) -> WorkItem:
        """End the held attempt with ``error``: the item becomes ``queued`` when ``retryable`` and it has attempts
        left, else ``failed``, ended at ``now``. ``metadata`` sets those keys in the same change, in either state,
        so no other end of the attempt sets them. The queue reserves RUN_SCOPE for take: a ``metadata`` with it raises
        ValueError. Raise ``WorkLeaseLostError`` unless ``worker_id`` holds the item and, if specified, ``attempt``
        equals its attempt count."""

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
    def append_log(
        self,
        queue: str,
        item_id: str,
        attempt: int,
        lines: Sequence[WorkLogLine],
        *,
        created_sequence: int | None = None,
    ) -> None:
        """Keep ``lines`` as log lines of attempt ``attempt`` (from 1) of the item. Each line's number is new in the
        attempt. A flush can follow completion. With a creation sequence, discard lines for a deleted or replaced item.
        """

    @abstractmethod
    def read_log(
        self, queue: str, item_id: str, attempt: int, *, after: int = -1, limit: int = 500
    ) -> tuple[WorkLogLine, ...]:
        """Up to ``limit`` log lines of attempt ``attempt`` of the item with a number above ``after``, in number
        order. ``limit`` is 1 to 1000 and ``after`` is from -1; ``ValueError`` otherwise."""

    @abstractmethod
    def requeue_expired(self, *, now: float | None = None) -> tuple[WorkItem, ...]:
        """Return each held item whose lease expired to ``queued``, or make it ``failed``, ended at ``now``, when it
        has no attempts left; return the changed items."""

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
    def read_changes(self, queue: str, after_sequence: int, *, limit: int = 1000) -> tuple[WorkItem, ...]:
        """The items of ``queue`` with ``changed_sequence > after_sequence``, in that order, at most ``limit``."""

    @abstractmethod
    def items(
        self,
        queue: str,
        *,
        scenario: str | None = None,
        kind: str | None = None,
        id_prefix: str | None = None,
        payload: bool = True,
    ) -> tuple[WorkItem, ...]:
        """The items of ``queue``, optionally of one scenario and kind, in ``created_sequence`` order. ``id_prefix``,
        a non-empty string, keeps only the items whose ID starts with it; a store reads only those. Raise
        ``ValueError`` for another ``id_prefix``.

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


def check_id_prefix(id_prefix: object) -> None:
    """Raise ValueError unless ``id_prefix`` is a non-empty string."""
    if not isinstance(id_prefix, str) or not id_prefix:
        raise ValueError("id_prefix must be a non-empty string")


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
    """Raise ValueError for ``after`` below -1 or ``limit`` outside 1 to 1000 (``WorkQueue.read_log``)."""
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


__all__ = [
    "DEFERRED_ATTEMPTS",
    "FINAL_STATES",
    "HELD_STATES",
    "LEASE_RETRY_MAX_SECONDS",
    "MAX_LOG_LINES",
    "MAX_LOG_MESSAGE",
    "RUN_SCOPE",
    "WORK_STATES",
    "JsonValue",
    "LeaseExtender",
    "NewWork",
    "WorkConflictError",
    "WorkItem",
    "WorkLeaseLostError",
    "WorkLogLine",
    "WorkQueue",
    "WorkState",
    "check_log_page",
    "check_page",
    "clock",
    "is_finite_time",
]
