"""Queue contracts: what each work queue carries, who adds its items and who runs them.

A ``QueueContract`` is the whole protocol of one queue of the shared store. It names the queue, the services that add
items to it and the services that take them, and, for each kind of item, the message types of the payload, the
result and the progress entries (``reef.core.messages``). Producers build items with ``WorkKind.new_work``, and
readers parse stored items with ``WorkKind.payload_of``, ``result_of`` and ``progress_of``, so that each stored
object has one parser.

The queue runs items with the same serial key in creation order. An item waits until its available time.
``reef.core.work.catalog`` lists all queue contracts. The services reference is generated from that list.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Generic, Literal, TypeVar, cast

from reef.core.messages import Message
from reef.protocol.base import JsonValue, MessageError, finite_float, require_integer, require_text

#: The state of a work item. ``finished`` and ``failed`` are final.
WorkState = Literal["queued", "assigned", "running", "finished", "failed"]
WORK_STATES: tuple[WorkState, ...] = ("queued", "assigned", "running", "finished", "failed")
FINAL_STATES: frozenset[str] = frozenset({"finished", "failed"})
HELD_STATES: frozenset[str] = frozenset({"assigned", "running"})
#: The states that are not final: the item waits for a worker, or a worker holds it.
OPEN_STATES: frozenset[str] = frozenset({"queued"}) | HELD_STATES
#: The metadata key of a work item that a worker gave back because its work found no capacity of a service that it
#: needs (``WorkQueue.give_back`` with ``deferred``): the number of such give-backs, a positive int. An item without
#: the key, such as one that an earlier Reef gave back, has the count 0.
DEFERRED_ATTEMPTS = "deferred_attempts"
#: The metadata key of the run scope of the current attempt (``WorkQueue.take``, ``WorkItem.run_scope``): a JSON
#: object ``{"attempt": the attempt count, "scope": a non-empty string}``. Only ``take`` writes it.
RUN_SCOPE = "reef_worker_run_scope"
#: The metadata key of when the current attempt was taken (``WorkQueue.take``, ``WorkItem.attempt_started_at``): a
#: JSON object ``{"attempt": the attempt count, "at": finite Unix seconds}``. Only ``take`` writes it.
ATTEMPT_STARTED_AT = "reef_attempt_started_at"
#: The metadata key of the deadline that a worker gave the item's counted attempt (``WorkItem.attempt_deadline``): a
#: JSON object ``{"attempt": the counted attempt, "at": finite Unix seconds}``, with ``"waits_for"``, a non-empty
#: string, once a worker gave the attempt back to wait for other work (``WorkItem.deadline_entry``).
#: ``WorkQueue.retry`` removes it with ``DEFERRED_ATTEMPTS``.
ATTEMPT_DEADLINE = "attempt_deadline"
#: Metadata keys reserved for ``WorkQueue.take``; callers cannot pass them to fail, give_back, relabel or write.
TAKE_RESERVED_METADATA = frozenset({RUN_SCOPE, ATTEMPT_STARTED_AT})


@dataclass(frozen=True, slots=True)
class WorkOutcome:
    """One item's result and retry state for ranking without reading its lease, payload or progress.

    The queue supplies the kind from the prefix filter. The sequence lets readers
    check that the ranking still describes the requested page.
    """

    id: str
    kind: str
    state: WorkState
    result: Mapping[str, JsonValue] | None
    error: str | None
    metadata: Mapping[str, JsonValue]
    changed_sequence: int

    @property
    def final(self) -> bool:
        return self.state in FINAL_STATES


class ResultMessage:
    """The message of a work item's result, once a reader decoded it."""

    __slots__ = ("message",)

    def __init__(self) -> None:
        self.message: Message | None = None


@dataclass(frozen=True)
class WorkItem:
    """One item of work in a queue.

    Values:

    - ``queue`` and ``id`` are non-empty strings; ``id`` is unique in its queue and is a function of the inputs.
    - ``scenario`` names the scenario the work belongs to. ``kind`` is a non-empty string that workers filter on.
    - ``payload`` is a JSON object, the input of the work.
    - ``serial_key`` is None or a non-empty string. Items with the same key run one at a time.
    - ``submission_mode`` records ``append`` or ``coalesce`` admission. Coalescing requires a ``serial_key``;
      the mode stays unchanged across claims, release and retry.
    - ``available_at`` and ``created_at`` are finite times in seconds.
    - ``started_at`` is None or a finite time: when a worker took the item's first attempt that was not given back
      (``WorkQueue.give_back``), or the current attempt when every earlier attempt was given back. It is None while
      ``attempt_count`` is 0, while every attempt so far was given back to wait again, and also for an item that a
      store took before it recorded this time.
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
    times and the metadata. ``WorkKind.result_of`` keeps the message of ``result`` in ``result_message``, because a
    reader that holds the items of an evaluation reads each result again whenever another item changes.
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
    result_message: ResultMessage = field(default_factory=ResultMessage, init=False, repr=False, compare=False)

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
        require_integer(self.attempt_count, "attempt_count")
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
        require_integer(self.created_sequence, "created_sequence", minimum=1)
        require_integer(self.changed_sequence, "changed_sequence", minimum=self.created_sequence)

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
    def attempt_started_at(self) -> float | None:
        """When a worker took this attempt (``attempt_count``), or None when unknown."""
        if self.attempt_count < 1:
            return None
        recorded = self.metadata.get(ATTEMPT_STARTED_AT)
        if isinstance(recorded, Mapping):
            attempt = recorded.get("attempt")
            at = finite_float(recorded.get("at"))
            if not isinstance(attempt, bool) and attempt == self.attempt_count and at is not None:
                return at
        if self.attempt_count == 1:
            return self.started_at
        return None

    @property
    def counted_attempt(self) -> int:
        """The number of the current attempt of a held item among those that no worker gave back, from 1. It stays the
        same when a worker gives the item back and another takes it, and grows after a failure or an expired lease."""
        return self.attempt_count - self.stopped_attempt_count

    @property
    def attempt_deadline(self) -> float | None:
        """The deadline of the current counted attempt, in Unix seconds on the queue's clock, or None when no worker
        set one for it."""
        recorded = self.metadata.get(ATTEMPT_DEADLINE)
        if isinstance(recorded, Mapping) and recorded.get("attempt") == self.counted_attempt:
            return finite_float(recorded.get("at"))
        return None

    @property
    def attempt_waits_for(self) -> str | None:
        """What the current counted attempt waited for at its last give-back, or None when no worker recorded it."""
        recorded = self.metadata.get(ATTEMPT_DEADLINE)
        if self.attempt_deadline is None or not isinstance(recorded, Mapping):
            return None
        waits_for = recorded.get("waits_for")
        return waits_for if isinstance(waits_for, str) and waits_for else None

    def deadline_entry(self, at: float, waits_for: str | None = None) -> dict[str, JsonValue]:
        """The value of ``metadata[ATTEMPT_DEADLINE]`` that gives the current counted attempt the deadline ``at``, and
        says what it waits for, unless that is None or empty."""
        entry: dict[str, JsonValue] = {"attempt": self.counted_attempt, "at": at}
        return {**entry, "waits_for": waits_for} if waits_for else entry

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
    return finite_float(value) is not None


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

    Purpose: a worker writes the lines of the attempt that it runs (``WorkLogs.append``); readers read them
    (``WorkLogs.read``).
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


PayloadT = TypeVar("PayloadT", bound=Message)
ResultT = TypeVar("ResultT", bound=Message)
ProgressT = TypeVar("ProgressT", bound=Message)


@dataclass(frozen=True)
class WorkKind(Generic[PayloadT, ResultT, ProgressT]):
    """One kind of item of a queue, and the message types of its payload, result and progress entries.

    Values: ``kind`` is the item's ``kind``, or a family of kinds written with one ``{name}`` placeholder at its end,
    such as ``training_job:{component}``: the family holds every kind with the text before the placeholder as prefix
    and a non-empty rest. ``summary`` says in one sentence what an item of the kind asks for. ``payload``,
    ``result`` and ``progress`` are the message types of the item's payload, of the result that the worker stores
    when the item finishes, and of each progress entry. ``EmptyMessage`` stands for an object that holds nothing.

    Purpose: a queue's contract holds one per kind; producers and readers of the kind's items use its methods.
    """

    kind: str
    summary: str
    payload: type[PayloadT]
    result: type[ResultT]
    progress: type[ProgressT]

    def __post_init__(self) -> None:
        require_text(self.kind, "kind")
        require_text(self.summary, "summary")
        if "{" in self.kind and (self.kind.count("{") != 1 or not self.kind.endswith("}")):
            raise ValueError("a family of kinds ends with its one {name} placeholder")

    @property
    def prefix(self) -> str | None:
        """The text before the placeholder of a family of kinds; None for one kind."""
        return self.kind[: self.kind.index("{")] if "{" in self.kind else None

    def matches(self, kind: str) -> bool:
        """Whether ``kind`` is this kind, or a kind of this family."""
        prefix = self.prefix
        if prefix is None:
            return kind == self.kind
        return kind.startswith(prefix) and len(kind) > len(prefix)

    def new_work(
        self,
        queue: str,
        item_id: str,
        scenario: str,
        kind: str,
        payload: PayloadT,
        *,
        serial_key: str | None = None,
        available_at: float | None = None,
    ) -> NewWork:
        """The ``NewWork`` of an item of this kind with ``payload``."""
        if not self.matches(kind):
            raise ValueError(f"{kind!r} is not a kind of {self.kind!r}")
        if not isinstance(payload, self.payload):
            raise TypeError(f"the payload of {self.kind!r} is a {self.payload.__name__}")
        return NewWork(queue, item_id, scenario, kind, payload.to_json(), serial_key, available_at)

    def payload_of(self, item: WorkItem) -> PayloadT:
        """The payload message of ``item``.

        Raises:
            MessageError: ``item`` is not of this kind, or its payload is not a valid message.
        """
        self.check(item)
        return self.payload.from_json(item.payload)

    def result_of(self, item: WorkItem | WorkOutcome) -> ResultT | None:
        """The result message of ``item``; None while it has no result."""
        self.check(item)
        if item.result is None:
            return None
        if not isinstance(item, WorkItem):
            return self.result.from_json(item.result)
        if not isinstance(item.result_message.message, self.result):
            item.result_message.message = self.result.from_json(item.result)
        return cast(ResultT, item.result_message.message)

    def progress_of(self, item: WorkItem) -> tuple[ProgressT, ...]:
        """The progress messages of ``item``, in the order that its worker added them."""
        self.check(item)
        return tuple(self.progress.from_json(entry) for entry in item.progress)

    def check(self, item: WorkItem | WorkOutcome) -> None:
        """Raise ``MessageError`` unless ``item`` is of this kind."""
        if not self.matches(item.kind):
            raise MessageError(f"item {item.id} of kind {item.kind!r} is not a {self.kind!r} item")


#: A ``WorkKind`` of any message types: the kinds of one queue have different ones.
AnyWorkKind = WorkKind[Any, Any, Any]


@dataclass(frozen=True)
class QueueContract:
    """The protocol of one work queue: its items, who adds them, and who runs them.

    Values: ``name`` is the queue name in the store. ``summary`` says in one sentence what the queue is for.
    ``producers`` and ``consumers`` are non-empty tuples of names (``reef.execution.workers.SERVICE_NAMES``):
    the services that add items and the services whose workers take them. ``kinds`` holds one ``WorkKind`` for each
    kind of item, and no stored kind matches two of them. ``metadata`` maps each metadata key that code writes on the
    queue's items to one sentence about its value and its readers.

    Purpose: the module that runs the queue's items defines it; ``reef.deploy.server.service_contracts`` lists it.
    """

    name: str
    summary: str
    producers: tuple[str, ...]
    consumers: tuple[str, ...]
    kinds: tuple[AnyWorkKind, ...]
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_text(self.name, "name")
        require_text(self.summary, "summary")
        if not self.producers or not self.consumers or not self.kinds:
            raise ValueError(f"queue {self.name} names its producers, its consumers and its kinds")
        names = [kind.kind for kind in self.kinds]
        if len(set(names)) != len(names):
            raise ValueError(f"queue {self.name} names a kind twice")
        for first, second in combinations(self.kinds, 2):
            # A family matches a nonempty suffix, including a narrower family's placeholder.
            if first.matches(second.kind) or second.matches(first.kind):
                raise ValueError(f"queue {self.name} has overlapping kinds {first.kind!r} and {second.kind!r}")

    def work_kind(self, kind: str) -> AnyWorkKind:
        """The ``WorkKind`` that ``kind`` belongs to.

        Raises:
            MessageError: no kind of this queue matches ``kind``.
        """
        for work_kind in self.kinds:
            if work_kind.matches(kind):
                return work_kind
        raise MessageError(f"queue {self.name} has no kind {kind!r}")


__all__ = [
    "ATTEMPT_DEADLINE",
    "ATTEMPT_STARTED_AT",
    "DEFERRED_ATTEMPTS",
    "FINAL_STATES",
    "HELD_STATES",
    "MAX_LOG_LINES",
    "MAX_LOG_MESSAGE",
    "OPEN_STATES",
    "RUN_SCOPE",
    "TAKE_RESERVED_METADATA",
    "WORK_STATES",
    "AnyWorkKind",
    "NewWork",
    "QueueContract",
    "WorkItem",
    "WorkKind",
    "WorkLogLine",
    "WorkState",
    "is_finite_time",
]
