"""Queue contracts: what each work queue carries, who adds its items and who runs them.

A ``QueueContract`` is the whole protocol of one queue of the shared store. It names the queue, the services that add
items to it and the services that take them, and, for each kind of item, the message types of the payload, the
result and the progress entries (``reef.core.messages``). Producers build items with ``WorkKind.new_work``, and
readers parse stored items with ``WorkKind.payload_of``, ``result_of`` and ``progress_of``, so that each stored
object has one parser.

Each queue's contract lives beside the code that runs its items. ``reef.api.contracts`` lists all of them, and the
services reference of the documentation is generated from that list.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from reef.core.messages import Message, MessageError
from reef.core.values import require_text
from reef.storage.coordination.work_queue import NewWork, WorkItem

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
        claim_group: str | None = None,
    ) -> NewWork:
        """The ``NewWork`` of an item of this kind with ``payload``."""
        if not self.matches(kind):
            raise ValueError(f"{kind!r} is not a kind of {self.kind!r}")
        if not isinstance(payload, self.payload):
            raise TypeError(f"the payload of {self.kind!r} is a {self.payload.__name__}")
        return NewWork(queue, item_id, scenario, kind, payload.to_json(), serial_key, available_at, claim_group)

    def payload_of(self, item: WorkItem) -> PayloadT:
        """The payload message of ``item``.

        Raises:
            MessageError: ``item`` is not of this kind, or its payload is not a valid message.
        """
        self.check(item)
        return self.payload.from_json(item.payload)

    def result_of(self, item: WorkItem) -> ResultT | None:
        """The result message of ``item``; None while it has no result."""
        self.check(item)
        return None if item.result is None else self.result.from_json(item.result)

    def progress_of(self, item: WorkItem) -> tuple[ProgressT, ...]:
        """The progress messages of ``item``, in the order that its worker added them."""
        self.check(item)
        return tuple(self.progress.from_json(entry) for entry in item.progress)

    def check(self, item: WorkItem) -> None:
        """Raise ``MessageError`` unless ``item`` is of this kind."""
        if not self.matches(item.kind):
            raise MessageError(f"item {item.id} of kind {item.kind!r} is not a {self.kind!r} item")


#: A ``WorkKind`` of any message types: the kinds of one queue have different ones.
AnyWorkKind = WorkKind[Any, Any, Any]


@dataclass(frozen=True)
class QueueContract:
    """The protocol of one work queue: its items, who adds them, and who runs them.

    Values: ``name`` is the queue name in the store. ``summary`` says in one sentence what the queue is for.
    ``producers`` and ``consumers`` are non-empty tuples of service names (``reef.execution.workers.SERVICE_NAMES``):
    the services that add items and the services whose workers take them. ``kinds`` holds one ``WorkKind`` for each
    kind of item, and no stored kind matches two of them. ``metadata`` maps each metadata key that code writes on the
    queue's items to one sentence about its value and its readers.

    Purpose: the module that runs the queue's items defines it; ``reef.api.contracts`` lists it.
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

    def work_kind(self, kind: str) -> AnyWorkKind:
        """The ``WorkKind`` that ``kind`` belongs to.

        Raises:
            MessageError: no kind of this queue matches ``kind``.
        """
        for work_kind in self.kinds:
            if work_kind.matches(kind):
                return work_kind
        raise MessageError(f"queue {self.name} has no kind {kind!r}")


__all__ = ["AnyWorkKind", "QueueContract", "WorkKind"]
