"""Read and pagination collaborator for ``RemoteWorkQueue``.

Split out from ``reef.data.client`` with an explicit ABC transport and zero back-references.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import pairwise
from typing import ClassVar, Literal

from reef.core.http.resources import Resource
from reef.core.work.queue import WorkItem
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.base import JsonValue, require_integer
from reef.storage.coordination.work_queue import (
    WorkQueue,
    check_id_prefix,
    check_page,
    check_prefix_state_counts,
    check_states,
)

#: Bound read requests before adapting them to the server's JSON size limit.
READ_PAGE_SIZE = 200


class RemoteQueueReadTransport(ABC):
    """Transport operations and shared state that ``RemoteWorkQueueReads`` requires.

    Values: ``size_error`` is the exception raised on HTTP 413 responses that triggers batch halving.
    ``lock_queue``, when set, backs ``locked_item`` for ``JOBS_QUEUE`` only.
    Purpose: ``RemoteWorkQueue`` implements this contract so ``RemoteWorkQueueReads`` depends on
    one cohesive object without mixin inheritance or import cycles.
    """

    size_error: ClassVar[type[Exception]]
    lock_queue: WorkQueue | None

    @abstractmethod
    def request_json(
        self,
        method: str,
        path: str,
        body: Mapping[str, object] | None = None,
        *,
        params: Mapping[str, str | int] | None = None,
        missing_ok: bool = False,
    ) -> dict[str, object] | None: ...

    @abstractmethod
    def resource(self, queue: str) -> Resource: ...

    @abstractmethod
    def collection_path(self, queue: str, action: str) -> str: ...

    @abstractmethod
    def item_path(self, queue: str, item_id: str, action: str = "read") -> str: ...

    @abstractmethod
    def response_item(self, value: object) -> WorkItem: ...

    @abstractmethod
    def response_items(self, value: object, field: str = "items") -> tuple[WorkItem, ...]: ...

    @abstractmethod
    def check_identifier(self, value: str, name: str) -> None: ...


class RemoteWorkQueueReads:
    """Read, locking, batch, pagination, and counting collaborator for ``RemoteWorkQueue``.

    Values: ``transport`` is the ``RemoteQueueReadTransport`` supplying HTTP requests, route
    resolution, item decoding, identifier validation, HTTP 413 exception type, and optional local
    locking queue.
    Purpose: ``RemoteWorkQueue`` constructs one instance in ``__init__`` and delegates read
    operations to it without mixin inheritance.
    """

    def __init__(self, transport: RemoteQueueReadTransport) -> None:
        self.transport = transport

    def read(self, queue: str, item_id: str) -> WorkItem | None:
        value = self.transport.request_json("GET", self.transport.item_path(queue, item_id), missing_ok=True)
        return None if value is None else self.transport.response_item(value)

    @contextmanager
    def locked_item(self, queue: str, item_id: str) -> Iterator[WorkItem | None]:
        if queue != JOBS_QUEUE or self.transport.lock_queue is None:
            raise ValueError("locked_item requires an explicitly configured local training jobs queue")
        with self.transport.lock_queue.locked_item(queue, item_id) as item:
            yield item

    def read_items(self, queue: str, item_ids: Sequence[str], *, payload: bool = True) -> tuple[WorkItem, ...]:
        path = self.transport.collection_path(queue, "read-batch")
        for item_id in item_ids:
            self.transport.check_identifier(item_id, "item_id")
        pending = deque(
            list(item_ids[start : start + READ_PAGE_SIZE]) for start in range(0, len(item_ids), READ_PAGE_SIZE)
        )
        found: list[WorkItem] = []
        while pending:
            batch = pending.popleft()
            try:
                value = self.transport.request_json(
                    "POST",
                    path,
                    {"ids": batch, "payload": payload},
                )
            except self.transport.size_error:
                if len(batch) == 1:
                    raise
                middle = len(batch) // 2
                pending.appendleft(batch[middle:])
                pending.appendleft(batch[:middle])
                continue
            found.extend(self.transport.response_items(value))
        return tuple(found)

    def read_pages(
        self,
        queue: str,
        action: Literal["search", "changes"],
        filters: Mapping[str, object],
        *,
        after_sequence: int = 0,
        limit: int | None = None,
    ) -> tuple[WorkItem, ...]:
        """Read ordered live pages, reducing oversized responses without advancing their cursor."""
        found: list[WorkItem] = []
        page_size = READ_PAGE_SIZE
        while limit is None or len(found) < limit:
            page_limit = page_size if limit is None else min(page_size, limit - len(found))
            try:
                value = self.transport.request_json(
                    "POST",
                    self.transport.collection_path(queue, action),
                    {**filters, "after_sequence": after_sequence, "limit": page_limit},
                )
            except self.transport.size_error:
                if page_limit == 1:
                    raise
                page_size = max(1, page_limit // 2)
                continue
            page = self.transport.response_items(value)
            has_more = value.get("has_more", False) if value is not None else False
            if not isinstance(has_more, bool):
                raise ValueError("the queue page has_more must be a boolean")
            if len(page) > page_limit:
                raise ValueError("the queue page exceeds its requested limit")
            sequences = [item.changed_sequence if action == "changes" else item.created_sequence for item in page]
            if sequences and (
                sequences[0] <= after_sequence or any(left >= right for left, right in pairwise(sequences))
            ):
                raise ValueError("the queue page sequence must strictly advance")
            if action == "changes":
                # A live item can change again after an earlier page; return its latest observed row once.
                latest = {item.id: item for item in found}
                latest.update((item.id, item) for item in page)
                found = sorted(latest.values(), key=lambda item: item.changed_sequence)
            else:
                found.extend(page)
            if not has_more:
                break
            if not sequences:
                raise ValueError("an empty queue page cannot have more items")
            after_sequence = sequences[-1]
        return tuple(found)

    def read_changes(self, queue: str, after_sequence: int, *, limit: int = 1000) -> tuple[WorkItem, ...]:
        require_integer(limit, "limit", minimum=1)
        return self.read_pages(queue, "changes", {}, after_sequence=after_sequence, limit=limit)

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
        if id_prefix is not None:
            check_id_prefix(id_prefix)
        body: dict[str, JsonValue] = {
            "scenario": scenario,
            "operation": None if kind is None else self.transport.resource(queue).operation(kind),
            "id_prefix": id_prefix,
            "payload": payload,
        }
        if states is not None:
            # Omit the field when unfiltered so older servers remain compatible.
            body["states"] = list(check_states(states))
        return self.read_pages(queue, "search", body)

    def prefix_state_counts(
        self,
        queue: str,
        *,
        scenario: str,
        kind: str,
        id_prefix: str,
        marker: str,
    ) -> dict[str, tuple[int, str, bool]]:
        check_prefix_state_counts(queue, scenario, kind, id_prefix, marker)
        value = self.transport.request_json(
            "POST",
            self.transport.collection_path(queue, "prefix-state-counts"),
            {
                "scenario": scenario,
                "operation": self.transport.resource(queue).operation(kind),
                "id_prefix": id_prefix,
                "marker": marker,
            },
        )
        entries = None if value is None else value.get("counts")
        if not isinstance(entries, dict):
            raise ValueError("the prefix count response must contain counts")
        counts: dict[str, tuple[int, str, bool]] = {}
        for state, entry in entries.items():
            if (
                not isinstance(entry, list)
                or len(entry) != 3
                or type(entry[0]) is not int
                or entry[0] < 0
                or not isinstance(entry[1], str)
                or not isinstance(entry[2], bool)
            ):
                raise ValueError("a prefix count must be [count, greatest ID, marked]")
            counts[state] = (entry[0], entry[1], entry[2])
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
        check_page(state, before_sequence, limit)
        return self.transport.response_items(
            self.transport.request_json(
                "POST",
                self.transport.collection_path(queue, "page"),
                {
                    "scenario": scenario,
                    "state": state,
                    "before_sequence": before_sequence,
                    "limit": limit,
                    "operation": None if kind is None else self.transport.resource(queue).operation(kind),
                },
            )
        )

    def counts(self, queue: str, *, scenario: str, kind: str | None = None) -> Mapping[str, int]:
        value = self.transport.request_json(
            "POST",
            self.transport.collection_path(queue, "counts"),
            {
                "scenario": scenario,
                "operation": None if kind is None else self.transport.resource(queue).operation(kind),
            },
        )
        entries = None if value is None else value.get("counts")
        if not isinstance(entries, dict):
            raise ValueError("the count response must contain counts")
        counts: dict[str, int] = {}
        for state, count in entries.items():
            if type(count) is not int or count < 0:
                raise ValueError("work state counts must be nonnegative integers")
            counts[state] = count
        return counts
