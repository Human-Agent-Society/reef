"""How the Data Service's work queue client reads items (``RemoteWorkReads``): the path of a queue's resource, the
decoding of an item with its private assignment credential, and every read operation."""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Literal
from urllib.parse import quote

from reef.core.http.data import CLAIM_FIELDS, object_value, work_item
from reef.core.http.resources import RESOURCES, Resource, data_path
from reef.core.messages import read_int, read_optional_number
from reef.core.work.queue import WorkItem
from reef.data.http_client import DataClient, RemoteQueueSizeError, RemoteQueueUnavailableError
from reef.data.wire import check_path_identifier
from reef.protocol.base import JsonValue, require_integer
from reef.storage.coordination.work_queue import (
    PrefixChanges,
    WorkBacklog,
    WorkQueue,
    check_id_prefix,
    check_kinds,
    check_page,
    check_prefix_changes,
    check_prefix_state_counts,
    check_states,
)

#: Completed attempts retain their credentials for late diagnostic flushes, within this bounded cache.
MAX_CACHED_CLAIMS = 4096
#: Bound read requests before adapting them to the server's JSON size limit.
READ_PAGE_SIZE = 200
#: The most changes of a queue that ``RemoteWorkReads.prefix_changes`` reads before it reads the whole set instead.
PREFIX_FEED_LIMIT = 2000
#: The first step of ``RemoteWorkReads.feed_tail`` past a change that it read.
TAIL_PROBE_STEP = 1024
#: The errors of a read of the changes or of a count after which ``RemoteWorkReads.prefix_changes`` reads the whole
#: set instead: a change too large for any response, one that does not decode (such as one of an operation that this
#: Reef does not know), and a route that does not answer after its retries.
UNREAD_FEED_ERRORS = (RemoteQueueSizeError, RemoteQueueUnavailableError, ValueError)


class RemoteWorkReads(WorkQueue):
    """The part of the HTTP work queue client that reads items.

    Values: the concrete client binds ``http`` to its Data Service connection, and ``claim_lock``, ``claims`` and
    ``claims_by_attempt`` to its cache of assignment credentials. ``changes_supports_payload`` records whether the
    server reads changes without payloads. ``resource``, ``collection_path`` and ``item_path`` give the path of a
    registered queue. ``response_item`` decodes an item of a response and keeps the credential that comes with it.
    ``read_items`` and ``read_pages`` ask for at most ``READ_PAGE_SIZE`` items in a request, and halve a request that
    the server refuses for its size. ``feed_tails`` maps a queue to the ``changed_sequence`` of a change of it that
    ``prefix_changes`` read last, so that the next search of a set needs few reads to find a recent one
    (``feed_tail``).

    Purpose: ``RemoteWorkQueue`` inherits it, and adds the claim and every change of an item.
    """

    http: DataClient
    claim_lock: threading.Lock
    claims: OrderedDict[tuple[str, str, int, int, str], dict[str, object]]
    claims_by_attempt: dict[tuple[str, str, int, int], dict[str, dict[str, object]]]
    changes_supports_payload: bool
    feed_tails: dict[str, int]

    def resource(self, queue: str) -> Resource:
        """The registered domain resource for this queue; unknown queues have no HTTP fallback."""
        check_path_identifier(queue, "queue")
        resource = RESOURCES.get(queue)
        if resource is None:
            raise ValueError("the queue has no registered domain resource")
        return resource

    def collection_path(self, queue: str, action: str) -> str:
        """Resolve an action only after validating the registered queue name."""
        self.resource(queue)
        return data_path(queue, action)

    def item_path(self, queue: str, item_id: str, action: str = "read") -> str:
        """The escaped path of one item."""
        check_path_identifier(item_id, "item_id")
        self.resource(queue)
        return data_path(queue, action, quote(item_id, safe=""))

    def response_item(self, value: object) -> WorkItem:
        """Decode a lossless item response and retain any private assignment credential."""
        item = work_item(value)
        if isinstance(value, dict) and isinstance(value.get("lease"), dict):
            lease = value["lease"]
            credential = {name: lease[name] for name in CLAIM_FIELDS}
            worker = credential["worker_id"]
            if not isinstance(worker, str) or worker != item.worker_id or credential["attempt"] != item.attempt_count:
                raise ValueError("a queue response has an inconsistent lease")
            key = (item.queue, item.id, item.created_sequence, item.attempt_count, worker)
            with self.claim_lock:
                self.claims[key] = credential
                self.claims_by_attempt.setdefault(key[:4], {})[worker] = credential
                self.claims.move_to_end(key)
                while len(self.claims) > MAX_CACHED_CLAIMS:
                    evicted_key, _ = self.claims.popitem(last=False)
                    by_worker = self.claims_by_attempt.get(evicted_key[:4])
                    if by_worker is not None:
                        by_worker.pop(evicted_key[4], None)
                        if not by_worker:
                            self.claims_by_attempt.pop(evicted_key[:4], None)
        return item

    def response_items(self, value: object, field: str = "items") -> tuple[WorkItem, ...]:
        """Decode an explicitly named sequence of lossless item responses."""
        if not isinstance(value, dict) or not isinstance(value.get(field), list):
            raise ValueError(f"the queue response must contain {field}, a list")
        return tuple(self.response_item(item) for item in value[field])

    def read(self, queue: str, item_id: str) -> WorkItem | None:
        value = self.http.request_json("GET", self.item_path(queue, item_id), missing_ok=True)
        return None if value is None else self.response_item(value)

    def read_items(self, queue: str, item_ids: Sequence[str], *, payload: bool = True) -> tuple[WorkItem, ...]:
        path = self.collection_path(queue, "read-batch")
        for item_id in item_ids:
            check_path_identifier(item_id, "item_id")
        pending = deque(
            list(item_ids[start : start + READ_PAGE_SIZE]) for start in range(0, len(item_ids), READ_PAGE_SIZE)
        )
        found: list[WorkItem] = []
        while pending:
            batch = pending.popleft()
            try:
                value = self.http.request_json(
                    "POST",
                    path,
                    {"ids": batch, "payload": payload},
                )
            except RemoteQueueSizeError:
                if len(batch) == 1:
                    raise
                middle = len(batch) // 2
                pending.appendleft(batch[middle:])
                pending.appendleft(batch[:middle])
                continue
            found.extend(self.response_items(value))
        return tuple(found)

    def read_pages(
        self,
        queue: str,
        action: Literal["search", "changes"],
        filters: Mapping[str, object],
        *,
        after_sequence: int = 0,
        limit: int | None = None,
        max_pages: int | None = None,
    ) -> tuple[tuple[WorkItem, ...], bool]:
        """Read ordered live pages, reducing oversized responses without advancing their cursor. With ``max_pages``,
        stop after that many pages that the server answered. Return the items, and whether the server had more after
        them."""
        found: list[WorkItem] = []
        changes: OrderedDict[str, WorkItem] = OrderedDict()
        page_size = READ_PAGE_SIZE
        consecutive_ok = 0
        pages = 0
        # A larger page size that fails doubles the number of successful pages before the next attempt to grow.
        pages_before_growth = 2
        page_size_grew = False
        more = True
        while True:
            count = len(changes) if action == "changes" else len(found)
            if limit is not None and count >= limit:
                break
            page_limit = page_size if limit is None else min(page_size, limit - count)
            try:
                value = self.http.request_json(
                    "POST",
                    self.collection_path(queue, action),
                    {**filters, "after_sequence": after_sequence, "limit": page_limit},
                )
            except RemoteQueueSizeError:
                if page_limit == 1:
                    raise
                if page_size_grew:
                    pages_before_growth *= 2
                    page_size_grew = False
                consecutive_ok = 0
                page_size = max(1, page_limit // 2)
                continue
            page = self.response_items(value)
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
                # Sequences strictly advance, so each new version belongs at the end.
                for item in page:
                    changes[item.id] = item
                    changes.move_to_end(item.id)
            else:
                found.extend(page)
            pages += 1
            more = has_more
            if not has_more or pages == max_pages:
                break
            if not sequences:
                raise ValueError("an empty queue page cannot have more items")
            after_sequence = sequences[-1]
            if page_size_grew:
                # The larger size works, so the next growth needs no longer wait.
                pages_before_growth = 2
                page_size_grew = False
            consecutive_ok += 1
            if page_size < READ_PAGE_SIZE and consecutive_ok >= pages_before_growth:
                page_size = min(READ_PAGE_SIZE, page_size * 2)
                page_size_grew = True
                consecutive_ok = 0
        return tuple(changes.values()) if action == "changes" else tuple(found), more

    def read_changes(
        self,
        queue: str,
        after_sequence: int,
        *,
        limit: int = 1000,
        payload: bool = True,
    ) -> tuple[WorkItem, ...]:
        return self.read_change_pages(queue, after_sequence, limit=limit, payload=payload)[0]

    def read_change_pages(
        self, queue: str, after_sequence: int, *, limit: int, payload: bool, max_pages: int | None = None
    ) -> tuple[tuple[WorkItem, ...], bool]:
        """The changes of ``queue`` after ``after_sequence``, and whether it has more after them (``read_pages``)."""
        require_integer(limit, "limit", minimum=1)
        if not payload and self.changes_supports_payload:
            try:
                return self.read_pages(
                    queue,
                    "changes",
                    {"payload": False},
                    after_sequence=after_sequence,
                    limit=limit,
                    max_pages=max_pages,
                )
            except ValueError as exc:
                if "payload" not in str(exc):
                    raise
                self.changes_supports_payload = False
        items, has_more = self.read_pages(
            queue, "changes", {}, after_sequence=after_sequence, limit=limit, max_pages=max_pages
        )
        if not payload:
            items = tuple(replace(item, payload={}) for item in items)
        return items, has_more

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
            "operation": None if kind is None else self.resource(queue).operation(kind),
            "id_prefix": id_prefix,
            "payload": payload,
        }
        if states is not None:
            # Omit the field when unfiltered so older servers remain compatible.
            body["states"] = list(check_states(states))
        return self.read_pages(queue, "search", body)[0]

    def prefix_changes(
        self, queue: str, after_sequence: int, *, scenario: str, kind: str, id_prefix: str
    ) -> PrefixChanges:
        """As ``WorkQueue.prefix_changes``, with the routes that the Data Service has: the changes of the queue after
        ``after_sequence`` (``changes``), of which the answer keeps those of the set, and then the count
        (``prefix-state-counts``).

        The search of a set (``search``) reads its pages one after the other, so an item of an early page can change
        before a later page is read. So ``sequence`` is never a sequence that a search read: it is that of a change
        that was read before the search, and the search holds every change up to it. The first read finds one near
        the newest change (``feed_tail``), then reads the whole set. A read that finds ``PREFIX_FEED_LIMIT`` changes
        of the queue or more reads the whole set after them. A change or a count that this reader cannot read
        (``UNREAD_FEED_ERRORS``) also gives the whole set, with ``after_sequence`` as ``sequence`` (0 for the first
        read): the changes of the queue cannot make a read of the set fail."""
        check_prefix_changes(queue, after_sequence, scenario, kind, id_prefix)

        def whole_set(sequence: int) -> PrefixChanges:
            found = self.items(queue, scenario=scenario, kind=kind, id_prefix=id_prefix, payload=False)
            return PrefixChanges(len(found), found, sequence, complete=True)

        if after_sequence == 0:
            try:
                tail = self.feed_tail(queue)
            except UNREAD_FEED_ERRORS:
                tail = 0
            return whole_set(tail)
        latest: dict[str, WorkItem] = {}
        sequence = after_sequence
        count: int | None = None
        try:
            # One page of the server for each call, so the number of pages is bounded. A page that the server made
            # smaller for its size does not end the read: a settle decides from the items, so none may be old.
            for _ in range(PREFIX_FEED_LIMIT // READ_PAGE_SIZE):
                page, has_more = self.read_change_pages(
                    queue, sequence, limit=READ_PAGE_SIZE, payload=False, max_pages=1
                )
                for item in page:
                    latest[item.id] = item
                if page:
                    sequence = page[-1].changed_sequence
                    self.feed_tails[queue] = max(self.feed_tails.get(queue, 0), sequence)
                if not has_more:
                    # The count comes last, as ``PrefixChanges`` asks. The marker only fills the route's field.
                    counts = self.prefix_state_counts(
                        queue, scenario=scenario, kind=kind, id_prefix=id_prefix, marker="marked"
                    )
                    count = sum(state_count for state_count, _, _ in counts.values())
                    break
        except UNREAD_FEED_ERRORS:
            return whole_set(after_sequence)
        if count is None:
            # Too many changes: the whole set, read after them, holds each change up to the last of them.
            return whole_set(sequence)
        mine = sorted(
            (
                item
                for item in latest.values()
                if item.scenario == scenario and item.kind == kind and item.id.startswith(id_prefix)
            ),
            key=lambda item: item.created_sequence,
        )
        return PrefixChanges(count, tuple(mine), sequence)

    def feed_tail(self, queue: str) -> int:
        """The ``changed_sequence`` of a change of ``queue`` that a read now finds near the newest, or 0 for a queue
        without a change. Each read asks for the first change after a sequence, so the answer is a change that was
        stored before the call returned. The reads start at ``feed_tails``, step forward in doubling steps from
        ``TAIL_PROBE_STEP`` until a read finds nothing, and then halve the gap: about two reads for each doubling of
        the distance to the newest change."""

        def first_after(sequence: int) -> int | None:
            found = self.read_changes(queue, sequence, limit=1, payload=False)
            return found[0].changed_sequence if found else None

        known = self.feed_tails.get(queue, 0)
        step = TAIL_PROBE_STEP
        # A read found no change after ``beyond``.
        beyond: int | None = None
        while beyond is None:
            found = first_after(known + step)
            if found is None:
                beyond = known + step
            else:
                known = found
                step *= 2
        while known < beyond:
            middle = (known + beyond) // 2
            found = first_after(middle)
            if found is None:
                beyond = middle
            else:
                known = found
                if found >= beyond:
                    # A change came during the reads. It is recent enough.
                    break
        self.feed_tails[queue] = max(self.feed_tails.get(queue, 0), known)
        return known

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
        value = self.http.request_json(
            "POST",
            self.collection_path(queue, "prefix-state-counts"),
            {
                "scenario": scenario,
                "operation": self.resource(queue).operation(kind),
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
        return self.response_items(
            self.http.request_json(
                "POST",
                self.collection_path(queue, "page"),
                {
                    "scenario": scenario,
                    "state": state,
                    "before_sequence": before_sequence,
                    "limit": limit,
                    "operation": None if kind is None else self.resource(queue).operation(kind),
                },
            )
        )

    def counts(self, queue: str, *, scenario: str, kind: str | None = None) -> Mapping[str, int]:
        value = self.http.request_json(
            "POST",
            self.collection_path(queue, "counts"),
            {
                "scenario": scenario,
                "operation": None if kind is None else self.resource(queue).operation(kind),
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

    def backlog(self, queue: str, *, kinds: Sequence[str] | None = None, now: float | None = None) -> WorkBacklog:
        check_kinds(kinds)
        resource = self.resource(queue)
        body: dict[str, JsonValue] = {}
        if kinds is not None:
            body["operations"] = [resource.operation(kind) for kind in kinds]
        value = self.http.request_json("POST", self.collection_path(queue, "backlog"), body)
        fields = object_value(value, "backlog response")
        return WorkBacklog(
            ready=read_int(fields, "ready"),
            waiting=read_int(fields, "waiting"),
            held=read_int(fields, "held"),
            oldest_ready_age_seconds=read_optional_number(fields, "oldest_ready_age_seconds"),
        )
