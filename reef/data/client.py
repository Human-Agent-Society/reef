"""Synchronous work queues through the Data Service's authenticated HTTP boundary.

Only ``locked_item`` can use an explicitly supplied local training queue. All other operations use HTTP.
The server's clock is authoritative; the inherited ``now`` arguments do not override it.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from ipaddress import ip_address
from itertools import pairwise
from typing import ClassVar, Literal
from urllib.parse import quote, urlsplit

import httpx

from reef.core.errors import ReefError
from reef.core.http.data import CLAIM_FIELDS, log_line, parse_log_line, task_incarnation, utc_time, work_item
from reef.core.http.resources import RESOURCES, ROOT, Resource, data_path
from reef.core.values import JsonValue, require_integer, require_text, strict_json_object
from reef.core.work.training import JOBS_QUEUE
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import (
    FairGroup,
    NewWork,
    WorkConflictError,
    WorkItem,
    WorkLeaseLostError,
    WorkLogLine,
    WorkLogs,
    WorkMaintenance,
    WorkQueue,
    check_id_prefix,
    check_log_page,
    check_page,
    check_prefix_state_counts,
    check_states,
)

#: Completed attempts retain their credentials for late diagnostic flushes, within this bounded cache.
MAX_CACHED_CLAIMS = 4096
#: Bound read requests before adapting them to the server's JSON size limit.
READ_PAGE_SIZE = 200


def check_path_identifier(value: str, name: str) -> None:
    """Reject identifiers whose dot segments a URL parser or reverse proxy can normalize."""
    require_text(value, name)
    if any(segment in (".", "..") for segment in value.replace("\\", "/").split("/")):
        raise ValueError(f"{name} must not contain dot path segments")


def loopback_host(host: str) -> bool:
    """Allow plaintext credentials only for localhost and literal loopback addresses."""
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class RevisionConflictError(WorkConflictError):
    """The resource still exists, but a concurrent write changed its revision."""


class RemoteQueueUnavailableError(ReefError, OSError):
    """The Data Service cannot answer after the bounded transport retries."""


class RemoteQueueSizeError(ReefError, ValueError):
    """An HTTP 413 rejects a queue request or response exceeding the server's size limit."""


class RemoteWorkQueue(WorkQueue):
    """A synchronous, thread-safe HTTP implementation of every work queue operation.

    Values: ``url`` is an absolute HTTP(S) origin with an optional literal base path and no credentials, query or
    fragment. HTTP requires a loopback host. Whitespace, control characters, backslashes, percent escapes and dot path
    segments are rejected. A final slash is allowed. Queue and task identifiers cannot contain dot path segments.
    ``token`` authenticates this service in ``deployment``. Timeouts are positive finite seconds; ``retries`` is a
    nonnegative retry count. ``lock_queue``, when supplied, serves only local training ``jobs`` critical sections.
    Purpose: service assembly replaces direct queue access with this client while preserving ``WorkQueue`` values.

    Each HTTP mutation gets one idempotency key. Transport retries retain that key and the request body. Assignment
    credentials are retained separately from public work items, bound to creation sequence, attempt and worker.
    A client cannot recover a private credential by reading an item; its worker must first claim through this client.
    """

    unavailable_errors: ClassVar[tuple[type[Exception], ...]] = (OSError, httpx.TransportError)

    def __init__(
        self,
        url: str,
        *,
        token: str,
        deployment: str = "default",
        lease_seconds: float = 60.0,
        max_attempts: Mapping[str, int] | None = None,
        default_attempts: int = 3,
        timeout_seconds: float = 30.0,
        retries: int = 2,
        lock_queue: WorkQueue | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(lease_seconds=lease_seconds, max_attempts=max_attempts, default_attempts=default_attempts)
        require_text(url, "Data Service URL")
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or any(character in url for character in ("?", "#", "\\", "%"))
            or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url)
            or parsed.netloc.endswith(":")
            or parsed.port == 0
            or "//" in parsed.path
            or any(segment in (".", "..") for segment in parsed.path.split("/"))
        ):
            raise ValueError("the Data Service URL must be an unambiguous HTTP(S) origin and literal base path")
        if parsed.scheme == "http" and not loopback_host(parsed.hostname):
            raise ValueError("the Data Service URL requires HTTPS outside loopback")
        require_text(token, "token")
        require_text(deployment, "deployment")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        self.base_url = url.rstrip("/") + ROOT
        self.retries = retries
        self.lock_queue = lock_queue
        self.claim_lock = threading.Lock()
        self.claims: OrderedDict[tuple[str, str, int, int, str], dict[str, object]] = OrderedDict()
        self.close_lock = threading.Lock()
        self.closed = False
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {token}", "X-Reef-Deployment": deployment},
            timeout=httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds)),
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )
        self.logs = RemoteWorkLogs(self)
        self.maintenance = RemoteWorkMaintenance(self)

    def close(self) -> None:
        """Release this client's connections once; the separately owned local queue remains open."""
        with self.close_lock:
            if not self.closed:
                self.closed = True
                self.client.close()
                with self.claim_lock:
                    self.claims.clear()

    def request_json(
        self,
        method: str,
        path: str,
        body: Mapping[str, object] | None = None,
        *,
        params: Mapping[str, str | int] | None = None,
        missing_ok: bool = False,
    ) -> dict[str, object] | None:
        """Read one JSON response, retrying transient failures with an unchanged idempotency key."""
        headers = {"Idempotency-Key": uuid.uuid4().hex} if method != "GET" else {}
        for retry in range(self.retries + 1):
            try:
                response = self.client.request(method, self.base_url + path, json=body, params=params, headers=headers)
            except httpx.TransportError as error:
                if retry == self.retries:
                    raise RemoteQueueUnavailableError("the Data Service did not answer the queue request") from error
                time.sleep(min(0.1 * 2**retry, 1.0))
                continue
            if response.status_code in (429, 502, 503, 504):
                if retry == self.retries:
                    raise RemoteQueueUnavailableError(f"the Data Service returned HTTP {response.status_code}")
                time.sleep(min(0.1 * 2**retry, 1.0))
                continue
            if response.status_code == 413:
                raise RemoteQueueSizeError("the queue request or response exceeds the server's size limit")
            try:
                value = strict_json_object(response.content)
            except ValueError as error:
                raise RemoteQueueUnavailableError("the Data Service returned an invalid JSON object") from error
            if response.is_success:
                return value
            problem = value.get("error")
            fields = problem if isinstance(problem, dict) else {}
            if response.status_code == 404 and missing_ok and fields.get("code") == "not_found":
                return None
            message = fields.get("message")
            detail = message if isinstance(message, str) else f"queue request failed with HTTP {response.status_code}"
            if fields.get("code") == "lease_lost":
                raise WorkLeaseLostError(detail)
            if response.status_code == 409 and fields.get("code") == "control_lease_lost":
                raise ControlLeaseConflictError(detail)
            if response.status_code == 409 and fields.get("code") == "revision_conflict":
                raise RevisionConflictError(detail)
            if response.status_code == 409:
                raise WorkConflictError(detail)
            if response.status_code in (400, 422):
                raise ValueError(detail)
            if response.status_code in (401, 403):
                raise PermissionError(detail)
            raise RemoteQueueUnavailableError(detail)
        raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")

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
                self.claims.move_to_end(key)
                while len(self.claims) > MAX_CACHED_CLAIMS:
                    self.claims.popitem(last=False)
        return item

    def response_items(self, value: object, field: str = "items") -> tuple[WorkItem, ...]:
        """Decode an explicitly named sequence of lossless item responses."""
        if not isinstance(value, dict) or not isinstance(value.get(field), list):
            raise ValueError(f"the queue response must contain {field}, a list")
        return tuple(self.response_item(item) for item in value[field])

    def held_claim(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        claim: WorkItem | None,
        attempt: int | None = None,
    ) -> tuple[WorkItem, dict[str, object]]:
        """Find only the credential acquired for this exact claimed item and worker."""
        item = self.read(queue, item_id) if claim is None else claim
        if (
            item is None
            or item.queue != queue
            or item.id != item_id
            or item.worker_id != worker_id
            or (attempt is not None and item.attempt_count != attempt)
        ):
            raise WorkLeaseLostError("the requested worker does not hold this task attempt")
        key = (queue, item_id, item.created_sequence, item.attempt_count, worker_id)
        with self.claim_lock:
            credential = self.claims.get(key)
            if credential is None:
                raise WorkLeaseLostError("this client has no credential for the task attempt")
            self.claims.move_to_end(key)
            return item, dict(credential)

    def producer_body(self, item: WorkItem) -> dict[str, object]:
        """Identify the observed incarnation for a producer mutation."""
        return {"incarnation": task_incarnation(item), "expected_revision": item.changed_sequence}

    def append(self, work: NewWork, *, now: float | None = None) -> WorkItem:
        check_path_identifier(work.id, "item_id")
        path = self.resource(work.queue).path
        body = self.resource(work.queue).submission(
            work.kind,
            work.scenario,
            work.payload,
            item_id=work.id,
            serial_key=work.serial_key,
            available_at=work.available_at,
            max_attempts=self.attempts_allowed(work.queue),
        )
        return self.response_item(self.request_json("POST", path, body))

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
        path = self.resource(queue).path
        body = self.resource(queue).submission(
            kind,
            scenario,
            payload,
            item_id=None,
            serial_key=serial_key,
            available_at=available_at,
            max_attempts=self.attempts_allowed(queue),
        )
        return self.response_item(self.request_json("POST", path, body))

    def response_count(self, value: object) -> int:
        """Read the nonnegative integer count of a bulk mutation."""
        if not isinstance(value, dict) or type(value.get("count")) is not int or value["count"] < 0:
            raise ValueError("the queue response count must be a nonnegative integer")
        return value["count"]

    def take(
        self,
        queue: str,
        worker_id: str,
        kinds: Sequence[str],
        *,
        now: float | None = None,
        run_scope: str | None = None,
        fair_group: FairGroup | None = None,
    ) -> WorkItem | None:
        resource = self.resource(queue)
        body: dict[str, object] = {
            "worker_id": worker_id,
            resource.filter_field: [resource.operation(kind) for kind in kinds],
            "limit": 1,
            "wait_seconds": 0,
            "lease_seconds": self.lease_seconds,
            "run_scope": run_scope,
        }
        if fair_group is not None:
            body["fair_group"] = fair_group
        value = self.request_json("POST", self.collection_path(queue, "claims"), body)
        items = self.response_items(value, "assignments")
        return items[0] if items else None

    def extend_lease(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        *,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        _, credential = self.held_claim(queue, item_id, worker_id, claim)
        return self.response_item(
            self.request_json(
                "POST",
                self.item_path(queue, item_id, "heartbeat"),
                {
                    "claim": credential,
                    "lease_seconds": self.lease_seconds,
                },
            )
        )

    def start(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        *,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        _, credential = self.held_claim(queue, item_id, worker_id, claim)
        return self.response_item(
            self.request_json("POST", self.item_path(queue, item_id, "start"), {"claim": credential})
        )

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
        item, credential = self.held_claim(queue, item_id, worker_id, claim, attempt)
        return self.response_item(
            self.request_json(
                "POST",
                self.item_path(queue, item_id, "progress"),
                {
                    "claim": credential,
                    "number": number,
                    "entry_id": f"{item.attempt_count}:{number}",
                    "progress": dict(progress),
                },
            )
        )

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
        _, credential = self.held_claim(queue, item_id, worker_id, claim)
        return self.response_item(
            self.request_json(
                "POST",
                self.item_path(queue, item_id, "complete"),
                {
                    "claim": credential,
                    "result": dict(result),
                },
            )
        )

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
        _, credential = self.held_claim(queue, item_id, worker_id, claim, attempt)
        body: dict[str, object] = {
            "claim": credential,
            "error": {"code": "worker_error", "message": error, "retryable": retryable},
        }
        if metadata:
            body["metadata"] = dict(metadata)
        if available_at is not None:
            body["available_at"] = utc_time(available_at)
        if requeue_at_back:
            body["requeue_at_back"] = True
        return self.response_item(self.request_json("POST", self.item_path(queue, item_id, "fail"), body))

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
        _, credential = self.held_claim(queue, item_id, worker_id, claim, attempt)
        body: dict[str, object] = {
            "claim": credential,
            "reason": "capacity" if deferred else "shutdown",
            "error": error,
            "deferred": deferred,
            "final": final,
            "metadata": dict(metadata or {}),
        }
        if available_at is not None:
            body["available_at"] = utc_time(available_at)
        return self.response_item(self.request_json("POST", self.item_path(queue, item_id, "release"), body))

    def cancel(self, queue: str, item_id: str, error: str) -> WorkItem | None:
        item = self.read(queue, item_id)
        if item is None:
            return None
        value = self.request_json(
            "POST",
            self.item_path(queue, item_id, "cancel"),
            {
                **self.producer_body(item),
                "reason": error,
            },
            missing_ok=True,
        )
        return None if value is None else self.response_item(value)

    def cancel_items(self, queue: str, item_ids: Sequence[str], error: str) -> int:
        for item_id in item_ids:
            check_path_identifier(item_id, "item_id")
        return self.response_count(
            self.request_json(
                "POST",
                self.collection_path(queue, "cancel-batch"),
                {
                    "ids": list(item_ids),
                    "reason": error,
                },
            )
        )

    def relabel_failed(
        self,
        queue: str,
        item_id: str,
        error: str,
        metadata: Mapping[str, JsonValue],
    ) -> WorkItem | None:
        item = self.read(queue, item_id)
        if item is None:
            return None
        value = self.request_json(
            "POST",
            self.item_path(queue, item_id, "failure-annotation"),
            {
                **self.producer_body(item),
                "error": error,
                "metadata": dict(metadata),
            },
            missing_ok=True,
        )
        return None if value is None else self.response_item(value)

    def retry(
        self,
        queue: str,
        item_id: str,
        *,
        now: float | None = None,
        keep_deferrals: bool = False,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem | None:
        item = self.read(queue, item_id)
        if item is None:
            return None
        value = self.request_json(
            "POST",
            self.item_path(queue, item_id, "retry"),
            {
                **self.producer_body(item),
                "keep_deferrals": keep_deferrals,
                "metadata": dict(metadata or {}),
            },
            missing_ok=True,
        )
        return None if value is None else self.response_item(value)

    def write_metadata(
        self,
        queue: str,
        item_id: str,
        name: str,
        value: JsonValue,
        *,
        lease: WorkItem | tuple[str, int] | None = None,
    ) -> WorkItem | None:
        item = self.read(queue, item_id)
        if item is None:
            if lease is not None:
                raise WorkLeaseLostError("the metadata task no longer exists")
            return None
        body: dict[str, object] = {"incarnation": task_incarnation(item), "updates": {name: value}}
        if lease is not None:
            if isinstance(lease, WorkItem):
                if lease.worker_id is None:
                    raise WorkLeaseLostError("the metadata claim has no worker")
                _, credential = self.held_claim(queue, item_id, lease.worker_id, lease)
            else:
                worker_id, attempt = lease
                _, credential = self.held_claim(queue, item_id, worker_id, item, attempt)
            body["claim"] = credential
        else:
            body["expected_revision"] = item.changed_sequence
        # A worker can claim, start and finish a check while Control refreshes asked_at.
        # Rebase only the single untouched field, never an assignment or a replacement resource.
        path = self.item_path(queue, item_id, "metadata")
        for retry in range(4):
            try:
                answer = self.request_json("POST", path, body, missing_ok=lease is None)
                return None if answer is None else self.response_item(answer)
            except RevisionConflictError:
                if lease is not None or retry == 3:
                    raise
                current = self.read(queue, item_id)
                if current is None:
                    return None
                if (
                    task_incarnation(current) != task_incarnation(item)
                    or (name in current.metadata) != (name in item.metadata)
                    or current.metadata.get(name) != item.metadata.get(name)
                ):
                    raise
                body["expected_revision"] = current.changed_sequence
        raise RevisionConflictError("resource kept changing during annotation")

    def read(self, queue: str, item_id: str) -> WorkItem | None:
        value = self.request_json("GET", self.item_path(queue, item_id), missing_ok=True)
        return None if value is None else self.response_item(value)

    @contextmanager
    def locked_item(self, queue: str, item_id: str) -> Iterator[WorkItem | None]:
        if queue != JOBS_QUEUE or self.lock_queue is None:
            raise ValueError("locked_item requires an explicitly configured local training jobs queue")
        with self.lock_queue.locked_item(queue, item_id) as item:
            yield item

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
                value = self.request_json(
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
    ) -> tuple[WorkItem, ...]:
        """Read ordered live pages, reducing oversized responses without advancing their cursor."""
        found: list[WorkItem] = []
        page_size = READ_PAGE_SIZE
        while limit is None or len(found) < limit:
            page_limit = page_size if limit is None else min(page_size, limit - len(found))
            try:
                value = self.request_json(
                    "POST",
                    self.collection_path(queue, action),
                    {**filters, "after_sequence": after_sequence, "limit": page_limit},
                )
            except RemoteQueueSizeError:
                if page_limit == 1:
                    raise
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
            "operation": None if kind is None else self.resource(queue).operation(kind),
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
        value = self.request_json(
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
            self.request_json(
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
        value = self.request_json(
            "POST",
            self.collection_path(queue, "counts"),
            {"scenario": scenario, "operation": None if kind is None else self.resource(queue).operation(kind)},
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


class RemoteWorkLogs(WorkLogs):
    """The log lines of the attempts, through the Data Service of one ``RemoteWorkQueue``.

    Values: ``work_queue`` is the client that holds this part. A write uses the one assignment credential that ``work_queue``
    keeps for the attempt; a read names the item's current incarnation.

    Purpose: ``RemoteWorkQueue.logs``.
    """

    def __init__(self, work_queue: RemoteWorkQueue) -> None:
        self.work_queue = work_queue

    def append(
        self,
        queue: str,
        item_id: str,
        attempt: int,
        lines: Sequence[WorkLogLine],
        *,
        created_sequence: int | None = None,
    ) -> None:
        if not lines:
            return
        current = self.work_queue.read(queue, item_id)
        if current is None or (created_sequence is not None and current.created_sequence != created_sequence):
            return
        with self.work_queue.claim_lock:
            matches = [
                credential
                for key, credential in self.work_queue.claims.items()
                if key[:4] == (queue, item_id, current.created_sequence, attempt)
            ]
        if len(matches) != 1:
            raise WorkLeaseLostError("this client has no unique credential for the logged attempt")
        for start in range(0, len(lines), 500):
            self.work_queue.request_json(
                "POST",
                self.work_queue.item_path(queue, item_id, "logs"),
                {
                    "claim": matches[0],
                    "lines": [log_line(line) for line in lines[start : start + 500]],
                    "created_sequence": current.created_sequence,
                },
                missing_ok=True,
            )

    def read(
        self,
        queue: str,
        item_id: str,
        attempt: int,
        *,
        after: int = -1,
        limit: int = 500,
    ) -> tuple[WorkLogLine, ...]:
        check_log_page(after, limit)
        item = self.work_queue.read(queue, item_id)
        if item is None:
            return ()
        value = self.work_queue.request_json(
            "GET",
            self.work_queue.item_path(queue, item_id, "read-logs"),
            params={
                "incarnation": task_incarnation(item),
                "attempt": attempt,
                "after": after,
                "limit": limit,
            },
            missing_ok=True,
        )
        if value is None:
            return ()
        lines = value.get("lines")
        if not isinstance(lines, list):
            raise ValueError("the queue log response must contain lines")
        return tuple(parse_log_line(line) for line in lines)


class RemoteWorkMaintenance(WorkMaintenance):
    """The sweeps over all the queues, through the Data Service of one ``RemoteWorkQueue``.

    Values: ``work_queue`` is the client that holds this part. The server's clock decides which leases expired; the
    ``now`` argument does not override it.

    Purpose: ``RemoteWorkQueue.maintenance``.
    """

    def __init__(self, work_queue: RemoteWorkQueue) -> None:
        self.work_queue = work_queue

    def requeue_expired(self, *, now: float | None = None) -> tuple[WorkItem, ...]:
        recovered: list[WorkItem] = []
        while True:
            page = self.work_queue.request_json("POST", data_path("maintenance", "requeue-expired"), {})
            recovered.extend(self.work_queue.response_items(page))
            if page is None or page.get("has_more") is not True:
                return tuple(recovered)

    def delete_final(self, *, finished_before: float, keep: Mapping[str, Collection[str]] | None = None) -> int:
        value = self.work_queue.request_json(
            "POST",
            data_path("maintenance", "retention"),
            {
                "finished_before": utc_time(finished_before),
                "keep": {self.work_queue.resource(queue).path: list(ids) for queue, ids in (keep or {}).items()},
            },
        )
        return self.work_queue.response_count(value)


__all__ = [
    "RemoteQueueSizeError",
    "RemoteQueueUnavailableError",
    "RemoteWorkLogs",
    "RemoteWorkMaintenance",
    "RemoteWorkQueue",
    "RevisionConflictError",
]
