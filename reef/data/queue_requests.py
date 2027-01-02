"""Authorize queue operations, commit mutation receipts and render the current reply."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Collection, Mapping
from functools import partial
from typing import cast

from reef.core.http.data import log_line, object_value, task_incarnation, task_response, utc_time, work_item
from reef.core.http.resources import (
    READS,
    RESOURCE_READS,
    RESOURCES,
    ROOT,
    SERVING_ACTIONS,
    WORKER_ACTIONS,
    data_access,
)
from reef.core.http.web import MAX_REQUEST_BYTES
from reef.core.messages import read_text, read_texts
from reef.core.work.catalog import CONTRACTS
from reef.core.work.evaluation import EVALUATIONS_QUEUE, STOP_REASON_METADATA
from reef.core.work.training import JOBS_QUEUE
from reef.data.assignments import parse_claim_request, worker_operation
from reef.data.serving import serving_operation
from reef.data.tasks import (
    TaskNotFoundError,
    check_fields,
    drop_task_payload,
    evaluation_results,
    producer_operation,
    read_tasks,
    resource_result,
    retain_tasks,
    submit_task,
    task_list,
)
from reef.data.wire import claim_for
from reef.protocol.base import JsonValue, ReefError, canonical_json
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkQueue, check_log_page
from reef.storage.sql.coordination.request_receipts import (
    has_active_receipt,
    request_receipt_id,
    request_transaction,
)
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.coordination.work_queue_claims import UNLOCKED_CLAIMS

logger = logging.getLogger(__name__)

#: The error of an item whose assignment alone exceeds the response limit.
OVERSIZED_ITEM_ERROR = f"no worker can receive this item: its JSON is larger than {MAX_REQUEST_BYTES >> 20} MiB"


#: The actions that read one item and change it, or that claim or add items. Each decides its change from what the item
#: says, so it needs no lock while it decides (``request_transaction``). A change of a job also changes other tables.
ONE_ITEM_ACTIONS = frozenset({"submit", "claims", "start", "progress", "complete", "fail", "release"})


class EmptyPollError(ReefError):
    """No assignment was made. Leave the poll uncommitted so it can wait outside the transaction."""


class QueueResponseTooLargeError(ReefError, ValueError):
    """The requested operation would produce a response larger than the JSON limit."""


def authorize(role: str, name: str, action: str, body: dict[str, JsonValue]) -> None:
    """Enforce the operation grant before reading a task, replaying a receipt or writing."""
    if name not in CONTRACTS and name != "maintenance":
        raise TaskNotFoundError
    if not data_access(role, name, action, body):
        raise PermissionError


def read_task(
    queue: WorkQueue, name: str, item_id: str, action: str, query: Mapping[str, str]
) -> dict[str, JsonValue]:
    item = queue.read(name, item_id)
    if item is None:
        raise TaskNotFoundError
    if action in ("read-logs", "read-progress") and not query.get("incarnation"):
        raise ValueError("diagnostic pages require incarnation")
    if "incarnation" in query and query["incarnation"] != task_incarnation(item):
        raise WorkConflictError("task incarnation changed")
    if action == "read":
        return task_response(item, max_attempts=queue.attempts_allowed(name))
    if action == "read-results":
        return resource_result(item)
    after = int(query.get("after", "-1"))
    limit = int(query.get("limit", "500"))
    check_log_page(after, limit)
    if action == "read-logs":
        attempt = int(query.get("attempt", "0"))
        if attempt < 1:
            raise ValueError("a log read needs a positive attempt")
        lines = queue.logs.read(name, item_id, attempt, after=after, limit=limit)
        last = lines[-1].number if lines else after
        more = len(lines) == limit and bool(queue.logs.read(name, item_id, attempt, after=last, limit=1))
        return {"lines": [log_line(line) for line in lines], "next_number": last, "has_more": more}
    entries: list[JsonValue] = [
        {"number": number, "progress": dict(entry)}
        for number, entry in enumerate(item.progress[after + 1 : after + 1 + limit], start=after + 1)
    ]
    return {
        "entries": entries,
        "revision": item.changed_sequence,
        "next_number": after + len(entries),
        "has_more": after + 1 + len(entries) < len(item.progress),
    }


def attach_lease(value: dict[str, JsonValue], secret: str, queue: WorkQueue, *, replayed: bool) -> None:
    """Reconstruct a private credential from the token-free receipt only for its original principal. For a
    ``replayed`` receipt, the lease that ``queue`` stores now must hold at the time of ``queue``. Any other lease is new:
    its transaction just gave it, so a later sample of the time does not refuse a claim that is already stored."""
    item = work_item(value)
    if replayed:
        current = queue.read(item.queue, item.id)
        if current is None or (current.created_sequence, current.attempt_count, current.worker_id) != (
            item.created_sequence,
            item.attempt_count,
            item.worker_id,
        ):
            raise WorkLeaseLostError("the original assignment no longer exists")
        item = current
    if item.lease_expires_at is None or (replayed and item.lease_expires_at <= queue.current_time()):
        raise WorkLeaseLostError("the original lease expired")
    value["lease"] = {**claim_for(item, secret), "expires_at": utc_time(item.lease_expires_at)}


def encode_response(value: dict[str, JsonValue]) -> bytes:
    data = canonical_json(value).encode()
    if len(data) > MAX_REQUEST_BYTES:
        raise QueueResponseTooLargeError
    return data


def with_leases(
    reply: dict[str, JsonValue], action: str, secret: str, queue: WorkQueue, *, replayed: bool
) -> dict[str, JsonValue]:
    """A copy of ``reply`` with the private lease of each assignment of a claim, or of a heartbeat.

    Input: the token-free reply of ``action``, the caller's ``secret``, the ``queue`` that holds the
    assignments, and whether the reply is of a replayed receipt, whose assignments ``attach_lease`` checks again.
    Output: a copy of ``reply``; for ``claims`` each assignment, and for ``heartbeat`` the reply itself, carries its ``lease``. Other actions give an unchanged copy.
    Failure: ``WorkLeaseLostError`` from ``attach_lease`` when an assignment or its lease is no longer current.
    """
    result = dict(reply)
    if action == "claims":
        assignments = [dict(entry) for entry in cast(list[dict[str, JsonValue]], reply["assignments"])]
        for assignment in assignments:
            attach_lease(assignment, secret, queue, replayed=replayed)
        result["assignments"] = cast(list[JsonValue], assignments)
    elif action == "heartbeat":
        attach_lease(result, secret, queue, replayed=replayed)
    return result


def with_default_operations(name: str, action: str, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """``body`` with the default ``operations`` of a claim, when the claim names none.

    Input: the queue ``name``, the ``action`` and the request body. Output: for a ``claims`` request without
    ``operations`` on a queue with a fixed set of operations, a copy of ``body`` that lists those operations, or the
    ``default`` one of the queue's resource; else ``body`` itself. It raises nothing.
    """
    if action != "claims" or "operations" in body or not RESOURCES[name].operations:
        return body
    default = RESOURCES[name].default
    return {**body, "operations": [default] if default else list(RESOURCES[name].operations)}


def requeue_expired_reply(
    bound: SQLWorkQueue, role: str, body: dict[str, JsonValue], limit: int
) -> dict[str, JsonValue]:
    """Requeue at most ``limit`` expired assignments in the transaction of ``bound`` and give their reply.

    Input: the transaction-bound queue, the caller's ``role``, the empty request body and the most items to requeue.
    Output: the items that ``role`` consumes, and ``has_more`` when the page was full. When one item alone exceeds
    the response limit (``limit`` is 1), the reply is ``{"items": [], "has_more": True}``, so that the recovery
    commits and the next page makes progress. Failures: ``EmptyPollError`` when nothing expired;
    ``QueueResponseTooLargeError`` when the page exceeds the response limit and ``limit`` is more than 1, so that the
    caller can try again with 1; ``ValueError`` for a field in ``body``.
    """
    check_fields(body)
    expired = bound.maintenance.requeue_expired(limit=limit)
    if not expired:
        raise EmptyPollError
    visible = [item for item in expired if item.queue in CONTRACTS and role in CONTRACTS[item.queue].consumers]
    reply: dict[str, JsonValue] = {**task_list(bound, visible), "has_more": len(expired) == limit}
    try:
        encode_response(reply)
    except QueueResponseTooLargeError:
        if limit != 1:
            raise
        # A legacy SQL row may exceed the wire limit by itself. Commit the
        # recovery without its projection so the next page can make progress.
        logger.warning("Recovered oversized %s item at sequence %d", expired[0].queue, expired[0].created_sequence)
        reply = {"items": [], "has_more": True}
        encode_response(reply)
    return reply


def mutation_receipt(
    bound: SQLWorkQueue,
    *,
    role: str,
    secret: str,
    name: str,
    item_id: str,
    action: str,
    body: dict[str, JsonValue],
    recovery_limit: int,
    next_ids: Collection[str] | None,
) -> tuple[dict[str, JsonValue], bytes]:
    """Apply one changing ``action`` in the transaction of ``bound``. Give its token-free receipt and the response.

    Input: the transaction-bound queue, the caller's ``role`` and ``secret``, the queue ``name``, the ``item_id`` of
    the path, the ``action``, the authorized request body, the most expired items to requeue, and the only IDs
    that a claim can take, or None for any. Output: the receipt ``{"status": <HTTP status>, "body": <reply>}``, whose
    reply has no lease tokens, and the encoded reply with the leases, which the caller sends after the commit.

    Failures: ``EmptyPollError`` for a claim without assignments or a recovery without expired items.
    ``QueueResponseTooLargeError`` when the reply exceeds the response limit, so that the transaction rolls back. A
    claim of one oversized assignment commits instead: no worker can ever receive this item, so it ends as failed, and
    the reply holds no assignment. Each operation also raises its own errors, such as ``PermissionError`` or ``WorkConflictError``.
    """
    if action == "requeue-expired":
        recovered = requeue_expired_reply(bound, role, body, recovery_limit)
        return {"status": 200, "body": recovered}, encode_response(recovered)
    status = 200
    if action == "submit":
        status, reply = submit_task(bound, name, role, body)
    elif action in SERVING_ACTIONS:
        reply = serving_operation(bound, action, body, secret)
    elif action == "retention":
        reply = retain_tasks(bound, body)
    elif action == "drop-payload":
        reply = drop_task_payload(bound, body)
    elif action == "forget-job-records":
        check_fields(body, "scenario")
        bound.job_records.forget(read_text(body, "scenario"))
        reply = {}
    elif action == "cancel-batch":
        check_fields(body, "ids", "reason", "metadata")
        metadata = object_value(body["metadata"], "metadata") if "metadata" in body else None
        if metadata is not None and (metadata.keys() != {STOP_REASON_METADATA} or name != EVALUATIONS_QUEUE):
            raise ValueError(f"a cancel can set only the metadata key {STOP_REASON_METADATA!r}, on evaluations")
        count = bound.cancel_items(name, read_texts(body, "ids"), read_text(body, "reason"), metadata=metadata)
        reply = {"count": count}
    elif action in WORKER_ACTIONS or (action == "metadata" and "claim" in body):
        reply = worker_operation(
            bound,
            name,
            item_id or None,
            action,
            body,
            secret,
            next_ids=next_ids,
        )
        if action == "claims" and not reply["assignments"]:
            raise EmptyPollError
    else:
        reply = producer_operation(bound, name, item_id, action, role, body)
    # Budget the actual wire body, including private lease fields, while rollback is still possible.
    try:
        response = encode_response(with_leases(reply, action, secret, bound, replayed=False))
    except QueueResponseTooLargeError:
        assignments = cast(list[dict[str, JsonValue]], reply["assignments"]) if action == "claims" else []
        if len(assignments) != 1:
            raise
        oversized = read_text(assignments[0], RESOURCES[name].id_field)
        logger.error("The %s item %s is too large for a worker to receive, and ends as failed", name, oversized)
        bound.fail(name, oversized, read_text(body, "worker_id"), OVERSIZED_ITEM_ERROR, retryable=False)
        reply = {**reply, "assignments": []}
        response = encode_response(reply)
    return {"status": status, "body": reply}, response


def receipt_of(
    apply: Callable[[SQLWorkQueue], tuple[dict[str, JsonValue], bytes]], responses: list[bytes], bound: SQLWorkQueue
) -> dict[str, JsonValue]:
    """The receipt that ``apply`` gives, with its response added to ``responses``: no receipt stores the leases."""
    receipt, response = apply(bound)
    responses.append(response)
    return receipt


def queue_request(
    queue: SQLWorkQueue,
    role: str,
    principal: str,
    secret: str,
    name: str,
    item_id: str,
    action: str,
    key: str,
    body: dict[str, JsonValue],
    query: Mapping[str, str],
) -> tuple[int, bytes]:
    """Authorize and run one queue request on a worker thread, and give its HTTP status and JSON body.

    Input: the SQL queue, the caller's ``role``, ``principal`` and ``secret``, the queue ``name``, the ``item_id`` of
    the path, the ``action``, the Idempotency-Key ``key``, and the request body and query. A read
    runs at once. A change runs once for each ``key`` in ``request_transaction``, which keeps its receipt, so a
    repeat with the same key gives the same reply, with the leases as they are then.

    Failures: ``TaskNotFoundError`` and ``PermissionError`` from ``authorize``; ``EmptyPollError`` when a claim or a
    recovery changes nothing; ``QueueResponseTooLargeError`` when the reply stays too large after the retries with
    one item; ``WorkRequestConflictError`` when ``key`` names a different request; and the errors of each operation.
    """
    original = body
    body = with_default_operations(name, action, body)
    authorize(role, name, action, body)
    if action == "job-records":
        check_fields(body, "scenario", "job_id")
        content = queue.job_records.retained(read_text(body, "scenario"), read_text(body, "job_id"))
        return 200, encode_response({"content": content})
    if action == "read-results" and name == EVALUATIONS_QUEUE:
        return 200, encode_response(evaluation_results(queue, item_id, query))
    if action == "read-logs":
        # Read both the work item and its log lines from one snapshot without taking a counter.
        with queue.read_transaction() as bound:
            page = read_task(bound, name, item_id, action, query)
        return 200, encode_response(page)
    if action in RESOURCE_READS:
        return 200, encode_response(read_task(queue, name, item_id, action, query))
    if action in READS:
        return 200, encode_response(read_tasks(queue, name, action, body))
    if action == "current-request":
        return 200, encode_response(serving_operation(queue, action, body, secret))
    if action == "logs" or (action == "heartbeat" and "expected_revision" not in body):
        # Lease extensions and log appends are idempotent without a queue counter or 7-day receipts. A heartbeat that
        # names a revision runs in the request transaction below, which keeps its check and its write together.
        reply = worker_operation(queue, name, item_id, action, body, secret)
        result = with_leases(reply, action, secret, queue, replayed=False)
        return 200, encode_response(result)

    fingerprint = hashlib.sha256(canonical_json(original).encode()).hexdigest()
    # Keep receipt identities distinct from any earlier, differently shaped transport.
    path = ROOT + canonical_json([name, item_id, action])
    request_id = request_receipt_id(principal, "POST", path, key)
    # A maintenance request can change each queue.
    queues = (name,) if name in CONTRACTS else tuple(CONTRACTS)
    recovery_limit = 16
    next_ids: tuple[str, ...] | None = None
    looks = 0
    # An oversized reply rolls back. Try again with one item: a claim ends an oversized item as failed, and a recovery
    # of one oversized item commits without it.
    while True:
        if action == "claims":
            _, claim_kinds, _, _, fair_group, item_ids = parse_claim_request(queue, CONTRACTS[name], body)
            # Look for work first and for a receipt after it: a request of the same key that commits between the two
            # looks has its receipt seen, so this one replays it instead of answering that nothing came.
            next_ids = queue.claims.next_ids(name, claim_kinds, fair_group=fair_group, item_ids=item_ids)
            if not next_ids and not has_active_receipt(queue, request_id):
                raise EmptyPollError
            looks += 1
            if looks > UNLOCKED_CLAIMS:
                # Other workers took each item that this request read. Now read under the counter.
                next_ids = None
        elif action == "requeue-expired":
            check_fields(body)
            if not queue.maintenance.has_expired() and not has_active_receipt(queue, request_id):
                raise EmptyPollError
        apply = partial(
            mutation_receipt,
            role=role,
            secret=secret,
            name=name,
            item_id=item_id,
            action=action,
            body=body,
            recovery_limit=recovery_limit,
            next_ids=next_ids,
        )
        responses: list[bytes] = []
        operation = partial(receipt_of, apply, responses)
        try:
            receipt, replayed = request_transaction(
                queue,
                principal,
                "POST",
                path,
                key,
                fingerprint,
                operation,
                queues=queues,
                unlocked=name != JOBS_QUEUE and action in ONE_ITEM_ACTIONS,
            )
            break
        except EmptyPollError:
            if not next_ids:
                raise
        except QueueResponseTooLargeError:
            if action == "claims" and body.get("limit", 1) != 1:
                body = {**body, "limit": 1}
            elif action == "requeue-expired" and recovery_limit > 1:
                recovery_limit = 1
            else:
                raise
    status = cast(int, receipt["status"])
    if not replayed:
        return status, responses[-1]
    reply = cast(dict[str, JsonValue], receipt["body"])
    return status, encode_response(with_leases(reply, action, secret, queue, replayed=True))
