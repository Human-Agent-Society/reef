"""Register Data Service's authenticated domain REST APIs for split deployments."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from collections.abc import Mapping
from functools import partial
from typing import cast

from aiohttp import web

from reef.control.dispatcher import Dispatcher
from reef.core.errors import ScenarioNotFoundError
from reef.core.http.auth import QUEUE_ROUTES
from reef.core.http.data import log_line, task_incarnation, task_response, utc_time, work_item
from reef.core.http.errors import error_response
from reef.core.http.resources import (
    DATA_ROUTES,
    READS,
    RESOURCE_READS,
    RESOURCES,
    ROOT,
    SERVING_ACTIONS,
    WORKER_ACTIONS,
    data_access,
)
from reef.core.http.web import MAX_REQUEST_BYTES
from reef.core.messages import read_int, read_text, read_texts
from reef.core.values import strict_json_object
from reef.core.work.catalog import CONTRACTS
from reef.core.work.evaluation import EVALUATIONS_QUEUE
from reef.core.work.samples import RECORD_SELECTION_KIND, SAMPLES_QUEUE
from reef.data.arrivals import QueueArrivals
from reef.data.assignments import parse_claim_request, worker_operation
from reef.data.records import record_operation
from reef.data.serving import serving_operation
from reef.data.tasks import (
    TaskNotFoundError,
    check_fields,
    evaluation_results,
    producer_operation,
    read_tasks,
    resource_result,
    retain_tasks,
    submit_task,
    task_list,
)
from reef.data.wire import RevisionConflictError, claim_for
from reef.execution.workers import QUEUE_ROLES
from reef.protocol.base import JsonValue, ReefError, canonical_json, require_text
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkQueue, check_log_page
from reef.storage.scenario.records import RecordConflictError
from reef.storage.sql.coordination.request_receipts import (
    WorkRequestConflictError,
    has_active_receipt,
    request_receipt_id,
    request_transaction,
    signing_key,
)
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

logger = logging.getLogger(__name__)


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


def with_default_operations(name: str, role: str, action: str, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """``body`` with the default ``operations`` of a claim, when the claim names none.

    Input: the queue ``name``, the caller's ``role``, the ``action`` and the request body. Output: for a ``claims``
    request without ``operations`` on a queue with a fixed set of operations, a copy of ``body`` that lists those
    operations; else ``body`` itself. On the samples queue, only control takes the record selection, and only the
    samples service takes the other operations. It raises nothing.
    """
    if action != "claims" or "operations" in body or not RESOURCES[name].operations:
        return body
    # A fixed family has an enumerable default. Samples and Control share a
    # collection but can never take each other's operations.
    operations: list[JsonValue] = [
        operation
        for operation in RESOURCES[name].operations
        if name != SAMPLES_QUEUE or (operation == RECORD_SELECTION_KIND) == (role == "control")
    ]
    return {**body, "operations": operations}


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
    excluded_item_ids: set[str],
) -> dict[str, JsonValue]:
    """Apply one changing ``action`` in the transaction of ``bound`` and give its token-free receipt.

    Input: the transaction-bound queue, the caller's ``role`` and ``secret``, the queue ``name``, the ``item_id`` of
    the path, the ``action``, the authorized request body, the most expired items
    to requeue, and the IDs that a claim skips. Output: ``{"status": <HTTP status>, "body": <reply>}``. The reply has
    no lease tokens, but the function checks its size with the leases that the caller attaches later.

    Failures: ``EmptyPollError`` for a claim without assignments or a recovery without expired items.
    ``QueueResponseTooLargeError`` when the reply exceeds the response limit, so that the transaction rolls back. For
    a claim of one oversized assignment, the function first adds its ID to ``excluded_item_ids``. Each operation
    also raises its own errors, such as ``PermissionError`` or ``WorkConflictError``.
    """
    if action == "requeue-expired":
        return {"status": 200, "body": requeue_expired_reply(bound, role, body, recovery_limit)}
    status = 200
    if action == "submit":
        status, reply = submit_task(bound, name, role, body)
    elif action in SERVING_ACTIONS:
        reply = serving_operation(bound, action, body, secret)
    elif action == "retention":
        reply = retain_tasks(bound, body)
    elif action == "cancel-batch":
        check_fields(body, "ids", "reason")
        reply = {"count": bound.cancel_items(name, read_texts(body, "ids"), read_text(body, "reason"))}
    elif action in WORKER_ACTIONS or (action == "metadata" and "claim" in body):
        reply = worker_operation(
            bound,
            name,
            item_id or None,
            action,
            body,
            secret,
            exclude_item_ids=excluded_item_ids,
        )
        if action == "claims" and not reply["assignments"]:
            raise EmptyPollError
    else:
        reply = producer_operation(bound, name, item_id, action, role, body)
    # Budget the actual wire body, including private lease fields, while rollback is still possible.
    try:
        encode_response(with_leases(reply, action, secret, bound, replayed=False))
    except QueueResponseTooLargeError:
        assignments = cast(list[dict[str, JsonValue]], reply["assignments"]) if action == "claims" else []
        if len(assignments) == 1:
            # The assignment rolls back. Skip only this oversized row for this poll.
            skipped_id = read_text(assignments[0], RESOURCES[name].id_field)
            excluded_item_ids.add(skipped_id)
            logger.warning("Skipping oversized %s assignment %s", name, skipped_id)
        raise
    return {"status": status, "body": reply}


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
    repeat with the same key gives the same reply. Each lease of the reply is attached after the commit.

    Failures: ``TaskNotFoundError`` and ``PermissionError`` from ``authorize``; ``EmptyPollError`` when a claim or a
    recovery changes nothing; ``QueueResponseTooLargeError`` when the reply stays too large after the retries with
    one item; ``WorkRequestConflictError`` when ``key`` names a different request; and the errors of each operation.
    """
    original = body
    body = with_default_operations(name, role, action, body)
    authorize(role, name, action, body)
    if action == "read-results" and name == EVALUATIONS_QUEUE:
        return 200, encode_response(evaluation_results(queue, item_id, query))
    if action == "read-logs":
        # Read both the work item and its log lines from one snapshot without taking WORK_SEQUENCE.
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
        # Lease extensions and log appends are idempotent without WORK_SEQUENCE or 7-day receipts. A heartbeat that
        # names a revision runs in the request transaction below, which keeps its check and its write together.
        reply = worker_operation(queue, name, item_id, action, body, secret)
        result = with_leases(reply, action, secret, queue, replayed=False)
        return 200, encode_response(result)

    fingerprint = hashlib.sha256(canonical_json(original).encode()).hexdigest()
    # Keep receipt identities distinct from any earlier, differently shaped transport.
    path = ROOT + canonical_json([name, item_id, action])
    request_id = request_receipt_id(principal, "POST", path, key)
    recovery_limit = 16
    excluded_item_ids: set[str] = set()
    # An oversized reply rolls back. Try again with one item: a claim skips each oversized assignment, and a
    # recovery of one oversized item commits without it.
    while True:
        if action == "claims":
            _, claim_kinds, *_ = parse_claim_request(queue, CONTRACTS[name], body)
            # Look for work first and for a receipt after it: a request of the same key that commits between the two
            # looks has its receipt seen, so this one replays it instead of answering that nothing came.
            if not queue.has_claimable(
                name, claim_kinds, exclude_item_ids=excluded_item_ids
            ) and not has_active_receipt(queue, request_id):
                raise EmptyPollError
        elif action == "requeue-expired":
            check_fields(body)
            if not queue.maintenance.has_expired() and not has_active_receipt(queue, request_id):
                raise EmptyPollError
        previous_excluded = len(excluded_item_ids)
        operation = partial(
            mutation_receipt,
            role=role,
            secret=secret,
            name=name,
            item_id=item_id,
            action=action,
            body=body,
            recovery_limit=recovery_limit,
            excluded_item_ids=excluded_item_ids,
        )
        try:
            receipt, replayed = request_transaction(queue, principal, "POST", path, key, fingerprint, operation)
            break
        except QueueResponseTooLargeError:
            if action == "claims" and (len(excluded_item_ids) > previous_excluded or body.get("limit", 1) != 1):
                body = {**body, "limit": 1}
            elif action == "requeue-expired" and recovery_limit > 1:
                recovery_limit = 1
            else:
                raise
    reply = cast(dict[str, JsonValue], receipt["body"])
    result = with_leases(reply, action, secret, queue, replayed=replayed)
    return cast(int, receipt["status"]), encode_response(result)


def problem(status: int, code: str, message: str) -> web.Response:
    """The JSON error answer (``error_response``) of a queue route; only an unavailable store (503) is retryable."""
    return error_response(status, code, message, retryable=status == 503)


def records_request(
    dispatcher: Dispatcher,
    role: str,
    action: str,
    item_id: str,
    query: Mapping[str, str],
    body: dict[str, JsonValue],
) -> bytes:
    """Keep record identity and transaction ownership in the scenario store."""
    if not data_access(role, "records", action, body):
        raise PermissionError
    if action in ("read", "list"):
        if "record_id" in query:
            raise ValueError("record_id belongs in the path")
        body = {key: int(value) if key in ("limit", "after_sequence") else value for key, value in query.items()}
        if action == "read":
            body["record_id"] = item_id
    elif query:
        raise ValueError("send record fields in the JSON body")
    result = record_operation(dispatcher, action, body)
    if result is None:
        raise TaskNotFoundError
    return encode_response(result)


def register_internal_routes(
    app: web.Application,
    queue: WorkQueue,
    deployment: str,
    tokens: Mapping[str, str],
    *,
    dispatcher: Dispatcher | None = None,
) -> None:
    """Expose the queue on a split Data app. One credential names one role in one deployment."""
    if not isinstance(queue, SQLWorkQueue):
        raise ValueError("the REST queue requires transactional SQL storage")
    require_text(deployment, "queue deployment")
    if not tokens or tokens.keys() - set(QUEUE_ROLES) or len(set(tokens.values())) != len(tokens):
        raise ValueError("queue credentials must map distinct tokens to known roles")
    credentials = {
        role: hashlib.sha256(require_text(token, "queue token").encode()).digest() for role, token in tokens.items()
    }
    claim_key = signing_key(queue).encode()
    arrivals = QueueArrivals(queue)

    async def close_arrivals(_: web.Application) -> None:
        arrivals.close()

    app.on_cleanup.append(close_arrivals)
    routes: set[web.AbstractRoute] = set()
    app[QUEUE_ROUTES] = routes
    operations: dict[web.AbstractRoute, tuple[str, str]] = {}

    async def handle(request: web.Request) -> web.Response:
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        presented = hashlib.sha256(token.encode()).digest()
        role = next((name for name, digest in credentials.items() if hmac.compare_digest(presented, digest)), None)
        if role is None or scheme.lower() != "bearer":
            return problem(401, "unauthenticated", "a queue credential is required")
        if request.headers.get("X-Reef-Deployment") != deployment:
            return problem(403, "forbidden", "deployment is outside the credential's scope")
        principal = canonical_json([deployment, role, presented.hex()])
        secret = hmac.new(claim_key, principal.encode(), hashlib.sha256).hexdigest()
        name, action = operations[request.match_info.route]
        item_id = next(iter(request.match_info.values()), "")
        key = request.headers.get("Idempotency-Key", "")
        raw = b""
        if request.method == "POST":
            if not key or len(key) > 256 or key != key.strip():
                return problem(400, "invalid_key", "a bounded Idempotency-Key is required")
            if request.content_type != "application/json":
                return problem(400, "invalid_request", "send a JSON object")
            try:
                raw = await request.read()
            except web.HTTPRequestEntityTooLarge:
                return problem(413, "limit_exceeded", "queue request exceeds the size limit")
            if not raw:
                return problem(400, "invalid_request", "send a JSON object")
        try:
            body = cast(dict[str, JsonValue], await asyncio.to_thread(strict_json_object, raw)) if raw else {}
            if name == "records" and dispatcher is not None:
                encoded = await asyncio.to_thread(
                    records_request, dispatcher, role, action, item_id, dict(request.query), body
                )
                return web.Response(body=encoded, content_type="application/json")
            wait = read_int(body, "wait_seconds", default=0) if action == "claims" else 0
            deadline = time.monotonic() + wait
            while True:
                # Read before the look: an item that comes during the look ends the wait at once.
                announced = arrivals.seen(name) if wait else 0
                try:
                    status, encoded = await asyncio.to_thread(
                        queue_request,
                        queue,
                        role,
                        principal,
                        secret,
                        name,
                        item_id,
                        action,
                        key,
                        body,
                        dict(request.query),
                    )
                    break
                except EmptyPollError:
                    if action == "requeue-expired":
                        return web.json_response({"items": [], "has_more": False})
                    # A poll without a claim changes no state. Never hold a connection or write
                    # seven days of receipts for every idle 200 ms worker tick.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # The read can sample the time of the database, so it must not block the event loop.
                        server_time = await asyncio.to_thread(queue.current_time)
                        return web.json_response(
                            {
                                "assignments": [],
                                "server_time": utc_time(server_time),
                                "poll_after_seconds": 0.2,
                            }
                        )
                    # The look every 0.2 s finds what no call of this process announced: an item of another
                    # process, and an item whose time came.
                    await arrivals.wait(name, announced, min(0.2, remaining))
        except PermissionError:
            return problem(403, "forbidden", "the role cannot perform this operation")
        except (TaskNotFoundError, ScenarioNotFoundError):
            return problem(404, "not_found", "unknown resource or scenario")
        except WorkLeaseLostError:
            return problem(409, "lease_lost", "the assignment is no longer current")
        except ControlLeaseConflictError:
            return problem(409, "control_lease_lost", "the Control lease is no longer current")
        except WorkRequestConflictError:
            return problem(409, "idempotency_conflict", "the key already names a different request")
        except RevisionConflictError as exc:
            return problem(409, "revision_conflict", str(exc))
        except (WorkConflictError, RecordConflictError) as exc:
            return problem(409, "conflict", str(exc))
        except QueueResponseTooLargeError:
            return problem(413, "limit_exceeded", "queue response exceeds the size limit")
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            return problem(422, "invalid_request", str(exc))
        except queue.unavailable_errors:
            return problem(503, "unavailable", "queue storage is unavailable")
        return web.Response(body=encoded, status=status, content_type="application/json")

    for endpoint, name, action in DATA_ROUTES:
        if name == "records" and dispatcher is None:
            continue
        route = app.router.add_route(endpoint.method, endpoint.path, handle)
        operations[route] = (name, action)
        routes.add(route)
