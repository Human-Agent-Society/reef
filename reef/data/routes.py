"""Register Data Service's authenticated domain REST APIs for split deployments."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
import uuid
from collections.abc import Mapping
from typing import cast

from aiohttp import web

from reef.control.dispatcher import Dispatcher
from reef.core.errors import ReefError, ScenarioNotFoundError
from reef.core.http.auth import QUEUE_ROUTES
from reef.core.http.web import MAX_REQUEST_BYTES
from reef.core.messages import read_int, read_text, read_texts
from reef.core.values import JsonValue, canonical_json, require_text, strict_json_object
from reef.data.assignments import worker_operation
from reef.data.client import RevisionConflictError
from reef.data.records import record_operation
from reef.data.resources import RESOURCES
from reef.data.serving import serving_operation
from reef.data.tasks import (
    READS,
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
from reef.data.wire import claim_for, log_line, task_incarnation, task_response, utc_time, work_item
from reef.execution.workers import SERVICE_NAMES
from reef.protocol.catalog import CONTRACTS
from reef.protocol.evaluation.queues import EVALUATIONS_QUEUE
from reef.protocol.inference import SERVING_QUEUE
from reef.protocol.recipe.commands import RECIPE_COMMANDS
from reef.protocol.samples.queues import RECORD_SELECTION_KIND, SAMPLES_QUEUE
from reef.protocol.scenario import DELETES_QUEUE
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkQueue, check_log_page
from reef.storage.scenario.records import RecordConflictError
from reef.storage.sql.coordination.work_queue import SQLWorkQueue, WorkRequestConflictError

logger = logging.getLogger(__name__)

WORKER_ACTIONS = ("claims", "start", "heartbeat", "progress", "complete", "fail", "release", "logs")
PRODUCER_ACTIONS = ("cancel", "retry", "failure-annotation", "metadata")
SERVING_ACTIONS = ("request", "current-request", "publish", "complete-stop", "recover")
ROOT = "/internal/v1"
RESOURCE_READS = ("read", "read-logs", "read-progress", "read-results")


class EmptyPollError(ReefError):
    """No assignment was made. Leave the poll uncommitted so it can wait outside the transaction."""


class QueueResponseTooLargeError(ReefError, ValueError):
    """The requested operation would produce a response larger than the JSON limit."""


def authorize(role: str, name: str, action: str, body: dict[str, JsonValue]) -> None:
    """Check role grants before reading a task, looking up a receipt or executing a write."""
    if action in SERVING_ACTIONS:
        if action == "current-request":
            return
        if action == "request" and role == "control":
            return
        if action in ("publish", "complete-stop", "recover") and role == "inference":
            return
        raise PermissionError
    if action == "requeue-expired":
        return
    if name == RECIPE_COMMANDS and action == "submit":
        # Only the public scenario route may admit a command. It checks the snapshot and assigns the ordering key.
        raise PermissionError
    if action == "retention":
        if role == "control":
            return
        raise PermissionError
    contract = CONTRACTS.get(name)
    if contract is None:
        raise TaskNotFoundError
    if action in (*READS, *RESOURCE_READS):
        # Every dispatcher follows scenario deletions, including the non-Control replicas.
        if role in ("control", *contract.producers, *contract.consumers) or name == DELETES_QUEUE:
            return
    elif action in WORKER_ACTIONS or (action == "metadata" and "claim" in body):
        if role in contract.consumers:
            if name == SAMPLES_QUEUE and action == "claims":
                for kind in read_texts(body, "operations"):
                    if (kind == RECORD_SELECTION_KIND) != (role == "control"):
                        raise PermissionError
            return
    elif (
        (action == "submit" and role in contract.producers)
        or (action == "metadata" and role == "evaluation" and name == EVALUATIONS_QUEUE)
        or (action == "cancel" and role == "evaluation" and name == SERVING_QUEUE)
        or (action in ("cancel", "retry") and role == "control" and name == SERVING_QUEUE)
        or (role == "control" and role in contract.producers and name != SERVING_QUEUE)
        or (role == "samples" and action == "metadata" and name == SAMPLES_QUEUE)
    ):
        return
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
        lines = queue.read_log(name, item_id, attempt, after=after, limit=limit)
        last = lines[-1].number if lines else after
        more = len(lines) == limit and bool(queue.read_log(name, item_id, attempt, after=last, limit=1))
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


def attach_lease(value: dict[str, JsonValue], secret: str, *, replay_queue: WorkQueue | None) -> None:
    """Reconstruct a private credential from the token-free receipt only for its original principal."""
    item = work_item(value)
    if replay_queue is not None:
        current = replay_queue.read(item.queue, item.id)
        if current is None or (current.created_sequence, current.attempt_count, current.worker_id) != (
            item.created_sequence,
            item.attempt_count,
            item.worker_id,
        ):
            raise WorkLeaseLostError("the original assignment no longer exists")
        item = current
    if item.lease_expires_at is None or item.lease_expires_at <= time.time():
        raise WorkLeaseLostError("the original lease expired")
    value["lease"] = {**claim_for(item, secret), "expires_at": utc_time(item.lease_expires_at)}


def encode_response(value: dict[str, JsonValue]) -> bytes:
    data = canonical_json(value).encode()
    if len(data) > MAX_REQUEST_BYTES:
        raise QueueResponseTooLargeError
    return data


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
    dispatcher: Dispatcher | None,
) -> tuple[int, bytes]:
    """Run authorization and SQL on a worker thread."""
    original = body
    if action == "claims" and "operations" not in body and RESOURCES[name].operations:
        # A fixed family has an enumerable default. Samples and Control share a
        # collection but can never take each other's operations.
        body = {
            **body,
            "operations": [
                operation
                for operation in RESOURCES[name].operations
                if name != SAMPLES_QUEUE or (operation == RECORD_SELECTION_KIND) == (role == "control")
            ],
        }
    authorize(role, name, action, body)
    if action == "read-results" and name == EVALUATIONS_QUEUE:
        return 200, encode_response(evaluation_results(queue, item_id, query))
    if action == "read-logs":
        # Retention and allocation take the same counter lock. Keep both log queries
        # on the validated allocation until the page and its continuation are known.
        with queue.transaction() as bound:
            page = read_task(bound, name, item_id, action, query)
        return 200, encode_response(page)
    if action in RESOURCE_READS:
        return 200, encode_response(read_task(queue, name, item_id, action, query))
    if action in READS:
        return 200, encode_response(read_tasks(queue, name, action, body))
    if action == "current-request":
        return 200, encode_response(serving_operation(queue, action, body, secret))

    recovery_limit = 16
    claim_after = 0

    def mutate(bound: SQLWorkQueue) -> dict[str, JsonValue]:
        nonlocal claim_after
        status = 200
        if action == "submit":
            status, reply = submit_task(bound, name, role, body)
        elif action in SERVING_ACTIONS:
            reply = serving_operation(bound, action, body, secret)
        elif action == "retention":
            reply = retain_tasks(bound, body)
        elif action == "requeue-expired":
            check_fields(body)
            expired = bound.requeue_expired(limit=recovery_limit)
            if not expired:
                raise EmptyPollError
            visible = [item for item in expired if item.queue in CONTRACTS and role in CONTRACTS[item.queue].consumers]
            reply = {**task_list(bound, visible), "has_more": len(expired) == recovery_limit}
        elif action == "cancel-batch":
            check_fields(body, "ids", "reason")
            reply = {"count": bound.cancel_items(name, read_texts(body, "ids"), read_text(body, "reason"))}
        elif action in WORKER_ACTIONS or (action == "metadata" and "claim" in body):
            reply = worker_operation(
                bound, name, item_id or None, action, body, secret, dispatcher=dispatcher, claim_after=claim_after
            )
            if action == "claims" and not reply["assignments"]:
                raise EmptyPollError
        else:
            reply = producer_operation(bound, name, item_id, action, role, body)
        # Budget the actual wire body, including private lease fields, while rollback is still possible.
        encoded_reply = dict(reply)
        if action == "claims":
            assignments = [dict(entry) for entry in cast(list[dict[str, JsonValue]], reply["assignments"])]
            for assignment in assignments:
                attach_lease(assignment, secret, replay_queue=None)
            encoded_reply["assignments"] = cast(list[JsonValue], assignments)
        elif action == "heartbeat":
            attach_lease(encoded_reply, secret, replay_queue=None)
        try:
            encode_response(encoded_reply)
        except QueueResponseTooLargeError:
            if action == "claims" and len(assignments) == 1:
                # The assignment rolls back. Skip this row only for this poll.
                claim_after = read_int(assignments[0], "created_sequence", minimum=1)
                logger.warning("Skipping oversized %s assignment at sequence %d", name, claim_after)
            if action != "requeue-expired" or recovery_limit != 1:
                raise
            # A legacy SQL row may exceed the wire limit by itself. Commit the
            # recovery without its projection so the next page can make progress.
            logger.warning("Recovered oversized %s item at sequence %d", expired[0].queue, expired[0].created_sequence)
            reply = {"items": [], "has_more": True}
            encode_response(reply)
        return {"status": status, "body": reply}

    fingerprint = hashlib.sha256(canonical_json(original).encode()).hexdigest()
    # Keep receipt identities distinct from any earlier, differently shaped transport.
    path = ROOT + canonical_json([name, item_id, action])
    while True:
        previous = claim_after
        try:
            receipt, replayed = queue.request_transaction(principal, "POST", path, key, fingerprint, mutate)
            break
        except QueueResponseTooLargeError:
            if action == "claims" and (claim_after > previous or body.get("limit", 1) != 1):
                body = {**body, "limit": 1}
            elif action == "requeue-expired" and recovery_limit > 1:
                recovery_limit = 1
            else:
                raise
    result = cast(dict[str, JsonValue], receipt["body"])
    if action == "claims":
        for assignment in cast(list[dict[str, JsonValue]], result["assignments"]):
            attach_lease(assignment, secret, replay_queue=queue if replayed else None)
    elif action == "heartbeat":
        attach_lease(result, secret, replay_queue=queue if replayed else None)
    return cast(int, receipt["status"]), encode_response(result)


def problem(status: int, code: str, message: str) -> web.Response:
    return web.json_response(
        {
            "error": {"code": code, "message": message, "retryable": status == 503},
            "request_id": uuid.uuid4().hex,
        },
        status=status,
    )


def records_request(
    dispatcher: Dispatcher,
    role: str,
    action: str,
    item_id: str,
    query: Mapping[str, str],
    body: dict[str, JsonValue],
) -> bytes:
    """Keep record identity and transaction ownership in the scenario store."""
    if role != "control":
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
    if not tokens or tokens.keys() - set(SERVICE_NAMES) or len(set(tokens.values())) != len(tokens):
        raise ValueError("queue credentials must map distinct tokens to known roles")
    credentials = {
        role: hashlib.sha256(require_text(token, "queue token").encode()).digest() for role, token in tokens.items()
    }
    signing_key = queue.signing_key().encode()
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
        secret = hmac.new(signing_key, principal.encode(), hashlib.sha256).hexdigest()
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
                        dispatcher,
                    )
                    break
                except EmptyPollError:
                    if action == "requeue-expired":
                        return web.json_response({"items": [], "has_more": False})
                    # A poll without a claim changes no state. Never hold a connection or write
                    # seven days of receipts for every idle 200 ms worker tick.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return web.json_response(
                            {"assignments": [], "server_time": utc_time(time.time()), "poll_after_seconds": 0.2}
                        )
                    await asyncio.sleep(min(0.2, remaining))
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

    def register(method: str, path: str, name: str, action: str) -> None:
        route = app.router.add_route(method, ROOT + path, handle)
        operations[route] = (name, action)
        routes.add(route)

    for name, resource in RESOURCES.items():
        collection = resource.path
        item = collection + "/{" + resource.id_field + "}"
        register("POST", collection, name, "submit")
        register("POST", collection + "/claim", name, "claims")
        register("GET", item, name, "read")
        for suffix in ("logs", "progress", "results"):
            path = collection + "/{evaluation_id}" if name == EVALUATIONS_QUEUE and suffix == "results" else item
            register("GET", path + "/" + suffix, name, "read-" + suffix)
        for action in (*READS, "cancel-batch"):
            register("POST", collection + "/" + action, name, action)
        for action in (*WORKER_ACTIONS[1:], *PRODUCER_ACTIONS):
            register("POST", item + "/" + action, name, action)
    for action in ("retention", "requeue-expired"):
        register("POST", "/maintenance/" + action, "maintenance", action)
    for action in SERVING_ACTIONS:
        register("POST", "/serving/" + action, "serving", action)
    if dispatcher is not None:
        register("POST", "/records", "records", "append")
        register("POST", "/records/batch", "records", "append-batch")
        register("GET", "/records", "records", "list")
        register("GET", "/records/{record_id}", "records", "read")
