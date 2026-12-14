"""Authenticated REST access to Data Service's SQL work queue for split deployments."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
import uuid
from collections.abc import Mapping
from typing import cast

from aiohttp import web

from reef.api.auth import QUEUE_ROUTES
from reef.api.routes.queue_serving import serving_operation
from reef.api.routes.queue_tasks import (
    CONTRACTS,
    READS,
    TaskNotFoundError,
    check_fields,
    producer_operation,
    read_tasks,
    retain_tasks,
    submit_task,
    task_list,
)
from reef.api.routes.queue_workers import worker_operation
from reef.api.web import MAX_REQUEST_BYTES
from reef.core.errors import ReefError
from reef.core.messages import read_int, read_text, read_texts
from reef.core.values import JsonValue, canonical_json, require_text, strict_json_object
from reef.execution.workers import SERVICE_NAMES
from reef.storage.coordination.queue_wire import (
    claim_for,
    log_line,
    task_incarnation,
    task_response,
    utc_time,
    work_item,
)
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkQueue, check_log_page
from reef.storage.sql.coordination.store import SQLWorkQueue, WorkRequestConflictError

WORKER_ACTIONS = ("claims", "start", "heartbeat", "progress", "complete", "fail", "release", "logs")
PRODUCER_ACTIONS = ("cancel", "retry", "failure-annotation", "metadata")
SERVING_ACTIONS = ("request", "current-request", "publish", "complete-stop", "recover")
ROOT = "/internal/v1/queues"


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
    if action == "retention":
        if role == "control":
            return
        raise PermissionError
    contract = CONTRACTS.get(name)
    if contract is None:
        raise TaskNotFoundError
    if action in (*READS, "read", "read-logs", "read-progress"):
        # Every dispatcher follows scenario deletions, including the non-Control replicas.
        if role in ("control", *contract.producers, *contract.consumers) or name == "scenario_deletes":
            return
    elif action in WORKER_ACTIONS or (action == "metadata" and "claim" in body):
        if role in contract.consumers:
            if name == "samples" and action == "claims":
                for kind in read_texts(body, "kinds"):
                    if (kind == "record_selection") != (role == "control"):
                        raise PermissionError
            return
    elif (
        (action == "submit" and role in contract.producers)
        or (action == "metadata" and role == "evaluation" and name == "evaluations")
        or (action == "cancel" and role == "evaluation" and name == "serving")
        or (role == "control" and role in contract.producers and name != "serving")
        or (role == "samples" and action == "metadata" and name == "samples")
    ):
        return
    raise PermissionError


def read_task(
    queue: WorkQueue, name: str, item_id: str, action: str, query: Mapping[str, str]
) -> dict[str, JsonValue]:
    item = queue.read(name, item_id)
    if item is None:
        raise TaskNotFoundError
    if "incarnation" in query and query["incarnation"] != task_incarnation(item):
        raise WorkConflictError("task incarnation changed")
    if action == "read":
        return task_response(item, max_attempts=queue.attempts_allowed(name))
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
        {"number": number, "message": {"kind": item.kind, "progress": dict(entry)}}
        for number, entry in enumerate(item.progress[after + 1 : after + 1 + limit], start=after + 1)
    ]
    return {
        "entries": entries,
        "task_revision": item.changed_sequence,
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
) -> tuple[int, bytes]:
    """Run authorization and SQL on a worker thread."""
    authorize(role, name, action, body)
    if action in ("read", "read-progress", "read-logs"):
        return 200, encode_response(read_task(queue, name, item_id, action, query))
    if action in READS:
        return 200, encode_response(read_tasks(queue, name, action, body))
    if action == "current-request":
        return 200, encode_response(serving_operation(queue, action, body, secret))

    def mutate(bound: SQLWorkQueue) -> dict[str, JsonValue]:
        status = 200
        if action == "submit":
            status, reply = submit_task(bound, name, role, body)
        elif action in SERVING_ACTIONS:
            reply = serving_operation(bound, action, body, secret)
        elif action == "retention":
            reply = retain_tasks(bound, body)
        elif action == "requeue-expired":
            check_fields(body)
            expired = bound.requeue_expired()
            if not expired:
                raise EmptyPollError
            visible = [item for item in expired if item.queue in CONTRACTS and role in CONTRACTS[item.queue].consumers]
            reply = task_list(bound, visible)
        elif action == "cancel-batch":
            check_fields(body, "task_ids", "reason")
            reply = {"count": bound.cancel_items(name, read_texts(body, "task_ids"), read_text(body, "reason"))}
        elif action in WORKER_ACTIONS or (action == "metadata" and "claim" in body):
            reply = worker_operation(bound, name, item_id or None, action, body, secret)
            if action == "claims" and not reply["tasks"]:
                raise EmptyPollError
        else:
            reply = producer_operation(bound, name, item_id, action, role, body)
        # Budget the actual wire body, including private lease fields, while rollback is still possible.
        encoded_reply = dict(reply)
        if action == "claims":
            assignments = [dict(entry) for entry in cast(list[dict[str, JsonValue]], reply["tasks"])]
            for assignment in assignments:
                attach_lease(assignment, secret, replay_queue=None)
            encoded_reply["tasks"] = cast(list[JsonValue], assignments)
        elif action == "heartbeat":
            attach_lease(encoded_reply, secret, replay_queue=None)
        encode_response(encoded_reply)
        return {"status": status, "body": reply}

    fingerprint = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    path = "/" + canonical_json([name, item_id, action])
    receipt, replayed = queue.request_transaction(principal, "POST", path, key, fingerprint, mutate)
    result = cast(dict[str, JsonValue], receipt["body"])
    if action == "claims":
        for assignment in cast(list[dict[str, JsonValue]], result["tasks"]):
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


def add_queue_routes(app: web.Application, queue: WorkQueue, deployment: str, tokens: Mapping[str, str]) -> None:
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
        name = request.match_info.get("queue", "")
        item_id = request.match_info.get("task_id", "")
        action = request.match_info.route.name
        if action is None:
            raise RuntimeError("a queue route needs a name")
        action = action.removeprefix("queue_").replace("_", "-")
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
                    )
                    break
                except EmptyPollError:
                    if action == "requeue-expired":
                        return web.json_response({"items": []})
                    # A poll without a claim changes no state. Never hold a connection or write
                    # seven days of receipts for every idle 200 ms worker tick.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return web.json_response(
                            {"tasks": [], "server_time": utc_time(time.time()), "poll_after_seconds": 0.2}
                        )
                    await asyncio.sleep(min(0.2, remaining))
        except PermissionError:
            return problem(403, "forbidden", "the role cannot perform this operation")
        except TaskNotFoundError:
            return problem(404, "not_found", "unknown queue or task")
        except WorkLeaseLostError:
            return problem(409, "lease_lost", "the assignment is no longer current")
        except ControlLeaseConflictError:
            return problem(409, "control_lease_lost", "the Control lease is no longer current")
        except WorkRequestConflictError:
            return problem(409, "idempotency_conflict", "the key already names a different request")
        except WorkConflictError as exc:
            return problem(409, "conflict", str(exc))
        except QueueResponseTooLargeError:
            return problem(413, "limit_exceeded", "queue response exceeds the size limit")
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            return problem(422, "invalid_request", str(exc))
        except queue.unavailable_errors:
            return problem(503, "unavailable", "queue storage is unavailable")
        return web.Response(body=encoded, status=status, content_type="application/json")

    def register(method: str, path: str, action: str) -> None:
        route = app.router.add_route(method, ROOT + path, handle, name="queue_" + action.replace("-", "_"))
        routes.add(route)

    tasks = "/{queue}/tasks"
    task = tasks + "/{task_id}"
    register("POST", tasks, "submit")
    register("POST", "/{queue}/claims", "claims")
    register("GET", task, "read")
    register("GET", task + "/logs", "read-logs")
    register("GET", task + "/progress", "read-progress")
    for action in (*READS, "cancel-batch"):
        register("POST", tasks + "/" + action, action)
    for action in (*WORKER_ACTIONS[1:], *PRODUCER_ACTIONS):
        register("POST", task + "/" + action, action)
    for action in ("retention", "requeue-expired"):
        register("POST", "/" + action, action)
    for action in SERVING_ACTIONS:
        register("POST", "/serving/" + action, action)
