"""Register Data Service's authenticated domain REST APIs for split deployments."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import cast

from aiohttp import web

from reef.control.dispatcher import Dispatcher
from reef.core.errors import ScenarioNotFoundError
from reef.core.http.auth import QUEUE_ROUTES
from reef.core.http.data import utc_time
from reef.core.http.errors import error_response
from reef.core.http.resources import (
    DATA_ROUTES,
    data_access,
)
from reef.core.messages import read_int
from reef.core.values import strict_json_object
from reef.data.queue_requests import EmptyPollError, QueueResponseTooLargeError, encode_response, queue_request
from reef.data.records import record_operation
from reef.data.tasks import (
    TaskNotFoundError,
)
from reef.data.wire import RevisionConflictError
from reef.execution.workers import SERVICE_NAMES
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkQueue
from reef.storage.scenario.records import RecordConflictError
from reef.storage.sql.coordination.request_receipts import (
    WorkRequestConflictError,
    signing_key,
)
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

logger = logging.getLogger(__name__)

#: The answer for each error of a queue or record request: its types, the HTTP status, the code and the message, where
#: None is the error's own text. The first entry that holds the error's type applies.
REQUEST_PROBLEMS: tuple[tuple[tuple[type[Exception], ...], int, str, str | None], ...] = (
    ((PermissionError,), 403, "forbidden", "the role cannot perform this operation"),
    ((TaskNotFoundError, ScenarioNotFoundError), 404, "not_found", "unknown resource or scenario"),
    ((WorkLeaseLostError,), 409, "lease_lost", "the assignment is no longer current"),
    ((ControlLeaseConflictError,), 409, "control_lease_lost", "the Control lease is no longer current"),
    ((WorkRequestConflictError,), 409, "idempotency_conflict", "the key already names a different request"),
    ((RevisionConflictError,), 409, "revision_conflict", None),
    ((WorkConflictError, RecordConflictError), 409, "conflict", None),
    ((QueueResponseTooLargeError,), 413, "limit_exceeded", "queue response exceeds the size limit"),
    ((ValueError, TypeError, OverflowError, RecursionError), 422, "invalid_request", None),
)
REQUEST_ERRORS = tuple(error for types, _, _, _ in REQUEST_PROBLEMS for error in types)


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


def request_problem(error: Exception) -> web.Response:
    """The answer for an error of a queue or record request, by the first entry of ``REQUEST_PROBLEMS`` that holds its
    type. Any other error is one of the queue's ``unavailable_errors``."""
    for types, status, code, message in REQUEST_PROBLEMS:
        if isinstance(error, types):
            return problem(status, code, str(error) if message is None else message)
    return problem(503, "unavailable", "queue storage is unavailable")


async def read_post_body(request: web.Request, key: str) -> bytes | web.Response:
    """Read the body of a POST that the Idempotency-Key ``key`` names, or return the answer that refuses it."""
    if not key or len(key) > 256 or key != key.strip():
        return problem(400, "invalid_key", "a bounded Idempotency-Key is required")
    if request.content_type != "application/json":
        return problem(400, "invalid_request", "send a JSON object")
    try:
        raw = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return problem(413, "limit_exceeded", "queue request exceeds the size limit")
    return raw or problem(400, "invalid_request", "send a JSON object")


async def poll_queue(run: Callable[[], tuple[int, bytes]], wait_seconds: float) -> tuple[int, bytes] | None:
    """Run a queue request, again while it finds nothing to claim, for up to ``wait_seconds``. Return its status and
    body, or None when it found nothing."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            return await asyncio.to_thread(run)
        except EmptyPollError:
            # A poll without a claim changes no state. Never hold a connection or write
            # seven days of receipts for every idle 200 ms worker tick.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(0.2, remaining))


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
    claim_key = signing_key(queue).encode()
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
            read = await read_post_body(request, key)
            if isinstance(read, web.Response):
                return read
            raw = read
        try:
            body = cast(dict[str, JsonValue], await asyncio.to_thread(strict_json_object, raw)) if raw else {}
            query = dict(request.query)
            if name == "records" and dispatcher is not None:
                encoded = await asyncio.to_thread(records_request, dispatcher, role, action, item_id, query, body)
                return web.Response(body=encoded, content_type="application/json")
            result = await poll_queue(
                partial(queue_request, queue, role, principal, secret, name, item_id, action, key, body, query),
                read_int(body, "wait_seconds", default=0) if action == "claims" else 0,
            )
            if result is None:
                if action == "requeue-expired":
                    return web.json_response({"items": [], "has_more": False})
                # The read can sample the time of the database, so it must not block the event loop.
                server_time = await asyncio.to_thread(queue.current_time)
                return web.json_response(
                    {"assignments": [], "server_time": utc_time(server_time), "poll_after_seconds": 0.2}
                )
            status, encoded = result
        except (*REQUEST_ERRORS, *queue.unavailable_errors) as exc:
            return request_problem(exc)
        return web.Response(body=encoded, status=status, content_type="application/json")

    for endpoint, name, action in DATA_ROUTES:
        if name == "records" and dispatcher is None:
            continue
        route = app.router.add_route(endpoint.method, endpoint.path, handle)
        operations[route] = (name, action)
        routes.add(route)
