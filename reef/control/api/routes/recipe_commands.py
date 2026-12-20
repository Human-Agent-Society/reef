"""Data's scenario-scoped recipe snapshot, durable command admission and command status routes."""

from __future__ import annotations

import asyncio
import hashlib

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_snapshot import read_command_receipt, read_snapshot
from reef.core.errors import MissingResourceError, RequestStatusError, ResourceConflictError, ServiceUnavailableError
from reef.core.http.commands import COMMAND_QUEUE_PATH, MAX_COMMAND_BYTES
from reef.core.http.payload import read_object
from reef.core.http.web import add_public_route
from reef.core.recipe_commands import CommandStatus, CommandSubmission
from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMANDS
from reef.core.work.queue import HELD_STATES
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.storage.coordination.work_queue import WorkConflictError
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

MAX_PENDING_COMMANDS = 32


def enqueue_command(dispatcher: Dispatcher, scenario: str, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Admit a command once per scenario and caller-supplied key. Control checks preconditions at execution."""
    queue = dispatcher.queue
    if not isinstance(queue, SQLWorkQueue):
        raise ServiceUnavailableError("recipe commands require the Data service's SQL work queue")
    submission = CommandSubmission.from_json(body)
    key = submission.idempotency_key
    replay_only = submission.replay_only
    payload = submission.payload
    encoded = canonical_json(payload.to_json()).encode()
    if len(encoded) > MAX_COMMAND_BYTES:
        raise RequestStatusError(
            "recipe command exceeds 4 MiB", code="limit_exceeded", status=413, max_body_bytes=MAX_COMMAND_BYTES
        )
    # A service token may rotate. The gateway scopes the key to its actor before forwarding the request.
    principal = canonical_json([RECIPE_COMMANDS, scenario])
    fingerprint = hashlib.sha256(encoded).hexdigest()
    # An applied journal entry can outlive the queue and its retry window. Never reuse it for another payload.
    command_id = hashlib.sha256(canonical_json([principal, key, fingerprint]).encode()).hexdigest()
    if replay_only and (not dispatcher.has_scenario(scenario) or dispatcher.registry.was_deleted(scenario)):
        raise MissingResourceError("unknown recipe command")
    published = not replay_only and read_snapshot(dispatcher, scenario, payload.component) is not None

    def admit(bound: SQLWorkQueue) -> dict[str, JsonValue]:
        # The request transaction holds the queue's writer lock. Retries of a retained receipt skip this callback.
        if replay_only:
            raise MissingResourceError("no retained receipt for this recipe command")
        if not published:
            raise ResourceConflictError("Control has not published a recipe snapshot for this trainer")
        counts = bound.counts(RECIPE_COMMANDS, scenario=scenario)
        pending = counts["queued"] + sum(counts[state] for state in HELD_STATES)
        if pending >= MAX_PENDING_COMMANDS and bound.read(RECIPE_COMMANDS, command_id) is None:
            raise RequestStatusError(
                "too many pending recipe commands for this scenario", code="queue_full", status=429
            )
        bound.append(
            RECIPE_COMMAND.new_work(
                RECIPE_COMMANDS, command_id, scenario, RECIPE_COMMAND.kind, payload, serial_key=scenario
            )
        )
        return CommandStatus(command_id, "queued").to_json()

    try:
        reply, _ = queue.request_transaction(
            principal,
            "POST",
            COMMAND_QUEUE_PATH,
            key,
            fingerprint,
            admit,
            retention_seconds=dispatcher.work_retention_seconds,
        )
    except WorkConflictError as error:
        raise ResourceConflictError("idempotency_key already identifies a different recipe command") from error
    except queue.unavailable_errors as error:
        raise ServiceUnavailableError("the recipe command queue is unavailable") from error
    return reply


def command_status(dispatcher: Dispatcher, scenario: str, command_id: str) -> dict[str, JsonValue]:
    """Read one decision without exposing the input, worker identity or lease."""
    queue = dispatcher.queue
    try:
        item = queue.read(RECIPE_COMMANDS, command_id)
    except queue.unavailable_errors as error:
        raise ServiceUnavailableError("the recipe command queue is unavailable") from error
    if (
        item is None
        or item.scenario != scenario
        or not dispatcher.has_scenario(scenario)
        or dispatcher.registry.was_deleted(scenario)
    ):
        raise MissingResourceError("unknown recipe command")
    decision = RECIPE_COMMAND.result_of(item)
    if decision is None and item.attempt_count:
        # A commit survives loss of the queue acknowledgement, even on the last allowed attempt.
        decision = read_command_receipt(dispatcher, scenario, item.id, RECIPE_COMMAND.payload_of(item).component)
    if decision is None:
        if item.state == "failed":
            return CommandStatus(command_id, "failed").to_json()
        return CommandStatus(command_id, "processing" if item.state in HELD_STATES else "queued").to_json()
    if not decision.matches_scenario(scenario):
        raise ServiceUnavailableError("the recipe command result does not match its scenario")
    return CommandStatus(command_id, decision).to_json()


def register_recipe_command_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    """Register the public routes of the Data service and the combined app."""
    dispatcher = request_handling.dispatcher

    async def snapshot(request: web.Request) -> web.Response:
        component = request.query.get("component")
        if component is not None:
            require_text(component, "component")
        value = await asyncio.to_thread(read_snapshot, dispatcher, request.match_info["scenario"], component)
        if value is None:
            raise MissingResourceError("no recipe snapshot for this trainer")
        return web.json_response(value, headers={"Cache-Control": "no-store"})

    async def submit(request: web.Request) -> web.Response:
        body = await read_object(request, strict=True)
        receipt = await asyncio.to_thread(enqueue_command, dispatcher, request.match_info["scenario"], body)
        return web.json_response(receipt, status=202, headers={"Cache-Control": "no-store"})

    async def status(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            command_status, dispatcher, request.match_info["scenario"], request.match_info["command_id"]
        )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    add_public_route(app, "recipe_commands.get_snapshot", snapshot)
    add_public_route(app, "recipe_commands.post_submit", submit)
    add_public_route(app, "recipe_commands.get_status", status)
