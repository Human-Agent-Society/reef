"""Synchronous worker operations for Data's authenticated work-queue routes.

The HTTP wrapper supplies authorization, a shared transaction and idempotency. These
operations validate claims and messages, then use the existing WorkQueue contract.
Responses contain no lease secret; the wrapper signs committed claim receipts.
"""

from __future__ import annotations

import time
from collections.abc import Collection
from itertools import pairwise
from typing import Any, cast

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_snapshot import read_command_receipt
from reef.core.http.data import (
    closed_fields,
    object_value,
    optional_time,
    parse_log_line,
    task_incarnation,
    task_response,
    utc_time,
)
from reef.core.http.resources import RESOURCES
from reef.core.messages import read_bool, read_int, read_number, read_optional_text, read_text, read_texts
from reef.core.recipe_commands import RecipeCommandResult
from reef.core.values import JsonValue, canonical_json
from reef.core.work.catalog import CONTRACTS
from reef.core.work.commands import RECIPE_COMMAND
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    DECIDED_STOP_BYPASS_METADATA,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    RETRY_WAIT_METADATA,
    SANDBOX_REQUEUE_COUNT_METADATA,
)
from reef.core.work.inference import AUTOMATIC_RETRIES, RECOVERY, SERVING_KIND, SERVING_QUEUE, STOP_SERVING_KIND
from reef.core.work.queue import QueueContract
from reef.core.work.samples import (
    BACKGROUND_POLL_METADATA_KEY,
    PROGRESS_METADATA_KEY,
    SAMPLES_QUEUE,
    TRIGGER_METADATA_KEYS,
    TRIGGER_METADATA_PATTERN,
    GeneratedTasks,
    SelectionProgress,
    TaskWork,
)
from reef.core.work.training import (
    ANSWER_READ_KEY,
    ASKED_AT_KEY,
    EXPERIMENT_METADATA_KEY,
    JOBS_QUEUE,
    STORED_CONTENT_KEY,
    ExperimentRun,
)
from reef.core.work.training_requests import REQUEST_FAILURE_KEY
from reef.data.wire import verify_claim, verify_log_claim
from reef.storage.coordination.work_queue import (
    MAX_LOG_LINES,
    RUN_SCOPE,
    FairGroup,
    WorkConflictError,
    WorkItem,
    WorkLeaseLostError,
    WorkLogLine,
    WorkQueue,
)
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


def checked_metadata(
    contract: QueueContract, item: WorkItem, value: object, *, allow_control_keys: bool = False
) -> dict[str, JsonValue]:
    """Validate registered metadata annotations. Control-only keys require ``allow_control_keys=True``."""
    updates = object_value(value, "metadata")
    control_only = {DECIDED_STOP_BYPASS_METADATA, RETRY_STOP_REASON_METADATA}
    for key, entry in updates.items():
        dynamic_trigger = contract.name == SAMPLES_QUEUE and key in TRIGGER_METADATA_KEYS
        if (
            key in {RUN_SCOPE, RECOVERY, AGENT_CALLS_METADATA, TRIGGER_METADATA_PATTERN}
            or (key in control_only and not allow_control_keys)
            or (key not in contract.metadata and not dynamic_trigger)
        ):
            raise ValueError(f"metadata key {key!r} is not a worker annotation of {contract.name}")
        if dynamic_trigger or key in {ASKED_AT_KEY, BACKGROUND_POLL_METADATA_KEY}:
            read_number({key: entry}, key)
        elif key in {AUTOMATIC_RETRIES, SANDBOX_REQUEUE_COUNT_METADATA}:
            read_int({key: entry}, key)
        elif key in {ANSWER_READ_KEY, DECIDED_STOP_BYPASS_METADATA, RETRY_WAIT_METADATA}:
            read_bool({key: entry}, key)
        elif key == RETRY_STOP_METADATA:
            if entry is not False:
                read_int({key: entry}, key)
        elif key == RETRY_STOP_REASON_METADATA:
            if entry is not False:
                read_text({key: entry}, key)
        elif key == REQUEST_FAILURE_KEY:
            read_text({key: entry}, key)
        elif key == STORED_CONTENT_KEY:
            read_texts({key: entry}, key)
        elif key == PROGRESS_METADATA_KEY and contract.name == SAMPLES_QUEUE:
            progress = SelectionProgress.from_json(object_value(entry, key))
            if progress.attempt != item.attempt_count:
                raise WorkLeaseLostError("selection progress belongs to another attempt")
        elif key == EXPERIMENT_METADATA_KEY and contract.name == JOBS_QUEUE and entry is not None:
            ExperimentRun.from_dict(object_value(entry, key))
        elif entry is not None:
            object_value(entry, key)
    return updates


def append_worker_logs(queue: WorkQueue, item: WorkItem, body: dict[str, Any], secret: str) -> dict[str, Any]:
    """Append signed attempt diagnostics, including an equal replay or a final flush after lease expiry."""
    closed_fields(body, {"claim", "lines"}, {"created_sequence"})
    attempt = verify_log_claim(item, body.get("claim"), secret)[1]
    if "created_sequence" in body and read_int(body, "created_sequence", minimum=1) != item.created_sequence:
        raise WorkLeaseLostError("log creation sequence no longer matches the task")
    values = body.get("lines")
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_LOG_LINES + 1:
        raise ValueError(f"lines contains 1 to {MAX_LOG_LINES + 1} log records")
    lines = [parse_log_line(value) for value in values]
    if any(line.number > MAX_LOG_LINES for line in lines):
        raise ValueError("log line number exceeds the attempt's retained log limit")
    if any(right.number != left.number + 1 for left, right in pairwise(lines)):
        raise ValueError("log line numbers must be contiguous and increasing")
    # Include the predecessor so an otherwise valid batch cannot leave a gap.
    existing: dict[int, WorkLogLine] = {}
    after = max(-1, lines[0].number - 2)
    while True:
        page = queue.logs.read(item.queue, item.id, attempt, after=after, limit=1000)
        if not page:
            break
        existing.update((line.number, line) for line in page)
        after = page[-1].number
        if after >= lines[-1].number:
            break
    if lines[0].number and lines[0].number - 1 not in existing:
        raise WorkConflictError("log batch skips a line")
    added = []
    for line in lines:
        stored = existing.get(line.number)
        if stored is not None and stored != line:
            raise WorkConflictError("log number already has different content")
        if stored is None:
            added.append(line)
    queue.logs.append(item.queue, item.id, attempt, added, created_sequence=item.created_sequence)
    return {"next_number": lines[-1].number, "truncated": lines[-1].number >= MAX_LOG_LINES}


def worker_operation(
    queue: SQLWorkQueue,
    name: str,
    item_id: str | None,
    action: str,
    body: dict[str, Any],
    secret: str,
    *,
    dispatcher: Dispatcher | None,
    exclude_item_ids: Collection[str] = (),
) -> dict[str, Any]:
    """Apply one authenticated worker request under the HTTP wrapper's transaction.

    ``name`` is a registered queue and ``action`` is claims, start, heartbeat,
    progress, complete, fail, release, metadata or logs. Claims has no item ID;
    every other operation identifies one task. Body values are parsed JSON, and
    ``secret`` signs this authenticated principal's claims. Unsupported fields or
    invalid messages raise ValueError; conflicting revisions raise WorkConflictError;
    missing, replaced or unheld claims raise WorkLeaseLostError. Completing a route
    publication or scheduled stop here raises PermissionError: those operations
    also update serving state. No error mutates durable state when the enclosing
    transaction rolls back.
    """
    contract = CONTRACTS.get(name)
    if contract is None:
        raise ValueError(f"unknown queue {name!r}")
    body = object_value(body, "request")
    if action == "claims":
        if item_id is not None:
            raise ValueError("claims does not identify one task")
        return claim_work(queue, contract, body, exclude_item_ids)

    if item_id is None:
        raise ValueError(f"{action} requires a task ID")
    item = queue.read(name, item_id)
    if item is None:
        raise WorkLeaseLostError("task no longer exists")
    if action == "logs":
        return append_worker_logs(queue, item, body, secret)

    worker = held_claim_worker(item, action, body, secret)
    if action == "complete" and name == SERVING_QUEUE and item.kind in {SERVING_KIND, STOP_SERVING_KIND}:
        raise PermissionError("serving routes and stops require their atomic publication operation")
    if action == "start":
        updated = queue.start(name, item_id, worker, claim=item)
    elif action == "heartbeat":
        if "lease_seconds" in body and read_number(body, "lease_seconds") != queue.lease_seconds:
            raise ValueError("lease_seconds must match this queue's configured lease")
        updated = queue.extend_lease(name, item_id, worker, claim=item)
    elif action == "progress":
        work_kind = contract.work_kind(item.kind)
        value = object_value(body.get("progress"), "progress")
        if work_kind.progress.from_json(value).to_json() != value:
            raise ValueError("progress must use this operation's canonical format")
        number = read_int(body, "number")
        if "entry_id" in body:
            read_text(body, "entry_id")
        if number < len(item.progress) and item.progress[number] != value:
            raise WorkConflictError("progress number already has different content")
        updated = queue.append_progress(name, item_id, worker, value, number=number, claim=item)
    elif action == "complete":
        updated = complete_work(queue, contract, item, worker, body, dispatcher)
    elif action == "fail":
        problem = object_value(body.get("error"), "error")
        closed_fields(problem, {"code", "message", "retryable"}, {"details"})
        read_text(problem, "code")
        if "details" in problem:
            object_value(problem["details"], "details")
        updated = queue.fail(
            name,
            item_id,
            worker,
            read_text(problem, "message"),
            retryable=read_bool(problem, "retryable"),
            claim=item,
            metadata=checked_metadata(contract, item, body["metadata"]) if "metadata" in body else None,
            available_at=optional_time(body.get("available_at"), "available_at"),
            requeue_at_back=read_bool(body, "requeue_at_back", default=False),
        )
    elif action == "release":
        reason = read_text(body, "reason")
        if reason not in {"shutdown", "capacity", "handed_back"}:
            raise ValueError("release reason is shutdown, capacity or handed_back")
        metadata = checked_metadata(contract, item, body.get("metadata", {}))
        updated = queue.give_back(
            name,
            item_id,
            worker,
            claim=item,
            available_at=optional_time(body.get("available_at"), "available_at"),
            error=read_text(body, "error") if "error" in body else "the worker stopped",
            deferred=read_bool(body, "deferred", default=reason == "capacity"),
            final=read_bool(body, "final", default=False),
            metadata=metadata,
        )
    else:
        if "incarnation" in body and read_text(body, "incarnation") != task_incarnation(item):
            raise WorkLeaseLostError("metadata incarnation no longer matches the task")
        updates = checked_metadata(contract, item, body.get("updates"))
        updated = item
        for key, entry in updates.items():
            written = queue.write_metadata(name, item_id, key, entry, lease=item)
            if written is None:
                raise WorkLeaseLostError("task disappeared during metadata write")
            updated = written
    return task_response(updated, max_attempts=queue.attempts_allowed(name))


def claim_work(
    queue: SQLWorkQueue, contract: QueueContract, body: dict[str, Any], exclude_item_ids: Collection[str]
) -> dict[str, Any]:
    """Take up to ``limit`` (1 to 16) tasks of ``contract``'s queue for the worker of the claims request ``body``.

    The tasks are of the distinct supported operations that the body's filter field names, and none of
    ``exclude_item_ids``. Each taken task's payload is validated by its kind. The response holds the task
    responses, the server time, and a poll delay of 0.2 s when no task was taken. Raise ``ValueError`` for an
    unsupported field, an unknown operation or fair group, a ``wait_seconds`` above 25, or a ``lease_seconds``
    other than the queue's lease."""
    name = contract.name
    resource = RESOURCES[name]
    closed_fields(
        body,
        {"worker_id", resource.filter_field},
        {"limit", "wait_seconds", "lease_seconds", "run_scope", "fair_group"},
    )
    worker = read_text(body, "worker_id")
    kinds = [resource.kind(operation) for operation in read_texts(body, resource.filter_field)]
    if not kinds or len(set(kinds)) != len(kinds):
        raise ValueError(f"{resource.filter_field} must contain distinct supported operations")
    for kind in kinds:
        contract.work_kind(kind)
    limit = read_int(body, "limit", minimum=1, default=1)
    if limit > 16:
        raise ValueError("claim limit is at most 16")
    if read_int(body, "wait_seconds", default=0) > 25:
        raise ValueError("wait_seconds is at most 25")
    if "lease_seconds" in body and read_number(body, "lease_seconds") != queue.lease_seconds:
        raise ValueError("lease_seconds must match this queue's configured lease")
    run_scope = read_optional_text(body, "run_scope")
    fair_group_text = read_optional_text(body, "fair_group")
    if fair_group_text is not None and fair_group_text not in ("scenario", "id_prefix"):
        raise ValueError(f"unknown fair_group {fair_group_text!r}")
    fair_group = cast(FairGroup | None, fair_group_text)
    assignments: list[dict[str, JsonValue]] = []
    excluded = set(exclude_item_ids)
    while len(assignments) < limit:
        taken = queue.take(
            name,
            worker,
            kinds,
            run_scope=run_scope,
            exclude_item_ids=excluded,
            fair_group=fair_group,
        )
        if taken is None:
            break
        contract.work_kind(taken.kind).payload_of(taken)
        assignments.append(task_response(taken, max_attempts=queue.attempts_allowed(name)))
        excluded.add(taken.id)
    return {
        "assignments": assignments,
        "server_time": utc_time(time.time()),
        "poll_after_seconds": 0 if assignments else 0.2,
    }


def held_claim_worker(item: WorkItem, action: str, body: dict[str, Any], secret: str) -> str:
    """The worker ID of the signed claim in ``body``, a request of ``action`` on ``item``, after checking that the
    claim still holds the task's current lease. Raise ``ValueError`` for an unknown action or an unsupported field,
    ``WorkLeaseLostError`` for a claim that is not valid, a lease that expired, or another attempt,
    and ``WorkConflictError`` for another ``expected_revision``."""
    fields = {
        "start": set(),
        "heartbeat": {"lease_seconds"},
        "progress": {"number", "entry_id", "progress"},
        "complete": {"result"},
        "fail": {"error", "metadata", "available_at", "requeue_at_back"},
        "release": {"reason", "available_at", "error", "deferred", "final", "metadata"},
        "metadata": {"incarnation", "updates"},
    }
    if action not in fields:
        raise ValueError(f"unknown worker operation {action!r}")
    closed_fields(body, {"claim"}, {"expected_revision", "attempt"} | fields[action])
    verify_claim(item, body.get("claim"), secret)
    if item.lease_expires_at is None or item.lease_expires_at <= time.time():
        raise WorkLeaseLostError("task lease expired")
    worker = read_text(object_value(body["claim"], "claim"), "worker_id")
    if "attempt" in body and read_int(body, "attempt", minimum=1) != item.attempt_count:
        raise WorkLeaseLostError("attempt no longer matches the task")
    if "expected_revision" in body:
        expected_revision = read_int(body, "expected_revision", minimum=1)
        if expected_revision != item.changed_sequence:
            raise WorkConflictError("task revision changed")
    return worker


def complete_work(
    queue: SQLWorkQueue,
    contract: QueueContract,
    item: WorkItem,
    worker: str,
    body: dict[str, Any],
    dispatcher: Dispatcher | None,
) -> WorkItem:
    """Finish ``item`` for ``worker`` with the result of the complete request ``body``, and return the finished item.

    Raise ``ValueError`` for a result that is not in its kind's canonical format, a recipe command result of another
    scenario, or a generation result of another generation. A recipe command result must match the receipt that the
    trainer committed: raise ``PermissionError`` without ``dispatcher``, and ``WorkConflictError`` for a missing or
    different receipt. The enclosing transaction then rolls back the finish."""
    work_kind = contract.work_kind(item.kind)
    value = object_value(body.get("result"), "result")
    result = work_kind.result.from_json(value)
    if result.to_json() != value:
        raise ValueError("result must use this operation's canonical format")
    if isinstance(result, RecipeCommandResult) and not result.matches_scenario(item.scenario):
        raise ValueError("recipe command result does not match its scenario")
    if isinstance(result, GeneratedTasks):
        payload = work_kind.payload_of(item)
        if not isinstance(payload, TaskWork) or result.generation != payload.generation:
            raise ValueError("generation result does not match its task")
    updated = queue.finish(contract.name, item.id, worker, result.to_json(), claim=item)
    if isinstance(result, RecipeCommandResult):
        # finish holds the same item lock as a recipe commit. A conflict rolls back this entire request.
        if dispatcher is None:
            raise PermissionError("recipe commands require access to the trainer's journal")
        component = RECIPE_COMMAND.payload_of(item).component
        receipt = read_command_receipt(dispatcher, item.scenario, item.id, component)
        if receipt is None and result.result is not None:
            raise WorkConflictError("the trainer has not committed this recipe command")
        if receipt is not None and canonical_json(receipt.to_json()) != canonical_json(value):
            raise WorkConflictError("the result conflicts with the committed recipe command")
    return updated


__all__ = ["worker_operation"]
