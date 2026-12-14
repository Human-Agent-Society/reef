"""Data Service operations on the existing typed work queues, including Control's batched reads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from reef.api.contracts import QUEUES
from reef.api.routes.queue_workers import checked_metadata
from reef.core.errors import ReefError
from reef.core.messages import (
    read_bool,
    read_int,
    read_object,
    read_optional_int,
    read_optional_text,
    read_text,
    read_texts,
)
from reef.core.values import JsonValue, require_text
from reef.samples.service.worker import TRIGGERS, RecordSelection, selection_key
from reef.storage.coordination.queue_wire import (
    closed_fields,
    optional_time,
    parse_time,
    task_incarnation,
    task_response,
)
from reef.storage.coordination.remote import check_path_identifier
from reef.storage.coordination.work_queue import DEFERRED_ATTEMPTS, WorkConflictError, WorkItem, WorkQueue
from reef.storage.data.artifact_items import artifact_copy_key
from reef.storage.data.queue import DataExportRequest, DataImportRequest, DataSyncRequest
from reef.storage.data.sync import data_sync_key
from reef.storage.sql.coordination.store import SQLWorkQueue
from reef.train.service.messages import CheckPayload, JobCheckPayload, JobPayload
from reef.train.service.worker import JobMetadata

CONTRACTS = {contract.name: contract for contract in QUEUES}
READS = ("read-batch", "changes", "search", "counts", "prefix-state-counts", "page")


class TaskNotFoundError(ReefError):
    """The requested queue or task does not exist."""


def check_fields(body: Mapping[str, JsonValue], *names: str) -> None:
    closed_fields(body, set(), set(names))


def submit_task(
    queue: WorkQueue, name: str, role: str, body: dict[str, JsonValue]
) -> tuple[int, dict[str, JsonValue]]:
    """Validate the envelope and canonical message before allocating a queue sequence."""
    check_fields(body, "mode", "task_id", "message", "serial_key", "available_at", "max_attempts", "scenario")
    message = read_object(body, "message")
    check_fields(message, "kind", "payload")
    kind = read_text(message, "kind")
    scenario = require_text(body.get("scenario"), "scenario")
    if max(len(kind), len(scenario)) > 1024:
        raise ValueError("scenario and kind must fit the identifier limit")
    if name == "serving" and (role, kind) not in {("inference", "stop_serving"), ("evaluation", "serve_artifact")}:
        raise PermissionError("serving requests require their publication operation")
    if name == "samples" and role == "samples" and kind != "record_selection":
        raise PermissionError("the samples service may only request a record selection")
    contract = CONTRACTS[name].work_kind(kind)
    payload = read_object(message, "payload")
    parsed = contract.payload.from_json(payload)
    if parsed.to_json() != payload:
        raise ValueError("payload must use the queue's canonical message format")
    if isinstance(parsed, JobPayload) and kind != f"training_job:{parsed.backend}":
        raise ValueError("training backend does not match the job kind")
    if (
        isinstance(parsed, CheckPayload)
        and isinstance(parsed.check, JobCheckPayload)
        and kind != f"training_check:{parsed.check.job.backend}"
    ):
        raise ValueError("training backend does not match the check kind")
    if isinstance(parsed, RecordSelection) and parsed.scenario != scenario:
        raise ValueError("record selection names a different scenario")
    if isinstance(parsed, DataImportRequest | DataExportRequest) and parsed.owner != scenario:
        raise ValueError("transfer names a different data owner")
    if name == "training_requests" and kind != f"training_request:{scenario}":
        raise ValueError("training request names a different scenario")
    attempts = queue.attempts_allowed(name)
    if read_int(body, "max_attempts", minimum=1, default=attempts) != attempts:
        raise ValueError("max_attempts must match the deployment's queue policy")
    available = optional_time(body.get("available_at"), "available_at")
    serial = read_optional_text(body, "serial_key")
    if serial is not None and len(serial) > 1024:
        raise ValueError("serial key exceeds the identifier limit")
    mode = body.get("mode", "append")
    if name == "inference-owner" and (mode, scenario, serial) != ("coalesce", "inference", "inference-owner"):
        raise ValueError("inference ownership requires the single deployment-wide serial key")
    status = 202
    if mode == "coalesce":
        keys = {
            "scenario_delete": f"scenario:{scenario}",
            "inference-owner": "inference-owner",
            "artifact_copy": artifact_copy_key(scenario),
        }
        if isinstance(parsed, RecordSelection):
            keys[kind] = selection_key(scenario, parsed.component)
        elif isinstance(parsed, DataSyncRequest):
            keys[kind] = data_sync_key(scenario, parsed.owner)
        if "task_id" in body or serial is None or serial != keys.get(kind):
            raise ValueError("this request cannot be coalesced")
        item = queue.request(name, scenario, kind, serial, parsed.to_json(), available_at=available)
        status = 200
    elif mode == "append":
        item_id = read_text(body, "task_id")
        check_path_identifier(item_id, "task_id")
        if len(item_id) > 1024:
            raise ValueError("invalid task ID")
        existing = queue.read(name, item_id)
        if existing is not None:
            if (existing.scenario, existing.serial_key, existing.kind, existing.submission_mode) != (
                scenario,
                serial,
                kind,
                mode,
            ):
                raise WorkConflictError("task ID already has a different envelope")
            status = 200
        item = queue.append(
            contract.new_work(name, item_id, scenario, kind, parsed, serial_key=serial, available_at=available)
        )
    else:
        raise ValueError("submission mode must be append or coalesce")
    return status, task_response(item, max_attempts=attempts)


def task_list(queue: WorkQueue, items: Sequence[WorkItem]) -> dict[str, JsonValue]:
    return {"items": [task_response(item, max_attempts=queue.attempts_allowed(item.queue)) for item in items]}


def read_tasks(queue: SQLWorkQueue, name: str, action: str, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Preserve creation order, repeated batch IDs, and the SQL queue's change sequence."""
    kind = read_optional_text(body, "kind")
    payload = read_bool(body, "payload", True)
    if action == "counts":
        check_fields(body, "scenario", "kind")
        return {"counts": dict(queue.counts(name, scenario=read_text(body, "scenario"), kind=kind))}
    if action == "prefix-state-counts":
        check_fields(body, "scenario", "kind", "id_prefix", "marker")
        counts = queue.prefix_state_counts(
            name,
            scenario=read_text(body, "scenario"),
            kind=read_text(body, "kind"),
            id_prefix=read_text(body, "id_prefix"),
            marker=read_text(body, "marker"),
        )
        return {"counts": {state: list(count) for state, count in counts.items()}}
    if action == "changes":
        check_fields(body, "after_sequence", "limit")
        limit = read_int(body, "limit", minimum=1, default=1000)
        if limit > 1000:
            raise ValueError("at most 1000 changes per page")
        items = queue.read_changes(name, read_int(body, "after_sequence"), limit=limit + 1)
        return {**task_list(queue, items[:limit]), "has_more": len(items) > limit}
    if action == "read-batch":
        check_fields(body, "task_ids", "payload")
        ids = read_texts(body, "task_ids")
        if len(ids) > 200:
            raise ValueError("at most 200 IDs per batch")
        items = queue.read_items(name, ids, payload=payload)
    elif action == "page":
        check_fields(body, "scenario", "state", "before_sequence", "limit", "kind")
        items = queue.page(
            name,
            scenario=read_text(body, "scenario"),
            state=read_optional_text(body, "state"),
            before_sequence=read_optional_int(body, "before_sequence", minimum=1),
            limit=read_int(body, "limit", minimum=1, default=50),
            kind=kind,
        )
    else:
        check_fields(body, "scenario", "kind", "id_prefix", "payload", "after_sequence", "limit")
        limit = read_int(body, "limit", minimum=1, default=200)
        if limit > 200:
            raise ValueError("at most 200 tasks per search page")
        items = queue.items(
            name,
            scenario=read_optional_text(body, "scenario"),
            kind=kind,
            id_prefix=read_optional_text(body, "id_prefix"),
            payload=payload,
            after_sequence=read_int(body, "after_sequence", default=0),
            limit=limit + 1,
        )
        return {**task_list(queue, items[:limit]), "has_more": len(items) > limit}
    return task_list(queue, items)


def producer_operation(
    queue: WorkQueue, name: str, item_id: str, action: str, role: str, body: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Apply a producer change to the same incarnation and revision the caller observed."""
    item = queue.read(name, item_id)
    if item is None:
        raise TaskNotFoundError
    if role == "evaluation" and name == "serving" and item.kind != "serve_artifact":
        raise PermissionError("evaluation can cancel only candidate startup")
    if role == "samples" and item.kind != "record_selection":
        raise PermissionError("samples can request only record selection")
    if read_text(body, "incarnation") != task_incarnation(item):
        raise WorkConflictError("task incarnation changed")
    if read_int(body, "expected_revision", minimum=1) != item.changed_sequence:
        raise WorkConflictError("task revision changed")
    preconditions = ("incarnation", "expected_revision")
    if action == "cancel":
        check_fields(body, *preconditions, "reason")
        changed = queue.cancel(name, item_id, read_text(body, "reason"))
    elif action == "metadata":
        check_fields(body, *preconditions, "updates")
        updates = read_object(body, "updates")
        if len(updates) != 1:
            raise ValueError("provide one annotation per request")
        key, value = next(iter(updates.items()))
        allowed = set(CONTRACTS[name].metadata) - {
            "recovery",
            "agent_calls",
            "stored_content",
            "failed_metrics",
            "progress",
        }
        if name == "samples":
            allowed.update(f"trigger:{trigger}" for trigger in TRIGGERS)
        if name == "evaluations":
            if role == "evaluation":
                allowed = {"agent_calls"}
            else:
                allowed.add(DEFERRED_ATTEMPTS)
        if key not in allowed:
            raise ValueError("unrecognized producer annotation")
        if key == DEFERRED_ATTEMPTS:
            read_int(updates, key)
        elif key == "agent_calls":
            counts = read_object(updates, key)
            for attempt in counts:
                if not attempt.isdecimal() or not 1 <= int(attempt) <= item.attempt_count:
                    raise ValueError("agent call counts must refer to an existing attempt")
                read_int(counts, attempt)
        elif name == "jobs":
            JobMetadata.of(replace(item, metadata=updates))
        else:
            checked_metadata(CONTRACTS[name], item, updates)
        changed = queue.write_metadata(name, item_id, key, value)
    else:
        metadata = read_object(body, "metadata", {})
        checked_metadata(CONTRACTS[name], item, metadata)
        if action == "retry":
            check_fields(body, *preconditions, "metadata", "keep_deferrals")
            changed = queue.retry(
                name, item_id, keep_deferrals=read_bool(body, "keep_deferrals", False), metadata=metadata
            )
        else:
            check_fields(body, *preconditions, "error", "metadata")
            changed = queue.relabel_failed(name, item_id, read_text(body, "error"), metadata)
    if changed is None:
        raise TaskNotFoundError
    return task_response(changed, max_attempts=queue.attempts_allowed(name))


def retain_tasks(queue: WorkQueue, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    check_fields(body, "finished_before", "keep")
    keep = read_object(body, "keep", {})
    if keep.keys() - CONTRACTS.keys():
        raise ValueError("unknown retention queue")
    return {
        "count": queue.delete_final(
            finished_before=parse_time(body.get("finished_before"), "finished_before"),
            keep={name: read_texts(keep, name) for name in keep},
        )
    }
