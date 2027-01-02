"""Translate domain resources to typed work and expose Control's reads and producer actions."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace

from reef.core.http.data import closed_fields, optional_time, parse_time, task_incarnation, task_response
from reef.core.http.resources import RESOURCES
from reef.core.messages import (
    Message,
    declared_fields,
    read_bool,
    read_int,
    read_object,
    read_optional_int,
    read_optional_text,
    read_text,
    read_texts,
)
from reef.core.work.catalog import CONTRACTS
from reef.core.work.data import (
    DATA_EXPORT_KIND,
    OWNER_SCOPED_KINDS,
    ArtifactCopyRequest,
    DataExportRequest,
    DataImportRequest,
    DataSyncRequest,
)
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    PREPARATION_PREFIX,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    candidate_work,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.inference import (
    INFERENCE_OWNER_QUEUE,
    RECOVERY,
    SERVE_ARTIFACT_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    ServeArtifactRequest,
)
from reef.core.work.jobs import CheckPayload, JobCheckPayload, JobPayload
from reef.core.work.queue import DEFERRED_ATTEMPTS, AnyWorkKind, WorkItem
from reef.core.work.scenario import DELETE_KIND, cleanup_key
from reef.core.work.training import (
    CHECKS_QUEUE,
    FAILED_METRICS_KEY,
    JOBS_QUEUE,
    RECORD_UPLOADS_KEY,
    STORED_CONTENT_KEY,
    JobMetadata,
    check_kind,
)
from reef.data.assignments import checked_metadata
from reef.data.wire import RevisionConflictError, check_path_identifier
from reef.protocol.base import JsonValue, ReefError, require_text
from reef.storage.coordination.work_queue import WorkConflictError, WorkQueue, check_states
from reef.storage.data.artifact_items import artifact_copy_key
from reef.storage.data.sync import data_sync_key
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


class TaskNotFoundError(ReefError):
    """The requested queue or task does not exist."""


def check_fields(body: Mapping[str, JsonValue], *names: str) -> None:
    closed_fields(body, set(), set(names))


def submitted_payload(
    name: str, kind: str, scenario: str, contract: AnyWorkKind, body: dict[str, JsonValue]
) -> tuple[Message, dict[str, JsonValue]]:
    """The typed payload of a submitted request, and its canonical JSON.

    Input: the queue ``name``, the item ``kind``, the request's ``scenario`` (or data owner), the ``WorkKind`` of the
    kind and the request body. The payload is the body without its control fields: the ID field, ``scenario`` (for
    a queue whose payload does not name it), ``available_at``, ``max_attempts``, ``ordering_key``, ``backend`` on the
    checks queue and ``operation`` on a queue with several operations. Output: the parsed message and its JSON.

    Failures: ``ValueError`` when the payload is not the canonical JSON of its message, when a training check names
    another backend than its kind, or when a data transfer names another owner than ``scenario``; the message's own
    errors for a payload it cannot parse.
    """
    resource = RESOURCES[name]
    control_fields = {resource.id_field, "scenario", "available_at", "max_attempts", "ordering_key"}
    if name == CHECKS_QUEUE:
        control_fields.add("backend")
    if len(resource.operations) > 1:
        control_fields.add("operation")
    if kind == DATA_EXPORT_KIND or name == EVALUATIONS_QUEUE:
        control_fields.remove("scenario")
    payload = {field: value for field, value in body.items() if field not in control_fields}
    parsed = contract.payload.from_json(payload)
    canonical = parsed.to_json()
    if isinstance(parsed, JobPayload):
        # These nullable fields have explicit defaults in the training job contract.
        for field in declared_fields(JobPayload):
            if field.declaration.missing is None and not field.declaration.omit:
                payload.setdefault(field.declaration.json_key, None)
    if canonical != payload:
        raise ValueError(f"unexpected or noncanonical fields for {resource.path}")
    if (
        isinstance(parsed, CheckPayload)
        and isinstance(parsed.check, JobCheckPayload)
        and kind != check_kind(parsed.check.job.backend)
    ):
        raise ValueError("training backend does not match the check kind")
    if isinstance(parsed, DataImportRequest | DataExportRequest) and parsed.owner != scenario:
        raise ValueError("transfer names a different data owner")
    return parsed, canonical


def check_serving_preparation(
    parsed: ServeArtifactRequest,
    role: str,
    item_id: str | None,
    scenario: str,
    serial: str | None,
    canonical: dict[str, JsonValue],
) -> None:
    """Check that only control prepares a dedicated evaluation, and only the one its rollout seed names.

    Input: the parsed serving request, the caller's ``role``, the requested ``item_id``, ``scenario``, ordering key
    ``serial`` and the canonical payload. Control must send a ``rollout_seed``, and the request must equal the
    ``candidate_work`` of that rollout. Another role may send no ``rollout_seed`` and no ID with
    ``PREPARATION_PREFIX``. Failures: ``PermissionError`` for a role that may not make the request; ``ValueError``
    when control's request differs from its evaluation's candidate work.
    """
    if role != "control":
        if parsed.rollout_seed is not None or (item_id and item_id.startswith(PREPARATION_PREFIX)):
            raise PermissionError("only control can prepare a dedicated evaluation")
        return
    if parsed.rollout_seed is None:
        raise PermissionError("control can only prepare a dedicated evaluation")
    expected = candidate_work(EvaluationRollout.from_json(parsed.rollout_seed))
    if (item_id, scenario, serial, canonical) != (
        expected.id,
        expected.scenario,
        expected.serial_key,
        expected.payload,
    ):
        raise ValueError("the serving request does not match the evaluation")


def shared_request_key(kind: str, scenario: str, parsed: Message) -> str | None:
    """The ordering key that a repeat of the same request shares, or None for a request without one.

    Input: the item ``kind``, the ``scenario`` and the parsed payload. Output: the key of a scenario delete, of the
    inference ownership, of an artifact copy or of a data sync. A repeat of such a request wakes the existing pending
    work, even with a new HTTP key. It raises nothing.
    """
    if isinstance(parsed, ArtifactCopyRequest):
        return artifact_copy_key(scenario, parsed.artifact_ids)
    if isinstance(parsed, DataSyncRequest):
        return data_sync_key(scenario, parsed.owner)
    return {DELETE_KIND: cleanup_key(scenario), INFERENCE_OWNER_QUEUE: INFERENCE_OWNER_QUEUE}.get(kind)


def appended_item_id(kind: str, parsed: Message, item_id: str | None, id_field: str) -> str:
    """The ID of an item that a submission appends.

    Input: the item ``kind``, the parsed payload, the requested ``item_id`` or None, and the queue's ID field.
    Output: for an evaluation rollout or a task template, the ID that its evaluation, task and repeat give; else
    ``item_id``, or a new random hex ID when it is None. Failures: ``ValueError`` when a template is not the first
    rollout of its task, when ``item_id`` differs from the rollout's ID, or when the ID is not a path identifier of
    at most 1024 characters.
    """
    if isinstance(parsed, EvaluationRollout):
        if kind == TASK_TEMPLATE_KIND and parsed.repeat != 0:
            raise ValueError("a template uses the first rollout of its task")
        expected_id = (
            template_item_id(parsed.evaluation_id, parsed.task_index)
            if kind == TASK_TEMPLATE_KIND
            else parsed.item_id()
        )
        if item_id is not None and item_id != expected_id:
            raise ValueError("rollout_id does not match the evaluation, task and repeat")
        item_id = expected_id
    if item_id is None:
        item_id = uuid.uuid4().hex
    check_path_identifier(item_id, id_field)
    if len(item_id) > 1024:
        raise ValueError(f"{id_field} exceeds the identifier limit")
    return item_id


def submit_task(
    queue: WorkQueue, name: str, role: str, body: dict[str, JsonValue]
) -> tuple[int, dict[str, JsonValue]]:
    """Resolve one business request to its registered typed message and durable identity.

    The collection selects the message family. Selectors shared with the input (a job's
    backend or a rollout's scenario) have a single value on the wire. The caller cannot
    supply a second envelope to override these values.

    Input: the queue, the queue ``name``, the caller's ``role`` and the request body. The steps are: resolve the
    kind and scenario, check the role, parse the payload (``submitted_payload``), check the queue policy and the
    ordering key, then request shared work (``shared_request_key``) or append a new item (``appended_item_id``).
    Output: 200 and the task for shared work or an existing item, 202 and the task for a new item.

    Failures: ``PermissionError`` for a role that may not submit the kind; ``ValueError`` for an invalid body;
    ``WorkConflictError`` when the ID already names a different request.
    """
    resource = RESOURCES[name]
    operation = (
        read_text(body, resource.selector)
        if resource.prefix or (len(resource.operations) > 1 and (resource.selector in body or not resource.default))
        else resource.default or next(iter(resource.operations))
    )
    kind = resource.kind(operation)
    scope = "owner" if kind in OWNER_SCOPED_KINDS else "scenario"
    scenario = require_text(body.get(scope), scope)
    if max(len(kind), len(scenario)) > 1024:
        raise ValueError("scenario and kind must fit the identifier limit")
    if name == SERVING_QUEUE and (role, kind) not in {
        ("inference", STOP_SERVING_KIND),
        ("evaluation", SERVE_ARTIFACT_KIND),
        ("control", SERVE_ARTIFACT_KIND),
    }:
        raise PermissionError("serving requests require their publication operation")
    contract = CONTRACTS[name].work_kind(kind)
    parsed, canonical = submitted_payload(name, kind, scenario, contract, body)
    attempts = queue.attempts_allowed(name)
    if read_int(body, "max_attempts", minimum=1, default=attempts) != attempts:
        raise ValueError("max_attempts must match the deployment's queue policy")
    available = optional_time(body.get("available_at"), "available_at")
    serial = read_optional_text(body, "ordering_key")
    if serial is not None:
        check_path_identifier(serial, "ordering_key")
        if len(serial) > 1024:
            raise ValueError("ordering_key exceeds the identifier limit")
    item_id = read_text(body, resource.id_field) if resource.id_field in body else None
    if name == INFERENCE_OWNER_QUEUE and (scenario != "inference" or item_id is not None):
        raise ValueError("inference ownership is a single deployment-wide resource")
    if isinstance(parsed, ServeArtifactRequest):
        check_serving_preparation(parsed, role, item_id, scenario, serial, canonical)
    shared_key = shared_request_key(kind, scenario, parsed) if item_id is None else None
    if shared_key is not None:
        if serial is not None and serial != shared_key:
            raise ValueError("the ordering key does not identify this resource")
        check_path_identifier(shared_key, "ordering_key")
        item = queue.request(name, scenario, kind, shared_key, canonical, available_at=available)
        return 200, task_response(item, max_attempts=attempts)
    item_id = appended_item_id(kind, parsed, item_id, resource.id_field)
    existing = queue.read(name, item_id)
    if existing is not None and (existing.scenario, existing.serial_key, existing.kind, existing.submission_mode) != (
        scenario,
        serial,
        kind,
        "append",
    ):
        raise WorkConflictError(f"{resource.id_field} already identifies a different request")
    item = queue.append(
        contract.new_work(name, item_id, scenario, kind, parsed, serial_key=serial, available_at=available)
    )
    return (202 if existing is None else 200), task_response(item, max_attempts=attempts)


def resource_result(item: WorkItem) -> dict[str, JsonValue]:
    """A small result view independent of potentially large inputs and progress history."""
    return {
        RESOURCES[item.queue].id_field: item.id,
        "scenario": item.scenario,
        "status": item.state,
        "revision": item.changed_sequence,
        "result": None if item.result is None else dict(item.result),
        "error": item.error,
    }


def evaluation_results(queue: SQLWorkQueue, evaluation_id: str, query: Mapping[str, str]) -> dict[str, JsonValue]:
    """Page rollouts of one scenario's evaluation, excluding template preparation."""
    scenario = require_text(query.get("scenario"), "scenario")
    limit = int(query.get("limit", "100"))
    cursor = int(query.get("after_sequence", "0"))
    if cursor < 0 or not 1 <= limit <= 200:
        raise ValueError("after_sequence must be nonnegative and limit must be 1 to 200")
    prefix = rollout_item_id(evaluation_id, 0, 0).rsplit(":", 2)[0] + ":"
    results: list[JsonValue] = []
    # A longer evaluation ID may contain this ID and a colon. Verify each decoded rollout.
    while True:
        page = queue.items(
            EVALUATIONS_QUEUE,
            scenario=scenario,
            kind=EVALUATION_ROLLOUT_KIND,
            id_prefix=prefix,
            after_sequence=cursor,
            limit=limit + 1,
        )
        for item in page:
            rollout = rollout_of(item)
            if rollout.evaluation_id == evaluation_id:
                if len(results) == limit:
                    return {
                        "evaluation_id": evaluation_id,
                        "scenario": scenario,
                        "items": results,
                        "next_sequence": cursor,
                        "has_more": True,
                    }
                results.append({**resource_result(item), "task_index": rollout.task_index, "repeat": rollout.repeat})
            cursor = item.created_sequence
        if len(page) <= limit:
            return {
                "evaluation_id": evaluation_id,
                "scenario": scenario,
                "items": results,
                "next_sequence": cursor,
                "has_more": False,
            }


def task_list(queue: WorkQueue, items: Sequence[WorkItem]) -> dict[str, JsonValue]:
    return {"items": [task_response(item, max_attempts=queue.attempts_allowed(item.queue)) for item in items]}


def read_tasks(queue: SQLWorkQueue, name: str, action: str, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Preserve creation order, repeated batch IDs, and the SQL queue's change sequence."""
    operation = read_optional_text(body, "operation")
    kind = RESOURCES[name].kind(operation) if operation is not None else None
    payload = read_bool(body, "payload", True)
    if action == "counts":
        check_fields(body, "scenario", "operation")
        return {"counts": dict(queue.counts(name, scenario=read_text(body, "scenario"), kind=kind))}
    if action == "backlog":
        check_fields(body, "operations")
        kinds = [RESOURCES[name].kind(entry) for entry in read_texts(body, "operations")] if body else None
        backlog = queue.backlog(name, kinds=kinds)
        return {
            "ready": backlog.ready,
            "waiting": backlog.waiting,
            "held": backlog.held,
            "oldest_ready_age_seconds": backlog.oldest_ready_age_seconds,
        }
    if action == "prefix-state-counts":
        check_fields(body, "scenario", "operation", "id_prefix", "marker")
        counts = queue.prefix_state_counts(
            name,
            scenario=read_text(body, "scenario"),
            kind=RESOURCES[name].kind(read_text(body, "operation")),
            id_prefix=read_text(body, "id_prefix"),
            marker=read_text(body, "marker"),
        )
        return {"counts": {state: list(count) for state, count in counts.items()}}
    if action == "changes":
        check_fields(body, "after_sequence", "limit", "payload")
        limit = read_int(body, "limit", minimum=1, default=1000)
        if limit > 1000:
            raise ValueError("at most 1000 changes per page")
        items = queue.read_changes(name, read_int(body, "after_sequence"), limit=limit + 1, payload=payload)
        return {**task_list(queue, items[:limit]), "has_more": len(items) > limit}
    if action == "read-batch":
        check_fields(body, "ids", "payload")
        ids = read_texts(body, "ids")
        if len(ids) > 200:
            raise ValueError("at most 200 IDs per batch")
        items = queue.read_items(name, ids, payload=payload)
    elif action == "page":
        check_fields(body, "scenario", "state", "before_sequence", "limit", "operation")
        items = queue.page(
            name,
            scenario=read_text(body, "scenario"),
            state=read_optional_text(body, "state"),
            before_sequence=read_optional_int(body, "before_sequence", minimum=1),
            limit=read_int(body, "limit", minimum=1, default=50),
            kind=kind,
        )
    else:
        check_fields(body, "scenario", "operation", "id_prefix", "states", "payload", "after_sequence", "limit")
        limit = read_int(body, "limit", minimum=1, default=200)
        if limit > 200:
            raise ValueError("at most 200 tasks per search page")
        states = None if "states" not in body or body["states"] is None else check_states(read_texts(body, "states"))
        items = queue.items(
            name,
            scenario=read_optional_text(body, "scenario"),
            kind=kind,
            id_prefix=read_optional_text(body, "id_prefix"),
            states=states,
            payload=payload,
            after_sequence=read_int(body, "after_sequence", default=0),
            limit=limit + 1,
        )
        return {**task_list(queue, items[:limit]), "has_more": len(items) > limit}
    return task_list(queue, items)


def producer_operation(
    queue: WorkQueue, name: str, item_id: str, action: str, role: str, body: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Apply a producer change to the observed allocation. Cancellation tolerates intervening progress."""
    item = queue.read(name, item_id)
    if item is None:
        raise TaskNotFoundError
    if name == SERVING_QUEUE and (
        item.kind != SERVE_ARTIFACT_KIND or (role == "control") != item.id.startswith(PREPARATION_PREFIX)
    ):
        raise PermissionError("only the producer of a candidate can cancel or retry it")
    if read_text(body, "incarnation") != task_incarnation(item):
        raise WorkConflictError("task incarnation changed")
    expected_revision = read_int(body, "expected_revision", minimum=1)
    if action != "cancel" and expected_revision != item.changed_sequence:
        raise RevisionConflictError("resource revision changed")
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
            RECOVERY,
            AGENT_CALLS_METADATA,
            STORED_CONTENT_KEY,
            RECORD_UPLOADS_KEY,
            FAILED_METRICS_KEY,
            "progress",
        }
        if name == EVALUATIONS_QUEUE:
            if role == "evaluation":
                allowed = {AGENT_CALLS_METADATA}
            else:
                allowed.add(DEFERRED_ATTEMPTS)
        if key not in allowed:
            raise ValueError("unrecognized producer annotation")
        if key == DEFERRED_ATTEMPTS:
            read_int(updates, key)
        elif key == AGENT_CALLS_METADATA:
            counts = read_object(updates, key)
            for attempt in counts:
                if not attempt.isdecimal() or not 1 <= int(attempt) <= item.attempt_count:
                    raise ValueError("agent call counts must refer to an existing attempt")
                read_int(counts, attempt)
        elif name == JOBS_QUEUE:
            JobMetadata.of(replace(item, metadata=updates))
        else:
            checked_metadata(CONTRACTS[name], item, updates, allow_control_keys=(role == "control"))
        changed = queue.write_metadata(name, item_id, key, value)
    else:
        metadata = read_object(body, "metadata", {})
        checked_metadata(CONTRACTS[name], item, metadata, allow_control_keys=(role == "control"))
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
    by_path = {resource.path: name for name, resource in RESOURCES.items()}
    if keep.keys() - by_path.keys():
        raise ValueError("unknown retention resource")
    return {
        "count": queue.maintenance.delete_final(
            finished_before=parse_time(body.get("finished_before"), "finished_before"),
            keep={by_path[path]: read_texts(keep, path) for path in keep},
        )
    }


def drop_task_payload(queue: WorkQueue, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Drop the payload of the final item that ``resource``, a collection path, and ``id`` name; ``count`` is 1 when it
    changed (``WorkMaintenance.drop_payload``)."""
    check_fields(body, "resource", "id")
    path = read_text(body, "resource")
    names = [name for name, resource in RESOURCES.items() if resource.path == path]
    if not names:
        raise ValueError("unknown resource")
    return {"count": int(queue.maintenance.drop_payload(names[0], read_text(body, "id")))}
