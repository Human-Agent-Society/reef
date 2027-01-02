"""Serving-domain queue operations in Data's existing idempotent SQL transaction.

Submission, withdrawal, publication, cleanup and recovery reuse SQLServedModels.
They never split a route change from its corresponding work-item change.
"""

from __future__ import annotations

import time

from reef.core.http.data import closed_fields, object_value, task_response
from reef.core.messages import read_bool, read_int, read_number, read_object, read_text
from reef.core.serving import ServedArtifact
from reef.core.work.inference import INFERENCE_OWNER_QUEUE, SERVING_QUEUE, ScheduledStop, ServePayload
from reef.core.work.queue import WorkItem
from reef.data.wire import verify_claim
from reef.protocol.base import JsonValue
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import SERVED_SEQUENCE
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


def serving_owner(queue: SQLWorkQueue, value: object, secret: str) -> WorkItem:
    """Read and authenticate the exact current inference-owner assignment."""
    body = object_value(value, "owner")
    closed_fields(body, {"owner_id", "claim"})
    owner = queue.read(INFERENCE_OWNER_QUEUE, read_text(body, "owner_id"))
    if owner is None:
        raise WorkLeaseLostError("inference owner no longer exists")
    verify_claim(owner, body["claim"], secret)
    if owner.kind != INFERENCE_OWNER_QUEUE:
        raise WorkLeaseLostError("invalid inference owner kind")
    return owner


def serving_operation(
    queue: SQLWorkQueue, action: str, body: dict[str, JsonValue], secret: str
) -> dict[str, JsonValue]:
    """Apply one authorized serving operation on the caller's transaction-bound queue.

    Only current-request is read-only. Request requires a live Control lease;
    inference mutations require signed task and owner claims. Server time governs
    every lease. The HTTP wrapper commits the result receipt with the mutation.
    """
    lease = SQLControlLease(queue.database)
    served = SQLServedModels(queue, lease)
    if action == "current-request":
        closed_fields(body, {"scenario"})
        item = served.current_request(read_text(body, "scenario"))
        return {
            "current": (
                None if item is None else task_response(item, max_attempts=queue.attempts_allowed(SERVING_QUEUE))
            )
        }
    if action == "request":
        closed_fields(
            body,
            {"scenario", "configuration", "control_lease_number"},
            {"stop_delay_seconds", "retry_failed", "automatic_retries"},
        )
        payload_json = read_object(body, "configuration")
        payload = ServePayload.from_json(payload_json)
        if payload.to_json() != payload_json:
            raise ValueError("serving configuration must use its canonical format")
        number = read_int(body, "control_lease_number", minimum=1)
        # Existing serving writes lock WORK, then SERVED, then the Control lease.
        # Lock SERVED before checking expiry to keep that ordering on PostgreSQL.
        with queue.database.write(SERVED_SEQUENCE) as (connection, _counter):
            current = lease.held(connection)
            if current is None or current.number != number or current.expires_at <= time.time():
                raise ControlLeaseConflictError("serving request requires the current live Control lease")
            item = served.request(
                read_text(body, "scenario"),
                payload,
                control_lease_number=number,
                stop_delay_seconds=read_number(body, "stop_delay_seconds", 0.0),
                retry_failed=read_bool(body, "retry_failed", False),
                automatic_retries=read_int(body, "automatic_retries", default=0),
            )
        return task_response(item, max_attempts=queue.attempts_allowed(SERVING_QUEUE))
    if action == "recover":
        closed_fields(body, {"owner", "retained_routes", "stop_delay_seconds"})
        owner = serving_owner(queue, body["owner"], secret)
        kept = body["retained_routes"]
        if not isinstance(kept, list):
            raise ValueError("retained_routes must be a list of served artifacts")
        kept_models = {ServedArtifact.from_json(entry) for entry in kept}
        if owner.worker_id is None:
            raise WorkLeaseLostError("inference owner has no worker")
        served.recover_completed(
            owner, owner.worker_id, kept=kept_models, stop_delay_seconds=read_number(body, "stop_delay_seconds")
        )
        return {"recovered": True}
    common = {"serving_request_id", "claim", "owner"}
    if action == "publish":
        closed_fields(body, common | {"routes", "configuration", "stop_delay_seconds"}, {"route_ended"})
    elif action == "complete-stop":
        closed_fields(body, common | {"stop"})
    else:
        raise ValueError("unknown serving operation")
    item = queue.read(SERVING_QUEUE, read_text(body, "serving_request_id"))
    if item is None:
        raise WorkLeaseLostError("serving task no longer exists")
    verify_claim(item, body["claim"], secret)
    owner = serving_owner(queue, body["owner"], secret)
    if item.worker_id is None or item.worker_id != owner.worker_id:
        raise WorkLeaseLostError("serving task and inference owner belong to different workers")
    worker_id = item.worker_id
    if action == "publish":
        models = {name: ServedArtifact.from_json(value) for name, value in read_object(body, "routes").items()}
        item = served.complete_request(
            item,
            worker_id,
            models,
            owner=owner,
            serving_config=read_object(body, "configuration"),
            stop_delay_seconds=read_number(body, "stop_delay_seconds"),
            route_ended=read_bool(body, "route_ended", False),
        )
    else:
        stop_json = read_object(body, "stop")
        stop = ScheduledStop.from_json(stop_json)
        if stop.to_json() != stop_json or ScheduledStop.from_json(item.payload) != stop:
            raise ValueError("stop must match this task's exact scheduled stop")
        item = served.complete_stop(item, worker_id, stop, owner=owner)
    return task_response(item, max_attempts=queue.attempts_allowed(SERVING_QUEUE))
