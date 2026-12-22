"""Data-owned record persistence and audit reads for authenticated internal REST routes."""

from __future__ import annotations

from reef.control import ingest
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.history import read_record, read_records
from reef.control.scenario.scenario import Scenario
from reef.core.errors import ScenarioNotFoundError
from reef.core.http.data import closed_fields, integer_value, object_value
from reef.core.http.records import record_from_json
from reef.core.messages import read_text
from reef.protocol.base import JsonValue, require_text
from reef.protocol.records import AgentRecord, RequestType


def record_scenario(dispatcher: Dispatcher, scenario: str) -> Scenario:
    """Resolve an existing scenario under its caller-held lock, rejecting a cached but deleted instance."""
    if dispatcher.lifecycle.registry.was_deleted(scenario):
        raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
    return dispatcher.lifecycle.registry.require(scenario)


def record_operation(dispatcher: Dispatcher, action: str, body: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
    """Execute one validated record operation without running Control's scheduling work.

    Writes require an existing scenario, use its storage generation fence, and deduplicate by record ID and
    content. A batch validates before its atomic append. Reads return retained audit-visible records only.
    """
    if action in ("append", "append-batch"):
        items: tuple[AgentRecord, ...]
        if action == "append":
            closed_fields(body, {"record"})
            items = (record_from_json(body["record"]),)
        else:
            closed_fields(body, {"records"})
            records = body["records"]
            if not isinstance(records, list) or not 1 <= len(records) <= 1000:
                raise ValueError("records must be an array containing 1 to 1000 records")
            items = tuple(record_from_json(record) for record in records)
        scenario = items[0].scenario
        if any(item.scenario != scenario for item in items):
            raise ValueError("a record batch must contain records from one scenario")
        dispatcher.records.check_record_images(items)
        with dispatcher.lifecycle.registry.lock_for(scenario):
            current = record_scenario(dispatcher, scenario)
            if action == "append":
                stored, inserted = ingest.append_record(current, items[0])
                return {"record": object_value(stored.to_json(), "record"), "inserted": inserted}
            stored_many, inserted = ingest.append_records(current, items)
            return {"records": [object_value(item.to_json(), "record") for item in stored_many], "inserted": inserted}
    if action == "read":
        closed_fields(body, {"scenario", "record_id"})
        scenario = require_text(body["scenario"], "scenario")
        record_id = read_text(body, "record_id")
        with dispatcher.lifecycle.registry.lock_for(scenario):
            detail = read_record(record_scenario(dispatcher, scenario), record_id)
        return None if detail is None else {"record": object_value(detail, "record detail")}
    if action == "list":
        closed_fields(body, {"scenario"}, {"after_sequence", "limit", "request_type"})
        scenario = require_text(body["scenario"], "scenario")
        after = integer_value(body.get("after_sequence", 0), "after_sequence")
        limit = integer_value(body.get("limit", 50), "limit", minimum=1)
        request_type = body.get("request_type")
        selected_type = None if request_type is None else RequestType(require_text(request_type, "request_type"))
        with dispatcher.lifecycle.registry.lock_for(scenario):
            page = object_value(
                read_records(
                    record_scenario(dispatcher, scenario),
                    after_sequence=after,
                    limit=limit,
                    request_type=selected_type,
                ),
                "record page",
            )
        records = page["records"]
        if not isinstance(records, list):
            raise ValueError("record page records must be an array")
        page["resume_after_sequence"] = after if not records else object_value(records[-1], "record")["sequence"]
        return page
    raise ValueError(f"unknown record operation {action!r}")
