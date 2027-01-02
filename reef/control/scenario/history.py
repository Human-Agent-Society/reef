"""Read retained records and persisted commit metadata without interpreting learning outcomes."""

from __future__ import annotations

from itertools import islice
from typing import Any

from reef.control.scenario.scenario import Scenario
from reef.core.trajectory.index import declared_parent
from reef.protocol.records import RequestType
from reef.storage.scenario.records import StoredRecord


def record_metadata(stored: StoredRecord) -> dict[str, Any]:
    """The summary of a stored record in the record listing and detail: its sequence, ID, type, time, references,
    artifact and score, and, for a call, its ``tags`` and ``parent``: the ``metadata.tags`` and ``metadata.parent``
    of its payload, which the ``x-reef-tag-*`` and ``x-reef-parent`` headers set and the trajectory index reads
    (``declared_parent``). A report, and a call without them, has an empty object and null."""
    item = stored.item
    call = item.request_type is RequestType.INFERENCE
    metadata = item.payload.get("metadata") if call else None
    tags = metadata.get("tags") if isinstance(metadata, dict) else None
    return {
        "sequence": stored.sequence,
        "agent_record_id": item.agent_record_id,
        "request_type": item.request_type.value,
        "created_at": item.created_at,
        "references": list(item.references),
        "artifact_id": item.artifact_id,
        "score": item.payload.get("score"),
        "tags": dict(tags) if isinstance(tags, dict) else {},
        "parent": declared_parent(item.payload) if call else None,
    }


def read_records(
    scenario: Scenario, *, after_sequence: int, limit: int, request_type: RequestType | None = None
) -> dict[str, Any]:
    if after_sequence < 0 or not 1 <= limit <= 100:
        raise ValueError("after_sequence must be non-negative and limit must be between 1 and 100")
    retained = scenario.records.audit_page(
        scenario.name, after_sequence=after_sequence, limit=limit + 1, request_type=request_type
    )
    page = retained[:limit]
    return {
        "scenario": scenario.name,
        "records": [record_metadata(stored) for stored in page],
        "next_after_sequence": page[-1].sequence if len(retained) > limit else None,
    }


def record_detail(stored: StoredRecord) -> dict[str, Any]:
    """The summary of a stored record with its ``payload``, as the record detail gives it."""
    return {**record_metadata(stored), "payload": stored.item.payload}


def read_record(scenario: Scenario, record_id: str) -> dict[str, Any] | None:
    stored = scenario.records.read_for_audit(scenario.name, record_id)
    return None if stored is None else record_detail(stored)


def read_commits(
    scenario: Scenario, *, after_commit_number: int, limit: int, record_ids: tuple[str, ...]
) -> dict[str, Any]:
    """Filter committed consumed_ids by exact record IDs; preserve their stored meaning."""
    if after_commit_number < 0 or not 1 <= limit <= 100:
        raise ValueError("after_commit_number must be non-negative and limit must be between 1 and 100")
    if len(record_ids) > 100 or any(not value or len(value) > 256 for value in record_ids):
        raise ValueError("at most 100 non-empty record_id values of at most 256 characters are accepted")
    requested = frozenset(record_ids)
    commits = scenario.store.history() if scenario.store.durable else ()
    components = tuple(scenario.artifact_status())
    queries = scenario.snapshot_queries
    matches = tuple(
        islice(
            (
                commit
                for commit in commits
                if commit.commit_number > after_commit_number
                and (not requested or not requested.isdisjoint(commit.consumed_ids))
            ),
            limit + 1,
        )
    )
    return {
        "scenario": scenario.name,
        "commits": [
            {
                "commit_number": commit.commit_number,
                "operation": commit.operation,
                "operation_verified": commit.operation_verified,
                "recorded_at": commit.recorded_at,
                "components": commit.artifact_ids
                or queries.bound_artifact_ids(commit.snapshot.revision, components, scenario.commit_number),
                "component": commit.component,
                "activated": commit.activated,
                "consumed_ids": sorted(commit.consumed_ids),
                "metrics": commit.metrics,
            }
            for commit in matches[:limit]
        ],
        "next_after_commit_number": matches[limit - 1].commit_number if len(matches) > limit else None,
    }
