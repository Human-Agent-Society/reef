"""The JSON forms the generator and its client exchange: tasks, oracle results and rollouts.

``task_document`` is also the document of a Harbor task's digest. It reads plain fields, so a client needs no Harbor
loader.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from reef.core.http.routes import Route, check_routes
from reef.core.records_types import stored_record_artifact_id
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples.generator import (
    DesignerRequest,
    OracleResult,
    RolloutTurn,
    TaskGenerationRequest,
    TaskRollout,
)

#: In ``HarborTask.document()``, a binary file is ``{BINARY_FILE_KEY: <its bytes, base64 encoded>}``.
BINARY_FILE_KEY = "base64"


def task_document(
    name: str,
    files: Mapping[str, str | bytes],
    config: Mapping[str, object],
    metadata: Mapping[str, object],
    source_agent_record_ids: tuple[str, ...],
) -> dict[str, object]:
    """Encode the fields used by the generator and task digest, including tagged binary files."""
    return {
        "name": name,
        "files": {
            path: content if isinstance(content, str) else {BINARY_FILE_KEY: base64.b64encode(content).decode()}
            for path, content in files.items()
        },
        "config": dict(config),
        "metadata": dict(metadata),
        "source_agent_record_ids": list(source_agent_record_ids),
    }


HEALTH = Route("GET", "/healthz")
PROPOSE = Route("POST", "/proposals")
REPORT = Route("POST", "/proposals/{record_id}/report")
WRITE = Route("POST", "/tasks")
DELETE = Route("DELETE", "/tasks/{name}")
CHECK = Route("POST", "/checks")
ROLLOUTS = Route("POST", "/rollouts")
JOB = Route("GET", "/jobs/{job_id}")
ROUTES = (HEALTH, PROPOSE, REPORT, WRITE, DELETE, CHECK, ROLLOUTS, JOB)
check_routes(ROUTES)


class WireError(ReefError, ValueError):
    """A document that does not hold what the message needs."""


def checked_object(document: object, label: str) -> dict[str, object]:
    if not isinstance(document, Mapping):
        raise WireError(f"{label} must be a JSON object")
    return {str(key): value for key, value in document.items()}


def checked_string(document: Mapping[str, object], key: str, *, label: str) -> str:
    value = document.get(key)
    if not isinstance(value, str) or not value:
        raise WireError(f"{label} needs a non-empty string {key!r}")
    return value


def checked_string_list(document: Mapping[str, object], key: str, *, label: str) -> list[str]:
    value = document.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise WireError(f"{label}: {key!r} must be a list of strings")
    return [str(item) for item in value]


def checked_text_files(document: Mapping[str, object], key: str, *, label: str) -> dict[str, str]:
    value = document.get(key, {})
    if not isinstance(value, Mapping) or any(
        not isinstance(name, str) or not isinstance(text, str) for name, text in value.items()
    ):
        raise WireError(f"{label}: {key!r} must map file names to text")
    return {str(name): text for name, text in value.items()}


def checked_task_files(document: Mapping[str, object], key: str, *, label: str) -> dict[str, str | bytes]:
    """The files of one task directory from their JSON form in :meth:`HarborTask.document`: a text file is its
    string, a binary file is ``{BINARY_FILE_KEY: <its bytes, base64 encoded>}``."""
    value = document.get(key, {})
    if not isinstance(value, Mapping):
        raise WireError(f"{label}: {key!r} must map file names to their content")
    files: dict[str, str | bytes] = {}
    for name, content in value.items():
        if isinstance(content, str):
            files[str(name)] = content
        elif isinstance(content, Mapping) and content.keys() == {BINARY_FILE_KEY}:
            try:
                files[str(name)] = base64.b64decode(content[BINARY_FILE_KEY], validate=True)
            except (TypeError, ValueError) as exc:
                raise WireError(f"{label}: {key}/{name} holds no valid base64 bytes") from exc
        else:
            raise WireError(f"{label}: {key}/{name} must be text or {{{BINARY_FILE_KEY!r}: <base64 bytes>}}")
    return files


def designer_request_document(request: DesignerRequest) -> dict[str, object]:
    """Serialize designer inputs without exposing caller-local filesystem paths."""
    if request.inputs.assets:
        raise WireError("local assets must be read by HttpGenerator before serialization")
    return {
        "target": request.inputs.description,
        "skill": request.skill,
        "difficulty": request.difficulty,
        "turn_limit": request.turn_limit,
        "grounding": request.grounding,
        "experience_text": request.experience_text,
        "source_records": [record.to_json() for record in request.inputs.source_records],
        "asset_files": dict(request.inputs.asset_files),
    }


def source_records_from_document(fields: Mapping[str, object], *, scenario: str) -> tuple[AgentRecord, ...]:
    """Read complete source records and reject sources from another scenario."""
    sources = fields.get("source_records", [])
    if not isinstance(sources, list):
        raise WireError("source_records must be a list of record objects")
    records: list[AgentRecord] = []
    for source in sources:
        record = checked_object(source, "a source record")
        if checked_string(record, "scenario", label="a source record") != scenario:
            raise WireError("source records must belong to the proposal's scenario")
        created_at = record.get("created_at")
        if isinstance(created_at, bool) or not isinstance(created_at, (int, float)) or not math.isfinite(created_at):
            raise WireError("a source record's created_at must be a finite number")
        payload = checked_object(record.get("payload"), "a source record's payload")
        records.append(
            AgentRecord(
                agent_record_id=checked_string(record, "agent_record_id", label="a source record"),
                scenario=scenario,
                request_type=RequestType(checked_string(record, "request_type", label="a source record")),
                payload=payload,
                created_at=float(created_at),
                references=tuple(checked_string_list(record, "references", label="a source record")),
                artifact_id=stored_record_artifact_id(record, payload),
            )
        )
    return tuple(records)


class TaskFields(TypedDict):
    """Decoded task constructor arguments. Harbor checks their contents before accepting a task."""

    name: str
    files: dict[str, str | bytes]
    config: dict[str, object]
    metadata: dict[str, object]
    source_agent_record_ids: tuple[str, ...]


def task_fields(document: object) -> TaskFields:
    """Decode the task fields independently of the installed Harbor loader."""
    fields = checked_object(document, "a task")
    metadata = fields.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise WireError("a task's metadata must be an object")
    sources = fields.get("source_agent_record_ids", [])
    if not isinstance(sources, list) or any(not isinstance(item, str) for item in sources):
        raise WireError("a task's source_agent_record_ids must be a list of strings")
    return TaskFields(
        name=checked_string(fields, "name", label="a task"),
        files=checked_task_files(fields, "files", label="a task"),
        config=checked_object(fields.get("config", {}), "a task's config"),
        metadata={str(key): value for key, value in metadata.items()},
        source_agent_record_ids=tuple(sources),
    )


def oracle_document(result: OracleResult) -> dict[str, object]:
    return {
        "is_solvable": result.is_solvable,
        "reason": result.reason,
        "oracle_reward": result.oracle_reward,
        "nop_reward": result.nop_reward,
    }


def oracle_from_document(document: object) -> OracleResult:
    fields = checked_object(document, "an oracle result")
    is_solvable = fields.get("is_solvable")
    reason = fields.get("reason", "")
    if not isinstance(is_solvable, bool) or not isinstance(reason, str):
        raise WireError("an oracle result needs a boolean is_solvable and a text reason")
    return OracleResult(
        is_solvable=is_solvable,
        reason=reason,
        oracle_reward=checked_optional_number(fields.get("oracle_reward"), "oracle_reward"),
        nop_reward=checked_optional_number(fields.get("nop_reward"), "nop_reward"),
    )


def checked_optional_number(value: object, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WireError(f"{label} must be a number or null")
    return float(value)


def checked_reward_map(value: Mapping[object, object], label: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, reward in value.items():
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise WireError(f"{label} must map names to numbers")
        result[str(name)] = float(reward)
    return result


def rollout_document(rollout: TaskRollout) -> dict[str, object]:
    """One rollout as JSON: what the verifier said and what reached Reef. It has ``extra_instructions`` only when
    the rollout added text after the task's instruction."""
    document: dict[str, object] = {
        "task_path": str(rollout.task_path),
        "name": rollout.name,
        "rollout_id": rollout.rollout_id,
        "reward": rollout.reward,
        "rewards": dict(rollout.rewards),
        "error": rollout.error,
        "receipts": list(rollout.receipts),
        "failed_calls": rollout.failed_calls,
        "aborted_calls": rollout.aborted_calls,
        "report_agent_record_ids": list(rollout.report_agent_record_ids),
        "trial_uri": rollout.trial_uri,
        "turns": [{"request": dict(turn.request), "response": dict(turn.response)} for turn in rollout.turns],
    }
    if rollout.extra_instructions:
        document["extra_instructions"] = list(rollout.extra_instructions)
    return document


def rollout_from_document(document: object) -> TaskRollout:
    fields = checked_object(document, "a rollout")
    rewards = fields.get("rewards", {})
    if not isinstance(rewards, Mapping):
        raise WireError("a rollout's rewards must be an object")
    receipts = checked_string_list(fields, "receipts", label="a rollout")
    reports = checked_string_list(fields, "report_agent_record_ids", label="a rollout")
    failed_calls = fields.get("failed_calls", 0)
    if isinstance(failed_calls, bool) or not isinstance(failed_calls, int):
        raise WireError("a rollout's failed_calls must be an integer")
    aborted_calls = fields.get("aborted_calls", 0)
    if isinstance(aborted_calls, bool) or not isinstance(aborted_calls, int) or aborted_calls < 0:
        raise WireError("a rollout's aborted_calls must be an integer of at least 0")
    extra_instructions = checked_string_list(fields, "extra_instructions", label="a rollout")
    if not all(extra_instructions):
        raise WireError("a rollout's extra_instructions must be non-empty strings")
    trial_uri = fields.get("trial_uri")
    error = fields.get("error", "")
    if (trial_uri is not None and not isinstance(trial_uri, str)) or not isinstance(error, str):
        raise WireError("a rollout's trial_uri and error must be text")
    turns = fields.get("turns", [])
    if not isinstance(turns, list) or any(
        not isinstance(turn, Mapping)
        or not isinstance(turn.get("request"), Mapping)
        or not isinstance(turn.get("response"), Mapping)
        for turn in turns
    ):
        raise WireError("a rollout's turns must be objects with a request and a response")
    return TaskRollout(
        task_path=Path(checked_string(fields, "task_path", label="a rollout")),
        name=checked_string(fields, "name", label="a rollout"),
        rollout_id=checked_string(fields, "rollout_id", label="a rollout"),
        reward=checked_optional_number(fields.get("reward"), "reward"),
        rewards=checked_reward_map(rewards, "a rollout's rewards"),
        error=error,
        receipts=tuple(receipts),
        failed_calls=failed_calls,
        report_agent_record_ids=tuple(reports),
        trial_uri=trial_uri,
        turns=tuple(RolloutTurn(turn["request"], turn["response"]) for turn in turns),
        aborted_calls=aborted_calls,
        extra_instructions=tuple(extra_instructions),
    )


def checked_tags(value: object) -> dict[str, str]:
    if value is None:
        return {}
    tags = checked_object(value, "tags")
    if any(not isinstance(item, str) for item in tags.values()):
        raise WireError("tags must map names to strings")
    return {name: str(item) for name, item in tags.items()}


def checked_count(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise WireError(f"{label} must be an integer of at least {minimum}")
    return value


def designer_request(body: Mapping[str, object]) -> tuple[str, DesignerRequest]:
    """Decode one proposal and reject records outside its scenario."""
    fields = checked_object(body.get("request"), "request")
    scenario = checked_string(body, "scenario", label="a proposal")
    skill = fields.get("skill")
    grounding = fields.get("grounding")
    request = DesignerRequest(
        inputs=TaskGenerationRequest(
            source_records=source_records_from_document(fields, scenario=scenario),
            description=checked_string(fields, "target", label="request"),
            asset_files=checked_text_files(fields, "asset_files", label="request"),
        ),
        skill=skill if isinstance(skill, str) else None,
        difficulty=str(fields.get("difficulty", "medium")),
        turn_limit=checked_count(fields.get("turn_limit", DesignerRequest.turn_limit), "turn_limit", minimum=2),
        grounding=grounding if isinstance(grounding, str) else None,
        experience_text=str(fields.get("experience_text", "")),
    )
    return scenario, request


def report_fields(body: Mapping[str, object]) -> tuple[str, float, dict[str, object]]:
    """Read the score and metadata for one proposal receipt."""
    scenario = checked_string(body, "scenario", label="a report")
    score = body.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise WireError("score must be a number")
    metadata = checked_object(body.get("metadata", {}), "metadata")
    return scenario, score, metadata


def job_document(
    job_id: str, kind: str, state: str, result: dict[str, object] | None, error: str
) -> dict[str, object]:
    """Return the poll response while a job runs and after completion."""
    return {"id": job_id, "kind": kind, "state": state, "result": result, "error": error}


def propose_body(
    request: DesignerRequest, *, scenario: str, generation: int, index: int, tags: Mapping[str, str], model: str | None
) -> dict[str, object]:
    body: dict[str, object] = {
        "scenario": scenario,
        "generation": generation,
        "index": index,
        "tags": dict(tags),
        "request": designer_request_document(request),
    }
    if model is not None:
        body["model"] = model
    return body


def rollouts_body(
    task_path: Path,
    *,
    scenario: str,
    arm: str,
    count: int,
    extra_instruction_files: Sequence[str],
    tags: Mapping[str, str],
    model: str | None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "scenario": scenario,
        "path": str(task_path),
        "arm": arm,
        "count": count,
        "extra_instruction_files": list(extra_instruction_files),
        "tags": dict(tags),
    }
    if model is not None:
        body["model"] = model
    return body
