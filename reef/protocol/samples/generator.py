"""Generator inputs, oracle results and rollout values shared with the task runner."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from reef.protocol.records import AgentRecord

MAX_ASSET_FILES = 128
MAX_ASSET_BYTES = 256 * 1024


@dataclass(frozen=True)
class TaskGenerationRequest:
    """Source records, requirements, and materials for one call to a task generator.

    Assets name files or directories on the caller's machine. Alternatively,
    asset_files maps relative file names to UTF-8 contents. Supply paths or
    contents, not both. Construction validates fields but performs no I/O.
    Consumers own file reads, transport limits, and generation settings.
    Description-only generation uses an empty source_records tuple.
    The source records have distinct IDs and belong to one scenario, and
    ``description`` is non-empty text.
    ``generation`` numbers the request among the requests of one recipe; the
    recipe sends the results of the request's tasks back under this number.
    """

    source_records: tuple[AgentRecord, ...]
    description: str
    assets: tuple[Path, ...] = ()
    asset_files: Mapping[str, str] = field(default_factory=dict)
    generation: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")
        if not isinstance(self.source_records, tuple):
            raise ValueError("source_records must be a tuple of AgentRecord values")
        if any(not isinstance(record, AgentRecord) for record in self.source_records):
            raise TypeError("source_records must contain AgentRecord values")
        if len({record.scenario for record in self.source_records}) > 1:
            raise ValueError("source_records must belong to one scenario")
        record_ids = [record.agent_record_id for record in self.source_records]
        if any(not isinstance(record_id, str) or not record_id for record_id in record_ids) or len(
            set(record_ids)
        ) != len(record_ids):
            raise ValueError("source_records must have distinct non-empty record ids")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("description must be non-empty text")
        if not isinstance(self.assets, tuple) or any(not isinstance(path, Path) for path in self.assets):
            raise TypeError("assets must be a tuple of pathlib.Path values")
        if not isinstance(self.asset_files, Mapping) or any(
            not isinstance(name, str) or not isinstance(text, str) for name, text in self.asset_files.items()
        ):
            raise ValueError("asset_files must map relative file names to UTF-8 text")
        if self.assets and self.asset_files:
            raise ValueError("supply assets or asset_files, not both")
        for name, text in self.asset_files.items():
            path = PurePosixPath(name)
            if not name or name == "." or path.is_absolute() or ".." in path.parts or "\\" in name or "\x00" in name:
                raise ValueError("asset_files must use relative file names without parent traversal")
            if "\x00" in text:
                raise ValueError("asset_files must contain UTF-8 text without NUL bytes")
            try:
                text.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("asset_files must contain UTF-8 text") from exc


def record_document(record: AgentRecord) -> dict[str, object]:
    """Keep all source record fields, including the artifact and referenced receipts."""
    return record.to_json()


DIFFICULTIES = ("easy", "medium", "hard")
DEFAULT_TURN_LIMIT = 12
SKILL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


@dataclass(frozen=True)
class DesignerRequest:
    """The shared task inputs ``inputs`` plus the Designer settings."""

    inputs: TaskGenerationRequest
    skill: str | None = None
    difficulty: str = "medium"
    turn_limit: int = DEFAULT_TURN_LIMIT
    grounding: str | None = None
    experience_text: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, TaskGenerationRequest):
            raise ValueError("inputs must be TaskGenerationRequest")
        if self.skill is not None and (not isinstance(self.skill, str) or not SKILL_PATTERN.fullmatch(self.skill)):
            raise ValueError(f"skill {self.skill!r} must match {SKILL_PATTERN.pattern}")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}")
        if isinstance(self.turn_limit, bool) or not isinstance(self.turn_limit, int) or self.turn_limit < 2:
            raise ValueError("turn_limit must be an integer of at least 2")
        if self.grounding is not None and (not isinstance(self.grounding, str) or not self.grounding.strip()):
            raise ValueError("grounding must be non-empty text when set")
        if not isinstance(self.experience_text, str):
            raise ValueError("experience_text must be text")
        if (
            len(self.inputs.asset_files) > MAX_ASSET_FILES
            or sum(len(text.encode("utf-8")) for text in self.inputs.asset_files.values()) > MAX_ASSET_BYTES
        ):
            raise ValueError(f"assets exceed {MAX_ASSET_FILES} files or {MAX_ASSET_BYTES} bytes")
        try:
            source_json = json.dumps(
                {
                    "source_records": [record_document(record) for record in self.inputs.source_records],
                    "asset_files": dict(self.inputs.asset_files),
                },
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("source records and assets must be JSON-compatible") from exc
        if len(source_json.encode("utf-8")) > 512 * 1024:
            raise ValueError("source records and assets exceed 512 KiB of JSON; select a smaller input")


@dataclass(frozen=True)
class OracleResult:
    """What Harbor made of a task: the oracle's reward, the nop agent's reward, and whether the task is solvable."""

    is_solvable: bool
    reason: str
    oracle_reward: float | None = None
    nop_reward: float | None = None


@dataclass(frozen=True)
class RolloutTurn:
    """One answered model call of a rollout.

    Values: ``(request, response)`` with ``request`` the JSON body the agent sent and ``response`` the JSON
    body that Reef answered, with its ``training`` block.
    Purpose: ``TaskRolloutRunner`` makes it for each answered call of a rollout (``call_answered``), in call
    order; the rollout's caller assembles the rollout's training sample from them. A rollout is not
    a record: Reef keeps no record of these calls.
    """

    request: Mapping[str, Any]
    response: Mapping[str, Any]


@dataclass(frozen=True)
class TaskRollout:
    """One Harbor task attempt and the score available to its caller.

    ``task_path`` and ``name`` identify the task. ``rollout_id`` identifies the attempt, and ``trial_uri`` locates its
    trial when Harbor returned a URI. ``rewards`` contains the verifier's original named values. The runner sets
    ``reward`` to the finite primary value, the configured verifier timeout score, or None when neither exists.
    Zero is a score. A training caller can clear ``reward`` and set ``error`` when a captured call invalidates the
    attempt. The original ``rewards`` stay available even when training excludes the attempt.

    ``receipts`` and ``report_agent_record_ids`` identify acknowledged calls and accepted reports. ``failed_calls``
    counts calls the runner could not capture successfully in its recording mode. ``turns`` holds answered calls
    in completion order when the runner keeps their bodies. Recorded rollouts keep receipts instead.

    When the runner keeps turns for training, ``model_call_statuses`` holds integer HTTP statuses from 100
    through 599 in completion order, including failed calls. It selects tool-bearing calls if any exist, otherwise
    all calls. If the trial returned an error, the final call also counts. ``model_calls_answered`` has one entry
    for each status: whether that call is answered (``call_answered``). Other runners leave both tuples empty.

    ``aborted_calls`` counts the captured calls whose response reports an engine abort (``call_aborted``), an int
    of at least 0. Such a call is not answered, so it is not in ``turns``; training reads the count because an
    abort anywhere in the rollout, not only in its final call, means the engine stopped the rollout's policy.
    """

    task_path: Path
    name: str
    rollout_id: str
    reward: float | None
    rewards: Mapping[str, float]
    error: str
    receipts: tuple[str, ...]
    failed_calls: int
    report_agent_record_ids: tuple[str, ...]
    trial_uri: str | None
    turns: tuple[RolloutTurn, ...] = ()
    model_call_statuses: tuple[int, ...] = ()
    model_calls_answered: tuple[bool, ...] = ()
    aborted_calls: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.aborted_calls, bool) or not isinstance(self.aborted_calls, int) or self.aborted_calls < 0:
            raise ValueError("the count of aborted model calls must be an integer of at least 0")
        if not isinstance(self.model_call_statuses, tuple) or any(
            not isinstance(status, int) or not 100 <= status <= 599 for status in self.model_call_statuses
        ):
            raise ValueError("the captured model statuses must be a tuple of HTTP statuses")
        if (
            not isinstance(self.model_calls_answered, tuple)
            or any(not isinstance(answered, bool) for answered in self.model_calls_answered)
            or len(self.model_calls_answered) != len(self.model_call_statuses)
        ):
            raise ValueError("the captured model calls need one boolean answered value for each status")
        if any(
            answered and status != 200
            for status, answered in zip(self.model_call_statuses, self.model_calls_answered, strict=True)
        ):
            raise ValueError("only a call with HTTP status 200 can be answered")

    @property
    def is_infrastructure_failure(self) -> bool:
        """True exactly when the attempt has no effective score and ``error`` gives the reason.

        A run can fail before verification, or training can reject a verifier score after a model call failed.
        """
        return self.reward is None and bool(self.error)

    def as_line(self) -> dict[str, object]:
        """The JSON line the command prints for this task."""
        return {
            "task": self.name,
            "reward": self.reward,
            "receipts": len(self.receipts),
            "failed_calls": self.failed_calls,
            "reports": list(self.report_agent_record_ids),
            "error": self.error,
        }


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
