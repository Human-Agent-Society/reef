"""Task job source, rollout cursor, sample field assembly, and metrics for Slime rollouts.

The Harbor rollout session runner that uses them is ``reef.train.slime_backend.rollouts``.
"""

from __future__ import annotations

import copy
import fcntl
import io
import json
import math
import random
from abc import ABC
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Any, Generic, TypeVar

from reef.core.evaluation.requests import rename_legacy_sandbox_key
from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE, ROLLOUT_FAILURE_CAUSES
from reef.protocol.base import JsonValue
from reef.protocol.samples import TrajectorySample
from reef.protocol.samples.generator import TaskRollout
from reef.storage.durable_files import append_line, read_json, write_json
from reef.train.slime_backend.parameters import SlimeHarborSettings, without_step_deadline
from reef.train.task_rollouts import TooManyRolloutsFailedError

#: The result of each rollout of a task job, one JSON object per line, in the job's directory.
TASK_ROLLOUTS_FILE = "task-rollouts.jsonl"


Prompt = TypeVar("Prompt")


@dataclass(frozen=True)
class TaskJobSource:
    """The task job that the save root's ``DATASET_FILE`` records.

    Values: ``job_id`` and ``token`` are non-empty strings, and each run of a job makes a new ``token``. ``tasks`` is a
    non-empty tuple of ``(name, path)`` pairs in the job's order, with distinct names and absolute paths.
    ``harbor`` is how to run the rollouts. ``job_directory`` is the job's absolute directory.
    ``timeout_seconds`` is a positive bound on one model call. ``skip_rollouts`` is a non-negative int, the job's
    Slime rollouts that trained before this driver. ``cursor_state`` is an optional ``RolloutCursorState`` (None by
    default) that tracks the epoch, prompt offset, and pending incomplete rollouts over the ``TaskPrompts`` ordering
    defined by ``tasks``, ``rollout_seed``, and ``rollout_shuffle``. When ``cursor_state`` is present, it is the
    authoritative resume position and ``ReefDatasetSource.refresh()`` ignores ``skip_rollouts``; when it is None,
    ``refresh()`` resumes after ``skip_rollouts * rollout_batch_size`` prompts. ``to_record()`` omits
    ``"cursor_state"`` when it is None and omits ``max_failed_fraction`` and ``max_weights_age`` of ``harbor`` when they are None
    to keep legacy records byte-compatible, and ``from_record()`` maps missing or None fields to None. Purpose: the driver makes it;
    ``ReefDatasetSource`` and ``task_session`` read it from the record in the rollout manager's process.
    """

    job_id: str
    token: str
    tasks: tuple[tuple[str, str], ...]
    harbor: SlimeHarborSettings
    job_directory: str
    timeout_seconds: float
    skip_rollouts: int
    cursor_state: RolloutCursorState | None = None

    def __post_init__(self) -> None:
        if not self.job_id or not self.token:
            raise ValueError("TaskJobSource needs a job ID and a token")
        names = [name for name, _ in self.tasks]
        if not names or len(set(names)) != len(names):
            raise ValueError("TaskJobSource.tasks needs at least one task, with distinct names")
        if any(not Path(path).is_absolute() for _, path in self.tasks) or not Path(self.job_directory).is_absolute():
            raise ValueError("TaskJobSource needs absolute task paths and an absolute job directory")
        if not self.timeout_seconds > 0:
            raise ValueError("TaskJobSource.timeout_seconds must be positive")
        if self.skip_rollouts < 0:
            raise ValueError("TaskJobSource.skip_rollouts must not be negative")
        if self.cursor_state is not None and not isinstance(self.cursor_state, RolloutCursorState):
            raise TypeError("TaskJobSource.cursor_state must be a RolloutCursorState or None")

    def to_record(self) -> dict[str, Any]:
        """This value as the JSON object of ``DATASET_FILE``, which ``from_record`` reads back."""
        harbor_record = asdict(self.harbor)
        for name in ("max_failed_fraction", "max_weights_age"):
            if harbor_record.get(name) is None:
                harbor_record.pop(name, None)
        record: dict[str, Any] = {
            "job_id": self.job_id,
            "token": self.token,
            "tasks": [list(task) for task in self.tasks],
            "harbor": harbor_record,
            "job_directory": self.job_directory,
            "timeout_seconds": self.timeout_seconds,
            "skip_rollouts": self.skip_rollouts,
        }
        if self.cursor_state is not None:
            record["cursor_state"] = self.cursor_state.to_record()
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> TaskJobSource:
        raw_cursor = record.get("cursor_state")
        cursor_state = None if raw_cursor is None else RolloutCursorState.from_record(raw_cursor)
        # Records of an earlier Reef hold the step deadline of Tinker's rollouts, null unless the job set it.
        harbor = without_step_deadline(rename_legacy_sandbox_key(record["harbor"]))
        return cls(
            record["job_id"],
            record["token"],
            tuple((name, path) for name, path in record["tasks"]),
            SlimeHarborSettings(**harbor),
            record["job_directory"],
            record["timeout_seconds"],
            record["skip_rollouts"],
            cursor_state=cursor_state,
        )


class TaskPrompts(Generic[Prompt]):
    """The prompts of one task job, with the part of the interface of Slime's ``Dataset`` that its data source reads.

    Values: ``samples`` is a non-empty list of ``Prompt`` values, one per task, in the order of the current epoch.
    ``shuffle(epoch)`` orders them as Slime's ``Dataset.shuffle`` does: a function of ``seed`` and ``epoch`` only, so
    a resumed job sees the same order. Purpose: ``ReefDatasetSource`` makes it, and Slime's ``RolloutDataSource``
    reads ``samples``, ``len`` and ``shuffle``.
    """

    def __init__(self, samples: Sequence[Prompt], seed: int) -> None:
        if not samples:
            raise ValueError("TaskPrompts needs at least one prompt")
        self.origin_samples = list(samples)
        self.samples = list(samples)
        self.seed = seed
        self.epoch_id = -1

    def shuffle(self, epoch: int) -> None:
        if epoch == self.epoch_id:
            return
        order = list(range(len(self.origin_samples)))
        random.Random(self.seed + epoch).shuffle(order)
        self.samples = [self.origin_samples[index] for index in order]
        self.epoch_id = epoch

    def __len__(self) -> int:
        return len(self.samples)


def task_batch_count(task_count: int, batch_size: int) -> int:
    """The Slime rollouts of a task job. The last one repeats the first tasks when the tasks do not fill it."""
    return math.ceil(task_count / batch_size)


PARTIAL_ROLLOUT_STATUSES = ("in_progress", "completed", "aborted")


def _require_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


@dataclass(frozen=True)
class PartialRolloutRecord:
    """Durable state for one in-flight or terminal rollout tracked alongside the dataset cursor.

    Values: ``prompt_id`` uniquely identifies the rollout item across resume. ``dataset_cursor`` and ``epoch``
    record the exact ``TaskPrompts`` position that emitted it. ``attempt`` counts retries and
    ``completed_turns`` counts finished turns so overlapping rollout/training waves never drift the resume point.
    """

    prompt_id: str
    dataset_cursor: int
    epoch: int
    attempt: int = 0
    completed_turns: int = 0
    status: str = "in_progress"

    def __post_init__(self) -> None:
        if not isinstance(self.prompt_id, str) or not self.prompt_id or self.prompt_id != self.prompt_id.strip():
            raise ValueError("PartialRolloutRecord.prompt_id must be a non-empty string without surrounding spaces")
        _require_non_negative_int(self.dataset_cursor, "dataset_cursor")
        _require_non_negative_int(self.epoch, "epoch")
        _require_non_negative_int(self.attempt, "attempt")
        _require_non_negative_int(self.completed_turns, "completed_turns")
        if self.status not in PARTIAL_ROLLOUT_STATUSES:
            raise ValueError(f"PartialRolloutRecord.status {self.status!r} must be one of {PARTIAL_ROLLOUT_STATUSES}")

    def to_record(self) -> dict[str, Any]:
        """Serialize this entry as a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> PartialRolloutRecord:
        """Deserialize and validate a dictionary written by ``to_record``."""
        return cls(
            prompt_id=record["prompt_id"],
            dataset_cursor=record["dataset_cursor"],
            epoch=record["epoch"],
            attempt=record.get("attempt", 0),
            completed_turns=record.get("completed_turns", 0),
            status=record.get("status", "in_progress"),
        )


class RolloutCursorState:
    """Tracks the dataset cursor and incomplete rollouts together for deterministic resume.

    Incomplete entries in ``pending`` are re-emitted before ``dataset_cursor`` advances, so overlapping rollout
    and training steps never shift the resume position or silently drop prompt groups. ``running`` holds the pending
    prompts that this object gave out, which it does not give out again. It is not part of the record: after a
    restart, nothing runs.
    """

    def __init__(
        self,
        dataset_cursor: int = 0,
        epoch: int = 0,
        pending: Mapping[str, PartialRolloutRecord] | None = None,
    ) -> None:
        self.dataset_cursor = _require_non_negative_int(dataset_cursor, "dataset_cursor")
        self.epoch = _require_non_negative_int(epoch, "epoch")
        self.pending: dict[str, PartialRolloutRecord] = {}
        self.running: set[str] = set()
        if pending is not None:
            for key, record in pending.items():
                if key != record.prompt_id:
                    raise ValueError(f"pending key {key!r} does not match prompt_id {record.prompt_id!r}")
                expected_id = f"e{record.epoch}-c{record.dataset_cursor}"
                if record.prompt_id != expected_id:
                    raise ValueError(f"pending prompt_id {record.prompt_id!r} does not match position {expected_id!r}")
                if (record.epoch, record.dataset_cursor) >= (self.epoch, self.dataset_cursor):
                    raise ValueError(
                        f"pending record {key!r} at {(record.epoch, record.dataset_cursor)} "
                        f"must precede cursor {(self.epoch, self.dataset_cursor)}"
                    )
                if record.status != "in_progress":
                    raise ValueError(f"pending record {key!r} must have status 'in_progress', got {record.status!r}")
                self.pending[key] = record

    def begin(self, prompt_id: str, *, dataset_cursor: int, epoch: int) -> PartialRolloutRecord:
        """Register a newly started rollout at the current cursor position and advance ``dataset_cursor``."""
        if prompt_id in self.pending:
            raise ValueError(f"prompt_id {prompt_id!r} is already in progress")
        expected_id = f"e{epoch}-c{dataset_cursor}"
        if prompt_id != expected_id:
            raise ValueError(f"prompt_id {prompt_id!r} does not match position {expected_id!r}")
        if (epoch, dataset_cursor) != (self.epoch, self.dataset_cursor):
            raise ValueError(
                f"prompt_id {prompt_id!r} must start at cursor {(self.epoch, self.dataset_cursor)}, "
                f"got {(epoch, dataset_cursor)}"
            )
        record = PartialRolloutRecord(prompt_id=prompt_id, dataset_cursor=dataset_cursor, epoch=epoch)
        self.pending[prompt_id] = record
        self.dataset_cursor += 1
        return record

    def advance_turns(self, prompt_id: str, completed_turns: int) -> PartialRolloutRecord:
        """Update ``completed_turns`` for an active rollout without allowing regressions."""
        record = self.pending.get(prompt_id)
        if record is None:
            raise ValueError(f"prompt_id {prompt_id!r} is not in progress")
        turns = _require_non_negative_int(completed_turns, "completed_turns")
        if turns < record.completed_turns:
            raise ValueError(f"completed_turns ({turns}) cannot decrease below recorded {record.completed_turns}")
        updated = PartialRolloutRecord(
            prompt_id=record.prompt_id,
            dataset_cursor=record.dataset_cursor,
            epoch=record.epoch,
            attempt=record.attempt,
            completed_turns=turns,
            status=record.status,
        )
        self.pending[prompt_id] = updated
        return updated

    def finish(self, prompt_id: str, *, status: str) -> PartialRolloutRecord | None:
        """Mark ``prompt_id`` as ``completed`` or ``aborted`` and remove it from ``pending`` idempotently."""
        if status not in ("completed", "aborted"):
            raise ValueError(f"terminal status must be 'completed' or 'aborted', got {status!r}")
        record = self.pending.pop(prompt_id, None)
        self.running.discard(prompt_id)
        if record is None:
            return None
        return PartialRolloutRecord(
            prompt_id=record.prompt_id,
            dataset_cursor=record.dataset_cursor,
            epoch=record.epoch,
            attempt=record.attempt,
            completed_turns=record.completed_turns,
            status=status,
        )

    def finished(self, prompt_count: int) -> int:
        """The prompts given out and finished so far, in epochs of ``prompt_count`` prompts."""
        return self.epoch * prompt_count + self.dataset_cursor - len(self.pending)

    def next_batch(
        self, prompts: TaskPrompts[Prompt], batch_size: int, *, shuffle: bool = True
    ) -> tuple[list[tuple[str, Prompt]], bool]:
        """Return up to ``batch_size`` ``(prompt_id, prompt)`` pairs and whether any were resumed from ``pending``.

        Pending incomplete rollouts are emitted first in ``(epoch, dataset_cursor, prompt_id)`` order without
        advancing ``dataset_cursor``. New prompts advance ``dataset_cursor`` and roll over epochs deterministically
        through ``prompts.shuffle(epoch)`` when ``shuffle`` is true.
        """
        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a bool")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        count = len(prompts)
        batch: list[tuple[str, Prompt]] = []
        resumed = sorted(
            (record for record in self.pending.values() if record.prompt_id not in self.running),
            key=lambda r: (r.epoch, r.dataset_cursor, r.prompt_id),
        )
        resumed_partial = False
        for record in resumed[:batch_size]:
            if record.dataset_cursor >= count:
                raise ValueError(
                    f"pending record {record.prompt_id!r} cursor {record.dataset_cursor} is out of range for {count}"
                )
            if shuffle:
                prompts.shuffle(record.epoch)
            batch.append((record.prompt_id, prompts.samples[record.dataset_cursor]))
            resumed_partial = True
        while len(batch) < batch_size:
            if self.dataset_cursor >= count:
                self.epoch += 1
                self.dataset_cursor = 0
            if shuffle:
                prompts.shuffle(self.epoch)
            prompt_id = f"e{self.epoch}-c{self.dataset_cursor}"
            prompt = prompts.samples[self.dataset_cursor]
            if prompt_id in self.pending:
                self.dataset_cursor += 1
                continue
            self.begin(prompt_id, dataset_cursor=self.dataset_cursor, epoch=self.epoch)
            batch.append((prompt_id, prompt))
        self.running.update(prompt_id for prompt_id, _ in batch)
        return batch, resumed_partial

    def to_record(self) -> dict[str, Any]:
        """Serialize cursor position and pending rollouts as a JSON-compatible dictionary."""
        return {
            "dataset_cursor": self.dataset_cursor,
            "epoch": self.epoch,
            "pending": [
                record.to_record()
                for record in sorted(self.pending.values(), key=lambda r: (r.epoch, r.dataset_cursor, r.prompt_id))
            ],
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> RolloutCursorState:
        """Deserialize and validate a dictionary written by ``to_record``."""
        raw_pending = record.get("pending", [])
        if not isinstance(raw_pending, list):
            raise ValueError("RolloutCursorState.pending must be a list")
        pending: dict[str, PartialRolloutRecord] = {}
        for item in raw_pending:
            parsed = PartialRolloutRecord.from_record(item)
            if parsed.prompt_id in pending:
                raise ValueError(f"duplicate pending prompt_id {parsed.prompt_id!r}")
            pending[parsed.prompt_id] = parsed
        return cls(
            dataset_cursor=record["dataset_cursor"],
            epoch=record["epoch"],
            pending=pending,
        )


#: The batch that the rollout manager gave to training last, in the job's directory (``TaskBatch``).
TASK_BATCH_FILE = "task-batch.json"
#: The weights that generated each trained group of an overlapping task job, one JSON object per line, in the job's
#: directory (``GeneratedResults.record_groups``).
TRAINED_GROUPS_FILE = "trained-groups.jsonl"


@dataclass(frozen=True)
class TaskGroup:
    """One prompt group of an overlapping task job.

    Values: ``prompt_id`` is the group's position in the job (``RolloutCursorState``), ``task`` the task's name, and
    ``group_index`` Slime's non-negative index of the group. ``weight_versions`` holds the distinct engine weight
    versions that sampled the group, in ascending order. It is empty for a group without a trained rollout.
    """

    prompt_id: str
    task: str
    group_index: int
    weight_versions: tuple[int, ...] = ()


@dataclass(frozen=True)
class TaskBatch:
    """The groups of one Slime rollout of an overlapping task job, and the position of the job after it.

    Values: ``token`` names the job run and ``rollout_id`` the Slime rollout. ``groups`` is not empty. ``cursor`` is a
    ``RolloutCursorState`` record in which the groups of this and earlier batches are finished, and every other group
    that started is pending. Purpose: the rollout manager writes it to ``TASK_BATCH_FILE`` in one replacement, and the
    driver saves ``cursor`` with the checkpoint of the step that trains the batch. So a restart from any checkpoint
    runs exactly the groups that the checkpoint did not train.
    """

    token: str
    rollout_id: int
    groups: tuple[TaskGroup, ...]
    cursor: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.groups:
            raise ValueError("a task batch has at least one group")
        pending = {record["prompt_id"] for record in self.cursor["pending"]}
        if pending & {group.prompt_id for group in self.groups}:
            raise ValueError("a group of a task batch cannot still be pending")

    def write(self, directory: Path) -> None:
        write_json(directory / TASK_BATCH_FILE, asdict(self))

    @classmethod
    def read(cls, directory: Path, *, token: str, rollout_id: int) -> TaskBatch:
        """The batch of ``rollout_id``; ``RuntimeError`` when the file holds none or another one."""
        record = read_json(directory / TASK_BATCH_FILE)
        if record is None or (record["token"], record["rollout_id"]) != (token, rollout_id):
            raise RuntimeError(f"the rollout manager recorded no task batch of rollout {rollout_id} in {directory}")
        groups = tuple(
            TaskGroup(**{**group, "weight_versions": tuple(group["weight_versions"])}) for group in record["groups"]
        )
        return cls(token, rollout_id, groups, record["cursor"])


@dataclass(frozen=True)
class SampleFields:
    """What one training row of a rollout writes into Slime's ``Sample``.

    Values: ``tokens`` is the prompt of the row's first model call and the ``response_length`` response tokens after it.
    ``response_length`` is positive. ``loss_mask`` and ``rollout_log_probs`` have one entry per response token; a
    mask of 1 marks a token that the model sampled, whose entry is its sampled log-prob, and a mask of 0 marks a
    prompt token of a later call, whose entry is 0.0. ``status`` is the value of Slime's ``Sample.Status``:
    ``completed``, ``truncated`` (the row's last call reached its token limit, or the chat refused the rollout's next
    prompt because it fills the context) or ``aborted``. ``remove_sample`` holds if and only if the status is ``aborted``, and then
    every mask entry is 0 and ``reward`` is 0.0. ``weight_versions`` holds the engines' weight version of each model
    call of the row that gave one. ``topk_token_ids`` and ``topk_log_probs`` are None, or both hold one row per response token of
    Slime's score centering width. ``error`` says why a removed sample ran no training rollout, and is "" otherwise.
    Purpose: ``RolloutFields`` holds the rows of one rollout, and ``apply_fields`` writes them.
    """

    tokens: tuple[int, ...]
    response_length: int
    loss_mask: tuple[int, ...]
    rollout_log_probs: tuple[float, ...]
    reward: float
    status: str
    remove_sample: bool
    response: str = ""
    weight_versions: tuple[str, ...] = ()
    topk_token_ids: tuple[tuple[int, ...], ...] | None = None
    topk_log_probs: tuple[tuple[float, ...], ...] | None = None
    error: str = ""

    def __post_init__(self) -> None:
        count = self.response_length
        if count < 1 or len(self.tokens) <= count:
            raise ValueError("SampleFields needs a prompt and at least one response token")
        if len(self.loss_mask) != count or len(self.rollout_log_probs) != count:
            raise ValueError("SampleFields needs one mask entry and one log-prob per response token")
        if self.status not in ("completed", "truncated", "aborted"):
            raise ValueError(f"SampleFields.status {self.status!r} is not one of Slime's terminal statuses")
        if self.remove_sample != (self.status == "aborted"):
            raise ValueError("SampleFields removes a sample if and only if it is aborted")
        if self.remove_sample and (any(self.loss_mask) or self.reward != 0.0):
            raise ValueError("a removed sample has no trained token and reward 0")
        heads = (self.topk_token_ids, self.topk_log_probs)
        if (heads[0] is None) != (heads[1] is None) or any(row is not None and len(row) != count for row in heads):
            raise ValueError("SampleFields needs both sampler heads, one row per response token, or neither")


def dummy_head(top_k: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """The head of a masked token, as Slime's ``Sample.append_response_tokens`` makes it: distinct IDs, uniform mass."""
    return tuple(range(top_k)), (-math.log(top_k),) * top_k


def removed_fields(error: str, top_k: int) -> SampleFields:
    """A sample that does not train, in the shape of Slime's ``examples/coding_agent_rl/generate.py``.

    ``BatchBuilder.convert`` zeroes the loss mask of a removed sample and clamps its denominator to 1. Score centering
    validates the heads of every sample, so a removed sample has the heads of a masked token.
    """
    heads = dummy_head(top_k) if top_k else None
    return SampleFields(
        tokens=(0, 0),
        response_length=1,
        loss_mask=(0,),
        rollout_log_probs=(0.0,),
        reward=0.0,
        status="aborted",
        remove_sample=True,
        topk_token_ids=None if heads is None else (heads[0],),
        topk_log_probs=None if heads is None else (heads[1],),
        error=error,
    )


@dataclass(frozen=True)
class RolloutFields:
    """The Slime samples of one rollout.

    Values: ``rows`` is a non-empty tuple: one removed row for a rollout that does not train, or the training rows of
    a rollout that does, which share its reward. Purpose: ``HarborRolloutSession`` makes it, and ``apply_rollout``
    gives the rows one ``rollout_id``, so that Slime counts them as one rollout.
    """

    rows: tuple[SampleFields, ...]

    def __post_init__(self) -> None:
        if not self.rows:
            raise ValueError("a rollout gives Slime at least one sample")
        if len(self.rows) > 1 and any(row.remove_sample for row in self.rows):
            raise ValueError("a removed rollout has one row")
        if any(row.reward != self.rows[0].reward for row in self.rows):
            raise ValueError("the rows of one rollout share its reward")

    @classmethod
    def removed(cls, error: str, top_k: int) -> RolloutFields:
        """The fields of a rollout that does not train, for the reason ``error`` (``removed_fields``)."""
        return cls((removed_fields(error, top_k),))

    @property
    def is_removed(self) -> bool:
        return self.rows[0].remove_sample

    @property
    def error(self) -> str:
        """Why the rollout does not train, or "" for one that trains."""
        return self.rows[0].error


def assembled_fields(
    rollout: TaskRollout, samples: Sequence[TrajectorySample], top_k: int, *, context_refused: bool
) -> RolloutFields | None:
    """The Slime fields of a rollout's training rows ``samples``, or None when one has no trained token or lacks a head.

    The rows hold the rollout's calls in order, ``turn_count`` each. They already follow Slime's multi-turn shape: the
    prompt of a row's first call is the prompt, and each later call's new prompt tokens are response tokens with mask 0
    and log-prob 0.0. An unscored rollout produces no fields. ``context_refused`` says that the chat refused the
    rollout's last call for a prompt that fills the context (``TrialEngineChat.context_refused``); the last row is then
    ``truncated``.
    """
    if rollout.reward is None or not samples:
        return None
    captures = iter([turn.response["training"] for turn in rollout.turns])
    rows: list[SampleFields] = []
    for index, sample in enumerate(samples):
        calls = list(islice(captures, sample.training.get("turn_count", 1)))
        row = row_fields(
            sample.training,
            calls,
            rollout.reward,
            top_k,
            context_refused=context_refused and index == len(samples) - 1,
        )
        if row is None:
            return None
        rows.append(row)
    return RolloutFields(tuple(rows))


def row_fields(
    training: Mapping[str, Any],
    captures: Sequence[Mapping[str, Any]],
    reward: float,
    top_k: int,
    *,
    context_refused: bool,
) -> SampleFields | None:
    """The Slime fields of one training row with the tensors ``training`` and the ``captures`` of its calls, or None
    when it has no trained token or lacks a head (``assembled_fields``)."""
    loss_mask = tuple(training["loss_mask"])
    log_probs = tuple(training["rollout_log_probs"])
    if not any(loss_mask) or len(log_probs) != len(loss_mask):
        return None
    topk_ids: tuple[tuple[int, ...], ...] | None = None
    topk_values: tuple[tuple[float, ...], ...] | None = None
    if top_k:
        ids, values = training.get("topk_indices", ()), training.get("topk_log_probs", ())
        if len(ids) != len(loss_mask):
            return None
        filler_ids, filler_values = dummy_head(top_k)
        topk_ids = tuple(tuple(row) if row else filler_ids for row in ids)
        topk_values = tuple(tuple(row) if row else filler_values for row in values)
    return SampleFields(
        tokens=tuple(training["tokens"]),
        response_length=len(loss_mask),
        loss_mask=loss_mask,
        rollout_log_probs=log_probs,
        reward=reward,
        status="truncated" if context_refused or captures[-1].get("finish_reason") == "length" else "completed",
        remove_sample=False,
        response=captures[-1]["response_message"]["content"],
        weight_versions=tuple(version for capture in captures for version in capture_versions(capture)),
        topk_token_ids=topk_ids,
        topk_log_probs=topk_values,
    )


def capture_versions(capture: Mapping[str, Any]) -> Sequence[str]:
    """The engine weight versions that sampled one call: several when a weight update interrupted it, or none."""
    if "weight_versions" in capture:
        return capture["weight_versions"]
    return [capture["weight_version"]] if "weight_version" in capture else []


class SlimeSample(ABC):
    """The fields of Slime's ``Sample`` that a generate function reads and writes.

    Values: ``index`` is the sample's position in the job, and ``group_index`` names its prompt group. Samples with one
    ``rollout_id`` come from one rollout. ``SampleFields`` describes the others.
    Purpose: this module imports no Slime, so ``apply_rollout`` and ``apply_fields`` name the type of Slime's own
    object here.
    """

    index: int
    group_index: int
    rollout_id: int | None
    metadata: dict[str, JsonValue]
    tokens: list[int]
    response: str
    response_length: int
    loss_mask: list[int]
    rollout_log_probs: list[float]
    weight_versions: list[str]
    reward: float
    remove_sample: bool
    status: Enum
    rollout_topk_token_ids: list[list[int]] | None
    rollout_topk_log_probs: list[list[float]] | None


def apply_rollout(sample: SlimeSample, fields: RolloutFields, *, action_discount: float = 1.0) -> list[SlimeSample]:
    """The Slime ``Sample`` of each row of one rollout, made from ``sample``, the prompt's sample.

    The samples share ``sample.index`` as their ``rollout_id``. Slime then counts them as one rollout in the reward
    statistics of the prompt group and in the loss, and trains them in one optimizer step. The result is a list for one
    row too: Slime flattens its nested output by the shape of the first element, so a prompt group must not mix
    samples and lists.

    ``action_discount`` is what an estimator that discounts the reward per sampled token (``reinforce_plus_plus``)
    multiplies for each later token, in one row at a time. So each row's reward is discounted here for the tokens that
    the later rows sampled, and a token's return does not depend on where the rollout splits. ``raw_reward`` in the
    metadata then keeps the verifier's reward, which Slime reports.
    """
    sample.rollout_id = sample.index
    samples = [sample, *(copy.deepcopy(sample) for _ in fields.rows[1:])]
    later_tokens = 0
    for row_sample, row in reversed(tuple(zip(samples, fields.rows, strict=True))):
        apply_fields(row_sample, row)
        if later_tokens and action_discount != 1.0:
            row_sample.metadata = {**row_sample.metadata, "raw_reward": row.reward}
            row_sample.reward = row.reward * action_discount**later_tokens
        later_tokens += sum(row.loss_mask)
    return samples


def apply_fields(sample: SlimeSample, fields: SampleFields) -> None:
    """Write ``fields`` into Slime's ``Sample``.

    A removed sample leaves its prompt group: Slime keys the group's mean and deviation by ``group_index``, so a
    negative index of its own keeps its reward 0 out of the statistics of the rollouts that ran.
    """
    sample.tokens = list(fields.tokens)
    sample.response = fields.response
    sample.response_length = fields.response_length
    sample.loss_mask = list(fields.loss_mask)
    sample.rollout_log_probs = list(fields.rollout_log_probs)
    sample.reward = fields.reward
    sample.remove_sample = fields.remove_sample
    sample.weight_versions = list(fields.weight_versions)
    # The status is an enum member of Sample.Status, which this module does not import.
    sample.status = type(sample.status)(fields.status)
    if fields.topk_token_ids is not None and fields.topk_log_probs is not None:
        sample.rollout_topk_token_ids = [list(row) for row in fields.topk_token_ids]
        sample.rollout_topk_log_probs = [list(row) for row in fields.topk_log_probs]
    if fields.remove_sample:
        sample.group_index = -1 - sample.index
        sample.metadata = {**sample.metadata, "abort_reason": fields.error}


@dataclass(frozen=True)
class TaskRolloutResult:
    """What one rollout of a task job came to.

    Values: ``token`` names the job run whose rollout it was, ``task`` the task's name, and ``group_index`` Slime's
    prompt group. ``reward`` holds the verifier score, including zero. It is None when the trial could not run or
    completed without a score. An unscored trial contributes no sample and no value to the reward mean.
    ``assembled`` holds exactly when the rollout trains, which requires a score.
    ``error`` explains why the rollout did not train and is empty for one that trains.
    ``cause`` is a name of ``ROLLOUT_FAILURE_CAUSES`` giving why an unscored rollout failed, or None (including
    records written before ``cause`` existed); an assembled rollout always has ``cause`` None.
    ``rows`` is a positive int, the Slime samples of the rollout (``RolloutFields.rows``): 1 for a rollout that does
    not train, and for a record written before ``rows`` existed.
    ``reusable_tokens`` and ``recomputed_tokens`` are those of the rollout's ``PromptReuse``, and 0 for a record
    written before they existed.
    Purpose: ``HarborRolloutSession`` appends the result to ``TASK_ROLLOUTS_FILE``. The driver reads it to check each
    Slime rollout, enforce ``max_failed_fraction``, and report ``rollout_rewards`` and ``failed_by_cause``.
    """

    token: str
    task: str
    group_index: int
    reward: float | None
    assembled: bool
    error: str
    cause: str | None = None
    rows: int = 1
    reusable_tokens: int = 0
    recomputed_tokens: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.recomputed_tokens <= self.reusable_tokens:
            raise ValueError("a rollout recomputes from 0 to all of its reusable tokens")
        if isinstance(self.rows, bool) or not isinstance(self.rows, int) or self.rows < 1:
            raise ValueError("a rollout has a positive number of rows")
        if not self.assembled and self.rows != 1:
            raise ValueError("a rollout that does not train has one removed row")
        if self.assembled and (self.reward is None or self.error):
            raise ValueError("a sample that trains has a reward and no error")
        if self.assembled and self.cause is not None:
            raise ValueError("a sample that trains has no failure cause")
        if not self.assembled and not self.error:
            raise ValueError("a sample that does not train needs its error")
        if self.cause is not None and self.cause not in ROLLOUT_FAILURE_CAUSES:
            raise ValueError(f"cause must be one of {ROLLOUT_FAILURE_CAUSES} or None, got {self.cause!r}")

    def to_record(self) -> dict[str, Any]:
        """This value as the JSON object of one line of ``TASK_ROLLOUTS_FILE``. Each field with a default is left
        out at that default, so an earlier Reef reads the line."""
        defaults = {"cause": None, "rows": 1, "reusable_tokens": 0, "recomputed_tokens": 0}
        return {name: value for name, value in asdict(self).items() if name not in defaults or value != defaults[name]}


def read_task_rollout_results_since(directory: Path, offset: int) -> tuple[tuple[TaskRolloutResult, ...], int]:
    """The results appended to ``TASK_ROLLOUTS_FILE`` at or after byte ``offset``, and the new byte offset.

    A last line without its newline is not read, and the new offset is its start: a driver is still writing it, or
    stopped during the write. A cause outside ``ROLLOUT_FAILURE_CAUSES``, which a later Reef can write, reads as ``OTHER_FAILURE_CAUSE``.
    """
    path = directory / TASK_ROLLOUTS_FILE
    if not path.exists():
        return (), offset
    with path.open("rb") as handle:
        handle.seek(offset)
        appended = handle.read()
    chunk = appended[: appended.rfind(b"\n") + 1]
    results: list[TaskRolloutResult] = []
    for line in chunk.split(b"\n"):
        if not line:
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"expected a JSON object in each line of {path}")
        cause = record.get("cause")
        if isinstance(cause, str) and cause and cause not in ROLLOUT_FAILURE_CAUSES:
            record = {**record, "cause": OTHER_FAILURE_CAUSE}
        results.append(TaskRolloutResult(**record))
    return tuple(results), offset + len(chunk)


def remove_unfinished_rollout_row(directory: Path) -> None:
    """Remove a last line without its newline from ``TASK_ROLLOUTS_FILE``.

    A driver that stopped during a write leaves such a line, and the next row would join it. Only the driver that holds
    the job calls this, before it generates rollouts. The rollout manager of the serving session can outlive a driver
    and still append the rows of its rollouts. It writes each row under the lock of the file (``append_rollout_row``),
    so this repair, which takes the same lock, never removes a complete row.
    A session that an earlier Reef started writes without the lock, so the repair changes nothing in a file whose last
    line is complete.
    """
    path = directory / TASK_ROLLOUTS_FILE
    if not path.exists():
        return
    with path.open("r+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        # A healthy journal needs just its last block. Keep repair memory bounded
        # even when the surviving manager left a large unfinished trial.
        size = end = handle.seek(0, io.SEEK_END)
        while end:
            start = max(0, end - io.DEFAULT_BUFFER_SIZE)
            handle.seek(start)
            newline = handle.read(end - start).rfind(b"\n")
            if newline >= 0:
                end = start + newline + 1
                break
            end = start
        if end < size:
            handle.truncate(end)


def append_rollout_row(directory: Path, row: Mapping[str, Any]) -> None:
    """Append ``row`` as one JSON line to ``TASK_ROLLOUTS_FILE``, under the lock of the file.

    The lock ends when the file closes, after the line is written, or when the process ends.
    """
    with (directory / TASK_ROLLOUTS_FILE).open("ab", buffering=0) as results:
        fcntl.flock(results, fcntl.LOCK_EX)
        append_line(results.fileno(), json.dumps(row), sync=False)


def check_rollout_failure_rate(
    results: Sequence[TaskRolloutResult],
    *,
    max_failed_fraction: float | None,
    task_names: Sequence[str],
    failed: int | None = None,
) -> None:
    """Raise ``TooManyRolloutsFailedError`` when unscored rollouts exceed ``max_failed_fraction``.

    Returns without raising when ``max_failed_fraction`` is None or ``results`` is empty. The driver can supply
    the running count of unscored results in ``failed``. Otherwise count them here. The error carries the
    metrics of ``untrained_rollout_metrics(task_names, results)``.
    """
    if max_failed_fraction is None or not results:
        return
    if failed is None:
        failed = sum(result.reward is None for result in results)
    fraction = failed / len(results)
    if fraction <= max_failed_fraction:
        return
    # Each rollout's error stays in its trial: the job's error is the reason of every task of the job.
    raise TooManyRolloutsFailedError(
        f"too many rollouts failed: {failed} of {len(results)} ({fraction:.0%}), over the limit of {max_failed_fraction:.0%}",
        untrained_rollout_metrics(task_names, results),
    )


def untrained_rollout_metrics(task_names: Sequence[str], results: Sequence[TaskRolloutResult]) -> dict[str, Any]:
    """``task_job_metrics`` for a job that stops before its last rollout trains: without the keys that count trained
    samples and tokens (``TooManyRolloutsFailedError.TRAINING_METRICS``)."""
    return {
        key: value
        for key, value in task_job_metrics(task_names, results).items()
        if key not in TooManyRolloutsFailedError.TRAINING_METRICS
    }


def check_rollout_can_train(results: Sequence[TaskRolloutResult], *, group_size: int) -> None:
    """Raise ``RuntimeError`` unless a prompt group of one Slime rollout holds ``group_size`` samples that train.

    Otherwise the workers would train zero loss and the job would save a checkpoint of nothing new.
    """
    counts = Counter(result.group_index for result in results if result.assembled)
    if not counts or max(counts.values()) < group_size:
        errors = [result.error for result in results if result.error]
        first = errors[0] if errors else "no rollout ended"
        raise RuntimeError(
            f"{len(errors)} of {len(results)} task rollouts did not give a sample, so no prompt group has "
            f"{group_size} samples to train; the first error: {first}"
        )


def task_job_metrics(task_names: Sequence[str], results: Sequence[TaskRolloutResult]) -> dict[str, Any]:
    """The job's metrics: each task's rewards of the rollouts that ran, the rollouts that trained, and the others.

    ``rollout_samples`` counts the rollouts that trained, ``rollout_rows`` their training rows, and
    ``multi_row_rollouts`` those with more than one row.
    ``failed_rollouts`` counts the rollouts with no reward, ``failed_by_cause`` counts those unscored rollouts by
    ``result.cause`` (or ``OTHER_FAILURE_CAUSE`` when None) sorted by cause name, and ``scored_share`` is the share
    of the rollouts that have a reward, or None when no rollout ended. ``reusable_prompt_tokens`` counts the prompt
    tokens that the engines had computed for the agent before, and ``recomputed_prompt_share`` is the share of them that
    the engines computed again (``PromptReuse``), or None when there are none.
    """
    rewards: dict[str, list[float]] = {name: [] for name in task_names}
    cause_counts: Counter[str] = Counter()
    for result in results:
        if result.reward is not None:
            rewards[result.task].append(result.reward)
        else:
            cause_counts[result.cause or OTHER_FAILURE_CAUSE] += 1
    samples = sum(result.assembled for result in results)
    failed = sum(result.reward is None for result in results)
    reusable = sum(result.reusable_tokens for result in results)
    return {
        "rollout_rewards": rewards,
        "rollout_samples": samples,
        "rollout_rows": sum(result.rows for result in results if result.assembled),
        "multi_row_rollouts": sum(result.rows > 1 for result in results),
        "removed_rollouts": len(results) - samples,
        "failed_rollouts": failed,
        "failed_by_cause": dict(sorted(cause_counts.items())),
        "scored_share": (len(results) - failed) / len(results) if results else None,
        "reusable_prompt_tokens": reusable,
        "recomputed_prompt_share": sum(r.recomputed_tokens for r in results) / reusable if reusable else None,
    }
