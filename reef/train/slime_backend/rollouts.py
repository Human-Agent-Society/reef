"""Harbor tasks as a source of samples of Slime's own training loop.

A task job runs as a dataset job (``reef.train.slime_backend.dataset``) whose generate step differs. The job's driver
records the job in the save root's ``DATASET_FILE`` (``TaskJobSource``), and ``ReefDatasetSource`` serves the job's
tasks as prompts. Each prompt names ``generate_task_rollout`` as its Slime generate function. That function runs in
Slime's rollout manager: it runs one Harbor rollout of the prompt's task, and the agent's model calls reach Slime's
own engines through ``EngineChat``. The assembled rollout becomes the fields of Slime's ``Sample``, with the verifier's
reward. Slime then computes the advantages and trains its loss as for any other sample. Nothing here depends on an
objective.

A job that names no agent runs ``TRAINING_AGENT``. When a call's prompt fills the context (``rollout_context_tokens``),
the chat refuses it, the agent's run ends, and the verifier scores the workspace. The answered calls before it form
a ``truncated`` sample; a rollout without an answered call is a removed sample.

Each rollout runs on an event loop of its own, on a thread of the session, because Harbor runs in the calling process
and a blocking agent must not stop Slime's event loop. The session's thread count is ``harbor.concurrency``.

A rollout that fails in the infrastructure, or that does not assemble, becomes a removed sample (``removed_fields``).
This module imports no Ray, torch or Slime.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import random
import threading
from collections import Counter
from collections.abc import Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from harbor.environments.docker.docker import DockerEnvironment
from litellm.litellm_core_utils import logging_worker
from litellm.litellm_core_utils.logging_worker import LoggingWorker

from reef.core.job_data import TrajectorySample
from reef.execution.sandbox.task_environment import task_images_from_environ
from reef.harness.harbor.rollouts import TaskLab, TaskRollout, TaskRolloutRunner
from reef.observability.wandb import release_console_writes
from reef.storage.durable_files import read_json
from reef.train import task_rollouts
from reef.train.slime_backend.dataset import DATASET_FILE, save_root
from reef.train.slime_backend.engine_chat import EngineChat, TrialEngineChat
from reef.train.slime_backend.objectives.native import (
    DATASET_SOURCE_PATH,
    SLIME_DEFAULT_SOURCE_PATH,
    SLIME_SYNC_ROLLOUT_PATH,
)
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.task_rollouts import (
    ROLLOUT_SCENARIO,
    ChatEndpoint,
    HarborSettings,
    harbor_values,
    rollout_assembly,
    rollout_sample,
)

logger = logging.getLogger(__name__)

#: The result of each rollout of a task job, one JSON object per line, in the job's directory.
TASK_ROLLOUTS_FILE = "task-rollouts.jsonl"
#: How often a rollout that waits for a lock of another loop looks again.
LOCK_POLL_SECONDS = 0.2
#: How long the end of a rollout's own loop waits for the logging callbacks that the rollout's model calls queued.
LOGGING_FLUSH_SECONDS = 10.0
#: The Slime generate function of a task job's prompts.
GENERATE_FUNCTION_PATH = "reef.train.slime_backend.rollouts.generate_task_rollout"
#: The estimators for which Slime subtracts each prompt group's mean reward (``BatchBuilder._post_process_rewards``).
GROUP_BASELINE_ESTIMATORS = ("grpo", "gspo", "cispo", "reinforce_plus_plus_baseline")
#: The Harbor agent of a task job that names none: Terminus 2 without summarization, whose run ends for the verifier
#: when its context is full. A summary rewrites the history, so the calls after it do not assemble into one linear
#: sample with the calls before it, and Harbor's summary of a model that it does not know may not shorten the history.
TRAINING_AGENT: Mapping[str, object] = {
    "import_path": "reef.harness.harbor.terminus:ContextEndedTerminus2",
    "model_name": "openai/{model}",
    "kwargs": {"api_base": "{base_url}/v1", "enable_summarize": False, "llm_kwargs": {"api_key": "{api_key}"}},
}

Prompt = TypeVar("Prompt")
ResultT = TypeVar("ResultT")


def has_group_baseline(args: SlimeArguments) -> bool:
    """Whether Slime centers each reward on its prompt group, so a group of one sample has advantage 0."""
    return args.advantage_estimator in GROUP_BASELINE_ESTIMATORS and args.rewards_normalization


def head_count(args: SlimeArguments) -> int:
    """The sampler log-probs that Slime's score centering reads per response token, or 0 when it is off."""
    return args.score_centering_top_k if args.use_score_centering else 0


def check_task_job_options(args: SlimeArguments) -> None:
    """Raise ``ValueError`` for each option of Slime's parsed ``args`` that a task job cannot work with.

    The slime family's startup check refuses a ``--global-batch-size`` that would drop trials
    (``check_rollout_fills_steps``).
    """
    if args.loss_family != "slime":
        raise ValueError("a task job needs the 'slime' loss family: Slime computes its advantages and trains its loss")
    for refused, message in (
        (args.group_rm, "--group-rm: the verifier rewards each rollout"),
        (args.reward_key, "--reward-key: the verifier's reward is one number"),
        (args.custom_generate_function_path, "--custom-generate-function-path: a Harbor rollout is the generate step"),
        (
            args.data_source_path not in (None, SLIME_DEFAULT_SOURCE_PATH, DATASET_SOURCE_PATH),
            "--data-source-path: Reef's data source serves the tasks",
        ),
        (
            args.rollout_function_path != SLIME_SYNC_ROLLOUT_PATH,
            f"--rollout-function-path other than {SLIME_SYNC_ROLLOUT_PATH}",
        ),
        (args.partial_rollout, "--partial-rollout: a Harbor rollout cannot continue later"),
        (
            args.over_sampling_batch_size not in (None, args.rollout_batch_size),
            "--over-sampling-batch-size other than --rollout-batch-size: extra rollouts would run and be aborted",
        ),
        (args.dynamic_sampling_filter_path, "--dynamic-sampling-filter-path: a dropped group shifts the resume point"),
        (args.rollout_top_p != 1, "--rollout-top-p other than 1: the engines' answers carry no top-p replay"),
        (
            args.use_rollout_routing_replay,
            "--use-rollout-routing-replay: the engines' answers carry no routed experts",
        ),
    ):
        if refused:
            raise ValueError(f"a task job cannot run with {message}")
    if has_group_baseline(args) and args.n_samples_per_prompt < 2:
        raise ValueError(
            f"a task job with --advantage-estimator {args.advantage_estimator} needs --n-samples-per-prompt of at "
            "least 2: Slime centers each reward on its group, so a group of one sample trains nothing"
        )


@dataclass(frozen=True)
class TaskJobSource:
    """The task job that the save root's ``DATASET_FILE`` records.

    Values: ``job_id`` and ``token`` are non-empty strings, and each driver makes a new ``token``. ``tasks`` is a
    non-empty tuple of ``(name, path)`` pairs in the job's order, with distinct names and absolute paths.
    ``harbor`` is how to run the rollouts. ``job_directory`` is the job's absolute directory.
    ``timeout_seconds`` is a positive bound on one model call. ``skip_rollouts`` is a non-negative int, the job's
    Slime rollouts that trained before this driver. ``cursor_state`` is an optional ``RolloutCursorState`` (None by
    default) that tracks the epoch, prompt offset, and pending incomplete rollouts over the ``TaskPrompts`` ordering
    defined by ``tasks``, ``rollout_seed``, and ``rollout_shuffle``. When ``cursor_state`` is present, it is the
    authoritative resume position and ``ReefDatasetSource.refresh()`` ignores ``skip_rollouts``; when it is None,
    ``refresh()`` resumes after ``skip_rollouts * rollout_batch_size`` prompts. ``to_record()`` omits
    ``"cursor_state"`` when it is None to keep legacy records byte-compatible, and ``from_record()`` maps a missing
    or None field to None. Purpose: the driver makes it; ``ReefDatasetSource`` and ``task_session`` read it from the
    record in the rollout manager's process.
    """

    job_id: str
    token: str
    tasks: tuple[tuple[str, str], ...]
    harbor: HarborSettings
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
        record: dict[str, Any] = {
            "job_id": self.job_id,
            "token": self.token,
            "tasks": [list(task) for task in self.tasks],
            "harbor": asdict(self.harbor),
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
        return cls(
            record["job_id"],
            record["token"],
            tuple((name, path) for name, path in record["tasks"]),
            HarborSettings(**harbor_values(record["harbor"])),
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
    and training steps never shift the resume position or silently drop prompt groups.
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
        resumed = sorted(self.pending.values(), key=lambda r: (r.epoch, r.dataset_cursor, r.prompt_id))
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


@dataclass(frozen=True)
class SampleFields:
    """What one rollout writes into Slime's ``Sample``.

    Values: ``tokens`` is the prompt of the first model call and the ``response_length`` response tokens after it.
    ``response_length`` is positive. ``loss_mask`` and ``rollout_log_probs`` have one entry per response token; a
    mask of 1 marks a token that the model sampled, whose entry is its sampled log-prob, and a mask of 0 marks a
    prompt token of a later call, whose entry is 0.0. ``status`` is the value of Slime's ``Sample.Status``:
    ``completed``, ``truncated`` (the last call reached its token limit, or the chat refused the next prompt because
    it fills the context) or ``aborted``. ``remove_sample`` holds if and only if the status is ``aborted``, and then
    every mask entry is 0 and ``reward`` is 0.0. ``weight_versions`` holds the engines' weight version of each model
    call that gave one. ``topk_token_ids`` and ``topk_log_probs`` are None, or both hold one row per response token of
    Slime's score centering width. ``error`` says why a removed sample ran no training rollout, and is "" otherwise.
    Purpose: ``HarborRolloutSession`` makes it, and ``apply_fields`` writes it.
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


def assembled_fields(
    rollout: TaskRollout, sample: TrajectorySample, top_k: int, *, context_refused: bool
) -> SampleFields | None:
    """The Slime fields of a rollout's assembled ``sample``, or None when it has no trained token or lacks a head.

    The assembly already follows Slime's multi-turn shape: the prompt of the first call is the prompt, and each later
    call's new prompt tokens are response tokens with mask 0 and log-prob 0.0. An unscored rollout produces no fields.
    ``context_refused`` says that the chat refused the rollout's last call for a prompt that fills the context
    (``TrialEngineChat.context_refused``); the sample is then ``truncated``.
    """
    training = sample.training
    loss_mask = tuple(training["loss_mask"])
    log_probs = tuple(training["rollout_log_probs"])
    if rollout.reward is None or not any(loss_mask) or len(log_probs) != len(loss_mask):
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
    captures = [turn.response["training"] for turn in rollout.turns]
    return SampleFields(
        tokens=tuple(training["tokens"]),
        response_length=len(loss_mask),
        loss_mask=loss_mask,
        rollout_log_probs=log_probs,
        reward=rollout.reward,
        status="truncated" if context_refused or captures[-1].get("finish_reason") == "length" else "completed",
        remove_sample=False,
        response=captures[-1]["response_message"]["content"],
        weight_versions=tuple(capture["weight_version"] for capture in captures if "weight_version" in capture),
        topk_token_ids=topk_ids,
        topk_log_probs=topk_values,
    )


def apply_fields(sample: Any, fields: SampleFields) -> None:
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

    Values: ``token`` names the driver whose rollout it was, ``task`` the task's name, and ``group_index`` Slime's
    prompt group. ``reward`` holds the verifier score, including zero. It is None when the trial could not run or
    completed without a score. An unscored trial contributes no sample and no value to the reward mean.
    ``assembled`` holds exactly when the rollout's sample trains, which requires a score.
    ``error`` explains why the sample did not train and is empty for a sample that trains.
    ``HarborRolloutSession`` appends the result to ``TASK_ROLLOUTS_FILE``. The driver reads it to check each
    Slime rollout and report ``rollout_rewards``.
    """

    token: str
    task: str
    group_index: int
    reward: float | None
    assembled: bool
    error: str

    def __post_init__(self) -> None:
        if self.assembled and (self.reward is None or self.error):
            raise ValueError("a sample that trains has a reward and no error")
        if not self.assembled and not self.error:
            raise ValueError("a sample that does not train needs its error")


def read_task_rollout_results(directory: Path) -> tuple[TaskRolloutResult, ...]:
    """The results in the job directory's ``TASK_ROLLOUTS_FILE``, in the order the rollouts ended."""
    path = directory / TASK_ROLLOUTS_FILE
    if not path.exists():
        return ()
    return tuple(TaskRolloutResult(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines())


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
    """The job's metrics: each task's rewards of the rollouts that ran, the samples that trained, and the others.
    ``failed_rollouts`` counts the rollouts with no reward, and ``scored_share`` is the share of the rollouts that
    have one, or None when no rollout ended."""
    rewards: dict[str, list[float]] = {name: [] for name in task_names}
    for result in results:
        if result.reward is not None:
            rewards[result.task].append(result.reward)
    samples = sum(result.assembled for result in results)
    failed = sum(result.reward is None for result in results)
    return {
        "rollout_rewards": rewards,
        "rollout_samples": samples,
        "removed_rollouts": len(results) - samples,
        "failed_rollouts": failed,
        "scored_share": (len(results) - failed) / len(results) if results else None,
    }


class LoopFreeLock:
    """A lock that a coroutine on any event loop can take: one holder at a time, across the session's threads.

    Values: ``lock`` is the ``threading.Lock`` that it holds. Purpose: a waiter polls it without blocking its loop's
    thread, so a cancel of the waiting rollout ends the wait at once.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()

    async def __aenter__(self) -> None:
        while not self.lock.acquire(blocking=False):
            await asyncio.sleep(LOCK_POLL_SECONDS)

    async def __aexit__(self, *_: object) -> None:
        self.lock.release()


class LoopFreeLocks(dict[str, LoopFreeLock]):
    """Harbor's image build locks, one ``LoopFreeLock`` for each image, whatever lock Harbor offers.

    Harbor's ``DockerEnvironment`` keeps one ``asyncio.Lock`` for each image name in the whole process
    (``_image_build_locks``), so that one build of an image runs at a time. An ``asyncio.Lock`` binds itself to the first
    loop that waits on it, and a session runs each rollout on a loop of its own (``on_own_loop``): a second rollout of a
    task whose image builds, on another loop, raised "is bound to a different event loop" and gave no sample.
    """

    def __init__(self) -> None:
        super().__init__()
        self.guard = threading.Lock()

    def setdefault(self, key: str, default: object = None) -> LoopFreeLock:
        with self.guard:
            return super().setdefault(key, LoopFreeLock())


def use_loop_free_build_locks() -> None:
    """Give Harbor's Docker environments ``LoopFreeLocks`` for their image builds, once in the process."""
    if not isinstance(DockerEnvironment._image_build_locks, LoopFreeLocks):
        DockerEnvironment._image_build_locks = LoopFreeLocks()


class ThreadLoggingWorker(LoggingWorker):
    """litellm's logging worker of the process, that queues each callback on a ``LoggingWorker`` of the calling thread.

    Values: ``workers`` maps the ident of each thread that queued a callback to that thread's own ``LoggingWorker``.
    Purpose: litellm queues the success callback of each model call on ``GLOBAL_LOGGING_WORKER``, one worker for the
    whole process. Its queue and worker task belong to one event loop, and it moves them to the loop of each new caller.
    A session runs rollouts on loops of their own threads at the same time (``on_own_loop``), so the loops took the
    queue from each other: litellm logged "is bound to a different event loop", "cannot reuse already awaited
    coroutine" and "Task was destroyed but it is pending!", and lost callbacks. A thread runs its loops one after
    another, and litellm's worker supports that.
    """

    def __init__(self) -> None:
        super().__init__()
        self.workers: dict[int, LoggingWorker] = {}
        self.guard = threading.Lock()

    def ensure_initialized_and_enqueue(self, async_coroutine: Coroutine[object, None, None]) -> None:
        thread = threading.get_ident()
        with self.guard:
            if thread not in self.workers:
                self.workers[thread] = LoggingWorker()  # each LoggingWorker registers a flush at exit
            worker = self.workers[thread]
        worker.ensure_initialized_and_enqueue(async_coroutine)

    def thread_worker(self) -> LoggingWorker | None:
        """The ``LoggingWorker`` of the calling thread, or None when the thread queued no callback."""
        with self.guard:
            return self.workers.get(threading.get_ident())


def end_rollout_loop(loop: asyncio.AbstractEventLoop) -> None:
    """End ``loop``, the loop of one rollout, on the thread that ran it.

    First the logging callbacks that the rollout's model calls queued on this thread's worker run, for up to
    ``LOGGING_FLUSH_SECONDS``: the worker's task belongs to the loop, so a callback that is still queued when the loop
    closes never runs. Then the tasks that the rollout left (an agent or an SDK can leave some) are cancelled, and the
    loop closes.
    """
    worker = logging_worker.GLOBAL_LOGGING_WORKER
    thread_worker = worker.thread_worker() if isinstance(worker, ThreadLoggingWorker) else None
    if thread_worker is not None:
        try:
            loop.run_until_complete(asyncio.wait_for(thread_worker.flush(), LOGGING_FLUSH_SECONDS))
        except TimeoutError:
            logger.warning(
                "the logging callbacks of a rollout did not end within %s seconds; the rest are dropped",
                LOGGING_FLUSH_SECONDS,
            )
    left = asyncio.all_tasks(loop)
    for leftover in left:
        leftover.cancel()
    if left:
        loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
    loop.run_until_complete(loop.shutdown_asyncgens())
    loop.close()


def use_thread_logging_workers() -> None:
    """Give litellm a ``ThreadLoggingWorker`` as its logging worker of the process, once in the process.

    litellm's completion imports ``GLOBAL_LOGGING_WORKER`` from its module at each call, so the replacement takes effect.
    """
    if not isinstance(logging_worker.GLOBAL_LOGGING_WORKER, ThreadLoggingWorker):
        logging_worker.GLOBAL_LOGGING_WORKER = ThreadLoggingWorker()  # type: ignore[misc]  # replaced on purpose


class HarborRolloutSession:
    """The Harbor rollouts of one driver of one task job, in Slime's rollout manager.

    ``source`` is the recorded job, ``chat`` answers the agent's model calls, and ``model`` is the model name the agent
    sends. The agent is the job's ``harbor.agent``, or ``TRAINING_AGENT`` when the job names none. ``top_k`` is the
    sampler log-probs per response token, or 0. ``lab`` runs each rollout; None is reef-eval's Harbor lab. Each rollout
    answers its calls with a ``TrialEngineChat`` of its own over ``chat``. ``run`` gives the Slime fields of one
    rollout and appends its result; a failed rollout gives ``removed_fields``, and cancelling ``run`` cancels the
    rollout and waits for its cleanup. At most ``harbor.concurrency`` rollouts and environment builds run at a time.
    ``close`` closes the chat endpoint and lets the threads end when their work ends.

    ``builds`` maps each remote task path to the current build attempt on Slime's event loop. Each entry holds
    the nonnegative index of the prompt group that started the attempt and its future. The future returns an empty
    string on success or a nonempty error string on failure. ``built`` starts an attempt for a new path and shares
    every pending attempt. It keeps successful attempts for the session. After a failed or cancelled attempt, only a
    group with a larger index can replace it. Cancelling a waiter leaves the shared attempt running.

    When the deployment supplies prepared task images, rollouts use them without building an environment.
    """

    def __init__(
        self, source: TaskJobSource, *, chat: EngineChat, model: str, top_k: int, lab: TaskLab | None = None
    ) -> None:
        settings = source.harbor
        use_loop_free_build_locks()  # each rollout runs on a loop of its own
        use_thread_logging_workers()  # and the loops of the session's threads run at the same time
        release_console_writes()  # and logs from a thread of its own
        self.source = source
        self.chat = chat
        self.top_k = top_k
        self.assembly = rollout_assembly(settings)
        self.results_path = Path(source.job_directory) / TASK_ROLLOUTS_FILE
        self.results_lock = threading.Lock()
        self.threads = ThreadPoolExecutor(max_workers=settings.concurrency, thread_name_prefix="task-rollout")
        self.builds: dict[Path, tuple[int, asyncio.Future[str]]] = {}
        self.endpoint = ChatEndpoint(chat)
        self.endpoint.__enter__()
        self.runner = TaskRolloutRunner(
            reef_url=self.endpoint.url,
            scenario=ROLLOUT_SCENARIO,
            model=model,
            work_dir=Path(source.job_directory) / "rollouts",
            agent=settings.agent if settings.agent is not None else TRAINING_AGENT,
            agent_host=settings.agent_host,
            environment=settings.sandbox,
            is_reporting=False,
            is_unrecorded=True,
            verifier_timeout_reward=settings.verifier_timeout_reward,
            lab=lab,
            concurrency=settings.concurrency,
            task_images=task_images_from_environ(settings.sandbox, os.environ),
        )

    def close(self) -> None:
        self.endpoint.__exit__()
        self.threads.shutdown(wait=False)

    async def run(
        self, task: str, task_path: Path, group_index: int, sampling_params: Mapping[str, Any] | None = None
    ) -> SampleFields:
        """One rollout of ``task``, called on Slime's event loop."""
        build_error = await self.built(task_path, group_index)
        if build_error:
            return self.finish(
                task,
                group_index,
                removed_fields(f"the environment of {task} did not start: {build_error}", self.top_k),
                None,
            )
        return await self.on_own_loop(self.rollout(task, task_path, group_index, sampling_params))

    async def built(self, task_path: Path, group_index: int) -> str:
        """Wait for the shared build of the task's remote environment: "", or the error that stopped it.

        Two concurrent rollouts of one task must not build its environment together, which E2B refuses. A task with
        prepared images has nothing to build (``TaskRolloutRunner.builds_environment_first``). A group with a larger
        index than the group that started a failed or cancelled build starts a new build.
        """
        if not self.runner.builds_environment_first(task_path):
            return ""
        attempt = self.builds.get(task_path)
        if attempt is None or (
            group_index > attempt[0] and attempt[1].done() and (attempt[1].cancelled() or attempt[1].result())
        ):
            attempt = group_index, asyncio.ensure_future(self.on_own_loop(self.build(task_path)))
            self.builds[task_path] = attempt
        # An aborted rollout must not cancel a build that other rollouts wait for.
        return await asyncio.shield(attempt[1])

    async def build(self, task_path: Path) -> str:
        try:
            return await self.runner.build_task_environment(task_path, asyncio.Semaphore(1))
        # Harbor and the provider's SDK raise their own types, and one task's build must not stop the other tasks.
        except Exception as exc:
            return str(exc) or type(exc).__name__

    async def rollout(
        self, task: str, task_path: Path, group_index: int, sampling_params: Mapping[str, Any] | None
    ) -> SampleFields:
        """Run and assemble one rollout on this thread's own loop."""
        try:
            # The trial's own chat records how the rollout's last call ended, apart from the session's other rollouts.
            trial = TrialEngineChat(self.chat, sampling_params or {})
            with ChatEndpoint(trial) as endpoint:
                rollout = await self.runner.run_async(task_path, inference_url=endpoint.url)
        # Harbor and the agent raise their own types, and one rollout must not stop the Slime rollout's other samples.
        except Exception as exc:
            logger.warning("a rollout of task %s failed", task, exc_info=True)
            return self.finish(task, group_index, removed_fields(f"the rollout raised: {exc!r}", self.top_k), None)
        rollout = task_rollouts.training_rollout(rollout)
        if rollout.reward is None:
            return self.finish(task, group_index, removed_fields(rollout.error, self.top_k), None)
        reward = rollout.reward
        sample = rollout_sample(rollout, task, self.assembly, self.source.job_id)
        fields = (
            None
            if sample is None
            else assembled_fields(rollout, sample, self.top_k, context_refused=trial.context_refused)
        )
        if fields is None:
            if reward is None:
                error = "the verifier returned no finite primary reward"
            else:
                error = rollout.error or "the rollout's model calls do not assemble into a sample"
            return self.finish(task, group_index, removed_fields(error, self.top_k), reward)
        return self.finish(task, group_index, fields, reward)

    def finish(self, task: str, group_index: int, fields: SampleFields, reward: float | None) -> SampleFields:
        """Append the rollout's result and return ``fields`` unchanged.

        Store None for a failed trial or a completed trial without a verifier score. A scored trial retains its
        numeric reward even when its tokens could not be assembled into a sample.
        """
        result = TaskRolloutResult(
            self.source.token, task, group_index, reward, not fields.remove_sample, fields.error
        )
        with self.results_lock, open(self.results_path, "a", encoding="utf-8") as results:
            results.write(json.dumps(asdict(result)) + "\n")
        return fields

    async def on_own_loop(self, work: Coroutine[Any, Any, ResultT]) -> ResultT:
        """Await ``work`` on a new event loop on one of the session's threads, without blocking the calling loop.

        A cancel of this call cancels ``work`` and waits for its cleanup, also when ``work`` still waits for a thread.
        """
        loop = asyncio.new_event_loop()
        task = loop.create_task(work)

        def run() -> ResultT:
            try:
                return loop.run_until_complete(task)
            finally:
                end_rollout_loop(loop)

        finished = asyncio.get_running_loop().run_in_executor(self.threads, run)
        try:
            return await asyncio.shield(finished)
        except asyncio.CancelledError:
            # The loop ended meanwhile when the rollout has just finished, and there is nothing to cancel.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)
            await asyncio.wait({finished})
            with contextlib.suppress(asyncio.CancelledError):
                finished.exception()
            raise


def rollout_context_tokens(args: SlimeArguments) -> int | None:
    """The tokens of one rollout call's prompt and reply together, or None when neither limit below is set.

    It is the smaller of Slime's ``--rollout-max-context-len`` and the engines' ``--sglang-context-length``, each
    when set, as Slime's own agent adapters bound a call. An engine limit that neither names stays unknown here; the
    engine chat turns the engine's refusal into the same context refusal.
    """
    limits = [limit for limit in (args.rollout_max_context_len, args.sglang_context_length) if limit is not None]
    return min(limits, default=None)


#: The session of the driver that the save root's record names, by its token: at most one, in the rollout manager.
SESSIONS: dict[str, HarborRolloutSession] = {}


def task_session(args: SlimeArguments, token: str) -> HarborRolloutSession | None:
    """The session of driver ``token``, or None when a newer driver replaced that driver's record.

    A new token closes the previous driver's session. Slime calls the generate function on one event loop, so this
    function has one caller at a time.
    """
    session = SESSIONS.get(token)
    if session is not None:
        return session
    record = read_json(save_root(args.save_hf) / DATASET_FILE)
    if record is None or record["token"] != token:
        return None
    for previous in SESSIONS.values():
        previous.close()
    SESSIONS.clear()
    model = args.hf_checkpoint
    if model is None:
        raise RuntimeError("a task job's rollouts need the --hf-checkpoint of the scenario's model")
    source = TaskJobSource.from_record(record)
    top_k = head_count(args)
    chat = EngineChat(
        f"http://{args.sglang_router_ip}:{args.sglang_router_port}",
        model_path=model,
        timeout_s=source.timeout_seconds,
        runtime_load_id=f"slime:{source.job_id}",
        distribution={
            "temperature": args.rollout_temperature,
            "top_p": args.rollout_top_p,
            "top_k": args.rollout_top_k,
        },
        max_response_tokens=args.rollout_max_response_len,
        max_context_tokens=rollout_context_tokens(args),
        topk_logprobs=top_k,
        template_kwargs=args.apply_chat_template_kwargs,
    )
    SESSIONS[token] = HarborRolloutSession(source, chat=chat, model=model, top_k=top_k)
    return SESSIONS[token]


async def generate_task_rollout(args: SlimeArguments, sample: Any, sampling_params: dict[str, Any]) -> Any:
    """Slime's generate function of a task job's prompt: run one Harbor rollout of its task, and fill ``sample``.

    Use sampling_params for this trial's model calls. Set the sample's
    reward so Slime calls no reward model.
    """
    session = task_session(args, sample.metadata["token"])
    if session is None:
        fields = removed_fields("a newer driver of the job replaced this rollout's driver", head_count(args))
    else:
        fields = await session.run(
            sample.metadata["task"], Path(sample.metadata["path"]), sample.group_index, sampling_params
        )
    apply_fields(sample, fields)
    return sample


# Slime cancels the task of a request-abortable generate function on abort, instead of aborting the engines' requests:
# Harbor's agent would retry a request that the engines abort.
generate_task_rollout.abort_mode = "request"  # type: ignore[attr-defined]


__all__ = [
    "GENERATE_FUNCTION_PATH",
    "HarborRolloutSession",
    "PartialRolloutRecord",
    "RolloutCursorState",
    "SampleFields",
    "TaskJobSource",
    "TaskPrompts",
    "TaskRolloutResult",
    "check_rollout_can_train",
    "check_task_job_options",
    "generate_task_rollout",
    "read_task_rollout_results",
    "task_job_metrics",
]
