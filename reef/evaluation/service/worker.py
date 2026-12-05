"""The evaluation service's worker: it runs one rollout of an evaluation and writes its score.

Control keeps an evaluation in the scenario's evaluation store, and adds one ``evaluation_rollout`` item for each of
its rollouts to the ``evaluations`` queue (``reef.control.operations.artifact_evaluations``; the queue's items are
defined by ``EVALUATIONS_CONTRACT``). An ``EvaluationRolloutWorker`` takes a rollout item,
runs the task once with a Harbor agent against the candidate's model, and finishes the item with the rollout's
``RolloutScore``. Control reads the scores back when every rollout of the evaluation is final.

On ``e2b``, control first adds one ``evaluation_task_template`` item for each task, and adds the task's rollouts once
that item is final. A ``TaskTemplateWorker`` takes a template item and builds the task's sandbox templates for the
owner of the scenario's items. So a rollout that waits for a template builder holds no rollout slot of its evaluation
and no sandbox slot of a worker. A rollout of an evaluation that requires prepared templates runs no trial when its
task's template item failed, and its trial builds no template. A builder can also give the task's verified images;
then a trial starts each environment from its image when its template is missing, and builds nothing for it.

A worker asks inference to serve the candidate before each trial (a ``serve_artifact`` item of the ``serving`` queue),
and waits until the engine is ready. It answers the agent's model calls from that engine on a loopback endpoint
(``CandidateEndpoints``). The item writes no route, so no client reaches the candidate through ``served_models``, and
no call is a record, so an evaluation never trains the scenario. The worker keeps each call of the rollout, failed
calls too, as a record item of the scenario's owner in the data store as the call ends (``RolloutCalls``), so a client can read the calls
of a rollout while it runs. After each attempt, it also keeps the model calls and trajectories that the task's verifier
wrote to ``/logs/verifier/judge/`` (``verifier_output``, RFC #1293), and gives the trial to the deployment's
``TrialObserver``, when it names one.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import math
import random
import tempfile
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, TypeVar, cast

from reef_client.serve import CapturedTurn, has_tools

from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ReefError, UpstreamLimit
from reef.core.evaluation import (
    EvaluationCall,
    EvaluationCallSummary,
    EvaluationTrajectory,
    PolicyHarness,
    PolicyModel,
    RolloutRequest,
    RolloutScore,
)
from reef.core.job_data import FILES_DIGEST_PATTERN
from reef.core.messages import (
    EmptyMessage,
    Message,
    MessageError,
    read_bool,
    read_int,
    read_object,
    read_optional_int,
    read_optional_object,
    read_optional_string,
    read_optional_text,
    read_string,
    read_text,
    read_text_map,
)
from reef.core.served_models import ServedArtifact
from reef.core.values import require_text
from reef.evaluation.service.artifact_endpoint import (
    ArtifactEndpoint,
    CandidateArtifacts,
    ProviderCooldowns,
    refusal_limit,
)
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.execution.sandbox.prepared_images import PreparedImage, TaskImages, prepared_images_from_json
from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS, SANDBOX_REQUEST_ERRORS
from reef.execution.workers import ItemDeferredError, ItemFailedError, QueueWorker, WorkerStoppedError
from reef.harness.adapters import get_adapter
from reef.harness.capture import CaptureObserver, call_answered
from reef.harness.harbor.agent import task_agent_tools, tree_agent, trial_directory
from reef.harness.harbor.rollouts import DEFAULT_AGENT, TaskLab, TaskRolloutRunner, trial_exception_type
from reef.harness.runs.model_binding import token_limits
from reef.harness.tree import HarnessTree, render_tree
from reef.storage.coordination.contracts import QueueContract, WorkKind
from reef.storage.coordination.served_models import (
    SERVE_ARTIFACT_KIND,
    SERVE_ARTIFACT_KIND_CONTRACT,
    SERVING_QUEUE,
    ServeArtifactRequest,
)
from reef.storage.coordination.work_queue import JsonValue, WorkItem, WorkLeaseLostError, WorkQueue

logger = logging.getLogger(__name__)

#: The queue of evaluations and their rollouts.
EVALUATIONS_QUEUE = "evaluations"
#: The kind of the item of one rollout.
EVALUATION_ROLLOUT_KIND = "evaluation_rollout"
#: The kind of the item that builds the sandbox templates of one task of an evaluation on e2b.
TASK_TEMPLATE_KIND = "evaluation_task_template"
#: The keys of a template item's result when its builder gave prepared images: their JSON list, and the task digest
#: that the builder made them for. An item without them, such as one of an older Reef, gives no trial an image.
PREPARED_IMAGES_RESULT = "prepared_images"
PREPARED_DIGEST_RESULT = "task_digest"
#: The metadata of a rollout item that counts the agent calls of each attempt: the attempt, as a decimal string, to the
#: number of agent calls that its worker captured (``RolloutCalls``). The worker writes it before the attempt ends; the
#: calls can still be on their way to the data store then (``agent_calls_kept``).
AGENT_CALLS_METADATA = "agent_calls"
#: The finish reasons of a reply that the token limit cut short: of a chat completion, a response and a message.
#: A chat completion's ``length`` does not tell a stop at the context window from one at ``max_tokens``, and counts
#: either way; a message names a stop at the context window, and it counts too. A response that would pass the
#: context window is an error, not a reply.
TRUNCATED_REASONS = frozenset({"length", "max_output_tokens", "max_tokens", "model_context_window_exceeded"})
#: The most captured calls that one evaluation worker holds for the data store. A rollout that ends waits while its
#: worker holds more, so the memory of the calls stays bounded when the store is slower than the agents.
MAX_PENDING_CALLS = 1000
#: The metadata of a final rollout item that runs again once ``max_concurrent_rollouts`` lets it: a retry or a
#: resume chose it, or the worker parked it for want of capacity (``CAPACITY_WAIT_ERROR``).
RETRY_WAIT_METADATA = "waits_for_retry"
#: The error of a rollout item that the worker parked because a service that it needs had no capacity: the item is
#: final and waits (``RETRY_WAIT_METADATA``) until its ``available_at``, and control queues it again from then.
CAPACITY_WAIT_ERROR = "waiting for capacity"
#: The metadata of the first rollout item and of each rollout item that a retry of a failure stop ran again: the
#: number of rollouts that the stop left unstarted, which wait for a resume.
RETRY_STOP_METADATA = "retry_stopped"
#: The address at which a task's container reaches this host, by default.
DEFAULT_AGENT_HOST = "host.docker.internal"
#: The longest wait for inference to serve a candidate, in seconds: a first start can quantize its weights.
SERVE_WAIT_S = 12 * 3600.0
#: The wait between two reads of a serve item, in seconds.
SERVE_POLL_S = 1.0
#: The longest time that one attempt of a template item waits for its task's templates. An AgentENV worker builds a
#: few templates at a time, so a template can wait hours for a free builder when many tasks are new.
TEMPLATE_WAIT_S = 6 * 3600.0
#: Upper bounds on the first and last waits between temporary template refusals, in seconds.
TEMPLATE_FIRST_RETRY_S = 1.0
TEMPLATE_MAX_RETRY_S = 30.0
#: The seconds between two checks of a running trial's lease.
LEASE_CHECK_S = 1.0
#: What a stopping evaluation worker does with the rollouts that it runs: ``requeue`` cancels each one and gives it
#: back to the queue, where another worker starts it again; ``finish`` takes no new rollout and finishes each one,
#: and requeues those that still run at the end of the worker's ``finish_timeout_s``.
ON_STOP_CHOICES = ("requeue", "finish")
#: The limit of a tree agent's command, in seconds. Harbor's agent timeout of each task ends the run first.
TREE_AGENT_TIMEOUT_S = 24 * 3600.0
#: The variable of a tree harness's ``env`` that caps the agent's wall-clock time, in seconds.
AGENT_TIMEOUT_ENV = "REEF_AGENT_TIMEOUT_SECONDS"
#: The variable of a tree harness's ``env`` that scales the ``[agent].timeout_sec`` of each task's ``task.toml``.
AGENT_TIMEOUT_MULTIPLIER_ENV = "REEF_AGENT_TIMEOUT_MULTIPLIER"
#: The directory of a trial's verifier directory where the verifier writes its own model calls and trajectories: the
#: task's ``/logs/verifier/judge/``, which Harbor downloads with the verifier directory (RFC #1293).
VERIFIER_JUDGE_DIR = Path("verifier") / "judge"
#: The file of the verifier's calls in ``VERIFIER_JUDGE_DIR``: one JSON object for each call, in call order.
VERIFIER_CALLS_FILE = "calls.jsonl"
#: The pattern of the names of the verifier's ATIF trajectory files in ``VERIFIER_JUDGE_DIR``.
VERIFIER_TRAJECTORY_FILES = "trajectory*.json"
#: The most rewards of its verifier that a rollout keeps.
MAX_VERIFIER_REWARDS = 64
#: The most calls that Reef keeps of the verifier of one attempt.
MAX_VERIFIER_CALLS = 2000
#: The most bytes of verifier files that Reef reads for one attempt.
MAX_VERIFIER_BYTES = 32 * 1024 * 1024
#: The share of a rollout's model-call time that failed calls of the inference service may take before the rollout
#: has no score: below it, the agent lost little time to the failures, and its score still judges the model.
SERVICE_FAILURE_SHARE = 0.05


def harbor_agent(harness: Mapping[str, Any] | None) -> Mapping[str, object]:
    """The Harbor agent configuration that runs a request's ``harness``.

    A harness that names ``terminus-2`` alone runs Reef's default terminus-2 configuration (``DEFAULT_AGENT``),
    which points the agent at the rollout's endpoint. Any other harness is the agent's whole configuration, with
    ``{model}``, ``{base_url}`` and ``{api_key}`` where the runner fills them in, as Tinker's ``rollout.agent``.
    Raise ``ValueError`` for a request without a harness.
    """
    if harness is None:
        raise ValueError("a model artifact's evaluation needs a harness")
    if dict(harness) == {"name": DEFAULT_AGENT["name"]}:
        return DEFAULT_AGENT
    return harness


def agent_harness(agent: Mapping[str, object]) -> PolicyHarness:
    """The harness side of the policy that ``agent`` runs: the Harbor agent with no plugin. Raise ``ValueError``
    for an agent with neither a ``name`` nor an ``import_path``."""
    name = agent.get("name") or agent.get("import_path")
    if not isinstance(name, str) or not name:
        raise ValueError("a Harbor agent has a name or an import_path")
    return PolicyHarness(name)


def agent_timeout_seconds(env: Mapping[str, str]) -> float | None:
    """Return the positive finite wall-clock timeout in seconds from ``AGENT_TIMEOUT_ENV`` in ``env``, or None when
    unset. Raise ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_ENV)
    if raw is None:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}")
    return seconds


def agent_timeout_multiplier(env: Mapping[str, str]) -> float | None:
    """Return the positive finite factor from ``AGENT_TIMEOUT_MULTIPLIER_ENV`` in ``env``, or None when unset. Raise
    ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_MULTIPLIER_ENV)
    if raw is None:
        return None
    try:
        factor = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}") from exc
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}")
    return factor


def task_agent_timeout_seconds(task_directory: Path) -> float | None:
    """Return the positive finite ``[agent].timeout_sec`` parsed by Harbor from ``task_directory/task.toml``, or None
    when the file or timeout is absent."""
    task_file = task_directory / "task.toml"
    if not task_file.is_file():
        return None
    from harbor.models.task.config import TaskConfig

    timeout = TaskConfig.model_validate_toml(task_file.read_text(encoding="utf-8")).agent.timeout_sec
    if timeout is None or not math.isfinite(timeout) or timeout <= 0:
        return None
    return float(timeout)


@dataclass(frozen=True)
class TreeHarness:
    """A harness tree that a rollout runs, read from an artifact item.

    Values: ``adapter`` is the name of an adapter, ``api`` the API dialect of the model calls, and ``files`` maps
    each path of the tree to its text. ``env`` maps the name of each variable that the agent's commands get to its
    value; its token limits, when it sets them, are positive integers (``token_limits``), and
    ``REEF_AGENT_TIMEOUT_SECONDS``, when set, is a positive finite number of seconds (``agent_timeout_seconds``), and
    ``REEF_AGENT_TIMEOUT_MULTIPLIER``, when set, a positive finite factor (``agent_timeout_multiplier``).
    Purpose: control reads it once when it accepts an evaluation, so that each rollout runs the same tree; a worker
    runs it.
    """

    adapter: str
    api: str
    files: Mapping[str, str]
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_text(self.adapter, "adapter")
        require_text(self.api, "api")
        if not isinstance(self.files, Mapping):
            raise TypeError("files is a mapping of paths to text")
        if not isinstance(self.env, Mapping) or not all(
            isinstance(name, str) and name and isinstance(value, str) for name, value in self.env.items()
        ):
            raise TypeError("env maps non-empty variable names to text")
        token_limits(self.env)
        agent_timeout_seconds(self.env)
        agent_timeout_multiplier(self.env)

    def policy_harness(self) -> PolicyHarness:
        """The harness side of the policy: the adapter, with the tree rendered with no model binding."""
        return PolicyHarness(self.adapter, render_tree(HarnessTree(self.files), get_adapter(self.adapter)))

    def agent(
        self, directory: Path, *, bridge: bool = False, task_directory: Path | None = None
    ) -> Mapping[str, object]:
        """The Harbor agent configuration that runs the tree, with its files under ``directory``. ``bridge``
        bridges the task container's loopback to the rollout's capture proxy (``tree_agent``).

        The agent's time limit starts from ``[agent].timeout_sec`` in ``task_directory/task.toml``. When ``env``
        sets ``REEF_AGENT_TIMEOUT_MULTIPLIER``, the task's limit is multiplied by it; a task without a limit stays
        without one. Then, when ``env`` sets ``REEF_AGENT_TIMEOUT_SECONDS``, that cap is the limit of a task without
        one and caps any other. A limit that either variable sets goes to Harbor's ``override_timeout_sec``, the
        command timeout and the cloud sandbox lifetime."""
        tree_dir = directory / "tree"
        HarnessTree(self.files).write(tree_dir)
        cap = agent_timeout_seconds(self.env)
        multiplier = agent_timeout_multiplier(self.env)
        override_timeout: float | None = None
        if cap is not None or multiplier is not None:
            task_timeout = None if task_directory is None else task_agent_timeout_seconds(task_directory)
            if task_timeout is not None and multiplier is not None:
                task_timeout *= multiplier
            if cap is not None:
                override_timeout = cap if task_timeout is None else min(task_timeout, cap)
            elif multiplier is not None:
                override_timeout = task_timeout
        command_timeout = TREE_AGENT_TIMEOUT_S if override_timeout is None else float(math.ceil(override_timeout))
        config = tree_agent(
            get_adapter(self.adapter),
            api=self.api,
            tree_dir=tree_dir,
            files_dir=directory / "rendered",
            timeout=command_timeout,
            bridge=bridge,
            env=self.env,
        )
        if override_timeout is not None:
            return {**config, "override_timeout_sec": override_timeout}
        return config

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {"adapter": self.adapter, "api": self.api, "files": dict(self.files)}
        if self.env:
            value["env"] = dict(self.env)
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> TreeHarness:
        """The tree harness of the JSON object that ``to_json`` gave. Raise ``MessageError`` for another value."""
        try:
            # A rollout stored before a tree harness had an env has none.
            env = read_text_map(value, "env") if "env" in value else {}
            return cls(read_text(value, "adapter"), read_text(value, "api"), read_text_map(value, "files"), env)
        except (TypeError, ValueError) as error:
            raise MessageError(f"tree: {error}") from error


@dataclass(frozen=True)
class EvaluationRollout(Message):
    """The payload of an ``evaluation_rollout`` item, and of the ``evaluation_task_template`` item of its task: one
    rollout of an evaluation.

    Exactly one of ``agent`` and ``tree`` is not null, and both keys are always present. An item that an older Reef
    queued has no ``log_probs``, ``owner``, ``requires_prepared_templates`` or ``task_digest``.

    JSON keys:

    - ``scenario`` (string): the non-empty name of the scenario of the evaluation.
    - ``evaluation_id`` (string): the non-empty ID of the evaluation.
    - ``artifact_id`` (string): the non-empty ID of the candidate artifact that the rollout evaluates.
    - ``component`` (string): the non-empty name of the component of the scenario's artifacts that the candidate is.
    - ``task_index`` (integer): the position of the task in the evaluation's task list, from 0.
    - ``task_name`` (string): the non-empty name of the task.
    - ``repeat`` (integer): the number of this rollout among the rollouts of its task, from 0; 0 in a template item.
    - ``model`` (object): the model that inference serves for the candidate (``PolicyModel``): ``name`` (non-empty
      string) and ``adapter`` (a non-empty string, the location of a LoRA adapter, or null).
    - ``agent`` (object or null): the Harbor agent configuration; null when ``tree`` is the harness.
    - ``environment`` (string): the non-empty Harbor environment type, such as ``docker`` or ``e2b``.
    - ``selection`` (object): the artifact selection that serves the candidate: each component name mapped to an
      artifact ID (a string).
    - ``tree`` (object or null): the harness tree (``TreeHarness``); null when ``agent`` is the harness. Its keys are
      ``adapter`` and ``api`` (non-empty strings), ``files`` (an object of path to text) and ``env`` (an object of
      variable name to text, left out when empty; missing reads as ``{}``).
    - ``log_probs`` (boolean): whether the model calls ask for log probabilities. Missing reads as false.
    - ``owner`` (string or null): on ``e2b``, the non-empty owner that the scenario's record stored when control
      accepted the evaluation; null when the record stored none, and on every other environment. Missing reads as
      null.
    - ``requires_prepared_templates`` (boolean): whether the rollout runs a trial only from its task's prepared
      templates; true only on ``e2b``. Missing reads as false.
    - ``task_digest`` (string): the lowercase hex SHA-256 of the accepted task's files. Left out when null, for work
      that pins no task files.

    Purpose: control makes it in ``ArtifactEvaluations.accept`` when it adds the rollout and template items of an
    evaluation; the evaluation service's workers and control read it from an item (``rollout_of``).
    """

    scenario: str
    evaluation_id: str
    artifact_id: str
    component: str
    task_index: int
    task_name: str
    repeat: int
    model: PolicyModel
    agent: Mapping[str, object] | None
    environment: str
    selection: Mapping[str, JsonValue]
    tree: TreeHarness | None = None
    log_probs: bool = False
    owner: str | None = None
    requires_prepared_templates: bool = False
    task_digest: str | None = None

    def __post_init__(self) -> None:
        for value, name in (
            (self.scenario, "scenario"),
            (self.evaluation_id, "evaluation_id"),
            (self.artifact_id, "artifact_id"),
            (self.component, "component"),
            (self.task_name, "task_name"),
            (self.environment, "environment"),
        ):
            require_text(value, name)
        for number, name in ((self.task_index, "task_index"), (self.repeat, "repeat")):
            if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                raise ValueError(f"{name} is a non-negative integer")
        if not isinstance(self.model, PolicyModel):
            raise TypeError("model is a PolicyModel")
        if (self.agent is None) == (self.tree is None):
            raise ValueError("a rollout's harness is exactly one of agent and tree")
        if self.agent is not None and not isinstance(self.agent, Mapping):
            raise TypeError("agent is a JSON object")
        if not isinstance(self.log_probs, bool):
            raise TypeError("log_probs is a bool")
        if self.owner is not None and (not isinstance(self.owner, str) or not self.owner):
            raise ValueError("owner is a non-empty string or None")
        if not isinstance(self.requires_prepared_templates, bool):
            raise TypeError("requires_prepared_templates is a bool")
        if self.requires_prepared_templates and self.environment != "e2b":
            raise ValueError("only a rollout on e2b requires prepared templates")
        if self.task_digest is not None and (
            not isinstance(self.task_digest, str) or FILES_DIGEST_PATTERN.fullmatch(self.task_digest) is None
        ):
            raise ValueError("task_digest must be a files digest")

    def item_id(self) -> str:
        return rollout_item_id(self.evaluation_id, self.task_index, self.repeat)

    def policy_harness(self) -> PolicyHarness:
        """The harness side of the policy that the rollout runs."""
        return agent_harness(self.agent) if self.agent is not None else cast(TreeHarness, self.tree).policy_harness()

    def to_json(self) -> dict[str, JsonValue]:
        return cast(
            dict[str, JsonValue],
            {
                "scenario": self.scenario,
                "evaluation_id": self.evaluation_id,
                "artifact_id": self.artifact_id,
                "component": self.component,
                "task_index": self.task_index,
                "task_name": self.task_name,
                "repeat": self.repeat,
                "model": self.model.to_json(),
                "agent": None if self.agent is None else dict(self.agent),
                "environment": self.environment,
                "selection": dict(self.selection),
                "tree": None if self.tree is None else self.tree.to_json(),
                "log_probs": self.log_probs,
                "owner": self.owner,
                "requires_prepared_templates": self.requires_prepared_templates,
                **({"task_digest": self.task_digest} if self.task_digest is not None else {}),
            },
        )

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        for key in ("agent", "tree"):
            # Both keys are always written, null too.
            if key not in value:
                raise MessageError(f"{key} must be a JSON object or null")
        tree = read_optional_object(value, "tree")
        try:
            return cls(
                read_text(value, "scenario"),
                read_text(value, "evaluation_id"),
                read_text(value, "artifact_id"),
                read_text(value, "component"),
                read_int(value, "task_index"),
                read_text(value, "task_name"),
                read_int(value, "repeat"),
                PolicyModel.from_json(read_object(value, "model")),
                read_optional_object(value, "agent"),
                read_text(value, "environment"),
                read_object(value, "selection"),
                None if tree is None else TreeHarness.from_json(tree),
                # A rollout that an older Reef queued asks for no log probabilities, names no owner, does not require
                # prepared templates, and pins no task files.
                read_bool(value, "log_probs", default=False),
                read_optional_text(value, "owner"),
                read_bool(value, "requires_prepared_templates", default=False),
                read_optional_text(value, "task_digest"),
            )
        except MessageError:
            raise
        except (TypeError, ValueError) as error:
            raise MessageError(str(error)) from error


def rollout_item_id(evaluation_id: str, task_index: int, repeat: int) -> str:
    """The ID of the item of rollout ``repeat`` of task ``task_index`` of an evaluation."""
    return f"{EVALUATION_ROLLOUT_KIND}:{evaluation_id}:{task_index:05d}:{repeat:05d}"


def template_item_id(evaluation_id: str, task_index: int) -> str:
    """The ID of the template item of task ``task_index`` of an evaluation."""
    return f"{TASK_TEMPLATE_KIND}:{evaluation_id}:{task_index:05d}"


def item_position(item_id: str) -> tuple[str, int, int]:
    """The evaluation ID, the task index and the repeat that ``item_id`` names: the ID of a rollout item
    (``rollout_item_id``) or of a template item (``template_item_id``), whose repeat is 0.

    The ID repeats these keys of the item's payload, so a read of items without their payload gets them too. Raise
    ``ValueError`` for an ID of another form."""
    kind, rest = item_id.split(":", 1)
    if kind == EVALUATION_ROLLOUT_KIND:
        evaluation_id, task_index, repeat = rest.rsplit(":", 2)
        return evaluation_id, int(task_index), int(repeat)
    if kind == TASK_TEMPLATE_KIND:
        evaluation_id, task_index = rest.rsplit(":", 1)
        return evaluation_id, int(task_index), 0
    raise ValueError(f"{item_id!r} is not the ID of an item of the evaluations queue")


@dataclass(frozen=True)
class RolloutResult(Message):
    """The result of a finished ``evaluation_rollout`` item: the score of the rollout.

    A result that an older Reef stored has no ``rewards``, no ``error``, no ``trial_exception`` and no
    ``truncated_calls``.

    JSON keys:

    - ``score`` (number or string): the rollout's score, a finite number, or ``"failed"`` when the rollout ran and
      gave no score (``RolloutScore``).
    - ``rewards`` (object or null): the rewards of the task's verifier (``verifier_rewards``), reward name to number,
      at most ``MAX_VERIFIER_REWARDS``; null when the verifier wrote none. A reader checks that it is an object, but
      not its values: nothing scores with them. Missing reads as null.
    - ``error`` (string or null): why a ``"failed"`` score has no value; null for a scored rollout. Missing reads as
      null.
    - ``trial_exception`` (string or null): the class name of the error that ended the trial, as Harbor recorded it,
      such as ``AgentTimeoutError`` for a scored rollout whose agent ran out of the task's time; null for a trial with
      no error and for a trial with no result file. Missing reads as null.
    - ``truncated_calls`` (integer or null): the agent calls of the attempt whose reply a token limit cut short
      (``TRUNCATED_REASONS``), among the calls of the attempt that the worker gave to the store: those that the
      attempt's ``agent_calls`` counts. Missing reads as null: the result is older than these two keys, so how its trial
      ended is unknown, and its null ``trial_exception`` does not mean "no error".

    Values: ``truncated_calls`` is None or an integer from 0. If ``truncated_calls`` is None, ``trial_exception`` is
    None too.

    Purpose: the evaluation service's ``EvaluationRolloutWorker`` stores it; control reads the score to end the
    evaluation and counts the last two keys beside it, and the rollout routes show all five keys as they are stored.
    """

    score: RolloutScore
    rewards: Mapping[str, JsonValue] | None = None
    error: str | None = None
    trial_exception: str | None = None
    truncated_calls: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.score, RolloutScore):
            raise TypeError("score is a RolloutScore")
        if self.rewards is not None and not isinstance(self.rewards, Mapping):
            raise TypeError("rewards is a mapping or None")
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError("error is a string or None")
        if self.trial_exception is not None and not isinstance(self.trial_exception, str):
            raise TypeError("trial_exception is a string or None")
        if self.truncated_calls is None:
            if self.trial_exception is not None:
                raise ValueError("a result with a trial_exception has truncated_calls")
        elif isinstance(self.truncated_calls, bool) or not isinstance(self.truncated_calls, int):
            raise TypeError("truncated_calls is an integer or None")
        elif self.truncated_calls < 0:
            raise ValueError("truncated_calls is at least 0")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "score": self.score.to_json(),
            "rewards": None if self.rewards is None else dict(self.rewards),
            "error": self.error,
            "trial_exception": self.trial_exception,
            "truncated_calls": self.truncated_calls,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        try:
            score = RolloutScore.from_json(value.get("score"))
        except ValueError as refused:
            raise MessageError(f"score: {refused}") from refused
        reason = None if value.get("error") is None else read_string(value, "error")
        trial_exception = read_optional_string(value, "trial_exception")
        truncated_calls = read_optional_int(value, "truncated_calls")
        if truncated_calls is None and trial_exception is not None:
            raise MessageError("truncated_calls: a result with a trial_exception has truncated_calls")
        return cls(score, read_optional_object(value, "rewards"), reason, trial_exception, truncated_calls)


@dataclass(frozen=True)
class TaskTemplateResult(Message):
    """The result of a finished ``evaluation_task_template`` item: the prepared images that its builder gave, if any.

    The object is ``{}`` when the builder gave no images, as for an item that an older Reef finished.
    ``task_digest`` is present exactly when ``prepared_images`` is.

    JSON keys:

    - ``prepared_images`` (list of object): the images that the trials of the task can start (``PreparedImage``),
      each with the keys ``directory``, ``source_image``, ``image``, ``template_id``, ``start`` and ``ready``. No two
      of them have the same ``directory`` and ``source_image``. Left out when null, when the builder gave none.
    - ``task_digest`` (string or null): the non-empty task digest that the builder made the images for; null when the
      task resolver gave no digest. Missing reads as null.

    Purpose: the evaluation service's ``TaskTemplateWorker`` stores it; a rollout of the task starts its images
    (``prepared_task_images``). Control reads only the item's state and error.
    """

    prepared_images: tuple[PreparedImage, ...] | None = None
    task_digest: str | None = None

    def __post_init__(self) -> None:
        images = self.prepared_images
        if images is None:
            if self.task_digest is not None:
                raise ValueError("a template result without prepared images has no task digest")
            return
        if not isinstance(images, tuple) or not all(isinstance(image, PreparedImage) for image in images):
            raise TypeError("prepared_images is a tuple of PreparedImage values")
        if len({(image.directory, image.source_image) for image in images}) != len(images):
            raise ValueError("two prepared images of a task have the same directory and source image")
        if self.task_digest is not None and (not isinstance(self.task_digest, str) or not self.task_digest):
            raise ValueError("task_digest is a non-empty string or None")

    def to_json(self) -> dict[str, JsonValue]:
        if self.prepared_images is None:
            return {}
        return {
            PREPARED_IMAGES_RESULT: cast(list[JsonValue], [image.to_json() for image in self.prepared_images]),
            PREPARED_DIGEST_RESULT: self.task_digest,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if PREPARED_IMAGES_RESULT not in value:
            return cls()
        try:
            images = prepared_images_from_json(value[PREPARED_IMAGES_RESULT])
        except ValueError as error:
            raise MessageError(f"{PREPARED_IMAGES_RESULT}: {error}") from error
        return cls(images, read_optional_text(value, PREPARED_DIGEST_RESULT))


#: The rollout items of the evaluations queue.
EVALUATION_ROLLOUT_KIND_CONTRACT = WorkKind(
    EVALUATION_ROLLOUT_KIND,
    "Run one rollout of an evaluation: run one task once with the candidate's model and the evaluation's harness, "
    "and store its score.",
    EvaluationRollout,
    RolloutResult,
    EmptyMessage,
)
#: The template items of the evaluations queue: one for each task of an evaluation on e2b.
TASK_TEMPLATE_KIND_CONTRACT = WorkKind(
    TASK_TEMPLATE_KIND,
    "Build the e2b sandbox templates of one task of an evaluation before its rollouts run; the payload is the task's "
    "first rollout.",
    EvaluationRollout,
    TaskTemplateResult,
    EmptyMessage,
)
#: The protocol of the evaluations queue.
EVALUATIONS_CONTRACT = QueueContract(
    EVALUATIONS_QUEUE,
    "The rollouts of the artifact evaluations that control accepted, and on e2b the template builds of their tasks.",
    producers=("control",),
    consumers=("evaluation",),
    kinds=(EVALUATION_ROLLOUT_KIND_CONTRACT, TASK_TEMPLATE_KIND_CONTRACT),
    metadata={
        RETRY_WAIT_METADATA: "true on a final rollout item that runs again once max_concurrent_rollouts lets it, "
        "else false or missing. Control writes it for a retry or a resume; the evaluation worker writes it when it "
        "parks a rollout that found no capacity, whose error is then 'waiting for capacity' and which waits until "
        "its available_at. Control reads it.",
        RETRY_STOP_METADATA: "on the first rollout item and each rollout item that a retry of a failure stop ran "
        "again, the number of rollouts that the stop left unstarted, which wait for a resume; false or missing "
        "otherwise. Control writes it, reads it, and sets it to false on a resume.",
        AGENT_CALLS_METADATA: "an object of each attempt, as a decimal string, to the number of agent calls that "
        "it captured; the evaluation worker writes it before the attempt ends, and readers of the kept calls "
        "check them against it (agent_calls_kept).",
    },
)


def agent_calls_kept(item: WorkItem, kept: Mapping[int, int]) -> bool:
    """Whether the data store keeps every agent call of the final rollout item ``item``: for each attempt that its
    ``AGENT_CALLS_METADATA`` counts, ``kept`` maps the attempt to at least that many kept agent calls.

    An attempt without a count captured no call, or its worker stopped before it wrote the count, or an older Reef
    ran it and kept its calls before it ended the attempt. None of them sends a call later, so it counts as complete.
    A count that is not an integer of at least 0 is no count.
    """
    counts = item.metadata.get(AGENT_CALLS_METADATA)
    if not isinstance(counts, Mapping):
        return True
    for attempt, count in counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0 or not str(attempt).isdecimal():
            continue
        if kept.get(int(attempt), 0) < count:
            return False
    return True


def rollout_of(item: WorkItem) -> EvaluationRollout:
    """The payload of ``item``, a rollout or a template item of the evaluations queue.

    Raises:
        MessageError: ``item`` is of another kind, or its payload is not a valid ``EvaluationRollout``.
    """
    rollout: EvaluationRollout = EVALUATIONS_CONTRACT.work_kind(item.kind).payload_of(item)
    return rollout


def prepared_task_images(template: WorkItem | None, task_digest: str | None) -> tuple[PreparedImage, ...]:
    """The prepared images that the template item ``template`` gives a trial of the task files ``task_digest``.

    They are the images of the item's result (``TaskTemplateResult``) when the item finished and its builder made
    them for ``task_digest``, which is not None. Every other case gives none: no item, an item that did not finish,
    an item whose builder gave none or that an older Reef finished, and images of another or an unknown version of
    the task. Raise ``MessageError`` for a finished item whose result is not valid."""
    if template is None or template.state != "finished" or task_digest is None:
        return ()
    result = TASK_TEMPLATE_KIND_CONTRACT.result_of(template)
    if result is None or result.prepared_images is None:
        return ()
    if result.task_digest != task_digest:
        logger.info("the prepared images of %s are for other task files; its trials do not start them", template.id)
        return ()
    return result.prepared_images


@dataclass(frozen=True)
class CandidateEndpoint:
    """Where one rollout reaches the candidate's model.

    Values: ``url`` is a non-empty base URL that answers the model calls of a rollout from the candidate; ``token`` is the bearer token that opens it, or None without authentication.

    Purpose: ``CandidateEndpoints.open`` makes it; the worker's rollout runner calls it.
    """

    url: str
    token: str | None


class CandidateEndpoints(ABC):
    """Opens the endpoint of a candidate artifact for the time of one rollout, and keeps the calls of the rollout.

    Purpose: an ``EvaluationRolloutWorker`` opens one around each rollout, with the value that reaches the engine
    that inference started for the candidate (``LocalCandidateEndpoints``). It keeps each call of the rollout as the
    call ends (``add_call``). A ``TaskTemplateWorker`` reads each task's directory and owner from it.
    """

    @abstractmethod
    def task_directory(self, rollout: EvaluationRollout) -> Path:
        """The Harbor task directory of ``rollout``'s task, on this process's file system."""

    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        """The resolved task directory and its stored digest, or None if unavailable for unpinned work.

        Template preparation and scoring both use this lookup. A lookup without a pin may select the
        current version on each attempt. A returned digest must identify the directory it resolved.
        An endpoint that resolves pinned work overrides this method.
        """
        if rollout.task_digest is not None:
            raise ItemFailedError("the task resolver does not support pinned task files")
        return self.task_directory(rollout), None

    @contextmanager
    def held_task_version(self, rollout: EvaluationRollout) -> Iterator[tuple[Path, str | None]]:
        """The value of ``task_version``, whose directory stays on disk until the block ends.

        A trial reads its task directory when it starts, and again when its verifier starts, which can be hours
        later. So the rollout worker holds the directory for the whole trial. The default holds nothing: it is for a
        resolver whose directories stay. An endpoint whose directories are in a cache that removes them overrides this
        method, and keeps the directory from removal in the block.
        """
        yield self.task_version(rollout)

    def task_owner(self, rollout: EvaluationRollout) -> str | None:
        """The owner that the record of ``rollout``'s scenario stores now, whose data holds the task's item; None when
        the record stores none. These endpoints read no scenario record, so the owner is None; endpoints that read
        one return its owner."""
        return None

    @abstractmethod
    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        """The endpoint of ``rollout``'s candidate, until the block ends."""

    @abstractmethod
    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        """Keep ``call``, a call of ``rollout``, as a record item in the data store
        (``reef.storage.scenario.record_items.evaluation_call_item``)."""

    @abstractmethod
    def add_trajectory(self, rollout: EvaluationRollout, trajectory: EvaluationTrajectory) -> None:
        """Keep ``trajectory``, which the verifier of ``rollout`` wrote, as a trajectory item in the data store
        (``reef.storage.scenario.record_items.evaluation_trajectory_item``)."""


class LocalCandidateEndpoints(CandidateEndpoints):
    """The candidate's model, on loopback in the process of the evaluation worker: an ``ArtifactEndpoint`` that
    sends each call to the engine that inference started, or to its scenario's runtime for an engine with no address.

    Values: ``artifacts`` finds the candidate of each rollout. ``cooldowns`` holds the rate-limit waits that the
    endpoints of all its rollouts share. Purpose: the evaluation worker opens it around each rollout.
    """

    def __init__(self, artifacts: CandidateArtifacts) -> None:
        self.artifacts = artifacts
        self.cooldowns = ProviderCooldowns()

    def task_directory(self, rollout: EvaluationRollout) -> Path:
        if rollout.task_digest is None:
            return self.artifacts.candidate_task(rollout.scenario, rollout.task_name)
        return self.artifacts.candidate_task_for_digest(rollout.scenario, rollout.task_name, rollout.task_digest)

    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        if rollout.task_digest is None:
            if type(self).task_directory is not LocalCandidateEndpoints.task_directory:
                return self.task_directory(rollout), None
            return self.artifacts.candidate_task_version(rollout.scenario, rollout.task_name)
        for base in type(self).__mro__:
            if "task_version" in base.__dict__:
                break
            if "task_directory" in base.__dict__:
                raise ItemFailedError(
                    "a custom task directory resolver must override task_version for pinned task files"
                )
        task_directory = self.artifacts.candidate_task_for_digest(
            rollout.scenario, rollout.task_name, rollout.task_digest
        )
        return task_directory, rollout.task_digest

    def task_owner(self, rollout: EvaluationRollout) -> str | None:
        return self.artifacts.task_owner(rollout.scenario)

    @contextmanager
    def held_task_version(self, rollout: EvaluationRollout) -> Iterator[tuple[Path, str | None]]:
        """The value of ``task_version``, which the task file store holds until the block ends
        (``CandidateArtifacts.hold_task``). A store with no room for the task's files makes the rollout wait: the
        trials that hold the store's directories free the room when they end."""
        try:
            task_directory, task_digest = self.task_version(rollout)
        except OSError as error:
            if error.errno not in {errno.ENOSPC, errno.EDQUOT}:
                raise
            raise ItemDeferredError(f"waiting for task file space: {error}") from error
        with self.artifacts.hold_task(task_directory):
            yield task_directory, task_digest

    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        runtime, artifact = self.artifacts.candidate(rollout.scenario, rollout.artifact_id, rollout.component)
        # Each rollout is its own conversation, also when the tasks of an evaluation start with the same messages.
        session_key = f"evaluation:{rollout.evaluation_id}:{rollout.task_index}:{rollout.repeat}"
        with ArtifactEndpoint(
            runtime, artifact, served, log_probs=rollout.log_probs, cooldowns=self.cooldowns, session_key=session_key
        ) as endpoint:
            yield CandidateEndpoint(endpoint.url, None)

    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        self.artifacts.add_evaluation_call(rollout.scenario, rollout.evaluation_id, rollout.artifact_id, call)

    def add_trajectory(self, rollout: EvaluationRollout, trajectory: EvaluationTrajectory) -> None:
        self.artifacts.add_evaluation_trajectory(rollout.scenario, rollout.evaluation_id, trajectory)


def reply_summary(path: str, reply: Mapping[str, Any]) -> tuple[int | None, int | None, str | None, int]:
    """The prompt tokens, the completion tokens, the finish reason and the number of tool calls of ``reply``, the
    200 answer to a call to ``path``.

    The fields come from an OpenAI chat completion, an OpenAI response or an Anthropic message, by ``path``. The
    prompt tokens of an Anthropic message add its cache tokens. The finish reason of an OpenAI response is the reason
    in its ``incomplete_details``, else its ``status``. A field that the reply does not hold is None, and its tool
    calls are 0; so is each field of a reply to another path.
    """
    usage = reply.get("usage")

    def tokens(*names: str) -> int | None:
        counts = [usage.get(name) for name in names] if isinstance(usage, Mapping) else []
        known = [count for count in counts if isinstance(count, int) and not isinstance(count, bool) and count >= 0]
        return sum(known) if known else None

    def reason(value: object) -> str | None:
        return value if isinstance(value, str) and value else None

    def objects(value: object) -> list[Mapping[str, Any]]:
        return [entry for entry in value if isinstance(entry, Mapping)] if isinstance(value, list) else []

    route = path.partition("?")[0]
    if route == "/v1/chat/completions":
        choices = objects(reply.get("choices"))
        choice: Mapping[str, Any] = choices[0] if choices else {}
        message = choice.get("message")
        tool_calls = message.get("tool_calls") if isinstance(message, Mapping) else None
        tool_call_count = len(tool_calls) if isinstance(tool_calls, list) else 0
        return (
            tokens("prompt_tokens"),
            tokens("completion_tokens"),
            reason(choice.get("finish_reason")),
            tool_call_count,
        )
    if route == "/v1/responses":
        details = reply.get("incomplete_details")
        finish = details.get("reason") if isinstance(details, Mapping) else reply.get("status")
        tool_call_count = sum(entry.get("type") == "function_call" for entry in objects(reply.get("output")))
        return tokens("input_tokens"), tokens("output_tokens"), reason(finish), tool_call_count
    if route == "/v1/messages":
        tool_call_count = sum(entry.get("type") == "tool_use" for entry in objects(reply.get("content")))
        prompt = tokens("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        return prompt, tokens("output_tokens"), reason(reply.get("stop_reason")), tool_call_count
    return None, None, None, 0


def evaluation_call(turn: CapturedTurn, rollout: EvaluationRollout, attempt: int, index: int) -> EvaluationCall:
    """The call ``index`` of attempt ``attempt`` of ``rollout`` that the capture proxy captured as ``turn``.

    The call started ``turn.duration_s`` seconds before the proxy captured it at ``turn.at``. Its summary fields come
    from the reply of a 200 call (``reply_summary``); a failed call has none, and 0 tool calls. The kept response has
    no ``training`` block: it holds token IDs for training, which nobody reads in a call log. A body that is not a
    JSON object is kept as None.
    """
    request = turn.request if isinstance(turn.request, Mapping) else None
    response = turn.response if isinstance(turn.response, Mapping) else None
    prompt, completion, finish, tool_calls = (
        reply_summary(turn.path, response) if turn.status == 200 and response is not None else (None, None, None, 0)
    )
    summary = EvaluationCallSummary(
        task_index=rollout.task_index,
        repeat=rollout.repeat,
        attempt=attempt,
        index=index,
        path=turn.path,
        status=turn.status,
        started_at=turn.at - turn.duration_s,
        duration_s=turn.duration_s,
        prompt_tokens=prompt,
        completion_tokens=completion,
        finish_reason=finish,
        tool_calls=tool_calls,
    )
    if response is not None and "training" in response:
        response = {key: value for key, value in response.items() if key != "training"}
    return EvaluationCall(summary, request, response)


def verifier_call(line: str, rollout: EvaluationRollout, attempt: int, index: int) -> EvaluationCall:
    """The verifier call ``index`` of attempt ``attempt`` of ``rollout`` that ``line`` of ``VERIFIER_CALLS_FILE``
    holds: ``{request, response, status, started_at, duration_s, path, label}``.

    ``request`` is a JSON object, ``response`` a JSON object or null, ``status`` an HTTP status (default 200),
    ``started_at`` and ``duration_s`` numbers of seconds, ``path`` the called path (default ``/v1/chat/completions``)
    and ``label`` a short string or absent. Other keys are ignored. The summary fields come from the response of a
    200 call (``reply_summary``). Raise ``ValueError`` or ``TypeError`` for a line that is no such call.
    """
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("a verifier call is a JSON object")
    request, response = value.get("request"), value.get("response")
    if not isinstance(request, dict) or not (response is None or isinstance(response, dict)):
        raise ValueError("a verifier call has a request object and a response object or null")
    started_at, duration_s = value.get("started_at"), value.get("duration_s")
    if not all(
        isinstance(time_s, int | float) and not isinstance(time_s, bool) for time_s in (started_at, duration_s)
    ):
        raise ValueError("a verifier call has started_at and duration_s in seconds")
    path, status = value.get("path", "/v1/chat/completions"), value.get("status", 200)
    if not isinstance(path, str):
        raise ValueError("a verifier call's path is a string")
    prompt, completion, finish, tool_calls = (
        reply_summary(path, response) if status == 200 and response is not None else (None, None, None, 0)
    )
    summary = EvaluationCallSummary(
        task_index=rollout.task_index,
        repeat=rollout.repeat,
        attempt=attempt,
        index=index,
        path=path,
        status=status,
        started_at=float(cast(float, started_at)),
        duration_s=float(cast(float, duration_s)),
        prompt_tokens=prompt,
        completion_tokens=completion,
        finish_reason=finish,
        tool_calls=tool_calls,
        caller="verifier",
        label=value.get("label"),
    )
    return EvaluationCall(summary, request, response)


def verifier_output(
    trial: Path | None, rollout: EvaluationRollout, attempt: int
) -> tuple[list[EvaluationCall], list[EvaluationTrajectory], int]:
    """The calls and trajectories that the verifier of attempt ``attempt`` of ``rollout`` wrote to
    ``VERIFIER_JUDGE_DIR`` of the trial directory ``trial``, and the number of lines and files that it skipped.

    The calls come from ``VERIFIER_CALLS_FILE``, in line order, and the trajectories from the files that match
    ``VERIFIER_TRAJECTORY_FILES``, in name order. It reads at most ``MAX_VERIFIER_BYTES`` of files and keeps at most
    ``MAX_VERIFIER_CALLS`` calls. It skips a line that is no call (``verifier_call``), a call over the limit, a file
    that is no ATIF document, a file over the byte limit and a symbolic link, which the task could point at this
    host's files. A trial without the directory, or None, has no output.
    """
    judge = None if trial is None else trial / VERIFIER_JUDGE_DIR
    if judge is None or not judge.is_dir() or judge.is_symlink():
        return [], [], 0
    calls: list[EvaluationCall] = []
    trajectories: list[EvaluationTrajectory] = []
    skipped, budget = 0, MAX_VERIFIER_BYTES
    files = [judge / VERIFIER_CALLS_FILE, *sorted(judge.glob(VERIFIER_TRAJECTORY_FILES))]
    for path in files:
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file() or path.stat().st_size > budget:
            skipped += 1
            continue
        budget -= path.stat().st_size
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.name != VERIFIER_CALLS_FILE:
            try:
                document = json.loads(text)
                trajectories.append(
                    EvaluationTrajectory(
                        rollout.task_index, rollout.repeat, attempt, len(trajectories), path.name, document
                    )
                )
            except (ValueError, TypeError):
                skipped += 1
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            if len(calls) == MAX_VERIFIER_CALLS:
                skipped += 1
                continue
            try:
                calls.append(verifier_call(line, rollout, attempt, len(calls)))
            except (ValueError, TypeError):
                skipped += 1
    return calls, trajectories, skipped


def verifier_rewards(rewards: Mapping[str, float]) -> dict[str, JsonValue] | None:
    """The rewards that a rollout keeps beside its score (RFC #1297): the first ``MAX_VERIFIER_REWARDS`` finite
    rewards of its verifier, by name, or None when the verifier wrote none. Nothing reads them to score."""
    kept = {name: value for name, value in rewards.items() if math.isfinite(value)}
    return dict(list(kept.items())[:MAX_VERIFIER_REWARDS]) or None


@dataclass(frozen=True)
class ModelCallRefusal:
    """A model call of a rollout that a provider's limit refused, as its capture shows it.

    Values: ``limit`` is the ``UpstreamLimit`` of the refusal (``refusal_limit``), ``status`` the answer's HTTP status,
    an int from 400 to 599, and ``retry_after_seconds`` the answer's ``Retry-After``, an int of at least 0, or None.
    It holds no text of the answer. Purpose: ``RolloutCalls`` makes it for each refused call (``CallRefusals``), and
    ``EvaluationRolloutWorker.score`` fails an unscored rollout with its ``reason``.
    """

    limit: UpstreamLimit
    status: int
    retry_after_seconds: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.limit, UpstreamLimit):
            raise TypeError("limit is an UpstreamLimit")
        if isinstance(self.status, bool) or not isinstance(self.status, int) or not 400 <= self.status < 600:
            raise ValueError("status is an HTTP error status from 400 to 599")
        wait = self.retry_after_seconds
        if wait is not None and (isinstance(wait, bool) or not isinstance(wait, int) or wait < 0):
            raise ValueError("retry_after_seconds is a number of seconds of at least 0, or None")

    def reason(self, refused_calls: int) -> str:
        """The error of a rollout that ``refused_calls`` refusals left with no score, this one the last of them, made
        from the fields and ``refused_calls``, an int of at least 1, alone."""
        text = (
            f"the model provider refused {refused_calls} of the rollout's model calls, the last one with HTTP "
            f"{self.status} ({self.limit.value})."
        )
        if self.retry_after_seconds is not None:
            text += f" Retry after {self.retry_after_seconds} s."
        if self.limit is UpstreamLimit.ACCESS:
            text += " Check the provider key and its permissions before retrying."
        elif self.limit is UpstreamLimit.PAYMENT and self.status == 403:
            text += " Check the provider's spending cap, or wait until it resets, before retrying."
        elif self.limit is UpstreamLimit.PAYMENT:
            text += " Check the provider balance or key limit, or reduce the request size before retrying."
        return text


class CallRefusals:
    """The refusals of one kind of a rollout's calls that leave the rollout with no score.

    Values: ``lasting`` counts the refused calls of a ``PAYMENT`` or ``ACCESS`` limit, an int of at least 0, and
    ``last_lasting`` is the last of them, None exactly when ``lasting`` is 0. An agent does not send such a call again,
    so they count whatever calls follow. ``rate`` counts the ``RATE`` refusals since the last answered call
    (``call_answered``), an int of at least 0. An agent sends such a call again on its own, so a later answer clears them. ``last`` is the
    last refusal that counts: the last ``RATE`` refusal while ``rate`` is above 0, else ``last_lasting``.

    Operations: ``add(answered, refusal)`` counts one call. A ``RATE`` refusal adds 1 to ``rate``; another refusal adds
    1 to ``lasting``; an answered call sets ``rate`` to 0; any other call changes nothing. ``error()`` is None when
    ``last`` is None, else the ``ModelCallRefusal.reason`` of ``last`` for ``lasting + rate`` refused calls.

    Purpose: ``RolloutCalls`` keeps one for all calls and one for tool-bearing calls, under its lock, and
    ``RolloutCalls.refusal`` reads its ``error``.
    """

    def __init__(self) -> None:
        self.lasting = 0
        self.rate = 0
        self.last_lasting: ModelCallRefusal | None = None
        self.last: ModelCallRefusal | None = None

    def add(self, answered: bool, refusal: ModelCallRefusal | None) -> None:
        """Count one call, ``answered`` or not, with its ``refusal`` or None."""
        if refusal is None:
            if answered:
                self.rate, self.last = 0, self.last_lasting
        elif refusal.limit is UpstreamLimit.RATE:
            self.rate += 1
            self.last = refusal
        else:
            self.lasting += 1
            self.last_lasting = self.last = refusal

    def error(self) -> str | None:
        """The error of a rollout that these refusals leave with no score, or None."""
        return None if self.last is None else self.last.reason(self.lasting + self.rate)


class PendingCalls:
    """The captured calls of one evaluation worker that the data store has not kept yet.

    Values: ``count`` is their number, an integer from 0. ``changed`` guards it and wakes the threads that wait for a
    lower count. Operations: ``add`` counts one more call; ``done`` counts one less and wakes the waiting threads;
    ``wait_at_most(limit)`` returns when ``count`` is at most ``limit``.

    Purpose: the worker gives one to each ``RolloutCalls``. A rollout that ends waits while more than
    ``MAX_PENDING_CALLS`` calls wait, and the worker's ``stop`` waits until none waits, before its process closes
    the data store.
    """

    def __init__(self) -> None:
        self.count = 0
        self.changed = threading.Condition()

    def add(self) -> None:
        with self.changed:
            self.count += 1

    def done(self) -> None:
        with self.changed:
            self.count -= 1
            self.changed.notify_all()

    def wait_at_most(self, limit: int) -> None:
        with self.changed:
            self.changed.wait_for(lambda: self.count <= limit)


class RolloutCalls(CaptureObserver):
    """Keeps each call of one attempt of an evaluation rollout in the data store, as the call ends.

    Values: ``endpoints`` keeps the calls (``CandidateEndpoints.add_call``). ``rollout`` is the rollout, and
    ``attempt`` the 1-based attempt of its work item. ``next_index`` is the number of calls captured so far, which is
    the index of the next call. ``all_answered`` counts answered calls (``call_answered``), and ``all_refusals`` holds the
    refusals that count (``CallRefusals``, of ``refusal_limit``). ``last_call_refusal`` is the ``ModelCallRefusal`` of
    the call captured last, or None. ``tool_calls_seen`` is True once a call carried a non-empty ``tools`` field
    (``has_tools``); ``tool_answered`` and ``tool_refusals`` count those tool-bearing calls alone. ``answered`` and
    ``refusal`` read the tool-bearing counts when ``tool_calls_seen`` is True, else the all-call counts, so auxiliary
    calls without tools (such as title generation) neither mask a main-loop refusal nor fail a completed main loop.
    ``service_failures`` is the number of calls that the inference service failed: an HTTP status of 500 or more, or
    a status of 200 without a complete answer, such as a stream that an error event or a closed connection ended.
    ``service_failure_seconds`` their total duration, and ``last_failed`` whether the call captured last was one.
    ``first_started_at`` and ``last_ended_at`` bound the calls in wall-clock seconds; both are None before the first.

    ``pending`` counts the calls that the data store does not keep yet, with those of the worker's other rollouts.
    ``submitted`` is the number of calls given to the writer thread, at most ``next_index``, and ``truncated`` the
    number of those whose reply a token limit cut short (``TRUNCATED_REASONS``), at most ``submitted``.

    Purpose: ``EvaluationRolloutWorker.score`` gives one to the rollout's runner, and closes it when the trial ends.
    One writer thread keeps the calls in call order, so neither the agent nor the end of the rollout waits for the
    store. The worker writes ``submitted`` as the attempt's count of agent calls (``AGENT_CALLS_METADATA``), so the
    readers of the kept calls know when they are complete. A call that the store does not keep is logged, and the
    rollout goes on.
    """

    def __init__(
        self, endpoints: CandidateEndpoints, rollout: EvaluationRollout, attempt: int, pending: PendingCalls
    ) -> None:
        self.endpoints = endpoints
        self.rollout = rollout
        self.attempt = attempt
        self.pending = pending
        self.next_index = 0
        self.submitted = 0
        self.truncated = 0
        self.all_answered = 0
        self.all_refusals = CallRefusals()
        self.last_call_refusal: ModelCallRefusal | None = None
        self.tool_calls_seen = False
        self.tool_answered = 0
        self.tool_refusals = CallRefusals()
        self.service_failures = 0
        self.service_failure_seconds = 0.0
        self.last_failed = False
        self.first_started_at: float | None = None
        self.last_ended_at: float | None = None
        self.lock = threading.Lock()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reef-evaluation-calls")

    @property
    def answered(self) -> int:
        with self.lock:
            return self.tool_answered if self.tool_calls_seen else self.all_answered

    def refusal(self, trial_failed: bool) -> str | None:
        """The error of a rollout whose score would judge the model provider rather than the model, or None.

        Each captured call is the endpoint's answer after its own tries (``ArtifactEndpoint.answer``), so each
        refusal reached the agent. A payment or access refusal counts whatever calls came after it; a rate limit
        counts only when no later call answered (``CallRefusals``). When the rollout made a tool-bearing call, only
        tool-bearing calls count. When none counts and ``trial_failed`` is True, a refusal of the last call counts."""
        with self.lock:
            error = (self.tool_refusals if self.tool_calls_seen else self.all_refusals).error()
            if error is None and trial_failed and self.last_call_refusal is not None:
                error = self.last_call_refusal.reason(1)
        return error

    def call_captured(self, turn: CapturedTurn) -> None:
        # The proxy keeps whatever JSON the endpoint answered; only an object can name a refusal.
        response = turn.response if isinstance(turn.response, Mapping) else None
        limit = refusal_limit(turn.status, response)
        error = response.get("error") if response is not None else None
        wait = error.get("retry_after_seconds") if isinstance(error, Mapping) else None
        if isinstance(wait, bool) or not isinstance(wait, int) or wait < 0:
            wait = None
        refusal = None if limit is None else ModelCallRefusal(limit, turn.status, wait)
        answered = call_answered(turn.status, turn.response, streamed=turn.client_stream)
        is_tool_call = isinstance(turn.request, dict) and has_tools(turn.request) and bool(turn.request["tools"])
        with self.lock:
            index = self.next_index
            self.next_index += 1
            self.all_answered += answered
            self.all_refusals.add(answered, refusal)
            self.last_call_refusal = refusal
            if is_tool_call:
                self.tool_calls_seen = True
                self.tool_answered += answered
                self.tool_refusals.add(answered, refusal)
            started = turn.at - turn.duration_s
            self.first_started_at = started if self.first_started_at is None else min(self.first_started_at, started)
            self.last_ended_at = turn.at if self.last_ended_at is None else max(self.last_ended_at, turn.at)
            self.last_failed = turn.status >= 500 or (turn.status == 200 and not answered)
            if self.last_failed:
                self.service_failures += 1
                self.service_failure_seconds += turn.duration_s
            call = evaluation_call(turn, self.rollout, self.attempt, index)
            self.pending.add()
            try:
                self.writer.submit(self.keep, call)
            except RuntimeError:
                # A call that ends after ``close`` is not kept, and the attempt's count leaves it out.
                self.pending.done()
                logger.warning("call %d of rollout %s ended after its trial; not kept", index, self.rollout.item_id())
                return
            self.submitted += 1
            # Only the calls that the store gets count, as in ``submitted``: the calls route lists those.
            self.truncated += call.summary.finish_reason in TRUNCATED_REASONS

    def service_failure(self) -> str | None:
        """The error of a rollout whose score would judge the inference service rather than the model, or None.

        That is a rollout whose last model call the service failed, or whose failed calls took at least
        ``SERVICE_FAILURE_SHARE`` of the time from its first call to the end of its last: the agent stopped on the
        failure, or it waited out much of its time limit for answers that did not come."""
        with self.lock:
            if not self.service_failures or self.first_started_at is None or self.last_ended_at is None:
                return None
            span = max(self.last_ended_at - self.first_started_at, 0.0)
            if not self.last_failed and self.service_failure_seconds < SERVICE_FAILURE_SHARE * span:
                return None
            last = ", the last one among them" if self.last_failed else ""
            return (
                f"the inference service failed {self.service_failures} of {self.next_index} model calls{last}, which "
                f"took {self.service_failure_seconds:.0f} s of {span:.0f} s of model calls; the rollout has no score"
            )

    def keep(self, call: EvaluationCall) -> None:
        try:
            self.endpoints.add_call(self.rollout, call)
        except Exception:
            # The call log is for people to read: a call that it misses must not change the rollout or its score.
            logger.exception("could not keep call %d of rollout %s", call.summary.index, self.rollout.item_id())
        finally:
            self.pending.done()

    def close(self) -> None:
        """Take no new call, and return while the writer thread keeps the captured ones. Wait while the worker holds
        more than ``MAX_PENDING_CALLS`` calls for the store."""
        self.writer.shutdown(wait=False)
        self.pending.wait_at_most(MAX_PENDING_CALLS)


def check_finish_timeout(on_stop: str, finish_timeout_s: object, *, prefix: str = "") -> None:
    """Raise ``ValueError`` unless ``finish_timeout_s`` is None, or ``on_stop`` is ``finish`` and ``finish_timeout_s``
    is an int or float, not a bool, above 0 and at most ``threading.TIMEOUT_MAX``: the longest wait of the timer that
    ends it. ``prefix`` starts the name of each setting in the message, such as ``evaluation.``."""
    if finish_timeout_s is None:
        return
    if on_stop != "finish":
        raise ValueError(f"{prefix}finish_timeout_s needs {prefix}on_stop: finish")
    if (
        isinstance(finish_timeout_s, bool)
        or not isinstance(finish_timeout_s, (int, float))
        # A comparison, not math.isfinite: it refuses NaN and infinity, and does not overflow on a large int.
        or not 0 < finish_timeout_s <= threading.TIMEOUT_MAX
    ):
        raise ValueError(
            f"{prefix}finish_timeout_s is a number of seconds above 0 and at most {threading.TIMEOUT_MAX:.0f}"
        )


Result = TypeVar("Result")


async def run_while_held(work: Awaitable[Result], lease_lost: threading.Event, stopped: threading.Event) -> Result:
    """Run ``work`` of a rollout and return its result. When ``lease_lost`` or ``stopped`` is set first, cancel
    ``work``, so that Harbor stops a trial and its sandbox, or a template build stops. Then raise
    ``WorkLeaseLostError`` for ``lease_lost``: a client cancelled the rollout, or another worker took it. Raise
    ``WorkerStoppedError`` for ``stopped`` alone: the worker stops, and the rollout goes back to the queue. Work that
    had already ended when ``stopped`` alone is seen keeps its result. A process that ends with a trial still running
    leaves the trial's sandbox running, so a stopping worker does not wait for the trial."""
    run = asyncio.ensure_future(work)
    while not lease_lost.is_set() and not stopped.is_set():
        done, _ = await asyncio.wait({run}, timeout=LEASE_CHECK_S)
        if done:
            return run.result()
    if run.done() and not run.cancelled() and not lease_lost.is_set():
        # The work ended before the stop could cancel it; the queue still fences the result to the lease holder.
        return run.result()
    run.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await run
    if lease_lost.is_set():
        raise WorkLeaseLostError("the evaluation worker lost its lease")
    raise WorkerStoppedError


class EvaluationRolloutWorker(QueueWorker):
    """The worker of the evaluation service.

    Values: as ``QueueWorker``, on the rollouts of the evaluations queue, with one rollout in each slot;
    ``endpoints`` opens the candidate's model for each rollout; ``lab`` runs each Harbor trial, None for reef-eval's
    lab; ``trial_observer`` reads each trial before its directory is removed, None for none; ``agent_host`` is the
    address at which a task's container reaches this host. ``on_stop`` is one of ``ON_STOP_CHOICES``: what the worker
    does with the rollouts that run when it begins to stop (``begin_stop``). With ``requeue``, it cancels each one and
    gives it back to the queue. With ``finish``, it takes no new rollout, and ``stop`` returns when each running one
    has finished, so a process that a scale-down or a deploy stops loses no work in its grace period.
    ``finish_timeout_s`` is None, or, with ``finish`` only, a positive number of seconds: the time from the first
    ``begin_stop`` to the cancellation of the rollouts that still run (``cancel_rollouts``). Each of those goes back
    to the queue, as with ``requeue``; a rollout whose trial has ended keeps its result. A failed rollout is retried: a
    trial fails for reasons outside its input, such as a sandbox that did not start. A rollout of a harness tree whose
    task needs what the tree's agent does not give it (``task_agent_tools``) fails for good, and so does a rollout
    that requires prepared templates when its task's template item did not finish, one whose sandbox request the
    sandbox service refused as invalid, and one that a provider's limit left with no score (``score``). A rollout
    whose sandbox found no capacity waits outside the queue (``ItemDeferredError``, ``defer``), and the worker goes on
    with other rollouts.

    Purpose: the evaluation service starts one (``start``), lets it begin to stop as soon as the process begins to
    stop (``begin_stop``), and stops it (``stop``).
    """

    permanent_errors = ()

    def __init__(
        self,
        queue: WorkQueue,
        endpoints: CandidateEndpoints,
        *,
        worker_id: str,
        lab: TaskLab | None = None,
        trial_observer: TrialObserver | None = None,
        agent_host: str = DEFAULT_AGENT_HOST,
        poll_seconds: float = 0.5,
        slots: int = 1,
        on_stop: str = "requeue",
        finish_timeout_s: float | None = None,
    ) -> None:
        if on_stop not in ON_STOP_CHOICES:
            raise ValueError(f"on_stop must be one of {', '.join(ON_STOP_CHOICES)}, not {on_stop!r}")
        check_finish_timeout(on_stop, finish_timeout_s)
        super().__init__(
            queue,
            EVALUATIONS_QUEUE,
            [EVALUATION_ROLLOUT_KIND],
            worker_id=worker_id,
            poll_seconds=poll_seconds,
            slots=slots,
        )
        self.endpoints = endpoints
        self.lab = lab
        self.trial_observer = trial_observer
        self.agent_host = agent_host
        self.on_stop = on_stop
        self.finish_timeout_s = finish_timeout_s
        #: The event that cancels the running rollouts: the worker's stop with ``requeue``; with ``finish``, the end of
        #: ``finish_timeout_s``, and never without it.
        self.rollouts_cancelled = self.stopped if on_stop == "requeue" else threading.Event()
        #: The timer that ends ``finish_timeout_s``, from the first ``begin_stop`` until ``stop`` returns; else None.
        self.cancel_timer: threading.Timer | None = None
        #: Makes ``begin_stop`` one step, so that two calls start one timer.
        self.stop_lock = threading.Lock()
        #: The captured calls of this worker's rollouts that the data store does not keep yet.
        self.pending_calls = PendingCalls()

    def start(self) -> None:
        if self.thread is None:
            # A worker that starts again after a stop runs its rollouts to the end again.
            self.rollouts_cancelled.clear()
        super().start()

    def begin_stop(self) -> None:
        """Take no new rollout. With ``requeue``, cancel the running rollouts now. With ``finish_timeout_s``, start a
        timer that cancels the rollouts that still run that many seconds after the first call (``cancel_rollouts``).
        A later call does not move that time."""
        with self.stop_lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
            if self.finish_timeout_s is None:
                return
            timer = threading.Timer(self.finish_timeout_s, self.cancel_rollouts)
            timer.daemon = True
            timer.start()
            # Only a started timer is kept, so that ``stop`` joins a thread that runs.
            self.cancel_timer = timer
        logger.info(
            "evaluation worker %s takes no new rollout; it cancels the rollouts that still run in %.0f s",
            self.worker_id,
            self.finish_timeout_s,
        )

    def cancel_rollouts(self) -> None:
        """Cancel the rollouts that still run at the end of ``finish_timeout_s``. Each one stops its trial and goes
        back to the queue (``run_while_held``), and another worker starts it again."""
        logger.warning(
            "evaluation worker %s cancels the rollouts that still run %.0f s after its stop began",
            self.worker_id,
            self.finish_timeout_s,
        )
        self.rollouts_cancelled.set()

    def stop(self) -> None:
        """Begin to stop (``begin_stop``), wait until each running rollout has finished or gone back to the queue,
        wait until the data store keeps each captured call (``pending_calls``), and end the timer of
        ``finish_timeout_s``."""
        self.begin_stop()
        super().stop()
        # The rollouts ended without waiting for their calls; the store keeps the last of them before it closes.
        if self.pending_calls.count:
            logger.info("evaluation worker %s waits for %d calls to be kept", self.worker_id, self.pending_calls.count)
        self.pending_calls.wait_at_most(0)
        with self.stop_lock:
            timer, self.cancel_timer = self.cancel_timer, None
        if timer is not None:
            timer.cancel()
            timer.join()

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        return self.score(rollout_of(item), lease_lost, item.attempt_count).to_json()

    def defer(self, item: WorkItem, reason: str) -> None:
        """Park ``item``, a rollout that found no capacity, outside the queue, in one change of the queue.

        The item is given back as ``QueueWorker.defer`` gives it back: the attempt does not count, its deferral count
        grows, and its ``available_at`` is the end of its wait (``deferral_seconds``). In the same change it becomes
        final with ``CAPACITY_WAIT_ERROR`` and ``RETRY_WAIT_METADATA`` (``WorkQueue.give_back`` with ``final``): no
        worker takes it, and it holds no place of its evaluation's ``max_concurrent_rollouts``, so a ready rollout of
        the evaluation can run meanwhile. Control queues it again once its wait ended and the limit lets it
        (``EvaluationResults.settle``). The log keeps ``reason``. When the worker no longer holds the item, a cancel
        or another worker has it, and nothing changes."""
        delay_seconds = self.deferral_seconds(item)
        logger.info("worker %s parks %s for %.0f s: %s", self.worker_id, item.id, delay_seconds, reason.strip())
        try:
            self.queue.give_back(
                EVALUATIONS_QUEUE,
                item.id,
                self.worker_id,
                available_at=time.time() + delay_seconds,
                error=CAPACITY_WAIT_ERROR,
                deferred=True,
                claim=item,
                final=True,
                metadata={RETRY_WAIT_METADATA: True},
            )
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def served_candidate(self, rollout: EvaluationRollout, lease_lost: threading.Event) -> ServedArtifact | None:
        """Ask inference to serve the candidate of ``rollout``, wait until it is ready, and return the value that
        reaches it: None for a runtime with no address. Raise ``ReefError`` when inference fails or takes too long, so
        that the rollout fails and does not score 0.

        The serve items of one candidate run one at a time, in order: the rollouts of an evaluation wait for one start
        and do not fill each serving slot of inference with the same start. A rollout that stops waiting cancels its
        item, so that inference does not start the candidate for a rollout that is gone."""
        item_id = f"{SERVE_ARTIFACT_KIND}:{uuid.uuid4().hex}"
        candidate = ServeArtifactRequest(ArtifactSelection.from_dict(rollout.selection), rollout.component)
        serial_key = f"{SERVE_ARTIFACT_KIND}:{rollout.scenario}:{rollout.artifact_id}"
        self.queue.append(
            SERVE_ARTIFACT_KIND_CONTRACT.new_work(
                SERVING_QUEUE, item_id, rollout.scenario, SERVE_ARTIFACT_KIND, candidate, serial_key=serial_key
            )
        )
        item = None
        deadline = time.monotonic() + SERVE_WAIT_S
        try:
            while time.monotonic() < deadline:
                if self.rollouts_cancelled.is_set():
                    raise WorkerStoppedError
                if lease_lost.is_set():
                    raise WorkLeaseLostError("the evaluation worker lost its lease")
                item = self.queue.read(SERVING_QUEUE, item_id)
                if item is not None and item.final:
                    if item.state != "finished":
                        raise ReefError(f"inference could not serve artifact {rollout.artifact_id}: {item.error}")
                    result = SERVE_ARTIFACT_KIND_CONTRACT.result_of(item)
                    if result is None:
                        raise ReefError(f"inference finished serving artifact {rollout.artifact_id} with no result")
                    return result.served
                time.sleep(SERVE_POLL_S)
            raise ReefError(f"inference did not serve artifact {rollout.artifact_id} in {SERVE_WAIT_S:.0f} s")
        finally:
            if item is None or not item.final:
                try:
                    self.queue.cancel(
                        SERVING_QUEUE, item_id, "the evaluation rollout stopped waiting for the candidate"
                    )
                except self.queue.unavailable_errors:
                    # The outage that ended the wait can also prevent cancellation. Keep the wait's error.
                    logger.exception("could not cancel abandoned candidate serving item %s", item_id)

    def score(self, rollout: EvaluationRollout, lease_lost: threading.Event, attempt: int) -> RolloutResult:
        """Run ``rollout`` once, when its candidate is ready, and return its result: its score, the rewards of its
        verifier (``verifier_rewards``), the reason of a failed score (None for a scored rollout), the class of the
        error that ended its trial, and the count of its truncated agent calls. ``attempt`` is the
        1-based attempt of the rollout's work item; the rollout's calls are kept under it (``RolloutCalls``).

        A rollout that requires prepared templates runs only when its task's template item finished, and its trial
        builds no template. Else it fails for good with the template item's error, before its candidate is served.
        On e2b, the trial starts the prepared images of the finished template item (``prepared_task_images``). The
        endpoints hold the task directory from the start of the trial to the end of its verifier (``held_task_version``).

        A sandbox capacity refusal raises ``ItemDeferredError``. An invalid sandbox request fails the rollout.
        Both leave the score unset, even if the agent already called the model.

        When a provider's limit refused a model call that reached the agent (``RolloutCalls.refusal``), the rollout
        fails for good with no score: for payment or access, also when later calls were answered; for a rate limit,
        only when no later call was answered. When a rollout makes tool-bearing calls, a refused last call without
        tools fails only a trial that failed with an error. When the inference service failed its model calls
        (``RolloutCalls.service_failure``), the attempt fails with no score, and the rollout is retried as any other
        failed attempt."""
        template = (
            self.queue.read(EVALUATIONS_QUEUE, template_item_id(rollout.evaluation_id, rollout.task_index))
            if rollout.environment == "e2b"
            else None
        )
        if rollout.requires_prepared_templates:
            unprepared = f"the templates of task {rollout.task_name!r} were not prepared"
            if template is None:
                raise ItemFailedError(f"{unprepared}: the queue no longer holds its template item")
            if template.state != "finished":
                raise ItemFailedError(f"{unprepared}: {template.error or f'its template item is {template.state}'}")
        # The trial reads the task directory again when its verifier starts, so the directory stays until it ends.
        with self.endpoints.held_task_version(rollout) as (task_directory, task_digest):
            if rollout.task_digest is not None and task_digest != rollout.task_digest:
                raise ItemFailedError("the task resolver returned different files from the pinned version")
            prepared_images = prepared_task_images(template, task_digest)
            if rollout.tree is not None:
                # A retry runs the same task with the same tree, so a task that asks for what the tree's agent cannot
                # give fails for good, before its candidate is served.
                tools = task_agent_tools(get_adapter(rollout.tree.adapter), task_directory)
                if tools:
                    raise ItemFailedError(
                        f"task {rollout.task_name!r} needs {', '.join(tools)}, which adapter {rollout.tree.adapter!r} "
                        "does not give its agent"
                    )
            served = self.served_candidate(rollout, lease_lost)
            # A tree in a remote environment reaches the capture proxy through the bridge, on loopback (RFC #986).
            bridged = rollout.tree is not None and rollout.environment != "docker"
            calls = RolloutCalls(self.endpoints, rollout, attempt, self.pending_calls)
            with (
                tempfile.TemporaryDirectory(prefix="reef-evaluation-") as work,
                self.endpoints.open(rollout, served) as endpoint,
            ):
                runner = TaskRolloutRunner(
                    reef_url=endpoint.url,
                    scenario=rollout.scenario,
                    model=rollout.model.name,
                    model_adapter=rollout.model.adapter,
                    token=endpoint.token,
                    work_dir=Path(work),
                    agent=(
                        rollout.tree.agent(Path(work), bridge=bridged, task_directory=task_directory)
                        if rollout.tree is not None
                        else rollout.agent
                    ),
                    # A tree's agent on Docker runs in the task's container, which reaches the capture proxy at this address.
                    agent_host=None if rollout.tree is None or bridged else self.agent_host,
                    environment=rollout.environment,
                    is_reporting=False,
                    is_unrecorded=True,
                    concurrency=1,
                    lab=self.lab,
                    capture_observer=calls,
                    # ``calls`` keeps each call as it lands, so the runner keeps no call body: an agent's request holds
                    # the whole conversation so far, and a long rollout's bodies reached hundreds of MiB.
                    keeps_turns=False,
                    # Managed trials use the prepared template or its verified image.
                    builds_templates=not rollout.requires_prepared_templates,
                    task_images=TaskImages.of_task(task_directory, prepared_images) if prepared_images else None,
                )
                request = RolloutRequest(runner.harness, runner.policy_model, str(task_directory))
                try:
                    [result] = asyncio.run(
                        run_while_held(
                            runner.run_rollouts_async([request], asyncio.Semaphore(1)),
                            lease_lost,
                            self.rollouts_cancelled,
                        )
                    )
                finally:
                    calls.close()
                    self.write_agent_calls(rollout, attempt, calls.submitted)
                # The trial directory is under ``work``, so read it before the block removes it.
                trial = trial_directory(result.trial_uri)
                self.keep_verifier_output(rollout, attempt, trial)
                # A trial that the sandbox service refused for want of capacity waits in the queue for capacity and runs
                # again, and the attempt does not count. That holds also after the agent called the model: a separate
                # verifier that found no sandbox gave no score of the candidate. A sandbox request that the service
                # refused as invalid fails the same way again, so the rollout fails for good, with the service's reason
                # and no score.
                exception_type = trial_exception_type(result.trial_uri)
                self.observe_trial(
                    rollout,
                    EvaluationTrial(
                        rollout.scenario,
                        rollout.evaluation_id,
                        rollout.task_index,
                        rollout.task_name,
                        rollout.repeat,
                        attempt,
                        trial,
                        result.error,
                        deferred=exception_type in SANDBOX_CAPACITY_ERRORS,
                    ),
                )
                if exception_type in SANDBOX_CAPACITY_ERRORS:
                    raise ItemDeferredError(f"waiting for sandbox capacity: {result.error}")
                if exception_type in SANDBOX_REQUEST_ERRORS:
                    raise ItemFailedError(f"the sandbox service refused the sandbox: {result.error}")
                # A required tool-less agent step (such as a native sub-agent with ``tools: []``) fails the trial
                # with ``result.error``, so a refusal of the last call counts then.
                refusal = calls.refusal(trial_failed=bool(result.error))
                if refusal is not None:
                    # The agent met a provider refusal, so a score, 0 above all, would judge the provider, and a new
                    # sandbox at once would meet the same refusal.
                    raise ItemFailedError(refusal)
                service_failure = calls.service_failure()
                if service_failure is not None:
                    # The agent stopped on a failed call or lost much of its time to them, so a score, 0 above all, would
                    # judge the service. Another attempt can find the service well again.
                    raise ReefError(service_failure)
                if not calls.answered:
                    # A verifier can write a reward with no call, so that reward says nothing of the candidate's model. A
                    # trial whose sandbox did not start makes no call either, so the attempt fails with the reason, and
                    # the rollout is retried as any other failed attempt.
                    raise ReefError(f"the rollout reached no model: {result.error or 'the agent made no model call'}")
                score = runner.rollout_score(result)
                if score.is_failed:
                    # The rollout's item finishes with this score, so the item has no error; keep the reason in the result.
                    return RolloutResult(score, None, result.error, exception_type, calls.truncated)
                # A trial that ended with an error can still have a score: the verifier scores what an agent left when
                # it ran out of time. The class of the error stays with the score, so a reader can count such rollouts.
                return RolloutResult(score, verifier_rewards(result.rewards), None, exception_type, calls.truncated)

    def write_agent_calls(self, rollout: EvaluationRollout, attempt: int, count: int) -> None:
        """Write that attempt ``attempt`` of ``rollout`` captured ``count`` agent calls (``AGENT_CALLS_METADATA``),
        before the attempt ends. It writes with no lease: a worker that lost its lease still counts its own attempt.
        A failed write is logged; a reader then takes the kept calls of the attempt as complete."""
        try:
            found = self.queue.read_items(EVALUATIONS_QUEUE, [rollout.item_id()], payload=False)
            if not found:
                return
            item = found[0]
            stored = item.metadata.get(AGENT_CALLS_METADATA)
            counts = dict(stored) if isinstance(stored, Mapping) else {}
            counts[str(attempt)] = count
            self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, AGENT_CALLS_METADATA, counts)
        except Exception:
            logger.exception("could not count the agent calls of attempt %d of rollout %s", attempt, rollout.item_id())

    def observe_trial(self, rollout: EvaluationRollout, trial: EvaluationTrial) -> None:
        """Give ``trial`` of ``rollout`` to the trial observer, when there is one. Its failure is logged, and the
        rollout and its score do not change."""
        if self.trial_observer is None:
            return
        try:
            self.trial_observer.observe(trial)
        except Exception:
            logger.exception("the trial observer failed on rollout %s", rollout.item_id())

    def keep_verifier_output(self, rollout: EvaluationRollout, attempt: int, trial: Path | None) -> None:
        """Keep the calls and trajectories that the verifier of attempt ``attempt`` of ``rollout`` wrote to the trial
        directory ``trial`` (``verifier_output``). They are for people to read, so a file that Reef cannot read, or a
        call or trajectory that it cannot keep, is logged, and the rollout and its score do not change."""
        try:
            calls, trajectories, skipped = verifier_output(trial, rollout, attempt)
        except OSError:
            logger.exception("could not read the verifier output of rollout %s", rollout.item_id())
            return
        if skipped:
            logger.warning("skipped %d verifier lines or files of rollout %s", skipped, rollout.item_id())
        for call in calls:
            try:
                self.endpoints.add_call(rollout, call)
            except Exception:
                logger.exception(
                    "could not keep verifier call %d of rollout %s", call.summary.index, rollout.item_id()
                )
        for trajectory in trajectories:
            try:
                self.endpoints.add_trajectory(rollout, trajectory)
            except Exception:
                logger.exception(
                    "could not keep verifier trajectory %s of rollout %s", trajectory.name, rollout.item_id()
                )


class TaskTemplateWorker(QueueWorker):
    """The worker that builds the sandbox templates of the tasks of evaluations on e2b.

    Values: as ``QueueWorker``, on the template items of the evaluations queue (``TASK_TEMPLATE_KIND``), with one
    item in each slot. An item's payload is the payload of the task's first rollout (``EvaluationRollout``).
    ``endpoints`` gives each task's directory and the owner that the scenario's record stores now, and ``builder``
    makes the task's templates ready for that owner (``TaskTemplateBuilder.build_for_version``). An item whose payload
    names an owner fails for good, with no build, when the record stores another owner or none. An item that an older
    Reef queued names no owner, so the record's owner alone counts. Every failure of a build is retryable, until the
    item uses up its attempts. Control adds a task's rollouts once its item is final, also when the build failed. The
    trial then builds the template itself, and its failure is the rollout's failure; but a rollout that requires
    prepared templates fails with the item's error, and runs no trial. When the builder gives prepared images, the item
    finishes with them and the task digest that the builder got (``TaskTemplateResult``); else with an empty result. The trials of that digest start the images (``prepared_task_images``).

    Purpose: the evaluation service starts one beside its ``EvaluationRolloutWorker``. A wait for a template builder
    then holds a slot of this worker, not a rollout slot of the evaluation or a sandbox slot.
    """

    permanent_errors = ()

    def __init__(
        self,
        queue: WorkQueue,
        endpoints: CandidateEndpoints,
        builder: TaskTemplateBuilder,
        *,
        worker_id: str,
        poll_seconds: float = 0.5,
        slots: int = 1,
    ) -> None:
        super().__init__(
            queue,
            EVALUATIONS_QUEUE,
            [TASK_TEMPLATE_KIND],
            worker_id=worker_id,
            poll_seconds=poll_seconds,
            slots=slots,
        )
        self.endpoints = endpoints
        self.builder = builder

    def begin_stop(self) -> None:
        """Take no new template item, and cancel the running builds now: each one goes back to the queue."""
        self.stopped.set()

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        deadline = time.monotonic() + TEMPLATE_WAIT_S
        rollout = rollout_of(item)
        owner = self.endpoints.task_owner(rollout)
        if rollout.owner is not None and owner != rollout.owner:
            # The scenario was replaced by one of another owner, or removed: its templates are not this item's.
            found = "no owner" if owner is None else f"the owner {owner!r}"
            raise ItemFailedError(
                f"scenario {rollout.scenario!r} has {found} now, not {rollout.owner!r}, the owner of the evaluation's "
                f"tasks: the templates of task {rollout.task_name!r} are not built for another owner"
            )
        if rollout.task_digest is not None and not self.builder.supports_pinned_versions():
            raise ItemFailedError("the template builder does not support pinned task files")
        task_directory, task_digest = self.endpoints.task_version(rollout)
        if rollout.task_digest is not None and task_digest != rollout.task_digest:
            raise ItemFailedError("the task resolver returned different files from the pinned version")
        images = asyncio.run(
            run_while_held(
                self.build_task_template(owner, rollout, task_directory, task_digest, deadline),
                lease_lost,
                self.stopped,
            )
        )
        if images is None:
            return TaskTemplateResult().to_json()
        return TaskTemplateResult(images, task_digest).to_json()

    async def build_task_template(
        self,
        owner: str | None,
        rollout: EvaluationRollout,
        task_directory: Path,
        task_digest: str | None,
        deadline: float,
    ) -> tuple[PreparedImage, ...] | None:
        """Build the templates for the resolved task version within the attempt's monotonic deadline.

        Lookup, builder calls and waits share this deadline. The builder can return verified images or None.
        Retry capacity timeouts within the remaining time. Expiry, another build error or invalid descriptors fail
        this queue attempt.
        """
        retry_seconds = TEMPLATE_FIRST_RETRY_S
        last_refusal = None
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                while time.monotonic() < deadline:
                    try:
                        images = await self.builder.build_for_version(
                            owner, rollout.scenario, rollout.task_name, task_directory, task_digest=task_digest
                        )
                    except TimeoutError as error:
                        last_refusal = error
                        if time.monotonic() >= deadline:
                            break
                        logger.info(
                            "the template of task %r is not ready; waiting again: %s", rollout.task_name, error
                        )
                        await asyncio.sleep(retry_seconds * random.uniform(0.5, 1.0))
                        retry_seconds = min(TEMPLATE_MAX_RETRY_S, retry_seconds * 2)
                        continue
                    # A builder can suppress cancellation or return before the loop delivers it.
                    if time.monotonic() < deadline:
                        return None if images is None else prepared_images_from_json(images)
                    break
        except TimeoutError:
            pass
        message = f"the template of task {rollout.task_name!r} was not ready after {TEMPLATE_WAIT_S:.0f} s"
        if last_refusal is not None:
            message += f": {last_refusal}"
        raise ReefError(message) from last_refusal


__all__ = [
    "AGENT_CALLS_METADATA",
    "AGENT_TIMEOUT_ENV",
    "CAPACITY_WAIT_ERROR",
    "EVALUATIONS_CONTRACT",
    "EVALUATIONS_QUEUE",
    "EVALUATION_ROLLOUT_KIND",
    "EVALUATION_ROLLOUT_KIND_CONTRACT",
    "MAX_PENDING_CALLS",
    "MAX_VERIFIER_BYTES",
    "MAX_VERIFIER_CALLS",
    "PREPARED_DIGEST_RESULT",
    "PREPARED_IMAGES_RESULT",
    "RETRY_STOP_METADATA",
    "RETRY_WAIT_METADATA",
    "TASK_TEMPLATE_KIND",
    "TASK_TEMPLATE_KIND_CONTRACT",
    "TRUNCATED_REASONS",
    "VERIFIER_CALLS_FILE",
    "VERIFIER_JUDGE_DIR",
    "VERIFIER_TRAJECTORY_FILES",
    "CandidateEndpoint",
    "CandidateEndpoints",
    "EvaluationRollout",
    "EvaluationRolloutWorker",
    "LocalCandidateEndpoints",
    "ModelCallRefusal",
    "PendingCalls",
    "RolloutCalls",
    "RolloutResult",
    "TaskTemplateResult",
    "TaskTemplateWorker",
    "TreeHarness",
    "agent_calls_kept",
    "agent_harness",
    "agent_timeout_seconds",
    "check_finish_timeout",
    "evaluation_call",
    "harbor_agent",
    "item_position",
    "prepared_task_images",
    "reply_summary",
    "rollout_item_id",
    "rollout_of",
    "template_item_id",
    "verifier_call",
    "verifier_output",
]
