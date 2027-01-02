"""A training component's own Harbor rollouts of a task job's tasks.

A task job holds ``TaskSample`` values. For each rollout, ``TaskRolloutRunner`` runs the agent in the task's
sandbox, and the task's verifier scores the rollout. Each model call goes through the runner's capture proxy to a
``ChatEndpoint`` on this host. The endpoint answers each call with the component's ``RolloutChat``, which samples
the weights that the job trains and returns the training capture. The capture stays in this process
(``TrainingCaptures``): the agent gets the plain chat completion, and ``TrainingRolloutRunner`` joins the capture to
the rollout's turn. Each rollout that ran assembles into one or more training rows (``rollout_rows``): a call whose prompt
does not extend the calls before it starts another row. Reef's serving takes no part.

Tinker runs ``rollouts_per_task`` rollouts of each task before it trains (``run_train_tasks``), and answers on its
sampler (``reef.train.tinker_backend.rollouts``). On Slime, each rollout is one generate step of Slime's own training
loop (``reef.train.slime_backend.rollouts``).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from reef_client.sse import synthesize_sse_events

from reef.core.errors import inference_aborted
from reef.core.evaluation.policy import RolloutRequest
from reef.core.evaluation.requests import rename_legacy_sandbox_key
from reef.core.http.wire import parse_content_length
from reef.execution.sandbox.task_environment import task_images_from_environ
from reef.harness.harbor.rollouts import RolloutRow, TaskLab, TaskRolloutError, TaskRolloutRunner
from reef.protocol.base import finite_float
from reef.protocol.evaluation.scores import RolloutScores
from reef.protocol.headers import TAG_HEADER_PREFIX
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.protocol.samples.generator import TaskRollout
from reef.protocol.training.job_data import group_attempts
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings, recorded_training
from reef.train.component import JobFailedWithMetricsError

logger = logging.getLogger(__name__)

#: The scenario name that rollout calls carry; the endpoint serves no scenario and ignores it.
ROLLOUT_SCENARIO = "task-rollout"
#: The header that names the rollout of a model call: ``TaskRolloutRunner`` tags each call with its rollout ID.
ROLLOUT_ID_HEADER = f"{TAG_HEADER_PREFIX}rollout"
#: The OpenAI chat route that an agent's model calls take; the rollout chats answer it.
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
#: The error recorded when a rollout has no finite primary verifier reward.
NO_VERIFIER_REWARD_ERROR = "the verifier returned no finite primary reward"


@dataclass(frozen=True)
class HarborSettings:
    """How a training component runs Harbor rollouts of a task job's tasks.

    Values: ``agent`` is a Harbor agent config with ``{model}``, ``{base_url}`` and ``{api_key}`` placeholders, or None
    for the component's default agent (Slime's ``TRAINING_AGENT``, otherwise ``TaskRolloutRunner``'s default).
    ``sandbox`` is a non-empty Harbor environment type, the provider of the task sandboxes, such as ``docker``, ``e2b``
    or ``modal``. ``agent_host`` is the host at which an agent in the sandbox reaches the host that runs the rollouts,
    or None for an agent on that host. ``concurrency`` is a positive int, the rollouts in flight.
    ``verifier_timeout_reward`` is the reward of a rollout whose verifier timed out, or None to leave it unscored.
    ``scaffold_tolerance`` is a non-negative int, the most tokens at the end of a prompt that the next prompt's history
    may drop (a thinking template's scaffold) while the rollout stays in one training row.
    ``max_failed_fraction`` is the largest fraction of the job's rollouts that may fail, a finite number greater than
    0 and less than 1, or None for no limit. Purpose: a training component makes it from its own job parameters, and
    reads it where it runs the rollouts.
    """

    agent: Mapping[str, Any] | None = None
    sandbox: str = "docker"
    agent_host: str | None = None
    concurrency: int = 2
    verifier_timeout_reward: float | None = None
    scaffold_tolerance: int = 8
    max_failed_fraction: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for name, value, least in (
            ("concurrency", self.concurrency, 1),
            ("scaffold_tolerance", self.scaffold_tolerance, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(f"{name} must be an int of at least {least}, got {value!r}")
        if self.agent is not None and not isinstance(self.agent, Mapping):
            raise ValueError("agent must be a Harbor agent config object")
        if not isinstance(self.sandbox, str) or not self.sandbox:
            raise ValueError("sandbox must be a non-empty Harbor environment type")
        if self.agent_host is not None and (not isinstance(self.agent_host, str) or not self.agent_host):
            raise ValueError("agent_host must be a non-empty host or None")
        reward = self.verifier_timeout_reward
        if reward is not None and finite_float(reward) is None:
            raise ValueError("verifier_timeout_reward must be a finite number or None")
        fraction = self.max_failed_fraction
        # The range check also refuses NaN and infinity, and compares an int too large for a float exactly.
        if fraction is not None and (
            isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1
        ):
            raise ValueError(f"max_failed_fraction must be a number between 0 and 1, or None, got {fraction!r}")


@dataclass(frozen=True)
class RolloutTokens:
    """The response tokens of one task rollout that ran, and how many of them train.

    Values: ``task`` is the name of the rollout's task. ``response_tokens`` is a non-negative int, the tokens that the
    rollout's calls sampled (the length of each call's loss mask). ``trained_tokens`` is an int from 0 to
    ``response_tokens``, the tokens of them that the job trains (the sum of the loss masks of the rollout's rows):
    all of them, or 0 when the rollout has no row, a row over the job's ``max_tokens``, or a
    task's group that does not train. ``assembled`` holds exactly when the rollout's calls assemble into rows
    (``rollout_rows``); ``trained_tokens`` is 0 when it does not. Purpose: ``run_train_tasks`` makes one for each
    rollout that ran; ``TaskJobRollouts.metrics`` reports them in the job's metrics, and a training component keeps
    them with the job's rollouts.
    """

    task: str
    response_tokens: int
    trained_tokens: int
    assembled: bool

    def __post_init__(self) -> None:
        if not isinstance(self.task, str) or not self.task:
            raise ValueError("RolloutTokens.task must be a non-empty task name")
        counts = (self.response_tokens, self.trained_tokens)
        if any(isinstance(count, bool) or not isinstance(count, int) for count in counts):
            raise TypeError("RolloutTokens counts tokens as ints")
        if not isinstance(self.assembled, bool):
            raise TypeError("RolloutTokens.assembled is a bool")
        if not 0 <= self.trained_tokens <= self.response_tokens:
            raise ValueError("RolloutTokens.trained_tokens must be from 0 to response_tokens")
        if not self.assembled and self.trained_tokens:
            raise ValueError("a rollout that does not assemble trains no tokens")


@dataclass(frozen=True)
class RolloutSettings(HarborSettings):
    """``HarborSettings`` of a component that runs a fixed number of rollouts of each task before it trains.

    Values: every value of ``HarborSettings`` with ``rollouts_per_task``, an int of at least 2, the group of one task.
    ``step_deadline_seconds`` is a positive finite number, the seconds after which no further task starts
    (``run_task_batches``), or None for no limit.
    Purpose: Tinker makes it from its ``rollout`` job parameter; ``run_train_tasks`` runs it.
    """

    rollouts_per_task: int = field(kw_only=True)
    step_deadline_seconds: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        count = self.rollouts_per_task
        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise ValueError(f"rollouts_per_task must be an int of at least 2, got {count!r}")
        deadline = self.step_deadline_seconds
        if deadline is not None and (finite_float(deadline) is None or deadline <= 0):
            raise ValueError("step_deadline_seconds must be a positive finite number or None")
        super().__post_init__()


def task_rollout_settings[T: HarborSettings](parameters: Mapping[str, Any], name: str, settings_type: type[T]) -> T:
    """The ``name`` parameter of a task job's ``parameters``, as ``settings_type``.

    A job queued before the rename of ``environment`` to ``sandbox`` names the old key; it reads as ``sandbox``
    (``rename_legacy_sandbox_key``). Raise ``ValueError`` when the parameter is missing or no object, names a key
    that ``settings_type`` has no field for, leaves out a required field, or has an invalid value.
    """
    value = parameters.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"a task job needs the {name} parameter as an object")
    value = rename_legacy_sandbox_key(value)
    unknown = set(value) - set(settings_type.__dataclass_fields__)
    if unknown:
        raise ValueError(f"the {name} parameter takes no {sorted(unknown)}")
    try:
        return settings_type(**value)
    except TypeError as exc:
        raise ValueError(f"the {name} parameter is incomplete: {exc}") from exc


class TooManyRolloutsFailedError(JobFailedWithMetricsError):
    """More of a task job's rollouts failed than its ``max_failed_fraction`` allows.

    Values: the message gives the failed and total rollouts and the limit. It holds no rollout's error, because the
    job's error becomes the result of each task of the job. ``metrics`` carries the rollout metrics without the keys
    that count trained samples and tokens (``TRAINING_METRICS``). So ``rollout_rewards`` names each task of the job
    with the rewards that its rollouts earned.
    Purpose: ``run_train_tasks`` raises it before training (the job trains nothing); ``SlimeJobRunner.run_slime_loop``
    raises it before training the refused rollout and adds ``trained_steps`` for any earlier completed rollouts.
    """

    #: The keys of ``TaskJobRollouts.metrics`` that count what a job trains; a refused job reports none of them.
    TRAINING_METRICS = frozenset(
        {
            "rollout_samples",
            "rollout_rows",
            "multi_row_rollouts",
            "rollout_tokens",
            "rollout_trained_tokens",
            "unrenderable_samples",
        }
    )


@dataclass(frozen=True)
class TaskJobRollouts:
    """The rollouts of one task job.

    Values: ``samples`` holds the training rows of the groups that train, each group contiguous, every row with the
    ``group_id`` of its task. The rows of one rollout are the segments of one attempt (``group_attempts``), and a
    group has at least two rollouts. ``scores`` holds the score of each rollout, by task name, in run order; each group names
    a task of ``scores``. ``tokens`` holds the ``RolloutTokens`` of each rollout that ran, in the order of ``scores``.
    ``left_out`` is a non-negative int, the rows left out because a row of their rollout is longer than the job's ``max_tokens``.
    Purpose: ``run_train_tasks`` makes it; the component trains ``samples`` and reports ``metrics`` in the job's
    metrics.
    """

    samples: tuple[TrajectorySample, ...]
    scores: RolloutScores
    tokens: tuple[RolloutTokens, ...]
    left_out: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.left_out, bool) or not isinstance(self.left_out, int) or self.left_out < 0:
            raise ValueError("TaskJobRollouts.left_out must be a non-negative int")
        if any(not isinstance(sample, TrajectorySample) for sample in self.samples):
            raise TypeError("task rollouts train trajectories")
        if not isinstance(self.scores, RolloutScores):
            raise TypeError("TaskJobRollouts.scores must be RolloutScores")
        if any(not isinstance(item, RolloutTokens) for item in self.tokens):
            raise TypeError("TaskJobRollouts.tokens must hold RolloutTokens")
        ran = [task for task, scores in self.scores.tasks for score in scores if not score.is_failed]
        if [item.task for item in self.tokens] != ran:
            raise ValueError("TaskJobRollouts.tokens holds the tokens of each rollout that ran, in run order")
        names = {task for task, _ in self.scores.tasks}
        groups: dict[str, list[TrajectorySample]] = {}
        previous = None
        for sample in self.samples:
            group = sample.group_id
            if group is None or (group != previous and (group in groups or group not in names)):
                raise ValueError("each task's samples form one contiguous group named by a task of the scores")
            groups.setdefault(group, []).append(sample)
            previous = group
        if any(len(group_attempts(rows)) < 2 for rows in groups.values()):
            raise ValueError("a task's group trains only with two or more rollouts")

    def rewards(self) -> dict[str, tuple[float, ...]]:
        """Each task's rewards of the rollouts that did not fail, in run order."""
        return {
            task: tuple(score.value for score in scores if score.value is not None)
            for task, scores in self.scores.tasks
        }

    def metrics(self) -> dict[str, object]:
        """The job metrics of these rollouts.

        ``rollout_rewards`` maps each task to its rewards (``rewards``), ``rollout_samples`` counts the rollouts that
        train, ``rollout_rows`` their training rows, and ``multi_row_rollouts`` those with more than one row.
        ``removed_rollouts`` counts the rollouts that give no row: those that failed in the infrastructure and
        those whose calls do not assemble, as on Slime. ``failed_rollouts`` counts the rollouts with no
        score, and ``scored_share`` is the share of the rollouts that have one. ``rollout_tokens`` maps each task to the
        ``response_tokens`` and ``trained_tokens`` of each of its rollouts that ran, in run order, and
        ``rollout_response_tokens`` and ``rollout_trained_tokens`` are their sums over the job.
        ``unrenderable_samples`` counts the rows left out for their length (``left_out``), when there are any.
        """
        rollouts = sum(len(scores) for _, scores in self.scores.tasks)
        attempts = group_attempts(self.samples)
        by_task: dict[str, list[dict[str, int]]] = {name: [] for name, _ in self.scores.tasks}
        for item in self.tokens:
            by_task[item.task].append({"response_tokens": item.response_tokens, "trained_tokens": item.trained_tokens})
        return {
            "rollout_rewards": {name: list(values) for name, values in self.rewards().items()},
            "rollout_samples": len(attempts),
            "rollout_rows": len(self.samples),
            "multi_row_rollouts": sum(len(attempt) > 1 for attempt in attempts),
            "removed_rollouts": rollouts - sum(item.assembled for item in self.tokens),
            "failed_rollouts": self.scores.failed_count(),
            "scored_share": self.scores.scored_share(),
            "rollout_tokens": by_task,
            "rollout_response_tokens": sum(item.response_tokens for item in self.tokens),
            "rollout_trained_tokens": sum(item.trained_tokens for item in self.tokens),
            **({"unrenderable_samples": self.left_out} if self.left_out else {}),
        }


class RolloutChat(ABC):
    """What answers the model calls of one task job's rollouts, at the weights that the job trains.

    ``answer`` maps one request, its ``path`` (such as ``/v1/chat/completions``) and its decoded JSON body
    ``payload``, to a status and a JSON body. A body of status 200 is the provider's response, with an ``id`` that no
    other answer has and the private ``training`` capture that the sample assembly reads; any other status is an
    error body. ``answer`` may run on several threads at once. Purpose: a training component makes one per job;
    ``ChatEndpoint`` serves it.
    """

    @abstractmethod
    def answer(self, path: str, payload: Any) -> tuple[int, Mapping[str, Any]]: ...


class TrainingCaptures:
    """The training captures of the model calls of the open rollouts of one job, kept in this process.

    Values: ``rollouts`` maps the ID of each open rollout to its captures. These map the ``id`` of each chat completion
    that the rollout's calls got to the ``training`` block of that answer. A rollout is open from ``open`` to ``close``.
    Purpose: ``ChatEndpoint`` keeps the block of each answer here, so the answer reaches the agent without it.
    ``TrainingRolloutRunner`` opens each rollout, and joins the captures to the rollout's turns when it closes it. Each
    method changes a dictionary in one atomic step, so the threads of the endpoints need no lock.
    """

    def __init__(self) -> None:
        self.rollouts: dict[str, dict[str, Mapping[str, Any]]] = {}

    def open(self, rollout_id: str) -> None:
        self.rollouts[rollout_id] = {}

    def keep(self, rollout_id: str, completion: Mapping[str, Any]) -> dict[str, Any]:
        """Keep the ``training`` block of ``completion``, the answer to a call of ``rollout_id``, and return the
        completion without it. A rollout that is not open, such as one whose agent ended during the call, keeps
        nothing."""
        captures = self.rollouts.get(rollout_id)
        if captures is not None:
            captures[completion["id"]] = completion["training"]
        return {name: value for name, value in completion.items() if name != "training"}

    def close(self, rollout_id: str) -> dict[str, Mapping[str, Any]]:
        """Close ``rollout_id``, an open rollout, and return its captures by completion ID."""
        return self.rollouts.pop(rollout_id)


class ChatEndpoint:
    """An HTTP endpoint on loopback that answers every POST with one ``RolloutChat``, for the rollouts of one job.

    An answer of status 200 leaves its ``training`` capture in ``captures``, under the rollout that the call's
    ``ROLLOUT_ID_HEADER`` names, before the client gets the plain completion. ``captures`` are those of the job's other
    endpoints, or None for captures of its own. A call that asks for a stream (``"stream": true``) and is answered gets
    the completion as a Chat Completions stream (``synthesize_sse_events``): the chat answers whole, so this endpoint
    makes the stream, and the rollout's proxy passes it on unchanged and captures the answer that it adds up to. A
    request that is not JSON gets 400. The server runs on its own threads, so an agent that blocks the rollout's event
    loop cannot block it. Use it as a context manager: it binds its loopback port and sets ``url`` when it is entered,
    and closes the port when it exits.
    """

    def __init__(self, chat: RolloutChat, captures: TrainingCaptures | None = None) -> None:
        self.chat = chat
        self.captures = TrainingCaptures() if captures is None else captures
        self.server: ThreadingHTTPServer | None = None
        self.url = ""

    def __enter__(self) -> ChatEndpoint:
        chat, captures = self.chat, self.captures

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                try:
                    length = parse_content_length(self.headers)
                except ValueError as exc:
                    self.close_connection = True
                    self.reply(400, {"error": {"message": str(exc)}})
                    return
                try:
                    payload = json.loads((self.rfile.read(length) if length else b"") or b"{}")
                except json.JSONDecodeError as exc:
                    self.reply(400, {"error": {"message": f"the request is not JSON: {exc}"}})
                    return
                status, body = chat.answer(self.path, payload)
                if status == 200:
                    body = captures.keep(self.headers.get(ROLLOUT_ID_HEADER, ""), body)
                if status == 200 and isinstance(payload, Mapping) and payload.get("stream") is True:
                    self.stream(body)
                else:
                    self.reply(status, body)

            def stream(self, body: Mapping[str, Any]) -> None:
                data = "".join(synthesize_sse_events(dict(body), include_usage=True)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def reply(self, status: int, body: Mapping[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, name="task-rollout-chat", daemon=True).start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


class TrainingRolloutRunner(TaskRolloutRunner):
    """Runs the rollouts of one task job, whose turns carry the training capture of each call.

    It is the ``TaskRolloutRunner`` of the job's ``settings`` for the scenario ``ROLLOUT_SCENARIO``: it reports nothing,
    Reef keeps no record of its calls, and each rollout keeps its ``turns``. ``endpoint`` answers the model calls. A
    rollout with an ``inference_url`` of its own needs the URL of an endpoint that shares ``endpoint.captures``. The
    agent is the one of ``settings``, else ``agent``, else the runner's default. The rollouts start the prepared images
    that the deployment names for the tasks, when it names them (``task_images_from_environ``).
    Purpose: ``run_train_tasks`` and Slime's ``HarborRolloutSession`` run the rollouts of a job with it.
    """

    def __init__(
        self,
        settings: HarborSettings,
        endpoint: ChatEndpoint,
        *,
        model: str,
        work_dir: Path,
        lab: TaskLab | None,
        agent: Mapping[str, object] | None = None,
        model_adapter: str | None = None,
    ) -> None:
        super().__init__(
            reef_url=endpoint.url,
            scenario=ROLLOUT_SCENARIO,
            model=model,
            work_dir=work_dir,
            agent=agent if settings.agent is None else settings.agent,
            agent_host=settings.agent_host,
            environment=settings.sandbox,
            is_reporting=False,
            is_unrecorded=True,
            verifier_timeout_reward=settings.verifier_timeout_reward,
            lab=lab,
            concurrency=settings.concurrency,
            model_adapter=model_adapter,
            task_images=task_images_from_environ(settings.sandbox, os.environ),
        )
        self.captures = endpoint.captures

    async def captured_trial(
        self,
        task_path: Path,
        model: str,
        rollout_id: str,
        tags: Mapping[str, str],
        overrides: Mapping[str, object],
        inference_url: str | None,
    ) -> tuple[RolloutRow, list[dict[str, Any]]]:
        """``TaskRolloutRunner.captured_trial``, with the training capture of each call in its response.

        Each turn whose response has the ``id`` of a capture gets it back, also when the call is not answered, so that
        an engine abort that only the capture reports counts (``aborted_calls``). An answered call whose capture reports
        an engine abort is not answered (``call_answered``). Raise ``TaskRolloutError`` when an answered call has no
        capture: a rollout never trains without one of its calls.
        """
        self.captures.open(rollout_id)
        try:
            row, turns = await super().captured_trial(task_path, model, rollout_id, tags, overrides, inference_url)
        finally:
            captures = self.captures.close(rollout_id)
        for turn in turns:
            completion = turn["response"]
            training = captures.get(str(completion.get("id"))) if isinstance(completion, Mapping) else None
            if training is not None:
                turn["response"] = {**completion, "training": training}
                turn["answered"] = turn["answered"] and not inference_aborted(turn["response"])
            elif turn["answered"]:
                raise TaskRolloutError(f"the model call {completion['id']} has no training capture")
        return row, turns


def task_name(task: TaskSample) -> str:
    """The name of a task: its generated name, else its directory's name."""
    identity = task.metadata.get("task")
    if isinstance(identity, Mapping) and isinstance(identity.get("name"), str) and identity["name"]:
        return identity["name"]
    return task.task_path.name


def training_rollout(rollout: TaskRollout) -> TaskRollout:
    """``rollout`` as training reads it, with ``reward`` None when training must not use its score.

    The reward becomes None, and ``error`` keeps its reason or gets one, when a status of ``model_call_statuses`` is
    401 or 402, when the last of them is 403, 429 or 5xx, when any call of the rollout reports an engine abort
    (``aborted_calls``), or when the last status is 200 and that call is not answered (``model_calls_answered``: its
    stream ended without a complete answer). A rollout that has no reward and no error gets the error that the
    verifier gave no score. Every other rollout comes back unchanged; ``rewards`` never changes.
    """
    statuses = rollout.model_call_statuses
    for status in reversed(statuses):
        if status in (401, 402):
            return replace(
                rollout, reward=None, error=rollout.error or f"the model provider refused a call with HTTP {status}"
            )
    if statuses and (statuses[-1] in (403, 429) or statuses[-1] >= 500):
        return replace(
            rollout, reward=None, error=rollout.error or f"the final model call returned HTTP {statuses[-1]}"
        )
    if rollout.aborted_calls:
        return replace(rollout, reward=None, error=rollout.error or "the model aborted a response")
    if statuses and statuses[-1] == 200 and not rollout.model_calls_answered[-1]:
        return replace(
            rollout, reward=None, error=rollout.error or "the final model call ended without a complete answer"
        )
    if rollout.reward is None and not rollout.error:
        return replace(rollout, error=NO_VERIFIER_REWARD_ERROR)
    return rollout


def rollout_rows(
    rollout: TaskRollout, group: str, assembly: SampleAssembly, start: str
) -> tuple[TrajectorySample, ...]:
    """The training rows of one rollout in ``group``, or none when it has no calls, an aborted call, or calls that do
    not assemble (``make_policy_rows``).

    Each call sampled the weights ``start``, so each turn's record names ``start`` as its ``artifact_id``: the
    turns of one rollout are one policy. A rollout without a reward produces no row.
    """
    if rollout.reward is None or not rollout.turns or rollout.aborted_calls:
        return ()
    inferences = tuple(
        AgentRecord.create(
            scenario=ROLLOUT_SCENARIO,
            request_type=RequestType.INFERENCE,
            payload={**turn.request, "response": dict(turn.response), "artifact_id": start},
            artifact_id=start,
        )
        for turn in rollout.turns
    )
    try:
        rows = assembly.assemble(inferences, rollout.reward, source_id=rollout.rollout_id)
    except ValueError as exc:
        logger.warning("rollout %s of task %s does not assemble: %s", rollout.rollout_id, group, exc)
        return ()
    return tuple(replace(row, group_id=group, source_agent_record_ids=()) for row in rows)


def rollout_assembly(settings: HarborSettings) -> SampleAssembly:
    """The assembly of a task rollout's model calls into training rows, as ``rollout_rows`` reads it."""
    return SampleAssembly(
        SampleAssemblySettings(
            accept_multi_turn_policy_samples=True,
            scaffold_tolerance=settings.scaffold_tolerance,
        )
    )


def run_task_batches(
    runner: TaskRolloutRunner, tasks: Sequence[TaskSample], settings: RolloutSettings
) -> tuple[list[TaskSample], list[TaskRollout]]:
    """Run ``settings.rollouts_per_task`` rollouts of each task with ``runner``, in task order.

    Each free slot starts the next rollout. With ``settings.step_deadline_seconds``, check the deadline
    before starting a new task after the first. The tasks that ran and their rollouts come back in task order,
    ``rollouts_per_task`` contiguous rollouts for each. Failures of ``runner`` propagate.
    """
    requests = [
        RolloutRequest(runner.harness, runner.policy_model, str(task.task_path))
        for task in tasks
        for _ in range(settings.rollouts_per_task)
    ]
    if settings.step_deadline_seconds is None:
        return list(tasks), runner.run_rollouts(requests)
    deadline = time.monotonic() + settings.step_deadline_seconds
    completed = runner.run_rollouts(
        requests, group_size=settings.rollouts_per_task, admit_next=lambda: time.monotonic() < deadline
    )
    count = len(completed) // settings.rollouts_per_task
    if count < len(tasks):
        logger.warning(
            "Harbor step deadline (%.2fs) reached after %d/%d tasks; skipping %d remaining tasks",
            settings.step_deadline_seconds,
            count,
            len(tasks),
            len(tasks) - count,
        )
    return list(tasks[:count]), completed


def task_group(
    name: str,
    rollouts: Sequence[TaskRollout],
    assembly: SampleAssembly,
    start: str,
    max_tokens: int | None,
) -> tuple[list[TrajectorySample], list[RolloutTokens], int]:
    """The training group of the task ``name`` from its ``rollouts`` (as ``training_rollout`` reads them).

    Each rollout that is not an infrastructure failure assembles into training rows (``rollout_rows``). A rollout
    with a row whose targets, every token but the first, are more than ``max_tokens`` is left out before the group
    forms: Tinker refuses a whole optimizer step for one such row. Output: the rows of the rollouts that fit when they
    are at least two, else an empty list, because a group of fewer than two rollouts has no relative reward; the
    ``RolloutTokens`` of each rollout that ran, in order; and the count of rows left out. It raises nothing for a rollout that does not assemble.
    """
    assembled: list[tuple[TaskRollout, tuple[TrajectorySample, ...], bool]] = []
    for rollout in rollouts:
        if rollout.is_infrastructure_failure:
            continue
        rows = rollout_rows(rollout, name, assembly, start)
        is_fitting = max_tokens is None or all(len(row.training["tokens"]) - 1 <= max_tokens for row in rows)
        assembled.append((rollout, rows, is_fitting))
    fitting = [rows for _, rows, is_fitting in assembled if rows and is_fitting]
    left_out = sum(len(rows) for _, rows, is_fitting in assembled if not is_fitting)
    trains = len(fitting) >= 2
    tokens: list[RolloutTokens] = []
    for rollout, rows, is_fitting in assembled:
        sampled = sum(
            len(recorded_training({"response": turn.response}).get("loss_mask", ())) for turn in rollout.turns
        )
        trained = sum(sum(row.training.get("loss_mask", [])) for row in rows) if is_fitting and trains else 0
        tokens.append(RolloutTokens(name, sampled, trained, assembled=bool(rows)))
    return ([row for rows in fitting for row in rows] if trains else []), tokens, left_out


def run_train_tasks(
    tasks: Sequence[TaskSample],
    settings: RolloutSettings,
    chat: RolloutChat,
    *,
    model: str,
    work_dir: Path,
    start: str,
    model_adapter: str | None = None,
    lab: TaskLab | None = None,
    max_tokens: int | None = None,
) -> TaskJobRollouts:
    """Run ``settings.rollouts_per_task`` rollouts of each task, answering their model calls with ``chat``.

    ``model`` is the model name the agent sends, and ``model_adapter`` the adapter it names, or None. ``start`` is
    the job's ``start``, the weights that ``chat`` samples; each sample names it as its ``artifact_id``.
    ``lab`` runs each rollout; None is reef-eval's Harbor lab under ``work_dir``. ``max_tokens`` is the most tokens a
    row's targets, every token but the first, may have, or None for no bound: a rollout with a longer row is left out
    before its task's group forms. The result counts the tokens of each rollout that ran (``RolloutTokens``). When more than
    ``settings.max_failed_fraction`` of the rollouts have no score, raise ``TooManyRolloutsFailedError`` with the
    rollout metrics of a job that trains nothing.
    """
    assembly = rollout_assembly(settings)
    with ChatEndpoint(chat) as endpoint:
        runner = TrainingRolloutRunner(
            settings, endpoint, model=model, work_dir=work_dir, lab=lab, model_adapter=model_adapter
        )
        executed_tasks, completed = run_task_batches(runner, tasks, settings)
    rollouts = [training_rollout(rollout) for rollout in completed]
    per_task = settings.rollouts_per_task
    samples: list[TrajectorySample] = []
    tokens: list[RolloutTokens] = []
    left_out = 0
    for index, task in enumerate(executed_tasks):
        group, group_tokens, group_left_out = task_group(
            task_name(task), rollouts[index * per_task : (index + 1) * per_task], assembly, start, max_tokens
        )
        samples.extend(group)
        tokens.extend(group_tokens)
        left_out += group_left_out
    scores = RolloutScores.by_task(
        [task_name(task) for task in executed_tasks], [runner.rollout_score(rollout) for rollout in rollouts]
    )
    result = TaskJobRollouts(tuple(samples), scores, tuple(tokens), left_out)
    limit = settings.max_failed_fraction
    failed = scores.failed_count()
    if limit is not None and failed / len(rollouts) > limit:
        # Each rollout's error stays in its trial: the job's error is the reason of every task of the job.
        raise TooManyRolloutsFailedError(
            f"too many rollouts failed: {failed} of {len(rollouts)} ({failed / len(rollouts):.0%}), "
            f"over the limit of {limit:.0%}",
            {
                key: value
                for key, value in result.metrics().items()
                if key not in TooManyRolloutsFailedError.TRAINING_METRICS
            },
        )
    return result
