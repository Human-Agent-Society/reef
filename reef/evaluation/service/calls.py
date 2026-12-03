"""The model calls of an evaluation rollout: the agent's calls as they end, and the calls of the task's verifier.

``RolloutCalls`` keeps each call that the capture proxy captured, in the data store, as the call ends. It counts the
calls that a provider's limit refused (``CallRefusals``, ``ModelCallRefusal``) and the calls that the inference
service failed, so that the worker gives no score that judges the provider or the service. ``PendingCalls`` bounds
the calls that one worker holds for the store. After each attempt, ``verifier_output`` reads the model calls and
trajectories that the task's verifier wrote to ``/logs/verifier/judge/`` (RFC #1293).
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from reef_client.serve import CapturedTurn, has_tools

from reef.core.errors import UpstreamLimit
from reef.core.evaluation import EvaluationCall, EvaluationCallSummary, EvaluationTrajectory
from reef.core.trajectory.payloads import TRUNCATED_FINISH_REASONS
from reef.evaluation.service.artifact_endpoint import refusal_limit
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.evaluation.service.messages import EvaluationRollout
from reef.harness.capture import CaptureObserver, call_answered
from reef.storage.coordination.work_queue import JsonValue

logger = logging.getLogger(__name__)

#: The most captured calls that one evaluation worker holds for the data store. A rollout that ends waits while its
#: worker holds more, so the memory of the calls stays bounded when the store is slower than the agents.
MAX_PENDING_CALLS = 1000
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
#: Provider error codes that indicate a fatal payment, quota, or auth refusal on any turn.
FATAL_PROVIDER_CODES = frozenset(
    {
        "budget_exceeded",
        "expired_key",
        "insufficient_quota",
        "openrouter_credits",
        "openrouter_key_limit",
        "openrouter_guardrail_budget",
        "openrouter_workspace_budget",
    }
)
#: Provider error codes that indicate a transient/retryable refusal rather than a fatal quota/auth stop.
RETRY_PROVIDER_CODES = frozenset(
    {
        "openrouter_in_flight_budget",
        "auth_provider_unavailable",
        "no_db_connection",
    }
)
#: HTTP statuses classified as fatal provider payment/auth refusals.
FATAL_AUTH_OR_PAYMENT_STATUSES = frozenset({401, 402, 403})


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


@dataclass
class RolloutCallMetrics:
    """Structured per-rollout call outcome counters across all turns."""

    total_calls: int = 0
    succeeded_calls: int = 0
    fatal_auth_or_payment_calls: int = 0
    throttled_calls: int = 0
    server_or_transport_errors: int = 0
    failed_call_seconds: float = 0.0
    total_call_seconds: float = 0.0

    def record(self, outcome: Literal["ok", "fatal", "throttled", "service_failure"], duration_s: float) -> None:
        self.total_calls += 1
        self.total_call_seconds += duration_s
        if outcome == "ok":
            self.succeeded_calls += 1
            return
        self.failed_call_seconds += duration_s
        if outcome == "fatal":
            self.fatal_auth_or_payment_calls += 1
        elif outcome == "throttled":
            self.throttled_calls += 1
        else:
            self.server_or_transport_errors += 1


def classify_call_outcome(
    status: int | None, error_code: str | None, limit: UpstreamLimit | None = None
) -> Literal["ok", "fatal", "throttled", "service_failure"]:
    """Classify a model call outcome strictly from structured HTTP status, error code, and ``UpstreamLimit``."""
    if error_code in FATAL_PROVIDER_CODES:
        return "fatal"
    if error_code in RETRY_PROVIDER_CODES:
        return "throttled" if status == 429 else "service_failure"
    if limit is UpstreamLimit.PAYMENT:
        return "fatal"
    if limit is UpstreamLimit.RATE or status == 429:
        return "throttled"
    if status is None or status >= 500 or status in {408, 425}:
        return "service_failure"
    if status in FATAL_AUTH_OR_PAYMENT_STATUSES:
        return "fatal"
    return "ok"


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
    number of those whose reply a token limit cut short (``TRUNCATED_FINISH_REASONS``), at most ``submitted``.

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
        self.all_fatal_refusal: ModelCallRefusal | None = None
        self.all_fatal_status: int | None = None
        self.all_metrics = RolloutCallMetrics()
        self.last_call_refusal: ModelCallRefusal | None = None
        self.tool_calls_seen = False
        self.tool_answered = 0
        self.tool_refusals = CallRefusals()
        self.tool_fatal_refusal: ModelCallRefusal | None = None
        self.tool_fatal_status: int | None = None
        self.tool_metrics = RolloutCallMetrics()
        self.service_failures = 0
        self.service_failure_seconds = 0.0
        self.last_failed = False
        self.throttled_calls = 0
        self.throttled_seconds = 0.0
        self.last_throttled = False
        self.first_started_at: float | None = None
        self.last_ended_at: float | None = None
        self.lock = threading.Lock()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reef-evaluation-calls")

    @property
    def answered(self) -> int:
        with self.lock:
            return self.tool_answered if self.tool_calls_seen else self.all_answered

    @property
    def fatal_refusal(self) -> ModelCallRefusal | None:
        with self.lock:
            return self.tool_fatal_refusal if self.tool_calls_seen else self.all_fatal_refusal

    @property
    def fatal_status(self) -> int | None:
        with self.lock:
            return self.tool_fatal_status if self.tool_calls_seen else self.all_fatal_status

    @property
    def metrics(self) -> RolloutCallMetrics:
        with self.lock:
            return self.tool_metrics if self.tool_calls_seen else self.all_metrics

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
        error_code = error.get("code") if isinstance(error, Mapping) else None
        error_code = error_code if isinstance(error_code, str) else None
        wait = error.get("retry_after_seconds") if isinstance(error, Mapping) else None
        if isinstance(wait, bool) or not isinstance(wait, int) or wait < 0:
            wait = None
        refusal = None if limit is None else ModelCallRefusal(limit, turn.status, wait)
        outcome = classify_call_outcome(turn.status, error_code, limit)
        fatal = refusal if refusal is not None and refusal.limit is not UpstreamLimit.RATE else None
        fatal_http = turn.status if outcome == "fatal" and fatal is None else None
        answered = call_answered(turn.status, turn.response, streamed=turn.client_stream)
        is_tool_call = isinstance(turn.request, dict) and has_tools(turn.request) and bool(turn.request["tools"])
        with self.lock:
            index = self.next_index
            self.next_index += 1
            self.all_answered += answered
            self.all_refusals.add(answered, refusal)
            if fatal is not None and self.all_fatal_refusal is None:
                self.all_fatal_refusal = fatal
            if fatal_http is not None and self.all_fatal_status is None:
                self.all_fatal_status = fatal_http
            self.all_metrics.record(outcome, turn.duration_s)
            self.last_call_refusal = refusal
            if is_tool_call:
                self.tool_calls_seen = True
                self.tool_answered += answered
                self.tool_refusals.add(answered, refusal)
                if fatal is not None and self.tool_fatal_refusal is None:
                    self.tool_fatal_refusal = fatal
                if fatal_http is not None and self.tool_fatal_status is None:
                    self.tool_fatal_status = fatal_http
                self.tool_metrics.record(outcome, turn.duration_s)
            started = turn.at - turn.duration_s
            self.first_started_at = started if self.first_started_at is None else min(self.first_started_at, started)
            self.last_ended_at = turn.at if self.last_ended_at is None else max(self.last_ended_at, turn.at)
            self.last_failed = turn.status >= 500 or (turn.status == 200 and not answered)
            if self.last_failed:
                self.service_failures += 1
                self.service_failure_seconds += turn.duration_s
            self.last_throttled = outcome == "throttled"
            if self.last_throttled:
                self.throttled_calls += 1
                self.throttled_seconds += turn.duration_s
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
            self.truncated += call.summary.finish_reason in TRUNCATED_FINISH_REASONS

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

    def throttle_failure(self) -> str | None:
        """The error of a rollout whose sustained rate-limit throttling took at least ``SERVICE_FAILURE_SHARE`` of
        model-call time (or ended on a throttle), or None."""
        with self.lock:
            if not self.throttled_calls or self.first_started_at is None or self.last_ended_at is None:
                return None
            span = max(self.last_ended_at - self.first_started_at, 0.0)
            if not self.last_throttled and (
                self.throttled_seconds < 1.0 or self.throttled_seconds < SERVICE_FAILURE_SHARE * span
            ):
                return None
            last = ", the last one among them" if self.last_throttled else ""
            return (
                f"the model provider rate-limited {self.throttled_calls} of {self.next_index} model calls{last}, "
                f"which took {self.throttled_seconds:.0f} s of {span:.0f} s of model calls; the rollout has no score"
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


__all__ = [
    "FATAL_AUTH_OR_PAYMENT_STATUSES",
    "FATAL_PROVIDER_CODES",
    "MAX_PENDING_CALLS",
    "MAX_VERIFIER_BYTES",
    "MAX_VERIFIER_CALLS",
    "RETRY_PROVIDER_CODES",
    "SERVICE_FAILURE_SHARE",
    "VERIFIER_CALLS_FILE",
    "VERIFIER_JUDGE_DIR",
    "VERIFIER_TRAJECTORY_FILES",
    "ModelCallRefusal",
    "PendingCalls",
    "RolloutCallMetrics",
    "RolloutCalls",
    "classify_call_outcome",
    "evaluation_call",
    "reply_summary",
    "verifier_call",
    "verifier_output",
]
