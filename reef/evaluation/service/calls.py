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
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from reef_client.serve import CapturedTurn, has_tools

from reef.core.errors import UpstreamLimit
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary, EvaluationTrajectory
from reef.core.model_calls import reply_summary
from reef.core.trajectory.atif_calls import TRUNCATED_FINISH_REASONS
from reef.core.work.evaluation import EvaluationRollout
from reef.evaluation.service.artifact_endpoint import BINDING_REFUSED_STATUS, refusal_limit
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.harness.capture import CaptureObserver, call_answered
from reef.protocol.base import JsonValue, finite_float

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
    200 call (``reply_summary``). Raise ``ValueError`` or ``TypeError`` for a line that is no such call,
    ``RecursionError`` for JSON that nests too deep, and ``OverflowError`` for a time that no float can hold.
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
            except (ValueError, TypeError, RecursionError):
                skipped += 1
            continue
        # str.splitlines also splits on U+2028 and similar separators, which JSON leaves unescaped in strings.
        for line in text.split("\n"):
            if not line.strip():
                continue
            if len(calls) == MAX_VERIFIER_CALLS:
                skipped += 1
                continue
            try:
                calls.append(verifier_call(line, rollout, attempt, len(calls)))
            except (ValueError, TypeError, RecursionError, OverflowError):
                skipped += 1
    return calls, trajectories, skipped


def verifier_rewards(rewards: Mapping[str, float]) -> dict[str, JsonValue] | None:
    """The rewards that a rollout keeps beside its score (RFC #1297): the first ``MAX_VERIFIER_REWARDS`` finite
    rewards of its verifier, by name, or None when the verifier wrote none. Nothing reads them to score."""
    kept: dict[str, JsonValue] = {}
    for name, value in rewards.items():
        if finite_float(value) is not None:
            kept[name] = value
            if len(kept) == MAX_VERIFIER_REWARDS:
                break
    return kept or None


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


#: The failure cause of a rollout that a provider's limit left with no score (``ROLLOUT_FAILURE_CAUSES``).
REFUSAL_CAUSES = {
    UpstreamLimit.PAYMENT: "provider_credit",
    UpstreamLimit.ACCESS: "provider_access",
    UpstreamLimit.RATE: "provider_throttled",
}


class CallRefusals:
    """The refusals of one kind of a rollout's calls that leave the rollout with no score.

    Values: ``lasting`` counts the refused calls of a ``PAYMENT`` or ``ACCESS`` limit, an int of at least 0, and
    ``last_lasting`` is the last of them, None exactly when ``lasting`` is 0. An agent does not send such a call again,
    so they count whatever calls follow. ``rate`` counts the ``RATE`` refusals since the last answered call
    (``call_answered``), an int of at least 0. An agent sends such a call again on its own, so a later answer clears
    those refusals. ``last`` is the most recent refusal that still counts. Each refusal replaces it, and an answered
    call restores ``last_lasting``.

    Operations: ``add(answered, refusal)`` counts one call. A ``RATE`` refusal adds 1 to ``rate``; another refusal adds
    1 to ``lasting``; an answered call sets ``rate`` to 0; any other call changes nothing. ``refusal()`` is None when
    ``last`` is None, else the ``ModelCallRefusal.reason`` of ``last`` for ``lasting + rate`` refused calls, with the
    failure cause of the limit of ``last`` (``REFUSAL_CAUSES``).

    Purpose: ``RolloutCalls`` keeps one for all calls and one for tool-bearing calls, under its lock, and
    ``RolloutCalls.refusal_and_cause`` reads its ``refusal``.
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

    def refusal(self) -> tuple[str, str] | None:
        """The error and the failure cause of a rollout that these refusals leave with no score, or None."""
        if self.last is None:
            return None
        return self.last.reason(self.lasting + self.rate), REFUSAL_CAUSES[self.last.limit]


class PendingCalls:
    """The captured calls of one evaluation worker that the data store has not kept yet.

    Values: ``count`` is their number, an integer from 0. ``changed`` guards it and wakes the threads that wait for a
    lower count. Operations: ``add`` counts one more call; ``done`` counts one less and wakes the waiting threads;
    ``wait_at_most(limit)`` returns True when ``count`` is at most ``limit``, or False when ``timeout_seconds`` ends
    first.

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

    def wait_at_most(self, limit: int, *, timeout_seconds: float | None = None) -> bool:
        with self.changed:
            return self.changed.wait_for(lambda: self.count <= limit, timeout=timeout_seconds)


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
    ``service_failures`` is the number of calls that the inference service failed: an HTTP status of 500 or more,
    ``BINDING_REFUSED_STATUS`` (the engine no longer holds the model), or a status of 200 without a complete answer,
    such as a stream that an error event or a closed connection ended.
    ``service_failure_seconds`` their total duration, and ``last_failed`` whether the call captured last was one.
    ``first_started_at`` and ``last_ended_at`` bound the calls in wall-clock seconds; both are None before the first.

    ``pending`` counts the calls that the data store does not keep yet, with those of the worker's other rollouts.
    ``submitted`` is the number of calls given to the writer thread, at most ``next_index``, and ``truncated`` the
    number of those whose reply a token limit cut short (``TRUNCATED_FINISH_REASONS``), at most ``submitted``. A call
    that ends after ``close`` changes none of these values, so the result of the trial is fixed once it is closed.
    ``closed`` is True once ``close`` began.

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
        self.closed = False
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
        refusal = self.refusal_and_cause(trial_failed)
        return None if refusal is None else refusal[0]

    def refusal_and_cause(self, trial_failed: bool) -> tuple[str, str] | None:
        """The error that ``refusal`` reports and its failure cause, a name of ``ROLLOUT_FAILURE_CAUSES``
        (``REFUSAL_CAUSES``), or None when ``refusal`` is None. The two come from one read of the calls, so they
        name the same refusal."""
        with self.lock:
            refusal = (self.tool_refusals if self.tool_calls_seen else self.all_refusals).refusal()
            if refusal is None and trial_failed and self.last_call_refusal is not None:
                refusal = self.last_call_refusal.reason(1), REFUSAL_CAUSES[self.last_call_refusal.limit]
        return refusal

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
            if self.closed:
                # A call that ends after ``close`` is not kept, and neither the attempt's count nor its refusals
                # and failures count it: the result of the trial no longer changes.
                logger.warning("call %d of rollout %s ended after its trial; not kept", index, self.rollout.item_id())
                return
            call = evaluation_call(turn, self.rollout, self.attempt, index)
            self.next_index += 1
            self.submitted += 1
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
            self.last_failed = (
                turn.status >= 500 or turn.status == BINDING_REFUSED_STATUS or (turn.status == 200 and not answered)
            )
            if self.last_failed:
                self.service_failures += 1
                self.service_failure_seconds += turn.duration_s
            # Only the calls that the store gets count, as in ``submitted``: the calls route lists those.
            self.truncated += call.summary.finish_reason in TRUNCATED_FINISH_REASONS
            self.pending.add()
            claim = threading.Lock()
            try:
                self.writer.submit(self.keep, call, claim)
            except RuntimeError:
                is_queued_without_thread = True
            else:
                is_queued_without_thread = False
        if is_queued_without_thread:
            # The executor queued the call and could not start its thread. Keep the call here, outside the lock, as
            # the writer thread would: a thread that runs the queued call later finds it claimed.
            logger.warning(
                "the writer thread of rollout %s did not start; call %d is kept now", self.rollout.item_id(), index
            )
            self.keep(call, claim)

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

    def keep(self, call: EvaluationCall, claim: threading.Lock) -> None:
        """Give ``call`` to the store and count it as done in ``pending``, once: only the first caller that takes
        ``claim``, the call's own lock, does this."""
        if not claim.acquire(blocking=False):
            return
        try:
            self.endpoints.add_call(self.rollout, call)
        except Exception:
            # The call log is for people to read: a call that it misses must not change the rollout or its score.
            logger.exception("could not keep call %d of rollout %s", call.summary.index, self.rollout.item_id())
        finally:
            self.pending.done()

    def close(self) -> None:
        """Take no new call, and return while the writer thread keeps the captured ones. Wait while the worker holds
        more than ``MAX_PENDING_CALLS`` calls for the store. A call that is being counted when ``close`` begins is in
        ``submitted`` when it returns."""
        with self.lock:
            self.closed = True
        self.writer.shutdown(wait=False)
        self.pending.wait_at_most(MAX_PENDING_CALLS)


__all__ = [
    "MAX_PENDING_CALLS",
    "MAX_VERIFIER_BYTES",
    "MAX_VERIFIER_CALLS",
    "VERIFIER_CALLS_FILE",
    "VERIFIER_JUDGE_DIR",
    "VERIFIER_TRAJECTORY_FILES",
    "ModelCallRefusal",
    "PendingCalls",
    "RolloutCalls",
    "evaluation_call",
    "verifier_call",
    "verifier_output",
]
