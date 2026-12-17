"""The model calls of an evaluation rollout, and the trajectories that its verifier wrote (RFC #1293)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from reef.protocol.base import JsonValue, require_integer, require_text
from reef.protocol.samples import TrajectorySample

#: What made an evaluation call: the agent, which calls the candidate, or the task's verifier, which writes its calls
#: to ``/logs/verifier/judge/calls.jsonl`` (RFC #1293).
Caller = Literal["agent", "verifier"]


CALLERS: tuple[Caller, ...] = ("agent", "verifier")


#: The longest ``label`` of a call.
MAX_CALL_LABEL_CHARACTERS = 200


@dataclass(frozen=True)
class EvaluationCallSummary:
    """One model call of an evaluation rollout, without its bodies.

    Values: ``task_index`` and ``repeat`` name the rollout in its evaluation, as ``EvaluationRollout`` does.
    ``attempt`` is the 1-based attempt of the rollout's work item that made the call. ``index`` is the 0-based
    position of the call in that attempt, in the order in which the calls ended. ``path`` is the non-empty path that
    the agent called, and ``status`` the HTTP status that it got, an integer from 100. ``started_at`` is a finite time in seconds, and
    ``duration_s`` a finite number of seconds from 0. ``prompt_tokens`` and ``completion_tokens`` are integers from 0,
    or None when the reply does not tell them. ``finish_reason`` is the non-empty reason that the reply gives, or
    None. ``tool_calls`` is the number of tool calls in the reply, an integer from 0. A call whose ``status`` is not
    200 has no ``finish_reason`` and no tool call. ``caller`` is the ``Caller`` that made the call; ``index`` counts
    the calls of each caller of the attempt apart. ``label`` is a non-empty string of at most
    ``MAX_CALL_LABEL_CHARACTERS`` characters that the verifier gave the call, or None; an agent call has none.
    ``(task_index, repeat, attempt, caller, index)`` is the key of the call in its evaluation.

    Purpose: the evaluation worker makes it for each call that a rollout's capture proxy captures, and for each call
    that the rollout's verifier wrote; the evaluation routes answer it with ``to_json``.
    """

    task_index: int
    repeat: int
    attempt: int
    index: int
    path: str
    status: int
    started_at: float
    duration_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    tool_calls: int
    caller: Caller = "agent"
    label: str | None = None

    def __post_init__(self) -> None:
        for count, name in (
            (self.task_index, "task_index"),
            (self.repeat, "repeat"),
            (self.index, "index"),
            (self.tool_calls, "tool_calls"),
        ):
            require_integer(count, name)
        require_integer(self.attempt, "attempt", minimum=1)
        require_integer(self.status, "status", minimum=100)
        for tokens, name in ((self.prompt_tokens, "prompt_tokens"), (self.completion_tokens, "completion_tokens")):
            if tokens is not None:
                require_integer(tokens, name)
        require_text(self.path, "path")
        if not math.isfinite(self.started_at):
            raise ValueError("a call's started_at is a finite time")
        if not math.isfinite(self.duration_s) or self.duration_s < 0:
            raise ValueError("a call's duration_s is a finite number of seconds from 0")
        if self.finish_reason is not None and (not isinstance(self.finish_reason, str) or not self.finish_reason):
            raise ValueError("a call's finish_reason is a non-empty string or None")
        if self.status != 200 and (self.finish_reason is not None or self.tool_calls):
            raise ValueError("a failed call has no finish_reason and no tool call")
        if self.caller not in CALLERS:
            raise ValueError(f"a call's caller is one of {', '.join(CALLERS)}")
        if self.label is not None and (
            not isinstance(self.label, str) or not 1 <= len(self.label) <= MAX_CALL_LABEL_CHARACTERS
        ):
            raise ValueError(f"a call's label is a string of 1 to {MAX_CALL_LABEL_CHARACTERS} characters or None")
        if self.caller == "agent" and self.label is not None:
            raise ValueError("an agent call has no label")

    def to_json(self) -> dict[str, JsonValue]:
        """The call as the call routes answer it in its rollout: every field but ``task_index`` and ``repeat``."""
        return {
            "caller": self.caller,
            "label": self.label,
            "attempt": self.attempt,
            "index": self.index,
            "path": self.path,
            "status": self.status,
            "started_at": self.started_at,
            "duration_s": self.duration_s,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "tool_calls": self.tool_calls,
        }


@dataclass(frozen=True)
class EvaluationCall:
    """One model call of an evaluation rollout, with its bodies.

    Values: ``summary`` is the call's ``EvaluationCallSummary``. ``request`` is the JSON object that the agent sent,
    and ``response`` the JSON object that it got: the reply, or the error body of a failed call. Each is None when the
    capture proxy kept no JSON object.

    Purpose: the evaluation worker makes it for each captured call, and the data store keeps it as a record item
    (``reef.storage.scenario.record_items.evaluation_call_item``). The call route answers it with ``to_json``.
    """

    summary: EvaluationCallSummary
    request: Mapping[str, JsonValue] | None
    response: Mapping[str, JsonValue] | None

    def __post_init__(self) -> None:
        if not isinstance(self.summary, EvaluationCallSummary):
            raise TypeError("a call's summary is an EvaluationCallSummary")
        for body, name in ((self.request, "request"), (self.response, "response")):
            if body is not None and not isinstance(body, Mapping):
                raise TypeError(f"a call's {name} is a JSON object or None")

    def to_json(self) -> dict[str, JsonValue]:
        """The summary's ``to_json`` with ``request`` and ``response``."""
        return {
            **self.summary.to_json(),
            "request": None if self.request is None else dict(self.request),
            "response": None if self.response is None else dict(self.response),
        }


@dataclass(frozen=True)
class EvaluationTrajectory:
    """An ATIF trajectory that the verifier of one attempt of an evaluation rollout wrote (RFC #1293).

    Values: ``task_index`` and ``repeat`` name the rollout, as ``EvaluationCallSummary`` does, and ``attempt`` is the
    1-based attempt. ``index`` is the 0-based position of the trajectory's file among the attempt's trajectory files,
    in name order, and ``name`` is the non-empty name of that file. ``document`` is the ATIF document
    (``TrajectorySample`` checks it). ``(task_index, repeat, attempt, index)`` is its key in its evaluation.

    Purpose: the evaluation worker reads it from the trial; the data store keeps it as a trajectory item
    (``reef.storage.scenario.record_items.evaluation_trajectory_item``), and the trajectories route answers it.
    """

    task_index: int
    repeat: int
    attempt: int
    index: int
    name: str
    document: Mapping[str, Any]

    def __post_init__(self) -> None:
        for count, name in ((self.task_index, "task_index"), (self.repeat, "repeat"), (self.index, "index")):
            require_integer(count, name)
        require_integer(self.attempt, "attempt", minimum=1)
        require_text(self.name, "name")
        TrajectorySample(self.document)


@dataclass(frozen=True)
class EvaluationCallTotals:
    """The totals of the kept calls of one evaluation rollout, over all its attempts.

    Values: ``count`` is the number of calls, an integer from 1. ``failed`` is the number of calls whose status is
    not 200, from 0 to ``count``. ``prompt_tokens`` and ``completion_tokens`` are the sums of the known token counts
    of the calls, integers from 0; a call whose count is None adds nothing.

    Purpose: ``EvaluationReads.rollouts_json`` adds up the calls of each rollout into one; the rollouts route
    answers it with ``to_json``.
    """

    count: int
    failed: int
    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        require_integer(self.count, "count", minimum=1)
        require_integer(self.failed, "failed")
        require_integer(self.prompt_tokens, "prompt_tokens")
        require_integer(self.completion_tokens, "completion_tokens")
        if self.failed > self.count:
            raise ValueError("a rollout has no more failed calls than calls")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "count": self.count,
            "failed": self.failed,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


__all__ = [
    "CALLERS",
    "MAX_CALL_LABEL_CHARACTERS",
    "Caller",
    "EvaluationCall",
    "EvaluationCallSummary",
    "EvaluationCallTotals",
    "EvaluationTrajectory",
]
