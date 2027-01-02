"""What a rollout keeps of the model calls that its agent made through the capture proxy.

``TaskRolloutRunner`` has one ``CaptureMode`` for all its rollouts. The mode says how the proxy captures the calls, and
reads the captured calls into the receipts, the turns and the error of the rollout (``CallSummary``).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from reef.core.errors import inference_aborted
from reef.protocol.samples.generator import RolloutTurn


def call_aborted(response: Mapping[str, object]) -> bool:
    """Whether the captured ``response`` of a model call reports an engine abort: ``inference_aborted``, or an OpenAI
    response (``object`` ``response``) with ``status`` ``cancelled``, which is how vLLM ends an aborted one."""
    return inference_aborted(response) or (
        response.get("object") == "response" and response.get("status") == "cancelled"
    )


def unanswered_ending(turn: Mapping[str, object]) -> str:
    """How a captured call that answered 200 but is not ``answered`` ended: an engine abort, or no complete answer."""
    response = turn.get("response")
    if isinstance(response, Mapping) and call_aborted(response):
        return "answered 200 and the engine aborted it"
    return "answered 200 and ended without a complete answer"


def call_failure(turns: Sequence[Mapping[str, object]]) -> str:
    """Why no model call got a receipt: the count of failed calls and what the service answered the first one.

    A failed call is one without a receipt or not ``answered`` (``call_answered``).
    """
    failed = [turn for turn in turns if not turn["answered"] or not turn.get("receipt")]
    if not failed:
        return ""
    first = failed[0]
    if first.get("status") == 200 and not first["answered"]:
        return f"{len(failed)} model calls failed; the first {unanswered_ending(first)}"
    response = first.get("response")
    if isinstance(response, Mapping):
        error = response.get("error")
        message = error.get("message") if isinstance(error, Mapping) else error
        detail = str(message) if message else json.dumps(response)[:200]
    else:
        detail = str(response or "no body")[:200]
    return f"{len(failed)} model calls failed; the first answered {first.get('status')}: {detail}"


def unrecorded_call_failure(turns: Sequence[Mapping[str, object]]) -> str:
    """Why no model call of a rollout answered: the count of calls not ``answered`` and the first answer."""
    failed = [turn for turn in turns if not turn["answered"]]
    if not failed:
        return "the agent made no model call"
    first = failed[0]
    if first.get("status") == 200:
        return f"{len(failed)} model calls failed; the first {unanswered_ending(first)}"
    response = first.get("response")
    detail = json.dumps(response)[:200] if isinstance(response, Mapping) else str(response or "no body")[:200]
    return f"{len(failed)} model calls failed; the first answered {first.get('status')}: {detail}"


@dataclass(frozen=True)
class CallSummary:
    """What the captured model calls of one rollout give its result.

    Values: ``failed_calls`` counts the calls that failed, an int of at least 0. ``error`` says why no call
    succeeded, and is empty when one did or when none was needed. ``receipts`` are the receipts of the answered calls
    that Reef recorded, and ``turns`` the bodies of the answered calls that it did not, each in call order.
    ``statuses`` and ``answered`` hold the HTTP status of each call that decides whether the agent had working tools,
    and whether it was answered, at the same positions.
    Purpose: ``CaptureMode.summary`` makes it, and ``TaskRolloutRunner.run_async`` copies it into the ``TaskRollout``.
    """

    failed_calls: int = 0
    error: str = ""
    receipts: tuple[str, ...] = ()
    turns: tuple[RolloutTurn, ...] = ()
    statuses: tuple[int, ...] = ()
    answered: tuple[bool, ...] = ()


class CaptureMode(ABC):
    """How a runner captures the model calls of its rollouts.

    Values: with ``calls_model`` the agent calls a model through the capture proxy. With ``is_unrecorded`` Reef keeps
    no record of the calls, so no report can name one. With ``keeps_bodies`` the proxy keeps the bodies of the calls.
    Purpose: ``capture_mode`` chooses the mode of a ``TaskRolloutRunner``, which makes each trial's proxy route from
    these values and reads the trial's calls with ``summary``.
    """

    calls_model: bool = True
    is_unrecorded: bool = True
    keeps_bodies: bool = True

    @abstractmethod
    def summary(self, calls: Sequence[Mapping[str, object]], *, run_failed: bool) -> CallSummary:
        """Read the captured ``calls`` of a rollout, in call order. ``run_failed`` is whether its trial ended in an
        error."""


class NoModelCalls(CaptureMode):
    """The mode of an agent that calls no model, such as Harbor's ``oracle``: a rollout without a call is no failure.

    Values: ``calls_model`` and ``keeps_bodies`` are False.
    Purpose: a runner without a model starts no capture proxy.
    """

    calls_model = False
    keeps_bodies = False

    def summary(self, calls: Sequence[Mapping[str, object]], *, run_failed: bool) -> CallSummary:
        return CallSummary()


class RecordedCalls(CaptureMode):
    """The mode of a rollout whose calls Reef records: its result holds their receipts.

    Values: ``is_unrecorded`` is False.
    Purpose: a runner that reports to a scenario, or measures on its records, uses it.
    """

    is_unrecorded = False

    def summary(self, calls: Sequence[Mapping[str, object]], *, run_failed: bool) -> CallSummary:
        receipts = tuple(str(call["receipt"]) for call in calls if call.get("receipt") and call["answered"])
        return CallSummary(
            failed_calls=len(calls) - len(receipts), error="" if receipts else call_failure(calls), receipts=receipts
        )


class UnrecordedTurns(CaptureMode):
    """The mode of a rollout whose calls Reef does not record: its result holds their bodies.

    Values: those of ``CaptureMode``.
    Purpose: a training job makes its samples from the turns of such rollouts.
    """

    def summary(self, calls: Sequence[Mapping[str, object]], *, run_failed: bool) -> CallSummary:
        turns = []
        for call in calls:
            request, response = call.get("request"), call.get("response")
            if call["answered"] and isinstance(request, Mapping) and isinstance(response, Mapping):
                turns.append(RolloutTurn(request, response))
        deciding = self.deciding_calls(calls, run_failed=run_failed)
        return CallSummary(
            failed_calls=len(calls) - len(turns),
            error="" if turns else unrecorded_call_failure(calls),
            turns=tuple(turns),
            statuses=tuple(cast(int, call["status"]) for call in deciding),
            answered=tuple(cast(bool, call["answered"]) for call in deciding),
        )

    def deciding_calls(
        self, calls: Sequence[Mapping[str, object]], *, run_failed: bool
    ) -> Sequence[Mapping[str, object]]:
        """The calls that offered tools, and the last call when the trial failed after them; all calls when none
        offered tools."""
        with_tools = [
            call for call in calls if isinstance(request := call.get("request"), Mapping) and request.get("tools")
        ]
        if with_tools and run_failed and with_tools[-1] is not calls[-1]:
            with_tools.append(calls[-1])
        return with_tools or calls


class UnrecordedCalls(CaptureMode):
    """The mode of a rollout that is run for its reward alone: nothing keeps its calls, which it only counts.

    Values: ``keeps_bodies`` is False.
    Purpose: an evaluation reads the calls from its own endpoint, so a second copy would only use memory.
    """

    keeps_bodies = False

    def summary(self, calls: Sequence[Mapping[str, object]], *, run_failed: bool) -> CallSummary:
        failed_calls = sum(not call["answered"] for call in calls)
        return CallSummary(
            failed_calls=failed_calls, error="" if failed_calls < len(calls) else unrecorded_call_failure(calls)
        )


def capture_mode(*, calls_model: bool, is_unrecorded: bool, keeps_turns: bool) -> CaptureMode:
    """The mode for the options of a ``TaskRolloutRunner``. ``keeps_turns`` matters only with ``is_unrecorded``."""
    if not calls_model:
        return NoModelCalls()
    if not is_unrecorded:
        return RecordedCalls()
    return UnrecordedTurns() if keeps_turns else UnrecordedCalls()


__all__ = ["CallSummary", "CaptureMode", "NoModelCalls", "UnrecordedTurns", "call_aborted", "capture_mode"]
