"""The summary of one model call: what it asked, how it ended and what it cost, without its bodies."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.protocol.base import require_integer, require_text


@dataclass(frozen=True)
class CallSummary:
    """One model call of a run, without its bodies (RFC #2246).

    Values: ``index`` is the 0-based position of the call among the calls of its session, in the order in which the
    calls ended. ``path`` is the non-empty path that the caller called, and ``status`` the HTTP status that it got,
    an integer from 100. ``started_at`` is a finite time in seconds, and ``duration_s`` a finite number of seconds
    from 0. ``prompt_tokens`` and ``completion_tokens`` are integers from 0, or None when the reply does not tell
    them. ``finish_reason`` is the non-empty reason that the reply gives, or None. ``tool_calls`` is the number of
    tool calls in the reply, an integer from 0. A call whose ``status`` is not 200 has no ``finish_reason`` and no
    tool call.

    Purpose: the recorder of a run's calls makes one for each captured call (``of_answer``), and the record item
    of the call keeps it in its metadata, so that a reader of the calls of a run needs no content. An
    ``EvaluationCallSummary`` holds the same values with the place of the call in its evaluation.
    """

    index: int
    path: str
    status: int
    started_at: float
    duration_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    tool_calls: int = 0

    def __post_init__(self) -> None:
        for count, name in ((self.index, "index"), (self.tool_calls, "tool_calls")):
            require_integer(count, name)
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

    @classmethod
    def of_answer(
        cls, index: int, path: str, status: int, started_at: float, duration_s: float, response: object
    ) -> CallSummary:
        """The summary of call ``index`` to ``path`` that got ``status`` and the body ``response``. The token counts,
        the finish reason and the tool calls come from the reply of a 200 call (``reply_summary``); a failed call,
        or a body that is not a JSON object, has none, and 0 tool calls."""
        if status != 200 or not isinstance(response, Mapping):
            return cls(index, path, status, started_at, duration_s)
        prompt, completion, finish, tool_calls = reply_summary(path, response)
        return cls(index, path, status, started_at, duration_s, prompt, completion, finish, tool_calls)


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


__all__ = ["CallSummary", "reply_summary"]
