"""Chat request construction and response parsing for the guidance policy.

Guidance-TTT samples the trainable policy through Reef's OpenAI-compatible
chat route. Prompt rendering and exact token/log-prob capture belong to the
configured inference backend; the harness supplies chat semantics only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def openai_action(response: Mapping[str, Any]) -> str:
    """Extract assistant text from an OpenAI chat-completions response."""
    choices = response.get("choices")
    if not isinstance(choices, Sequence) or not choices:
        raise ValueError("response has no choices")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise ValueError("response choice is not an object")
    message = choice.get("message")
    if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
        raise ValueError("response has no assistant content")
    return message["content"]


def matched_stop_string(choice: Mapping[str, Any]) -> str | None:
    """Return the stop string that ended a chat completion choice, if any."""
    if choice.get("finish_reason") not in ("stop", "tool_calls"):
        return None
    meta = choice.get("meta_info")
    if isinstance(meta, Mapping):
        engine_finish = meta.get("finish_reason")
        if isinstance(engine_finish, Mapping):
            if engine_finish.get("type") != "stop":
                return None
            matched: object = engine_finish.get("matched")
        elif engine_finish in (None, "stop"):
            matched = meta.get("stop_reason")
        else:
            return None
        if isinstance(matched, str) and matched:
            return matched
    stop_reason = choice.get("stop_reason")
    return stop_reason if isinstance(stop_reason, str) and stop_reason else None


def openai_finish_reason(response: Mapping[str, Any]) -> str | None:
    """Extract the finish reason from an OpenAI chat-completions response.

    Mirrors ``reef.core.trajectory.atif_calls.response_finish_reason`` for chat
    completions, including stop-string matches reported as ``"stop_sequence"``.
    """
    choices = response.get("choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, Mapping):
        return None
    reason = choice.get("finish_reason")
    if reason in ("stop", "tool_calls") and matched_stop_string(choice) is not None:
        return "stop_sequence"
    return reason if isinstance(reason, str) and reason else None


def guidance_chat_request(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Describe one guidance sample through Reef's chat route.

    The request never names an adapter: Reef routes it to
    whatever the deployment serves, so no caller can sample the frozen base by
    forgetting to name it.
    """
    return {
        "model": model,
        "messages": [dict(message) for message in messages],
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_completion_tokens": max_new_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": False,
    }


__all__ = ["guidance_chat_request", "matched_stop_string", "openai_action", "openai_finish_reason"]
