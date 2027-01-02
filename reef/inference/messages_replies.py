"""Chat Completions replies as Anthropic Messages replies, for a backend that serves Chat Completions alone.

``messages_reply`` converts a whole reply and ``MessagesEvents`` a stream of chunks. Both give the same message. The
requests are ``reef.core.chat_requests.anthropic_prompt`` and ``reef.inference.dialects.MessagesCall``.
"""

from collections.abc import Mapping
from typing import Any

from reef_client.provider_protocol import usage_of

from reef.inference.anthropic import anthropic_stop_reason, message_blocks
from reef.inference.chat_streaming import _AnthropicEventWriter, new_call_id
from reef.inference.reply_events import ReplyEvents, ReplyPart, reasoning_and_text, text_of
from reef.inference.types import EngineAnswerError


def messages_usage(response: Mapping[str, Any]) -> dict[str, int]:
    """The usage of a chat ``response`` as the Messages API counts it: ``input_tokens`` leaves out the prompt tokens
    that came from the cache or went into it. Zeros when the response reports none."""
    counted = usage_of(response) or {"input_tokens": 0, "output_tokens": 0}
    usage = response.get("usage")
    details = usage.get("prompt_tokens_details") if isinstance(usage, Mapping) else None
    cached: dict[str, int] = {}
    if isinstance(details, Mapping):
        for name, detail in (
            ("cache_read_input_tokens", "cached_tokens"),
            ("cache_creation_input_tokens", "cache_creation_tokens"),
        ):
            count = details.get(detail)
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                cached[name] = count
    return {**counted, "input_tokens": max(0, counted["input_tokens"] - sum(cached.values())), **cached}


def stop_reason(finish_reason: object, *, has_tools: bool, is_refusal: bool) -> str:
    """The stop reason of a reply. Some backends end a reply with tool calls with ``stop``."""
    if finish_reason == "length":
        return "max_tokens"
    if is_refusal or finish_reason == "content_filter":
        return "refusal"
    return anthropic_stop_reason("tool_calls" if has_tools else finish_reason)


def messages_reply(completion: Mapping[str, Any]) -> dict[str, Any]:
    """The message of a whole chat ``completion`` whose tool calls all arrived in full. ``EngineAnswerError`` for a
    completion that holds no message, or a tool call whose arguments are not the JSON text of an object."""
    choices = completion.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise EngineAnswerError("the backend's answer holds no message")
    reasoning, text = reasoning_and_text(message)
    refusal = text_of(message, "refusal")
    tool_calls = message.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        raise EngineAnswerError("the reply's tool_calls are not a list")
    calls = [with_arguments(call) for call in tool_calls]
    content = message_blocks({"reasoning_content": reasoning, "content": text + refusal, "tool_calls": calls})
    return {
        "id": str(completion.get("id") or ""),
        "type": "message",
        "role": "assistant",
        "model": str(completion.get("model") or ""),
        "content": content,
        "stop_reason": stop_reason(choice.get("finish_reason"), has_tools=bool(calls), is_refusal=bool(refusal)),
        "stop_sequence": None,
        "usage": messages_usage(completion),
    }


def with_arguments(call: object) -> object:
    """The chat tool ``call`` with ``{}`` for missing or empty arguments, which a tool without parameters can have."""
    function = call.get("function") if isinstance(call, Mapping) else None
    if not isinstance(call, Mapping) or not isinstance(function, Mapping):
        return call
    arguments = function.get("arguments")
    is_empty = arguments is None or (isinstance(arguments, str) and not arguments.strip())
    return {**call, "function": {**function, "arguments": "{}"}} if is_empty else call


class MessagesEvents(ReplyEvents[bytes]):
    """The events of one Messages stream (``ReplyEvents``), whose parts are its content blocks.

    Values: ``usage`` and ``is_refusal`` are what the chunks said so far. Use: send ``start``, then the frames of ``add``
    for each chunk, then those of ``finish``.
    """

    def __init__(self, message_id: str, *, model: str) -> None:
        super().__init__()
        self.writer = _AnthropicEventWriter(message_id, model=model, input_tokens=0)
        self.usage: dict[str, int] = messages_usage({})
        self.is_refusal = False

    def start(self) -> list[bytes]:
        return self.writer.start()

    def add(self, chunk: Mapping[str, Any]) -> list[bytes]:
        if chunk.get("usage") is not None:
            self.usage = messages_usage(chunk)
        return super().add(chunk)

    def write(self, part: ReplyPart, text: str, *, is_first: bool) -> list[bytes]:
        if part.kind == "thinking":
            return self.writer.thinking(text)
        if part.kind != "tool":
            # A refusal has no block of its own: it is text, and the stop reason names it.
            self.is_refusal = self.is_refusal or part.kind == "refusal"
            return self.writer.text(text)
        # Only the first event of a block names the ID, so one that the backend sends later changes nothing.
        return self.writer.tool_call(part.position, part.call_id or new_call_id(), part.name, text, announced=is_first)

    def close(self, part: ReplyPart, *, is_cut: bool) -> list[bytes]:
        return []  # The writer ends a block when the next one begins.

    def finish(self, extra: Mapping[str, Any]) -> list[bytes]:
        """The rest of the blocks and the end of the message, whose ``message_delta`` also holds ``extra``."""
        frames = self.last_parts()
        reason = stop_reason(self.finish_reason, has_tools=bool(self.calls), is_refusal=self.is_refusal)
        return [*frames, *self.writer.end({"stop_reason": reason, "stop_sequence": None, **extra}, usage=self.usage)]


__all__ = ["MessagesEvents", "messages_reply"]
