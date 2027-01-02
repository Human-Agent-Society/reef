"""Chat Completions replies as Anthropic Messages replies, for a backend that serves Chat Completions alone.

``messages_reply`` converts a whole reply and ``MessagesEvents`` a stream of chunks. Both give the same message. The
requests are ``reef.core.chat_requests.anthropic_prompt`` and ``reef.inference.dialects.MessagesCall``.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from reef_client.provider_protocol import usage_of

from reef.core.trajectory.streams import has_whole_arguments
from reef.inference.anthropic import anthropic_stop_reason, message_blocks
from reef.inference.chat_streaming import _AnthropicEventWriter, new_call_id
from reef.inference.types import EngineAnswerError

#: Reasoning that a backend without a reasoning parser leaves at the start of a whole reply's text.
INLINE_REASONING = re.compile(r"<(?:think|thinking)>(.*?)</(?:think|thinking)>(.*)", re.DOTALL)


def text_of(message: Mapping[str, Any], *names: str) -> str:
    """The first non-empty text among the fields ``names`` of a chat message or delta; "" when it has none.
    ``EngineAnswerError`` for a value that is not text."""
    for name in names:
        value = message.get(name)
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            raise EngineAnswerError(f"the reply's {name} is not text")
        return value
    return ""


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
    reasoning, text = text_of(message, "reasoning_content", "reasoning"), text_of(message, "content")
    if not reasoning and (inline := INLINE_REASONING.match(text)) is not None:
        reasoning, text = inline.groups()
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


@dataclass
class ReplyPart:
    """One content block of a streamed reply, from its first chunk to its last event.

    Values: ``kind`` is ``thinking``, ``text`` or ``tool``. ``position`` counts the tool calls before it. ``call_id``
    and ``name`` are those of a tool call, as the backend sent them and empty until then. ``arrived`` holds its text or arguments
    so far, in order, and the first ``sent`` of them went to the client. ``is_open`` is true once the client knows the
    block.
    """

    kind: str
    position: int = 0
    call_id: str = ""
    name: str = ""
    arrived: list[str] = field(default_factory=list)
    sent: int = 0
    is_open: bool = False

    def is_whole(self) -> bool:
        """Whether no more of the block can arrive once a later block began. Only the JSON of a tool call says so: the
        text of a whole object has no longer text that is JSON too, except for white space."""
        if self.kind != "tool":
            return True
        if not self.name:
            return False
        if not self.arrived or self.arrived[-1].rstrip()[-1:] not in ("}", ""):
            return False  # Most fragments cannot end an object, so they cost no parse of all the text before them.
        return has_whole_arguments({"function": {"arguments": "".join(self.arrived)}})


def begins_another(call: ReplyPart, call_id: str, name: str, arguments: str) -> bool:
    """Whether a fragment with ``name`` and the index of ``call`` begins a new call. Backends that give every call index
    0 do that with another ID or, without both IDs, with another name or with arguments after whole ones. Other backends
    repeat the name of one call in each fragment."""
    if call_id and call.call_id:
        return call_id != call.call_id
    if call.name and name != call.name:
        return True
    return bool(arguments.strip()) and call.is_whole()


class MessagesEvents:
    """The events of one Messages stream, made from the chunks of a Chat Completions stream.

    The Messages API sends one content block after the other. Chat Completions names the tool call of each fragment by
    its index, so the fragments of parallel calls can alternate. ``parts`` holds the blocks that did not end yet, in
    the order in which they began, and only the first goes to the client. A later block waits until the first one is
    whole or the reply ends, so each fragment reaches the block of its own call.

    Values: ``calls`` maps an index of the stream to its newest call; some backends give every call index 0 and only a
    new ID. ``finish_reason``, ``usage`` and ``is_refusal`` are what the chunks said so far. Use: send ``start``, then
    the frames of ``add`` for each chunk, then those of ``finish``. ``EngineAnswerError`` for a chunk that no Messages
    stream can express.
    """

    def __init__(self, message_id: str, *, model: str) -> None:
        self.writer = _AnthropicEventWriter(message_id, model=model, input_tokens=0)
        self.parts: list[ReplyPart] = []
        self.calls: dict[int, ReplyPart] = {}
        self.call_count = 0
        self.finish_reason: object = None
        self.usage: dict[str, int] = messages_usage({})
        self.is_refusal = False

    def start(self) -> list[bytes]:
        return self.writer.start()

    def add(self, chunk: Mapping[str, Any]) -> list[bytes]:
        """The frames that the next ``chunk`` completes."""
        if chunk.get("usage") is not None:
            self.usage = messages_usage(chunk)
        for choice in chunk.get("choices") or ():
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            self.add_text("thinking", text_of(delta, "reasoning_content", "reasoning"))
            self.add_text("text", text_of(delta, "content"))
            refusal = text_of(delta, "refusal")
            self.add_text("text", refusal)
            self.is_refusal = self.is_refusal or bool(refusal)
            self.add_calls(delta.get("tool_calls") or ())
            if choice.get("finish_reason") is not None:
                self.finish_reason = choice["finish_reason"]
        frames = []
        while len(self.parts) > 1 and self.parts[0].is_whole():
            frames += self.send_first()
            self.parts.pop(0)
        return [*frames, *self.send_first()]

    def add_text(self, kind: str, text: str) -> None:
        if not text:
            return
        if not self.parts or self.parts[-1].kind != kind:
            self.parts.append(ReplyPart(kind))
        self.parts[-1].arrived.append(text)

    def add_calls(self, fragments: Sequence[Mapping[str, Any]]) -> None:
        for place, fragment in enumerate(fragments):
            index = fragment.get("index")
            index = place if index is None else index
            function = fragment.get("function") or {}
            call_id, name, arguments = (
                text_of(fragment, "id"),
                text_of(function, "name"),
                text_of(function, "arguments"),
            )
            call = self.calls.get(index)
            if call is None or (name and begins_another(call, call_id, name, arguments)):
                call = self.calls[index] = ReplyPart("tool", position=self.call_count)
                self.call_count += 1
                self.parts.append(call)
            call.call_id = call.call_id or call_id
            call.name = call.name or name
            if not arguments:
                continue
            if not any(part is call for part in self.parts):
                if arguments.isspace():
                    continue
                raise EngineAnswerError("a tool call went on after its arguments were whole")
            call.arrived.append(arguments)

    def send_first(self) -> list[bytes]:
        """The frames of what the first block holds and the client does not have."""
        if not self.parts:
            return []
        part = self.parts[0]
        if part.kind == "tool" and not part.name:
            return []
        text = "".join(part.arrived[part.sent :])
        part.sent = len(part.arrived)
        if part.kind == "thinking":
            return self.writer.thinking(text) if text else []
        if part.kind == "text":
            return self.writer.text(text) if text else []
        if part.is_open and not text:
            return []
        is_first, part.is_open = not part.is_open, True
        # Only the first event of a block names the ID, so one that the backend sends later changes nothing.
        call_id = part.call_id or new_call_id()
        return self.writer.tool_call(part.position, call_id, part.name, text, announced=is_first)

    def finish(self, extra: Mapping[str, Any]) -> list[bytes]:
        """The rest of the blocks and the end of the message, whose ``message_delta`` also holds ``extra``."""
        frames = []
        while self.parts:
            if self.parts[0].kind == "tool" and not self.parts[0].name and self.finish_reason != "length":
                raise EngineAnswerError("a tool call of the backend has no name")
            frames += self.send_first()
            self.parts.pop(0)
        reason = stop_reason(self.finish_reason, has_tools=bool(self.calls), is_refusal=self.is_refusal)
        return [*frames, *self.writer.end({"stop_reason": reason, "stop_sequence": None, **extra}, usage=self.usage)]


__all__ = ["MessagesEvents", "messages_reply"]
