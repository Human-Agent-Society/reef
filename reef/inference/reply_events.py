"""The chunks of a Chat Completions stream as the events of a dialect that sends one part of the reply at a time."""

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from reef.core.trajectory.streams import has_whole_arguments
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


def reasoning_and_text(message: Mapping[str, Any]) -> tuple[str, str]:
    """The reasoning and the text of a whole chat ``message``, each "" when it has none."""
    reasoning, text = text_of(message, "reasoning_content", "reasoning"), text_of(message, "content")
    if not reasoning and (inline := INLINE_REASONING.match(text)) is not None:
        reasoning, text = inline.groups()
    return reasoning, text


@dataclass
class ReplyPart:
    """One part of a streamed reply, from its first chunk to its last event.

    Values: ``kind`` is ``thinking``, ``text``, ``refusal`` or ``tool``. ``position`` counts the tool calls before it.
    ``call_id`` and ``name`` are those of a tool call, as the backend sent them and empty until then. ``arrived`` holds
    its text or arguments so far, in order, and the first ``sent`` of them went to the client. ``is_open`` is true once
    the client knows the part.
    """

    kind: str
    position: int = 0
    call_id: str = ""
    name: str = ""
    arrived: list[str] = field(default_factory=list)
    sent: int = 0
    is_open: bool = False

    def is_whole(self) -> bool:
        """Whether no more of the part can arrive once a later part began. Only the JSON of a tool call says so: the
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


class ReplyEvents[EventT](ABC):
    """The events of one stream, made from the chunks of a Chat Completions stream.

    The client gets one part after the other. Chat Completions names the tool call of each fragment by its index, so the
    fragments of parallel calls can alternate. ``parts`` holds the parts that did not end yet, in the order in which
    they began, and only the first goes to the client. A later part waits until the first one is whole or the reply
    ends, so each fragment reaches its own call.

    Values: ``calls`` maps an index of the stream to its newest call; some backends give every call index 0 and only a
    new ID. ``finish_reason`` is what the chunks said so far. Use: send the events of ``add`` for each chunk, then those
    of ``last_parts``. ``EngineAnswerError`` for a chunk that no stream of the dialect can express. A subclass is one
    dialect: it writes the events of a part (``write``, ``close``).
    """

    def __init__(self) -> None:
        self.parts: list[ReplyPart] = []
        self.calls: dict[int, ReplyPart] = {}
        self.call_count = 0
        self.finish_reason: object = None

    @abstractmethod
    def write(self, part: ReplyPart, text: str, *, is_first: bool) -> list[EventT]:
        """The events for ``text``, the next text or arguments of ``part``. ``is_first`` is true for the first of a
        part, whose ``text`` is empty only for a tool call."""

    @abstractmethod
    def close(self, part: ReplyPart, *, is_cut: bool) -> list[EventT]:
        """The events that end ``part``, which the client knows. ``is_cut`` is true when the token limit or
        a content filter ended the reply in it."""

    def add(self, chunk: Mapping[str, Any]) -> list[EventT]:
        """The events that the next ``chunk`` completes."""
        for choice in chunk.get("choices") or ():
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            self.add_text("thinking", text_of(delta, "reasoning_content", "reasoning"))
            self.add_text("text", text_of(delta, "content"))
            self.add_text("refusal", text_of(delta, "refusal"))
            self.add_calls(delta.get("tool_calls") or ())
            if choice.get("finish_reason") is not None:
                self.finish_reason = choice["finish_reason"]
        events = []
        while len(self.parts) > 1 and self.parts[0].is_whole():
            events += self.end_first(is_cut=False)
        return [*events, *self.send_first()]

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

    def send_first(self) -> list[EventT]:
        """The events of what the first part holds and the client does not have."""
        if not self.parts:
            return []
        part = self.parts[0]
        if part.kind == "tool" and not part.name:
            return []
        text = "".join(part.arrived[part.sent :])
        part.sent = len(part.arrived)
        if part.is_open and not text:
            return []
        is_first, part.is_open = not part.is_open, True
        return self.write(part, text, is_first=is_first)

    def end_first(self, *, is_cut: bool) -> list[EventT]:
        events = self.send_first()
        part = self.parts.pop(0)
        return [*events, *self.close(part, is_cut=is_cut)] if part.is_open else events

    def last_parts(self) -> list[EventT]:
        """The rest of the parts, once the stream ended."""
        events = []
        is_cut = self.finish_reason in ("content_filter", "length")
        while self.parts:
            if self.parts[0].kind == "tool" and not self.parts[0].name and self.finish_reason != "length":
                raise EngineAnswerError("a tool call of the backend has no name")
            # Any call that still waits is cut, and of the texts only the last.
            events += self.end_first(is_cut=is_cut and (self.parts[0].kind == "tool" or len(self.parts) == 1))
        return events


__all__ = ["ReplyEvents", "ReplyPart", "reasoning_and_text", "text_of"]
