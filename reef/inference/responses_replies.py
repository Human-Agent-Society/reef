"""Chat Completions replies as replies of the OpenAI Responses API, for a backend that serves Chat Completions alone.

``ResponsesEvents`` converts a stream of chunks, and ``responses_reply`` a whole reply as a stream of one chunk. The
requests are ``reef.core.responses_requests`` and ``reef.inference.dialects.ResponsesCall``.
"""

import json
import time
import uuid
from collections.abc import Mapping
from typing import Any

from reef_client.provider_protocol import usage_of

from reef.core.responses_requests import ResponsesTools
from reef.inference.chat_streaming import JSON_READ_ERRORS, new_call_id
from reef.inference.reply_events import ReplyEvents, ReplyPart, reasoning_and_text
from reef.inference.types import EngineAnswerError

#: The fields of a request that its response repeats, with the value of a request that leaves them out.
REPEATED_FIELDS: Mapping[str, Any] = {
    "instructions": None,
    "max_output_tokens": None,
    "metadata": {},
    "parallel_tool_calls": True,
    "reasoning": None,
    "temperature": None,
    "text": {"format": {"type": "text"}},
    "tool_choice": "auto",
    "tools": [],
    "top_p": None,
    "truncation": "disabled",
}


def detail(usage: Mapping[str, Any], group: str, name: str) -> int:
    """The count ``name`` of the details ``group`` of a chat usage; 0 when the backend does not report it."""
    details = usage.get(group)
    count = details.get(name) if isinstance(details, Mapping) else None
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0


def responses_usage(response: Mapping[str, Any]) -> dict[str, Any] | None:
    """The usage of a chat ``response`` as the Responses API counts it, or None when the response reports none."""
    counted, usage = usage_of(response), response.get("usage")
    if counted is None or not isinstance(usage, Mapping):
        return None
    return {
        "input_tokens": counted["input_tokens"],
        "input_tokens_details": {"cached_tokens": detail(usage, "prompt_tokens_details", "cached_tokens")},
        "output_tokens": counted["output_tokens"],
        "output_tokens_details": {
            "reasoning_tokens": detail(usage, "completion_tokens_details", "reasoning_tokens"),
        },
        "total_tokens": counted["input_tokens"] + counted["output_tokens"],
    }


def custom_input(arguments: str) -> str:
    """The free text of a custom tool's call, which the model gives as the argument ``content``. Arguments without it
    are the text themselves."""
    try:
        value = json.loads(arguments)
    except JSON_READ_ERRORS:
        return arguments
    content = value.get("content") if isinstance(value, dict) else None
    return content if isinstance(content, str) else arguments


class ResponsesEvents(ReplyEvents[dict[str, Any]]):
    """The events of one Responses stream (``ReplyEvents``), whose parts are its output items.

    Codex runs a tool call as soon as its item is done. So a call that the token limit cut never is, and it is not in
    the response. The input of a custom tool goes out when it is whole, because the model writes it as JSON.

    Values: ``response`` is the response so far; at the end it holds the finished items. ``item`` is the open item, and
    ``item_index`` its index, -1 before the first. A call that was cut keeps its index, so that no two items share one.
    Use: send ``start``, then the events of ``add`` for each chunk, then those of ``finish``.
    """

    def __init__(self, request: Mapping[str, Any], tools: ResponsesTools, *, model: str) -> None:
        super().__init__()
        self.tools = tools
        self.event_count = 0
        self.item: dict[str, Any] = {}
        self.item_index = -1
        self.response: dict[str, Any] = {
            "id": f"resp_{uuid.uuid4().hex}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "in_progress",
            "error": None,
            "incomplete_details": None,
            "model": model,
            "output": [],
            **{
                name: request[name] if request.get(name) is not None else default
                for name, default in REPEATED_FIELDS.items()
            },
            # Reef keeps no response that a later request can name.
            "previous_response_id": None,
            "store": False,
            "usage": None,
        }

    def event(self, kind: str, **fields: object) -> dict[str, Any]:
        self.event_count += 1
        return {"type": f"response.{kind}", "sequence_number": self.event_count - 1, **fields}

    def item_event(self, kind: str, **fields: object) -> dict[str, Any]:
        """An event of the text or the arguments of the open item."""
        return self.event(kind, item_id=self.item["id"], output_index=self.item_index, **fields)

    def start(self) -> list[dict[str, Any]]:
        return [self.event(kind, response={**self.response, "output": []}) for kind in ("created", "in_progress")]

    def add(self, chunk: Mapping[str, Any]) -> list[dict[str, Any]]:
        if chunk.get("usage") is not None:
            self.response["usage"] = responses_usage(chunk)
        return super().add(chunk)

    def write(self, part: ReplyPart, text: str, *, is_first: bool) -> list[dict[str, Any]]:
        if part.kind == "tool":
            events = self.open_call(part) if is_first else []
            # ``close`` sends the input of a custom tool.
            is_sent = bool(text) and self.item["type"] == "function_call"
            return [*events, self.item_event("function_call_arguments.delta", delta=text)] if is_sent else events
        events = self.open_text(part) if is_first else []
        if part.kind == "thinking":
            return [*events, self.item_event("reasoning_summary_text.delta", summary_index=0, delta=text)]
        kind = "refusal.delta" if part.kind == "refusal" else "output_text.delta"
        return [*events, self.item_event(kind, content_index=0, delta=text)]

    def open(self, item: dict[str, Any]) -> dict[str, Any]:
        self.item = item
        self.item_index += 1
        return self.event("output_item.added", output_index=self.item_index, item=dict(item))

    def open_call(self, part: ReplyPart) -> list[dict[str, Any]]:
        tool, code = self.tools.called(part.name), uuid.uuid4().hex
        item: dict[str, Any] = {
            "id": f"ctc_{code}" if tool.is_custom else f"fc_{code}",
            "type": "custom_tool_call" if tool.is_custom else "function_call",
            "status": "in_progress",
            "call_id": part.call_id or new_call_id(),
            "name": tool.name,
            "input" if tool.is_custom else "arguments": "",
        }
        return [self.open({**item, "namespace": tool.namespace} if tool.namespace else item)]

    def open_text(self, part: ReplyPart) -> list[dict[str, Any]]:
        code = uuid.uuid4().hex
        if part.kind == "thinking":
            # Codex does not read an item without its summary.
            added = self.open({"id": f"rs_{code}", "type": "reasoning", "summary": []})
            empty = {"type": "summary_text", "text": ""}
            return [added, self.item_event("reasoning_summary_part.added", summary_index=0, part=empty)]
        item = {"id": f"msg_{code}", "type": "message", "role": "assistant", "status": "in_progress", "content": []}
        return [
            self.open(item),
            self.item_event("content_part.added", content_index=0, part=content_part(part.kind, "")),
        ]

    def close(self, part: ReplyPart, *, is_cut: bool) -> list[dict[str, Any]]:
        text = "".join(part.arrived)
        if part.kind == "tool":
            if is_cut and not part.is_whole():
                return []
            events = self.close_call(text)
        elif part.kind == "thinking":
            whole = {"type": "summary_text", "text": text}
            self.item = {**self.item, "summary": [whole]}
            events = [
                self.item_event("reasoning_summary_text.done", summary_index=0, text=text),
                self.item_event("reasoning_summary_part.done", summary_index=0, part=whole),
            ]
        else:
            shown = content_part(part.kind, text)
            self.item = {**self.item, "status": "incomplete" if is_cut else "completed", "content": [shown]}
            is_refusal = part.kind == "refusal"
            said = {"refusal": text} if is_refusal else {"text": text}
            events = [
                self.item_event("refusal.done" if is_refusal else "output_text.done", content_index=0, **said),
                self.item_event("content_part.done", content_index=0, part=shown),
            ]
        done = self.event("output_item.done", output_index=self.item_index, item=self.item)
        self.response["output"].append(self.item)
        return [*events, done]

    def close_call(self, arguments: str) -> list[dict[str, Any]]:
        if self.item["type"] == "custom_tool_call":
            text = custom_input(arguments)
            self.item = {**self.item, "status": "completed", "input": text}
            return [
                self.item_event("custom_tool_call_input.delta", delta=text),
                self.item_event("custom_tool_call_input.done", input=text),
            ]
        self.item = {**self.item, "status": "completed", "arguments": arguments}
        return [self.item_event("function_call_arguments.done", name=self.item["name"], arguments=arguments)]

    def finish(self, logprobs: list[Any] | None) -> list[dict[str, Any]]:
        """The rest of the items and the end of the response. With ``logprobs``, the log probabilities of the reply's
        tokens, each text of the response holds them."""
        events = self.last_parts()
        if not self.item:
            # A client that resends the output needs a turn of the assistant after the user's.
            empty = ReplyPart("text")
            events += [*self.open_text(empty), *self.close(empty, is_cut=False)]
        reasons = {"content_filter": "content_filter", "length": "max_output_tokens"}
        reason = reasons.get(str(self.finish_reason))
        if reason is not None:
            self.response["incomplete_details"] = {"reason": reason}
        self.response["status"] = "completed" if reason is None else "incomplete"
        if logprobs is not None:
            self.response["output"] = [with_logprobs(item, logprobs) for item in self.response["output"]]
        return [*events, self.event(self.response["status"], response=self.response)]


def content_part(kind: str, text: str) -> dict[str, Any]:
    """The content of a message item, whose ``kind`` is ``text`` or ``refusal``."""
    return (
        {"type": "refusal", "refusal": text}
        if kind == "refusal"
        else {"type": "output_text", "text": text, "annotations": []}
    )


def with_logprobs(item: dict[str, Any], logprobs: list[Any]) -> dict[str, Any]:
    if item["type"] != "message":
        return item
    return {**item, "content": [{**part, "logprobs": logprobs} for part in item["content"]]}


def responses_reply(
    completion: Mapping[str, Any], request: Mapping[str, Any], tools: ResponsesTools, logprobs: list[Any] | None
) -> dict[str, Any]:
    """The response to ``request`` of a whole chat ``completion``. ``EngineAnswerError`` for a completion that holds no
    message, or a tool call without a name."""
    choices = completion.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise EngineAnswerError("the backend's answer holds no message")
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or not all(
        isinstance(call, Mapping) and isinstance(call.get("function"), Mapping) for call in calls
    ):
        raise EngineAnswerError("the reply's tool_calls are not a list of calls")
    reasoning, text = reasoning_and_text(message)
    delta = {
        "reasoning_content": reasoning,
        "content": text,
        "refusal": message.get("refusal"),
        # A whole reply holds each call once, so its place tells it apart.
        "tool_calls": [{**call, "index": place} for place, call in enumerate(calls)],
    }
    events = ResponsesEvents(request, tools, model=str(completion.get("model") or request.get("model") or "active"))
    events.add({"choices": [{"delta": delta, "finish_reason": choice.get("finish_reason")}]})
    events.response["usage"] = responses_usage(completion)
    events.finish(logprobs)
    return events.response


__all__ = ["ResponsesEvents", "responses_reply"]
