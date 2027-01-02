"""The reply that the record of a streamed call holds.

Reef records a stream that it did not capture as the bytes that it sent to the client. This module folds those bytes
into the provider's response, also for a stream that ended early: then the response is what the client received.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator, Mapping
from typing import Any

from reef_client.provider_protocol import StreamFold, stream_events

from reef.core.errors import inference_incomplete


def recorded_response(response: Mapping[str, Any]) -> Mapping[str, Any]:
    """The provider response of a recorded ``response``, with only the finished tool calls of an unfinished reply.

    The record of a stream (``stream`` true with a ``body`` or ``body_base64``) gives the response that its events add
    up to (``StreamFold``). A stream whose events build no response, and any other response, is returned as it is. A
    reply is unfinished when ``inference_incomplete`` holds for ``response``. It loses each tool call whose arguments
    did not arrive in full, because no client runs such a call.
    """
    unfinished = inference_incomplete(response)
    folded = folded_response(response, unfinished=unfinished)
    if folded is None:
        return response
    return without_partial_tool_calls(folded) if unfinished else folded


def recorded_events(response: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """The events of a recorded stream, read one at a time. None for a record without readable bytes."""
    body, encoded = response.get("body"), response.get("body_base64")
    try:
        if isinstance(body, str):
            content = body.encode("utf-8")
        else:
            content = base64.b64decode(encoded) if isinstance(encoded, str) else b""
    except ValueError:
        # A client can import any record, and a damaged one must not stop its reader.
        return
    yield from stream_events([content])


def folded_response(response: Mapping[str, Any], *, unfinished: bool) -> Mapping[str, Any] | None:
    """The response that a recorded stream adds up to, ``response`` itself when it is no recorded stream, or None for
    a stream whose events build no reply or are malformed. With ``unfinished``, an Anthropic tool block without its
    ``content_block_stop`` is left out."""
    if response.get("stream") is not True:
        return response
    events = list(recorded_events(response))
    fold = StreamFold()
    try:
        open_tools = open_tool_blocks(events) if unfinished else frozenset()
        for event in events:
            if event.get("type") not in CONTENT_BLOCK_EVENTS or event.get("index", 0) not in open_tools:
                fold.add(event)
        folded = fold.response
        # A terminal event that holds output items holds the whole reply.
        is_whole = fold.terminal_response is not None and bool(fold.terminal_response.get("output"))
        if unfinished and not is_whole and folded is not None and isinstance(folded.get("output"), list):
            folded = {**folded, "output": [*finished_items(events), *open_text_items(events)]}
    except (AttributeError, KeyError, TypeError):
        # Reef relays any bytes that an engine sends. A malformed event must not stop the reader of the records.
        return None
    if folded is None or not any(isinstance(folded.get(name), list) for name in ("choices", "output", "content")):
        return None
    return folded


#: The Anthropic events of one content block, each with the block's ``index``.
CONTENT_BLOCK_EVENTS = frozenset({"content_block_start", "content_block_delta", "content_block_stop"})


def open_tool_blocks(events: list[dict[str, Any]]) -> frozenset[int]:
    """The indexes of the Anthropic tool blocks that ``events`` start and do not stop."""
    started = {
        event.get("index", 0)
        for event in events
        if event.get("type") == "content_block_start"
        and isinstance(event.get("content_block"), Mapping)
        and event["content_block"].get("type") != "text"
        and "input" in event["content_block"]
    }
    return frozenset(
        started - {event.get("index", 0) for event in events if event.get("type") == "content_block_stop"}
    )


def finished_items(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The output items of a Responses stream that ``events`` finish, in output order."""
    items = {
        event.get("output_index", 0): event["item"]
        for event in events
        if event.get("type") == "response.output_item.done" and isinstance(event.get("item"), dict)
    }
    return [items[index] for index in sorted(items)]


def open_text_items(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An assistant message for each output item of a Responses stream that got text in ``events`` and did not finish,
    in output order. The fold keeps such text only when no message finished before it."""
    finished = {event.get("output_index", 0) for event in events if event.get("type") == "response.output_item.done"}
    texts: dict[int, str] = {}
    for event in events:
        index = event.get("output_index", 0)
        if event.get("type") == "response.output_text.delta" and index not in finished:
            texts[index] = texts.get(index, "") + event["delta"]
    return [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": texts[index]}]}
        for index in sorted(texts)
    ]


def without_partial_tool_calls(response: Mapping[str, Any]) -> Mapping[str, Any]:
    """A chat completion without the tool calls whose ``arguments`` are not the JSON text of an object. Any other
    response is returned as it is: its fold holds only finished tool calls."""
    choices = response.get("choices")
    if not isinstance(choices, list):
        return response
    kept_choices = []
    for choice in choices:
        message = choice.get("message") if isinstance(choice, Mapping) else None
        if isinstance(message, Mapping) and isinstance(message.get("tool_calls"), list):
            calls = [call for call in message["tool_calls"] if has_whole_arguments(call)]
            message = {key: value for key, value in message.items() if key != "tool_calls"}
            choice = {**choice, "message": {**message, "tool_calls": calls} if calls else message}
        kept_choices.append(choice)
    return {**response, "choices": kept_choices}


def has_whole_arguments(call: object) -> bool:
    """Whether the chat tool call ``call`` has ``arguments`` that are the JSON text of an object."""
    function = call.get("function") if isinstance(call, Mapping) else None
    arguments = function.get("arguments") if isinstance(function, Mapping) else None
    try:
        return isinstance(arguments, str) and isinstance(json.loads(arguments), dict)
    except (ValueError, RecursionError):
        # Python also refuses a number with too many digits and brackets that are nested too deep.
        return False


__all__ = ["recorded_events", "recorded_response"]
