"""Provider stream records and the receipts appended to inference responses."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Mapping
from typing import Any

from aiohttp import web
from reef_client.provider_protocol import SSE_DONE, SSEFrameDecoder, frame_data

from reef.core.errors import INFERENCE_ABORT_ERROR
from reef.core.http.wire import decode_header_value
from reef.inference.chat_streaming import (
    CHECKED_FRAME_BYTES,
    is_error_event,
    is_terminal_sse_payload,
    parse_sse_payload,
    payload_failure,
    sse_frame,
    sse_payloads,
    stored_stream_events,
)
from reef.inference.types import InferenceStream

UNSET_AGGREGATED_TEXT = object()

#: The output item type OpenRouter streams for its web search server tool, and the item type Codex reads
#: for a web search (actions ``search``, ``open_page``, ``find_in_page``).
OPENROUTER_WEB_SEARCH_ITEM = "openrouter:web_search"
WEB_SEARCH_CALL_ITEM = "web_search_call"


def frame_for_codex_from_payload(frame: bytes, payload: dict[str, Any] | None) -> bytes:
    """Rewrite one Responses SSE ``frame`` using its already-parsed ``payload``."""
    if payload is None or OPENROUTER_WEB_SEARCH_ITEM.encode("ascii") not in frame:
        return frame
    kind = payload.get("type")
    if kind in ("response.output_item.added", "response.output_item.done") and isinstance(payload.get("item"), dict):
        item = payload["item"]
        if item.get("type") != OPENROUTER_WEB_SEARCH_ITEM:
            return frame
        payload = {**payload, "item": {**item, "type": WEB_SEARCH_CALL_ITEM}}
    elif kind == "response.completed" and isinstance(payload.get("response"), dict):
        output = payload["response"].get("output")
        if not isinstance(output, list) or not any(
            isinstance(item, dict) and item.get("type") == OPENROUTER_WEB_SEARCH_ITEM for item in output
        ):
            return frame
        rewritten_output = [
            (
                {**item, "type": WEB_SEARCH_CALL_ITEM}
                if isinstance(item, dict) and item.get("type") == OPENROUTER_WEB_SEARCH_ITEM
                else item
            )
            for item in output
        ]
        payload = {**payload, "response": {**payload["response"], "output": rewritten_output}}
    else:
        return frame
    return _rewritten_sse_frame(frame, payload)


def chat_completion_chunk_identity_from_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the stable wire identity fields from one parsed OpenAI chunk."""
    if payload is None or payload.get("object") != "chat.completion.chunk":
        return {}
    return {
        key: payload[key]
        for key in ("id", "object", "created", "model", "system_fingerprint", "service_tier")
        if key in payload
    }


def _rewritten_sse_frame(frame: bytes, payload: dict[str, Any]) -> bytes:
    """The frame with its data lines replaced by one line carrying ``payload``; every other line kept."""

    lines = frame.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    head = [line for line in lines if not line.startswith("data:")]
    while head and not head[-1]:
        head.pop()
    return "".join(f"{line}\n" for line in head).encode() + sse_frame(payload, compact=True)


def receipt_sse_events(
    path: str,
    chat_identity: Mapping[str, Any],
    terminal: bytes,
    agent_record_id: str,
) -> tuple[bytes, ...]:
    """Return terminal event(s) carrying a receipt for a persisted record.

    Chat Completions gets an empty-choice metadata chunk immediately before
    ``[DONE]``, following the same placement as OpenAI's final usage chunk.
    Anthropic's existing ``message_stop`` event and the Responses terminal
    event (``response.completed``) carry the metadata directly.
    """

    reef = {"agent_record_id": agent_record_id}
    if path == "/v1/chat/completions":
        base = {"object": "chat.completion.chunk", **chat_identity}
        metadata = {**base, "choices": [], "reef": reef}
        return (sse_frame(metadata, compact=True), terminal)

    if path == "/v1/messages":
        try:
            payload = json.loads(frame_data(terminal))
        except json.JSONDecodeError:
            payload = {"type": "message_stop"}
        if not isinstance(payload, dict):
            payload = {"type": "message_stop"}
        payload["reef"] = reef
        return (sse_frame(payload, event="message_stop", compact=True),)

    if path == "/v1/responses":
        try:
            payload = json.loads(frame_data(terminal))
        except json.JSONDecodeError:
            return (terminal,)
        if not isinstance(payload, dict):
            return (terminal,)
        payload["reef"] = reef
        return (sse_frame(payload, event=str(payload.get("type")), compact=True),)

    return (terminal,)


def stream_record(
    stream: InferenceStream,
    body: bytes,
    *,
    complete: bool,
    error: str | None = None,
    aggregated_text: str | object | None = UNSET_AGGREGATED_TEXT,
) -> dict[str, Any]:
    decoded_headers = {decode_header_value(name): decode_header_value(value) for name, value in stream.headers.items()}
    record_response = stream.record_response
    if record_response is not None:
        captured_response = dict(record_response)
        captured_response["stream_delivery"] = {
            "status": stream.status,
            "headers": decoded_headers,
            "complete": complete,
            **({"error": error} if error is not None else {}),
        }
        return captured_response
    response: dict[str, Any] = {
        "stream": True,
        "status": stream.status,
        "headers": decoded_headers,
        "complete": complete,
        **(stream.capture if complete else {}),
    }
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        response["body_base64"] = base64.b64encode(body).decode("ascii")
    else:
        response["body"] = text
        if complete:
            if aggregated_text is UNSET_AGGREGATED_TEXT:
                aggregated = aggregate_sse_text(text)
            elif isinstance(aggregated_text, str):
                aggregated = aggregated_text
            else:
                aggregated = None
            if aggregated is not None:
                response["message"] = {"role": "assistant", "content": aggregated}
    if error is not None:
        response["error"] = error
    return response


class StreamedText:
    """The text of the primary choice of one streamed reply, read from its events in order.

    Values: ``parts`` holds the text deltas of the primary choice so far, in order. ``has_tool_use`` is False until
    an event carries a tool call or another output item that is no message or reasoning, then True for good.
    ``text`` is the joined ``parts``, or None when ``has_tool_use`` is True or no delta arrived.

    Purpose: ``SSERelay`` adds each event of an opaque stream as it relays it, and ``aggregate_sse_text`` adds the
    events of a stored body. ``add`` reads the Chat Completions, Responses and Anthropic shapes.
    """

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.has_tool_use = False

    @property
    def text(self) -> str | None:
        if self.has_tool_use or not self.parts:
            return None
        return "".join(self.parts)

    def add(self, event: Mapping[str, Any]) -> None:
        """Add the text delta of ``event``, or note its tool use. An event of another choice changes nothing."""
        if self.has_tool_use:
            return
        choices = event.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            if choice.get("index") not in (None, 0):
                return
            delta = choice.get("delta")
            if isinstance(delta, dict):
                if delta.get("tool_calls"):
                    self.has_tool_use = True
                    return
                if isinstance(delta.get("content"), str):
                    self.parts.append(delta["content"])
            return
        kind = event.get("type")
        if kind == "response.output_item.added":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") not in ("message", "reasoning"):
                self.has_tool_use = True
        elif kind == "response.output_text.delta":
            if isinstance(event.get("delta"), str):
                self.parts.append(event["delta"])
        elif kind == "content_block_start":
            block = event.get("content_block")
            if isinstance(block, dict) and block.get("type") == "tool_use":
                self.has_tool_use = True
        elif kind == "content_block_delta":
            delta = event.get("delta")
            if isinstance(delta, dict):
                if delta.get("type") == "input_json_delta":
                    self.has_tool_use = True
                elif isinstance(delta.get("text"), str):
                    self.parts.append(delta["text"])


def aggregate_sse_text(body: str) -> str | None:
    """Concatenate the primary choice's text deltas from an SSE body (Chat
    Completions, Responses and Anthropic shapes); None for tool-using turns or
    when no text is recognized."""
    text = StreamedText()
    for event in stored_stream_events(body.encode()):
        text.add(event)
        if text.has_tool_use:
            return None
    return text.text


class SSERelay:
    """Relays an engine's SSE frames to the client, holding back the terminal event.

    Values: ``path`` is the route; ``response`` the client's stream; ``stream_rewrites`` the names of
    the changes to its frames (``run.stream_rewrites`` of the adapter); ``chat_identity``
    the chat-completion identity of the first frame that carries one; ``terminal``
    the held-back terminal frame, once it arrived. ``captured_stream`` is true when the handler keeps the response
    of the stream for the record (``InferenceStream.record_response``). It requires consuming and checking bytes
    after the terminal frame; an opaque proxy instead ends at the first terminal frame, regardless of chunk
    boundaries.
    ``error`` is None until a decoded frame reports failure, then retains the first failure description.
    ``stream_error`` is None until a decoded frame reports a non-abort failure, then retains the first description.
    ``aggregated_text`` is the text of an opaque stream's primary choice. It is None for a captured stream: the
    record takes the handler's response, so the relay collects no text of it.

    A stream is one frame for each token. A frame before the terminal one without a match of ``CHECKED_FRAME_BYTES``
    can change only ``chat_identity`` and ``aggregated_text``. The relay reads the JSON of such a frame of an opaque
    stream for these two alone, and writes one of a captured stream without reading it, once ``chat_identity`` is
    known or when the route has none.

    The frames that arrive in one chunk go out in one write. A slow stream has one frame in a chunk, so no frame
    waits for another. The frames before a frame that reports a failure go out in a write of their own, before the
    relay keeps the failure: when that write raises, ``error`` is as it was, as when each frame had its own write.

    Purpose: the replica writes the record's receipt frames before the terminal event.
    """

    def __init__(
        self, path: str, response: web.StreamResponse, *, stream_rewrites: tuple[str, ...], captured_stream: bool
    ) -> None:
        self.path = path
        self.response = response
        self.stream_rewrites = stream_rewrites
        self.captured_stream = captured_stream
        self.decoder = SSEFrameDecoder()
        self.chat_identity: dict[str, Any] = {}
        self.terminal: bytes | None = None
        self.error: str | None = None
        self.stream_error: str | None = None
        self.text = StreamedText()
        self.text_done = False

    @property
    def aggregated_text(self) -> str | None:
        """Primary choice's concatenated text deltas from parsed frames, or None for tool turns / empty output."""
        return self.text.text

    async def feed(self, chunk: bytes) -> bool:
        """Write the frames that ``chunk`` completes; return whether the terminal event arrived."""
        return await self.write(self.decoder.feed(chunk))

    async def finish(self) -> bool:
        """Write what the decoder still holds; return whether the terminal event arrived."""
        frames, remainder = self.decoder.finalize()
        await self.write(frames)
        if remainder:
            if self.terminal is not None and remainder.strip():
                raise ValueError("the engine sent data after its terminal event")
            await self.response.write(remainder)
        return self.terminal is not None

    async def write(self, frames: Iterable[bytes]) -> bool:
        """Write ``frames`` to the client, also those before a frame that raises; return whether the terminal event
        arrived. The frames go out in one write, or in one more for each frame that reports a failure."""
        ready: list[bytes] = []
        try:
            return await self.relayed(frames, ready)
        finally:
            await self.flush(ready)

    async def flush(self, ready: list[bytes]) -> None:
        """Write the frames of ``ready`` to the client in one write. ``ready`` is empty after it, also when the
        write raises."""
        if ready:
            data = b"".join(ready)
            ready.clear()
            await self.response.write(data)

    async def relayed(self, frames: Iterable[bytes], ready: list[bytes]) -> bool:
        """Read ``frames`` in order and add each one that the client gets now to ``ready``; return whether the terminal
        event arrived. The frames before one that reports a failure are written first (``flush``)."""
        for frame in frames:
            unchecked = self.terminal is None and CHECKED_FRAME_BYTES.search(frame) is None
            if unchecked and self.captured_stream and (self.chat_identity or self.path != "/v1/chat/completions"):
                ready.append(frame)
                continue
            data = frame_data(frame)
            if unchecked and "\n" not in data:
                # No check below can hold for this frame: it gives its text and its identity only.
                payload = parse_sse_payload(data)
                if payload is not None and not self.text_done and not self.captured_stream:
                    self.text.add(payload)
                if not self.chat_identity:
                    self.chat_identity = chat_completion_chunk_identity_from_payload(payload)
                ready.append(frame)
                continue
            if self.terminal is not None:
                if not self.captured_stream:
                    return True
                if data == SSE_DONE or all(not line or line.startswith(b":") for line in frame.splitlines()):
                    continue
                raise ValueError("the engine sent data after its terminal event")
            # A sender that leaves out the empty lines between events puts several payloads in one frame
            # (``sse_payloads``). Each one counts for the failure; the text stops at the first ``[DONE]``, as
            # ``stream_events`` reads it. The frame's event line is read once.
            payload = parse_sse_payload(data)
            failure = "the provider reported a stream error" if is_error_event(frame) else None
            # Data of one line is one payload: only data of several lines can hold several (``sse_payloads``).
            for part in sse_payloads(frame) if "\n" in data else (data,):
                if part == SSE_DONE:
                    self.text_done = True
                    continue
                parsed = payload if part == data else parse_sse_payload(part)
                if parsed is None:
                    continue
                failure = failure or payload_failure(parsed)
                if not self.text_done and not self.captured_stream:
                    self.text.add(parsed)
            if failure is not None:
                # A client that left ends the stream at the frames before this one: their write raises, and the
                # failure does not count. ``StreamRelay`` records a stream that such a client cut only with it.
                await self.flush(ready)
                self.error = self.error or failure
                if failure != INFERENCE_ABORT_ERROR:
                    self.stream_error = self.stream_error or failure
            if "openrouter_web_search" in self.stream_rewrites:
                frame = frame_for_codex_from_payload(frame, payload)
            if is_terminal_sse_payload(self.path, data, payload):
                self.terminal = frame
                continue
            if not self.chat_identity:
                self.chat_identity = chat_completion_chunk_identity_from_payload(payload)
            ready.append(frame)
        return self.terminal is not None


__all__ = [
    "SSERelay",
    "StreamedText",
    "aggregate_sse_text",
    "chat_completion_chunk_identity_from_payload",
    "frame_for_codex_from_payload",
    "receipt_sse_events",
    "stream_record",
]
