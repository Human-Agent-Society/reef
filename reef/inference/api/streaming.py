"""Provider stream records and the receipts appended to inference responses."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from aiohttp import web
from reef_client.provider_protocol import SSE_DONE, SSEFrameDecoder, frame_data, frame_payloads, stream_events

from reef.core.errors import INFERENCE_ABORT_ERROR
from reef.inference.chat_streaming import is_error_event, payload_failure
from reef.inference.types import InferenceStream

UNSET_AGGREGATED_TEXT = object()

#: Responses events that end a stream the model finished; ``incomplete`` is a normal stop at a token limit.
RESPONSES_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete"})

#: The output item type OpenRouter streams for its web search server tool, and the item type Codex reads
#: for a web search (actions ``search``, ``open_page``, ``find_in_page``).
OPENROUTER_WEB_SEARCH_ITEM = "openrouter:web_search"
WEB_SEARCH_CALL_ITEM = "web_search_call"

#: The bytes that a frame holds when ``SSERelay`` must read its JSON: a failure or an abort (``is_error_event``,
#: ``payload_failure``), the terminal event of a dialect (``is_terminal_sse_payload``), or the item that
#: ``frame_for_codex_from_payload`` rewrites. Each of those checks compares a key or a string value that has one of
#: these ASCII texts. JSON can also write a character of such a text as an escape, ``\u0020`` to ``\u007f``, and a
#: custom handler can use one, so such an escape is a match. A frame without a match passes every check. A match can
#: be text of the model: the relay then reads the frame, and the checks decide.
CHECKED_FRAME_BYTES = re.compile(
    rb"error|failed|abort|\[DONE\]|message_stop|response\.completed|response\.incomplete|openrouter:web_search"
    rb"|\\u00[2-7]"
)


def parse_sse_payload(data: str) -> dict[str, Any] | None:
    """Parse SSE ``data`` as a JSON object once; None for empty data, ``[DONE]``, or non-objects."""
    if not data or data == SSE_DONE:
        return None
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def is_terminal_sse_payload(path: str, data: str, payload: Mapping[str, Any] | None) -> bool:
    """Whether an SSE frame with ``data`` and parsed ``payload`` ends the stream for ``path``."""
    if path == "/v1/chat/completions":
        return data == SSE_DONE
    if payload is None:
        return False
    if path == "/v1/messages":
        return payload.get("type") == "message_stop"
    if path == "/v1/responses":
        return payload.get("type") in RESPONSES_TERMINAL_EVENTS
    return False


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
    data = f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    return ("\n".join([*head, data]) + "\n\n").encode()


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
        return (f"data: {json.dumps(metadata, ensure_ascii=False, separators=(',', ':'))}\n\n".encode(), terminal)

    if path == "/v1/messages":
        try:
            payload = json.loads(frame_data(terminal))
        except json.JSONDecodeError:
            payload = {"type": "message_stop"}
        if not isinstance(payload, dict):
            payload = {"type": "message_stop"}
        payload["reef"] = reef
        return (
            b"event: message_stop\n"
            + f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n".encode(),
        )

    if path == "/v1/responses":
        try:
            payload = json.loads(frame_data(terminal))
        except json.JSONDecodeError:
            return (terminal,)
        if not isinstance(payload, dict):
            return (terminal,)
        payload["reef"] = reef
        return (
            f"event: {payload.get('type')}\n".encode()
            + f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n".encode(),
        )

    return (terminal,)


def stream_record(
    stream: InferenceStream,
    body: bytes,
    *,
    complete: bool,
    error: str | None = None,
    aggregated_text: str | object | None = UNSET_AGGREGATED_TEXT,
) -> dict[str, Any]:
    record_response = stream.record_response
    if record_response is not None:
        captured_response = dict(record_response)
        captured_response["stream_delivery"] = {
            "status": stream.status,
            "headers": stream.headers,
            "complete": complete,
            **({"error": error} if error is not None else {}),
        }
        return captured_response
    response: dict[str, Any] = {
        "stream": True,
        "status": stream.status,
        "headers": stream.headers,
        "complete": complete,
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


def aggregate_sse_text(body: str) -> str | None:
    """Concatenate the primary choice's text deltas from an SSE body (Chat
    Completions, Responses and Anthropic shapes); None for tool-using turns or
    when no text is recognized."""

    parts: list[str] = []
    for event in stream_events([body.encode()]):
        choices = event.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            if choice.get("index") not in (None, 0):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                if delta.get("tool_calls"):
                    return None
                if isinstance(delta.get("content"), str):
                    parts.append(delta["content"])
            continue
        kind = event.get("type")
        if kind == "response.output_item.added":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") not in ("message", "reasoning"):
                return None
        elif kind == "response.output_text.delta":
            if isinstance(event.get("delta"), str):
                parts.append(event["delta"])
        elif kind == "content_block_start":
            block = event.get("content_block")
            if isinstance(block, dict) and block.get("type") == "tool_use":
                return None
        elif kind == "content_block_delta":
            delta = event.get("delta")
            if isinstance(delta, dict):
                if delta.get("type") == "input_json_delta":
                    return None
                if isinstance(delta.get("text"), str):
                    parts.append(delta["text"])
    return "".join(parts) if parts else None


class SSERelay:
    """Relays an engine's SSE frames to the client, holding back the terminal event.

    Values: ``path`` is the route; ``response`` the client's stream; ``for_codex`` whether frames are rewritten for
    a Codex client; ``chat_identity`` the chat-completion identity of the first frame that carries one; ``terminal``
    the held-back terminal frame, once it arrived. ``captured_stream`` is true when the handler keeps the response
    of the stream for the record (``InferenceStream.record_response``). It requires consuming and checking bytes
    after the terminal frame; an opaque proxy instead ends at the first terminal frame, regardless of chunk
    boundaries.
    ``error`` is None until a decoded frame reports failure, then retains the first failure description.
    ``stream_error`` is None until a decoded frame reports a non-abort failure, then retains the first description.
    ``aggregated_text`` is the text of an opaque stream's primary choice. It is None for a captured stream: the
    record takes the handler's response, so the relay collects no text of it.

    A captured stream is one frame for each token. The relay writes a frame of it without reading its JSON when
    the frame can change none of the values above: the terminal frame has not arrived, ``chat_identity`` is known
    or the route has none, and the frame has no match of ``CHECKED_FRAME_BYTES``.

    Purpose: the replica writes the record's receipt frames before the terminal event.
    """

    def __init__(self, path: str, response: web.StreamResponse, *, for_codex: bool, captured_stream: bool) -> None:
        self.path = path
        self.response = response
        self.for_codex = for_codex
        self.captured_stream = captured_stream
        self.decoder = SSEFrameDecoder()
        self.chat_identity: dict[str, Any] = {}
        self.terminal: bytes | None = None
        self.error: str | None = None
        self.stream_error: str | None = None
        self.text_parts: list[str] = []
        self.text_disqualified = False
        self.text_done = False

    @property
    def aggregated_text(self) -> str | None:
        """Primary choice's concatenated text deltas from parsed frames, or None for tool turns / empty output."""
        if self.text_disqualified or not self.text_parts:
            return None
        return "".join(self.text_parts)

    def record_text_delta(self, event: Mapping[str, Any]) -> None:
        if self.text_disqualified:
            return
        choices = event.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            if choice.get("index") not in (None, 0):
                return
            delta = choice.get("delta")
            if isinstance(delta, dict):
                if delta.get("tool_calls"):
                    self.text_disqualified = True
                    return
                if isinstance(delta.get("content"), str):
                    self.text_parts.append(delta["content"])
            return
        kind = event.get("type")
        if kind == "response.output_item.added":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") not in ("message", "reasoning"):
                self.text_disqualified = True
        elif kind == "response.output_text.delta":
            if isinstance(event.get("delta"), str):
                self.text_parts.append(event["delta"])
        elif kind == "content_block_start":
            block = event.get("content_block")
            if isinstance(block, dict) and block.get("type") == "tool_use":
                self.text_disqualified = True
        elif kind == "content_block_delta":
            delta = event.get("delta")
            if isinstance(delta, dict):
                if delta.get("type") == "input_json_delta":
                    self.text_disqualified = True
                elif isinstance(delta.get("text"), str):
                    self.text_parts.append(delta["text"])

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
        for frame in frames:
            if (
                self.captured_stream
                and self.terminal is None
                and (self.chat_identity or self.path != "/v1/chat/completions")
                and CHECKED_FRAME_BYTES.search(frame) is None
            ):
                await self.response.write(frame)
                continue
            data = frame_data(frame)
            if self.terminal is not None:
                if not self.captured_stream:
                    return True
                if data == SSE_DONE or all(not line or line.startswith(b":") for line in frame.splitlines()):
                    continue
                raise ValueError("the engine sent data after its terminal event")
            # A sender that leaves out the empty lines between events puts several payloads in one frame
            # (``frame_payloads``). Each one counts for the failure; the text stops at the first ``[DONE]``, as
            # ``stream_events`` reads it. The frame's event line is read once.
            payload = parse_sse_payload(data)
            failure = "the provider reported a stream error" if is_error_event(frame) else None
            # Data of one line is one payload: only data of several lines can hold several (``frame_payloads``).
            for part in frame_payloads(frame) if "\n" in data else (data,):
                if part == SSE_DONE:
                    self.text_done = True
                    continue
                parsed = payload if part == data else parse_sse_payload(part)
                if parsed is None:
                    continue
                failure = failure or payload_failure(parsed)
                if not self.text_done and not self.captured_stream:
                    self.record_text_delta(parsed)
            if failure is not None:
                self.error = self.error or failure
                if failure != INFERENCE_ABORT_ERROR:
                    self.stream_error = self.stream_error or failure
            if self.for_codex:
                frame = frame_for_codex_from_payload(frame, payload)
            if is_terminal_sse_payload(self.path, data, payload):
                self.terminal = frame
                continue
            if not self.chat_identity:
                self.chat_identity = chat_completion_chunk_identity_from_payload(payload)
            await self.response.write(frame)
        return self.terminal is not None


__all__ = [
    "SSERelay",
    "aggregate_sse_text",
    "chat_completion_chunk_identity_from_payload",
    "frame_for_codex_from_payload",
    "is_terminal_sse_payload",
    "parse_sse_payload",
    "receipt_sse_events",
    "stream_record",
]
