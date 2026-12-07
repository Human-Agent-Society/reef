"""Server-Sent Events streams of the three model APIs: one complete, one ended by an error event, one cut short.

``STREAMS`` maps ``(route, ending)`` to the bytes of one streamed reply of ``route``. ``ending`` is ``complete``
(the stream sends its terminal event), ``error`` (an ``error`` event follows some text, after the 200 head), or
``cut`` (the connection closes after some text, with no terminal event and no error, as Reef's relay ends a failed
stream). The chat route also has ``abort``: some text, then the terminal chunk of an engine abort (``finish_reason``
``abort``) without ``[DONE]``, as Reef's relay ends an aborted stream. ``folded`` gives the answer that the capture
proxy keeps for such a stream.
"""

from __future__ import annotations

import json
from typing import Any

from reef_client.sse import SSEAccumulator


def events(*frames: tuple[str | None, object]) -> bytes:
    """The SSE bytes of ``frames``: each an event name, or None, and a JSON value or a literal data string."""
    text = ""
    for name, data in frames:
        if name is not None:
            text += f"event: {name}\n"
        text += f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n"
    return text.encode()


def chat_chunk(delta: dict[str, object], finish_reason: str | None = None) -> dict[str, object]:
    return {
        "id": "c1",
        "object": "chat.completion.chunk",
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


CHAT_START = [(None, chat_chunk({"role": "assistant", "content": "l"}))]
MESSAGE_START = [
    (
        "message_start",
        {
            "type": "message_start",
            "message": {"id": "m1", "type": "message", "role": "assistant", "content": [], "stop_reason": None},
        },
    ),
    (
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "l"}}),
]
RESPONSE_START = [
    (
        "response.created",
        {"type": "response.created", "response": {"id": "r1", "object": "response", "status": "in_progress"}},
    ),
    ("response.output_text.delta", {"type": "response.output_text.delta", "output_index": 0, "delta": "l"}),
]
ERROR_EVENT = ("error", {"type": "error", "error": {"type": "api_error", "message": "the engine stopped"}})

STREAMS: dict[tuple[str, str], bytes] = {
    ("/v1/chat/completions", "complete"): events(
        *CHAT_START, (None, chat_chunk({"content": "s"}, "stop")), (None, "[DONE]")
    ),
    ("/v1/chat/completions", "error"): events(*CHAT_START, ("error", {"error": {"message": "the engine stopped"}})),
    ("/v1/chat/completions", "cut"): events(*CHAT_START),
    ("/v1/chat/completions", "abort"): events(*CHAT_START, (None, chat_chunk({"content": "s"}, "abort"))),
    ("/v1/messages", "complete"): events(
        *MESSAGE_START,
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        ),
        ("message_stop", {"type": "message_stop"}),
    ),
    ("/v1/messages", "error"): events(*MESSAGE_START, ERROR_EVENT),
    ("/v1/messages", "cut"): events(*MESSAGE_START),
    ("/v1/responses", "complete"): events(
        *RESPONSE_START,
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {"id": "r1", "object": "response", "status": "completed", "output": []},
            },
        ),
    ),
    ("/v1/responses", "error"): events(*RESPONSE_START, ERROR_EVENT),
    ("/v1/responses", "cut"): events(*RESPONSE_START),
}


def folded(stream: bytes) -> dict[str, Any] | None:
    """The answer that ``stream`` adds up to, as the capture proxy keeps it."""
    accumulator = SSEAccumulator()
    accumulator.feed(stream)
    accumulator.finish()
    return accumulator.completion
