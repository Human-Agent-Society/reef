"""A backend that serves Chat Completions alone, and calls in the other API dialects for it."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from reef.inference.contracts import InferenceHandler
from reef.inference.dialects import MESSAGES_PATH, RESPONSES_PATH
from reef.inference.types import InferenceArtifact, InferenceStream

USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120,
    "prompt_tokens_details": {"cached_tokens": 64},
}
MESSAGE = {
    "role": "assistant",
    "content": "Hello",
    "reasoning_content": "let me think",
    "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "shell", "arguments": '{"cmd": "ls"}'}},
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "apply_patch", "arguments": '{"content": "*** Begin\\n+é \\"x\\"\\n*** End"}'},
        },
    ],
}
PATCH = '*** Begin\n+é "x"\n*** End'
SHELL = {"type": "object", "properties": {"cmd": {"type": "string"}}}
MESSAGES_BODY = {
    "model": "active",
    "max_tokens": 2000,
    "messages": [{"role": "user", "content": "hi"}],
    "tools": [{"name": "shell", "input_schema": SHELL}, {"name": "apply_patch", "input_schema": SHELL}],
}
RESPONSES_BODY = {
    "model": "active",
    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
    "tools": [
        {"type": "function", "name": "shell", "parameters": SHELL},
        {
            "type": "custom",
            "name": "apply_patch",
            "description": "Edit files.",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
        },
    ],
}
BODIES = {MESSAGES_PATH: MESSAGES_BODY, RESPONSES_PATH: RESPONSES_BODY}


def chunk(delta: Mapping[str, Any] | None = None, finish_reason: str | None = None, **fields: Any) -> bytes:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    value: dict[str, Any] = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "engine",
        "choices": choices,
    }
    return b"data: " + json.dumps({**value, **fields}).encode() + b"\n\n"


def answer_chunks(finish_reason: str = "tool_calls") -> list[bytes]:
    """The stream of ``MESSAGE``: each tool call names itself first, then sends its arguments in pieces."""
    frames = [chunk({"role": "assistant"}), chunk({"reasoning_content": "let me "})]
    frames += [chunk({"reasoning_content": "think"}), chunk({"content": "Hel"}), chunk({"content": "lo"})]
    for index, call in enumerate(MESSAGE["tool_calls"]):
        arguments = call["function"]["arguments"]
        named = {"index": index, "id": call["id"], "type": "function"}
        frames.append(chunk({"tool_calls": [{**named, "function": {**call["function"], "arguments": ""}}]}))
        for part in (arguments[:9], arguments[9:]):
            frames.append(chunk({"tool_calls": [{"index": index, "function": {"arguments": part}}]}))
    return [*frames, chunk({}, finish_reason), chunk(usage=USAGE), b"data: [DONE]\n\n"]


class ChatBackend(InferenceHandler):
    """A backend that serves Chat Completions alone and keeps each body.

    Values: ``frames`` are the frames of its stream, and an exception among them is raised in its place; ``refusal``
    is raised for each call, when set; ``completion`` overrides fields of its buffered answer. ``closed`` counts the
    streams that were closed. It sets ``temperature`` 0.2 and refuses ``seed`` and the reasoning effort ``max``.
    """

    def __init__(self, frames: Sequence[bytes | Exception] | None = None, refusal: Exception | None = None) -> None:
        self.frames = answer_chunks() if frames is None else frames
        self.refusal = refusal
        self.choice: dict[str, Any] = {"index": 0, "finish_reason": "tool_calls", "message": MESSAGE}
        self.bodies: list[dict[str, Any]] = []
        self.sent_frames = 0
        self.closed = 0

    @property
    def native_apis(self) -> tuple[str, ...]:
        return ("openai",)

    def request_payload(self, payload: Mapping[str, Any], *, serving_config: Mapping[str, Any]) -> dict[str, Any]:
        if payload.get("reasoning_effort") == "max":
            raise ValueError("reasoning_effort 'max' is not one of ['low']")
        if "seed" in payload:
            raise ValueError("the seed is fixed")
        return {**payload, "temperature": 0.2, **serving_config}

    def take(self, path: str, payload: dict[str, Any]) -> None:
        assert path == "/v1/chat/completions"
        self.bodies.append(payload)
        if self.refusal is not None:
            raise self.refusal

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.take(path, payload)
        return {
            "id": "c",
            "object": "chat.completion",
            "created": 1,
            "model": "engine",
            "choices": [self.choice],
            "usage": USAGE,
        }

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        self.take(path, payload)

        async def chunks() -> AsyncIterator[bytes]:
            for frame in self.frames:
                if isinstance(frame, Exception):
                    raise frame
                self.sent_frames += 1
                yield frame

        async def close() -> None:
            self.closed += 1

        return InferenceStream(status=200, headers={"Content-Type": "text/event-stream"}, chunks=chunks(), close=close)
