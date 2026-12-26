"""Serving and training parity for the shared dialect converter (#3328).

Sends conversations over ``/v1/chat/completions``, ``/v1/messages``, and ``/v1/responses`` (buffered and streamed)
with tools, reasoning, a later system message, a billing header, and multiple text parts through a stub Chat
Completions backend, then compares the messages and tools that the backend received against the ATIF trajectory
that ``TrajectoryBuilder`` produces.

Remaining known differences outside #3328:
- #3206: a reply resent without reasoning is kept twice in history deduplication (separate fix).
- #3207: multi-part text on native ``/v1/chat/completions`` is joined without a newline by ``atif_message`` (billing
  header stripping and multi-part text joining on ``/v1/messages`` and ``/v1/responses`` are fixed by this converter).
- #3255: JSON key order differences in tools and arguments.
- #3305: ``strict`` on tool definitions is not preserved across all dialects.
- #3306: tool arguments that are not JSON objects.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from reef_client.provider_protocol import SSEFrameDecoder, frame_data
from tests.support.chat_backend import ChatBackend

from reef.core.chat_requests import BILLING_HEADER, LATER_SYSTEM_MESSAGE
from reef.core.trajectory.atif import make_trajectory
from reef.inference.dialects import CHAT_COMPLETIONS_PATH, MESSAGES_PATH, RESPONSES_PATH, model_call
from reef.inference.types import InferenceArtifact
from reef.protocol.records import AgentRecord, RequestType

TOOLS = {
    CHAT_COMPLETIONS_PATH: [
        {
            "type": "function",
            "function": {
                "name": "shell",
                "description": "Run a shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
            },
        }
    ],
    MESSAGES_PATH: [
        {
            "name": "shell",
            "description": "Run a shell command",
            "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        }
    ],
    RESPONSES_PATH: [
        {
            "type": "function",
            "name": "shell",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        }
    ],
}

PAYLOADS = {
    CHAT_COMPLETIONS_PATH: {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Part one"}, {"type": "text", "text": "Part two"}],
            },
        ],
        "tools": TOOLS[CHAT_COMPLETIONS_PATH],
    },
    MESSAGES_PATH: {
        "model": "test-model",
        "max_tokens": 128,
        "system": [
            {"type": "text", "text": f"{BILLING_HEADER} cc_version=1.0; cc_entrypoint=cli;"},
            {"type": "text", "text": "Be concise."},
        ],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Part one"}, {"type": "text", "text": "Part two"}],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Checking", "signature": ""},
                    {"type": "text", "text": "Running shell"},
                    {"type": "tool_use", "id": "c1", "name": "shell", "input": {"cmd": "ls"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "a.py"}]},
            {"role": "system", "content": "Late rule."},
        ],
        "tools": TOOLS[MESSAGES_PATH],
    },
    RESPONSES_PATH: {
        "model": "test-model",
        "instructions": "Be concise.",
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Part one"}, {"type": "input_text", "text": "Part two"}],
            },
            {"type": "reasoning", "id": "r1", "summary": [{"type": "summary_text", "text": "Checking"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running shell"}]},
            {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": '{"cmd": "ls"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "a.py"},
            {"role": "system", "content": "Late rule."},
        ],
        "tools": TOOLS[RESPONSES_PATH],
    },
}


def _call_serving(path: str, *, streamed: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    backend = ChatBackend()
    payload = {**PAYLOADS[path], **({"stream": True} if streamed else {})}
    prepared = model_call(backend, path, payload, model_name="engine-name", serving_config={})
    artifact = InferenceArtifact("r1", serving_config={})
    if not streamed:
        reply = asyncio.run(prepared.send(artifact))
        return backend.bodies[0], reply

    async def read() -> list[dict[str, Any]]:
        opened = await prepared.open_stream(artifact)
        try:
            raw = b"".join([part async for part in opened.chunks])
        finally:
            await opened.close()
        return [
            json.loads(data) for frame in SSEFrameDecoder().feed(raw) if (data := frame_data(frame)).startswith("{")
        ]

    events = asyncio.run(read())
    return backend.bodies[0], {"stream_events": events}


def _step_text(step: dict[str, Any]) -> str:
    message = step["message"]
    if isinstance(message, list):
        return "\n".join(part["text"] for part in message if part.get("type") == "text")
    return message


@pytest.mark.parametrize("path", [CHAT_COMPLETIONS_PATH, MESSAGES_PATH, RESPONSES_PATH])
@pytest.mark.parametrize("streamed", [False, True])
def test_training_matches_serving_messages_and_tools(path: str, streamed: bool) -> None:
    served_request, recorded_reply = _call_serving(path, streamed=streamed)
    record_payload = {**PAYLOADS[path], "response": recorded_reply}
    record = AgentRecord("r0", "session-1", RequestType.INFERENCE, record_payload, 0.0)
    trajectory = make_trajectory([record]).trajectory

    # Tool definitions match what the backend received.
    served_tool_names = [tool["function"]["name"] for tool in served_request["tools"]]
    trained_tool_names = [tool["function"]["name"] for tool in trajectory["agent"]["tool_definitions"]]
    assert trained_tool_names == served_tool_names

    # Request messages (system, joined multi-part user, reasoning/text/tool_calls, later system) match serving.
    served_msgs = served_request["messages"]
    steps = trajectory["steps"]
    assert _step_text(steps[0]) == served_msgs[0]["content"]
    assert BILLING_HEADER not in _step_text(steps[0])

    if path == CHAT_COMPLETIONS_PATH:
        # Native Chat Completions passes list content through unchanged; ATIF joins text parts without "\n" (#3207).
        assert _step_text(steps[1]) == "Part onePart two"
        return

    # Both Messages and Responses must match the exact converted user, assistant, and later-system messages.
    assert _step_text(steps[1]) == served_msgs[1]["content"] == "Part one\nPart two"
    assistant = steps[2]
    served_assistant = served_msgs[2]
    assert assistant["source"] == "agent"
    assert assistant["reasoning_content"] == served_assistant["reasoning_content"] == "Checking"
    assert _step_text(assistant) == served_assistant["content"] == "Running shell"
    assert [tc["function_name"] for tc in assistant["tool_calls"]] == [
        tc["function"]["name"] for tc in served_assistant["tool_calls"]
    ]
    assert assistant["observation"]["results"][0]["content"] == "a.py"
    assert _step_text(steps[3]) == served_msgs[4]["content"]
    if path == RESPONSES_PATH:
        assert _step_text(steps[3]) == f"{LATER_SYSTEM_MESSAGE}\nLate rule."
