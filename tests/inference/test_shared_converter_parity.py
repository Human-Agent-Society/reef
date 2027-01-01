"""Serving and training parity for the shared dialect converter (#3328).

Sends conversations over ``/v1/chat/completions``, ``/v1/messages``, and ``/v1/responses`` (buffered and streamed)
with tools, reasoning, a later system message, a billing header, and multiple text parts through a stub Chat
Completions backend, then compares the messages and tools that the backend received against the ATIF trajectory
that ``TrajectoryBuilder`` produces.

A trajectory still carries one set of sampling and template settings (#1518, #3017). Context compaction
(#825), key-order loss in persisted records (#3255), invalid tool arguments (#3306) and provider version changes
between recording and training (#3328) are outside this comparison.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.chat_requests import BILLING_HEADER
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import normalize_messages_for_template, trained_turns, trajectory_tools
from reef.core.trajectory.streams import recorded_response
from reef.inference.anthropic import anthropic_request
from reef.inference.dialects import CHAT_COMPLETIONS_PATH, MESSAGES_PATH, RESPONSES_PATH, model_call
from reef.inference.types import InferenceArtifact
from reef.protocol.records import AgentRecord, RequestType
from tests.support.chat_backend import MESSAGE, RESPONSES_BODY, ChatBackend

TOOLS = {
    CHAT_COMPLETIONS_PATH: [
        {
            "type": "function",
            "function": {
                "name": "shell",
                "strict": False,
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
            {"role": "developer", "content": "Short sentences."},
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
        "tools": [*TOOLS[RESPONSES_PATH], RESPONSES_BODY["tools"][1]],
    },
}


async def serve(backend: ChatBackend, path: str, payload: dict[str, Any], streamed: bool) -> AgentRecord:
    prepared = model_call(backend, path, {**payload, "stream": streamed}, model_name="engine-name", serving_config={})
    artifact = InferenceArtifact("r1", serving_config={})
    if streamed:
        opened = await prepared.open_stream(artifact)
        try:
            raw = b"".join([part async for part in opened.chunks])
        finally:
            await opened.close()
        reply = {"stream": True, "body": raw.decode()}
    else:
        reply = await prepared.send(artifact)
    number = len(backend.bodies)
    return AgentRecord(
        f"r{number}", "s", RequestType.INFERENCE, {**prepared.recorded, "response": reply}, float(number)
    )


@pytest.mark.parametrize("path", [CHAT_COMPLETIONS_PATH, MESSAGES_PATH, RESPONSES_PATH])
@pytest.mark.parametrize("streamed", [False, True])
def test_training_matches_serving_messages_and_tools(path, streamed):
    backend = ChatBackend()
    payload = PAYLOADS[path]
    first = asyncio.run(serve(backend, path, payload, streamed))
    reply = recorded_response(first.payload["response"])
    if path == RESPONSES_PATH:
        following = {
            **payload,
            "input": [
                *payload["input"],
                *reply["output"],
                {"type": "function_call_output", "call_id": "call_a", "output": "first result"},
                {"type": "custom_tool_call_output", "call_id": "call_b", "output": "second result"},
            ],
        }
    elif path == MESSAGES_PATH:
        following = {
            **payload,
            "messages": [
                *payload["messages"],
                {"role": "assistant", "content": reply["content"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "call_a", "content": "first result"},
                        {"type": "tool_result", "tool_use_id": "call_b", "content": "second result"},
                    ],
                },
            ],
        }
    else:
        following = {
            **payload,
            "messages": [
                *payload["messages"],
                reply["choices"][0]["message"],
                {"role": "tool", "tool_call_id": "call_a", "content": "first result"},
                {"role": "tool", "tool_call_id": "call_b", "content": "second result"},
            ],
        }
    second = asyncio.run(serve(backend, path, following, streamed))
    recorded = json.dumps([first.payload, second.payload])
    trajectory = make_trajectory([first, second]).trajectory
    assert json.dumps([first.payload, second.payload]) == recorded
    messages, trained = trained_turns(trajectory)
    assert len(trained) == 2
    for turn, body in zip(trained, backend.bodies, strict=True):
        assert messages[:turn] == normalize_messages_for_template(body["messages"])
        assert messages[turn : turn + 1] == normalize_messages_for_template([MESSAGE])
        assert json.dumps(trajectory_tools(trajectory)) == json.dumps(body["tools"])
    if path == MESSAGES_PATH:
        for original, body in zip([payload, following], backend.bodies, strict=True):
            native = anthropic_request(original)
            assert normalize_messages_for_template(native["messages"]) == normalize_messages_for_template(
                body["messages"]
            )
            assert native["tools"] == body["tools"]


@settings(deadline=None, max_examples=12)
@given(namespace=st.from_regex("[a-z]{2,7}", fullmatch=True), count=st.integers(1, 4), additional=st.booleans())
def test_parallel_namespaced_tools_and_reply_items_form_one_turn(namespace, count, additional):
    backend = ChatBackend()
    function = {"name": "spawn", "type": "function", "parameters": {"type": "object", "properties": {}}}
    tools = [{"type": "namespace", "name": namespace, "description": "helpers", "tools": [function]}]
    payload = {"model": "m", "input": [{"role": "user", "content": "go"}]}
    if additional:
        payload["input"].insert(0, {"type": "additional_tools", "tools": tools})
    else:
        payload["tools"] = tools
    reply = {
        **MESSAGE,
        "tool_calls": [
            {"type": "function", "id": f"call_{i}", "function": {"name": namespace + "__spawn", "arguments": "{}"}}
            for i in range(count)
        ],
    }
    backend.choice["message"] = reply
    record = asyncio.run(serve(backend, RESPONSES_PATH, payload, False))
    trajectory = make_trajectory([record]).trajectory
    messages, trained = trained_turns(trajectory)
    assert trained == [1]
    assert messages == normalize_messages_for_template([*backend.bodies[0]["messages"], reply])
    assert json.dumps(trajectory_tools(trajectory)) == json.dumps(backend.bodies[0]["tools"])
