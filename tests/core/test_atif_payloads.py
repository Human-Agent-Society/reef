"""Provider payloads as ATIF (RFC #1054): every payload renders back exactly, and the ATIF objects follow the format."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from harbor.models.trajectories import Trajectory
from tests.support.conversations import conversation

from reef.core.trajectory import atif, payloads
from reef.core.trajectory.atif import TrajectoryBuilder, make_trajectory
from reef.core.trajectory.atif_calls import (
    atif_call,
    folded_steps,
    provider_payload,
    response_finish_reason,
    response_metrics,
)
from reef.core.trajectory.payloads import patch_of, patched
from reef.protocol.base import canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.images import has_image_content

CHAT = {
    "model": "m",
    "temperature": 0.2,
    "messages": [
        {"role": "developer", "content": "Be brief"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read"},
                {"type": "image_url", "image_url": {"url": "a.png", "detail": "high"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "r1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "r1", "content": "file", "name": "read"},
    ],
    "tools": [
        {"type": "function", "function": {"name": "read", "description": "Read", "parameters": {"type": "object"}}}
    ],
    "response": {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Done", "reasoning_content": "Read it", "refusal": None},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}},
        "training": {"tokens": [1, 2, 3], "loss_mask": [1]},
    },
}
ANTHROPIC = {
    "model": "claude",
    "max_tokens": 64,
    "system": [{"type": "text", "text": "Be precise", "cache_control": {"type": "ephemeral"}}],
    "tools": [
        {
            "name": "inspect",
            "description": "Inspect",
            "input_schema": {"type": "object"},
            "cache_control": {"type": "ephemeral"},
        },
        {"type": "web_search_20250305", "name": "web_search"},
    ],
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect", "cache_control": {"type": "ephemeral"}},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Hm", "signature": "sig"},
                {"type": "tool_use", "id": "call-1", "name": "inspect", "input": {"x": 1}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call-1", "content": "ok", "is_error": False},
                {"type": "text", "text": "<reminder>"},
            ],
        },
    ],
    "response": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "Good", "signature": "s2"}, {"type": "text", "text": "Done"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 3},
    },
}
RESPONSES = {
    "model": "m",
    "instructions": "Be precise",
    "tools": [{"type": "function", "name": "inspect", "parameters": {}, "strict": True}, {"type": "file_search"}],
    "input": [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Inspect"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        },
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Think"}],
            "encrypted_content": "E",
        },
        {"type": "function_call", "call_id": "call-1", "name": "inspect", "arguments": '{"x":1}', "id": "fc_1"},
        {"type": "function_call_output", "call_id": "call-1", "output": "ok"},
    ],
    "response": {
        "id": "resp_1",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "id": "m1",
                "content": [{"type": "output_text", "text": "Done", "annotations": []}],
            }
        ],
    },
}


@pytest.mark.parametrize("payload", [CHAT, ANTHROPIC, RESPONSES], ids=["chat", "anthropic", "responses"])
def test_a_payload_renders_back_exactly_from_valid_atif(payload: dict) -> None:
    call = atif_call(payload)
    assert call is not None
    assert canonical_json(provider_payload(call)) == canonical_json(payload)
    steps = folded_steps([*call.entries, *call.reply])
    document = {
        "schema_version": "ATIF-v1.7",
        "agent": {"name": "a", "version": "1", **(call.agent or {})},
        "steps": steps,
    }
    Trajectory.model_validate(document)
    assert steps[0]["source"] == "system"
    assert steps[-1]["source"] == "agent" and steps[-1]["message"] == "Done"
    calling = next(step for step in steps if step.get("tool_calls"))
    assert calling["observation"]["results"][0]["content"] == ("file" if payload is CHAT else "ok")


def test_private_fields_stay_in_extra_and_tools_take_the_function_schema() -> None:
    call = atif_call(ANTHROPIC)
    assert call is not None and call.agent is not None
    assert call.agent["tool_definitions"] == [
        {
            "type": "function",
            "function": {"name": "inspect", "parameters": {"type": "object"}, "description": "Inspect"},
        }
    ]
    assert call.agent["extra"]["reef"]["other_tools"] == [
        {"index": 1, "tool": {"type": "web_search_20250305", "name": "web_search"}}
    ]
    system, user, assistant, results = call.entries
    assert system[0]["message"] == [{"type": "text", "text": "Be precise"}]
    assert system[0]["extra"]["reef"]["patch"] == {"[]": {"0": {"~": {"cache_control": {"=": {"type": "ephemeral"}}}}}}
    assert user[0]["message"][1] == {
        "type": "image",
        "source": {"media_type": "image/png", "path": "data:image/png;base64,AAAA"},
    }
    assert assistant[0]["reasoning_content"] == "Hm" and assistant[0]["is_copied_context"] is True
    assert [element.get("source_call_id") for element in results] == ["call-1", None]
    assert call.reply[0][0]["metrics"] == {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "extra": {"finish_reason": "end_turn"},
    }


def test_a_chat_reply_keeps_its_token_ids_and_log_probabilities_in_the_atif_metrics() -> None:
    entries = [
        {"token": "Do", "logprob": -0.25, "top_logprobs": []},
        {"token": "ne", "logprob": -0.5, "top_logprobs": []},
    ]
    payload = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": True,
        "return_token_ids": True,
        "response": {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Done"},
                    "finish_reason": "stop",
                    "logprobs": {"content": entries},
                    "token_ids": [20, 21],
                }
            ],
            "prompt_token_ids": [10, 11],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2},
        },
    }
    call = atif_call(payload)
    assert call is not None
    assert call.reply[0][0]["metrics"] == {
        "prompt_tokens": 2,
        "completion_tokens": 2,
        "prompt_token_ids": [10, 11],
        "completion_token_ids": [20, 21],
        "logprobs": [-0.25, -0.5],
        "extra": {"finish_reason": "stop"},
    }
    assert canonical_json(provider_payload(call)) == canonical_json(payload)
    steps = folded_steps([*call.entries, *call.reply])
    Trajectory.model_validate({"schema_version": "ATIF-v1.7", "agent": {"name": "a", "version": "1"}, "steps": steps})

    entries[1]["logprob"] = None
    unreadable = atif_call(payload)
    assert unreadable is not None and "logprobs" not in unreadable.reply[0][0]["metrics"]


ENTRIES = [{"token": "a", "logprob": -0.25}, {"token": "b", "logprob": -0.5}]


@pytest.mark.parametrize(
    "response",
    [
        # SGLang's OpenAI server: both in the choice.
        {
            "choices": [
                {"logprobs": {"content": ENTRIES}, "prompt_token_ids": [10, 11], "response_token_ids": [20, 21]}
            ]
        },
        # Reef's extension of Anthropic Messages: all at the top level.
        {"type": "message", "logprobs": {"content": ENTRIES}, "token_ids": [20, 21], "prompt_token_ids": [10, 11]},
    ],
    ids=["sglang", "anthropic"],
)
def test_each_protocol_gives_its_token_ids_and_log_probabilities_as_atif_metrics(response: dict) -> None:
    assert response_metrics(response) == {
        "prompt_token_ids": [10, 11],
        "completion_token_ids": [20, 21],
        "logprobs": [-0.25, -0.5],
    }


def test_an_openai_response_gives_the_log_probabilities_of_its_output_text_in_order() -> None:
    response = {
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "a", "logprobs": ENTRIES[:1]}]},
            {"type": "message", "content": [{"type": "output_text", "text": "b", "logprobs": ENTRIES[1:]}]},
        ]
    }
    assert response_metrics(response) == {"logprobs": [-0.25, -0.5]}
    assert (
        response_metrics({"output": [{"type": "message", "content": [{"type": "output_text", "text": "a"}]}]}) is None
    )


def test_a_payload_without_a_message_list_has_no_atif_call() -> None:
    assert atif_call({"prompt": "hi"}) is None
    assert atif_call({"input": "a string prompt"}) is None
    shapeless = {"messages": [{"role": "user", "content": "hi"}], "response": {"content": "done"}}
    call = atif_call(shapeless)
    assert call is not None and call.reply == ()
    assert provider_payload(call) == shapeless


@pytest.mark.parametrize(
    ("original", "rendered"),
    [
        ({"a": 1, "b": [1, {"c": None}]}, {"a": 1, "b": [1, {"c": 2}], "d": True}),
        ([1, 2, 3], [1, 2]),
        (True, 1),
        ({"x": "y"}, {"x": "y"}),
    ],
)
def test_a_patch_turns_the_rendered_value_into_the_original(original, rendered) -> None:
    patch = patch_of(original, rendered)
    assert canonical_json(patched(rendered, patch)) == canonical_json(original)
    assert (patch is None) == (canonical_json(original) == canonical_json(rendered))


def test_a_trajectory_of_records_keeps_each_response_metrics_on_its_agent_step() -> None:
    def answer(text: str, **choice) -> dict:
        return {"choices": [{"message": {"role": "assistant", "content": text}, **choice}]}

    first = {
        "messages": [{"role": "user", "content": "hi"}],
        "response": {
            **answer("hello", logprobs={"content": ENTRIES}, token_ids=[20, 21]),
            "prompt_token_ids": [10, 11],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2},
        },
    }
    second = {
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
        ],
        "response": {**answer("goodbye"), "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
    }
    records = [
        AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))
        for index, payload in enumerate((first, second))
    ]
    trajectory = make_trajectory(records).trajectory
    agent = [step for step in trajectory["steps"] if step["source"] == "agent"]
    # Each call's response gives the metrics of its own agent step; the second call has only token counts.
    assert [step["metrics"] for step in agent] == [
        {
            "prompt_tokens": 2,
            "completion_tokens": 2,
            "prompt_token_ids": [10, 11],
            "completion_token_ids": [20, 21],
            "logprobs": [-0.25, -0.5],
        },
        {"prompt_tokens": 5, "completion_tokens": 1},
    ]
    Trajectory.model_validate(trajectory)


READ_CALL = {"id": "r1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}


def test_a_chat_reply_gives_its_reasoning_field_as_the_reasoning_of_its_step() -> None:
    # vLLM writes a reply's reasoning as ``reasoning``, not ``reasoning_content``.
    message = {"role": "assistant", "content": "", "reasoning": "Read it first", "tool_calls": [READ_CALL]}
    payload = {"messages": [{"role": "user", "content": "Read"}], "response": {"choices": [{"message": message}]}}
    call = atif_call(payload)
    assert call is not None
    assert call.reply[0][0]["reasoning_content"] == "Read it first"
    assert canonical_json(provider_payload(call)) == canonical_json(payload), "the patch restores the reply's field"
    both = atif_call({**payload, "response": {"choices": [{"message": {**message, "reasoning_content": "Other"}}]}})
    assert both is not None and both.reply[0][0]["reasoning_content"] == "Other"


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_a_trajectory_holds_once_a_reply_that_the_agent_resends_with_its_reasoning(field: str) -> None:
    question = {"role": "user", "content": "Read"}
    first = {
        "messages": [question],
        "response": {
            "choices": [
                {"message": {"role": "assistant", "content": "", field: "Read it first", "tool_calls": [READ_CALL]}}
            ]
        },
    }
    second = {
        "messages": [
            question,
            # An agent sends the reasoning back as ``reasoning_content``, whichever field the engine wrote.
            {"role": "assistant", "content": "", "reasoning_content": "Read it first", "tool_calls": [READ_CALL]},
            {"role": "tool", "tool_call_id": "r1", "content": "file"},
        ],
        "response": {"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
    }
    records = [
        AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))
        for index, payload in enumerate((first, second))
    ]
    trajectory = make_trajectory(records).trajectory
    agent = [step for step in trajectory["steps"] if step["source"] == "agent"]
    assert [step["message"] for step in agent] == ["", "Done"]
    assert not any(step.get("is_copied_context") for step in agent)
    assert agent[0]["reasoning_content"] == "Read it first"
    assert agent[0]["observation"]["results"][0]["content"] == "file"
    Trajectory.model_validate(trajectory)


def test_a_responses_call_with_a_string_input_gives_its_output_items_as_one_agent_step() -> None:
    # The Responses API takes one user message as a string ``input``, so the payload has no message list. The
    # reasoning and the call are items of one reply, which the engine read and wrote as one assistant message.
    payload = {
        "model": "m",
        "instructions": "Be brief",
        "input": "List the files",
        "tools": [{"type": "function", "name": "ls", "parameters": {"type": "object", "properties": {}}}],
        "response": {
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Run ls"}]},
                {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "ls", "arguments": "{}"},
            ]
        },
    }
    record = AgentRecord("r0", "s", RequestType.INFERENCE, payload, 0.0)
    trajectory = make_trajectory([record]).trajectory
    steps = trajectory["steps"]
    assert [(step["source"], step["message"]) for step in steps] == [
        ("system", "Be brief"),
        ("user", "List the files"),
        ("agent", ""),
    ]
    assert steps[2]["reasoning_content"] == "Run ls"
    assert steps[2]["tool_calls"] == [{"tool_call_id": "c1", "function_name": "ls", "arguments": {}}]
    assert [tool["function"]["name"] for tool in trajectory["agent"]["tool_definitions"]] == ["ls"]
    Trajectory.model_validate(trajectory)


PATCH_TEXT = '*** Begin\n+é "x"\n*** End'


def test_the_items_of_a_responses_reply_become_one_assistant_turn_with_parallel_and_custom_calls() -> None:
    developer = {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "Sandbox: on."}],
    }
    input_items = [
        developer,
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    ]
    response_items = [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "let me think"}]},
        {
            "type": "message",
            "role": "assistant",
            "id": "m1",
            "content": [{"type": "output_text", "text": "Hello"}],
        },
        {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "shell", "arguments": '{"cmd": "ls"}'},
        {
            "type": "custom_tool_call",
            "id": "ct_b",
            "call_id": "call_b",
            "name": "apply_patch",
            "input": PATCH_TEXT,
        },
    ]
    following = [
        *input_items,
        *response_items,
        {"type": "function_call_output", "call_id": "call_a", "output": "a.py"},
        {"type": "custom_tool_call_output", "call_id": "call_b", "output": "patched"},
    ]
    records = [
        AgentRecord(
            "r0",
            "s",
            RequestType.INFERENCE,
            {
                "model": "m",
                "instructions": "You are Codex.",
                "input": input_items,
                "response": {"output": response_items},
            },
            0.0,
        ),
        AgentRecord(
            "r1",
            "s",
            RequestType.INFERENCE,
            {
                "model": "m",
                "instructions": "You are Codex.",
                "input": following,
                "response": {
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Done."}],
                        }
                    ]
                },
            },
            1.0,
        ),
    ]
    trajectory = make_trajectory(records).trajectory
    steps = trajectory["steps"]
    assert [(step["source"], step["message"]) for step in steps] == [
        ("system", "You are Codex.\n\nSandbox: on."),
        ("user", "hi"),
        ("agent", "Hello"),
        ("agent", "Done."),
    ]
    assert steps[2]["reasoning_content"] == "let me think"
    assert steps[2]["tool_calls"] == [
        {"tool_call_id": "call_a", "function_name": "shell", "arguments": {"cmd": "ls"}},
        {"tool_call_id": "call_b", "function_name": "apply_patch", "arguments": {"content": PATCH_TEXT}},
    ]
    assert [result["content"] for result in steps[2]["observation"]["results"]] == ["a.py", "patched"]
    assert not any(step.get("is_copied_context") for step in steps)
    Trajectory.model_validate(trajectory)


def test_a_custom_tool_call_and_its_output_render_back_exactly() -> None:
    payload = {
        "model": "m",
        "input": [{"role": "user", "content": "patch a file"}],
        "response": {
            "output": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Use apply_patch."}]},
                {
                    "type": "custom_tool_call",
                    "id": "ct_1",
                    "call_id": "call_1",
                    "name": "apply_patch",
                    "input": PATCH_TEXT,
                },
                {"type": "custom_tool_call_output", "call_id": "call_1", "output": "patched"},
            ]
        },
    }
    call = atif_call(payload)
    assert call is not None
    assert canonical_json(provider_payload(call)) == canonical_json(payload)
    steps = folded_steps([*call.entries, *call.reply])
    assert any(step.get("reasoning_content") == "Use apply_patch." for step in steps)
    agent = next(step for step in steps if step.get("tool_calls"))
    assert agent["tool_calls"] == [
        {"tool_call_id": "call_1", "function_name": "apply_patch", "arguments": {"content": PATCH_TEXT}}
    ]
    assert agent["observation"]["results"][0]["content"] == "patched"


def test_a_later_system_message_in_a_responses_call_is_read_as_the_engine_read_it() -> None:
    payload = {
        "model": "m",
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": "Be brief."}]},
            {"role": "developer", "content": [{"type": "input_text", "text": "Sandbox: on."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"role": "system", "content": [{"type": "input_text", "text": "Remember this."}]},
        ],
        "response": {"output": []},
    }
    record = AgentRecord("r0", "s", RequestType.INFERENCE, payload, 0.0)
    steps = make_trajectory([record]).trajectory["steps"]
    assert [(step["source"], step["message"]) for step in steps] == [
        ("system", "Be brief.\n\nSandbox: on."),
        ("user", "hi"),
        ("user", "[System message, not from the user]\nRemember this."),
    ]


IMAGE_URL = "data:image/png;base64,AAAA"
ANTHROPIC_IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE_URL}}]}]},
        {"messages": [{"role": "user", "content": [ANTHROPIC_IMAGE]}]},
        {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": [ANTHROPIC_IMAGE]}]}]},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "document", "source": {"type": "content", "content": [ANTHROPIC_IMAGE]}}],
                }
            ]
        },
        {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": IMAGE_URL}]}]},
        {
            "input": [
                {"type": "computer_call_output", "output": {"type": "computer_screenshot", "image_url": IMAGE_URL}}
            ]
        },
        {"steps": [{"source": "user", "message": [{"type": "image", "source": {"path": "a.png"}}]}]},
    ],
)
def test_has_image_content_finds_an_image(payload) -> None:
    assert has_image_content(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": [{"role": "user", "content": "an image_url"}]},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "q", "image_url": None}]}]},
        # A tool's definition and its call's arguments are not conversation content.
        {"messages": [], "tools": [{"type": "function", "function": {"parameters": {"type": "image"}}}]},
        {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "input": {"type": "image"}}]}]},
        {"steps": [{"source": "user", "message": "q"}]},
        {"messages": [{"role": "user", "content": "q"}], "extra": {"type": "image"}},
        {"steps": [{"source": "user", "message": "q", "extra": {"image_url": IMAGE_URL}}]},
    ],
)
def test_has_image_content_ignores_text_and_tools(payload) -> None:
    assert not has_image_content(payload)


@pytest.mark.parametrize(
    ("before_args", "after_args", "shared"),
    [
        ('{"count":2,"flag":true}', '{"count":2,"flag":true}', True),
        ('{"count":2,"flag":true}', '{"flag":true, "count":2}', True),
        ('{"flag":true}', {"flag": True}, True),
        ({"flag": True, "args": ["a", 1]}, {"args": ["a", 1], "flag": True}, True),
        ({"flag": True}, {"flag": 1}, False),
        ({"count": 2}, {"count": 2.0}, False),
        ({"zero": -0.0}, {"zero": 0.0}, False),
    ],
)
def test_a_resent_tool_call_joins_the_history_when_its_arguments_are_the_same_json(before_args, after_args, shared):
    def request(arguments, *, alternate=False):
        function = {"name": "inspect", "arguments": arguments}
        if alternate:
            function = dict(reversed(list(function.items())))
        return [
            {"role": "user", "content": "Read the file."},
            {
                "role": "assistant",
                "reasoning_content": "Check the contents first.",
                "tool_calls": [{"type": "function", "id": "read-1", "function": function}],
                "content": None,
            },
            {"role": "tool", "tool_call_id": "read-1", "content": "result" * 2048},
        ]

    response = {"role": "assistant", "content": "The file is ready."}
    records = [
        AgentRecord(
            "first",
            "scenario",
            RequestType.INFERENCE,
            {"messages": request(before_args), "response": {"choices": [{"message": response}]}},
            0.0,
        ),
        AgentRecord(
            "second",
            "scenario",
            RequestType.INFERENCE,
            {
                "messages": [
                    *request(after_args, alternate=True),
                    {"content": [{"type": "text", "text": response["content"]}], "role": "assistant"},
                    {"role": "user", "content": "Summarize it."},
                ],
                "response": {"choices": [{"message": {"role": "assistant", "content": "Done."}}]},
            },
            1.0,
        ),
    ]
    sample = make_trajectory(records)
    assert sample.source_agent_record_ids == ("first", "second")
    repeated_calls = [step for step in sample.trajectory["steps"] if step.get("tool_calls")]
    assert len(repeated_calls) == (1 if shared else 2)
    assert all(step["is_copied_context"] for step in repeated_calls)


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ({"choices": [{"message": {"role": "assistant", "content": "a"}, "finish_reason": "length"}]}, "length"),
        ({"type": "message", "content": [], "stop_reason": "max_tokens"}, "max_tokens"),
        (
            {"output": [], "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
            "max_output_tokens",
        ),
        ({"output": [], "status": "completed"}, "completed"),
        ({"choices": [{"message": {"role": "assistant", "content": "a"}, "finish_reason": None}]}, None),
        ({"status": "completed"}, None),
    ],
    ids=["chat", "anthropic", "responses-incomplete", "responses-completed", "chat-none", "not-a-response"],
)
def test_the_finish_reason_of_each_protocol_is_read_into_the_atif_metrics(response: dict, reason: str | None) -> None:
    assert response_finish_reason(response) == reason
    metrics = response_metrics(response)
    assert (metrics or {}).get("extra") == (None if reason is None else {"finish_reason": reason})


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}},
        {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 0},
            "cache_read_input_tokens": 5,
        },
        {"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": 0},
    ],
    ids=["details-zero", "details-zero-no-fallback", "anthropic-zero"],
)
def test_response_metrics_preserves_explicit_zero_cached_tokens(usage: dict) -> None:
    metrics = response_metrics({"usage": usage})
    assert metrics is not None
    assert metrics["cached_tokens"] == 0


def test_a_message_whose_spelling_changes_between_calls_is_compared_by_its_own_shape() -> None:
    """A resent message that changes from text to parts with numbers no longer has the shape for which equal Python
    values are equal JSON values."""
    builder = TrajectoryBuilder()
    for record_id, first, is_simple in (
        ("r1", {"role": "user", "content": "a"}, True),
        ("r2", {"role": "user", "content": "a", "name": None}, True),
        ("r3", {"role": "user", "content": [{"type": "text", "text": "a", "index": 1}]}, False),
    ):
        payload = {"model": "m", "messages": [first, {"role": "user", "content": "b"}], "response": {"choices": []}}
        builder.add(
            AgentRecord.create(
                agent_record_id=record_id, scenario="math", request_type=RequestType.INFERENCE, payload=payload
            )
        )
        assert builder.simple_history[0] is is_simple


def test_a_trajectory_checks_the_shape_of_each_message_once(monkeypatch: pytest.MonkeyPatch) -> None:
    checked: list[str] = []
    is_simple = atif.simple_history_message

    def counted(message: Mapping[str, Any]) -> bool:
        checked.append(message["content"])
        return is_simple(message)

    monkeypatch.setattr(atif, "simple_history_message", counted)
    records = [conversation(f"call-{turns}", turns) for turns in (2, 4, 6, 8, 10)]
    trajectory = make_trajectory(records).trajectory
    monkeypatch.undo()
    # The system message, the turns 0 to 9 and the last reply; a resent reply comes without its null field, once more.
    assert len(trajectory["steps"]) == 12
    assert len(checked) == 12 + 4


def test_responses_tool_call_qualifies_namespaced_function_name() -> None:
    call = payloads.responses_tool_call(
        {"type": "function_call", "call_id": "c1", "namespace": "agents", "name": "spawn", "arguments": "{}"}
    )
    assert call["function"]["name"] == "agents__spawn"


def test_responses_chat_messages_retains_subsequent_reasoning_items() -> None:
    messages = payloads.responses_chat_messages(
        [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "First"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Second"}]},
            {"type": "function_call", "call_id": "c1", "name": "ping", "arguments": "{}"},
        ]
    )
    assert len(messages) == 1
    assert messages[0]["reasoning_content"] == "First\nSecond"
    assert len(messages[0]["tool_calls"]) == 1


def test_responses_chat_messages_skips_additional_tools_items() -> None:
    messages = payloads.responses_chat_messages(
        [
            {"role": "user", "content": "hi"},
            {"type": "additional_tools", "tools": [{"type": "function", "name": "extra", "parameters": {}}]},
        ]
    )
    assert messages == [{"role": "user", "content": "hi"}]


def test_responses_history_matches_across_assistant_and_tool_call_reply_boundary() -> None:
    first = AgentRecord.create(
        agent_record_id="r1",
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload={
            "model": "m",
            "input": [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "Prefix"},
            ],
            "response": {"output": [{"type": "function_call", "call_id": "c1", "name": "ping", "arguments": "{}"}]},
        },
    )
    second = AgentRecord.create(
        agent_record_id="r2",
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload={
            "model": "m",
            "input": [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "Prefix"},
                {"type": "function_call", "call_id": "c1", "name": "ping", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "pong"},
            ],
            "response": {"output": [{"role": "assistant", "content": "Done"}]},
        },
    )
    steps = make_trajectory([first, second]).trajectory["steps"]
    calls = [call for step in steps for call in step.get("tool_calls") or []]
    assert len(calls) == 1
    assert calls[0]["tool_call_id"] == "c1"
    assert any(
        obs.get("results", [{}])[0].get("source_call_id") == "c1" for s in steps if (obs := s.get("observation"))
    )
