"""Provider payloads as ATIF (RFC #1054): every payload renders back exactly, and the ATIF objects follow the format."""

from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import product
from typing import Any

import pytest
from harbor.models.trajectories import Trajectory
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.records_types import safe_ascii_json
from reef.core.trajectory import atif
from reef.core.trajectory.atif import TrajectoryBuilder, make_trajectory
from reef.core.trajectory.atif_calls import (
    atif_call,
    folded_steps,
    provider_payload,
    response_finish_reason,
    response_metrics,
)
from reef.core.trajectory.payloads import patch_of, patched
from reef.core.trajectory.rendering import normalize_tool_call
from reef.protocol.base import JsonValue, canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.images import has_image_content
from tests.support.conversations import conversation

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


@pytest.mark.parametrize(
    "arguments",
    ['{"n": ' + "3" * 5000, '{"n": ' + "3" * 5000 + "}", '{"n": ' + "[" * 100_000, r'{"t": "\ud83d"}'],
    ids=["cut digits", "too many digits", "too many brackets", "half of an escaped emoji"],
)
def test_tool_arguments_that_cannot_be_read_or_written_stay_as_their_text(arguments: str) -> None:
    tool_call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}
    message = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "response": {"choices": [{"index": 0, "message": message, "finish_reason": "length"}]},
    }
    record = AgentRecord("r", "s", RequestType.INFERENCE, payload, 1.0, artifact_id="a1")
    trajectory = make_trajectory([record]).trajectory
    assert trajectory["steps"][-1]["tool_calls"][0]["arguments"] == {"raw_arguments": arguments}
    canonical_json(trajectory).encode()
    call = atif_call(payload)
    assert call is not None and provider_payload(call) == payload
    assert normalize_tool_call(tool_call)["function"]["arguments"] == {}


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": None, "tool_calls": "bad"},
        {"role": "assistant", "content": None, "tool_calls": 42},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": "bad"}]},
    ],
    ids=["tool-calls-str", "tool-calls-int", "function-str"],
)
def test_openai_chat_elements_tolerates_malformed_tool_calls_and_function(message: dict) -> None:
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "response": {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]},
    }
    record = AgentRecord("r", "s", RequestType.INFERENCE, payload, 1.0, artifact_id="a1")
    trajectory = make_trajectory([record]).trajectory
    canonical_json(trajectory).encode()
    call = atif_call(payload)
    assert call is not None and provider_payload(call) == payload


def test_fallback_record_is_distinguishable_from_an_empty_reply() -> None:
    raw = {
        "encoding": "ascii_json",
        "reason": "UnicodeEncodeError: surrogates not allowed",
        "request_json": '{"messages":[{"content":"a\\ud83d","role":"user"}]}',
        "response_json": '{"choices":[{"message":{"content":"b\\ud83d","role":"assistant"}}]}',
    }
    fallback = AgentRecord(
        "fb", "s", RequestType.INFERENCE, {"raw_record": raw, "response": {}}, 1.0, artifact_id="a1"
    )
    trajectory = make_trajectory([fallback]).trajectory
    assert trajectory["steps"] == [
        {
            "step_id": 1,
            "source": "agent",
            "message": "",
            "extra": {"reef": {"patch": {"~": {"text_available": {"=": False}}}}},
        }
    ]
    assert trajectory["extra"]["reef"]["records"][0]["payload"]["raw_record"] == raw


def test_safe_ascii_json_encodes_non_finite_floats_and_fallbacks_as_strict_json() -> None:
    def reject_constant(token: str) -> Any:
        raise AssertionError(f"non-strict JSON constant: {token}")

    shared = [float("inf"), float("-inf")]
    encoded = safe_ascii_json(
        {"score": float("nan"), "limits": shared, "again": shared, "text": "ok\ud83d", "flag": True}
    )
    assert encoded.isascii()
    decoded = json.loads(encoded, parse_constant=reject_constant)
    assert decoded == {
        "again": ["Infinity", "-Infinity"],
        "flag": True,
        "limits": ["Infinity", "-Infinity"],
        "score": "NaN",
        "text": "ok\ud83d",
    }

    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    cyclic_decoded = json.loads(safe_ascii_json(cyclic), parse_constant=reject_constant)
    assert isinstance(cyclic_decoded, str) and "{...}" in cyclic_decoded

    oversized = json.loads(safe_ascii_json({"n": 10**5000, "message": "keep"}), parse_constant=reject_constant)
    assert oversized == "<unencodable dict>"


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


def test_patches_restore_json_exactly_after_storage_without_editing_the_input() -> None:
    # Include values equal in Python but distinct on the wire, and keys that also name patch operations.
    values: list[JsonValue] = [None, False, 0, True, 1, 1.0, "二", [], [1, 2], [1, 2, 3], {}, {"-": True}, {"=": None}]
    values.extend([{"a": 1, "b": [1, {"c": value}]} for value in values])
    values.append({"a": 1, "b": [1, {"c": 2}], "d": True})
    for original, rendered in product(values, repeat=2):
        expected, before = canonical_json(original), canonical_json(rendered)
        patch = json.loads(json.dumps(patch_of(original, rendered)))
        assert (patch is None) == (expected == before), (original, rendered)
        assert canonical_json(patched(rendered, patch)) == expected, (rendered, patch)
        assert canonical_json(rendered) == before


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


def test_a_recorded_request_joins_its_text_parts_as_the_engine_prompt_does() -> None:
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    later = {"role": "user", "content": "go on"}
    payload = {
        "messages": [{"role": "user", "content": parts}, {"role": "assistant", "content": parts}, later],
        "response": {"choices": [{"message": {"role": "assistant", "content": parts}}]},
    }
    call = atif_call(payload)
    assert call is not None
    assert [step["message"] for step in folded_steps([*call.entries, *call.reply])] == [
        "a\nb",
        "a\nb",
        "go on",
        "ab",
    ]


@pytest.mark.parametrize(("resent", "is_same"), [("a\nb", True), ("ab", False)])
def test_a_resent_message_is_the_same_only_when_the_model_reads_the_same_text(resent: str, is_same: bool) -> None:
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    reply = {"role": "assistant", "content": "Yes"}
    done = {"response": {"choices": [{"message": reply}]}}
    payloads = (
        {"messages": [{"role": "user", "content": parts}], **done},
        {"messages": [{"role": "user", "content": resent}, reply, {"role": "user", "content": "More"}], **done},
    )
    records = [
        AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))
        for index, payload in enumerate(payloads)
    ]
    read = [step["message"] for step in make_trajectory(records).trajectory["steps"] if step["source"] == "user"]
    assert read == (["a\nb", "More"] if is_same else ["a\nb", resent, "More"])


@pytest.mark.parametrize(
    ("generated", "resent", "is_same"),
    [
        (["a", "b"], ["a", "b"], True),
        (["a", "b"], "ab", True),
        ("ab", ["ab"], True),
        ("ab", ["a", "b"], False),
    ],
)
def test_a_resent_reply_is_the_same_only_when_the_model_reads_it_so(
    generated: str | list[str], resent: str | list[str], is_same: bool
) -> None:
    def message(content: str | list[str], **more: Any) -> dict[str, Any]:
        parts = [{"type": "text", "text": text, **more} for text in content]
        return {"role": "assistant", "content": content if isinstance(content, str) else parts}

    question = {"role": "user", "content": "Go"}
    # A client can mark the parts that it resends for the provider's cache.
    history = [question, message(resent, cache_control={"type": "ephemeral"}), {"role": "user", "content": "More"}]
    payloads = (
        {"messages": [question], "response": {"choices": [{"message": message(generated)}]}},
        {"messages": history, "response": {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}},
    )
    records = [
        AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))
        for index, payload in enumerate(payloads)
    ]
    said = [step["message"] for step in make_trajectory(records).trajectory["steps"] if step["source"] == "agent"]
    assert said == (["ab", "Done"] if is_same else ["ab", "a\nb", "Done"])


def test_a_recorded_tool_result_joins_its_text_parts_as_the_engine_prompt_does() -> None:
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    payload = {
        "messages": [
            {"role": "user", "content": "Read"},
            {"role": "assistant", "content": "", "tool_calls": [READ_CALL]},
            {"role": "tool", "tool_call_id": "r1", "content": parts},
            {"role": "tool", "tool_call_id": "unknown", "content": parts},
        ],
        "response": {"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
    }
    call = atif_call(payload)
    assert call is not None
    steps = folded_steps([*call.entries, *call.reply])
    assert steps[1]["observation"]["results"][0]["content"] == "a\nb"
    assert steps[2]["message"] == "a\nb"
    assert canonical_json(provider_payload(call)) == canonical_json(payload), "the record keeps the parts"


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
    first: dict[str, object] = {
        "messages": [question],
        "response": {
            "choices": [
                {"message": {"role": "assistant", "content": "", field: "Read it first", "tool_calls": [READ_CALL]}}
            ]
        },
    }
    second: dict[str, object] = {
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


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
@pytest.mark.parametrize(
    ("content", "resent_content"),
    [("4", "4"), ("4\n", "4"), ("4", "4 ")],
)
def test_a_trajectory_holds_once_a_reply_that_the_agent_resends_without_its_reasoning(
    field: str, content: str, resent_content: str
) -> None:
    question = {"role": "user", "content": "2+2?"}
    reply = {"role": "assistant", "content": content, field: "two and two"}
    records = [
        AgentRecord(
            "r0",
            "s",
            RequestType.INFERENCE,
            {"messages": [question], "response": {"choices": [{"message": reply}]}},
            0.0,
        ),
        AgentRecord(
            "r1",
            "s",
            RequestType.INFERENCE,
            {
                "messages": [
                    question,
                    {"role": "assistant", "content": resent_content},
                    {"role": "user", "content": "Sure?"},
                ],
                "response": {"choices": [{"message": {"role": "assistant", "content": "Yes, 4."}}]},
            },
            1.0,
        ),
    ]
    trajectory = make_trajectory(records).trajectory
    agent = [step for step in trajectory["steps"] if step["source"] == "agent"]
    assert [step["message"] for step in agent] == [content, "Yes, 4."]
    assert not any(step.get("is_copied_context") for step in agent)
    assert agent[0]["reasoning_content"] == "two and two"
    Trajectory.model_validate(trajectory)


def test_a_trajectory_holds_once_a_reply_whose_tool_calls_the_agent_resends_without_its_reasoning() -> None:
    question = {"role": "user", "content": "Read"}
    reply = {"role": "assistant", "content": "", "reasoning_content": "Read it first", "tool_calls": [READ_CALL]}
    records = [
        AgentRecord(
            "r0",
            "s",
            RequestType.INFERENCE,
            {"messages": [question], "response": {"choices": [{"message": reply}]}},
            0.0,
        ),
        AgentRecord(
            "r1",
            "s",
            RequestType.INFERENCE,
            {
                "messages": [
                    question,
                    {"role": "assistant", "content": "", "tool_calls": [READ_CALL]},
                    {"role": "tool", "tool_call_id": "r1", "content": "file"},
                ],
                "response": {"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
            },
            1.0,
        ),
    ]
    trajectory = make_trajectory(records).trajectory
    agent = [step for step in trajectory["steps"] if step["source"] == "agent"]
    assert [step["message"] for step in agent] == ["", "Done"]
    assert not any(step.get("is_copied_context") for step in agent)
    assert agent[0]["tool_calls"] == [{"tool_call_id": "r1", "function_name": "read", "arguments": {"path": "a.txt"}}]
    assert agent[0]["reasoning_content"] == "Read it first"
    assert agent[0]["observation"]["results"][0]["content"] == "file"
    Trajectory.model_validate(trajectory)


@pytest.mark.parametrize(
    "resent_blocks",
    [
        [{"type": "tool_use", "id": "call-1", "name": "inspect", "input": {"x": 1}}],
        [
            {"type": "text", "text": "\n"},
            {"type": "tool_use", "id": "call-1", "name": "inspect", "input": {"x": 1}},
        ],
    ],
)
def test_a_trajectory_holds_once_an_anthropic_reply_that_the_agent_resends_without_its_thinking(
    resent_blocks,
) -> None:
    question = {"role": "user", "content": "Inspect"}
    reply = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Hm", "signature": "sig"},
            {"type": "tool_use", "id": "call-1", "name": "inspect", "input": {"x": 1}},
        ],
        "stop_reason": "tool_use",
    }
    records = [
        AgentRecord(
            "r0",
            "s",
            RequestType.INFERENCE,
            {"model": "claude", "max_tokens": 64, "messages": [question], "response": reply},
            0.0,
        ),
        AgentRecord(
            "r1",
            "s",
            RequestType.INFERENCE,
            {
                "model": "claude",
                "max_tokens": 64,
                "messages": [
                    question,
                    {"role": "assistant", "content": resent_blocks},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call-1", "content": "ok"}]},
                ],
                "response": {
                    "type": "message",
                    "id": "msg_2",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Done"}],
                    "stop_reason": "end_turn",
                },
            },
            1.0,
        ),
    ]
    trajectory = make_trajectory(records).trajectory
    agent = [step for step in trajectory["steps"] if step["source"] == "agent"]
    assert [step["message"] for step in agent] == ["", "Done"]
    assert not any(step.get("is_copied_context") for step in agent)
    assert agent[0]["reasoning_content"] == "Hm"
    assert agent[0]["tool_calls"] == [{"tool_call_id": "call-1", "function_name": "inspect", "arguments": {"x": 1}}]
    assert agent[0]["observation"]["results"][0]["content"] == "ok"
    Trajectory.model_validate(trajectory)


@pytest.mark.parametrize("content", ["4", ""])
def test_a_trajectory_holds_once_a_reply_that_another_agent_message_follows(content: str) -> None:
    """The client leaves out the reasoning. With no content, the reply was its reasoning alone."""
    question = {"role": "user", "content": "2+2?"}
    reply = {"role": "assistant", "content": content, "reasoning_content": "two and two"}
    resent = {"role": "assistant", "content": content}
    note = {"role": "assistant", "content": "A note"}
    payloads = (
        {"messages": [question], "response": {"choices": [{"message": reply}]}},
        {
            "messages": [question, resent, note, {"role": "user", "content": "Sure?"}],
            "response": {"choices": [{"message": {"role": "assistant", "content": "Yes"}}]},
        },
    )
    records = [
        AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))
        for index, payload in enumerate(payloads)
    ]
    trajectory = make_trajectory(records).trajectory
    agent = [step for step in trajectory["steps"] if step["source"] == "agent"]
    assert [step["message"] for step in agent] == [content, "A note", "Yes"]
    assert [bool(step.get("is_copied_context")) for step in agent] == [False, True, False]


def test_a_trajectory_keeps_an_agent_message_whose_image_differs_from_the_reply() -> None:
    question = {"role": "user", "content": "Draw"}

    def drawing(text: str, name: str) -> dict[str, Any]:
        image = {"type": "image_url", "image_url": {"url": f"https://example.com/{name}.png"}}
        return {"role": "assistant", "content": [{"type": "text", "text": text}, image]}

    payloads = (
        {"messages": [question], "response": {"choices": [{"message": drawing("First", "original")}]}},
        {
            "messages": [question, drawing("Second", "edited"), {"role": "user", "content": "More"}],
            "response": {"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
        },
    )
    records = [
        AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))
        for index, payload in enumerate(payloads)
    ]
    steps = json.dumps(make_trajectory(records).trajectory["steps"])
    assert "original.png" in steps and "edited.png" in steps


def test_a_trajectory_holds_once_each_item_of_a_responses_reply_that_the_agent_resends() -> None:
    question = {"type": "message", "role": "user", "content": "Patch"}
    output = [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Hm"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Now"}]},
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        {"type": "custom_tool_call", "call_id": "c2", "name": "apply_patch", "input": "*** Begin Patch"},
    ]
    done = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}]
    payloads: tuple[dict[str, object], ...] = (
        {"input": [question], "response": {"object": "response", "status": "completed", "output": output}},
        {"input": [question, *output], "response": {"object": "response", "status": "completed", "output": done}},
    )
    records = [
        AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))
        for index, payload in enumerate(payloads)
    ]
    steps = make_trajectory(records).trajectory["steps"]
    assert json.dumps(steps).count("*** Begin Patch") == json.dumps(
        make_trajectory(records[:1]).trajectory["steps"]
    ).count("*** Begin Patch")


def test_a_trajectory_keeps_a_different_resend_of_a_reply_as_copied_context() -> None:
    question = {"role": "user", "content": "2+2?"}
    reply = {"role": "assistant", "content": "4", "reasoning_content": "two and two"}
    records = [
        AgentRecord(
            "r0",
            "s",
            RequestType.INFERENCE,
            {"messages": [question], "response": {"choices": [{"message": reply}]}},
            0.0,
        ),
        AgentRecord(
            "r1",
            "s",
            RequestType.INFERENCE,
            {
                "messages": [
                    question,
                    {"role": "assistant", "content": "5"},
                    {"role": "user", "content": "Sure?"},
                ],
                "response": {"choices": [{"message": {"role": "assistant", "content": "No."}}]},
            },
            1.0,
        ),
    ]
    trajectory = make_trajectory(records).trajectory
    agent = [step for step in trajectory["steps"] if step["source"] == "agent"]
    assert [step["message"] for step in agent] == ["4", "5", "No."]
    assert [step.get("is_copied_context") for step in agent] == [None, True, None]
    Trajectory.model_validate(trajectory)


def test_a_responses_call_with_a_string_input_gives_its_output_items_as_one_agent_step() -> None:
    # The Responses API takes one user message as a string ``input``, so the payload has no message list.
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


@pytest.mark.property
@given(
    names=st.sampled_from([("instructions",), ("system",), ("system", "instructions")]),
    parts=st.lists(st.text(max_size=10), max_size=3),
)
@example(names=("instructions",), parts=["Stable"])
def test_billing_changes_stay_private_to_each_call_and_leave_the_shared_atif_steps_identical(names, parts):
    blocks = [{"type": "text", "text": text} for text in parts]
    payload = {
        "messages": [{"role": "user", "content": "Read"}],
        "response": {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "OK"}]},
        **{name: blocks if i == 0 else "other" for i, name in enumerate(names)},
    }
    clean = atif_call(payload)
    assert clean is not None
    for i, value in enumerate(("one", "two")):
        system = blocks.copy()
        system.insert(i, {"type": "text", "text": f"x-anthropic-billing-header: {value}"})
        actual = {**payload, names[0]: system}
        original = canonical_json(actual)
        call = atif_call(actual)
        assert call is not None and call.shape == clean.shape
        assert call.entries == clean.entries and call.reply == clean.reply
        assert canonical_json(provider_payload(call)) == canonical_json(actual) == original
    assert provider_payload(clean) == payload
