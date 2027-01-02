"""Each reply of a recorded trajectory renders with the settings and the tools of the call that generated it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import ChatTemplate, render_trajectory
from reef.core.trajectory.source_calls import CallSettings, SourceCall, source_calls
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample


class SettingsTemplate(ChatTemplate):
    """A template whose first token stands for its arguments and tools, and then one token for each message.

    ``rendered`` holds the arguments and the tool names of each render, and every copy of the template shares it.
    """

    def __init__(self, arguments: Mapping[str, Any], rendered: list[tuple[dict[str, Any], list[str]]]) -> None:
        self.arguments = dict(arguments)
        self.rendered = rendered

    def render(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None, *, prompt: bool
    ) -> list[int]:
        settings = (self.arguments, [tool["function"]["name"] for tool in tools or ()])
        self.rendered.append(settings)
        contents = [[9, ord(m["content"])] if m["role"] == "assistant" else [ord(m["content"])] for m in messages]
        header = 1000 + self.rendered.index(settings)
        return [header, *(token for content in contents for token in content), *([9] if prompt else [])]

    def with_arguments(self, arguments: Mapping[str, Any]) -> SettingsTemplate:
        return SettingsTemplate({**self.arguments, **arguments}, self.rendered)


def tool(name: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def conversation(*settings: Mapping[str, Any]) -> list[AgentRecord]:
    """One call for each of ``settings``, the other fields of its request; each call resends the ones before it."""
    messages: list[dict[str, Any]] = []
    records = []
    for index, fields in enumerate(settings):
        messages = [*messages, {"role": "user", "content": chr(ord("a") + index)}]
        reply = {"role": "assistant", "content": chr(ord("A") + index)}
        payload = {"messages": messages, **fields, "response": {"choices": [{"message": reply}]}}
        records.append(AgentRecord(f"call-{index}", "s", RequestType.INFERENCE, payload, float(index)))
        messages = [*messages, reply]
    return records


def trained_settings(trajectory: Mapping[str, Any]) -> list[tuple[dict[str, Any], list[str]]]:
    """The template arguments and the tool names with which each trained turn of ``trajectory`` rendered."""
    template = SettingsTemplate({"base": True}, [])
    render_trajectory(template, trajectory)
    # A turn renders twice: its prompt, and then the prompt with the reply.
    assert template.rendered[::2] == template.rendered[1::2]
    return template.rendered[::2]


def test_each_turn_renders_with_the_arguments_and_the_tools_of_its_own_call() -> None:
    records = conversation(
        {"chat_template_kwargs": {"enable_thinking": True}, "tools": [tool("read")]},
        {"chat_template_kwargs": {"enable_thinking": False, "base": False}, "tools": [tool("read")]},
        {"tools": [tool("read"), tool("write")]},
        {},
    )
    trajectory = make_trajectory(records).trajectory
    assert trained_settings(trajectory) == [
        ({"base": True, "enable_thinking": True}, ["read"]),
        ({"base": False, "enable_thinking": False}, ["read"]),
        ({"base": True}, ["read", "write"]),
        ({"base": True}, []),
    ]
    # Other settings give another prompt, so no turn extends the one before it.
    segments = render_trajectory(SettingsTemplate({}, []), trajectory)
    assert [segment.loss_mask for segment in segments] == [[1]] * 4


def test_calls_with_the_same_settings_still_train_as_one_segment() -> None:
    settings = {"chat_template_kwargs": {"enable_thinking": True}, "tools": [tool("read")]}
    (segment,) = render_trajectory(
        SettingsTemplate({}, []), make_trajectory(conversation(settings, settings)).trajectory
    )
    assert segment.tokens == [1000, ord("a"), 9, ord("A"), ord("b"), 9, ord("B")]
    assert segment.loss_mask == [1, 0, 0, 1]


def test_a_call_holds_its_tools_only_when_they_change() -> None:
    read, write = {"tools": [tool("read")]}, {"tools": [tool("write")]}
    same = make_trajectory(conversation(read, read)).metadata["records"]
    assert all("tool_definitions" not in record for record in same)
    changed = make_trajectory(conversation(read, read, {}, {}, write)).metadata["records"]
    assert [record.get("tool_definitions") for record in changed] == [[tool("read")], None, [], None, [tool("write")]]


def test_tools_whose_schemas_differ_only_in_key_order_are_other_tools() -> None:
    def ordered(*keys: str) -> dict[str, Any]:
        function = {"name": "f", "parameters": {"properties": {key: {} for key in keys}}}
        return {"tools": [{"type": "function", "function": function}]}

    records = make_trajectory(conversation(ordered("x", "y"), ordered("y", "x"))).metadata["records"]
    properties = [record["tool_definitions"][0]["function"]["parameters"]["properties"] for record in records]
    assert [list(keys) for keys in properties] == [["x", "y"], ["y", "x"]]


def without_source_calls(sample: TrajectorySample) -> dict[str, Any]:
    """The trajectory as Reef wrote it before a step named its call."""
    steps = [{key: value for key, value in step.items() if key != "extra"} for step in sample.trajectory["steps"]]
    return {**sample.trajectory, "steps": steps}


def test_a_trajectory_that_names_no_calls_renders_each_turn_with_the_last_call() -> None:
    first = {"chat_template_kwargs": {"enable_thinking": True}, "tools": [tool("read")]}
    last = {"chat_template_kwargs": {"enable_thinking": False}, "tools": [tool("write")]}
    older = without_source_calls(make_trajectory(conversation(first, last)))
    assert source_calls(older) == [None, None]
    assert trained_settings(older) == [({"base": True, "enable_thinking": False}, ["write"])] * 2


def agent_step(message: str, call: str | None = None, **fields: Any) -> dict[str, Any]:
    extra = {} if call is None else {"extra": {"reef": {"agent_record_id": call}}}
    return {"source": "agent", "message": message, **extra, **fields}


def test_only_the_steps_directly_before_a_named_step_share_its_call() -> None:
    steps = [
        agent_step("x"),
        {"source": "user", "message": "q"},
        agent_step("copied", is_copied_context=True),
        agent_step("a"),
        agent_step("b", "one"),
        agent_step("c", "two"),
        agent_step("d", "gone"),
        agent_step("e"),
    ]
    records = [None, {}, {"agent_record_id": "one"}, {"agent_record_id": "two", "payload": None}]
    document = {"agent": {}, "steps": steps, "extra": {"reef": {"records": records}}}
    one, two = (SourceCall(name, CallSettings({}, None)) for name in ("one", "two"))
    assert source_calls(document) == [None, None, one, one, two, None, None]


def test_a_reply_with_the_work_of_a_provider_is_one_step_with_its_call() -> None:
    output = [
        {"type": "reasoning", "summary": [], "encrypted_content": "e"},
        {"type": "web_search_call", "id": "w", "status": "completed"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]},
    ]
    payload = {"input": [{"role": "user", "content": "q"}], "response": {"output": output}}
    trajectory = make_trajectory([AgentRecord("call", "s", RequestType.INFERENCE, payload, 0.0)]).trajectory
    assert [(step["source"], step["message"]) for step in trajectory["steps"]] == [("user", "q"), ("agent", "hi")]
    (call,) = source_calls(trajectory)
    assert call is not None and call.agent_record_id == "call"


def test_call_settings_have_tools_or_none() -> None:
    with pytest.raises(ValueError, match="non-empty list or None"):
        CallSettings({}, [])
