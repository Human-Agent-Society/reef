"""A streamed call that ended early: what its record gives a trajectory, and which of its replies train."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest
from tests.support.sse_streams import FakeStream

from reef.core.errors import CLIENT_DISCONNECT_ERROR, INFERENCE_ABORT_ERROR, unfinished_reason
from reef.core.trajectory.atif import exchange_messages, make_trajectory
from reef.core.trajectory.rendering import trained_turns
from reef.core.trajectory.streams import recorded_response
from reef.inference.api.streaming import stream_record
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.samples.trajectories import TrajectorySamples

DIALECTS = ("chat", "messages", "responses")


def sse(*events: Mapping[str, Any]) -> bytes:
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)


def text_events(dialect: str, *parts: str) -> list[dict[str, Any]]:
    """The events of a reply's first text parts, without the events that end the reply."""
    if dialect == "chat":
        return [{"choices": [{"index": 0, "delta": {"content": part}}]} for part in parts]
    if dialect == "messages":
        return [
            {"type": "message_start", "message": {"type": "message", "role": "assistant", "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            *(
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}}
                for part in parts
            ),
        ]
    return [
        {"type": "response.created", "response": {"object": "response", "status": "in_progress", "output": []}},
        *({"type": "response.output_text.delta", "output_index": 0, "delta": part} for part in parts),
    ]


def cut(*events: Mapping[str, Any], error: str = CLIENT_DISCONNECT_ERROR) -> dict[str, Any]:
    return stream_record(FakeStream(), sse(*events), complete=False, error=error)


def whole(dialect: str, text: str) -> dict[str, Any]:
    if dialect == "chat":
        message = {"role": "assistant", "content": text}
        return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
    if dialect == "messages":
        content = [{"type": "text", "text": text}]
        return {"type": "message", "role": "assistant", "content": content, "stop_reason": "end_turn"}
    return {"object": "response", "status": "completed", "output": [responses_message("assistant", text)]}


def responses_message(role: str, text: str) -> dict[str, Any]:
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def call(dialect: str, name: str, turns: list[tuple[str, str]], response: Mapping[str, Any]) -> AgentRecord:
    if dialect == "responses":
        payload: dict[str, Any] = {"input": [responses_message(role, text) for role, text in turns]}
    else:
        payload = {"messages": [{"role": role, "content": text} for role, text in turns]}
        if dialect == "messages":
            payload["system"] = "Be brief."
    payload["response"] = dict(response)
    return AgentRecord(name, "s", RequestType.INFERENCE, payload, 1.0, artifact_id="a1")


def interrupted_conversation(dialect: str, kept: str | None = "I will delete the") -> list[AgentRecord]:
    """Three calls, the second of which the user interrupts. ``kept`` is what the client resends of its reply."""
    first = [("user", "hi")]
    second = [*first, ("assistant", "hello"), ("user", "clean the repo")]
    partial = [] if kept is None else [("assistant", kept)]
    third = [*second, *partial, ("user", "[Request interrupted by user]"), ("user", "only list files")]
    return [
        call(dialect, "first", first, whole(dialect, "hello")),
        call(dialect, "cut", second, cut(*text_events(dialect, "I will ", "delete the"))),
        call(dialect, "last", third, whole(dialect, "a.py b.py")),
    ]


def turns_of(trajectory: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """The texts of the assistant messages of ``trajectory``, and of those that train."""
    conversation, trained = trained_turns(trajectory)
    texts = [str(message["content"]) for message in conversation]
    return [text for text, message in zip(texts, conversation, strict=True) if message["role"] == "assistant"], [
        texts[index] for index in trained
    ]


@pytest.mark.parametrize("kept", ["I will delete the", "I will", None])
@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_continued_trajectory_holds_what_the_client_kept_of_an_interrupted_reply(
    dialect: str, kept: str | None
) -> None:
    replies, trained = turns_of(make_trajectory(interrupted_conversation(dialect, kept)).trajectory)
    assert replies == ["hello", *([] if kept is None else [kept]), "a.py b.py"]
    assert trained == ["hello", "a.py b.py"]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_trajectory_that_ends_at_an_interrupted_reply_shows_it_and_does_not_train_it(dialect: str) -> None:
    trajectory = make_trajectory(interrupted_conversation(dialect)[:2]).trajectory
    assert turns_of(trajectory) == (["hello", "I will delete the"], ["hello"])
    assert trajectory["steps"][-1]["metrics"]["extra"]["finish_reason"] == "cancelled"


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_reply_cut_before_its_first_token_adds_no_step(dialect: str) -> None:
    stopped = call(dialect, "cut", [("user", "hi")], cut(*text_events(dialect)))
    assert [step["source"] for step in make_trajectory([stopped]).trajectory["steps"]][-1] == "user"


@pytest.mark.parametrize("dialect", DIALECTS)
def test_the_run_and_the_trajectory_train_the_same_replies(dialect: str) -> None:
    calls = interrupted_conversation(dialect)
    context = PipelineContext(scenario="s")
    stage = TrajectorySamples.from_config({}, context=context, environ={}).make_stage(context)
    for record in calls:
        stage.push(record)
    stage.advance(float("inf"))
    (ready,) = stage.take_ready_units()
    ((set_id, (sample,)),) = ready.samples
    assert set_id == "last" and sample.source_agent_record_ids == ("first", "last")
    assert turns_of(sample.trajectory) == turns_of(make_trajectory(calls).trajectory)
    assert stage.releasable_record_ids() == {"cut"}


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_reply_that_the_client_kept_only_the_start_of_is_context(dialect: str) -> None:
    """A proxy that reads an answer to its end after the client left gives Reef a finished reply."""
    first, _, last = interrupted_conversation(dialect)
    second = [("user", "hi"), ("assistant", "hello"), ("user", "clean the repo")]
    read = call(dialect, "read", second, whole(dialect, "I will delete the build directory."))
    assert turns_of(make_trajectory([first, read, last]).trajectory) == (
        ["hello", "I will delete the", "a.py b.py"],
        ["hello", "a.py b.py"],
    )
    # Without a later call, nothing says that the client left.
    assert turns_of(make_trajectory([first, read]).trajectory)[1] == ["hello", "I will delete the build directory."]


@pytest.mark.parametrize("kept", ["I will delete the build directory.\n", "I deleted it.", None])
def test_a_finished_reply_trains_unless_its_start_comes_back(kept: str | None) -> None:
    """The client kept the reply, wrote another in its place, or left it out."""
    first, _, _ = interrupted_conversation("chat")
    second = [("user", "hi"), ("assistant", "hello"), ("user", "clean the repo")]
    reply = "I will delete the build directory."
    read = call("chat", "read", second, whole("chat", reply))
    third = [*second, *([] if kept is None else [("assistant", kept)]), ("user", "go on")]
    trajectory = make_trajectory([first, read, call("chat", "last", third, whole("chat", "done"))]).trajectory
    assert turns_of(trajectory)[1] == ["hello", reply, "done"]


def test_a_reply_whose_tool_call_the_client_did_not_get_is_context() -> None:
    tool = {"id": "c0", "type": "function", "function": {"name": "read", "arguments": '{"p":1}'}}
    message = {"role": "assistant", "content": "Let me look.", "tool_calls": [tool]}
    asked = [{"role": "user", "content": "hi"}]

    def trained(resent: Mapping[str, Any]) -> list[int]:
        response = {"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}
        read = AgentRecord("read", "s", RequestType.INFERENCE, {"messages": asked, "response": response}, 1.0)
        history = [*asked, resent, {"role": "user", "content": "stop"}]
        payload = {"messages": history, "response": whole("chat", "ok")}
        last = AgentRecord("last", "s", RequestType.INFERENCE, payload, 2.0)
        return trained_turns(make_trajectory([read, last]).trajectory)[1]

    assert trained(message) == [1, 3]
    assert trained({"role": "assistant", "content": "Let me look."}) == [3]


def test_a_run_that_ends_at_an_interrupted_reply_trains_the_calls_before_it() -> None:
    context = PipelineContext(scenario="s")
    stage = TrajectorySamples.from_config({}, context=context, environ={}).make_stage(context)
    for record in interrupted_conversation("chat")[:2]:
        stage.push(record)
    stage.advance(float("inf"))
    (ready,) = stage.take_ready_units()
    assert [set_id for set_id, _ in ready.samples] == ["first"]
    assert stage.releasable_record_ids() == {"cut"}


@pytest.mark.parametrize(("end", "sources"), [("last", ("first", "last", "report")), ("cut", None)])
def test_a_report_trains_past_an_interrupted_call_but_not_on_one(end: str, sources: tuple[str, ...] | None) -> None:
    context = PipelineContext(scenario="s")
    stage = ReportSamples(context).make_stage(context)
    for record in interrupted_conversation("chat"):
        stage.push(record)
    stage.push(
        AgentRecord.create(
            agent_record_id="report",
            scenario="s",
            request_type=RequestType.REPORT,
            payload={"score": 1.0, "references": [end]},
        )
    )
    ready = stage.take_ready_units()
    assert [sample.source_agent_record_ids for unit in ready for _, (sample,) in unit.samples] == (
        [] if sources is None else [sources]
    )
    for unit in ready:
        # One write stores the samples and ends the interrupted call.
        assert unit.unit.consumed_ids() == {"first", "cut", "last", "report"}
        stage.consume(unit.unit)
    # The interrupted call is released with the report, though its sample does not name it.
    assert stage.releasable_record_ids() == {"first", "cut", "report", *([] if end == "cut" else ["last"])}


def test_an_unfinished_reply_keeps_only_its_whole_tool_calls() -> None:
    def chat_call(index: int, arguments: str) -> dict[str, Any]:
        function = {"name": "read", "arguments": arguments}
        return {
            "choices": [
                {"index": 0, "delta": {"tool_calls": [{"index": index, "id": f"c{index}", "function": function}]}}
            ]
        }

    chat = recorded_response(cut(chat_call(0, '{"path":"a"}'), chat_call(1, '{"pa')))
    assert [tool["id"] for tool in chat["choices"][0]["message"]["tool_calls"]] == ["c0"]

    def block(index: int, arguments: str) -> list[dict[str, Any]]:
        tool = {"type": "tool_use", "id": f"c{index}", "name": "read", "input": {}}
        delta = {"type": "input_json_delta", "partial_json": arguments}
        return [
            {"type": "content_block_start", "index": index, "content_block": tool},
            {"type": "content_block_delta", "index": index, "delta": delta},
        ]

    stop = {"type": "content_block_stop", "index": 0}
    messages = recorded_response(cut(*block(0, '{"path":"a"}'), stop, *block(1, '{"pa')))
    assert messages["content"] == [{"type": "tool_use", "id": "c0", "name": "read", "input": {"path": "a"}}]


def test_a_finished_messages_stream_gives_its_tool_calls() -> None:
    tool = {"type": "tool_use", "id": "c0", "name": "read", "input": {}}
    body = sse(
        *text_events("messages", "Let me look."),
        {"type": "content_block_start", "index": 1, "content_block": tool},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"p":1}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    )
    record = call("messages", "c", [("user", "hi")], stream_record(FakeStream(), body, complete=True))
    step = make_trajectory([record]).trajectory["steps"][-1]
    assert step["message"] == "Let me look." and step["tool_calls"][0]["arguments"] == {"p": 1}
    assert step["metrics"]["extra"]["finish_reason"] == "tool_use"


@pytest.mark.parametrize(
    "event",
    [
        {"choices": ["not an object"]},
        {"type": "content_block_start", "index": [], "content_block": {"type": "tool_use", "input": {}}},
    ],
)
def test_a_malformed_event_leaves_the_record_as_it_is(event: dict[str, Any]) -> None:
    record = cut(event)
    assert recorded_response(record) == record


def test_each_step_of_an_unfinished_responses_reply_is_context() -> None:
    items = [
        {"type": "response.output_item.done", "output_index": index, "item": responses_message("assistant", text)}
        for index, text in enumerate(("one", "two"))
    ]
    record = call("responses", "c", [("user", "hi")], cut(*items))
    with pytest.raises(ValueError, match="needs one or more agent steps to train"):
        trained_turns(make_trajectory([record]).trajectory)


def test_an_unfinished_responses_reply_keeps_the_text_after_a_finished_message() -> None:
    done = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": responses_message("assistant", "one"),
    }
    first = {"type": "response.output_text.delta", "output_index": 0, "delta": "one"}
    second = [{"type": "response.output_text.delta", "output_index": 1, "delta": part} for part in ("t", "w")]
    output = recorded_response(cut(first, done, *second))["output"]
    assert [item["content"][0]["text"] for item in output] == ["one", "tw"]


def test_a_responses_reply_cut_after_its_terminal_event_keeps_the_items_of_that_event() -> None:
    answer = {"object": "response", "status": "completed", "output": [responses_message("assistant", "one")]}
    assert recorded_response(cut({"type": "response.completed", "response": answer})) == answer


def test_a_stream_cut_inside_a_character_keeps_its_whole_events() -> None:
    body = sse(*text_events("chat", "ok")) + 'data: {"choices":[{"delta":{"content":"é'.encode()[:-1]
    record = stream_record(FakeStream(), body, complete=False, error=CLIENT_DISCONNECT_ERROR)
    assert "body_base64" in record
    _, (reply,) = exchange_messages({"messages": [], "response": record})
    assert reply["content"] == "ok"


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (cut(), "cancelled"),
        (cut(error="the stream was cancelled"), "cancelled"),
        (cut(error="client disconnected"), "cancelled"),
        (cut(error="the engine's stream timed out"), "error"),
        ({"choices": [], "stream_delivery": {"complete": False, "error": INFERENCE_ABORT_ERROR}}, "abort"),
        ({"choices": [{"finish_reason": "stop"}]}, None),
        (stream_record(FakeStream(), sse(), complete=True), None),
    ],
)
def test_the_reason_of_an_unfinished_reply(response: Mapping[str, Any], reason: str | None) -> None:
    assert unfinished_reason(response) == reason
