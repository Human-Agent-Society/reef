"""A Responses call is converted without LiteLLM, and LiteLLM's conversion of the same call is the reference."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder, frame_data

from reef.core.errors import UpstreamStatusError
from reef.core.responses_requests import ResponsesPrompt, responses_reply
from reef.inference.dialects import RESPONSES_PATH, ResponsesCall, model_call
from reef.inference.types import InferenceArtifact
from tests.support.chat_backend import PATCH, RESPONSES_BODY, SHELL, ChatBackend, answer_chunks, chunk
from tests.support.litellm_reference import litellm_answer

ARTIFACT = InferenceArtifact("r1", serving_config={"top_p": 0.9})
DONE = b"data: [DONE]\n\n"
COMPARED = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
WORDS = st.text(st.characters(exclude_categories=["Cs"]), min_size=1, max_size=12)
NAMESPACE = {
    "type": "namespace",
    "name": "files",
    "description": "Files.",
    "tools": [{"type": "function", "name": "read", "parameters": SHELL}, {"type": "custom", "name": "patch"}],
}

#: LiteLLM loses the namespace of a custom tool.
FUNCTIONS = {**NAMESPACE, "tools": NAMESPACE["tools"][:1]}


def prepared(backend: ChatBackend, payload: dict[str, Any]) -> ResponsesCall:
    call = model_call(backend, RESPONSES_PATH, payload, model_name="engine-name", serving_config={"top_p": 0.9})
    assert isinstance(call, ResponsesCall)
    return call


def events_of(backend: ChatBackend, **fields: Any) -> list[dict[str, Any]]:
    call = prepared(backend, {**RESPONSES_BODY, **fields, "stream": True})

    async def read() -> bytes:
        opened = await call.open_stream(ARTIFACT)
        try:
            return b"".join([part async for part in opened.chunks])
        finally:
            await opened.close()

    return [json.loads(frame_data(frame)) for frame in SSEFrameDecoder().feed(asyncio.run(read()))]


def folded(events: list[dict[str, Any]]) -> dict[str, Any]:
    """The response of a stream. It fails for events that the Responses API does not allow: a number or an item out of
    order, a text that differs from its deltas, or a last response with other items than the finished ones."""
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    assert [event["type"] for event in events[:2]] == ["response.created", "response.in_progress"]
    assert all(event["response"]["output"] == [] for event in events[:2])
    done: list[dict[str, Any]] = []
    item: dict[str, Any] | None = None
    written = ""
    for event in events[2:-1]:
        kind = event["type"].removeprefix("response.")
        assert event["output_index"] == len(done)
        if kind == "output_item.added":
            assert item is None
            item, written = event["item"], ""
            continue
        assert item is not None
        if kind == "output_item.done":
            assert (event["item"]["id"], event["item"]["type"]) == (item["id"], item["type"])
            assert said(event["item"]) == written
            done.append(event["item"])
            item = None
            continue
        assert event["item_id"] == item["id"]
        written += event["delta"] if kind.endswith(".delta") else ""
    last = events[-1]
    assert item is None and last["type"] == f"response.{last['response']['status']}"
    assert last["response"]["output"] == done
    return last["response"]


def said(item: dict[str, Any]) -> str:
    """The text, the refusal, the reasoning, the input or the arguments of ``item``."""
    if item["type"] in ("function_call", "custom_tool_call"):
        return item["arguments" if item["type"] == "function_call" else "input"]
    parts = item["summary"] if item["type"] == "reasoning" else item["content"]
    return "".join(part["refusal"] if part["type"] == "refusal" else part["text"] for part in parts)


def comparable(response: dict[str, Any]) -> dict[str, Any]:
    """What both conversions must agree on. LiteLLM puts the message after the calls or before them, by the kind of the
    reply, and gives a whole reply's reasoning as content."""
    items = []
    for item in response["output"]:
        if item["type"] == "reasoning" and "summary" not in item:
            item = {**item, "summary": item["content"]}
        if item["type"] == "message" and not said(item):
            continue
        items.append((item["type"], item.get("call_id"), item.get("name"), item.get("namespace"), said(item)))
    usage = response["usage"]
    return {
        "items": sorted(items, key=str),
        "status": response["status"],
        "usage": {name: usage[name] for name in ("input_tokens", "output_tokens", "total_tokens")},
        "cached": usage["input_tokens_details"]["cached_tokens"],
    }


def calls_of(calls: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [
        {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps({key: text})}}
        for n, (name, text) in enumerate(calls)
        for key in ["content" if "patch" in name else "cmd"]
    ]


REPLIES = st.fixed_dictionaries(
    {
        "reasoning": st.one_of(st.none(), WORDS),
        "content": st.one_of(st.none(), st.just(""), WORDS),
        "calls": st.lists(st.tuples(st.sampled_from(["shell", "apply_patch", "files__read"]), WORDS), max_size=3).map(
            calls_of
        ),
        "finish": st.sampled_from(["stop", "length", "tool_calls"]),
    }
)


def backend_for(reply: dict[str, Any]) -> ChatBackend:
    """A backend that gives ``reply`` whole and as a stream."""
    message = {"role": "assistant", "content": reply["content"]}
    frames = [chunk({"role": "assistant"})]
    if reply["reasoning"]:
        message["reasoning_content"] = reply["reasoning"]
        frames += [chunk({"reasoning_content": character}) for character in reply["reasoning"]]
    frames += [chunk({"content": character}) for character in reply["content"] or ""]
    if reply["calls"]:
        message["tool_calls"] = reply["calls"]
    for index, call in enumerate(reply["calls"]):
        arguments = call["function"]["arguments"]
        named = {**call, "index": index, "function": {**call["function"], "arguments": ""}}
        frames.append(chunk({"tool_calls": [named]}))
        for part in (arguments[:5], arguments[5:]):
            frames.append(chunk({"tool_calls": [{"index": index, "function": {"arguments": part}}]}))
    frames += [chunk({}, reply["finish"]), answer_chunks()[-2], DONE]
    backend = ChatBackend(frames=frames)
    backend.choice = {"index": 0, "finish_reason": reply["finish"], "message": message}
    return backend


@COMPARED
@given(reply=REPLIES)
@example(reply={"reasoning": "why", "content": "so", "calls": calls_of([("apply_patch", PATCH)]), "finish": "stop"})
def test_a_whole_reply_and_its_stream_have_the_items_that_litellm_gave_them(reply):
    payload = {**RESPONSES_BODY, "tools": [*RESPONSES_BODY["tools"], NAMESPACE]}
    whole = asyncio.run(prepared(backend_for(reply), payload).send(ARTIFACT))
    stream = folded(events_of(backend_for(reply), tools=payload["tools"]))
    backend = backend_for(reply)
    reference = asyncio.run(litellm_answer(prepared(backend, payload), ARTIFACT, streams=False))
    assert comparable(whole) == comparable(stream) == comparable(reference)
    # Reasoning comes first and calls last, in the order of the model.
    order = [("reasoning", "message", "function_call", "custom_tool_call").index(i["type"]) for i in whole["output"]]
    assert [min(place, 2) for place in order] == sorted(min(place, 2) for place in order)
    assert [item.get("call_id") for item in whole["output"]] == [item.get("call_id") for item in stream["output"]]


@pytest.mark.parametrize("content", ["<think>why</think>so", "so"])
def test_inline_reasoning_of_a_whole_reply_is_a_reasoning_item(content):
    backend = ChatBackend()
    backend.choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
    output = asyncio.run(prepared(backend, RESPONSES_BODY).send(ARTIFACT))["output"]
    assert [(item["type"], said(item)) for item in output][-1] == ("message", "so")
    assert len(output) == (2 if "think" in content else 1)


def test_the_response_repeats_its_request_and_the_backend_reports_a_refusal():
    backend = ChatBackend()
    message = {"role": "assistant", "content": None, "refusal": "no"}
    backend.choice = {"index": 0, "finish_reason": "stop", "message": message}
    fields = {"metadata": {"a": "b"}, "parallel_tool_calls": False, "instructions": "Be brief."}
    response = asyncio.run(prepared(backend, {**RESPONSES_BODY, **fields}).send(ARTIFACT))
    assert {name: response[name] for name in fields} == fields
    assert response["output"][0]["content"] == [{"type": "refusal", "refusal": "no"}]


def test_codex_never_sees_a_call_that_the_token_limit_cut():
    """Codex runs a call as soon as its item is done. The text before the call stays."""
    cut = {"index": 1, "id": "b", "type": "function", "function": {"name": "shell", "arguments": '{"cmd": "rm -r'}}
    whole = {"index": 0, "id": "a", "type": "function", "function": {"name": "shell", "arguments": '{"cmd": "ls"}'}}
    frames = [chunk({"content": "hi"}), chunk({"tool_calls": [whole]}), chunk({"tool_calls": [cut]})]
    events = events_of(ChatBackend(frames=[*frames, chunk({}, "length"), DONE]))
    done = [event["item"] for event in events if event["type"] == "response.output_item.done"]
    assert (
        [said(item) for item in done]
        == ["hi", '{"cmd": "ls"}']
        == [said(item) for item in events[-1]["response"]["output"]]
    )
    assert events[-1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}


def test_a_call_after_one_that_was_cut_has_its_own_index():
    calls = [
        {"index": place, "id": name, "type": "function", "function": {"name": "shell", "arguments": arguments}}
        for place, (name, arguments) in enumerate({"a": '{"cmd": "rm -r', "b": '{"cmd": "ls"}'}.items())
    ]
    events = events_of(ChatBackend(frames=[chunk({"tool_calls": calls}), chunk({}, "length"), DONE]))
    added = [event for event in events if event["type"] == "response.output_item.added"]
    assert [(event["output_index"], event["item"]["call_id"]) for event in added] == [(0, "a"), (1, "b")]
    places = {event["item_id"]: event["output_index"] for event in events if "item_id" in event}
    assert places == {event["item"]["id"]: event["output_index"] for event in added}
    (done,) = (event for event in events if event["type"] == "response.output_item.done")
    assert (done["output_index"], [done["item"]]) == (1, events[-1]["response"]["output"])


def test_the_input_of_a_custom_tool_is_its_text_in_every_event():
    """LiteLLM streamed the JSON around it as the arguments of a function."""
    tools = [NAMESPACE]
    calls = calls_of([("files__patch", PATCH)])
    events = events_of(
        backend_for({"reasoning": None, "content": None, "calls": calls, "finish": "stop"}), tools=tools
    )
    (item,) = folded(events)["output"]
    assert (item["type"], item["namespace"], item["name"], item["input"]) == (
        "custom_tool_call",
        "files",
        "patch",
        PATCH,
    )
    assert not any("function_call_arguments" in event["type"] for event in events)


def test_an_error_event_has_the_next_number():
    frames = [chunk({"content": "a"}), chunk({"content": "b"}), UpstreamStatusError("the engine stopped", status=502)]
    events = events_of(ChatBackend(frames=frames))
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    assert events[-1]["type"] == "error" and "the engine stopped" in events[-1]["message"]


TEXTS = st.one_of(WORDS, st.just(""))
USER_PARTS = st.one_of(
    WORDS.map(lambda text: {"type": "input_text", "text": text}),
    st.just({"type": "input_image", "image_url": "data:image/png;base64,AAAA"}),
)
CALL_IDS = st.sampled_from(["c1", "c2", "c3"])
ITEMS = st.one_of(
    st.one_of(TEXTS, st.lists(USER_PARTS, min_size=1, max_size=3)).map(lambda c: {"role": "user", "content": c}),
    TEXTS.map(lambda text: {"role": "developer", "content": text}),
    WORDS.map(
        lambda t: {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": t}]},
    ),
    st.lists(TEXTS, max_size=2).map(
        lambda texts: {"type": "reasoning", "id": "r", "summary": [{"type": "summary_text", "text": t} for t in texts]}
    ),
    st.tuples(CALL_IDS, WORDS).map(
        lambda call: {
            "type": "function_call",
            "call_id": call[0],
            "name": "shell",
            "arguments": json.dumps({"cmd": call[1]}),
        }
    ),
    st.tuples(CALL_IDS, TEXTS).map(
        lambda c: {"type": "custom_tool_call", "call_id": c[0], "name": "apply_patch", "input": c[1]}
    ),
    st.tuples(CALL_IDS, st.one_of(TEXTS, st.lists(USER_PARTS, max_size=3))).map(
        lambda c: {"type": "function_call_output", "call_id": c[0], "output": c[1]}
    ),
)
OPTIONS = st.fixed_dictionaries(
    {"input": st.one_of(WORDS, st.lists(ITEMS, min_size=1, max_size=8))},
    optional={
        "instructions": TEXTS,
        "tools": st.lists(st.sampled_from([*RESPONSES_BODY["tools"], FUNCTIONS]), min_size=1, unique_by=str),
        "tool_choice": st.sampled_from(["auto", "none", "required", {"type": "function", "name": "shell"}]),
        "parallel_tool_calls": st.booleans(),
        "max_output_tokens": st.integers(1, 99),
        "temperature": st.one_of(st.none(), st.floats(0, 1)),
        "text": st.sampled_from(
            [
                {"format": {"type": "text"}},
                {"format": {"type": "json_object"}},
                {"format": {"type": "json_schema", "name": "n", "schema": SHELL, "strict": True}},
            ]
        ),
        "reasoning": st.sampled_from([{"effort": "low"}, {"effort": "max"}, {"summary": "auto"}]),
        "store": st.booleans(),
        "min_p": st.just(0.1),
    },
)


@settings(COMPARED, max_examples=200)
@given(options=OPTIONS, streams=st.booleans())
def test_the_backend_and_the_record_get_what_litellm_gave_them(options, streams):
    payload = {"model": "active", **options, **({"stream": True} if streams else {})}
    bodies, recorded = [], []
    for reference in (True, False):
        backend = ChatBackend()
        call = prepared(backend, payload)
        if reference:
            asyncio.run(litellm_answer(call, ARTIFACT, streams=streams))
        elif streams:
            asyncio.run(call.open_stream(ARTIFACT))
        else:
            asyncio.run(call.send(ARTIFACT))
        (body,) = backend.bodies[-1:]
        bodies.append({name: value for name, value in body.items() if (name, value) != ("stream", False)})
        recorded.append(call.recorded)
    assert bodies[0] == bodies[1] and recorded[0] == recorded[1]


def test_a_property_named_strict_and_a_tool_that_is_sent_again():
    """LiteLLM took the property out of the schema, and listed a tool once for each ``additional_tools`` item."""
    strict = {"type": "object", "properties": {"strict": {"type": "boolean"}}, "required": ["strict"]}
    tool = {"type": "function", "name": "check", "parameters": strict}
    again = {"type": "additional_tools", "role": "developer", "tools": [{**tool, "description": "Newer."}]}
    prompt = ResponsesPrompt({"input": [{"role": "user", "content": "hi"}, again, again], "tools": [tool]}).body()
    (listed,) = prompt["tools"]
    assert listed["function"] == {"name": "check", "description": "Newer.", "parameters": strict}


@given(st.permutations(range(4)))
def test_the_items_of_a_reply_become_one_turn_with_what_a_resend_of_it_gives(order):
    texts = ["a", "b"]
    items = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "why"}]},
        *({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": t}]} for t in texts),
        {"type": "custom_tool_call", "call_id": "c", "name": "apply_patch", "input": PATCH},
    ]
    reply = responses_reply([items[place] for place in order])
    spoken = [texts[place - 1] for place in order if place in (1, 2)]
    assert [part["text"] for part in reply["content"]] == spoken and reply["reasoning_content"] == "why"
    (call,) = reply["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"content": PATCH}
