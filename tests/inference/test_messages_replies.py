"""A Messages call is converted without LiteLLM, and LiteLLM's conversion of the same call is the reference."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder, frame_data

from reef.core.errors import UpstreamStatusError
from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE
from reef.inference.dialects import MESSAGES_PATH, RESPONSES_PATH, MessagesCall, model_call
from reef.inference.messages_replies import MessagesEvents
from reef.inference.types import EngineAnswerError, InferenceArtifact, InferenceStream
from tests.support.chat_backend import BODIES, MESSAGES_BODY, SHELL, USAGE, ChatBackend, chunk
from tests.support.litellm_reference import litellm_answer

ARTIFACT = InferenceArtifact("r1", serving_config={"top_p": 0.9})
DONE = b"data: [DONE]\n\n"
COMPARED = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
WORDS = st.text(st.characters(exclude_categories=["Cs"]), min_size=1, max_size=12)


def run_call(backend: ChatBackend, payload: dict[str, Any], *, reference: bool) -> tuple[Any, dict[str, Any]]:
    """The reply to ``payload``, folded when it is a stream, and the recorded body. ``reference`` uses LiteLLM."""
    call = model_call(backend, MESSAGES_PATH, payload, model_name="engine-name", serving_config={"top_p": 0.9})
    assert isinstance(call, MessagesCall)

    async def run() -> Any:
        streams = bool(payload.get("stream"))
        if reference:
            answer = await litellm_answer(call, ARTIFACT, streams=streams)
            return folded(answer) if streams else answer
        return await read_message(await call.open_stream(ARTIFACT)) if streams else await call.send(ARTIFACT)

    return asyncio.run(run()), call.recorded


async def read_message(opened: InferenceStream) -> dict[str, Any]:
    try:
        wire = b"".join([part async for part in opened.chunks])
    finally:
        await opened.close()
    return folded([json.loads(frame_data(frame)) for frame in SSEFrameDecoder().feed(wire)])


def folded(events: list[dict[str, Any]]) -> dict[str, Any]:
    """The message of a stream. It fails for events that the Messages API does not allow: a block that begins before
    the last one ended, an index out of order, or a delta without its open block."""
    assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop"
    message = {**events[0]["message"], "content": []}
    block: dict[str, Any] | None = None
    for event in events[1:-1]:
        kind, delta = event["type"], event.get("delta", {})
        if kind == "message_delta":
            assert block is None
            message = {**message, **delta, "usage": event["usage"]}
        elif kind == "content_block_start":
            assert block is None and event["index"] == len(message["content"])
            block = {**event["content_block"], "json": ""}
            message["content"].append(block)
        else:
            assert block is not None and event["index"] == len(message["content"]) - 1
            if kind == "content_block_stop":
                written = block.pop("json")
                if block["type"] == "tool_use":
                    block["input"] = json.loads(written or "{}")
                block = None
                continue
            assert kind == "content_block_delta"
            for name in ("text", "thinking", "signature"):
                block[name] = block.get(name, "") + delta[name] if name in delta else block.get(name)
            block["json"] += delta.get("partial_json", "")
    for block in message["content"]:
        for name in ("text", "thinking", "signature"):
            if block.get(name) is None:
                block.pop(name, None)
    return message


def comparable(reply: dict[str, Any]) -> dict[str, Any]:
    """``reply`` without what the two conversions may choose: LiteLLM keeps empty text blocks, names no stop sequence
    in a stream, gives a streamed message its own ID, and does not sign thinking."""
    content = [
        {name: value for name, value in block.items() if name != "signature"}
        for block in reply["content"]
        if block != {"type": "text", "text": ""}
    ]
    usage = {name: count for name, count in reply["usage"].items() if count}
    return {
        name: {**reply, "content": content, "usage": usage}[name]
        for name in ("model", "content", "stop_reason", "usage")
    }


def calls_of(arguments: list[dict[str, str]]) -> list[dict[str, Any]]:
    return [
        {"id": f"call_{n}", "type": "function", "function": {"name": f"tool_{n}", "arguments": json.dumps(value)}}
        for n, value in enumerate(arguments)
    ]


REPLIES = st.fixed_dictionaries(
    {
        "reasoning": st.one_of(st.none(), WORDS),
        "content": st.one_of(st.none(), st.just(""), WORDS),
        "calls": st.lists(st.dictionaries(WORDS, WORDS, max_size=2), max_size=3).map(calls_of),
        "finish": st.sampled_from(["stop", "length", "tool_calls", "content_filter"]),
    }
)
#: LiteLLM leaves out a block of white space alone.
TEXT_BLOCK = WORDS.filter(str.strip).map(lambda text: {"type": "text", "text": text})
IMAGES = st.sampled_from(
    [
        {"type": "image", "source": {"type": "url", "url": "http://images.invalid/a.png"}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
    ]
)
TURNS = st.lists(
    st.one_of(
        st.lists(st.one_of(TEXT_BLOCK, IMAGES), min_size=1, max_size=3).map(
            lambda blocks: [{"role": "user", "content": blocks}]
        ),
        st.one_of(WORDS, st.lists(TEXT_BLOCK, min_size=1, max_size=3)).map(lambda c: [{"role": "user", "content": c}]),
        st.tuples(
            WORDS,
            st.dictionaries(WORDS, WORDS, max_size=2),
            st.one_of(WORDS, st.lists(st.one_of(TEXT_BLOCK, IMAGES), min_size=1, max_size=3)),
        ).map(
            lambda turn: [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": turn[0], "signature": "s"},
                        {"type": "tool_use", "id": "t1", "name": "shell", "input": turn[1]},
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": turn[2]}]},
            ]
        ),
    ),
    min_size=1,
    max_size=4,
).map(lambda turns: [message for turn in turns for message in turn])
OPTIONS = st.fixed_dictionaries(
    {"messages": TURNS},
    optional={
        "system": st.one_of(WORDS, st.lists(TEXT_BLOCK, min_size=1, max_size=2)),
        "temperature": st.one_of(st.none(), st.floats(0, 1)),
        "top_k": st.integers(1, 50),
        "stop_sequences": st.lists(WORDS, max_size=2),
        "tools": st.just([{"name": "shell", "description": "Run.", "input_schema": SHELL}]),
        "tool_choice": st.sampled_from(
            [None, {"type": "auto"}, {"type": "any"}, {"type": "none"}, {"type": "tool", "name": "shell"}]
        ),
        "thinking": st.sampled_from([{"type": "disabled"}, {"type": "enabled", "budget_tokens": 1024}]),
        "output_config": st.sampled_from([{"effort": "low"}, {"effort": "max"}]),
        "metadata": st.just({"user_id": "u"}),
        "min_p": st.just(0.1),
        "logprobs": st.booleans(),
    },
)


@COMPARED
@given(options=OPTIONS, streams=st.booleans())
@example(options={"messages": [{"role": "user", "content": "hi"}], "tool_choice": {"type": "any"}}, streams=False)
def test_the_backend_and_the_record_get_what_litellm_gave_them(options, streams):
    payload = {"model": "active", "max_tokens": 20, **options, **({"stream": True} if streams else {})}
    bodies, recorded = [], []
    for reference in (True, False):
        backend = ChatBackend()
        recorded.append(run_call(backend, payload, reference=reference)[1])
        for message in backend.bodies[0]["messages"]:
            message.setdefault("content", None)  # LiteLLM leaves it out of a turn with calls alone.
            for call in message.get("tool_calls", ()):  # LiteLLM escapes characters that JSON does not have to.
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        bodies.append(backend.bodies)
    assert bodies[0] == bodies[1] and recorded[0] == recorded[1]


@pytest.mark.parametrize("path", [MESSAGES_PATH, RESPONSES_PATH])
def test_an_empty_list_of_tools_is_left_out(path):
    """Claude Code sends one in some calls, and the engines refuse it."""
    backend = ChatBackend()
    prompt = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}
    payload = {"model": "active", "tools": [], **(prompt if path == MESSAGES_PATH else {"input": "hi"})}
    asyncio.run(model_call(backend, path, payload, model_name="engine-name", serving_config={}).send(ARTIFACT))
    assert "tools" not in backend.bodies[0]


@COMPARED
@given(reply=REPLIES, streams=st.booleans(), cached=st.booleans())
def test_a_reply_has_the_content_that_litellm_gave_it(reply, streams, cached):
    usage = USAGE if cached else {name: count for name, count in USAGE.items() if name != "prompt_tokens_details"}
    message = {"role": "assistant", "content": reply["content"]}
    frames = [chunk({"role": "assistant"})]
    if reply["reasoning"]:
        message["reasoning_content"] = reply["reasoning"]
        frames.append(chunk({"reasoning_content": reply["reasoning"]}))
    if reply["content"]:
        frames += [chunk({"content": character}) for character in reply["content"]]
    if reply["calls"]:
        message["tool_calls"] = reply["calls"]
    for index, call in enumerate(reply["calls"]):
        function = call["function"]
        frames.append(chunk({"tool_calls": [{**call, "index": index, "function": {**function, "arguments": ""}}]}))
        for part in (function["arguments"][:3], function["arguments"][3:]):
            frames.append(chunk({"tool_calls": [{"index": index, "function": {"arguments": part}}]}))
    frames += [chunk({}, reply["finish"]), chunk(usage=usage), DONE]

    class Backend(ChatBackend):
        async def inference(self, *args: Any) -> dict[str, Any]:
            return {**await super().inference(*args), "usage": usage}

    replies = []
    for reference in (True, False):
        backend = Backend(frames=frames)
        backend.choice = {"index": 0, "finish_reason": reply["finish"], "message": message}
        payload = {**MESSAGES_BODY, **({"stream": True} if streams else {})}
        replies.append(comparable(run_call(backend, payload, reference=reference)[0]))
    assert replies[0] == replies[1]


@st.composite
def mixed_streams(draw: st.DrawFn) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Parallel tool calls whose fragments alternate in any order, with text between them, and the calls and the text
    that a client has to receive. Each call begins in order, as an engine announces it."""
    calls = calls_of(draw(st.lists(st.dictionaries(WORDS, WORDS, max_size=2), min_size=1, max_size=4)))
    waiting: list[list[dict[str, Any]]] = []
    for index, call in enumerate(calls):
        arguments = call["function"]["arguments"]
        cuts = sorted(draw(st.lists(st.integers(0, len(arguments)), max_size=3)))
        pieces = [arguments[a:b] for a, b in zip([0, *cuts], [*cuts, len(arguments)], strict=True)]
        first = {**call, "index": index, "function": {**call["function"], "arguments": pieces[0]}}
        waiting.append([first, *({"index": index, "function": {"arguments": piece}} for piece in pieces[1:])])
    begun, text, deltas = 0, "", []
    while any(waiting):
        ready = [index for index, rest in enumerate(waiting) if rest and index <= begun]
        picked = draw(st.lists(st.sampled_from(ready), min_size=1, max_size=3, unique=True))
        fragments = [waiting[index].pop(0) for index in sorted(picked)]
        begun = max(begun, max(picked) + 1)
        said = draw(st.sampled_from(["", "", "said "]))
        text += said
        deltas.append({"content": said, "tool_calls": fragments})
    return deltas, calls, text


@settings(max_examples=300, deadline=None)
@given(stream=mixed_streams())
def test_fragments_of_parallel_calls_in_any_order_reach_their_own_call(stream):
    """LiteLLM, and the Messages endpoints of vLLM and SGLang, drop such fragments or add them to another call."""
    deltas, calls, text = stream
    events = MessagesEvents("msg", model="m")
    frames = events.start()
    for delta in deltas:
        frames += events.add({"choices": [{"index": 0, "delta": delta}]})
    frames += events.finish({})
    message = folded([json.loads(frame_data(frame)) for frame in frames])
    tools = [block for block in message["content"] if block["type"] == "tool_use"]
    assert [(tool["id"], tool["name"], tool["input"]) for tool in tools] == [
        (call["id"], call["function"]["name"], json.loads(call["function"]["arguments"])) for call in calls
    ]
    assert "".join(block["text"] for block in message["content"] if block["type"] == "text") == text
    assert message["stop_reason"] == "tool_use" and events.parts == []


def add_call(events: MessagesEvents, **call: Any) -> list[bytes]:
    return events.add({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]})


def test_a_call_reaches_the_client_while_its_arguments_arrive():
    events = MessagesEvents("msg", model="m")
    assert len(add_call(events, index=0, id="a", function={"name": "f", "arguments": ""})) == 1
    assert b'"partial_json": "{\\"x"' in add_call(events, index=0, function={"arguments": '{"x'})[0]


def test_calls_that_share_an_index_are_told_apart_by_their_id():
    events = MessagesEvents("msg", model="m")
    frames = events.start()
    for name in ("a", "b"):
        frames += add_call(events, index=0, id=name, function={"name": name, "arguments": "{"})
        # Some backends name the call in each fragment.
        frames += add_call(events, index=0, id=name, function={"name": name, "arguments": "}"})
    frames += events.finish({})
    message = folded([json.loads(frame_data(frame)) for frame in frames])
    assert [(block["id"], block["input"]) for block in message["content"]] == [("a", {}), ("b", {})]


@given(st.integers(0, 2), st.sampled_from([None, "late"]))
@example(0, "late")
def test_a_call_whose_id_or_name_comes_late_stays_one_call(named_at, late_id):
    """The client keeps the ID that it got first, and a name that the backend repeats begins no other call."""
    events = MessagesEvents("msg", model="m")
    frames = events.start()
    for place, piece in enumerate(('{"a"', ": 1", "}")):
        name = {"name": "f"} if place >= named_at else {}
        call_id = {"id": late_id} if place and late_id else {}
        frames += add_call(events, index=0, **call_id, function={**name, "arguments": piece})
    frames += events.finish({})
    (block,) = folded([json.loads(frame_data(frame)) for frame in frames])["content"]
    assert (block["name"], block["input"]) == ("f", {"a": 1})


def test_calls_without_ids_that_share_an_index_are_told_apart_by_whole_arguments():
    events = MessagesEvents("msg", model="m")
    frames = events.start()
    for value in ("1", "2"):
        frames += add_call(events, index=0, function={"name": "f", "arguments": f'{{"a": {value}}}'})
        frames += add_call(events, index=0, function={"name": "f", "arguments": ""})
    frames += events.finish({})
    content = folded([json.loads(frame_data(frame)) for frame in frames])["content"]
    assert [block["input"] for block in content] == [{"a": 1}, {"a": 2}]


@given(ids=st.sampled_from([(None, None), (None, "b"), ("a", None)]), pieces=st.lists(st.just(""), max_size=2))
@example((None, "b"), [""])
def test_calls_that_share_an_index_are_told_apart_by_their_names(ids, pieces):
    """Also when the second call begins with empty arguments, which say nothing about the first."""
    events = MessagesEvents("msg", model="m")
    frames = events.start()
    for name, call_id in zip(("f", "g"), ids, strict=True):
        known = {"id": call_id} if call_id else {}
        frames += add_call(events, index=0, **known, function={"name": name, "arguments": "" if pieces else "{}"})
        for piece in [*pieces[1:], "{}"] if pieces else []:
            frames += add_call(events, index=0, function={"arguments": piece})
    frames += events.finish({})
    content = folded([json.loads(frame_data(frame)) for frame in frames])["content"]
    assert [(block["name"], block["input"]) for block in content] == [("f", {}), ("g", {})]


def test_a_nameless_call_before_another_block_waits_for_its_name():
    for name in ("f", ""):
        events = MessagesEvents("msg", model="m")
        frames = [*events.start(), *add_call(events, index=0, id="a", function={"arguments": "{}"})]
        frames += events.add({"choices": [{"index": 0, "delta": {"content": "then"}}]})
        frames += add_call(events, index=0, function={"name": name})
        if not name:
            with pytest.raises(EngineAnswerError, match="no name"):
                events.finish({})
            continue
        frames += events.finish({})
        message = folded([json.loads(frame_data(frame)) for frame in frames])
        assert [block["type"] for block in message["content"]] == ["tool_use", "text"]


def test_a_stream_that_no_message_can_express_fails():
    nameless = MessagesEvents("msg", model="m")
    add_call(nameless, index=0, id="a", function={"arguments": "{}"})
    with pytest.raises(EngineAnswerError, match="no name"):
        nameless.finish({})
    ended = MessagesEvents("msg", model="m")
    for index in (0, 1):
        add_call(ended, index=index, id=str(index), function={"name": "f", "arguments": "{}"})
    assert add_call(ended, index=0, function={"arguments": " \n"}) == []
    with pytest.raises(EngineAnswerError, match="after its arguments were whole"):
        add_call(ended, index=0, function={"arguments": "{}"})


JSON_VALUES = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.sampled_from(["", "{}", "{", "[1]", "text", "length"])),
    lambda inner: st.one_of(
        st.lists(inner, max_size=2),
        st.dictionaries(st.sampled_from(["content", "tool_calls", "function", "arguments", "name", "id"]), inner),
    ),
    max_leaves=8,
)
MALFORMED = st.one_of(
    JSON_VALUES,
    st.fixed_dictionaries({"finish_reason": JSON_VALUES, "message": JSON_VALUES}),
    st.fixed_dictionaries({"finish_reason": JSON_VALUES, "delta": JSON_VALUES, "index": st.just(0)}),
)


@pytest.mark.parametrize("path", [MESSAGES_PATH, RESPONSES_PATH])
@settings(max_examples=200, deadline=None)
@given(choice=MALFORMED, streams=st.booleans())
@example(choice=None, streams=False)
@example(choice={"message": {"tool_calls": [{"function": {"name": "f", "arguments": "[" * 100_000}}]}}, streams=False)
@example(choice={"message": {"tool_calls": [{"function": {"name": "f", "arguments": "9" * 5_000}}]}}, streams=False)
def test_any_answer_of_a_backend_is_a_reply_or_its_failure(path, choice, streams):
    """A malformed answer is the backend's 502 or the error event of a stream, never a failure of Reef itself."""
    backend = ChatBackend(frames=[chunk({"content": "a"}), chunk(choices=[choice]), DONE])
    backend.choice = choice
    call = model_call(backend, path, BODIES[path], model_name=None, serving_config={})

    async def read() -> bytes:
        return b"".join([part async for part in (await call.open_stream(ARTIFACT)).chunks])

    if streams:
        last = [json.loads(frame_data(frame)) for frame in SSEFrameDecoder().feed(asyncio.run(read()))][-1]
        assert last["type"] in ("message_stop", "response.completed", "response.incomplete", "error")
        return
    try:
        reply = asyncio.run(call.send(ARTIFACT))
        assert reply.get("type") == "message" or reply["object"] == "response"
    except UpstreamStatusError as exc:
        assert exc.status == 502


@pytest.mark.parametrize("arguments", ['{"a": 1', "[1]", "{a"])
def test_a_whole_reply_with_unusable_arguments_is_a_502(arguments):
    """LiteLLM closed a missing bracket itself, so the client ran a call that the model did not finish."""
    backend = ChatBackend()
    call = {"id": "a", "type": "function", "function": {"name": "shell", "arguments": arguments}}
    backend.choice = {
        "index": 0,
        "finish_reason": "tool_calls",
        "message": {"role": "assistant", "tool_calls": [call]},
    }
    with pytest.raises(UpstreamStatusError, match="could not be converted") as raised:
        run_call(backend, MESSAGES_BODY, reference=False)
    assert raised.value.status == 502 and raised.value.is_unusable_answer


def test_reasoning_is_read_from_each_form_that_backends_use():
    for message in (
        {"reasoning": "why", "content": "so"},
        {"reasoning_content": "why", "content": "so"},
        {"content": "<think>why</think>so"},
    ):
        backend = ChatBackend()
        backend.choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}
        reply, _ = run_call(backend, MESSAGES_BODY, reference=False)
        assert reply["content"] == [
            {"type": "thinking", "thinking": "why", "signature": LOCAL_THINKING_SIGNATURE},
            {"type": "text", "text": "so"},
        ]
