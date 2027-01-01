"""Property tests for Reef's live and recorded streams, including token boundaries and driver errors."""

import asyncio
import json
from itertools import pairwise

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.errors import INFERENCE_ABORT_ERROR
from reef.core.reasoning import ReasoningStreamSplitter, split_reasoning
from reef.inference.api.streaming import SSERelay, aggregate_sse_text, receipt_sse_events
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
    _AnthropicEventWriter,
    _OpenAIChunkWriter,
    _sse_event,
    frame_ends_stream,
    remaining_tool_arguments,
    sse_failure,
    sse_frame,
    sse_payloads,
    stored_stream_events,
    stream_error_frame,
)
from reef.inference.dialects import event_bytes, for_litellm

pytestmark = pytest.mark.unit

CHAT, MESSAGES, RESPONSES = "/v1/chat/completions", "/v1/messages", "/v1/responses"
TERMINALS = {
    CHAT: b"data: [DONE]\n\n",
    MESSAGES: sse_frame({"type": "message_stop"}, event="message_stop"),
    RESPONSES: sse_frame({"type": "response.completed"}, event="response.completed"),
}
TEXT = st.text(max_size=30)
JSON_OBJECT = st.dictionaries(TEXT, st.one_of(TEXT, st.lists(st.integers(), max_size=3)), max_size=5)
SPACE = st.text(" \n\r\t", max_size=5)


def fragments(value, cuts):
    """Split bytes or text even in the middle of an escape, a think tag, or a UTF-8 character."""
    points = [0, *sorted(cuts), len(value)]
    return [value[start:end] for start, end in pairwise(points)]


# Fixes: bf0cd6cb3, 446907774, 9edb16793
@given(
    st.lists(st.one_of(st.sampled_from(["<think>", "</think>", "<tool_call>", "<th", "\n", " "]), TEXT), max_size=12),
    st.booleans(),
    st.data(),
)
def test_reasoning_stream_agrees_with_the_buffered_parse(parts, pre_opened, data):
    """Tag position alone determines the two channels, independently of chunk boundaries."""
    text = "".join(parts)
    cuts = data.draw(st.lists(st.integers(0, len(text)), max_size=20))
    expected = split_reasoning(text, pre_opened=pre_opened)
    for chunks in (fragments(text, cuts), text):
        splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=pre_opened)
        pieces = [piece for chunk in chunks for piece in splitter.feed(chunk)] + splitter.finish()
        reasoning = "".join(value for kind, value in pieces if kind == "thinking")
        answer = "".join(value for kind, value in pieces if kind == "text")
        assert (reasoning.strip(), answer) == expected


# Fixes: fbb00c824
@example(None, "hello")
@example("delta", "a\u0085b\u2028c\u2029d")
@given(st.one_of(st.none(), st.integers(), st.text("abc._", max_size=16)), TEXT)
def test_event_name_survives_both_json_encodings(kind, text):
    """The compact and normal event writers preserve the event line even for a null type."""
    payload = {"type": kind, "content": text}
    for writer in (_sse_event, event_bytes):
        frame = writer(payload)
        assert frame.startswith(f"event: {kind}\ndata: ".encode())
        assert list(stored_stream_events(frame)) == [payload]


# Fixes: c11f68b9c, 052bf0904, 98ba64060, 4b30b4aae
@given(st.integers(4500, 6000), st.sampled_from(["response.completed", "response.incomplete", "error"]), TEXT)
def test_one_unreadable_json_value_cannot_promote_a_nested_event(digits, kind, text):
    """A nested terminal or error inside one value never ends a stream or hides later frames."""
    nested = json.dumps({"type": kind, "message": text})
    number = "7" * digits
    lines = [f'{{"number":{number},', '"nested":', nested, "}"]
    frame = ("data: " + "\ndata: ".join(lines) + "\n\n").encode()
    assert sse_payloads(frame) == ["\n".join(lines)]
    assert not frame_ends_stream(RESPONSES, frame)
    assert sse_failure(frame) is None
    later = {"type": "response.output_text.delta", "delta": text}
    stored = list(stored_stream_events(frame + sse_frame(later)))
    assert stored[-1] == later and all(event.get("type") != kind for event in stored)
    # A sender omitting an empty line really did send two values.
    separate = f'data: {{"number":{number}}}\ndata: {nested}\n\n'.encode()
    assert frame_ends_stream(RESPONSES, separate)


class Sink:
    def __init__(self):
        self.body = bytearray()

    async def write(self, chunk):
        self.body.extend(chunk)


# Fixes: 4b30b4aae
@settings(deadline=None)
@given(st.sampled_from(tuple(TERMINALS)), st.lists(TEXT, min_size=1, max_size=5), st.data())
def test_relay_keeps_the_terminal_for_one_receipt_at_every_transport_split(path, parts, data):
    """Live and stored text agree and only the final event is held back for a receipt."""
    frames = []
    for part in parts:
        event = {
            CHAT: {"choices": [{"index": 0, "delta": {"content": part}}]},
            MESSAGES: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": part}},
            RESPONSES: {"type": "response.output_text.delta", "delta": part},
        }[path]
        frames.append(sse_frame(event))
    body = b"".join(frames)
    assert all(not frame_ends_stream(path, frame) for frame in frames)
    terminal = TERMINALS[path]
    cuts = data.draw(st.lists(st.integers(0, len(body + terminal)), max_size=12))

    async def run():
        sink = Sink()
        relay = SSERelay(path, sink, stream_rewrites=(), captured_stream=False)
        for chunk in fragments(body + terminal, cuts):
            await relay.feed(chunk)
        assert await relay.finish()
        assert relay.terminal == terminal and sink.body == body
        assert relay.error is None
        assert relay.aggregated_text == aggregate_sse_text(body.decode()) == "".join(parts)
        closing = receipt_sse_events(path, relay.chat_identity, relay.terminal, "record-1")
        assert frame_ends_stream(path, closing[-1])
        assert [event["reef"] for event in stored_stream_events(b"".join(closing)) if "reef" in event] == [
            {"agent_record_id": "record-1"}
        ]

    asyncio.run(run())


# Fixes: 6389fb337, 0d1e3131b, 4b30b4aae
@settings(deadline=None)
@given(st.sampled_from(tuple(TERMINALS)), TEXT, st.booleans(), st.data())
def test_stream_error_or_abort_cannot_be_hidden_by_a_later_terminal(path, message, aborted, data):
    """Every dialect retains the error even when a success marker shares its chunk."""
    error = sse_frame({"meta_info": {"finish_reason": "abort"}}) if aborted else stream_error_frame(path, message)
    expected = INFERENCE_ABORT_ERROR if aborted else "the provider reported a stream error"
    assert sse_failure(error) == expected
    assert frame_ends_stream(path, error)
    stream = error + TERMINALS[path]
    split = data.draw(st.integers(0, len(stream)))

    async def run():
        relay = SSERelay(path, Sink(), stream_rewrites=(), captured_stream=False)
        await relay.feed(stream[:split])
        await relay.feed(stream[split:])
        assert await relay.finish()
        assert relay.error == expected
        assert relay.stream_error == (None if aborted else expected)

    asyncio.run(run())


# Fixes: 4cae813ad, bf0cd6cb3
@given(JSON_OBJECT, st.data())
def test_tool_argument_completion_preserves_string_whitespace_and_escapes(arguments, data):
    """Appending a suffix to any partial pretty-printed call must reconstruct the compact call's exact object."""
    pretty = json.dumps(arguments, ensure_ascii=False, indent=2)
    compact = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    prefix = pretty[: data.draw(st.integers(0, len(pretty)))]
    assert json.loads(prefix + remaining_tool_arguments(prefix, compact)) == arguments
    with pytest.raises(ValueError):
        remaining_tool_arguments(compact, json.dumps({"different": arguments}))


def tool(index, arguments):
    return {"id": f"c{index}", "type": "function", "function": {"name": "read", "arguments": arguments}}


# Fixes: 11a718919
@given(st.lists(st.tuples(JSON_OBJECT, st.booleans()), min_size=1, max_size=6), TEXT)
def test_conversion_discards_only_incomplete_calls_and_only_for_length(cases, text):
    """Filter by call without altering the recorded reply or losing the text and usage of a cut answer."""
    calls = []
    for index, (obj, cut) in enumerate(cases):
        arguments = json.dumps(obj)
        calls.append(tool(index, arguments[:-1] if cut else arguments))
    complete = [call for call, (_, cut) in zip(calls, cases, strict=True) if not cut]
    for reason in ("length", "stop", "tool_calls"):
        choice = {"message": {"content": text, "tool_calls": calls}, "finish_reason": reason}
        reply = {"choices": [choice], "usage": {"completion_tokens": 5}}
        original = json.dumps(reply)
        converted = for_litellm(reply)
        assert json.dumps(reply) == original
        assert converted["usage"] == reply["usage"]
        result = converted["choices"][0]
        assert result["finish_reason"] == reason and result["message"]["content"] == text
        assert result["message"].get("tool_calls", []) == (complete if reason == "length" else calls)


class ToolDeltas:
    def __init__(self, calls, *, visible=True):
        self.calls = calls
        self.visible = visible

    def parse_stream_chunk(self, text):
        return text if self.visible else "", self.calls


# Fixes: 6b9e8957a, 8eb099207
@given(SPACE, SPACE, SPACE, st.lists(st.booleans(), min_size=1, max_size=6), st.integers(1, 4))
def test_reconciliation_skips_bad_calls_and_preserves_the_ids_of_the_good_ones(leading, trailing, gap, bad, extra):
    """A malformed write must not consume a following read ID, even with extra whitespace between calls."""
    calls = [tool(i, json.dumps({"position": i})) for i in range(len(bad) + extra)]
    deltas = [
        StreamedToolCall(i, "write" if broken else "read", "invalid" if broken else calls[i]["function"]["arguments"])
        for i, broken in enumerate(bad)
    ]
    writer = _OpenAIChunkWriter("chat", model="m", created=0, include_usage=False)
    relay = ChatStreamRelay(writer, ToolDeltas(deltas))
    frames = relay.piece("text", leading + "reading" + trailing + gap)
    sent = [i for i, broken in enumerate(bad) if not broken]
    kept = sent + list(range(len(bad), len(calls)))
    frames += relay.reconcile({"content": "reading" + trailing, "tool_calls": [calls[i] for i in kept]})
    streamed = [
        call
        for event in stored_stream_events(b"".join(frames))
        for call in event["choices"][0]["delta"].get("tool_calls", [])
    ]
    assert [call["index"] for call in streamed] == list(range(len(calls)))
    assert [streamed[i]["id"] for i in kept] == [calls[i]["id"] for i in kept]
    assert len({call["id"] for call in streamed}) == len(calls)


# Fixes: 8eb099207
@given(
    st.lists(st.sampled_from(["invalid", "{bad}", "[]", "null", '{"x":]}']), min_size=1, max_size=5),
    st.lists(JSON_OBJECT, min_size=1, max_size=5),
    st.booleans(),
    st.integers(0, 100),
)
@example(["invalid"], [{}], False, 0)
@example(["{bad}", "invalid"], [{"key": "value"}, {}], True, 2)
def test_malformed_call_and_later_unsent_call_can_share_a_tool_name(broken, objects, anthropic, start):
    """The completed parse drops the broken reads. Each subsequent read needs its own announcement."""
    deltas = [StreamedToolCall(start + i, "read", value) for i, value in enumerate(broken)]
    writer = (
        _AnthropicEventWriter("msg", model="m", input_tokens=1)
        if anthropic
        else _OpenAIChunkWriter("chat", model="m", created=0, include_usage=False)
    )
    relay = ChatStreamRelay(writer, ToolDeltas(deltas, visible=False))
    announced = relay.piece("text", "<tool_call>")
    calls = [tool(i, json.dumps(obj)) for i, obj in enumerate(objects)]
    ids = [call["id"] for call in calls]
    closing = relay.reconcile({"content": "", "tool_calls": calls})
    assert closing and [call["id"] for call in calls] == ids
    events = list(stored_stream_events(b"".join([*announced, *closing])))
    if anthropic:
        starts = [event for event in events if event["type"] == "content_block_start"]
        assert [event["index"] for event in starts] == list(range(len(broken) + len(objects)))
        sent = [event["content_block"] for event in starts]
        arguments = [event["delta"]["partial_json"] for event in events if event["type"] == "content_block_delta"]
    else:
        sent = [event["choices"][0]["delta"]["tool_calls"][0] for event in events]
        assert [call["index"] for call in sent] == list(range(start, start + len(broken) + len(objects)))
        arguments = [call["function"]["arguments"] for call in sent]
    assert [call["id"] for call in sent[len(broken) :]] == ids
    assert len({call["id"] for call in sent}) == len(sent)
    assert arguments == [*broken, *(call["function"]["arguments"] for call in calls)]


# Fixes: 8eb099207, 4cae813ad
@given(JSON_OBJECT, st.sampled_from(["stop", "length", "abort"]), st.booleans())
@example({}, "stop", False)
@example({}, "length", True)
def test_conflicting_objects_and_divergent_raw_arguments_never_reassign_a_streamed_id(obj, reason, raw):
    """A valid object cannot disappear into a different read. Raw fragments require a prefix match."""
    sent = '{"a":' if raw else json.dumps(obj)
    final = '{"b":' if raw else json.dumps({"different": obj})
    writer = _OpenAIChunkWriter("chat", model="m", created=0, include_usage=False)
    relay = ChatStreamRelay(writer, ToolDeltas([StreamedToolCall(0, "read", sent)], visible=False))
    relay.piece("text", "<tool_call>")
    call = tool(0, final)
    with pytest.raises(ValueError, match="tool-call arguments"):
        relay.reconcile({"content": "", "tool_calls": [call]}, finish_reason=reason)
    assert call["id"] == "c0"


# Fixes: 8eb099207, bf0cd6cb3
@given(JSON_OBJECT, st.sampled_from(["length", "abort", "stop", "tool_calls"]))
def test_announced_complete_arguments_require_a_matching_call_unless_cut(arguments, reason):
    """Only an interrupted generation may omit a streamed object from its final parse."""
    writer = _OpenAIChunkWriter("chat", model="m", created=0, include_usage=False)
    relay = ChatStreamRelay(writer, ToolDeltas([StreamedToolCall(0, "read", json.dumps(arguments))]))
    relay.piece("text", "hi")
    if reason in ("length", "abort"):
        assert relay.reconcile({"content": "hi"}, finish_reason=reason) == []
    else:
        with pytest.raises(ValueError, match="missing"):
            relay.reconcile({"content": "hi"}, finish_reason=reason)


# Fixes: 6b9e8957a
@given(SPACE, st.text("abc", min_size=1, max_size=20), SPACE, st.booleans())
@example(" ", "A", " ", True)
def test_tool_parser_can_trim_one_side_without_repeating_the_text(leading, word, trailing, keep_leading):
    """Only the tool is still due when the final parse removes outer whitespace from either side."""
    relay = ChatStreamRelay(_OpenAIChunkWriter("chat", model="m", created=0, include_usage=False), None)
    relay.piece("text", leading + word + trailing)
    final = leading + word if keep_leading else word + trailing
    frames = relay.reconcile({"content": final, "tool_calls": [tool(0, "{}")]})
    (event,) = stored_stream_events(b"".join(frames))
    delta = event["choices"][0]["delta"]
    assert not delta.get("content")
    assert delta["tool_calls"][0]["id"] == "c0"


# Fixes: 8eb099207, 4cae813ad
@given(st.lists(JSON_OBJECT, min_size=1, max_size=4), st.booleans(), st.data())
@example([{}], False, None)
@example([{}], True, None)
def test_unfinished_prefix_cannot_take_the_identity_of_a_later_whole_call(objects, anthropic, data):
    """Each whole object must survive a normal finish, even after a compatible unfinished call of its name."""
    emitted = []
    calls = []
    for i, obj in enumerate(objects):
        arguments = json.dumps(obj)
        split = 1 if data is None else data.draw(st.integers(0, len(arguments) - 1))
        emitted.extend(
            [
                StreamedToolCall(2 * i, "read", arguments[:split]),
                StreamedToolCall(2 * i + 1, "read", arguments),
            ]
        )
        calls.append(tool(i, arguments))
    writer = (
        _AnthropicEventWriter("chat", model="m", input_tokens=1)
        if anthropic
        else _OpenAIChunkWriter("chat", model="m", created=0, include_usage=False)
    )
    relay = ChatStreamRelay(writer, ToolDeltas(emitted, visible=False))
    relay.piece("text", "<tool_call>")
    assert relay.reconcile({"tool_calls": calls}) == []
    assert [call["id"] for call in calls] == [relay._tools.ids[2 * i + 1] for i in range(len(objects))]
