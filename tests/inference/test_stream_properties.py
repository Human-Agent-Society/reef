"""Property tests for Reef's live and recorded streams, including token boundaries and driver errors."""

import asyncio
import json
from itertools import pairwise

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder

from reef.core.errors import INFERENCE_ABORT_ERROR
from reef.core.reasoning import ReasoningStreamSplitter, split_reasoning
from reef.inference.api.streaming import SSERelay, aggregate_sse_text, receipt_sse_events
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
    StreamingToolParser,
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
from reef.inference.dialects import event_bytes, for_conversion

pytestmark = pytest.mark.property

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
def test_chunking_never_reorders_channels_and_disabled_reasoning_preserves_all_tags(parts, pre_opened, data):
    """Tag position alone determines the two channels, independently of chunk boundaries."""
    text = "".join(parts)
    cuts = data.draw(st.lists(st.integers(0, len(text)), max_size=20))
    expected = split_reasoning(text, pre_opened=pre_opened)
    for chunks in (fragments(text, cuts), text):
        passthrough = ReasoningStreamSplitter(enabled=False, force_reasoning=pre_opened)
        assert [piece for chunk in chunks for piece in passthrough.feed(chunk)] == [
            ("text", chunk) for chunk in chunks if chunk
        ]
        assert passthrough.finish() == []
        splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=pre_opened)
        pieces = [piece for chunk in chunks for piece in splitter.feed(chunk)] + splitter.finish()
        reasoning = "".join(value for kind, value in pieces if kind == "thinking")
        answer = "".join(value for kind, value in pieces if kind == "text")
        assert (reasoning.strip(), answer) == expected
        assert pieces == sorted(pieces, key=lambda piece: piece[0] == "text")
        assert splitter.finish() == []
    # A known closing boundary ends reasoning even when the arbitrary tail itself contains unmatched tags.
    envelope = "<think> plan </think>\n" + text
    tagged = ReasoningStreamSplitter(enabled=True, force_reasoning=False)
    envelope_parts = [piece for char in envelope for piece in tagged.feed(char)] + tagged.finish()
    assert "".join(v for k, v in envelope_parts if k == "thinking").strip() == "plan"
    assert "".join(v for k, v in envelope_parts if k == "text") == text.lstrip("\n")


# Fixes: fbb00c824, c11f68b9c, 052bf0904, 98ba64060, 4b30b4aae
@given(
    st.integers(4500, 6000),
    st.sampled_from(["response.completed", "response.incomplete", "error"]),
    st.one_of(st.none(), st.integers(), st.text("abc._", max_size=16)),
    TEXT,
    st.integers(1, 400),
)
@example(5000, "error", None, "hello", 1)
@example(5000, "response.completed", "delta", "a\u0085b\u2028c\u2029d", 7)
def test_unreadable_json_isolated_between_compact_and_normal_events_at_transport_boundaries(
    digits, nested_kind, kind, text, width
):
    """A nested terminal or error never hides later frames or supplies an event name to its neighbors."""
    nested = json.dumps({"type": nested_kind, "message": text})
    number = "7" * digits
    lines = [f'{{"number":{number},', '"nested":', nested, "}"]
    frame = ("data: " + "\ndata: ".join(lines) + "\n\n").encode()
    assert sse_payloads(frame) == ["\n".join(lines)]
    assert not frame_ends_stream(RESPONSES, frame) and sse_failure(frame) is None
    payload = {"type": kind, "content": text}
    later = {"type": "response.output_text.delta", "delta": text}
    before, after = _sse_event(payload), event_bytes(payload)
    for raw in (before, after):
        assert raw.startswith(f"event: {kind}\ndata: ".encode())
        assert list(stored_stream_events(raw)) == [payload]
    wire = before + frame + after + sse_frame(later)
    decoder = SSEFrameDecoder()
    decoded = [event for start in range(0, len(wire), width) for event in decoder.feed(wire[start : start + width])]
    assert decoded == [before, frame, after, sse_frame(later)] and decoder.finish() == b""
    assert list(stored_stream_events(b"".join(decoded))) == [payload, payload, later]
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
def test_relay_commits_only_the_first_terminal_and_captured_streams_reject_extra_frames(path, parts, data):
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
        # A proxy stops here. A captured stream keeps checking every byte, including coalesced late frames.
        trailing = stream_error_frame(path, "late failure")
        assert await relay.feed(trailing)
        assert relay.error is None and relay.terminal == terminal and sink.body == body
        captured = Sink()
        checked = SSERelay(path, captured, stream_rewrites=(), captured_stream=True)
        with pytest.raises(ValueError, match="after its terminal"):
            await checked.feed(body + terminal + b": keepalive\n\n" + trailing)
        assert checked.terminal == terminal and captured.body == body and checked.aggregated_text is None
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
def test_first_failure_survives_a_success_marker_and_failure_after_it_in_any_chunks(path, message, aborted, data):
    """Every dialect retains the error even when a success marker shares its chunk."""
    error = sse_frame({"meta_info": {"finish_reason": "abort"}}) if aborted else stream_error_frame(path, message)
    expected = INFERENCE_ABORT_ERROR if aborted else "the provider reported a stream error"
    assert sse_failure(error) == expected
    assert frame_ends_stream(path, error)
    prefix = sse_frame({"type": "response.created"})
    stream = prefix + error + TERMINALS[path] + stream_error_frame(path, "later")
    split = data.draw(st.integers(0, len(stream)))

    async def run():
        sink = Sink()
        relay = SSERelay(path, sink, stream_rewrites=(), captured_stream=False)
        for chunk in fragments(stream, [split]):
            await relay.feed(chunk)
        assert await relay.finish()
        assert relay.terminal == TERMINALS[path] and sink.body == prefix + error
        assert relay.error == expected
        assert relay.stream_error == (None if aborted else expected)

    asyncio.run(run())


# Fixes: 4cae813ad, bf0cd6cb3
@given(JSON_OBJECT, st.data())
def test_streamed_arguments_reconstruct_the_object_with_one_id_and_no_repeated_prefix(arguments, data):
    """Appending a suffix to any partial pretty-printed call must reconstruct the compact call's exact object."""
    pretty = json.dumps(arguments, ensure_ascii=False, indent=2)
    compact = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    prefix = pretty[: data.draw(st.integers(0, len(pretty)))]
    suffix = remaining_tool_arguments(prefix, compact)
    assert json.loads(prefix + suffix) == arguments
    writer = _OpenAIChunkWriter("chat", model="m", created=0, include_usage=False)
    relay = ChatStreamRelay(writer, ToolDeltas([StreamedToolCall(0, "read", prefix)], visible=False))
    call = tool(0, compact)
    frames = relay.piece("text", "<tool_call>") + relay.reconcile({"tool_calls": [call]})
    deltas = [event["choices"][0]["delta"]["tool_calls"][0] for event in stored_stream_events(b"".join(frames))]
    assert [delta["id"] for delta in deltas if "id" in delta] == [call["id"]]
    assert all(delta["index"] == 0 for delta in deltas)
    assert [delta["function"]["arguments"] for delta in deltas] == [prefix] + ([suffix] if suffix else [])
    with pytest.raises(ValueError):
        remaining_tool_arguments(compact, json.dumps({"different": arguments}))


def tool(index, arguments):
    return {"id": f"c{index}", "type": "function", "function": {"name": "read", "arguments": arguments}}


# Fixes: 11a718919
@given(st.lists(st.tuples(JSON_OBJECT, st.booleans()), min_size=1, max_size=6), TEXT)
def test_conversion_is_idempotent_and_filters_each_choice_by_its_own_finish_reason(cases, text):
    """Filter by call without altering the recorded reply or losing the text and usage of a cut answer."""
    calls = []
    for index, (obj, cut) in enumerate(cases):
        arguments = json.dumps(obj)
        calls.append(tool(index, arguments[:-1] if cut else arguments))
    complete = [call for call, (_, cut) in zip(calls, cases, strict=True) if not cut]
    reasons = ("length", "stop", "tool_calls", "length")
    choices = [
        {"index": i, "message": {"content": text, "tool_calls": calls}, "finish_reason": reason}
        for i, reason in enumerate(reasons)
    ]
    reply = {"choices": choices, "usage": {"completion_tokens": 5}}
    original = json.dumps(reply)
    converted = for_conversion(reply)
    assert for_conversion(converted) == converted
    assert json.dumps(reply) == original and converted["usage"] == reply["usage"]
    for index, (result, reason) in enumerate(zip(converted["choices"], reasons, strict=True)):
        assert result["index"] == index and result["finish_reason"] == reason and result["message"]["content"] == text
        assert result["message"].get("tool_calls", []) == (complete if reason == "length" else calls)


class ToolDeltas(StreamingToolParser):
    def __init__(self, calls, *, visible=True):
        self.calls = calls
        self.visible = visible

    def parse_stream_chunk(self, text):
        return text if self.visible else "", self.calls


# Fixes: 6b9e8957a, 8eb099207
@given(SPACE, SPACE, SPACE, st.lists(st.booleans(), min_size=1, max_size=6), st.integers(1, 4))
def test_filtered_calls_keep_their_wire_ids_and_arguments_and_new_calls_follow_every_announcement(
    leading, trailing, gap, bad, extra
):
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
    original_ids = [call["id"] for call in calls]
    frames += relay.reconcile({"content": "reading" + trailing, "tool_calls": [calls[i] for i in kept]})
    streamed = [
        call
        for event in stored_stream_events(b"".join(frames))
        for call in event["choices"][0]["delta"].get("tool_calls", [])
    ]
    assert [call["index"] for call in streamed] == list(range(len(calls)))
    assert [streamed[i]["id"] for i in kept] == [calls[i]["id"] for i in kept]
    assert len({call["id"] for call in streamed}) == len(calls)
    assert [call["id"] for call in calls[len(bad) :]] == original_ids[len(bad) :]
    assert [streamed[i]["function"] for i in kept] == [calls[i]["function"] for i in kept]
    assert [streamed[i]["function"] for i, broken in enumerate(bad) if broken] == [
        {"name": "write", "arguments": "invalid"}
    ] * sum(bad)
    assert aggregate_sse_text(b"".join(frames).decode()) is None
    deltas = [event["choices"][0]["delta"] for event in stored_stream_events(b"".join(frames))]
    assert "".join(delta.get("content", "") for delta in deltas) == leading + "reading" + trailing + gap


# Fixes: 8eb099207
@given(
    st.lists(st.sampled_from(["invalid", "{bad}", "[]", "null", '{"x":]}']), min_size=1, max_size=5),
    st.lists(JSON_OBJECT, min_size=1, max_size=5),
    st.booleans(),
    st.integers(0, 100),
)
@example(["invalid"], [{}], False, 0)
@example(["{bad}", "invalid"], [{"key": "value"}, {}], True, 2)
def test_broken_calls_do_not_steal_the_ids_or_arguments_of_later_calls_even_with_the_same_name(
    broken, objects, anthropic, start
):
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
    assert [call["name"] if anthropic else call["function"]["name"] for call in sent] == ["read"] * len(sent)
    assert all(
        event.get("index") == i for i, event in enumerate(e for e in events if e.get("type") == "content_block_delta")
    )
    assert [json.loads(value) for value in arguments[len(broken) :]] == objects
    assert len({call["id"] for call in sent}) == len(sent)
    assert arguments == [*broken, *(call["function"]["arguments"] for call in calls)]


# Fixes: 8eb099207, 4cae813ad, bf0cd6cb3
@given(JSON_OBJECT, st.sampled_from(["stop", "tool_calls", "length", "abort"]), st.booleans())
@example({}, "stop", False)
@example({}, "length", True)
def test_a_cut_may_drop_an_announcement_but_never_move_its_id_to_a_different_object(obj, reason, raw):
    """Given the same announced arguments, compare omission, disagreement and an exact completion."""
    complete = json.dumps(obj)

    def announce(value):
        writer = _OpenAIChunkWriter("chat", model="m", created=0, include_usage=False)
        relay = ChatStreamRelay(writer, ToolDeltas([StreamedToolCall(0, "read", value)]))
        events = stored_stream_events(b"".join(relay.piece("text", "hi")))
        sent = [tool for event in events for tool in event["choices"][0]["delta"].get("tool_calls", [])]
        (delta,) = sent
        return relay, delta["id"]

    matching, announced = announce(complete)
    call = tool(0, complete)
    assert matching.reconcile({"content": "hi", "tool_calls": [call]}, finish_reason=reason) == []
    assert call["id"] == announced
    omitted, _ = announce(complete)
    if reason in ("length", "abort"):
        assert omitted.reconcile({"content": "hi"}, finish_reason=reason) == []
    else:
        with pytest.raises(ValueError, match="missing"):
            omitted.reconcile({"content": "hi"}, finish_reason=reason)

    mismatch, _ = announce('{"a":' if raw else complete)
    conflicting = tool(0, '{"b":' if raw else json.dumps({"different": obj}))
    with pytest.raises(ValueError, match="tool-call arguments"):
        mismatch.reconcile({"content": "hi", "tool_calls": [conflicting]}, finish_reason=reason)
    assert conflicting["id"] == "c0"


# Fixes: 6b9e8957a
@given(SPACE, st.text("abc", min_size=1, max_size=20), SPACE, st.booleans())
@example(" ", "A", " ", True)
def test_tool_parser_can_trim_either_side_but_cannot_change_an_emitted_character(
    leading, word, trailing, keep_leading
):
    """Only the tool is still due when the final parse removes outer whitespace from either side."""
    relay = ChatStreamRelay(_OpenAIChunkWriter("chat", model="m", created=0, include_usage=False), None)
    visible = relay.piece("text", leading + word + trailing)
    assert aggregate_sse_text(b"".join(visible).decode()) == leading + word + trailing
    final = leading + word if keep_leading else word + trailing
    frames = relay.reconcile({"content": final, "tool_calls": [tool(0, "{}")]})
    (event,) = stored_stream_events(b"".join(frames))
    delta = event["choices"][0]["delta"]
    assert not delta.get("content")
    assert delta["tool_calls"] == [{"index": 0, **tool(0, "{}")}]
    invalid = ChatStreamRelay(_OpenAIChunkWriter("chat", model="m", created=0, include_usage=False), None)
    invalid.piece("text", leading + word + trailing)
    with pytest.raises(ValueError, match="streamed text differs"):
        invalid.reconcile({"content": final.replace(word, "!" + word[1:]), "tool_calls": [tool(0, "{}")]})


# Fixes: 8eb099207, 4cae813ad
@given(st.lists(JSON_OBJECT, min_size=1, max_size=4), st.booleans(), st.data())
@example([{}], False, None)
@example([{}], True, None)
def test_only_whole_matches_keep_their_announced_wire_ids_when_each_follows_a_matching_prefix(
    objects, anthropic, data
):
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
    events = list(stored_stream_events(b"".join(relay.piece("text", "<tool_call>"))))
    if anthropic:
        starts = [
            (event["index"], event["content_block"]["id"])
            for event in events
            if event["type"] == "content_block_start"
        ]
    else:
        starts = [
            (call["index"], call["id"]) for event in events for call in event["choices"][0]["delta"]["tool_calls"]
        ]
    assert [index for index, _ in starts] == list(range(len(emitted)))
    assert len({identifier for _, identifier in starts}) == len(emitted)
    assert relay.reconcile({"tool_calls": calls}) == []
    assert [call["id"] for call in calls] == [identifier for index, identifier in starts if index % 2]
