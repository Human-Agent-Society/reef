"""Shared streaming protocol contracts for native chat handlers."""

import json
from itertools import combinations, product

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder, StreamFold, frame_data, stream_events

from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
    StreamingToolParser,
    _AnthropicEventWriter,
    _OpenAIChunkWriter,
    _sse_event,
    frame_ends_stream,
    sse_failure,
    sse_frame,
    sse_payloads,
    stream_error_frame,
)
from reef.inference.dialects import event_bytes
from tests.support.json_reads import count_json_reads


@pytest.mark.property
def test_an_anthropic_stream_writer_refuses_a_negative_input_count() -> None:
    for exponent in range(16):
        count = 2**exponent
        with pytest.raises(ValueError, match="input token count"):
            _AnthropicEventWriter("message", model="model", input_tokens=-count)
        writer = _AnthropicEventWriter("message", model="model", input_tokens=count - 1)
        payload = json.loads(writer.start()[0].split(b"data: ")[1])
        assert payload["message"]["usage"]["input_tokens"] == count - 1


@pytest.mark.parametrize(
    "index,name,arguments", [(-1, None, "{}"), (0.5, None, "{}"), (True, None, "{}"), (0, None, {}), (0, "", "{}")]
)
def test_a_streamed_tool_delta_requires_a_valid_position_name_and_string_fragment(index, name, arguments):
    with pytest.raises(ValueError):
        StreamedToolCall(index, name, arguments)


@pytest.mark.property
def test_reasoning_reconciliation_appends_only_the_unseen_suffix() -> None:
    text = "first 🐚 second"
    for end in range(1, len(text) + 1):
        for valid in (False, True):
            relay = ChatStreamRelay(_AnthropicEventWriter("message", model="model", input_tokens=1), None)
            assert relay.piece("thinking", text[:end])
            emitted = len(text[:end].rstrip())
            if valid:
                frames = relay.reconcile({"reasoning_content": text})
                deltas = (json.loads(frame.split(b"data: ")[1]).get("delta", {}) for frame in frames)
                assert "".join(delta.get("thinking", "") for delta in deltas) == text[emitted:]
            else:
                changed = text[: emitted - 1] + "!" + text[emitted:]
                with pytest.raises(ValueError, match="streamed reasoning differs"):
                    relay.reconcile({"reasoning_content": changed})


@pytest.mark.property
@pytest.mark.parametrize("call_count", [0, 1, 2])
def test_only_tool_calls_allow_outer_whitespace_to_differ_from_the_completed_text(call_count: int) -> None:
    text = "Let me check."
    for end in range(1, len(text) + 1):
        for space in ("", " ", "\t", "\n\n", "\n\n\n"):
            # A parser can strip the outer whitespace of text preceding calls. It cannot
            # strip extra words or whitespace inside the answer.
            for streamed, completed, valid, suffix in (
                (space + text[:end], text, bool(call_count or not space), text[end:]),
                (text + space, text, bool(call_count or not space), ""),
                (text + space + "extra", text, False, ""),
                (text[:end] + "!" + text[end:], text, False, ""),
            ):
                relay = ChatStreamRelay(
                    _OpenAIChunkWriter("chat", model="model", created=0, include_usage=False), None
                )
                assert relay.piece("text", streamed)
                calls = [
                    {"id": f"call-{i}", "type": "function", "function": {"name": "read", "arguments": "{}"}}
                    for i in range(call_count)
                ]
                message = {"content": completed, "tool_calls": calls}
                if not valid:
                    with pytest.raises(ValueError, match="streamed text differs"):
                        relay.reconcile(message)
                    continue
                deltas = [
                    json.loads(frame.removeprefix(b"data: "))["choices"][0]["delta"]
                    for frame in relay.reconcile(message)
                ]
                assert "".join(delta.get("content", "") for delta in deltas) == suffix
                assert [call for delta in deltas for call in delta.get("tool_calls", [])] == [
                    {"index": i, **call} for i, call in enumerate(calls)
                ]


@pytest.mark.property
@pytest.mark.parametrize(
    ("path", "event_type", "error_type"),
    [
        ("/v1/messages", "error", "api_error"),
        ("/v1/chat/completions", None, "server_error"),
    ],
)
def test_stream_error_frame_is_detected_by_sse_failure(path: str, event_type: str | None, error_type: str) -> None:
    frame = stream_error_frame(path, "engine failed")
    lines = frame.decode().strip().splitlines()
    if event_type is None:
        assert len(lines) == 1
        payload = json.loads(lines[0].removeprefix("data: "))
        assert payload == {"error": {"type": error_type, "message": "engine failed"}}
    else:
        assert lines[0] == f"event: {event_type}"
        payload = json.loads(lines[1].removeprefix("data: "))
        assert payload == {"type": "error", "error": {"type": error_type, "message": "engine failed"}}
    assert sse_failure(frame) == "the provider reported a stream error"
    for cut in range(len(frame) + 1):
        decoder = SSEFrameDecoder()
        (event,) = decoder.feed(frame[:cut]) + decoder.feed(frame[cut:])
        assert json.loads(frame_data(event)) == payload
        assert sse_failure(event) == "the provider reported a stream error"


@pytest.mark.property
def test_a_frame_that_json_cannot_read_ends_a_stream_only_with_an_event_of_its_own() -> None:
    number = "1" * 5000
    for path, event in (("/v1/responses", "response.completed"), ("/v1/messages", "message_stop")):
        terminal = json.dumps({"type": event})
        # Every split between the oversized JSON value and its sibling must preserve the event boundary.
        for separator in ("\n", "\r\n"):
            nested = f'{{"n": {number},\n"a":\n{terminal}\n}}'
            standalone = [f'{{"n": {number}}}', terminal]
            for data, expected in ((nested, [nested]), ("\n".join(standalone), standalone)):
                wire = (separator.join("data: " + line for line in data.splitlines()) + 2 * separator).encode()
                start = wire.index(terminal.encode())
                for cut in range(start - len(separator) - 6, start + len(terminal) + 1):
                    decoder = SSEFrameDecoder()
                    (frame,) = decoder.feed(wire[:cut]) + decoder.feed(wire[cut:])
                    assert sse_payloads(frame) == expected
                    assert frame_ends_stream(path, frame) is (len(expected) == 2)
    terminal = '{"type": "response.completed"}'
    # Data nested too deep to read is one payload, and no failure.
    deep = ("data: " + "[" * 100000 + f"\ndata: {terminal}\n\n").encode()
    assert sse_payloads(deep) == ["[" * 100000 + f"\n{terminal}"]
    assert not frame_ends_stream("/v1/responses", deep)
    assert sse_failure(deep) is None and sse_failure(f'data: {{"n": {number}}}\n\n'.encode()) is None


@pytest.mark.integration
def test_sse_relay_parses_each_frame_json_once(monkeypatch) -> None:
    import asyncio

    import reef.inference.api.streaming as streaming_module

    class StubResponse:
        def __init__(self) -> None:
            self.written: list[bytes] = []

        async def write(self, data: bytes) -> None:
            self.written.append(data)

    read = count_json_reads(monkeypatch)
    chunk = (
        b'data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"m",'
        b'"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
        b'data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"m",'
        b'"choices":[{"index":0,"delta":{"content":"!"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    async def run():
        for cut in range(len(chunk)):
            response = StubResponse()
            relay = streaming_module.SSERelay(
                "/v1/chat/completions", response, stream_rewrites=(), captured_stream=False
            )
            read.clear()
            assert not await relay.feed(chunk[:cut])
            assert await relay.feed(chunk[cut:])
            assert len(read) == 2
            assert relay.terminal == b"data: [DONE]\n\n"
            assert b"".join(response.written) + relay.terminal == chunk

    asyncio.run(run())


@pytest.mark.property
@pytest.mark.parametrize(
    ("event", "compact", "expected"),
    [
        (None, False, b'data: {"a": [1, "\xc3\xa9"], "b": null}\n\n'),
        (None, True, b'data: {"a":[1,"\xc3\xa9"],"b":null}\n\n'),
        ("delta", False, b'event: delta\ndata: {"a": [1, "\xc3\xa9"], "b": null}\n\n'),
        ("delta", True, b'event: delta\ndata: {"a":[1,"\xc3\xa9"],"b":null}\n\n'),
    ],
)
def test_sse_frame_writes_one_data_line_in_the_form_that_its_caller_asks_for(
    event: str | None, compact: bool, expected: bytes
) -> None:
    payload = {"a": [1, "é"], "b": None}
    frame = sse_frame(payload, event=event, compact=compact)
    assert frame == expected
    for cut in range(len(frame) + 1):
        decoder = SSEFrameDecoder()
        (decoded,) = decoder.feed(frame[:cut]) + decoder.feed(frame[cut:])
        assert json.loads(frame_data(decoded)) == payload
        assert decoder.finish() == b""


@pytest.mark.property
@pytest.mark.parametrize(
    ("writer", "expected"),
    [
        (_sse_event, b'event: None\ndata: {"type": null}\n\n'),
        (event_bytes, b'event: None\ndata: {"type":null}\n\n'),
    ],
)
def test_a_frame_named_by_its_type_keeps_its_event_line_when_the_type_is_null(writer, expected: bytes) -> None:
    # Both writers format the type as text, as they did before ``sse_frame``: no frame loses its event line.
    assert writer({"type": None}) == expected
    for kind in (None, "", "delta", "message_stop"):
        frame = writer({"type": kind})
        assert frame.splitlines()[0] == f"event: {kind}".encode()
        assert json.loads(frame.split(b"data: ")[1]) == {"type": kind}


class FixedToolParser(StreamingToolParser):
    """Supply a fixed list of streamed tool calls for one chunk."""

    def __init__(self, calls: list[StreamedToolCall]) -> None:
        self.calls = calls

    def parse_stream_chunk(self, text: str) -> tuple[str, list[StreamedToolCall]]:
        calls, self.calls = self.calls, []
        return "", calls


def openai_relay(*calls: StreamedToolCall) -> ChatStreamRelay:
    writer = _OpenAIChunkWriter("chat", model="model", created=0, include_usage=False)
    return ChatStreamRelay(writer, FixedToolParser(list(calls)))


def tool_deltas(frames: list[bytes]) -> list[dict]:
    return [
        call
        for frame in frames
        for call in json.loads(frame.removeprefix(b"data: "))["choices"][0]["delta"]["tool_calls"]
    ]


@pytest.mark.property
@pytest.mark.parametrize("finish_reason", ["length", "abort", "stop", "tool_calls"])
def test_only_a_cut_reply_may_omit_a_streamed_call_with_valid_json(finish_reason: str) -> None:
    complete = '{"path":"a","nested":{"line":4}}'
    for end in range(1, len(complete) + 1):
        relay = openai_relay(StreamedToolCall(0, "write_file", complete[:end]))
        assert relay.piece("text", "<tool_call>")
        message = {"content": None}
        if end < len(complete) or finish_reason in ("length", "abort"):
            assert relay.reconcile(message, finish_reason=finish_reason) == []
            assert "tool_calls" not in message
        else:
            with pytest.raises(ValueError, match="missing from the completed response"):
                relay.reconcile(message, finish_reason=finish_reason)


@pytest.mark.property
@pytest.mark.parametrize("streamed", [0, 1, 2])
@given(st.lists(st.text(max_size=24), max_size=4), st.integers(1, 64))
@example([], 1)
def test_calls_after_a_broken_one_keep_distinct_wire_ids_and_indices(
    streamed: int, extra: list[str], width: int
) -> None:
    # SGLang can skip broken JSON in the completed parse after streaming it.
    broken = '{"path": "a.py", "content": "print(s.replace(\'"\', \'&quot;\'))"}'
    functions = [{"name": "bash", "arguments": '{"command": "ls"}'}, {"name": "read", "arguments": '{"path": "a.py"}'}]
    functions.extend({"name": "read", "arguments": json.dumps({"path": path}, ensure_ascii=False)} for path in extra)
    valid = [StreamedToolCall(i, f["name"], f["arguments"]) for i, f in enumerate(functions, 1)]
    relay = openai_relay(StreamedToolCall(0, "write_file", broken), *valid[:streamed])
    calls = [{"id": f"call-{i}", "type": "function", "function": f} for i, f in enumerate(functions, 1)]
    frames = relay.piece("text", "<tool_call>")
    assert len(tool_deltas(frames)) == streamed + 1
    frames.extend(relay.reconcile({"content": None, "tool_calls": calls}))
    sent = tool_deltas(frames)
    assert len({call["id"] for call in sent}) == 1 + len(functions)
    assert sent[0]["index"] == 0 and sent[0]["function"]["arguments"] == broken
    assert sent[1:] == [{"index": i, **call} for i, call in enumerate(calls, 1)]
    wire = b"".join(frames)
    fold = StreamFold()
    for event in stream_events(wire[i : i + width] for i in range(0, len(wire), width)):
        fold.add(event)
    assert fold.response is not None
    received = fold.response["choices"][0]["message"]["tool_calls"]
    assert received[0]["function"] == {"name": "write_file", "arguments": broken}
    assert received[1:] == calls


@pytest.mark.property
def test_two_calls_of_one_tool_match_in_order_for_every_prefix_of_the_first() -> None:
    first, second = json.dumps({"path": 'a file "é"'}, ensure_ascii=False), '{"path": "b"}'
    for cut, other in product(range(len(first) + 1), range(len(second) + 1)):
        relay = openai_relay(StreamedToolCall(0, "read", first[:cut]), StreamedToolCall(1, "read", second[:other]))
        frames = relay.piece("text", "<tool_call>")
        sent = tool_deltas(frames)
        calls = [
            {"id": "unset", "type": "function", "function": {"name": "read", "arguments": arguments}}
            for arguments in (first, second)
        ]
        rest = relay.reconcile({"content": None, "tool_calls": calls})
        assert [call["id"] for call in calls] == [delta["id"] for delta in sent]
        assert len({call["id"] for call in calls}) == 2
        assert [delta["index"] for delta in sent] == [0, 1]
        assert [delta["function"]["arguments"] for delta in sent] == [first[:cut], second[:other]]
        assert tool_deltas(rest) == [
            {"index": i, "function": {"arguments": suffix}}
            for i, suffix in enumerate((first[cut:], second[other:]))
            if suffix
        ]
        fold = StreamFold()
        for event in stream_events(frames + rest):
            fold.add(event)
        assert fold.response is not None and fold.response["choices"][0]["message"]["tool_calls"] == calls


@pytest.mark.property
@given(
    plan=st.lists(st.text(min_size=1, max_size=30), min_size=1, max_size=6),
    after=st.sampled_from(["text", "tool_use", "finish"]),
    width=st.integers(1, 128),
)
@example(plan=["plan"], after="text", width=1)
@example(plan=["plan"], after="tool_use", width=2)
@example(plan=["plan"], after="finish", width=3)
def test_thinking_has_one_signature_before_close_and_folds_back_to_the_original_plan(plan, after, width):
    writer = _AnthropicEventWriter("msg-1", model="model", input_tokens=1)
    frames = writer.start()
    for piece in plan:
        frames.extend(writer.thinking(piece))
    if after == "text":
        frames.extend(writer.text("answer"))
    elif after == "tool_use":
        frames.extend(writer.tool_call(0, "call-1", "bash", "{", announced=True))
        frames.extend(writer.tool_call(0, "call-1", "bash", "}", announced=False))
    frames.extend(writer.finish({"stop_reason": "end_turn", "stop_sequence": None}, output_tokens=2))
    wire = b"".join(frames)
    events = list(stream_events(wire[i : i + width] for i in range(0, len(wire), width)))
    first = [event for event in events if event.get("index") == 0]
    assert first[0]["type"] == "content_block_start" and first[0]["content_block"]["signature"] == ""
    assert first[-1]["type"] == "content_block_stop"
    assert all(event["type"] == "content_block_delta" for event in first[1:-1])
    assert [event["delta"] for event in first[1:-1]] == [
        *({"type": "thinking_delta", "thinking": piece} for piece in plan),
        {"type": "signature_delta", "signature": LOCAL_THINKING_SIGNATURE},
    ]
    fold = StreamFold()
    for event in events:
        fold.add(event)
    assert events[-1]["type"] == "message_stop" and fold.response is not None
    thinking, *remaining = fold.response["content"]
    assert thinking == {"type": "thinking", "thinking": "".join(plan), "signature": LOCAL_THINKING_SIGNATURE}
    assert [item["type"] for item in remaining] == ([] if after == "finish" else [after])
    if after == "tool_use":
        assert remaining[0]["input"] == {} and remaining[0]["id"] == "call-1"
    elif after == "text":
        assert remaining[0]["text"] == "answer"


# Fixes: 8eb099207, 4cae813ad
@pytest.mark.property
def test_finished_tool_sequences_follow_the_ordered_prefix_model() -> None:
    """Check every pair of lists through length three over this alphabet, including duplicate calls.

    Enumerate subsequences, keeping every complete object. Among the longest legal prefixes, the
    earliest matching announcements retain their IDs. A suffix of new calls follows those matches.
    """
    complete = (("read", "{}"), ("read", '{"x":1}'), ("write", "{}"))
    alphabet = (*complete, ("read", "invalid"), ("write", "invalid"), ("read", "{"), ("write", "{"))
    streams = [calls for size in range(4) for calls in product(alphabet, repeat=size)]
    completions = [calls for size in range(4) for calls in product(complete, repeat=size)]
    for stream, final in product(streams, completions):
        deltas = [StreamedToolCall(i, name, args) for i, (name, args) in enumerate(stream)]
        relay = openai_relay(*deltas)
        sent = tool_deltas(relay.piece("text", "<tool_call>"))
        assert [(delta["index"], delta["function"]["name"], delta["function"]["arguments"]) for delta in sent] == [
            (i, *call) for i, call in enumerate(stream)
        ]
        required = {i for i, call in enumerate(stream) if call in complete}
        kept = next(
            (
                candidate
                for length in range(min(len(stream), len(final)), len(required) - 1, -1)
                for candidate in combinations(range(len(stream)), length)
                if required.issubset(candidate)
                and all(
                    stream[i][0] == final[j][0] and final[j][1].startswith(stream[i][1])
                    for j, i in enumerate(candidate)
                )
            ),
            None,
        )
        calls = [
            {"id": f"new-{i}", "type": "function", "function": {"name": name, "arguments": args}}
            for i, (name, args) in enumerate(final)
        ]
        if kept is None:
            with pytest.raises(ValueError):
                relay.reconcile({"tool_calls": calls})
            continue
        # A matched fragment continues at its original wire index. New calls follow
        # every announcement, including those discarded by the complete parse.
        tails = [
            {"index": i, "function": {"arguments": final[j][1][len(stream[i][1]) :]}}
            for j, i in enumerate(kept)
            if i not in required
        ]
        fresh = [{"index": i, **call} for i, call in enumerate(calls[len(kept) :], start=len(stream))]
        expected = [sent[i]["id"] for i in kept] + [call["id"] for call in fresh]
        frames = relay.reconcile({"tool_calls": calls})
        assert [call["id"] for call in calls] == expected, (stream, final)
        assert tool_deltas(frames) == tails + fresh, (stream, final)
        assert len(frames) == len(final) - len(required)
