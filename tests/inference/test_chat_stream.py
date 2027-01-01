"""Shared streaming protocol contracts for native chat handlers."""

import json
from itertools import combinations, product

import pytest
from tests.support.json_reads import count_json_reads

from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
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


@pytest.mark.unit
def test_an_anthropic_stream_writer_refuses_a_negative_input_count() -> None:
    with pytest.raises(ValueError, match="input token count"):
        _AnthropicEventWriter("message", model="model", input_tokens=-1)


@pytest.mark.parametrize(
    "index,name,arguments", [(-1, None, "{}"), (0.5, None, "{}"), (True, None, "{}"), (0, None, {}), (0, "", "{}")]
)
def test_a_streamed_tool_delta_requires_a_valid_position_name_and_string_fragment(index, name, arguments):
    with pytest.raises(ValueError):
        StreamedToolCall(index, name, arguments)


@pytest.mark.unit
def test_the_relay_rejects_reasoning_that_disagrees_with_the_completed_parse() -> None:
    relay = ChatStreamRelay(_AnthropicEventWriter("message", model="model", input_tokens=1), None)
    assert relay.piece("thinking", "first")
    with pytest.raises(ValueError, match="streamed reasoning differs"):
        relay.reconcile({"reasoning_content": "second"})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("streamed", "tool_calls", "sent_after"),
    [
        ("Let me check.\n\n", True, ""),
        ("\n\nLet me check.\n\n", True, ""),
        ("\nLet me", True, " check."),
        ("Let me check.\n\n", False, None),
        ("Let me check. Later", True, None),
    ],
    ids=["trailing", "both-ends", "leading-then-more", "no-tool-call", "divergent"],
)
def test_the_relay_accepts_only_the_whitespace_that_a_tool_parser_strips_before_a_call(
    streamed, tool_calls, sent_after
) -> None:
    # SGLang's tool parsers strip the text before a call in the completed parse; the stream already sent it.
    relay = ChatStreamRelay(_OpenAIChunkWriter("chat", model="model", created=0, include_usage=False), None)
    assert relay.piece("text", streamed)
    call = {"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
    message = {"content": "Let me check.", "tool_calls": [call] if tool_calls else []}
    if sent_after is None:
        with pytest.raises(ValueError, match="streamed text differs"):
            relay.reconcile(message)
        return
    events = [json.loads(frame.decode().removeprefix("data: ")) for frame in relay.reconcile(message)]
    deltas = [event["choices"][0]["delta"] for event in events]
    assert "".join(delta.get("content") or "" for delta in deltas) == sent_after
    assert [delta["tool_calls"][0]["function"]["name"] for delta in deltas if "tool_calls" in delta] == ["bash"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("finish_reason", "accepted"),
    [("length", True), ("abort", True), ("stop", False), ("tool_calls", False)],
)
def test_a_streamed_call_a_cut_reply_never_closed_is_kept_only_when_the_engine_was_cut(
    finish_reason: str, accepted: bool
) -> None:
    # The token limit can cut a reply after the arguments of a call and before its closing tag. The parse of the whole
    # text then has no closed call: that difference is normal for a cut reply and an error for any other.

    class CutCallParser:
        """A streaming tool parser that names one call and never closes it."""

        @staticmethod
        def parse_stream_chunk(text: str) -> tuple[str, list[StreamedToolCall]]:
            return "", [StreamedToolCall(0, "write_file", '{"path": "a"}')]

    relay = ChatStreamRelay(_OpenAIChunkWriter("chat", model="model", created=0, include_usage=False), CutCallParser())
    assert relay.piece("text", "<tool_call>")
    if accepted:
        assert relay.reconcile({"content": "", "tool_calls": []}, finish_reason=finish_reason) == []
        return
    with pytest.raises(ValueError, match="missing from the completed response"):
        relay.reconcile({"content": "", "tool_calls": []}, finish_reason=finish_reason)


@pytest.mark.unit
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


@pytest.mark.unit
def test_a_frame_that_json_cannot_read_ends_a_stream_only_with_an_event_of_its_own() -> None:
    number = "1" * 5000
    terminal = '{"type": "response.completed"}'
    # One JSON value with an integer that Python does not convert: a line inside it is no event of its own.
    one_value = f'data: {{"n": {number},\ndata: "a":\ndata: {terminal}\ndata: }}\n\n'.encode()
    assert sse_payloads(one_value) == [f'{{"n": {number},\n"a":\n{terminal}\n}}']
    assert not frame_ends_stream("/v1/responses", one_value)
    # Several values, one on each line: each line is a payload.
    several = f'data: {{"n": {number}}}\ndata: {terminal}\n\n'.encode()
    assert sse_payloads(several) == [f'{{"n": {number}}}', terminal]
    assert frame_ends_stream("/v1/responses", several)
    # Data nested too deep to read is one payload, and no failure.
    deep = ("data: " + "[" * 100000 + f"\ndata: {terminal}\n\n").encode()
    assert sse_payloads(deep) == ["[" * 100000 + f"\n{terminal}"]
    assert not frame_ends_stream("/v1/responses", deep)
    assert sse_failure(deep) is None and sse_failure(f'data: {{"n": {number}}}\n\n'.encode()) is None


@pytest.mark.unit
def test_sse_relay_parses_each_frame_json_once(monkeypatch) -> None:
    import asyncio

    import reef.inference.api.streaming as streaming_module

    class StubResponse:
        def __init__(self) -> None:
            self.written: list[bytes] = []

        async def write(self, data: bytes) -> None:
            self.written.append(data)

    read = count_json_reads(monkeypatch)
    response = StubResponse()
    relay = streaming_module.SSERelay("/v1/chat/completions", response, stream_rewrites=(), captured_stream=False)
    chunk = (
        b'data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"m",'
        b'"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
        b'data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"m",'
        b'"choices":[{"index":0,"delta":{"content":"!"}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    assert asyncio.run(relay.feed(chunk)) is True
    assert len(read) == 2


@pytest.mark.unit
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
    assert sse_frame({"a": [1, "\u00e9"], "b": None}, event=event, compact=compact) == expected


@pytest.mark.unit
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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("streamed", "completed", "fails"),
    [
        ("I will read.\n\n\n", "I will read.\n\n", False),
        ("I will read.\n\n", "I will read.\n", False),
        ("BeforeAfter", "Before", True),
        ("I will read. Later\n", "I will read.\n", True),
    ],
    ids=["extra-newline-between-calls", "completed-keeps-newline", "divergent-after-call", "divergent-before-call"],
)
def test_the_relay_accepts_outer_whitespace_when_completed_text_keeps_its_trailing_breaks(
    streamed, completed, fails
) -> None:
    # A stream can emit the newline between parallel tool calls after the sentence's own trailing breaks.
    # The completed parse keeps those breaks, so only outer whitespace may differ.
    relay = ChatStreamRelay(_OpenAIChunkWriter("chat", model="model", created=0, include_usage=False), None)
    assert relay.piece("text", streamed)
    call = {"id": "call-1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    message = {"content": completed, "tool_calls": [call, {**call, "id": "call-2"}]}
    if fails:
        with pytest.raises(ValueError, match="streamed text differs"):
            relay.reconcile(message)
        return
    events = [json.loads(frame.decode().removeprefix("data: ")) for frame in relay.reconcile(message)]
    deltas = [event["choices"][0]["delta"] for event in events]
    assert "".join(delta.get("content") or "" for delta in deltas) == ""


class FixedToolParser:
    """Supply a fixed list of streamed tool calls for one chunk."""

    def __init__(self, calls: list[StreamedToolCall]) -> None:
        self.calls = calls

    def parse_stream_chunk(self, text: str) -> tuple[str, list[StreamedToolCall]]:
        calls, self.calls = self.calls, []
        return "", calls


def openai_relay(parser: FixedToolParser) -> ChatStreamRelay:
    return ChatStreamRelay(
        _OpenAIChunkWriter("chat", model="model", created=0, include_usage=False),
        parser,
    )


@pytest.mark.unit
def test_a_streamed_tool_call_with_invalid_json_may_be_missing_from_the_completed_response() -> None:
    # SGLang's complete parser skips a call that json.loads refuses, while its stream parser already sent it.
    broken = '{"path": "a.py", "content": "print(s.replace(\'"\', \'&quot;\'))"}'
    relay = openai_relay(FixedToolParser([StreamedToolCall(0, "write_file", broken)]))
    assert relay.piece("text", "<tool_call>")
    message: dict[str, object] = {"content": None}
    assert relay.reconcile(message) == []
    assert "tool_calls" not in message


@pytest.mark.unit
def test_a_valid_streamed_call_after_a_broken_one_survives_reconciliation() -> None:
    broken = '{"path": "a.py", "content": "print(s.replace(\'"\', \'&quot;\'))"}'
    complete = '{"command": "python a.py"}'
    relay = openai_relay(
        FixedToolParser(
            [
                StreamedToolCall(0, "write_file", broken),
                StreamedToolCall(1, "bash", complete),
            ]
        )
    )
    assert relay.piece("text", "<tool_call>")
    message: dict[str, object] = {
        "content": None,
        "tool_calls": [{"id": "unset", "type": "function", "function": {"name": "bash", "arguments": complete}}],
    }
    assert relay.reconcile(message) == []
    tool_calls = message["tool_calls"]
    assert isinstance(tool_calls, list)
    assert tool_calls[0]["id"] == relay._tools.ids[1]


@pytest.mark.unit
def test_multiple_unstreamed_calls_after_a_broken_one_get_distinct_indices() -> None:
    broken = '{"path": "a.py", "content": "print(s.replace(\'"\', \'&quot;\'))"}'
    relay = openai_relay(FixedToolParser([StreamedToolCall(0, "write_file", broken)]))
    assert relay.piece("text", "<tool_call>")
    message: dict[str, object] = {
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}},
            {"id": "call_2", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}},
        ],
    }
    frames = relay.reconcile(message)
    indices = []
    for frame in frames:
        text = frame.decode()
        if not text.startswith("data: {"):
            continue
        payload = json.loads(text[len("data: ") :])
        tool_calls = payload["choices"][0]["delta"].get("tool_calls")
        if tool_calls:
            indices.append(tool_calls[0]["index"])
    assert len(set(indices)) == 2
    assert 0 not in indices


@pytest.mark.unit
def test_a_streamed_call_with_valid_json_still_must_appear_in_the_completed_response() -> None:
    relay = openai_relay(FixedToolParser([StreamedToolCall(0, "bash", '{"command": "true"}')]))
    assert relay.piece("text", "<tool_call>")
    with pytest.raises(ValueError, match="missing from the completed response"):
        relay.reconcile({"content": None})


@pytest.mark.unit
def test_two_calls_of_one_tool_match_in_order_when_only_the_second_streamed_whole() -> None:
    relay = openai_relay(
        FixedToolParser([StreamedToolCall(0, "read", '{"path": "a'), StreamedToolCall(1, "read", '{"path": "b"}')])
    )
    assert relay.piece("text", "<tool_call>")
    calls = [
        {"id": "unset", "type": "function", "function": {"name": "read", "arguments": arguments}}
        for arguments in ('{"path": "a"}', '{"path": "b"}')
    ]
    (frame,) = relay.reconcile({"content": None, "tool_calls": calls})
    (delta,) = json.loads(frame.decode()[len("data: ") :])["choices"][0]["delta"]["tool_calls"]
    assert (delta["index"], delta["function"]["arguments"]) == (0, '"}')
    assert [call["id"] for call in calls] == [relay._tools.ids[0], relay._tools.ids[1]]


@pytest.mark.unit
@pytest.mark.parametrize("after", ["text", "tool_use", "finish"])
def test_an_anthropic_stream_writer_emits_signature_delta_before_closing_thinking(after: str) -> None:
    writer = _AnthropicEventWriter("msg-1", model="model", input_tokens=1)
    frames = [*writer.start(), *writer.thinking("plan")]
    if after == "text":
        frames.extend(writer.text("answer"))
    elif after == "tool_use":
        frames.extend(writer.tool_call(0, "call-1", "bash", "{}", announced=True))
    frames.extend(writer.finish({"stop_reason": "end_turn", "stop_sequence": None}, output_tokens=2))
    events = [json.loads(line[6:]) for frame in frames for line in frame.splitlines() if line.startswith(b"data: {")]
    thinking_events = [event for event in events if event.get("index") == 0]
    kinds = [
        event["delta"]["type"] if event["type"] == "content_block_delta" else event["type"]
        for event in thinking_events
    ]
    assert kinds == ["content_block_start", "thinking_delta", "signature_delta", "content_block_stop"]
    assert thinking_events[0]["content_block"]["signature"] == ""
    assert thinking_events[2]["delta"]["signature"] == LOCAL_THINKING_SIGNATURE


# Fixes: 8eb099207, 4cae813ad
@pytest.mark.unit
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
        relay = openai_relay(FixedToolParser(deltas))
        relay.piece("text", "<tool_call>")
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
        frames = relay.reconcile({"tool_calls": calls})
        expected = [relay._tools.ids[i] for i in kept] + [f"new-{i}" for i in range(len(kept), len(final))]
        assert [call["id"] for call in calls] == expected, (stream, final)
        assert len(frames) == len(final) - len(required)
