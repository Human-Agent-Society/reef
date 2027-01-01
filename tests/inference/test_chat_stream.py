"""Shared streaming protocol contracts for native chat handlers."""

import json

import pytest
from reef_client.provider_protocol import SSEFrameDecoder, frame_data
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


@pytest.mark.integration
def test_the_relay_rejects_reasoning_that_disagrees_with_the_completed_parse() -> None:
    relay = ChatStreamRelay(_AnthropicEventWriter("message", model="model", input_tokens=1), None)
    assert relay.piece("thinking", "first")
    with pytest.raises(ValueError, match="streamed reasoning differs"):
        relay.reconcile({"reasoning_content": "second"})


@pytest.mark.integration
@pytest.mark.parametrize(
    ("streamed", "completed", "call_count", "suffix"),
    [
        ("Let me check.\n\n", "Let me check.", 1, ""),
        ("\n\nLet me check.\n\n", "Let me check.", 1, ""),
        ("\nLet me", "Let me check.", 1, " check."),
        ("Let me check.\n\n", "Let me check.", 0, None),
        ("Let me check. Later", "Let me check.", 1, None),
        ("I will read.\n\n\n", "I will read.\n\n", 2, ""),
        ("I will read.\n\n", "I will read.\n", 2, ""),
        ("BeforeAfter", "Before", 2, None),
        ("I will read. Later\n", "I will read.\n", 2, None),
    ],
)
def test_only_tool_calls_allow_outer_whitespace_to_differ_from_the_completed_text(
    streamed: str, completed: str, call_count: int, suffix: str | None
) -> None:
    # Parsers can strip outer whitespace and newlines between parallel calls.
    relay = ChatStreamRelay(_OpenAIChunkWriter("chat", model="model", created=0, include_usage=False), None)
    assert relay.piece("text", streamed)
    calls = [
        {"id": f"call-{i}", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        for i in range(call_count)
    ]
    message = {"content": completed, "tool_calls": calls}
    if suffix is None:
        with pytest.raises(ValueError, match="streamed text differs"):
            relay.reconcile(message)
        return
    deltas = [json.loads(frame.removeprefix(b"data: "))["choices"][0]["delta"] for frame in relay.reconcile(message)]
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
        (event,) = (*decoder.feed(frame[:cut]), *decoder.feed(frame[cut:]))
        assert json.loads(frame_data(event)) == payload
        assert sse_failure(event) == "the provider reported a stream error"


@pytest.mark.integration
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
        (decoded,) = (*decoder.feed(frame[:cut]), *decoder.feed(frame[cut:]))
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


class FixedToolParser:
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
@pytest.mark.parametrize("valid", [False, True], ids=["broken-json", "valid-json"])
def test_only_a_cut_reply_may_omit_a_streamed_call_with_valid_json(finish_reason: str, valid: bool) -> None:
    # A token limit can interrupt a call after its arguments but before its closing tag.
    arguments = '{"path": "a"}' if valid else '{"path": "a'
    relay = openai_relay(StreamedToolCall(0, "write_file", arguments))
    assert relay.piece("text", "<tool_call>")
    message = {"content": None}
    if not valid or finish_reason in ("length", "abort"):
        assert relay.reconcile(message, finish_reason=finish_reason) == []
        assert "tool_calls" not in message
    else:
        with pytest.raises(ValueError, match="missing from the completed response"):
            relay.reconcile(message, finish_reason=finish_reason)


@pytest.mark.property
@pytest.mark.parametrize("streamed", [0, 1, 2])
def test_calls_after_a_broken_one_keep_distinct_wire_ids_and_indices(streamed: int) -> None:
    # SGLang can skip broken JSON in the completed parse after streaming it.
    broken = '{"path": "a.py", "content": "print(s.replace(\'"\', \'&quot;\'))"}'
    functions = [{"name": "bash", "arguments": '{"command": "ls"}'}, {"name": "read", "arguments": '{"path": "a.py"}'}]
    valid = [StreamedToolCall(i, f["name"], f["arguments"]) for i, f in enumerate(functions, 1)]
    relay = openai_relay(StreamedToolCall(0, "write_file", broken), *valid[:streamed])
    calls = [{"id": f"call-{i}", "type": "function", "function": f} for i, f in enumerate(functions, 1)]
    sent = tool_deltas(relay.piece("text", "<tool_call>"))
    assert len(sent) == streamed + 1
    sent.extend(tool_deltas(relay.reconcile({"content": None, "tool_calls": calls})))
    assert len({call["id"] for call in sent}) == 3
    assert sent[0]["index"] == 0 and sent[0]["function"]["arguments"] == broken
    assert sent[1:] == [{"index": i, **call} for i, call in enumerate(calls, 1)]


@pytest.mark.property
def test_two_calls_of_one_tool_match_in_order_for_every_prefix_of_the_first() -> None:
    first, second = json.dumps({"path": 'a file "é"'}, ensure_ascii=False), '{"path": "b"}'
    for cut in range(len(first) + 1):
        relay = openai_relay(StreamedToolCall(0, "read", first[:cut]), StreamedToolCall(1, "read", second))
        sent = tool_deltas(relay.piece("text", "<tool_call>"))
        calls = [
            {"id": "unset", "type": "function", "function": {"name": "read", "arguments": arguments}}
            for arguments in (first, second)
        ]
        rest = tool_deltas(relay.reconcile({"content": None, "tool_calls": calls}))
        assert [call["id"] for call in calls] == [delta["id"] for delta in sent]
        assert [delta["index"] for delta in sent] == [0, 1]
        assert sent[1]["function"]["arguments"] == second
        assert [delta["index"] for delta in rest] == ([0] if cut < len(first) else [])
        assert "".join(delta["function"]["arguments"] for delta in [sent[0], *rest]) == first


@pytest.mark.property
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
