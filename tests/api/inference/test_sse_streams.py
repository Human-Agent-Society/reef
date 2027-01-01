from __future__ import annotations

import asyncio
import json
import re

import pytest
from aiohttp import web
from reef_client.provider_protocol import SSEFrameDecoder, frame_data
from tests.support.json_reads import count_json_reads
from tests.support.sse_streams import OPENAI_SSE, FakeStream

from reef.core.errors import INFERENCE_ABORT_ERROR, inference_aborted
from reef.inference.api import streaming
from reef.inference.api.streaming import (
    SSERelay,
    aggregate_sse_text,
    chat_completion_chunk_identity_from_payload,
    receipt_sse_events,
    stream_record,
)
from reef.inference.chat_streaming import (
    frame_ends_stream,
    is_terminal_sse_payload,
    parse_sse_payload,
    sse_payloads,
    stored_stream_events,
)

ANTHROPIC_SSE = (
    'data: {"type":"message_start","message":{}}\n\n'
    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"The answer"}}\n\n'
    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":" is 7."}}\n\n'
    'data: {"type":"message_stop"}\n\n'
)


def test_aggregate_sse_text_reads_both_wire_shapes() -> None:
    assert aggregate_sse_text(OPENAI_SSE) == "The answer is 7."
    assert aggregate_sse_text(ANTHROPIC_SSE) == "The answer is 7."
    assert aggregate_sse_text("not sse at all") is None
    assert aggregate_sse_text("data: {broken json}\n\n") is None


def test_aggregate_sse_text_keeps_only_the_primary_choice() -> None:
    interleaved = (
        'data: {"choices":[{"index":0,"delta":{"content":"Paris"}}]}\n\n'
        'data: {"choices":[{"index":1,"delta":{"content":"The capital"}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":" is the capital."}}]}\n\n'
    )
    assert aggregate_sse_text(interleaved) == "Paris is the capital."


def test_aggregate_sse_text_refuses_tool_using_turns() -> None:
    openai_tools = (
        'data: {"choices":[{"index":0,"delta":{"content":"Let me check."}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]}}]}\n\n'
    )
    anthropic_tools = (
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Let me check."}}\n\n'
        'data: {"type":"content_block_start","content_block":{"type":"tool_use","name":"f"}}\n\n'
    )
    assert aggregate_sse_text(openai_tools) is None
    assert aggregate_sse_text(anthropic_tools) is None


def test_aggregate_sse_text_survives_unicode_line_separators_and_multiline_data() -> None:
    with_separator = 'data: {"choices":[{"index":0,"delta":{"content":"a\u2028b"}}]}\n\n'
    assert aggregate_sse_text(with_separator) == "a\u2028b"
    multiline = 'data: {"choices":[{"index":0,\ndata: "delta":{"content":"joined"}}]}\n\n'
    assert aggregate_sse_text(multiline) == "joined"


def one_unreadable_json_value_frame(event: dict[str, object]) -> str:
    """One SSE frame whose three data lines make one JSON value that ``json.loads`` refuses, holding ``event``."""
    line = json.dumps(event)
    return 'data: {"n": ' + "1" * 4301 + ', "inner": [\ndata: ' + line + "\ndata: ]}\n\n"


def one_deeply_nested_json_value_frame(event: dict[str, object]) -> str:
    """The same, for data nested too deep for ``json.loads``."""
    line = json.dumps(event)
    return "data: " + "[" * 200000 + "\ndata: " + line + "\ndata: " + "]" * 200000 + "\n\n"


@pytest.mark.parametrize(
    "body_of",
    [one_unreadable_json_value_frame, one_deeply_nested_json_value_frame],
    ids=["unreadable integer", "deep nesting"],
)
def test_a_stored_body_of_one_json_value_gives_no_event_of_a_line_inside_it(body_of) -> None:
    # A line of the data is no payload of its own, as the relay reads the frame (``sse_payloads``).
    delta = {"type": "response.output_text.delta", "delta": "text that no engine sent"}
    abort = {"choices": [{"index": 0, "delta": {}, "finish_reason": "abort"}]}
    body = body_of(delta)
    assert len(sse_payloads(body.encode())) == 1
    assert aggregate_sse_text(body) is None
    assert not any(inference_aborted(event) for event in stored_stream_events(body_of(abort).encode()))
    record = stream_record(FakeStream(), body.encode("utf-8"), complete=True)
    assert record["body"] == body and "message" not in record


def test_stream_record_stores_the_aggregated_message_next_to_the_raw_body() -> None:
    record = stream_record(FakeStream(), OPENAI_SSE.encode("utf-8"), complete=True)
    assert record["body"] == OPENAI_SSE
    assert record["message"] == {"role": "assistant", "content": "The answer is 7."}


def test_stream_record_skips_the_message_for_incomplete_streams() -> None:
    record = stream_record(FakeStream(), OPENAI_SSE.encode("utf-8"), complete=False, error="client disconnected")
    assert record["body"] == OPENAI_SSE
    assert "message" not in record


def test_sse_frame_decoder_finds_split_openai_terminator_and_builds_receipt_chunk() -> None:
    decoder = SSEFrameDecoder()
    frames = list(decoder.feed(b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'))
    frames.extend(decoder.feed(b'"created":1,"model":"m","choices":[]}\n\ndata: [DO'))
    frames.extend(decoder.feed(b"NE]\n\n"))

    assert len(frames) == 2
    terminal_data = frame_data(frames[-1])
    assert is_terminal_sse_payload("/v1/chat/completions", terminal_data, parse_sse_payload(terminal_data))
    identity = chat_completion_chunk_identity_from_payload(parse_sse_payload(frame_data(frames[0])))
    metadata, terminal = receipt_sse_events("/v1/chat/completions", identity, frames[-1], "record-1")
    payload = __import__("json").loads(metadata.removeprefix(b"data: "))
    assert payload == {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [],
        "reef": {"agent_record_id": "record-1"},
    }
    assert terminal == b"data: [DONE]\n\n"


def test_sse_frame_decoder_accepts_mixed_line_endings_across_single_byte_chunks() -> None:
    separators = (
        b"\r\n\r\n",
        b"\r\n\r",
        b"\r\n\n",
        b"\r\r\n",
        b"\r\r",
        b"\n\r\n",
        b"\n\r",
        b"\n\n",
    )

    for separator in separators:
        decoder = SSEFrameDecoder()
        frames: list[bytes] = []
        expected = b"data: value" + separator
        for value in expected:
            frames.extend(decoder.feed(bytes((value,))))
        final_frames, remainder = decoder.finalize()
        frames.extend(final_frames)

        assert frames == [expected]
        assert remainder == b""


def test_sse_frame_decoder_preserves_multiple_frames_and_unfinished_bytes() -> None:
    decoder = SSEFrameDecoder()

    assert decoder.feed(b"data: one\r\n\ndata: two\n\r\ndata: unfinished") == (
        b"data: one\r\n\n",
        b"data: two\n\r\n",
    )
    assert decoder.finish() == b"data: unfinished"
    assert decoder.finish() == b""


def test_responses_receipt_is_attached_to_the_terminal_event() -> None:
    delta = b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
    terminal = b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1"}}\n\n'
    delta_data = frame_data(delta)
    terminal_data = frame_data(terminal)
    incomplete_data = frame_data(b'data: {"type":"response.incomplete"}\n\n')
    failed_data = frame_data(b'data: {"type":"response.failed"}\n\n')
    assert not is_terminal_sse_payload("/v1/responses", delta_data, parse_sse_payload(delta_data))
    assert is_terminal_sse_payload("/v1/responses", terminal_data, parse_sse_payload(terminal_data))
    assert is_terminal_sse_payload("/v1/responses", incomplete_data, parse_sse_payload(incomplete_data))
    assert not is_terminal_sse_payload("/v1/responses", failed_data, parse_sse_payload(failed_data))
    (with_receipt,) = receipt_sse_events("/v1/responses", {}, terminal, "record-3")
    assert with_receipt == (
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1"},"reef":{"agent_record_id":"record-3"}}\n\n'
    )


def test_responses_stream_text_is_aggregated_unless_the_turn_calls_a_tool() -> None:
    text = (
        'data: {"type":"response.output_item.added","item":{"type":"message"}}\n\n'
        'data: {"type":"response.output_text.delta","delta":"hel"}\n\n'
        'data: {"type":"response.output_text.delta","delta":"lo"}\n\n'
        'data: {"type":"response.completed"}\n\n'
    )
    assert aggregate_sse_text(text) == "hello"
    tool = 'data: {"type":"response.output_item.added","item":{"type":"function_call","name":"read"}}\n\n'
    assert aggregate_sse_text(text + tool) is None


def test_anthropic_receipt_is_attached_to_message_stop() -> None:
    terminal = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    terminal_data = frame_data(terminal)
    assert is_terminal_sse_payload("/v1/messages", terminal_data, parse_sse_payload(terminal_data))
    (with_receipt,) = receipt_sse_events("/v1/messages", {}, terminal, "record-2")
    assert with_receipt == (
        b'event: message_stop\ndata: {"type":"message_stop","reef":{"agent_record_id":"record-2"}}\n\n'
    )


def test_sse_frame_decoder_gives_the_same_frames_for_every_chunking_of_a_stream() -> None:
    stream = b"data: one\n\ndata: two\r\n\r\n: comment\r\rdata: " + b"x" * 5000 + b"\n\ndata: [DONE]\r\n\r\ntail"

    def frames_of(chunks: list[bytes]) -> tuple[list[bytes], bytes]:
        decoder = SSEFrameDecoder()
        frames = [frame for chunk in chunks for frame in decoder.feed(chunk)]
        return frames, decoder.finish()

    whole = frames_of([stream])
    assert whole[0][0] == b"data: one\n\n" and whole[0][-1] == b"data: [DONE]\r\n\r\n" and whole[1] == b"tail"
    assert b"".join(whole[0]) + whole[1] == stream
    for size in (1, 2, 3, 7, 64, 4999):
        assert frames_of([stream[start : start + size] for start in range(0, len(stream), size)]) == whole


def test_sse_relay_aggregates_text_in_single_pass_and_stream_record_reuses_it() -> None:
    class SinkResponse:
        def __init__(self) -> None:
            self.written: list[bytes] = []

        async def write(self, data: bytes) -> None:
            self.written.append(data)

    responses_sse = (
        'data: {"type":"response.output_item.added","item":{"type":"message"}}\n\n'
        'data: {"type":"response.output_text.delta","delta":"hel"}\n\n'
        'data: {"type":"response.output_text.delta","delta":"lo"}\n\n'
        'data: {"type":"response.completed"}\n\n'
    )
    openai_tools = (
        'data: {"choices":[{"index":0,"delta":{"content":"Let me check."}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]}}]}\n\n'
        "data: [DONE]\n\n"
    )
    for path, body in (
        ("/v1/chat/completions", OPENAI_SSE),
        ("/v1/messages", ANTHROPIC_SSE),
        ("/v1/responses", responses_sse),
        ("/v1/chat/completions", openai_tools),
    ):
        relay = SSERelay(path, SinkResponse(), stream_rewrites=(), captured_stream=False)  # type: ignore[arg-type]
        asyncio.run(relay.feed(body.encode("utf-8")))
        asyncio.run(relay.finish())
        assert relay.aggregated_text == aggregate_sse_text(body)

    # A sender that leaves out the empty line between two events: each payload counts, the abort too.
    joined = (
        'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n'
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"abort"}]}\n\n'
        "data: [DONE]\n\n"
    )
    relay = SSERelay("/v1/chat/completions", SinkResponse(), stream_rewrites=(), captured_stream=False)  # type: ignore[arg-type]
    asyncio.run(relay.feed(joined.encode("utf-8")))
    asyncio.run(relay.finish())
    assert relay.aggregated_text == aggregate_sse_text(joined) == "partial"
    assert relay.error == INFERENCE_ABORT_ERROR
    # The text ends at the first [DONE], even inside a joined frame.
    after_done = (
        'data: {"choices":[{"index":0,"delta":{"content":"A"}}]}\n'
        "data: [DONE]\n"
        'data: {"choices":[{"index":0,"delta":{"content":"B"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    relay = SSERelay("/v1/chat/completions", SinkResponse(), stream_rewrites=(), captured_stream=False)  # type: ignore[arg-type]
    asyncio.run(relay.feed(after_done.encode("utf-8")))
    asyncio.run(relay.finish())
    assert relay.aggregated_text == aggregate_sse_text(after_done) == "A"

    reused = stream_record(FakeStream(), b"not sse", complete=True, aggregated_text="precomputed")
    assert reused["message"] == {"role": "assistant", "content": "precomputed"}
    skipped = stream_record(FakeStream(), OPENAI_SSE.encode("utf-8"), complete=True, aggregated_text=None)
    assert "message" not in skipped


def test_a_relay_reads_a_payload_that_json_cannot_read_as_no_payload() -> None:
    # An integer with more digits than Python converts, and arrays nested deeper than the stack, make json raise
    # ValueError and RecursionError. Such a payload is forwarded, and the payloads around it still count.
    frames = (
        b'data: {"n": ' + b"1" * 5000 + b'}\ndata: {"choices":[{"index":0,"delta":{"content":"A"}}]}\n\n',
        b"data: " + b"[" * 100000 + b"\n\n",
        b'data: {"choices":[{"index":0,"delta":{"content":"B"}}]}\n\n',
        b"data: [DONE]\n\n",
    )
    sink = WrittenFrames()
    relay = SSERelay("/v1/chat/completions", sink, stream_rewrites=(), captured_stream=False)
    for frame in frames:
        asyncio.run(relay.feed(frame))
    assert relay.terminal == frames[-1] and relay.error is None
    assert sink.written == list(frames[:-1])
    assert relay.aggregated_text == "AB"


class WrittenFrames(web.StreamResponse):
    """The client's stream of a relay under test: it keeps each write, and sends none."""

    def __init__(self) -> None:
        super().__init__()
        self.written: list[bytes] = []

    async def write(self, data: bytes | bytearray | memoryview) -> None:
        self.written.append(bytes(data))


def chat_chunk(**choice: object) -> bytes:
    """One Chat Completions frame as a token-native handler writes it, with ``choice`` as its first choice."""
    chunk = {"id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]}
    return f"data: {json.dumps(chunk)}\n\n".encode()


def test_a_captured_stream_is_relayed_without_reading_the_frames_that_change_nothing(monkeypatch) -> None:
    read = count_json_reads(monkeypatch)
    frames = [
        chat_chunk(index=0, delta={"role": "assistant"}),
        chat_chunk(index=0, delta={"content": "The answer"}),
        # Text of the model that names a checked word: the relay reads the frame, and it reports no failure.
        chat_chunk(index=0, delta={"content": " is no error."}),
        chat_chunk(index=0, delta={}, finish_reason="stop"),
    ]
    sink = WrittenFrames()
    relay = SSERelay("/v1/chat/completions", sink, stream_rewrites=(), captured_stream=True)
    assert asyncio.run(relay.feed(b"".join(frames) + b"data: [DONE]\n\n")) is True
    assert asyncio.run(relay.finish()) is True

    assert sink.written == [b"".join(frames)], "the frames of one chunk go out in one write"
    assert relay.terminal == b"data: [DONE]\n\n"
    assert relay.chat_identity == {"id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    assert relay.error is None and relay.aggregated_text is None
    # The first frame gives the identity, and one frame holds a checked word.
    assert len(read) == 2


@pytest.mark.parametrize(
    ("path", "frame", "error"),
    [
        ("/v1/chat/completions", chat_chunk(index=0, delta={}, finish_reason="abort"), INFERENCE_ABORT_ERROR),
        (
            "/v1/chat/completions",
            b'data: {"error":{"type":"server_error","message":"engine failed"}}\n\n',
            "the provider reported a stream error",
        ),
        (
            "/v1/messages",
            b'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"engine failed"}}\n\n',
            "the provider reported a stream error",
        ),
        # JSON can write each letter of a checked word as an escape.
        (
            "/v1/chat/completions",
            b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"\\u0061bort"}]}\n\n',
            INFERENCE_ABORT_ERROR,
        ),
        (
            "/v1/messages",
            b'data: {"type":"\\u0065rror","\\u0065rror":{"type":"api_\\u0065rror","message":"engine stopped"}}\n\n',
            "the provider reported a stream error",
        ),
    ],
)
def test_a_captured_stream_still_reports_a_failure_and_data_after_its_terminal_event(
    path: str, frame: bytes, error: str
) -> None:
    plain = (
        chat_chunk(index=0, delta={"content": "partial"})
        if path == "/v1/chat/completions"
        else b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}\n\n'
    )
    relay = SSERelay(path, WrittenFrames(), stream_rewrites=(), captured_stream=True)
    asyncio.run(relay.feed(plain + plain + frame))
    assert relay.error == error

    terminal = b"data: [DONE]\n\n" if path == "/v1/chat/completions" else b'data: {"type":"message_stop"}\n\n'
    relay = SSERelay(path, WrittenFrames(), stream_rewrites=(), captured_stream=True)
    assert asyncio.run(relay.feed(plain + terminal)) is True
    with pytest.raises(ValueError, match="after its terminal event"):
        asyncio.run(relay.feed(plain))


def test_a_captured_stream_ends_at_a_terminal_event_with_an_escaped_letter() -> None:
    terminal = b'data: {"type":"message_\\u0073top"}\n\n'
    sink = WrittenFrames()
    relay = SSERelay("/v1/messages", sink, stream_rewrites=(), captured_stream=True)
    assert asyncio.run(relay.feed(terminal)) is True
    assert relay.terminal == terminal and sink.written == []


@pytest.mark.parametrize("captured_stream", [False, True])
@pytest.mark.parametrize(
    ("path", "frame"),
    [
        ("/v1/chat/completions", chat_chunk(index=0, delta={}, finish_reason="abort")),
        ("/v1/chat/completions", chat_chunk(index=0, delta={}, meta_info={"finish_reason": {"type": "abort"}})),
        ("/v1/chat/completions", b'data: {"error":{"message":"engine failed"}}\n\n'),
        ("/v1/chat/completions", b"data: [DONE]\n\n"),
        ("/v1/messages", b'event: error\ndata: {"type":"ping"}\n\n'),
        ("/v1/messages", b'data: {"type":"error","error":{"type":"api_error"}}\n\n'),
        ("/v1/messages", b'data: {"type":"message_stop"}\n\n'),
        ("/v1/responses", b'data: {"type":"response.failed"}\n\n'),
        ("/v1/responses", b'data: {"type":"response.created","response":{"error":{"code":"x"}}}\n\n'),
        ("/v1/responses", b'data: {"type":"response.created","response":{"status":"failed"}}\n\n'),
        ("/v1/responses", b'data: {"type":"response.completed"}\n\n'),
        ("/v1/responses", b'data: {"type":"response.incomplete"}\n\n'),
    ],
)
def test_the_checked_bytes_cover_each_failure_and_terminal_check_of_the_relay(
    monkeypatch: pytest.MonkeyPatch, path: str, frame: bytes, captured_stream: bool
) -> None:
    """A relay with the shortcut gives the values of a relay that checks every frame. A check that the relay gets later needs
    its bytes in ``CHECKED_FRAME_BYTES``: add its frame here."""
    plain = chat_chunk(index=0, delta={"content": "partial"})

    def relayed() -> tuple[str | None, str | None, bytes | None, list[bytes], str | None]:
        sink = WrittenFrames()
        relay = SSERelay(path, sink, stream_rewrites=(), captured_stream=captured_stream)
        asyncio.run(relay.feed(plain + plain + frame))
        return relay.error, relay.stream_error, relay.terminal, sink.written, relay.aggregated_text

    with_shortcut = relayed()
    # A pattern that matches every frame: the relay reads each one.
    monkeypatch.setattr(streaming, "CHECKED_FRAME_BYTES", re.compile(b""))
    assert with_shortcut == relayed()
    assert with_shortcut[0] is not None or with_shortcut[2] is not None
    assert frame_ends_stream(path, frame) and not frame_ends_stream(path, plain)


def test_the_frames_before_data_after_the_terminal_event_reach_the_client() -> None:
    plain = chat_chunk(index=0, delta={"content": "partial"})
    sink = WrittenFrames()
    relay = SSERelay("/v1/chat/completions", sink, stream_rewrites=(), captured_stream=True)
    with pytest.raises(ValueError, match="after its terminal event"):
        asyncio.run(relay.feed(plain + plain + b"data: [DONE]\n\n" + plain))
    assert sink.written == [plain + plain]


class ClientThatLeft(web.StreamResponse):
    """The client's stream of a relay under test, after the client left: each write raises, as aiohttp's does."""

    async def write(self, data: bytes | bytearray | memoryview) -> None:
        raise ConnectionResetError("Cannot write to closing transport")


@pytest.mark.parametrize("captured_stream", [False, True])
@pytest.mark.parametrize(
    "failure",
    [b'data: {"error":{"message":"engine failed"}}\n\n', chat_chunk(index=0, delta={}, finish_reason="abort")],
    ids=["error", "abort"],
)
def test_a_client_that_left_ends_the_stream_at_the_frames_before_a_failure_of_the_same_chunk(
    failure: bytes, captured_stream: bool
) -> None:
    """For a client that records its cuts, ``StreamRelay`` keeps the record of such a stream only when the relay has
    a failure."""
    plain = chat_chunk(index=0, delta={"content": "partial"})

    def relayed(chunk: bytes) -> SSERelay:
        relay = SSERelay("/v1/chat/completions", ClientThatLeft(), stream_rewrites=(), captured_stream=captured_stream)
        with pytest.raises(ConnectionResetError):
            asyncio.run(relay.feed(chunk))
        return relay

    # The write of the frames before the failure raises, so the relay does not keep the failure.
    after_a_frame = relayed(plain + plain + failure)
    assert after_a_frame.error is None and after_a_frame.stream_error is None
    # The relay reads a frame before it writes it: a failure in the first frame counts.
    assert relayed(failure + plain).error is not None

    sink = WrittenFrames()
    relay = SSERelay("/v1/chat/completions", sink, stream_rewrites=(), captured_stream=captured_stream)
    asyncio.run(relay.feed(plain + plain + failure + plain))
    assert sink.written == [plain + plain, failure + plain]
    assert relay.error is not None


def test_chat_completion_receipt_follows_usage_without_replacing_it() -> None:
    usage = {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}
    usage_frame = f'data: {json.dumps({"choices": [], "usage": usage})}\n\n'.encode()
    terminal = b"data: [DONE]\n\n"

    receipt_frame, done_frame = receipt_sse_events("/v1/chat/completions", {}, terminal, "record-usage")

    assert done_frame == terminal
    receipt = json.loads(receipt_frame.removeprefix(b"data: ").strip())
    assert receipt["choices"] == []
    assert receipt["reef"] == {"agent_record_id": "record-usage"}
    assert "usage" not in receipt

    latest_usage = None
    for frame in (usage_frame, receipt_frame):
        event = json.loads(frame.removeprefix(b"data: ").strip())
        if event.get("usage") is not None:
            latest_usage = event["usage"]
    assert latest_usage == usage
