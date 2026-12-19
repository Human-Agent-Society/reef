from __future__ import annotations

import json

from reef_client.provider_protocol import SSEFrameDecoder
from tests.support.sse_streams import OPENAI_SSE, FakeStream

from reef.inference.api.streaming import (
    aggregate_sse_text,
    chat_completion_chunk_identity,
    is_terminal_sse_event,
    receipt_sse_events,
    stream_record,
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
    assert is_terminal_sse_event("/v1/chat/completions", frames[-1])
    identity = chat_completion_chunk_identity(frames[0])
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
    assert not is_terminal_sse_event("/v1/responses", delta)
    assert is_terminal_sse_event("/v1/responses", terminal)
    assert is_terminal_sse_event("/v1/responses", b'data: {"type":"response.incomplete"}\n\n')
    assert not is_terminal_sse_event("/v1/responses", b'data: {"type":"response.failed"}\n\n')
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
    assert is_terminal_sse_event("/v1/messages", terminal)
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
