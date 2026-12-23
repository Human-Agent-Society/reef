"""Shared streaming protocol contracts for native chat handlers."""

import json

import pytest

from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
    _AnthropicEventWriter,
    _OpenAIChunkWriter,
    sse_failure,
    stream_error_frame,
)


@pytest.mark.unit
def test_an_anthropic_stream_writer_refuses_a_negative_input_count() -> None:
    with pytest.raises(ValueError, match="input token count"):
        _AnthropicEventWriter("message", model="model", input_tokens=-1)


@pytest.mark.unit
def test_a_streamed_tool_delta_refuses_an_empty_name() -> None:
    with pytest.raises(ValueError, match="tool-call name must be a nonempty string"):
        StreamedToolCall(0, "", "{}")


@pytest.mark.parametrize("index,arguments", [(-1, "{}"), (0.5, "{}"), (True, "{}"), (0, {})])
def test_a_streamed_tool_delta_requires_a_valid_position_and_string_fragment(index, arguments):
    with pytest.raises(ValueError):
        StreamedToolCall(index, None, arguments)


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
