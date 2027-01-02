"""The vLLM chat facade answers from the exact samples of ``/inference/v1/generate``."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections.abc import AsyncGenerator
from functools import partial
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder, fold_stream, stream_events

from reef.core.errors import UpstreamStatusError, inference_aborted
from reef.harness.capture import call_answered
from reef.inference import native_stream
from reef.inference.api.streaming import stream_record
from reef.inference.chat_streaming import sse_failure
from reef.inference.engines.vllm import chat as vllm_chat
from reef.inference.engines.vllm.chat import (
    IncrementalTokenDecoder,
    ParsedToolCall,
    VLLMGenerateClient,
    VLLMInferenceHandler,
    VLLMStreamCapture,
    VLLMToolCallParser,
)
from reef.inference.http import HttpInferenceHandler
from reef.inference.types import InferenceArtifact, InferenceStream, full_weight_name
from tests.support.tokenizers import FakeTokenizer, TemplateTokenizer
from tests.support.training_capture import assert_captured


class FixedParserClient(VLLMGenerateClient):
    """The vLLM client with one injected tool parser; remembers what the handler asked for."""

    def __init__(self, parser) -> None:
        self.parser = parser
        self.inputs: dict[str, object] = {}

    def tool_parser(self, tools, parser_name, tokenizer):
        self.inputs.update(tools=tools, parser_name=parser_name, tokenizer=tokenizer)
        return self.parser


def live_artifact() -> InferenceArtifact:
    return InferenceArtifact("artifact:engine:6")


#: An assistant tool call as a request carries it, and as the chat template takes it: with object arguments.
TOOL_CALL = {"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}
RENDERED_TOOL_CALL = {"id": "c", "type": "function", "function": {"name": "read", "arguments": {}}}


def generate_response(*, finish_reason="stop", stop_reason=None, token_ids=None, logprobs=None):
    if token_ids is None:
        token_ids = [20, 21]
    if logprobs is None:
        default_probs = [-0.25, -0.5]
        logprobs = [default_probs[index] if index < len(default_probs) else -0.1 for index in range(len(token_ids))]
    content = [
        {"token": f"token_id:{token_id}", "logprob": logprob, "bytes": None}
        for token_id, logprob in zip(token_ids, logprobs, strict=True)
    ]
    choice = {"index": 0, "token_ids": token_ids, "logprobs": {"content": content}, "finish_reason": finish_reason}
    if stop_reason is not None:
        choice["stop_reason"] = stop_reason
    return {
        "request_id": "generate-tokens-1",
        "model": "served-model",
        "choices": [choice],
        "usage": {"prompt_tokens": 2, "completion_tokens": len(token_ids), "total_tokens": 2 + len(token_ids)},
    }


def stream_events_for(body):
    """Split a buffered vLLM generate body into incremental ``output_mode='tokens'`` SSE events."""
    choice = body["choices"][0]
    token_ids = choice["token_ids"]
    entries = choice["logprobs"]["content"]
    request_id = body.get("request_id")
    finish_reason = choice["finish_reason"]
    stop_reason = choice.get("stop_reason")
    usage = body.get("usage")
    if not token_ids:
        terminal_choice = {"index": 0, "token_ids": [], "logprobs": None, "finish_reason": finish_reason}
        if stop_reason is not None:
            terminal_choice["stop_reason"] = stop_reason
        return [
            {
                "request_id": request_id,
                "output_mode": "tokens",
                "choices": [terminal_choice],
                "usage": usage,
            }
        ]
    events = []
    for index, (token_id, entry) in enumerate(zip(token_ids, entries, strict=True)):
        is_last = index == len(token_ids) - 1
        event_choice = {
            "index": 0,
            "token_ids": [token_id],
            "logprobs": {"content": [{"token_id": token_id, "logprob": entry["logprob"]}]},
            "finish_reason": finish_reason if is_last else None,
        }
        if is_last and stop_reason is not None:
            event_choice["stop_reason"] = stop_reason
        event = {
            "request_id": request_id,
            "output_mode": "tokens",
            "choices": [event_choice],
        }
        if is_last and usage is not None:
            event["usage"] = usage
        events.append(event)
    return events


async def serve(handler_body, run, *, events_for=stream_events_for, pinned=None):
    """Run ``run(base_url, requests)`` against a fake engine answering JSON or incremental SSE."""
    received = []

    async def generate(request):
        assert request.path == "/inference/v1/generate"
        payload = await request.json()
        if pinned:
            assert request.headers["x-reef-served-model"] == pinned and "model" not in payload
        received.append(payload)
        body = handler_body(payload) if callable(handler_body) else handler_body
        if not payload.get("stream"):
            return web.json_response(body)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for event in events_for(body):
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/inference/v1/generate", generate)
    server = TestServer(app)
    await server.start_server()
    try:
        return await run(str(server.make_url("")).rstrip("/"), received)
    finally:
        await server.close()


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.lists(st.tuples(st.integers(1, 65535), st.integers(-1000, 0).map(lambda n: n / 100)), min_size=1, max_size=8),
    st.sampled_from(["stop", "length", "abort"]),
)
@example([(20, -0.25), (21, -0.5)], "stop")
@example([(20, -0.1), (21, -0.3)], "length")
@example([(20, -0.4)], "abort")
@example([], "abort")
def test_native_samples_survive_pinned_and_live_streams_in_both_protocols(sample, finish_reason):
    ids = [token for token, _ in sample]
    probabilities = [probability for _, probability in sample]
    response = generate_response(finish_reason=finish_reason, token_ids=ids, logprobs=probabilities)
    captured = VLLMGenerateClient().parse(response)
    assert captured.output_ids == ids and captured.rollout_log_probs == probabilities
    pinned = InferenceArtifact("artifact-A", served_model=full_weight_name("/remote/model", "engine:6"))
    messages = [{"role": "user", "content": "hello"}]
    limit = max(2, len(ids))

    async def check(artifact):
        async def run(base_url, received):
            tokenizer = FakeTokenizer()
            handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
            for path in ("/v1/chat/completions", "/v1/messages"):
                openai = path == "/v1/chat/completions"
                payload = {"model": "served-model", "messages": messages, "logprobs": True, "return_token_ids": True}
                if openai:
                    payload.update(max_completion_tokens=limit, temperature=0.7, top_logprobs=1)
                else:
                    payload["max_tokens"] = limit
                if artifact.served_model:
                    payload = handler.address_model(payload, artifact.served_model)
                    assert payload["model"] == "model"
                buffered = await handler.inference(artifact, path, dict(payload))
                stream = await handler.inference_stream(artifact, path, {**payload, "stream": True})
                frames = [frame async for frame in stream.chunks]
                recorded = stream.record_response
                assert recorded is not None
                assert_captured(recorded)
                assert_captured(buffered)
                assert stream.headers["Content-Type"].startswith("text/event-stream")
                assert inference_aborted(recorded) is inference_aborted(buffered) is (finish_reason == "abort")
                assert call_answered(200, fold_stream(stream_events(frames)), streamed=True) is (
                    finish_reason != "abort"
                )
                for answer in (buffered, recorded):
                    result = answer["choices"][0] if openai else answer
                    assert result["token_ids"] == ids
                    if ids:
                        assert [entry["logprob"] for entry in result["logprobs"]["content"]] == probabilities
                if openai:
                    assert tokenizer.rendered_messages == (messages, {})
                    assert received == [
                        {
                            "token_ids": [10, 11],
                            "sampling_params": {"max_tokens": limit, "temperature": 0.7, "logprobs": 1},
                            "stream": streaming,
                        }
                        for streaming in (False, True)
                    ]
                    choice = buffered["choices"][0]
                    other = recorded["choices"][0]
                    assert choice["finish_reason"] == other["finish_reason"] == finish_reason
                    assert choice["logprobs"] == other["logprobs"]
                    assert (
                        choice["meta_info"]
                        == other["meta_info"]
                        == {
                            "request_id": "generate-tokens-1",
                            "finish_reason": finish_reason,
                            "usage": response["usage"],
                        }
                    )
                    if ids:
                        labels = [f"<{token}>" for token in ids]
                        assert (
                            choice["message"] == other["message"] == {"role": "assistant", "content": "".join(labels)}
                        )
                        assert [entry["token"] for entry in choice["logprobs"]["content"]] == labels
                else:
                    assert buffered["logprobs"] == recorded["logprobs"]
                    assert buffered["stop_reason"] == recorded["stop_reason"]
                    assert buffered.get("meta_info") == recorded.get("meta_info")
                    events = [
                        json.loads(line[6:]) for line in b"".join(frames).splitlines() if line.startswith(b"data: ")
                    ]
                    (delta,) = [event for event in events if event["type"] == "message_delta"]
                    for key in ("token_ids", "logprobs"):
                        assert delta[key] == recorded[key]

        await serve(response, run, pinned=artifact.served_model)

    asyncio.run(check(live_artifact()))
    asyncio.run(check(pinned))


@pytest.mark.integration
def test_vllm_facade_renders_content_of_text_parts_as_one_string() -> None:
    """pi sends each user message as a list of text parts, which a chat template takes as one string."""

    def parts(*values: str):
        return [{"type": "text", "text": value} for value in values]

    messages = [
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": parts("Go.", "¿Qué?")},
        {"role": "assistant", "content": parts("One.", "Two.")},
        {"role": "user", "content": "On."},
        {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
        {"role": "tool", "tool_call_id": "c", "content": parts("42")},
    ]
    rendered = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Go.\n¿Qué?"},
        {"role": "assistant", "content": "One.\nTwo."},
        {"role": "user", "content": "On."},
        {"role": "assistant", "content": None, "tool_calls": [RENDERED_TOOL_CALL]},
        {"role": "tool", "tool_call_id": "c", "content": "42"},
    ]

    async def run(base_url, received) -> None:
        tokenizer = FakeTokenizer()
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
        for history in (messages, [{**messages[0], "role": "system", "content": parts("Be brief.")}, *messages[1:]]):
            response = await backend.inference(
                live_artifact(),
                "/v1/chat/completions",
                {"model": "served-model", "messages": history, "max_completion_tokens": 2},
            )
            assert tokenizer.rendered_messages == (rendered, {})
            assert response["choices"][0]["message"]["content"] == "<20><21>"

    asyncio.run(serve(generate_response(), run))


@pytest.mark.property
def test_vllm_refuses_invalid_parts_in_every_position_before_rendering() -> None:
    async def run() -> None:
        tokenizer = FakeTokenizer()
        backend = VLLMInferenceHandler("http://127.0.0.1:9", model_path="model", tokenizer=tokenizer)
        valid = [{"type": "text", "text": str(i)} for i in range(3)]
        invalid = [
            {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}},
            {"type": "image_url"},
            {"type": "text"},
            {"type": "text", "text": 7},
        ]
        variants = [[*valid[:index], part, *valid[index:]] for part in invalid for index in range(len(valid) + 1)]
        for content in ([], *variants, *([part] for part in invalid)):
            with pytest.raises(ValueError, match="text-only message content"):
                await backend.inference(
                    live_artifact(),
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": content}], "max_completion_tokens": 2},
                )
            assert not getattr(tokenizer, "rendered_messages", None)

    asyncio.run(run())


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(st.lists(st.integers(1, 128), min_size=2, max_size=6))
@example([20, 21])
def test_missing_probability_at_any_position_is_upstream_failure_and_recovery_keeps_exact_samples(ids):
    valid = generate_response(token_ids=ids)
    replies = []
    for index in range(len(ids)):
        damaged = generate_response(token_ids=ids)
        damaged["choices"][0]["logprobs"]["content"].pop(index)
        replies.append(damaged)
    replies.append(valid)

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": len(ids),
            "return_token_ids": True,
        }
        for _ in ids:
            with pytest.raises(UpstreamStatusError, match="one log probability per sampled token") as failure:
                await backend.inference(live_artifact(), "/v1/chat/completions", dict(body))
            assert failure.value.status == 502 and failure.value.is_unusable_answer
        restored = await backend.inference(live_artifact(), "/v1/chat/completions", dict(body))
        assert restored["choices"][0]["token_ids"] == ids
        assert not replies

    asyncio.run(serve(lambda _: replies.pop(0), run))


@pytest.mark.integration
def test_vllm_sampling_params_and_adapter_selection_use_vllm_names() -> None:
    client = VLLMGenerateClient()
    sampling = client.sampling_params(
        {
            "max_tokens": 7,
            "temperature": 0.3,
            "seed": 11,
            "stop": ["\n"],
            "vllm_sampling_params": {"min_tokens": 2},
        },
        {"max_tokens": 512, "top_k": 0, "temperature": 0.6},
    )
    assert sampling == {"max_tokens": 7, "temperature": 0.3, "seed": 11, "stop": ["\n"], "top_k": 0, "min_tokens": 2}

    payload = client.payload(
        {"lora_path": "scenario-a:engine:9", "rid": "req-1", "top_logprobs": 3},
        [1, 2],
        sampling,
        stream=False,
    )
    assert payload == {
        "token_ids": [1, 2],
        "sampling_params": {**sampling, "logprobs": 3},
        "stream": False,
        "model": "scenario-a:engine:9",
        "request_id": "req-1",
    }
    unaddressed = client.payload({}, [1], sampling, stream=False)
    assert "model" not in unaddressed
    assert unaddressed["sampling_params"]["logprobs"] == 0


@pytest.mark.property
def test_sampling_truncation_is_checked_after_request_and_engine_precedence():
    client = VLLMGenerateClient()
    safe = {"top_p": 1.0, "top_k": -1, "min_p": 0}
    expected = {"max_tokens": 4, **safe, "temperature": 1.0}
    for field, bad in (("top_p", 0.9), ("top_k", 20), ("min_p", 0.1)):
        truncated = {field: bad}
        for request, defaults in (
            ({}, truncated),
            (truncated, {}),
            ({"vllm_sampling_params": truncated}, {}),
            ({**safe, "vllm_sampling_params": truncated}, {}),
        ):
            with pytest.raises(ValueError, match="after top-p, top-k and min-p"):
                client.sampling_params({"max_tokens": 4, **request}, defaults)
        assert client.sampling_params({"max_tokens": 4, **safe}, {"temperature": 1.0, **truncated}) == expected
        assert (
            client.sampling_params({"max_tokens": 4, **truncated, "vllm_sampling_params": safe}, {"temperature": 1.0})
            == expected
        )


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(st.lists(st.integers(1, 500), min_size=1, max_size=12))
@example([20, 21])
def test_one_event_per_token_in_both_incremental_protocols_without_requested_logprobs(ids):
    async def run(base_url, received):
        handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        labels = [f"<{token}>" for token in ids]
        for path in ("/v1/chat/completions", "/v1/messages"):
            stream = await handler.inference_stream(
                live_artifact(),
                path,
                {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": len(ids)},
            )
            assert received[-1]["stream"] is True
            wire = b"".join([chunk async for chunk in stream.chunks])
            assert_captured(stream.record_response)
            if path == "/v1/chat/completions":
                frames = SSEFrameDecoder().feed(wire)
                assert frames[-1] == b"data: [DONE]\n\n"
                events = [json.loads(frame[6:]) for frame in frames[:-1]]
                assert [event["choices"][0]["delta"] for event in events] == [
                    {"role": "assistant"},
                    *({"content": label} for label in labels),
                    {},
                ]
                assert events[-1]["choices"][0]["finish_reason"] == "stop"
                assert {event["id"] for event in events} == {stream.record_response["id"]}
            else:
                kinds = [line[7:] for line in wire.decode().splitlines() if line.startswith("event: ")]
                assert kinds == [
                    "message_start",
                    "content_block_start",
                    *(["content_block_delta"] * len(ids)),
                    "content_block_stop",
                    "message_delta",
                    "message_stop",
                ]
                assert stream.record_response["content"] == [{"type": "text", "text": "".join(labels)}]

    asyncio.run(serve(generate_response(token_ids=ids), run))


@pytest.mark.property
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_all_chunk_sizes_and_inline_thresholds_preserve_the_single_event_wire_format(monkeypatch, path):
    events = stream_events_for(generate_response(token_ids=[20, 21, 22, 23, 24, 25]))
    encoded = [f"data: {json.dumps(event)}\n\n".encode() for event in events] + [b"data: [DONE]\n\n"]
    monkeypatch.setattr(native_stream, "stream_ids", lambda: ("chat-1", "msg-1", 1))
    decodes: list[int] = []
    to_thread = asyncio.to_thread

    async def counted(function, *arguments):
        if function.__name__ == "decode_steps":
            decodes.append(len(arguments[0]))
        return await to_thread(function, *arguments)

    monkeypatch.setattr(vllm_chat.asyncio, "to_thread", counted)

    async def streamed(size: int) -> list[bytes]:
        async def chunks():
            for start in range(0, len(encoded), size):
                yield b"".join(encoded[start : start + size])

        async def fake_inference_stream(self, artifact, target_path, payload):
            return InferenceStream(status=200, headers={}, chunks=chunks(), close=noop)

        async def noop() -> None:
            return

        monkeypatch.setattr(HttpInferenceHandler, "inference_stream", fake_inference_stream)
        backend = VLLMInferenceHandler("http://127.0.0.1:1", model_path="model", tokenizer=FakeTokenizer())
        body = {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 9}
        stream = await backend.inference_stream(live_artifact(), path, body)
        return [chunk async for chunk in stream.chunks]

    baseline = asyncio.run(streamed(1))
    for threshold in (0, 1, 3, 5, 6, 16):
        monkeypatch.setattr(vllm_chat, "MAX_INLINE_DECODE_TOKENS", threshold)
        for size in range(1, len(events) + 1):
            decodes.clear()
            chunks = asyncio.run(streamed(size))
            assert b"".join(chunks) == b"".join(baseline)
            if size > 1:
                assert len(chunks) < len(baseline)
            lengths = [min(size, len(events) - start) for start in range(0, len(events), size)]
            assert decodes == [length for length in lengths if length > threshold]


@pytest.mark.property
@pytest.mark.parametrize("error", [ValueError("no such token"), RuntimeError("the tokenizer broke")])
@pytest.mark.parametrize(
    "failing", [(vllm_chat.IncrementalTokenDecoder, "push_locked"), (vllm_chat.VLLMStreamCapture, "accept")]
)
def test_failure_at_every_event_preserves_exactly_the_preceding_frames_across_chunk_sizes(
    monkeypatch: pytest.MonkeyPatch, error: Exception, failing: tuple[type, str]
) -> None:
    events = stream_events_for(generate_response(token_ids=[20, 21, 22, 23]))
    encoded = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    monkeypatch.setattr(native_stream, "stream_ids", lambda: ("chat-1", "msg-1", 1))
    step = getattr(*failing)
    steps = 0

    def failing_step(self, value):
        nonlocal steps
        steps += 1
        if steps == failure_index:
            raise error
        return step(self, value)

    monkeypatch.setattr(*failing, failing_step)

    async def streamed(size: int) -> tuple[bytes, BaseException | None]:
        async def chunks():
            for start in range(0, len(encoded), size):
                yield b"".join(encoded[start : start + size])

        async def noop() -> None:
            return

        async def fake_inference_stream(self, artifact, target_path, payload):
            return InferenceStream(status=200, headers={}, chunks=chunks(), close=noop)

        monkeypatch.setattr(HttpInferenceHandler, "inference_stream", fake_inference_stream)
        backend = VLLMInferenceHandler("http://127.0.0.1:1", model_path="model", tokenizer=FakeTokenizer())
        body = {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 9}
        stream = await backend.inference_stream(live_artifact(), "/v1/chat/completions", body)
        received = b""
        try:
            async for chunk in stream.chunks:
                received += chunk
        except Exception as raised:
            return received, raised
        return received, None

    for failure_index in range(1, len(encoded) + 1):
        steps = 0
        received, raised = asyncio.run(streamed(1))
        assert raised is error
        texts = [
            choice["delta"]["content"]
            for frame in received.split(b"\n\n")
            if frame.startswith(b"data: {")
            for choice in json.loads(frame[6:]).get("choices", ())
            if choice.get("delta", {}).get("content")
        ]
        assert texts == [f"<{20 + index}>" for index in range(failure_index - 1)]
        for size in range(2, len(encoded) + 1):
            steps = 0
            assert asyncio.run(streamed(size)) == (received, error)


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.integers(0xD800, 0xDFFF).map(chr), st.text(max_size=12))
@example("\ud800", "")
def test_surrogates_anywhere_in_model_names_fail_before_an_upstream_connection(invalid, text):
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        payload = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 9}
        for model in (invalid + text, text + invalid, text + invalid + text):
            with pytest.raises(UnicodeEncodeError):
                await backend.inference_stream(live_artifact(), "/v1/chat/completions", {**payload, "model": model})
        assert received == []
        assert (await backend.inference(live_artifact(), "/v1/chat/completions", {**payload, "model": text or "m"}))[
            "choices"
        ]

    asyncio.run(serve(generate_response(), run))


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.one_of(st.lists(st.integers(), max_size=4), st.booleans(), st.integers(), st.text()).map(json.dumps))
@example("{not-json")
@example("[]")
def test_invalid_anthropic_tool_inputs_fail_both_buffered_and_streamed_without_a_record(arguments):
    class FakeVLLMParser:
        def extract_tool_calls(self, text: str, request):
            return SimpleNamespace(
                tools_called=True,
                content=None,
                tool_calls=[SimpleNamespace(function=SimpleNamespace(name="bash", arguments=arguments))],
            )

    async def run(base_url, received):
        backend = VLLMInferenceHandler(
            base_url,
            model_path="model",
            tokenizer=FakeTokenizer(),
            tool_call_parser="hermes",
            client=FixedParserClient(VLLMToolCallParser(FakeVLLMParser(), object())),
        )
        payload = {
            "model": "served-model",
            "messages": [{"role": "user", "content": "run"}],
            "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
            "max_tokens": 2,
        }
        with pytest.raises(UpstreamStatusError) as failure:
            await backend.inference(live_artifact(), "/v1/messages", dict(payload))
        assert failure.value.status == 502 and failure.value.is_unusable_answer
        stream = await backend.inference_stream(live_artifact(), "/v1/messages", {**payload, "stream": True})
        body = bytearray()
        try:
            with pytest.raises(ValueError, match="completed tool-call arguments"):
                async for chunk in stream.chunks:
                    body.extend(chunk)
        finally:
            await stream.close()
        assert b"event: message_start" in body
        assert b"event: error" in body
        assert b"message_stop" not in body
        assert any(sse_failure(frame) is not None for frame in bytes(body).split(b"\n\n"))
        assert stream.record_response is None

    asyncio.run(serve(generate_response(), run))


@pytest.mark.property
@settings(deadline=None, max_examples=5)
@given(st.text(min_size=1, max_size=24))
@example("README.md")
def test_extracted_tool_arguments_survive_all_finish_reasons_in_both_protocols(path):
    arguments = json.dumps({"path": path}, separators=(",", ":"))

    class FakeVLLMParser:
        def __init__(self) -> None:
            self.calls = 0

        def extract_tool_calls(self, text, request):
            self.calls += 1
            return SimpleNamespace(
                tools_called=True,
                tool_calls=[SimpleNamespace(function=SimpleNamespace(name="read", arguments=arguments))],
                content="",
            )

    fake = FakeVLLMParser()
    adapter = VLLMToolCallParser(fake, request=None)
    assert adapter.has_tool_call("<tool>...</tool>") is True
    remaining, calls = adapter.parse_non_stream("<tool>...</tool>")
    assert remaining == "" and [(call.name, call.parameters) for call in calls] == [("read", arguments)]
    assert fake.calls == 1

    async def run(base_url, received):
        factory = FixedParserClient(adapter)
        backend = VLLMInferenceHandler(
            base_url,
            model_path="model",
            tokenizer=FakeTokenizer(),
            tool_call_parser="hermes",
            client=factory,
        )
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
        unsupported = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        request = {"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": tools}
        for invoke in (unsupported.inference, unsupported.inference_stream):
            with pytest.raises(ValueError, match="tool_call_parser"):
                await invoke(live_artifact(), "/v1/chat/completions", dict(request))
        assert not received
        response = await backend.inference(
            live_artifact(),
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "read it"}], "tools": tools, "max_tokens": 2},
        )
        assert factory.inputs["tools"] == tools and factory.inputs["parser_name"] == "hermes"
        message = response["choices"][0]["message"]
        assert message["content"] is None
        assert [call["function"] for call in message["tool_calls"]] == [{"name": "read", "arguments": arguments}]
        # A parser reads a call that the token limit cut short too: only ``stop`` becomes ``tool_calls``, so the
        # client hears ``length`` and does not run half of a call.
        expected_finish_reason = "tool_calls" if finish_reason == "stop" else finish_reason
        assert response["choices"][0]["finish_reason"] == expected_finish_reason
        assert_captured(response)

        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/messages",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "read it"}],
                "tools": [{"name": "read", "input_schema": {"type": "object"}}],
                "max_tokens": 2,
                "stream": True,
            },
        )
        frames = [frame async for frame in stream.chunks]
        assert b"message_stop" in frames[-1]
        assert_captured(stream.record_response)
        expected_stop_reason = {"stop": "tool_use", "abort": "end_turn", "length": "max_tokens"}[finish_reason]
        assert stream.record_response["stop_reason"] == expected_stop_reason
        assert inference_aborted(stream.record_response) is (finish_reason == "abort")
        (tool,) = stream.record_response["content"]
        assert (tool["type"], tool["name"], tool["input"]) == ("tool_use", "read", {"path": path})

    for finish_reason in ("stop", "abort", "length"):
        asyncio.run(serve(generate_response(finish_reason=finish_reason), run))


# The prompts that Qwen3-8B's chat template (a hybrid that opens no <think> by default) and Qwen3.5-9B's (which
# opens one by default) render for one user message, by the request's enable_thinking.
QWEN3_PROMPTS = {
    True: "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
    False: "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
}
QWEN3_5_PROMPTS = {
    True: "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    False: QWEN3_PROMPTS[False],
}


def text_response(tokenizer: TemplateTokenizer, reply: str) -> dict:
    """A vLLM generate response whose sampled tokens decode to ``reply``."""
    token_ids = tokenizer.encode(reply)
    body = generate_response()
    body["choices"][0]["token_ids"] = token_ids
    body["choices"][0]["logprobs"]["content"] = [
        {"token": f"token_id:{token_id}", "logprob": -0.1, "bytes": None} for token_id in token_ids
    ]
    return body


async def buffered_and_streamed_messages(backend: VLLMInferenceHandler, **options) -> tuple[dict, dict]:
    """The message of one chat request answered buffered, and the message that the client folds from its stream."""
    payload = {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], **options}
    buffered = await backend.inference(live_artifact(), "/v1/chat/completions", dict(payload))
    stream = await backend.inference_stream(live_artifact(), "/v1/chat/completions", {**payload, "stream": True})
    streamed = fold_stream(stream_events([frame async for frame in stream.chunks]))
    assert streamed is not None
    return buffered["choices"][0]["message"], streamed["choices"][0]["message"]


@pytest.mark.property
def test_reasoning_state_resets_between_requests_and_forced_mode_takes_priority(caplog):
    raw = {"role": "assistant", "content": "plan</think>answer"}
    split = {"role": "assistant", "content": "answer", "reasoning_content": "plan"}

    async def run(base_url, received):
        for templates in (QWEN3_PROMPTS, QWEN3_5_PROMPTS):
            for forced in (None, True, False):
                backend = VLLMInferenceHandler(
                    base_url, model_path="model", tokenizer=TemplateTokenizer(templates), force_reasoning=forced
                )
                caplog.clear()
                for enabled in (True, False, True):
                    options = {"chat_template_kwargs": {"enable_thinking": enabled}}
                    with caplog.at_level("WARNING", logger="reef.core.reasoning"):
                        buffered, streamed = await buffered_and_streamed_messages(backend, **options)
                    opened = enabled and templates is QWEN3_5_PROMPTS
                    expected = split if (opened if forced is None else forced) else raw
                    assert buffered == streamed == expected
                if templates is QWEN3_PROMPTS and forced is None:
                    assert len(caplog.records) == 1 and "generate-tokens-1" in caplog.text

    asyncio.run(serve(text_response(TemplateTokenizer(QWEN3_PROMPTS), "plan</think>answer"), run))


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(st.text(alphabet="abcé🚀", min_size=1, max_size=10))
@example("plan")
def test_parser_receives_every_character_of_the_unsplit_call_after_a_nonreasoning_prompt(prefix):
    class RecordingParser:
        def __init__(self) -> None:
            self.texts: list[str] = []

        def has_tool_call(self, text):
            self.texts.append(text)
            return True

        def parse_non_stream(self, text):
            self.texts.append(text)
            return prefix, [ParsedToolCall(name="read", parameters="{}")]

    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)
    parser = RecordingParser()

    async def run(base_url, received):
        backend = VLLMInferenceHandler(
            base_url,
            model_path="model",
            tokenizer=tokenizer,
            tool_call_parser="hermes",
            client=FixedParserClient(parser),
        )
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
        return await buffered_and_streamed_messages(backend, tools=tools)

    text = prefix + "<tool_call>{}"
    messages = asyncio.run(serve(text_response(tokenizer, text), run))
    assert len(parser.texts) >= 2 and set(parser.texts) == {text}
    for message in messages:
        assert "reasoning_content" not in message
        assert message["content"] == prefix and [call["function"]["name"] for call in message["tool_calls"]] == [
            "read"
        ]


@pytest.mark.integration
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_gated_http_stream_records_complete_delivery_only_and_disconnect_releases_upstream(monkeypatch, path):
    async def run() -> None:
        upstream_closed = asyncio.Event()
        original_inference_stream = HttpInferenceHandler.inference_stream

        async def tracking_inference_stream(self, artifact, path, payload):
            upstream = await original_inference_stream(self, artifact, path, payload)
            original_close = upstream.close

            async def tracked_close() -> None:
                upstream_closed.set()
                await original_close()

            upstream.close = tracked_close
            return upstream

        monkeypatch.setattr(HttpInferenceHandler, "inference_stream", tracking_inference_stream)

        release_next = asyncio.Event()
        usage = {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}

        async def generate(request):
            payload = await request.json()
            assert payload["stream"] is True
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            first, second = stream_events_for({**generate_response(), "request_id": "gen-gated-1"})
            second.pop("usage")
            second["choices"][0]["finish_reason"] = None
            await response.write(f"data: {json.dumps(first)}\n\n".encode())
            await asyncio.wait_for(release_next.wait(), timeout=60.0)
            terminal = {
                "request_id": "gen-gated-1",
                "output_mode": "tokens",
                "choices": [{"index": 0, "token_ids": [], "logprobs": None, "finish_reason": "stop"}],
            }
            usage_only = {
                "request_id": "gen-gated-1",
                "output_mode": "tokens",
                "choices": [],
                "usage": usage,
            }

            try:
                for event in (second, terminal, usage_only):
                    await response.write(f"data: {json.dumps(event)}\n\n".encode())
                await response.write(b"data: [DONE]\n\n")
            except ConnectionError:
                pass
            return response

        app = web.Application()
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as server:
            backend = VLLMInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            request = {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
            interrupted = await backend.inference_stream(live_artifact(), path, request)
            chunks = interrupted.chunks.__aiter__()
            try:
                while b"<20>" not in await asyncio.wait_for(anext(chunks), timeout=60.0):
                    pass
                assert isinstance(chunks, AsyncGenerator)
                await asyncio.wait_for(chunks.aclose(), timeout=60.0)
                await asyncio.wait_for(upstream_closed.wait(), timeout=60.0)
                assert interrupted.record_response is None
            finally:
                release_next.set()
                await interrupted.close()
            release_next = asyncio.Event()
            upstream_closed.clear()
            stream = await backend.inference_stream(
                live_artifact(),
                path,
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2,
                    "logprobs": True,
                    "return_token_ids": True,
                    "stream": True,
                },
            )
            iterator = stream.chunks.__aiter__()
            seen: list[bytes] = []

            def has_visible_delta(frames: list[bytes]) -> bool:
                for frame in frames:
                    for line in frame.decode().splitlines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        payload = json.loads(line[6:])
                        if path == "/v1/chat/completions":
                            choices = payload.get("choices") or []
                            if choices and choices[0].get("delta", {}).get("content") == "<20>":
                                return True
                        elif payload.get("type") == "content_block_delta" and payload.get("delta") == {
                            "type": "text_delta",
                            "text": "<20>",
                        }:
                            return True
                return False

            try:
                while not has_visible_delta(seen):
                    seen.append(await asyncio.wait_for(anext(iterator), timeout=60.0))
                # The first token delta arrived while the server is still gated before chunk 2.
                assert stream.record_response is None
                release_next.set()
                while True:
                    try:
                        seen.append(await asyncio.wait_for(anext(iterator), timeout=60.0))
                    except StopAsyncIteration:
                        break
            finally:
                release_next.set()
                await stream.close()
            assert upstream_closed.is_set() and interrupted.record_response is None
        body = b"".join(seen)
        recorded = stream_record(stream, body, complete=True)
        assert recorded["stream_delivery"]["complete"] is True
        if path == "/v1/chat/completions":
            assert body.endswith(b"data: [DONE]\n\n")
            choice = recorded["choices"][0]
            assert choice["message"] == {"role": "assistant", "content": "<20><21>"}
            assert choice["token_ids"] == [20, 21]
            assert [entry["logprob"] for entry in choice["logprobs"]["content"]] == [-0.25, -0.5]
            assert choice["finish_reason"] == "stop"
            assert choice["meta_info"] == {"request_id": "gen-gated-1", "finish_reason": "stop", "usage": usage}
        else:
            assert body.decode().endswith('event: message_stop\ndata: {"type": "message_stop"}\n\n')
            assert recorded["content"] == [{"type": "text", "text": "<20><21>"}]
            assert recorded["token_ids"] == [20, 21]
            assert [entry["logprob"] for entry in recorded["logprobs"]["content"]] == [-0.25, -0.5]
            assert recorded["stop_reason"] == "end_turn"

    asyncio.run(run())


@pytest.mark.integration
def test_corrupt_engine_sequences_never_publish_a_record_and_the_next_stream_recovers():
    first, final = stream_events_for(generate_response())
    empty = stream_events_for(generate_response(token_ids=[]))[0]
    faults = (
        ([first], "without a finish reason"),
        (
            [{"request_id": "r1", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 0}}],
            "without a generation event",
        ),
        ([{"error": {"message": "engine boom", "type": "InternalServerError"}}], "engine boom"),
        ([final, empty], "after finish_reason"),
        (
            [
                {
                    "request_id": "r1",
                    "choices": [{"index": 0, "token_ids": [20], "logprobs": None, "finish_reason": None}],
                }
            ],
            "one log probability per sampled token",
        ),
        ([empty], "non-empty integer list"),
    )
    current = []

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        payload = {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        for path in ("/v1/chat/completions", "/v1/messages"):
            for events, message in faults:
                current[:] = events
                stream = await backend.inference_stream(live_artifact(), path, dict(payload))
                body = bytearray()
                try:
                    with pytest.raises(ValueError, match=message):
                        async for chunk in stream.chunks:
                            body.extend(chunk)
                finally:
                    await stream.close()
                assert b"[DONE]" not in body and b"message_stop" not in body
                assert any(sse_failure(frame) is not None for frame in bytes(body).split(b"\n\n"))
                assert stream.record_response is None
            current[:] = [first, final]
            restored = await backend.inference_stream(live_artifact(), path, dict(payload))
            frames = [frame async for frame in restored.chunks]
            assert restored.record_response and b"<20>" in b"".join(frames)

    asyncio.run(serve(generate_response(), run, events_for=lambda body: current))


@pytest.mark.property
def test_incremental_token_decoder_handles_split_utf8_and_sentencepiece_spaces() -> None:
    class ByteTokenizer:
        def decode(self, token_ids, *, skip_special_tokens=False):
            return bytes(token_ids).decode("utf-8", errors="replace")

    emoji_bytes = list("😀".encode())
    decoder = IncrementalTokenDecoder(ByteTokenizer(), threading.Lock())
    assert [decoder.push([byte]) for byte in emoji_bytes] == ["", "", "", "😀"]
    assert decoder.push([ord("!")]) == "!"

    class SentencePieceLikeTokenizer:
        pieces = {1: "a", 2: "▁", 3: "b", 4: "▁c"}

        def decode(self, token_ids, *, skip_special_tokens=False):
            return "".join(self.pieces[token] for token in token_ids).replace("▁", " ").lstrip(" ")

    sp_decoder = IncrementalTokenDecoder(SentencePieceLikeTokenizer(), threading.Lock())
    assert [sp_decoder.push([token]) for token in (1, 2, 3, 4)] == ["a", " ", "b", " c"]

    capture = VLLMStreamCapture()
    assert capture.accept({"request_id": "r1", "choices": []}) == ([], [])
    assert not capture.seen
    for tokenizer, tokens in (
        (ByteTokenizer(), list("aé猫😀!".encode())),
        (SentencePieceLikeTokenizer(), [1, 2, 3, 4]),
    ):
        expected = tokenizer.decode(tokens)
        for cut in range(1, len(tokens)):
            decoder = IncrementalTokenDecoder(tokenizer, threading.Lock())
            prefix = decoder.push(tokens[:cut])
            assert expected.startswith(prefix)
            assert prefix + decoder.push(tokens[cut:]) == expected


@pytest.mark.property
def test_read_failure_at_each_prefix_closes_upstream_once_without_a_terminal_frame(monkeypatch):
    events = stream_events_for(generate_response(token_ids=[20, 21, 22, 23]))
    closed = []

    async def run(path, message, prefix, failure):
        async def failing_chunks():
            for event in events[:prefix]:
                yield f"data: {json.dumps(event)}\n\n".encode()
            raise failure

        async def close_upstream() -> None:
            closed.append(True)

        async def fake_inference_stream(self, artifact, target_path, payload):
            return InferenceStream(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
                chunks=failing_chunks(),
                close=close_upstream,
            )

        monkeypatch.setattr(HttpInferenceHandler, "inference_stream", fake_inference_stream)

        backend = VLLMInferenceHandler("http://127.0.0.1:1", model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            path,
            {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        )
        frames = []
        with pytest.raises(type(failure)):
            async for frame in stream.chunks:
                frames.append(frame)
        assert closed == [True]
        assert stream.record_response is None
        wire = b"".join(frames)
        assert b"[DONE]" not in wire and b"message_stop" not in wire
        errors = [
            data["error"]
            for line in wire.splitlines()
            if line.startswith(b"data: ") and "error" in (data := json.loads(line[6:]))
        ]
        expected_type = "api_error" if path == "/v1/messages" else "server_error"
        assert errors == [{"type": expected_type, "message": message}]
        for index in range(len(events)):
            assert (f"<{20 + index}>".encode() in wire) is (index < prefix)

    for path in ("/v1/chat/completions", "/v1/messages"):
        for prefix in range(len(events)):
            for failure, message in (
                (aiohttp.ClientPayloadError("upstream dropped"), "upstream dropped"),
                (TimeoutError(), "the engine's stream timed out"),
            ):
                closed.clear()
                asyncio.run(run(path, message, prefix, failure))


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(st.integers(1, 400), st.sampled_from(["\u0800", "é", "€", "水"]), st.integers(1, 1000))
@example(200, "\u0800", 1000)
def test_decoder_bounds_windows_without_losing_spaces_or_multibyte_prefixes(spaces, character, length):
    from reef.inference.engines.vllm.chat import MAX_DECODE_WINDOW_TOKENS

    class TrackingSentencePieceTokenizer:
        def __init__(self) -> None:
            self.max_len = 0
            self.pieces = {1: "a", 2: "▁", 3: "b"}

        def decode(self, token_ids, *, skip_special_tokens=False):
            self.max_len = max(self.max_len, len(token_ids))
            return "".join(self.pieces[token] for token in token_ids).replace("▁", " ").lstrip(" ")

    for anchored in (True, False):
        tokenizer = TrackingSentencePieceTokenizer()
        decoder = IncrementalTokenDecoder(tokenizer, threading.Lock())
        tokens = ([1] if anchored else []) + [2] * spaces + [3]
        expected = ("a" + " " * spaces if anchored else "") + "b"
        assert "".join(decoder.push([token]) for token in tokens) == expected
        assert tokenizer.max_len <= 1 + int(anchored) + MAX_DECODE_WINDOW_TOKENS

    class TrackingByteTokenizer:
        def __init__(self) -> None:
            self.max_len = 0

        def decode(self, token_ids, *, skip_special_tokens=False):
            self.max_len = max(self.max_len, len(token_ids))
            return bytes(token_ids).decode("utf-8", errors="replace")

    byte_tokenizer = TrackingByteTokenizer()
    byte_decoder = IncrementalTokenDecoder(byte_tokenizer, threading.Lock())
    byte_tokens = [ord(" ")] * spaces + list(b"ok")
    byte_out = "".join(byte_decoder.push([token]) for token in byte_tokens)
    assert byte_out == (" " * spaces) + "ok"
    assert byte_tokenizer.max_len <= 1 + MAX_DECODE_WINDOW_TOKENS

    # ``push_now`` is ``push`` while the lock is free, and changes nothing while another thread holds it.
    lock = threading.Lock()
    waiting, pushed = (
        IncrementalTokenDecoder(TrackingByteTokenizer(), lock),
        IncrementalTokenDecoder(TrackingByteTokenizer(), threading.Lock()),
    )
    for token in b"a \xe2\x82\xac b":
        with lock:
            assert waiting.push_now([token]) is None
        assert waiting.push_now([token]) == pushed.push([token])
    assert waiting.token_ids == pushed.token_ids == list(b"a \xe2\x82\xac b")

    # Bytes that never complete a character grow the window. ``push_now`` refuses it past the limit, and changes nothing.
    growing = IncrementalTokenDecoder(TrackingByteTokenizer(), threading.Lock())
    for _ in range(MAX_DECODE_WINDOW_TOKENS + 1):
        assert growing.push_now([0x80]) == ""
    assert growing.push_now([0x80]) is None
    assert len(growing.token_ids) == MAX_DECODE_WINDOW_TOKENS + 1
    assert growing.push([0x80]) == ""

    utf8_tokenizer = TrackingByteTokenizer()
    utf8_decoder = IncrementalTokenDecoder(utf8_tokenizer, threading.Lock())
    utf8_text = character * length
    utf8_out = "".join(utf8_decoder.push([byte]) for byte in utf8_text.encode("utf-8"))
    assert utf8_out == utf8_text
    assert utf8_tokenizer.max_len <= 2 + MAX_DECODE_WINDOW_TOKENS

    assert utf8_decoder.token_ids == list(utf8_text.encode())


@pytest.mark.property
def test_tokenizer_thread_selection_tracks_lock_logprobs_and_inline_boundaries(monkeypatch):
    loop_threads: set[int] = set()
    decode_threads: set[int] = set()
    call_threads: set[int] = set()

    class ThreadRecordingTokenizer(FakeTokenizer):
        def decode(self, token_ids, *, skip_special_tokens=False):
            decode_threads.add(threading.get_ident())
            return super().decode(token_ids, skip_special_tokens=skip_special_tokens)

    async def fake_chunks():
        events = stream_events_for(generate_response(token_ids=[20] * count))
        yield b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)

    async def noop_close() -> None:
        return

    async def fake_inference_stream(self, artifact, target_path, payload):
        return InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            chunks=fake_chunks(),
            close=noop_close,
        )

    real_chat_call = VLLMInferenceHandler._chat_call

    def wrapped_chat_call(self, path, payload):
        call_threads.add(threading.get_ident())
        return real_chat_call(self, path, payload)

    monkeypatch.setattr(HttpInferenceHandler, "inference_stream", fake_inference_stream)
    monkeypatch.setattr(VLLMInferenceHandler, "_chat_call", wrapped_chat_call)

    async def run() -> None:
        loop_threads.add(threading.get_ident())
        backend = VLLMInferenceHandler("http://127.0.0.1:1", model_path="model", tokenizer=ThreadRecordingTokenizer())
        body = {
            "model": "served-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": count,
            "logprobs": logprobs,
        }
        stream = await backend.inference_stream(live_artifact(), "/v1/chat/completions", body)

        async def read() -> None:
            async for _ in stream.chunks:
                pass

        if held:
            # Block the first decode, leaving the event loop free to schedule another task.
            monkeypatch.setattr(backend, "reasoning_is_pre_opened", lambda prompt_ids: False)
            backend.decoding_lock.acquire()
            reading = asyncio.create_task(read())
            try:
                # The loop runs while the stream waits for the tokenizer.
                for _ in range(20):
                    await asyncio.sleep(0.01)
                assert not reading.done() and not decode_threads
            finally:
                backend.decoding_lock.release()
            await reading
        else:
            await read()
        assert stream.record_response is not None
        assert stream.record_response["choices"][0]["message"]["content"] == "<20>" * count

    threshold = vllm_chat.MAX_INLINE_DECODE_TOKENS
    for count in (1, threshold, threshold + 1):
        for logprobs in (False, True):
            for held in (False, True):
                decode_threads.clear()
                call_threads.clear()
                asyncio.run(run())
                assert call_threads and call_threads.isdisjoint(loop_threads)
                assert decode_threads
                inline = count <= threshold and not logprobs and not held
                assert bool(decode_threads & loop_threads) is inline


@pytest.mark.integration
def test_concurrent_render_and_decode_keep_independent_samples_and_request_ids(monkeypatch):
    rendering = threading.Event()
    release = threading.Event()

    class SlowRenderTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            if messages[0]["content"] == "long":
                rendering.set()
                release.wait(timeout=120.0)
            return super().apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs
            )

    async def run(base_url, received) -> None:
        backend = VLLMInferenceHandler(base_url, model_path="model")

        async def open_stream(content):
            return await backend.inference_stream(
                live_artifact(),
                "/v1/chat/completions",
                {"model": "served-model", "messages": [{"role": "user", "content": content}], "logprobs": True},
            )

        async def answer(stream):
            return fold_stream(stream_events([frame async for frame in stream.chunks]))

        live = await open_stream("short")
        second = await open_stream("second")
        slow = asyncio.create_task(open_stream("long"))
        try:
            assert await asyncio.to_thread(rendering.wait, 5.0)
            streamed = await asyncio.wait_for(asyncio.gather(answer(live), answer(second)), timeout=60.0)
            assert not slow.done(), "the other prompt still renders"
        finally:
            release.set()
        delayed = await slow
        answers = [*streamed, await answer(delayed)]
        assert len(received) == len(answers) == 3
        for index, (answer_body, stream) in enumerate(zip(answers, (live, second, delayed), strict=True)):
            assert answer_body["choices"][0]["message"]["content"] == f"<{20 + index}><21>"
            assert stream.record_response["choices"][0]["meta_info"]["request_id"] == f"request-{index}"

    tokenizer_factory = SimpleNamespace(from_pretrained=lambda path, trust_remote_code: SlowRenderTokenizer())

    class FastTokenizer:
        """A type distinct from our slow tokenizer for the prompt encoder check."""

    module = SimpleNamespace(
        AutoTokenizer=tokenizer_factory, PreTrainedTokenizerFast=FastTokenizer, PreTrainedTokenizerBase=FastTokenizer
    )
    monkeypatch.setitem(sys.modules, "transformers", module)
    samples = iter(range(3))

    def response(_):
        index = next(samples)
        return {**generate_response(token_ids=[20 + index, 21]), "request_id": f"request-{index}"}

    asyncio.run(serve(response, run))


@pytest.mark.integration
def test_cancelling_reasoning_detection_closes_the_http_stream_and_allows_the_next_call(monkeypatch):
    started, release = threading.Event(), threading.Event()
    closed = []
    real = HttpInferenceHandler.inference_stream

    async def track(self, *args, **kwargs):
        upstream = await real(self, *args, **kwargs)
        close = upstream.close

        async def tracked_close():
            closed.append(upstream)
            await close()

        upstream.close = tracked_close
        return upstream

    def blocking_pre_opened(prompt_ids):
        started.set()
        release.wait(timeout=60.0)
        return False

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        body = {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        with monkeypatch.context() as patch:
            patch.setattr(HttpInferenceHandler, "inference_stream", track)
            patch.setattr(backend, "reasoning_is_pre_opened", blocking_pre_opened)
            stream = await backend.inference_stream(live_artifact(), "/v1/chat/completions", dict(body))
            task = asyncio.create_task(anext(stream.chunks))
            try:
                assert await asyncio.to_thread(started.wait, 5.0)
                task.cancel()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert stream.record_response is None and len(closed) == 1
        buffered, streamed = await buffered_and_streamed_messages(backend)
        assert buffered == streamed == {"role": "assistant", "content": "<20><21>"}
        assert len(received) == 3

    asyncio.run(serve(generate_response(), run))


@pytest.mark.property
def test_matched_stops_and_tool_precedence_agree_on_the_wire_in_storage_and_after_folding():
    class FakeVLLMParser:
        def extract_tool_calls(self, text, request):
            return SimpleNamespace(
                tools_called=True,
                tool_calls=[SimpleNamespace(function=SimpleNamespace(name="lookup", arguments='{"q":"x"}'))],
                content="",
            )

    async def run(base_url, received):
        for tools in (False, True):
            options = {}
            payload = {"model": "served-model", "messages": [{"role": "user", "content": "search"}], "max_tokens": 32}
            if tools:
                options = {
                    "tool_call_parser": "hermes",
                    "client": FixedParserClient(VLLMToolCallParser(FakeVLLMParser(), request=None)),
                }
                payload["tools"] = [{"name": "lookup", "input_schema": {"type": "object"}}]
            backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer(), **options)
            for sequences in ([], ["STOP", "END"]):
                if sequences:
                    payload["stop_sequences"] = sequences
                buffered = await backend.inference(live_artifact(), "/v1/messages", dict(payload))
                stream = await backend.inference_stream(live_artifact(), "/v1/messages", {**payload, "stream": True})
                events = list(stream_events([frame async for frame in stream.chunks]))
                (delta,) = [event["delta"] for event in events if event.get("type") == "message_delta"]
                matched = reason if finish == "stop" and reason in sequences else None
                expected = {"abort": "end_turn", "length": "max_tokens", "stop": "end_turn"}[finish]
                if finish == "stop" and (matched or tools):
                    expected = "tool_use" if tools else "stop_sequence"
                for result in (buffered, stream.record_response, delta, fold_stream(events)):
                    assert (result["stop_reason"], result["stop_sequence"]) == (expected, matched)

    for finish in ("stop", "abort", "length"):
        for reason in (None, 2, "<|eot|>", "END", "STOP"):
            asyncio.run(serve(generate_response(finish_reason=finish, stop_reason=reason), run))


@pytest.mark.property
@pytest.mark.parametrize("stop_reason", ["END", 0])
def test_vllm_stream_capture_preserves_stop_reason_across_trailing_usage_event(stop_reason: str | int) -> None:
    capture = VLLMStreamCapture()
    capture.accept(
        {
            "request_id": "vllm-stop-1",
            "choices": [
                {
                    "index": 0,
                    "token_ids": [20],
                    "logprobs": {"content": [{"token_id": 20, "logprob": -0.25}]},
                    "finish_reason": None,
                }
            ],
        }
    )
    capture.accept(
        {
            "request_id": "vllm-stop-1",
            "choices": [
                {
                    "index": 0,
                    "token_ids": [],
                    "logprobs": None,
                    "finish_reason": "stop",
                    "stop_reason": stop_reason,
                }
            ],
        }
    )
    for trailing in range(5):
        captured = VLLMGenerateClient().parse(capture.response())
        assert captured.public_meta["stop_reason"] == stop_reason
        assert captured.public_meta["finish_reason"] == "stop"
        if trailing == 4:
            break
        capture.accept(
            {
                "request_id": "vllm-stop-1",
                "choices": [],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        )


@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(
    st.text(alphabet="abc ", max_size=12), st.sampled_from(["END", "🥳", "</answer>", "X", "XY", "XYZ"]), st.booleans()
)
def test_stops_respect_protected_tokens_without_truncating_the_training_sample(prefix, stop, include):
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)

    async def run(base_url, received):
        handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer, force_reasoning=False)
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": "go"}],
            "stop": [stop, "suffix"],
            "include_stop_str_in_output": include,
            "logprobs": True,
            "return_token_ids": True,
        }
        if protected:
            payload["vllm_sampling_params"] = {"min_tokens": len(ids) - 1}
        path = "/v1/chat/completions"
        buffered = await handler.inference(live_artifact(), path, payload)
        stream = await handler.inference_stream(live_artifact(), path, {**payload, "stream": True})
        answer = fold_stream(stream_events([frame async for frame in stream.chunks]))
        for response in (buffered, stream.record_response, answer):
            choice = response["choices"][0]
            assert choice["message"]["content"] == expected
            assert len(choice["logprobs"]["content"]) == len(ids)
        for response in (buffered, stream.record_response):
            choice = response["choices"][0]
            assert choice["meta_info"]["stop_reason"] == stop
            assert choice["token_ids"] == ids

    for protected in (False, True):
        before = (stop if protected else "") + prefix
        ids = tokenizer.encode(before + stop + ("" if protected else "suffix in the same chunk"))
        expected = before + (stop if include else "")
        asyncio.run(serve(generate_response(token_ids=ids, stop_reason=stop if protected else None), run))


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(st.integers(2, 100))
def test_special_tool_markers_survive_every_eos_reporting_and_inclusion_combination(marker):
    class Tokens(FakeTokenizer):
        eos_token_id = 1

        def decode(self, token_ids, *, skip_special_tokens=False):
            text = {marker: "[TOOL_CALLS]", 101: "{}", 1: "</s>"}
            return "".join(text.get(i, "") for i in token_ids if not skip_special_tokens or i == 101)

    async def check(tokenizer, ids, text, expected, include, explicit, reported):
        class Parser:
            def has_tool_call(self, value):
                return value == text

            def parse_non_stream(self, value):
                return "", [ParsedToolCall(name="read", parameters="{}")]

        async def run(base_url, received):
            handler = VLLMInferenceHandler(
                base_url,
                model_path="model",
                tokenizer=tokenizer,
                force_reasoning=False,
                tool_call_parser="mistral",
                client=FixedParserClient(Parser()),
            )
            tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
            options = {"stop_token_ids": [expected]} if explicit else {}
            for message in await buffered_and_streamed_messages(
                handler, tools=tools, include_stop_str_in_output=include, **options
            ):
                assert not message.get("content")
                assert [call["function"]["name"] for call in message["tool_calls"]] == ["read"]

        await serve(generate_response(token_ids=[*ids, expected], stop_reason=expected if reported else None), run)

    async def run():
        tokenizer = TemplateTokenizer(QWEN3_PROMPTS)
        eos = tokenizer.eos_token_id = tokenizer.encode("<|im_end|>")[0]
        text = "<tool_call>{}</tool_call>"
        for include in (False, True):
            for explicit in (False, True):
                for reported in (False, True):
                    await check(Tokens(), [marker, 101], "[TOOL_CALLS]{}", 1, include, explicit, reported)
                    await check(tokenizer, tokenizer.encode(text), text, eos, include, explicit, reported)

    asyncio.run(run())


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(st.integers(1, 100), st.sampled_from([0.0, 0.5, 0.8, 1.0]))
@example(7, 0.8)
def test_null_sampling_aliases_preserve_request_limits_on_the_native_wire(limit, temperature):
    async def run(base_url, received):
        handler = VLLMInferenceHandler(
            base_url, model_path="model", tokenizer=FakeTokenizer(), sampling_defaults={"temperature": temperature}
        )
        nulls = dict.fromkeys(["max_tokens", "max_completion_tokens", "temperature", "n"])
        for key in ("max_tokens", "max_completion_tokens"):
            body = {**nulls, key: limit}
            await buffered_and_streamed_messages(handler, **body)
        assert [item["stream"] for item in received] == [False, True, False, True]
        assert all(
            item["sampling_params"] == {"max_tokens": limit, "temperature": temperature, "logprobs": 0}
            for item in received
        )

    asyncio.run(serve(generate_response(), run))


@given(
    st.lists(st.text("abc", min_size=1, max_size=8), min_size=1, max_size=10),
    st.lists(st.text("abc", min_size=1, max_size=4), min_size=1, max_size=5),
)
def test_each_stream_prefix_is_safe_for_every_possible_finish_reason(chunks, stops):
    buffer = vllm_chat.StopBuffer(tuple(stops))
    text = visible = ""
    for chunk in chunks:
        text += chunk
        visible += buffer.feed(chunk)
        # Reference scans by character end, resolving simultaneous matches in request order.
        hits = [
            (end - len(stop), stop) for end in range(1, len(text) + 1) for stop in stops if text[:end].endswith(stop)
        ]
        if hits:
            start, stop = hits[0]
            assert visible == text[:start]
            assert vllm_chat.first_stop(text, tuple(stops)) == (start + len(stop), stop)
        else:
            assert text.startswith(visible)
            assert len(text) - len(visible) < max(map(len, stops))


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.text(alphabet="abc", min_size=1, max_size=7), st.sampled_from([".", "!", "。"]))
def test_reasoning_and_answer_text_apply_distinct_terminal_token_rules(text, stop):
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)
    tokenizer.eos_token_id = 1

    class Parser:
        def has_tool_call(self, text):
            return False

    async def run(reasoning, options, expected, base_url, received):
        handler = VLLMInferenceHandler(
            base_url,
            model_path="model",
            tokenizer=tokenizer,
            force_reasoning=reasoning,
            tool_call_parser="mistral",
            client=FixedParserClient(Parser()),
        )
        tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
        field = "reasoning_content" if reasoning else "content"
        hidden = "content" if reasoning else "reasoning_content"
        for message in await buffered_and_streamed_messages(handler, tools=tools, **options):
            assert message[field] == expected
            assert not message.get(hidden)

    stop_id = ord(stop)
    for reasoning, terminal, reported, options, expected in (
        (True, 1, None, {"logprobs": True}, text),
        (True, 2, 2, {"logprobs": True}, text),
        (False, stop_id, stop_id, {"stop_token_ids": [stop_id], "include_stop_str_in_output": False}, text),
        (False, stop_id, stop_id, {"stop_token_ids": [stop_id], "include_stop_str_in_output": True}, text + stop),
    ):
        response = generate_response(token_ids=[*tokenizer.encode(text), terminal], stop_reason=reported)
        asyncio.run(serve(response, partial(run, reasoning, options, expected)))


@pytest.mark.property
@settings(deadline=None, max_examples=14)
@given(st.text(alphabet="abc", max_size=6), st.sampled_from(["é", "☂", "🐟"]), st.booleans())
@example("", "é", False)
def test_protected_stop_is_invariant_to_every_split_inside_a_utf8_character(prefix, character, include):
    class ByteTokenizer(FakeTokenizer):
        def decode(self, token_ids, *, skip_special_tokens=False):
            return bytes(token_ids).decode(errors="replace")

    stop = "aX" + character
    ids = list((prefix + stop).encode())

    def grouped(body):
        events = stream_events_for(body)
        first = events[0]["choices"][0]
        first["token_ids"] = ids[:minimum]
        first["logprobs"]["content"] = [event["choices"][0]["logprobs"]["content"][0] for event in events[:minimum]]
        return [events[0], *events[minimum:]]

    async def run(base_url, received):
        handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=ByteTokenizer(), force_reasoning=False)
        return await buffered_and_streamed_messages(
            handler, stop=["X", stop], include_stop_str_in_output=include, vllm_sampling_params={"min_tokens": minimum}
        )

    response = generate_response(token_ids=ids, stop_reason=stop)
    for missing in range(1, len(character.encode())):
        minimum = len(ids) - missing
        for message in asyncio.run(serve(response, run, events_for=grouped)):
            assert (message.get("content") or "") == prefix + (stop if include else "")
