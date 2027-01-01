"""The vLLM chat facade answers from the exact samples of ``/inference/v1/generate``."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder, fold_stream, stream_events
from tests.support.tokenizers import FakeTokenizer, TemplateTokenizer

from reef.core.errors import UpstreamStatusError, inference_aborted
from reef.harness.capture import call_answered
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


class FixedParserClient(VLLMGenerateClient):
    """The vLLM client with one injected tool parser; remembers what the handler asked for."""

    def __init__(self, parser) -> None:
        self.parser = parser
        self.inputs = {}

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


async def serve(handler_body, run, *, events_for=stream_events_for):
    """Run ``run(base_url, requests)`` against a fake engine answering JSON or incremental SSE."""
    received = []

    async def generate(request):
        assert request.path == "/inference/v1/generate"
        payload = await request.json()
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


@pytest.mark.unit
def test_pinned_vllm_chat_sends_the_selected_weight_name_and_the_base_model() -> None:
    artifact = InferenceArtifact("artifact-A", served_model=full_weight_name("/remote/model", "engine:6"))

    async def run():
        async def generate(request):
            assert request.headers["x-reef-served-model"] == artifact.served_model
            assert "model" not in await request.json()
            return web.json_response(generate_response())

        app = web.Application()
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as server:
            handler = VLLMInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            payload = handler.address_model({"messages": [{"role": "user", "content": "hi"}]}, artifact.served_model)
            assert payload["model"] == "model"
            assert (await handler.inference(artifact, "/v1/chat/completions", payload))["choices"]

    asyncio.run(run())


@pytest.mark.unit
def test_developer_message_reaches_the_template_as_a_system_message() -> None:
    async def run(base_url, received):
        tokenizer = FakeTokenizer()
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
        response = await backend.inference(
            live_artifact(),
            "/v1/chat/completions",
            {
                "model": "served-model",
                "messages": [
                    {"role": "developer", "content": "Answer in French."},
                    {"role": "user", "content": "hello"},
                ],
                "max_tokens": 2,
            },
        )
        assert tokenizer.rendered_messages == (
            [
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "hello"},
            ],
            {},
        )
        assert response["choices"][0]["message"]["content"] == "<20><21>"

    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
def test_vllm_facade_answers_from_engine_ids_without_retokenizing() -> None:
    async def run(base_url, received):
        tokenizer = FakeTokenizer()
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
        response = await backend.inference(
            live_artifact(),
            "/v1/chat/completions",
            {
                "model": "served-model",
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0.7,
                "max_completion_tokens": 2,
                "logprobs": True,
                "top_logprobs": 1,
            },
        )
        assert received == [
            {
                "token_ids": [10, 11],
                "sampling_params": {"max_tokens": 2, "temperature": 0.7, "logprobs": 1},
                "stream": False,
            }
        ]
        assert tokenizer.rendered_messages == ([{"role": "user", "content": "hello"}], {})
        choice = response["choices"][0]
        assert choice["message"] == {"role": "assistant", "content": "<20><21>"}
        assert choice["finish_reason"] == "stop"
        assert choice["meta_info"] == {
            "request_id": "generate-tokens-1",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        }
        assert [item["token"] for item in choice["logprobs"]["content"]] == ["<20>", "<21>"]
        assert "training" not in response, "serving returns no training tensors"

    body = generate_response()
    asyncio.run(serve(body, run))
    captured = VLLMGenerateClient().parse(body)
    assert captured.output_ids == [20, 21]
    assert captured.rollout_log_probs == [-0.25, -0.5]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("messages", "rendered"),
    [
        (
            [{"role": "user", "content": [{"type": "text", "text": "Say hi."}]}],
            [{"role": "user", "content": "Say hi."}],
        ),
        (
            [
                {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
                {"role": "user", "content": [{"type": "text", "text": "Go."}]},
            ],
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Go."}],
        ),
        (
            [
                {"role": "user", "content": "Go."},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}],
                },
                {"role": "user", "content": "On."},
            ],
            [
                {"role": "user", "content": "Go."},
                {"role": "assistant", "content": "One.\nTwo."},
                {"role": "user", "content": "On."},
            ],
        ),
        (
            [
                {"role": "user", "content": "Go."},
                {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
                {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "42"}]},
            ],
            [
                {"role": "user", "content": "Go."},
                {"role": "assistant", "content": None, "tool_calls": [RENDERED_TOOL_CALL]},
                {"role": "tool", "tool_call_id": "c", "content": "42"},
            ],
        ),
    ],
)
def test_vllm_facade_renders_content_of_text_parts_as_one_string(messages, rendered) -> None:
    """pi sends each user message as a list of text parts, which a chat template takes as one string."""

    async def run(base_url, received) -> None:
        tokenizer = FakeTokenizer()
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
        response = await backend.inference(
            live_artifact(),
            "/v1/chat/completions",
            {"model": "served-model", "messages": messages, "max_completion_tokens": 2},
        )
        assert tokenizer.rendered_messages == (rendered, {})
        assert response["choices"][0]["message"]["content"] == "<20><21>"

    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}],
        [{"type": "text", "text": "hi"}, {"type": "image_url"}],
        [{"type": "text"}],
        [{"type": "text", "text": 7}],
    ],
)
def test_vllm_facade_rejects_content_that_is_not_text_alone(content: object) -> None:
    async def run() -> None:
        backend = VLLMInferenceHandler("http://127.0.0.1:9", model_path="model", tokenizer=FakeTokenizer())
        with pytest.raises(ValueError, match="text-only message content"):
            await backend.inference(
                live_artifact(),
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": content}], "max_completion_tokens": 2},
            )

    asyncio.run(run())


@pytest.mark.unit
def test_vllm_facade_rejects_a_response_without_one_logprob_per_token() -> None:
    body = generate_response()
    body["choices"][0]["logprobs"]["content"].pop()

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        # The engine's answer lacks the sample: its failure (502), where a ``ValueError`` would be a bad request.
        with pytest.raises(UpstreamStatusError, match="one log probability per sampled token") as failure:
            await backend.inference(
                live_artifact(),
                "/v1/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "hello"}], "max_completion_tokens": 2},
            )
        assert failure.value.status == 502 and failure.value.is_unusable_answer

    asyncio.run(serve(body, run))


@pytest.mark.unit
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
    with pytest.raises(ValueError, match="max_completion_tokens"):
        client.sampling_params({"max_tokens": 0}, {})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("request_body", "defaults", "expected"),
    [
        ({}, {}, None),
        ({"max_tokens": None}, {}, None),
        ({"max_completion_tokens": None, "max_tokens": 5}, {}, 5),
        ({"max_tokens": None}, {"max_tokens": 2048}, 2048),
        ({}, {"max_tokens": 2048}, 2048),
        ({}, {"max_tokens": None}, None),
        ({"max_completion_tokens": 7}, {"max_tokens": 2048}, 7),
        ({"max_tokens": 9}, {"max_tokens": 2048}, 9),
        ({"max_new_tokens": 11}, {"max_tokens": 2048}, 11),
        ({"vllm_sampling_params": {"max_tokens": 13}}, {}, 13),
    ],
)
def test_vllm_sampling_params_preserve_explicit_limits_and_omit_when_unset(request_body, defaults, expected) -> None:
    sampling = VLLMGenerateClient().sampling_params(request_body, defaults)
    if expected is None:
        assert "max_tokens" not in sampling
    else:
        assert sampling["max_tokens"] == expected


@pytest.mark.unit
@pytest.mark.parametrize("bad_limit", [0, -1, True, "5"])
def test_vllm_sampling_params_reject_invalid_token_limits(bad_limit) -> None:
    with pytest.raises(ValueError, match="max_completion_tokens must be a positive integer"):
        VLLMGenerateClient().sampling_params({"max_completion_tokens": bad_limit, "max_tokens": 10}, {})


@pytest.mark.parametrize(
    "request_body, defaults",
    [
        ({"max_tokens": 4, "top_p": 0.9}, {}),
        ({"max_tokens": 4}, {"top_k": 20}),
        ({"max_tokens": 4, "vllm_sampling_params": {"min_p": 0.1}}, {}),
    ],
)
def test_vllm_sampling_params_reject_truncation_the_trainer_cannot_reproduce(request_body, defaults) -> None:
    with pytest.raises(ValueError, match="after top-p, top-k and min-p"):
        VLLMGenerateClient().sampling_params(request_body, defaults)
    accepted = VLLMGenerateClient().sampling_params(
        {"max_tokens": 4, "top_p": 1.0, "top_k": -1, "min_p": 0}, {"temperature": 1.0}
    )
    assert accepted == {"max_tokens": 4, "top_p": 1.0, "top_k": -1, "min_p": 0, "temperature": 1.0}


@pytest.mark.unit
def test_vllm_facade_streams_incremental_openai_frames() -> None:
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/chat/completions",
            {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 2},
        )
        assert received[0]["stream"] is True
        # The frames of the events that arrive together leave in one chunk.
        frames = SSEFrameDecoder().feed(b"".join([chunk async for chunk in stream.chunks]))
        events = [json.loads(frame[len(b"data: ") :]) for frame in frames if frame != b"data: [DONE]\n\n"]
        assert frames[-1] == b"data: [DONE]\n\n"
        assert [event["choices"][0]["delta"] for event in events] == [
            {"role": "assistant"},
            {"content": "<20>"},
            {"content": "<21>"},
            {},
        ]
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert {event["id"] for event in events} == {stream.record_response["id"]}
        assert "training" not in stream.record_response
        assert stream.headers["Content-Type"].startswith("text/event-stream")

    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("inline_tokens, threaded", [(0, ([1] * 6, [4, 2])), (3, ([], [4])), (16, ([], []))])
def test_a_chunk_of_events_gives_the_frames_of_its_events_with_at_most_one_thread_call(
    monkeypatch: pytest.MonkeyPatch, path: str, inline_tokens: int, threaded: tuple[list[int], list[int]]
) -> None:
    """An engine that is ahead of the relay gives several events in a chunk. The client gets the frames that it gets
    for one event in a chunk, in fewer chunks. One call of a thread decodes the events of a chunk that has too many tokens for the event loop.
    """
    monkeypatch.setattr(vllm_chat, "MAX_INLINE_DECODE_TOKENS", inline_tokens)
    events = stream_events_for(generate_response(token_ids=[20, 21, 22, 23, 24, 25]))
    encoded = [f"data: {json.dumps(event)}\n\n".encode() for event in events] + [b"data: [DONE]\n\n"]
    monkeypatch.setattr(vllm_chat, "stream_ids", lambda: ("chat-1", "msg-1", 1))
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

    one = asyncio.run(streamed(1))
    one_decodes, decodes[:] = list(decodes), []
    several = asyncio.run(streamed(4))
    assert b"".join(several) == b"".join(one)
    assert len(several) < len(one)
    assert (one_decodes, decodes) == threaded


@pytest.mark.unit
@pytest.mark.parametrize("error", [ValueError("no such token"), RuntimeError("the tokenizer broke")])
@pytest.mark.parametrize(
    "failing", [(vllm_chat.IncrementalTokenDecoder, "push_locked"), (vllm_chat.VLLMStreamCapture, "accept")]
)
def test_an_event_that_fails_in_a_chunk_keeps_the_text_of_the_events_before_it(
    monkeypatch: pytest.MonkeyPatch, error: Exception, failing: tuple[type, str]
) -> None:
    events = stream_events_for(generate_response(token_ids=[20, 21, 22, 23]))
    encoded = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    monkeypatch.setattr(vllm_chat, "stream_ids", lambda: ("chat-1", "msg-1", 1))
    step = getattr(*failing)
    steps = 0

    def failing_step(self, value):
        nonlocal steps
        steps += 1
        if steps == 3:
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

    received, raised = asyncio.run(streamed(len(encoded)))
    assert raised is error
    texts = [
        choice["delta"]["content"]
        for frame in received.split(b"\n\n")
        if frame.startswith(b"data: {")
        for choice in json.loads(frame[6:]).get("choices", ())
        if choice.get("delta", {}).get("content")
    ]
    assert len(texts) == 2
    # The client gets the bytes that it gets for one event in each chunk: each frame once, in the same order.
    steps = 0
    assert asyncio.run(streamed(1)) == (received, error)


@pytest.mark.unit
def test_a_model_name_that_utf8_cannot_encode_fails_before_the_stream_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    async def fake_inference_stream(self, artifact, target_path, payload):
        opened.append(target_path)
        raise AssertionError("no stream opens for this request")

    monkeypatch.setattr(HttpInferenceHandler, "inference_stream", fake_inference_stream)
    backend = VLLMInferenceHandler("http://127.0.0.1:1", model_path="model", tokenizer=FakeTokenizer())
    body = {"model": "\ud800", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 9}
    with pytest.raises(UnicodeEncodeError):
        asyncio.run(backend.inference_stream(live_artifact(), "/v1/chat/completions", body))
    assert opened == []


@pytest.mark.unit
def test_vllm_facade_streams_incremental_anthropic_messages() -> None:
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/messages",
            {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 2},
        )
        assert received[0]["stream"] is True
        frames = b"".join([frame async for frame in stream.chunks]).decode()
        kinds = [line[len("event: ") :] for line in frames.splitlines() if line.startswith("event: ")]
        assert kinds == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
        assert stream.record_response["content"] == [{"type": "text", "text": "<20><21>"}]
        assert "training" not in stream.record_response

    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
@pytest.mark.parametrize("arguments", ["{not-json", "[]"])
def test_vllm_live_anthropic_stream_emits_error_frame_for_unusable_tool_call(arguments: str) -> None:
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
        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/messages",
            {
                "model": "served-model",
                "messages": [{"role": "user", "content": "run"}],
                "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
                "max_tokens": 2,
                "stream": True,
            },
        )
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


@pytest.mark.unit
@pytest.mark.parametrize("finish_reason", ["stop", "abort", "length"])
def test_vllm_tool_call_parser_adapts_vllm_extraction(finish_reason: str) -> None:
    class FakeVLLMParser:
        def __init__(self) -> None:
            self.calls = 0

        def extract_tool_calls(self, text, request):
            self.calls += 1
            return SimpleNamespace(
                tools_called=True,
                tool_calls=[SimpleNamespace(function=SimpleNamespace(name="read", arguments='{"path":"README.md"}'))],
                content="",
            )

    fake = FakeVLLMParser()
    adapter = VLLMToolCallParser(fake, request=None)
    assert adapter.has_tool_call("<tool>...</tool>") is True
    remaining, calls = adapter.parse_non_stream("<tool>...</tool>")
    assert remaining == "" and [(call.name, call.parameters) for call in calls] == [("read", '{"path":"README.md"}')]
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
        response = await backend.inference(
            live_artifact(),
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "read it"}], "tools": tools, "max_tokens": 2},
        )
        assert factory.inputs["tools"] == tools and factory.inputs["parser_name"] == "hermes"
        message = response["choices"][0]["message"]
        assert message["content"] is None
        assert [call["function"] for call in message["tool_calls"]] == [
            {"name": "read", "arguments": '{"path":"README.md"}'}
        ]
        # A parser reads a call that the token limit cut short too: only ``stop`` becomes ``tool_calls``, so the
        # client hears ``length`` and does not run half of a call.
        expected_finish_reason = "tool_calls" if finish_reason == "stop" else finish_reason
        assert response["choices"][0]["finish_reason"] == expected_finish_reason
        assert "training" not in response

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
        assert "training" not in stream.record_response
        expected_stop_reason = {"stop": "tool_use", "abort": "end_turn", "length": "max_tokens"}[finish_reason]
        assert stream.record_response["stop_reason"] == expected_stop_reason
        assert inference_aborted(stream.record_response) is (finish_reason == "abort")
        assert stream.record_response["content"][0]["type"] == "tool_use"

    asyncio.run(serve(generate_response(finish_reason=finish_reason), run))


@pytest.mark.unit
def test_vllm_facade_requires_a_tool_parser_for_tool_requests() -> None:
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
        }
        with pytest.raises(ValueError, match="tool_call_parser"):
            await backend.inference(live_artifact(), "/v1/chat/completions", payload)
        assert not received

    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
def test_an_anthropic_stream_carries_the_token_ids_and_log_probs_that_the_whole_answer_holds() -> None:
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/messages",
            {
                "model": "served-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 2,
                "logprobs": True,
                "return_token_ids": True,
            },
        )
        frames = b"".join([frame async for frame in stream.chunks]).decode()
        events = [json.loads(line[len("data: ") :]) for line in frames.splitlines() if line.startswith("data: ")]
        [delta] = [event for event in events if event["type"] == "message_delta"]
        assert {field: delta[field] for field in ("logprobs", "token_ids")} == {
            field: stream.record_response[field] for field in ("logprobs", "token_ids")
        }
        assert delta["token_ids"] == [20, 21]

    asyncio.run(serve(generate_response(), run))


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


@pytest.mark.unit
def test_a_closing_tag_after_a_prompt_that_opened_no_reasoning_stays_in_the_answer_with_a_warning(caplog) -> None:
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
        with caplog.at_level("WARNING", logger="reef.core.reasoning"):
            return await buffered_and_streamed_messages(backend, max_tokens=8)

    buffered, streamed = asyncio.run(serve(text_response(tokenizer, "plan</think>answer"), run))
    assert buffered == streamed == {"role": "assistant", "content": "plan</think>answer"}
    assert len(caplog.records) == 1, "the handler warns once"
    assert "generate-tokens-1" in caplog.text, "the warning names the engine's request ID"


@pytest.mark.unit
def test_one_handler_starts_each_reply_in_the_state_that_its_own_prompt_opened() -> None:
    tokenizer = TemplateTokenizer(QWEN3_5_PROMPTS)

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
        thinking = await buffered_and_streamed_messages(backend, chat_template_kwargs={"enable_thinking": True})
        answering = await buffered_and_streamed_messages(backend, chat_template_kwargs={"enable_thinking": False})
        return thinking, answering

    thinking, answering = asyncio.run(serve(text_response(tokenizer, "plan</think>answer"), run))
    assert thinking[0] == thinking[1] == {"role": "assistant", "content": "answer", "reasoning_content": "plan"}
    assert answering[0] == answering[1] == {"role": "assistant", "content": "plan</think>answer"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("force_reasoning", "enable_thinking", "message"),
    [
        (True, False, {"role": "assistant", "content": "answer", "reasoning_content": "plan"}),
        (False, True, {"role": "assistant", "content": "plan</think>answer"}),
    ],
)
def test_force_reasoning_overrides_the_prompt_in_either_direction(force_reasoning, enable_thinking, message) -> None:
    tokenizer = TemplateTokenizer(QWEN3_5_PROMPTS)

    async def run(base_url, received):
        backend = VLLMInferenceHandler(
            base_url, model_path="model", tokenizer=tokenizer, force_reasoning=force_reasoning
        )
        return await buffered_and_streamed_messages(backend, chat_template_kwargs={"enable_thinking": enable_thinking})

    buffered, streamed = asyncio.run(serve(text_response(tokenizer, "plan</think>answer"), run))
    assert buffered == streamed == message


@pytest.mark.unit
def test_a_tool_call_after_a_prompt_that_opened_no_reasoning_reaches_the_parser_whole() -> None:
    class RecordingParser:
        def __init__(self) -> None:
            self.texts: list[str] = []

        def has_tool_call(self, text):
            self.texts.append(text)
            return True

        def parse_non_stream(self, text):
            self.texts.append(text)
            return "plan", [ParsedToolCall(name="read", parameters="{}")]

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
        payload = {"model": "m", "messages": [{"role": "user", "content": "read it"}], "tools": tools}
        return await backend.inference(live_artifact(), "/v1/chat/completions", payload)

    response = asyncio.run(serve(text_response(tokenizer, "plan<tool_call>{}"), run))
    message = response["choices"][0]["message"]
    assert parser.texts == ["plan<tool_call>{}", "plan<tool_call>{}"]
    assert "reasoning_content" not in message
    assert message["content"] == "plan" and [call["function"]["name"] for call in message["tool_calls"]] == ["read"]


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_vllm_stream_delivers_first_delta_before_later_chunks(path: str) -> None:
    async def run() -> None:
        release_next = asyncio.Event()
        usage = {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}

        async def generate(request):
            payload = await request.json()
            assert payload["stream"] is True
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            first = {
                "request_id": "gen-gated-1",
                "output_mode": "tokens",
                "choices": [
                    {
                        "index": 0,
                        "token_ids": [20],
                        "logprobs": {"content": [{"token_id": 20, "logprob": -0.25}]},
                        "finish_reason": None,
                    }
                ],
            }
            await response.write(f"data: {json.dumps(first)}\n\n".encode())
            await asyncio.wait_for(release_next.wait(), timeout=60.0)
            second = {
                "request_id": "gen-gated-1",
                "output_mode": "tokens",
                "choices": [
                    {
                        "index": 0,
                        "token_ids": [21],
                        "logprobs": {"content": [{"token_id": 21, "logprob": -0.5}]},
                        "finish_reason": None,
                    }
                ],
            }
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
            for event in (second, terminal, usage_only):
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as server:
            backend = VLLMInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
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


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize(
    ("finish_reason", "token_ids", "logprobs"),
    [
        ("stop", [20, 21], [-0.25, -0.5]),
        ("length", [20, 21], [-0.1, -0.3]),
        ("abort", [20], [-0.4]),
        ("abort", [], []),
    ],
    ids=["stop", "length", "abort-partial", "abort-empty"],
)
def test_vllm_stream_matches_buffered_output_ids_logprobs_and_finish_reason(
    path: str, finish_reason: str, token_ids: list[int], logprobs: list[float]
) -> None:
    body = generate_response(finish_reason=finish_reason, token_ids=token_ids, logprobs=logprobs)

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        payload = {
            "model": "served-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2,
            "logprobs": True,
            "return_token_ids": True,
        }
        buffered = await backend.inference(live_artifact(), path, dict(payload))
        stream = await backend.inference_stream(live_artifact(), path, {**payload, "stream": True})
        frames = [frame async for frame in stream.chunks]
        return buffered, stream.record_response, frames

    buffered, streamed, frames = asyncio.run(serve(body, run))
    assert streamed is not None
    if path == "/v1/chat/completions":
        buffered_choice = buffered["choices"][0]
        streamed_choice = streamed["choices"][0]
        assert streamed_choice["token_ids"] == buffered_choice["token_ids"] == token_ids
        assert streamed_choice["logprobs"] == buffered_choice["logprobs"]
        assert streamed_choice["finish_reason"] == buffered_choice["finish_reason"] == finish_reason
        assert streamed_choice["meta_info"] == buffered_choice["meta_info"]
    else:
        assert streamed["token_ids"] == buffered["token_ids"] == token_ids
        assert streamed["logprobs"] == buffered["logprobs"]
        assert streamed["stop_reason"] == buffered["stop_reason"]
        assert streamed.get("meta_info") == buffered.get("meta_info")
    assert inference_aborted(streamed) is inference_aborted(buffered) is (finish_reason == "abort")
    if finish_reason == "abort":
        assert not call_answered(200, fold_stream(stream_events(frames)), streamed=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("events", "message"),
    [
        (
            [
                {
                    "request_id": "r1",
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": [20],
                            "logprobs": {"content": [{"token_id": 20, "logprob": -0.25}]},
                            "finish_reason": None,
                        }
                    ],
                }
            ],
            "without a finish reason",
        ),
        (
            [{"request_id": "r1", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 0}}],
            "without a generation event",
        ),
        (
            [{"error": {"message": "engine boom", "type": "InternalServerError"}}],
            "engine boom",
        ),
        (
            [
                {
                    "request_id": "r1",
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": [20],
                            "logprobs": {"content": [{"token_id": 20, "logprob": -0.25}]},
                            "finish_reason": "stop",
                        }
                    ],
                },
                {
                    "request_id": "r1",
                    "choices": [{"index": 0, "token_ids": [], "logprobs": None, "finish_reason": "stop"}],
                },
            ],
            "after finish_reason",
        ),
        (
            [
                {
                    "request_id": "r1",
                    "choices": [{"index": 0, "token_ids": [20], "logprobs": None, "finish_reason": None}],
                }
            ],
            "one log probability per sampled token",
        ),
        (
            [
                {
                    "request_id": "r1",
                    "choices": [{"index": 0, "token_ids": [], "logprobs": None, "finish_reason": "stop"}],
                }
            ],
            "non-empty integer list",
        ),
    ],
    ids=[
        "missing-finish",
        "empty-stream",
        "mid-stream-error",
        "choice-after-finish",
        "logprob-length-mismatch",
        "zero-token-stop",
    ],
)
def test_vllm_stream_errors_emit_error_frame_and_record_nothing(events: list[dict], message: str) -> None:
    async def run() -> None:
        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for event in events:
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as server:
            backend = VLLMInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            stream = await backend.inference_stream(
                live_artifact(),
                "/v1/chat/completions",
                {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2},
            )
            body = bytearray()
            try:
                with pytest.raises(ValueError, match=message):
                    async for chunk in stream.chunks:
                        body.extend(chunk)
            finally:
                await stream.close()
        assert b"[DONE]" not in body
        assert any(sse_failure(frame) is not None for frame in bytes(body).split(b"\n\n"))
        assert stream.record_response is None

    asyncio.run(run())


@pytest.mark.unit
def test_vllm_stream_disconnect_closes_upstream_and_records_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        release_second = asyncio.Event()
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

        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            first = {
                "request_id": "gen-disconnect-1",
                "output_mode": "tokens",
                "choices": [
                    {
                        "index": 0,
                        "token_ids": [20],
                        "logprobs": {"content": [{"token_id": 20, "logprob": -0.25}]},
                        "finish_reason": None,
                    }
                ],
            }
            await response.write(f"data: {json.dumps(first)}\n\n".encode())
            await asyncio.wait_for(release_second.wait(), timeout=60.0)
            second = {
                "request_id": "gen-disconnect-1",
                "output_mode": "tokens",
                "choices": [
                    {
                        "index": 0,
                        "token_ids": [21],
                        "logprobs": {"content": [{"token_id": 21, "logprob": -0.5}]},
                        "finish_reason": "stop",
                    }
                ],
            }
            try:
                await response.write(f"data: {json.dumps(second)}\n\n".encode())
                await response.write(b"data: [DONE]\n\n")
            except (ConnectionError, OSError):
                pass
            return response

        app = web.Application()
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as server:
            backend = VLLMInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            stream = await backend.inference_stream(
                live_artifact(),
                "/v1/chat/completions",
                {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2},
            )
            iterator = stream.chunks.__aiter__()
            seen: list[bytes] = []
            try:
                while not any(b"<20>" in frame for frame in seen):
                    seen.append(await asyncio.wait_for(anext(iterator), timeout=60.0))
                await asyncio.wait_for(iterator.aclose(), timeout=60.0)
                await asyncio.wait_for(upstream_closed.wait(), timeout=60.0)
                assert stream.record_response is None
            finally:
                release_second.set()
                await stream.close()

        assert stream.record_response is None

    asyncio.run(run())


@pytest.mark.unit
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


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize(
    ("failure", "expected_message"),
    [
        (aiohttp.ClientPayloadError("upstream dropped"), "upstream dropped"),
        (TimeoutError(), "the engine's stream timed out"),
    ],
    ids=["client-error", "timeout"],
)
def test_vllm_stream_emits_error_frame_on_upstream_read_failure(
    path: str, failure: Exception, expected_message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []

    async def failing_chunks():
        first = {
            "request_id": "r1",
            "output_mode": "tokens",
            "choices": [
                {
                    "index": 0,
                    "token_ids": [20],
                    "logprobs": {"content": [{"token_id": 20, "logprob": -0.25}]},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(first)}\n\n".encode()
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

    async def run() -> tuple[list[bytes], InferenceStream]:
        backend = VLLMInferenceHandler("http://127.0.0.1:1", model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            path,
            {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2},
        )
        frames: list[bytes] = []
        with pytest.raises(type(failure)):
            async for frame in stream.chunks:
                frames.append(frame)
        return frames, stream

    frames, stream = asyncio.run(run())
    assert closed == [True]
    assert stream.record_response is None
    error_payloads = [
        json.loads(line[6:])
        for frame in frames
        for line in frame.decode().splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    expected_type = "api_error" if path == "/v1/messages" else "server_error"
    assert any(
        payload.get("error") == {"type": expected_type, "message": expected_message} for payload in error_payloads
    )


@pytest.mark.unit
def test_incremental_token_decoder_bounds_window_on_long_whitespace_runs() -> None:
    from reef.inference.engines.vllm.chat import MAX_DECODE_WINDOW_TOKENS

    class TrackingSentencePieceTokenizer:
        def __init__(self) -> None:
            self.max_len = 0
            self.pieces = {1: "a", 2: "▁", 3: "b"}

        def decode(self, token_ids, *, skip_special_tokens=False):
            self.max_len = max(self.max_len, len(token_ids))
            return "".join(self.pieces[token] for token in token_ids).replace("▁", " ").lstrip(" ")

    sp_tokenizer = TrackingSentencePieceTokenizer()
    sp_decoder = IncrementalTokenDecoder(sp_tokenizer, threading.Lock())
    sp_tokens = [1, *([2] * 200), 3]
    sp_out = "".join(sp_decoder.push([token]) for token in sp_tokens)
    assert sp_out == "a" + (" " * 200) + "b"
    assert sp_tokenizer.max_len <= 2 + MAX_DECODE_WINDOW_TOKENS

    # Without a first anchor, a long run that decodes to empty text still trims its window.
    unanchored_tokenizer = TrackingSentencePieceTokenizer()
    unanchored_decoder = IncrementalTokenDecoder(unanchored_tokenizer, threading.Lock())
    unanchored_out = "".join(unanchored_decoder.push([token]) for token in [*([2] * 200), 3])
    assert unanchored_out == "b"
    assert unanchored_tokenizer.max_len <= 1 + MAX_DECODE_WINDOW_TOKENS

    class TrackingByteTokenizer:
        def __init__(self) -> None:
            self.max_len = 0

        def decode(self, token_ids, *, skip_special_tokens=False):
            self.max_len = max(self.max_len, len(token_ids))
            return bytes(token_ids).decode("utf-8", errors="replace")

    byte_tokenizer = TrackingByteTokenizer()
    byte_decoder = IncrementalTokenDecoder(byte_tokenizer, threading.Lock())
    byte_tokens = [ord(" ")] * 200 + list(b"ok")
    byte_out = "".join(byte_decoder.push([token]) for token in byte_tokens)
    assert byte_out == (" " * 200) + "ok"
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
    utf8_text = "\u0800" * 1000
    utf8_out = "".join(utf8_decoder.push([byte]) for byte in utf8_text.encode("utf-8"))
    assert utf8_out == utf8_text
    assert utf8_tokenizer.max_len <= 2 + MAX_DECODE_WINDOW_TOKENS


@pytest.mark.unit
@pytest.mark.parametrize("tokenizer_is", ["free", "held", "free, with log probabilities", "free, with a large chunk"])
def test_vllm_inference_stream_renders_off_the_event_loop_and_never_waits_there_for_the_tokenizer(
    monkeypatch: pytest.MonkeyPatch, tokenizer_is: str
) -> None:
    """The chat call, which renders the prompt, runs in a thread. The decode of a few tokens is short, so it
    runs on the event loop while no other thread holds the tokenizer. While one does, for a chunk of more than
    ``MAX_INLINE_DECODE_TOKENS`` tokens, and for the log probabilities of a call that asks for them, a thread does the
    work and the loop goes on."""
    loop_threads: set[int] = set()
    decode_threads: set[int] = set()
    call_threads: set[int] = set()

    class ThreadRecordingTokenizer(FakeTokenizer):
        def decode(self, token_ids, *, skip_special_tokens=False):
            decode_threads.add(threading.get_ident())
            return super().decode(token_ids, skip_special_tokens=skip_special_tokens)

    async def fake_chunks():
        event = {
            "request_id": "r1",
            "output_mode": "tokens",
            "choices": [
                {
                    "index": 0,
                    "token_ids": [20],
                    "logprobs": {"content": [{"token_id": 20, "logprob": -0.25}]},
                    "finish_reason": None,
                }
            ],
        }
        count = vllm_chat.MAX_INLINE_DECODE_TOKENS + 1 if tokenizer_is == "free, with a large chunk" else 1
        events = [json.dumps(event)] * (count - 1)
        event["choices"][0]["finish_reason"] = "stop"
        events.append(json.dumps(event))
        yield "".join(f"data: {data}\n\n" for data in events).encode()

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
        body = {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        if tokenizer_is == "free, with log probabilities":
            body["logprobs"] = True
        stream = await backend.inference_stream(live_artifact(), "/v1/chat/completions", body)

        async def read() -> None:
            async for _ in stream.chunks:
                pass

        if tokenizer_is == "held":
            # Nothing before the first event waits for the tokenizer, so the event finds it held.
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

    asyncio.run(run())
    assert call_threads and call_threads.isdisjoint(loop_threads)
    assert decode_threads
    if tokenizer_is == "free":
        # The final response is put together in a thread, which decodes too.
        assert decode_threads & loop_threads
    else:
        assert decode_threads.isdisjoint(loop_threads)


@pytest.mark.unit
def test_a_live_stream_decodes_while_another_prompt_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    transformers = pytest.importorskip("transformers")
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
        slow = asyncio.create_task(open_stream("long"))
        try:
            assert await asyncio.to_thread(rendering.wait, 5.0)
            streamed = await asyncio.wait_for(answer(live), timeout=60.0)
            assert not slow.done(), "the other prompt still renders"
        finally:
            release.set()
        assert streamed["choices"][0]["message"]["content"] == "<20><21>"
        assert await answer(await slow) is not None

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda path, trust_remote_code: SlowRenderTokenizer()
    )
    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
def test_vllm_stream_cancellation_during_reasoning_detection_closes_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[bool] = []
    started = threading.Event()
    release = threading.Event()

    async def empty_chunks():
        if False:
            yield b""

    async def close_upstream() -> None:
        closed.append(True)

    async def fake_inference_stream(self, artifact, target_path, payload):
        return InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            chunks=empty_chunks(),
            close=close_upstream,
        )

    def blocking_pre_opened(self, prompt_ids):
        started.set()
        release.wait(timeout=60.0)
        return False

    monkeypatch.setattr(HttpInferenceHandler, "inference_stream", fake_inference_stream)
    monkeypatch.setattr(VLLMInferenceHandler, "reasoning_is_pre_opened", blocking_pre_opened)

    async def run() -> None:
        backend = VLLMInferenceHandler("http://127.0.0.1:1", model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/chat/completions",
            {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2},
        )
        task = asyncio.create_task(anext(stream.chunks))
        assert await asyncio.to_thread(started.wait, 5.0)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert closed == [True]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stop_sequences", "finish_reason", "stop_reason", "expected_reason", "expected_sequence"),
    [
        (["STOP", "END"], "stop", "END", "stop_sequence", "END"),
        (["STOP", "END"], "stop", None, "end_turn", None),
        (["STOP", "END"], "stop", 2, "end_turn", None),
        (["STOP", "END"], "stop", "<|eot|>", "end_turn", None),
        (None, "stop", "END", "end_turn", None),
        (["STOP", "END"], "length", "END", "max_tokens", None),
        (["STOP", "END"], "abort", "END", "end_turn", None),
    ],
    ids=[
        "matched-stop-string",
        "eos-none",
        "stop-token-id",
        "unrequested-stop-string",
        "no-stop-sequences",
        "max-tokens",
        "abort",
    ],
)
def test_vllm_anthropic_reports_matched_stop_sequence_buffered_and_streamed(
    stop_sequences: list[str] | None,
    finish_reason: str,
    stop_reason: str | int | None,
    expected_reason: str,
    expected_sequence: str | None,
) -> None:
    body = generate_response(finish_reason=finish_reason, stop_reason=stop_reason)

    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        payload: dict[str, object] = {
            "model": "served-model",
            "messages": [{"role": "user", "content": "count"}],
            "max_tokens": 32,
        }
        if stop_sequences is not None:
            payload["stop_sequences"] = stop_sequences

        buffered = await backend.inference(live_artifact(), "/v1/messages", dict(payload))
        assert buffered["stop_reason"] == expected_reason
        assert buffered["stop_sequence"] == expected_sequence

        stream = await backend.inference_stream(live_artifact(), "/v1/messages", {**payload, "stream": True})
        frames = [frame async for frame in stream.chunks]
        events = list(stream_events(frames))
        (delta,) = [event["delta"] for event in events if event.get("type") == "message_delta"]
        assert delta["stop_reason"] == expected_reason
        assert delta["stop_sequence"] == expected_sequence
        folded = fold_stream(events)
        assert folded["stop_reason"] == expected_reason
        assert folded["stop_sequence"] == expected_sequence
        assert stream.record_response is not None
        assert stream.record_response["stop_reason"] == expected_reason
        assert stream.record_response["stop_sequence"] == expected_sequence

    asyncio.run(serve(body, run))


@pytest.mark.unit
def test_vllm_anthropic_tool_use_keeps_the_matched_stop_sequence() -> None:
    class FakeVLLMParser:
        def extract_tool_calls(self, text, request):
            return SimpleNamespace(
                tools_called=True,
                tool_calls=[SimpleNamespace(function=SimpleNamespace(name="lookup", arguments='{"q":"x"}'))],
                content="",
            )

    async def run(base_url, received):
        backend = VLLMInferenceHandler(
            base_url,
            model_path="model",
            tokenizer=FakeTokenizer(),
            tool_call_parser="hermes",
            client=FixedParserClient(VLLMToolCallParser(FakeVLLMParser(), request=None)),
        )
        payload = {
            "model": "served-model",
            "messages": [{"role": "user", "content": "search"}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "max_tokens": 32,
            "stop_sequences": ["END"],
        }
        buffered = await backend.inference(live_artifact(), "/v1/messages", dict(payload))
        assert buffered["stop_reason"] == "tool_use"
        assert buffered["stop_sequence"] == "END"

        stream = await backend.inference_stream(live_artifact(), "/v1/messages", {**payload, "stream": True})
        frames = [frame async for frame in stream.chunks]
        (delta,) = [event["delta"] for event in stream_events(frames) if event.get("type") == "message_delta"]
        assert delta["stop_reason"] == "tool_use"
        assert delta["stop_sequence"] == "END"
        assert stream.record_response is not None
        assert stream.record_response["stop_reason"] == "tool_use"
        assert stream.record_response["stop_sequence"] == "END"

    asyncio.run(serve(generate_response(finish_reason="stop", stop_reason="END"), run))


@pytest.mark.unit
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
    capture.accept(
        {
            "request_id": "vllm-stop-1",
            "choices": [],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }
    )
    captured = VLLMGenerateClient().parse(capture.response())
    assert captured.public_meta["stop_reason"] == stop_reason


@pytest.mark.unit
@settings(deadline=None, max_examples=20)
@given(st.text(alphabet="abc ", max_size=12), st.sampled_from(["END", "🥳", "</answer>"]), st.booleans())
def test_only_the_visible_prefix_of_a_stopped_reply_streams(prefix, stop, include):
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)
    ids = tokenizer.encode(prefix + stop + "suffix in the same chunk")
    expected = prefix + (stop if include else "")

    async def run(base_url, received):
        handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer)
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": "go"}],
            "stop": [stop, "suffix"],
            "include_stop_str_in_output": include,
            "logprobs": True,
            "return_token_ids": True,
        }
        path = "/v1/chat/completions"
        buffered = await handler.inference(live_artifact(), path, payload)
        stream = await handler.inference_stream(live_artifact(), path, {**payload, "stream": True})
        answer = fold_stream(stream_events([frame async for frame in stream.chunks]))
        for response in (buffered, stream.record_response):
            choice = response["choices"][0]
            assert choice["message"]["content"] == expected
            assert choice["meta_info"]["stop_reason"] == stop
            assert choice["token_ids"] == ids
            assert len(choice["logprobs"]["content"]) == len(ids)
        assert answer["choices"][0]["message"]["content"] == expected
        assert len(answer["choices"][0]["logprobs"]["content"]) == len(ids)

    asyncio.run(serve(generate_response(token_ids=ids), run))


@pytest.mark.unit
@settings(deadline=None)
@given(st.integers(2, 100))
def test_special_tool_markers_reach_the_parser_without_the_terminal_eos(marker):
    class Tokens(FakeTokenizer):
        eos_token_id = 1

        def decode(self, token_ids, *, skip_special_tokens=False):
            text = {marker: "[TOOL_CALLS]", 101: "{}", 1: "</s>"}
            return "".join(text.get(i, "") for i in token_ids if not skip_special_tokens or i == 101)

    class Parser:
        def has_tool_call(self, text):
            return text == "[TOOL_CALLS]{}"

        def parse_non_stream(self, text):
            return "", [ParsedToolCall(name="read", parameters="{}")]

    async def run(base_url, received):
        handler = VLLMInferenceHandler(
            base_url,
            model_path="model",
            tokenizer=Tokens(),
            force_reasoning=False,
            tool_call_parser="mistral",
            client=FixedParserClient(Parser()),
        )
        tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
        for message in await buffered_and_streamed_messages(handler, tools=tools):
            assert not message.get("content")
            assert [call["function"]["name"] for call in message["tool_calls"]] == ["read"]

    asyncio.run(serve(generate_response(token_ids=[marker, 101, 1]), run))


@pytest.mark.unit
@given(st.integers(1, 100), st.sampled_from(["max_tokens", "max_completion_tokens"]))
def test_vllm_null_fields_leave_the_supplied_limit_and_defaults_in_place(limit, key):
    handler = VLLMInferenceHandler(
        "http://unused", model_path="model", tokenizer=FakeTokenizer(), sampling_defaults={"temperature": 0.8}
    )
    body = {"messages": [{"role": "user", "content": "go"}], key: limit}
    nulls = dict.fromkeys(["max_tokens", "max_completion_tokens", "temperature", "n"])
    assert handler._chat_call("/v1/chat/completions", {**nulls, **body}).sampling_params == {
        "temperature": 0.8,
        "max_tokens": limit,
    }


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


@pytest.mark.unit
@settings(deadline=None, max_examples=14)
@given(st.text(alphabet="abc", min_size=1, max_size=6), st.sampled_from(["X", "XY", "XYZ"]), st.booleans())
def test_stop_must_end_after_the_protected_tokens(gap, stop, include):
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)
    visible = stop + gap
    ids = tokenizer.encode(visible + stop)

    async def run(base_url, received):
        handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=tokenizer, force_reasoning=False)
        for message in await buffered_and_streamed_messages(
            handler, stop=[stop], include_stop_str_in_output=include, vllm_sampling_params={"min_tokens": len(ids) - 1}
        ):
            assert message["content"] == visible + (stop if include else "")

    asyncio.run(serve(generate_response(token_ids=ids, stop_reason=stop), run))


@pytest.mark.unit
@settings(deadline=None, max_examples=10)
@given(st.text(alphabet="abc", min_size=1, max_size=7), st.booleans())
def test_streamed_thinking_omits_the_same_terminal_token_as_the_complete_message(thought, eos):
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)
    tokenizer.eos_token_id = 1
    terminal = 1 if eos else 2

    class Parser:
        def has_tool_call(self, text):
            return False

    async def run(base_url, received):
        handler = VLLMInferenceHandler(
            base_url,
            model_path="model",
            tokenizer=tokenizer,
            force_reasoning=True,
            tool_call_parser="mistral",
            client=FixedParserClient(Parser()),
        )
        tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
        return await buffered_and_streamed_messages(handler, tools=tools, logprobs=True)

    body = generate_response(token_ids=[*tokenizer.encode(thought), terminal], stop_reason=None if eos else terminal)
    for message in asyncio.run(serve(body, run)):
        assert message["reasoning_content"] == thought


@pytest.mark.unit
@settings(deadline=None, max_examples=12)
@given(st.text(alphabet="abc", min_size=1, max_size=6), st.sampled_from([".", "!", "。"]), st.booleans())
def test_parser_visible_terminal_stop_tokens_follow_the_requested_inclusion(text, stop, include):
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)

    class Parser:
        def has_tool_call(self, text):
            return False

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
        return await buffered_and_streamed_messages(
            handler, tools=tools, stop_token_ids=[ord(stop)], include_stop_str_in_output=include
        )

    body = generate_response(token_ids=tokenizer.encode(text + stop), stop_reason=ord(stop))
    for message in asyncio.run(serve(body, run)):
        assert message["content"] == text + (stop if include else "")


@pytest.mark.unit
@settings(deadline=None, max_examples=14)
@given(st.text(alphabet="abc", max_size=6), st.sampled_from(["é", "☂", "🐟"]), st.booleans())
@example("", "é", False)
def test_stop_boundary_survives_a_batched_incomplete_utf8_character(prefix, character, include):
    class ByteTokenizer(FakeTokenizer):
        def decode(self, token_ids, *, skip_special_tokens=False):
            return bytes(token_ids).decode(errors="replace")

    stop = "aX" + character
    ids = list((prefix + stop).encode())
    minimum = len(ids) - 1

    def grouped(body):
        # One event ends exactly at min_tokens, with all but the last byte of a multibyte character.
        events = stream_events_for(body)
        first = events[0]["choices"][0]
        first["token_ids"] = ids[:minimum]
        first["logprobs"]["content"] = [event["choices"][0]["logprobs"]["content"][0] for event in events[:-1]]
        return [events[0], events[-1]]

    async def run(base_url, received):
        handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=ByteTokenizer(), force_reasoning=False)
        return await buffered_and_streamed_messages(
            handler, stop=["X", stop], include_stop_str_in_output=include, vllm_sampling_params={"min_tokens": minimum}
        )

    response = generate_response(token_ids=ids, stop_reason=stop)
    for message in asyncio.run(serve(response, run, events_for=grouped)):
        assert (message.get("content") or "") == prefix + (stop if include else "")


@pytest.mark.unit
@settings(deadline=None, max_examples=8)
@given(st.booleans(), st.booleans(), st.booleans())
@example(True, False, False)
def test_stop_inclusion_never_exposes_eos_to_the_tool_parser(include, explicit, reported):
    tokenizer = TemplateTokenizer(QWEN3_PROMPTS)
    eos = tokenizer.eos_token_id = tokenizer.encode("<|im_end|>")[0]
    text = "<tool_call>{}</tool_call>"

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
        options = {"stop_token_ids": [eos]} if explicit else {}
        return await buffered_and_streamed_messages(
            handler, tools=tools, include_stop_str_in_output=include, **options
        )

    response = generate_response(token_ids=[*tokenizer.encode(text), eos], stop_reason=eos if reported else None)
    for message in asyncio.run(serve(response, run)):
        assert not message.get("content")
        assert [call["function"]["name"] for call in message["tool_calls"]] == ["read"]
