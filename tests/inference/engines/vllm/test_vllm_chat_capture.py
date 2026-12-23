"""The vLLM chat facade answers from the exact samples of ``/inference/v1/generate``."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from reef_client.provider_protocol import fold_stream, stream_events
from tests.support.tokenizers import FakeTokenizer, TemplateTokenizer

from reef.core.errors import UpstreamStatusError, inference_aborted
from reef.inference.engines.vllm.chat import (
    ParsedToolCall,
    VLLMGenerateClient,
    VLLMInferenceHandler,
    VLLMToolCallParser,
)
from reef.inference.types import InferenceArtifact, full_weight_name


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


def generate_response(*, finish_reason="stop"):
    content = [
        {"token": "token_id:20", "logprob": -0.25, "bytes": None},
        {"token": "token_id:21", "logprob": -0.5, "bytes": None},
    ]
    return {
        "request_id": "generate-tokens-1",
        "model": "served-model",
        "choices": [
            {"index": 0, "token_ids": [20, 21], "logprobs": {"content": content}, "finish_reason": finish_reason}
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }


async def serve(handler_body, run):
    """Run ``run(base_url, requests)`` against a fake engine whose generate route answers ``handler_body``."""
    received = []

    async def generate(request):
        assert request.path == "/inference/v1/generate"
        received.append(await request.json())
        body = handler_body(received[-1]) if callable(handler_body) else handler_body
        if isinstance(body, web.StreamResponse):
            return body
        if received[-1].get("stream"):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            choice = body["choices"][0]
            token_ids = list(choice.get("token_ids") or [])
            logprobs = (choice.get("logprobs") or {}).get("content")
            if not token_ids:
                event = {
                    "request_id": body.get("request_id"),
                    "choices": [{"index": 0, "token_ids": [], "finish_reason": choice.get("finish_reason")}],
                }
                if logprobs is not None:
                    event["choices"][0]["logprobs"] = {"content": []}
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            else:
                for index, token_id in enumerate(token_ids):
                    is_last = index == len(token_ids) - 1
                    chunk_choice = {
                        "index": 0,
                        "token_ids": [token_id],
                        "finish_reason": choice.get("finish_reason") if is_last else None,
                    }
                    if logprobs is not None:
                        chunk_choice["logprobs"] = {"content": [logprobs[index]]}
                    event = {"request_id": body.get("request_id"), "choices": [chunk_choice]}
                    if is_last and body.get("usage") is not None:
                        event["usage"] = body["usage"]
                    await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response
        return web.json_response(body)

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
    assert "logprobs" not in unaddressed["sampling_params"]
    with_logprobs = client.payload({"logprobs": True}, [1], sampling, stream=False)
    assert with_logprobs["sampling_params"]["logprobs"] == 0
    with pytest.raises(ValueError, match="max_completion_tokens"):
        client.sampling_params({"max_tokens": 0}, {})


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
def test_vllm_facade_streams_incrementally_as_openai_frames() -> None:
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/chat/completions",
            {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 2},
        )
        assert received[0]["stream"] is True
        frames = [frame async for frame in stream.chunks]
        events = [json.loads(frame[len(b"data: ") :]) for frame in frames if frame != b"data: [DONE]\n\n"]
        assert frames[-1] == b"data: [DONE]\n\n"
        deltas = [event["choices"][0]["delta"] for event in events]
        assert deltas[0] == {"role": "assistant"}
        assert deltas[-1] == {}
        assert "".join(delta.get("content", "") for delta in deltas) == "<20><21>"
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert {event["id"] for event in events} == {stream.record_response["id"]}
        assert "training" not in stream.record_response
        assert stream.headers["Content-Type"].startswith("text/event-stream")

    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
def test_vllm_streams_first_delta_before_subsequent_tokens_arrive() -> None:
    release_second = asyncio.Event()

    async def generate(request):
        body = await request.json()
        assert body["stream"] is True
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        first = {"request_id": "gated-1", "choices": [{"index": 0, "token_ids": [20], "finish_reason": None}]}
        await response.write(f"data: {json.dumps(first)}\n\n".encode())
        await release_second.wait()
        second = {"request_id": "gated-1", "choices": [{"index": 0, "token_ids": [21], "finish_reason": "stop"}]}
        await response.write(f"data: {json.dumps(second)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    async def run() -> None:
        app = web.Application()
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as server:
            handler = VLLMInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            stream = await handler.inference_stream(
                live_artifact(),
                "/v1/chat/completions",
                {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2},
            )
            iterator = stream.chunks.__aiter__()
            role_frame = await asyncio.wait_for(anext(iterator), timeout=2.0)
            assert b'"role": "assistant"' in role_frame
            first_frame = await asyncio.wait_for(anext(iterator), timeout=2.0)
            assert b'"content": "<20>"' in first_frame
            release_second.set()
            rest = [frame async for frame in iterator]
            assert any(b'"content": "<21>"' in frame for frame in rest)
            assert rest[-1] == b"data: [DONE]\n\n"
            assert stream.record_response["choices"][0]["message"]["content"] == "<20><21>"

    asyncio.run(run())


@pytest.mark.unit
def test_vllm_omits_logprobs_when_unrequested_and_requires_them_when_requested() -> None:
    no_logprobs = {
        "request_id": "no-lp-1",
        "choices": [{"index": 0, "token_ids": [20, 21], "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }

    async def run(base_url, received):
        handler = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        response = await handler.inference(
            live_artifact(),
            "/v1/chat/completions",
            {"model": "served-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2},
        )
        assert "logprobs" not in received[0]["sampling_params"]
        assert "logprobs" not in response["choices"][0]
        stream = await handler.inference_stream(
            live_artifact(),
            "/v1/chat/completions",
            {
                "model": "served-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2,
                "return_token_ids": True,
            },
        )
        [frame async for frame in stream.chunks]
        assert "logprobs" not in received[1]["sampling_params"]
        assert stream.record_response["choices"][0]["token_ids"] == [20, 21]
        with pytest.raises(UpstreamStatusError, match="log probabilities") as failure:
            await handler.inference(
                live_artifact(),
                "/v1/chat/completions",
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                    "logprobs": True,
                },
            )
        assert failure.value.status == 502 and failure.value.is_unusable_answer

    asyncio.run(serve(no_logprobs, run))


@pytest.mark.unit
def test_vllm_incremental_decoder_holds_split_utf8_until_complete() -> None:
    import threading

    from reef.inference.engines.vllm.chat import IncrementalTokenDecoder

    raw_bytes = "hi 🚀!".encode()
    split_at = raw_bytes.index(b"\xf0") + 2

    class ByteTokenizer:
        def decode(self, token_ids, *, skip_special_tokens=True):
            return bytes(token_ids).decode("utf-8", errors="replace")

    decoder = IncrementalTokenDecoder(ByteTokenizer(), threading.Lock())
    first = decoder.feed(list(raw_bytes[:split_at]))
    assert "\ufffd" not in first
    second = decoder.feed(list(raw_bytes[split_at:]))
    tail = decoder.finish()
    assert first + second + tail == "hi 🚀!"


@pytest.mark.unit
def test_vllm_facade_streams_anthropic_messages_from_the_buffered_turn() -> None:
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            "/v1/messages",
            {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 2},
        )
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
def test_vllm_buffered_anthropic_stream_rejects_unusable_tool_call_with_502(arguments: str) -> None:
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
        with pytest.raises(UpstreamStatusError, match="the engine's answer is not usable") as failure:
            await backend.inference_stream(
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
        assert failure.value.status == 502 and failure.value.is_unusable_answer

    asyncio.run(serve(generate_response(), run))


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_vllm_facade_streams_an_engine_abort_that_the_service_detects(path) -> None:
    async def run(base_url, received):
        backend = VLLMInferenceHandler(base_url, model_path="model", tokenizer=FakeTokenizer())
        stream = await backend.inference_stream(
            live_artifact(),
            path,
            {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 2},
        )
        [frame async for frame in stream.chunks]
        assert inference_aborted(stream.record_response)

    asyncio.run(serve(generate_response(finish_reason="abort"), run))


@pytest.mark.unit
@pytest.mark.parametrize("finish_reason", ["stop", "abort"])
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
        expected_finish_reason = "abort" if finish_reason == "abort" else "tool_calls"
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
        assert stream.record_response["stop_reason"] == ("end_turn" if finish_reason == "abort" else "tool_use")
        assert inference_aborted(stream.record_response) is (finish_reason == "abort")
        assert stream.record_response["content"][0]["type"] == "tool_use"

    asyncio.run(serve(generate_response(finish_reason=finish_reason), run))


@pytest.mark.unit
def test_vllm_facade_requires_a_tool_parser_for_tool_requests() -> None:
    backend = VLLMInferenceHandler("http://unused", model_path="model", tokenizer=FakeTokenizer())
    with pytest.raises(ValueError, match="tool_call_parser"):
        backend._chat_call(
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
            },
        )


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
