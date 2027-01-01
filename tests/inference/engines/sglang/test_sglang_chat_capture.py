from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import ANY

import pytest
from aiohttp import ClientPayloadError, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import given
from hypothesis import strategies as st
from reef_client.provider_protocol import fold_stream, stream_events
from tests.support import tokenizers
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app

from reef.artifact.artifact import Artifact
from reef.core.errors import UpstreamStatusError, inference_aborted
from reef.core.serving import ServedArtifact
from reef.core.trajectory.atif import exchange_messages
from reef.core.trajectory.rendering import normalize_messages_for_template
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.harness.capture import call_answered
from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE
from reef.inference.api.streaming import stream_record
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    _AnthropicEventWriter,
    _OpenAIChunkWriter,
    remaining_tool_arguments,
    sse_failure,
    sse_json_event_batches,
)
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.sglang.chat import NativeStreamCapture, SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.types import InferenceArtifact, full_weight_name
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class RecordingClient(SGLangGenerateClient):
    """The SGLang client with a fake tool parser per request; remembers what the handler asked for."""

    def __init__(self, parser_type, inputs=None) -> None:
        self._parser_type = parser_type
        self._inputs = inputs

    def tool_parser(self, tools, parser_name, tokenizer):
        if self._inputs is not None:
            self._inputs.update(tools=tools, parser_name=parser_name)
        return self._parser_type()


class FakeTokenizer(tokenizers.FakeTokenizer):
    """The shared fake, which decodes the first token only and keeps special tokens, as these tests read it."""

    def decode(self, token_ids, *, skip_special_tokens=False):
        assert skip_special_tokens is False
        return f"<{token_ids[0]}>"


class HybridThinkingTokenizer(FakeTokenizer):
    """A Qwen3.5-style hybrid template: <think> opens by default and closes at once for enable_thinking=False."""

    vocabulary = {10: "<user>", 11: "<assistant>", 12: "<think>", 13: "\n", 14: "</think>"}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        prompt = super().apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs
        )
        if kwargs.get("enable_thinking", True):
            return [*prompt, 12, 13]
        return [*prompt, 12, 13, 13, 14, 13, 13]

    def decode(self, token_ids, *, skip_special_tokens=False):
        return "".join(self.vocabulary[token_id] for token_id in token_ids)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "force_reasoning", "message"),
    [
        ("No tags here.", False, {"role": "assistant", "content": "No tags here."}),
        ("<think>still thinking", False, {"role": "assistant", "content": "", "reasoning_content": "still thinking"}),
        (
            "<think>a</think>\n\nb</think>c",
            False,
            {"role": "assistant", "content": "b</think>c", "reasoning_content": "a"},
        ),
        (
            "plan the call\n<tool_call>{}</tool_call>",
            True,
            {"role": "assistant", "content": "<tool_call>{}</tool_call>", "reasoning_content": "plan the call"},
        ),
    ],
)
def test_reasoning_split_follows_sglang_qwen3_parser(text, force_reasoning, message) -> None:
    """A leading <think> starts reasoning; the first </think> or <tool_call> ends it."""
    split, _ = SGLangInferenceHandler._assistant_message(text, None, force_reasoning=force_reasoning)
    assert split == message


THINKING = {"role": "assistant", "content": "", "reasoning_content": "The answer is 5."}
ANSWERING = {"role": "assistant", "content": "The answer is 5."}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("handler_kwargs", "request_kwargs", "message"),
    [
        (None, {}, THINKING),
        (None, {"enable_thinking": False}, ANSWERING),
        # The handler's own default applies when the request omits the key; the request's key wins.
        ({"enable_thinking": False}, None, ANSWERING),
        ({"enable_thinking": False}, {"enable_thinking": True}, THINKING),
    ],
)
def test_chat_facade_splits_a_tag_free_reply_by_the_rendered_prompt(
    tmp_path, handler_kwargs, request_kwargs, message
) -> None:
    """A tag-free sample is truncated reasoning after an open <think>, and the answer after a closed one."""

    async def run() -> None:
        async def generate(request):
            return web.json_response(
                {
                    "text": "The answer is 5.",
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.25, 20], [-0.5, 21]],
                        "weight_version": "wv-9",
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        payload = {
            "model": "served-model",
            "messages": [{"role": "user", "content": "what is 2+3?"}],
            "max_completion_tokens": 2,
        }
        if request_kwargs is not None:
            payload["chat_template_kwargs"] = request_kwargs
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=HybridThinkingTokenizer(),
                chat_template_kwargs=handler_kwargs,
            )
            response = await backend.inference(local_artifact(tmp_path), "/v1/chat/completions", payload)

        assert response["choices"][0]["message"] == message
        assert "prompt_token_ids" not in response and "token_ids" not in response["choices"][0]

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    "answer",
    [
        {"text": "The answer is 5."},
        {"text": "The answer is 5.", "meta_info": {"finish_reason": {"type": "stop"}}},
        {"meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.25, 20]]}},
        {"text": "", "meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": []}},
    ],
)
def test_an_engine_answer_without_the_sample_is_the_engines_failure_not_a_bad_request(tmp_path, answer) -> None:
    """The service gives a caller the status of an ``UpstreamStatusError``: 502 here, where a ``ValueError`` is 400."""

    async def run() -> None:
        async def generate(request):
            return web.json_response(answer)

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            with pytest.raises(UpstreamStatusError, match="the engine's answer is not usable") as failure:
                await backend.inference(
                    local_artifact(tmp_path),
                    "/v1/chat/completions",
                    {"model": "served-model", "messages": [{"role": "user", "content": "what is 2+3?"}]},
                )
        finally:
            await server.close()
        assert failure.value.status == 502 and failure.value.is_unusable_answer

    asyncio.run(run())


@pytest.mark.unit
def test_handler_chat_template_kwargs_must_not_carry_tools() -> None:
    with pytest.raises(ValueError, match="tools is reserved"):
        SGLangInferenceHandler("http://engine", model_path="model", chat_template_kwargs={"tools": []})


def local_artifact(tmp_path) -> InferenceArtifact:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    return InferenceArtifact.from_artifact(Artifact.local(checkpoint))


def live_artifact() -> InferenceArtifact:
    return InferenceArtifact("artifact:engine:6")


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["transport", "trailing-data"])
def test_native_terminal_marker_does_not_hide_a_late_failure(failure) -> None:
    async def chunks():
        yield b'data: {"text":"answer"}\n\ndata: [DONE]\n\n'
        if failure == "transport":
            raise ClientPayloadError("truncated body")
        yield b'data: {"text":"unexpected continuation"}\n\n'

    async def run():
        with pytest.raises((ClientPayloadError, ValueError)):
            [events async for events in sse_json_event_batches(chunks())]

    asyncio.run(run())


@pytest.mark.unit
def test_the_events_of_a_chunk_come_as_one_list_and_those_before_a_bad_event_come_first() -> None:
    async def read(*chunks: bytes) -> tuple[list[list[dict]], str | None]:
        async def given():
            for chunk in chunks:
                yield chunk

        batches = []
        try:
            async for events in sse_json_event_batches(given()):
                batches.append(events)
        except ValueError as error:
            return batches, str(error)
        return batches, None

    first, second, third = (f'data: {{"text":"{text}"}}\n\n'.encode() for text in "abc")
    done = b"data: [DONE]\n\n"
    assert asyncio.run(read(first + second, b": comment\n\n", third[:9], third[9:] + done)) == (
        [[{"text": "a"}, {"text": "b"}], [{"text": "c"}]],
        None,
    )
    assert asyncio.run(read(first + b"data: 7\n\n" + second)) == (
        [[{"text": "a"}]],
        "native stream event must be a JSON object",
    )
    # An event that the last chunk leaves without its empty line is read at the end.
    assert asyncio.run(read(first + second[:-2])) == ([[{"text": "a"}], [{"text": "b"}]], None)


@pytest.mark.unit
@pytest.mark.parametrize("include_usage", [False, True])
@pytest.mark.parametrize("value", ["plain", 'quote " and \\ and \n', "é 你好 \U0001f600 \x00 \u2028"])
def test_a_delta_chunk_has_the_bytes_of_the_chunk_that_is_encoded_whole(include_usage: bool, value: str) -> None:
    writer = _OpenAIChunkWriter('chat "1"', model="m é", created=7, include_usage=include_usage)
    assert writer.text(value) == [writer._chunk({"content": value})]
    assert writer.thinking(value) == [writer._chunk({"reasoning_content": value})]


@pytest.mark.unit
@pytest.mark.parametrize("include_usage", [False, True])
def test_a_delta_chunk_that_does_not_encode_raises_the_error_of_the_chunk_that_is_encoded_whole(
    include_usage: bool,
) -> None:
    """Text with a lone surrogate has no UTF-8 form. The message of the error goes to the client and to the record,
    and it names the position in the frame."""
    writer = _OpenAIChunkWriter("chat-1", model="m", created=7, include_usage=include_usage)
    for write, field in ((writer.text, "content"), (writer.thinking, "reasoning_content")):
        with pytest.raises(UnicodeEncodeError) as whole:
            writer._chunk({field: "ab\ud83dcd"})
        with pytest.raises(UnicodeEncodeError) as delta:
            write("ab\ud83dcd")
        assert str(delta.value) == str(whole.value)


@pytest.mark.unit
def test_native_stream_capture_rejects_cumulative_chunks() -> None:
    capture = NativeStreamCapture()
    capture.accept(
        {
            "text": "a",
            "output_ids": [20],
            "meta_info": {
                "completion_tokens": 1,
                "output_token_logprobs": [[-0.5, 20]],
            },
        }
    )

    with pytest.raises(ValueError, match="--incremental-streaming-output"):
        capture.accept(
            {
                "text": "answer",
                "output_ids": [20, 21],
                "meta_info": {
                    "completion_tokens": 2,
                    "output_token_logprobs": [[-0.5, 20], [-0.25, 21]],
                },
            }
        )


@pytest.mark.unit
def test_chat_facade_forwards_only_an_explicit_lora_path() -> None:
    backend = SGLangInferenceHandler(
        "http://unused",
        model_path="model",
        tokenizer=FakeTokenizer(),
    )

    without_adapter = backend.client.payload({}, [10, 11], {}, stream=False)
    with_adapter = backend.client.payload({"lora_path": "reef_lora"}, [10, 11], {}, stream=False)

    assert "lora_path" not in without_adapter
    assert with_adapter["lora_path"] == "reef_lora"


@pytest.mark.unit
def test_developer_message_reaches_the_template_as_a_system_message(tmp_path) -> None:
    async def run() -> None:
        async def generate(request):
            return web.json_response(
                {
                    "text": "Paris",
                    "output_ids": [20],
                    "meta_info": {"finish_reason": {"type": "stop"}, "completion_tokens": 1},
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            tokenizer = FakeTokenizer()
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=tokenizer
            )
            response = await backend.inference(
                local_artifact(tmp_path),
                "/v1/chat/completions",
                {
                    "model": "served-model",
                    "messages": [
                        {"role": "developer", "content": "Answer in French."},
                        {"role": "user", "content": "What is the capital of Italy?"},
                    ],
                    "max_tokens": 5,
                },
            )
        finally:
            await server.close()

        assert tokenizer.rendered_messages == (
            [
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "What is the capital of Italy?"},
            ],
            {},
        )
        assert response["choices"][0]["message"]["content"] == "Paris"

    asyncio.run(run())


@pytest.mark.unit
def test_leading_system_and_developer_messages_become_one() -> None:
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": "Answer in French."},
        {"role": "user", "content": "hello"},
    ]
    served = SGLangInferenceHandler._template_messages(messages)
    assert served == [
        {"role": "system", "content": "Be brief.\n\nAnswer in French."},
        {"role": "user", "content": "hello"},
    ]
    # Training renders the same request with the shared normalizer, so its prompt matches the served one.
    assert normalize_messages_for_template(messages) == served


@pytest.mark.unit
def test_chat_facade_answers_from_engine_native_ids_without_retokenizing(tmp_path) -> None:
    async def run() -> None:
        async def generate(request):
            assert request.path == "/generate"
            assert await request.json() == {
                "input_ids": [10, 11],
                "sampling_params": {
                    "max_new_tokens": 2,
                    "temperature": 0.7,
                    "top_p": 0.9,
                },
                "return_logprob": True,
                "stream": False,
                "top_logprobs_num": 1,
            }
            return web.json_response(
                {
                    "text": "decoded answer",
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.25, 20], [-0.5, 21]],
                        "weight_version": "wv-7",
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            tokenizer = FakeTokenizer()
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=tokenizer,
            )
            response = await backend.inference(
                local_artifact(tmp_path),
                "/v1/chat/completions",
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_completion_tokens": 2,
                    "logprobs": True,
                    "top_logprobs": 1,
                    "return_token_ids": True,
                },
            )
        finally:
            await server.close()

        assert tokenizer.rendered_messages == ([{"role": "user", "content": "hello"}], {})
        assert response["choices"][0]["message"]["content"] == "decoded answer"
        meta = response["choices"][0]["meta_info"]
        assert meta["runtime_load_id"] == "wv-7" and "output_token_logprobs" not in meta
        logprobs = response["choices"][0]["logprobs"]["content"]
        assert [(item["token"], item["logprob"]) for item in logprobs] == [("<20>", -0.25), ("<21>", -0.5)]
        assert (response["prompt_token_ids"], response["choices"][0]["token_ids"]) == ([10, 11], [20, 21])
        assert "training" not in response, "serving returns no training tensors"

    asyncio.run(run())


@pytest.mark.unit
def test_pinned_chat_sends_the_selected_weight_name_and_the_base_model() -> None:
    body = {
        "text": "answer",
        "meta_info": {
            "finish_reason": {"type": "stop"},
            "completion_tokens": 3,
            "output_token_logprobs": [[-0.1, 20], [-0.2, 21], [-0.3, 22]],
        },
    }
    artifact = InferenceArtifact("artifact-A", served_model=full_weight_name("/remote/model", "engine:6"))

    async def run():
        async def generate(request):
            assert request.headers["x-reef-served-model"] == artifact.served_model
            assert "lora_path" not in await request.json()
            return web.json_response(body)

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            payload = handler.address_model({"messages": [{"role": "user", "content": "hi"}]}, artifact.served_model)
            assert payload["model"] == "model"
            assert (await handler.inference(artifact, "/v1/chat/completions", payload))["choices"]

    asyncio.run(run())


@pytest.mark.unit
def test_chat_facade_parses_tool_calls(tmp_path) -> None:
    async def run() -> None:
        async def generate(request):
            assert (await request.json())["input_ids"] == [10, 11]
            return web.json_response(
                {
                    "text": '<tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</tool_call>',
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.1, 20], [-0.2, 21]],
                        "weight_version": "wv-tools",
                    },
                }
            )

        class FakeToolParser:
            @staticmethod
            def has_tool_call(text):
                return text.startswith("<tool_call>")

            @staticmethod
            def parse_non_stream(text):
                del text
                return "", [
                    SimpleNamespace(
                        name="read_file",
                        parameters='{"path":"README.md"}',
                        tool_index=0,
                    )
                ]

        parser_inputs = {}

        parser_factory = RecordingClient(FakeToolParser, parser_inputs)

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            tokenizer = FakeTokenizer()
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=tokenizer,
                tool_call_parser="qwen25",
                client=parser_factory,
            )
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ]
            response = await backend.inference(
                local_artifact(tmp_path),
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "read README"}],
                    "tools": tools,
                    "tool_choice": "auto",
                    "max_completion_tokens": 2,
                },
            )
        finally:
            await server.close()

        assert parser_inputs == {"tools": tools, "parser_name": "qwen25"}
        assert tokenizer.rendered_messages == (
            [{"role": "user", "content": "read README"}],
            {"tools": tools},
        )
        choice = response["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["content"] is None
        assert choice["message"]["tool_calls"][0]["function"] == {
            "name": "read_file",
            "arguments": '{"path":"README.md"}',
        }
        assert "training" not in response

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize(("engine_reason", "expected"), [("stop", "tool_calls"), ("length", "length")])
def test_a_tool_call_cut_by_the_token_limit_keeps_its_length_finish_reason(
    tmp_path, path, engine_reason, expected
) -> None:
    """A parser that reads a call the token limit cut short must not report the reply as whole.

    A tool parser (SGLang's ``qwen3_coder``, for one) reads a call that is not closed, so a reply the token limit
    ends inside an argument comes with a call and the engine's ``length``. The client must hear ``length`` (and
    ``max_tokens`` from the Anthropic endpoint), not ``tool_calls`` (``tool_use``), so that no client runs half of
    a call and the cut turn does not train.
    """
    call_text = '<tool_call>{"name":"write_file","arguments":{"content":"keep()"}}</tool_call>'
    arguments = '{"content":"keep()"}'

    class FakeToolParser:
        @staticmethod
        def has_tool_call(text):
            return "<tool_call>" in text

        @staticmethod
        def parse_stream_chunk(text):
            if text != call_text:
                return text, []
            return "", [SimpleNamespace(name="write_file", parameters=arguments, tool_index=0)]

        @staticmethod
        def parse_non_stream(text):
            return text.partition("<tool_call>")[0], [
                SimpleNamespace(name="write_file", parameters=arguments, tool_index=0)
            ]

    async def run() -> None:
        async def generate(request):
            meta = {"finish_reason": {"type": engine_reason}, "completion_tokens": 1}
            event = {"text": call_text, "output_ids": [20], "meta_info": meta}
            if not (await request.json())["stream"]:
                return web.json_response(event)
            return web.Response(
                text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n", content_type="text/event-stream"
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen25",
                client=RecordingClient(FakeToolParser),
            )
            artifact = local_artifact(tmp_path)
            schema = {"type": "object", "properties": {"content": {"type": "string"}}}
            tool = (
                {"name": "write_file", "input_schema": schema}
                if path == "/v1/messages"
                else {"type": "function", "function": {"name": "write_file", "parameters": schema}}
            )
            payload = {
                "model": "served-model",
                "messages": [{"role": "user", "content": "write it"}],
                "tools": [tool],
                "max_tokens": 2,
            }
            buffered = await backend.inference(artifact, path, payload)
            stream = await backend.inference_stream(artifact, path, {**payload, "stream": True})
            body = b"".join([chunk async for chunk in stream.chunks])
            recorded = stream_record(stream, body, complete=True)
        finally:
            await server.close()

        if path == "/v1/messages":
            expected_stop = {"tool_calls": "tool_use", "length": "max_tokens"}[expected]
            assert buffered["stop_reason"] == recorded["stop_reason"] == expected_stop
            assert buffered["content"][-1]["type"] == "tool_use"
            assert recorded["content"][-1]["type"] == "tool_use"
        else:
            assert buffered["choices"][0]["finish_reason"] == expected
            assert recorded["choices"][0]["finish_reason"] == expected
            assert buffered["choices"][0]["message"]["tool_calls"]
            closing = [
                choice["finish_reason"]
                for line in body.splitlines()
                if line.startswith(b"data: {")
                for choice in json.loads(line[6:]).get("choices", [])
                if choice.get("finish_reason") is not None
            ]
            assert closing[-1] == expected

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("asks_for_tokens", [False, True])
def test_anthropic_facade_normalizes_messages_and_returns_no_training_block(tmp_path, asks_for_tokens) -> None:
    """Reef's extension of Anthropic Messages: ``logprobs`` and ``return_token_ids`` add the sampled tokens' log
    probabilities and token IDs at the top level of the message."""

    async def run() -> None:
        async def generate(request):
            native = await request.json()
            assert native == {
                "input_ids": [10, 11],
                "sampling_params": {
                    "max_new_tokens": 2,
                    "temperature": 0.4,
                    "stop": ["DONE"],
                },
                "return_logprob": asks_for_tokens,
                "stream": False,
            }
            if asks_for_tokens:
                body = {
                    "text": "working\n</think>\nFinished.",
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.2, 20], [-0.4, 21]],
                        "weight_version": "wv-anthropic",
                    },
                }
            else:
                body = {
                    "text": "working\n</think>\nFinished.",
                    "output_ids": [20, 21],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": "wv-anthropic",
                    },
                }
            return web.json_response(body)

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            tokenizer = FakeTokenizer()
            # The sample carries only the closing tag: the template pre-opens <think>, which the fake cannot show.
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=tokenizer,
                force_reasoning=True,
            )
            response = await backend.inference(
                local_artifact(tmp_path),
                "/v1/messages",
                {
                    "model": "served-model",
                    "system": [{"type": "text", "text": "Be concise."}],
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Hello"},
                                {"type": "text", "text": "there"},
                            ],
                        }
                    ],
                    "max_tokens": 2,
                    "temperature": 0.4,
                    "stop_sequences": ["DONE"],
                    **({"logprobs": True, "return_token_ids": True} if asks_for_tokens else {}),
                },
            )
        finally:
            await server.close()

        tokens = {
            "logprobs": {
                "content": [
                    {"token": "<20>", "bytes": list(b"<20>"), "logprob": -0.2, "top_logprobs": [ANY]},
                    {"token": "<21>", "bytes": list(b"<21>"), "logprob": -0.4, "top_logprobs": [ANY]},
                ]
            },
            "token_ids": [20, 21],
            "prompt_token_ids": [10, 11],
        }
        assert {key: response[key] for key in tokens if key in response} == (tokens if asks_for_tokens else {})
        canonical_messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello\nthere"},
        ]
        assert tokenizer.rendered_messages == (canonical_messages, {})
        assert response["type"] == "message"
        assert response["role"] == "assistant"
        assert response["stop_reason"] == "end_turn"
        assert response["usage"] == {"input_tokens": 2, "output_tokens": 2}
        assert response["content"] == [
            {"type": "thinking", "thinking": "working", "signature": LOCAL_THINKING_SIGNATURE},
            {"type": "text", "text": "Finished."},
        ]
        assert "training" not in response
        assert "meta_info" not in response, "only an engine abort adds meta_info"

    asyncio.run(run())


@pytest.mark.unit
def test_anthropic_count_tokens_uses_the_exact_template_without_exposing_training(tmp_path) -> None:
    tokenizer = FakeTokenizer()
    backend = SGLangInferenceHandler(
        "http://unused",
        model_path="model",
        tokenizer=tokenizer,
    )

    response = asyncio.run(
        backend.inference(
            local_artifact(tmp_path),
            "/v1/messages/count_tokens",
            {
                "model": "served-model",
                "system": "Be concise.",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
    )

    assert tokenizer.rendered_messages == (
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "hello"},
        ],
        {},
    )
    assert response == {"input_tokens": 2}


@pytest.mark.unit
def test_anthropic_facade_converts_tool_history_and_sampled_tool_use(tmp_path) -> None:
    async def run() -> None:
        async def generate(request):
            assert (await request.json())["input_ids"] == [10, 11]
            return web.json_response(
                {
                    "text": '<tool_call>{"name":"write_file","arguments":{"path":"out.txt"}}</tool_call>',
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.1, 20]],
                        "weight_version": "wv-tools",
                    },
                }
            )

        class FakeToolParser:
            @staticmethod
            def has_tool_call(text):
                return text.startswith("<tool_call>")

            @staticmethod
            def parse_non_stream(text):
                del text
                return "", [SimpleNamespace(name="write_file", parameters={"path": "out.txt"})]

        parser_inputs = {}

        parser_factory = RecordingClient(FakeToolParser, parser_inputs)

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            tokenizer = FakeTokenizer()
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=tokenizer,
                tool_call_parser="qwen25",
                client=parser_factory,
            )
            response = await backend.inference(
                local_artifact(tmp_path),
                "/v1/messages",
                {
                    "model": "served-model",
                    "messages": [
                        {"role": "user", "content": "Read the file"},
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "toolu_read",
                                    "name": "read_file",
                                    "input": {"path": "in.txt"},
                                }
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "toolu_read",
                                    "content": [{"type": "text", "text": "contents"}],
                                },
                                {"type": "text", "text": "Now write it"},
                            ],
                        },
                    ],
                    "tools": [
                        {
                            "name": "write_file",
                            "description": "Write a file",
                            "input_schema": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                            },
                        }
                    ],
                    "tool_choice": {"type": "auto"},
                    "max_tokens": 1,
                },
            )
        finally:
            await server.close()

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                    "description": "Write a file",
                },
            }
        ]
        assert parser_inputs == {"tools": openai_tools, "parser_name": "qwen25"}
        rendered_messages, rendered_kwargs = tokenizer.rendered_messages
        assert rendered_messages[1]["tool_calls"][0]["function"]["arguments"] == {"path": "in.txt"}
        assert rendered_messages[2] == {"role": "tool", "tool_call_id": "toolu_read", "content": "contents"}
        assert rendered_messages[3] == {"role": "user", "content": "Now write it"}
        assert rendered_kwargs == {"tools": openai_tools}
        assert response["stop_reason"] == "tool_use"
        assert response["content"][0]["type"] == "tool_use"
        assert response["content"][0]["name"] == "write_file"
        assert response["content"][0]["input"] == {"path": "out.txt"}
        assert "training" not in response

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("finished", [True, False], ids=["finished", "missing-finish"])
def test_pinned_stream_ends_with_its_terminal_event_only_after_a_finish_reason(finished) -> None:
    artifact = InferenceArtifact("artifact-A", served_model=full_weight_name("/remote/model", "engine:6"))
    # Each sampled token has its own log probability, so the client's entries show their alignment.
    sampled = [("<20>", -0.25), ("<21>", -0.75)]

    async def run() -> None:
        async def generate(request):
            assert request.headers["x-reef-served-model"] == artifact.served_model
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for index, text in enumerate(("first", "later")):
                event = {
                    "text": text,
                    "output_ids": [20 + index],
                    "meta_info": {
                        "completion_tokens": index + 1,
                        "output_token_logprobs": [[sampled[index][1], 20 + index]],
                        "finish_reason": {"type": "stop"} if index == 1 and finished else None,
                    },
                }
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            stream = await handler.inference_stream(
                artifact,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_completion_tokens": 2,
                    "stream": True,
                    "logprobs": True,
                },
            )
            body = bytearray()
            try:
                with nullcontext() if finished else pytest.raises(ValueError, match="without a finish reason"):
                    async for chunk in stream.chunks:
                        body.extend(chunk)
            finally:
                await stream.close()
            assert b'"content": "first"' in body
            assert b'"content": "later"' in body
            assert body.endswith(b"data: [DONE]\n\n") is finished
            assert (stream.record_response is not None) is finished
            error_frames = [frame for frame in bytes(body).split(b"\n\n") if sse_failure(frame) is not None]
            assert bool(error_frames) is (not finished)
            streamed = [
                (entry["token"], entry["logprob"])
                for line in bytes(body).split(b"\n")
                if line.startswith(b"data: {")
                for choice in json.loads(line.removeprefix(b"data: ")).get("choices", ())
                for entry in (choice.get("logprobs") or {}).get("content", [])
            ]
            assert streamed == sampled
            if finished:
                recorded = stream.record_response["choices"][0]["logprobs"]["content"]
                assert [(entry["token"], entry["logprob"]) for entry in recorded] == sampled

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("include_usage", [False, True])
def test_streaming_chat_keeps_the_exact_response_for_recording(tmp_path, include_usage) -> None:
    async def run() -> None:
        text_parts = [f"chunk-{index};" for index in range(2048)]

        async def generate(request):
            native = await request.json()
            assert native["stream"] is True
            assert native["sampling_params"]["stream_interval"] == 1
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for token_count, text in enumerate(text_parts, start=1):
                output_id = token_count + 19
                event = {
                    "text": text,
                    "output_ids": [output_id],
                    "meta_info": {
                        "finish_reason": {"type": "stop"} if token_count == len(text_parts) else None,
                        "completion_tokens": token_count,
                        "output_token_logprobs": [[-0.5, output_id]],
                        "weight_version": "engine:6",
                    },
                }
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
            )
            stream = await backend.inference_stream(
                local_artifact(tmp_path),
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_completion_tokens": len(text_parts),
                    "logprobs": True,
                    "return_token_ids": True,
                    "stream_options": {"include_usage": include_usage},
                    "stream": True,
                },
            )
            body = b"".join([chunk async for chunk in stream.chunks])
        finally:
            await server.close()

        assert text_parts[0].encode() in body
        assert b'"logprobs": {"content":' in body
        assert body.endswith(b"data: [DONE]\n\n")
        chunks = [json.loads(frame[6:]) for frame in body.split(b"\n\n") if frame.startswith(b"data: {")]
        last_chunk = next(chunk for chunk in reversed(chunks) if chunk["choices"])
        assert (last_chunk["prompt_token_ids"], last_chunk["choices"][0]["token_ids"]) == (
            [10, 11],
            list(range(20, 20 + len(text_parts))),
        )
        usage_chunks = [chunk for chunk in chunks if chunk["choices"] == []]
        if include_usage:
            assert [chunk["usage"] for chunk in usage_chunks] == [
                {"prompt_tokens": 2, "completion_tokens": len(text_parts), "total_tokens": len(text_parts) + 2}
            ]
            assert all(chunk["usage"] is None for chunk in chunks if chunk["choices"])
        else:
            assert not usage_chunks
            assert all("usage" not in chunk for chunk in chunks)
        recorded = stream_record(stream, body, complete=True)
        assert recorded["choices"][0]["message"]["content"] == "".join(text_parts)
        assert [item["logprob"] for item in recorded["choices"][0]["logprobs"]["content"]] == [-0.5] * len(text_parts)
        assert (recorded["prompt_token_ids"], recorded["choices"][0]["token_ids"]) == (
            [10, 11],
            list(range(20, 20 + len(text_parts))),
        )
        assert "training" not in recorded
        assert recorded["stream_delivery"]["complete"] is True

    asyncio.run(run())


@pytest.mark.unit
def test_streaming_anthropic_messages_emits_native_sse_and_records_the_message(tmp_path) -> None:
    async def run() -> None:
        release_final = asyncio.Event()

        async def generate(request):
            native = await request.json()
            assert native["stream"] is True
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            first = {
                "text": "ans",
                "output_ids": [20],
                "meta_info": {
                    "finish_reason": None,
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.5, 20]],
                    "weight_version": "engine:6",
                },
            }
            await response.write(f"data: {json.dumps(first)}\n\n".encode())
            await release_final.wait()
            final = {
                "text": "wer",
                "output_ids": [21],
                "meta_info": {
                    "finish_reason": {"type": "length"},
                    "completion_tokens": 2,
                    "output_token_logprobs": [[-0.25, 21]],
                    "weight_version": "engine:8",
                },
            }
            await response.write(f"data: {json.dumps(final)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
            )
            stream = await backend.inference_stream(
                live_artifact(),
                "/v1/messages",
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2,
                    "stream": True,
                },
            )
            iterator = stream.chunks.__aiter__()
            # message_start and the first real content delta arrive while the
            # upstream generation is still blocked before its final token.
            chunks = [await anext(iterator)]
            while b'"type": "text_delta", "text": "ans"' not in chunks[-1]:
                chunks.append(await anext(iterator))
            assert stream.record_response is None
            release_final.set()
            chunks.extend([chunk async for chunk in iterator])
            body = b"".join(chunks)
        finally:
            await server.close()

        text = body.decode()
        assert "event: message_start" in text
        assert '"type": "text_delta", "text": "ans"' in text
        assert '"type": "text_delta", "text": "wer"' in text
        assert '"stop_reason": "max_tokens"' in text
        assert text.endswith('event: message_stop\ndata: {"type": "message_stop"}\n\n')
        assert "[DONE]" not in text
        recorded = stream_record(stream, body, complete=True)
        assert recorded["type"] == "message"
        assert recorded["content"] == [{"type": "text", "text": "answer"}]
        assert "training" not in recorded
        assert recorded["stream_delivery"]["complete"] is True

    asyncio.run(run())


@pytest.mark.unit
def test_sglang_omits_logprobs_when_unrequested_for_buffered_and_streaming(tmp_path) -> None:
    received = []
    artifact = local_artifact(tmp_path)

    async def run() -> None:
        async def generate(request):
            payload = await request.json()
            received.append(payload)
            if payload["stream"]:
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                event = {
                    "text": "ok",
                    "output_ids": [20],
                    "meta_info": {"completion_tokens": 1, "finish_reason": {"type": "stop"}},
                }
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
                await response.write(b"data: [DONE]\n\n")
                return response
            return web.json_response(
                {"text": "ok", "output_ids": [20], "meta_info": {"finish_reason": {"type": "stop"}}}
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            buffered = await handler.inference(
                artifact,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2},
            )
            assert buffered["choices"][0]["message"]["content"] == "ok"
            stream = await handler.inference_stream(
                artifact,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2, "stream": True},
            )
            [frame async for frame in stream.chunks]
            assert stream.record_response["choices"][0]["message"]["content"] == "ok"
            assert received[0]["return_logprob"] is False and received[1]["return_logprob"] is False
            with pytest.raises(UpstreamStatusError, match="log probabilities") as failure:
                await handler.inference(
                    artifact,
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2, "logprobs": True},
                )
            assert failure.value.status == 502 and failure.value.is_unusable_answer
            assert received[2]["return_logprob"] is True

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_streaming_records_an_engine_abort_that_the_service_detects(path) -> None:
    async def run() -> None:
        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            event = {
                "text": "ans",
                "output_ids": [20],
                "meta_info": {
                    "finish_reason": {"type": "abort", "message": "Aborted"},
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.5, 20]],
                    "weight_version": "engine:6",
                },
            }
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            stream = await backend.inference_stream(
                live_artifact(),
                path,
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2,
                    "stream": True,
                },
            )
            sent = [chunk async for chunk in stream.chunks]
        finally:
            await server.close()

        assert inference_aborted(stream.record_response)
        # The reply that the client folds names the abort too, so a capture does not count the call as answered.
        assert not call_answered(200, fold_stream(stream_events(sent)), streamed=True)

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("pre_opened", [False, True])
def test_a_reply_without_an_opening_tag_has_the_same_split_buffered_and_streamed(pre_opened: bool) -> None:
    text = "\nwork  </think>\n\nanswer"

    async def run() -> tuple[dict[str, object], dict[str, object]]:
        async def generate(request):
            meta = {"finish_reason": {"type": "stop"}, "completion_tokens": 1, "output_token_logprobs": [[-0.5, 20]]}
            if not (await request.json())["stream"]:
                return web.json_response({"text": text, "output_ids": [20], "meta_info": meta})
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for index, piece in enumerate((text[:8], text[8:])):
                event = {
                    "text": piece,
                    "output_ids": [20 + index],
                    "meta_info": (
                        {**meta, "completion_tokens": index + 1, "output_token_logprobs": [[-0.5, 20 + index]]}
                        if index
                        else {**meta, "finish_reason": None}
                    ),
                }
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        payload = {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 2}
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                force_reasoning=pre_opened,
            )
            buffered = await backend.inference(live_artifact(), "/v1/chat/completions", dict(payload))
            stream = await backend.inference_stream(
                live_artifact(), "/v1/chat/completions", {**payload, "stream": True}
            )
            sent = [chunk async for chunk in stream.chunks]
        finally:
            await server.close()
        streamed = fold_stream(stream_events(sent))
        assert streamed is not None
        return buffered["choices"][0]["message"], streamed["choices"][0]["message"]

    buffered, streamed = asyncio.run(run())
    split = (buffered.get("reasoning_content"), buffered["content"])
    assert split == (streamed.get("reasoning_content"), streamed["content"])
    assert split == (("work", "answer") if pre_opened else (None, text))


@pytest.mark.unit
def test_a_stream_that_does_not_reconcile_logs_a_warning_with_its_request_ids(caplog) -> None:
    backend = SGLangInferenceHandler("http://engine.invalid", model_path="model", tokenizer=FakeTokenizer())
    relay = ChatStreamRelay(_AnthropicEventWriter("msg-1", model="model", input_tokens=1), None)
    relay.piece("text", "streamed")
    response = {"choices": [{"message": {"content": "completed"}, "meta_info": {"id": "rid-7"}}]}

    with caplog.at_level("WARNING", logger="reef.inference.chat"), pytest.raises(ValueError, match="differs"):
        backend._finish_frames(None, relay, response, "chatcmpl-1", "msg-1", 0)
    assert "chatcmpl-1" in caplog.text and "rid-7" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize("arguments", ["{not-json", "[]"])
def test_anthropic_live_stream_emits_error_frame_for_unusable_tool_call_arguments(arguments: str) -> None:
    class UnusableToolParser:
        @staticmethod
        def has_tool_call(text: str) -> bool:
            return True

        @staticmethod
        def parse_stream_chunk(text: str) -> tuple[str, list[object]]:
            return "", []

        @staticmethod
        def parse_non_stream(text: str) -> tuple[str, list[SimpleNamespace]]:
            return "", [SimpleNamespace(name="bash", parameters=arguments)]

    async def run() -> None:
        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            event = {
                "text": "call",
                "output_ids": [20],
                "meta_info": {
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.5, 20]],
                    "finish_reason": {"type": "stop"},
                },
            }
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen25",
                client=RecordingClient(UnusableToolParser),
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

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("malformed_call", ["not-json", "[]", "missing-function"])
def test_anthropic_buffered_tool_call_errors_become_502_unusable_answer(
    tmp_path, monkeypatch: pytest.MonkeyPatch, malformed_call: str
) -> None:
    async def run() -> None:
        async def generate(request):
            return web.json_response(
                {
                    "text": "call",
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.5, 20]],
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            tool_call: object = (
                "invalid"
                if malformed_call == "missing-function"
                else {"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": malformed_call}}
            )

            def fake_message(cls, text, tool_parser, *, force_reasoning=False):
                return {"role": "assistant", "content": None, "tool_calls": [tool_call]}, True

            monkeypatch.setattr(SGLangInferenceHandler, "_assistant_message", classmethod(fake_message))
            with pytest.raises(UpstreamStatusError, match="the engine's answer is not usable") as failure:
                await backend.inference(
                    local_artifact(tmp_path),
                    "/v1/messages",
                    {
                        "model": "served-model",
                        "messages": [{"role": "user", "content": "run"}],
                        "max_tokens": 2,
                    },
                )
            assert failure.value.status == 502 and failure.value.is_unusable_answer

    asyncio.run(run())


@pytest.mark.unit
def test_anthropic_live_stream_turns_unusable_finish_error_into_sse_error_and_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            event = {
                "text": "answer",
                "output_ids": [20],
                "meta_info": {
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.5, 20]],
                    "finish_reason": {"type": "stop"},
                },
            }
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        def fail_finish(self, call, relay, response, chat_id, message_id, created, *, engine_finish_reason=None):
            raise UpstreamStatusError(
                "the engine's answer is not usable: bad tool call", status=502, is_unusable_answer=True
            )

        monkeypatch.setattr(SGLangInferenceHandler, "_finish_frames", fail_finish)
        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            stream = await backend.inference_stream(
                live_artifact(),
                "/v1/messages",
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "run"}],
                    "max_tokens": 2,
                    "stream": True,
                },
            )
            body = bytearray()
            try:
                with pytest.raises(ValueError, match="the engine's answer is not usable: bad tool call"):
                    async for chunk in stream.chunks:
                        body.extend(chunk)
            finally:
                await stream.close()
        assert b"event: message_start" in body
        assert b"event: error" in body
        assert b"message_stop" not in body
        assert any(sse_failure(frame) is not None for frame in bytes(body).split(b"\n\n"))
        assert stream.record_response is None

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("pre_opened", [False, True])
def test_streaming_anthropic_reassembles_incremental_sglang_thinking_chunks(pre_opened: bool) -> None:
    async def run() -> None:
        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            events = [
                {
                    "text": "\nwork  </thi",
                    "output_ids": [20],
                    "meta_info": {
                        "finish_reason": None,
                        "completion_tokens": 1,
                        "output_token_logprobs": [[-0.5, 20]],
                    },
                },
                {
                    "text": "nk>\n",
                    "output_ids": [21],
                    "meta_info": {
                        "finish_reason": None,
                        "completion_tokens": 2,
                        "output_token_logprobs": [[-0.25, 21]],
                    },
                },
                {
                    "text": "\nanswer",
                    "output_ids": [22],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "completion_tokens": 3,
                        "output_token_logprobs": [[-0.25, 22]],
                    },
                },
            ]
            for event in events:
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                force_reasoning=pre_opened,
            )
            stream = await backend.inference_stream(
                live_artifact(),
                "/v1/messages",
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 3,
                    "stream": True,
                },
            )
            body = b"".join([chunk async for chunk in stream.chunks])
        finally:
            await server.close()

        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]
        deltas = [event["delta"] for event in events if event["type"] == "content_block_delta"]
        thinking = "".join(delta["thinking"] for delta in deltas if delta["type"] == "thinking_delta")
        answer = "".join(delta["text"] for delta in deltas if delta["type"] == "text_delta")
        recorded = stream_record(stream, body, complete=True)
        if pre_opened:
            assert (thinking, answer) == ("work", "answer")
            sig_events = [
                event
                for event in events
                if event["type"] == "content_block_delta" and event["delta"]["type"] == "signature_delta"
            ]
            assert [event["delta"]["signature"] for event in sig_events] == [LOCAL_THINKING_SIGNATURE]
            assert recorded["content"] == [
                {"type": "thinking", "thinking": "work", "signature": LOCAL_THINKING_SIGNATURE},
                {"type": "text", "text": "answer"},
            ]
        else:
            assert (thinking, answer) == ("", "\nwork  </think>\n\nanswer")
            assert recorded["content"] == [{"type": "text", "text": answer}]
        assert "training" not in recorded

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "arguments", "failure", "repeated_think_tags", "completed_arguments"),
    [
        *(
            pytest.param(path, arguments, failure, repeated, None, id=f"{name}-{path}")
            for path in ("/v1/chat/completions", "/v1/messages")
            for name, arguments, failure, repeated in (
                ("equivalent", '{"path":"out.txt"}', None, False),
                ("prefix", '{"path": "out', None, False),
                ("spaced-prefix", '{"path":   "out', None, False),
                ("divergent-arguments", '{"path":"other.txt"}', "streamed tool-call arguments", False),
                ("divergent-text", '{"path":"out.txt"}', "streamed text", False),
                ("repeated-think-tags", '{"path":"out.txt"}', None, True),
                ("negative-index", '{"path":"out.txt"}', "streamed tool-call index", False),
            )
        ),
        pytest.param("/v1/chat/completions", '{"path":"README', None, False, '{"path":"README', id="raw-match"),
        pytest.param("/v1/chat/completions", '{"path":"RE', None, False, '{"path":"README', id="raw-prefix"),
        pytest.param("/v1/chat/completions", None, None, False, '{"path":"README', id="raw-buffered-only"),
        pytest.param(
            "/v1/chat/completions",
            '{"path":"else',
            "completed tool-call arguments",
            False,
            '{"path":"README',
            id="raw-divergence",
        ),
        pytest.param(
            "/v1/messages",
            '{"path":"README',
            "completed tool-call arguments are not valid JSON",
            False,
            '{"path":"README',
            id="anthropic-invalid-json",
        ),
        pytest.param("/v1/messages", "[]", "must be a JSON object", False, "[]", id="anthropic-non-object"),
    ],
)
def test_streamed_tool_turns_agree_with_the_buffered_result(
    tmp_path, path, arguments, failure, repeated_think_tags, completed_arguments
) -> None:
    raw_tool_call = '<tool_call>{"name":"write_file","arguments":{"path":"out.txt"}}</tool_call>'
    if failure == "streamed text":
        chunks = ("Before", raw_tool_call, "After")
    elif repeated_think_tags:
        chunks = ("\n ", "<think>", "\t<thi", "nk>work</think>", raw_tool_call)
    else:
        chunks = (raw_tool_call,)

    class FakeStreamingToolParser:
        """Present one tool call to the stream and buffered paths under the fixture's fault cases.

        ``raw_tool_call`` is the one tool chunk. ``arguments`` is the streamed fragment, which may differ
        from the buffered object. ``failure`` is None for an accepted case or the expected error text.

        ``has_tool_call`` checks for a tool marker. ``parse_stream_chunk`` passes ordinary text through.
        For the tool chunk it emits the fragment at index zero, or minus one for the invalid-index case.
        ``parse_non_stream`` keeps only text before the marker and returns the complete tool call.
        """

        @staticmethod
        def has_tool_call(text):
            return "<tool_call>" in text

        @staticmethod
        def parse_stream_chunk(text):
            if text != raw_tool_call:
                return text, []
            if arguments is None:
                return "", []
            return "", [
                SimpleNamespace(
                    name="write_file",
                    parameters=arguments,
                    tool_index=-1 if failure == "streamed tool-call index" else 0,
                )
            ]

        @staticmethod
        def parse_non_stream(text):
            before = text.partition("<tool_call>")[0]
            final = {"path": "out.txt"} if completed_arguments is None else completed_arguments
            return before, [SimpleNamespace(name="write_file", parameters=final)]

    async def run() -> None:
        async def generate(request):
            native = await request.json()

            def event(text, token_ids, total, *, finished):
                return {
                    "text": text,
                    "output_ids": token_ids,
                    "meta_info": {
                        "finish_reason": {"type": "stop"} if finished else None,
                        "completion_tokens": total,
                        "output_token_logprobs": [[-0.5, token_id] for token_id in token_ids],
                        "weight_version": "wv-tools",
                    },
                }

            if not native["stream"]:
                return web.json_response(
                    event("".join(chunks), list(range(20, 20 + len(chunks))), len(chunks), finished=True)
                )
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for index, chunk in enumerate(chunks):
                item = event(chunk, [20 + index], index + 1, finished=index + 1 == len(chunks))
                await response.write(f"data: {json.dumps(item)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen25",
                client=RecordingClient(FakeStreamingToolParser),
            )
            artifact = local_artifact(tmp_path)
            anthropic = path == "/v1/messages"
            schema = {"type": "object", "properties": {"path": {"type": "string"}}}
            if anthropic:
                tool = {"name": "write_file", "input_schema": schema}
            else:
                tool = {"type": "function", "function": {"name": "write_file", "parameters": schema}}
            payload = {
                "model": "served-model",
                "messages": [{"role": "user", "content": "write it"}],
                "tools": [tool],
                "max_tokens": len(chunks),
            }
            if failure is not None:
                scenario = "tools"
                storage = SQLiteScenarioStorage(tmp_path / "records")
                coordination = memory_coordination()
                lease = coordination.control_lease.acquire("control")
                coordination.served_models.write(
                    ScenarioModel(scenario, ACTIVE),
                    ServedArtifact("artifact", str(server.make_url("/")), "served-model"),
                    control_lease_number=lease.number,
                )
                replica = build_inference_app(coordination, storage, FixedEngineClients(backend), tokens=None)
                async with TestClient(TestServer(replica)) as client:
                    response = await client.post(
                        path, json={**payload, "stream": True}, headers={"x-reef-scenario": scenario}
                    )
                    assert response.status == 200
                    with pytest.raises(ClientPayloadError):
                        await response.read()
                store = storage.open(scenario)
                try:
                    (record,) = store.records.replay(scenario)
                    failed = record.payload["response"]
                    assert failed["complete"] is False
                    assert failure in failed["error"]
                    assert "[DONE]" not in failed["body"] and "message_stop" not in failed["body"]
                    error_frames = [
                        frame for frame in failed["body"].encode().split(b"\n\n") if sse_failure(frame) is not None
                    ]
                    assert error_frames
                finally:
                    store.close()
                return
            buffered = await backend.inference(artifact, path, payload)
            stream = await backend.inference_stream(artifact, path, {**payload, "stream": True})
            body = b"".join([chunk async for chunk in stream.chunks])
        finally:
            await server.close()

        assert b"<tool_call>" not in body
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]
        recorded = stream_record(stream, body, complete=True)
        if anthropic:
            (start,) = [
                event
                for event in events
                if event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use"
            ]
            assert start["content_block"]["id"] == recorded["content"][-1]["id"]
            fragments = [
                event["delta"]["partial_json"]
                for event in events
                if event["type"] == "content_block_delta" and event["delta"]["type"] == "input_json_delta"
            ]
            if repeated_think_tags:
                (thinking,) = [
                    event["delta"]["thinking"]
                    for event in events
                    if event["type"] == "content_block_delta" and event["delta"]["type"] == "thinking_delta"
                ]
                assert thinking == recorded["content"][0]["thinking"] == buffered["content"][0]["thinking"] == "work"
            assert events[-1]["type"] == "message_stop"
            assert recorded["stop_reason"] == buffered["stop_reason"] == "tool_use"
            assert (
                json.loads("".join(fragments)) == recorded["content"][-1]["input"] == buffered["content"][-1]["input"]
            )
        else:
            deltas = [
                delta
                for event in events
                for choice in event["choices"]
                for delta in choice["delta"].get("tool_calls", [])
            ]
            (announced,) = [delta for delta in deltas if "id" in delta]
            recorded_call = recorded["choices"][0]["message"]["tool_calls"][0]
            buffered_call = buffered["choices"][0]["message"]["tool_calls"][0]
            if repeated_think_tags:
                (thinking,) = [
                    choice["delta"]["reasoning_content"]
                    for event in events
                    for choice in event["choices"]
                    if "reasoning_content" in choice["delta"]
                ]
                assert thinking == recorded["choices"][0]["message"]["reasoning_content"] == "work"
            assert announced["id"] == recorded_call["id"]
            fragments = [delta["function"]["arguments"] for delta in deltas]
            assert body.endswith(b"data: [DONE]\n\n")
            emitted = "".join(fragments)
            if completed_arguments is None:
                assert json.loads(emitted) == json.loads(recorded_call["function"]["arguments"])
                assert json.loads(emitted) == json.loads(buffered_call["function"]["arguments"])
            else:
                assert emitted == recorded_call["function"]["arguments"] == buffered_call["function"]["arguments"]
                assert emitted == completed_arguments
        if arguments is not None:
            assert fragments[0] == arguments

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_a_stream_cut_inside_a_tool_call_ends_at_the_token_limit(tmp_path, path) -> None:
    # SGLang's parser names a call as soon as it has read the name; a reply the token limit cut inside the
    # arguments has no closed call in the parse of the whole text. The stream ends as the buffered reply does.
    cut_call = '<tool_call>{"name":"write_file","arguments":{"path":"out'

    class CutToolParser:
        """A call the stream announces, which the whole cut reply does not close."""

        @staticmethod
        def has_tool_call(text):
            return "<tool_call>" in text

        @staticmethod
        def parse_stream_chunk(text):
            return "", [SimpleNamespace(name="write_file", parameters='{"path":"out', tool_index=0)]

        @staticmethod
        def parse_non_stream(text):
            return text.partition("<tool_call>")[0], []

    async def run() -> tuple[object, dict[str, object], bytes]:
        async def generate(request):
            event = {
                "text": cut_call,
                "output_ids": [20],
                "meta_info": {
                    "finish_reason": {"type": "length"},
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.5, 20]],
                },
            }
            if not (await request.json())["stream"]:
                return web.json_response(event)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen25",
                client=RecordingClient(CutToolParser),
            )
            artifact = local_artifact(tmp_path)
            schema = {"type": "object", "properties": {"path": {"type": "string"}}}
            tool = {"name": "write_file", "input_schema": schema}
            if path != "/v1/messages":
                tool = {"type": "function", "function": {"name": "write_file", "parameters": schema}}
            payload = {
                "model": "served-model",
                "messages": [{"role": "user", "content": "write it"}],
                "tools": [tool],
                "max_tokens": 1,
            }
            buffered = await backend.inference(artifact, path, payload)
            stream = await backend.inference_stream(artifact, path, {**payload, "stream": True})
            body = b"".join([chunk async for chunk in stream.chunks])
            return buffered, stream_record(stream, body, complete=True), body

    buffered, recorded, body = asyncio.run(run())
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]
    if path == "/v1/messages":
        assert buffered["stop_reason"] == recorded["stop_reason"] == "max_tokens"
        assert [event for event in events if event["type"] == "message_delta"][-1]["delta"][
            "stop_reason"
        ] == "max_tokens"
        assert events[-1]["type"] == "message_stop"
        return
    assert buffered["choices"][0]["finish_reason"] == recorded["choices"][0]["finish_reason"] == "length"
    assert events[-1]["choices"][0]["finish_reason"] == "length"
    assert body.endswith(b"data: [DONE]\n\n")


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_a_stream_with_one_closed_and_one_cut_tool_call_finishes(tmp_path, path) -> None:
    # One call closes before the token limit cuts a second announced call. The reply keeps the engine's ``length``, as
    # SGLang and vLLM report it, and the second unclosed call does not fail the stream.
    mixed = (
        '<tool_call>{"name":"write_file","arguments":{"path":"a"}}</tool_call>'
        '<tool_call>{"name":"write_file","arguments":{"path":"b'
    )

    class MixedToolParser:
        """Streams two calls; the whole-text parse keeps only the first closed call."""

        @staticmethod
        def has_tool_call(text):
            return "<tool_call>" in text

        @staticmethod
        def parse_stream_chunk(text):
            return "", [
                SimpleNamespace(name="write_file", parameters='{"path":"a"}', tool_index=0),
                SimpleNamespace(name="write_file", parameters='{"path":"b', tool_index=1),
            ]

        @staticmethod
        def parse_non_stream(text):
            return "", [SimpleNamespace(name="write_file", parameters='{"path":"a"}')]

    async def run() -> tuple[object, dict[str, object], bytes]:
        async def generate(request):
            event = {
                "text": mixed,
                "output_ids": [20],
                "meta_info": {
                    "finish_reason": {"type": "length"},
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.5, 20]],
                },
            }
            if not (await request.json())["stream"]:
                return web.json_response(event)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen25",
                client=RecordingClient(MixedToolParser),
            )
            artifact = local_artifact(tmp_path)
            schema = {"type": "object", "properties": {"path": {"type": "string"}}}
            tool = {"name": "write_file", "input_schema": schema}
            if path != "/v1/messages":
                tool = {"type": "function", "function": {"name": "write_file", "parameters": schema}}
            payload = {
                "model": "served-model",
                "messages": [{"role": "user", "content": "write both"}],
                "tools": [tool],
                "max_tokens": 1,
            }
            buffered = await backend.inference(artifact, path, payload)
            stream = await backend.inference_stream(artifact, path, {**payload, "stream": True})
            body = b"".join([chunk async for chunk in stream.chunks])
            return buffered, stream_record(stream, body, complete=True), body

    buffered, recorded, body = asyncio.run(run())
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]
    if path == "/v1/messages":
        assert buffered["stop_reason"] == recorded["stop_reason"] == "max_tokens"
        assert [event for event in events if event["type"] == "message_delta"][-1]["delta"][
            "stop_reason"
        ] == "max_tokens"
        assert events[-1]["type"] == "message_stop"
        return
    assert buffered["choices"][0]["finish_reason"] == recorded["choices"][0]["finish_reason"] == "length"
    assert events[-1]["choices"][0]["finish_reason"] == "length"
    assert body.endswith(b"data: [DONE]\n\n")


@pytest.mark.unit
def test_tool_argument_json_comparison_ignores_layout_without_coercing_types() -> None:
    assert (
        remaining_tool_arguments('{"path":"out.txt","enabled":true}', '{ "enabled": true, "path": "out.txt" }') == ""
    )
    with pytest.raises(ValueError, match="arguments differ"):
        remaining_tool_arguments('{"enabled":true}', '{"enabled":1}')


@pytest.mark.unit
def test_a_recorded_anthropic_exchange_reads_from_its_private_training_block() -> None:
    canonical_messages = [{"role": "user", "content": "hello"}]
    canonical_message = {"role": "assistant", "content": "answer"}
    payload = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "tools": [{"name": "read", "input_schema": {"type": "object"}}],
        "response": {
            "type": "message",
            "content": [{"type": "text", "text": "answer"}],
            "training": {
                "request_messages": canonical_messages,
                "request_tools": [{"type": "function", "function": {"name": "read"}}],
                "response_message": canonical_message,
            },
        },
    }

    assert exchange_messages(payload) == (canonical_messages, [canonical_message])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n": 2}, "n=1"),
        ({"tools": []}, "non-empty list"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            "text-only message content",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url"}]}]},
            "text-only message content",
        ),
        ({"messages": [{"role": "user", "content": []}]}, "text-only message content"),
        ({"messages": [{"role": "user", "content": [{"type": "text"}]}]}, "text-only message content"),
        ({"max_completion_tokens": 0}, "positive integer"),
    ],
)
def test_chat_facade_rejects_requests_it_cannot_capture_exactly(tmp_path, overrides, message) -> None:
    async def run() -> None:
        backend = SGLangInferenceHandler(
            "http://unused",
            model_path="model",
            tokenizer=FakeTokenizer(),
        )
        with pytest.raises(ValueError, match=message):
            await backend.inference(
                local_artifact(tmp_path),
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hello"}], **overrides},
            )

    asyncio.run(run())


#: An assistant tool call as a request carries it, and as the chat template takes it: with object arguments.
TOOL_CALL = {"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}
RENDERED_TOOL_CALL = {"id": "c", "type": "function", "function": {"name": "read", "arguments": {}}}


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
                {"role": "user", "content": "Go."},
            ],
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Go."}],
        ),
        (
            [
                {"role": "user", "content": "Go."},
                {"role": "assistant", "content": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}]},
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
def test_chat_facade_renders_content_of_text_parts_as_one_string(tmp_path, messages, rendered) -> None:
    """pi sends each user message as a list of text parts, which a chat template takes as one string."""

    async def run() -> None:
        async def generate(request):
            return web.json_response(
                {
                    "text": "Hello there.",
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.25, 20], [-0.5, 21]],
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            tokenizer = FakeTokenizer()
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=tokenizer,
            )
            response = await backend.inference(
                local_artifact(tmp_path),
                "/v1/chat/completions",
                {"model": "served-model", "messages": messages, "max_completion_tokens": 2},
            )
        assert tokenizer.rendered_messages == (rendered, {})
        assert response["choices"][0]["message"]["content"] == "Hello there."

    asyncio.run(run())


@pytest.mark.unit
def test_a_handler_that_does_not_split_reasoning_keeps_the_raw_tags_in_the_content(tmp_path) -> None:
    class ConfiguredHandler(SGLangInferenceHandler):
        SPLIT_REASONING = False

    async def run() -> None:
        async def generate(request):
            return web.json_response(
                {
                    "text": "Okay, let me think. 2+3 is 5.\n</think>\n\nThe answer is 5.",
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.25, 20], [-0.5, 21], [-0.75, 22]],
                        "weight_version": "wv-9",
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            # The fake tokenizer cannot show the template's open <think>: the handler is told that it pre-opens.
            backend = ConfiguredHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                force_reasoning=True,
            )
            response = await backend.inference(
                local_artifact(tmp_path),
                "/v1/chat/completions",
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "what is 2+3?"}],
                    "max_completion_tokens": 3,
                },
            )
        finally:
            await server.close()

        assert response["choices"][0]["message"] == {
            "role": "assistant",
            "content": "Okay, let me think. 2+3 is 5.\n</think>\n\nThe answer is 5.",
        }

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "tools", "tool_choice"),
    [
        ("/v1/chat/completions", [{"type": "function", "function": {"name": "write_file"}}], "required"),
        (
            "/v1/chat/completions",
            [{"type": "function", "function": {"name": "write_file"}}],
            {"type": "function", "function": {"name": "write_file"}},
        ),
        ("/v1/messages", [{"name": "write_file", "input_schema": {"type": "object"}}], {"type": "any"}),
        (
            "/v1/messages",
            [{"name": "write_file", "input_schema": {"type": "object"}}],
            {"type": "tool", "name": "write_file"},
        ),
    ],
    ids=["chat-required", "chat-named", "messages-any", "messages-tool"],
)
def test_sglang_refuses_a_tool_choice_that_forces_a_tool(tmp_path, path, tools, tool_choice) -> None:
    """SGLang's generate route takes no tool choice, so a reply that must call a tool is refused, not dropped."""
    backend = SGLangInferenceHandler(
        "http://unused", model_path="model", tokenizer=FakeTokenizer(), tool_call_parser="p"
    )

    with pytest.raises(ValueError, match="tool_choice"):
        asyncio.run(
            backend.inference(
                local_artifact(tmp_path),
                path,
                {
                    "model": "model",
                    "messages": [{"role": "user", "content": "Write it"}],
                    "max_tokens": 4,
                    "tools": tools,
                    "tool_choice": tool_choice,
                },
            )
        )


@pytest.mark.unit
@pytest.mark.parametrize("tool_choice", [None, "auto", "none"])
def test_sglang_refused_tool_choice_leaves_a_free_choice_to_the_model(tool_choice) -> None:
    """A choice that leaves the model free is served: only a required call is refused."""
    request = {
        "messages": [{"role": "user", "content": "Write it"}],
        "tools": [{"type": "function", "function": {"name": "write_file"}}],
    }
    if tool_choice is not None:
        request["tool_choice"] = tool_choice

    from reef.inference.chat import refused_tool_choice

    assert refused_tool_choice(request) is None


@pytest.mark.unit
def test_a_streamed_sentence_with_parallel_tool_calls_finishes_when_the_text_ends_in_a_break(tmp_path) -> None:
    """SGLang's qwen3_coder stream emits the newline between calls; the completed parse keeps the sentence's breaks."""
    first = '<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>'
    second = '<tool_call>{"name":"read","arguments":{"path":"b.py"}}</tool_call>'
    chunks = ("I will read.\n\n", first, "\n", second)

    class ParallelCallParser:
        def __init__(self) -> None:
            self.block = None
            self.count = 0

        def has_tool_call(self, text):
            return "<tool_call>" in text

        def parse_non_stream(self, text):
            paths = []
            rest = text
            while "<tool_call>" in rest:
                _, _, rest = rest.partition("<tool_call>")
                body, _, rest = rest.partition("</tool_call>")
                paths.append(json.loads(body)["arguments"]["path"])
            return text[: text.find("<tool_call>")], [
                SimpleNamespace(name="read", parameters=json.dumps({"path": path})) for path in paths
            ]

        def parse_stream_chunk(self, text):
            # Complete calls arrive as one chunk; the newline between them is ordinary streamed text.
            if self.block is None and "<tool_call>" not in text:
                return text, []
            self.block = (self.block or "") + text
            if "</tool_call>" not in self.block:
                return "", []
            call = self.parse_non_stream(self.block)[1][0]
            index, self.block = self.count, None
            self.count += 1
            return "", [SimpleNamespace(tool_index=index, name=call.name, parameters=call.parameters)]

    async def run() -> None:
        async def generate(request):
            native = await request.json()

            def event(text, token_ids, total, *, finished):
                return {
                    "text": text,
                    "output_ids": token_ids,
                    "meta_info": {
                        "finish_reason": {"type": "stop"} if finished else None,
                        "completion_tokens": total,
                        "output_token_logprobs": [[-0.5, token_id] for token_id in token_ids],
                    },
                }

            if not native["stream"]:
                return web.json_response(
                    event("".join(chunks), list(range(20, 20 + len(chunks))), len(chunks), finished=True)
                )
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for index, chunk in enumerate(chunks):
                item = event(chunk, [20 + index], index + 1, finished=index + 1 == len(chunks))
                await response.write(f"data: {json.dumps(item)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen3_coder",
                client=RecordingClient(ParallelCallParser),
            )
            payload = {
                "model": "served-model",
                "messages": [{"role": "user", "content": "read them"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "read", "parameters": {"type": "object"}},
                    }
                ],
                "max_tokens": len(chunks),
            }
            artifact = local_artifact(tmp_path)
            buffered = await backend.inference(artifact, "/v1/chat/completions", payload)
            stream = await backend.inference_stream(artifact, "/v1/chat/completions", {**payload, "stream": True})
            body = b"".join([chunk async for chunk in stream.chunks])

        recorded = stream_record(stream, body, complete=True)
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]
        streamed_text = "".join(
            choice["delta"].get("content") or "" for event in events for choice in event["choices"]
        )
        announced = [
            delta
            for event in events
            for choice in event["choices"]
            for delta in choice["delta"].get("tool_calls", [])
            if "id" in delta
        ]
        assert body.endswith(b"data: [DONE]\n\n")
        assert streamed_text == "I will read.\n\n\n"
        assert [delta["index"] for delta in announced] == [0, 1]
        assert recorded["choices"][0]["message"]["content"] == buffered["choices"][0]["message"]["content"]
        assert recorded["choices"][0]["message"]["content"] == "I will read.\n\n"
        assert [
            json.loads(call["function"]["arguments"]) for call in recorded["choices"][0]["message"]["tool_calls"]
        ] == [{"path": "a.py"}, {"path": "b.py"}]

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_a_streamed_tool_call_with_invalid_json_completes_without_an_error(path: str) -> None:
    broken = '{"path": "a.py", "content": "print(s.replace(\'"\', \'&quot;\'))"}'

    class BrokenCallParser:
        @staticmethod
        def has_tool_call(text: str) -> bool:
            return True

        @staticmethod
        def parse_stream_chunk(text: str) -> tuple[str, list[SimpleNamespace]]:
            return text, [SimpleNamespace(name="write_file", parameters=broken, tool_index=0)]

        @staticmethod
        def parse_non_stream(text: str) -> tuple[str, list[SimpleNamespace]]:
            # SGLang's whole-text parser skips the call when json.loads refuses its arguments.
            return text, []

    async def run() -> None:
        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            event = {
                "text": "call",
                "output_ids": [20],
                "meta_info": {
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.5, 20]],
                    "finish_reason": {"type": "stop"},
                },
            }
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen25",
                client=RecordingClient(BrokenCallParser),
            )
            stream = await backend.inference_stream(
                live_artifact(),
                path,
                {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "write it"}],
                    "tools": [{"name": "write_file", "input_schema": {"type": "object"}}],
                    "max_tokens": 2,
                    "stream": True,
                },
            )
            body = b"".join([chunk async for chunk in stream.chunks])
            await stream.close()

        assert stream.record_response is not None
        assert not any(sse_failure(frame) is not None for frame in body.split(b"\n\n") if frame.strip())
        assert b"event: error" not in body

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stop_sequences", "finish_reason", "expected_reason", "expected_sequence"),
    [
        (["STOP", "END"], {"type": "stop", "matched": "END"}, "stop_sequence", "END"),
        (["STOP", "END"], {"type": "stop", "matched": 2}, "end_turn", None),
        (["STOP", "END"], {"type": "stop", "matched": "<|eot|>"}, "end_turn", None),
        (None, {"type": "stop", "matched": "END"}, "end_turn", None),
        (["STOP", "END"], {"type": "stop"}, "end_turn", None),
        (["STOP", "END"], {"type": "length"}, "max_tokens", None),
        (["STOP", "END"], {"type": "abort", "matched": "END"}, "end_turn", None),
    ],
    ids=[
        "matched-stop-string",
        "eos-token-id",
        "unrequested-stop-string",
        "no-stop-sequences",
        "no-matched-field",
        "max-tokens",
        "abort",
    ],
)
def test_sglang_anthropic_reports_matched_stop_sequence_buffered_and_streamed(
    stop_sequences: list[str] | None,
    finish_reason: dict[str, object],
    expected_reason: str,
    expected_sequence: str | None,
) -> None:
    async def run() -> None:
        answer = {
            "text": "1 2 ",
            "output_ids": [20, 21],
            "meta_info": {
                "id": "sg-stop-1",
                "finish_reason": finish_reason,
                "completion_tokens": 2,
                "output_token_logprobs": [[-0.1, 20, None], [-0.1, 21, None]],
            },
        }

        async def generate(request):
            body = await request.json()
            if not body["stream"]:
                return web.json_response(answer)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(f"data: {json.dumps(answer)}\n\ndata: [DONE]\n\n".encode())
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
            )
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

    asyncio.run(run())


@pytest.mark.unit
def test_sglang_anthropic_tool_use_keeps_the_matched_stop_sequence() -> None:
    class FakeToolParser:
        def has_tool_call(self, text: str) -> bool:
            return True

        def parse_non_stream(self, text: str):
            return "", [SimpleNamespace(name="lookup", parameters='{"q": "x"}')]

    async def run() -> None:
        answer = {
            "text": '<tool_call>{"name": "lookup", "arguments": {"q": "x"}}</tool_call>',
            "output_ids": [20, 21],
            "meta_info": {
                "id": "sg-tool-stop",
                "finish_reason": {"type": "stop", "matched": "END"},
                "completion_tokens": 2,
                "output_token_logprobs": [[-0.1, 20, None], [-0.1, 21, None]],
            },
        }

        async def generate(request):
            body = await request.json()
            if not body["stream"]:
                return web.json_response(answer)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(f"data: {json.dumps(answer)}\n\ndata: [DONE]\n\n".encode())
            return response

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="hermes",
                client=RecordingClient(FakeToolParser),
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

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("detector_cls_name", ["Qwen25Detector", "HermesDetector", "MistralDetector"])
def test_sglang_streaming_tool_parser_coalesces_deep_json_arguments_in_logarithmic_calls(
    detector_cls_name: str,
) -> None:
    from reef.inference.engines.sglang.chat import SGLangStreamingToolParser

    detector_type = type(detector_cls_name, (), {})

    class FakeBaseJsonParser:
        def __init__(self) -> None:
            self.detector = detector_type()
            if detector_cls_name == "MistralDetector":
                self.detector.bot_token = "[TOOL_CALLS] ["
                self.detector.eot_token = "]"
                self.detector.tool_call_separator = ", "
            elif detector_cls_name == "HermesDetector":
                self.detector.bot_token = "<tool_call>"
                self.detector.eot_token = "</tool_call>"
                self.detector.tool_call_separator = ""
            else:
                self.detector.bot_token = "<tool_call>\n"
                self.detector.eot_token = "\n</tool_call>"
                self.detector.tool_call_separator = "\n"
            self.detector._buffer = ""
            self.detector.current_tool_id = -1
            self.detector.current_tool_name_sent = False
            self.calls_made = 0
            self.sent_len = 0

        def parse_stream_chunk(self, chunk: str) -> tuple[str, list[SimpleNamespace]]:
            self.calls_made += 1
            self.detector._buffer += chunk
            buf = self.detector._buffer
            bot = self.detector.bot_token
            eot = self.detector.eot_token
            if bot not in buf:
                if not any(bot.startswith(buf[-k:]) for k in range(1, min(len(buf), len(bot)) + 1)):
                    self.detector._buffer = ""
                    return buf, []
                return "", []
            bot_pos = buf.find(bot)
            if bot_pos > 0:
                visible = buf[:bot_pos]
                self.detector._buffer = buf[bot_pos:]
                return visible, []
            body = buf[len(bot) :]
            if not self.detector.current_tool_name_sent:
                if '"arguments":' not in body:
                    return "", []
                self.detector.current_tool_id = 0
                self.detector.current_tool_name_sent = True
                return "", [SimpleNamespace(tool_index=0, name="write_file", parameters="")]
            args_start = body.find('"arguments":') + len('"arguments":')
            args_part = body[args_start:].lstrip()
            if eot and body.endswith(eot):
                raw_json = body[: -len(eot)].strip()
                try:
                    parsed = json.loads(raw_json)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    full_args = json.dumps(parsed["arguments"], ensure_ascii=False)
                    diff = full_args[self.sent_len :]
                    self.sent_len = len(full_args)
                    self.detector._buffer = ""
                    self.detector.current_tool_name_sent = False
                    self.detector.current_tool_id += 1
                    return "", [SimpleNamespace(tool_index=0, name=None, parameters=diff)]
            # Emit conservative prefix well inside the open arguments JSON object.
            safe = args_part[: max(0, len(args_part) - 20)]
            if len(safe) > self.sent_len:
                diff = safe[self.sent_len :]
                self.sent_len = len(safe)
                return "", [SimpleNamespace(tool_index=0, name=None, parameters=diff)]
            return "", []

    content_body = ('line = {"nested": "}\\n</tool_call>"}\n' * 160)[:4000]
    call_json = json.dumps(
        {"name": "write_file", "arguments": {"path": "main.py", "content": content_body, "meta": {"ok": True}}}
    )
    if detector_cls_name == "MistralDetector":
        stream_text = f"Preface {{ text\n[TOOL_CALLS] [{call_json}]"
    elif detector_cls_name == "HermesDetector":
        stream_text = f"Preface {{ text\n<tool_call>{call_json}</tool_call>"
    else:
        stream_text = f"Preface {{ text\n<tool_call>\n{call_json}\n</tool_call>"

    raw = FakeBaseJsonParser()
    wrapped_inner = FakeBaseJsonParser()
    wrapped = SGLangStreamingToolParser(wrapped_inner)

    raw_visible: list[str] = []
    raw_args: list[str] = []
    wrapped_visible: list[str] = []
    wrapped_args: list[str] = []
    wrapped_names: list[str] = []

    pieces = [stream_text[offset : offset + 4] for offset in range(0, len(stream_text), 4)]
    for piece in pieces:
        v0, d0 = raw.parse_stream_chunk(piece)
        if v0:
            raw_visible.append(v0)
        for item in d0:
            raw_args.append(item.parameters)

        v1, d1 = wrapped.parse_stream_chunk(piece)
        if v1:
            wrapped_visible.append(v1)
        for call in d1:
            if call.name:
                wrapped_names.append(call.name)
            wrapped_args.append(call.arguments)

    assert "".join(wrapped_visible) == "".join(raw_visible) == "Preface { text\n"
    assert wrapped_names == ["write_file"]
    assert json.loads("".join(wrapped_args)) == json.loads("".join(raw_args))
    # Over 1,000 four-character chunks, 1/16 geometric coalescing invokes the underlying parser < 120 times.
    assert raw.calls_made == len(pieces) > 1000
    assert wrapped_inner.calls_made < 120


@pytest.mark.unit
def test_sglang_streaming_tool_parser_leaves_non_coalesced_detectors_unbuffered() -> None:
    from reef.inference.engines.sglang.chat import SGLangStreamingToolParser

    llama_type = type("Llama32Detector", (), {})
    seen: list[str] = []

    class FakeLlamaParser:
        def __init__(self) -> None:
            self.detector = llama_type()
            self.detector.bot_token = ""
            self.detector._buffer = '{"name": "write_file", "parameters": {"content": "'

        def parse_stream_chunk(self, chunk: str) -> tuple[str, list[SimpleNamespace]]:
            seen.append(chunk)
            self.detector._buffer += chunk
            return "", []

    parser = SGLangStreamingToolParser(FakeLlamaParser())
    for token in ("aaaa", "bbbb", "cccc"):
        parser.parse_stream_chunk(token)
    assert seen == ["aaaa", "bbbb", "cccc"]


@pytest.mark.unit
def test_sglang_streaming_tool_parser_waits_for_name_announcement_before_coalescing() -> None:
    from reef.inference.engines.sglang.chat import SGLangStreamingToolParser

    hermes_type = type("HermesDetector", (), {})
    chunks = [
        'Preface<tool_call>{"name":"f","arguments":{',
        " ",
        " ",
        "}}",
        "</tool_call>",
        '<tool_call>{"name":"g","arguments":{}}',
        "</tool_call>",
    ]

    class ExactHermesLeadingTextParser:
        """Exact state transition of SGLang v0.5.21 HermesDetector on leading-text + consecutive calls."""

        def __init__(self) -> None:
            self.detector = hermes_type()
            self.detector.bot_token = "<tool_call>"
            self.detector.eot_token = "</tool_call>"
            self.detector._buffer = ""
            self.detector.current_tool_name_sent = False
            self.detector.current_tool_id = 0

        def parse_stream_chunk(self, chunk: str) -> tuple[str, list[SimpleNamespace]]:
            self.detector._buffer += chunk
            buf = self.detector._buffer
            if buf == "</tool_call>":
                self.detector._buffer = ""
                return "", []
            start = buf.find("<tool_call>")
            if start == -1:
                self.detector._buffer = ""
                return buf, []
            if start > 0:
                # Leading-text branch returns before announcing or consuming the buffered call.
                visible = buf[:start]
                self.detector._buffer = buf[start:]
                return visible, []
            body = buf[len("<tool_call>") :]
            end = body.find("</tool_call>")
            json_part = body[:end] if end != -1 else body
            if not self.detector.current_tool_name_sent:
                for tool_name in ("f", "g"):
                    if f'"name":"{tool_name}"' in json_part:
                        self.detector.current_tool_name_sent = True
                        return "", [
                            SimpleNamespace(tool_index=self.detector.current_tool_id, name=tool_name, parameters="")
                        ]
                return "", []
            try:
                parsed = json.loads(json_part.strip())
            except json.JSONDecodeError:
                return "", []
            # Native Hermes consumes the completed JSON object and leaves any trailing tag for the next chunk.
            self.detector._buffer = body[end + len("</tool_call>") :] if end != -1 else ""
            self.detector.current_tool_name_sent = False
            tool_idx = self.detector.current_tool_id
            self.detector.current_tool_id += 1
            return "", [
                SimpleNamespace(
                    tool_index=tool_idx,
                    name=None,
                    parameters=json.dumps(parsed["arguments"], separators=(",", ":")),
                )
            ]

    raw = ExactHermesLeadingTextParser()
    wrapped = SGLangStreamingToolParser(ExactHermesLeadingTextParser())

    raw_events = [raw.parse_stream_chunk(piece) for piece in chunks]
    wrapped_events = [wrapped.parse_stream_chunk(piece) for piece in chunks]

    raw_visible = "".join(vis for vis, _ in raw_events)
    wrapped_visible = "".join(vis for vis, _ in wrapped_events)
    assert wrapped_visible == raw_visible == "Preface"
    assert [call.name for _, calls in wrapped_events for call in calls if call.name] == ["f", "g"]
    assert [call.arguments for _, calls in wrapped_events for call in calls if call.arguments] == ["{}", "{}"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("request_body", "defaults", "expected"),
    [
        ({}, {}, None),
        ({"max_tokens": None}, {}, None),
        ({"max_completion_tokens": None, "max_tokens": 5}, {}, 5),
        ({"max_tokens": None}, {"max_new_tokens": 2048}, 2048),
        ({}, {"max_new_tokens": 2048}, 2048),
        ({}, {"max_new_tokens": None}, None),
        ({"max_completion_tokens": 7}, {"max_new_tokens": 2048}, 7),
        ({"max_tokens": 9}, {"max_new_tokens": 2048}, 9),
        ({"max_new_tokens": 11}, {"max_new_tokens": 2048}, 11),
        ({"sglang_sampling_params": {"max_new_tokens": 13}}, {}, 13),
    ],
)
def test_sglang_sampling_params_preserve_explicit_limits_and_send_null_when_unset(
    request_body, defaults, expected
) -> None:
    sampling = SGLangGenerateClient().sampling_params(request_body, defaults)
    assert "max_new_tokens" in sampling
    assert sampling["max_new_tokens"] == expected


@pytest.mark.unit
@pytest.mark.parametrize("bad_limit", [0, -1, True, "5"])
def test_sglang_sampling_params_reject_invalid_token_limits(bad_limit) -> None:
    with pytest.raises(ValueError, match="max_completion_tokens must be a positive integer"):
        SGLangGenerateClient().sampling_params({"max_completion_tokens": bad_limit, "max_tokens": 10}, {})


@pytest.mark.unit
@given(st.integers(1, 100), st.sampled_from(["max_tokens", "max_completion_tokens"]), st.booleans())
def test_sglang_retains_control_tokens_only_for_active_parsers(limit, key, enabled):
    client = RecordingClient(object, {})
    handler = SGLangInferenceHandler(
        "http://unused",
        model_path="model",
        tokenizer=FakeTokenizer(),
        sampling_defaults={"temperature": 0.8},
        client=client,
        tool_call_parser="mistral",
    )
    body = {
        "messages": [{"role": "user", "content": "go"}],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
        "tool_choice": "auto" if enabled else "none",
        key: limit,
    }
    nulls = dict.fromkeys(["max_tokens", "max_completion_tokens", "temperature", "n"])
    sampling = handler._chat_call("/v1/chat/completions", {**nulls, **body}).sampling_params
    assert sampling.get("skip_special_tokens", True) is not enabled
    assert sampling["temperature"] == 0.8
    assert sampling["max_new_tokens"] == limit
