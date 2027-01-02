"""Chat capture on SGLang: reasoning, streams, limits, aborts and refused requests."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import ANY

import pytest
from aiohttp import ClientPayloadError, web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import fold_stream, stream_events

from reef.core.errors import UpstreamStatusError, inference_aborted
from reef.core.trajectory.atif import exchange_messages
from reef.core.trajectory.rendering import normalize_messages_for_template
from reef.harness.capture import call_answered
from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE
from reef.inference.api.streaming import stream_record
from reef.inference.chat_streaming import (
    _OpenAIChunkWriter,
    sse_failure,
    sse_json_event_batches,
)
from reef.inference.engines.sglang.chat import NativeStreamCapture, SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.types import InferenceArtifact, full_weight_name
from tests.support.sglang_chat_capture import (
    FakeTokenizer,
    RecordingClient,
    generate_server,
    live_artifact,
    local_artifact,
    native_response,
)
from tests.support.training_capture import assert_captured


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


@pytest.mark.property
def test_qwen3_parser_obeys_the_first_reasoning_boundary() -> None:
    thought = "plan the call"
    for opened in (False, True):
        for depth in range(4):
            prefix = "<think>" * depth
            for end, answer in (("", ""), ("</think>\n\n", "b</think>c"), ("", "<tool_call>{}</tool_call>")):
                text = prefix + thought + "\n" + end + answer
                message, called = SGLangInferenceHandler._assistant_message(text, None, force_reasoning=opened)
                expected = {"role": "assistant", "content": text}
                if opened or depth:
                    expected.update(content=answer, reasoning_content=thought)
                assert message == expected and not called


THINKING = {"role": "assistant", "content": "", "reasoning_content": "The answer is 5."}


ANSWERING = {"role": "assistant", "content": "The answer is 5."}


@pytest.mark.property
def test_rendered_thinking_state_is_local_to_every_request_and_matches_streaming(tmp_path):
    artifact = local_artifact(tmp_path)

    async def generate(request):
        event = {
            "text": "The answer is 5.",
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "output_token_logprobs": [[-0.25, 20], [-0.5, 21]],
                "weight_version": "wv-9",
                "completion_tokens": 2,
            },
        }
        return native_response([event]) if (await request.json())["stream"] else web.json_response(event)

    async def run():
        async with generate_server(generate) as server:
            for default in (None, False, True):
                handler = SGLangInferenceHandler(
                    str(server.make_url("")).rstrip("/"),
                    model_path="model",
                    tokenizer=HybridThinkingTokenizer(),
                    chat_template_kwargs=None if default is None else {"enable_thinking": default},
                )
                for options in ({}, {"enable_thinking": False}, {"enable_thinking": True}, None):
                    payload = {
                        "model": "served-model",
                        "messages": [{"role": "user", "content": "what is 2+3?"}],
                        "max_completion_tokens": 2,
                    }
                    if options is not None:
                        payload["chat_template_kwargs"] = options
                    enabled = (options or {}).get("enable_thinking", default is not False)
                    buffered = await handler.inference(artifact, "/v1/chat/completions", dict(payload))
                    stream = await handler.inference_stream(
                        artifact, "/v1/chat/completions", {**payload, "stream": True}
                    )
                    frames = [frame async for frame in stream.chunks]
                    for response in (buffered, stream.record_response):
                        choice = response["choices"][0]
                        assert choice["message"] == (THINKING if enabled else ANSWERING)
                        assert "prompt_token_ids" not in response and "token_ids" not in choice
                    folded = fold_stream(stream_events(frames))["choices"][0]["message"]
                    key = "reasoning_content" if enabled else "content"
                    assert folded[key] == "The answer is 5."

    asyncio.run(run())


@pytest.mark.integration
def test_unusable_or_incomplete_samples_are_502_and_do_not_poison_later_requests(tmp_path):
    artifact = local_artifact(tmp_path)
    received = []
    invalid = (
        {"text": "The answer is 5."},
        {"text": "The answer is 5.", "meta_info": {"finish_reason": {"type": "stop"}}},
        {"meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.25, 20]]}},
        {"text": "", "meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": []}},
    )

    async def generate(request):
        native = await request.json()
        received.append(native)
        if len(received) <= len(invalid):
            return web.json_response(invalid[len(received) - 1])
        event = {
            "text": "ok",
            "output_ids": [20],
            "meta_info": {"completion_tokens": 1, "finish_reason": {"type": "stop"}},
        }
        return native_response([event]) if native["stream"] else web.json_response(event)

    async def run():
        async with generate_server(generate) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            path = "/v1/chat/completions"
            payload = {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2}
            for _ in invalid:
                with pytest.raises(UpstreamStatusError, match="the engine's answer is not usable") as failure:
                    await handler.inference(artifact, path, dict(payload))
                assert failure.value.status == 502 and failure.value.is_unusable_answer
            buffered = await handler.inference(artifact, path, dict(payload))
            stream = await handler.inference_stream(artifact, path, {**payload, "stream": True})
            frames = [frame async for frame in stream.chunks]
            for response in (buffered, stream.record_response, fold_stream(stream_events(frames))):
                assert response["choices"][0]["message"]["content"] == "ok"
            with pytest.raises(UpstreamStatusError, match="log probabilities") as failure:
                await handler.inference(artifact, path, {**payload, "logprobs": True})
            assert failure.value.status == 502 and failure.value.is_unusable_answer
            assert [request["return_logprob"] for request in received] == [False] * (len(invalid) + 2) + [True]

    asyncio.run(run())


@pytest.mark.property
def test_handler_chat_template_kwargs_must_not_carry_tools() -> None:
    for tools in (None, [], [{"type": "function"}]):
        for options in ({}, {"enable_thinking": True}, {"enable_thinking": False}):
            with pytest.raises(ValueError, match="tools is reserved"):
                SGLangInferenceHandler(
                    "http://engine", model_path="model", chat_template_kwargs={**options, "tools": tools}
                )


@pytest.mark.property
@pytest.mark.parametrize("failure", ["transport", "trailing-data"])
def test_native_terminal_marker_does_not_hide_a_late_failure(failure) -> None:
    answer = b'data: {"text":"answer"}\n\ndata: [DONE]\n\n'

    async def chunks(cut):
        yield answer[:cut]
        yield answer[cut:]
        if failure == "transport":
            raise ClientPayloadError("truncated body")
        yield b'data: {"text":"unexpected continuation"}\n\n'

    async def run():
        expected = ClientPayloadError if failure == "transport" else ValueError
        for cut in range(1, len(answer)):
            seen = []
            with pytest.raises(expected):
                async for batch in sse_json_event_batches(chunks(cut)):
                    seen.extend(batch)
            assert seen == [{"text": "answer"}], cut

    asyncio.run(run())


@pytest.mark.integration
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

    async def check_splits() -> None:
        text = 'data: {"text":"🍵"}\n\n'.encode()
        for tail, expected_error in (
            (done, None),
            (b"data: 7\n\n" + third, "native stream event must be a JSON object"),
        ):
            wire = first + text + tail
            for cut in range(1, len(wire)):
                batches, error = await read(wire[:cut], wire[cut:])
                assert error == expected_error
                assert [event["text"] for batch in batches for event in batch] == ["a", "🍵"]

    asyncio.run(check_splits())
    # An event that the last chunk leaves without its empty line is read at the end.
    assert asyncio.run(read(first + second[:-2])) == ([[{"text": "a"}], [{"text": "b"}]], None)


@pytest.mark.property
@pytest.mark.parametrize("include_usage", [False, True])
def test_delta_encoding_matches_whole_chunks_and_round_trips_json(include_usage: bool) -> None:
    writer = _OpenAIChunkWriter('chat "1"', model="m é", created=7, include_usage=include_usage)
    alphabet = "".join(map(chr, range(128))) + "é 你好 😀\u2028"
    for write, field in ((writer.text, "content"), (writer.thinking, "reasoning_content")):
        for end in range(1, len(alphabet) + 1):
            text = alphabet[:end]
            (frame,) = write(text)
            assert frame == writer._chunk({field: text})
            body = json.loads(frame.removeprefix(b"data: "))
            assert body["choices"][0]["delta"] == {field: text}
            assert ("usage" in body) == include_usage


@pytest.mark.property
@pytest.mark.parametrize("include_usage", [False, True])
def test_a_delta_chunk_that_does_not_encode_raises_the_error_of_the_chunk_that_is_encoded_whole(
    include_usage: bool,
) -> None:
    """Text with a lone surrogate has no UTF-8 form. The message of the error goes to the client and to the record,
    and it names the position in the frame."""
    writer = _OpenAIChunkWriter("chat-1", model="m", created=7, include_usage=include_usage)
    for write, field in ((writer.text, "content"), (writer.thinking, "reasoning_content")):
        text = 'a"é\n😀'
        for cut in range(len(text) + 1):
            invalid = text[:cut] + "\ud83d" + text[cut:]
            with pytest.raises(UnicodeEncodeError) as whole:
                writer._chunk({field: invalid})
            with pytest.raises(UnicodeEncodeError) as delta:
                write(invalid)
            assert str(delta.value) == str(whole.value)


@pytest.mark.property
def test_native_stream_capture_rejects_cumulative_chunks() -> None:
    text = "answer"
    ids = list(range(20, 20 + len(text)))
    scores = [[-0.5 / (i + 1), token] for i, token in enumerate(ids)]

    def event(start, end, logprobs):
        meta = {"completion_tokens": end}
        if logprobs:
            meta["output_token_logprobs"] = scores[start:end]
        if end == len(text):
            meta["finish_reason"] = {"type": "stop"}
        return {"text": text[start:end], "output_ids": ids[start:end], "meta_info": meta}

    for logprobs in (False, True):
        whole = event(0, len(text), logprobs)
        for cut in range(1, len(text)):
            capture = NativeStreamCapture(require_logprobs=logprobs)
            assert capture.accept(event(0, cut, logprobs)) == text[:cut]
            with pytest.raises(ValueError, match="--incremental-streaming-output"):
                capture.accept(whole)
            assert capture.accept(event(cut, len(text), logprobs)) == text[cut:]
            assert capture.response() == whole


@pytest.mark.property
def test_chat_facade_forwards_only_an_explicit_lora_path() -> None:
    backend = SGLangInferenceHandler(
        "http://unused",
        model_path="model",
        tokenizer=FakeTokenizer(),
    )

    for stream in (False, True):
        original = backend.client.payload({}, [10, 11], {}, stream=stream)
        assert "lora_path" not in original
        for adapter in ("reef_lora", "scenario:engine:9"):
            with_adapter = backend.client.payload({"lora_path": adapter}, [10, 11], {}, stream=stream)
            assert with_adapter == {**original, "lora_path": adapter}


@pytest.mark.property
def test_leading_system_and_developer_messages_become_one() -> None:
    from itertools import product

    content = ("Be brief.", "Answer in French.", "Use metric units.")
    user = {"role": "user", "content": "hello"}
    for length in range(1, len(content) + 1):
        for roles in product(("system", "developer"), repeat=length):
            messages = [{"role": role, "content": content[i]} for i, role in enumerate(roles)] + [user]
            expected = [{"role": "system", "content": "\n\n".join(content[:length])}, user]
            served = SGLangInferenceHandler._template_messages(messages)
            assert served == normalize_messages_for_template(messages) == expected
            assert normalize_messages_for_template(served) == served


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(st.lists(st.tuples(st.integers(1, 65535), st.integers(-1000, 0)), min_size=1, max_size=8))
@example([(20, -25), (21, -50)])
@example([(20, -10), (21, -20), (22, -30)])
def test_generated_native_samples_round_trip_without_retokenization_with_or_without_pinning(sample):
    pinned = InferenceArtifact("artifact-A", served_model=full_weight_name("/remote/model", "engine:6"))
    ids = [token for token, _ in sample]
    scores = [[score / 100, token] for token, score in sample]
    messages = [{"role": "user", "content": "hello"}]
    headers = []

    async def generate(request):
        assert request.path == "/generate"
        native = await request.json()
        headers.append(request.headers.get("x-reef-served-model"))
        sampling = {"max_new_tokens": len(ids), "temperature": 0.7, "top_p": 0.9}
        if native["stream"]:
            sampling["stream_interval"] = 1
        assert native == {
            "input_ids": [10, 11],
            "sampling_params": sampling,
            "return_logprob": True,
            "stream": native["stream"],
            "top_logprobs_num": 1,
        }
        body = {
            "text": "decoded answer",
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "completion_tokens": len(ids),
                "output_token_logprobs": scores,
                "weight_version": "wv-7",
            },
        }
        return native_response([body]) if native["stream"] else web.json_response(body)

    async def run():
        async with generate_server(generate) as server:
            tokenizer = FakeTokenizer()
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=tokenizer
            )
            for artifact in (live_artifact(), pinned):
                payload = {
                    "model": "served-model",
                    "messages": messages,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_completion_tokens": len(ids),
                    "logprobs": True,
                    "top_logprobs": 1,
                    "return_token_ids": True,
                }
                if artifact.served_model:
                    payload = handler.address_model(payload, artifact.served_model)
                    assert payload["model"] == "model"
                path = "/v1/chat/completions"
                buffered = await handler.inference(artifact, path, dict(payload))
                stream = await handler.inference_stream(artifact, path, {**payload, "stream": True})
                frames = [frame async for frame in stream.chunks]
                assert tokenizer.rendered_messages == (messages, {})
                for response in (buffered, stream.record_response):
                    choice = response["choices"][0]
                    assert choice["message"]["content"] == "decoded answer"
                    meta = choice["meta_info"]
                    assert meta["runtime_load_id"] == "wv-7" and "output_token_logprobs" not in meta
                    entries = choice["logprobs"]["content"]
                    assert [(item["token"], item["logprob"]) for item in entries] == [
                        (f"<{token}>", score) for score, token in scores
                    ]
                    assert (response["prompt_token_ids"], choice["token_ids"]) == ([10, 11], ids)
                    assert_captured(response)
                assert fold_stream(stream_events(frames))["choices"][0]["message"]["content"] == "decoded answer"
            assert headers == [None, None, pinned.served_model, pinned.served_model]

    asyncio.run(run())


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(st.text(alphabet="abc.é 🚀", min_size=1, max_size=20), st.text(alphabet="xyz.é 🚀", min_size=1, max_size=18))
@example("README.md", "out.txt")
@example("in.txt", "out.txt")
def test_read_call_round_trips_through_anthropic_tool_history_into_a_new_write(source, destination):
    inputs = {}
    names = ("read_file", "write_file")
    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    read_tool = {
        "type": "function",
        "function": {"name": names[0], "description": "Read a file", "parameters": {**schema, "required": ["path"]}},
    }
    write_tool = {"name": names[1], "description": "Write a file", "input_schema": schema}
    arguments = json.dumps({"path": source}, separators=(",", ":"))

    class Parser:
        def has_tool_call(self, text):
            return text.startswith("<tool_call>")

        def parse_non_stream(self, text):
            parsed = json.loads(text.removeprefix("<tool_call>").removesuffix("</tool_call>"))
            params = parsed["arguments"]
            if parsed["name"] == names[0]:
                params = json.dumps(params, separators=(",", ":"))
            return "", [SimpleNamespace(name=parsed["name"], parameters=params, tool_index=0)]

    async def generate(request):
        assert (await request.json())["input_ids"] == [10, 11]
        # Parsing is deferred until the sample arrives. Select the turn by the number of native calls.
        name = names[len(calls)]
        calls.append(name)
        turn = {"name": name, "arguments": {"path": source if name == names[0] else destination}}
        return web.json_response(
            {
                "text": "<tool_call>" + json.dumps(turn) + "</tool_call>",
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "weight_version": "wv-tools",
                    "output_token_logprobs": [[-0.1, 20], [-0.2, 21]] if name == names[0] else [[-0.1, 20]],
                },
            }
        )

    calls = []

    async def run():
        async with generate_server(generate) as server:
            tokenizer = FakeTokenizer()
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=tokenizer,
                tool_call_parser="qwen25",
                client=RecordingClient(Parser, inputs),
            )
            messages = [{"role": "user", "content": "read README"}]
            first = await backend.inference(
                live_artifact(),
                "/v1/chat/completions",
                {
                    "messages": messages,
                    "tools": [read_tool],
                    "tool_choice": "auto",
                    "max_completion_tokens": 2,
                },
            )
            assert inputs == {"tools": [read_tool], "parser_name": "qwen25"}
            assert tokenizer.rendered_messages == (messages, {"tools": [read_tool]})
            choice = first["choices"][0]
            assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
            (read,) = choice["message"]["tool_calls"]
            assert read["function"] == {"name": "read_file", "arguments": arguments}
            assert_captured(first)

            history = [
                {"role": "user", "content": "Read the file"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_read",
                            "name": read["function"]["name"],
                            "input": json.loads(read["function"]["arguments"]),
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
            ]
            response = await backend.inference(
                live_artifact(),
                "/v1/messages",
                {
                    "model": "served-model",
                    "messages": history,
                    "tools": [write_tool],
                    "tool_choice": {"type": "auto"},
                    "max_tokens": 1,
                },
            )
            openai_tools = [
                {
                    "type": "function",
                    "function": {"name": "write_file", "description": "Write a file", "parameters": schema},
                }
            ]
            assert inputs == {"tools": openai_tools, "parser_name": "qwen25"}
            rendered, kwargs = tokenizer.rendered_messages
            assert rendered[1]["tool_calls"][0]["function"]["arguments"] == {"path": source}
            assert rendered[2] == {"role": "tool", "tool_call_id": "toolu_read", "content": "contents"}
            assert rendered[3] == {"role": "user", "content": "Now write it"}
            assert kwargs == {"tools": openai_tools}
            assert response["stop_reason"] == "tool_use"
            assert_captured(response)
            (tool,) = response["content"]
            assert (tool["type"], tool["name"], tool["input"]) == ("tool_use", "write_file", {"path": destination})

    asyncio.run(run())


@pytest.mark.integration
def test_counting_and_inference_share_one_normalized_anthropic_template_with_optional_sample_fields(tmp_path):
    artifact = local_artifact(tmp_path)
    received = []

    async def generate(request):
        native = await request.json()
        received.append(native)
        answer = {
            "text": "working\n</think>\nFinished.",
            "meta_info": {"finish_reason": {"type": "stop"}, "weight_version": "wv-anthropic"},
        }
        if native["return_logprob"]:
            answer["meta_info"]["output_token_logprobs"] = [[-0.2, 20], [-0.4, 21]]
        else:
            answer["output_ids"] = [20, 21]
        return web.json_response(answer)

    async def run():
        async with generate_server(generate) as server:
            tokenizer = FakeTokenizer()
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=tokenizer, force_reasoning=True
            )
            simple = {
                "model": "served-model",
                "system": "Be concise.",
                "messages": [{"role": "user", "content": "hello"}],
            }
            assert await handler.inference(artifact, "/v1/messages/count_tokens", simple) == {"input_tokens": 2}
            assert tokenizer.rendered_messages == (
                [{"role": "system", "content": "Be concise."}, *simple["messages"]],
                {},
            )
            assert not received
            canonical = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hello\nthere"}]
            for asks_for_tokens in (False, True, False):
                body = {
                    "model": "served-model",
                    "system": [{"type": "text", "text": "Be concise."}],
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "there"}],
                        }
                    ],
                    "max_tokens": 2,
                    "temperature": 0.4,
                    "stop_sequences": ["DONE"],
                    **({"logprobs": True, "return_token_ids": True} if asks_for_tokens else {}),
                }
                count = await handler.inference(artifact, "/v1/messages/count_tokens", dict(body))
                assert tokenizer.rendered_messages == (canonical, {})
                response = await handler.inference(artifact, "/v1/messages", body)
                assert tokenizer.rendered_messages == (canonical, {})
                assert received[-1] == {
                    "input_ids": [10, 11],
                    "sampling_params": {"max_new_tokens": 2, "temperature": 0.4, "stop": ["DONE"]},
                    "return_logprob": asks_for_tokens,
                    "stream": False,
                }
                assert count == {"input_tokens": response["usage"]["input_tokens"]}
                assert_sample_fields(response, asks_for_tokens)
            assert len(received) == 3

    def assert_sample_fields(response, asks_for_tokens):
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
        assert response["type"] == "message"
        assert response["role"] == "assistant"
        assert response["stop_reason"] == "end_turn"
        assert response["usage"] == {"input_tokens": 2, "output_tokens": 2}
        assert response["content"] == [
            {"type": "thinking", "thinking": "working", "signature": LOCAL_THINKING_SIGNATURE},
            {"type": "text", "text": "Finished."},
        ]
        assert_captured(response)
        assert "meta_info" not in response, "only an engine abort adds meta_info"

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.lists(st.integers(-1000, -1), min_size=2, max_size=8))
@example([-25, -75])
def test_pinned_stream_requires_a_finish_reason_and_keeps_every_aligned_log_probability(scores):
    artifact = InferenceArtifact("artifact-A", served_model=full_weight_name("/remote/model", "engine:6"))
    sampled = [(f"<{20 + index}>", score / 100) for index, score in enumerate(scores)]
    parts = ["first", *(f"piece-{i}" for i in range(len(scores) - 2)), "later"]

    async def run(finished) -> None:
        async def generate(request):
            assert request.headers["x-reef-served-model"] == artifact.served_model
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for index, text in enumerate(parts):
                event = {
                    "text": text,
                    "output_ids": [20 + index],
                    "meta_info": {
                        "completion_tokens": index + 1,
                        "output_token_logprobs": [[sampled[index][1], 20 + index]],
                        "finish_reason": {"type": "stop"} if index == len(parts) - 1 and finished else None,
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
                    "max_completion_tokens": len(parts),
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
                assert stream.record_response is not None
                recorded = stream.record_response["choices"][0]["logprobs"]["content"]
                assert [(entry["token"], entry["logprob"]) for entry in recorded] == sampled

    for finished in (False, True):
        asyncio.run(run(finished))


@pytest.mark.integration
def test_usage_opt_in_changes_only_the_trailer_and_preserves_every_sample_over_a_long_stream(tmp_path):
    artifact = local_artifact(tmp_path)

    async def run(include_usage):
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
                artifact,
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

        assert_captured(recorded)
        assert recorded["stream_delivery"]["complete"] is True
        folded = fold_stream(stream_events([body]))["choices"][0]
        assert folded["message"] == recorded["choices"][0]["message"]
        assert [entry["token"] for entry in folded["logprobs"]["content"]] == [
            f"<{20 + i}>" for i in range(len(text_parts))
        ]
        return folded["message"], recorded["choices"][0]["token_ids"]

    assert asyncio.run(run(False)) == asyncio.run(run(True))


@pytest.mark.integration
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_gated_delivery_distinguishes_aborts_from_completed_streams_on_the_same_handler(path):
    async def run():
        release_final = asyncio.Event()

        async def generate(request):
            assert (await request.json())["stream"] is True
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            parts = ["ans"] if outcome == "abort" else ["ans", "wer"]
            for index, piece in enumerate(parts):
                if index:
                    await asyncio.wait_for(release_final.wait(), timeout=60)
                finish = {"type": outcome} if index == len(parts) - 1 else None
                if outcome == "abort":
                    finish["message"] = "Aborted"
                event = {
                    "text": piece,
                    "output_ids": [20 + index],
                    "meta_info": {
                        "finish_reason": finish,
                        "completion_tokens": index + 1,
                        "output_token_logprobs": [[-0.25 if index else -0.5, 20 + index]],
                        "weight_version": "engine:8" if index else "engine:6",
                    },
                }
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        async with generate_server(generate) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            for outcome in ("abort", "length", "stop"):
                release_final.clear()
                stream = await handler.inference_stream(
                    live_artifact(),
                    path,
                    {
                        "model": "served-model",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 2,
                        "stream": True,
                    },
                )
                iterator = stream.chunks.__aiter__()
                frames = []
                try:
                    if outcome != "abort":
                        while b"ans" not in b"".join(frames):
                            frames.append(await asyncio.wait_for(anext(iterator), timeout=60))
                        assert stream.record_response is None and b"wer" not in b"".join(frames)
                        release_final.set()
                    frames.extend([frame async for frame in iterator])
                finally:
                    release_final.set()
                    await stream.close()
                wire = b"".join(frames)
                folded = fold_stream(stream_events(frames))
                assert inference_aborted(stream.record_response) is (outcome == "abort")
                assert call_answered(200, folded, streamed=True) is (outcome != "abort")
                recorded = stream_record(stream, wire, complete=True)
                assert_captured(recorded)
                assert recorded["stream_delivery"]["complete"] is True
                expected = "ans" if outcome == "abort" else "answer"
                if path == "/v1/messages":
                    assert b"event: message_start" in wire
                    assert b'"type": "text_delta", "text": "ans"' in wire
                    if outcome != "abort":
                        assert b'"type": "text_delta", "text": "wer"' in wire
                    if outcome == "length":
                        assert b'"stop_reason": "max_tokens"' in wire
                    assert wire.endswith(b'event: message_stop\ndata: {"type": "message_stop"}\n\n')
                    assert b"[DONE]" not in wire
                    assert recorded["type"] == "message" and recorded["content"] == [
                        {"type": "text", "text": expected}
                    ]
                    assert recorded["content"] == folded["content"]
                else:
                    assert wire.endswith(b"data: [DONE]\n\n")
                    assert recorded["choices"][0]["message"]["content"] == expected
                    assert recorded["choices"][0]["finish_reason"] == outcome

    asyncio.run(run())


@pytest.mark.property
def test_reasoning_boundary_is_independent_of_every_split_in_the_closing_tag_and_surrounding_space():
    text = "\nwork  </think>\n\nanswer"
    payload = {"model": "served-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 3}
    pieces = []

    async def generate(request):
        meta = {"finish_reason": {"type": "stop"}, "completion_tokens": 1, "output_token_logprobs": [[-0.5, 20]]}
        if not (await request.json())["stream"]:
            return web.json_response({"text": text, "output_ids": [20], "meta_info": meta})
        return native_response(
            [
                {
                    "text": piece,
                    "output_ids": [20 + index],
                    "meta_info": {
                        "finish_reason": {"type": "stop"} if index == len(pieces) - 1 else None,
                        "completion_tokens": index + 1,
                        "output_token_logprobs": [[-0.25 if index else -0.5, 20 + index]],
                    },
                }
                for index, piece in enumerate(pieces)
            ]
        )

    async def check(handler, path, opened):
        buffered = await handler.inference(live_artifact(), path, dict(payload))
        stream = await handler.inference_stream(live_artifact(), path, {**payload, "stream": True})
        frames = [frame async for frame in stream.chunks]
        events = list(stream_events(frames))
        recorded = stream_record(stream, b"".join(frames), complete=True)
        assert_captured(recorded)
        if path == "/v1/chat/completions":
            for response in (buffered, recorded, fold_stream(events)):
                message = response["choices"][0]["message"]
                assert (message.get("reasoning_content"), message["content"]) == (
                    ("work", "answer") if opened else (None, text)
                )
        else:
            deltas = [event["delta"] for event in events if event["type"] == "content_block_delta"]
            thinking = "".join(d["thinking"] for d in deltas if d["type"] == "thinking_delta")
            answer = "".join(d["text"] for d in deltas if d["type"] == "text_delta")
            assert (thinking, answer) == (("work", "answer") if opened else ("", text))
            signatures = [d["signature"] for d in deltas if d["type"] == "signature_delta"]
            assert signatures == ([LOCAL_THINKING_SIGNATURE] if opened else [])
            expected = [{"type": "text", "text": answer}]
            if opened:
                expected.insert(0, {"type": "thinking", "thinking": "work", "signature": LOCAL_THINKING_SIGNATURE})
            assert buffered["content"] == recorded["content"] == expected

    async def run():
        async with generate_server(generate) as server:
            for opened in (False, True):
                handler = SGLangInferenceHandler(
                    str(server.make_url("")).rstrip("/"),
                    model_path="model",
                    tokenizer=FakeTokenizer(),
                    force_reasoning=opened,
                )
                for cut in range(5, text.index("answer")):
                    pieces[:] = [text[:cut], text[cut:]]
                    if cut == text.index("nk>"):
                        pieces[:] = [text[:cut], "nk>\n", "\nanswer"]
                    for path in ("/v1/chat/completions", "/v1/messages"):
                        await check(handler, path, opened)

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("arguments", ["{not-json", "[]", None])
def test_anthropic_live_stream_reports_parse_and_reconciliation_failures(arguments: str | None, caplog) -> None:
    class UnusableToolParser:
        @staticmethod
        def has_tool_call(text: str) -> bool:
            return True

        @staticmethod
        def parse_stream_chunk(text: str) -> tuple[str, list[object]]:
            return ("streamed" if arguments is None else ""), []

        @staticmethod
        def parse_non_stream(text: str) -> tuple[str, list[SimpleNamespace]]:
            if arguments is None:
                return "completed", []
            return "", [SimpleNamespace(name="bash", parameters=arguments)]

    async def run() -> None:
        async def generate(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            event = {
                "text": "call",
                "output_ids": [20],
                "meta_info": {
                    "id": "rid-7",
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
                error = "differs" if arguments is None else "completed tool-call arguments"
                with caplog.at_level("WARNING", logger="reef.inference.chat"), pytest.raises(ValueError, match=error):
                    async for chunk in stream.chunks:
                        body.extend(chunk)
            finally:
                await stream.close()
        if arguments is None:
            assert [
                event["delta"]["text"]
                for event in stream_events([bytes(body)])
                if event["type"] == "content_block_delta"
            ] == ["streamed"]
            assert any("chatcmpl-" in line and "rid-7" in line for line in caplog.messages)
        assert b"event: message_start" in body
        assert b"event: error" in body
        assert b"message_stop" not in body
        assert any(sse_failure(frame) is not None for frame in bytes(body).split(b"\n\n"))
        assert stream.record_response is None

    asyncio.run(run())


@pytest.mark.integration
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

    for turn in range(5):
        wire = json.loads(json.dumps(payload))
        assert exchange_messages(wire) == (canonical_messages, [canonical_message])
        canonical_messages.extend([dict(canonical_message), {"role": "user", "content": f"next {turn}"}])
        canonical_message["content"] = f"response {turn}"


@pytest.mark.integration
def test_uncapturable_requests_never_reach_native_generation_and_leave_the_handler_usable(tmp_path) -> None:
    async def run():
        requests = []

        async def generate(request):
            requests.append(await request.json())
            return web.json_response(
                {
                    "text": "ok",
                    "output_ids": [20],
                    "meta_info": {"finish_reason": {"type": "stop"}, "completion_tokens": 1},
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            artifact = local_artifact(tmp_path)
            valid = {"messages": [{"role": "user", "content": "hello"}], "max_completion_tokens": 2}
            bad = [
                ({"n": 2}, "n=1"),
                ({"tools": []}, "non-empty list"),
                ({"max_completion_tokens": 0}, "positive integer"),
            ]
            parts = [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]
            variants = [[]]
            for invalid in ({"type": "image_url"}, {"type": "text"}):
                variants.append([invalid])
                variants.extend([*parts[:i], invalid, *parts[i:]] for i in range(len(parts) + 1))
            for content in variants:
                bad.append(({"messages": [{"role": "user", "content": content}]}, "text-only message content"))
            for overrides, message in bad:
                with pytest.raises(ValueError, match=message):
                    await backend.inference(artifact, "/v1/chat/completions", {**valid, **overrides})
            assert not requests
            response = await backend.inference(artifact, "/v1/chat/completions", valid)
            assert response["choices"][0]["message"]["content"] == "ok" and len(requests) == 1

    asyncio.run(run())


#: An assistant tool call as a request carries it, and as the chat template takes it: with object arguments.
TOOL_CALL = {"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}


RENDERED_TOOL_CALL = {"id": "c", "type": "function", "function": {"name": "read", "arguments": {}}}


@pytest.mark.integration
def test_chat_facade_renders_content_of_text_parts_as_one_string(tmp_path) -> None:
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
            artifact = local_artifact(tmp_path)
            for history in (
                messages,
                [{**messages[0], "role": "system", "content": parts("Be brief.")}, *messages[1:]],
            ):
                response = await backend.inference(
                    artifact,
                    "/v1/chat/completions",
                    {"model": "served-model", "messages": history, "max_completion_tokens": 2},
                )
                assert tokenizer.rendered_messages == (rendered, {})
                assert response["choices"][0]["message"]["content"] == "Hello there."

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.text(alphabet="abc. é🚀", min_size=1, max_size=18), st.text(alphabet="xyz. é🚀", min_size=1, max_size=18))
@example("Okay, let me think. 2+3 is 5.", "The answer is 5.")
def test_disabled_reasoning_split_preserves_raw_tags_in_stream_and_complete_messages(thought, answer):
    class ConfiguredHandler(SGLangInferenceHandler):
        SPLIT_REASONING = False

    text = thought + "\n</think>\n\n" + answer

    async def generate(request):
        event = {
            "text": text,
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "completion_tokens": 3,
                "output_token_logprobs": [[-0.25, 20], [-0.5, 21], [-0.75, 22]],
                "weight_version": "wv-9",
            },
        }
        return native_response([event]) if (await request.json())["stream"] else web.json_response(event)

    async def run():
        async with generate_server(generate) as server:
            handler = ConfiguredHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                force_reasoning=True,
            )
            path = "/v1/chat/completions"
            payload = {
                "model": "served-model",
                "messages": [{"role": "user", "content": "what is 2+3?"}],
                "max_completion_tokens": 3,
            }
            buffered = await handler.inference(live_artifact(), path, dict(payload))
            stream = await handler.inference_stream(live_artifact(), path, {**payload, "stream": True})
            folded = fold_stream(stream_events([frame async for frame in stream.chunks]))
            for response in (buffered, stream.record_response, folded):
                assert response["choices"][0]["message"] == {"role": "assistant", "content": text}

    asyncio.run(run())


@pytest.mark.property
def test_anthropic_matched_stops_are_consistent_across_tool_use_abort_and_length_boundaries():
    class FakeToolParser:
        def has_tool_call(self, text: str) -> bool:
            return True

        def parse_non_stream(self, text: str):
            return "", [SimpleNamespace(name="lookup", parameters='{"q": "x"}')]

    async def generate(request):
        answer = {
            "text": '<tool_call>{"name":"lookup","arguments":{"q":"x"}}</tool_call>' if tools else "1 2 ",
            "output_ids": [20, 21],
            "meta_info": {
                "id": "sg-stop-1",
                "finish_reason": finish_reason,
                "completion_tokens": 2,
                "output_token_logprobs": [[-0.1, 20, None], [-0.1, 21, None]],
            },
        }
        return native_response([answer]) if (await request.json())["stream"] else web.json_response(answer)

    async def run():
        nonlocal tools, finish_reason
        async with generate_server(generate) as server:
            for tools in (False, True):
                kwargs = {"tool_call_parser": "hermes", "client": RecordingClient(FakeToolParser)} if tools else {}
                backend = SGLangInferenceHandler(
                    str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer(), **kwargs
                )
                for requested in ([], ["STOP", "END"]):
                    payload = {
                        "model": "served-model",
                        "messages": [{"role": "user", "content": "count"}],
                        "max_tokens": 32,
                    }
                    if tools:
                        payload["tools"] = [{"name": "lookup", "input_schema": {"type": "object"}}]
                    if requested:
                        payload["stop_sequences"] = requested
                    for finish in ("stop", "length", "abort"):
                        for matched in ("STOP", "END", 2, "<|eot|>", None):
                            finish_reason = {"type": finish}
                            if matched is not None:
                                finish_reason["matched"] = matched
                            sequence = matched if finish == "stop" and matched in requested else None
                            reason = "max_tokens" if finish == "length" else "end_turn"
                            if finish == "stop" and (sequence or tools):
                                reason = "tool_use" if tools else "stop_sequence"
                            buffered = await backend.inference(live_artifact(), "/v1/messages", dict(payload))
                            stream = await backend.inference_stream(
                                live_artifact(), "/v1/messages", {**payload, "stream": True}
                            )
                            events = list(stream_events([frame async for frame in stream.chunks]))
                            (delta,) = [event["delta"] for event in events if event.get("type") == "message_delta"]
                            for answer in (buffered, delta, fold_stream(events), stream.record_response):
                                assert (answer["stop_reason"], answer["stop_sequence"]) == (reason, sequence)
                            assert (
                                inference_aborted(buffered)
                                is inference_aborted(stream.record_response)
                                is (finish == "abort")
                            )

    tools, finish_reason = False, {}
    asyncio.run(run())


@pytest.mark.property
@given(st.integers(1, 4096), st.integers(1, 4096))
@example(5, 2048)
@example(7, 2048)
@example(9, 2048)
@example(11, 2048)
@example(13, 2048)
def test_native_limit_priority_ignores_nulls_and_rejects_only_the_effective_invalid_limit(limit, default):
    client = SGLangGenerateClient()
    aliases = ("max_completion_tokens", "max_tokens", "max_new_tokens")
    for defaults in ({}, {"max_new_tokens": None}, {"max_new_tokens": default}):
        for request in ({}, {"max_tokens": None}, dict.fromkeys(aliases)):
            assert client.sampling_params(request, defaults)["max_new_tokens"] == defaults.get("max_new_tokens")
        for index, key in enumerate(aliases):
            request = {**dict.fromkeys(aliases[:index]), key: limit}
            assert client.sampling_params(request, defaults)["max_new_tokens"] == limit
            for invalid in (0, -1, True, "5"):
                lower = dict.fromkeys(aliases[index + 1 :], 10)
                with pytest.raises(ValueError, match="max_completion_tokens must be a positive integer"):
                    client.sampling_params({**request, **lower, key: invalid}, defaults)
                shadowed = {**request, **dict.fromkeys(aliases[index + 1 :], invalid)}
                assert client.sampling_params(shadowed, defaults)["max_new_tokens"] == limit
        extra = {"sglang_sampling_params": {"max_new_tokens": limit}}
        assert client.sampling_params(extra, defaults)["max_new_tokens"] == limit
        assert client.sampling_params({**extra, "max_tokens": default}, defaults)["max_new_tokens"] == limit


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 100))
def test_sampling_defaults_and_parser_visibility_follow_each_request_on_the_wire(limit):
    received = []

    class Parser:
        def has_tool_call(self, text):
            return False

    async def generate(request):
        received.append(await request.json())
        return web.json_response({"text": "ok", "output_ids": [20], "meta_info": {"finish_reason": {"type": "stop"}}})

    async def run():
        async with generate_server(generate) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                sampling_defaults={"temperature": 0.8},
                client=RecordingClient(Parser),
                tool_call_parser="mistral",
            )
            nulls = dict.fromkeys(["max_tokens", "max_completion_tokens", "temperature", "n"])
            for key in ("max_tokens", "max_completion_tokens"):
                for choice in ("none", "auto", "none"):
                    body = {
                        **nulls,
                        "messages": [{"role": "user", "content": "go"}],
                        "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
                        "tool_choice": choice,
                        key: limit,
                    }
                    response = await handler.inference(live_artifact(), "/v1/chat/completions", body)
                    assert response["choices"][0]["message"]["content"] == "ok"
                    sampling = received[-1]["sampling_params"]
                    assert sampling.get("skip_special_tokens", True) is (choice == "none")
                    assert sampling["temperature"] == 0.8 and sampling["max_new_tokens"] == limit

    asyncio.run(run())
