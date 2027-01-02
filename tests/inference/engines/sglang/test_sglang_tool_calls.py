"""Tool calls of SGLang chat: parsers, streamed arguments and recorded turns."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import ClientPayloadError, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import fold_stream, stream_events

from reef.core.errors import UpstreamStatusError
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.streaming import stream_record
from reef.inference.chat_streaming import (
    remaining_tool_arguments,
    sse_failure,
)
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.sglang_chat_capture import (
    FakeTokenizer,
    RecordingClient,
    generate_server,
    live_artifact,
    local_artifact,
    native_response,
)


@pytest.mark.property
@settings(deadline=None, max_examples=6)
@given(st.text(max_size=18))
@example("keep()")
def test_tool_arguments_retain_the_engine_limit_on_both_wires_and_in_recording(content):
    arguments = json.dumps({"content": content}, separators=(",", ":"))
    call_text = '<tool_call>{"name":"write_file","arguments":' + arguments + "}</tool_call>"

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

    async def run(path, engine_reason, expected) -> None:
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
            artifact = live_artifact()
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
            assert closing == [expected]
        folded = fold_stream(stream_events([body]))
        if path == "/v1/messages":
            assert folded["stop_reason"] == expected_stop
            assert folded["content"][-1]["input"] == {"content": content}
        else:
            assert folded["choices"][0]["finish_reason"] == expected
            call = folded["choices"][0]["message"]["tool_calls"][0]
            assert json.loads(call["function"]["arguments"]) == {"content": content}

    for path in ("/v1/chat/completions", "/v1/messages"):
        for reason, expected in (("stop", "tool_calls"), ("length", "length")):
            asyncio.run(run(path, reason, expected))


@pytest.mark.integration
def test_malformed_tool_results_and_final_frame_failure_do_not_poison_the_next_anthropic_exchange(
    tmp_path, monkeypatch
):
    artifact = local_artifact(tmp_path)
    payload = {"model": "served-model", "messages": [{"role": "user", "content": "run"}], "max_tokens": 2}

    async def generate(request):
        event = {
            "text": "answer",
            "output_ids": [20],
            "meta_info": {
                "completion_tokens": 1,
                "output_token_logprobs": [[-0.5, 20]],
                "finish_reason": {"type": "stop"},
            },
        }
        return native_response([event]) if (await request.json())["stream"] else web.json_response(event)

    def fail_finish(*args, **kwargs):
        raise UpstreamStatusError(
            "the engine's answer is not usable: bad tool call", status=502, is_unusable_answer=True
        )

    async def run():
        async with generate_server(generate) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            path = "/v1/messages"
            for malformed in ("not-json", "[]", "null", "true", "missing-function"):
                call = (
                    "invalid"
                    if malformed == "missing-function"
                    else {"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": malformed}}
                )

                def fake_message(cls, text, tool_parser, *, force_reasoning=False, item=call):
                    return {"role": "assistant", "content": None, "tool_calls": [item]}, True

                with monkeypatch.context() as patch:
                    patch.setattr(SGLangInferenceHandler, "_assistant_message", classmethod(fake_message))
                    with pytest.raises(UpstreamStatusError, match="the engine's answer is not usable") as failure:
                        await handler.inference(artifact, path, dict(payload))
                    assert failure.value.status == 502 and failure.value.is_unusable_answer
            with monkeypatch.context() as patch:
                patch.setattr(SGLangInferenceHandler, "_finish_frames", fail_finish)
                stream = await handler.inference_stream(artifact, path, {**payload, "stream": True})
                body = bytearray()
                try:
                    with pytest.raises(ValueError, match="the engine's answer is not usable: bad tool call"):
                        async for chunk in stream.chunks:
                            body.extend(chunk)
                finally:
                    await stream.close()
            assert b"event: message_start" in body and b"event: error" in body and b"message_stop" not in body
            assert any(sse_failure(frame) is not None for frame in bytes(body).split(b"\n\n"))
            assert stream.record_response is None
            buffered = await handler.inference(artifact, path, dict(payload))
            recovered = await handler.inference_stream(artifact, path, {**payload, "stream": True})
            folded = fold_stream(stream_events([frame async for frame in recovered.chunks]))
            assert (
                buffered["content"]
                == recovered.record_response["content"]
                == folded["content"]
                == [{"type": "text", "text": "answer"}]
            )

    asyncio.run(run())


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.text(alphabet="ab.é🚀", min_size=1, max_size=16), st.integers(0, 20), st.integers(0, 5), st.booleans())
@example("out.txt", 3, 1, False)
@example("out.txt", 3, 3, False)
@example("out.txt", 20, 0, True)
@example("out.txt", 20, 0, False)
def test_generated_tool_prefixes_reconcile_to_exactly_one_buffered_object(name, cut, spaces, repeated):
    value = json.dumps(name, ensure_ascii=False)
    full = '{"path":' + " " * spaces + value + "}"
    fragment = full[: min(len(full), len('{"path":"') + spaces + cut)]
    for endpoint in ("/v1/chat/completions", "/v1/messages"):
        check_tool_turn(endpoint, fragment, repeated=repeated, name=name)


@pytest.mark.integration
def test_divergent_tool_turns_leave_only_incomplete_replay_records_and_no_success_marker():
    for endpoint in ("/v1/chat/completions", "/v1/messages"):
        for arguments, failure in (
            ('{"path":"other.txt"}', "streamed tool-call arguments"),
            ('{"path":"out.txt"}', "streamed text"),
            ('{"path":"out.txt"}', "streamed tool-call index"),
        ):
            check_tool_turn(endpoint, arguments, failure=failure)
    raw = '{"path":"README'
    check_tool_turn("/v1/chat/completions", '{"path":"else', failure="completed tool-call arguments", completed=raw)
    check_tool_turn("/v1/messages", raw, failure="completed tool-call arguments are not valid JSON", completed=raw)
    check_tool_turn("/v1/messages", "[]", failure="must be a JSON object", completed="[]")


@pytest.mark.property
def test_incomplete_raw_openai_arguments_survive_every_nonempty_stream_prefix_and_buffered_only():
    raw = '{"path":"README'
    for length in range(len(raw) + 1):
        check_tool_turn("/v1/chat/completions", raw[:length] or None, completed=raw)


def tool_turn_server(chunks):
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

    return generate_server(generate)


def check_tool_turn(path, arguments, *, name="out.txt", failure=None, repeated=False, completed=None):
    raw_tool_call = "<tool_call>" + json.dumps({"name": "write_file", "arguments": {"path": name}}) + "</tool_call>"
    if failure == "streamed text":
        chunks = ("Before", raw_tool_call, "After")
    elif repeated:
        chunks = ("\n ", "<think>", "\t<thi", "nk>work</think>", raw_tool_call)
    else:
        chunks = (raw_tool_call,)

    class FakeStreamingToolParser:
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
            final = {"path": name} if completed is None else completed
            return before, [SimpleNamespace(name="write_file", parameters=final)]

    async def run(tmp_path) -> None:
        async with tool_turn_server(chunks) as server:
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
                assert lease is not None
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
            if repeated:
                (thinking,) = [
                    event["delta"]["thinking"]
                    for event in events
                    if event["type"] == "content_block_delta" and event["delta"]["type"] == "thinking_delta"
                ]
                assert thinking == recorded["content"][0]["thinking"] == buffered["content"][0]["thinking"] == "work"
            assert events[-1]["type"] == "message_stop"
            assert recorded["stop_reason"] == buffered["stop_reason"] == "tool_use"
            assert (
                {"path": name}
                == json.loads("".join(fragments))
                == recorded["content"][-1]["input"]
                == buffered["content"][-1]["input"]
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
            if repeated:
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
            if completed is None:
                assert {"path": name} == json.loads(emitted) == json.loads(recorded_call["function"]["arguments"])
                assert json.loads(emitted) == json.loads(buffered_call["function"]["arguments"])
            else:
                assert emitted == recorded_call["function"]["arguments"] == buffered_call["function"]["arguments"]
                assert emitted == completed
        if arguments is not None:
            assert fragments[0] == arguments

    with TemporaryDirectory() as root:
        asyncio.run(run(Path(root)))


@pytest.mark.integration
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("closed", [0, 1, 3])
def test_a_stream_cut_inside_the_last_tool_call_keeps_the_closed_calls(tmp_path, path, closed: int) -> None:
    # Only the stream sees the unfinished call. Both replies must keep every closed call and the token limit.
    arguments = [json.dumps({"path": str(i)}) for i in range(closed)]
    fragments = [*arguments, '{"path":"out']
    cut_call = "".join('<tool_call>{"name":"write_file","arguments":' + arg + "}</tool_call>" for arg in arguments)
    cut_call += '<tool_call>{"name":"write_file","arguments":' + fragments[-1]

    class CutToolParser:
        @staticmethod
        def has_tool_call(text):
            return "<tool_call>" in text

        @staticmethod
        def parse_stream_chunk(text):
            return "", [
                SimpleNamespace(name="write_file", parameters=arg, tool_index=i) for i, arg in enumerate(fragments)
            ]

        @staticmethod
        def parse_non_stream(text):
            return "", [SimpleNamespace(name="write_file", parameters=arg) for arg in arguments]

    async def run() -> tuple[dict[str, Any], dict[str, Any], bytes]:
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
        for reply in (buffered, recorded):
            assert [block["input"] for block in reply["content"] if block["type"] == "tool_use"] == [
                {"path": str(i)} for i in range(closed)
            ]
        assert buffered["stop_reason"] == recorded["stop_reason"] == "max_tokens"
        assert [event for event in events if event["type"] == "message_delta"][-1]["delta"][
            "stop_reason"
        ] == "max_tokens"
        assert events[-1]["type"] == "message_stop"
        return
    for reply in (buffered, recorded):
        calls = reply["choices"][0]["message"].get("tool_calls") or []
        assert [json.loads(call["function"]["arguments"]) for call in calls] == [
            {"path": str(i)} for i in range(closed)
        ]
    assert buffered["choices"][0]["finish_reason"] == recorded["choices"][0]["finish_reason"] == "length"
    assert events[-1]["choices"][0]["finish_reason"] == "length"
    assert body.endswith(b"data: [DONE]\n\n")


@pytest.mark.property
def test_tool_argument_json_comparison_ignores_layout_without_coercing_types() -> None:
    for enabled in (False, True):
        arguments = {"path": "out.txt", "enabled": enabled}
        completed = json.dumps(arguments, separators=(",", ":"))
        for indent in (None, 0, 2, 4):
            reordered = json.dumps(arguments, sort_keys=True, indent=indent)
            assert remaining_tool_arguments(completed, reordered) == ""
            coerced = json.dumps({**arguments, "enabled": int(enabled)}, indent=indent)
            with pytest.raises(ValueError, match="arguments differ"):
                remaining_tool_arguments(completed, coerced)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.text(alphabet="水🚀cé ab.", min_size=1, max_size=12), min_size=2, max_size=5))
@example(["a.py", "b.py"])
def test_parallel_calls_keep_input_order_and_distinct_ids_across_streamed_line_breaks(paths):
    chunks = ["I will read.\n\n"]
    for index, path in enumerate(paths):
        if index:
            chunks.append("\n")
        chunks.append("<tool_call>" + json.dumps({"name": "read", "arguments": {"path": path}}) + "</tool_call>")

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
        async with tool_turn_server(chunks) as server:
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
            artifact = live_artifact()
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
        assert streamed_text == "I will read.\n\n" + "\n" * (len(paths) - 1)
        assert [delta["index"] for delta in announced] == list(range(len(paths)))
        assert len({delta["id"] for delta in announced}) == len(paths)
        for answer in (buffered, recorded):
            message = answer["choices"][0]["message"]
            assert message["content"] == "I will read.\n\n"
            assert [json.loads(call["function"]["arguments"]) for call in message["tool_calls"]] == [
                {"path": path} for path in paths
            ]
        assert [c["id"] for c in recorded["choices"][0]["message"]["tool_calls"]] == [d["id"] for d in announced]

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.text(max_size=16).map(lambda value: '{"content":' + json.dumps(value)))
@example('{"path": "a.py", "content": "print(s.replace(\'"\', \'&quot;\'))"}')
def test_calls_rejected_by_whole_parser_do_not_corrupt_either_stream(broken):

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

    async def run(path) -> None:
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

        assert body.endswith(b"data: [DONE]\n\n") if path == "/v1/chat/completions" else b"message_stop" in body

    for path in ("/v1/chat/completions", "/v1/messages"):
        asyncio.run(run(path))


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(st.integers(1, 5), st.integers(3100, 4800))
@example(4, 4000)
def test_coalescing_keeps_deep_arguments_exact_across_detector_grammars_and_chunk_sizes(size, length):
    for detector in ("Qwen25Detector", "HermesDetector", "MistralDetector"):
        check_coalescing(detector, size, length)


def check_coalescing(detector_cls_name, size, length):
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

    content_body = ('line = {"nested": "}\\n</tool_call>"}\n' * 200)[:length]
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

    pieces = [stream_text[offset : offset + size] for offset in range(0, len(stream_text), size)]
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
    assert json.loads("".join(wrapped_args)) == json.loads("".join(raw_args)) == json.loads(call_json)["arguments"]
    assert raw.calls_made == len(pieces)
    # Retain the original bound and account for the unbuffered prefix before announcing the tool name.
    assert wrapped_inner.calls_made < (120 if size == 4 and length == 4000 else 160)
    assert wrapped_inner.calls_made * 4 < raw.calls_made


@pytest.mark.property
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

    text = "aaaabbbbcccc"
    for width in range(1, len(text) + 1):
        seen.clear()
        parser = SGLangStreamingToolParser(FakeLlamaParser())
        tokens = [text[i : i + width] for i in range(0, len(text), width)]
        for count, token in enumerate(tokens, 1):
            parser.parse_stream_chunk(token)
            assert seen == tokens[:count]


@pytest.mark.property
@settings(max_examples=15)
@given(st.integers(1, 8), st.integers(1, 4), st.text(alphabet="abc é", min_size=1, max_size=15))
@example(2, 1, "Preface")
def test_hermes_announces_each_tool_name_before_arguments_across_consecutive_calls(spaces, pairs, prefix):
    from reef.inference.engines.sglang.chat import SGLangStreamingToolParser

    hermes_type = type("HermesDetector", (), {})
    chunks = [prefix + '<tool_call>{"name":"f","arguments":{', *([" "] * spaces), "}}", "</tool_call>"]
    for name in (["g", "f"] * pairs)[:-1]:
        chunks.extend(['<tool_call>{"name":"' + name + '","arguments":{}}', "</tool_call>"])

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
    assert wrapped_visible == raw_visible == prefix
    expected = [(i, name, "") for i, name in enumerate(["f", "g"] * pairs)]
    expected_events = [event for announcement in expected for event in (announcement, (announcement[0], None, "{}"))]
    assert [(c.index, c.name, c.arguments) for _, calls in wrapped_events for c in calls] == expected_events
    assert [(c.tool_index, c.name, c.parameters) for _, calls in raw_events for c in calls] == expected_events
