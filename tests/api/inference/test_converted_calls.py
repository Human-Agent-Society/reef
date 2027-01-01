"""The two model endpoints on a backend that serves Chat Completions, called in the other API dialects."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder, frame_data

from reef.artifact.artifact import Artifact
from reef.core.errors import UpstreamStatusError
from reef.core.http.wire import RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.evaluation.service import artifact_endpoint
from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint
from reef.inference.api import app as app_module
from reef.inference.dialects import MESSAGES_PATH, RESPONSES_PATH
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMInferenceHandler
from reef.protocol.records import AgentRecord
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.api.inference.test_inference_request_payload import recorded_inferences, streamed_reply
from tests.evaluation.test_artifact_endpoint import StartedElsewhereRuntime, call
from tests.support.chat_backend import BODIES, PATCH, USAGE, ChatBackend, answer_chunks, chunk
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.replica import SCENARIO, replica_client
from tests.support.tokenizers import FakeTokenizer

HEADERS = {"x-reef-scenario": SCENARIO}


def endpoint_for(backend: ChatBackend) -> ArtifactEndpoint:
    class Runtime(StartedElsewhereRuntime):
        def handler_for(self, url: str) -> ChatBackend:
            assert url == "https://engine.invalid"
            return backend

    runtime = Runtime()
    artifact = Artifact(SnapshotRef(revision="storage:r7", parent_revision=None), None, artifact_id="artifact:r7")
    return ArtifactEndpoint(runtime, artifact, ServedArtifact("artifact:r7", "https://engine.invalid", "engine-model"))


def checked_stream(path: str, content: bytes, record: AgentRecord) -> dict[str, Any]:
    """The caller gets a receipt in its terminal event and can reconstruct the same answer from storage."""
    final = json.loads(frame_data(SSEFrameDecoder().feed(content)[-1]))
    assert final["type"] == ("message_stop" if path == MESSAGES_PATH else "response.completed")
    reply, receipt = streamed_reply(content)
    assert final["reef"]["agent_record_id"] == receipt == record.agent_record_id
    saved = record.payload["response"]
    assert saved["complete"] is True
    assert streamed_reply(saved["body"].encode())[0] == reply
    return reply


def check_tools(path: str, reply: dict[str, Any]) -> None:
    if path == MESSAGES_PATH:
        tools = [(block["name"], block["input"]) for block in reply["content"] if block["type"] == "tool_use"]
        assert tools == [("shell", {"cmd": "ls"}), ("apply_patch", {"content": PATCH})]
    else:
        shell, patch = [block for block in reply["output"] if block["type"] in {"function_call", "custom_tool_call"}]
        assert (shell["name"], json.loads(shell["arguments"])) == ("shell", {"cmd": "ls"})
        assert (patch["name"], patch["input"]) == ("apply_patch", PATCH)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(path=st.sampled_from([MESSAGES_PATH, RESPONSES_PATH]), cut=st.integers(2, len(answer_chunks()) - 3))
@example(path=MESSAGES_PATH, cut=5)
@example(path=RESPONSES_PATH, cut=5)
def test_dialect_and_receipt_survive_rejection_interrupted_stream_and_recovery(path, cut):
    backend = ChatBackend()

    async def run(root):
        client, storage = replica_client(root, backend)
        with closing(storage):
            async with client:
                buffered = {**BODIES[path], "stream": False}
                streamed = {**BODIES[path], "stream": True}
                for body in (buffered, streamed):
                    refusal = await client.post(
                        path, json={**body, "tools": [{"type": "web_search"}]}, headers=HEADERS
                    )
                    assert refusal.status == 400 and "web_search" in await refusal.text()
                    assert not backend.bodies and not recorded_inferences(storage)

                result = await client.post(path, json=buffered, headers=HEADERS)
                assert result.status == 200, await result.text()
                reply = await result.json()
                check_tools(path, reply)
                (first,) = recorded_inferences(storage)
                assert result.headers[RECORD_HEADER] == first.agent_record_id
                assert first.payload["response"] == reply
                backend.frames = answer_chunks()[:cut]
                interrupted = await client.post(path, json=streamed, headers=HEADERS)
                with pytest.raises(aiohttp.ClientError):
                    await interrupted.read()
                assert backend.closed == 1 and backend.sent_frames == cut

                backend.frames = answer_chunks()
                retry = await client.post(path, json=streamed, headers=HEADERS)
                assert retry.status == 200
                wire = await retry.read()
            assert backend.closed == 2
            assert [body["model"] for body in backend.bodies] == ["engine-model"] * 3
            assert backend.bodies[-1] == backend.bodies[-2]
            records = recorded_inferences(storage)
            assert len({item.agent_record_id for item in records}) == 3
            saved, failed, recovered = records
            assert saved == first and failed.payload["response"]["complete"] is False
            for record, request in zip(records, (buffered, streamed, streamed), strict=True):
                actual = {k: v for k, v in record.payload.items() if k != "response"}
                assert actual == {**request, "temperature": 0.2, "artifact_id": "artifact-1"}
            check_tools(path, checked_stream(path, wire, recovered))

    with TemporaryDirectory() as folder:
        asyncio.run(run(Path(folder)))


def cut_tool_call(arguments: str) -> ChatBackend:
    """A backend whose answer holds one tool call that the token limit cut."""
    call_ = {"id": "call_a", "type": "function", "function": {"name": "shell", "arguments": arguments}}
    backend = ChatBackend()
    backend.choice = {
        "index": 0,
        "finish_reason": "length",
        "message": {"role": "assistant", "content": "I will write.", "tool_calls": [call_]},
    }
    named = {"index": 0, "id": "call_a", "type": "function"}
    backend.frames = [
        chunk({"role": "assistant", "content": "I will write."}),
        chunk({"tool_calls": [{**named, "function": {"name": "shell", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]}),
        chunk({}, "length"),
        chunk(usage=USAGE),
        b"data: [DONE]\n\n",
    ]
    return backend


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(fragment=st.text(max_size=25))
@example(fragment="l")
@example(fragment='é\n"')
def test_length_keeps_text_and_usage_in_both_transports_but_a_false_completion_is_rejected(fragment):
    # A cut message can carry unfinished JSON, which LiteLLM cannot parse in a completed call.
    arguments = '{"cmd": ' + json.dumps(fragment)[:-1]
    backend = cut_tool_call(arguments)

    async def run(root):
        client, storage = replica_client(root, backend)
        with closing(storage):
            async with client:
                body = {**BODIES[MESSAGES_PATH], "stream": False}
                response = await client.post(MESSAGES_PATH, json=body, headers=HEADERS)
                assert response.status == 200, await response.text()
                buffered = await response.json()
                backend.choice["finish_reason"] = "tool_calls"
                rejected = await client.post(MESSAGES_PATH, json=body, headers=HEADERS)
                assert rejected.status == 502 and "could not be converted" in await rejected.text()
                (first,) = recorded_inferences(storage)
                assert first.agent_record_id == response.headers[RECORD_HEADER]
                assert first.payload["response"] == buffered
                stream = await client.post(MESSAGES_PATH, json={**body, "stream": True}, headers=HEADERS)
                assert stream.status == 200
                wire = await stream.read()
            saved, second = recorded_inferences(storage)
            assert saved == first and first.agent_record_id != second.agent_record_id and backend.closed == 1
            streamed = checked_stream(MESSAGES_PATH, wire, second)
            (text,) = buffered["content"]
            visible, tool = streamed["content"]
            assert visible == text == {"type": "text", "text": "I will write."}
            assert tool["name"] == "shell" and tool["partial_json"] == arguments
            assert buffered["stop_reason"] == streamed["stop_reason"] == "max_tokens"
            assert (
                buffered["usage"]["output_tokens"] == streamed["usage"]["output_tokens"] == USAGE["completion_tokens"]
            )

    with TemporaryDirectory() as folder:
        asyncio.run(run(Path(folder)))


@pytest.mark.integration
def test_one_evaluation_endpoint_recovers_a_transient_failure_in_each_dialect_and_keeps_its_model(monkeypatch):
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", 0.01)

    class RecoveringBackend(ChatBackend):
        def take(self, path: str, payload: dict[str, Any]) -> None:
            self.refusal = UpstreamStatusError("starting", status=503) if len(self.bodies) in (0, 2) else None
            super().take(path, payload)

    backend = RecoveringBackend()
    with endpoint_for(backend) as endpoint:
        for index, path in enumerate((MESSAGES_PATH, RESPONSES_PATH)):
            status, refusal = call(endpoint.url, path, {**BODIES[path], "tools": [{"type": "web_search"}]})
            assert status == 400 and "web_search" in refusal["error"]["message"]
            assert len(backend.bodies) == index * 2
            status, reply = call(endpoint.url, path, BODIES[path])
            assert status == 200
            check_tools(path, reply)
            first, retried = backend.bodies[index * 2 :]
            assert first == retried and first["model"] == "engine-model"
        assert backend.bodies[0] != backend.bodies[2]


@pytest.mark.integration
def test_only_converting_services_load_the_converter_and_shutdown_waits_for_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded, release, finished = threading.Event(), threading.Event(), threading.Event()
    load_converter = app_module.load_litellm
    workers = []

    def load() -> None:
        workers.append(threading.current_thread())
        loaded.set()
        assert release.wait(30)
        load_converter()
        finished.set()

    monkeypatch.setattr(app_module, "load_litellm", load)

    class ConvertedEngines(FixedEngineClients):
        converts_calls = True

    async def run() -> None:
        with closing(memory_coordination()) as coordination, closing(SQLiteScenarioStorage(tmp_path)) as storage:
            native = build_inference_app(coordination, storage, FixedEngineClients(ChatBackend()), tokens=None)
            async with TestClient(TestServer(native)) as client:
                assert (await client.get("/healthz")).status == 200
            assert not workers
            app = build_inference_app(coordination, storage, ConvertedEngines(ChatBackend()), tokens=None)
            closing_converter = asyncio.Event()
            converter = app.cleanup_ctx[-1]

            async def observed(application):
                worker = converter(application)
                await anext(worker)
                yield
                closing_converter.set()
                assert await anext(worker, None) is None
                assert finished.is_set()

            app.cleanup_ctx[-1] = observed
            async with TestClient(TestServer(app)) as client:
                assert await asyncio.to_thread(loaded.wait, 30)
                assert (await client.get("/healthz")).status == 200 and not finished.is_set()
                shutdown = asyncio.create_task(client.close())
                try:
                    await asyncio.wait_for(closing_converter.wait(), 10)
                    assert not shutdown.done() and not finished.is_set()
                finally:
                    release.set()
                    await asyncio.wait_for(shutdown, 30)
            (worker,) = workers
            assert worker is not threading.current_thread() and finished.is_set()

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=7, deadline=None)
@given(
    engine=st.sampled_from(["sglang", "vllm"]),
    responses=st.booleans(),
    cap=st.integers(1, 1024),
    extra=st.integers(1, 3000),
)
@example(engine="sglang", responses=True, cap=513, extra=2487)
@example(engine="vllm", responses=True, cap=513, extra=2487)
@example(engine="sglang", responses=False, cap=513, extra=2487)
@example(engine="vllm", responses=False, cap=513, extra=2487)
def test_a_request_limit_neither_caps_the_next_reply_at_512_nor_leaks_into_its_sampling(
    engine: str, responses: bool, cap: int, extra: int
) -> None:
    """Each handler respects explicit limits both before and after an unbounded call."""
    sends_null = engine == "sglang"
    handler_type = SGLangInferenceHandler if sends_null else VLLMInferenceHandler
    limit_key = "max_new_tokens" if sends_null else "max_tokens"
    path = RESPONSES_PATH if responses else "/v1/chat/completions"
    body = {"model": "active", "input" if responses else "messages": [{"role": "user", "content": "Write the file."}]}
    reply_tokens, window = max(cap + extra, 513), 32768

    received_sampling: list[dict[str, Any]] = []

    async def generate(request: web.Request) -> web.Response:
        sampling = (await request.json())["sampling_params"]
        received_sampling.append(sampling)
        limit = sampling.get(limit_key)
        count = min(reply_tokens, limit or window)
        reason = "stop" if count == reply_tokens else "length"
        ids = [20] * count
        if request.path == "/generate":
            meta = {"id": "r", "finish_reason": {"type": reason}, "completion_tokens": count}
            return web.json_response({"text": "x" * count, "output_ids": ids, "meta_info": meta})
        entries = [{"token": "", "logprob": -0.1}] * count
        choice = {"index": 0, "token_ids": ids, "logprobs": {"content": entries}, "finish_reason": reason}
        return web.json_response({"request_id": "r", "choices": [choice]})

    async def run(tmp_path) -> None:
        app = web.Application()
        app.router.add_post("/generate", generate)
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as endpoint:
            handler = handler_type(str(endpoint.make_url("")).rstrip("/"), model_path="m", tokenizer=FakeTokenizer())
            client, storage = replica_client(tmp_path, handler)
            key = "max_output_tokens" if responses else "max_completion_tokens"
            with closing(storage):
                async with client:
                    receipts = []
                    for limit in (cap, None, reply_tokens + 1):
                        request = {**body, key: limit} if limit is not None else body
                        answer = await client.post(path, json=request, headers=HEADERS)
                        assert answer.status == 200, await answer.text()
                        reply = await answer.json()
                        receipts.append(answer.headers[RECORD_HEADER])
                        used = cap if limit == cap else reply_tokens
                        if responses:
                            assert reply["usage"]["output_tokens"] == used
                            assert reply["status"] == ("incomplete" if limit == cap else "completed")
                        else:
                            assert reply["usage"]["completion_tokens"] == used
                            assert reply["choices"][0]["finish_reason"] == ("length" if limit == cap else "stop")
                assert [record.agent_record_id for record in recorded_inferences(storage)] == receipts
                assert len(set(receipts)) == 3
        bounded, sampling, raised = received_sampling
        assert bounded[limit_key] == cap and raised[limit_key] == reply_tokens + 1
        if sends_null:
            assert limit_key in sampling and sampling[limit_key] is None
        else:
            assert limit_key not in sampling

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))
