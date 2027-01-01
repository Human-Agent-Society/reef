"""The two model endpoints on a backend that serves Chat Completions, called in the other API dialects."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from reef_client.provider_protocol import SSEFrameDecoder, frame_data
from tests.api.inference.test_inference_request_payload import recorded_inferences, streamed_reply
from tests.evaluation.test_artifact_endpoint import StartedElsewhereRuntime, call
from tests.support.chat_backend import BODIES, PATCH, USAGE, ChatBackend, answer_chunks, chunk
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.replica import SCENARIO, replica_client
from tests.support.tokenizers import FakeTokenizer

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

BOTH = pytest.mark.parametrize("path", [MESSAGES_PATH, RESPONSES_PATH])
HEADERS = {"x-reef-scenario": SCENARIO}


def endpoint_for(backend: ChatBackend) -> ArtifactEndpoint:
    runtime = StartedElsewhereRuntime()
    runtime.engine = backend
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


@pytest.mark.unit
@BOTH
@pytest.mark.parametrize("streams", [False, True])
def test_the_inference_service_answers_and_records_in_the_callers_dialect(
    tmp_path: Path, path: str, streams: bool
) -> None:
    backend = ChatBackend()
    body = {**BODIES[path], "stream": streams}

    async def run() -> None:
        client, storage = replica_client(tmp_path, backend)
        async with client:
            refusal = await client.post(path, json={**body, "tools": [{"type": "web_search"}]}, headers=HEADERS)
            assert refusal.status == 400 and "web_search" in await refusal.text()
            assert not backend.bodies and not recorded_inferences(storage)

            response = await client.post(path, json=body, headers=HEADERS)
            assert response.status == 200, await response.text()
            content = await response.read()
        (sent,) = backend.bodies
        assert sent["model"] == "engine-model"
        (record,) = recorded_inferences(storage)
        recorded = {k: v for k, v in record.payload.items() if k != "response"}
        assert recorded == {**body, "temperature": 0.2, "artifact_id": "artifact-1"}
        if streams:
            reply = checked_stream(path, content, record)
        else:
            assert response.headers[RECORD_HEADER] == record.agent_record_id
            reply = json.loads(content)
            assert record.payload["response"] == reply
        check_tools(path, reply)

    asyncio.run(run())


@pytest.mark.unit
@BOTH
def test_a_stream_that_the_backend_cuts_is_cut_for_the_client_too(tmp_path: Path, path: str) -> None:
    backend = ChatBackend(frames=answer_chunks()[:5])

    async def run() -> None:
        client, storage = replica_client(tmp_path, backend)
        async with client:
            response = await client.post(path, json={**BODIES[path], "stream": True}, headers=HEADERS)
            with pytest.raises(aiohttp.ClientError):
                await response.read()
            assert backend.closed == 1
            backend.frames = answer_chunks()
            retry = await client.post(path, json={**BODIES[path], "stream": True}, headers=HEADERS)
            assert retry.status == 200
            content = await retry.read()
        assert backend.closed == 2
        cut, recovered = recorded_inferences(storage)
        assert cut.payload["response"]["complete"] is False
        assert recovered.agent_record_id != cut.agent_record_id
        check_tools(path, checked_stream(path, content, recovered))

    asyncio.run(run())


def cut_tool_call(streamed: bool) -> ChatBackend:
    """A backend whose answer holds one tool call that the token limit cut."""
    arguments = '{"cmd": "l'
    call_ = {"id": "call_a", "type": "function", "function": {"name": "shell", "arguments": arguments}}
    backend = ChatBackend()
    backend.choice = {
        "index": 0,
        "finish_reason": "length",
        "message": {"role": "assistant", "content": "I will write.", "tool_calls": [call_]},
    }
    if streamed:
        named = {"index": 0, "id": "call_a", "type": "function", **call_["function"]}
        backend.frames = [
            chunk({"role": "assistant", "content": "I will write."}),
            chunk({"tool_calls": [{**named, "function": {"name": "shell", "arguments": ""}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]}),
            chunk({}, "length"),
            chunk(usage=USAGE),
            b"data: [DONE]\n\n",
        ]
    return backend


@pytest.mark.unit
@pytest.mark.parametrize("streams", [False, True])
def test_a_messages_call_cut_inside_a_tool_call_answers_its_reply(tmp_path: Path, streams: bool) -> None:
    """The token limit cut the arguments of the tool call: the client still gets its text, usage and stop reason.

    LiteLLM parses the arguments of each tool call of a buffered Messages reply, so a cut call would answer 502."""
    backend = cut_tool_call(streamed=streams)

    async def run() -> None:
        client, storage = replica_client(tmp_path, backend)
        async with client:
            body = {**BODIES[MESSAGES_PATH], "stream": streams}
            response = await client.post(MESSAGES_PATH, json=body, headers=HEADERS)
            assert response.status == 200, await response.text()
            content = await response.read()
            if not streams:
                # The same incomplete arguments must be rejected if the model claims its call is done.
                backend.choice["finish_reason"] = "tool_calls"
                rejected = await client.post(MESSAGES_PATH, json=body, headers=HEADERS)
                assert rejected.status == 502 and "could not be converted" in await rejected.text()
        (record,) = recorded_inferences(storage)
        if streams:
            reply = checked_stream(MESSAGES_PATH, content, record)
            text, tool = reply["content"]
            assert tool["name"] == "shell" and tool["partial_json"] == '{"cmd": "l'
        else:
            reply = json.loads(content)
            assert record.payload["response"] == reply
            (text,) = reply["content"]
        assert text == {"type": "text", "text": "I will write."}
        assert reply["stop_reason"] == "max_tokens"
        assert reply["usage"]["output_tokens"] == USAGE["completion_tokens"]

    asyncio.run(run())


@pytest.mark.unit
@BOTH
def test_an_evaluation_endpoint_answers_in_the_agents_dialect(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", 0.01)

    class RecoveringBackend(ChatBackend):
        def take(self, path: str, payload: dict[str, Any]) -> None:
            self.refusal = UpstreamStatusError("starting", status=503) if not self.bodies else None
            super().take(path, payload)

    backend = RecoveringBackend()
    with endpoint_for(backend) as endpoint:
        status, refusal = call(endpoint.url, path, {**BODIES[path], "tools": [{"type": "web_search"}]})
        assert status == 400 and "web_search" in refusal["error"]["message"]
        assert not backend.bodies
        status, reply = call(endpoint.url, path, BODIES[path])
        assert status == 200
        check_tools(path, reply)
    first, retried = backend.bodies
    assert first == retried and first["model"] == "engine-model"


@pytest.mark.unit
def test_the_service_loads_the_converter_when_it_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = threading.Event()
    load_converter = app_module.load_litellm
    workers = []

    def load() -> None:
        workers.append(threading.current_thread())
        loaded.set()
        load_converter()

    monkeypatch.setattr(app_module, "load_litellm", load)

    class ConvertedEngines(FixedEngineClients):
        converts_calls = True

    async def run() -> None:
        coordination = memory_coordination()
        app = build_inference_app(
            coordination, SQLiteScenarioStorage(tmp_path), ConvertedEngines(ChatBackend()), tokens=None
        )
        async with TestClient(TestServer(app)):
            assert await asyncio.to_thread(loaded.wait, 30)
        (worker,) = workers
        assert worker is not threading.current_thread()

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("handler_type", "limit_key", "sends_null"),
    [
        (SGLangInferenceHandler, "max_new_tokens", True),
        (VLLMInferenceHandler, "max_tokens", False),
    ],
)
@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Write the file."}]}),
        (RESPONSES_PATH, {"input": [{"role": "user", "content": "Write the file."}]}),
    ],
)
def test_unbounded_chat_and_responses_calls_are_not_capped_at_512(
    tmp_path: Path, handler_type: type[Any], limit_key: str, sends_null: bool, path: str, body: dict[str, Any]
) -> None:
    """Neither SGLang nor vLLM caps an unlimited Chat Completions or Responses reply at 512 tokens."""
    reply_tokens, window = 3000, 32768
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

    async def run() -> None:
        app = web.Application()
        app.router.add_post("/generate", generate)
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as engine:
            handler = handler_type(str(engine.make_url("")).rstrip("/"), model_path="m", tokenizer=FakeTokenizer())
            client, _ = replica_client(tmp_path, handler)
            async with client:
                key = "max_output_tokens" if path == RESPONSES_PATH else "max_completion_tokens"
                limited = await client.post(path, json={"model": "active", **body, key: 513}, headers=HEADERS)
                assert limited.status == 200, await limited.text()
                partial = await limited.json()
                response = await client.post(path, json={"model": "active", **body}, headers=HEADERS)
                assert response.status == 200, await response.text()
                reply = await response.json()
        bounded, sampling = received_sampling
        assert bounded[limit_key] == 513
        if sends_null:
            assert limit_key in sampling and sampling[limit_key] is None
        else:
            assert limit_key not in sampling
        usage = reply["usage"]
        if "choices" in reply:
            assert partial["usage"]["completion_tokens"] == 513
            assert partial["choices"][0]["finish_reason"] == "length"
            assert usage["completion_tokens"] == reply_tokens
            assert reply["choices"][0]["finish_reason"] == "stop"
        else:
            assert partial["usage"]["output_tokens"] == 513
            assert partial["status"] == "incomplete"
            assert usage["output_tokens"] == reply_tokens
            assert reply["status"] == "completed"

    asyncio.run(run())
