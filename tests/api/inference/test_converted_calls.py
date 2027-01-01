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
from tests.api.inference.test_inference_request_payload import SCENARIO, recorded_requests, replica_client
from tests.evaluation.test_artifact_endpoint import StartedElsewhereRuntime, call
from tests.support.chat_backend import BODIES, USAGE, ChatBackend, answer_chunks, chunk
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.tokenizers import FakeTokenizer

from reef.artifact.artifact import Artifact
from reef.core.errors import UpstreamStatusError
from reef.core.http.errors import translate_errors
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
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

BOTH = pytest.mark.parametrize("path", [MESSAGES_PATH, RESPONSES_PATH])
HEADERS = {"x-reef-scenario": SCENARIO}


def endpoint_for(backend: ChatBackend) -> ArtifactEndpoint:
    runtime = StartedElsewhereRuntime()
    runtime.engine = backend
    artifact = Artifact(SnapshotRef(revision="storage:r7", parent_revision=None), None, artifact_id="artifact:r7")
    return ArtifactEndpoint(runtime, artifact, ServedArtifact("artifact:r7", "https://engine.invalid", "engine-model"))


@pytest.mark.integration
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
            response = await client.post(path, json=body, headers=HEADERS)
            assert response.status == 200, await response.text()
            content = await response.read()
        assert backend.bodies[0]["model"] == "engine-model"
        (recorded,) = recorded_requests(storage)
        assert recorded == {**body, "temperature": 0.2, "artifact_id": "artifact-1"}
        if not streams:
            assert response.headers[RECORD_HEADER]
            reply = json.loads(content)
            assert reply["content" if path == MESSAGES_PATH else "output"]
            return
        # The receipt is in the terminal event of the caller's dialect.
        final = json.loads(frame_data(SSEFrameDecoder().feed(content)[-1]))
        assert final["type"] in ("message_stop", "response.completed") and final["reef"]["agent_record_id"]

    asyncio.run(run())


@pytest.mark.integration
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
        store = storage.open(SCENARIO)
        try:
            (record,) = store.records.replay(SCENARIO)
        finally:
            store.close()
        assert record.payload["response"]["complete"] is False

    asyncio.run(run())


def cut_tool_call(finish_reason: str, streamed: bool) -> ChatBackend:
    """A backend whose answer holds one tool call that the token limit cut, ending at ``finish_reason``."""
    arguments = '{"cmd": "l'
    call_ = {"id": "call_a", "type": "function", "function": {"name": "shell", "arguments": arguments}}
    backend = ChatBackend()
    backend.choice = {
        "index": 0,
        "finish_reason": finish_reason,
        "message": {"role": "assistant", "content": "I will write.", "tool_calls": [call_]},
    }
    if streamed:
        named = {"index": 0, "id": "call_a", "type": "function", **call_["function"]}
        backend.frames = [
            chunk({"role": "assistant", "content": "I will write."}),
            chunk({"tool_calls": [{**named, "function": {"name": "shell", "arguments": ""}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]}),
            chunk({}, finish_reason),
            chunk(usage=USAGE),
            b"data: [DONE]\n\n",
        ]
    return backend


@pytest.mark.integration
@pytest.mark.parametrize("streams", [False, True])
def test_a_messages_call_cut_inside_a_tool_call_answers_its_reply(tmp_path: Path, streams: bool) -> None:
    """The token limit cut the arguments of the tool call: the client still gets its text, usage and stop reason.

    LiteLLM parses the arguments of each tool call of a buffered Messages reply, so a cut call would answer 502."""
    backend = cut_tool_call("length", streamed=streams)

    async def run() -> None:
        client, storage = replica_client(tmp_path, backend)
        async with client:
            body = {**BODIES[MESSAGES_PATH], "stream": streams}
            response = await client.post(MESSAGES_PATH, json=body, headers=HEADERS)
            assert response.status == 200, await response.text()
            content = await response.read()
        if streams:
            text = content.decode()
            assert '"max_tokens"' in text and "I will write." in text
            return
        reply = json.loads(content)
        assert reply["stop_reason"] == "max_tokens"
        assert [block.get("text") for block in reply["content"]] == ["I will write."]
        assert reply["usage"]["output_tokens"] == USAGE["completion_tokens"]
        store = storage.open(SCENARIO)
        try:
            (record,) = store.records.replay(SCENARIO)
        finally:
            store.close()
        assert record.payload["response"]["stop_reason"] == "max_tokens"

    asyncio.run(run())


@pytest.mark.integration
def test_a_messages_call_that_ended_with_arguments_that_are_not_json_still_answers_502(tmp_path: Path) -> None:
    """A reply that ended normally keeps its calls, so arguments that are not JSON stay an unusable answer."""
    backend = cut_tool_call("tool_calls", streamed=False)

    async def run() -> None:
        client, _ = replica_client(tmp_path, backend)
        async with client:
            response = await client.post(MESSAGES_PATH, json=BODIES[MESSAGES_PATH], headers=HEADERS)
            text = await response.text()
        assert response.status == 502 and "could not be converted" in text

    asyncio.run(run())


@pytest.mark.integration
@BOTH
def test_a_request_that_cannot_be_converted_answers_400_without_a_record(tmp_path: Path, path: str) -> None:
    backend = ChatBackend()

    async def run() -> None:
        client, storage = replica_client(tmp_path, backend)
        client.app.middlewares.append(translate_errors)
        async with client:
            response = await client.post(
                path, json={**BODIES[path], "tools": [{"type": "web_search"}]}, headers=HEADERS
            )
            assert response.status == 400 and "web_search" in await response.text()
        assert backend.bodies == [] and recorded_requests(storage) == []

    asyncio.run(run())


@pytest.mark.integration
@BOTH
def test_an_evaluation_endpoint_answers_in_the_agents_dialect(path: str) -> None:
    backend = ChatBackend()
    with endpoint_for(backend) as endpoint:
        status, reply = call(endpoint.url, path, BODIES[path])
        assert status == 200 and reply["content" if path == MESSAGES_PATH else "output"]
        status, refusal = call(endpoint.url, path, {**BODIES[path], "tools": [{"type": "web_search"}]})
        assert status == 400 and "web_search" in refusal["error"]["message"]
    assert [body["model"] for body in backend.bodies] == ["engine-model"]


@pytest.mark.integration
@BOTH
def test_an_evaluation_endpoint_sends_a_converted_call_again(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", 0.01)

    class RecoveringBackend(ChatBackend):
        def take(self, path: str, payload: dict[str, Any]) -> None:
            self.refusal = UpstreamStatusError("starting", status=503) if not self.bodies else None
            super().take(path, payload)

    backend = RecoveringBackend()
    with endpoint_for(backend) as endpoint:
        assert call(endpoint.url, path, BODIES[path])[0] == 200
    assert len(backend.bodies) == 2


@pytest.mark.integration
def test_the_service_loads_the_converter_when_it_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = threading.Event()
    monkeypatch.setattr(app_module, "load_litellm", loaded.set)

    class ConvertedEngines(FixedEngineClients):
        converts_calls = True

    async def run() -> None:
        coordination = memory_coordination()
        app = build_inference_app(
            coordination, SQLiteScenarioStorage(tmp_path), ConvertedEngines(ChatBackend()), tokens=None
        )
        async with TestClient(TestServer(app)):
            assert await asyncio.to_thread(loaded.wait, 30)

    asyncio.run(run())


@pytest.mark.integration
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
                response = await client.post(path, json={"model": "active", **body}, headers=HEADERS)
                assert response.status == 200, await response.text()
                reply = await response.json()
        (sampling,) = received_sampling
        if sends_null:
            assert limit_key in sampling and sampling[limit_key] is None
        else:
            assert limit_key not in sampling
        usage = reply["usage"]
        if "choices" in reply:
            assert usage["completion_tokens"] == reply_tokens
            assert reply["choices"][0]["finish_reason"] == "stop"
        else:
            assert usage["output_tokens"] == reply_tokens
            assert reply["status"] == "completed"

    asyncio.run(run())
