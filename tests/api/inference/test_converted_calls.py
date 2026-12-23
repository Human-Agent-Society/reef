"""The two model endpoints on a backend that serves Chat Completions, called in the other API dialects."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer
from reef_client.provider_protocol import SSEFrameDecoder, frame_data
from tests.api.inference.test_inference_request_payload import SCENARIO, recorded_requests, replica_client
from tests.evaluation.test_artifact_endpoint import StartedElsewhereRuntime, call
from tests.support.chat_backend import BODIES, ChatBackend, answer_chunks
from tests.support.inference_app import build_inference_app

from reef.artifact.artifact import Artifact
from reef.core.errors import UpstreamStatusError
from reef.core.http.errors import translate_errors
from reef.core.http.wire import RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.evaluation.service import artifact_endpoint
from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint
from reef.inference.api import app as app_module
from reef.inference.contracts import FixedEngineClients
from reef.inference.dialects import MESSAGES_PATH, RESPONSES_PATH
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

BOTH = pytest.mark.parametrize("path", [MESSAGES_PATH, RESPONSES_PATH])
HEADERS = {"x-reef-scenario": SCENARIO}


def endpoint_for(backend: ChatBackend) -> ArtifactEndpoint:
    runtime = StartedElsewhereRuntime()
    runtime.engine = backend
    artifact = Artifact(SnapshotRef(revision="storage:r7", parent_revision=None), None, artifact_id="artifact:r7")
    return ArtifactEndpoint(runtime, artifact, ServedArtifact("artifact:r7", "https://engine.invalid", "engine-model"))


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
        store = storage.open(SCENARIO)
        try:
            (record,) = store.records.replay(SCENARIO)
        finally:
            store.close()
        assert record.payload["response"]["complete"] is False

    asyncio.run(run())


@pytest.mark.unit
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


@pytest.mark.unit
@BOTH
def test_an_evaluation_endpoint_answers_in_the_agents_dialect(path: str) -> None:
    backend = ChatBackend()
    with endpoint_for(backend) as endpoint:
        status, reply = call(endpoint.url, path, BODIES[path])
        assert status == 200 and reply["content" if path == MESSAGES_PATH else "output"]
        status, refusal = call(endpoint.url, path, {**BODIES[path], "tools": [{"type": "web_search"}]})
        assert status == 400 and "web_search" in refusal["error"]["message"]
    assert [body["model"] for body in backend.bodies] == ["engine-model"]


@pytest.mark.unit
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


@pytest.mark.unit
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
            assert await asyncio.to_thread(loaded.wait, 10)

    asyncio.run(run())
