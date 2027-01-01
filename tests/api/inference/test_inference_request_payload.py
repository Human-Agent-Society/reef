"""The request that an engine's handler gives for a client's body (``InferenceHandler.request_payload``).

A handler that sets values itself, such as a model's fixed sampling values, returns the body with them. The inference
service sends that body to the engine and records it, so a record holds the values that the engine used.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from reef_client.provider_protocol import StreamFold, stream_events
from tests.support.chat_backend import ChatBackend
from tests.support.chat_backend import chunk as chat_chunk
from tests.support.coordination import memory_coordination
from tests.support.replica import SCENARIO, replica_client
from tests.support.serving import serve_payload, take_inference_owner

from reef.artifact.artifact import Artifact
from reef.core.http.errors import translate_errors
from reef.core.http.wire import ATTEMPT_HEADER, BINDING_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import trained_turns
from reef.core.work.inference import ACTIVE, SERVING_KIND, SERVING_QUEUE
from reef.inference.api.app import add_inference_routes
from reef.inference.api.row_selection import RowSelection
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.api.startup_status import StartupStatus
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.types import InferenceArtifact, InferenceStream
from reef.protocol.base import JsonValue
from reef.protocol.records import RequestType
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

COMPLETION = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}
CHUNKS = (
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
)


class EchoHandler(InferenceHandler):
    """Record each request payload in arrival order in ``received``.

    ``completion`` is the JSON object returned by buffered inference. It defaults to ``COMPLETION``.
    Streaming emits the fixed ``CHUNKS`` as server-sent events followed by ``[DONE]``.
    """

    def __init__(self, completion: dict[str, Any] = COMPLETION) -> None:
        self.completion = completion
        self.received: list[dict[str, Any]] = []

    async def inference(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.received.append(payload)
        return self.completion

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        self.received.append(payload)

        async def chunks() -> AsyncIterator[bytes]:
            for chunk in CHUNKS:
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return InferenceStream(status=200, headers={"content-type": "text/event-stream"}, chunks=chunks())


class FixedSamplingHandler(EchoHandler):
    """An engine served at a fixed temperature, which refuses a reasoning effort it does not know."""

    def request_payload(self, payload: Mapping[str, Any], *, serving_config: Mapping[str, Any]) -> dict[str, Any]:
        if payload.get("reasoning_effort") not in (None, "low"):
            raise ValueError(f"reasoning_effort {payload['reasoning_effort']!r} is not served")
        return {**payload, "temperature": 0.6}


def recorded_requests(storage: SQLiteScenarioStorage) -> list[dict[str, Any]]:
    store = storage.open(SCENARIO)
    try:
        return [
            {key: value for key, value in item.payload.items() if key != "response"}
            for item in store.records.replay(SCENARIO)
            if item.request_type is RequestType.INFERENCE
        ]
    finally:
        store.close()


def post(client: TestClient, body: dict[str, Any]) -> Any:
    return client.post("/v1/chat/completions", json=body, headers={"x-reef-scenario": SCENARIO})


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_the_engine_receives_and_the_record_holds_the_body_that_the_handler_gives(
    tmp_path: Path, stream: bool
) -> None:
    handler = FixedSamplingHandler()
    body = {"model": "client-model", "messages": [{"role": "user", "content": "hi"}], "temperature": 1.0}
    body = {**body, "stream": True} if stream else body

    async def run() -> None:
        client, storage = replica_client(tmp_path, handler)
        async with client:
            response = await post(client, body)
            assert response.status == 200
            await response.read()
        # The engine samples at the handler's temperature, under its own model name.
        (received,) = handler.received
        assert (received["temperature"], received["model"]) == (0.6, "engine-model")
        # The record keeps the client's model and the temperature that the engine used.
        assert recorded_requests(storage) == [{**body, "temperature": 0.6, "artifact_id": "artifact-1"}]

    asyncio.run(run())


@pytest.mark.integration
def test_a_body_that_the_handler_refuses_answers_400_without_a_record(tmp_path: Path) -> None:
    handler = FixedSamplingHandler()

    async def run() -> None:
        client, storage = replica_client(tmp_path, handler)
        async with client:
            response = await post(client, {"model": "m", "messages": [], "reasoning_effort": "high"})
            assert response.status == 400
            assert "reasoning_effort 'high' is not served" in await response.text()
        assert handler.received == [] and recorded_requests(storage) == []

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("input_value", ["Look up Paris", [{"role": "user", "content": "Look up Paris"}]])
def test_a_recorded_responses_tool_call_trains(tmp_path: Path, input_value: str | list[dict[str, str]]) -> None:
    completion = {
        "id": "resp_1",
        "object": "response",
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Find the city."}]},
            {"type": "function_call", "name": "lookup", "call_id": "call_1", "arguments": '{"city":"Paris"}'},
        ],
        "usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
    }
    body = {"model": "client-model", "input": input_value}

    async def run() -> None:
        client, storage = replica_client(tmp_path, EchoHandler(completion))
        async with client:
            response = await client.post("/v1/responses", json=body, headers={"x-reef-scenario": SCENARIO})
            assert response.status == 200
            record_id = response.headers[RECORD_HEADER]

        store = storage.open(SCENARIO)
        try:
            assert store.records.trajectory(SCENARIO, record_id) == (record_id,)
            record = store.records.read(SCENARIO, record_id)
            assert record is not None
            assert record.payload == {**body, "artifact_id": "artifact-1", "response": completion}
        finally:
            store.close()

        trajectory = make_trajectory([record]).trajectory
        conversation, trained = trained_turns(trajectory)
        assert trained == [1, 2]
        assert conversation[0] == {"role": "user", "content": "Look up Paris"}
        assert conversation[1]["reasoning_content"] == "Find the city."
        (call,) = conversation[2]["tool_calls"]
        assert call["id"] == "call_1"
        assert call["function"] == {"name": "lookup", "arguments": {"city": "Paris"}}
        assert trajectory["steps"][2]["metrics"] == {"prompt_tokens": 12, "completion_tokens": 8}

    asyncio.run(run())


class ConfigRecordingHandler(EchoHandler):
    """Record, in call order, the serving config that each hook of a call gets: ``request_payload`` its argument, and
    ``inference`` or ``inference_stream`` the ``InferenceArtifact.serving_config`` of the call."""

    def __init__(self) -> None:
        super().__init__()
        self.configs: list[tuple[str, dict[str, JsonValue]]] = []

    def request_payload(
        self, payload: Mapping[str, Any], *, serving_config: Mapping[str, JsonValue]
    ) -> dict[str, Any]:
        self.configs.append(("request_payload", dict(serving_config)))
        return dict(payload)

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.configs.append(("inference", dict(artifact.serving_config)))
        return await super().inference(artifact, path, payload)

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        self.configs.append(("inference_stream", dict(artifact.serving_config)))
        return await super().inference_stream(artifact, path, payload)


SERVING_CONFIG = {"temperature": 0.6, "answer_check": "strict"}


def published_client(tmp_path: Path, handler: InferenceHandler) -> TestClient:
    """The inference routes of a scenario whose serving work published ``SERVING_CONFIG`` with its routes."""
    coordination = memory_coordination()
    table = coordination.served_models
    lease = coordination.control_lease.acquire("control-1").number
    coordination.serving_requests.request(SCENARIO, serve_payload("artifact-1"), control_lease_number=lease)
    item = coordination.work_queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
    served = ServedArtifact("artifact-1", "http://engine.invalid", "engine-model")
    coordination.serving_requests.complete_request(
        item,
        "worker",
        {ACTIVE: served, "artifact-1": served},
        owner=take_inference_owner(coordination.work_queue, "worker"),
        serving_config=SERVING_CONFIG,
        stop_delay_seconds=0,
    )
    storage = SQLiteScenarioStorage(tmp_path / "records")
    cache, engines = ServedModelsCache(table), FixedEngineClients(handler)
    rows = RowSelection(cache, StartupStatus(cache, coordination.serving_requests, engines))
    replica = InferenceReplica(rows, storage, engines)
    app = web.Application(middlewares=[translate_errors])
    add_inference_routes(app, replica)
    return TestClient(TestServer(app))


@pytest.mark.integration
@pytest.mark.parametrize("route", ["buffered", "stream", "attempt"])
def test_the_call_gets_the_serving_config_that_request_payload_received(tmp_path: Path, route: str) -> None:
    handler = ConfigRecordingHandler()
    body = {"model": "client-model", "messages": [{"role": "user", "content": "hi"}]}

    async def run() -> None:
        async with published_client(tmp_path, handler) as client:
            if route == "attempt":
                target = await (
                    await client.get(f"/reef/scenarios/{SCENARIO}/inference/target?model=artifact-1")
                ).json()
                response = await client.post(
                    f"/reef/scenarios/{SCENARIO}/artifacts/artifact-1/v1/chat/completions/attempt",
                    json=body,
                    headers={BINDING_HEADER: target["binding_id"], ATTEMPT_HEADER: "attempt-1"},
                )
            else:
                response = await post(client, {**body, "stream": True} if route == "stream" else body)
            assert response.status == 200, await response.text()
            await response.read()
        call = "inference_stream" if route == "stream" else "inference"
        assert handler.configs == [("request_payload", SERVING_CONFIG), (call, SERVING_CONFIG)]

    asyncio.run(run())


def resent_by_pi(content: list[dict[str, Any]]) -> dict[str, Any]:
    """The assistant message that pi 0.84.2 sends back for a reply (``allowEmptySignature`` false)."""
    blocks = []
    for block in content:
        if block["type"] == "thinking" and not (block.get("signature") or "").strip():
            block = {"type": "text", "text": block["thinking"]}
        blocks.append(block)
    return {"role": "assistant", "content": blocks}


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_pi_thinking_blocks_round_trip_as_reasoning_not_text(tmp_path: Path, stream: bool) -> None:
    """Three-turn regression for #3307: thinking blocks carry a non-empty signature so pi keeps them as thinking."""
    turns = 3
    engine = ChatBackend()

    async def run() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        body: dict[str, Any] = {
            "model": "active",
            "max_tokens": 100,
            "stream": stream,
            "messages": [{"role": "user", "content": "q1"}],
        }
        client, storage = replica_client(tmp_path, engine)
        async with client:
            for turn in range(1, turns + 1):
                reply = {"role": "assistant", "reasoning_content": f"<secret {turn}>", "content": f"answer {turn}"}
                engine.choice = {"index": 0, "finish_reason": "stop", "message": reply}
                deltas = [{"reasoning_content": reply["reasoning_content"]}, {"content": reply["content"]}]
                engine.frames = [*map(chat_chunk, deltas), chat_chunk({}, "stop"), b"data: [DONE]\n\n"]
                answer = await client.post("/v1/messages", json=body, headers={"x-reef-scenario": SCENARIO})
                raw = await answer.read()
                assert answer.status == 200, raw
                if stream:
                    fold = StreamFold()
                    for event in stream_events([raw]):
                        fold.add(event)
                    assert fold.response is not None
                    content = fold.response["content"]
                else:
                    content = json.loads(raw)["content"]
                thinking = [block for block in content if block["type"] == "thinking"]
                assert len(thinking) == 1 and (thinking[0].get("signature") or "").strip()
                body = copy.deepcopy(body)
                body["messages"] += [resent_by_pi(content), {"role": "user", "content": f"q{turn + 1}"}]
        store = storage.open(SCENARIO)
        try:
            records = [item for item in store.records.replay(SCENARIO) if item.request_type is RequestType.INFERENCE]
        finally:
            store.close()
        return content, engine.bodies[-1]["messages"], trained_turns(make_trajectory(records).trajectory)[0]

    content, served, trained = asyncio.run(run())
    assert content[0]["type"] == "thinking" and (content[0].get("signature") or "").strip()
    assert not any("<secret" in (message.get("content") or "") for message in served)
    assert [(m["role"], m["content"], m.get("reasoning_content")) for m in served] == [
        ("user", "q1", None),
        ("assistant", "answer 1", "<secret 1>"),
        ("user", "q2", None),
        ("assistant", "answer 2", "<secret 2>"),
        ("user", "q3", None),
    ]
    assert [(m["role"], m["content"], m.get("reasoning_content")) for m in trained] == [
        ("user", "q1", None),
        ("assistant", "answer 1", "<secret 1>"),
        ("user", "q2", None),
        ("assistant", "answer 2", "<secret 2>"),
        ("user", "q3", None),
        ("assistant", "answer 3", "<secret 3>"),
    ]
