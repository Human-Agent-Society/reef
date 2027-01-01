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
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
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
from reef.protocol.records import AgentRecord, RequestType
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


def recorded_inferences(storage: SQLiteScenarioStorage) -> list[AgentRecord]:
    store = storage.open(SCENARIO)
    try:
        return [item for item in store.records.replay(SCENARIO) if item.request_type is RequestType.INFERENCE]
    finally:
        store.close()


def streamed_reply(content: bytes) -> tuple[dict[str, Any], str | None]:
    fold = StreamFold()
    for event in stream_events([content]):
        fold.add(event)
    assert fold.response is not None
    return fold.response, fold.agent_record_id


def post(client: TestClient, body: dict[str, Any]) -> Any:
    return client.post("/v1/chat/completions", json=body, headers={"x-reef-scenario": SCENARIO})


@pytest.mark.unit
@pytest.mark.parametrize("stream", [False, True])
def test_the_engine_receives_and_the_record_holds_the_body_that_the_handler_gives(
    tmp_path: Path, stream: bool
) -> None:
    handler = FixedSamplingHandler()
    body = {"model": "client-model", "messages": [{"role": "user", "content": "hi"}], "temperature": 1.0}
    if stream:
        body["stream"] = True

    async def run() -> None:
        client, storage = replica_client(tmp_path, handler)
        async with client:
            refused = await post(client, {**body, "messages": [], "reasoning_effort": "high"})
            assert refused.status == 400 and "reasoning_effort 'high' is not served" in await refused.text()
            assert not handler.received and not recorded_inferences(storage)

            response = await post(client, body)
            assert response.status == 200
            if stream:
                reply, receipt = streamed_reply(await response.read())
                assert reply["choices"][0]["message"] == COMPLETION["choices"][0]["message"]
            else:
                assert await response.json() == COMPLETION
                receipt = response.headers[RECORD_HEADER]

        assert handler.received == [{**body, "temperature": 0.6, "model": "engine-model"}]
        (record,) = recorded_inferences(storage)
        assert record.agent_record_id == receipt
        stored = {k: v for k, v in record.payload.items() if k != "response"}
        assert stored == {**body, "temperature": 0.6, "artifact_id": "artifact-1"}

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("input_value", ["Look up Paris", [{"role": "user", "content": "Look up Paris"}]])
@settings(max_examples=6, deadline=None)
@given(
    st.dictionaries(
        st.text("abc", min_size=1, max_size=4),
        st.one_of(st.text(max_size=24), st.integers(-10, 10), st.booleans()),
        max_size=4,
    ),
    st.integers(1, 4096),
    st.integers(1, 1024),
)
@example({"city": "Paris"}, 12, 8)
@example({"city": "Montréal", "aliases": ['a "quote"', "two\nlines"]}, 5, 13)
def test_a_recorded_responses_tool_call_trains(
    input_value: str | list[dict[str, str]], arguments: dict[str, Any], prompt: int, generated: int
) -> None:
    completion = {
        "id": "resp_1",
        "object": "response",
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Find the city."}]},
            {
                "type": "function_call",
                "name": "lookup",
                "call_id": "call_1",
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        ],
        "usage": {"input_tokens": prompt, "output_tokens": generated, "total_tokens": prompt + generated},
    }
    body = {"model": "client-model", "input": input_value}

    async def run(tmp_path: Path) -> None:
        client, storage = replica_client(tmp_path, EchoHandler(completion))
        async with client:
            response = await client.post("/v1/responses", json=body, headers={"x-reef-scenario": SCENARIO})
            assert response.status == 200
            assert await response.json() == completion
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
        assert trained == [1]
        assert conversation[0] == {"role": "user", "content": "Look up Paris"}
        assert conversation[1]["reasoning_content"] == "Find the city."
        (call,) = conversation[1]["tool_calls"]
        assert call["id"] == "call_1"
        assert call["function"] == {"name": "lookup", "arguments": arguments}
        assert trajectory["steps"][1]["metrics"] == {"prompt_tokens": prompt, "completion_tokens": generated}

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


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


@pytest.mark.unit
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
                path = f"/reef/scenarios/{SCENARIO}/artifacts/artifact-1/v1/chat/completions/attempt"
                stale = await client.post(path, json=body, headers={BINDING_HEADER: "0" * 64, ATTEMPT_HEADER: "stale"})
                assert stale.status == 409 and not handler.configs and not handler.received
                response = await client.post(
                    path,
                    json=body,
                    headers={BINDING_HEADER: target["binding_id"], ATTEMPT_HEADER: "attempt-1"},
                )
            else:
                response = await post(client, {**body, "stream": True} if route == "stream" else body)
            assert response.status == 200, await response.text()
            await response.read()
        call = "inference_stream" if route == "stream" else "inference"
        assert handler.configs == [("request_payload", SERVING_CONFIG), (call, SERVING_CONFIG)]
        (received,) = handler.received
        assert received["model"] == "engine-model" and received["messages"] == body["messages"]

    asyncio.run(run())


def resent_by_pi(content: list[dict[str, Any]]) -> dict[str, Any]:
    """The assistant message that pi 0.84.2 sends back for a reply (``allowEmptySignature`` false)."""
    blocks = []
    for block in content:
        if block["type"] == "thinking" and not (block.get("signature") or "").strip():
            block = {"type": "text", "text": block["thinking"]}
        blocks.append(block)
    return {"role": "assistant", "content": blocks}


@pytest.mark.unit
@pytest.mark.parametrize("stream", [False, True])
def test_pi_thinking_blocks_round_trip_as_reasoning_not_text(tmp_path: Path, stream: bool) -> None:
    """Three-turn regression for #3307: thinking blocks carry a non-empty signature so pi keeps them as thinking."""
    engine = ChatBackend()
    expected = [
        message
        for turn in range(1, 4)
        for message in [("user", f"q{turn}", None), ("assistant", f"answer {turn}", f"<secret {turn}>")]
    ]

    def transcript(messages: list[dict[str, Any]]) -> list[tuple[str, str, str | None]]:
        return [(m["role"], m["content"], m.get("reasoning_content")) for m in messages]

    async def run() -> None:
        body: dict[str, Any] = {
            "model": "active",
            "max_tokens": 100,
            "stream": stream,
            "messages": [{"role": "user", "content": "q1"}],
        }
        client, storage = replica_client(tmp_path, engine)
        async with client:
            receipts = []
            for turn in range(1, 4):
                reply = {"role": "assistant", "reasoning_content": f"<secret {turn}>", "content": f"answer {turn}"}
                engine.choice = {"index": 0, "finish_reason": "stop", "message": reply}
                deltas = [{"reasoning_content": reply["reasoning_content"]}, {"content": reply["content"]}]
                engine.frames = [*map(chat_chunk, deltas), chat_chunk({}, "stop"), b"data: [DONE]\n\n"]
                answer = await client.post("/v1/messages", json=body, headers={"x-reef-scenario": SCENARIO})
                raw = await answer.read()
                assert answer.status == 200, raw
                assert transcript(engine.bodies[-1]["messages"]) == expected[: 2 * turn - 1]
                if stream:
                    reply, receipt = streamed_reply(raw)
                    receipts.append(receipt)
                    content = reply["content"]
                else:
                    receipts.append(answer.headers[RECORD_HEADER])
                    content = json.loads(raw)["content"]
                thinking = [block for block in content if block["type"] == "thinking"]
                assert len(thinking) == 1 and (thinking[0].get("signature") or "").strip()
                body = copy.deepcopy(body)
                body["messages"] += [resent_by_pi(content), {"role": "user", "content": f"q{turn + 1}"}]
        records = recorded_inferences(storage)
        assert [record.agent_record_id for record in records] == receipts
        assert len(set(receipts)) == 3
        assert content[0]["type"] == "thinking"
        trained, _ = trained_turns(make_trajectory(records).trajectory)
        assert transcript(trained) == expected

    asyncio.run(run())
