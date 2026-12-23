"""The inference stream relay: what a Codex client reads when OpenRouter searches the web.

OpenRouter streams its web search server tool as an output item of type
``openrouter:web_search``; Codex only parses ``web_search_call`` and drops an
item of an unknown type, so the search never reaches the TUI, the session
rollout, or the next turn's replay. These tests pin the relay's contract: a
codex-bound Responses stream carries ``web_search_call`` items on the three
event points Codex reads, any other deployment's stream passes through
untouched, and Reef's own record keeps the raw upstream item.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from reef_client.provider_protocol import frame_data
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app

from reef.artifact.artifact import Artifact
from reef.core.http.wire import parse_request_headers
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.api.streaming import frame_for_codex_from_payload, parse_sse_payload
from reef.inference.contracts import FixedEngineClients, InferenceArtifact, InferenceHandler, InferenceStream
from reef.protocol.records import RequestType
from reef.storage.coordination.store import Coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

#: One OpenRouter web search item, in the shape the OpenRouter SDK documents:
#: the action already matches OpenAI's ``web_search_call.action``.
WEB_SEARCH_ITEM = {
    "id": "ws_1",
    "type": "openrouter:web_search",
    "status": "completed",
    "action": {
        "type": "search",
        "query": "reef openrouter codex",
        "sources": [{"type": "url", "url": "https://example.com/source"}],
    },
}

MESSAGE_ITEM = {
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "The answer is 7."}],
}


def _frame(payload: dict[str, Any]) -> str:
    """One SSE frame for the payload, in the shape OpenRouter sends."""
    return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n"


#: One Responses turn that searches the web once and then answers.
OPENROUTER_SSE = "".join(
    _frame(payload)
    for payload in (
        {"type": "response.created", "response": {"id": "resp_1"}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**WEB_SEARCH_ITEM, "status": "in_progress", "action": None},
        },
        {"type": "response.output_text.delta", "delta": "The answer"},
        {"type": "response.output_item.done", "output_index": 0, "item": WEB_SEARCH_ITEM},
        {"type": "response.output_item.done", "output_index": 1, "item": MESSAGE_ITEM},
        {
            "type": "response.completed",
            "response": {"id": "resp_1", "output": [WEB_SEARCH_ITEM, MESSAGE_ITEM]},
        },
    )
)


def _frames(body: str) -> list[dict[str, Any]]:
    """The JSON payload of each SSE frame in the body, in order."""
    parsed: list[dict[str, Any]] = []
    for frame in body.split("\n\n"):
        for line in frame.splitlines():
            if line.startswith("data: "):
                value = json.loads(line[len("data: ") :])
                assert isinstance(value, dict)
                parsed.append(value)
    return parsed


def test_frame_for_codex_renames_the_search_item_on_all_three_event_points() -> None:
    def rewrite(raw: bytes) -> bytes:
        return frame_for_codex_from_payload(raw, parse_sse_payload(frame_data(raw)))

    added = rewrite(
        _frame({"type": "response.output_item.added", "output_index": 0, "item": WEB_SEARCH_ITEM}).encode()
    )
    done = rewrite(_frame({"type": "response.output_item.done", "output_index": 0, "item": WEB_SEARCH_ITEM}).encode())
    completed = rewrite(
        _frame(
            {"type": "response.completed", "response": {"id": "resp_1", "output": [WEB_SEARCH_ITEM, MESSAGE_ITEM]}}
        ).encode()
    )

    # Only the item type changes; the action, the id, and the status pass through.
    added_payload = json.loads(added.decode("utf-8").split("data: ", 1)[1])
    assert added_payload["item"] == {**WEB_SEARCH_ITEM, "type": "web_search_call"}
    assert json.loads(done.decode("utf-8").split("data: ", 1)[1])["item"] == {
        **WEB_SEARCH_ITEM,
        "type": "web_search_call",
    }
    completed_payload = json.loads(completed.decode("utf-8").split("data: ", 1)[1])
    assert completed_payload["response"]["output"] == [{**WEB_SEARCH_ITEM, "type": "web_search_call"}, MESSAGE_ITEM]

    # The event name and the frame's shape survive, so receipts keep working.
    for frame in (added, done, completed):
        text = frame.decode("utf-8")
        assert "openrouter:web_search" not in text
        assert text.count("data: ") == 1
        assert text.endswith("\n\n")
        assert text.startswith("event: ")


def test_frame_for_codex_leaves_every_other_frame_untouched() -> None:
    def rewrite(raw: bytes) -> bytes:
        return frame_for_codex_from_payload(raw, parse_sse_payload(frame_data(raw)))

    delta = b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
    terminal = b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1"}}\n\n'
    message = b'data: {"type":"response.output_item.done","item":{"type":"message","content":[]}}\n\n'
    broken = b"data: {broken json openrouter:web_search}\n\n"
    assert rewrite(delta) == delta
    assert rewrite(terminal) == terminal
    assert rewrite(message) == message
    assert rewrite(broken) == broken


class ScriptedStreamHandler(InferenceHandler):
    """An engine handler that answers every stream with ``OPENROUTER_SSE``."""

    async def inference(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("the relay tests only stream")

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            for frame in OPENROUTER_SSE.split("\n\n"):
                if frame:
                    yield f"{frame}\n\n".encode()

        return InferenceStream(status=200, headers={"content-type": "text/event-stream"}, chunks=chunks())


@pytest.fixture
def relay_stores(tmp_path: Path) -> Iterator[tuple[Coordination, SQLiteScenarioStorage]]:
    with (
        closing(memory_coordination()) as coordination,
        closing(SQLiteScenarioStorage(tmp_path / "records")) as storage,
    ):
        yield coordination, storage


def relay_client(
    coordination: Coordination, storage: SQLiteScenarioStorage, handler: InferenceHandler, *, for_codex: bool = False
) -> TestClient:
    number = coordination.control_lease.acquire("control-1").number
    coordination.served_models.write(
        ScenarioModel("reef-codex", ACTIVE),
        ServedArtifact("artifact-1", "http://engine.invalid", "anthropic/claude"),
        control_lease_number=number,
    )
    app = build_inference_app(coordination, storage, FixedEngineClients(handler), tokens=None, for_codex=for_codex)
    return TestClient(TestServer(app))


def recorded_responses(storage: SQLiteScenarioStorage) -> list[Mapping[str, Any]]:
    store = storage.open("reef-codex")
    try:
        return [
            item.payload["response"]
            for item in store.records.replay("reef-codex")
            if item.request_type is RequestType.INFERENCE
        ]
    finally:
        store.close()


def _post_codex_stream(client: TestClient) -> Any:
    return client.post(
        "/v1/responses",
        json={"stream": True, "model": "anthropic/claude", "input": []},
        headers={"x-reef-scenario": "reef-codex"},
    )


@pytest.mark.unit
def test_codex_deployment_reads_web_search_call_and_reef_keeps_the_raw_item(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage]
) -> None:
    async def run() -> None:
        coordination, storage = relay_stores
        client = relay_client(coordination, storage, ScriptedStreamHandler(), for_codex=True)
        async with client:
            response = await _post_codex_stream(client)
            assert response.status == 200
            body = await response.text()

        payloads = _frames(body)
        # No frame of the client stream still names OpenRouter's item type.
        assert "openrouter:web_search" not in body
        # The search item reads as web_search_call on each of the three event points Codex reads.
        added = [payload["item"] for payload in payloads if payload.get("type") == "response.output_item.added"]
        done = [payload["item"] for payload in payloads if payload.get("type") == "response.output_item.done"]
        assert [item["type"] for item in added + done] == ["web_search_call", "web_search_call", "message"]
        assert done[0] == {**WEB_SEARCH_ITEM, "type": "web_search_call"}
        completed = next(payload for payload in payloads if payload.get("type") == "response.completed")
        assert completed["response"]["output"][0] == {**WEB_SEARCH_ITEM, "type": "web_search_call"}
        # The receipt rides the terminal event as before.
        assert completed["reef"]["agent_record_id"]

        # Reef's own record keeps the raw upstream item, never the rewrite.
        (recorded,) = recorded_responses(storage)
        assert "openrouter:web_search" in recorded["body"]
        assert "web_search_call" not in recorded["body"]

    asyncio.run(run())


@pytest.mark.unit
def test_non_codex_deployment_reads_the_raw_item(relay_stores: tuple[Coordination, SQLiteScenarioStorage]) -> None:
    async def run() -> None:
        coordination, storage = relay_stores
        client = relay_client(coordination, storage, ScriptedStreamHandler(), for_codex=False)
        async with client:
            response = await _post_codex_stream(client)
            assert response.status == 200
            body = await response.text()

        assert "web_search_call" not in body
        completed = next(payload for payload in _frames(body) if payload.get("type") == "response.completed")
        assert completed["response"]["output"][0] == WEB_SEARCH_ITEM
        # The receipt rides the terminal event here too.
        assert completed["reef"]["agent_record_id"]
        # Reef's record and the client both see the raw stream.
        (recorded,) = recorded_responses(storage)
        assert "openrouter:web_search" in recorded["body"]

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("bad headers"),
        # The relay ends a started stream on a ValueError; before the response starts, it must raise it.
        ValueError("bad header value"),
        ConnectionResetError("reset"),
        asyncio.CancelledError(),
    ],
)
def test_stream_setup_failure_closes_the_provider_and_records_once(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage], monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    async def run() -> None:
        coordination, storage = relay_stores
        handler = ScriptedStreamHandler()
        served = ServedArtifact("artifact-1", "http://engine.invalid", "test-model")
        replica = InferenceReplica(
            ServedModelsCache(coordination.served_models),
            coordination.serving_requests,
            storage,
            FixedEngineClients(handler),
        )
        request = make_mocked_request("POST", "/v1/responses", headers={"x-reef-scenario": "reef-codex"})
        parsed = parse_request_headers(request.headers, RequestType.INFERENCE)
        stream = await handler.inference_stream(InferenceArtifact(served.artifact_id), request.path, {})

        async def open_stream(*args: object) -> InferenceStream:
            return stream

        def fail_response(**kwargs: object) -> web.StreamResponse:
            raise failure

        close_count = 0

        async def close() -> None:
            nonlocal close_count
            close_count += 1

        monkeypatch.setattr(handler, "inference_stream", open_stream)
        monkeypatch.setattr(stream, "close", close)
        monkeypatch.setattr(web, "StreamResponse", fail_response)
        with pytest.raises(type(failure)) as raised:
            await replica.relay_stream(
                request,
                request.path,
                parsed,
                replica.model_call(served, request.path, {}, {}),
                served,
                record=True,
                serving_config={},
            )
        assert raised.value is failure
        assert close_count == 1
        [recorded] = recorded_responses(storage)
        assert recorded["complete"] is False

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("cut", [ConnectionResetError("reset"), asyncio.CancelledError()])
@pytest.mark.parametrize("client_records_cut", [False, True])
def test_a_stream_that_the_client_cuts_is_recorded_unless_the_client_records_it(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage],
    monkeypatch: pytest.MonkeyPatch,
    cut: BaseException,
    client_records_cut: bool,
) -> None:
    class CutResponse(web.StreamResponse):
        async def prepare(self, request: web.BaseRequest) -> None:
            return None

        async def write(self, data: bytes) -> None:
            raise cut

    async def run() -> None:
        coordination, storage = relay_stores
        served = ServedArtifact("artifact-1", "http://engine.invalid", "test-model")
        replica = InferenceReplica(
            ServedModelsCache(coordination.served_models),
            coordination.serving_requests,
            storage,
            FixedEngineClients(ScriptedStreamHandler()),
        )
        request = make_mocked_request("POST", "/v1/responses", headers={"x-reef-scenario": "reef-codex"})
        parsed = parse_request_headers(request.headers, RequestType.INFERENCE)
        monkeypatch.setattr(web, "StreamResponse", CutResponse)
        if isinstance(cut, asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await replica.relay_stream(
                    request,
                    request.path,
                    parsed,
                    replica.model_call(served, request.path, {}, {}),
                    served,
                    record=True,
                    serving_config={},
                    client_records_cut=client_records_cut,
                )
        else:
            await replica.relay_stream(
                request,
                request.path,
                parsed,
                replica.model_call(served, request.path, {}, {}),
                served,
                record=True,
                serving_config={},
                client_records_cut=client_records_cut,
            )
        recorded = recorded_responses(storage)
        if client_records_cut:
            assert recorded == []
        else:
            [incomplete] = recorded
            assert incomplete["complete"] is False

    asyncio.run(run())


class FailingStreamHandler(ScriptedStreamHandler):
    """An engine handler whose stream breaks after its first frame."""

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            yield OPENROUTER_SSE.split("\n\n")[0].encode() + b"\n\n"
            raise aiohttp.ClientPayloadError("the engine broke off")

        return InferenceStream(status=200, headers={"content-type": "text/event-stream"}, chunks=chunks())


@pytest.mark.unit
def test_a_client_that_records_its_cuts_still_gets_the_record_of_an_engine_failure(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage]
) -> None:
    async def run() -> None:
        coordination, storage = relay_stores
        async with relay_client(coordination, storage, FailingStreamHandler()) as client:
            response = await client.post(
                "/v1/responses",
                json={"stream": True, "model": "anthropic/claude", "input": []},
                headers={"x-reef-scenario": "reef-codex", "x-reef-client-records-cut": "1"},
            )
            with pytest.raises(aiohttp.ClientPayloadError):
                await response.read()

        [recorded] = recorded_responses(storage)
        assert recorded["complete"] is False
        assert recorded["error"] == "the engine broke off"

    asyncio.run(run())


class ResetStreamHandler(ScriptedStreamHandler):
    """An engine handler whose stream resets after its first frame."""

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            yield OPENROUTER_SSE.split("\n\n")[0].encode() + b"\n\n"
            raise ConnectionResetError("the engine reset")

        return InferenceStream(status=200, headers={"content-type": "text/event-stream"}, chunks=chunks())


class EngineErrorStreamHandler(ScriptedStreamHandler):
    """An engine handler whose stream reports an error event."""

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            yield b'event: error\ndata: {"type":"error","error":{"message":"engine down"}}\n\n'

        return InferenceStream(status=200, headers={"content-type": "text/event-stream"}, chunks=chunks())


@pytest.mark.unit
def test_an_engine_reset_is_no_client_cut(relay_stores: tuple[Coordination, SQLiteScenarioStorage]) -> None:
    async def run() -> None:
        coordination, storage = relay_stores
        async with relay_client(coordination, storage, ResetStreamHandler()) as client:
            response = await client.post(
                "/v1/responses",
                json={"stream": True, "model": "anthropic/claude", "input": []},
                headers={"x-reef-scenario": "reef-codex", "x-reef-client-records-cut": "1"},
            )
            with pytest.raises(aiohttp.ClientPayloadError):
                await response.read()

        [recorded] = recorded_responses(storage)
        assert recorded["complete"] is False

    asyncio.run(run())


@pytest.mark.unit
def test_a_client_cut_after_an_engine_error_keeps_the_record(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage], monkeypatch: pytest.MonkeyPatch
) -> None:
    class CutAfterFirstWrite(web.StreamResponse):
        async def prepare(self, request: web.BaseRequest) -> None:
            return None

        async def write(self, data: bytes) -> None:
            raise ConnectionResetError("reset")

    async def run() -> None:
        coordination, storage = relay_stores
        served = ServedArtifact("artifact-1", "http://engine.invalid", "test-model")
        replica = InferenceReplica(
            ServedModelsCache(coordination.served_models),
            coordination.serving_requests,
            storage,
            FixedEngineClients(EngineErrorStreamHandler()),
        )
        request = make_mocked_request("POST", "/v1/responses", headers={"x-reef-scenario": "reef-codex"})
        parsed = parse_request_headers(request.headers, RequestType.INFERENCE)
        monkeypatch.setattr(web, "StreamResponse", CutAfterFirstWrite)
        await replica.relay_stream(
            request,
            request.path,
            parsed,
            replica.model_call(served, request.path, {}, {}),
            served,
            record=True,
            serving_config={},
            client_records_cut=True,
        )
        [recorded] = recorded_responses(storage)
        assert recorded["complete"] is False

    asyncio.run(run())


class CapturedAbortStreamHandler(ScriptedStreamHandler):
    """An engine handler whose capture reports an abort before its stream ends."""

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            yield OPENROUTER_SSE.split("\n\n")[0].encode() + b"\n\n"

        return InferenceStream(
            status=200,
            headers={"content-type": "text/event-stream"},
            chunks=chunks(),
            record_response={"choices": [{"index": 0, "finish_reason": "abort"}]},
        )


@pytest.mark.unit
def test_a_client_cut_after_a_captured_abort_keeps_the_record(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage], monkeypatch: pytest.MonkeyPatch
) -> None:
    class CutResponse(web.StreamResponse):
        async def prepare(self, request: web.BaseRequest) -> None:
            return None

        async def write(self, data: bytes) -> None:
            raise ConnectionResetError("reset")

    async def run() -> None:
        coordination, storage = relay_stores
        served = ServedArtifact("artifact-1", "http://engine.invalid", "test-model")
        replica = InferenceReplica(
            ServedModelsCache(coordination.served_models),
            coordination.serving_requests,
            storage,
            FixedEngineClients(CapturedAbortStreamHandler()),
        )
        request = make_mocked_request("POST", "/v1/responses", headers={"x-reef-scenario": "reef-codex"})
        parsed = parse_request_headers(request.headers, RequestType.INFERENCE)
        monkeypatch.setattr(web, "StreamResponse", CutResponse)
        await replica.relay_stream(
            request,
            request.path,
            parsed,
            replica.model_call(served, request.path, {}, {}),
            served,
            record=True,
            serving_config={},
            client_records_cut=True,
        )
        [recorded] = recorded_responses(storage)
        assert recorded["choices"][0]["finish_reason"] == "abort"

    asyncio.run(run())
