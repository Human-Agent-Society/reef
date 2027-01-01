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
import re
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import frame_data
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app

from reef.artifact.artifact import Artifact
from reef.core.errors import ServiceUnavailableError
from reef.core.http.wire import parse_request_headers
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.harness.adapters import get_adapter
from reef.inference.api.call_records import CallRecords
from reef.inference.api.row_selection import RowSelection
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.api.startup_status import StartupStatus
from reef.inference.api.streaming import frame_for_codex_from_payload
from reef.inference.chat_streaming import parse_sse_payload
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.types import InferenceArtifact, InferenceStream
from reef.protocol.base import ReefError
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
    coordination: Coordination,
    storage: SQLiteScenarioStorage,
    handler: InferenceHandler,
    *,
    stream_rewrites: tuple[str, ...] = (),
) -> TestClient:
    number = coordination.control_lease.acquire("control-1").number
    coordination.served_models.write(
        ScenarioModel("reef-codex", ACTIVE),
        ServedArtifact("artifact-1", "http://engine.invalid", "anthropic/claude"),
        control_lease_number=number,
    )
    app = build_inference_app(
        coordination, storage, FixedEngineClients(handler), tokens=None, stream_rewrites=stream_rewrites
    )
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
        client = relay_client(
            coordination, storage, ScriptedStreamHandler(), stream_rewrites=get_adapter("codex").stream_rewrites
        )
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
        client = relay_client(coordination, storage, ScriptedStreamHandler(), stream_rewrites=())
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


async def relay(
    stores: tuple[Coordination, SQLiteScenarioStorage], handler: InferenceHandler, *, client_records_cut: bool = False
) -> None:
    """Relay the stream of ``handler`` to a client that a test replaces through ``web.StreamResponse``."""
    coordination, storage = stores
    served = ServedArtifact("artifact-1", "http://engine.invalid", "test-model")
    cache, engines = ServedModelsCache(coordination.served_models), FixedEngineClients(handler)
    rows = RowSelection(cache, StartupStatus(cache, coordination.serving_requests, engines))
    replica = InferenceReplica(rows, storage, engines)
    request = make_mocked_request("POST", "/v1/responses", headers={"x-reef-scenario": "reef-codex"})
    await replica.streams.relay_stream(
        request,
        request.path,
        parse_request_headers(request.headers, RequestType.INFERENCE),
        replica.model_call(served, request.path, {}, {}),
        served,
        record=True,
        serving_config={},
        client_records_cut=client_records_cut,
    )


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
        handler = ScriptedStreamHandler()
        stream = await handler.inference_stream(InferenceArtifact("artifact-1"), "/v1/responses", {})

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
            await relay(relay_stores, handler)
        assert raised.value is failure
        assert close_count == 1
        [recorded] = recorded_responses(relay_stores[1])
        assert recorded["complete"] is False

    asyncio.run(run())


class FailingStreamHandler(ScriptedStreamHandler):
    """An engine handler whose stream breaks with ``failure`` after its first frame."""

    def __init__(self, failure: Exception) -> None:
        self.failure = failure

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            yield OPENROUTER_SSE.split("\n\n")[0].encode() + b"\n\n"
            raise self.failure

        return InferenceStream(status=200, headers={"content-type": "text/event-stream"}, chunks=chunks())


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure", [aiohttp.ClientPayloadError("the engine broke off"), ConnectionResetError("the engine reset")]
)
def test_a_client_that_records_its_cuts_still_gets_the_record_of_an_engine_failure(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage], failure: Exception
) -> None:
    async def run() -> None:
        coordination, storage = relay_stores
        async with relay_client(coordination, storage, FailingStreamHandler(failure)) as client:
            response = await client.post(
                "/v1/responses",
                json={"stream": True, "model": "anthropic/claude", "input": []},
                headers={"x-reef-scenario": "reef-codex", "x-reef-client-records-cut": "1"},
            )
            with pytest.raises(aiohttp.ClientPayloadError):
                await response.read()

        [recorded] = recorded_responses(storage)
        assert recorded["complete"] is False
        if isinstance(failure, aiohttp.ClientPayloadError):
            assert recorded["error"] == "the engine broke off"

    asyncio.run(run())


class EndedStreamHandler(ScriptedStreamHandler):
    """An engine handler whose stream sends ``frame`` and whose capture reports ``record_response``."""

    def __init__(self, frame: bytes, record_response: dict[str, Any] | None = None) -> None:
        self.frame, self.record_response = frame, record_response

    async def inference_stream(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            yield self.frame

        return InferenceStream(
            status=200,
            headers={"content-type": "text/event-stream"},
            chunks=chunks(),
            record_response=self.record_response,
        )


ENGINE_ERROR_FRAME = b'event: error\ndata: {"type":"error","error":{"message":"engine down"}}\n\n'
ENGINE_ERROR = EndedStreamHandler(ENGINE_ERROR_FRAME)
#: One chunk with a frame of the answer and then the engine's error.
ENGINE_ERROR_AFTER_A_FRAME = EndedStreamHandler(
    OPENROUTER_SSE.split("\n\n")[0].encode() + b"\n\n" + ENGINE_ERROR_FRAME
)
CAPTURED_ABORT = EndedStreamHandler(
    OPENROUTER_SSE.split("\n\n")[0].encode() + b"\n\n", {"choices": [{"index": 0, "finish_reason": "abort"}]}
)


@pytest.mark.unit
@pytest.mark.parametrize("cut", [ConnectionResetError("reset"), asyncio.CancelledError()])
@pytest.mark.parametrize(
    ("handler", "client_records_cut", "recorded"),
    [
        (ScriptedStreamHandler(), False, {"complete": False}),
        (ScriptedStreamHandler(), True, None),
        # The engine had already failed or aborted at the cut, so the client's cut is not the end of the call.
        (ENGINE_ERROR, True, {"complete": False}),
        (CAPTURED_ABORT, True, {"choices": [{"index": 0, "finish_reason": "abort"}]}),
        # The cut is at the frame before the engine's error, so the relay has not read the error: the cut ends the call.
        (ENGINE_ERROR_AFTER_A_FRAME, True, None),
    ],
    ids=["reef-records", "client-records", "engine-error", "captured-abort", "engine-error-after-the-cut"],
)
def test_a_stream_that_the_client_cuts_is_recorded_unless_the_client_records_it(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage],
    monkeypatch: pytest.MonkeyPatch,
    cut: BaseException,
    handler: InferenceHandler,
    client_records_cut: bool,
    recorded: dict[str, Any] | None,
) -> None:
    class CutResponse(web.StreamResponse):
        async def prepare(self, request: web.BaseRequest) -> None:
            return None

        async def write(self, data: bytes) -> None:
            raise cut

    monkeypatch.setattr(web, "StreamResponse", CutResponse)
    cancelled = isinstance(cut, asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError) if cancelled else nullcontext():
        asyncio.run(relay(relay_stores, handler, client_records_cut=client_records_cut))
    records = recorded_responses(relay_stores[1])
    if recorded is None:
        assert records == []
    else:
        [record] = records
        assert {name: record[name] for name in recorded} == recorded


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure",
    [ReefError("record refused"), ServiceUnavailableError("record store down")],
)
def test_stream_relay_aborts_without_second_response_when_record_stream_raises(
    relay_stores: tuple[Coordination, SQLiteScenarioStorage],
    monkeypatch: pytest.MonkeyPatch,
    failure: ReefError,
) -> None:
    """A ``ReefError`` from ``record_stream`` after headers are sent aborts instead of writing a second response."""
    calls = 0

    def fail_record(self: CallRecords, *args: object, **kwargs: object) -> str:
        nonlocal calls
        calls += 1
        raise failure

    monkeypatch.setattr(CallRecords, "record_stream", fail_record)

    async def run() -> None:
        coordination, storage = relay_stores
        payload = json.dumps({"stream": True, "model": "anthropic/claude", "input": []}).encode()
        async with relay_client(coordination, storage, ScriptedStreamHandler()) as client:
            assert client.port is not None
            reader, writer = await asyncio.open_connection("127.0.0.1", client.port)
            raw = bytearray()
            try:
                writer.write(
                    b"POST /v1/responses HTTP/1.1\r\n"
                    b"Host: reef\r\n"
                    b"x-reef-scenario: reef-codex\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                    + payload
                )
                await writer.drain()
                async with asyncio.timeout(5):
                    try:
                        while data := await reader.read(65536):
                            raw.extend(data)
                    except ConnectionResetError:
                        pass
            finally:
                writer.close()
                await writer.wait_closed()
            assert re.findall(rb"HTTP/1\.[01] \d{3}", raw) == [b"HTTP/1.1 200"], bytes(raw)
            assert b"response.created" in raw
            assert b"response.completed" not in raw and b'"reef"' not in raw
            assert calls == 1

            async with asyncio.timeout(5), _post_codex_stream(client) as answer:
                assert answer.status == 200
                with pytest.raises(aiohttp.ClientError):
                    await answer.read()
            assert calls == 2

    asyncio.run(run())


@settings(deadline=None)
@given(st.booleans())
@example(False)
@example(True)
def test_completed_stream_retries_the_same_record_even_if_the_first_commit_lost_its_reply(committed):
    attempts = []

    async def run():
        with closing(memory_coordination()) as coordination, closing(SQLiteScenarioStorage()) as storage:
            original = storage.append_record

            def fail_once(item):
                attempts.append(item)
                if len(attempts) == 1:
                    if committed:
                        original(item)
                    raise OSError("store unavailable")
                return original(item)

            storage.append_record = fail_once
            async with (
                relay_client(coordination, storage, ScriptedStreamHandler()) as client,
                _post_codex_stream(client) as response,
            ):
                assert "response.completed" in await response.text()
            [recorded] = recorded_responses(storage)
            assert recorded["body"] == OPENROUTER_SSE and recorded["complete"]

    asyncio.run(run())
    assert len(attempts) == 2 and attempts[0] == attempts[1]
