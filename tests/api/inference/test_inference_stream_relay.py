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
from tempfile import TemporaryDirectory
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import frame_data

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
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.polling import WAIT_SECONDS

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
OPENROUTER_WIRE = OPENROUTER_SSE.encode()
FRAME_BOUNDARIES = tuple(
    match.end() for match in re.finditer(rb"\n\n", OPENROUTER_WIRE) if match.end() < len(OPENROUTER_WIRE)
)


def _frames(body: str) -> list[dict[str, Any]]:
    """The JSON payload of each SSE frame in the body, in order."""
    parsed: list[dict[str, Any]] = []
    for frame in body.split("\n\n"):
        for line in frame.split("\n"):
            if line.startswith("data: "):
                value = json.loads(line[len("data: ") :])
                assert isinstance(value, dict)
                parsed.append(value)
    return parsed


@given(st.text(max_size=100))
@example("hi")
@example("openrouter:web_search")
def test_frame_for_codex_leaves_every_other_frame_untouched(text: str) -> None:
    # Even the literal tool name in text or a malformed frame cannot trigger the rewrite.
    for payload in (
        {"type": "response.output_text.delta", "delta": text},
        {"type": "response.completed", "response": {"id": "r1"}},
        {"type": "response.output_item.done", "item": {**MESSAGE_ITEM, "id": text}},
    ):
        raw = _frame(payload).encode()
        assert frame_for_codex_from_payload(raw, parse_sse_payload(frame_data(raw))) == raw
    broken = b"data: {broken json openrouter:web_search}\n\n"
    assert frame_for_codex_from_payload(broken, parse_sse_payload(frame_data(broken))) == broken


class ScriptedStreamHandler(InferenceHandler):
    """Serve pre-split SSE chunks, optionally failing before the terminal or reporting a captured reply."""

    def __init__(
        self,
        wire: bytes = OPENROUTER_WIRE,
        cuts: tuple[int, ...] = FRAME_BOUNDARIES,
        *,
        failure: Exception | None = None,
        capture: dict[str, Any] | None = None,
    ) -> None:
        self.wire, self.cuts, self.failure, self.capture = wire, cuts, failure, capture
        self.closed = 0

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("the relay tests only stream")

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        async def chunks() -> AsyncIterator[bytes]:
            start = 0
            for stop in (*self.cuts, len(self.wire)):
                yield self.wire[start:stop]
                start = stop
            if self.failure is not None:
                raise self.failure

        async def close() -> None:
            self.closed += 1

        return InferenceStream(
            status=200,
            headers={"content-type": "text/event-stream"},
            chunks=chunks(),
            record_response=self.capture,
            close=close,
        )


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
    acquired = coordination.control_lease.acquire("control-1")
    assert acquired is not None
    number = acquired.number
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


def checked_record(storage: SQLiteScenarioStorage, receipt: str) -> Mapping[str, Any]:
    """Look up the wire receipt independently of replay order."""
    with closing(storage.open("reef-codex")) as store:
        item = store.records.read("reef-codex", receipt)
        assert item is not None
        return item.payload["response"]


def _post_codex_stream(client: TestClient, *, client_records: bool = False) -> Any:
    headers = {"x-reef-scenario": "reef-codex"}
    if client_records:
        headers["x-reef-client-records-cut"] = "1"
    return client.post(
        "/v1/responses",
        json={"stream": True, "model": "anthropic/claude", "input": []},
        headers=headers,
    )


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sets(st.integers(1, len(OPENROUTER_WIRE) - 1), max_size=24), st.text(max_size=30))
@example(set(), "")
@example({1}, "\u0085\u2028\u2029")
@example(set(FRAME_BOUNDARIES), "")
@example({OPENROUTER_WIRE.index(b"openrouter:") + 3, len(OPENROUTER_WIRE) - 1}, "")
def test_codex_changes_only_the_three_search_items_and_its_receipt_replays_the_exact_upstream_bytes(
    cuts: set[int], suffix: str
) -> None:
    original = OPENROUTER_SSE.replace("reef openrouter codex", "reef openrouter codex" + json.dumps(suffix)[1:-1])

    async def run(codex: bool) -> None:
        with (
            TemporaryDirectory() as folder,
            closing(memory_coordination()) as coordination,
            closing(SQLiteScenarioStorage(Path(folder) / "records")) as storage,
        ):
            handler = ScriptedStreamHandler(original.encode(), tuple(sorted(cuts)))
            rewrites = get_adapter("codex").stream_rewrites if codex else ()
            async with relay_client(coordination, storage, handler, stream_rewrites=rewrites) as client:
                response = await _post_codex_stream(client)
                assert response.status == 200
                received = _frames(await response.text())

            assert handler.closed == 1
            receipt = received[-1].pop("reef")["agent_record_id"]
            assert receipt
            expected = _frames(original)
            if codex:
                # The added item, finished item and terminal output are the only differences.
                expected[1]["item"]["type"] = "web_search_call"
                expected[3]["item"]["type"] = "web_search_call"
                expected[-1]["response"]["output"][0]["type"] = "web_search_call"
            assert received == expected
            (recorded,) = recorded_responses(storage)
            assert recorded["body"] == original and recorded["complete"]
            assert checked_record(storage, receipt) == recorded

    for codex in (False, True):
        asyncio.run(run(codex))


async def relay(
    stores: tuple[Coordination, SQLiteScenarioStorage],
    handler: InferenceHandler,
    *,
    client_records_cut: bool = False,
    stays_connected: bool = False,
) -> None:
    """Relay the stream of ``handler`` to a client that a test replaces through ``web.StreamResponse``."""
    coordination, storage = stores
    served = ServedArtifact("artifact-1", "http://engine.invalid", "test-model")
    cache, engines = ServedModelsCache(coordination.served_models), FixedEngineClients(handler)
    rows = RowSelection(cache, StartupStatus(cache, coordination.serving_requests, engines))
    replica = InferenceReplica(rows, storage, engines)
    request = make_mocked_request("POST", "/v1/responses", headers={"x-reef-scenario": "reef-codex"})
    assert request.transport is not None
    request.transport.is_closing.return_value = not stays_connected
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


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    failure=st.sampled_from([RuntimeError, ValueError, ConnectionResetError, asyncio.CancelledError]),
    preparing=st.booleans(),
)
@example(failure=RuntimeError, preparing=False)
@example(failure=ValueError, preparing=False)
@example(failure=ConnectionResetError, preparing=False)
@example(failure=asyncio.CancelledError, preparing=False)
def test_setup_failure_closes_once_and_next_request_can_write_a_complete_record(failure, preparing):
    handler = ScriptedStreamHandler()
    problem = failure("bad headers")

    class BrokenPrepare(web.StreamResponse):
        async def prepare(self, request):
            raise problem

    def refuse(**kwargs):
        raise problem

    async def run():
        with closing(memory_coordination()) as coordination, closing(SQLiteScenarioStorage()) as storage:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(web, "StreamResponse", BrokenPrepare if preparing else refuse)
                # A reset after obtaining a response belongs to the disconnected client.
                if preparing and failure is ConnectionResetError:
                    await relay((coordination, storage), handler)
                else:
                    with pytest.raises(failure) as raised:
                        await relay((coordination, storage), handler)
                    assert raised.value is problem
            (failed,) = recorded_responses(storage)
            assert handler.closed == 1 and failed["complete"] is False and not failed["body"]
            async with relay_client(coordination, storage, handler) as client:
                answer = await _post_codex_stream(client)
                receipt = _frames(await answer.text())[-1]["reef"]["agent_record_id"]
            original, recovered = recorded_responses(storage)
            assert handler.closed == 2 and original == failed
            assert checked_record(storage, receipt) == recovered
            assert recovered["complete"] and recovered["body"] == OPENROUTER_SSE

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(reset=st.booleans(), end=st.sampled_from(FRAME_BOUNDARIES), client_records=st.booleans())
@example(reset=False, end=FRAME_BOUNDARIES[0], client_records=True)
@example(reset=True, end=FRAME_BOUNDARIES[0], client_records=True)
def test_engine_failure_keeps_the_exact_failed_prefix_and_recovery_gets_its_own_receipt(reset, end, client_records):
    failure = ConnectionResetError("the engine reset") if reset else aiohttp.ClientPayloadError("the engine broke off")
    handler = ScriptedStreamHandler(OPENROUTER_WIRE[:end], (), failure=failure)

    async def run():
        with closing(memory_coordination()) as coordination, closing(SQLiteScenarioStorage()) as storage:
            async with relay_client(coordination, storage, handler) as client:
                response = await _post_codex_stream(client, client_records=client_records)
                with pytest.raises(aiohttp.ClientPayloadError):
                    await response.read()
                assert handler.closed == 1
                handler.wire, handler.failure = OPENROUTER_WIRE, None
                retry = await _post_codex_stream(client)
                receipt = _frames(await retry.text())[-1]["reef"]["agent_record_id"]
            failed, recovered = recorded_responses(storage)
            assert handler.closed == 2 and failed["complete"] is False
            assert failed["body"] == OPENROUTER_SSE[:end]
            if not reset:
                assert failed["error"] == "the engine broke off"
            assert recovered["complete"] and recovered["body"] == OPENROUTER_SSE
            assert checked_record(storage, receipt) == recovered

    asyncio.run(run())


ENGINE_ERROR_FRAME = b'event: error\ndata: {"type":"error","error":{"message":"engine down"}}\n\n'


@pytest.mark.property
@pytest.mark.parametrize("cut_by", ["reset", "cancel", "service stop"])
@settings(max_examples=6, deadline=None)
@given(
    reason=st.sampled_from(["cut", "error", "abort", "later", "receipt"]),
    client_records=st.booleans(),
    position=st.integers(0, len(FRAME_BOUNDARIES) - 1),
)
@example(reason="cut", client_records=False, position=0)
@example(reason="cut", client_records=True, position=0)
@example(reason="error", client_records=True, position=0)
@example(reason="abort", client_records=True, position=0)
@example(reason="later", client_records=True, position=0)
@example(reason="receipt", client_records=True, position=0)
def test_client_cut_ownership_depends_on_the_failure_seen_before_the_interrupted_write(
    cut_by, reason, client_records, position
):
    # A service that stops cancels the stream of a client that is still connected.
    cancel, stops = cut_by != "reset", cut_by == "service stop"
    # For "later" the failed write flushes frames before an engine error in that same provider chunk.
    prefix = OPENROUTER_WIRE[: FRAME_BOUNDARIES[position]]
    capture = {"choices": [{"index": 0, "finish_reason": "abort"}]} if reason == "abort" else None
    wire = {
        "cut": OPENROUTER_WIRE,
        "error": ENGINE_ERROR_FRAME,
        "later": prefix + ENGINE_ERROR_FRAME,
        "abort": prefix,
        "receipt": OPENROUTER_WIRE,
    }[reason]
    cuts = FRAME_BOUNDARIES if reason in ("cut", "receipt") else ()
    handler = ScriptedStreamHandler(wire, cuts, capture=capture)
    cut_at = {"cut": position, "receipt": len(FRAME_BOUNDARIES)}.get(reason, 0)
    writes = []

    class CutResponse(web.StreamResponse):
        async def prepare(self, request):
            return None

        async def write(self, data):
            writes.append(data)
            if len(writes) == cut_at + 1:
                raise asyncio.CancelledError() if cancel else ConnectionResetError("reset")

    with closing(memory_coordination()) as coordination, closing(SQLiteScenarioStorage()) as storage:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(web, "StreamResponse", CutResponse)
            with pytest.raises(asyncio.CancelledError) if cancel else nullcontext():
                asyncio.run(
                    relay((coordination, storage), handler, client_records_cut=client_records, stays_connected=stops)
                )
        assert handler.closed == 1 and len(writes) == cut_at + 1
        records = recorded_responses(storage)
        if reason == "receipt":
            (record,) = records
            assert record["complete"] and record["body"] == OPENROUTER_SSE
            receipt = _frames(writes[-1].decode())[0]["reef"]["agent_record_id"]
            assert checked_record(storage, receipt) == record
        elif client_records and not stops and reason in ("cut", "later"):
            assert not records
        elif capture:
            (record,) = records
            assert record["choices"] == capture["choices"]
        else:
            (record,) = records
            assert record["complete"] is False
            assert record["body"].encode() == (prefix if reason == "cut" else wire)


@pytest.mark.integration
@pytest.mark.parametrize(
    "failure",
    [ReefError("record refused"), ServiceUnavailableError("record store down")],
)
def test_recording_outage_aborts_each_started_response_and_recovery_returns_one_receipt(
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

    original = CallRecords.record_stream
    monkeypatch.setattr(CallRecords, "record_stream", fail_record)

    async def run() -> None:
        coordination, storage = relay_stores
        payload = json.dumps({"stream": True, "model": "anthropic/claude", "input": []}).encode()
        handler = ScriptedStreamHandler()
        async with relay_client(coordination, storage, handler) as client:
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
                async with asyncio.timeout(WAIT_SECONDS):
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

            async with asyncio.timeout(WAIT_SECONDS), _post_codex_stream(client) as answer:
                assert answer.status == 200
                with pytest.raises(aiohttp.ClientError):
                    await answer.read()
            assert calls == handler.closed == 2 and not recorded_responses(storage)
            monkeypatch.setattr(CallRecords, "record_stream", original)
            retry = await _post_codex_stream(client)
            receipt = _frames(await retry.text())[-1]["reef"]["agent_record_id"]
            (record,) = recorded_responses(storage)
            assert handler.closed == 3 and record["complete"] and record["body"] == OPENROUTER_SSE
            assert checked_record(storage, receipt) == record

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
