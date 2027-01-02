"""Routed inference preserves provider requests, attempt identities, and receipts.

Clients call Reef directly. The router is ``routing_fakes.FakeSemanticRouter``,
a fake routing preview listener on loopback, not the Semantic Router. The
providers are local aiohttp apps.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from aiohttp import ClientConnectionError, ClientPayloadError, ClientResponse, ServerTimeoutError, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import REQUEST_HANDLING_KEY, create_app
from reef.control.api.request_handling import RequestHandling
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.core.http.auth import ClientCredential, client_token_for
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.routed_inference import InferenceRetryPolicy, RoutedAttempt
from reef.inference.api.streaming import stream_record
from reef.inference.http import HttpInferenceHandler
from reef.inference.types import InferenceArtifact, InferenceStream
from reef.observability.operations import OperationMetrics
from reef.protocol.records import AgentRecord, RequestType
from reef.routing.adapter import RoutingDecision
from reef.routing.preview import PreviewSettings
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.routing.routing_fakes import (
    ROUTER_HASH,
    SELECTION_TOKEN,
    SERVICE_TOKEN,
    provider_models,
    routing_adapter,
    routing_dispatcher,
    routing_headers,
    running_router,
)
from tests.support.coordination import memory_coordination
from tests.support.delegating_handlers import lazy_stream
from tests.support.runtime_stubs import DeclaredFacts


def provider_server(*routes: tuple[str, str, Callable[[web.Request], Awaitable[web.StreamResponse]]]) -> TestServer:
    """A local provider that lists the routed models and answers the given routes."""
    app = web.Application()
    app.router.add_get("/v1/models", provider_models)
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    return TestServer(app)


CHAT = "/v1/chat/completions"
PAYLOAD = {"model": "auto", "messages": [{"role": "user", "content": "x"}]}
ANSWER = {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
RECEIPT = "x-reef-agent-record-id"
DONE = b"data: [DONE]\n\n"


@asynccontextmanager
async def routed(root, upstream, *, retry=None, short_timeout=False):
    """Exercise the HTTP app with a real preview client, HTTP provider and SQLite records."""
    async with provider_server(("POST", CHAT, upstream)) as provider:
        url = str(provider.make_url("")).rstrip("/")
        adapter = routing_adapter(root, url)
        if short_timeout:
            # Shorten only the provider call, leaving startup checks enough time on a busy runner.
            adapter = replace(adapter, handlers={"student": HttpInferenceHandler(url, timeout_s=2.0)})
        with routing_dispatcher(root) as dispatcher:
            async with running_router(adapter.snapshot) as router:
                app = create_app(
                    dispatcher,
                    tokens=SERVICE_TOKEN,
                    routing=adapter,
                    preview=router.settings,
                    inference_retry_policy=retry,
                )
                async with TestClient(TestServer(app)) as client:
                    yield client, dispatcher, router


def coding(dispatcher):
    scenario = dispatcher.lifecycle.registry.get_loaded("coding")
    assert scenario is not None
    return scenario


def stream_receipt(body):
    [receipt] = [
        json.loads(line.removeprefix(b"data: "))["reef"]["agent_record_id"]
        for line in body.splitlines()
        if line.startswith(b"data: {") and b'"reef"' in line
    ]
    return receipt


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(aborts=st.integers(0, 5))
@example(aborts=1)
@example(aborts=3)
def test_each_abort_extends_the_same_attempt_chain_and_only_the_final_receipt_escapes(aborts):
    async def run(root):
        received = []

        async def upstream(request):
            received.append((await request.json(), request.headers.get("x-reef-artifact-id")))
            if len(received) <= aborts:
                return web.json_response({"choices": [{"finish_reason": "abort"}], "training": {"response_ids": [10]}})
            return web.json_response(ANSWER)

        retry = InferenceRetryPolicy(initial_s=0.001, max_s=0.002, timeout_s=2)
        async with routed(root, upstream, retry=retry) as (client, dispatcher, router):
            payload = {**PAYLOAD, "artifact_id": "caller-supplied"}
            response = await client.post(CHAT, headers=routing_headers(), json=payload)
            assert response.status == 200 and await response.json() == ANSWER
            assert received == [({**payload, "model": "student-v1"}, None)] * (aborts + 1)
            assert len(router.selections) == 1
            scenario = coding(dispatcher)
            records = scenario.records.replay("coding")
            assert len(records) == aborts + 1
            ids = []
            request_ids = set()
            for index, record in enumerate(records):
                assert record.artifact_id is None and "artifact_id" not in record.payload
                assert "training" not in record.payload["response"]
                route = record.payload["metadata"]["routing"]
                request_ids.add(route["request_id"])
                assert route["target_id"] == "student" and route["router_config_hash"] == ROUTER_HASH
                assert route["prior_attempt_ids"] == ids and route["attempt_index"] == index + 1
                assert route["execution_outcome"] == ("aborted" if index < aborts else "completed")
                assert route["delivery_outcome"] == ("not_started" if index < aborts else "unconfirmed")
                assert route["client_visible"] is (index == aborts)
                ids.append(record.agent_record_id)
            assert len(set(ids)) == len(ids) and len(request_ids) == 1
            assert response.headers[RECEIPT] == ids[-1]
            assert scenario.operations.snapshot()["serve/request/active"] == 0

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


@pytest.mark.integration
def test_a_routed_service_must_be_inference_only_and_its_client_cannot_create_the_first_scenario(tmp_path):
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(training=DeclaredFacts(name="weights")),
        local_artifact_dir=tmp_path / "local",
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    ).start()
    try:
        adapter = routing_adapter(tmp_path, "http://127.0.0.1:1")
        with pytest.raises(ValueError, match="trains nothing"):
            create_app(
                dispatcher,
                tokens=SERVICE_TOKEN,
                routing=adapter,
                preview=PreviewSettings("http://127.0.0.1:9", SELECTION_TOKEN),
            )
        assert dispatcher.scenarios.list() == ()
    finally:
        dispatcher.close()

    async def run():
        received = []

        async def upstream(request):
            received.append(await request.json())
            return web.json_response(ANSWER)

        token = client_token_for(SERVICE_TOKEN, ClientCredential("coding", int(time.time()) + 600))
        restricted = {"Authorization": f"Bearer {token}", "x-reef-scenario": "coding"}
        async with routed(tmp_path, upstream) as (client, service, router):
            for stream in (False, True):
                response = await client.post(CHAT, headers=restricted, json={**PAYLOAD, "stream": stream})
                assert response.status == 404 and RECEIPT not in response.headers
                assert received == [] and service.scenarios.list() == ()
            before = len(router.selections)
            receipts = []
            for headers in (routing_headers(), restricted):
                response = await client.post(CHAT, headers=headers, json=PAYLOAD)
                assert response.status == 200 and await response.json() == ANSWER
                receipts.append(response.headers[RECEIPT])
            assert len(router.selections) == before + 2
            assert received == [{**PAYLOAD, "model": "student-v1"}] * 2
            assert len(set(receipts)) == 2
            assert [r.agent_record_id for r in coding(service).records.replay("coding")] == receipts

    asyncio.run(run())


HTTP_FAILURES = {
    "status": 502,
    "timeout": 503,
    "non_sse": 502,
    "malformed_json": 502,
    "non_object": 502,
    "provider_client_error": 400,
}


@pytest.mark.integration
def test_provider_failures_remain_diagnostic_after_a_fresh_request_succeeds(tmp_path):
    async def run():
        release = asyncio.Event()
        received = []
        failure = None

        async def upstream(request):
            received.append(request.path)
            if failure is None:
                return web.json_response(ANSWER)
            if failure == "timeout":
                await release.wait()
            if failure == "non_sse":
                return web.json_response({"choices": [{"message": {"content": "not a stream"}}]})
            if failure == "malformed_json":
                return web.Response(body=b"{not json", content_type="application/json")
            if failure == "non_object":
                return web.json_response([{"message": {"content": "a list"}}])
            if failure == "provider_client_error":
                return web.json_response({"error": "max_tokens too large"}, status=400)
            return web.json_response({"error": "temporarily unavailable"}, status=503)

        async with routed(tmp_path, upstream, short_timeout=True) as (client, dispatcher, router):
            history = []
            ids = set()
            for failure, status in HTTP_FAILURES.items():
                try:
                    response = await client.post(
                        CHAT, headers=routing_headers(), json={**PAYLOAD, "stream": failure == "non_sse"}
                    )
                    assert response.status == status and RECEIPT not in response.headers
                    assert b'"reef"' not in await response.read()
                finally:
                    if failure == "timeout":
                        release.set()
                scenario = coding(dispatcher)
                *previous, record = scenario.records.replay("coding")
                assert previous == history
                history.append(record)
                assert received == [CHAT] * len(history) and len(router.selections) == len(history)
                assert "training" not in record.payload
                if failure != "timeout":
                    assert record.payload["response"] == {"error_type": "UpstreamStatusError"}
                route = record.payload["metadata"]["routing"]
                assert route["execution_outcome"] == ("timeout" if failure == "timeout" else "error")
                assert route["delivery_outcome"] == "not_started" and route["target_id"] == "student"
                assert route["attempt_index"] == 1 and not route["prior_attempt_ids"]
                ids.add(route["request_id"])
                assert scenario.operations.snapshot()["serve/request/active"] == 0
            failure = None
            response = await client.post(CHAT, headers=routing_headers(), json=PAYLOAD)
            assert response.status == 200
            *previous, stored = coding(dispatcher).records.replay("coding")
            assert previous == history and len(ids) == len(history)
            assert response.headers[RECEIPT] == stored.agent_record_id
            assert stored.payload["metadata"]["routing"]["request_id"] not in ids

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(history=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=5))
@example(history=[(False, True), (True, True), (True, False), (False, False)])
def test_transport_faults_cannot_replay_a_provider_attempt_or_leak_into_the_next_request(history):
    async def run(root):
        calls = []

        async def upstream(request):
            calls.append(await request.json())
            return web.json_response(ANSWER)

        async with routed(root, upstream) as (client, dispatcher, router):
            for index, (streaming, timeout) in enumerate(history, 1):
                # ServerTimeoutError is both a timeout and an aiohttp ClientError.
                error_type = ServerTimeoutError if timeout else ClientConnectionError

                async def fail(handler, path, payload, error_type=error_type):
                    calls.append(payload)
                    raise error_type("provider transport failed")

                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(HttpInferenceHandler, "post_stream" if streaming else "post_json", fail)
                    body = {**PAYLOAD, "stream": streaming}
                    response = await client.post(CHAT, headers=routing_headers(), json=body)
                    assert response.status == (503 if timeout else 502)
                    assert RECEIPT not in response.headers and b'"reef"' not in await response.read()
                assert len(router.selections) == len(calls) == index
                assert calls[-1] == {**body, "model": "student-v1"}
                scenario = coding(dispatcher)
                records = scenario.records.replay("coding")
                assert len(records) == index
                record = records[-1]
                assert record.payload["response"] == {"error_type": error_type.__name__}
                route = record.payload["metadata"]["routing"]
                assert route["execution_outcome"] == ("timeout" if timeout else "error")
                assert route["delivery_outcome"] == "not_started"
                assert route["client_visible"] is False and route["attempt_index"] == 1
                assert scenario.operations.snapshot()["serve/request/active"] == 0
            response = await client.post(CHAT, headers=routing_headers(), json=PAYLOAD)
            assert response.status == 200 and len(router.selections) == len(calls) == len(history) + 1
            records = coding(dispatcher).records.replay("coding")
            assert len({r.payload["metadata"]["routing"]["request_id"] for r in records}) == len(history) + 1
            assert records[-1].agent_record_id == response.headers[RECEIPT]

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


class DelegatingTarget(HttpInferenceHandler):
    """Give each call to a second HTTP handler, which gets no connections; a stream only when it is read."""

    def __init__(self, url: str) -> None:
        super().__init__(url)
        self.inner = HttpInferenceHandler(url)

    async def post_json(
        self, path: str, payload: dict[str, Any], *, artifact: InferenceArtifact | None = None
    ) -> dict[str, Any]:
        return await self.inner.post_json(path, payload, artifact=artifact)

    async def post_stream(
        self, path: str, payload: dict[str, Any], *, artifact: InferenceArtifact | None = None
    ) -> InferenceStream:
        return lazy_stream(self.inner.post_stream(path, payload, artifact=artifact))


@pytest.mark.integration
@pytest.mark.parametrize("target_type", [HttpInferenceHandler, DelegatingTarget])
def test_routed_calls_share_the_apps_provider_connections_until_it_stops(
    tmp_path: Path, target_type: type[HttpInferenceHandler], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Test pool reuse and shutdown without expiring idle connections between requests on a busy worker.
    monkeypatch.setattr("reef.inference.connections.PROVIDER_KEEPALIVE_SECONDS", 600.0)

    async def run() -> None:
        transports: list[object] = []

        async def upstream(request: web.Request) -> web.Response:
            transports.append(request.transport)
            if (await request.json()).get("stream"):
                return web.Response(
                    body=b'data: {"choices": [{"index": 0, "delta": {"content": "ok"}}]}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response(
                {"choices": [{"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}]}
            )

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            url = str(provider.make_url("")).rstrip("/")
            adapter = routing_adapter(tmp_path, url)
            adapter = replace(adapter, handlers={name: target_type(url) for name in adapter.handlers})
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(
                        dispatcher,
                        tokens=SERVICE_TOKEN,
                        routing=adapter,
                        preview=router.settings,
                        inference_connection_limit=4,
                    )
                    connections = app[REQUEST_HANDLING_KEY].routed.connections
                    async with TestClient(TestServer(app)) as client:
                        for stream in (False, True, False):
                            response = await client.post(
                                "/v1/chat/completions",
                                headers=routing_headers(),
                                json={
                                    "model": "auto",
                                    "messages": [{"role": "user", "content": "x"}],
                                    "stream": stream,
                                },
                            )
                            body = await response.text()
                            assert response.status == 200
                            lines = [
                                line.removeprefix("data: ")
                                for line in body.split("\n")
                                if line not in ("", "data: [DONE]")
                            ]
                            choices = [choice for line in lines for choice in json.loads(line)["choices"]]
                            part = "delta" if stream else "message"
                            assert "".join(choice[part].get("content") or "" for choice in choices) == "ok"
                            assert body.endswith("data: [DONE]\n\n") == stream
                        session = connections.session
                        assert session is not None and session.connector is not None
                        assert session.connector.limit == 4
                    assert session.closed and connections.session is None
            finally:
                dispatcher.close()
        assert len(transports) == 3 and len(set(transports)) == 1

    asyncio.run(run())


async def read_cut_stream(response: ClientResponse) -> bytes:
    """The bytes that the client reads before the connection breaks. Fails when the stream ends normally."""
    received = bytearray()
    with pytest.raises(ClientPayloadError):
        async for chunk in response.content.iter_any():
            received.extend(chunk)
    return bytes(received)


CHUNK = b'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'


@pytest.mark.integration
def test_one_disconnected_client_and_a_following_stream_keep_distinct_records_before_the_receipt(tmp_path):
    async def run():
        finish = asyncio.Event()
        calls = []

        async def upstream(request):
            calls.append(await request.json())
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(CHUNK)
            await finish.wait()
            with suppress(ConnectionResetError):
                await response.write(DONE)
            return response

        async with routed(tmp_path, upstream) as (client, dispatcher, router):
            try:
                dropped = await client.post(
                    CHAT, headers=routing_headers(), json={**PAYLOAD, "model": "student", "stream": True}
                )
                assert await asyncio.wait_for(dropped.content.readexactly(len(CHUNK)), 30) == CHUNK
                dropped.close()
                scenario = coding(dispatcher)
                async with asyncio.timeout(30):
                    while not scenario.records.replay("coding"):
                        await asyncio.sleep(0.01)
                [lost] = scenario.records.replay("coding")
                assert lost.payload["response"]["complete"] is False and "training" not in lost.payload
                route = lost.payload["metadata"]["routing"]
                assert (route["target_id"], route["delivery_outcome"], route["execution_outcome"]) == (
                    "student",
                    "incomplete",
                    "unknown",
                )
                assert not router.selections
                response = await client.post(CHAT, headers=routing_headers(), json={**PAYLOAD, "stream": True})
                assert response.status == 200 and RECEIPT not in response.headers
                assert await asyncio.wait_for(response.content.readexactly(len(CHUNK)), 30) == CHUNK
                assert scenario.records.replay("coding") == (lost,)
            finally:
                finish.set()
            frame = await asyncio.wait_for(response.content.readuntil(b"\n\n"), 30)
            previous, record = scenario.records.replay("coding")
            assert previous == lost and stream_receipt(frame) == record.agent_record_id != lost.agent_record_id
            assert await response.read() == DONE
            assert record.payload["response"]["complete"] is True
            route = record.payload["metadata"]["routing"]
            assert (route["target_id"], route["execution_outcome"], route["delivery_outcome"]) == (
                "student",
                "completed",
                "unconfirmed",
            )
            assert len(router.selections) == 1 and len(calls) == 2
            assert scenario.operations.snapshot()["serve/request/active"] == 0

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
def test_failed_publication_hides_the_receipt_and_the_next_two_responses_have_durable_ids(
    tmp_path, monkeypatch, streaming
):
    append_result = ItemRecordStore.append_result
    attempted = []

    def fail_first_append(store, item):
        attempted.append(item.agent_record_id)
        if len(attempted) == 1:
            raise OSError("test record storage is full")
        return append_result(store, item)

    monkeypatch.setattr(ItemRecordStore, "append_result", fail_first_append)

    async def run():
        finish = asyncio.Event()

        async def upstream(request):
            if not (await request.json()).get("stream"):
                return web.json_response(ANSWER)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(CHUNK)
            await finish.wait()
            await response.write(DONE)
            return response

        async with routed(tmp_path, upstream) as (client, dispatcher, router):
            try:
                response = await client.post(CHAT, headers=routing_headers(), json={**PAYLOAD, "stream": streaming})
                assert RECEIPT not in response.headers
                if streaming:
                    assert response.status == 200
                    assert await asyncio.wait_for(response.content.readexactly(len(CHUNK)), 30) == CHUNK
                    finish.set()
                    trailing = await read_cut_stream(response)
                    assert b"[DONE]" not in trailing and b'"reef"' not in trailing
                else:
                    assert response.status == 500
            finally:
                finish.set()
            scenario = coding(dispatcher)
            assert scenario.records.replay("coding") == ()
            assert scenario.operations.snapshot()["serve/request/active"] == 0
            buffered = await client.post(CHAT, headers=routing_headers(), json=PAYLOAD)
            assert buffered.status == 200 and await buffered.json() == ANSWER
            [first] = scenario.records.replay("coding")
            assert buffered.headers[RECEIPT] == first.agent_record_id
            assert scenario.operations.snapshot()["serve/request/active"] == 0
            stream = await client.post(CHAT, headers=routing_headers(), json={**PAYLOAD, "stream": True})
            body = await stream.read()
            assert stream.status == 200 and body.startswith(CHUNK) and body.endswith(DONE)
            previous, second = scenario.records.replay("coding")
            assert first == previous and stream_receipt(body) == second.agent_record_id
            assert len(set(attempted)) == len(router.selections) == 3
            assert attempted[1:] == [first.agent_record_id, second.agent_record_id]
            assert scenario.operations.snapshot()["serve/request/active"] == 0

    asyncio.run(run())


def provider_stream(ending):
    """Construct frames independently of the service's SSE parser."""
    content = b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
    error = b'event: error\ndata: {"error": "boom"}\n\n'
    finish = "abort" if ending.startswith("abort") or ending == "nested" else "stop"
    last = f'data: {{"choices":[{{"index":0,"delta":{{}},"finish_reason":"{finish}"}}]}}\n\n'.encode()
    if ending == "stored_abort":
        return DONE
    if ending == "nested":
        # An abort-shaped line inside one oversized JSON value is not a standalone event.
        return (
            b'data: {"n": '
            + b"1" * 4301
            + b', "inner": [\ndata: '
            + last.removeprefix(b"data: ").strip()
            + b"\ndata: ]}\n\n"
        )
    if ending in ("error", "abort_error"):
        return (last if ending == "abort_error" else b"") + error + DONE
    return content + last + (DONE if ending in ("stop", "abort") else b"")


ENDINGS = ["stop", "abort", "missing", "abort_missing", "error", "abort_error", "stored_abort", "nested"]


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(endings=st.lists(st.sampled_from(ENDINGS), min_size=2, max_size=5), split=st.integers(1, 160))
@example(endings=ENDINGS, split=1)
@example(endings=list(reversed(ENDINGS)), split=63)
def test_stream_history_keeps_execution_separate_from_delivery_and_receipts_even_across_frame_splits(endings, split):
    from reef.core.errors import INFERENCE_ABORT_ERROR

    async def run(root):
        calls = []
        current = None

        async def upstream(request):
            calls.append(await request.json())
            wire = provider_stream(current)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(wire[:split])
            await asyncio.sleep(0)
            await response.write(wire[split:])
            return response

        original = HttpInferenceHandler.post_stream

        async def open_stream(handler, path, payload):
            stream = await original(handler, path, payload)
            if current == "stored_abort":
                stream.record_response = {"finish_reason": "abort"}
            return stream

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(HttpInferenceHandler, "post_stream", open_stream)
            async with routed(root, upstream) as (client, dispatcher, router):
                prior = []
                for current in endings:
                    response = await client.post(CHAT, headers=routing_headers(), json={**PAYLOAD, "stream": True})
                    assert response.status == 200 and RECEIPT not in response.headers
                    terminal = current in ("stop", "abort")
                    if terminal or current == "stored_abort":
                        body = await response.read()
                        assert body.endswith(DONE) and body.count(DONE) == 1
                    else:
                        body = await read_cut_stream(response)
                        assert DONE not in body and provider_stream(current).startswith(body)
                    *previous, record = coding(dispatcher).records.replay("coding")
                    assert previous == prior
                    prior.append(record)
                    assert len(calls) == len(router.selections) == len(prior)
                    stored = record.payload["response"]
                    if current == "stored_abort":
                        assert stored["stream_delivery"]["error"] == INFERENCE_ABORT_ERROR
                        assert stored["stream_delivery"]["complete"] is False
                    else:
                        assert stored["complete"] is terminal
                    if current in ("error", "abort_error"):
                        assert stored["error"] == "the provider reported a stream error"
                    route = record.payload["metadata"]["routing"]
                    if current in ("abort", "abort_missing", "stop", "missing", "nested"):
                        outcome = "aborted" if current.startswith("abort") else "completed" if terminal else "unknown"
                        assert route["execution_outcome"] == outcome
                        if current != "nested":
                            assert route["client_visible"] is True
                    assert route["delivery_outcome"] == ("unconfirmed" if terminal else "incomplete")
                    if terminal:
                        assert body.startswith(provider_stream(current).removesuffix(DONE))
                        assert stream_receipt(body) == record.agent_record_id
                    else:
                        assert b'"reef"' not in body
                assert len({record.agent_record_id for record in prior}) == len(endings)
                assert coding(dispatcher).operations.snapshot()["serve/request/active"] == 0

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    token=st.text(alphabet="abc文😀<&", min_size=1, max_size=8),
    scores=st.lists(st.integers(-1000, -1), min_size=2, max_size=5),
)
@example(token="yes", scores=[-25, -150])
def test_logprob_alternatives_survive_the_json_and_stream_round_trips_without_artifact_headers(token, scores):
    alternatives = [
        {"token": token if i == 0 else "no" if i == 1 else str(i), "logprob": score / 100}
        for i, score in enumerate(scores)
    ]
    logprobs = {"content": [{**alternatives[0], "top_logprobs": alternatives}]}
    choice = {"index": 0, "logprobs": logprobs, "finish_reason": "stop"}
    answer = {"choices": [{**choice, "message": {"role": "assistant", "content": token}}]}
    frame = f"data: {json.dumps({'choices': [{**choice, 'delta': {'content': token}}]})}\n\n".encode()

    async def run(root):
        received = []

        async def upstream(request):
            payload = await request.json()
            received.append((payload, {name.lower() for name in request.headers}))
            if payload["stream"]:
                return web.Response(body=frame + DONE, content_type="text/event-stream")
            return web.json_response(answer)

        async with routed(root, upstream) as (client, dispatcher, router):
            receipts = []
            for streaming in (False, True):
                payload = {**PAYLOAD, "logprobs": True, "top_logprobs": len(scores), "stream": streaming}
                response = await client.post(CHAT, headers=routing_headers(), json=payload)
                assert response.status == 200 and "x-reef-artifact-id" not in response.headers
                body = await response.read()
                sent, headers = received[-1]
                assert sent == {**payload, "model": "student-v1"}
                assert not headers & {"x-reef-artifact-id", "x-reef-served-model", "x-reef-artifact-path"}
                records = coding(dispatcher).records.replay("coding")
                assert len(received) == len(records) == len(router.selections) == len(receipts) + 1
                record = records[-1]
                assert record.artifact_id is None
                assert (record.payload["logprobs"], record.payload["top_logprobs"]) == (True, len(scores))
                if streaming:
                    assert frame in body and frame.decode() in record.payload["response"]["body"]
                    receipts.append(stream_receipt(body))
                else:
                    assert json.loads(body) == answer
                    assert record.payload["response"]["choices"][0]["logprobs"] == logprobs
                    receipts.append(response.headers[RECEIPT])
                assert receipts == [entry.agent_record_id for entry in records]
            assert len(set(receipts)) == 2

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


def publish_direct_model(dispatcher: Dispatcher, scenario: str, url: str, model: str) -> None:
    """Publish the row from which upstream's inference replica reads the direct model."""
    current = dispatcher.lifecycle.registry.get_or_create(scenario)
    assert current is not None and dispatcher.lifecycle.publisher is not None
    dispatcher.coordination.served_models.write(
        ScenarioModel(scenario, ACTIVE),
        ServedArtifact(current.serving_artifact_id(), url, model),
        control_lease_number=dispatcher.lifecycle.publisher.lease_number,
    )


@pytest.mark.integration
def test_direct_evaluation_neither_issues_receipts_nor_changes_the_direct_inference_record(tmp_path):
    async def run():
        received = []

        async def upstream(request):
            payload = await request.json()
            received.append(payload)
            return web.json_response(
                {"choices": [{"message": {"content": "evaluated" if "stream" in payload else "direct"}}]}
            )

        async with provider_server(("POST", CHAT, upstream)) as provider:
            with routing_dispatcher(tmp_path) as dispatcher:
                url = str(provider.make_url("")).rstrip("/")
                publish_direct_model(dispatcher, "legacy", url, "legacy-upstream")
                scenario = dispatcher.lifecycle.registry.get_loaded("legacy")
                app = create_app(dispatcher, inference_handler=HttpInferenceHandler(url))
                async with TestClient(TestServer(app)) as client:
                    evaluation = "/reef/scenarios/legacy/evaluation" + CHAT
                    payload = {"model": "legacy-upstream", "messages": [], "stream": False}
                    refused = await client.post(evaluation, json={**payload, "stream": True})
                    assert refused.status == 400 and "does not stream" in await refused.text()
                    assert RECEIPT not in refused.headers and not received
                    evaluated = await client.post(evaluation, json=payload)
                    assert evaluated.status == 200 and RECEIPT not in evaluated.headers
                    assert evaluated.headers["x-reef-artifact-id"] == scenario.serving_artifact_id()
                    text = await evaluated.text()
                    assert "evaluated" in text and '"reef"' not in text
                    assert received == [payload] and scenario.records.count("legacy") == 0

                    query = {"model": "unregistered-direct-model", "messages": []}
                    response = await client.post(CHAT, headers={"x-reef-scenario": "legacy"}, json=query)
                    assert response.status == 200 and "direct" in await response.text()
                    assert received[1:] == [{**query, "model": "legacy-upstream"}]
                    [record] = scenario.records.replay("legacy")
                    assert response.headers[RECEIPT] == record.agent_record_id
                    assert "routing" not in record.payload.get("metadata", {})
                    repeated = await client.post(evaluation, json=payload)
                    assert repeated.status == 200 and RECEIPT not in repeated.headers
                    assert received[2:] == [payload] and scenario.records.replay("legacy") == (record,)

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("routed", [False, True])
def test_a_one_pass_token_iterable_keeps_authentication_on(tmp_path: Path, routed: bool) -> None:
    async def run() -> None:
        async def upstream(request: web.Request) -> web.Response:
            return web.json_response({"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]})

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            url = str(provider.make_url("")).rstrip("/")
            adapter = routing_adapter(tmp_path, url)
            dispatcher = routing_dispatcher(tmp_path)
            tokens = iter([SERVICE_TOKEN])
            try:
                async with running_router(adapter.snapshot) as router:
                    if routed:
                        for missing in (None, iter(["", ""])):
                            with pytest.raises(ValueError, match="token"):
                                create_app(dispatcher, tokens=missing, routing=adapter, preview=router.settings)
                        with pytest.raises(ValueError, match="preview settings"):
                            create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter)
                        with pytest.raises(ValueError, match="routing manifest"):
                            create_app(dispatcher, tokens=SERVICE_TOKEN, preview=router.settings)
                        app = create_app(dispatcher, tokens=tokens, routing=adapter, preview=router.settings)
                    else:
                        publish_direct_model(dispatcher, "coding", url, "student")
                        app = create_app(dispatcher, tokens=tokens, inference_handler=HttpInferenceHandler(url))
                    async with TestClient(TestServer(app)) as client:
                        chat = {"model": "student", "messages": [{"role": "user", "content": "hi"}]}
                        report = {"score": 1, "references": []}
                        for credential in ({}, {"Authorization": "Bearer wrong-token"}):
                            headers = {"x-reef-scenario": "coding", **credential}
                            for path, body in (("/v1/chat/completions", chat), ("/reef/report", report)):
                                assert (await client.post(path, headers=headers, json=body)).status == 401
                        response = await client.post("/v1/chat/completions", headers=routing_headers(), json=chat)
                        assert response.status == 200, await response.text()
                        report["references"] = [response.headers["x-reef-agent-record-id"]]
                        accepted = await client.post("/reef/report", headers=routing_headers(), json=report)
                        assert accepted.status == 200, await accepted.text()
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.property
def test_a_routed_attempt_requires_its_own_scenario_request_id_and_start(tmp_path: Path) -> None:
    snapshot = routing_adapter(tmp_path, "http://127.0.0.1:1").snapshot
    decision = RoutingDecision(snapshot.targets["student"], snapshot.version, "coding", "student", "explicit_pin")
    item = AgentRecord.create(scenario="coding", request_type=RequestType.INFERENCE, payload={"messages": []})
    measurement = OperationMetrics(("serve/request",)).start("serve/request")
    attempt = RoutedAttempt(item, decision, "request", (), time.monotonic(), measurement)
    for count in range(5):
        prior = tuple(f"previous-{i}" for i in range(count))
        retry = replace(attempt, prior_attempt_ids=prior)
        for execution in ("completed", "aborted"):
            visible = execution == "completed"
            result = retry.result(
                {"choices": [], "training": {"private": True}},
                execution=execution,
                delivery="completed",
                client_visible=visible,
            )
            assert result.payload["response"] == {"choices": []}
            routing = result.payload["metadata"]["routing"]
            assert routing["prior_attempt_ids"] == list(prior) and routing["attempt_index"] == count + 1
            assert routing["request_id"] == "request" and routing["target_id"] == "student"
            assert routing["execution_outcome"] == execution and routing["client_visible"] is visible
            assert item.payload == {"messages": []}
    for fields in (
        {"item": replace(item, scenario="other")},
        {"decision": None},
        {"request_id": ""},
        {"request_id": None},
        {"started": math.nan},
        {"started": True},
    ):
        with pytest.raises(ValueError):
            replace(attempt, **fields)


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(
    other=st.from_regex(r"other[a-z]{0,7}", fullmatch=True), case=st.integers(0, 2**15 - 1), spaces=st.integers(0, 4)
)
@example(other="other", case=133, spaces=1)
def test_stream_claims_match_the_header_again_before_and_after_the_scenario_exists(other, case, spaces):
    header = "".join(ch.upper() if case & (1 << index) else ch for index, ch in enumerate("x-reef-scenario"))

    async def run(root):
        received = []

        async def upstream(request):
            received.append(await request.json())
            return web.Response(body=DONE, content_type="text/event-stream")

        async with provider_server(("POST", CHAT, upstream)) as provider:
            url = str(provider.make_url("")).rstrip("/")
            snapshot = routing_adapter(root, url).snapshot
            decision = RoutingDecision(
                snapshot.targets["student"], snapshot.version, "coding", "student", "explicit_pin"
            )
            handler = HttpInferenceHandler(url)
            opened = []
            open_stream = handler.post_stream

            async def keep_opened(path, payload):
                stream = await open_stream(path, payload)
                opened.append(stream)
                return stream

            with routing_dispatcher(root) as dispatcher, pytest.MonkeyPatch.context() as patch:
                patch.setattr(handler, "post_stream", keep_opened)
                service = RequestHandling(dispatcher)
                payload = {**PAYLOAD, "model": "student-v1", "stream": True}

                async def claim(scenario):
                    value = " " * spaces + scenario + " " * spaces
                    return await service.routed.start_routed_stream(
                        {header: value},
                        payload,
                        CHAT,
                        handler,
                        decision=decision,
                        scenario_model="student-v1",
                        create=True,
                    )

                try:
                    with pytest.raises(ValueError, match="Scenario"):
                        await claim(other)
                    assert received == opened == [] and dispatcher.scenarios.list() == ()
                    stream, pending = await claim("coding")
                    body = b"".join([chunk async for chunk in stream.chunks])
                    await stream.close()
                    record = service.routed.record_routed_stream(pending, stream_record(stream, body, complete=True))
                    assert (
                        record.scenario == "coding" and record.payload["metadata"]["routing"]["target_id"] == "student"
                    )
                    with pytest.raises(ValueError, match="Scenario"):
                        await claim(other)
                    assert received == [payload] and opened == [stream]
                    assert coding(dispatcher).model == "student-v1"
                    assert coding(dispatcher).records.replay("coding") == (record,)
                    assert dispatcher.lifecycle.registry.get_loaded(other) is None
                finally:
                    for stream in opened:
                        await stream.close()

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(codepoint=st.integers(0xD800, 0xDFFF), references=st.text(min_size=1, max_size=16))
@example(codepoint=0xD83D, references="bad")
def test_unpaired_surrogates_keep_the_answer_and_independent_fallback_records_in_both_modes(codepoint, references):
    content = "ok" + chr(codepoint)

    async def run(root):
        async def upstream(request):
            if not (await request.json()).get("stream"):
                body = {
                    "id": "r1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                }
                return web.Response(text=json.dumps(body), content_type="application/json")
            chunk = {
                "id": "r1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": "stop"}],
            }
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            return response

        async with routed(root, upstream) as (client, dispatcher, router):
            receipts = []
            for stream in (False, True):
                response = await client.post(
                    CHAT, headers=routing_headers(), json={**PAYLOAD, "references": references, "stream": stream}
                )
                body = await response.read()
                assert response.status == 200, body
                if stream:
                    assert body.endswith(DONE) and json.dumps(content).encode() in body
                    receipts.append(stream_receipt(body))
                else:
                    assert json.loads(body)["choices"][0]["message"]["content"] == content
                    receipts.append(response.headers[RECEIPT])
                records = coding(dispatcher).records.replay("coding")
                assert [record.agent_record_id for record in records] == receipts
                record = records[-1]
                raw = record.payload["raw_record"]
                assert record.references == () and raw["encoding"] == "ascii_json"
                assert "response" not in json.loads(raw["request_json"])
                assert f"\\u{codepoint:04x}" in raw["response_json"]
                assert record.payload["response"] == {} and "routing" in record.payload["metadata"]
            assert len(set(receipts)) == len(router.selections) == 2

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))
