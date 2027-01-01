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
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from aiohttp import ClientConnectionError, ClientError, ClientPayloadError, ClientResponse, ServerTimeoutError, web
from aiohttp.test_utils import TestClient, TestServer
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
from reef.storage.scenario.records import AppendResult
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def provider_server(*routes: tuple[str, str, web.Handler]) -> TestServer:
    """A local provider that lists the routed models and answers the given routes."""
    app = web.Application()
    app.router.add_get("/v1/models", provider_models)
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    return TestServer(app)


@pytest.mark.integration
def test_routed_abort_retry_records_each_attempt_without_selecting_again(tmp_path: Path) -> None:
    async def run() -> None:
        received = []
        artifact_ids = []

        async def upstream(request: web.Request) -> web.Response:
            received.append(await request.json())
            artifact_ids.append(request.headers.get("x-reef-artifact-id"))
            if len(received) == 1:
                return web.json_response({"choices": [{"finish_reason": "abort"}], "training": {"response_ids": [10]}})
            return web.json_response({"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            retry = InferenceRetryPolicy(initial_s=0.001, max_s=0.002, timeout_s=2)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(
                        dispatcher,
                        tokens=SERVICE_TOKEN,
                        routing=adapter,
                        preview=router.settings,
                        inference_retry_policy=retry,
                    )
                    async with TestClient(TestServer(app)) as client:
                        payload = {
                            "model": "auto",
                            "messages": [{"role": "user", "content": "hi"}],
                            "artifact_id": "caller-supplied",
                        }
                        response = await client.post("/v1/chat/completions", headers=routing_headers(), json=payload)
                        assert response.status == 200, await response.text()
                        provider_payload = {**payload, "model": "student-v1"}
                        assert received == [provider_payload, provider_payload]
                        assert len(router.selections) == 1
                        aborted, succeeded = dispatcher.lifecycle.registry.get_or_create("coding").records.replay(
                            "coding"
                        )
                        assert artifact_ids == [None, None]
                        assert aborted.artifact_id is None and succeeded.artifact_id is None
                        assert "artifact_id" not in aborted.payload and "artifact_id" not in succeeded.payload
                        first = aborted.payload["metadata"]["routing"]
                        second = succeeded.payload["metadata"]["routing"]
                        assert first["execution_outcome"] == "aborted"
                        assert first["delivery_outcome"] == "not_started"
                        assert "training" not in aborted.payload["response"]
                        assert first["request_id"] == second["request_id"]
                        assert second["attempt_index"] == first["attempt_index"] + 1
                        assert first["target_id"] == second["target_id"] == "student"
                        assert first["router_config_hash"] == second["router_config_hash"] == ROUTER_HASH
                        assert second["prior_attempt_ids"] == [aborted.agent_record_id]
                        assert response.headers["x-reef-agent-record-id"] == succeeded.agent_record_id
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_a_client_token_creates_no_routed_scenario(tmp_path: Path, stream: bool) -> None:
    async def run() -> None:
        received = []

        async def upstream(request: web.Request) -> web.Response:
            received.append(await request.json())
            return web.json_response({"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            token = client_token_for(SERVICE_TOKEN, ClientCredential("coding", int(time.time()) + 600))
            client_headers = {"Authorization": f"Bearer {token}", "x-reef-scenario": "coding"}
            payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        call = {**payload, "stream": stream}
                        response = await client.post("/v1/chat/completions", headers=client_headers, json=call)
                        assert response.status == 404, await response.text()
                        assert received == [] and dispatcher.scenarios.list() == ()
                        # The service token creates the scenario, and then the client token calls it.
                        for headers in (routing_headers(), client_headers):
                            response = await client.post("/v1/chat/completions", headers=headers, json=payload)
                            assert response.status == 200, await response.text()
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("failure", "status"),
    [
        ("status", 502),
        ("timeout", 503),
        ("non_sse", 502),
        ("malformed_json", 502),
        ("non_object", 502),
        ("provider_client_error", 400),
    ],
)
def test_routed_upstream_failure_is_diagnostic_and_has_no_success_receipt(
    tmp_path: Path, failure: str, status: int
) -> None:
    async def run() -> None:
        finish = asyncio.Event()
        received_paths = []

        async def upstream(request: web.Request) -> web.Response:
            received_paths.append(request.path)
            if failure == "timeout":
                await finish.wait()
            if failure == "non_sse":
                return web.json_response({"choices": [{"message": {"content": "not a stream"}}]})
            if failure == "malformed_json":
                return web.Response(body=b"{not json", content_type="application/json")
            if failure == "non_object":
                return web.json_response([{"message": {"content": "a list"}}])
            if failure == "provider_client_error":
                return web.json_response({"error": "max_tokens too large"}, status=400)
            return web.json_response({"error": "temporarily unavailable"}, status=503)

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            provider_url = str(provider.make_url("")).rstrip("/")
            adapter = routing_adapter(tmp_path, provider_url)
            if failure == "timeout":
                # Only the call to the provider ends early, and not the readiness check of a slow runner.
                handlers = {"student": HttpInferenceHandler(provider_url, timeout_s=2.0)}
                adapter = replace(adapter, handlers=handlers)
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={
                                "model": "auto",
                                "messages": [{"role": "user", "content": "x"}],
                                "stream": failure == "non_sse",
                            },
                        )
                        assert response.status == status
                        # The provider received the request; a connect-phase timeout must not satisfy the case.
                        assert received_paths == ["/v1/chat/completions"]
                        assert "x-reef-agent-record-id" not in response.headers
                        assert len(router.selections) == 1
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        [record] = scenario.records.replay("coding")
                        assert "training" not in record.payload
                        if failure != "timeout":
                            # A provider's error status and an unusable successful reply fail the same way.
                            assert record.payload["response"] == {"error_type": "UpstreamStatusError"}
                        routing = record.payload["metadata"]["routing"]
                        assert routing["execution_outcome"] == ("timeout" if failure == "timeout" else "error")
                        assert routing["delivery_outcome"] == "not_started"
                        assert routing["target_id"] == "student"
                        assert scenario.operations.snapshot()["serve/request/active"] == 0
            finally:
                finish.set()
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("error_type", "status", "outcome"),
    # ServerTimeoutError is both a TimeoutError and a ClientError; the timeout wins.
    [(ServerTimeoutError, 503, "timeout"), (ClientConnectionError, 502, "error")],
)
def test_routed_transport_failure_before_any_output_keeps_one_diagnostic_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    error_type: type[ClientError],
    status: int,
    outcome: str,
) -> None:
    calls: list[dict[str, object]] = []

    async def fail(handler: HttpInferenceHandler, path: str, payload: dict[str, object]) -> None:
        calls.append(payload)
        raise error_type("provider transport failed")

    monkeypatch.setattr(HttpInferenceHandler, "post_stream" if streaming else "post_json", fail)

    async def run() -> None:
        async with provider_server() as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        body = {"model": "auto", "messages": [{"role": "user", "content": "x"}], "stream": streaming}
                        response = await client.post("/v1/chat/completions", headers=routing_headers(), json=body)
                        assert response.status == status
                        assert "x-reef-agent-record-id" not in response.headers
                        assert b'"reef"' not in await response.read()
                        # One selection and one provider attempt: a transport failure is not retried.
                        assert len(router.selections) == 1 and len(calls) == 1
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        [record] = scenario.records.replay("coding")
                        assert record.payload["response"] == {"error_type": error_type.__name__}
                        routing = record.payload["metadata"]["routing"]
                        assert (routing["execution_outcome"], routing["delivery_outcome"]) == (outcome, "not_started")
                        assert routing["client_visible"] is False and routing["attempt_index"] == 1
                        assert scenario.operations.snapshot()["serve/request/active"] == 0
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
def test_routed_stream_flushes_then_records_before_issuing_receipt(tmp_path: Path) -> None:
    async def run() -> None:
        first_chunk = b'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'
        finish = asyncio.Event()

        async def upstream(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(first_chunk)
            await finish.wait()
            await response.write(b"data: [DONE]\n\n")
            return response

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={"model": "auto", "messages": [{"role": "user", "content": "x"}], "stream": True},
                        )
                        assert response.status == 200
                        assert "x-reef-agent-record-id" not in response.headers
                        assert (
                            await asyncio.wait_for(response.content.readexactly(len(first_chunk)), 30) == first_chunk
                        )
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        assert scenario.records.replay("coding") == ()
                        finish.set()
                        receipt_frame = await asyncio.wait_for(response.content.readuntil(b"\n\n"), 30)
                        receipt = json.loads(receipt_frame.removeprefix(b"data: "))["reef"]["agent_record_id"]
                        [record] = scenario.records.replay("coding")
                        assert receipt == record.agent_record_id
                        assert await response.read() == b"data: [DONE]\n\n"
                        assert record.payload["response"]["complete"] is True
                        routing = record.payload["metadata"]["routing"]
                        assert routing["target_id"] == "student"
                        assert routing["execution_outcome"] == "completed"
                        assert routing["delivery_outcome"] == "unconfirmed"
                        assert len(router.selections) == 1
            finally:
                finish.set()
                dispatcher.close()

    asyncio.run(run())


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
                            assert response.status == 200 and '"content": "ok"' in body
                            assert body.endswith("data: [DONE]\n\n") == stream
                        session = connections.session
                        assert session is not None and session.connector is not None
                        assert session.connector.limit == 4
                    assert session.closed and connections.session is None
            finally:
                dispatcher.close()
        assert len(transports) == 3 and len(set(transports)) == 1

    asyncio.run(run())


@pytest.mark.integration
def test_routed_stream_disconnect_keeps_an_incomplete_attempt(tmp_path: Path) -> None:
    async def run() -> None:
        first_chunk = b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
        continue_generation = asyncio.Event()

        async def upstream(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(first_chunk)
            await continue_generation.wait()
            try:
                await response.write(first_chunk)
                await response.write(b"data: [DONE]\n\n")
            except ConnectionResetError:
                pass
            return response

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={"model": "student", "messages": [{"role": "user", "content": "x"}], "stream": True},
                        )
                        assert (
                            await asyncio.wait_for(response.content.readexactly(len(first_chunk)), 30) == first_chunk
                        )
                        response.close()
                        # The provider stays blocked until Reef records the disconnect.
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        async with asyncio.timeout(30):
                            while not scenario.records.replay("coding"):
                                await asyncio.sleep(0.01)
                        [record] = scenario.records.replay("coding")
                        assert record.payload["response"]["complete"] is False
                        assert "training" not in record.payload
                        routing = record.payload["metadata"]["routing"]
                        assert routing["target_id"] == "student"
                        assert routing["delivery_outcome"] == "incomplete"
                        assert routing["execution_outcome"] == "unknown"
            finally:
                continue_generation.set()
                dispatcher.close()

    asyncio.run(run())


async def read_cut_stream(response: ClientResponse) -> bytes:
    """The bytes that the client reads before the connection breaks. Fails when the stream ends normally."""
    received = bytearray()
    with pytest.raises(ClientPayloadError):
        async for chunk in response.content.iter_any():
            received.extend(chunk)
    return bytes(received)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("ending", "outcome", "delivery"),
    [
        ("abort", "aborted", "unconfirmed"),
        ("stop", "completed", "unconfirmed"),
        ("missing_terminal", "unknown", "incomplete"),
        ("abort_without_terminal", "aborted", "incomplete"),
    ],
)
def test_a_routed_stream_records_an_explicit_abort_apart_from_its_delivery(
    tmp_path: Path, ending: str, outcome: str, delivery: str
) -> None:
    content = b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
    finish = "abort" if ending.startswith("abort") else "stop"
    last = f'data: {{"choices":[{{"index":0,"delta":{{}},"finish_reason":"{finish}"}}]}}\n\n'.encode()
    terminal = ending in ("abort", "stop")
    provider_body = content + last + (b"data: [DONE]\n\n" if terminal else b"")

    async def run() -> None:
        calls = []

        async def upstream(request: web.Request) -> web.Response:
            calls.append(await request.json())
            return web.Response(body=provider_body, content_type="text/event-stream")

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={"model": "auto", "messages": [{"role": "user", "content": "x"}], "stream": True},
                        )
                        assert response.status == 200
                        # Provider frames reach the client unchanged, and a stream is never sent twice.
                        if terminal:
                            body = await response.read()
                            assert body.startswith(content + last)
                        else:
                            # The client reads a transport error, not a normal end, and gets no receipt.
                            assert (content + last).startswith(await read_cut_stream(response))
                        assert len(calls) == 1 and len(router.selections) == 1
                        [record] = dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding")
                        assert record.payload["response"]["complete"] is terminal
                        routing = record.payload["metadata"]["routing"]
                        assert (routing["execution_outcome"], routing["delivery_outcome"]) == (outcome, delivery)
                        assert routing["client_visible"] is True
                        if terminal:
                            # The receipt still refers to the stored record, aborted or not.
                            receipt = next(
                                json.loads(line.removeprefix(b"data: "))["reef"]["agent_record_id"]
                                for line in body.split(b"\n")
                                if line.startswith(b"data: {") and b'"reef"' in line
                            )
                            assert receipt == record.agent_record_id
                            assert body.endswith(b"data: [DONE]\n\n")
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
def test_a_routed_stream_reads_a_frame_whose_data_is_one_json_value_as_no_event(tmp_path: Path) -> None:
    """A line of a frame's data is no event of its own, also when the whole data is one JSON value that Python
    cannot read: an abort chunk inside it does not make the attempt abort."""
    abort = json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "abort"}]})
    provider_body = ('data: {"n": ' + "1" * 4301 + ', "inner": [\ndata: ' + abort + "\ndata: ]}\n\n").encode()

    async def run() -> None:
        async def upstream(request: web.Request) -> web.Response:
            return web.Response(body=provider_body, content_type="text/event-stream")

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={"model": "auto", "messages": [{"role": "user", "content": "x"}], "stream": True},
                        )
                        assert response.status == 200
                        assert provider_body.startswith(await read_cut_stream(response))
                        [record] = dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding")
                        routing = record.payload["metadata"]["routing"]
                        assert (routing["execution_outcome"], routing["delivery_outcome"]) == (
                            "unknown",
                            "incomplete",
                        )
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
def test_routed_provider_logprobs_reach_the_client_and_the_record_unchanged(tmp_path: Path, streaming: bool) -> None:
    """A routed external target is no Reef artifact: Reef sends it no artifact identity or model pin, and it keeps
    the provider's own log probabilities, alternatives included."""
    logprobs = {
        "content": [
            {
                "token": "yes",
                "logprob": -0.25,
                "top_logprobs": [{"token": "yes", "logprob": -0.25}, {"token": "no", "logprob": -1.5}],
            }
        ]
    }
    choice = {"index": 0, "logprobs": logprobs, "finish_reason": "stop"}
    answer = {"choices": [{**choice, "message": {"role": "assistant", "content": "yes"}}]}
    frame = f"data: {json.dumps({'choices': [{**choice, 'delta': {'content': 'yes'}}]})}\n\n".encode()
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "x"}],
        "logprobs": True,
        "top_logprobs": 2,
        "stream": streaming,
    }

    async def run() -> None:
        received = []

        async def upstream(request: web.Request) -> web.Response:
            received.append((await request.json(), {name.lower() for name in request.headers}))
            if streaming:
                return web.Response(body=frame + b"data: [DONE]\n\n", content_type="text/event-stream")
            return web.json_response(answer)

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post("/v1/chat/completions", headers=routing_headers(), json=payload)
                        assert response.status == 200
                        body = await response.read()
                        assert "x-reef-artifact-id" not in response.headers
                [(sent, header_names)] = received
                assert sent == {**payload, "model": "student-v1"}
                assert not header_names & {"x-reef-artifact-id", "x-reef-served-model", "x-reef-artifact-path"}
                [record] = dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding")
                assert record.artifact_id is None
                assert (record.payload["logprobs"], record.payload["top_logprobs"]) == (True, 2)
                if streaming:
                    # The provider's frame reaches the client and the stored stream byte for byte.
                    assert frame in body
                    assert frame.decode() in record.payload["response"]["body"]
                else:
                    assert json.loads(body) == answer
                    assert record.payload["response"]["choices"][0]["logprobs"] == logprobs
            finally:
                dispatcher.close()

    asyncio.run(run())


def publish_direct_model(dispatcher: Dispatcher, scenario: str, url: str, model: str) -> None:
    """Publish the row from which upstream's inference replica reads the direct model."""
    current = dispatcher.lifecycle.registry.get_or_create(scenario)
    dispatcher.coordination.served_models.write(
        ScenarioModel(scenario, ACTIVE),
        ServedArtifact(current.serving_artifact_id(), url, model),
        control_lease_number=dispatcher.lifecycle.publisher.lease_number,
    )


@pytest.mark.integration
def test_routing_disabled_preserves_direct_inference(tmp_path: Path) -> None:
    async def run() -> None:
        received = []

        async def upstream(request: web.Request) -> web.Response:
            received.append(await request.json())
            return web.json_response({"choices": [{"message": {"content": "direct"}}]})

        provider_app = web.Application()
        provider_app.router.add_post("/v1/chat/completions", upstream)
        async with TestServer(provider_app) as provider:
            dispatcher = routing_dispatcher(tmp_path)
            handler = HttpInferenceHandler(str(provider.make_url("")).rstrip("/"))
            publish_direct_model(dispatcher, "legacy", str(provider.make_url("")), "legacy-upstream")
            payload = {"model": "unregistered-direct-model", "messages": []}
            try:
                async with TestClient(TestServer(create_app(dispatcher, inference_handler=handler))) as client:
                    response = await client.post(
                        "/v1/chat/completions", headers={"x-reef-scenario": "legacy"}, json=payload
                    )
                    assert response.status == 200
                    assert received == [{**payload, "model": "legacy-upstream"}]
                    [record] = dispatcher.lifecycle.registry.get_or_create("legacy").records.replay("legacy")
                    assert response.headers["x-reef-agent-record-id"] == record.agent_record_id
                    assert "routing" not in record.payload.get("metadata", {})
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
def test_direct_evaluation_keeps_no_record_or_receipt(tmp_path: Path, streaming: bool) -> None:
    async def run() -> None:
        received: list[dict[str, object]] = []

        async def upstream(request: web.Request) -> web.Response:
            received.append(await request.json())
            if streaming:
                return web.Response(
                    body=b'data: {"choices":[{"delta":{"content":"evaluated"}}]}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"choices": [{"message": {"content": "evaluated"}}]})

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            dispatcher = routing_dispatcher(tmp_path)
            scenario = dispatcher.lifecycle.registry.get_or_create("legacy")
            handler = HttpInferenceHandler(str(provider.make_url("")).rstrip("/"))
            publish_direct_model(dispatcher, "legacy", str(provider.make_url("")), "direct-model")
            payload = {"model": "direct-model", "messages": [], "stream": streaming}
            try:
                async with TestClient(TestServer(create_app(dispatcher, inference_handler=handler))) as client:
                    response = await client.post("/reef/scenarios/legacy/evaluation/v1/chat/completions", json=payload)
                    assert "x-reef-agent-record-id" not in response.headers
                    body = await response.text()
                    if streaming:
                        assert response.status == 400 and "does not stream" in body
                        assert received == []
                    else:
                        assert response.status == 200
                        assert response.headers["x-reef-artifact-id"] == scenario.serving_artifact_id()
                        assert "evaluated" in body and '"reef"' not in body
                        assert received == [payload]
                    assert scenario.records.count("legacy") == 0
            finally:
                dispatcher.close()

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


@pytest.mark.integration
@pytest.mark.parametrize("streaming", [False, True])
def test_persistence_failure_has_no_receipt_and_releases_the_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    append_result = ItemRecordStore.append_result
    failures_remaining = 1

    def fail_first_append(store: ItemRecordStore, item: AgentRecord) -> AppendResult:
        nonlocal failures_remaining
        if failures_remaining:
            failures_remaining -= 1
            raise OSError("test record storage is full")
        return append_result(store, item)

    monkeypatch.setattr(ItemRecordStore, "append_result", fail_first_append)

    async def run() -> None:
        first_chunk = b'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'
        finish = asyncio.Event()

        async def upstream(request: web.Request) -> web.StreamResponse:
            payload = await request.json()
            if payload.get("stream") is True:
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                await response.write(first_chunk)
                await finish.wait()
                await response.write(b"data: [DONE]\n\n")
                return response
            return web.json_response({"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]})

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            messages = [{"role": "user", "content": "x"}]
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={"model": "auto", "messages": messages, "stream": streaming},
                        )
                        assert "x-reef-agent-record-id" not in response.headers
                        if streaming:
                            assert response.status == 200
                            assert (
                                await asyncio.wait_for(response.content.readexactly(len(first_chunk)), 30)
                                == first_chunk
                            )
                            finish.set()
                            trailing = bytearray()
                            try:
                                async for chunk in response.content.iter_any():
                                    trailing.extend(chunk)
                            except ClientPayloadError:
                                pass
                            assert b"[DONE]" not in trailing
                            assert b'"reef"' not in trailing
                        else:
                            assert response.status == 500
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        assert scenario.records.replay("coding") == ()
                        assert scenario.operations.snapshot()["serve/request/active"] == 0

                        recovered = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={"model": "auto", "messages": messages},
                        )
                        assert recovered.status == 200
                        [record] = scenario.records.replay("coding")
                        assert recovered.headers["x-reef-agent-record-id"] == record.agent_record_id
                        assert scenario.operations.snapshot()["serve/request/active"] == 0
            finally:
                finish.set()
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
def test_routing_refuses_a_deployment_that_trains(tmp_path: Path) -> None:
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


@pytest.mark.integration
def test_a_routed_stream_whose_headers_name_another_scenario_never_reaches_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        received: list[dict[str, object]] = []

        async def upstream(request: web.Request) -> web.Response:
            received.append(await request.json())
            return web.Response(body=b"data: [DONE]\n\n", content_type="text/event-stream")

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            url = str(provider.make_url("")).rstrip("/")
            snapshot = routing_adapter(tmp_path, url).snapshot
            decision = RoutingDecision(
                snapshot.targets["student"], snapshot.version, "coding", "student", "explicit_pin"
            )
            handler = HttpInferenceHandler(url)
            opened: list[InferenceStream] = []
            open_stream = handler.post_stream

            async def keep_opened(path: str, payload: dict[str, object]) -> InferenceStream:
                stream = await open_stream(path, payload)
                opened.append(stream)
                return stream

            monkeypatch.setattr(handler, "post_stream", keep_opened)
            dispatcher = routing_dispatcher(tmp_path)
            service = RequestHandling(dispatcher)
            payload = {"model": "student-v1", "messages": [{"role": "user", "content": "hi"}], "stream": True}
            try:
                with pytest.raises(ValueError, match="Scenario"):
                    await service.routed.start_routed_stream(
                        routing_headers("other"),
                        payload,
                        "/v1/chat/completions",
                        handler,
                        decision=decision,
                        scenario_model="student-v1",
                        create=True,
                    )
                # Refused before any provider call, record or Scenario.
                assert received == [] and opened == [] and dispatcher.scenarios.list() == ()
                # The same Scenario, however its header is spelled, streams and is recorded under it.
                stream, pending = await service.routed.start_routed_stream(
                    {"X-Reef-Scenario": " coding "},
                    payload,
                    "/v1/chat/completions",
                    handler,
                    decision=decision,
                    scenario_model="student-v1",
                    create=True,
                )
                body = b"".join([chunk async for chunk in stream.chunks])
                await stream.close()
                record = service.routed.record_routed_stream(pending, stream_record(stream, body, complete=True))
                assert received == [payload] and record.scenario == "coding"
                assert record.payload["metadata"]["routing"]["target_id"] == "student"
                # The request created its Scenario, of the model of the Scenario's default target.
                coding = dispatcher.lifecycle.registry.get_or_create("coding")
                assert coding is not None and coding.model == "student-v1"
                assert dispatcher.lifecycle.registry.get_loaded("other") is None
            finally:
                for stream in opened:
                    await stream.close()
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize(
    "provider_body",
    [
        b'event: error\ndata: {"error": "boom"}\n\ndata: [DONE]\n\n',
        (
            b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"abort"}]}\n\n'
            b'event: error\ndata: {"error": "boom"}\n\n'
            b"data: [DONE]\n\n"
        ),
    ],
    ids=["error_frame", "abort_then_error_frame"],
)
def test_routed_stream_records_error_frame_without_terminal_or_receipt(tmp_path: Path, provider_body: bytes) -> None:
    async def run() -> None:
        async def upstream(request: web.Request) -> web.Response:
            return web.Response(body=provider_body, content_type="text/event-stream")

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            adapter = routing_adapter(tmp_path, str(provider.make_url("")).rstrip("/"))
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={
                                "model": "auto",
                                "messages": [{"role": "user", "content": "x"}],
                                "stream": True,
                            },
                        )
                        body = await read_cut_stream(response)
                        assert b"[DONE]" not in body
                        assert b'"reef"' not in body
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        assert scenario is not None
                        [record] = scenario.records.replay("coding")
                        assert record.payload["response"]["complete"] is False
                        assert record.payload["response"]["error"] == "the provider reported a stream error"
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
def test_routed_stream_aborted_records_abort_error_and_writes_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.core.errors import INFERENCE_ABORT_ERROR

    async def run() -> None:
        async def upstream(request: web.Request) -> web.Response:
            return web.Response(body=b"data: [DONE]\n\n", content_type="text/event-stream")

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            url = str(provider.make_url("")).rstrip("/")
            adapter = routing_adapter(tmp_path, url)
            original_post_stream = HttpInferenceHandler.post_stream

            async def aborted_stream(
                self: HttpInferenceHandler, path: str, payload: dict[str, object]
            ) -> InferenceStream:
                stream = await original_post_stream(self, path, payload)
                stream.record_response = {"finish_reason": "abort"}
                return stream

            monkeypatch.setattr(HttpInferenceHandler, "post_stream", aborted_stream)
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={
                                "model": "auto",
                                "messages": [{"role": "user", "content": "x"}],
                                "stream": True,
                            },
                        )
                        body = await response.read()
                        assert b"[DONE]" in body
                        assert b'"reef"' not in body
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        assert scenario is not None
                        [record] = scenario.records.replay("coding")
                        delivery = record.payload["response"]["stream_delivery"]
                        assert delivery["complete"] is False
                        assert delivery["error"] == INFERENCE_ABORT_ERROR
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_routed_unencodable_response_and_bad_references_return_answer_with_fallback_record(
    tmp_path: Path, stream: bool
) -> None:
    async def run() -> None:
        async def upstream(request: web.Request) -> web.StreamResponse:
            if not (await request.json()).get("stream"):
                body = {
                    "id": "r1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok\ud83d"}}],
                }
                return web.Response(text=json.dumps(body), content_type="application/json")
            chunk = {
                "id": "r1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "ok\ud83d"}, "finish_reason": "stop"}],
            }
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            return response

        async with provider_server(("POST", "/v1/chat/completions", upstream)) as provider:
            url = str(provider.make_url("")).rstrip("/")
            adapter = routing_adapter(tmp_path, url)
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                    async with TestClient(TestServer(app)) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers=routing_headers(),
                            json={
                                "model": "auto",
                                "messages": [{"role": "user", "content": "x"}],
                                "references": "bad",
                                "stream": stream,
                            },
                        )
                        body = await response.read()
                        assert response.status == 200, body
                        if stream:
                            assert b"data: [DONE]" in body and b"agent_record_id" in body
                        else:
                            assert response.headers.get("x-reef-agent-record-id")
                            assert json.loads(body)["choices"][0]["message"]["content"] == "ok\ud83d"
                        scenario = dispatcher.lifecycle.registry.get_or_create("coding")
                        assert scenario is not None
                        [record] = scenario.records.replay("coding")
                        assert record.references == ()
                        assert record.payload["raw_record"]["encoding"] == "ascii_json"
                        assert "response" not in json.loads(record.payload["raw_record"]["request_json"])
                        assert r"\ud83d" in record.payload["raw_record"]["response_json"]
                        assert record.payload["response"] == {}
                        assert "routing" in record.payload["metadata"]
            finally:
                dispatcher.close()

    asyncio.run(run())
