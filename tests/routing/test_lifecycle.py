"""Managed HTTP admission, private control, response EOF, and storage finalization."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import select
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import ClientConnectionError, ClientPayloadError, ClientResponse, ClientSession, UnixConnector, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given
from hypothesis import settings as property_settings
from hypothesis import strategies as st
from yarl import URL

from reef.config.settings import ServiceSettings
from reef.control.api.app import CONTROL_APPLICATION, create_app
from reef.control.api.request_handling import RequestHandling
from reef.control.scenario.registration import ModelStart
from reef.core.http.auth import create_authentication_middleware
from reef.core.http.payload import read_object
from reef.execution.listener import bind_listener
from reef.protocol.records import AgentRecord
from reef.routing.adapter import RoutingAdapter, RoutingDecision
from reef.routing.lifecycle import (
    INFERENCE_FINALIZATION,
    LifecycleSettings,
    PendingWrites,
    RequestAcceptance,
    RoutingPublisher,
    WriteAdmission,
)
from reef.routing.lifecycle_app import (
    REQUEST_ACCEPTANCE,
    create_acceptance_middleware,
    create_control_app,
    register_admission,
    serve_managed,
)
from reef.routing.managed.deployment_controller import RoutingDeploymentController
from reef.routing.managed.reef_lifecycle_client import (
    CANDIDATE_CHECK_PATH,
    LifecycleStatus,
    ReefLifecycleClient,
    RoutingControlError,
)
from reef.routing.managed.settings import RoutingDeploymentSettings
from reef.routing.manifest import RoutingSnapshot
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.records import AppendResult, RecordConflictError
from tests.routing.routing_fakes import (
    OPEN_DEADLINE,
    ROUTER_HASH,
    SELECTION_TOKEN,
    SERVICE_TOKEN,
    FakeRuntime,
    FakeSemanticRouter,
    provider_models,
    routing_adapter,
    routing_dispatcher,
    routing_headers,
    routing_manifest,
    running_router,
)
from tests.support.polling import WAIT_SECONDS

SERVICE_HEADERS = {"Authorization": "Bearer service"}
CONTROL_HEADERS = {"Authorization": "Bearer control"}


class ManagedClients:
    """A public application with admission and its separate control application, each with its own client.

    ``get`` and ``post`` send ``/reef/lifecycle`` to the control application (over loopback TCP here; production
    serves it only on a Unix socket) and every other path to the public application. The public ``app``
    authenticates the ``service`` and ``evaluation`` tokens and admits through ``acceptance``; a test may add
    routes to it before entering. ``async with`` starts both test servers and closes both on exit.
    """

    def __init__(self, acceptance: RequestAcceptance) -> None:
        self.app = web.Application(
            middlewares=[
                create_authentication_middleware("service", evaluation_tokens="evaluation"),
                create_acceptance_middleware(acceptance),
            ]
        )
        register_admission(self.app, acceptance)
        self.public = TestClient(TestServer(self.app))
        self.control = TestClient(TestServer(create_control_app(acceptance)))

    async def __aenter__(self) -> ManagedClients:
        await self.public.start_server()
        await self.control.start_server()
        return self

    async def __aexit__(self, *exception: object) -> None:
        await self.public.close()
        await self.control.close()

    def route(self, path: str | URL) -> TestClient:
        return self.control if path == "/reef/lifecycle" else self.public

    async def get(self, path: str | URL, **options: object) -> ClientResponse:
        return await self.route(path).get(path, **options)

    async def post(self, path: str | URL, **options: object) -> ClientResponse:
        return await self.route(path).post(path, **options)


def settings() -> LifecycleSettings:
    return LifecycleSettings("deployment", "generation", "control", "snapshot")


def command(action: str, revision: int = 0, **overrides: object) -> dict[str, object]:
    return {
        "deployment_id": "deployment",
        "generation": "generation",
        "control_revision": revision,
        "action": action,
        **({"open_deadline_monotonic": OPEN_DEADLINE} if action in ("open", "abort_policy") else {}),
        **overrides,
    }


@pytest.mark.property
def test_admission_status_round_trips_after_every_open_close_sequence_and_replay() -> None:
    from itertools import product

    for sequence in product(("open", "close"), repeat=4):
        acceptance = RequestAcceptance(LifecycleSettings("deployment", "generation", "control"), PendingWrites())
        initial = LifecycleStatus.from_json(acceptance.status())
        assert (initial.control_revision, initial.snapshot_version, initial.router_config_hash) == (-1, "", "")
        assert initial.idle and not initial.accepting
        for revision, action in enumerate((*sequence, "stop")):
            request = command(action, revision)
            status = acceptance.control(request)
            parsed = LifecycleStatus.from_json(json.loads(json.dumps(status)))
            assert parsed.to_json() == status == acceptance.control(request)
            assert parsed.control_revision == revision and parsed.idle
            assert parsed.accepting == (action == "open")
            assert parsed.stopping == (action == "stop")


@pytest.mark.property
@property_settings(max_examples=12, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["open", "close", "stop"]), st.integers(0, 10)), min_size=1, max_size=12))
@example([("open", 0), ("open", 0), ("close", 0), ("close", 1), ("open", 0), ("stop", 2), ("open", 3), ("stop", 2)])
def test_only_fresh_private_commands_change_admission_on_public_and_encoded_routes(history):
    async def run() -> None:
        acceptance = RequestAcceptance(settings(), PendingWrites())
        client = ManagedClients(acceptance)

        async def ok(request: web.Request) -> web.Response:
            return web.json_response({"ok": True})

        client.app.router.add_post("/v1/chat/completions", ok)
        client.app.router.add_post("/reef/report", ok)
        client.app.router.add_get("/healthz", ok)
        called = []

        async def evaluation(request: web.Request) -> web.Response:
            called.append(request.rel_url.raw_path)
            return web.json_response({"active": acceptance.status()["active_requests"]})

        client.app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", evaluation)
        evaluation_path = URL("/reef/scenarios/s/%65valuation/v1/chat/completions", encoded=True)
        async with client:
            for token in (None, "service", "evaluation"):
                headers = {} if token is None else {"Authorization": f"Bearer {token}"}
                response = await client.control.get("/reef/lifecycle", headers=headers)
                assert response.status == 401
            # The public application has no lifecycle route, and the control token is not a service token there.
            for path in ("/reef/lifecycle", "/reef/%6cifecycle"):
                assert (await client.public.get(path, headers=SERVICE_HEADERS)).status == 404
                assert (await client.public.get(path, headers=CONTROL_HEADERS)).status == 401
            for path in ("/v1/chat/completions", "/reef/report"):
                response = await client.post(path, headers=CONTROL_HEADERS, json={})
                assert response.status == 401
            response = await client.get("/healthz")
            assert response.status == 200
            response = await client.post("/v1/chat/completions", headers=SERVICE_HEADERS, json={})
            assert response.status == 503

            assert (await client.post(evaluation_path, headers=SERVICE_HEADERS, json={})).status == 503
            assert not called
            latest, last, stopping = -1, None, False
            expected_paths = []
            for action, revision in [*history, ("stop", 11), ("open", 12)]:
                # Equal revisions replay only the identical command. A stop permanently forbids reopening.
                replay = (revision, action) == (latest, last)
                fresh = revision > latest and not (stopping and action == "open")
                response = await client.post(
                    "/reef/lifecycle", headers=CONTROL_HEADERS, json=command(action, revision)
                )
                assert response.status == (200 if fresh or replay else 409)
                if fresh:
                    latest, last = revision, action
                    stopping |= action == "stop"
                state = await (await client.get("/reef/lifecycle", headers=CONTROL_HEADERS)).json()
                assert (state["control_revision"], state["accepting"], state["stopping"]) == (
                    latest,
                    last == "open",
                    stopping,
                )
                assert state == acceptance.status()
                response = await client.post(evaluation_path, headers=SERVICE_HEADERS, json={})
                if last == "open":
                    assert response.status == 200 and (await response.json())["active"] == 1
                    expected_paths.append("/reef/scenarios/s/%65valuation/v1/chat/completions")
                else:
                    assert response.status == 503
                assert called == expected_paths
            response = await client.post("/reef/report", headers=SERVICE_HEADERS, json={})
            assert response.status == 503
            response = await client.get("/reef/lifecycle", headers=CONTROL_HEADERS)
            state = await response.json()
            assert state["stopping"] is True
            assert state["active_requests"] == state["pending_writes"] == 0
            assert "control_token" not in state

    asyncio.run(run())


@pytest.mark.property
@property_settings(max_examples=5, deadline=None)
@given(st.sampled_from(["close", "stop"]), st.lists(st.integers(1, 18), min_size=1, max_size=4))
@example("close", [9])
@example("stop", [9])
@example("close", [1, 5, 18])
@example("stop", [1, 5, 18])
def test_all_admitted_partial_uploads_drain_on_close_or_are_refused_at_stop(action, splits):
    async def run() -> None:
        acceptance = RequestAcceptance(settings(), PendingWrites())
        acceptance.control(command("open"))
        client = ManagedClients(acceptance)

        body_finish = asyncio.Event()
        calls = []
        body = b'{"model":"student"}'

        async def upload(split):
            yield body[:split]
            await body_finish.wait()
            yield body[split:]

        async def inference(request: web.Request) -> web.Response:
            calls.append(await read_object(request))
            return web.json_response({"ok": True})

        client.app.router.add_post("/v1/chat/completions", inference)
        async with client:
            pending = [
                asyncio.create_task(client.post("/v1/chat/completions", headers=SERVICE_HEADERS, data=upload(split)))
                for split in splits
            ]
            async with asyncio.timeout(WAIT_SECONDS):
                while len(acceptance.active) != len(splits):
                    await asyncio.sleep(0.01)
            response = await client.post("/reef/lifecycle", headers=CONTROL_HEADERS, json=command(action, 1))
            assert response.status == 200
            assert (await response.json())["active_requests"] == len(splits)
            assert (await client.post("/v1/chat/completions", headers=SERVICE_HEADERS, json={})).status == 503
            assert not calls
            body_finish.set()
            responses = await asyncio.wait_for(asyncio.gather(*pending), WAIT_SECONDS)
            assert [response.status for response in responses] == [200 if action == "close" else 503] * len(splits)
            assert calls == ([{"model": "student"}] * len(splits) if action == "close" else [])
            assert acceptance.status()["active_requests"] == 0

    asyncio.run(run())


@pytest.mark.integration
def test_errors_before_and_after_headers_release_admission_for_the_next_request():
    async def run() -> None:
        acceptance = RequestAcceptance(settings(), PendingWrites())
        acceptance.control(command("open"))
        client = ManagedClients(acceptance)

        async def infer(request: web.Request):
            mode = (await request.json())["mode"]
            if mode == "handler":
                raise RuntimeError("deliberate handler failure")
            if mode == "healthy":
                return web.json_response({"ok": True})
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b"data: partial\n\n")
            raise RuntimeError("deliberate stream failure")

        client.app.router.add_post("/v1/chat/completions", infer)
        async with client:

            async def send(mode):
                return await client.post("/v1/chat/completions", headers=SERVICE_HEADERS, json={"mode": mode})

            response = await send("handler")
            assert response.status == 500
            assert "Internal Server Error" in await response.text()
            assert "deliberate" not in await response.text()
            assert acceptance.status()["active_requests"] == 0
            state = await client.get("/reef/lifecycle", headers=CONTROL_HEADERS)
            assert state.status == 200

            response = await send("stream")
            assert response.status == 200
            with pytest.raises(ClientPayloadError):
                await response.read()
            assert acceptance.status()["active_requests"] == 0

            assert await (await send("healthy")).json() == {"ok": True}
            assert (await (await client.get("/reef/lifecycle", headers=CONTROL_HEADERS)).json())[
                "active_requests"
            ] == 0

    asyncio.run(run())


@contextlib.asynccontextmanager
async def routed_app(tmp_path: Path, inference, *, control_socket: Path | None = None):
    """Serve provider requests and offer the routed app to either the test or the production HTTP runner."""
    provider_app = web.Application()
    provider_app.router.add_get("/v1/models", provider_models)
    provider_app.router.add_post("/v1/chat/completions", inference)
    async with TestServer(provider_app) as provider, contextlib.AsyncExitStack() as stack:
        adapter = routing_adapter(tmp_path, str(provider.make_url("")))
        dispatcher = stack.enter_context(routing_dispatcher(tmp_path))
        router = await stack.enter_async_context(running_router(adapter.snapshot))
        lifecycle = replace(
            settings(),
            snapshot_version=adapter.snapshot.version,
            selection_token=SELECTION_TOKEN,
            router_config_hash=ROUTER_HASH,
            control_socket=str(control_socket) if control_socket else "",
        )
        app = create_app(
            dispatcher,
            tokens=SERVICE_TOKEN,
            routing=adapter,
            preview=router.settings,
            lifecycle=lifecycle,
            console_origins=["https://console.example"] if control_socket else [],
        )
        yield app, dispatcher, router


@contextlib.asynccontextmanager
async def completion_connection(host, port, body):
    """Keep the raw HTTP connection accessible through a partial stream or an intentional disconnect."""
    payload = json.dumps(body).encode()
    headers = {
        "Host": f"{host}:{port}",
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        **routing_headers(),
    }
    request = "POST /v1/chat/completions HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(request.encode() + payload)
        await writer.drain()
        yield reader
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.integration
@pytest.mark.parametrize("failure", [ValueError, RecordConflictError, RuntimeError])
def test_a_record_failure_truncates_one_stream_and_the_next_receipt_is_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[Exception]
) -> None:
    """Error translation maps the first two to 400 and 409 inside admission; the third is unmapped."""
    appends: list[str] = []

    def fail_append(store: ItemRecordStore, item: AgentRecord) -> AppendResult:
        appends.append(item.agent_record_id)
        raise failure("injected record failure")

    async def run() -> None:
        async def completion(request: web.Request) -> web.Response:
            await request.read()
            return web.Response(
                body=b'data: {"choices":[{"index":0,"delta":{"content":"first"}}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )

        async with routed_app(tmp_path, completion) as (app, dispatcher, _), TestServer(app) as server:
            acceptance = app[REQUEST_ACCEPTANCE]
            acceptance.control(command("open"))
            append = ItemRecordStore.append_result
            monkeypatch.setattr(ItemRecordStore, "append_result", fail_append)
            payload = {"model": "student", "messages": [{"role": "user", "content": "x"}], "stream": True}
            async with completion_connection(server.host, server.port, payload) as reader:
                # The connection is kept alive, so it ends only because Reef closes it after the failure.
                raw = await asyncio.wait_for(reader.read(), WAIT_SECONDS)
            async with asyncio.timeout(WAIT_SECONDS):
                while acceptance.active or acceptance.writes.tasks:
                    await asyncio.sleep(0.01)
            # One status line: the started SSE response is cut short, never followed by another response.
            assert re.findall(rb"HTTP/1\.[01] \d{3}", raw) == [b"HTTP/1.1 200"]
            assert b'"content":"first"' in raw
            assert b'"reef"' not in raw and b"[DONE]" not in raw
            # ValueError triggers one fallback-record attempt before aborting; the other two fail immediately.
            expected_attempts = 2 if failure is ValueError else 1
            assert len(appends) == expected_attempts and acceptance.writes.failed_count == 1
            assert dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding") == ()

            monkeypatch.setattr(ItemRecordStore, "append_result", append)
            async with (
                ClientSession() as client,
                client.post(server.make_url("/v1/chat/completions"), headers=routing_headers(), json=payload) as reply,
            ):
                assert reply.status == 200
                completed = await reply.read()
                assert completed.count(b"[DONE]") == 1 and b'"reef"' in completed
            (record,) = dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding")
            assert record.agent_record_id.encode() in completed
            assert acceptance.writes.failed_count == 1

    asyncio.run(run())


@pytest.mark.property
@property_settings(max_examples=15, deadline=None)
@given(
    st.sampled_from(["initial", "close", "policy-close", "policy-stop"]),
    st.integers(1, 4),
    st.lists(st.booleans(), min_size=1, max_size=6),
    st.booleans(),
)
@example("initial", 1, [True, False], False)
@example("close", 1, [True, False], False)
@example("policy-close", 1, [False], True)
@example("policy-stop", 1, [False], True)
def test_a_drain_counts_the_preclose_prefix_and_late_inference_until_stop_counts_every_write(
    boundary, early, late, reverse
):
    async def run():
        writes = PendingWrites()
        jobs = []

        async def start(inference=False):
            release = asyncio.Event()
            context = INFERENCE_FINALIZATION.set(inference)
            try:
                job = asyncio.create_task(writes.run(release.wait()))
            finally:
                INFERENCE_FINALIZATION.reset(context)
            jobs.append((release, job))
            await asyncio.sleep(0)

        if boundary != "initial":
            acceptance = RequestAcceptance(
                replace(settings(), router_config_hash=ROUTER_HASH), writes, publisher=ScriptedReadiness(0)
            )
            acceptance.control(command("open"))
            if boundary.startswith("policy"):
                acceptance.control(command("close_policy", 1))
        for _ in range(early):
            await start()
        if boundary == "initial":
            acceptance = RequestAcceptance(settings(), writes)
        elif boundary == "close":
            acceptance.control(command("close", 1))
        else:
            assert acceptance.status()["drain_pending_writes"] == 0
            state = acceptance.control(command("stop" if boundary == "policy-stop" else "close", 2))
            assert not state["policy_closed"] and state["drain_pending_writes"] == early
            for action in ("open", "abort_policy"):
                with pytest.raises(web.HTTPConflict):
                    acceptance.control(command(action, 3, policy_close_revision=1))
            with pytest.raises(web.HTTPConflict):
                acceptance.control(command("close_policy", 3))

        for inference in late:
            await start(inference)
        # Every writer before the cutoff blocks. Only inference can extend that set after a normal close.
        blocking = [True] * early + [inference or boundary == "policy-stop" for inference in late]
        order = [i for i, held in enumerate(blocking) if held]
        if reverse:
            order.reverse()

        def check():
            status = acceptance.status()
            assert status["pending_writes"] == sum(not event.is_set() for event, _ in jobs)
            assert status["drain_pending_writes"] == sum(blocking)

        try:
            check()
            if boundary == "close":
                acceptance.control(command("close", 2, cancel_active=True))
                check()
            revision = 0 if boundary == "initial" else 3
            for index in order:
                with pytest.raises(web.HTTPConflict):
                    acceptance.control(command("open", revision))
                release, task = jobs[index]
                release.set()
                await task
                blocking[index] = False
                check()
            if boundary == "policy-stop":
                with pytest.raises(web.HTTPConflict):
                    acceptance.control(command("open", revision))
            else:
                acceptance.control(command("open", revision))
                assert acceptance.accepting
                acceptance.control(command("stop", revision + 1))
                assert acceptance.status()["drain_pending_writes"] == late.count(False)
        finally:
            for release, _ in jobs:
                release.set()
            await asyncio.gather(*(task for _, task in jobs))
        assert not acceptance.accepting and acceptance.status()["pending_writes"] == 0

    asyncio.run(run())


@pytest.mark.integration
def test_cancelled_callers_cannot_drop_or_duplicate_initialization_and_record_writes(tmp_path, monkeypatch):
    started = threading.Event()
    finish = threading.Event()
    dispatcher = routing_dispatcher(tmp_path)
    original = dispatcher.lifecycle.registry.get_or_create
    snapshot = routing_adapter(tmp_path, "http://127.0.0.1:1").snapshot
    decision = RoutingDecision(snapshot.targets["student"], snapshot.version, "coding", "student", "explicit_pin")

    def initialize(scenario: str, start: ModelStart | None = None, *, allow_implicit_creation: bool | None = None):
        started.set()
        if not finish.wait(5):
            raise TimeoutError("test initialization was not released")
        return original(scenario, start, allow_implicit_creation=allow_implicit_creation)

    monkeypatch.setattr(dispatcher.lifecycle.registry, "get_or_create", initialize)

    async def run():
        writes = PendingWrites()
        acceptance = RequestAcceptance(settings(), writes)
        acceptance.control(command("open"))
        writing, release_write = threading.Event(), threading.Event()
        calls = []

        def persist():
            calls.append("write")
            writing.set()
            if not release_write.wait(timeout=5):
                raise TimeoutError("test write was not released")
            return "record"

        service = RequestHandling(dispatcher, writes=writes)
        task = asyncio.create_task(
            service.routed.scenario({"x-reef-scenario": "coding"}, decision, "student-v1", create=True)
        )

        record = asyncio.create_task(writes.run(asyncio.to_thread(persist)))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert await asyncio.to_thread(writing.wait, 5)
            acceptance.control(command("close", 1))
            task.cancel()
            record.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(asyncio.CancelledError):
                await record
            assert acceptance.status()["drain_pending_writes"] == len(writes.tasks) == 2
            assert not await writes.wait(0.01)
            finish.set()
            async with asyncio.timeout(WAIT_SECONDS):
                while len(writes.tasks) > 1:
                    await asyncio.sleep(0.01)
            assert dispatcher.lifecycle.registry.get_loaded("coding") is not None
            assert len(writes.tasks) == 1 and not await writes.wait(0.01)
            with pytest.raises(web.HTTPConflict):
                acceptance.control(command("open", 2))
        finally:
            finish.set()
            release_write.set()
        assert await writes.wait(5)
        assert calls == ["write"] and not writes.tasks and writes.failed_count == 0
        assert acceptance.control(command("open", 2))["accepting"]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_forced_close_cancels_only_the_root_and_reopens_after_finalization():
    async def run() -> None:
        acceptance = RequestAcceptance(settings(), PendingWrites())
        acceptance.control(command("open"))
        client = ManagedClients(acceptance)
        started = asyncio.Event()
        finalization_started = asyncio.Event()
        finish = asyncio.Event()

        async def persist() -> None:
            finalization_started.set()
            await finish.wait()

        async def inference(request: web.Request) -> web.Response:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await acceptance.writes.run(persist())
            return web.json_response({"ok": True})

        client.app.router.add_post("/v1/chat/completions", inference)
        async with client:
            request = asyncio.create_task(client.post("/v1/chat/completions", headers=SERVICE_HEADERS, json={}))
            await started.wait()
            response = await client.post(
                "/reef/lifecycle", headers=CONTROL_HEADERS, json=command("close", 1, cancel_active=True)
            )
            assert response.status == 200
            await finalization_started.wait()
            response = await client.get("/reef/lifecycle", headers=CONTROL_HEADERS)
            state = await response.json()
            assert state["pending_writes"] == state["drain_pending_writes"] == 1
            blocked = await client.post("/reef/lifecycle", headers=CONTROL_HEADERS, json=command("open", 2))
            assert blocked.status == 409
            assert acceptance.status()["control_revision"] == 1
            finish.set()
            with pytest.raises(ClientConnectionError):
                await request
            assert await acceptance.writes.wait(1)
            assert acceptance.status()["forced_requests"] == 1
            opened = await client.post("/reef/lifecycle", headers=CONTROL_HEADERS, json=command("open", 2))
            assert opened.status == 200 and (await opened.json())["accepting"]

    asyncio.run(run())


@pytest.mark.integration
def test_private_control_settings(tmp_path: Path) -> None:
    path = tmp_path / "control.json"
    raw = {
        "deployment_id": "deployment",
        "generation": "generation",
        "snapshot_version": "snapshot",
        "control_token": "control",
    }
    path.write_text(json.dumps(raw))
    path.chmod(0o600)
    assert LifecycleSettings.load(path).control_token == "control"
    assert "control_token" not in repr(LifecycleSettings.load(path))
    for extra in range(1, 0o100):
        path.chmod(0o600 | extra)
        with pytest.raises(ValueError, match="group or other"):
            LifecycleSettings.load(path)
    path.chmod(0o600)
    assert LifecycleSettings.load(path).control_token == raw["control_token"]


@pytest.mark.property
def test_lifecycle_configuration_checks_both_timeout_domains_before_acceptance() -> None:
    initial = LifecycleSettings("deployment", "generation", "control")
    assert initial.snapshot_version == ""
    for field_name in ("deployment_id", "generation", "control_token", "snapshot_version"):
        for invalid in (None, 1):
            with pytest.raises(ValueError):
                replace(initial, **{field_name: invalid})
    for field_name in ("body_timeout_seconds", "finalization_timeout_seconds"):
        for invalid in (False, True, 0, -1, math.inf, math.nan):
            with pytest.raises(ValueError):
                replace(initial, **{field_name: invalid})


@pytest.mark.property
@pytest.mark.parametrize("inference", [False, True])
def test_only_positive_integer_sequences_admit_a_write(inference: bool) -> None:
    for sequence in (-1, 0, False, True, 1.5):
        with pytest.raises(ValueError):
            WriteAdmission(sequence, inference)
    for sequence in (1, 2, 2**32):
        assert WriteAdmission(sequence, inference).inference is inference
        with pytest.raises(ValueError):
            WriteAdmission(sequence, "no")


@pytest.mark.integration
@pytest.mark.parametrize("cancel_on_disconnect", [False, True])
def test_disconnect_finalization_and_a_fresh_completion_use_distinct_records(tmp_path, cancel_on_disconnect):
    async def run() -> None:
        started = asyncio.Event()
        finish = asyncio.Event()

        async def inference(request: web.Request) -> web.Response:
            started.set()
            await finish.wait()
            return web.json_response({"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]})

        async with routed_app(tmp_path, inference) as (app, dispatcher, _), contextlib.AsyncExitStack() as stack:
            # TestServer forces handler_cancellation=True. Use the production
            # AppRunner directly so both cancellation policies are exercised.
            runner = web.AppRunner(app, handler_cancellation=cancel_on_disconnect)
            await runner.setup()
            listener = bind_listener("127.0.0.1", 0)
            host, port = listener.getsockname()
            await web.SockSite(runner, listener).start()
            control = await stack.enter_async_context(TestClient(TestServer(app[CONTROL_APPLICATION])))
            try:
                opened = await control.post("/reef/lifecycle", headers=CONTROL_HEADERS, json=command("open"))
                assert opened.status == 200, await opened.text()
                payload = {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
                async with completion_connection(host, port, payload) as reader:
                    await asyncio.wait_for(started.wait(), WAIT_SECONDS)
                # With cancellation, the provider stays blocked until Reef records the disconnect.
                if not cancel_on_disconnect:
                    finish.set()
                async with asyncio.timeout(WAIT_SECONDS):
                    while True:
                        records = list(dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding"))
                        if records:
                            break
                        await asyncio.sleep(0.01)
                assert len(records) == 1
                expected = "cancelled" if cancel_on_disconnect else "completed"
                assert records[0].payload["metadata"]["routing"]["execution_outcome"] == expected
                await reader.read()
                finish.set()
                async with ClientSession() as client:
                    response = await client.post(
                        f"http://{host}:{port}/v1/chat/completions",
                        headers=routing_headers(),
                        json=payload,
                    )
                    assert response.status == 200, await response.text()
                    receipt = response.headers["x-reef-agent-record-id"]
                prior, current = dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding")
                assert prior.agent_record_id == records[0].agent_record_id != receipt == current.agent_record_id
                assert current.payload["metadata"]["routing"]["execution_outcome"] == "completed"
            finally:
                finish.set()
                await runner.cleanup()

    asyncio.run(run())


@pytest.mark.integration
def test_managed_server_discards_disconnected_selections_then_serves_json_streams_and_reports(tmp_path: Path) -> None:
    import signal
    import stat

    async def run() -> None:
        provider_calls: list[object] = []

        async def inference(request: web.Request) -> web.Response:
            payload = await request.json()
            provider_calls.append(payload)
            if payload.get("stream"):
                return web.Response(
                    text='data: {"id":"chat","choices":[{"delta":{"content":"answer"}}]}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]})

        directory = Path(tempfile.mkdtemp(prefix="reef-ctl-"))
        directory.chmod(0o700)
        control_socket = directory / "control.sock"
        # The server serves on this bound listener, as on the one that reef serve passes for reef.port 0.
        listener = bind_listener("127.0.0.1", 0)
        port = listener.getsockname()[1]
        async with routed_app(tmp_path, inference, control_socket=control_socket) as (app, dispatcher, router):
            server = asyncio.create_task(
                serve_managed(
                    app,
                    app[CONTROL_APPLICATION],
                    host="127.0.0.1",
                    port=port,
                    control_socket=control_socket,
                    shutdown_timeout_seconds=1,
                    listener=listener,
                )
            )
            try:
                async with asyncio.timeout(WAIT_SECONDS):
                    while True:
                        try:
                            _, writer = await asyncio.open_connection("127.0.0.1", port)
                        except OSError:
                            await asyncio.sleep(0.02)
                            continue
                        writer.close()
                        break
                assert stat.S_IMODE(os.lstat(control_socket).st_mode) == 0o600
                async with ClientSession(connector=UnixConnector(path=str(control_socket))) as control:
                    opened = await control.post(
                        "http://control/reef/lifecycle", headers=CONTROL_HEADERS, json=command("open")
                    )
                    assert opened.status == 200, await opened.text()
                async with ClientSession() as public:
                    # No lifecycle route on public TCP, whatever the token.
                    for headers in (CONTROL_HEADERS, routing_headers()):
                        response = await public.get(f"http://127.0.0.1:{port}/reef/lifecycle", headers=headers)
                        assert response.status in (401, 404)
                router.hold = asyncio.Event()
                payload = {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
                async with completion_connection("127.0.0.1", port, payload):
                    await asyncio.wait_for(router.arrived.wait(), WAIT_SECONDS)
                # Reef's handler is cancelled, which closes its preview connection; only then does the router answer.
                await asyncio.wait_for(router.disconnected.wait(), 5)
                router.hold.set()
                async with asyncio.timeout(WAIT_SECONDS):
                    while app[REQUEST_ACCEPTANCE].active:
                        await asyncio.sleep(0.01)
                assert provider_calls == []
                loaded = dispatcher.lifecycle.registry.get_loaded("coding")
                assert loaded is None or loaded.records.replay("coding") == ()

                # A subsequent request must still use the provider and receive a reportable receipt.
                async with (
                    ClientSession(base_url=f"http://127.0.0.1:{port}") as public,
                    ClientSession(connector=UnixConnector(path=str(control_socket))) as control,
                ):
                    assert (await public.post("/v1/chat/completions", json={})).status == 401
                    headers = routing_headers()
                    receipts: list[str] = []
                    for stream in (False, True):
                        response = await public.post(
                            "/v1/chat/completions", headers=headers, json={**payload, "stream": stream}
                        )
                        assert response.status == 200, await response.text()
                        body = await response.read()
                        assert b"answer" in body
                        records = dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding")
                        assert len(records) == len(receipts) + 1
                        record = records[-1]
                        assert record.payload["metadata"]["routing"]["execution_outcome"] == "completed"
                        if stream:
                            assert record.agent_record_id.encode() in body and body.count(b"[DONE]") == 1
                        else:
                            assert response.headers["x-reef-agent-record-id"] == record.agent_record_id
                        receipts.append(record.agent_record_id)
                    assert len(set(receipts)) == len(provider_calls) == 2
                    url = "http://control/reef/lifecycle"
                    assert (await control.post(url, headers=CONTROL_HEADERS, json=command("close", 1))).status == 200
                    imported = {"agent_record_id": "imported", "request_type": "inference", "payload": {}}
                    assert (await public.post("/reef/records", headers=headers, json=imported)).status == 404
                    for receipt in receipts:
                        report = await public.post(
                            "/reef/report", headers=headers, json={"score": 1, "references": [receipt]}
                        )
                        assert report.status == 200, await report.text()
                    state = await (await control.get(url, headers=CONTROL_HEADERS)).json()
                    assert state["active_requests"] == state["pending_writes"] == 0
            finally:
                if not server.done():
                    os.kill(os.getpid(), signal.SIGTERM)
                await asyncio.wait_for(server, 10)
            # The owner may close explicitly before context teardown. A restart cannot reopen a closed dispatcher.
            dispatcher.close()
            with pytest.raises(RuntimeError, match="dispatcher is closed"):
                dispatcher.start()
        # The server unlinked only its own socket; the private directory is the owner's to remove.
        assert not control_socket.exists() and directory.exists()
        directory.rmdir()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("cleanup_mode", ["normal", "blocked", "closed_loop"])
def test_owner_eof_closes_open_admission_before_bounded_shutdown(cleanup_mode):
    owner_read, owner_write = os.pipe()
    code = """
import asyncio
import concurrent.futures
import sys
import threading
from aiohttp import web
from reef.routing.lifecycle import LifecycleSettings, PendingWrites, RequestAcceptance
from reef.routing.lifecycle_app import configure_owner_watch
print("imported", flush=True)
app = web.Application()
state = RequestAcceptance(LifecycleSettings('test', 'generation', 'control', finalization_timeout_seconds=0.1), PendingWrites())
import time
state.control(dict(deployment_id="test",generation="generation",control_revision=1,action="open",open_deadline_monotonic=time.monotonic()+30))
assert state.accepting
async def shutdown(app):
    assert state.stopping and not state.accepting
    print("admission-closed",flush=True)
app.on_shutdown.append(shutdown)
configure_owner_watch(app, state, int(sys.argv[1]))
async def stuck_cleanup(app):
    await asyncio.to_thread(threading.Event().wait)
if sys.argv[2] == 'blocked':
    app.on_cleanup.append(stuck_cleanup)
if sys.argv[2] == 'closed_loop':
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    executor.submit(threading.Event().wait)
web.run_app(app, host='127.0.0.1', port=0, shutdown_timeout=0.1, print=None)
if sys.argv[2] == 'closed_loop':
    print('loop-closed', flush=True)
"""
    try:
        child = subprocess.Popen(
            [sys.executable, "-c", code, str(owner_read), cleanup_mode],
            pass_fds=(owner_read,),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.close(owner_write)
        owner_write = -1
        try:
            # Keep the early EOF, but measure the shutdown bound separately from interpreter imports.
            assert child.stdout is not None
            if not select.select([child.stdout], [], [], 30)[0]:
                raise subprocess.TimeoutExpired(child.args, 30)
            stdout, stderr = child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            raise
        assert child.returncode in (0, 1), (stdout, stderr)
        assert stdout.startswith(b"imported\n"), (stdout, stderr)
        assert stdout.count(b"admission-closed") == 1, (stdout, stderr)
        if cleanup_mode != "normal":
            assert child.returncode == 1
        if cleanup_mode == "closed_loop":
            assert b"loop-closed" in stdout
        assert not stderr
    finally:
        os.close(owner_read)
        if owner_write >= 0:
            os.close(owner_write)


@pytest.mark.property
@pytest.mark.parametrize(
    "overrides",
    [
        {"control_revision": True},
        {"control_revision": -1},
        {"control_revision": "1"},
        {"generation": "other"},
        {"deployment_id": "other"},
        {"action": "restart"},
        {"cancel_active": "yes"},
        {"cancel_active": True},
        {"extra": 1},
        {"open_deadline_monotonic": None},
        {"open_deadline_monotonic": True},
        {"open_deadline_monotonic": "1"},
        {"open_deadline_monotonic": 0},
        {"open_deadline_monotonic": float("nan")},
        {"open_deadline_monotonic": float("inf")},
    ],
)
def test_invalid_control_commands_do_not_change_acceptance(overrides: dict[str, object]) -> None:
    acceptance = RequestAcceptance(settings(), PendingWrites())
    before = acceptance.status()
    with pytest.raises(web.HTTPError):
        acceptance.control({**command("open"), **overrides})
    assert acceptance.status() == before
    opened = acceptance.control(command("open"))
    assert opened["control_revision"] == 0 and opened["accepting"] is True


@pytest.mark.property
@property_settings(max_examples=12, deadline=None)
@given(st.integers(1, 1000), st.integers(1, 600))
@example(1, 60)
def test_an_open_deadline_limits_fresh_commands_but_never_invalidates_an_applied_replay(revision, window):
    acceptance = RequestAcceptance(settings(), PendingWrites())
    now = 1000.0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("reef.routing.lifecycle.time", SimpleNamespace(monotonic=lambda: now))
        for expired in (now - 1, now):
            with pytest.raises(web.HTTPServiceUnavailable):
                acceptance.control(command("open", open_deadline_monotonic=expired))
            assert (acceptance.control_revision, acceptance.accepting) == (-1, False)
        deadline = now + window
        applied = command("open", revision, open_deadline_monotonic=deadline)
        before = acceptance.control(applied)
        assert before["accepting"] and before["control_revision"] == revision
        now = deadline + 1
        assert acceptance.control(applied) == before
        with pytest.raises(web.HTTPConflict):
            acceptance.control({**applied, "open_deadline_monotonic": deadline + 60})
        with pytest.raises(web.HTTPBadRequest):
            acceptance.control(command("close", revision + 1, open_deadline_monotonic=now + 60))
        assert acceptance.status() == before
        acceptance.control(command("close", revision + 1))
        with pytest.raises(web.HTTPConflict):
            acceptance.control(applied)
        assert not acceptance.accepting


class ScriptedReadiness(RoutingPublisher):
    """Readiness that passes after ``seconds``, waiting on the event loop or, with ``blocking``, holding it.

    Only the readiness part of a publisher: nothing is published (``current`` is None), and ``candidate`` and
    ``publish`` are unsupported.
    """

    def __init__(self, seconds: float, *, blocking: bool = False) -> None:
        self.seconds = seconds
        self.blocking = blocking
        self.checks = 0
        self.started = asyncio.Event()

    def current(self) -> None:
        return None

    def candidate(self, manifest_path: str, snapshot_version: str, router_config_hash: str | None) -> RoutingAdapter:
        raise NotImplementedError

    def publish(self, manifest_path: str, snapshot_version: str, router_config_hash: str) -> None:
        raise NotImplementedError

    async def check_ready(self) -> None:
        self.checks += 1
        self.started.set()
        if self.blocking:
            # The event loop cannot run the open's deadline timer while this thread sleeps.
            time.sleep(self.seconds)
        else:
            await asyncio.sleep(self.seconds)


def routed_acceptance(readiness: ScriptedReadiness) -> RequestAcceptance:
    return RequestAcceptance(
        LifecycleSettings("deployment", "generation", "control", "snapshot", router_config_hash=ROUTER_HASH),
        PendingWrites(),
        publisher=readiness,
    )


@pytest.mark.integration
def test_an_aborted_policy_can_be_retried_but_a_published_policy_cannot_be_abandoned(monkeypatch):
    async def run():
        readiness = ScriptedReadiness(0)
        published = []
        monkeypatch.setattr(
            readiness, "publish", lambda path, snapshot, router_hash: published.append((path, snapshot, router_hash))
        )
        acceptance = routed_acceptance(readiness)
        acceptance.control(command("open", 0))
        task = acceptance.register(selects_route=True)
        async with ManagedClients(acceptance) as client:
            closed = acceptance.control(command("close_policy", 1))
            assert closed["policy_closed"] and closed["pending_selections"] == 1
            with pytest.raises(web.HTTPConflict):
                acceptance.control(command("open", 2, policy_close_revision=1))
            with pytest.raises(web.HTTPConflict):
                acceptance.control(command("abort_policy", 2, policy_close_revision=0))
            body = command("abort_policy", 2, policy_close_revision=1)
            for _ in range(2):
                reply = await client.post("/reef/lifecycle", json=body, headers=CONTROL_HEADERS)
                assert reply.status == 200
                result = await reply.json()
                assert result["accepting"] and not result["policy_closed"] and result["pending_selections"] == 1
            assert readiness.checks == 1
        acceptance.finish(task)
        assert acceptance.status()["pending_selections"] == 0

        task = acceptance.register(selects_route=True)
        finish_write = asyncio.Event()
        write = asyncio.create_task(acceptance.writes.run(finish_write.wait()))
        await asyncio.sleep(0)

        acceptance.control(command("close_policy", 3))
        publish = command(
            "activate",
            4,
            policy_close_revision=3,
            manifest_path="v2.yaml",
            snapshot_version="v2",
            router_config_hash="b" * 64,
            expected_snapshot_version="snapshot",
        )
        with pytest.raises(web.HTTPConflict) as error:
            acceptance.control(publish)
        assert "completed selections" in error.value.text

        assert not published
        acceptance.release_selection(task)
        acceptance.release_selection(task)
        assert acceptance.control(publish)["snapshot_version"] == "v2"

        assert acceptance.control(publish)["snapshot_version"] == "v2"
        assert published == [("v2.yaml", "v2", "b" * 64)]
        with pytest.raises(web.HTTPConflict) as error:
            acceptance.control(command("abort_policy", 5, policy_close_revision=3))
        assert "cannot be abandoned" in error.value.text
        status = acceptance.control(command("open", 5, policy_close_revision=3))
        assert status["accepting"] and not status["policy_closed"]
        assert (status["active_requests"], status["pending_selections"], status["pending_writes"]) == (1, 0, 1)
        finish_write.set()
        await write
        acceptance.finish(task)

        assert acceptance.status()["active_requests"] == acceptance.status()["pending_writes"] == 0

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("interruption", ["stop", "owner_lost"])
def test_blocking_readiness_expires_then_a_retry_races_with_shutdown(interruption):
    async def run():
        readiness = ScriptedReadiness(1.0, blocking=True)
        acceptance = routed_acceptance(readiness)
        async with TestClient(TestServer(create_control_app(acceptance))) as control:

            async def lifecycle(body: dict[str, object]) -> int:
                return (await control.post("/reef/lifecycle", headers=CONTROL_HEADERS, json=body)).status

            assert await lifecycle(command("open", open_deadline_monotonic=time.monotonic() + 0.5)) == 503
            assert readiness.checks == 1
            assert (acceptance.control_revision, acceptance.accepting) == (-1, False)
            readiness.started.clear()
            readiness.blocking = False
            readiness.seconds = 0.3
            opening = asyncio.create_task(lifecycle(command("open")))
            await asyncio.wait_for(readiness.started.wait(), WAIT_SECONDS)
            if interruption == "stop":
                # Commands are serialized: the stop runs once the open finishes, and then it wins.
                assert await lifecycle(command("stop", 1)) == 200
                assert await opening == 200
            else:
                acceptance.owner_lost()
                assert await opening == 409
            assert readiness.checks == 2
            assert await lifecycle(command("open", 2)) == 409
        assert acceptance.stopping and not acceptance.accepting

    asyncio.run(run())


@dataclass
class SocketChild:
    """A running routed child: its control socket, its acceptance and the fake router it routes through."""

    socket_path: Path
    acceptance: RequestAcceptance
    router: FakeSemanticRouter
    #: The provider of every model-list check the child started, and every lifecycle POST it received.
    checks: list[str]
    posts: list[str]
    #: The ``Authorization`` header of every model-list check, "" when absent, in arrival order.
    authorizations: list[str]


@contextlib.asynccontextmanager
async def child_on_socket(
    tmp_path: Path,
    delay_seconds: float,
    timeout_s: float,
    *,
    environ: dict[str, str] | None = None,
    hold: asyncio.Event | None = None,
) -> AsyncIterator[SocketChild]:
    """A routed child whose private control listens on a Unix socket without handler cancellation, as in production.

    Its two targets have separate provider endpoints; each answers a model-list check after ``delay_seconds``,
    and, given ``hold``, not before ``hold`` is set; leaving the context sets it. The child reads credentials
    from ``environ`` (default: none).
    """
    checks: list[str] = []
    posts: list[str] = []
    authorizations: list[str] = []

    def provider(name: str) -> web.Application:
        async def models(request: web.Request) -> web.Response:
            checks.append(name)
            authorizations.append(request.headers.get("Authorization", ""))
            if hold is not None:
                await hold.wait()
            await asyncio.sleep(delay_seconds)
            return await provider_models(request)

        app = web.Application()
        app.router.add_get("/v1/models", models)
        return app

    @web.middleware
    async def count_posts(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        if request.method == "POST":
            posts.append(request.path)
        return await handler(request)

    # A short directory, since a Unix socket path is limited in length; its exit also removes the socket.
    with tempfile.TemporaryDirectory(prefix="reef-ctl-") as directory:
        async with (
            TestServer(provider("student")) as student,
            TestServer(provider("teacher")) as teacher,
            contextlib.AsyncExitStack() as stack,
        ):
            adapter = routing_adapter(
                tmp_path,
                str(student.make_url("")),
                teacher_url=str(teacher.make_url("")),
                timeout_s=timeout_s,
                environ=environ,
            )
            dispatcher = routing_dispatcher(tmp_path)
            stack.callback(dispatcher.close)
            router = await stack.enter_async_context(running_router(adapter.snapshot, timeout_seconds=1))
            lifecycle = LifecycleSettings(
                "deployment",
                "generation",
                "control",
                adapter.snapshot.version,
                selection_token=SELECTION_TOKEN,
                router_config_hash=ROUTER_HASH,
            )
            app = create_app(
                dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings, lifecycle=lifecycle
            )
            # The public application's startup starts the preview client that readiness uses.
            await stack.enter_async_context(TestServer(app))
            control_app = app[CONTROL_APPLICATION]
            control_app.middlewares.append(count_posts)
            runner = web.AppRunner(control_app)
            await runner.setup()
            stack.push_async_callback(runner.cleanup)
            socket_path = Path(directory) / "control.sock"
            await web.UnixSite(runner, str(socket_path)).start()
            if hold is not None:
                # Registered last, so it runs first: held provider checks end before anything else closes.
                stack.callback(hold.set)
            yield SocketChild(socket_path, app[REQUEST_ACCEPTANCE], router, checks, posts, authorizations)


@pytest.mark.integration
@pytest.mark.parametrize("phase", ["provider_check", "preview"])
def test_an_expired_readiness_wave_cannot_open_or_consume_the_next_owners_budget(tmp_path, monkeypatch, phase):
    policy = RoutingDeploymentSettings(deployment_id="unit-routing", selection_timeout_seconds=1)
    controller = RoutingDeploymentController(
        policy,
        ServiceSettings(inference_timeout_s=6).routed_service(),
        FakeRuntime([]),
        registry_root=tmp_path / "registry",
    )

    # Keep each timer that the lifecycle module starts, so the test fires the open's real timer once the phase runs.
    # Only that module's ``asyncio`` name changes: ``asyncio.wait_for`` and aiohttp keep their own timers.
    lifecycle_timers: list[asyncio.Timeout] = []

    def kept_timer(delay: float | None) -> asyncio.Timeout:
        timer = asyncio.timeout(delay)
        lifecycle_timers.append(timer)
        return timer

    monkeypatch.setattr(
        "reef.routing.lifecycle_app.asyncio", SimpleNamespace(**{**vars(asyncio), "timeout": kept_timer})
    )

    async def run() -> None:
        # The provider check or the preview waits for this event.
        hold = asyncio.Event()
        async with child_on_socket(
            tmp_path, delay_seconds=0, timeout_s=6, hold=hold if phase == "provider_check" else None
        ) as child:
            if phase == "preview":
                child.router.hold = hold
            # A far deadline that setup time cannot reach; it and the waits below only stop a failing test.
            client = ReefLifecycleClient(
                child.socket_path, "deployment", "generation", "control", open_timeout_seconds=30
            )
            opening = asyncio.create_task(asyncio.to_thread(client.request, "open"))
            # A held check or preview is recorded before it waits, so the selected phase is now in flight.
            async with asyncio.timeout(10):
                while not (child.router.arrived.is_set() if phase == "preview" else child.checks):
                    await asyncio.sleep(0.01)
            # The deadline passes now: the child's own readiness timer fires and cancels the phase.
            [readiness_timer] = lifecycle_timers
            readiness_timer.reschedule(asyncio.get_running_loop().time())
            with pytest.raises(RoutingControlError) as error:
                await asyncio.wait_for(opening, 10)
            # The child refused the expired open in its reply to the only attempt.
            assert (error.value.status_code, readiness_timer.expired()) == (503, True)
            assert child.posts == ["/reef/lifecycle"]
            if phase == "preview":
                # The deadline cancelled the held preview and closed its connection.
                await asyncio.wait_for(child.router.disconnected.wait(), 5)
            # A readiness that outlived its timer could now finish, and the far deadline would let it open.
            hold.set()

            client.close()
            # Read back the child's authoritative revision before starting a new owner.
            observer = ReefLifecycleClient(child.socket_path, "deployment", "generation", "control")
            try:
                assert (await asyncio.to_thread(observer.request)).to_json() == child.acceptance.status()
            finally:
                observer.close()
            expired_status = child.acceptance.status()
            assert (expired_status["accepting"], expired_status["control_revision"]) == (False, -1)
            # Readiness ran once and stopped in the held phase.
            if phase == "provider_check":
                assert child.checks and set(child.checks) <= {"student", "teacher"}
            else:
                assert set(child.checks) == {"student", "teacher"} and len(child.checks) == 2
            assert len(child.router.previews) == (0 if phase == "provider_check" else 1)

            attempted = len(child.checks)
            previews = len(child.router.previews)
            loop = asyncio.get_running_loop()
            real_loop_time = loop.time

            # Slow, healthy providers share a parallel budget. Count only the new wave.
            def readiness_seconds():
                return (5.8 if len(child.checks) > attempted else 0.0) + 0.8 * (len(child.router.previews) - previews)

            allowance = controller.open_timeout_seconds(child.router.snapshot)
            client = ReefLifecycleClient(
                child.socket_path, "deployment", "generation", "control", open_timeout_seconds=allowance
            )
            clock = SimpleNamespace(monotonic=lambda: time.monotonic() + readiness_seconds())
            with monkeypatch.context() as patches:
                patches.setattr("reef.routing.lifecycle.time", clock)
                patches.setattr("reef.routing.lifecycle_app.time", clock)
                patches.setattr("reef.routing.managed.reef_lifecycle_client.time", clock)
                patches.setattr(loop, "time", lambda: real_loop_time() + readiness_seconds())
                status = await asyncio.to_thread(client.request, "open")
            # The child's own status, read back through the owner's typed wire parser.
            assert (status.accepting, status.control_revision) == (True, 1)
            assert status.to_json() == child.acceptance.status()

            assert child.posts == ["/reef/lifecycle"] * 2
            assert sorted(child.checks[attempted:]) == ["student", "teacher"]
            assert len(child.router.previews) == previews + 1
            client.close()

    asyncio.run(run())


#: A credential the candidate checks below may name: present in the child's startup environment, unused at first.
SPARE_CREDENTIAL = {"SPARE_KEY": "spare-secret"}


def candidate_manifest(child: SocketChild, tmp_path: Path, change: str) -> tuple[Path, str]:
    """Write ``child``'s policy with one ``change`` as a candidate; return its path and snapshot version."""
    targets = child.router.snapshot.targets
    manifest = routing_manifest(targets["student"].url, teacher_url=targets["teacher"].url)
    coding, candidate_targets = manifest["scenarios"]["coding"], manifest["targets"]
    if change in ("spare_credential", "missing_credential"):
        # A new target on the teacher's provider, with a credential of its own.
        variable = "SPARE_KEY" if change == "spare_credential" else "DISTINCTIVE_ABSENT_KEY"
        reviewer = {"provider_model": "teacher-v2", "revision": "r1", "url": targets["teacher"].url}
        candidate_targets["reviewer"] = {**reviewer, "api_key_env": variable}
        coding["targets"].append("reviewer")
    elif change == "unreachable":
        candidate_targets["teacher"]["url"] = "http://127.0.0.1:9"
    elif change == "selector":
        manifest["automatic_model"] = "router-auto"
    elif change == "keyword":
        coding["rules"][0]["keywords"] = ["escalate"]
    path = tmp_path / f"candidate-{change}.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, RoutingSnapshot.load(path).version


def check_body(child: SocketChild, path: Path, version: str, **overrides: object) -> dict[str, object]:
    return {
        "deployment_id": "deployment",
        "generation": "generation",
        "manifest_path": str(path),
        "snapshot_version": version,
        "expected_snapshot_version": child.acceptance.settings.snapshot_version,
        "check_deadline_monotonic": time.monotonic() + 5,
        **overrides,
    }


async def post_check(child: SocketChild, body: object, headers: dict[str, str] = CONTROL_HEADERS) -> tuple[int, str]:
    """POST ``body``, JSON or raw ``bytes``, to the child's candidate check over its socket; no client deadline."""
    payload = {"data": body} if isinstance(body, bytes) else {"json": body}
    async with (
        ClientSession(connector=UnixConnector(path=str(child.socket_path))) as session,
        session.post("http://control" + CANDIDATE_CHECK_PATH, headers=headers, **payload) as response,
    ):
        return response.status, await response.text()


@pytest.mark.integration
def test_candidate_authentication_and_local_rejections_never_probe_or_publish_before_a_valid_check(tmp_path):
    async def run() -> None:
        async with child_on_socket(tmp_path, delay_seconds=0, timeout_s=2, environ=SPARE_CREDENTIAL) as child:
            before = child.acceptance.status()
            assert child.acceptance.publisher is not None
            current = child.acceptance.publisher.current()
            path, version = candidate_manifest(child, tmp_path, "keyword")
            body = check_body(child, path, version)
            assert (await post_check(child, body, headers={}))[0] == 401
            assert (await post_check(child, body, headers={"Authorization": f"Bearer {SERVICE_TOKEN}"}))[0] == 401
            assert (await post_check(child, b"not json"))[0] == 400
            assert (await post_check(child, [body]))[0] == 400
            assert child.checks == []

            assert child.acceptance.status() == before
            path, version = candidate_manifest(child, tmp_path, "spare_credential")
            client = ReefLifecycleClient(child.socket_path, "deployment", "generation", "control")
            expected = str(before["snapshot_version"])
            checked = len(child.posts)
            # The same authenticated client can probe a new target without publishing the candidate.
            await asyncio.to_thread(
                client.check_candidate, str(path), version, expected, deadline=time.monotonic() + 5
            )
            # A variable present at startup is usable although no earlier policy named it; only its provider sees it.
            # The checks run concurrently, so compare each provider with the credential that its request carried.
            assert sorted(zip(child.checks, child.authorizations, strict=True)) == [
                ("student", ""),
                ("teacher", ""),
                ("teacher", "Bearer spare-secret"),
            ]
            # Not a command: no revision, publication, admission change or preview, and nothing kept.
            assert client.revision == 0 and child.acceptance.status() == before
            assert child.acceptance.publisher.current() is current and child.router.previews == []
            with pytest.raises(RoutingControlError, match="another current snapshot") as error:
                await asyncio.to_thread(
                    client.check_candidate, str(path), version, "sha256:" + "0" * 64, deadline=time.monotonic() + 5
                )
            assert (error.value.status_code, error.value.retryable, client.revision) == (409, False, 0)

            assert child.posts[checked:] == [CANDIDATE_CHECK_PATH] * 2
            assert child.acceptance.status() == before and child.acceptance.publisher.current() is current
            assert len(child.checks) == 3
            client.close()

    asyncio.run(run())


CANDIDATE_ACTIONS = (
    "missing_credential",
    "selector",
    "digest",
    "file",
    "stale",
    "generation",
    "field",
    "type",
    "overflow",
    "expired",
    "valid",
)


@pytest.mark.property
@property_settings(max_examples=6, deadline=None)
@given(
    st.lists(st.sampled_from(CANDIDATE_ACTIONS), min_size=1, max_size=7),
    st.text(alphabet="0123456789abcdef", min_size=1, max_size=64),
    st.sampled_from([True, None, 0, -1, "tomorrow", []]),
)
@example(CANDIDATE_ACTIONS, "0" * 64, True)
@example(["valid", "expired", "valid", "missing_credential", "valid"], "wrong", None)
def test_candidate_histories_preserve_the_serving_policy_and_only_probe_after_local_validation(
    history, suffix, invalid_deadline
):
    async def run(tmp_path):
        async with child_on_socket(tmp_path, delay_seconds=0, timeout_s=2, environ=SPARE_CREDENTIAL) as child:
            before = child.acceptance.status()
            current = child.acceptance.publisher.current()
            wrong = "sha256:" + suffix
            rejection = "routing candidate rejected"
            cases = {
                "missing_credential": ({}, 409, rejection),
                "selector": ({}, 409, rejection),
                "digest": ({"snapshot_version": wrong}, 409, rejection),
                "file": ({"manifest_path": "/missing/distinctive.json"}, 409, rejection),
                "stale": ({"expected_snapshot_version": wrong}, 409, "another current snapshot"),
                "generation": ({"generation": "other"}, 409, "identity mismatch"),
                "field": ({"control_revision": 1}, 400, "invalid routing candidate check fields"),
                "type": ({"check_deadline_monotonic": invalid_deadline}, 400, "check_deadline_monotonic"),
                "overflow": ({"check_deadline_monotonic": 10**1000}, 400, "check_deadline_monotonic"),
                "expired": ({"check_deadline_monotonic": 1.0}, 503, "deadline passed"),
                "unreachable": ({}, 503, "target_unavailable"),
                "valid": ({}, 200, "snapshot_version"),
            }
            for step, action in enumerate([*history, "unreachable"], 1):
                change = action if action in {"missing_credential", "selector", "unreachable"} else "spare_credential"
                path, version = candidate_manifest(child, tmp_path, change)
                overrides, status, reason = cases[action]
                checkpoint = len(child.checks)
                answer_status, text = await post_check(child, check_body(child, path, version, **overrides))
                assert (answer_status, reason in text) == (status, True), text
                assert (
                    "distinctive" not in text.casefold() and str(tmp_path) not in text and "spare-secret" not in text
                )
                assert child.acceptance.status() == before and child.acceptance.publisher.current() is current
                assert child.posts == [CANDIDATE_CHECK_PATH] * step and not child.router.previews
                if action == "valid":
                    assert json.loads(text) == {"snapshot_version": version}
                    assert sorted(child.checks[checkpoint:]) == ["student", "teacher", "teacher"]
                elif action == "unreachable":
                    assert set(child.checks[checkpoint:]) <= {"student"}
                else:
                    assert len(child.checks) == checkpoint

    with tempfile.TemporaryDirectory() as root:
        asyncio.run(run(Path(root)))


@pytest.mark.integration
@pytest.mark.parametrize("interruption", ["stop", "publication", "deadline"])
def test_an_overtaken_candidate_cannot_roll_back_a_command_or_block_the_next_check(tmp_path, interruption):
    async def run() -> None:
        # The first provider holds the check's model-list request until the test releases it.
        hold = asyncio.Event()
        async with child_on_socket(
            tmp_path,
            delay_seconds=0,
            timeout_s=5 if interruption == "deadline" else 2,
            environ=SPARE_CREDENTIAL,
            hold=hold,
        ) as child:
            path, version = candidate_manifest(child, tmp_path, "spare_credential")
            deadline = time.monotonic() + (1.5 if interruption == "deadline" else 30)
            body = check_body(child, path, version, check_deadline_monotonic=deadline)
            checking = asyncio.create_task(post_check(child, body))

            async def held() -> None:
                while not child.checks:
                    if checking.done():
                        raise AssertionError(f"candidate check finished before reaching provider: {checking.result()}")
                    await asyncio.sleep(0.01)

            # The timeouts here only stop a failing test; nothing waits for them to pass.
            await asyncio.wait_for(held(), 10)
            client = ReefLifecycleClient(child.socket_path, "deployment", "generation", "control")
            if interruption == "stop":
                assert (await asyncio.wait_for(asyncio.to_thread(client.request, "stop"), 10)).stopping
            elif interruption == "publication":
                published, published_version = candidate_manifest(child, tmp_path, "keyword")
                publication = {
                    "manifest_path": str(published),
                    "snapshot_version": published_version,
                    "router_config_hash": "2" * 64,
                    "expected_snapshot_version": child.acceptance.settings.snapshot_version,
                }
                activating = asyncio.to_thread(client.request, "activate", publication=publication)
                assert (await asyncio.wait_for(activating, 10)).snapshot_version == published_version
            if interruption != "deadline":
                # The command finished while a provider still held the check: the check took no command lock.
                assert not checking.done()
                hold.set()
            answer_status, text = await asyncio.wait_for(checking, 10)
            if interruption == "deadline":
                assert (answer_status, text) == (503, "routing candidate check deadline passed")
            else:
                assert answer_status == 409, text

            hold.set()
            settled = child.acceptance.status()
            assert (await asyncio.to_thread(client.request)).to_json() == settled
            status, text = await post_check(child, check_body(child, path, version))
            if interruption == "stop":
                assert status == 409 and "terminal" in text
            else:
                assert status == 200 and json.loads(text) == {"snapshot_version": version}
            assert child.acceptance.status() == settled
            assert not child.router.previews
            client.close()

    asyncio.run(run())
