"""Clients call Reef directly; automatic requests select through one routing preview.

The router here is ``FakeSemanticRouter``, a fake preview listener on
loopback, and the provider is a deterministic local aiohttp app. No Docker or
Semantic Router process runs. These tests check what Reef sends, when it calls
each side, and what it records; they say nothing about the real router's
answers.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import pytest
import yaml
from aiohttp import ClientResponse, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from multidict import CIMultiDict

from reef.config.settings import ServiceSettings
from reef.control.api.app import CONTROL_APPLICATION, create_app
from reef.control.dispatcher import Dispatcher
from reef.core.http.errors import translate_error, translate_model_error
from reef.core.http.web import MAX_REQUEST_BYTES
from reef.core.http.wire import ROLLOUT_HEADER
from reef.deploy.server.startup import build_app
from reef.routing.adapter import RoutingAdapter
from reef.routing.lifecycle import LifecycleSettings
from reef.routing.lifecycle_app import REQUEST_ACCEPTANCE
from reef.routing.manifest import PREVIEW_BODY_LIMIT_BYTES, RoutingRequestError, RoutingSnapshot, check_policy_change
from reef.routing.preview import EXPECTED_HASH_HEADER
from tests.routing.routing_fakes import (
    OPEN_DEADLINE,
    ROUTER_HASH,
    SELECTION_TOKEN,
    SERVICE_TOKEN,
    FakeSemanticRouter,
    routing_dispatcher,
    routing_headers,
    running_router,
)
from tests.support.polling import WAIT_SECONDS

NEW_ROUTER_HASH = "2" * 64
CONTROL_HEADERS = {"Authorization": "Bearer control"}
PROVIDER_MODELS = {"student": "student-v1", "teacher": "teacher-v2", "math-student": "math-v1", "retired": "old-v0"}


def write_manifest(
    path: Path,
    provider_url: str,
    *,
    keyword: str = "reef_teacher_required",
    domain: bool = False,
    default: str = "student",
) -> Path:
    """Two Scenarios sharing a teacher; the coding Scenario also lists a disabled target.

    With ``domain``, each Scenario also has a ``math_request`` domain rule for the teacher, after any keyword
    rule. Its classifier names a directory that does not exist: serving requests never reads it.
    """
    targets = {
        target_id: {"provider_model": model, "revision": "r1", "url": provider_url, "enabled": target_id != "retired"}
        for target_id, model in PROVIDER_MODELS.items()
    }
    domain_rules = [{"name": "math_request", "domains": ["math"], "target": "teacher"}] if domain else []
    deployment: dict[str, object] = {"semantic_router_image": "semantic-router@sha256:" + "a" * 64}
    if domain:
        deployment["domain_classifier"] = {
            "model_directory": "/nonexistent/reef-domain-classifier",
            "threshold": 0.5,
            "files": {
                name: "sha256:" + digit * 64
                for name, digit in zip(
                    ("config.json", "tokenizer.json", "model.safetensors", "category_mapping.json"),
                    "1234",
                    strict=True,
                )
            },
        }
    manifest = {
        "schema_version": 2,
        "automatic_model": "auto",
        "targets": targets,
        "scenarios": {
            "coding": {
                "default_target": default,
                "targets": ["student", "teacher", "retired"],
                "rules": [{"name": "teacher_requested", "keywords": [keyword], "target": "teacher"}, *domain_rules],
            },
            "math": {"default_target": "math-student", "targets": ["math-student", "teacher"], "rules": domain_rules},
        },
        "deployment": deployment,
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@dataclass
class Provider:
    """A deterministic CPU provider for every target: its request handlers, not a server.

    ``models`` lists every ``PROVIDER_MODELS`` value. ``chat`` appends each request body to ``received``, in
    arrival order, and answers whatever model it names: with ``"stream": true`` one SSE delta ``a`` and
    ``[DONE]``, otherwise one ``answer`` message. The aiohttp server that mounts these handlers owns the
    connections.
    """

    received: list[dict[str, object]] = field(default_factory=list)

    async def models(self, request: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": model} for model in PROVIDER_MODELS.values()]})

    async def chat(self, request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        self.received.append(payload)
        if payload.get("stream") is True:
            response = web.StreamResponse(
                headers={
                    "Content-Type": "text/event-stream",
                    "x-reef-agent-record-id": "provider-record",
                    "x-reef-artifact-id": "provider-artifact",
                }
            )
            await response.prepare(request)
            await response.write(b'data: {"id":"chat-1","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n')
            await response.write(b"data: [DONE]\n\n")
            return response
        return web.json_response({"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]})


@dataclass(frozen=True)
class RoutedService:
    """A running routed Reef app and what ``routed_service`` assembled it from.

    ``client`` reaches the public app and ``control`` its private control app, or is None when unmanaged.
    ``router`` is the fake preview listener; ``provider`` serves every target at ``provider_url``.
    ``adapter`` is the adapter the app started with; a later publication may replace the app's.
    ``dispatcher`` stores the records. ``routed_service`` starts and closes all of them; this value owns
    none. ``records(scenario)`` replays that Scenario's stored payloads, or is empty if it is not loaded;
    ``chat`` posts one chat completion with the routing headers and returns its status, text and headers;
    ``lifecycle`` posts one control command and raises ``RuntimeError`` when unmanaged.
    """

    client: TestClient
    #: The private control application, here over loopback TCP for the test; production serves it on a socket.
    control: TestClient | None
    router: FakeSemanticRouter
    provider: Provider
    provider_url: str
    adapter: RoutingAdapter
    dispatcher: Dispatcher

    def records(self, scenario: str = "coding") -> list[Mapping[str, Any]]:
        loaded = self.dispatcher.lifecycle.registry.get_loaded(scenario)
        return [] if loaded is None else [record.payload for record in loaded.records.replay(scenario)]

    async def chat(self, body: object, **headers: str) -> tuple[int, str, Mapping[str, str]]:
        response = await self.client.post("/v1/chat/completions", headers={**routing_headers(), **headers}, json=body)
        return response.status, await response.text(), response.headers

    async def lifecycle(self, body: Mapping[str, object]) -> ClientResponse:
        if self.control is None:
            raise RuntimeError("this routed service is not managed")
        return await self.control.post("/reef/lifecycle", headers=CONTROL_HEADERS, json=body)


@contextlib.asynccontextmanager
async def routed_service(
    tmp_path: Path,
    *,
    managed: bool = False,
    keyword: str = "reef_teacher_required",
    timeout_seconds: int = 5,
    reply_changes: Mapping[str, object] | None = None,
    domain: bool = False,
    default: str = "student",
    unpublished: bool = False,
    provider_chat: Callable[[web.Request], Awaitable[web.StreamResponse]] | None = None,
) -> AsyncIterator[RoutedService]:
    """Start a provider, a fake router and a routed Reef; ``managed`` adds the private lifecycle control."""
    provider = Provider()
    # Pinned requests may exceed the router's 10 MiB preview limit; the provider accepts them like Reef does.
    provider_app = web.Application(client_max_size=MAX_REQUEST_BYTES)
    provider_app.router.add_get("/v1/models", provider.models)
    provider_app.router.add_post("/v1/chat/completions", provider.chat if provider_chat is None else provider_chat)
    async with TestServer(provider_app) as provider_server:
        url = str(provider_server.make_url("")).rstrip("/")
        path = write_manifest(tmp_path / "routing.json", url, keyword=keyword, domain=domain, default=default)
        adapter = RoutingAdapter.from_manifest(
            path, router_config_hash=None if unpublished else ROUTER_HASH, environ={}
        )
        dispatcher = routing_dispatcher(tmp_path)
        lifecycle = None
        if managed:
            lifecycle = LifecycleSettings.load(
                control_file(
                    tmp_path,
                    deployment_id="deployment",
                    generation="generation",
                    snapshot_version=adapter.snapshot.version,
                    selection_token=SELECTION_TOKEN,
                    body_timeout_seconds=5,
                    **({} if unpublished else {"router_config_hash": ROUTER_HASH}),
                )
            )
        try:
            async with running_router(adapter.snapshot, timeout_seconds=timeout_seconds) as router:
                router.reply_changes = dict(reply_changes or {})
                app = create_app(
                    dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings, lifecycle=lifecycle
                )
                async with TestClient(TestServer(app)) as client, contextlib.AsyncExitStack() as stack:
                    control = None
                    if managed:
                        control = await stack.enter_async_context(TestClient(TestServer(app[CONTROL_APPLICATION])))
                    if control is not None and not unpublished:
                        # Opening previews every Scenario under the published runtime first.
                        opened = await control.post("/reef/lifecycle", headers=CONTROL_HEADERS, json=command("open"))
                        assert opened.status == 200, await opened.text()
                    yield RoutedService(client, control, router, provider, url, adapter, dispatcher)
        finally:
            dispatcher.close()


def command(action: str, revision: int = 0, **fields: object) -> dict[str, object]:
    return {
        "deployment_id": "deployment",
        "generation": "generation",
        "control_revision": revision,
        "action": action,
        **({"open_deadline_monotonic": OPEN_DEADLINE} if action == "open" else {}),
        **fields,
    }


def user_message(text: str) -> list[dict[str, object]]:
    return [{"role": "user", "content": text}]


REQUEST: dict[str, object] = {
    "model": "auto",
    "messages": [
        {"role": "system", "content": "be brief"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "x"}}],
        },
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "user", "content": "please answer"},
    ],
    "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    "temperature": 0.3,
    "max_tokens": 7,
    "metadata": {"caller": "kept", "routing": {"target_id": "forged"}},
}


def receipt_of(text: str, headers: Mapping[str, str], stream: bool) -> str:
    if not stream:
        return headers["x-reef-agent-record-id"]
    assert "x-reef-agent-record-id" not in headers and "x-reef-artifact-id" not in headers
    assert text.endswith("data: [DONE]\n\n")
    [receipt] = [
        json.loads(line.removeprefix("data: "))["reef"]["agent_record_id"]
        for line in text.splitlines()
        if line.startswith("data: {") and '"reef"' in line
    ]
    return receipt


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(
    actions=st.lists(
        st.tuples(st.sampled_from(["auto", "teacher", "student"]), st.booleans(), st.booleans()),
        min_size=1,
        max_size=5,
    )
)
@example(actions=[("auto", False, False), ("auto", True, False), ("teacher", True, False), ("auto", True, True)])
def test_automatic_and_pinned_chat_histories_bind_every_preview_provider_call_and_receipt(
    actions: list[tuple[str, bool, bool]],
) -> None:
    async def run(tmp_path: Path) -> None:
        async with routed_service(tmp_path) as service:
            expected = []
            previews = 0
            receipts = []
            for model, match, stream in actions:
                text = "reef_teacher_required" if match else "please answer"
                body = json.loads(json.dumps({**REQUEST, "model": model}))
                body["messages"][-1]["content"] = text
                if stream:
                    body.update(stream=True, messages=user_message(text))
                status, response, headers = await service.chat(body)
                assert status == 200, response
                if model == "auto":
                    target, reason, rule = (
                        ("teacher", "rule", "teacher_requested") if match else ("student", "default", "default")
                    )
                    previews += 1
                    router_headers, sent = service.router.selections[-1]
                    assert router_headers["Authorization"] == f"Bearer {SELECTION_TOKEN}"
                    assert router_headers[EXPECTED_HASH_HEADER] == ROUTER_HASH
                    assert sent == {"model": "reef-entrypoint/coding", "messages": user_message(text)}
                    assert SERVICE_TOKEN not in json.dumps(router_headers)
                else:
                    target, reason, rule = model, "explicit_pin", None
                assert len(service.router.selections) == previews
                expected.append({**body, "model": PROVIDER_MODELS[target]})
                assert service.provider.received == expected
                receipt = receipt_of(response, headers, stream)
                assert receipt not in receipts
                receipts.append(receipt)
                loaded = service.dispatcher.lifecycle.registry.get_loaded("coding")
                assert loaded is not None
                stored = list(loaded.records.replay("coding"))
                assert [entry.agent_record_id for entry in stored] == receipts
                record = stored[-1].payload
                assert record["model"] == PROVIDER_MODELS[target]
                assert record["metadata"]["caller"] == "kept"
                routing = record["metadata"]["routing"]
                assert (routing["target_id"], routing["reason"], routing["rule_name"]) == (target, reason, rule)
                assert routing["original_selector"] == model
                assert routing["snapshot_version"] == service.adapter.snapshot.version
                assert routing["router_config_hash"] == (ROUTER_HASH if model == "auto" else None)

            for stream in {stream for _, _, stream in actions}:
                references = [
                    receipt for receipt, action in zip(receipts, actions, strict=True) if action[2] == stream
                ]
                report = await service.client.post(
                    "/reef/report",
                    headers=routing_headers(),
                    json={"score": int(not stream), "references": references},
                )
                assert report.status == 200, await report.text()

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


@pytest.mark.integration
def test_domain_feedback_is_scoped_to_the_originating_scenario_across_mixed_streams(tmp_path: Path) -> None:
    async def run() -> None:
        async with routed_service(tmp_path, managed=True, domain=True) as service:
            # (Scenario, prediction, text, stream) -> (target, reason, rule)
            cases = [
                ("coding", "math", "solve x squared equals four", False, ("teacher", "rule", "math_request")),
                ("coding", "math", "solve x squared equals four", True, ("teacher", "rule", "math_request")),
                # An earlier keyword rule outranks a later domain rule that also matches.
                ("coding", "math", "reef_teacher_required solve it", False, ("teacher", "rule", "teacher_requested")),
                ("coding", "biology", "explain photosynthesis", False, ("student", "default", "default")),
                ("math", "math", "solve x squared equals four", True, ("teacher", "rule", "math_request")),
                ("math", "biology", "explain photosynthesis", False, ("math-student", "default", "default")),
            ]
            receipts: dict[str, list[str]] = {"coding": [], "math": []}
            for scenario, prediction, text, stream, _ in cases:
                service.router.predicted_domain = prediction
                body = {"model": "auto", "stream": stream, "messages": user_message(text)}
                status, response_text, headers = await service.chat(body, **{"x-reef-scenario": scenario})
                assert status == 200, response_text
                receipts[scenario].append(receipt_of(response_text, headers, stream))
            # A pin still bypasses the router, whatever the classifier would predict.
            previews = len(service.router.selections)
            pin = {"model": "teacher", "messages": user_message("solve")}
            pinned = await service.chat(pin, **{"x-reef-scenario": "math"})
            assert pinned[0] == 200 and len(service.router.selections) == previews

            assert previews == len(cases)
            assert len(set(receipts["coding"] + receipts["math"])) == len(cases)
            assert [body["model"] for body in service.provider.received] == [
                PROVIDER_MODELS[outcome[0]] for *_, outcome in cases
            ] + ["teacher-v2"]
            for scenario in ("coding", "math"):
                expected = [outcome for name, *_, outcome in cases if name == scenario]
                routing = [record["metadata"]["routing"] for record in service.records(scenario)]
                selected = routing[: len(expected)]
                assert [(item["target_id"], item["reason"], item["rule_name"]) for item in selected] == expected
                assert all(item["router_config_hash"] == ROUTER_HASH for item in selected)
                assert all(item["policy_id"] == "static" for item in routing)

                loaded = service.dispatcher.lifecycle.registry.get_loaded(scenario)
                assert loaded is not None
                persisted = [entry.agent_record_id for entry in loaded.records.replay(scenario)]
                assert persisted == receipts[scenario] + (
                    [pinned[2]["x-reef-agent-record-id"]] if scenario == "math" else []
                )
                report = await service.client.post(
                    "/reef/report",
                    headers={**routing_headers(), "x-reef-scenario": scenario},
                    json={"score": 1, "references": receipts[scenario]},
                )
                assert report.status == 200, await report.text()
            foreign = await service.client.post(
                "/reef/report",
                headers={**routing_headers(), "x-reef-scenario": "math"},
                json={"score": 1, "references": receipts["coding"][:1]},
            )
            assert foreign.status == 400

            reverse = await service.client.post(
                "/reef/report", headers=routing_headers(), json={"score": 0, "references": receipts["math"]}
            )
            assert reverse.status == 400

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("rollout", ["1", "TrUe"])
def test_routed_rollout_calls_are_refused_before_selection(tmp_path: Path, managed: bool, rollout: str) -> None:
    async def run() -> None:
        async with routed_service(tmp_path, managed=managed) as service:
            status, text, headers = await service.chat(REQUEST, **{ROLLOUT_HEADER: rollout})
            assert status == 400 and "unsupported_rollout" in text
            assert service.router.selections == [] and service.provider.received == []
            assert "x-reef-agent-record-id" not in headers
            assert service.dispatcher.scenarios.list() == ()

            accepted, _, _ = await service.chat(REQUEST)
            assert accepted == 200
            assert len(service.router.selections) == len(service.provider.received) == 1

    asyncio.run(run())


@pytest.mark.integration
def test_rejected_public_routes_and_invalid_chats_remain_side_effect_free_through_owner_loss(tmp_path: Path) -> None:
    refused_requests: list[tuple[list[tuple[str, str | None]], bytes | None, int, str]] = [
        ([("x-reef-routing-version", "forged")], None, 400, "reserved_header"),
        ([("x-selected-model", "teacher")], None, 400, "reserved_header"),
        ([("x-reef-sr-decision", "teacher_requested")], None, 400, "reserved_header"),
        ([("x-reef-scenario", "math")], None, 400, "duplicate_header"),
        ([("x-reef-artifact-id", "artifact-1")], None, 400, "release_pin"),
        ([("x-reef-scenario", None), ("x-reef-scenario", "unknown")], None, 403, "unknown_scenario"),
        ([("x-reef-scenario", None)], None, 400, "missing_scenario"),
        ([], b'{"model":"math-student","messages":[{"role":"user","content":"x"}]}', 403, "target_not_allowed"),
        ([], b'{"model":"retired","messages":[{"role":"user","content":"x"}]}', 503, "target_unavailable"),
        ([], b'{"model":"student-v1","messages":[{"role":"user","content":"x"}]}', 400, "unknown_target"),
        ([], b'{"model":"reef-entrypoint/coding","messages":[]}', 400, "unknown_target"),
        ([], b'{"model":"auto","model":"teacher","messages":[]}', 400, "repeated keys"),
        ([], b'{"model":"auto","messages":[],"temperature":NaN}', 400, "non-finite"),
        ([], b'{"model":"auto","messages":[{"role":"user","content":"x"}],"x":1e999}', 400, "non-finite"),
        ([], b'["model"]', 400, "one JSON object"),
    ]

    refused_routes = [
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/reef/records"),
        ("POST", "/reef/scenarios/coding/evaluation/v1/chat/completions"),
        ("POST", "/reef/scenarios/coding/evaluations"),
        ("GET", "/reef/scenarios/coding/evaluations"),
        ("GET", "/reef/scenarios/coding/evaluations/id"),
        ("POST", "/reef/scenarios/coding/artifacts"),
        ("POST", "/reef/scenarios/coding/artifacts/artifact-1/v1/chat/completions"),
        ("POST", "/reef/scenarios/coding/update"),
        ("POST", "/reef/scenarios/coding/models/judge/v1/chat/completions"),
        ("GET", "/reef/scenarios/coding/samples"),
        ("GET", "/reef/scenarios/coding/buffer"),
        ("POST", "/reef/scenarios/coding/buffer/insert"),
        ("POST", "/reef/scenarios/coding/buffer/remove"),
        ("GET", "/reef/lifecycle"),
        ("POST", "/reef/lifecycle"),
    ]

    async def run() -> None:
        async with routed_service(tmp_path, managed=True) as service:
            for headers, body, status, code in refused_requests:
                sent = CIMultiDict({**routing_headers(), "Content-Type": "application/json"})
                for name, value in headers:
                    if value is None:
                        sent.popall(name)
                    else:
                        sent.add(name, value)
                data = body or b'{"model":"auto","messages":[{"role":"user","content":"x"}]}'
                response = await service.client.post("/v1/chat/completions", headers=sent, data=data)
                text = await response.text()
                assert response.status == status, (headers, body, text)
                assert code in text, (headers, body, text)
                assert service.provider.received == [] and service.router.selections == []
                assert "x-reef-agent-record-id" not in response.headers
                assert service.dispatcher.scenarios.list() == ()

            for method, path in refused_routes:
                response = await service.client.request(
                    method, path, headers=routing_headers(), json={"model": "auto"}
                )
                assert response.status == 404, (method, path)
                body = await response.json()
                assert body["error"]["code"] == "not_found" and body["request_id"] == response.headers["X-Request-ID"]
                # The lifecycle stays private even with its own token; on public TCP that token opens nothing.
                control = await service.client.request(method, path, headers=CONTROL_HEADERS, json={})
                assert control.status == 401, (method, path)
            # Unsupported writes keep the 404 JSON envelope even while managed admission is stopping.
            service.client.app[REQUEST_ACCEPTANCE].owner_lost()
            stopping = await service.client.post("/reef/lifecycle", headers=routing_headers(), json={})
            assert stopping.status == 404
            stopping_body = await stopping.json()
            assert stopping_body["error"]["code"] == "not_found"
            assert stopping_body["request_id"] == stopping.headers["X-Request-ID"]
            assert service.provider.received == [] and service.router.selections == []
            assert service.dispatcher.scenarios.list() == ()
            assert (await service.client.get("/healthz")).status == 200

            assert (await service.chat(REQUEST))[0] == 503
            assert not service.records() and not service.provider.received

    asyncio.run(run())


@pytest.mark.integration
def test_failed_previews_are_isolated_from_local_size_checks_pins_and_later_selections(tmp_path: Path) -> None:
    async def run() -> None:
        async with routed_service(tmp_path) as service:
            large = {"model": "auto", "messages": user_message("x" * PREVIEW_BODY_LIMIT_BYTES)}
            status, text, _ = await service.chat(large)
            assert status == 413 and text.startswith("routing_input_too_large")
            assert service.router.selections == [] and service.provider.received == []
            assert service.records() == []

            for index, (failure, changes, status, code) in enumerate(
                (
                    ((429, "OVERLOADED"), {}, 429, "routing_overloaded"),
                    (None, {"selected_model": "math-student"}, 502, "routing_selection"),
                ),
                1,
            ):
                service.router.failure, service.router.reply_changes = failure, dict(changes)
                response_status, text, _ = await service.chat({"model": "auto", "messages": user_message("x")})
                assert response_status == status
                assert text.startswith(code) and "fake router error" not in text
                assert len(service.router.selections) == index
                assert service.provider.received == [] and service.records() == []

            # Even while previews return a foreign target, the same oversized request can pin.
            status, text, _ = await service.chat({**large, "model": "student"})
            assert status == 200, text
            assert len(service.provider.received) == 1 and len(service.router.selections) == 2

            service.router.reply_changes.clear()
            assert (await service.chat(REQUEST))[0] == 200
            assert len(service.router.selections) == 3
            assert [record["metadata"]["routing"]["reason"] for record in service.records()] == [
                "explicit_pin",
                "default",
            ]

    asyncio.run(run())


@pytest.mark.integration
def test_policy_can_drain_a_cancelled_preview_while_an_error_response_is_still_sending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        sending, finish = asyncio.Event(), asyncio.Event()
        write_eof = web.Response.write_eof

        async def hold_error_response(response: web.Response, data: bytes = b"") -> None:
            if response.status == 400 and response.text and response.text.startswith("unknown_target:"):
                sending.set()
                await finish.wait()
            await write_eof(response, data)

        monkeypatch.setattr(web.Response, "write_eof", hold_error_response)
        # The preview's own timeout must not close the connection in place of the cancellation.
        preview_timeout = 2 * int(WAIT_SECONDS)
        async with (
            routed_service(tmp_path, managed=True, timeout_seconds=preview_timeout) as service,
            asyncio.timeout(WAIT_SECONDS),
        ):
            service.router.hold = asyncio.Event()
            request = asyncio.create_task(service.chat({"model": "auto", "messages": user_message("x")}))
            await asyncio.wait_for(service.router.arrived.wait(), WAIT_SECONDS)
            invalid = asyncio.create_task(service.chat({"model": "unknown", "messages": user_message("hello")}))
            try:
                await sending.wait()
                closed = await service.lifecycle(command("close_policy", 1))
                state = await closed.json()

                assert state["active_requests"] == 2 and state["pending_selections"] == 1
                # Dropping the client connection cancels Reef's handler (TestServer cancels on disconnect).
                request.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await request
                await asyncio.wait_for(service.router.disconnected.wait(), 5)
                service.router.hold.set()
                assert service.client.app[REQUEST_ACCEPTANCE].status()["pending_selections"] == 0

                assert service.client.app[REQUEST_ACCEPTANCE].status()["active_requests"] == 1
            finally:
                finish.set()
                status, text, _ = await invalid
            assert status == 400 and text.startswith("unknown_target:")
            assert service.provider.received == [] and service.records() == []

            reopened = await service.lifecycle(command("open", 2, policy_close_revision=1))
            assert reopened.status == 200, await reopened.text()
            assert (await service.chat(REQUEST))[0] == 200
            assert len(service.records()) == len(service.provider.received) == 1

    asyncio.run(run())


async def slow_upload(started: asyncio.Event, finish: asyncio.Event, body: bytes, split: int) -> AsyncIterator[bytes]:
    yield body[:split]
    started.set()
    await finish.wait()
    yield body[split:]


async def start_slow_chat(
    service: RoutedService, body: bytes, split: int
) -> tuple[asyncio.Task[ClientResponse], asyncio.Event]:
    """A chat request that Reef has admitted while its upload stops after the first bytes until ``finish`` is set.

    The client having sent bytes does not mean Reef has read the headers, so this waits for Reef's own
    admission, which fixes the request's routing policy.
    """
    started, finish = asyncio.Event(), asyncio.Event()
    request = asyncio.create_task(
        service.client.post(
            "/v1/chat/completions",
            headers={**routing_headers(), "Content-Type": "application/json"},
            data=slow_upload(started, finish, body, split),
        )
    )
    acceptance = service.client.app[REQUEST_ACCEPTANCE]
    async with asyncio.timeout(WAIT_SECONDS):
        await started.wait()
        while not acceptance.active:
            await asyncio.sleep(0.01)
    return request, finish


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(action=st.sampled_from(["close", "close_policy", "publish"]), split=st.integers(1, 50))
@example(action="publish", split=10)
@example(action="close", split=10)
@example(action="close_policy", split=10)
def test_upload_keeps_its_admitted_policy_across_publication_at_any_body_split(action: str, split: int) -> None:
    async def run(tmp_path: Path) -> None:
        async with routed_service(tmp_path, managed=True) as service:
            new_path = write_manifest(tmp_path / "new.json", service.provider_url, keyword="escalate")
            body = json.dumps(
                {"model": "auto", "messages": user_message("x" if action == "publish" else "escalate")}
            ).encode()
            request, finish = await start_slow_chat(service, body, split)

            if action == "publish":
                # Publish directly, bypassing the drain check, to show what the request captured at admission.
                publisher = service.client.app[REQUEST_ACCEPTANCE].publisher
                assert publisher is not None
                publisher.publish(str(tmp_path / "routing.json"), service.adapter.snapshot.version, NEW_ROUTER_HASH)
                service.router.runtime_hash = NEW_ROUTER_HASH
                finish.set()
                response = await request
                # The admitted request asked for the runtime it captured, which the router no longer runs.
                assert response.status == 503
                assert (await response.text()).startswith("routing_runtime_changed")
                assert service.router.selections[0][0][EXPECTED_HASH_HEADER] == ROUTER_HASH
                assert service.provider.received == []
                status, text, _ = await service.chat(json.loads(body))
                assert status == 200, text
                assert service.router.selections[1][0][EXPECTED_HASH_HEADER] == NEW_ROUTER_HASH
                [record] = service.records()
                assert record["metadata"]["routing"]["router_config_hash"] == NEW_ROUTER_HASH

                return
            closed = await service.lifecycle(command(action, 1))
            state = await closed.json()
            assert state["active_requests"] == state["pending_selections"] == 1
            scope = {"policy_close_revision": 1} if action == "close_policy" else {}
            activation = {
                "manifest_path": str(new_path),
                "snapshot_version": RoutingSnapshot.load(new_path).version,
                "router_config_hash": NEW_ROUTER_HASH,
                "expected_snapshot_version": service.adapter.snapshot.version,
            }
            refused = await service.lifecycle(command("activate", 2, **activation, **scope))
            assert refused.status == 409
            assert not service.router.selections
            service.router.hold = asyncio.Event()
            finish.set()
            await asyncio.wait_for(service.router.arrived.wait(), WAIT_SECONDS)
            refused = await service.lifecycle(command("activate", 2, **activation, **scope))
            assert refused.status == 409
            service.router.hold.set()
            response = await request
            assert response.status == 200, await response.text()
            [(router_headers, sent)] = service.router.selections
            assert router_headers[EXPECTED_HASH_HEADER] == ROUTER_HASH
            assert sent["messages"] == user_message("escalate")
            # The admitted request kept the old policy, which has no "escalate" rule.
            [record] = service.records()
            routing = record["metadata"]["routing"]
            assert (routing["target_id"], routing["snapshot_version"]) == ("student", service.adapter.snapshot.version)
            activated = await service.lifecycle(command("activate", 3, **activation, **scope))
            assert activated.status == 200, await activated.text()
            state = await activated.json()
            assert state["snapshot_version"] == activation["snapshot_version"]
            assert state["router_config_hash"] == NEW_ROUTER_HASH and state["active_requests"] == 0
            # Reopening previews every Scenario under the new runtime; the router still runs the old one.
            assert (await service.lifecycle(command("open", 4, **scope))).status == 503
            service.router.snapshot = RoutingSnapshot.load(new_path)
            service.router.runtime_hash = NEW_ROUTER_HASH
            reopened = await service.lifecycle(command("open", 5, **scope))
            assert reopened.status == 200, await reopened.text()
            assert (await reopened.json())["accepting"] is True

            assert (await service.chat(json.loads(body)))[0] == 200
            old, new = service.records()
            assert old == record
            latest = new["metadata"]["routing"]
            assert (latest["target_id"], latest["snapshot_version"], latest["router_config_hash"]) == (
                "teacher",
                activation["snapshot_version"],
                NEW_ROUTER_HASH,
            )

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))


async def switch_policy_during_generation(service: RoutedService, manifest: Path) -> str:
    """Close, publish and reopen while a stream and a JSON request have bound their V1 handlers."""
    closed = await service.lifecycle(command("close_policy", 1))
    assert closed.status == 200, await closed.text()
    state = await closed.json()
    assert not state["accepting"] and state["active_requests"] == 2 and state["pending_selections"] == 0
    status, text, _ = await service.chat({"model": "auto", "messages": user_message("not admitted")})
    assert status == 503 and "not accepting requests" in text
    service.router.snapshot = RoutingSnapshot.load(manifest)
    service.router.runtime_hash = NEW_ROUTER_HASH
    activated = await service.lifecycle(
        command(
            "activate",
            2,
            policy_close_revision=1,
            manifest_path=str(manifest),
            snapshot_version=service.router.snapshot.version,
            router_config_hash=NEW_ROUTER_HASH,
            expected_snapshot_version=service.adapter.snapshot.version,
        )
    )
    assert activated.status == 200, await activated.text()
    opened = await service.lifecycle(command("open", 3, policy_close_revision=1))
    assert opened.status == 200, await opened.text()
    state = await opened.json()
    assert state["accepting"] and state["active_requests"] == 2
    return service.router.snapshot.version


@pytest.mark.integration
def test_policy_switch_keeps_both_the_live_stream_and_json_retry_on_the_original_teacher(tmp_path: Path) -> None:
    async def run() -> None:
        finish = asyncio.Event()
        first = b'data: {"choices":[{"index":0,"delta":{"content":"first"}}]}\n\n'
        last = b'data: {"choices":[{"index":0,"delta":{"content":"last"}}]}\n\n'

        started, abort = asyncio.Event(), asyncio.Event()
        old_bodies = []

        async def old_provider(request: web.Request) -> web.StreamResponse:
            payload = await request.json()
            assert payload["model"] == PROVIDER_MODELS["teacher"]
            if payload.get("stream"):
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                await response.write(first)
                await finish.wait()
                await response.write(last + b"data: [DONE]\n\n")
                return response

            old_bodies.append(payload)
            if len(old_bodies) == 1:
                started.set()
                await abort.wait()
                return web.json_response({"choices": [{"finish_reason": "abort"}]})
            return web.json_response({"choices": [{"message": {"content": "old endpoint"}, "finish_reason": "stop"}]})

        endpoint_b = Provider()
        new_app = web.Application()
        new_app.router.add_get("/v1/models", endpoint_b.models)
        new_app.router.add_post("/v1/chat/completions", endpoint_b.chat)
        async with (
            TestServer(new_app) as new_server,
            routed_service(tmp_path, managed=True, default="teacher", provider_chat=old_provider) as service,
            asyncio.timeout(WAIT_SECONDS),
        ):
            old_body = {"model": "auto", "messages": user_message("old request")}

            new_body = {"model": "auto", "messages": user_message("reef_teacher_required")}
            old = await service.client.post(
                "/v1/chat/completions", headers=routing_headers(), json={**old_body, "stream": True}
            )
            assert old.status == 200 and await old.content.readuntil(b"\n\n") == first
            old_request = asyncio.create_task(service.chat(old_body))
            try:
                await started.wait()
                path = write_manifest(
                    tmp_path / "new.json", str(new_server.make_url("")).rstrip("/"), default="student"
                )
                version = await switch_policy_during_generation(service, path)

                status, text, student_headers = await service.chat(old_body)
                assert status == 200 and "answer" in text
                status, text, new_headers = await service.chat(new_body)
                assert status == 200 and "answer" in text
            finally:
                abort.set()
                old_status, old_text, old_headers = await old_request
            assert old_status == 200 and "old endpoint" in old_text
            assert old_bodies == [{**old_body, "model": PROVIDER_MODELS["teacher"]}] * 2

            assert endpoint_b.received == [
                {**old_body, "model": PROVIDER_MODELS["student"]},
                {**new_body, "model": PROVIDER_MODELS["teacher"]},
            ]
            assert len(service.router.selections) == 4
            assert len(service.records()) == 4
            finish.set()
            assert await old.content.readuntil(b"\n\n") == last
            frame = await old.content.readuntil(b"\n\n")
            stream_receipt = json.loads(frame.removeprefix(b"data: "))["reef"]["agent_record_id"]
            assert await old.read() == b"data: [DONE]\n\n"

            loaded = service.dispatcher.lifecycle.registry.get_loaded("coding")
            assert loaded is not None
            student, fresh, aborted, retried, streamed = loaded.records.replay("coding")
            assert student.agent_record_id == student_headers["x-reef-agent-record-id"]
            assert streamed.agent_record_id == stream_receipt
            assert fresh.agent_record_id == new_headers["x-reef-agent-record-id"]
            assert retried.agent_record_id == old_headers["x-reef-agent-record-id"]

            for record in (student, fresh, aborted, retried, streamed):
                detail = record.payload["metadata"]["routing"]
                target = "student" if record is student else "teacher"
                assert (detail["target_id"], detail["provider_model"]) == (target, PROVIDER_MODELS[target])
                expected = (
                    (version, NEW_ROUTER_HASH)
                    if record in (student, fresh)
                    else (service.adapter.snapshot.version, ROUTER_HASH)
                )
                assert (detail["snapshot_version"], detail["router_config_hash"]) == expected
            assert retried.payload["metadata"]["routing"]["prior_attempt_ids"] == [aborted.agent_record_id]

    asyncio.run(run())


@pytest.mark.integration
def test_managed_child_loads_private_credentials_and_requires_verified_publication_before_chat(tmp_path: Path) -> None:
    private = LifecycleSettings.load(
        control_file(tmp_path, selection_token="selection-secret", router_config_hash=ROUTER_HASH)
    )
    assert (private.selection_token, private.router_config_hash) == ("selection-secret", ROUTER_HASH)
    assert "selection-secret" not in repr(private)
    # An empty credential, a malformed hash and an unknown field are refused rather than ignored.
    for fields in ({"selection_token": ""}, {"router_config_hash": "A" * 64}, {"unknown_token": "value"}):
        with pytest.raises(ValueError):
            LifecycleSettings.load(control_file(tmp_path, **fields))

    path = write_manifest(tmp_path / "routing.json", "http://127.0.0.1:9")
    settings = ServiceSettings(routing_manifest=str(path), tokens=("service",))
    with pytest.raises(ValueError, match="managed routing deployment"):
        build_app(settings, environ={})
    # A child without its private control socket cannot be managed.
    without_control = LifecycleSettings.load(control_file(tmp_path, selection_token=SELECTION_TOKEN))
    with pytest.raises(ValueError, match="managed routing deployment"):
        build_app(settings, environ={}, lifecycle=without_control)

    managed = LifecycleSettings.load(
        control_file(tmp_path, selection_token=SELECTION_TOKEN, control_socket="/tmp/reef.sock")
    )
    with pytest.raises(ValueError, match="sr-management-port"):
        build_app(
            ServiceSettings(routing_manifest=str(path), tokens=("service",), port=50053),
            environ={},
            lifecycle=managed,
        )

    async def run() -> None:
        async with routed_service(tmp_path, managed=True, unpublished=True) as service:
            assert service.control is not None
            assert not service.router.previews
            assert (await service.chat(REQUEST))[0] == 503
            assert (await service.lifecycle(command("open"))).status == 409
            assert not service.router.previews and not service.records()
            version = service.adapter.snapshot.version
            publication = {
                "manifest_path": str(path),
                "snapshot_version": version,
                "router_config_hash": ROUTER_HASH,
                "expected_snapshot_version": version,
            }
            published = await service.lifecycle(command("activate", 1, **publication))
            assert (await published.json())["router_config_hash"] == ROUTER_HASH
            assert (await service.chat(REQUEST))[0] == 503
            opened = await service.lifecycle(command("open", 2))
            assert opened.status == 200, await opened.text()
            assert len(service.router.previews) == 2
            assert (await service.chat(REQUEST))[0] == 200
            assert service.router.selections[0][0][EXPECTED_HASH_HEADER] == ROUTER_HASH
            assert (await service.control.get("/reef/lifecycle", headers=routing_headers())).status == 401
            [record] = service.records()
            assert record["metadata"]["routing"]["snapshot_version"] == version

    asyncio.run(run())


@pytest.mark.integration
def test_repairing_a_bad_readiness_reply_allows_fresh_default_and_rule_starts(tmp_path: Path) -> None:
    async def run() -> None:
        with pytest.raises(RoutingRequestError, match="recipe"):
            async with routed_service(tmp_path, reply_changes={"recipe": "another"}):
                pass

        for keyword, target in (("reef_teacher_required", "student"), ("readiness", "teacher")):
            async with routed_service(tmp_path, keyword=keyword) as service:
                assert len(service.router.previews) == 2 and not service.router.selections
                assert (await service.client.get("/healthz")).status == 200
                assert (await service.chat({"model": "auto", "messages": user_message("readiness test")}))[0] == 200
                assert service.provider.received[-1]["model"] == PROVIDER_MODELS[target]
                [record] = service.records()[-1:]
                assert record["metadata"]["routing"]["target_id"] == target

    asyncio.run(run())


@pytest.mark.property
def test_every_routing_failure_status_has_an_http_answer() -> None:
    from reef.routing.manifest import PREVIEW_BODY_LIMIT_BYTES

    allowed = {400, 401, 403, 409, 412, 413, 429, 502, 503, 504}
    for status in range(400, 600):
        if status not in allowed:
            with pytest.raises(ValueError, match="routing error status"):
                RoutingRequestError("message", code="routing_code", status=status)
            continue
        error = RoutingRequestError("message", code="routing_code", status=status)
        assert error.max_body_bytes == (PREVIEW_BODY_LIMIT_BYTES if status == 413 else None)
        translated = translate_error(error)
        assert translated is not None and translated.status == status
        assert json.loads(translated.text)["error"]["code"] == "routing_code"
        answered = translate_model_error(error)
        assert answered is not None and answered.status == status
        assert answered.text == "routing_code: message"


def control_file(tmp_path: Path, **fields: object) -> Path:
    path = tmp_path / f"control-{len(list(tmp_path.glob('control-*')))}.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    identity = {"deployment_id": "unit", "generation": "g", "control_token": "control", "snapshot_version": "s"}
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump({**identity, **fields}, stream)
    return path


@pytest.fixture
def domain_smoke() -> ModuleType:
    script = Path(__file__).resolve().parents[2] / "tutorials/semantic-router/domain_smoke.py"
    spec = importlib.util.spec_from_file_location("reef_tutorial_domain_smoke", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("the tutorial domain smoke is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.integration
@pytest.mark.parametrize("pid", [-1, 0, 1])
def test_domain_smoke_rejects_group_or_system_pids_before_doing_work(
    domain_smoke: ModuleType,
    pid: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "manifest.yaml"
    source.write_text("initial")
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "domain_smoke",
            "check",
            "--manifest",
            str(source),
            "--updated-manifest",
            str(tmp_path / "missing"),
            "--reef-pid",
            str(pid),
        ],
    )
    with pytest.raises(ValueError, match="greater than 1"):
        domain_smoke.main()
    assert source.read_text() == "initial"


@pytest.mark.integration
def test_tutorial_client_refuses_redirects_on_both_chat_and_feedback_and_recovers(domain_smoke: ModuleType) -> None:
    async def run() -> None:
        forwarded: list[str] = []

        async def destination(request: web.Request) -> web.Response:
            forwarded.append(request.headers.get("Authorization", ""))
            return web.Response(text="unexpected")

        target = web.Application()
        target.router.add_route("*", "/", destination)
        async with TestServer(target) as other:

            async def redirect(request: web.Request) -> web.Response:

                if await request.json() == {"retry": True}:
                    assert request.headers["Authorization"] == "Bearer test-token"
                    return web.json_response({"accepted": True})
                raise web.HTTPFound(str(other.make_url("/")))

            app = web.Application()
            app.router.add_post("/v1/chat/completions", redirect)

            app.router.add_post("/reef/report", redirect)
            async with TestServer(app) as server:
                client = domain_smoke.SmokeClient(str(server.make_url("")), "test-token")
                status, _, _ = await asyncio.to_thread(client.post, "/v1/chat/completions", "code-opd", {})
                assert status == 302 and forwarded == []

                status, _, _ = await asyncio.to_thread(client.post, "/reef/report", "code-opd", {})
                assert status == 302 and forwarded == []
                status, body, _ = await asyncio.to_thread(client.post, "/reef/report", "code-opd", {"retry": True})
                assert status == 200 and json.loads(body) == {"accepted": True} and not forwarded

    asyncio.run(run())


@pytest.mark.integration
def test_tutorial_client_serves_reloadable_manifests_and_reports_json_and_sse_receipts(
    tmp_path: Path, domain_smoke: ModuleType
) -> None:
    domain_smoke.write_manifests(tmp_path / "vela-domain", tmp_path / "manifests")
    initial = RoutingSnapshot.load(tmp_path / "manifests" / "manifest.yaml")
    updated = RoutingSnapshot.load(tmp_path / "manifests" / "manifest.updated.yaml")
    check_policy_change(initial, updated)
    # The tutorial's default leaves the router image to Reef, which builds it at the first start.
    assert initial.semantic_router_image is None and updated.semantic_router_image is None
    assert initial.domain_classifier is not None and initial.domain_classifier == updated.domain_classifier
    assert initial.domain_classifier.files == domain_smoke.VELA_DOMAIN_FILES
    assert initial.domain_classifier.model_directory == str(tmp_path / "vela-domain")
    targets = {
        (name, snapshot.scenarios["code-opd"].target_for_rule("math_request"))
        for name, snapshot in (("initial", initial), ("updated", updated))
    }
    assert targets == {("initial", "code-teacher"), ("updated", "code-student")}
    assert initial.scenarios["math-opd"] == updated.scenarios["math-opd"]
    assert initial.scenarios["math-opd"].target_for_rule("math_request") == "math-teacher"

    check_policy_change(updated, initial)
    assert initial.version != updated.version
    script = Path(__file__).resolve().parents[2] / "tutorials/semantic-router/fake_provider.py"
    spec = importlib.util.spec_from_file_location("reef_tutorial_fake_provider", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("the tutorial fake provider is missing")
    fake_provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake_provider)

    async def exercise(provider_url: str, filename: str, domain_target: str) -> None:
        # Use the actual generated manifest, substituting only this test's loopback provider.
        manifest = yaml.safe_load((tmp_path / "manifests" / filename).read_text())
        for target in manifest["targets"].values():
            target["url"] = provider_url
        snapshot = RoutingSnapshot.from_mapping(manifest)
        adapter = RoutingAdapter.from_snapshot(
            snapshot, router_config_hash=ROUTER_HASH, credential_environment={}, timeout_s=5
        )
        with contextlib.closing(routing_dispatcher(tmp_path)) as dispatcher:
            async with running_router(snapshot) as router:
                app = create_app(dispatcher, tokens=SERVICE_TOKEN, routing=adapter, preview=router.settings)
                async with TestServer(app) as reef:
                    client = domain_smoke.SmokeClient(str(reef.make_url("")), SERVICE_TOKEN)
                    receipts = []
                    for model, text, stream, answered_by in (
                        ("auto", "hello", False, "code-student"),
                        ("auto", "reef_teacher_required hello", False, "code-teacher"),
                        ("code-teacher", "hello", False, "code-teacher"),
                        ("auto", "reef_teacher_required", True, "code-teacher"),
                        ("auto", domain_smoke.MATH_PROMPT, True, domain_target),
                    ):
                        router.predicted_domain = "math" if text == domain_smoke.MATH_PROMPT else "biology"
                        status, answer, receipt = await asyncio.to_thread(client.chat, "code-opd", model, text, stream)
                        assert status == 200 and answer == f"{answered_by} answered."
                        assert receipt and receipt not in receipts
                        receipts.append(receipt)
                    stored = dispatcher.lifecycle.registry.get_loaded("code-opd")
                    assert stored is not None
                    assert [record.agent_record_id for record in stored.records.replay("code-opd")] == receipts
                    status, _, _ = await asyncio.to_thread(
                        client.post, "/reef/report", "code-opd", {"score": 1, "references": receipts}
                    )
                    assert status == 200 and len(router.selections) == 4

    async def run() -> None:
        async with TestServer(fake_provider.chat_completion_app(tuple(initial.targets))) as server:
            url = str(server.make_url("")).rstrip("/")
            await exercise(url, "manifest.yaml", "code-teacher")
            await exercise(url, "manifest.updated.yaml", "code-student")

    asyncio.run(run())
