"""Contract tests for the routing preview client.

Every server here is a fake Semantic Router on loopback. These tests check
what the client sends and how it validates replies. They do not verify the
real router's behavior.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import socket
import struct
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

import reef.routing.preview as routing_preview
from reef.routing.adapter import RoutingAdapter, RoutingDecision
from reef.routing.manifest import PREVIEW_BODY_LIMIT_BYTES, RoutingRequestError, RoutingScenario, RoutingSnapshot
from reef.routing.preview import (
    EXPECTED_HASH_HEADER,
    PREVIEW_PATH,
    RETURNED_HASH_HEADER,
    PreviewSettings,
    RoutingPreviewClient,
)
from reef.routing.selection import READINESS_TEXT
from tests.support.polling import WAIT_SECONDS

ACTIVE = "a" * 64
TOKEN = "selection-token-value"
PROVIDER_SECRET = "provider-secret-value"
CALLER_TOKEN = "caller-bearer-value"
MANIFEST = {
    "schema_version": 2,
    "automatic_model": "auto",
    "deployment": {
        "semantic_router_image": "registry.example/sr@sha256:" + "1" * 64,
    },
    "targets": {
        "chat-student": {"provider_model": "student", "revision": "r1", "url": "http://127.0.0.1:9001/v1"},
        "base-student": {"provider_model": "base-student", "revision": "r1", "url": "http://127.0.0.1:9002/v1"},
        "shared-teacher": {
            "provider_model": "teacher",
            "revision": "r2",
            "url": "http://127.0.0.1:9003/v1",
            "api_key_env": "REEF_PREVIEW_TEST_PROVIDER_KEY",
        },
        "retired": {"provider_model": "old", "revision": "r0", "url": "http://127.0.0.1:9004/v1", "enabled": False},
    },
    "scenarios": {
        "chat-opd": {
            "default_target": "chat-student",
            "targets": ["chat-student", "shared-teacher"],
            "rules": [
                {"name": "teacher_requested", "keywords": ["reef_teacher_required"], "target": "shared-teacher"}
            ],
        },
        "base-opd": {
            "default_target": "base-student",
            "targets": ["base-student", "shared-teacher", "retired"],
            "rules": [{"name": "escalate_base", "keywords": ["reef_escalate_base"], "target": "shared-teacher"}],
        },
    },
}
SNAPSHOT = RoutingSnapshot.from_mapping(MANIFEST)
#: The published policy a request captured: the manifest and the router runtime ``ACTIVE``. No provider is called.
ROUTING = RoutingAdapter(SNAPSHOT, ACTIVE, {})
CHAT, BASE = SNAPSHOT.scenarios["chat-opd"], SNAPSHOT.scenarios["base-opd"]


class Reply(ABC):
    """One scripted way to answer a preview, including delays and failures.

    ``respond(request, data)`` receives the request and its body bytes and returns the response, or delays,
    closes the connection or raises as a subclass chooses. The fake router's server owns the connection.
    """

    @abstractmethod
    async def respond(self, request: web.Request, data: bytes) -> web.StreamResponse:
        """Return the response for this request."""


def selection_reply(scenario: str, rule: str, target: str, *, method: str = "single") -> dict[str, object]:
    """A 200 preview reply shaped like the pinned EvalResponse for a static decision."""
    signals = None if rule == "default" else {"keywords": [rule]}
    return {
        "config_hash": ACTIVE,
        "original_text": "hello",
        "requested_model": "reef-entrypoint/" + scenario,
        "recipe": scenario,
        "decision_result": {
            "decision_name": rule,
            "algorithm": "static",
            "used_signals": signals,
            "matched_signals": signals,
            "unmatched_signals": None,
        },
        "recommended_models": [target],
        "selected_model": target,
        "selection_status": "selected",
        "selection_method": method,
        "selection_reason": "selected by the live runtime selector",
        "selection_provenance": {
            "mode": "stateless",
            "config_hash": ACTIVE,
            "state_dependent": False,
            "sampled": False,
        },
        "routing_decision": rule,
        "metrics": None,
    }


def json_reply(body: object, *, status: int = 200, hashes: tuple[str, ...] = (ACTIVE,)) -> Reply:
    class ReplyImplementation(Reply):
        """Answers ``body`` as JSON with ``status`` and one returned-hash header per ``hashes`` entry."""

        async def respond(self, request: web.Request, data: bytes) -> web.StreamResponse:
            response = web.json_response(body, status=status)
            for value in hashes:
                response.headers.add(RETURNED_HASH_HEADER, value)
            return response

    return ReplyImplementation()


def error_reply(status: int, code: str, message: str = "router detail that must not be relayed") -> Reply:
    error = {"error": {"code": code, "message": message, "timestamp": "2026-10-16T00:00:00Z", "request_id": "r1"}}
    return json_reply(error, status=status, hashes=())


class FakeRouter:
    """A fake Semantic Router preview handler that records each request it receives.

    ``handle`` appends ``(method, path, headers, body, peer address)`` to ``requests`` in arrival order and
    then answers with ``reply``, whatever the path. ``fake_router`` serves it on loopback and closes it.
    """

    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.requests: list[tuple[str, str, dict[str, str], bytes, object]] = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        data = await request.read()
        transport = request.transport
        peer = None if transport is None else transport.get_extra_info("peername")
        self.requests.append((request.method, request.path, dict(request.headers), data, peer))
        return await self.reply.respond(request, data)


@contextlib.asynccontextmanager
async def fake_router(reply: Reply) -> AsyncIterator[tuple[FakeRouter, str]]:
    router = FakeRouter(reply)
    app = web.Application(client_max_size=4 * PREVIEW_BODY_LIMIT_BYTES)
    app.router.add_route("*", "/{tail:.*}", router.handle)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        yield router, f"http://127.0.0.1:{server.port}"
    finally:
        await server.close()


@contextlib.asynccontextmanager
async def started(base_url: str, *, timeout_seconds: int = 10) -> AsyncIterator[RoutingPreviewClient]:
    client = RoutingPreviewClient(PreviewSettings(base_url, TOKEN, timeout_seconds))
    await client.start()
    try:
        yield client
    finally:
        await client.close()


def request_payload(text: str = "hello", **extra: object) -> dict[str, object]:
    return {"model": "auto", "messages": [{"role": "user", "content": text}], **extra}


Recorded = list[tuple[str, str, dict[str, str], bytes, object]]


def select_once(
    reply: Reply, payload: dict[str, object] | None = None, scenario: str = "chat-opd"
) -> tuple[object, Recorded]:
    """Run one selection; returns its result or the RoutingRequestError, and the fake router's requests."""

    async def run() -> tuple[object, Recorded]:
        async with fake_router(reply) as (router, url), started(url) as client:
            try:
                result: object = await client.select(
                    ROUTING, SNAPSHOT.scenarios[scenario], payload or request_payload()
                )
            except RoutingRequestError as error:
                result = error
            return result, router.requests

    return asyncio.run(run())


@pytest.mark.integration
def test_one_preview_connection_selects_the_manifest_target_across_scenarios_and_diagnostics() -> None:
    async def run():
        async with fake_router(json_reply({})) as (router, url), started(url) as client:
            sent = 0
            for scenario, config in MANIFEST["scenarios"].items():
                rules = {"default": config["default_target"], **{r["name"]: r["target"] for r in config["rules"]}}
                for rule, target in rules.items():
                    for method in ("static", "single"):
                        reply = selection_reply(scenario, rule, target, method=method)
                        if method == "single":
                            reply.update(
                                decision_error="",
                                signal_errors={},
                                signal_error_matches={},
                                applied_unknown_policies=None,
                            )
                        router.reply = json_reply(reply)
                        decision = await client.select(
                            ROUTING, SNAPSHOT.scenarios[scenario], request_payload(str(sent))
                        )
                        assert decision == RoutingDecision(
                            SNAPSHOT.targets[target],
                            SNAPSHOT.version,
                            scenario,
                            "auto",
                            "default" if rule == "default" else "rule",
                            rule,
                            ACTIVE,
                        )
                        sent += 1
                        assert len(router.requests) == sent
                        assert router.requests[-1][4] == router.requests[0][4]

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(text=st.text(min_size=1, max_size=17), number=st.integers(2**64, 2**90), count=st.integers(80, 90))
@example(text="文<&", number=2**64, count=80)
def test_the_off_thread_projection_yields_and_sends_exactly_the_permitted_fields(text, number, count):
    batch = [{"role": "user", "content": [(text * 4096)[:4096], number]}] * count
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    payload = {
        "model": "auto",
        "messages": [
            *batch,
            {"role": "system", "content": "be brief", "name": None},
            {"role": "developer", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "x"}}]},
            {"role": "assistant", "content": None, "tool_calls": [tool_call], "audio": {"id": "a1"}},
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            {"role": "system", "content": "reef_teacher_required", "annotations": [], "reasoning_content": "r"},
        ],
        "temperature": 0.2,
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "authorization": CALLER_TOKEN,
        "user": "caller-identity",
    }
    original = copy.deepcopy(payload)

    loop_thread = threading.get_ident()
    threads = []
    yields = []
    build = routing_preview.preview_body

    def capture(scenario, payload):
        threads.append(threading.get_ident())
        return build(scenario, payload)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("REEF_PREVIEW_TEST_PROVIDER_KEY", PROVIDER_SECRET)
        patch.setattr(routing_preview, "preview_body", capture)
        patch.setattr(routing_preview, "time", SimpleNamespace(sleep=yields.append))
        result, requests = select_once(
            json_reply(selection_reply("chat-opd", "teacher_requested", "shared-teacher")), payload
        )

    assert len(threads) == 1 and threads[0] != loop_thread
    assert len(yields) >= 2 and not any(yields)
    assert isinstance(result, RoutingDecision) and result.rule_name == "teacher_requested"
    assert payload == original
    [recorded] = requests
    method, path, headers, data = recorded[:4]
    assert (method, path) == ("POST", PREVIEW_PATH)
    expected = {
        "model": "reef-entrypoint/chat-opd",
        "messages": [
            *batch,
            {"role": "system", "content": "be brief", "name": None},
            {"role": "developer", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "x"}}]},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            {"role": "system", "content": "reef_teacher_required", "reasoning_content": "r"},
        ],
    }
    assert headers["Authorization"] == "Bearer " + TOKEN
    assert headers[EXPECTED_HASH_HEADER] == ACTIVE
    assert headers["Content-Type"] == "application/json"
    assert headers["Accept-Encoding"] == "identity"
    everything = json.dumps(headers) + json.dumps(json.loads(data)["messages"][count:])
    assert PROVIDER_SECRET not in everything and CALLER_TOKEN not in everything
    assert "caller-identity" not in everything and "x-reef" not in everything.lower()

    assert data == json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode()


@pytest.mark.integration
def test_concurrent_previews_match_each_request_to_its_decision_across_a_full_burst_and_recovery():
    concurrency = 120
    in_flight = 0
    all_arrived = asyncio.Event()
    release = asyncio.Event()

    class ReplyImplementation(Reply):
        """Holds each request until ``concurrency`` requests arrive simultaneously."""

        async def respond(self, request: web.Request, data: bytes) -> web.StreamResponse:
            nonlocal in_flight
            in_flight += 1
            if in_flight == concurrency:
                all_arrived.set()
            await asyncio.wait_for(release.wait(), timeout=WAIT_SECONDS)

            index = int(json.loads(data)["messages"][0]["content"])
            rule, target = ("teacher_requested", "shared-teacher") if index % 2 else ("default", "chat-student")
            return web.json_response(selection_reply("chat-opd", rule, target), headers={RETURNED_HASH_HEADER: ACTIVE})

    reply = ReplyImplementation()

    async def run() -> list[RoutingDecision]:
        async with fake_router(reply) as (router, url), started(url) as client:
            tasks = [
                asyncio.create_task(client.select(ROUTING, CHAT, request_payload(str(index))))
                for index in range(concurrency)
            ]
            try:
                await asyncio.wait_for(all_arrived.wait(), timeout=WAIT_SECONDS)
                release.set()
                results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=WAIT_SECONDS)
            except BaseException:
                release.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            assert len(router.requests) == concurrency

            assert sorted(int(json.loads(req[3])["messages"][0]["content"]) for req in router.requests) == list(
                range(concurrency)
            )
            final = await client.select(ROUTING, CHAT, request_payload("120"))
            assert final.rule_name == "default" and len(router.requests) == concurrency + 1
            return results

    results = asyncio.run(run())
    assert len(results) == concurrency

    for index, result in enumerate(results):
        assert (result.rule_name, result.target.target_id) == (
            ("teacher_requested", "shared-teacher") if index % 2 else ("default", "chat-student")
        )


def mutated(path: tuple[str, ...], value: object) -> dict[str, object]:
    reply = selection_reply("chat-opd", "teacher_requested", "shared-teacher")
    target = reply
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return reply


@pytest.mark.property
@pytest.mark.parametrize(
    ("scenario", "rule", "target"), [(CHAT, "teacher_requested", "shared-teacher"), (BASE, "default", "base-student")]
)
def test_preview_requires_each_selection_field_and_its_source(
    scenario: RoutingScenario, rule: str, target: str
) -> None:
    required = {
        None: (
            "config_hash",
            "selection_status",
            "recipe",
            "requested_model",
            "selection_method",
            "routing_decision",
            "selected_model",
            "decision_result",
            "selection_provenance",
        ),
        "decision_result": ("decision_name", "algorithm"),
        "selection_provenance": ("config_hash", "mode", "state_dependent", "sampled"),
    }
    for parent, fields in required.items():
        for field in fields:
            reply = selection_reply(scenario.name, rule, target)
            node = reply if parent is None else reply[parent]
            node.pop(field)
            with pytest.raises(RoutingRequestError) as caught:
                routing_preview.checked_selection(ROUTING, scenario, reply, [ACTIVE])
            assert (caught.value.status, caught.value.code) == (502, "routing_selection"), (parent, field)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("config_hash",), "b" * 64),
        (("selection_provenance", "config_hash"), "b" * 64),
        (("selection_provenance", "mode"), "read_only_snapshot"),
        (("selection_provenance", "state_dependent"), True),
        (("selection_provenance", "sampled"), True),
        (("selection_provenance", "sampled"), 0),
        (("selection_status",), "planned_final"),
        (("selection_status",), "fallback"),
        (("selection_method",), "elo"),
        (("selection_method",), ["static"]),
        (("recipe",), "base-opd"),
        (("requested_model",), "reef-entrypoint/base-opd"),
        (("requested_model",), "auto"),
        (("decision_result", "algorithm"), "router_dc"),
        (("decision_result", "plugins"), ["header_mutation"]),
        (("decision_result", "decision_name"), "escalate_base"),
        (("decision_result", "decision_name"), "unknown_rule"),
        (("decision_result", "decision_name"), ""),
        (("routing_decision",), "default"),
        (("selected_model",), "chat-student"),
        (("selected_model",), "base-student"),
        (("decision_error",), "a signal failed"),
        (("signal_errors",), {"keyword:teacher_requested": "classifier unavailable"}),
        (("signal_error_matches",), {"keyword:teacher_requested": False}),
        (("applied_unknown_policies",), {"keyword:teacher_requested": "treat_as_unmatched"}),
    ],
)
def test_any_foreign_or_incomplete_selection_is_refused(path: tuple[str, ...], value: object) -> None:
    async def run():
        async with fake_router(json_reply(mutated(path, value))) as (router, url), started(url) as client:
            with pytest.raises(RoutingRequestError) as error:
                await client.select(ROUTING, SNAPSHOT.scenarios["chat-opd"], request_payload())
            assert (error.value.status, error.value.code) == (502, "routing_selection")
            assert len(router.requests) == 1
            router.reply = json_reply(selection_reply("chat-opd", "teacher_requested", "shared-teacher"))
            decision = await client.select(ROUTING, SNAPSHOT.scenarios["chat-opd"], request_payload())
            assert decision == RoutingDecision(
                SNAPSHOT.targets["shared-teacher"],
                SNAPSHOT.version,
                "chat-opd",
                "auto",
                "rule",
                "teacher_requested",
                ACTIVE,
            )
            assert len(router.requests) == 2

    asyncio.run(run())


@pytest.mark.integration
def test_preview_requires_one_complete_runtime_hash_and_recovers_after_refusal() -> None:
    async def run():
        valid = selection_reply("chat-opd", "default", "chat-student")
        async with fake_router(json_reply(valid)) as (router, url), started(url) as client:
            altered = [(ACTIVE[:i] + "b" + ACTIVE[i + 1 :],) for i in range(len(ACTIVE))]
            for hashes in ((), (ACTIVE, ACTIVE), (ACTIVE.upper(),), *altered):
                router.reply = json_reply(valid, hashes=hashes)
                with pytest.raises(RoutingRequestError) as error:
                    await client.select(ROUTING, CHAT, request_payload())
                assert error.value.code == "routing_selection"
            router.reply = json_reply(valid)
            selected = await client.select(ROUTING, CHAT, request_payload())
            assert selected.target.target_id == "chat-student"
            assert len(router.requests) == 4 + len(ACTIVE)

    asyncio.run(run())


@pytest.mark.property
@pytest.mark.parametrize("scenario", [CHAT, BASE], ids=lambda scenario: scenario.name)
def test_only_the_configured_target_can_satisfy_a_preview_rule(scenario: RoutingScenario) -> None:
    source = MANIFEST["scenarios"][scenario.name]
    allowed = {"default": source["default_target"], **{rule["name"]: rule["target"] for rule in source["rules"]}}
    for rule in (*allowed, "old_rule"):
        for target in MANIFEST["targets"]:
            reply = selection_reply(scenario.name, rule, target)
            if target == allowed.get(rule):
                assert routing_preview.checked_selection(ROUTING, scenario, reply, [ACTIVE]).target.target_id == target
            else:
                with pytest.raises(RoutingRequestError) as caught:
                    routing_preview.checked_selection(ROUTING, scenario, reply, [ACTIVE])
                assert (caught.value.status, caught.value.code) == (502, "routing_selection")


VALID_CHAT = selection_reply("chat-opd", "default", "chat-student")
VALID_BYTES = json.dumps(VALID_CHAT).encode()


@st.composite
def broken_selections(draw):
    """Corrupt a valid reply at any byte boundary, including inside its nested selection data."""
    offset = draw(st.integers(0, len(VALID_BYTES) - 1))
    corruption = draw(st.sampled_from(["truncate", "invalid_utf8", "duplicate_key", "second_value"]))
    if corruption == "truncate":
        return VALID_BYTES[:offset]
    if corruption == "invalid_utf8":
        return VALID_BYTES[:offset] + b"\xff" + VALID_BYTES[offset:]
    if corruption == "duplicate_key":
        key = draw(st.sampled_from(tuple(VALID_CHAT)))
        return VALID_BYTES[:-1] + b"," + json.dumps(key).encode() + b":" + json.dumps(VALID_CHAT[key]).encode() + b"}"
    return VALID_BYTES + json.dumps(draw(st.integers())).encode()


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    body=broken_selections(),
    content_type=st.sampled_from(["application/json", "text/plain"]),
)
@example(b"not json", "application/json")
@example(b"[]", "application/json")
@example(b'{"selected_model":"a","selected_model":"b"}', "application/json")
@example(b'{"config_hash":NaN}', "application/json")
@example(b'{"x":1e999}', "application/json")
@example(json.dumps(VALID_CHAT).encode(), "text/plain")
def test_an_invalid_reply_and_a_redirect_cannot_replay_or_poison_a_subsequent_preview(body, content_type):
    class Invalid(Reply):
        async def respond(self, request, data):
            return web.Response(body=body, content_type=content_type, headers={RETURNED_HASH_HEADER: ACTIVE})

    class Redirect(Reply):
        async def respond(self, request, data):
            if request.path == PREVIEW_PATH:
                raise web.HTTPTemporaryRedirect("/elsewhere")
            return web.json_response(VALID_CHAT, headers={RETURNED_HASH_HEADER: ACTIVE})

    async def run():
        async with fake_router(Invalid()) as (router, url), started(url) as client:
            for index, reply in enumerate([Invalid(), Redirect()], 1):
                router.reply = reply
                with pytest.raises(RoutingRequestError) as error:
                    await client.select(ROUTING, CHAT, request_payload())
                assert (error.value.status, error.value.code) == (502, "routing_protocol")
                assert [req[1] for req in router.requests] == [PREVIEW_PATH] * index
            router.reply = json_reply(VALID_CHAT)
            assert (await client.select(ROUTING, CHAT, request_payload())).target.target_id == "chat-student"
            assert len(router.requests) == 3

    asyncio.run(run())


@pytest.mark.integration
def test_http_errors_are_classified_once_by_status_and_recognized_code() -> None:
    by_status = {
        400: (502, "routing_protocol"),
        401: (502, "routing_credentials"),
        403: (502, "routing_credentials"),
        412: (502, "routing_protocol"),
        413: (413, "routing_input_too_large"),
        429: (429, "routing_overloaded"),
        500: (502, "routing_protocol"),
        503: (503, "routing_unavailable"),
        504: (504, "routing_timeout"),
    }
    by_pair = {
        (400, "INVALID_INPUT"): (400, "routing_input_rejected"),
        (412, "CONFIG_HASH_MISMATCH"): (503, "routing_runtime_changed"),
    }
    codes = (
        "INVALID_INPUT",
        "INVALID_ROUTING_MODEL",
        "INVALID_CONFIG_HASH",
        "CONFIG_HASH_MISMATCH",
        "CONFIG_CHANGED",
        "<script>" + TOKEN,
    )

    async def run():
        async with fake_router(json_reply({})) as (router, url), started(url) as client:
            sent = 0
            for status, fallback in by_status.items():
                for code in codes:
                    router.reply = error_reply(status, code)
                    with pytest.raises(RoutingRequestError) as error:
                        await client.select(ROUTING, CHAT, request_payload())
                    result = error.value
                    assert (result.status, result.code) == by_pair.get((status, code), fallback)
                    assert (
                        "must not be relayed" not in str(result)
                        and TOKEN not in str(result)
                        and "script" not in str(result)
                    )
                    sent += 1
                    assert len(router.requests) == sent

    asyncio.run(run())


@pytest.mark.integration
def test_a_restarting_router_distinguishes_unavailability_from_broken_http_without_replaying_requests():
    async def run():
        received = []
        replies = [
            None,
            b"",
            b"NOT-HTTP\r\n\r\n",
            b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{"config_hash":',
        ]
        body = json.dumps(VALID_CHAT).encode()
        valid = (
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            f"{RETURNED_HASH_HEADER}: {ACTIVE}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        ).encode() + body

        async def serve(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            length = next(
                int(row.split(b":")[1]) for row in headers.splitlines() if row.lower().startswith(b"content-length:")
            )
            received.append(json.loads(await reader.readexactly(length))["messages"][0]["content"])
            reply = replies[len(received) - 1] if len(received) <= len(replies) else valid
            if reply is None:
                writer.get_extra_info("socket").setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
            else:
                writer.write(reply)
                await writer.drain()
            writer.close()
            await writer.wait_closed()

        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            async with started(f"http://127.0.0.1:{reserved.getsockname()[1]}") as client:
                # Bound but not listening, so no other process can take this port.
                with pytest.raises(RoutingRequestError) as error:
                    await client.select(ROUTING, CHAT, request_payload("unavailable"))
                assert (error.value.status, error.value.code) == (503, "routing_unavailable")
                async with await asyncio.start_server(serve, sock=reserved):
                    for index, reply in enumerate(replies):
                        with pytest.raises(RoutingRequestError) as error:
                            await client.select(ROUTING, CHAT, request_payload(str(index)))
                        expected = (502, "routing_protocol") if reply else (503, "routing_unavailable")
                        assert (error.value.status, error.value.code) == expected
                        assert received == list(map(str, range(index + 1)))
                    decision = await client.select(ROUTING, CHAT, request_payload("back"))
                    assert decision.target.target_id == "chat-student"
                    assert received == ["0", "1", "2", "3", "back"]

    asyncio.run(run())


@pytest.mark.integration
def test_a_timeout_and_an_explicit_cancel_both_retire_the_connection_and_allow_a_fresh_selection(monkeypatch):
    monkeypatch.setattr(routing_preview, "RESPONSE_WRITE_ALLOWANCE_SECONDS", 0.0)
    arrived, disconnected = asyncio.Event(), asyncio.Event()
    transport_after_cancel: list[object] = []
    calls: list[int] = []

    class ReplyImplementation(Reply):
        """Hold the first two requests until they disconnect, then allow the next selection."""

        async def respond(self, request: web.Request, data: bytes) -> web.StreamResponse:
            calls.append(1)
            if len(calls) > 2:
                return web.json_response(
                    selection_reply("chat-opd", "default", "chat-student"), headers={RETURNED_HASH_HEADER: ACTIVE}
                )
            arrived.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                # TestServer runs with handler_cancellation=True: aiohttp cancels this handler only once the
                # peer's connection is lost, after it has already dropped the transport.
                transport_after_cancel.append(request.transport)
                disconnected.set()
                raise
            return web.Response()

    reply = ReplyImplementation()

    async def run():
        async with fake_router(reply) as (router, url), started(url, timeout_seconds=1) as client:
            with pytest.raises(RoutingRequestError) as error:
                await client.select(ROUTING, CHAT, request_payload())
            assert (error.value.status, error.value.code, len(router.requests)) == (504, "routing_timeout", 1)
            await asyncio.wait_for(disconnected.wait(), 5)
            arrived.clear()
            disconnected.clear()
            task = asyncio.create_task(client.select(ROUTING, CHAT, request_payload()))
            await asyncio.wait_for(arrived.wait(), WAIT_SECONDS)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # The fake router sees the disconnect while it is still serving, not at shutdown.
            await asyncio.wait_for(disconnected.wait(), 5)
            selection = await client.select(ROUTING, CHAT, request_payload())
            return selection, [request[4] for request in router.requests]

    selection, peers = asyncio.run(run())

    assert transport_after_cancel == [None, None] and selection.rule_name == "default"
    assert len(peers) == 3 and peers[0] != peers[1] != peers[2]


def sized_payload(size_bytes: int, character: str = "x") -> dict[str, object]:
    """A request whose preview body is exactly ``size_bytes`` bytes, measured without the client's encoder."""

    def encoded_size(text: str) -> int:
        body = {"model": "reef-entrypoint/chat-opd", "messages": [{"role": "user", "content": text}]}
        return len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())

    text = character * (size_bytes - encoded_size(""))
    assert encoded_size(text) == size_bytes
    return request_payload(text)


@pytest.mark.integration
def test_input_and_escaped_reply_limits_are_independent_and_refusals_leave_the_same_client_usable():
    class Echo(Reply):
        async def respond(self, request, data):
            original = json.loads(data)["messages"][-1]["content"]
            if original == "oversized":
                original = "x" * (2 * 1024 * 1024)
            body = json.dumps({**VALID_CHAT, "original_text": original}).replace("<", "\\u003c").encode()
            return web.Response(body=body, content_type="application/json", headers={RETURNED_HASH_HEADER: ACTIVE})

    async def run():
        async with fake_router(Echo()) as (router, url), started(url) as client:
            with pytest.raises(RoutingRequestError) as error:
                await client.select(ROUTING, CHAT, sized_payload(PREVIEW_BODY_LIMIT_BYTES + 1))
            assert (error.value.status, error.value.code) == (413, "routing_input_too_large")
            assert not router.requests
            result = await client.select(ROUTING, CHAT, sized_payload(PREVIEW_BODY_LIMIT_BYTES))
            assert result.rule_name == "default" and len(router.requests[0][3]) == PREVIEW_BODY_LIMIT_BYTES
            with pytest.raises(RoutingRequestError) as error:
                await client.select(ROUTING, CHAT, request_payload("oversized"))
            assert (error.value.status, error.value.code) == (502, "routing_protocol")
            result = await client.select(ROUTING, CHAT, sized_payload(1024 * 1024, "<"))
            assert result.rule_name == "default" and len(router.requests) == 3

    asyncio.run(run())


def go_text(content: object) -> str:
    """The text that the pinned router takes from one decoded content (``extractIntentMessageRawText``)."""
    if isinstance(content, str):
        return content
    parts = content if isinstance(content, list) else [content]
    texts = []
    for part in parts:
        if part is None:
            continue
        if not isinstance(part, dict):
            return ""
        fields = {key.lower(): value for key, value in part.items() if value is not None}
        kind, text = fields.get("type", ""), fields.get("text", "")
        if not isinstance(kind, str) or not isinstance(text, str):
            return ""
        if text and kind.strip(GO_SPACE).lower() in ("", "text", "input_text"):
            texts.append(text)
    return " ".join(texts)


def evaluated_text(messages: list[dict[str, object]]) -> str:
    """The text that the pinned router matches rules against (``resolveIntentSignalInputFromMessages``)."""
    texts = [
        (str(message["role"]).strip(GO_SPACE).lower(), go_text(message.get("content")).strip(GO_SPACE))
        for message in messages
    ]
    latest = [text for role, text in texts if role == "user" and text][-1:]
    return " ".join(latest or [text for role, text in texts if role in ("system", "developer", "assistant") and text])


GO_SPACE = "".join(chr(code) for code in range(0x3001) if chr(code).isspace() and not 0x1C <= code <= 0x1F)
TEXTS = st.text("ab \n\x1c\x85\u2003", max_size=4)
PARTS = (
    st.fixed_dictionaries(
        {},
        optional={
            "type": st.sampled_from(["text", " Input_Text", "refusal", "", None, 0, False]),
            "text": TEXTS | st.sampled_from([None, 0, []]),
        },
    )
    | st.fixed_dictionaries(
        {"type": st.just("image_url"), "image_url": st.just({"url": "data:image/png;base64,AA=="})}
    )
    | st.fixed_dictionaries({"type": st.just("text"), "Text": TEXTS})
    | st.sampled_from([None, 5, "a"])
)
MESSAGES = st.fixed_dictionaries(
    {
        "role": st.sampled_from(["user", "user", " User", "user\x1c", "system", "developer", "assistant", "tool"]),
        "content": st.none() | TEXTS | st.lists(PARTS, max_size=3) | st.integers() | PARTS,
    }
)


@given(st.lists(MESSAGES, min_size=1, max_size=5))
@example([{"role": "user", "content": "a"}, {"role": "user", "content": [{"type": "text", "Text": "b"}]}])
@example([{"role": "user", "content": "a"}, {"role": "user", "content": "\x1c"}])
@example([{"role": "user", "content": "a"}, {"role": "user", "content": [{"type": 0, "text": "b"}]}])
def test_the_router_reads_the_same_text_as_in_the_whole_conversation(messages: list[dict[str, object]]) -> None:
    sent = json.loads(routing_preview.preview_body(CHAT, {"messages": messages}))["messages"]

    assert evaluated_text(sent) == evaluated_text(messages)


def test_a_preview_does_not_grow_with_the_conversation() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * PREVIEW_BODY_LIMIT_BYTES}}
    turns = [
        {"role": "assistant", "content": "x" * 1000},
        {"role": "tool", "tool_call_id": "c", "content": "y" * 1000},
    ]
    user = {"role": "user", "content": [image, {"type": "text", "text": "reef_teacher_required"}]}

    body = routing_preview.preview_body(CHAT, {"messages": [user, *turns * 100]})

    assert json.loads(body)["messages"] == [{"role": "user", "content": "reef_teacher_required"}]


@pytest.mark.integration
def test_bad_message_at_any_position_never_leaves_the_client() -> None:
    async def run():
        async with (
            fake_router(json_reply(selection_reply("chat-opd", "default", "chat-student"))) as (router, url),
            started(url) as client,
        ):
            valid = [{"role": "user", "content": str(i)} for i in range(3)]
            invalid = [
                "hello",
                {"content": "hello"},
                {"role": 1, "content": "hello"},
                {"role": "user", "content": "hello", "name": 7},
                {"role": "tool", "content": "x", "tool_call_id": ["c"]},
                {"role": "assistant", "content": None, "tool_calls": {"id": "c"}},
            ]
            deep = [0]
            for _ in range(routing_preview.MAX_JSON_DEPTH):
                deep = [deep]
            # Content is checked where it is sent: in the latest user message, or in a request without user text.
            unsendable = [
                {"role": "user", "content": value}
                for value in (float("nan"), [{1: "text"}], ("a", "b"), "\ud800", deep)
            ]
            payloads = [{"model": "auto"}, request_payload(messages=[]), request_payload(messages={"role": "user"})]
            for bad in invalid:
                payloads.append(request_payload(messages=[bad]))
                for index in range(len(valid) + 1):
                    payloads.append(request_payload(messages=[*valid[:index], bad, *valid[index:]]))
            for bad in unsendable:
                system = {"role": "system", "content": "hello"}
                payloads += [request_payload(messages=messages) for messages in ([bad], [bad, system], [*valid, bad])]
            for payload in payloads:
                with pytest.raises(RoutingRequestError) as error:
                    await client.select(ROUTING, CHAT, payload)
                assert (error.value.status, error.value.code) == (400, "routing_input_unrepresentable")
            assert router.requests == []
            decision = await client.select(ROUTING, CHAT, request_payload(messages=valid))
            assert decision.target.target_id == "chat-student" and len(router.requests) == 1

    asyncio.run(run())


@pytest.mark.integration
def test_readiness_uses_only_the_loopback_client_after_local_contract_refusals_and_restart(monkeypatch):
    with pytest.raises(ValueError):
        RoutingPreviewClient(object())
    narrowed = RoutingScenario("chat-opd", "chat-student", ("chat-student",))
    unknown = RoutingScenario("missing", "chat-student", ("chat-student",))
    # The expected runtime belongs to the published policy, so a malformed hash never becomes one.
    for runtime_hash in ("A" * 64, "abc"):
        with pytest.raises(ValueError, match="router_config_hash"):
            RoutingAdapter(SNAPSHOT, runtime_hash, {})

    class ReplyImplementation(Reply):
        """Selects by rule for the chat Scenario and by default for every other one."""

        async def respond(self, request: web.Request, data: bytes) -> web.StreamResponse:
            scenario = json.loads(data)["model"].removeprefix("reef-entrypoint/")
            # The readiness message happens to match the chat Scenario's rule; any valid selection passes.
            selected = (
                ("teacher_requested", "shared-teacher") if scenario == "chat-opd" else ("default", "base-student")
            )
            return web.json_response(selection_reply(scenario, *selected), headers={RETURNED_HASH_HEADER: ACTIVE})

    async def run():
        async with (
            fake_router(error_reply(500, "INTERNAL")) as (proxy, proxy_url),
            fake_router(ReplyImplementation()) as (router, url),
        ):
            for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
                monkeypatch.setenv(name, proxy_url)
            monkeypatch.setenv("no_proxy", "")
            monkeypatch.setenv("NO_PROXY", "")
            client = RoutingPreviewClient(PreviewSettings(url, TOKEN))
            with pytest.raises(RuntimeError, match="not started"):
                await client.select(ROUTING, CHAT, request_payload())
            await client.start()
            session = client.session
            try:
                with pytest.raises(RuntimeError, match="already started"):
                    await client.start()
                for scenario, payload in (
                    (CHAT, {**request_payload(), "model": "shared-teacher"}),
                    (CHAT, {**request_payload(), "model": "reef-entrypoint/chat-opd"}),
                    (narrowed, request_payload()),
                    (unknown, request_payload()),
                ):
                    with pytest.raises(ValueError):
                        await client.select(ROUTING, scenario, payload)

                assert not router.requests
                await client.check_ready(ROUTING)
                sent = [json.loads(request[3]) for request in router.requests]
                assert [body["model"] for body in sent] == ["reef-entrypoint/chat-opd", "reef-entrypoint/base-opd"]
                assert all(body["messages"] == [{"role": "user", "content": READINESS_TEXT}] for body in sent)
            finally:
                await client.close()
                await client.close()
            assert session is not None and session.closed and client.session is None
            await client.start()
            try:
                assert client.session is not session
                decision = await client.select(ROUTING, CHAT, request_payload())
                assert decision.rule_name == "teacher_requested" and len(router.requests) == 3
            finally:
                await client.close()
            assert not proxy.requests

    asyncio.run(run())


@pytest.mark.property
@pytest.mark.parametrize(
    ("base_url", "token", "timeout"),
    [
        ("https://127.0.0.1:8080", TOKEN, 10),
        ("http://localhost:8080", TOKEN, 10),
        ("http://10.0.0.5:8080", TOKEN, 10),
        ("http://127.0.0.1", TOKEN, 10),
        ("http://127.0.0.1:0", TOKEN, 10),
        ("http://127.0.0.1:8080/", TOKEN, 10),
        ("http://127.0.0.1:8080/api", TOKEN, 10),
        ("http://user:pw@127.0.0.1:8080", TOKEN, 10),
        ("http://127.0.0.1:8080", "", 10),
        ("http://127.0.0.1:8080", "two words", 10),
        ("http://127.0.0.1:8080", ["t", "o", "k"], 10),
        ("http://127.0.0.1:8080", TOKEN, 0),
        ("http://127.0.0.1:8080", TOKEN, 301),
        ("http://127.0.0.1:8080", TOKEN, 1.5),
        ("http://127.0.0.1:8080", TOKEN, True),
    ],
)
def test_settings_accept_only_a_loopback_listener_a_token_and_whole_seconds(
    base_url: str, token: object, timeout: object
) -> None:
    for capacity in (1, 4096):
        with pytest.raises(ValueError):
            PreviewSettings(base_url, token, timeout, max_concurrency=capacity)


@pytest.mark.property
@pytest.mark.parametrize("capacity", [0, 4097, True, 1.5])
def test_invalid_preview_capacity_is_refused(capacity) -> None:
    for timeout in (1, 300):
        with pytest.raises(ValueError, match="concurrency"):
            PreviewSettings("http://127.0.0.1:9", TOKEN, timeout, max_concurrency=capacity)


@pytest.mark.property
def test_all_preview_timeouts_allow_the_router_to_write_without_exposing_the_token() -> None:
    assert routing_preview.RESPONSE_WRITE_ALLOWANCE_SECONDS == 5
    for seconds in range(1, 301):
        settings = PreviewSettings("http://127.0.0.1:8080", TOKEN, seconds)
        assert TOKEN not in repr(settings)
        assert settings.preview_url == "http://127.0.0.1:8080" + PREVIEW_PATH
        assert settings.http_timeout_seconds == seconds + 5


@pytest.mark.property
def test_readiness_never_exceeds_the_client_or_router_capacity() -> None:
    limit = routing_preview.READINESS_CONCURRENCY_LIMIT
    for capacity in (1, limit - 1, limit, limit + 1, 4096):
        settings = PreviewSettings("http://127.0.0.1:8080", TOKEN, max_concurrency=capacity)
        assert RoutingPreviewClient(settings).readiness_concurrency() == min(capacity, limit)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(cancellations=st.integers(1, 4), fail=st.booleans())
def test_a_cancelled_builder_drains_before_the_same_payload_can_be_reused(cancellations, fail):
    release = threading.Event()
    finished = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()

        def build(scenario, payload):
            loop.call_soon_threadsafe(entered.set)
            try:
                assert release.wait(10)
                if fail:
                    raise ValueError("conversion failed")
                return b"{}"
            finally:
                finished.set()

        reply = json_reply(selection_reply("chat-opd", "default", "chat-student", method="static"))
        async with fake_router(reply) as (router, url), started(url) as client:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(routing_preview, "preview_body", build)
                payload = request_payload("before")
                task = asyncio.create_task(client.select(ROUTING, CHAT, payload))
                try:
                    await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
                    for _ in range(cancellations):
                        task.cancel()
                        await asyncio.sleep(0)
                        assert not task.done()
                finally:
                    release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert finished.is_set() and not router.requests

            payload["messages"] = [{"role": "user", "content": "after"}]
            decision = await client.select(ROUTING, CHAT, payload)
            [received] = router.requests
            assert decision.rule_name == "default" and json.loads(received[3])["messages"] == payload["messages"]

    asyncio.run(run())
