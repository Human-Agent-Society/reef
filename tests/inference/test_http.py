"""The HTTP inference adapter: who owns its provider session, what limits a call, and what a provider's reply means."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import sys
import time
import traceback
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from email.utils import formatdate
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.errors import UpstreamLimit, UpstreamStatusError
from reef.inference.connections import REQUEST_PROVIDER_CONNECTIONS, REQUEST_SENDS_ONCE, ProviderConnections
from reef.inference.http import (
    HttpInferenceHandler,
    ProviderRequestHeaders,
    UpstreamCallPolicy,
    UpstreamChunks,
    UpstreamRequestHeaders,
    retry_after_seconds,
)
from reef.inference.types import REQUEST_SESSION_KEY, InferenceArtifact
from tests.support.call_policy_plugin import CallLimit, RecordingPolicy
from tests.support.polling import WAIT_SECONDS

ARTIFACT = InferenceArtifact("test-content")
CHAT_PATH = "/v1/chat/completions"
#: A whole epoch second, so that an HTTP date names it exactly.
NOW = 1_800_000_000.0


def created_sessions(monkeypatch: pytest.MonkeyPatch) -> list[aiohttp.ClientSession]:
    """Every provider session the adapter creates from now on."""
    sessions: list[aiohttp.ClientSession] = []
    create_session = aiohttp.ClientSession

    def create(*args: Any, **kwargs: Any) -> aiohttp.ClientSession:
        session = create_session(*args, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(aiohttp, "ClientSession", create)
    return sessions


def provider(path: str, answer: Callable[[web.Request], Awaitable[web.StreamResponse]]) -> TestServer:
    app = web.Application()
    app.router.add_post(path, answer)
    return TestServer(app)


async def answer_of(handler: HttpInferenceHandler, *, streamed: bool) -> bytes:
    """The whole body of one call. A stream is read to its end and closed."""
    if not streamed:
        return json.dumps(await handler.inference(ARTIFACT, CHAT_PATH, {})).encode()
    stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
    try:
        return b"".join([chunk async for chunk in stream.chunks])
    finally:
        await stream.close()


@contextlib.asynccontextmanager
async def pool() -> AsyncIterator[ProviderConnections]:
    connections = ProviderConnections()
    await connections.open()
    try:
        yield connections
    finally:
        await connections.close()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    pooled=st.booleans(),
    calls=st.lists(st.tuples(st.booleans(), st.sampled_from(["answer", "refuse", "cancel"])), min_size=1, max_size=6),
)
@example(pooled=False, calls=[(True, "answer"), (True, "refuse"), (True, "cancel")])
@example(pooled=True, calls=[(True, "answer"), (True, "refuse"), (True, "cancel")])
@example(pooled=False, calls=[(False, "answer"), (False, "refuse"), (False, "cancel")])
@example(pooled=True, calls=[(False, "answer"), (False, "refuse"), (False, "cancel")])
def test_policy_exits_and_session_lifetimes_follow_each_call_through_cancellation_and_recovery(pooled, calls):
    async def run():
        policy = RecordingPolicy()

        async def answer(request):
            wants_stream = (await request.json()).get("stream")
            if action == "refuse":
                return web.json_response({"error": {"message": "slow down"}}, status=429, headers={"Retry-After": "2"})
            if action == "cancel":
                arrived.set()
                await release.wait()
            if wants_stream:
                return web.Response(body=b"data: [DONE]\n\n", content_type="text/event-stream")
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer) as server, pool() if pooled else contextlib.nullcontext() as shared:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, call_policy=policy)
            if shared is not None:
                handler.use_connections(shared)
            for index, (streamed, action) in enumerate([*calls, (False, "answer")], 1):
                if action == "cancel":
                    arrived, release = asyncio.Event(), asyncio.Event()
                    opening = asyncio.create_task(answer_of(handler, streamed=streamed))
                    try:
                        await asyncio.wait_for(arrived.wait(), WAIT_SECONDS)
                        assert policy.active == 1 and not sessions[-1].closed
                        opening.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await opening
                        assert isinstance(policy.exits[-1], asyncio.CancelledError)
                    finally:
                        release.set()
                        opening.cancel()
                        await asyncio.gather(opening, return_exceptions=True)
                elif action == "refuse":
                    with pytest.raises(UpstreamStatusError) as error:
                        await answer_of(handler, streamed=streamed)
                    refusal = error.value
                    assert (refusal.status, refusal.limit, refusal.retry_after_seconds) == (
                        429,
                        UpstreamLimit.RATE,
                        2.0,
                    )
                    assert policy.exits[-1] is refusal
                else:
                    if streamed:
                        stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
                        try:
                            assert not sessions[-1].closed
                            assert b"".join([chunk async for chunk in stream.chunks]) == b"data: [DONE]\n\n"
                            assert policy.active == 1 and not sessions[-1].closed
                        finally:
                            await stream.close()
                    else:
                        assert await handler.inference(ARTIFACT, CHAT_PATH, {}) == {"choices": []}
                    assert policy.exits[-1] is None
                assert policy.entries == len(policy.exits) == index and policy.active == 0
                assert len(sessions) == (1 if pooled else index)
                assert sessions[-1].closed is not pooled
        assert all(session.closed for session in sessions)

    with pytest.MonkeyPatch.context() as patch:
        sessions = created_sessions(patch)
        asyncio.run(run())


@pytest.mark.integration
def test_a_saturated_pool_accepts_150_simultaneous_streams_and_reuses_an_idle_connection_afterwards() -> None:
    # More streams than aiohttp's default limit of 100 connections; the provider answers none before all arrive.
    stream_count = 150
    saved_limit: tuple[int, int] | None = None
    if sys.platform != "win32":
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        needed = 512
        if soft < needed:
            target = min(1024, hard) if hard != resource.RLIM_INFINITY else 1024
            if target > soft:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                saved_limit = (soft, hard)

    async def run() -> None:
        arrived: list[asyncio.BaseTransport | None] = []
        all_arrived = asyncio.Event()

        async def answer(request: web.Request) -> web.Response:
            await request.read()
            arrived.append(request.transport)
            if len(arrived) == stream_count:
                all_arrived.set()
            await all_arrived.wait()
            return web.Response(body=b"data: [DONE]\n\n", content_type="text/event-stream")

        async with provider(CHAT_PATH, answer) as server, pool() as connections:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=30)
            handler.use_connections(connections)
            streams = await asyncio.gather(
                *(handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True}) for _ in range(stream_count))
            )
            for stream in streams:
                assert b"".join([chunk async for chunk in stream.chunks]) == b"data: [DONE]\n\n"
                await stream.close()
            assert len(arrived) == len(set(arrived)) == stream_count
            assert await answer_of(handler, streamed=True) == b"data: [DONE]\n\n"
            assert len(arrived) == stream_count + 1 and arrived[-1] in arrived[:-1]

    try:
        asyncio.run(run())
    finally:
        if saved_limit is not None:
            resource.setrlimit(resource.RLIMIT_NOFILE, saved_limit)


@pytest.mark.integration
def test_a_foreign_loop_uses_a_private_session_and_the_owner_can_close_and_reopen_its_pool(monkeypatch):
    sessions = created_sessions(monkeypatch)
    connections = ProviderConnections()

    async def read():
        return connections.session_on_running_loop()

    async def call(streamed):
        async def answer(request):
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            handler.use_connections(connections)
            assert json.loads(await answer_of(handler, streamed=streamed)) == {"choices": []}

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(connections.open())
        owner = loop.run_until_complete(read())
        assert owner is connections.session and owner is not None
        assert asyncio.run(read()) is None
        asyncio.run(call(True))
        assert len(sessions) == 2 and sessions[1].closed and not owner.closed
        with pytest.raises(RuntimeError, match="are open"):
            loop.run_until_complete(connections.open())
        loop.run_until_complete(call(False))
        assert len(sessions) == 2 and loop.run_until_complete(read()) is owner
        loop.run_until_complete(connections.close())
        assert owner.closed and connections.session is None and loop.run_until_complete(read()) is None
        loop.run_until_complete(connections.open())
        loop.run_until_complete(call(True))
        assert len(sessions) == 3 and loop.run_until_complete(read()) is sessions[-1]
    finally:
        loop.run_until_complete(connections.close())
        loop.close()
    assert all(session.closed for session in sessions)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(extra=st.lists(st.tuples(st.booleans(), st.booleans()), max_size=8))
@example(extra=[])
def test_given_and_scoped_pools_reuse_distinct_connections_and_unscoped_calls_use_neither(extra):
    async def run():
        arrived = []

        async def answer(request):
            arrived.append(request.transport)
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer) as server, pool() as scoped, pool() as given:
            plain, explicit = (HttpInferenceHandler(str(server.make_url("")), timeout_s=5) for _ in range(2))
            explicit.use_connections(given)
            with scoped.while_call_runs():
                for use_given, streamed in [(False, False), (True, False), (False, False), (True, False), *extra]:
                    handler = explicit if use_given else plain
                    assert json.loads(await answer_of(handler, streamed=streamed)) == {"choices": []}
                    assert arrived[-1] is arrived[int(use_given)]
            assert arrived[0] is not arrived[1]
            await answer_of(plain, streamed=False)
            assert len(set(arrived)) == 3
            await answer_of(explicit, streamed=True)
            assert arrived[-1] is arrived[1]

    asyncio.run(run())


@pytest.mark.integration
def test_call_scopes_are_isolated_across_interleaved_completion_failure_and_cancellation() -> None:
    async def run() -> None:
        outer = ProviderConnections()
        barrier = asyncio.Barrier(3)
        entered = asyncio.Event()

        async def call(end: str):
            inner = ProviderConnections()
            try:
                with inner.while_call_runs(sends_once=True):
                    await barrier.wait()
                    assert REQUEST_PROVIDER_CONNECTIONS.get() is inner and REQUEST_SENDS_ONCE.get() is True
                    if end == "error":
                        raise ConnectionError("the provider failed")
                    if end == "cancellation":
                        entered.set()
                        await asyncio.Event().wait()
                    return "finished"
            finally:
                assert REQUEST_PROVIDER_CONNECTIONS.get() is outer and REQUEST_SENDS_ONCE.get() is False

        with outer.while_call_runs():
            tasks = [asyncio.create_task(call(end)) for end in ("return", "error", "cancellation")]
            await asyncio.wait_for(entered.wait(), timeout=WAIT_SECONDS)
            assert REQUEST_PROVIDER_CONNECTIONS.get() is outer and REQUEST_SENDS_ONCE.get() is False
            tasks[-1].cancel()
            done, failed, cancelled = await asyncio.gather(*tasks, return_exceptions=True)
            assert done == "finished"
            assert isinstance(failed, ConnectionError)
            assert isinstance(cancelled, asyncio.CancelledError)
        assert REQUEST_PROVIDER_CONNECTIONS.get() is None and REQUEST_SENDS_ONCE.get() is False

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(encoding=st.sampled_from(["gzip", "deflate"]), size=st.integers(1, 10**7), invalid=st.booleans())
@example(encoding="gzip", size=60010, invalid=False)
@example(encoding="deflate", size=60010, invalid=False)
@example(encoding="gzip", size=1, invalid=True)
@example(encoding="deflate", size=1, invalid=True)
def test_stream_refusals_decode_compressed_errors_and_keep_plain_text_if_the_encoding_is_wrong(
    encoding, size, invalid
):
    text = f"The input ({size} tokens) is longer than the model's context length (65536)"
    message = json.dumps({"error": {"message": text}}).encode()
    compress = gzip.compress if encoding == "gzip" else zlib.compress

    async def refuse(request):
        await request.read()
        return web.Response(
            status=400,
            body=message if invalid else compress(message),
            headers={"Content-Encoding": encoding, "Content-Type": "application/json"},
        )

    async def run():
        async with provider(CHAT_PATH, refuse) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            with pytest.raises(UpstreamStatusError) as caught:
                await answer_of(handler, streamed=True)
            assert caught.value.status == 400 and str(caught.value).endswith(message.decode())
            if not invalid:
                with pytest.raises(UpstreamStatusError) as buffered:
                    await answer_of(handler, streamed=False)
                assert str(buffered.value) == str(caught.value)

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("body", "content_type"),
    [
        (b"{not json", "application/json"),
        (b"[]", "application/json"),
        (b"", "application/json"),
        (b'{"text": "\xff"}', "application/json"),
        (b'{"choices": []}', "text/plain"),
    ],
    ids=["malformed", "array", "empty", "undecodable", "content_type"],
)
def test_a_successful_status_with_an_unusable_body_is_a_provider_failure(body: bytes, content_type: str) -> None:
    async def run() -> None:
        attempts = []

        async def answer(request: web.Request) -> web.Response:
            attempts.append(await request.json())
            if len(attempts) == 1:
                return web.Response(body=body, content_type=content_type, charset="utf-8")
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            with pytest.raises(UpstreamStatusError) as error:
                await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"})
            # 502: the provider failed on its own account, so the caller's request is not blamed.
            assert error.value.status == 502 and error.value.is_unusable_answer
            assert await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"}) == {"choices": []}
            assert attempts == [{"model": "student"}] * 2

    asyncio.run(run())


@pytest.mark.integration
def test_provider_status_controls_the_same_error_body_across_success_refusal_and_recovery() -> None:
    async def run() -> None:
        error_body = {"choices": [], "error": {"code": "payment_required", "message": "max_tokens too large"}}
        statuses = iter([200, 422, 200])

        async def answer(request: web.Request) -> web.Response:
            status = next(statuses)
            return web.json_response(
                error_body if (await request.json())["model"] == "student" else {"choices": []}, status=status
            )

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            assert await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"}) == error_body
            with pytest.raises(UpstreamStatusError) as error:
                await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"})
            assert error.value.status == 422 and "max_tokens too large" in str(error.value)
            assert await handler.inference(ARTIFACT, CHAT_PATH, {"model": "teacher"}) == {"choices": []}

    asyncio.run(run())


@pytest.mark.property
@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        ("3", 3.0),
        (" 0 ", 0.0),
        (formatdate(NOW + 5, usegmt=True), 5.0),
        # An RFC 2822 date with the zone -0000 names no zone; it reads as GMT.
        (formatdate(NOW + 5), 5.0),
        (formatdate(NOW - 60, usegmt=True), 0.0),
        ("1.5", None),
        ("-1", None),
        ("soon", None),
        ("", None),
        (None, None),
        ("9" * 400, None),
        # A year that no date holds is no wait, and does not raise.
        ("Wed, 21 Oct 999999999999999999999 07:28:00 GMT", None),
    ],
)
def test_a_retry_after_header_is_whole_seconds_or_an_http_date(value: str | None, seconds: float | None) -> None:
    assert retry_after_seconds(value, NOW) == seconds
    # A relative wait ignores elapsed time. An absolute date counts down to zero.
    for elapsed in (1, 5, 60):
        expected = max(0, seconds - elapsed) if value and "," in value and seconds is not None else seconds
        assert retry_after_seconds(value, NOW + elapsed) == expected


RATE, PAYMENT, ACCESS = UpstreamLimit.RATE, UpstreamLimit.PAYMENT, UpstreamLimit.ACCESS
UNTYPED_402 = b'{"error": {"code": 402, "message": "Insufficient credits"}}'
# A gateway that wraps the provider's refusal: the code is text, and the provider's number is in the message.
WRAPPED = json.dumps(
    {"error": {"message": 'OpenrouterException - {"error":{"code":402}}', "type": None, "param": None, "code": "402"}}
).encode()


def limited(**metadata: object) -> bytes:
    """An OpenRouter 402 whose ``error.metadata`` is ``metadata``."""
    return json.dumps({"error": {"code": 402, "message": "refused", "metadata": metadata}}).encode()


@pytest.mark.property
@pytest.mark.parametrize(
    ("status", "body", "without_wait", "with_wait"),
    [
        (429, b'{"error":{"message":"slow down"}}', RATE, RATE),
        (429, b"No deployments available", RATE, RATE),
        (429, b'{"error":{"type":"insufficient_quota"}}', PAYMENT, PAYMENT),
        (429, b'{"error":{"code":"insufficient_quota"}}', PAYMENT, PAYMENT),
        (402, UNTYPED_402, PAYMENT, RATE),
        (402, WRAPPED, PAYMENT, RATE),
        (402, b"", PAYMENT, RATE),
        (402, b"[402]", PAYMENT, RATE),
        (402, limited(limit_source=["openrouter_in_flight_budget"]), PAYMENT, RATE),
        (402, limited(limit_source="openrouter_in_flight_budget"), RATE, RATE),
        (402, limited(limit_source="openrouter_credits"), PAYMENT, PAYMENT),
        (402, limited(limit_source="openrouter_key_limit"), PAYMENT, PAYMENT),
        (402, limited(limit_source="openrouter_credits", reason="weight_exceeds_budget"), PAYMENT, PAYMENT),
        (402, limited(reason="weight_exceeds_budget"), PAYMENT, PAYMENT),
        (402, limited(limit_source="another_budget"), PAYMENT, RATE),
        (402, limited(limit_source={"name": "openrouter_credits"}), PAYMENT, RATE),
        (403, limited(limit_source="openrouter_guardrail_budget"), PAYMENT, PAYMENT),
        (403, limited(limit_source="openrouter_workspace_budget"), PAYMENT, PAYMENT),
        (403, limited(limit_source="openrouter_key_limit"), PAYMENT, PAYMENT),
        (403, limited(reasons=["violence"], flagged_input="..."), None, None),
        (403, limited(limit_source="openrouter_credits"), ACCESS, ACCESS),
        (403, b'{"error":{"code":403,"message":"Forbidden"}}', ACCESS, ACCESS),
        (403, b"Forbidden", ACCESS, ACCESS),
        (401, b'{"error":{"code":401,"message":"No auth credentials found"}}', ACCESS, ACCESS),
        (503, b"{}", None, None),
    ],
)
def test_only_a_valid_wait_can_change_the_limit_of_a_provider_refusal(
    status: int, body: bytes, without_wait: UpstreamLimit | None, with_wait: UpstreamLimit | None
) -> None:
    handler = HttpInferenceHandler("http://provider.invalid")
    for header, seconds in ((None, None), ("invalid", None), ("0", 0), (" 5 ", 5)):
        refusal = handler.status_error(status, body.decode(), header)
        assert refusal.status == status and refusal.retry_after_seconds == seconds
        assert refusal.limit == (without_wait if seconds is None else with_wait)


@pytest.mark.integration
@pytest.mark.parametrize("streams", [False, True], ids=["buffered", "stream"])
@pytest.mark.parametrize(
    ("status", "body", "retry_after", "limit", "wait_seconds"),
    [
        (429, b'{"error":{"message":"slow down"}}', "2", RATE, 2.0),
        (402, b"\xffPayment Required", None, PAYMENT, None),
        (403, limited(limit_source="openrouter_workspace_budget"), "5", PAYMENT, 5.0),
        (401, b"Forbidden", None, ACCESS, None),
        (503, b"{}", "7", None, 7.0),
    ],
)
def test_a_provider_refusal_keeps_its_status_wait_and_limit_and_is_sent_once(
    streams: bool,
    status: int,
    body: bytes,
    retry_after: str | None,
    limit: UpstreamLimit | None,
    wait_seconds: float | None,
) -> None:
    async def run() -> None:
        requests: list[bytes] = []

        async def answer(request: web.Request) -> web.Response:
            requests.append(await request.read())
            if len(requests) == 2:
                return web.json_response({"choices": []})
            headers = {} if retry_after is None else {"Retry-After": retry_after}
            return web.Response(body=body, status=status, headers=headers, content_type="application/json")

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, error_label="inference provider")
            with pytest.raises(UpstreamStatusError) as error:
                if streams:
                    await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
                else:
                    await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"})
            assert len(requests) == 1
            assert await handler.inference(ARTIFACT, CHAT_PATH, {"model": "teacher"}) == {"choices": []}
        refusal = error.value
        # An error body that is not UTF-8 keeps the status too.
        assert (refusal.status, refusal.limit, refusal.retry_after_seconds) == (status, limit, wait_seconds)
        assert str(refusal).startswith(f"inference provider returned {status}: ")
        assert len(requests) == 2
        assert json.loads(requests[1])["model"] == "teacher"

    asyncio.run(run())


class ClosingProvider:
    """A raw HTTP/1.1 provider that answers ``{"choices": []}`` and keeps each connection open.

    ``answers_per_connection`` is None, or the count of requests that it answers on one connection: it closes the
    connection when the next request arrives, without an answer, as a server does that closes an idle kept-alive
    connection as a call starts. ``answers_before_cut`` is None, or the count of requests that it answers whole on
    one connection: it answers the next with its headers and part of its body, then closes. ``connections`` counts the
    connections it accepted, ``requests`` the requests it read.
    """

    def __init__(self, *, answers_per_connection: int | None = None, answers_before_cut: int | None = None) -> None:
        self.answers_per_connection = answers_per_connection
        self.answers_before_cut = answers_before_cut
        self.connections = 0
        self.requests = 0
        self.server: asyncio.Server | None = None

    async def __aenter__(self) -> str:
        self.server = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    async def __aexit__(self, *exc_info: object) -> None:
        if self.server is not None:
            self.server.close()

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        served_on_connection = 0
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in head.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                )
                await reader.readexactly(length)
                self.requests += 1
                if self.answers_per_connection is not None and served_on_connection == self.answers_per_connection:
                    return
                served_on_connection += 1
                body = b'{"choices": []}'
                if served_on_connection - 1 == self.answers_before_cut:
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n")
                    writer.write(body)
                    await writer.drain()
                    return
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
        except asyncio.IncompleteReadError:
            return
        finally:
            writer.close()


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    source=st.sampled_from(["given", "scoped", "private"]),
    warmups=st.integers(0, 4),
    once=st.booleans(),
    cut=st.booleans(),
    streamed=st.booleans(),
    limit=st.one_of(st.none(), st.integers(1, 4)),
)
@example(source="given", warmups=1, once=False, cut=False, streamed=False, limit=None)
@example(source="given", warmups=1, once=False, cut=False, streamed=True, limit=None)
@example(source="given", warmups=1, once=False, cut=False, streamed=False, limit=2.5)
@example(source="given", warmups=1, once=False, cut=False, streamed=True, limit=2.5)
@example(source="given", warmups=1, once=True, cut=False, streamed=False, limit=None)
@example(source="scoped", warmups=1, once=True, cut=False, streamed=False, limit=None)
@example(source="given", warmups=1, once=False, cut=True, streamed=False, limit=None)
@example(source="given", warmups=0, once=False, cut=False, streamed=False, limit=None)
@example(source="private", warmups=0, once=False, cut=False, streamed=False, limit=None)
def test_only_a_reused_connection_that_closed_before_headers_can_retry_and_only_inside_its_call(
    source, warmups, once, cut, streamed, limit
):
    primed = warmups if source != "private" else 0
    provider_server = (
        ClosingProvider(answers_before_cut=primed) if cut else ClosingProvider(answers_per_connection=primed)
    )
    connect_limits = []
    post = aiohttp.ClientSession.post

    def keep_limit(session, url, *, timeout, **arguments):
        connect_limits.append(timeout.sock_connect)
        return post(session, url, timeout=timeout, **arguments)

    async def run():
        policy = RecordingPolicy()
        async with provider_server as url, pool() as shared:
            handler = HttpInferenceHandler(url, timeout_s=5, connect_timeout_s=limit, call_policy=policy)
            if source == "given":
                handler.use_connections(shared)

            async def success():
                assert json.loads(await answer_of(handler, streamed=streamed)) == {"choices": []}

            # The given pool also honors sends_once when the request has a different scoped pool.
            scope = shared if source == "scoped" else ProviderConnections()
            with scope.while_call_runs(sends_once=once):
                for _ in range(primed):
                    await success()
                retry = bool(primed) and not cut and not once
                if retry:
                    await success()
                    assert policy.exits == [None] * (primed + 1)
                else:
                    error = aiohttp.ClientPayloadError if cut else aiohttp.ServerDisconnectedError
                    with pytest.raises(error) as failed:
                        await answer_of(handler, streamed=streamed)
                    assert policy.exits == [None] * primed + [failed.value]
                sends = primed + 1 + int(retry)
                assert (provider_server.connections, provider_server.requests) == (1 + int(retry), sends)
                assert connect_limits == [limit] * sends
                assert policy.entries == primed + 1 and policy.active == 0
                provider_server.answers_per_connection = provider_server.answers_before_cut = None
                await success()
                assert provider_server.requests == sends + 1 and provider_server.connections == 2
                assert policy.entries == len(policy.exits) == primed + 2 and policy.exits[-1] is None

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(aiohttp.ClientSession, "post", keep_limit)
        asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(streamed=st.booleans(), follow=st.booleans(), status=st.sampled_from([307, 308]))
@example(streamed=True, follow=False, status=307)
@example(streamed=False, follow=False, status=307)
@example(streamed=False, follow=True, status=307)
def test_redirects_neither_replay_a_completed_hop_nor_contact_a_disallowed_destination(streamed, follow, status):
    async def run():
        target = ClosingProvider(answers_per_connection=0)
        hops = []
        async with target as destination:

            async def redirect(request):
                await request.read()
                hops.append(request.headers.get("Authorization"))
                if len(hops) == 2:
                    return web.Response(status=status, headers={"Location": destination + CHAT_PATH})
                return web.json_response({"choices": []})

            async with provider(CHAT_PATH, redirect) as server, pool() as shared:
                handler = HttpInferenceHandler(
                    str(server.make_url("")),
                    request_headers=ProviderRequestHeaders("sk-provider-key"),
                    allow_redirects=follow,
                    timeout_s=5,
                )
                handler.use_connections(shared)
                assert json.loads(await answer_of(handler, streamed=streamed)) == {"choices": []}
                if follow:
                    with pytest.raises(aiohttp.ServerDisconnectedError):
                        await answer_of(handler, streamed=streamed)
                else:
                    with pytest.raises(UpstreamStatusError, match=f"returned {status}") as error:
                        await answer_of(handler, streamed=streamed)
                    assert error.value.status == 502 and "sk-provider-key" not in str(error.value)
                assert target.connections == target.requests == int(follow)
                assert hops == ["Bearer sk-provider-key"] * 2
                assert json.loads(await answer_of(handler, streamed=streamed)) == {"choices": []}
                assert len(hops) == 3 and target.requests == int(follow)

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(handler_limit=st.booleans(), pieces=st.lists(st.binary(min_size=1, max_size=24), min_size=1, max_size=3))
@example(handler_limit=True, pieces=[b"two"])
@example(handler_limit=False, pieces=[b"two"])
def test_timed_out_reads_resume_at_the_same_byte_and_a_complete_stream_clears_the_failure(handler_limit, pieces):
    async def run():
        ready = [asyncio.Event() for _ in pieces]
        policy = RecordingPolicy()

        async def answer(request):
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b"one ")
            for release, piece in zip(ready, pieces, strict=True):
                await release.wait()
                await response.write(piece)
            return response

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(
                str(server.make_url("")),
                timeout_s=20,
                stream_idle_timeout_s=0.5 if handler_limit else None,
                call_policy=policy,
            )
            stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            chunks = aiter(stream.chunks)
            try:
                assert await anext(chunks) == b"one "
                for release, piece in zip(ready, pieces, strict=True):
                    with pytest.raises(TimeoutError) as silence:
                        await asyncio.wait_for(anext(chunks), None if handler_limit else 0.05)
                    if handler_limit:
                        assert str(silence.value) == "the provider's stream sent nothing for 0.5 seconds"
                    assert policy.active == 1 and not policy.exits
                    release.set()
                    body = await anext(chunks)
                    while len(body) < len(piece):
                        body += await anext(chunks)
                    assert body == piece
                with pytest.raises(StopAsyncIteration):
                    await anext(chunks)
            finally:
                for release in ready:
                    release.set()
                await stream.close()
            assert policy.active == 0 and policy.exits == [None]

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("arrived", ["bytes", "the end"])
def test_a_stalled_loop_delivers_buffered_bytes_or_eof_once_and_completes_the_call_without_a_timeout(
    arrived: str,
) -> None:
    """The loop runs again after the idle limit, so it finds the limit and the provider's bytes at the same time."""

    async def run() -> None:
        reading = asyncio.Event()

        async def answer(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b"one")
            await reading.wait()
            await (response.write(b"two") if arrived == "bytes" else response.write_eof())
            time.sleep(0.4)
            return response

        async with provider(CHAT_PATH, answer) as server:
            policy = RecordingPolicy()
            handler = HttpInferenceHandler(
                str(server.make_url("")), timeout_s=5, stream_idle_timeout_s=0.3, call_policy=policy
            )
            stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            chunks = aiter(stream.chunks)
            try:
                assert await anext(chunks) == b"one"
                reading.set()
                assert b"".join([chunk async for chunk in chunks]) == (b"two" if arrived == "bytes" else b"")
                with pytest.raises(StopAsyncIteration):
                    await anext(chunks)
            finally:
                reading.set()
                await stream.close()
            assert policy.active == 0 and policy.exits == [None]

    asyncio.run(run())


@pytest.mark.integration
def test_header_wait_is_outside_the_idle_limit_for_both_transports_and_reuses_the_connection():
    async def run():
        transports = []

        async def answer_late(request):
            await request.read()
            transports.append(request.transport)
            await asyncio.sleep(0.6)
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer_late) as server, pool() as shared:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, stream_idle_timeout_s=0.3)
            handler.use_connections(shared)
            assert json.loads(await answer_of(handler, streamed=False)) == {"choices": []}
            assert json.loads(await answer_of(handler, streamed=True)) == {"choices": []}
            assert len(transports) == 2 and transports[0] is transports[1]

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    end=st.sampled_from(["read", "cut", "silent", "closed early", "read cancelled"]), close_peer_first=st.booleans()
)
@example(end="read", close_peer_first=True)
@example(end="cut", close_peer_first=False)
@example(end="silent", close_peer_first=True)
@example(end="closed early", close_peer_first=False)
@example(end="read cancelled", close_peer_first=True)
def test_overlapping_streams_release_their_own_policy_scope_once_in_either_close_order(end, close_peer_first):
    async def run() -> None:
        policy, release = RecordingPolicy(), asyncio.Event()

        async def answer(request: web.Request) -> web.StreamResponse:
            if (await request.json()).get("peer"):
                return web.Response(body=b"peer")
            response = web.StreamResponse(headers={"Content-Length": "6"})
            await response.prepare(request)
            await response.write(b"one")
            if end == "read":
                await response.write(b"two")
            elif end == "cut" and request.transport is not None:
                request.transport.close()
            else:
                await release.wait()
            return response

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(
                str(server.make_url("")),
                timeout_s=5,
                stream_idle_timeout_s=0.3 if end == "silent" else None,
                call_policy=policy,
            )
            peer = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True, "peer": True})
            assert b"".join([chunk async for chunk in peer.chunks]) == b"peer"
            stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            chunks = aiter(stream.chunks)
            failure = None
            try:
                if end == "read":
                    assert b"".join([chunk async for chunk in chunks]) == b"onetwo"
                elif end in ("cut", "silent"):
                    with pytest.raises(aiohttp.ClientPayloadError if end == "cut" else TimeoutError) as caught:
                        async for chunk in chunks:
                            assert chunk == b"one"
                    failure = caught.value
                elif end == "read cancelled":
                    assert await anext(chunks) == b"one"
                    with pytest.raises(TimeoutError):
                        await asyncio.wait_for(anext(chunks), 0.05)
                assert (policy.active, policy.exits) == (2, [])
                if close_peer_first:
                    await peer.close()
                    assert (policy.active, policy.exits) == (1, [None])
                frames = traceback.extract_tb(failure.__traceback__) if failure is not None else []
                # The task that closes a stream can be another one than the task that opened it.
                await asyncio.create_task(stream.close())
                await stream.close()
                if not close_peer_first:
                    assert (policy.active, policy.exits) == (1, [failure])
                await peer.close()
                assert policy.active == 0 and policy.entries == 2
                assert policy.exits == ([None, failure] if close_peer_first else [failure, None])
                if failure is not None:
                    assert frames and traceback.extract_tb(failure.__traceback__) == frames, "the close lost frames"
            finally:
                release.set()
                await peer.close()
                await stream.close()

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(streamed=st.booleans(), capacity=st.integers(1, 5))
@example(streamed=False, capacity=1)
@example(streamed=True, capacity=1)
def test_full_or_waiting_admission_sends_nothing_until_capacity_returns(streamed, capacity):
    async def run():
        requests = []

        async def answer(request):
            requests.append(request)
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer) as server:
            url = str(server.make_url(""))
            limit = CallLimit(capacity)
            limited = HttpInferenceHandler(url, timeout_s=5, call_policy=limit)
            live = [await limited.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True}) for _ in range(capacity)]
            try:
                with pytest.raises(
                    UpstreamStatusError, match=f"the limit of {capacity} concurrent calls is reached"
                ) as refusal:
                    await answer_of(limited, streamed=streamed)
                assert (refusal.value.status, refusal.value.retry_after_seconds) == (429, 1.0)
                assert len(requests) == limit.active == capacity
                await live[-1].close()
                assert json.loads(await answer_of(limited, streamed=streamed)) == {"choices": []}
                assert len(requests) == capacity + 1 and limit.active == capacity - 1
            finally:
                for stream in live:
                    await stream.close()
            assert limit.active == 0
            policy = RecordingPolicy()
            policy.free.clear()
            waiting = HttpInferenceHandler(url, timeout_s=5, call_policy=policy)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(answer_of(waiting, streamed=streamed), 0.05)
            assert (policy.entries, policy.active, policy.exits) == (1, 0, [])
            assert len(requests) == capacity + 1
            policy.free.set()
            assert json.loads(await answer_of(waiting, streamed=streamed)) == {"choices": []}
            assert (policy.entries, policy.active, policy.exits) == (2, 0, [None])
            assert len(requests) == capacity + 2

    asyncio.run(run())


class SuppressingScope(contextlib.AbstractAsyncContextManager[None]):
    async def __aexit__(self, *exc_info: object) -> bool:
        return True


class SuppressingPolicy(UpstreamCallPolicy):
    """Break the contract of the exit: it does not let the error of the call pass."""

    def admit(self, artifact: InferenceArtifact | None, path: str) -> SuppressingScope:
        return SuppressingScope()


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(streamed=st.booleans(), status=st.integers(400, 599))
@example(streamed=False, status=500)
@example(streamed=True, status=500)
def test_suppressed_provider_errors_fail_the_call_and_leave_the_pool_ready_for_recovery(streamed, status):
    calls = []

    async def refuse(request):
        calls.append(request.transport)
        return web.json_response({}, status=status if len(calls) == 1 else 200)

    async def run() -> None:
        async with provider(CHAT_PATH, refuse) as server, pool() as shared:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, call_policy=SuppressingPolicy())
            handler.use_connections(shared)
            with pytest.raises(RuntimeError, match="UpstreamCallPolicy suppressed the error"):
                await answer_of(handler, streamed=streamed)
            assert json.loads(await answer_of(handler, streamed=streamed)) == {}
            assert len(calls) == 2 and calls[0] is calls[1]

    asyncio.run(run())


class CurrentTokenHeaders(UpstreamRequestHeaders):
    """Send the credential ``token`` as it is now, and the session key of the call.

    ``token`` is the current credential, a string that the test changes; it starts as ``"expired"``. ``calls`` is the
    number of times that the handler asked for headers, 0 or more. ``headers`` adds 1 to ``calls`` and returns
    ``Authorization: Bearer <token>`` and ``x-session``, the session key of the call or an empty string.
    """

    def __init__(self) -> None:
        self.token = "expired"
        self.calls = 0

    def headers(self, artifact: InferenceArtifact, path: str) -> Mapping[str, str]:
        self.calls += 1
        return {"Authorization": f"Bearer {self.token}", "x-session": REQUEST_SESSION_KEY.get() or ""}


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(
    calls=st.lists(
        st.tuples(st.from_regex("session-[0-9]{1,6}", fullmatch=True), st.booleans()), min_size=1, max_size=6
    )
)
@example(calls=[("session-0", False), ("session-1", False)])
@example(calls=[("session-0", True), ("session-1", True)])
def test_each_admission_refreshes_headers_and_only_exits_after_its_session_closes(
    calls: list[tuple[str, bool]],
) -> None:
    headers = CurrentTokenHeaders()
    closed_at_exit: list[bool] = []

    class RenewingPolicy(UpstreamCallPolicy):
        """Renew the credential while the call waits for its admission."""

        @contextlib.asynccontextmanager
        async def admit(self, artifact: InferenceArtifact | None, path: str) -> AsyncIterator[None]:
            headers.token = f"token-{headers.calls}"
            yield
            closed_at_exit.append(sessions[-1].closed)

    async def run() -> None:
        received: list[tuple[str, str]] = []

        async def answer(request: web.Request) -> web.Response:
            received.append((request.headers["Authorization"], request.headers["x-session"]))
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(
                str(server.make_url("")), timeout_s=5, request_headers=headers, call_policy=RenewingPolicy()
            )
            for session_key, streamed in calls:
                token = REQUEST_SESSION_KEY.set(session_key)
                try:
                    await answer_of(handler, streamed=streamed)
                finally:
                    REQUEST_SESSION_KEY.reset(token)
                assert REQUEST_SESSION_KEY.get() is None
                assert closed_at_exit == [True] * headers.calls
        assert received == [(f"Bearer token-{i}", key) for i, (key, _) in enumerate(calls)]
        assert headers.calls == len(sessions) == len(calls)

    with pytest.MonkeyPatch.context() as patch:
        sessions = created_sessions(patch)
        asyncio.run(run())


@pytest.mark.property
def test_time_limits_agree_at_the_positive_finite_boundary() -> None:
    url = "https://provider.example"
    for seconds in (2.0**power for power in range(-20, 21)):
        HttpInferenceHandler(url, timeout_s=seconds, connect_timeout_s=seconds, stream_idle_timeout_s=seconds)
        UpstreamChunks(aiohttp.streams.EmptyStreamReader(), seconds)
        with pytest.raises(ValueError, match="timeout_s must be positive"):
            HttpInferenceHandler(url, timeout_s=-seconds)
    for seconds in (0.0, float("nan"), float("-inf")):
        with pytest.raises(ValueError, match="timeout_s must be positive"):
            HttpInferenceHandler(url, timeout_s=seconds)
    for bad in (-1.0, 0.0, float("nan"), float("-inf"), float("inf")):
        with pytest.raises(ValueError, match="connect_timeout_s must be None or a positive finite number"):
            HttpInferenceHandler(url, connect_timeout_s=bad)
        with pytest.raises(ValueError, match="stream_idle_timeout_s must be None or a positive finite number"):
            HttpInferenceHandler(url, stream_idle_timeout_s=bad)
        with pytest.raises(ValueError, match="idle_timeout_s must be None or a positive finite number"):
            UpstreamChunks(aiohttp.streams.EmptyStreamReader(), bad)
