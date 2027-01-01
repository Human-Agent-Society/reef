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

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from tests.support.call_policy_plugin import CallLimit, RecordingPolicy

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

ARTIFACT = InferenceArtifact("test-content")
CHAT_PATH = "/v1/chat/completions"
#: A whole epoch second, so that an HTTP date names it exactly.
NOW = 1_800_000_000.0


def created_sessions(monkeypatch: pytest.MonkeyPatch) -> list[aiohttp.ClientSession]:
    """Every provider session the adapter creates from now on."""
    sessions: list[aiohttp.ClientSession] = []
    create_session = aiohttp.ClientSession

    def create(*args: object, **kwargs: object) -> aiohttp.ClientSession:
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


@pytest.mark.integration
def test_cancellation_while_waiting_for_provider_headers_closes_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = created_sessions(monkeypatch)

    async def run() -> None:
        arrived, release = asyncio.Event(), asyncio.Event()

        async def headers_later(request: web.Request) -> web.Response:
            await request.read()
            arrived.set()
            await release.wait()
            return web.Response(body=b"data: [DONE]\n\n", content_type="text/event-stream")

        async with provider(CHAT_PATH, headers_later) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            opening = asyncio.create_task(handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True}))
            try:
                await asyncio.wait_for(arrived.wait(), 5)
                opening.cancel()
                # The cancellation reaches the caller unchanged.
                with pytest.raises(asyncio.CancelledError):
                    await opening
                [session] = sessions
                assert session.closed
            finally:
                release.set()
                opening.cancel()
                await asyncio.gather(opening, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("status", [200, 429])
def test_a_returned_stream_owns_its_session_until_it_is_closed(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    sessions = created_sessions(monkeypatch)

    async def run() -> None:
        async def answer(request: web.Request) -> web.Response:
            return web.Response(body=b"data: [DONE]\n\n", content_type="text/event-stream", status=status)

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            if status != 200:
                # A provider error status is read, and its session closed, before the error reaches the caller.
                with pytest.raises(UpstreamStatusError) as error:
                    await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
                assert error.value.status == status
                [session] = sessions
                assert session.closed
                return
            stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            try:
                [session] = sessions
                assert not session.closed
                assert b"".join([chunk async for chunk in stream.chunks]) == b"data: [DONE]\n\n"
            finally:
                await stream.close()
            assert session.closed

    asyncio.run(run())


@pytest.mark.integration
def test_shared_connections_open_as_many_connections_as_concurrent_streams_need() -> None:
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

        async with provider(CHAT_PATH, answer) as server:
            connections = ProviderConnections()
            await connections.open()
            try:
                handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
                handler.use_connections(connections)
                streams = await asyncio.gather(
                    *(handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True}) for _ in range(stream_count))
                )
                for stream in streams:
                    assert b"".join([chunk async for chunk in stream.chunks]) == b"data: [DONE]\n\n"
                    await stream.close()
            finally:
                await connections.close()
        assert len(set(arrived)) == stream_count

    try:
        asyncio.run(run())
    finally:
        if saved_limit is not None:
            resource.setrlimit(resource.RLIMIT_NOFILE, saved_limit)


@pytest.mark.integration
def test_shared_connections_serve_only_the_event_loop_that_opened_them() -> None:
    connections = ProviderConnections()

    async def open_and_read() -> aiohttp.ClientSession | None:
        await connections.open()
        return connections.session_on_running_loop()

    async def read() -> aiohttp.ClientSession | None:
        return connections.session_on_running_loop()

    loop = asyncio.new_event_loop()
    try:
        session = loop.run_until_complete(open_and_read())
        assert session is not None and session is connections.session
        assert asyncio.run(read()) is None, "another event loop makes a session of its own"
        with pytest.raises(RuntimeError, match="are open"):
            loop.run_until_complete(connections.open())
        loop.run_until_complete(connections.close())
        assert session.closed and connections.session is None and loop.run_until_complete(read()) is None
    finally:
        loop.close()


@pytest.mark.integration
def test_connections_given_to_a_handler_come_before_those_of_the_running_call() -> None:
    async def run() -> None:
        arrived: list[asyncio.BaseTransport | None] = []

        async def answer(request: web.Request) -> web.Response:
            arrived.append(request.transport)
            return web.json_response({"choices": []})

        of_call, given = ProviderConnections(), ProviderConnections()
        async with provider(CHAT_PATH, answer) as server:
            await of_call.open()
            await given.open()
            try:
                plain, handler = (HttpInferenceHandler(str(server.make_url("")), timeout_s=5) for _ in range(2))
                handler.use_connections(given)
                with of_call.while_call_runs():
                    for caller in (plain, handler, plain, handler):
                        assert await caller.inference(ARTIFACT, CHAT_PATH, {}) == {"choices": []}
                await plain.inference(ARTIFACT, CHAT_PATH, {})
            finally:
                await given.close()
                await of_call.close()
        assert arrived[0] is arrived[2] and arrived[1] is arrived[3]
        assert len(set(arrived)) == 3, "each pool has its connection, and a call outside both opens one"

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
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert REQUEST_PROVIDER_CONNECTIONS.get() is outer and REQUEST_SENDS_ONCE.get() is False
            tasks[-1].cancel()
            done, failed, cancelled = await asyncio.gather(*tasks, return_exceptions=True)
            assert done == "finished"
            assert isinstance(failed, ConnectionError)
            assert isinstance(cancelled, asyncio.CancelledError)
        assert REQUEST_PROVIDER_CONNECTIONS.get() is None and REQUEST_SENDS_ONCE.get() is False

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("encoding", ["gzip", "deflate"])
def test_a_compressed_error_body_of_a_stream_reaches_the_caller_as_its_text(encoding: str) -> None:
    # A stream's session reads the provider's bytes as they are, so its error body was compressed text.
    message = b'{"error": {"message": "The input (60010 tokens) is longer than the model\'s context length (65536)"}}'
    compressed = gzip.compress(message) if encoding == "gzip" else zlib.compress(message)

    async def refuse(request: web.Request) -> web.Response:
        await request.read()
        return web.Response(
            status=400, body=compressed, headers={"Content-Encoding": encoding, "Content-Type": "application/json"}
        )

    async def run() -> UpstreamStatusError:
        async with provider(CHAT_PATH, refuse) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            with pytest.raises(UpstreamStatusError) as caught:
                await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            return caught.value

    error = asyncio.run(run())
    assert error.status == 400 and "longer than the model's context length (65536)" in str(error)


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
            headers = {} if retry_after is None else {"Retry-After": retry_after}
            return web.Response(body=body, status=status, headers=headers, content_type="application/json")

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, error_label="inference provider")
            with pytest.raises(UpstreamStatusError) as error:
                if streams:
                    await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
                else:
                    await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"})
        refusal = error.value
        # An error body that is not UTF-8 keeps the status too.
        assert (refusal.status, refusal.limit, refusal.retry_after_seconds) == (status, limit, wait_seconds)
        assert str(refusal).startswith(f"inference provider returned {status}: ")
        assert len(requests) == 1, "the handler sends each request once"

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


@pytest.mark.integration
@pytest.mark.parametrize("connect_timeout_s", [None, 2.5])
@pytest.mark.parametrize("streamed", [False, True])
def test_a_call_on_a_pooled_connection_that_the_provider_closed_is_sent_once_more(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, connect_timeout_s: float | None
) -> None:
    connect_limits: list[float | None] = []
    post = aiohttp.ClientSession.post

    def keep_limit(session: aiohttp.ClientSession, url: str, *, timeout: aiohttp.ClientTimeout, **arguments: object):
        connect_limits.append(timeout.sock_connect)
        return post(session, url, timeout=timeout, **arguments)

    monkeypatch.setattr(aiohttp.ClientSession, "post", keep_limit)

    async def run() -> None:
        policy = RecordingPolicy()
        provider_server = ClosingProvider(answers_per_connection=1)
        async with provider_server as url:
            connections = ProviderConnections()
            await connections.open()
            try:
                handler = HttpInferenceHandler(
                    url, timeout_s=5, connect_timeout_s=connect_timeout_s, call_policy=policy
                )
                handler.use_connections(connections)
                answers = [await answer_of(handler, streamed=streamed) for _ in range(2)]
            finally:
                await connections.close()
        assert [json.loads(answer) for answer in answers] == [{"choices": []}, {"choices": []}]
        # The second call reached the closing connection, then a new one.
        assert (provider_server.connections, provider_server.requests) == (2, 3)
        # Each send has the limit of a connect attempt, and the second send stays in the scope of its call.
        assert connect_limits == [connect_timeout_s] * 3
        assert (policy.entries, policy.exits) == (2, [None, None])

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("given", [True, False], ids=["given-connections", "connections-of-the-call"])
def test_a_call_that_sends_once_is_not_sent_again_after_a_lost_idle_connection(given: bool) -> None:
    """The provider read the call before it closed, so a second send could run it twice."""

    async def run() -> ClosingProvider:
        provider_server = ClosingProvider(answers_per_connection=1)
        async with provider_server as url:
            connections = ProviderConnections()
            await connections.open()
            try:
                handler = HttpInferenceHandler(url, timeout_s=5)
                if given:
                    handler.use_connections(connections)
                with connections.while_call_runs(sends_once=True):
                    assert await handler.inference(ARTIFACT, CHAT_PATH, {}) == {"choices": []}
                    with pytest.raises(aiohttp.ServerDisconnectedError):
                        await handler.inference(ARTIFACT, CHAT_PATH, {})
            finally:
                await connections.close()
        return provider_server

    assert asyncio.run(run()).requests == 2


@pytest.mark.integration
@pytest.mark.parametrize(
    ("provider_server", "pooled", "calls", "failure", "requests"),
    [
        # The second call reuses the idle connection, and its body is cut after its headers arrived.
        (lambda: ClosingProvider(answers_before_cut=1), True, 2, aiohttp.ClientPayloadError, 2),
        # A new connection of the pool, closed after the provider read the call: the provider may act on it.
        (lambda: ClosingProvider(answers_per_connection=0), True, 1, aiohttp.ServerDisconnectedError, 1),
        # A session of the call's own has no idle connection to lose.
        (lambda: ClosingProvider(answers_per_connection=0), False, 1, aiohttp.ServerDisconnectedError, 1),
    ],
    ids=["after-headers", "new-pooled-connection", "own-session"],
)
def test_a_call_is_sent_once_after_its_headers_or_on_a_new_connection(
    provider_server, pooled: bool, calls: int, failure: type[Exception], requests: int
) -> None:
    async def run() -> ClosingProvider:
        closing = provider_server()
        async with closing as url:
            connections = ProviderConnections()
            await connections.open()
            try:
                handler = HttpInferenceHandler(url, timeout_s=5)
                if pooled:
                    handler.use_connections(connections)
                for _ in range(calls - 1):
                    assert await handler.inference(ARTIFACT, CHAT_PATH, {}) == {"choices": []}
                with pytest.raises(failure):
                    await handler.inference(ARTIFACT, CHAT_PATH, {})
            finally:
                await connections.close()
        return closing

    assert asyncio.run(run()).requests == requests


@pytest.mark.integration
def test_a_pooled_call_that_followed_a_redirect_is_not_sent_again() -> None:
    """The first hop takes an idle connection; the provider it redirects to reads the call and closes."""

    async def run() -> int:
        target = ClosingProvider(answers_per_connection=0)
        async with target as target_url:
            answered = []

            async def answer(request: web.Request) -> web.StreamResponse:
                await request.read()
                if answered:
                    raise web.HTTPTemporaryRedirect(f"{target_url}{CHAT_PATH}")
                answered.append(True)
                return web.json_response({"choices": []})

            app = web.Application()
            app.router.add_post(CHAT_PATH, answer)
            server = TestServer(app)
            await server.start_server()
            connections = ProviderConnections()
            await connections.open()
            try:
                handler = HttpInferenceHandler(str(server.make_url("")).rstrip("/"), timeout_s=5)
                handler.use_connections(connections)
                assert await handler.inference(ARTIFACT, CHAT_PATH, {}) == {"choices": []}
                with pytest.raises(aiohttp.ServerDisconnectedError):
                    await handler.inference(ARTIFACT, CHAT_PATH, {})
            finally:
                await connections.close()
                await server.close()
        return target.requests

    assert asyncio.run(run()) == 1


@pytest.mark.integration
@pytest.mark.parametrize("streamed", [False, True])
def test_a_handler_that_follows_no_redirect_sends_the_key_to_no_other_address(streamed: bool) -> None:
    async def run() -> None:
        followed: list[web.Request] = []

        async def target(request: web.Request) -> web.Response:
            followed.append(request)
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, target) as other:

            async def redirect(request: web.Request) -> web.Response:
                raise web.HTTPTemporaryRedirect(str(other.make_url(CHAT_PATH)))

            async with provider(CHAT_PATH, redirect) as server:
                handler = HttpInferenceHandler(
                    str(server.make_url("")),
                    request_headers=ProviderRequestHeaders("sk-provider-key"),
                    allow_redirects=False,
                )
                with pytest.raises(UpstreamStatusError, match="returned 307") as refusal:
                    await answer_of(handler, streamed=streamed)
        assert refusal.value.status == 502 and "sk-provider-key" not in str(refusal.value)
        assert followed == []

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("limited_by", ["the consumer", "the handler"])
def test_the_read_after_a_read_that_timed_out_goes_on_from_the_same_place(limited_by: str) -> None:
    """The stream does not end as if its body were complete."""

    async def run() -> None:
        rest = asyncio.Event()

        async def answer(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b"one ")
            await rest.wait()
            await response.write(b"two")
            return response

        async with provider(CHAT_PATH, answer) as server:
            handler_limit = 0.5 if limited_by == "the handler" else None
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, stream_idle_timeout_s=handler_limit)
            stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            chunks = aiter(stream.chunks)
            try:
                assert await anext(chunks) == b"one "
                with pytest.raises(TimeoutError) as silence:
                    await asyncio.wait_for(anext(chunks), None if handler_limit else 0.05)
                if handler_limit:
                    assert str(silence.value) == "the provider's stream sent nothing for 0.5 seconds"
                rest.set()
                assert b"".join([chunk async for chunk in chunks]) == b"two"
            finally:
                rest.set()
                await stream.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("arrived", ["bytes", "the end"])
def test_a_read_takes_what_arrived_in_time_while_the_loop_stood_still(arrived: str) -> None:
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
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, stream_idle_timeout_s=0.3)
            stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            chunks = aiter(stream.chunks)
            try:
                assert await anext(chunks) == b"one"
                reading.set()
                assert b"".join([chunk async for chunk in chunks]) == (b"two" if arrived == "bytes" else b"")
            finally:
                reading.set()
                await stream.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("streamed", [False, True])
def test_the_idle_limit_of_a_stream_does_not_count_the_wait_for_the_headers(streamed: bool) -> None:
    """A provider sends nothing before a buffered generation ends."""

    async def run() -> None:
        async def answer_late(request: web.Request) -> web.Response:
            await asyncio.sleep(0.6)
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer_late) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, stream_idle_timeout_s=0.3)
            assert json.loads(await answer_of(handler, streamed=streamed)) == {"choices": []}

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
def test_the_exit_of_a_call_policy_gets_the_error_that_ended_the_call(streamed: bool, pooled: bool) -> None:
    async def run() -> None:
        arrived, release = asyncio.Event(), asyncio.Event()
        refused = web.json_response({"error": {"message": "slow down"}}, status=429, headers={"Retry-After": "2"})
        answers = [web.json_response({"choices": []}), refused]

        async def answer(request: web.Request) -> web.Response:
            if answers:
                return answers.pop(0)
            arrived.set()
            await release.wait()
            return web.json_response({"choices": []})

        policy = RecordingPolicy()
        async with provider(CHAT_PATH, answer) as server:
            connections = ProviderConnections()
            await connections.open()
            try:
                handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, call_policy=policy)
                if pooled:
                    handler.use_connections(connections)
                assert json.loads(await answer_of(handler, streamed=streamed)) == {"choices": []}
                assert (policy.active, policy.exits) == (0, [None])

                with pytest.raises(UpstreamStatusError) as refusal:
                    await answer_of(handler, streamed=streamed)
                assert (policy.active, policy.exits.pop()) == (0, refusal.value)
                assert (refusal.value.limit, refusal.value.retry_after_seconds) == (UpstreamLimit.RATE, 2.0)

                call = asyncio.create_task(answer_of(handler, streamed=streamed))
                await asyncio.wait_for(arrived.wait(), 5)
                assert policy.active == 1
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call
                assert policy.active == 0 and isinstance(policy.exits.pop(), asyncio.CancelledError)
                assert policy.entries == 3
            finally:
                release.set()
                await connections.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("end", ["read", "cut", "silent", "closed early", "read cancelled"])
def test_a_stream_keeps_its_call_policy_scope_until_it_is_closed(end: str) -> None:
    async def run() -> None:
        policy, release = RecordingPolicy(), asyncio.Event()

        async def answer(request: web.Request) -> web.StreamResponse:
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
                assert (policy.active, policy.exits) == (1, [])
                frames = traceback.extract_tb(failure.__traceback__) if failure is not None else []
                # The task that closes a stream can be another one than the task that opened it.
                await asyncio.create_task(stream.close())
                await stream.close()
                assert (policy.active, policy.exits) == (0, [failure])
                if failure is not None:
                    assert frames and traceback.extract_tb(failure.__traceback__) == frames, "the close lost frames"
            finally:
                release.set()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("streamed", [False, True])
def test_a_call_policy_that_refuses_or_waits_sends_nothing(streamed: bool) -> None:
    async def run() -> None:
        requests: list[web.Request] = []

        async def answer(request: web.Request) -> web.Response:
            requests.append(request)
            return web.json_response({"choices": []})

        async with provider(CHAT_PATH, answer) as server:
            url = str(server.make_url(""))
            limited = HttpInferenceHandler(url, timeout_s=5, call_policy=CallLimit(1))
            running = await limited.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
            with pytest.raises(UpstreamStatusError, match="the limit of 1 concurrent calls is reached") as refusal:
                await answer_of(limited, streamed=streamed)
            assert (refusal.value.status, refusal.value.retry_after_seconds) == (429, 1.0)
            assert len(requests) == 1
            await running.close()
            assert json.loads(await answer_of(limited, streamed=streamed)) == {"choices": []}
            assert len(requests) == 2

            policy = RecordingPolicy()
            policy.free.clear()
            waiting = HttpInferenceHandler(url, timeout_s=5, call_policy=policy)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(answer_of(waiting, streamed=streamed), 0.05)
            assert (policy.entries, policy.active, policy.exits) == (1, 0, [])
            assert len(requests) == 2

    asyncio.run(run())


class SuppressingScope(contextlib.AbstractAsyncContextManager[None]):
    async def __aexit__(self, *exc_info: object) -> bool:
        return True


class SuppressingPolicy(UpstreamCallPolicy):
    """Break the contract of the exit: it does not let the error of the call pass."""

    def admit(self, artifact: InferenceArtifact | None, path: str) -> SuppressingScope:
        return SuppressingScope()


@pytest.mark.integration
@pytest.mark.parametrize("streamed", [False, True])
def test_a_call_policy_that_suppresses_the_error_of_a_call_fails_the_call(streamed: bool) -> None:
    async def refuse(request: web.Request) -> web.Response:
        return web.json_response({}, status=500)

    async def run() -> None:
        async with provider(CHAT_PATH, refuse) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5, call_policy=SuppressingPolicy())
            with pytest.raises(RuntimeError, match="UpstreamCallPolicy suppressed the error"):
                await answer_of(handler, streamed=streamed)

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


@pytest.mark.integration
@pytest.mark.parametrize("streamed", [False, True])
def test_a_call_asks_for_its_headers_after_its_admission_and_leaves_the_scope_after_its_connection_closed(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    sessions = created_sessions(monkeypatch)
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
            for session_key in ("session-0", "session-1"):
                token = REQUEST_SESSION_KEY.set(session_key)
                try:
                    await answer_of(handler, streamed=streamed)
                finally:
                    REQUEST_SESSION_KEY.reset(token)
        assert received == [("Bearer token-0", "session-0"), ("Bearer token-1", "session-1")]
        assert headers.calls == 2 and closed_at_exit == [True, True]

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
        for name in ("connect_timeout_s", "stream_idle_timeout_s"):
            with pytest.raises(ValueError, match=f"{name} must be None or a positive finite number"):
                HttpInferenceHandler(url, **{name: bad})
        with pytest.raises(ValueError, match="idle_timeout_s must be None or a positive finite number"):
            UpstreamChunks(aiohttp.streams.EmptyStreamReader(), bad)
