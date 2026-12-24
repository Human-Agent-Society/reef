"""The HTTP inference adapter: who owns its provider session, and what a provider's reply means."""

from __future__ import annotations

import asyncio
import gzip
import json
import sys
import zlib
from collections.abc import Awaitable, Callable
from email.utils import formatdate

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from reef.core.errors import UpstreamLimit, UpstreamStatusError
from reef.inference.connections import REQUEST_PROVIDER_CONNECTIONS, ProviderConnections
from reef.inference.http import HttpInferenceHandler, retry_after_seconds
from reef.inference.types import InferenceArtifact

pytestmark = pytest.mark.unit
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


@pytest.mark.parametrize("end", ["return", "error", "cancellation"])
def test_the_connections_of_a_call_leave_its_context_when_it_ends(end: str) -> None:
    async def run() -> None:
        outer, inner = ProviderConnections(), ProviderConnections()
        with outer.while_call_runs():
            try:
                async with asyncio.timeout(0 if end == "cancellation" else None):
                    with inner.while_call_runs():
                        assert REQUEST_PROVIDER_CONNECTIONS.get() is inner
                        if end == "error":
                            raise ConnectionError("the provider failed")
                        if end == "cancellation":
                            await asyncio.Event().wait()
            except (ConnectionError, TimeoutError):
                pass
            assert REQUEST_PROVIDER_CONNECTIONS.get() is outer
        assert REQUEST_PROVIDER_CONNECTIONS.get() is None

    asyncio.run(run())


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
        async def answer(request: web.Request) -> web.Response:
            return web.Response(body=body, content_type=content_type, charset="utf-8")

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            with pytest.raises(UpstreamStatusError) as error:
                await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"})
            # 502: the provider failed on its own account, so the caller's request is not blamed.
            assert error.value.status == 502 and error.value.is_unusable_answer

    asyncio.run(run())


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, {"choices": []}),
        # An answer's own error field is no refusal: only the status is.
        (200, {"choices": [], "error": {"code": "payment_required"}}),
        (422, {"error": "max_tokens too large"}),
    ],
)
def test_a_json_object_is_returned_and_a_provider_client_error_keeps_its_status(
    status: int, body: dict[str, object]
) -> None:
    async def run() -> None:
        async def answer(request: web.Request) -> web.Response:
            return web.json_response(body, status=status)

        async with provider(CHAT_PATH, answer) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), timeout_s=5)
            if status == 200:
                assert await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"}) == body
                return
            with pytest.raises(UpstreamStatusError) as error:
                await handler.inference(ARTIFACT, CHAT_PATH, {"model": "student"})
            assert error.value.status == status
            assert "max_tokens too large" in str(error.value)

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("timeout_s", [0.0, -1.0, float("nan")])
def test_an_http_handler_refuses_a_timeout_that_is_not_positive(timeout_s: float) -> None:
    with pytest.raises(ValueError, match="timeout_s must be positive"):
        HttpInferenceHandler("https://provider.example", timeout_s=timeout_s)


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


RATE, PAYMENT, ACCESS = UpstreamLimit.RATE, UpstreamLimit.PAYMENT, UpstreamLimit.ACCESS
UNTYPED_402 = b'{"error": {"code": 402, "message": "Insufficient credits"}}'
# A gateway that wraps the provider's refusal: the code is text, and the provider's number is in the message.
WRAPPED = json.dumps(
    {"error": {"message": 'OpenrouterException - {"error":{"code":402}}', "type": None, "param": None, "code": "402"}}
).encode()


def limited(**metadata: object) -> bytes:
    """An OpenRouter 402 whose ``error.metadata`` is ``metadata``."""
    return json.dumps({"error": {"code": 402, "message": "refused", "metadata": metadata}}).encode()


@pytest.mark.parametrize("streams", [False, True], ids=["buffered", "stream"])
@pytest.mark.parametrize(
    ("status", "body", "retry_after", "limit", "wait_seconds"),
    [
        (429, b'{"error": {"message": "slow down"}}', "2", RATE, 2.0),
        # A gateway that found no free deployment answers in plain text: the status alone names the limit.
        (429, b"No deployments available for selected model", None, RATE, None),
        (429, b'{"error": {"type": "insufficient_quota", "code": "insufficient_quota"}}', None, PAYMENT, None),
        # Any 402 that no wait marks as temporary requires payment for this request, whatever its body holds.
        (402, UNTYPED_402, None, PAYMENT, None),
        (402, WRAPPED, None, PAYMENT, None),
        (402, b"", None, PAYMENT, None),
        (402, b"\xffPayment Required", None, PAYMENT, None),
        (402, b"[402]", None, PAYMENT, None),
        (402, limited(limit_source=["openrouter_in_flight_budget"]), None, PAYMENT, None),
        # OpenRouter's in-flight limit passes with time, with or without a wait.
        (402, limited(limit_source="openrouter_in_flight_budget"), None, RATE, None),
        (402, limited(limit_source="openrouter_in_flight_budget"), "3", RATE, 3.0),
        # A named limit that the same request cannot pass stays a payment refusal, also with a wait.
        (402, limited(limit_source="openrouter_credits"), "5", PAYMENT, 5.0),
        (402, limited(limit_source="openrouter_key_limit"), "5", PAYMENT, 5.0),
        (402, limited(limit_source="openrouter_credits", reason="weight_exceeds_budget"), "5", PAYMENT, 5.0),
        (402, limited(reason="weight_exceeds_budget"), "5", PAYMENT, 5.0),
        # A wait with no named lasting limit marks a 402 as temporary.
        (402, UNTYPED_402, "4", RATE, 4.0),
        (402, limited(limit_source="another_budget"), "4", RATE, 4.0),
        # A limit_source that is no string names no limit.
        (402, limited(limit_source={"name": "openrouter_credits"}), "4", RATE, 4.0),
        # OpenRouter's 403 for a spending cap is a payment refusal, also with a wait.
        (403, limited(limit_source="openrouter_guardrail_budget"), None, PAYMENT, None),
        (403, limited(limit_source="openrouter_workspace_budget"), "5", PAYMENT, 5.0),
        (403, limited(limit_source="openrouter_key_limit"), None, PAYMENT, None),
        # OpenRouter's 403 for flagged input refused the content, so it names no limit.
        (403, limited(reasons=["violence"], flagged_input="..."), None, None, None),
        # A 401, and any other 403, refuse the key.
        (403, limited(limit_source="openrouter_credits"), None, ACCESS, None),
        (403, b'{"error": {"code": 403, "message": "Forbidden"}}', "5", ACCESS, 5.0),
        (403, b"Forbidden", None, ACCESS, None),
        (401, b'{"error": {"code": 401, "message": "No auth credentials found"}}', None, ACCESS, None),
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


@pytest.mark.parametrize("streamed", [False, True])
def test_a_call_on_a_pooled_connection_that_the_provider_closed_is_sent_once_more(streamed: bool) -> None:
    async def call(handler: HttpInferenceHandler) -> bytes:
        if not streamed:
            return json.dumps(await handler.inference(ARTIFACT, CHAT_PATH, {})).encode()
        stream = await handler.inference_stream(ARTIFACT, CHAT_PATH, {"stream": True})
        try:
            return b"".join([chunk async for chunk in stream.chunks])
        finally:
            await stream.close()

    async def run() -> None:
        provider_server = ClosingProvider(answers_per_connection=1)
        async with provider_server as url:
            connections = ProviderConnections()
            await connections.open()
            try:
                handler = HttpInferenceHandler(url, timeout_s=5)
                handler.use_connections(connections)
                answers = [await call(handler), await call(handler)]
            finally:
                await connections.close()
        assert [json.loads(answer) for answer in answers] == [{"choices": []}, {"choices": []}]
        # The second call reached the closing connection, then a new one.
        assert (provider_server.connections, provider_server.requests) == (2, 3)

    asyncio.run(run())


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
