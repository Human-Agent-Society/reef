"""Tests verifying ArtifactEndpoint executes concurrent and streaming calls on one shared event loop."""

import asyncio
import contextlib
import gc
import http.client
import json
import socket
import struct
import threading
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.serving import ServedArtifact
from reef.evaluation.service import artifact_endpoint_server
from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint
from reef.evaluation.service.artifact_endpoint_server import OpenedStream
from reef.harness.capture import CaptureObserver, SharedCaptureProxy


@pytest.fixture(autouse=True)
def collect_tasks_of_earlier_tests() -> None:
    """Collect the tasks that the closed loops of earlier tests left, so that asyncio logs their destruction before
    this test and not in the log that this test checks."""
    gc.collect()


def post_json(url: str, payload: dict, route: str = "/v1/chat/completions") -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{url}{route}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, response.read()


def open_endpoint(kind: str = "artifact") -> ArtifactEndpoint:
    """An endpoint of an artifact, or of the model that a scenario serves: both answer for ``art-1``."""
    runtime = SimpleNamespace(serves_any_artifact=kind == "artifact")
    if kind == "artifact":
        artifact = SimpleNamespace(ref=SimpleNamespace(revision="rev-1"), artifact_id="art-1", local_path=None)
        return ArtifactEndpoint(runtime, artifact)  # type: ignore[arg-type]
    return ArtifactEndpoint(runtime, None, ServedArtifact("art-1", "http://engine.test", "m"))  # type: ignore[arg-type]


def answer_chunks(
    endpoint: ArtifactEndpoint, chunks: Callable[[], AsyncIterator[bytes]], content_type: str = "text/event-stream"
) -> None:
    """Answer each call of ``endpoint`` with a stream of ``chunks``."""

    async def answer(path: str, payload: dict):
        async def close() -> None:
            return None

        stream = SimpleNamespace(status=200, headers={"Content-Type": content_type}, chunks=chunks(), close=close)
        return 200, OpenedStream(stream, SimpleNamespace(release=lambda: None))  # type: ignore[arg-type]

    endpoint.answer = answer  # type: ignore[method-assign]


def test_artifact_endpoint_reports_handler_runtime_error_as_502() -> None:
    endpoint = open_endpoint()

    async def boom(path: str, payload: dict):
        raise RuntimeError("handler failed")

    endpoint.answer = boom  # type: ignore[method-assign]
    with endpoint, pytest.raises(urllib.error.HTTPError) as failed:
        post_json(endpoint.url, {})
    assert failed.value.code == 502
    assert "handler failed" in json.loads(failed.value.read())["error"]["message"]


def test_artifact_endpoint_drains_suspended_stream_cleanup_before_stopping_loop(monkeypatch) -> None:
    monkeypatch.setattr(artifact_endpoint_server, "LOOP_STEP_TIMEOUT_SECONDS", 1.0)
    endpoint = open_endpoint()
    stream_started = threading.Event()
    close_started = threading.Event()
    close_finished = threading.Event()
    released = threading.Event()

    async def slow_stream_answer(path: str, payload: dict):
        async def chunks():
            stream_started.set()
            yield b"data: start\n\n"
            await asyncio.sleep(60.0)

        async def close_stream() -> None:
            close_started.set()
            await asyncio.sleep(0.05)
            close_finished.set()

        stream = SimpleNamespace(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            chunks=chunks(),
            close=close_stream,
        )
        admission = SimpleNamespace(release=released.set)
        return 200, OpenedStream(stream, admission)  # type: ignore[arg-type]

    endpoint.answer = slow_stream_answer  # type: ignore[method-assign]
    with endpoint:
        pool = ThreadPoolExecutor(max_workers=1)
        answer = pool.submit(post_json, endpoint.url, {})
        assert stream_started.wait(timeout=5.0)
        # Exiting the endpoint cancels the in-flight stream and must wait for async close() and release().
    assert close_started.is_set()
    assert close_finished.is_set()
    assert released.is_set()
    # The stream is cut, and the client reads a transport error in place of a complete answer.
    with pytest.raises((http.client.IncompleteRead, ConnectionError)):
        answer.result(timeout=5.0)
    pool.shutdown()


def test_artifact_endpoint_reuses_http_connection_pool_without_mutating_handler() -> None:
    import socket
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from reef.inference.connections import ProviderConnections
    from reef.inference.http import HttpInferenceHandler

    accepted_connections: list[object] = []

    class KeepAliveServer(HTTPServer):
        def get_request(self) -> tuple[socket.socket, tuple[str, int]]:
            conn, addr = super().get_request()
            accepted_connections.append(addr)
            return conn, addr

    class UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if payload.get("stream"):
                body = b"data: [DONE]\n\n"
                content_type = "text/event-stream"
            else:
                body = b'{"ok": true}'
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = KeepAliveServer(("127.0.0.1", 0), UpstreamHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        foreign_pool = ProviderConnections()
        handler = HttpInferenceHandler(f"http://127.0.0.1:{port}", timeout_s=5.0)
        handler.use_connections(foreign_pool)
        endpoint = open_endpoint()

        async def call_upstream(path: str, payload: dict):
            if payload.get("stream"):
                stream = await handler.post_stream(path, payload)
                admission = SimpleNamespace(release=lambda: None)
                return 200, OpenedStream(stream, admission)  # type: ignore[arg-type]
            return 200, await handler.post_json(path, payload)

        endpoint.answer = call_upstream  # type: ignore[method-assign]
        with endpoint:
            assert endpoint.server.connections.session is not None
            status1, body1 = post_json(endpoint.url, {"stream": False})
            assert status1 == 200 and json.loads(body1) == {"ok": True}
            status2, body2 = post_json(endpoint.url, {"stream": True})
            assert status2 == 200 and body2 == b"data: [DONE]\n\n"
            status3, body3 = post_json(endpoint.url, {"stream": False})
            assert status3 == 200 and json.loads(body3) == {"ok": True}
            assert handler.connections is foreign_pool
            assert foreign_pool.session is None
            assert len(accepted_connections) == 1
        assert endpoint.server.connections.session is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_artifact_endpoint_returns_503_when_closed_before_stream_headers() -> None:
    endpoint = open_endpoint()
    events: list[str] = []

    async def closing_stream_answer(path: str, payload: dict):
        endpoint.closed.set()

        async def chunks():
            yield b"data: never\n\n"

        async def close_stream() -> None:
            events.append("close")

        stream = SimpleNamespace(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            chunks=chunks(),
            close=close_stream,
        )
        admission = SimpleNamespace(release=lambda: events.append("release"))
        return 200, OpenedStream(stream, admission)  # type: ignore[arg-type]

    endpoint.answer = closing_stream_answer  # type: ignore[method-assign]
    with endpoint:
        with pytest.raises(urllib.error.HTTPError) as refused:
            post_json(endpoint.url, {"stream": True})
        assert refused.value.code == 503 and "error" in json.loads(refused.value.read())
        assert events == ["close", "release"]


# Fixes: 7f29b4ea0
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["artifact", "served_model"]), st.text(max_size=50), st.booleans(), st.integers(0, 1024))
@example("artifact", "unfinished", True, 3)
def test_cut_stream_closes_only_its_response_and_the_next_request_can_finish(kind, text, reset, position):
    """After any split in the first event, an incomplete stream must fail the HTTP read."""
    body = b"data: " + json.dumps({"text": text}, ensure_ascii=False).encode() + b"\n\n"
    split = 1 + position % (len(body) - 1)
    done = b"data: [DONE]\n\n"

    async def cut():
        yield body[:split]
        yield body[split:]
        if reset:
            raise ConnectionResetError("engine disconnected")

    async def complete():
        yield body
        yield done

    with open_endpoint(kind) as endpoint:
        answer_chunks(endpoint, cut)
        with pytest.raises((http.client.IncompleteRead, ConnectionError)):
            post_json(endpoint.url, {"stream": True})
        answer_chunks(endpoint, complete)
        assert post_json(endpoint.url, {"stream": True}) == (200, body + done)


@pytest.mark.parametrize("kind", ["artifact", "served_model"])
def test_a_stream_that_fails_or_never_ends_cuts_its_answer_alone(kind: str, monkeypatch, caplog) -> None:
    async def failing() -> AsyncIterator[bytes]:
        yield b"data: start\n\n"
        raise ConnectionResetError("the engine is gone")

    async def endless() -> AsyncIterator[bytes]:
        yield b"data: start\n\n"
        await asyncio.sleep(60.0)

    endpoint = open_endpoint(kind)
    with endpoint:
        for chunks, message in (
            (failing, "a stream of artifact art-1 ended early: ConnectionResetError: the engine is gone"),
            (endless, "a stream of artifact art-1 timed out"),
        ):
            caplog.clear()
            answer_chunks(endpoint, chunks)
            # The client reads a transport error, so it cannot take the cut answer for a complete one.
            with pytest.raises((http.client.IncompleteRead, ConnectionError)):
                post_json(endpoint.url, {})
            assert [record.getMessage() for record in caplog.records] == [message]
            monkeypatch.setattr(artifact_endpoint_server, "CALL_TIMEOUT_SECONDS", 1.0)


@pytest.mark.parametrize(
    ("route", "final_chunks"),
    [
        pytest.param("/v1/chat/completions", [b"data: [DONE]\n\n"], id="chat"),
        pytest.param("/v1/chat/completions", [b"data: [DO", b"NE]\n\n"], id="chat-split"),
        pytest.param("/v1/chat/completions", [b"data: [DONE]"], id="chat-no-empty-line"),
        pytest.param("/v1/chat/completions", [b'data: {"error": {"message": "overloaded"}}\n\n'], id="chat-error"),
        pytest.param(
            "/v1/chat/completions",
            [b'data: {"choices": []}\ndata: {"error": {"message": "overloaded"}}\n\n'],
            id="chat-error-in-one-frame",
        ),
        pytest.param("/v1/messages", [b'event: message_stop\ndata: {"type": "message_stop"}\n\n'], id="messages"),
        pytest.param("/v1/responses", [b'data: {"type": "response.completed"}\n\n'], id="responses"),
        pytest.param("/v1/responses", [b'data: {"type": "response.failed"}\n\n'], id="responses-failed"),
        pytest.param(
            "/v1/responses",
            [b'data: {"type": ["delta"]}\n\n', b'data: {"type": "response.completed"}\n\n'],
            id="responses-after-a-type-that-is-not-text",
        ),
        pytest.param(
            "/v1/responses",
            [b'data: {"n": ' + b"1" * 5000 + b"}\n\n", b'data: {"type": "response.completed"}\n\n'],
            id="responses-after-a-number-too-long-to-read",
        ),
        pytest.param(
            "/v1/chat/completions",
            [b'data: {"choices": []}\ndata: {"n": ' + b"1" * 5000 + b"}\n\n", b"data: [DONE]\n\n"],
            id="chat-after-a-number-too-long-to-read-in-one-frame",
        ),
        pytest.param(
            "/v1/chat/completions",
            [b'data: {"n": ' + b"1" * 5000 + b"}\ndata: [DONE]\n\n"],
            id="chat-with-a-number-too-long-to-read-and-the-end-in-one-frame",
        ),
        pytest.param(
            "/v1/responses",
            [b'data: {"n": ' + b"[" * 100000 + b"}\n\n", b'data: {"type": "response.completed"}\n\n'],
            id="responses-after-arrays-nested-too-deep-to-read",
        ),
    ],
)
def test_an_event_stream_is_complete_only_with_an_event_that_ends_it(route, final_chunks, caplog) -> None:
    start = b'data: {"type": "delta"}\n\n'
    sent = [start, *final_chunks]

    async def chunks() -> AsyncIterator[bytes]:
        for chunk in sent:
            yield chunk

    endpoint = open_endpoint()
    with endpoint:
        answer_chunks(endpoint, chunks)
        assert post_json(endpoint.url, {}, route) == (200, b"".join(sent))
        assert caplog.records == []
        sent = [start]
        with pytest.raises((http.client.IncompleteRead, ConnectionError)):
            post_json(endpoint.url, {}, route)
        assert [record.getMessage() for record in caplog.records] == [
            "a stream of artifact art-1 ended without its final event"
        ]
        # Another content type has no event that ends it.
        answer_chunks(endpoint, chunks, "application/json")
        assert post_json(endpoint.url, {}, route) == (200, start)


def test_a_stream_with_an_event_longer_than_the_limit_ends_as_its_chunks_end(monkeypatch, caplog) -> None:
    monkeypatch.setattr(artifact_endpoint_server, "MAX_PENDING_FRAME_BYTES", 64)
    sent = [b'data: {"type": "delta"}\n\n', b'data: {"text": "' + b"x" * 100, b'"}']

    async def chunks() -> AsyncIterator[bytes]:
        for chunk in sent:
            yield chunk

    endpoint = open_endpoint()
    with endpoint:
        answer_chunks(endpoint, chunks)
        assert post_json(endpoint.url, {}, "/v1/responses") == (200, b"".join(sent))
    assert [record.getMessage() for record in caplog.records] == [
        "a stream of artifact art-1 has an event longer than 64 bytes; its end is not checked"
    ]


def test_the_capture_proxy_of_a_trial_keeps_a_cut_stream_as_a_failed_call() -> None:
    sent = [b'data: {"choices": [{"index": 0, "delta": {"content": "fi"}}]}\n\n']

    async def chunks() -> AsyncIterator[bytes]:
        for chunk in sent:
            yield chunk

    endpoint = open_endpoint()
    proxy = SharedCaptureProxy()
    proxy.start()
    try:
        with endpoint:
            answer_chunks(endpoint, chunks)
            path = proxy.register_trial("trial-1", upstream=endpoint.url, scenario="s", is_unrecorded=True)
            status, body = post_json(f"http://127.0.0.1:{proxy.port}{path}", {"messages": [], "stream": True})
            # The failed call is in the store before the agent has its error event, so a call that the agent sends
            # again comes after it.
            turns = proxy.unregister_trial("trial-1")
    finally:
        proxy.stop()
    # The agent gets the start of the stream and an error event. The rollout counts the call as a failed call, with
    # the reason why the stream stopped.
    assert status == 200 and body.startswith(sent[0]) and b'"error"' in body[len(sent[0]) :]
    assert [(turn["status"], turn["answered"]) for turn in turns] == [(502, False)]
    assert "the upstream stopped in its stream" in turns[0]["response"]["error"]["message"]


def test_an_agent_gets_the_error_of_a_failed_call_also_when_the_capture_observer_raises() -> None:
    class FailingObserver(CaptureObserver):
        def call_captured(self, turn) -> None:
            raise RuntimeError("the observer failed")

    # A local listener that accepts and immediately resets (SO_LINGER 1, 0) refuses each connection promptly on both
    # Linux and macOS (XNU silently drops SYNs to a bound non-listening socket) while keeping the port reserved.
    proxy = SharedCaptureProxy()
    stopping = threading.Event()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(0.05)
        port = listener.getsockname()[1]

        def refuse() -> None:
            while not stopping.is_set():
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with connection, contextlib.suppress(OSError):
                    connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

        refuser = threading.Thread(target=refuse, daemon=True)
        refuser.start()
        proxy.start()
        try:
            path = proxy.register_trial(
                "trial-1",
                upstream=f"http://127.0.0.1:{port}",
                scenario="s",
                is_unrecorded=True,
                observer=FailingObserver(),
            )
            with pytest.raises(urllib.error.HTTPError) as refused:
                post_json(f"http://127.0.0.1:{proxy.port}{path}", {"messages": []})
            turns = proxy.unregister_trial("trial-1")
        finally:
            proxy.stop()
            stopping.set()
            refuser.join(timeout=5.0)
    assert refused.value.code == 502 and b"reef-client serve" in refused.value.read()
    assert [turn["status"] for turn in turns] == [502]


@pytest.mark.parametrize("kind", ["artifact", "served_model"])
def test_an_endpoint_stops_its_loop_when_a_call_or_the_connections_do_not_end(kind: str, monkeypatch, caplog) -> None:
    endpoint = open_endpoint(kind)
    started = threading.Event()

    async def ignores_cancellation(path: str, payload: dict):
        started.set()
        while True:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(60.0)

    close = endpoint.server.connections.close

    async def closes_late() -> None:
        await close()
        await asyncio.sleep(60.0)

    endpoint.answer = ignores_cancellation  # type: ignore[method-assign]
    with ThreadPoolExecutor(max_workers=1) as pool:
        with endpoint:
            loop, thread = endpoint.server.loop, endpoint.server.loop_thread
            monkeypatch.setattr(endpoint.server.connections, "close", closes_late)
            call = pool.submit(post_json, endpoint.url, {})
            assert started.wait(timeout=5.0)
            monkeypatch.setattr(artifact_endpoint_server, "LOOP_STEP_TIMEOUT_SECONDS", 0.5)
        with pytest.raises(urllib.error.HTTPError) as refused:
            call.result(timeout=5.0)
        assert refused.value.code == 503
    messages = [record.getMessage() for record in caplog.records if record.name == artifact_endpoint_server.__name__]
    assert messages == [
        "timed out draining artifact endpoint tasks for art-1",
        "timed out closing artifact endpoint connections for art-1",
    ]
    assert endpoint.server.loop is None and thread is not None and not thread.is_alive()
    assert loop is not None and loop.is_closed()

    # A timed-out task can never run its done callback on the now closed loop.
    async def restarted(path: str, payload: dict):
        return 200, {"ok": True}

    monkeypatch.setattr(endpoint, "answer", restarted)
    with endpoint:
        assert post_json(endpoint.url, {}) == (200, b'{"ok": true}')
        assert all(task.get_loop() is endpoint.server.loop for task in endpoint.server.registration.inflight_tasks)


def test_artifact_endpoint_closes_fast_without_five_second_stall() -> None:
    import time

    endpoint = open_endpoint()
    started = threading.Event()
    cancelled = threading.Event()

    async def slow_answer(path: str, payload: dict):
        started.set()
        try:
            await asyncio.sleep(60.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return 200, {"ok": True}

    endpoint.answer = slow_answer  # type: ignore[method-assign]
    with ThreadPoolExecutor(max_workers=1) as pool:
        with endpoint:
            future = pool.submit(post_json, endpoint.url, {})
            assert started.wait(timeout=5.0)
            close_started = time.monotonic()
        elapsed = time.monotonic() - close_started
        with pytest.raises(urllib.error.HTTPError) as failed:
            future.result(timeout=5.0)
    assert failed.value.code == 503
    assert cancelled.is_set()
    # The limit of one step of the stop is 5 seconds.
    assert elapsed < 4


def test_local_candidate_endpoints_share_one_port_and_pool_across_rollouts(monkeypatch) -> None:
    from unittest.mock import Mock
    from urllib.parse import urlparse

    from reef.core.evaluation.policy import PolicyModel
    from reef.core.work.evaluation import EvaluationRollout
    from reef.evaluation.service.endpoints import LocalCandidateEndpoints

    seen_sessions: list[int] = []

    async def fake_answer(self, path: str, payload: dict):
        from reef.inference.connections import REQUEST_PROVIDER_CONNECTIONS

        connections = REQUEST_PROVIDER_CONNECTIONS.get()
        assert connections is not None
        seen_sessions.append(id(connections))
        return 200, {"session_key": self.session_key}

    monkeypatch.setattr(ArtifactEndpoint, "answer", fake_answer)
    artifacts = Mock()
    artifacts.candidate.side_effect = lambda scenario, artifact_id, component: (
        SimpleNamespace(serves_any_artifact=True),
        SimpleNamespace(ref=SimpleNamespace(revision="r1"), artifact_id=artifact_id, local_path=None),
    )
    endpoints = LocalCandidateEndpoints(artifacts)
    try:
        r0 = EvaluationRollout(
            scenario="s",
            evaluation_id="e1",
            artifact_id="art-1",
            component="model",
            task_index=0,
            task_name="t",
            repeat=0,
            model=PolicyModel(name="m"),
            agent={"name": "a"},
            sandbox="local",
            selection={"model": "art-1"},
        )
        r1 = EvaluationRollout(
            scenario="s",
            evaluation_id="e1",
            artifact_id="art-2",
            component="model",
            task_index=0,
            task_name="t",
            repeat=1,
            model=PolicyModel(name="m"),
            agent={"name": "a"},
            sandbox="local",
            selection={"model": "art-2"},
        )
        with endpoints.open(r0, None) as ep0, endpoints.open(r1, None) as ep1:
            assert urlparse(ep0.url).port == urlparse(ep1.url).port
            assert ep0.url != ep1.url
            s0, b0 = post_json(ep0.url, {})
            s1, b1 = post_json(ep1.url, {})
            assert (s0, json.loads(b0)) == (200, {"session_key": "evaluation:e1:0:0"})
            assert (s1, json.loads(b1)) == (200, {"session_key": "evaluation:e1:0:1"})
            assert len(set(seen_sessions)) == 1
        # After exiting, the unregistered rollout URL returns 404 while the host stays clean.
        with pytest.raises(urllib.error.HTTPError) as missing:
            post_json(ep0.url, {})
        assert missing.value.code == 404
    finally:
        endpoints.close()
    assert endpoints.shared_host is None


def test_an_endpoint_answers_calls_after_it_starts_again() -> None:
    endpoint = open_endpoint()

    async def answer(path: str, payload: dict):
        return 200, {"ok": True}

    endpoint.answer = answer  # type: ignore[method-assign]
    for _ in range(2):
        with endpoint:
            assert post_json(endpoint.url, {}) == (200, b'{"ok": true}')
            assert endpoint.server.registration.inflight_tasks == set()


def test_an_endpoint_reads_a_request_body_larger_than_one_mebibyte() -> None:
    endpoint = open_endpoint()
    sizes: list[int] = []

    async def answer(path: str, payload: dict):
        sizes.append(len(payload["text"]))
        return 200, {"ok": True}

    endpoint.answer = answer  # type: ignore[method-assign]
    text = "x" * (2 * 1024 * 1024)
    host = artifact_endpoint_server.SharedArtifactEndpointHost()
    host.start()
    try:
        with endpoint:
            assert post_json(endpoint.url, {"text": text})[0] == 200
        _, base_url = host.register(endpoint)
        assert post_json(base_url, {"text": text})[0] == 200
    finally:
        host.close()
    assert sizes == [len(text), len(text)]


def test_a_shared_host_refuses_the_call_of_a_rollout_that_does_not_drain(monkeypatch) -> None:
    endpoint = open_endpoint()
    started = threading.Event()

    async def ignores_cancellation(path: str, payload: dict):
        started.set()
        while True:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(60.0)

    endpoint.answer = ignores_cancellation  # type: ignore[method-assign]
    host = artifact_endpoint_server.SharedArtifactEndpointHost()
    host.start()
    try:
        endpoint_id, base_url = host.register(endpoint)
        with ThreadPoolExecutor(max_workers=1) as pool:
            call = pool.submit(post_json, base_url, {})
            assert started.wait(timeout=5.0)
            monkeypatch.setattr(artifact_endpoint_server, "LOOP_STEP_TIMEOUT_SECONDS", 0.5)
            host.unregister(endpoint_id)
            with pytest.raises(urllib.error.HTTPError) as refused:
                call.result(timeout=5.0)
        assert refused.value.code == 503
    finally:
        host.close()


def test_served_rollout_keeps_its_route_until_cancelled_calls_finish(monkeypatch) -> None:
    from reef.evaluation.service.endpoints import LocalCandidateEndpoints

    started, finish, released = threading.Event(), threading.Event(), threading.Event()

    @contextlib.contextmanager
    def serving_runtime(scenario, served):
        try:
            yield SimpleNamespace(serves_any_artifact=False)
        finally:
            released.set()

    async def slow_call(self, path, payload):
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            while not finish.is_set():
                await asyncio.sleep(0.01)
            raise

    monkeypatch.setattr(ArtifactEndpoint, "answer", slow_call)
    served = ServedArtifact("art-1", "http://engine.test", "m")
    rollout = SimpleNamespace(
        scenario="s", served=served, evaluation_id="e", task_index=0, repeat=0, log_probs=False, serving_config=None
    )
    endpoints = LocalCandidateEndpoints(SimpleNamespace(serving_runtime=serving_runtime))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with endpoints.open(rollout, served) as endpoint:
                call = pool.submit(post_json, endpoint.url, {})
                assert started.wait(timeout=5)
                monkeypatch.setattr(artifact_endpoint_server, "LOOP_STEP_TIMEOUT_SECONDS", 0.2)
            with pytest.raises(urllib.error.HTTPError) as refused:
                call.result(timeout=5)
            assert refused.value.code == 503
            assert not released.is_set()
            finish.set()
            assert released.wait(timeout=5)
    finally:
        finish.set()
        endpoints.close()
