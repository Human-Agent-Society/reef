"""Loopback HTTP server lifecycle and stream relay for ``ArtifactEndpoint``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Coroutine, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from reef_client.provider_protocol import MODEL_CALL_ROUTES

from reef.core.http.wire import parse_content_length
from reef.inference.connections import REQUEST_PROVIDER_CONNECTIONS, ProviderConnections
from reef.inference.contracts import REQUEST_SESSION_KEY, InferenceAdmissionHandle, InferenceArtifact, InferenceStream

logger = logging.getLogger(__name__)

#: The HTTP statuses of a refusal that can name a limit: access, payment, a spending cap and a rate limit.
REFUSAL_STATUSES = (401, 402, 403, 429)
#: The error of a call that came after its rollout ended, with no provider refusal before.
CLOSED_ERROR = "the evaluation endpoint closed: its rollout ended"
#: The longest wait for one step of an endpoint's start or stop, and for one call with its stream, in seconds.
LOOP_STEP_TIMEOUT_SECONDS = 5.0
CALL_TIMEOUT_SECONDS = 3600.0


class OpenedStream:
    """An answer of the candidate's engine that the endpoint relays as it comes.

    Values: ``stream`` is the handler's open stream, and ``admission`` the runtime's inference admission that the call
    holds until the stream ends. Purpose: ``ArtifactEndpoint.answer`` gives one for a call that asks for a stream, and
    the endpoint's server relays its chunks and then closes it, which ends the stream and releases the admission.
    """

    def __init__(self, stream: InferenceStream, admission: InferenceAdmissionHandle) -> None:
        self.stream = stream
        self.admission: InferenceAdmissionHandle | None = admission

    async def prefetch_first_chunk(self, timeout_seconds: float | None) -> OpenedStream:
        """Read the first chunk of ``self.stream`` before headers are sent to the client so an early EOF or disconnect
        can still be retried. Keeps ``self.stream`` and its recording fields intact, replacing only ``chunks``."""
        iterator = aiter(self.stream.chunks)
        try:
            reading = anext(iterator)
            first = await (
                reading if timeout_seconds is None else asyncio.wait_for(reading, max(timeout_seconds, 0.0))
            )
        except StopAsyncIteration:
            self.stream.chunks = iterator
            return self

        async def prefetched_chunks() -> AsyncIterator[bytes]:
            yield first
            async for chunk in iterator:
                yield chunk

        self.stream.chunks = prefetched_chunks()
        return self

    async def close(self) -> None:
        try:
            await self.stream.close()
        finally:
            if self.admission is not None:
                self.admission.release()
                self.admission = None


class ArtifactCallResponder(ABC):
    """The artifact and call handler contract that ``ArtifactEndpointServer`` serves.

    Values: ``sampled_artifact`` is the artifact that calls sample. ``session_key`` is the session key sent
    with relayed stream calls, or None. ``closed`` is set when the server closes so no call waits or starts after
    shutdown. The constructor sets all three: a type checker does not report a declared field that a subclass never
    sets.

    Purpose: decouple ``ArtifactEndpointServer`` from ``ArtifactEndpoint`` without mixin inheritance.
    """

    def __init__(self, sampled_artifact: InferenceArtifact, session_key: str | None) -> None:
        self.sampled_artifact = sampled_artifact
        self.session_key = session_key
        self.closed = threading.Event()

    @abstractmethod
    async def answer(self, path: str, payload: dict[str, Any]) -> tuple[int, Mapping[str, Any] | OpenedStream]:
        """Return the HTTP status and JSON body, or an ``OpenedStream`` for a streamed call."""


class ArtifactEndpointServer:
    """Loopback HTTP server, event loop, connection pool, and stream relay for one ``ArtifactCallResponder``.

    Values: ``responder`` handles each validated model call. ``http_server`` is the bound loopback server from
    ``start`` to ``close``, else None. ``loop`` and ``loop_thread`` run every call on one event loop from ``start``
    to ``close``, else None. ``connections`` holds the provider HTTP session opened on ``loop``. ``inflight_lock``
    guards ``responder.closed`` against new calls, the in-flight counts, and each call's ``reply_started``.
    ``inflight_count``, ``inflight_futures``, ``inflight_tasks``, and ``inflight_done`` track active calls so
    ``stop_loop`` can cancel and drain them. ``url`` is the loopback base URL after ``start``.

    Purpose: ``ArtifactEndpoint.server``.
    """

    def __init__(self, responder: ArtifactCallResponder) -> None:
        self.responder = responder
        self.http_server: ThreadingHTTPServer | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.loop_thread: threading.Thread | None = None
        self.connections = ProviderConnections()
        self.inflight_lock = threading.Lock()
        self.inflight_count = 0
        self.inflight_futures: set[concurrent.futures.Future[Any]] = set()
        self.inflight_tasks: set[asyncio.Task[Any]] = set()
        self.inflight_done = threading.Event()
        self.inflight_done.set()
        self.url = ""

    def start(self) -> None:
        """Start the event loop of the calls (``start_loop``), then bind the loopback port and serve it in a thread.
        When the port cannot be bound, stop the loop again (``stop_loop``) and raise the error."""
        self.responder.closed.clear()
        self.start_loop()
        # Each endpoint has its own handler class, because the server makes a handler from the class alone.
        handler_class = type("ArtifactEndpointHandler", (ArtifactCallHandler,), {"endpoint_server": self})
        try:
            self.http_server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
            self.url = f"http://127.0.0.1:{self.http_server.server_address[1]}"
            threading.Thread(target=self.http_server.serve_forever, name="reef-artifact-endpoint", daemon=True).start()
        except BaseException:
            self.stop_loop()
            raise

    def start_loop(self) -> None:
        """Start ``loop`` in its own thread, and open ``connections`` on it within
        ``LOOP_STEP_TIMEOUT_SECONDS``. When they cannot be opened,
        stop the loop again (``stop_loop``) and raise the error."""
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop_ready.set()
            loop.run_forever()

        loop_thread = threading.Thread(target=run_loop, name="reef-artifact-endpoint-loop", daemon=True)
        loop_thread.start()
        loop_ready.wait()
        self.loop = loop
        self.loop_thread = loop_thread
        try:
            asyncio.run_coroutine_threadsafe(self.connections.open(), loop).result(timeout=LOOP_STEP_TIMEOUT_SECONDS)
        except BaseException:
            self.stop_loop()
            raise

    def begin_call(self) -> asyncio.AbstractEventLoop | None:
        """Count a new call as in flight and return the loop that runs it; None, with no count, when the endpoint
        closed or its loop is gone. The check and the count are one step, so ``close`` cannot stop the loop
        between them."""
        with self.inflight_lock:
            active_loop = self.loop
            if self.responder.closed.is_set() or active_loop is None or active_loop.is_closed():
                return None
            self.inflight_count += 1
            self.inflight_done.clear()
            return active_loop

    def end_call(self, call_future: concurrent.futures.Future[Any] | None) -> None:
        """End a call that ``begin_call`` counted, with its future on the loop or None when it got none, and set
        ``inflight_done`` when it was the last."""
        with self.inflight_lock:
            if call_future is not None:
                self.inflight_futures.discard(call_future)
            self.inflight_count -= 1
            if self.inflight_count == 0:
                self.inflight_done.set()

    async def track_task(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Await ``coro`` as one of ``inflight_tasks``, which ``stop_loop`` cancels, and return its result."""
        task = asyncio.current_task()
        if task is not None:
            self.inflight_tasks.add(task)
        try:
            return await coro
        finally:
            if task is not None:
                self.inflight_tasks.discard(task)

    async def cancel_inflight_tasks(self) -> None:
        """Cancel each of ``inflight_tasks`` that is not cancelling yet, and wait until all of them end."""
        pending = list(self.inflight_tasks)
        for task in pending:
            if task.cancelling() == 0:
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def stop_loop(self) -> None:
        """Stop the calls, close ``connections`` and stop ``loop``, with a wait of at most ``LOOP_STEP_TIMEOUT_SECONDS`` for
        each step.

        The steps are: wait for the calls in flight to end, else cancel their futures; cancel and drain their tasks
        while the loop still runs; wait for them again; close the connections; stop the loop, join its thread, and
        close the loop when its thread ended. A step that times out is logged, and the next step runs."""
        if not self.inflight_done.wait(timeout=LOOP_STEP_TIMEOUT_SECONDS):
            with self.inflight_lock:
                pending = list(self.inflight_futures)
            for future in pending:
                future.cancel()
        loop = self.loop
        thread = self.loop_thread
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(self.cancel_inflight_tasks(), loop).result(
                    timeout=LOOP_STEP_TIMEOUT_SECONDS
                )
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning(
                    "timed out draining artifact endpoint tasks for %s", self.responder.sampled_artifact.artifact_id
                )
        self.inflight_done.wait(timeout=LOOP_STEP_TIMEOUT_SECONDS)
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(self.connections.close(), loop).result(
                    timeout=LOOP_STEP_TIMEOUT_SECONDS
                )
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning(
                    "timed out closing artifact endpoint connections for %s",
                    self.responder.sampled_artifact.artifact_id,
                )
        self.loop = None
        self.loop_thread = None
        if loop is None:
            return
        if not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=LOOP_STEP_TIMEOUT_SECONDS)
        if not loop.is_closed() and (thread is None or not thread.is_alive()):
            loop.close()

    def close(self) -> None:
        # Mark closed under inflight_lock so no new call can be registered after stop_loop begins.
        with self.inflight_lock:
            self.responder.closed.set()
        if self.http_server is not None:
            self.http_server.shutdown()
            self.http_server.server_close()
            self.http_server = None
        self.stop_loop()


class ArtifactCallHandler(BaseHTTPRequestHandler):
    """The HTTP handler of the loopback server of one ``ArtifactEndpointServer``: it answers one model call.

    Values: ``endpoint_server`` is the server that answers the call; ``ArtifactEndpointServer.start`` sets it on a
    subclass for each server. ``reply_started`` is set, under ``endpoint_server.inflight_lock``, by the first branch
    that sends the head of the response (``claim_reply``, ``relay``), so that a call gets one response. Purpose: the
    server's ``ThreadingHTTPServer`` makes one for each request.
    """

    endpoint_server: ArtifactEndpointServer
    reply_started: bool

    def do_POST(self) -> None:
        """Answer one call: 404 for a path outside ``MODEL_CALL_ROUTES``, 400 for a body that is not a JSON object,
        and 503 with ``CLOSED_ERROR`` when the endpoint closed. Else run ``handle_post`` on the endpoint's loop for
        at most an hour, and send its answer: 503 when the call was cancelled, 504 when it timed out, and 502 for
        any other failure. A stream that ``relay`` already began gets nothing more."""
        endpoint_server = self.endpoint_server
        # The Anthropic SDK posts /v1/messages?beta=true: a route is the path without its query.
        route = urlsplit(self.path).path
        if route not in MODEL_CALL_ROUTES:
            self.reply(404, {"error": {"message": f"no route {self.path}"}})
            return
        try:
            length = parse_content_length(self.headers)
        except ValueError as exc:
            self.close_connection = True
            self.reply(400, {"error": {"message": str(exc)}})
            return
        try:
            payload = json.loads((self.rfile.read(length) if length else b"") or b"{}")
        except json.JSONDecodeError as exc:
            self.reply(400, {"error": {"message": f"the request is not JSON: {exc}"}})
            return
        if not isinstance(payload, dict):
            self.reply(400, {"error": {"message": "the request is not a JSON object"}})
            return
        active_loop = endpoint_server.begin_call()
        if active_loop is None:
            self.reply(503, {"error": {"message": CLOSED_ERROR}})
            return
        self.reply_started = False
        call_future: concurrent.futures.Future[tuple[int, Mapping[str, Any]] | None] | None = None
        try:
            try:
                # Run answer, stream relay, and stream close in one coroutine so cancellation cannot drop
                # an OpenedStream between separate loop submissions.
                call_future = asyncio.run_coroutine_threadsafe(
                    endpoint_server.track_task(self.handle_post(route, payload)), active_loop
                )
            except RuntimeError:
                self.reply(503, {"error": {"message": CLOSED_ERROR}})
                return
            with endpoint_server.inflight_lock:
                endpoint_server.inflight_futures.add(call_future)
            try:
                result = call_future.result(timeout=CALL_TIMEOUT_SECONDS)
            except concurrent.futures.CancelledError:
                if self.claim_reply():
                    self.reply(503, {"error": {"message": CLOSED_ERROR}})
                return
            except concurrent.futures.TimeoutError:
                call_future.cancel()
                if self.claim_reply():
                    self.reply(504, {"error": {"message": "the model call timed out"}})
                else:
                    logger.warning(
                        "a stream of artifact %s timed out", endpoint_server.responder.sampled_artifact.artifact_id
                    )
                return
            except Exception as exc:
                if self.claim_reply():
                    self.reply(502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}})
                return
            if result is not None and self.claim_reply():
                self.reply(*result)
        finally:
            endpoint_server.end_call(call_future)

    def claim_reply(self) -> bool:
        """Claim the response of this call: True for the first branch that claims it, False when another branch,
        such as ``relay``, already did."""
        with self.endpoint_server.inflight_lock:
            if self.reply_started:
                return False
            self.reply_started = True
            return True

    async def handle_post(self, route: str, payload: dict[str, Any]) -> tuple[int, Mapping[str, Any]] | None:
        """The status and body that answer ``payload`` at ``route`` (``ArtifactEndpoint.answer``), with the endpoint's
        provider connections. For a stream, relay it and close it, and return None; or 503 with ``CLOSED_ERROR``
        when the response was claimed before its head was sent."""
        endpoint_server = self.endpoint_server
        token = REQUEST_PROVIDER_CONNECTIONS.set(endpoint_server.connections)
        try:
            status, body = await endpoint_server.responder.answer(route, payload)
            if not isinstance(body, OpenedStream):
                return status, body
            try:
                sent = await self.relay(body.stream)
            finally:
                await body.close()
            if not sent:
                return 503, {"error": {"message": CLOSED_ERROR}}
            return None
        finally:
            REQUEST_PROVIDER_CONNECTIONS.reset(token)

    async def relay(self, stream: InferenceStream) -> bool:
        """Send ``stream`` as it comes: the engine's content type and bytes, unchanged. The answer has no length, so
        it ends when the connection closes, as an HTTP/1.0 answer does. A chunk that the client cannot take,
        or a rollout that ended, ends it early; so does a stream that fails, which the client reads as a cut
        answer. Returns False when shutdown or another branch claimed the response before headers were sent."""
        endpoint_server = self.endpoint_server
        with endpoint_server.inflight_lock:
            if endpoint_server.responder.closed.is_set() or self.reply_started:
                return False
            self.reply_started = True
        self.send_response(stream.status)
        headers = {name.lower(): value for name, value in stream.headers.items()}
        self.send_header("Content-Type", headers.get("content-type", "text/event-stream"))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        session = REQUEST_SESSION_KEY.set(endpoint_server.responder.session_key)
        try:
            async for chunk in stream.chunks:
                if endpoint_server.responder.closed.is_set():
                    return True
                # Offload synchronous socket writes so a slow client cannot stall the shared event loop.
                await asyncio.to_thread(self.wfile.write, chunk)
        except Exception as exc:
            # The client already has the head: a failure can only end the answer.
            logger.warning(
                "a stream of artifact %s ended early: %s: %s",
                endpoint_server.responder.sampled_artifact.artifact_id,
                type(exc).__name__,
                exc,
            )
        finally:
            REQUEST_SESSION_KEY.reset(session)
        return True

    def reply(self, status: int, body: Mapping[str, Any]) -> None:
        """Send ``body`` as JSON with ``status``, and a ``Retry-After`` header for a refusal that names a wait."""
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        # Only a refusal tells the agent when to try again: no 200 or 5xx body gets the header.
        error = body.get("error") if status in REFUSAL_STATUSES else None
        wait = error.get("retry_after_seconds") if isinstance(error, Mapping) else None
        if isinstance(wait, int) and not isinstance(wait, bool) and wait >= 0:
            self.send_header("Retry-After", str(wait))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        return


__all__ = [
    "CLOSED_ERROR",
    "REFUSAL_STATUSES",
    "ArtifactCallHandler",
    "ArtifactCallResponder",
    "ArtifactEndpointServer",
    "OpenedStream",
]
