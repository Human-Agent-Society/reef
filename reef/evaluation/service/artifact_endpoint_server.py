"""Loopback HTTP server lifecycle and stream relay for ``ArtifactEndpoint``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import threading
from collections.abc import AsyncIterator, Coroutine, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self
from urllib.parse import urlsplit

from reef_client.provider_protocol import MODEL_CALL_ROUTES

from reef.artifact.artifact import Artifact
from reef.inference.connections import REQUEST_PROVIDER_CONNECTIONS, ProviderConnections
from reef.inference.contracts import REQUEST_SESSION_KEY, InferenceAdmissionHandle, InferenceStream

logger = logging.getLogger(__name__)

#: The HTTP statuses of a refusal that can name a limit: access, payment, a spending cap and a rate limit.
REFUSAL_STATUSES = (401, 402, 403, 429)
#: The error of a call that came after its rollout ended, with no provider refusal before.
CLOSED_ERROR = "the evaluation endpoint closed: its rollout ended"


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


class _ArtifactEndpointServerBase:
    """Host attributes and hook required by ``ArtifactEndpointServerMixin``."""

    _connections: ProviderConnections
    _inflight_count: int
    _inflight_done: threading.Event
    _inflight_futures: set[concurrent.futures.Future[Any]]
    _inflight_lock: threading.Lock
    _inflight_tasks: set[asyncio.Task[Any]]
    _loop: asyncio.AbstractEventLoop | None
    _loop_thread: threading.Thread | None
    artifact: Artifact
    closed: threading.Event
    server: ThreadingHTTPServer | None
    session_key: str | None
    url: str

    async def answer(self, path: str, payload: dict[str, Any]) -> tuple[int, Mapping[str, Any] | OpenedStream]:
        raise NotImplementedError


class ArtifactEndpointServerMixin(_ArtifactEndpointServerBase):
    """Loopback server startup, request handling, stream relay, and shutdown for ``ArtifactEndpoint``."""

    def __enter__(self) -> Self:
        endpoint = self
        self.closed.clear()
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop_ready.set()
            loop.run_forever()

        loop_thread = threading.Thread(target=run_loop, name="reef-artifact-endpoint-loop", daemon=True)
        loop_thread.start()
        loop_ready.wait()
        self._loop = loop
        self._loop_thread = loop_thread
        try:
            asyncio.run_coroutine_threadsafe(self._connections.open(), loop).result(timeout=5.0)
        except BaseException:
            self._stop_loop()
            raise

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                # The Anthropic SDK posts /v1/messages?beta=true: a route is the path without its query.
                route = urlsplit(self.path).path
                if route not in MODEL_CALL_ROUTES:
                    self.reply(404, {"error": {"message": f"no route {self.path}"}})
                    return
                try:
                    payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                except json.JSONDecodeError as exc:
                    self.reply(400, {"error": {"message": f"the request is not JSON: {exc}"}})
                    return
                if not isinstance(payload, dict):
                    self.reply(400, {"error": {"message": "the request is not a JSON object"}})
                    return
                # Check closed state and register this call atomically so __exit__ cannot stop the loop mid-submit.
                with endpoint._inflight_lock:
                    active_loop = endpoint._loop
                    if endpoint.closed.is_set() or active_loop is None or active_loop.is_closed():
                        self.reply(503, {"error": {"message": CLOSED_ERROR}})
                        return
                    endpoint._inflight_count += 1
                    endpoint._inflight_done.clear()
                self._reply_started = False
                call_future: concurrent.futures.Future[tuple[int, Mapping[str, Any]] | None] | None = None
                try:
                    try:
                        # Run answer, stream relay, and stream close in one coroutine so cancellation cannot drop
                        # an OpenedStream between separate loop submissions.
                        call_future = asyncio.run_coroutine_threadsafe(
                            endpoint._track_task(self.handle_post(route, payload)), active_loop
                        )
                    except RuntimeError:
                        self.reply(503, {"error": {"message": CLOSED_ERROR}})
                        return
                    with endpoint._inflight_lock:
                        endpoint._inflight_futures.add(call_future)
                    try:
                        result = call_future.result(timeout=3600.0)
                    except concurrent.futures.CancelledError:
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(503, {"error": {"message": CLOSED_ERROR}})
                        return
                    except concurrent.futures.TimeoutError:
                        call_future.cancel()
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(504, {"error": {"message": "the model call timed out"}})
                        else:
                            logger.warning("a stream of artifact %s timed out", endpoint.artifact.artifact_id)
                        return
                    except Exception as exc:
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(
                                502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}}
                            )
                        return
                    if result is not None:
                        status, body = result
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(status, body)
                finally:
                    with endpoint._inflight_lock:
                        if call_future is not None:
                            endpoint._inflight_futures.discard(call_future)
                        endpoint._inflight_count -= 1
                        if endpoint._inflight_count == 0:
                            endpoint._inflight_done.set()

            async def handle_post(self, route: str, payload: dict[str, Any]) -> tuple[int, Mapping[str, Any]] | None:
                token = REQUEST_PROVIDER_CONNECTIONS.set(endpoint._connections)
                try:
                    status, body = await endpoint.answer(route, payload)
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
                with endpoint._inflight_lock:
                    if endpoint.closed.is_set() or self._reply_started:
                        return False
                    self._reply_started = True
                self.send_response(stream.status)
                headers = {name.lower(): value for name, value in stream.headers.items()}
                self.send_header("Content-Type", headers.get("content-type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                session = REQUEST_SESSION_KEY.set(endpoint.session_key)
                try:
                    async for chunk in stream.chunks:
                        if endpoint.closed.is_set():
                            return True
                        # Offload synchronous socket writes so a slow client cannot stall the shared event loop.
                        await asyncio.to_thread(self.wfile.write, chunk)
                except Exception as exc:
                    # The client already has the head: a failure can only end the answer.
                    logger.warning(
                        "a stream of artifact %s ended early: %s: %s",
                        endpoint.artifact.artifact_id,
                        type(exc).__name__,
                        exc,
                    )
                finally:
                    REQUEST_SESSION_KEY.reset(session)
                return True

            def reply(self, status: int, body: Mapping[str, Any]) -> None:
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

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
            threading.Thread(target=self.server.serve_forever, name="reef-artifact-endpoint", daemon=True).start()
        except BaseException:
            self._stop_loop()
            raise
        return self

    async def _track_task(self, coro: Coroutine[Any, Any, Any]) -> Any:
        task = asyncio.current_task()
        if task is not None:
            self._inflight_tasks.add(task)
        try:
            return await coro
        finally:
            if task is not None:
                self._inflight_tasks.discard(task)

    async def _cancel_inflight_tasks(self) -> None:
        pending = list(self._inflight_tasks)
        for task in pending:
            if task.cancelling() == 0:
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _stop_loop(self) -> None:
        # Let in-flight calls finish returning their final response; cancel and drain tasks while the loop still runs.
        if not self._inflight_done.wait(timeout=5.0):
            with self._inflight_lock:
                pending = list(self._inflight_futures)
            for future in pending:
                future.cancel()
        loop = self._loop
        thread = self._loop_thread
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(self._cancel_inflight_tasks(), loop).result(timeout=5.0)
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning("timed out draining artifact endpoint tasks for %s", self.artifact.artifact_id)
        self._inflight_done.wait(timeout=5.0)
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(self._connections.close(), loop).result(timeout=5.0)
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning("timed out closing artifact endpoint connections for %s", self.artifact.artifact_id)
        self._loop = None
        self._loop_thread = None
        if loop is None:
            return
        if not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5.0)
        if not loop.is_closed() and (thread is None or not thread.is_alive()):
            loop.close()

    def __exit__(self, *exc_info: object) -> None:
        # Mark closed under _inflight_lock so no new call can be registered after _stop_loop begins.
        with self._inflight_lock:
            self.closed.set()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        self._stop_loop()
