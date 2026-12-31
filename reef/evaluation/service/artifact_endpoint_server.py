"""Loopback aiohttp HTTP server lifecycle and stream relay for ``ArtifactEndpoint``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import logging
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from contextlib import ExitStack, suppress
from typing import Any

from aiohttp import web
from reef_client.provider_protocol import MODEL_CALL_ROUTES, SSEFrameDecoder

from reef.inference.chat_streaming import frame_ends_stream
from reef.inference.connections import REQUEST_PROVIDER_CONNECTIONS, ProviderConnections
from reef.inference.types import REQUEST_SESSION_KEY, InferenceAdmissionHandle, InferenceArtifact, InferenceStream

logger = logging.getLogger(__name__)

#: The HTTP statuses of a refusal that can name a limit: access, payment, a spending cap and a rate limit.
REFUSAL_STATUSES = (401, 402, 403, 429)
#: The error of a call that came after its rollout ended, with no provider refusal before.
CLOSED_ERROR = "the evaluation endpoint closed: its rollout ended"
#: The longest wait for one step of an endpoint's start or stop, and for one call with its stream, in seconds.
LOOP_STEP_TIMEOUT_SECONDS = 5.0
CALL_TIMEOUT_SECONDS = 3600.0
#: The largest request body that a listener reads, for aiohttp's ``client_max_size``. 0 sets no limit, as the
#: earlier server had: a model call with a long conversation or images can be larger than aiohttp's 1 MiB default.
REQUEST_BODY_MAX_BYTES = 0
#: The largest part of one SSE event that the relay of a stream keeps to find the event that ends the stream. The relay
#: does not check a longer event, so an upstream that never ends its event cannot grow the relay's memory.
MAX_PENDING_FRAME_BYTES = 4 * 1024 * 1024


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


def json_error_response(status: int, message: str, *, close_connection: bool = False) -> web.Response:
    """Build a JSON error response matching ``ArtifactEndpoint``'s wire format."""
    return json_payload_response(status, {"error": {"message": message}}, close_connection=close_connection)


def json_payload_response(status: int, body: Mapping[str, Any], *, close_connection: bool = False) -> web.Response:
    """Build a JSON response with optional ``Retry-After`` on refusal statuses."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    error = body.get("error") if status in REFUSAL_STATUSES else None
    wait = error.get("retry_after_seconds") if isinstance(error, Mapping) else None
    if isinstance(wait, int) and not isinstance(wait, bool) and wait >= 0:
        headers["Retry-After"] = str(wait)
    if close_connection:
        headers["Connection"] = "close"
    return web.Response(status=status, body=json.dumps(body).encode(), headers=headers)


async def relay_opened_stream(
    request: web.Request,
    responder: ArtifactCallResponder,
    opened: OpenedStream,
    *,
    route: str,
    deadline: float,
) -> web.StreamResponse:
    """Relay ``opened``, the answer of ``route``, over aiohttp ``StreamResponse`` and always close it before returning.

    A stream that fails, passes ``deadline``, or is cut because its rollout ended closes the connection: the client
    reads a transport error, not a complete answer. So does an SSE stream whose chunks end before an event that ends
    it (``frame_ends_stream``). Any other stream whose chunks end normally gets a normal end of the body. The relay
    stops this check at an event longer than ``MAX_PENDING_FRAME_BYTES``: the stream then ends as its chunks end.
    """
    stream = opened.stream
    lowered = {name.lower(): value for name, value in stream.headers.items()}
    content_type = lowered.get("content-type", "text/event-stream")
    decoder = SSEFrameDecoder()
    # Only an event stream names its own end.
    ended = "text/event-stream" not in content_type.lower()
    response = web.StreamResponse(
        status=stream.status,
        headers={
            "Content-Type": content_type,
            "Cache-Control": "no-cache",
        },
    )
    prepared = False
    complete = False
    try:
        if responder.closed.is_set():
            return json_error_response(503, CLOSED_ERROR)
        await response.prepare(request)
        prepared = True
        try:
            async with asyncio.timeout_at(deadline):
                async for chunk in stream.chunks:
                    if responder.closed.is_set():
                        break
                    await response.write(chunk)
                    if not ended:
                        ended = any(frame_ends_stream(route, frame) for frame in decoder.feed(chunk))
                        if not ended and len(decoder.buffer) > MAX_PENDING_FRAME_BYTES:
                            logger.warning(
                                "a stream of artifact %s has an event longer than %d bytes; its end is not checked",
                                responder.sampled_artifact.artifact_id,
                                MAX_PENDING_FRAME_BYTES,
                            )
                            ended = True
                            decoder = SSEFrameDecoder()
                else:
                    # The last event can lack the empty line that ends it.
                    complete = ended or frame_ends_stream(route, decoder.finish())
                    if not complete:
                        logger.warning(
                            "a stream of artifact %s ended without its final event",
                            responder.sampled_artifact.artifact_id,
                        )
        except TimeoutError:
            logger.warning("a stream of artifact %s timed out", responder.sampled_artifact.artifact_id)
        except asyncio.CancelledError:
            # The rollout ended or the client left. The answer is cut, and the cleanup below still runs.
            pass
        except Exception as exc:
            logger.warning(
                "a stream of artifact %s ended early: %s: %s",
                responder.sampled_artifact.artifact_id,
                type(exc).__name__,
                exc,
            )
    finally:
        await opened.close()
        if prepared and not complete:
            # Standard SDKs accept a clean HTTP EOF even without an SSE terminal event.
            if request.transport is not None:
                request.transport.abort()
        elif prepared:
            with suppress(ConnectionResetError, RuntimeError, OSError):
                await response.write_eof()
    return response


class EndpointRegistration:
    """One active rollout responder registered on ``ArtifactEndpointServer`` or ``SharedArtifactEndpointHost``.

    Values: ``responder`` handles validated model calls. ``inflight_lock`` protects ``responder.closed`` and
    ``inflight_tasks``. ``inflight_tasks`` holds every active call task executing for ``responder`` so closing
    a single rollout cancels only that rollout's tasks. ``abort_event`` is created on the serving loop and set
    when draining times out so handlers return 503 instead of blocking ``runner.cleanup()``.
    Purpose: shared tracking unit for standalone and multiplexed aiohttp artifact endpoints.
    """

    def __init__(self, responder: ArtifactCallResponder) -> None:
        self.responder = responder
        self.inflight_lock = threading.Lock()
        self.inflight_tasks: set[asyncio.Task[Any]] = set()
        self.abort_event: asyncio.Event | None = None

        self.deferred: ExitStack | None = None

    def hold_until_idle(self, stack: ExitStack) -> None:
        """After unregister, keep a published route while cancelled calls finish their cleanup."""
        with self.inflight_lock:
            if self.inflight_tasks:
                self.deferred = stack.pop_all()

    def call_finished(self, task: asyncio.Task[Any]) -> None:
        """An HTTP handler can return 503 while its model call is still running."""
        with self.inflight_lock:
            self.inflight_tasks.discard(task)
            if self.inflight_tasks or self.deferred is None:
                return
            held, self.deferred = self.deferred, None
        # Releasing the route can block on the store. Keep the shared loop free for sibling calls.
        threading.Thread(target=held.close, daemon=True).start()

    def signal_abort(self) -> None:
        """Wake waiting HTTP handlers after a drain timeout so shutdown finishes without hanging."""
        if self.abort_event is not None:
            self.abort_event.set()

    async def handle_http_request(
        self,
        request: web.Request,
        route: str,
        connections: ProviderConnections,
    ) -> web.StreamResponse:
        """Validate ``request``, run ``responder.answer`` in an isolated ``Context``, and relay the response."""
        if route not in MODEL_CALL_ROUTES:
            return json_error_response(404, f"no route {request.path_qs}")
        try:
            raw = await request.read()
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            return json_error_response(400, f"the request is not JSON: {exc}")
        if not isinstance(payload, dict):
            return json_error_response(400, "the request is not a JSON object")
        with self.inflight_lock:
            if self.responder.closed.is_set():
                return json_error_response(503, CLOSED_ERROR)
            loop = asyncio.get_running_loop()
            if self.abort_event is None:
                self.abort_event = asyncio.Event()
            abort_event = self.abort_event
            deadline = loop.time() + CALL_TIMEOUT_SECONDS
            ctx = contextvars.Context()
            ctx.run(REQUEST_PROVIDER_CONNECTIONS.set, connections)
            ctx.run(REQUEST_SESSION_KEY.set, self.responder.session_key)

            async def run_call() -> web.StreamResponse:
                try:
                    status, body = await asyncio.wait_for(
                        self.responder.answer(route, payload),
                        timeout=max(deadline - loop.time(), 0.0),
                    )
                except TimeoutError:
                    return json_error_response(504, "the model call timed out")
                if not isinstance(body, OpenedStream):
                    return json_payload_response(status, body)
                return await relay_opened_stream(request, self.responder, body, route=route, deadline=deadline)

            task = loop.create_task(run_call(), context=ctx)
            self.inflight_tasks.add(task)
            task.add_done_callback(self.call_finished)
        abort_waiter = loop.create_task(abort_event.wait())
        try:
            done, _ = await asyncio.wait({task, abort_waiter}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            if task.cancelling() == 0:
                task.cancel()
            return json_error_response(503, CLOSED_ERROR)
        finally:
            abort_waiter.cancel()
            with suppress(asyncio.CancelledError):
                await abort_waiter
        if task in done:
            if task.cancelled():
                return json_error_response(503, CLOSED_ERROR)
            task_error = task.exception()
            if task_error is not None:
                return json_error_response(502, f"the runtime could not answer from the artifact: {task_error}")
            return task.result()
        return json_error_response(503, CLOSED_ERROR)

    async def cancel_inflight_tasks(self) -> None:
        """Cancel all active tasks for this responder and wait for their cleanup to finish."""
        with self.inflight_lock:
            self.responder.closed.set()
            pending = list(self.inflight_tasks)
        for task in pending:
            if task.cancelling() == 0:
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


class LoopbackAiohttpRuntime:
    """Own one background asyncio loop, ``ProviderConnections``, and aiohttp loopback site.

    Values: ``connections`` is opened on ``loop`` when ``start`` runs and closed on ``close``. ``loop`` and
    ``loop_thread`` are active between ``start`` and ``close`` and None otherwise. ``runner`` is the active
    ``web.AppRunner``. ``url`` is the bound ``http://127.0.0.1:<port>`` base URL.
    Purpose: shared lifecycle helper for ``ArtifactEndpointServer`` and ``SharedArtifactEndpointHost``.
    """

    def __init__(self, label: str, thread_name: str) -> None:
        self.label = label
        self.thread_name = thread_name
        self.connections = ProviderConnections()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.loop_thread: threading.Thread | None = None
        self.runner: web.AppRunner | None = None
        self.url = ""

    def start(self, app: web.Application) -> None:
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop_ready.set()
            loop.run_forever()

        loop_thread = threading.Thread(target=run_loop, name=self.thread_name, daemon=True)
        loop_thread.start()
        loop_ready.wait()
        self.loop = loop
        self.loop_thread = loop_thread

        async def setup() -> str:
            await self.connections.open()
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            self.runner = runner
            host, port = runner.addresses[0][:2]
            return f"http://{host}:{port}"

        try:
            self.url = asyncio.run_coroutine_threadsafe(setup(), loop).result(timeout=LOOP_STEP_TIMEOUT_SECONDS)
        except BaseException:
            self.stop(())
            raise

    def stop(self, registrations: tuple[EndpointRegistration, ...]) -> None:
        loop = self.loop
        thread = self.loop_thread
        if loop is not None and not loop.is_closed():
            if registrations:
                try:
                    asyncio.run_coroutine_threadsafe(
                        self.cancel_all(registrations),
                        loop,
                    ).result(timeout=LOOP_STEP_TIMEOUT_SECONDS)
                except (RuntimeError, concurrent.futures.TimeoutError):
                    logger.warning("timed out draining artifact endpoint tasks for %s", self.label)
                    for entry in registrations:
                        loop.call_soon_threadsafe(entry.signal_abort)
                    with suppress(RuntimeError, concurrent.futures.TimeoutError):
                        asyncio.run_coroutine_threadsafe(asyncio.sleep(0.05), loop).result(
                            timeout=LOOP_STEP_TIMEOUT_SECONDS
                        )
            runner = self.runner
            self.runner = None
            if runner is not None:
                try:
                    asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(timeout=LOOP_STEP_TIMEOUT_SECONDS)
                except (RuntimeError, concurrent.futures.TimeoutError):
                    logger.warning("timed out stopping aiohttp runner for %s", self.label)
            try:
                asyncio.run_coroutine_threadsafe(loop.shutdown_asyncgens(), loop).result(
                    timeout=LOOP_STEP_TIMEOUT_SECONDS
                )
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning("timed out shutting down async generators for %s", self.label)
            try:
                asyncio.run_coroutine_threadsafe(self.connections.close(), loop).result(
                    timeout=LOOP_STEP_TIMEOUT_SECONDS
                )
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning("timed out closing artifact endpoint connections for %s", self.label)
        self.loop = None
        self.loop_thread = None
        self.url = ""
        if loop is None:
            return
        if not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=LOOP_STEP_TIMEOUT_SECONDS)
        if not loop.is_closed() and (thread is None or not thread.is_alive()):
            loop.close()

    @staticmethod
    async def cancel_all(registrations: tuple[EndpointRegistration, ...]) -> None:
        await asyncio.gather(*(entry.cancel_inflight_tasks() for entry in registrations), return_exceptions=True)


class ArtifactEndpointServer:
    """Loopback aiohttp server, event loop, connection pool, and stream relay for one ``ArtifactCallResponder``.

    Values: ``responder`` handles each validated model call. ``runtime`` owns the background loop, aiohttp runner,
    and ``ProviderConnections``. ``loop``, ``loop_thread``, ``connections``, and ``url`` mirror ``runtime`` for
    callers and tests.
    Purpose: ``ArtifactEndpoint.server`` for standalone endpoints serving ``/v1/...``.
    """

    def __init__(self, responder: ArtifactCallResponder) -> None:
        self.responder = responder
        self.registration = EndpointRegistration(responder)
        self.runtime = LoopbackAiohttpRuntime(
            responder.sampled_artifact.artifact_id,
            "reef-artifact-endpoint-loop",
        )

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        return self.runtime.loop

    @property
    def loop_thread(self) -> threading.Thread | None:
        return self.runtime.loop_thread

    @property
    def connections(self) -> ProviderConnections:
        return self.runtime.connections

    @property
    def url(self) -> str:
        return self.runtime.url

    def start(self) -> None:
        """Start the event loop, open ``connections``, and bind the aiohttp loopback server."""
        self.responder.closed.clear()
        # A timed-out drain may leave tasks whose done callbacks cannot run on the closed loop.
        # Keep each handler and its drain on the same registration for the lifetime of this loop.
        registration = self.registration = EndpointRegistration(self.responder)
        app = web.Application(client_max_size=REQUEST_BODY_MAX_BYTES)

        async def handle(request: web.Request) -> web.StreamResponse:
            return await registration.handle_http_request(request, request.path, self.runtime.connections)

        app.router.add_post("/{tail:.*}", handle)
        self.runtime.start(app)

    def close(self) -> None:
        """Mark closed, cancel active calls immediately, stop aiohttp, and close ``connections`` and ``loop``."""
        with self.registration.inflight_lock:
            self.responder.closed.set()
        self.runtime.stop((self.registration,))


class SharedArtifactEndpointHost:
    """Multiplex many evaluation rollouts over one aiohttp loopback server and ``ProviderConnections``.

    Values: ``runtime`` owns the shared event loop, HTTP listener, and outbound provider pool. ``lock`` guards
    ``registrations``, which maps each active rollout's ``endpoint_id`` to its ``EndpointRegistration``.
    Purpose: ``LocalCandidateEndpoints`` opens one shared host per worker instead of one server and TCP pool per
    rollout.
    """

    def __init__(self) -> None:
        self.runtime = LoopbackAiohttpRuntime("shared-eval-host", "reef-artifact-shared-loop")
        self.lock = threading.Lock()
        self.registrations: dict[str, EndpointRegistration] = {}

    @property
    def url(self) -> str:
        return self.runtime.url

    @property
    def connections(self) -> ProviderConnections:
        return self.runtime.connections

    def start(self) -> None:
        """Start the shared aiohttp loopback listener and provider connection pool."""
        with self.lock:
            if self.runtime.loop is not None:
                return
            app = web.Application(client_max_size=REQUEST_BODY_MAX_BYTES)

            async def handle(request: web.Request) -> web.StreamResponse:
                endpoint_id = request.match_info["endpoint_id"]
                with self.lock:
                    registration = self.registrations.get(endpoint_id)
                if registration is None:
                    return json_error_response(404, f"no rollout endpoint {endpoint_id!r}")
                tail = request.match_info["tail"]
                route = f"/{tail}"
                return await registration.handle_http_request(request, route, self.runtime.connections)

            app.router.add_post("/rollouts/{endpoint_id}/{tail:.*}", handle)
            self.runtime.start(app)

    def register(self, responder: ArtifactCallResponder) -> tuple[str, str]:
        """Register ``responder`` under a unique URL prefix and return ``(endpoint_id, base_url)``."""
        return self.register_entry(EndpointRegistration(responder))

    def register_entry(self, registration: EndpointRegistration) -> tuple[str, str]:
        """Register a rollout whose owner needs to observe its calls after unregister."""
        registration.responder.closed.clear()
        endpoint_id = uuid.uuid4().hex
        with self.lock:
            if self.runtime.loop is None:
                raise RuntimeError("shared artifact endpoint host is not running")
            self.registrations[endpoint_id] = registration
            base_url = f"{self.runtime.url}/rollouts/{endpoint_id}"
        return endpoint_id, base_url

    def unregister(self, endpoint_id: str) -> None:
        """Remove ``endpoint_id`` and cancel only its in-flight requests without affecting sibling rollouts."""
        with self.lock:
            registration = self.registrations.pop(endpoint_id, None)
            loop = self.runtime.loop
        if registration is None:
            return
        with registration.inflight_lock:
            registration.responder.closed.set()
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(
                    registration.cancel_inflight_tasks(),
                    loop,
                ).result(timeout=LOOP_STEP_TIMEOUT_SECONDS)
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning(
                    "timed out draining artifact endpoint tasks for %s",
                    registration.responder.sampled_artifact.artifact_id,
                )
                # The waiting handlers of this rollout alone answer 503; sibling rollouts keep running.
                loop.call_soon_threadsafe(registration.signal_abort)

    def close(self) -> None:
        """Cancel every active rollout registration and tear down the shared server and connection pool."""
        with self.lock:
            registrations = tuple(self.registrations.values())
            self.registrations.clear()
        for entry in registrations:
            with entry.inflight_lock:
                entry.responder.closed.set()
        self.runtime.stop(registrations)


__all__ = [
    "CLOSED_ERROR",
    "REFUSAL_STATUSES",
    "ArtifactCallResponder",
    "ArtifactEndpointServer",
    "OpenedStream",
    "SharedArtifactEndpointHost",
]
