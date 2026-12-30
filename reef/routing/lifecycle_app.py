"""HTTP applications, middleware, and socket server for managed routing lifecycle.

Split out from ``reef.routing.lifecycle`` with zero back-references.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import secrets
import signal
import socket
import stat
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import cast

from aiohttp import web
from aiohttp.typedefs import Middleware

from reef.core.http.payload import UPLOAD_ACCEPTANCE
from reef.routing.lifecycle import (
    ADMITTED_ROUTING,
    CHECK_DEADLINE_PASSED,
    INFERENCE_FINALIZATION,
    OPEN_DEADLINE_PASSED,
    RequestAcceptance,
)
from reef.routing.managed.reef_lifecycle_client import CANDIDATE_CHECK_PATH
from reef.routing.manifest import RoutingRequestError

logger = logging.getLogger(__name__)
RESPONSE_STARTED = web.RequestKey("reef_lifecycle_response_started", bool)
#: The reply to a candidate this child would not publish; the reason goes only to the child's log.
CANDIDATE_REJECTED = "routing candidate rejected"
#: The most characters of a refused candidate's reason that the child logs.
CANDIDATE_REASON_LIMIT = 300
# Managed apps register a RequestAcceptance under the shared upload key, retaining its richer lifecycle type.
REQUEST_ACCEPTANCE = cast(web.AppKey[RequestAcceptance], UPLOAD_ACCEPTANCE)


def create_acceptance_middleware(acceptance: RequestAcceptance) -> Middleware:
    @web.middleware
    async def manage_request(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        mutation = request.method in {"POST", "PUT", "PATCH", "DELETE"}
        resource = request.match_info.route.resource
        inference = (
            request.method == "POST"
            and resource is not None
            and (resource.canonical.startswith("/v1/") or resource.canonical.endswith("/evaluation/v1/{route}"))
        )
        if mutation and acceptance.stopping:
            raise web.HTTPServiceUnavailable(text="routing deployment is stopping")
        if not inference:
            return await handler(request)
        # Admission and the routing policy are fixed together, before any body byte is awaited: the upload
        # counts toward the drain, and a policy published meanwhile cannot change what this request uses.
        # The body itself is read once, with its deadline, by the route (``reef/core/http/payload.py``).
        routing = None if acceptance.publisher is None else acceptance.publisher.current()
        task = acceptance.register(
            selects_route=routing is not None and resource is not None and resource.canonical == "/v1/chat/completions"
        )
        if routing is not None:
            request[ADMITTED_ROUTING] = routing
        scope = INFERENCE_FINALIZATION.set(True)
        try:
            try:
                response = await handler(request)
            except web.HTTPException as exc:
                if request.get(RESPONSE_STARTED, False):
                    # A failure mapped to a status after the stream's headers cannot become a second response.
                    if request.transport is not None:
                        request.transport.close()
                    raise
                response = web.Response(status=exc.status, reason=exc.reason, body=exc.body, headers=exc.headers)
                response.cookies.update(exc.cookies)
            except Exception:
                logger.exception("managed inference handler failed")
                if request.get(RESPONSE_STARTED, False):
                    # A stream with sent headers cannot be replaced by a 500.
                    if request.transport is not None:
                        request.transport.close()
                    raise
                response = web.Response(status=500, text="500: Internal Server Error")
            # Returning a buffered Response from a handler is not the HTTP EOF.
            # Do the normal aiohttp send here while the root lease is still held.
            await response.prepare(request)
            await response.write_eof()
            return response
        except (asyncio.CancelledError, ConnectionError):
            if request.transport is not None:
                request.transport.close()
            raise
        finally:
            acceptance.finish(task)
            INFERENCE_FINALIZATION.reset(scope)

    return manage_request


def register_admission(app: web.Application, acceptance: RequestAcceptance) -> None:
    """Attach managed admission to the public application; it has no lifecycle route."""

    async def response_started(request: web.Request, response: web.StreamResponse) -> None:
        request[RESPONSE_STARTED] = True

    app[REQUEST_ACCEPTANCE] = acceptance
    app.on_response_prepare.append(response_started)


def create_control_app(acceptance: RequestAcceptance) -> web.Application:
    """The private lifecycle application; ``serve_managed`` serves it only on the control socket.

    Only the control token opens it, and it has no other routes. Commands are
    serialized: an ``open`` of a routed deployment first checks every provider
    and previews every Scenario under the published runtime, and no other
    command can run until it finishes. That check stops at the open's
    deadline, and an open whose deadline has passed never opens admission.

    ``POST CANDIDATE_CHECK_PATH`` checks the providers of a candidate manifest
    with this child's credentials before the owner changes anything. It is
    not a command: it has no revision, takes no command lock, publishes
    nothing and keeps nothing, so a close or stop never waits for it.
    """
    control_digest = hashlib.sha256(acceptance.settings.control_token.encode("utf-8")).digest()
    commands = asyncio.Lock()

    async def read_body(request: web.Request) -> dict[str, object]:
        try:
            body = await asyncio.wait_for(request.json(), acceptance.settings.body_timeout_seconds)
        except TimeoutError as exc:
            raise web.HTTPRequestTimeout(text="lifecycle body deadline exceeded") from exc
        except ValueError as exc:
            raise web.HTTPBadRequest(text="request body must be a JSON object") from exc
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="request body must be an object")
        return body

    @web.middleware
    async def authenticate(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        scheme, separator, credential = request.headers.get("Authorization", "").partition(" ")
        presented = hashlib.sha256(credential.encode("utf-8")).digest()
        if not separator or scheme.lower() != "bearer" or not secrets.compare_digest(presented, control_digest):
            raise web.HTTPUnauthorized(text="invalid lifecycle control token")
        return await handler(request)

    async def status(request: web.Request) -> web.Response:
        return web.json_response(acceptance.status())

    async def control(request: web.Request) -> web.Response:
        body = await read_body(request)
        async with commands:
            if acceptance.publisher is not None and (deadline := acceptance.readiness_deadline(body)) is not None:
                if not acceptance.settings.router_config_hash:
                    raise web.HTTPConflict(text="routing has no verified router runtime; publish one before opening")
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise web.HTTPServiceUnavailable(text=OPEN_DEADLINE_PASSED)
                try:
                    # A blocked event loop can run this timer late; control() checks the clock again.
                    async with asyncio.timeout(remaining_seconds):
                        await acceptance.publisher.check_ready()
                except TimeoutError as exc:
                    raise web.HTTPServiceUnavailable(text=OPEN_DEADLINE_PASSED) from exc
                except RoutingRequestError as exc:
                    raise web.HTTPServiceUnavailable(text=f"routing readiness failed: {exc.code}") from exc
            return web.json_response(acceptance.control(body))

    async def check_candidate(request: web.Request) -> web.Response:
        body = await read_body(request)
        manifest_path, snapshot_version, expected, deadline = acceptance.validated_candidate_check(body)
        publisher = acceptance.publisher
        if publisher is None:
            raise web.HTTPConflict(text="this service has no routing publication")
        acceptance.require_candidate_check(expected, deadline)
        captured = publisher.current()
        try:
            candidate = publisher.candidate(manifest_path, snapshot_version, None)
        except (OSError, ValueError) as exc:
            # The reason can hold manifest paths and long manifest names: it stays in this child's log, bounded.
            logger.warning("routing candidate check refused the candidate: %s", str(exc)[:CANDIDATE_REASON_LIMIT])
            raise web.HTTPConflict(text=CANDIDATE_REJECTED) from exc
        try:
            # A blocked event loop can run this timer late; the deadline is checked again below.
            async with asyncio.timeout(deadline - time.monotonic()):
                await candidate.check_ready()
        except TimeoutError as exc:
            raise web.HTTPServiceUnavailable(text=CHECK_DEADLINE_PASSED) from exc
        except RoutingRequestError as exc:
            raise web.HTTPServiceUnavailable(text=f"routing candidate readiness failed: {exc.code}") from exc
        # A command may have published another policy, stopped the child or let the deadline pass meanwhile.
        if publisher.current() is not captured:
            raise web.HTTPConflict(text="the routing policy changed during the candidate check")
        acceptance.require_candidate_check(expected, deadline)
        return web.json_response({"snapshot_version": snapshot_version})

    app = web.Application(middlewares=[authenticate])
    app.router.add_get("/reef/lifecycle", status)
    app.router.add_post("/reef/lifecycle", control)
    app.router.add_post(CANDIDATE_CHECK_PATH, check_candidate)
    return app


async def serve_managed(
    public_app: web.Application,
    control_app: web.Application,
    *,
    host: str,
    port: int,
    control_socket: Path,
    shutdown_timeout_seconds: float,
    listener: socket.socket | None = None,
) -> None:
    """Serve the control socket first, then the public listener, until SIGTERM or SIGINT; stop in reverse.

    The public listener is ``listener`` when one is given, a listening socket already bound to ``host`` and
    ``port``; otherwise this call binds ``host`` and ``port``. The control application stays reachable while
    the public listener drains and shuts down. The public server cancels a request's handler when its client
    disconnects, so a selection in progress never dispatches a provider call for a client that is gone. Only
    the socket this call created is unlinked.
    """
    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stopped.set)
    directory = os.lstat(control_socket.parent)
    if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        raise ValueError("control socket directory must be a private directory owned by this user")
    control_runner = web.AppRunner(control_app)
    await control_runner.setup()
    identity: os.stat_result | None = None
    try:
        await web.UnixSite(control_runner, str(control_socket)).start()
        os.chmod(control_socket, 0o600)
        identity = os.lstat(control_socket)
        public_runner = web.AppRunner(public_app, handler_cancellation=True, shutdown_timeout=shutdown_timeout_seconds)
        await public_runner.setup()
        try:
            if listener is not None:
                await web.SockSite(public_runner, listener).start()
            else:
                await web.TCPSite(public_runner, host, port).start()
            await stopped.wait()
        finally:
            await public_runner.cleanup()
    finally:
        await control_runner.cleanup()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(signum)
        if identity is not None:
            with contextlib.suppress(FileNotFoundError):
                current = os.lstat(control_socket)
                if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
                    await asyncio.to_thread(control_socket.unlink)


def configure_owner_watch(app: web.Application, acceptance: RequestAcceptance, owner_fd: int) -> None:
    """Exit a managed HTTP child if the parent's inherited pipe closes.

    Abrupt owner loss cannot promise completed records. The final exit deadline
    also bounds a Python executor thread stuck in a cancelled request's write.
    """
    if owner_fd < 0:
        raise ValueError("owner pipe descriptor must be nonnegative")

    async def watch_owner(app: web.Application) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        lost = asyncio.Event()
        os.set_blocking(owner_fd, False)

        def owner_readable() -> None:
            try:
                data = os.read(owner_fd, 1)
            except BlockingIOError:
                return
            if not data:
                loop.remove_reader(owner_fd)
                lost.set()

        async def stop_when_lost() -> None:
            await lost.wait()
            acceptance.owner_lost()
            # SIGTERM takes aiohttp's normal path; hard exit bounds teardown if
            # record storage or dispatcher cleanup cannot finish after owner loss.
            deadline = threading.Timer(acceptance.settings.finalization_timeout_seconds, os._exit, args=(1,))
            deadline.daemon = True
            deadline.start()
            os.kill(os.getpid(), signal.SIGTERM)

        loop.add_reader(owner_fd, owner_readable)
        task = asyncio.create_task(stop_when_lost())
        try:
            yield
        finally:
            loop.remove_reader(owner_fd)
            os.close(owner_fd)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app.cleanup_ctx.append(watch_owner)
