"""The remote inference component: this host's engines, their control operations and inference requests over HTTP."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from functools import partial
from pathlib import Path
from uuid import uuid4

import orjson
from aiohttp import ClientError, ClientResponse, ClientSession, ClientTimeout, TCPConnector, web

from reef.core.cancellation import run_to_end, wait_ended
from reef.core.http import remote
from reef.core.http.remote import ENGINE_GROUPS_PATH
from reef.core.http.wire import SERVED_MODEL_HEADER
from reef.inference.http import HOP_BY_HOP_HEADERS
from reef.inference.remote.config import require_no_external_kv_cache
from reef.inference.remote.engine_group import EngineGroup
from reef.inference.remote.pins import (
    StreamCompletionVerifier,
    generation_stopped,
    is_single_generation,
    sglang_ended_generation,
)
from reef.inference.remote.server_control import EngineControl, authorize, control_call
from reef.inference.remote.server_weights import RemoteInferenceWeights

logger = logging.getLogger(__name__)

#: Request headers that describe the connection to this component, not the request to the engines.
FORWARD_EXCLUDED_HEADERS = HOP_BY_HOP_HEADERS | {"host", "authorization"}
#: Largest inference request body; weight uploads stream and are not bound by it.
MAX_REQUEST_BYTES = 64 * 1024 * 1024


def with_request_id(body: bytes, payload: Mapping[str, object], field: str, request_id: str) -> bytes:
    """The JSON object ``body``, which holds ``payload``, with ``request_id`` as its only ``field``.

    Every other byte of the client stays, so a number of any size reaches the engine as it came, and the prompt is not
    encoded again. Only a body with a ``field`` of its own is: a duplicate name is an error for SGLang's router.
    """
    if field in payload:
        return json.dumps({**json.loads(body), field: request_id}).encode()
    separator = b", " if payload else b""
    return body.rstrip()[:-1] + separator + orjson.dumps({field: request_id})[1:]


class PinnedGeneration:
    """One native request and the matching engine abort. A peer cannot select another request's ID.

    Values: the client sent ``payload`` as the bytes ``body``. The engine-specific ID in the attribute ``body`` also
    determines ``abort_body`` and ``abort_path``. ``single`` is whether SGLang runs the request as one generation.
    Purpose: a write failure and a cancelled handler may observe the same disconnect. One task retries
    the abort until the relay ends. An acknowledgement alone cannot establish that the engine has stopped.
    """

    def __init__(self, engine: str, payload: Mapping[str, object], body: bytes) -> None:
        request_id = uuid4().hex
        self.engine = engine
        self.single = is_single_generation(payload)
        self.abort_body: dict[str, object]
        if engine == "sglang":
            self.body = with_request_id(body, payload, "rid", request_id)
            self.abort_path = "/abort_request"
            self.abort_body = {"rid": request_id, "abort_all": False}
        else:
            self.body = with_request_id(body, payload, "request_id", request_id)
            self.abort_path = "/inference/v1/abort_requests"
            self.abort_body = {"request_ids": ["generate-tokens-" + request_id]}
        self.abort_task: asyncio.Task[None] | None = None
        self.ended = False

    @property
    def disconnected(self) -> bool:
        return self.abort_task is not None

    def disconnect(self, session: ClientSession, upstream_url: str) -> None:
        if not self.ended and self.abort_task is None:
            self.abort_task = asyncio.create_task(self.abort_until_finished(session, upstream_url))

    async def abort_targets(self, session: ClientSession, upstream_url: str) -> set[str]:
        if self.engine != "sglang":
            return {upstream_url}
        # SGLang's router forwards /generate but only its workers implement /abort_request.
        async with session.get(
            upstream_url + "/workers", headers={"Accept-Encoding": "identity"}, allow_redirects=False
        ) as response:
            if response.status == 404:
                # A standalone engine has no worker registry.
                return {upstream_url}
            response.raise_for_status()
            listing = await response.json()
        workers = listing.get("workers") if isinstance(listing, dict) else None
        if not isinstance(workers, list):
            raise ValueError("invalid SGLang worker list")
        urls = {
            worker["url"].rstrip("/")
            for worker in workers
            if isinstance(worker, dict) and isinstance(worker.get("url"), str) and worker["url"]
        }
        if not urls:
            raise ValueError("no registered SGLang workers")
        return urls

    async def abort_until_finished(self, session: ClientSession, upstream_url: str) -> None:
        async def abort(url: str) -> None:
            async with session.post(url + self.abort_path, json=self.abort_body, allow_redirects=False) as response:
                response.raise_for_status()

        # An engine can accept an abort for an unknown ID before it registers the generation.
        delay = 0.1
        warned = False
        while not self.ended:
            try:
                async with asyncio.timeout(2):
                    targets = await self.abort_targets(session, upstream_url)
                    results = await asyncio.gather(*(abort(url) for url in targets), return_exceptions=True)
                    for result in results:
                        if isinstance(result, BaseException):
                            raise result
            except (ClientError, TimeoutError, RuntimeError, ValueError) as exc:
                if not warned:
                    logger.warning("Engine request abort failed. Retrying until native completion: %s", exc)
                    warned = True
            await asyncio.sleep(delay)
            delay = min(2.0, delay * 2)

    async def finish(self) -> None:
        self.ended = True
        if self.abort_task is not None:
            self.abort_task.cancel()
            await wait_ended(self.abort_task)
            if not self.abort_task.cancelled() and (error := self.abort_task.exception()) is not None:
                logger.warning("Could not abort the disconnected generation", exc_info=error)


def forwarded_response(upstream: ClientResponse) -> web.StreamResponse:
    """A response with the status and the end-to-end headers of ``upstream``."""
    headers = {name: value for name, value in upstream.headers.items() if name.lower() not in HOP_BY_HOP_HEADERS}
    return web.StreamResponse(status=upstream.status, headers=headers)


def abort_started_response(request: web.Request, response: web.StreamResponse | None) -> None:
    """Cut the client's connection when ``response`` started. A second HTTP response or a clean EOF would turn an
    upstream failure into apparent success."""
    if response is not None and response.prepared and request.transport is not None:
        request.transport.abort()


async def relay_response(
    request: web.Request, session: ClientSession, url: str, headers: Mapping[str, str], body: bytes
) -> web.StreamResponse:
    """Send ``request`` to ``url`` and stream the answer to the client."""
    response: web.StreamResponse | None = None
    try:
        async with session.request(request.method, url, headers=headers, data=body) as upstream:
            response = forwarded_response(upstream)
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
        return response
    except BaseException:
        abort_started_response(request, response)
        raise


async def relay_generation(
    request: web.Request,
    session: ClientSession,
    upstream_url: str,
    path_qs: str,
    headers: Mapping[str, str],
    generation: PinnedGeneration,
) -> web.StreamResponse:
    """Stream the answer of a pinned ``generation`` to the client, and read it to its end also after the client left.
    Raise ``ValueError`` when the answer does not show that the engine stopped generating."""
    if generation.disconnected:
        return web.StreamResponse()
    response: web.StreamResponse | None = None
    captured: bytearray | None = None
    verifier: StreamCompletionVerifier | None = None
    try:
        async with session.request(
            request.method, upstream_url + path_qs, headers=headers, data=generation.body
        ) as upstream:
            response = forwarded_response(upstream)
            if upstream.status < 400:
                if "text/event-stream" in upstream.headers.get("Content-Type", ""):
                    verifier = StreamCompletionVerifier(generation.engine)
                else:
                    captured = bytearray()
            elif upstream.status >= 500:
                captured = bytearray()
            if not generation.disconnected:
                try:
                    await response.prepare(request)
                except ConnectionResetError:
                    generation.disconnect(session, upstream_url)
            async for chunk in upstream.content.iter_any():
                if verifier is not None:
                    verifier.feed(chunk)
                elif captured is not None:
                    captured.extend(chunk)
                if not generation.disconnected:
                    try:
                        await response.write(chunk)
                    except ConnectionResetError:
                        generation.disconnect(session, upstream_url)
            if upstream.status >= 500:
                if generation.engine != "sglang" or not sglang_ended_generation(
                    upstream.status, bytes(captured or b""), single=generation.single
                ):
                    raise ValueError("the upstream failed without establishing whether generation stopped")
                stopped = True
            elif verifier is not None:
                stopped = verifier.finish()
            else:
                stopped = captured is None or generation_stopped(bytes(captured), generation.engine)
            if not stopped:
                raise ValueError("the upstream ended without a verified native generation")
            if not generation.disconnected:
                # Completion was verified above; losing the client now cannot invalidate the weights.
                with suppress(ConnectionResetError):
                    await response.write_eof()
        return response
    except BaseException:
        abort_started_response(request, response)
        raise


class RemoteInferenceServer:
    """Serve this host's engine groups to one Reef control plane over HTTP.

    Values: ``control.token`` and ``inference_token`` are different non-empty
    strings; ``engine`` is the non-empty name of the one inference backend this
    component may start, fixed when the component starts; ``weights.work_dir`` holds
    the uploaded weight files. ``num_gpus`` is None, which leaves the GPUs of the engine groups to Ray, or the
    positive number of GPUs that all engine groups hold together. ``control.groups`` maps each group name that a control
    route named to its ``EngineGroup``. ``weights.shared_filesystem`` is True
    when the component sees the control plane's files at the same paths: then
    a full-weight or adapter load may name a directory instead of uploading it.
    ``control.owner_sequence`` is the greatest positive serving-owner sequence accepted by this process, initially zero.
    Older owners cannot mutate any engines; the mark survives engine restarts but not a component restart.
    ``session`` forwards requests of groups without pinning. ``pinned_session`` forwards every admitted pinned
    request, on connections that close after
    their response (``force_close``), so no upstream connection outlives its request's pin; ``forward`` keeps reading
    an admitted upstream response after its client disconnects. Both sessions are None before HTTP startup, created by
    ``open_session``, and closed when the component shuts down.

    The routes of a group are under its URL, ``ENGINE_GROUPS_PATH/<group>`` (``engine_group_url``). Routes under
    ``CONTROL_PATH`` of a group or of the component need ``Authorization: Bearer <control.token>``;
    every other path of a group is forwarded to the group's engines and needs the inference token.
    A group's ``PUT engines`` starts ``engine`` with the input that the control plane
    sends, replacing the group's running engines, and refuses any other backend name. It answers 409 when
    ``num_gpus`` is set and the other groups leave fewer GPUs free than the start asks for. The group's
    other control routes call its engines' ``InferenceBackend``, one at a time.
    ``PUT weights`` loads an uploaded tar, or, with ``weights.shared_filesystem``,
    the directory that its ``path`` query names, in place.
    ``instance_id`` names this process: ``PUT engines``, a group's ``GET health`` and the component's
    ``GET groups`` report it, so the control plane sees a restarted component, which runs no
    engines. ``weights`` holds the version, receiver operation, weight-load, and adapter-unload handlers.
    ``GET health`` reports whether the group's engines run and never waits behind
    a control call: it observes their failures through ``InferenceService.poll``. The component's ``GET groups``
    reports each group's GPUs and whether its engines run, and the GPUs that are free.
    Uploaded full weight files are removed after the load, and an adapter's files when it is unloaded or
    replaced. A directory that a ``path`` names belongs to the control plane, so it stays.
    """

    def __init__(
        self,
        *,
        engine: str,
        control_token: str,
        inference_token: str,
        work_dir: Path,
        num_gpus: int | None = None,
        shared_filesystem: bool = False,
    ) -> None:
        if not engine:
            raise ValueError("the remote inference component needs the engine backend it may start")
        if not isinstance(inference_token, str) or not inference_token or control_token == inference_token:
            raise ValueError("the remote inference component needs two different non-empty tokens")
        if num_gpus is not None and (isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus <= 0):
            raise ValueError("the GPU count of a remote inference component must be a positive int")
        self.engine = engine
        self.control = EngineControl(control_token)
        self.inference_token = inference_token
        self.num_gpus = num_gpus
        self.session: ClientSession | None = None
        self.pinned_session: ClientSession | None = None
        self.instance_id = uuid4().hex
        self.weights = RemoteInferenceWeights(self.control, work_dir, shared_filesystem)

    def free_gpus(self, group: EngineGroup) -> int | None:
        """The GPUs that the groups other than ``group`` leave free, or None when ``num_gpus`` is None."""
        if self.num_gpus is None:
            return None
        return self.num_gpus - sum(other.reserved_gpus for other in self.control.groups.values() if other is not group)

    def application(self) -> web.Application:
        app = web.Application(client_max_size=MAX_REQUEST_BYTES, middlewares=[self.report_errors])
        groups = remote.COMPONENT_GROUPS
        app.router.add_route(groups.method, groups.path, self.list_groups)
        handlers = {
            remote.START: self.start_engines,
            remote.STOP: self.stop_engines,
            remote.HEALTH: self.health,
            remote.LOAD_IDS: self.runtime_load_ids,
            remote.INITIALIZE: self.weights.initialize_version,
            remote.RECEIVER: self.weights.receiver_operation,
            remote.WEIGHTS: self.weights.load_weights,
            remote.UNLOAD: self.weights.unload_adapter,
        }
        for operation, endpoint in remote.GROUP_ROUTES.items():
            app.router.add_route(endpoint.method, endpoint.path, handlers[operation])
        app.router.add_route("*", remote.GROUP_ROOT + "/{path:.*}", self.forward)
        app.on_startup.append(self.open_session)
        app.on_cleanup.append(self.close_application)
        return app

    # -- Lifecycle

    async def open_session(self, app: web.Application) -> None:
        self.weights.work_dir.mkdir(parents=True, exist_ok=True)
        # No limit on connections: the engines queue the requests that they cannot run yet. aiohttp's default of 100
        # connections for a session would hold the next request here, where no engine sees it and its timeout runs.
        self.session = ClientSession(
            timeout=ClientTimeout(total=None), connector=TCPConnector(limit=0), auto_decompress=False
        )
        self.pinned_session = ClientSession(
            timeout=ClientTimeout(total=None), connector=TCPConnector(limit=0, force_close=True), auto_decompress=False
        )

    async def close_application(self, app: web.Application) -> None:
        for group in self.control.groups.values():
            await group.pins.interrupt()
            async with group.lock:
                await control_call(group, group.stop_stack)
                group.settle_reserved_gpus()
        if self.session is not None:
            await self.session.close()
        if self.pinned_session is not None:
            await self.pinned_session.close()

    # -- Control routes

    @web.middleware
    async def report_errors(
        self, request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        try:
            return await handler(request)
        except web.HTTPException:
            raise
        except Exception as exc:
            logger.exception("remote inference request %s %s failed", request.method, request.path)
            if request.transport is None or request.transport.is_closing():
                raise
            return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    async def list_groups(self, request: web.Request) -> web.StreamResponse:
        """Report this process, its GPU count, the GPUs that are free, and each group's GPUs and engines."""
        authorize(request, self.control.token)
        self.control.check_owner(request, None)
        reserved = sum(group.reserved_gpus for group in self.control.groups.values())
        return web.json_response(
            {
                "instance": self.instance_id,
                "num_gpus": self.num_gpus,
                "free_gpus": None if self.num_gpus is None else self.num_gpus - reserved,
                "groups": [
                    {"name": group.name, "num_gpus": group.reserved_gpus, "engines": group.backend is not None}
                    for group in sorted(self.control.groups.values(), key=lambda group: group.name)
                ],
            }
        )

    async def start_engines(self, request: web.Request) -> web.StreamResponse:
        group = self.control.authorized_group(request)
        body = await request.json()
        try:
            start = remote.EngineStart.from_json(body, engine=self.engine, pinned=group.pins.enabled)
        except remote.PinningConflictError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        backend_name, config, num_gpus = start.backend, start.config, start.num_gpus
        pinning = start.request_pinning
        if pinning:
            # Every pause follows a fresh start or a completed drain, so a retracting pause finds no request to
            # retract: it only clears the engine's own prefix cache, and its failure quarantines the engines. The
            # native configuration decides whether that cache is safe, and no pause clears KV outside the engines.
            try:
                require_no_external_kv_cache(backend_name, config)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
        self.control.check_owner(request, group, required=pinning)
        async with self.control.lock(request, group):
            if group.pins.enabled and not pinning:
                # A pinned start can finish while this request waits for the lock.
                raise web.HTTPConflict(text="restart the component before disabling request pinning")
            free = self.free_gpus(group)
            if free is not None and num_gpus > free:
                raise web.HTTPConflict(
                    text=(
                        f"engine group {group.name!r} cannot start: it needs {num_gpus} GPU(s), and {free} of "
                        f"this component's {self.num_gpus} GPU(s) are free"
                    )
                )
            # No await since the check: no other start can take these GPUs first.
            group.reserved_gpus = num_gpus
            try:
                await group.pins.interrupt()
                self.control.check_owner(request, group, required=pinning)
                if pinning:
                    # Only a pinned start checked these values. Pinning stays on until the component restarts.
                    group.pins.enabled = True
                    group.pins.layout = start.weight_layout
                    group.pins.drain_timeout_s = start.drain_timeout_s
                    # SGLang keys its prefix cache by adapter, and its load and unload leave the other adapters alone.
                    group.pins.changes_adapters_while_serving = (
                        start.weight_layout == "adapter" and backend_name == "sglang"
                    )
                try:
                    await control_call(group, partial(group.start_stack, backend_name, config, num_gpus))
                    self.control.check_owner(request, group)
                    group.pins.reset()
                except BaseException:
                    group.pins.quarantine()
                    raise
            except BaseException:
                group.settle_reserved_gpus()
                raise
        return web.json_response(
            {
                "ok": True,
                "instance": self.instance_id,
                "request_pinning": pinning,
                "adapter_loads_while_serving": pinning and group.pins.changes_adapters_while_serving,
            }
        )

    async def stop_engines(self, request: web.Request) -> web.StreamResponse:
        group = self.control.authorized_group(request)
        async with self.control.lock(request, group):
            await group.pins.interrupt()
            self.control.check_owner(request, group)
            try:
                await control_call(group, group.stop_stack)
                self.control.check_owner(request, group)
                group.pins.reset()
            except BaseException:
                group.pins.quarantine()
                raise
            finally:
                group.settle_reserved_gpus()
        return web.json_response({"ok": True})

    async def health(self, request: web.Request) -> web.StreamResponse:
        """Report this process and whether the group's engines run; raise for failed engines, not for busy ones."""
        group = self.control.authorized_group(request)
        service = group.service
        engines_healthy = True
        if service is not None:
            try:
                await asyncio.to_thread(service.poll)
            except Exception:
                if not group.pins.enabled:
                    raise
                engines_healthy = False
                group.pins.quarantine()
        return web.json_response(
            remote.health_report(
                self.instance_id,
                engines=group.backend is not None,
                pinned=group.pins.enabled,
                uncertain=group.pins.uncertain,
                engines_healthy=engines_healthy,
            )
        )

    async def runtime_load_ids(self, request: web.Request) -> web.StreamResponse:
        group = self.control.authorized_group(request)
        async with self.control.lock(request, group):
            versions = await control_call(group, group.running_backend().runtime_load_ids, mutates=False)
        return web.json_response({"runtime_load_ids": [str(version) for version in versions]})

    # -- Inference requests

    def pinned_payload(self, method: str, path_qs: str, body: bytes) -> Mapping[str, object]:
        """The JSON object of a generation request to pinned engines, which serve no other route."""
        path = "/generate" if self.engine == "sglang" else "/inference/v1/generate"
        if method != "POST" or path_qs != path:
            raise web.HTTPNotFound(text="not a pinned generation route")
        try:
            payload = orjson.loads(body)
        except ValueError as exc:
            raise web.HTTPBadRequest(text="generation needs a JSON object") from exc
        if not isinstance(payload, Mapping):
            raise web.HTTPBadRequest(text="generation needs a JSON object")
        return payload

    async def forward(self, request: web.Request) -> web.StreamResponse:
        """Forward an inference request to the engines of the group that its path names, under the rest of the path."""
        authorize(request, self.inference_token)
        group = self.control.groups.get(request.match_info["group"])
        if group is None:
            raise web.HTTPServiceUnavailable(text="no engines are running")
        pins = group.pins
        # The group name has no character that a URL escapes, so the raw path starts with the group's own path.
        path_qs = request.rel_url.raw_path_qs[len(f"{ENGINE_GROUPS_PATH}/{group.name}") :]
        body = await request.read()
        pin = None
        if pins.enabled:
            payload = self.pinned_payload(request.method, path_qs, body)
            generation = PinnedGeneration(self.engine, payload, body)
            pin = pins.admit(request.headers.get(SERVED_MODEL_HEADER, ""), payload)
        upstream_url = group.inference_url
        session = self.pinned_session if pin is not None else self.session
        if upstream_url is None or session is None:
            if pin is not None:
                pins.release(pin)
            raise web.HTTPServiceUnavailable(text="no engines are running")
        headers = {
            name: value for name, value in request.headers.items() if name.lower() not in FORWARD_EXCLUDED_HEADERS
        }
        if pin is None:
            return await relay_response(request, session, upstream_url + path_qs, headers, body)

        # vLLM gives the X-Request-ID header precedence over its body. Use only the ID that we generated.
        headers = {
            name: value
            for name, value in headers.items()
            if name.lower() not in {"x-request-id", "content-encoding", "accept-encoding"}
        }
        headers["Accept-Encoding"] = "identity"
        relay_pin = pin

        async def relay_pinned() -> web.StreamResponse:
            try:
                return await relay_generation(request, session, upstream_url, path_qs, headers, generation)
            except BaseException:
                pins.quarantine()
                raise
            finally:
                try:
                    await generation.finish()
                finally:
                    pins.release(relay_pin)

        relay_task = asyncio.create_task(relay_pinned())
        relay_pin = pins.transfer(relay_pin, relay_task)
        relay_task.add_done_callback(pins.release)

        def disconnect_running() -> None:
            if not relay_task.done():
                generation.disconnect(session, upstream_url)

        return await run_to_end(relay_task, on_cancel=disconnect_running)
