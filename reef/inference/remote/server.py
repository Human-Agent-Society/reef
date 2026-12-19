"""The remote inference component: this host's engines, their control operations and inference requests over HTTP."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import shutil
import tarfile
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

from reef.core.http import remote
from reef.core.weight_layout import WeightFiles
from reef.inference.contracts import InferenceBackend
from reef.inference.deployment import InferenceResources, InferenceService, inference_service_for
from reef.inference.http import HOP_BY_HOP_HEADERS, SERVED_MODEL_HEADER
from reef.inference.remote.config import (
    ENGINE_GROUP_NAME,
    ENGINE_GROUPS_PATH,
    OWNER_SEQUENCE_HEADER,
    require_no_external_kv_cache,
)
from reef.inference.remote.pins import RequestPins, generation_stopped

logger = logging.getLogger(__name__)

#: Request headers that describe the connection to this component, not the request to the engines.
FORWARD_EXCLUDED_HEADERS = HOP_BY_HOP_HEADERS | {"host", "authorization"}
#: Largest inference request body; weight uploads stream and are not bound by it.
MAX_REQUEST_BYTES = 64 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
#: Longest wait, in seconds, of a pinned or owner-fenced control call for an earlier one.
CONTROL_WAIT_S = 30.0


class EngineGroup:
    """The engines of one engine group on a component, and the state that keeps each request on its weights.

    Values: ``name`` matches ``ENGINE_GROUP_NAME``. ``lock`` orders the group's control operations. ``pins``
    tracks the acknowledged bindings and the admitted requests of these engines; once a start turns pinning on, it
    stays on for the group until the component restarts. ``resources``, ``service``, ``backend`` and
    ``inference_url`` are all None (no engines run) or all set (one started engine stack). Each ``adapters``
    entry maps the name of an adapter that the engines loaded to the directory under the component's
    ``work_dir`` it was loaded from; the map is empty when no engines run. ``reserved_gpus`` is the number of the
    component's GPUs that the group holds: from the check of a start until that start fails, it is the start's
    GPU count; otherwise it is the GPU count of the running stack, or 0 when no engines run. Only the event loop
    writes it, so the check of a start and its reservation happen with no other check between them.

    Purpose: ``RemoteInferenceServer`` makes one the first time a control route names the group, and keeps it
    until the component stops. Its control routes call ``start_stack`` and ``stop_stack`` in a worker thread.
    """

    def __init__(self, name: str) -> None:
        if not ENGINE_GROUP_NAME.fullmatch(name):
            raise ValueError(f"engine group name {name!r} must match {ENGINE_GROUP_NAME.pattern}")
        self.name = name
        self.lock = asyncio.Lock()
        self.pins = RequestPins()
        self.resources: InferenceResources | None = None
        self.service: InferenceService | None = None
        self.backend: InferenceBackend | None = None
        self.inference_url: str | None = None
        self.adapters: dict[str, Path] = {}
        self.reserved_gpus = 0

    def running_backend(self) -> InferenceBackend:
        if self.backend is None:
            raise web.HTTPConflict(
                text=f"engine group {self.name!r} runs no engines; the control plane starts them with PUT engines"
            )
        return self.backend

    def settle_reserved_gpus(self) -> None:
        """Set ``reserved_gpus`` to the GPUs of the running stack, or 0, after an operation that ended."""
        self.reserved_gpus = 0 if self.resources is None else self.resources.num_gpus

    def start_stack(self, backend_name: str, config: Mapping[str, Any], num_gpus: int) -> None:
        self.stop_stack()
        resources = InferenceResources(num_gpus)
        service: InferenceService | None = None
        try:
            resources.start()
            service = inference_service_for(backend_name, config)
            connection = service.start(resources)
            service.check_health()
            backend = service.backend(connection)
            # The engines start paused; the control plane decides when they serve.
            backend.pause()
            inference_url = backend.inference_url().rstrip("/")
        except BaseException:
            if service is not None:
                with suppress(Exception):
                    service.close()
            with suppress(Exception):
                resources.close()
            raise
        self.resources, self.service, self.backend, self.inference_url = resources, service, backend, inference_url
        logger.info(
            "engine group %s started %s engines on %d GPUs; serving %s",
            self.name,
            backend_name,
            num_gpus,
            inference_url,
        )

    def stop_stack(self) -> None:
        service, resources = self.service, self.resources
        self.service = self.resources = self.backend = self.inference_url = None
        try:
            if service is not None:
                service.close()
        finally:
            if resources is not None:
                resources.close()
            for directory in self.adapters.values():
                shutil.rmtree(directory, ignore_errors=True)
            self.adapters.clear()


class RemoteInferenceServer:
    """Serve this host's engine groups to one Reef control plane over HTTP.

    Values: ``control_token`` and ``inference_token`` are different non-empty
    strings; ``engine`` is the non-empty name of the one inference backend this
    component may start, fixed when the component starts; ``work_dir`` holds
    the uploaded weight files. ``num_gpus`` is None, which leaves the GPUs of the engine groups to Ray, or the
    positive number of GPUs that all engine groups hold together. ``groups`` maps each group name that a control
    route named to its ``EngineGroup``. ``shared_filesystem`` is True
    when the component sees the control plane's files at the same paths: then
    a full-weight load may name a directory instead of uploading it.
    ``owner_sequence`` is the greatest positive serving-owner sequence accepted by this process, initially zero.
    Older owners cannot mutate any engines; the mark survives engine restarts but not a component restart.
    ``session`` forwards requests of groups without pinning. ``pinned_session`` forwards every admitted pinned
    request, on connections that close after
    their response (``force_close``), so no upstream connection outlives its request's pin; ``forward`` keeps reading
    an admitted upstream response after its client disconnects. Both sessions are None before HTTP startup, created by
    ``open_session``, and closed when the component shuts down.

    The routes of a group are under its URL, ``ENGINE_GROUPS_PATH/<group>`` (``engine_group_url``). Routes under
    ``CONTROL_PATH`` of a group or of the component need ``Authorization: Bearer <control_token>``;
    every other path of a group is forwarded to the group's engines and needs the inference token.
    A group's ``PUT engines`` starts ``engine`` with the input that the control plane
    sends, replacing the group's running engines, and refuses any other backend name. It answers 409 when
    ``num_gpus`` is set and the other groups leave fewer GPUs free than the start asks for. The group's
    other control routes call its engines' ``InferenceBackend``, one at a time.
    ``PUT weights`` loads an uploaded tar, or, with ``shared_filesystem`` and
    full weights, the directory that its ``path`` query names, in place.
    ``instance_id`` names this process: ``PUT engines``, a group's ``GET health`` and the component's
    ``GET groups`` report it, so the control plane sees a restarted component, which runs no
    engines. ``GET health`` reports whether the group's engines run and never waits behind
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
        if not control_token or not inference_token or control_token == inference_token:
            raise ValueError("the remote inference component needs two different non-empty tokens")
        if num_gpus is not None and (isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus <= 0):
            raise ValueError("the GPU count of a remote inference component must be a positive int")
        self.engine = engine
        self.control_token = control_token
        self.inference_token = inference_token
        self.work_dir = work_dir
        self.num_gpus = num_gpus
        self.shared_filesystem = shared_filesystem
        self.groups: dict[str, EngineGroup] = {}
        self.session: ClientSession | None = None
        self.pinned_session: ClientSession | None = None
        self.instance_id = uuid4().hex
        self.owner_sequence = 0

    def free_gpus(self, group: EngineGroup) -> int | None:
        """The GPUs that the groups other than ``group`` leave free, or None when ``num_gpus`` is None."""
        if self.num_gpus is None:
            return None
        return self.num_gpus - sum(other.reserved_gpus for other in self.groups.values() if other is not group)

    def check_owner(self, request: web.Request, group: EngineGroup | None, *, required: bool = False) -> None:
        """Fence delayed calls before waits and again before mutation, using the durable owner take sequence.

        ``group`` is the group that the request names, or None for a component route. A new high mark
        immediately closes the admission of every pinned group. Its owner must restart/reload before publishing
        routes. The mark lives with the component; a component restart loses it. Resetting the coordination store
        requires a component restart because its sequence may then be below this high mark.
        """
        value = request.headers.get(OWNER_SEQUENCE_HEADER)
        if value is None and not (required or (group is not None and group.pins.enabled)):
            return
        try:
            sequence = remote.owner_sequence(value)
        except ValueError as exc:
            raise web.HTTPPreconditionFailed(text=str(exc)) from exc
        if sequence < self.owner_sequence:
            raise web.HTTPPreconditionFailed(text="the inference owner has been superseded")
        if sequence > self.owner_sequence:
            self.owner_sequence = sequence
            for pinned in self.groups.values():
                if pinned.pins.enabled:
                    pinned.pins.quarantine()

    async def control_call[
        **P, T
    ](self, group: EngineGroup, function: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Keep a blocking control operation of ``group`` inside its caller's lock even if the handler is cancelled."""
        return await self._control_call(group, function, args, kwargs, mutates=True)

    async def _control_call[
        T
    ](
        self,
        group: EngineGroup,
        function: Callable[..., T],
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        *,
        mutates: bool,
    ) -> T:
        """Run ``function(*args, **kwargs)`` in a worker thread, quarantining on cancel only when ``mutates`` is True."""
        task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
                if mutates and group.pins.enabled:
                    group.pins.quarantine()
            except Exception:
                break
        if cancelled:
            # Retrieve a thread exception without allowing another mutation to overtake the thread.
            with suppress(Exception):
                task.result()
            raise asyncio.CancelledError
        return task.result()

    @asynccontextmanager
    async def control_lock(self, request: web.Request, group: EngineGroup) -> AsyncIterator[None]:
        """Bound waiting callers while an earlier mutation of ``group`` retains exclusive ownership of its thread.

        A timed-out waiter cannot kill or overtake that mutation. Health remains readable; an indefinitely
        wedged native call requires operator recovery of the component, not an unsafe overlapping restart.
        """
        try:
            if group.pins.enabled or OWNER_SEQUENCE_HEADER in request.headers:
                await asyncio.wait_for(group.lock.acquire(), min(CONTROL_WAIT_S, group.pins.drain_timeout_s))
            else:
                await group.lock.acquire()
        except TimeoutError as exc:
            raise web.HTTPServiceUnavailable(
                text="an earlier control operation is still running", headers={"Retry-After": "1"}
            ) from exc
        try:
            self.check_owner(request, group)
            yield
        finally:
            group.lock.release()

    def application(self) -> web.Application:
        app = web.Application(client_max_size=MAX_REQUEST_BYTES, middlewares=[self.report_errors])
        groups = remote.COMPONENT_GROUPS
        app.router.add_route(groups.method, groups.path, self.list_groups)
        handlers = {
            remote.START: self.start_engines,
            remote.STOP: self.stop_engines,
            remote.HEALTH: self.health,
            remote.LOAD_IDS: self.runtime_load_ids,
            remote.INITIALIZE: self.initialize_version,
            remote.RECEIVER: self.receiver_operation,
            remote.WEIGHTS: self.load_weights,
            remote.UNLOAD: self.unload_adapter,
        }
        for operation, endpoint in remote.GROUP_ROUTES.items():
            app.router.add_route(endpoint.method, endpoint.path, handlers[operation])
        app.router.add_route("*", remote.GROUP_ROOT + "/{path:.*}", self.forward)
        app.on_startup.append(self.open_session)
        app.on_cleanup.append(self.close_application)
        return app

    # -- Lifecycle

    async def open_session(self, app: web.Application) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        # No limit on connections: the engines queue the requests that they cannot run yet. aiohttp's default of 100
        # connections for a session would hold the next request here, where no engine sees it and its timeout runs.
        self.session = ClientSession(
            timeout=ClientTimeout(total=None), connector=TCPConnector(limit=0), auto_decompress=False
        )
        self.pinned_session = ClientSession(
            timeout=ClientTimeout(total=None), connector=TCPConnector(limit=0, force_close=True), auto_decompress=False
        )

    async def close_application(self, app: web.Application) -> None:
        for group in self.groups.values():
            await group.pins.interrupt()
            async with group.lock:
                await self.control_call(group, group.stop_stack)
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

    def authorize(self, request: web.Request, token: str) -> None:
        if not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
            raise web.HTTPUnauthorized(text="invalid or missing bearer token")

    def control_group(self, request: web.Request) -> EngineGroup:
        """The group that an authorized control request names, made when no route named it before."""
        name = request.match_info["group"]
        if not ENGINE_GROUP_NAME.fullmatch(name):
            raise web.HTTPNotFound(text=f"engine group name {name!r} must match {ENGINE_GROUP_NAME.pattern}")
        group = self.groups.get(name)
        if group is None:
            group = self.groups[name] = EngineGroup(name)
        return group

    async def list_groups(self, request: web.Request) -> web.StreamResponse:
        """Report this process, its GPU count, the GPUs that are free, and each group's GPUs and engines."""
        self.authorize(request, self.control_token)
        self.check_owner(request, None)
        reserved = sum(group.reserved_gpus for group in self.groups.values())
        return web.json_response(
            {
                "instance": self.instance_id,
                "num_gpus": self.num_gpus,
                "free_gpus": None if self.num_gpus is None else self.num_gpus - reserved,
                "groups": [
                    {"name": group.name, "num_gpus": group.reserved_gpus, "engines": group.backend is not None}
                    for group in sorted(self.groups.values(), key=lambda group: group.name)
                ],
            }
        )

    async def start_engines(self, request: web.Request) -> web.StreamResponse:
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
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
        self.check_owner(request, group, required=pinning)
        async with self.control_lock(request, group):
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
                self.check_owner(request, group, required=pinning)
                if pinning:
                    # Only a pinned start checked these values. Pinning stays on until the component restarts.
                    group.pins.enabled = True
                    group.pins.layout = start.weight_layout
                    group.pins.drain_timeout_s = start.drain_timeout_s
                try:
                    await self.control_call(group, group.start_stack, backend_name, config, num_gpus)
                    self.check_owner(request, group)
                    group.pins.reset()
                except BaseException:
                    group.pins.quarantine()
                    raise
            except BaseException:
                group.settle_reserved_gpus()
                raise
        return web.json_response({"ok": True, "instance": self.instance_id, "request_pinning": pinning})

    async def stop_engines(self, request: web.Request) -> web.StreamResponse:
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
        async with self.control_lock(request, group):
            await group.pins.interrupt()
            self.check_owner(request, group)
            try:
                await self.control_call(group, group.stop_stack)
                self.check_owner(request, group)
                group.pins.reset()
            except BaseException:
                group.pins.quarantine()
                raise
            finally:
                group.settle_reserved_gpus()
        return web.json_response({"ok": True})

    async def health(self, request: web.Request) -> web.StreamResponse:
        """Report this process and whether the group's engines run; raise for failed engines, not for busy ones."""
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
        service = group.service
        if service is not None:
            try:
                await asyncio.to_thread(service.poll)
            except Exception:
                if not group.pins.enabled:
                    raise
                group.pins.quarantine()
        return web.json_response(
            remote.health_report(
                self.instance_id,
                engines=group.backend is not None,
                pinned=group.pins.enabled,
                uncertain=group.pins.uncertain,
            )
        )

    async def runtime_load_ids(self, request: web.Request) -> web.StreamResponse:
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
        async with self.control_lock(request, group):
            versions = await self._control_call(group, group.running_backend().runtime_load_ids, (), {}, mutates=False)
        return web.json_response({"runtime_load_ids": [str(version) for version in versions]})

    async def initialize_version(self, request: web.Request) -> web.StreamResponse:
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
        body = await request.json()
        try:
            runtime_load_id = remote.version_id(body)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        async with self.control_lock(request, group):
            if group.pins.enabled and group.pins.loaded:
                raise web.HTTPConflict(text="a loaded binding cannot be relabelled")
            try:
                await self.control_call(group, group.running_backend().initialize_version, runtime_load_id)
                self.check_owner(request, group)
                if group.pins.enabled and group.pins.layout == "adapter":
                    group.pins.base_load_id = runtime_load_id
            except BaseException:
                if group.pins.enabled:
                    group.pins.quarantine()
                raise
        return web.json_response({"ok": True})

    async def receiver_operation(self, request: web.Request) -> web.StreamResponse:
        """Pause, resume, recover or abort the group's engines, as the route names."""
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
        operation = request.match_info["operation"]
        pins = group.pins
        async with self.control_lock(request, group):
            backend = group.running_backend()
            resume = pins.enabled and pins.accepting
            mutated = False
            try:
                if pins.enabled:
                    if operation == "abort":
                        mutated = True
                        await pins.interrupt()
                    elif operation in ("pause", "recover"):
                        await pins.drain()
                    elif pins.uncertain:
                        raise web.HTTPServiceUnavailable(text="engine recovery is required before resume")
                    if operation == "recover" and pins.uncertain:
                        raise web.HTTPServiceUnavailable(
                            text="replace the engine stack to restore an uncertain binding"
                        )
                    if operation == "resume" and pins.layout == "full":
                        versions = await self._control_call(group, backend.runtime_load_ids, (), {}, mutates=False)
                        if pins.full_load_id is None or set(versions) != {pins.full_load_id}:
                            raise web.HTTPServiceUnavailable(text="no verified full-weight binding to resume")
                self.check_owner(request, group)
                mutated = True
                if pins.enabled and operation == "pause" and pins.uncertain:
                    # Recovery replaces the whole stack; pausing a dead engine again would prevent reaching it.
                    result = None
                elif pins.enabled and operation == "abort":
                    try:
                        await self.control_call(group, group.stop_stack)
                    finally:
                        group.settle_reserved_gpus()
                    result = None
                else:
                    operations = {
                        "pause": backend.pause,
                        "resume": backend.resume,
                        "recover": backend.recover,
                        "abort": backend.abort,
                    }
                    result = await self.control_call(group, operations[operation])
                self.check_owner(request, group)
                if pins.enabled:
                    if operation == "abort" or (operation == "recover" and result):
                        pins.reset()
                    if operation == "recover":
                        group.inference_url = (await self.control_call(group, backend.inference_url)).rstrip("/")
                    if operation == "resume":
                        pins.accepting = True
            except BaseException:
                if pins.enabled:
                    if mutated:
                        pins.quarantine()
                    elif resume and not pins.uncertain:
                        pins.accepting = True
                raise
        if operation == "recover":
            return web.json_response({"ok": True, "replaced": result})
        return web.json_response({"ok": True})

    async def load_weights(self, request: web.Request) -> web.StreamResponse:
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
        try:
            layout, adapter_name, runtime_load_id, path = remote.weight_fields(request.query)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        # Only an uploaded directory is this component's own, to remove after the load.
        uploaded = path is None
        if path is not None:
            if not self.shared_filesystem:
                raise web.HTTPBadRequest(text="this component reads no paths: start it with --shared-filesystem")
            directory = Path(path)
            if layout != "full" or not directory.is_absolute() or not directory.is_dir():
                raise web.HTTPBadRequest(text="a path names the absolute directory of full weights on this host")
        else:
            directory = self.work_dir / uuid4().hex
            archive = directory.with_suffix(".tar")
            try:
                with archive.open("wb") as stream:
                    # Write in a thread: a multi-gigabyte upload must not stall the requests this component forwards.
                    async for chunk in request.content.iter_chunked(UPLOAD_CHUNK_BYTES):
                        write_task = asyncio.create_task(asyncio.to_thread(stream.write, chunk))
                        write_cancelled = False
                        while not write_task.done():
                            try:
                                await asyncio.shield(write_task)
                            except asyncio.CancelledError:
                                write_cancelled = True
                            except Exception:
                                break
                        if write_cancelled:
                            with suppress(Exception):
                                write_task.result()
                            raise asyncio.CancelledError
                        write_task.result()
                extract_task = asyncio.create_task(asyncio.to_thread(unpack_archive, archive, directory))
                extract_cancelled = False
                while not extract_task.done():
                    try:
                        await asyncio.shield(extract_task)
                    except asyncio.CancelledError:
                        extract_cancelled = True
                    except Exception:
                        break
                if extract_cancelled:
                    with suppress(Exception):
                        extract_task.result()
                    raise asyncio.CancelledError
                extract_task.result()
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            finally:
                archive.unlink(missing_ok=True)
        files = WeightFiles(directory, "full" if layout == "full" else "adapter")
        loaded = False
        backend_loaded = False
        adapter_recorded = False

        def record_adapter() -> None:
            nonlocal adapter_recorded
            if adapter_name is None or adapter_recorded:
                return
            previous = group.adapters.get(adapter_name)
            group.adapters[adapter_name] = directory
            adapter_recorded = True
            if previous is not None and previous != directory:
                shutil.rmtree(previous, ignore_errors=True)

        try:
            async with self.control_lock(request, group):
                backend = group.running_backend()
                pins = group.pins
                if pins.enabled:
                    if pins.uncertain or pins.accepting or pins.active:
                        raise web.HTTPConflict(
                            text="pause and drain before loading weights; recover uncertain engines"
                        )
                    if not runtime_load_id or layout != pins.layout:
                        raise web.HTTPBadRequest(text="a pinned load needs its runtime ID and the stack's layout")
                    if adapter_name is None:
                        pins.full_load_id = None
                    elif adapter_name in pins.adapters:
                        raise web.HTTPConflict(text="an adapter name is immutable; load a fresh name")

                def run_load() -> None:
                    nonlocal backend_loaded
                    backend.load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)
                    backend_loaded = True

                try:
                    await self.control_call(group, run_load)
                    self.check_owner(request, group)
                    if pins.enabled:
                        versions = await self.control_call(group, backend.runtime_load_ids)
                        self.check_owner(request, group)
                        if set(versions) != {runtime_load_id}:
                            raise RuntimeError("the engines did not acknowledge the loaded revision")
                        pins.loaded = True
                        if adapter_name is None:
                            pins.full_load_id = runtime_load_id
                        else:
                            pins.adapters.add(adapter_name)
                    loaded = True
                except BaseException:
                    if pins.enabled:
                        pins.quarantine()
                    raise
        finally:
            if backend_loaded and not pins.enabled and adapter_name is not None:
                loaded = True
                record_adapter()
            # Engines read full weights once; an adapter's files stay until it is unloaded.
            if uploaded and (adapter_name is None or not loaded):
                shutil.rmtree(directory, ignore_errors=True)
        record_adapter()
        return web.json_response({"ok": True})

    async def unload_adapter(self, request: web.Request) -> web.StreamResponse:
        self.authorize(request, self.control_token)
        group = self.control_group(request)
        self.check_owner(request, group)
        name = request.match_info["name"]
        pins = group.pins
        async with self.control_lock(request, group):
            backend = group.running_backend()
            resume = pins.enabled and pins.accepting
            mutated = False
            backend_unloaded = False

            def run_unload() -> None:
                nonlocal backend_unloaded
                backend.unload_adapter(name)
                backend_unloaded = True

            try:
                if pins.enabled:
                    await pins.drain()
                    self.check_owner(request, group)
                    if pins.uncertain:
                        raise web.HTTPServiceUnavailable(text="recover uncertain engines before unloading adapters")
                    pins.adapters.discard(name)
                    mutated = True
                    await self.control_call(group, backend.pause)
                self.check_owner(request, group)
                mutated = True
                await self.control_call(group, run_unload)
                self.check_owner(request, group)
                if resume:
                    await self.control_call(group, backend.resume)
                    self.check_owner(request, group)
                    pins.accepting = True
            except BaseException:
                if pins.enabled:
                    if mutated:
                        pins.quarantine()
                    elif resume and not pins.uncertain:
                        pins.accepting = True
                raise
            finally:
                if backend_unloaded:
                    directory = group.adapters.pop(name, None)
                    if directory is not None:
                        shutil.rmtree(directory, ignore_errors=True)
        return web.json_response({"ok": True})

    # -- Inference requests

    async def forward(self, request: web.Request) -> web.StreamResponse:
        """Forward an inference request to the engines of the group that its path names, under the rest of the path."""
        self.authorize(request, self.inference_token)
        group = self.groups.get(request.match_info["group"])
        if group is None:
            raise web.HTTPServiceUnavailable(text="no engines are running")
        pins = group.pins
        # The group name has no character that a URL escapes, so the raw path starts with the group's own path.
        path_qs = request.rel_url.raw_path_qs[len(f"{ENGINE_GROUPS_PATH}/{group.name}") :]
        body = await request.read()
        pin = None
        if pins.enabled:
            path = "/generate" if self.engine == "sglang" else "/inference/v1/generate"
            if request.method != "POST" or path_qs != path:
                raise web.HTTPNotFound(text="not a pinned generation route")
            try:
                payload = json.loads(body)
            except ValueError as exc:
                raise web.HTTPBadRequest(text="generation needs a JSON object") from exc
            if not isinstance(payload, Mapping):
                raise web.HTTPBadRequest(text="generation needs a JSON object")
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
        if pin is not None:
            headers["Accept-Encoding"] = "identity"
        if pin is None:
            response: web.StreamResponse | None = None
            try:
                async with session.request(
                    request.method, upstream_url + path_qs, headers=headers, data=body
                ) as upstream:
                    response = web.StreamResponse(
                        status=upstream.status,
                        headers={
                            name: value
                            for name, value in upstream.headers.items()
                            if name.lower() not in HOP_BY_HOP_HEADERS
                        },
                    )
                    await response.prepare(request)
                    async for chunk in upstream.content.iter_any():
                        await response.write(chunk)
                    await response.write_eof()
                return response
            except BaseException:
                if response is not None and response.prepared and request.transport is not None:
                    # A second HTTP response or a clean EOF would turn an upstream failure into apparent success.
                    request.transport.abort()
                raise

        # Keep draining a pinned request in a shielded task so a client disconnect cannot drop completion proof.
        client_gone = False
        relay_pin = pin

        async def relay_pinned() -> web.StreamResponse:
            nonlocal client_gone
            response: web.StreamResponse | None = None
            captured = bytearray()
            connected = True
            try:
                async with session.request(
                    request.method, upstream_url + path_qs, headers=headers, data=body
                ) as upstream:
                    response = web.StreamResponse(
                        status=upstream.status,
                        headers={
                            name: value
                            for name, value in upstream.headers.items()
                            if name.lower() not in HOP_BY_HOP_HEADERS
                        },
                    )
                    if not client_gone:
                        try:
                            await response.prepare(request)
                        except ConnectionResetError:
                            connected = False
                    else:
                        connected = False
                    async for chunk in upstream.content.iter_any():
                        captured.extend(chunk)
                        if connected and not client_gone:
                            try:
                                await response.write(chunk)
                            except ConnectionResetError:
                                # The engine may still generate: retain its pin and drain the upstream response.
                                connected = False
                    if not 400 <= upstream.status < 500:
                        if upstream.status >= 500:
                            raise ValueError("the upstream failed without establishing whether generation stopped")
                        if not generation_stopped(
                            bytes(captured), upstream.headers.get("Content-Type", ""), self.engine
                        ):
                            raise ValueError("the upstream ended without a verified native generation")
                    if connected and not client_gone:
                        # Completion was verified above; losing the client now cannot invalidate the weights.
                        with suppress(ConnectionResetError):
                            await response.write_eof()
                return response
            except BaseException:
                pins.quarantine()
                if response is not None and response.prepared and request.transport is not None:
                    request.transport.abort()
                raise
            finally:
                pins.release(relay_pin)

        relay_task = asyncio.create_task(relay_pinned())
        relay_pin = pins.transfer(relay_pin, relay_task)
        relay_task.add_done_callback(pins.release)
        while not relay_task.done():
            try:
                await asyncio.shield(relay_task)
            except asyncio.CancelledError:
                client_gone = True
            except Exception:
                break
        if client_gone:
            with suppress(BaseException):
                relay_task.result()
            raise asyncio.CancelledError
        return relay_task.result()


def unpack_archive(archive: Path, directory: Path) -> None:
    """Unpack an uploaded tar; the ``data`` filter refuses absolute paths and links that leave ``directory``."""
    directory.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(directory, filter="data")
