"""Weight loading, version control, and archive unpacking for ``RemoteInferenceServer``.

Split out from ``reef.inference.remote.server`` with zero back-references.
"""

from __future__ import annotations

import asyncio
import shutil
import tarfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from aiohttp import web

from reef.core.http import remote
from reef.core.weight_layout import WeightFiles
from reef.inference.remote.engine_group import EngineGroup

UPLOAD_CHUNK_BYTES = 1024 * 1024


def unpack_archive(archive: Path, directory: Path) -> None:
    """Unpack an uploaded tar; the ``data`` filter refuses absolute paths and links that leave ``directory``."""
    directory.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(directory, filter="data")


class RemoteInferenceControlHost(ABC):
    """Control operations and paths that ``RemoteInferenceWeights`` uses on its server.

    Values: ``control_token`` authenticates control requests. ``shared_filesystem`` is True when full-weight loads
    may name a host directory path. ``work_dir`` holds uploaded weight files until they are removed.

    Purpose: decouple ``RemoteInferenceWeights`` from ``RemoteInferenceServer`` without mixin inheritance.
    """

    control_token: str
    shared_filesystem: bool
    work_dir: Path

    @abstractmethod
    def authorize(self, request: web.Request, token: str) -> None:
        """Raise ``HTTPUnauthorized`` when ``request`` does not carry ``token``."""

    @abstractmethod
    def control_group(self, request: web.Request) -> EngineGroup:
        """Return the engine group named by an authorized control ``request``."""

    @abstractmethod
    def check_owner(self, request: web.Request, group: EngineGroup | None, *, required: bool = False) -> None:
        """Fence delayed calls against the serving-owner sequence."""

    @abstractmethod
    async def control_call[
        **P, T
    ](self, group: EngineGroup, function: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Run a mutating blocking control call inside ``group``'s lock."""

    @abstractmethod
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
        """Run a blocking control call in a worker thread, quarantining on cancel only when ``mutates`` is True."""

    @abstractmethod
    def control_lock(self, request: web.Request, group: EngineGroup) -> AbstractAsyncContextManager[None]:
        """Acquire exclusive control ownership of ``group`` for ``request``."""


class RemoteInferenceWeights:
    """Version, receiver operation, weight-load, and adapter-unload HTTP handlers for ``RemoteInferenceServer``.

    Values: ``host`` is the ``RemoteInferenceControlHost`` that owns authentication, locking, owner fencing, and
    the upload directory.

    Purpose: ``RemoteInferenceServer.weights``.
    """

    def __init__(self, host: RemoteInferenceControlHost) -> None:
        self.host = host

    async def initialize_version(self, request: web.Request) -> web.StreamResponse:
        self.host.authorize(request, self.host.control_token)
        group = self.host.control_group(request)
        self.host.check_owner(request, group)
        body = await request.json()
        try:
            runtime_load_id = remote.version_id(body)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        async with self.host.control_lock(request, group):
            if group.pins.enabled and group.pins.loaded:
                raise web.HTTPConflict(text="a loaded binding cannot be relabelled")
            try:
                await self.host.control_call(group, group.running_backend().initialize_version, runtime_load_id)
                self.host.check_owner(request, group)
                if group.pins.enabled and group.pins.layout == "adapter":
                    group.pins.base_load_id = runtime_load_id
            except BaseException:
                if group.pins.enabled:
                    group.pins.quarantine()
                raise
        return web.json_response({"ok": True})

    async def receiver_operation(self, request: web.Request) -> web.StreamResponse:
        """Pause, resume, recover or abort the group's engines, as the route names."""
        self.host.authorize(request, self.host.control_token)
        group = self.host.control_group(request)
        self.host.check_owner(request, group)
        operation = request.match_info["operation"]
        pins = group.pins
        async with self.host.control_lock(request, group):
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
                        versions = await self.host._control_call(
                            group, backend.runtime_load_ids, (), {}, mutates=False
                        )
                        if pins.full_load_id is None or set(versions) != {pins.full_load_id}:
                            raise web.HTTPServiceUnavailable(text="no verified full-weight binding to resume")
                self.host.check_owner(request, group)
                mutated = True
                if pins.enabled and operation == "pause" and pins.uncertain:
                    # Recovery replaces the whole stack; pausing a dead engine again would prevent reaching it.
                    result = None
                elif pins.enabled and operation == "abort":
                    try:
                        await self.host.control_call(group, group.stop_stack)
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
                    result = await self.host.control_call(group, operations[operation])
                self.host.check_owner(request, group)
                if pins.enabled:
                    if operation == "abort" or (operation == "recover" and result):
                        pins.reset()
                    if operation == "recover":
                        group.inference_url = (await self.host.control_call(group, backend.inference_url)).rstrip("/")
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
        self.host.authorize(request, self.host.control_token)
        group = self.host.control_group(request)
        self.host.check_owner(request, group)
        try:
            layout, adapter_name, runtime_load_id, path = remote.weight_fields(request.query)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        # Only an uploaded directory is this component's own, to remove after the load.
        uploaded = path is None
        if path is not None:
            if not self.host.shared_filesystem:
                raise web.HTTPBadRequest(text="this component reads no paths: start it with --shared-filesystem")
            directory = Path(path)
            if layout != "full" or not directory.is_absolute() or not directory.is_dir():
                raise web.HTTPBadRequest(text="a path names the absolute directory of full weights on this host")
        else:
            directory = self.host.work_dir / uuid4().hex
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
            async with self.host.control_lock(request, group):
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
                    await self.host.control_call(group, run_load)
                    self.host.check_owner(request, group)
                    if pins.enabled:
                        versions = await self.host.control_call(group, backend.runtime_load_ids)
                        self.host.check_owner(request, group)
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
        self.host.authorize(request, self.host.control_token)
        group = self.host.control_group(request)
        self.host.check_owner(request, group)
        name = request.match_info["name"]
        pins = group.pins
        async with self.host.control_lock(request, group):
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
                    self.host.check_owner(request, group)
                    if pins.uncertain:
                        raise web.HTTPServiceUnavailable(text="recover uncertain engines before unloading adapters")
                    pins.adapters.discard(name)
                    mutated = True
                    await self.host.control_call(group, backend.pause)
                self.host.check_owner(request, group)
                mutated = True
                await self.host.control_call(group, run_unload)
                self.host.check_owner(request, group)
                if resume:
                    await self.host.control_call(group, backend.resume)
                    self.host.check_owner(request, group)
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


__all__ = ["UPLOAD_CHUNK_BYTES", "RemoteInferenceControlHost", "RemoteInferenceWeights", "unpack_archive"]
