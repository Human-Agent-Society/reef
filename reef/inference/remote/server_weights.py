"""Weight loading, version control, and archive unpacking for remote inference."""

from __future__ import annotations

import asyncio
import io
import queue
import shutil
import tarfile
import threading
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from aiohttp import web

from reef.core.cancellation import wait_ended
from reef.core.http import remote
from reef.core.weight_layout import WeightFiles
from reef.inference.remote.engine_group import LoadedAdapter
from reef.inference.remote.server_control import EngineControl, control_call

UPLOAD_CHUNK_BYTES = 1024 * 1024
UPLOAD_QUEUE_CHUNKS = 8


class StreamQueueReader(io.RawIOBase):
    """Readable stream backed by a bounded queue fed from an async HTTP upload.

    Values: ``chunks`` holds up to ``UPLOAD_QUEUE_CHUNKS`` non-empty ``bytes`` chunks or ``None`` for EOF.
    ``loop`` and ``space_event`` signal the async producer when the reader frees queue capacity or exits.
    ``closed_event`` unblocks ``read()`` on abort or cancellation. ``stream_error`` stores an upload failure
    reported by the producer under ``lock``. ``remainder`` holds a ``memoryview`` over unread bytes from the last
    popped chunk so small ``tarfile`` reads do not copy the remaining tail on every call.
    ``ended`` becomes True when ``read()`` takes the EOF marker; each later read then returns ``b""`` at once.
    Purpose: ``RemoteInferenceWeights.load_weights`` passes incoming bytes straight to
    ``tarfile.open(..., mode="r|*")`` without writing a temporary ``.tar`` file on disk.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, space_event: asyncio.Event) -> None:
        self.chunks: queue.Queue[bytes | None] = queue.Queue(maxsize=UPLOAD_QUEUE_CHUNKS)
        self.loop = loop
        self.space_event = space_event
        self.closed_event = threading.Event()
        self.lock = threading.Lock()
        self.stream_error: BaseException | None = None
        self.remainder = memoryview(b"")
        self.ended = False

    def readable(self) -> bool:
        return True

    def notify_space(self) -> None:
        with suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self.space_event.set)

    def read(self, size: int | None = -1) -> bytes:
        if size == 0:
            return b""
        if self.remainder:
            if size is None or size < 0 or len(self.remainder) <= size:
                data = self.remainder.tobytes()
                self.remainder = memoryview(b"")
                return data
            data = self.remainder[:size].tobytes()
            self.remainder = self.remainder[size:]
            return data
        while True:
            with self.lock:
                error = self.stream_error
            if error is not None:
                raise error
            if self.ended:
                return b""
            try:
                item = self.chunks.get(timeout=0.05)
            except queue.Empty:
                with self.lock:
                    error = self.stream_error
                if error is not None:
                    raise error from None
                if self.closed_event.is_set():
                    return b""
                continue
            self.notify_space()
            if item is None:
                self.ended = True
                return b""
            if size is None or size < 0 or len(item) <= size:
                return item
            view = memoryview(item)
            self.remainder = view[size:]
            return view[:size].tobytes()

    def abort(self, error: BaseException | None = None) -> None:
        if error is not None:
            with self.lock:
                if self.stream_error is None:
                    self.stream_error = error
        self.closed_event.set()
        while True:
            try:
                self.chunks.get_nowait()
            except queue.Empty:
                break
        self.notify_space()


def unpack_archive(archive: StreamQueueReader, directory: Path) -> None:
    """Unpack an uploaded tar, plain or compressed; the ``data`` filter refuses absolute paths and links that leave
    ``directory``."""
    directory.mkdir(parents=True)
    # ``tarfile`` detects compression from its first read alone: give it a whole block, not a short first chunk.
    head = b""
    while len(head) < tarfile.BLOCKSIZE:
        data = archive.read(tarfile.BLOCKSIZE - len(head))
        if not data:
            break
        head += data
    archive.remainder = memoryview(head + archive.remainder if archive.remainder else head)
    # ``tarfile`` copies each block several times, and its own blocks of 10 and 16 KiB halve the speed of an upload.
    # The type stubs of ``tarfile.open`` lack ``copybufsize``.
    # ``tarfile`` decompresses a block of a compressed archive as a whole, so those blocks stay small.
    plain = head[257:262] == b"ustar"
    blocks: dict[str, Any] = {
        "bufsize": UPLOAD_CHUNK_BYTES if plain else tarfile.RECORDSIZE,
        "copybufsize": UPLOAD_CHUNK_BYTES,
    }
    with tarfile.open(fileobj=archive, mode="r|*", **blocks) as tar:
        tar.extractall(directory, filter="data")


class RemoteInferenceWeights:
    """Handle version changes, weight uploads and adapter removal for one server.

    The server passes its own ``EngineControl`` as ``control`` so both sets of routes use the same
    groups, locks and owner sequence throughout the server's lifetime. ``work_dir`` is a writable
    local path for uploaded files. Full weights stay until the load finishes, and adapter files
    stay until removal or replacement. The boolean ``shared_filesystem`` is true when control and
    this server see the same paths. Only then may control supply a weight directory directly (full weights or
    adapters). Control owns those directories and the server leaves them in place.
    """

    def __init__(self, control: EngineControl, work_dir: Path, shared_filesystem: bool) -> None:
        self.control = control
        self.work_dir = work_dir
        self.shared_filesystem = shared_filesystem

    async def initialize_version(self, request: web.Request) -> web.StreamResponse:
        group = self.control.authorized_group(request)
        body = await request.json()
        try:
            runtime_load_id = remote.version_id(body)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        async with self.control.lock(request, group):
            if group.pins.enabled and group.pins.loaded:
                raise web.HTTPConflict(text="a loaded binding cannot be relabelled")
            try:
                await control_call(group, partial(group.running_backend().initialize_version, runtime_load_id))
                self.control.check_owner(request, group)
                if group.pins.enabled and group.pins.layout == "adapter":
                    group.pins.base_load_id = runtime_load_id
            except BaseException:
                if group.pins.enabled:
                    group.pins.quarantine()
                raise
        return web.json_response({"ok": True})

    async def receiver_operation(self, request: web.Request) -> web.StreamResponse:
        """Pause, resume, recover or abort the group's engines, as the route names.

        A resume of pinned full weights may name the ``runtime_load_id`` that control loaded last. It is refused
        when the group holds another load, such as one of a request that control gave up. No load can start after
        the resume, because loads need a paused group.
        """
        group = self.control.authorized_group(request)
        operation = request.match_info["operation"]
        pins = group.pins
        async with self.control.lock(request, group):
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
                        versions = await control_call(group, backend.runtime_load_ids, mutates=False)
                        if pins.full_load_id is None or set(versions) != {pins.full_load_id}:
                            raise web.HTTPServiceUnavailable(text="no verified full-weight binding to resume")
                        expected_load_id = request.query.get("runtime_load_id", pins.full_load_id)
                        if expected_load_id != pins.full_load_id:
                            raise web.HTTPConflict(
                                text=f"the engines hold load {pins.full_load_id}, not the expected {expected_load_id}"
                            )
                self.control.check_owner(request, group)
                mutated = True
                if pins.enabled and operation == "pause" and pins.uncertain:
                    # Recovery replaces the whole stack; pausing a dead engine again would prevent reaching it.
                    result = None
                elif pins.enabled and operation == "abort":
                    try:
                        await control_call(group, group.stop_stack)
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
                    result = await control_call(group, operations[operation])
                self.control.check_owner(request, group)
                if pins.enabled:
                    if operation == "abort" or (operation == "recover" and result):
                        pins.reset()
                    if operation == "recover":
                        url = await control_call(group, backend.inference_url)
                        self.control.check_owner(request, group)
                        group.inference_url = url.rstrip("/")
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

    async def receive_upload(self, request: web.Request) -> Path:
        """Unpack the archive in the body of ``request`` into a new directory of this component. A failure leaves no
        directory."""
        directory = self.work_dir / uuid4().hex
        loop = asyncio.get_running_loop()
        space_event = asyncio.Event()
        reader = StreamQueueReader(loop, space_event)

        def run_unpack() -> None:
            try:
                unpack_archive(reader, directory)
            finally:
                reader.notify_space()

        async def enqueue(item: bytes | None) -> None:
            while True:
                if extract_task.done():
                    extract_task.result()
                    return
                space_event.clear()
                try:
                    reader.chunks.put_nowait(item)
                    return
                except queue.Full:
                    if extract_task.done():
                        extract_task.result()
                        return
                    await space_event.wait()

        # Unpack straight from the incoming stream so multi-gigabyte uploads never stage a .tar file on disk.
        extract_task = asyncio.create_task(asyncio.to_thread(run_unpack))
        # Wake any producer waiting on a full queue after extract_task.done() becomes True.
        extract_task.add_done_callback(lambda _task: space_event.set())
        failed = False
        try:
            try:
                async for chunk in request.content.iter_chunked(UPLOAD_CHUNK_BYTES):
                    if chunk:
                        await enqueue(chunk)
                await enqueue(None)
            except BaseException as exc:
                reader.abort(exc)
                raise
            finally:
                try:
                    await asyncio.wait({extract_task})
                except asyncio.CancelledError:
                    reader.abort()
                    await wait_ended(extract_task)
                    if not extract_task.cancelled():
                        extract_task.exception()
                    raise
            extract_task.result()
        except BaseException:
            failed = True
            raise
        finally:
            if failed:
                shutil.rmtree(directory, ignore_errors=True)
        return directory

    async def load_weights(self, request: web.Request) -> web.StreamResponse:
        group = self.control.authorized_group(request)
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
            if not directory.is_absolute() or not await asyncio.to_thread(directory.is_dir):
                raise web.HTTPBadRequest(text="a path names an absolute weight directory on this host")
        else:
            directory = await self.receive_upload(request)
        files = WeightFiles(directory, "full" if layout == "full" else "adapter")
        loaded = False
        backend_loaded = False
        adapter_recorded = False
        failed_while_owned = False

        def record_adapter() -> None:
            nonlocal adapter_recorded
            if adapter_name is None or adapter_recorded:
                return
            previous = group.adapters.get(adapter_name)
            group.adapters[adapter_name] = LoadedAdapter(directory, uploaded=uploaded)
            adapter_recorded = True
            if previous is not None and previous.uploaded and previous.path != directory:
                shutil.rmtree(previous.path, ignore_errors=True)

        try:
            async with self.control.lock(request, group):
                backend = group.running_backend()
                pins = group.pins
                if pins.enabled:
                    # A new adapter name changes nothing that an admitted request uses, so its load needs no pause.
                    live = adapter_name is not None and pins.changes_adapters_while_serving
                    if pins.uncertain or (not live and (pins.accepting or pins.active)):
                        # Recovery follows on uncertain engines, also when this load changed nothing.
                        failed_while_owned = live and pins.uncertain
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
                    await control_call(group, run_load)
                    self.control.check_owner(request, group)
                    if pins.enabled:
                        versions = await control_call(group, backend.runtime_load_ids)
                        self.control.check_owner(request, group)
                        if set(versions) != {runtime_load_id}:
                            raise RuntimeError("the engines did not acknowledge the loaded revision")
                        if pins.uncertain:
                            # A request of another adapter failed during the load, so no route is admitted.
                            raise web.HTTPServiceUnavailable(text="the engines became uncertain during the load")
                        pins.loaded = True
                        if adapter_name is None:
                            pins.full_load_id = runtime_load_id
                        else:
                            pins.adapters.add(adapter_name)
                    loaded = True
                except BaseException as exc:
                    if pins.enabled:
                        pins.quarantine()
                        failed_while_owned = isinstance(exc, Exception) and not isinstance(
                            exc, web.HTTPPreconditionFailed
                        )
                    raise
        finally:
            if backend_loaded and not pins.enabled and adapter_name is not None:
                loaded = True
                record_adapter()
            # Engines read full weights once; an adapter's files stay until it is unloaded.
            if uploaded and (adapter_name is None or not loaded):
                shutil.rmtree(directory, ignore_errors=True)
            if failed_while_owned:
                # Outside the group's lock, so that a new owner can take the engines over at once.
                await group.pins.finish_others(None)
        record_adapter()
        return web.json_response({"ok": True})

    async def unload_adapter(self, request: web.Request) -> web.StreamResponse:
        group = self.control.authorized_group(request)
        name = request.match_info["name"]
        pins = group.pins
        failed_while_owned = False
        try:
            async with self.control.lock(request, group):
                backend = group.running_backend()
                live = pins.enabled and pins.accepting and pins.changes_adapters_while_serving
                resume = pins.enabled and pins.accepting and not live
                mutated = False
                backend_unloaded = False

                def run_unload() -> None:
                    nonlocal backend_unloaded
                    backend.unload_adapter(name)
                    backend_unloaded = True

                if pins.enabled and pins.uncertain:
                    # Refused before the drain, which would cancel the requests that still run.
                    raise web.HTTPServiceUnavailable(text="recover uncertain engines before unloading adapters")
                try:
                    if pins.enabled:
                        if not live:
                            await pins.drain()
                        await pins.drain_adapter(name)
                        self.control.check_owner(request, group)
                        # A request of another adapter can fail during the wait and leave the engines uncertain.
                        if pins.uncertain:
                            raise web.HTTPServiceUnavailable(
                                text="recover uncertain engines before unloading adapters"
                            )
                    self.control.check_owner(request, group)
                    mutated = True
                    if pins.enabled and not live:
                        await control_call(group, backend.pause)
                    await control_call(group, run_unload)
                    self.control.check_owner(request, group)
                    if pins.uncertain:
                        # A request of another adapter failed during the unload, so recovery follows.
                        raise web.HTTPServiceUnavailable(text="the engines became uncertain during the unload")
                    if resume:
                        await control_call(group, backend.resume)
                        self.control.check_owner(request, group)
                        pins.accepting = True
                except BaseException as exc:
                    if pins.enabled and mutated:
                        pins.quarantine()
                    elif resume and not pins.uncertain:
                        pins.accepting = True
                    failed_while_owned = (
                        pins.uncertain
                        and isinstance(exc, Exception)
                        and not isinstance(exc, web.HTTPPreconditionFailed)
                    )
                    raise
                finally:
                    if backend_unloaded:
                        adapter = group.adapters.pop(name, None)
                        if adapter is not None and adapter.uploaded:
                            shutil.rmtree(adapter.path, ignore_errors=True)
        finally:
            if failed_while_owned:
                # Outside the group's lock, so that a new owner can take the engines over at once.
                await pins.finish_others(name)
        return web.json_response({"ok": True})


__all__ = ["UPLOAD_CHUNK_BYTES", "RemoteInferenceWeights", "unpack_archive"]
