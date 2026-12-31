"""The control plane's view of a remote inference component: its service, backend and control client."""

from __future__ import annotations

import atexit
import io
import json
import logging
import math
import os
import queue
import tarfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlencode

import httpx

from reef.core.errors import InternalError
from reef.core.http import remote
from reef.core.http.remote import CONTROL_PATH, DEFAULT_ENGINE_GROUP, OWNER_SEQUENCE_HEADER, engine_group_url
from reef.core.weight_layout import WEIGHT_LAYOUTS, WeightFiles, WeightLayout
from reef.inference.deployment import InferenceConnection, InferenceResources, InferenceService
from reef.inference.engine_contracts import InferenceBackend, StagedWeightLoad
from reef.inference.remote.config import RemoteInferenceSettings
from reef.inference.types import InferenceOwnerLostError
from reef.protocol.base import ReefError

logger = logging.getLogger(__name__)

#: Bound on one control call other than an engine start; a full-weight upload legitimately takes hours.
CONTROL_TIMEOUT_S = 14_400
HEALTH_TIMEOUT_S = 30
#: How long a pause may take beyond the drain of the running requests: the wait for an earlier control call, and the
#: pause of the engines themselves. Two health checks of ``HEALTH_TIMEOUT_S`` come before it.
PAUSE_MARGIN_S = 300
UPLOAD_STREAM_CHUNK_BYTES = 1024 * 1024


class UploadAbortedError(ReefError):
    """Raised inside the tar producer thread when the HTTP upload stops reading early."""


class TarQueueWriter(io.RawIOBase):
    """Buffered writer that pushes tar bytes onto a bounded queue for streaming HTTP upload.

    Values: ``chunk_queue`` carries non-empty ``bytes`` chunks, ``None`` for EOF, or an ``Exception`` on failure.
    ``stop_event`` stops a blocked ``put`` when the reader closes early. ``buffer`` accumulates up to
    ``UPLOAD_STREAM_CHUNK_BYTES`` before flushing a chunk to ``chunk_queue``.
    Purpose: ``TarUploadStream`` gives one ``tarfile.open(..., mode="w|")`` writer thread a sequential sink that
    never stages a temporary ``.tar`` file on disk.
    """

    def __init__(self, chunk_queue: queue.Queue[bytes | Exception | None], stop_event: threading.Event) -> None:
        self.chunk_queue = chunk_queue
        self.stop_event = stop_event
        self.buffer = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        view = memoryview(data)
        if not view:
            return 0
        self.buffer.extend(view)
        while len(self.buffer) >= UPLOAD_STREAM_CHUNK_BYTES:
            chunk = bytes(self.buffer[:UPLOAD_STREAM_CHUNK_BYTES])
            self.buffer = self.buffer[UPLOAD_STREAM_CHUNK_BYTES:]
            self.emit(chunk)
        return len(view)

    def flush(self) -> None:
        if self.buffer:
            chunk = bytes(self.buffer)
            self.buffer.clear()
            self.emit(chunk)

    def emit(self, chunk: bytes) -> None:
        while not self.stop_event.is_set():
            try:
                self.chunk_queue.put(chunk, timeout=0.1)
                return
            except queue.Full:
                continue
        raise UploadAbortedError("tar upload stopped before finishing")


class TarUploadStream:
    """Stream a weight directory as a tar archive from one producer thread to an HTTP iterator.

    Values: ``directory`` is the directory archived with ``dereference=True`` so symlinked Hugging Face cache
    files ship their bytes. ``chunk_queue`` holds at most 8 buffered chunks between producer and consumer.
    ``stop_event`` interrupts the producer on early close. ``producer`` is the background thread started once by
    ``iter_chunks``.
    Purpose: ``RemoteInferenceBackend.load_weight_files`` uploads weight directories without writing a ``.tar``
    file on disk.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.chunk_queue: queue.Queue[bytes | Exception | None] = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.producer: threading.Thread | None = None

    def put_terminal(self, value: Exception | None) -> None:
        while not self.stop_event.is_set():
            try:
                self.chunk_queue.put(value, timeout=0.1)
                return
            except queue.Full:
                continue

    def produce(self) -> None:
        writer = TarQueueWriter(self.chunk_queue, self.stop_event)
        try:
            # A Hugging Face snapshot directory, such as the base model's, links each file into its cache: the
            # archive holds the files themselves, since the component refuses a link that leaves its directory.
            with tarfile.open(fileobj=writer, mode="w|", dereference=True) as tar:
                for entry in sorted(self.directory.iterdir()):
                    if self.stop_event.is_set():
                        return
                    tar.add(entry, arcname=entry.name)
            writer.flush()
            self.put_terminal(None)
        except UploadAbortedError:
            return
        except Exception as exc:
            self.put_terminal(exc)

    def iter_chunks(self) -> Iterator[bytes]:
        if self.producer is None:
            self.producer = threading.Thread(target=self.produce, name="reef-tar-upload", daemon=True)
            self.producer.start()
        try:
            while True:
                item = self.chunk_queue.get()
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.close()

    def close(self) -> None:
        self.stop_event.set()
        while True:
            try:
                self.chunk_queue.get_nowait()
            except queue.Empty:
                break
        if self.producer is not None and self.producer is not threading.current_thread():
            self.producer.join()
            self.producer = None


#: The statuses that a proxy sends when it lost the request or its answer. The component's control routes send none.
PROXY_FAILURE_STATUSES = frozenset({408, 502, 504})


class ComponentUnreachableError(InternalError, RuntimeError):
    """A control request ended without an answer from the component, so its result is unknown.

    The connection failed, or a proxy answered in place of the component (``PROXY_FAILURE_STATUSES``).
    """


class RemoteControl:
    """Blocking calls to the control routes of one engine group, or of the component itself.

    ``url`` is a group's base URL (``engine_group_url``) for the group's routes, or the component's base URL for
    the component's own routes, such as ``GET groups``. ``token`` is the component's control token. Each
    call sends one request under ``CONTROL_PATH`` and returns the decoded JSON
    answer; an HTTP error or an unreachable component raises ``RuntimeError``
    with the component's message. ``owner_sequence`` is None, or the positive serving-owner sequence that
    ``RemoteInferenceService.set_owner_sequence`` checked and set for pinned serving. When it is set, each call
    sends it in ``OWNER_SEQUENCE_HEADER``, and a component that knows a newer owner answers 412, which raises
    ``InferenceOwnerLostError``. The serialized state keeps only plain strings and an int, so a value crosses
    process boundaries to Reef's serving runtime; ``http_client`` is created lazily and excluded from pickles.
    """

    def __init__(self, url: str, token: str) -> None:
        if not url or not token:
            raise ValueError("a remote control client needs a component or engine group URL and the control token")
        self.url = url.rstrip("/")
        self.token = token
        self.owner_sequence: int | None = None
        self.http_client: httpx.Client | None = None
        self.http_lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        return {"url": self.url, "token": self.token, "owner_sequence": self.owner_sequence}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.url = state["url"]
        self.token = state["token"]
        self.owner_sequence = state["owner_sequence"]
        self.http_client = None
        self.http_lock = threading.Lock()

    def client(self) -> httpx.Client:
        existing = self.http_client
        if existing is not None:
            return existing
        with self.http_lock:
            if self.http_client is None:
                pooled = httpx.Client(
                    limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
                    follow_redirects=False,
                )
                atexit.register(pooled.close)
                self.http_client = pooled
            return self.http_client

    def close(self) -> None:
        with self.http_lock:
            client, self.http_client = self.http_client, None
        if client is not None:
            # The exit hook would keep the closed pool alive until the process ends.
            atexit.unregister(client.close)
            client.close()

    def call(
        self,
        method: str,
        route: str,
        *,
        payload: Mapping[str, Any] | None = None,
        upload_stream: Iterator[bytes] | None = None,
        query: Mapping[str, str] | None = None,
        timeout_s: float = CONTROL_TIMEOUT_S,
    ) -> Any:
        """Send one control request with a JSON ``payload`` or a chunked ``upload_stream``."""
        headers = {"Authorization": f"Bearer {self.token}"}
        if self.owner_sequence is not None:
            headers[OWNER_SEQUENCE_HEADER] = str(self.owner_sequence)
        content: bytes | Iterator[bytes] | None = None
        if upload_stream is not None:
            content = upload_stream
            headers["Content-Type"] = "application/x-tar"
        elif payload is not None:
            content = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        suffix = f"?{urlencode(query)}" if query else ""
        try:
            response = self.client().request(
                method,
                f"{self.url}{CONTROL_PATH}/{route}{suffix}",
                content=content,
                headers=headers,
                timeout=timeout_s,
            )
        except httpx.HTTPError as exc:
            raise ComponentUnreachableError(f"remote inference component at {self.url} is unreachable: {exc}") from exc
        if response.status_code >= 400:
            detail = response.text[:1000]
            if response.status_code == 412:
                raise InferenceOwnerLostError(f"remote inference owner was superseded: {detail}")
            message = f"remote inference {method} {route} returned {response.status_code}: {detail}"
            if response.status_code in PROXY_FAILURE_STATUSES:
                raise ComponentUnreachableError(message)
            raise RuntimeError(message)
        return json.loads(response.content or b"null")


class StagedUpload(StagedWeightLoad):
    """A full-weight upload that has sent every file and holds back the end of its request.

    The component unpacks the archive while it arrives, and takes its engines only after the end of the request. So
    the engines can serve while the files travel, and the end of the request starts the load. A request that stops
    before its end changes no engine, and the component deletes the files that it unpacked.

    Values: ``files`` have the ``"full"`` layout and become ``runtime_load_id``. ``thread`` runs the request.
    ``sent`` is set once every byte was sent, or the request ended. ``decided`` is set by ``load`` and by
    ``discard``; ``loading`` is True only after ``load``. ``error`` is the failure of an ended request, or None.
    Purpose: ``RemoteInferenceBackend.stage_weight_files`` returns it.
    """

    def __init__(self, backend: RemoteInferenceBackend, files: WeightFiles, runtime_load_id: str) -> None:
        self.backend = backend
        self.files = files
        self.runtime_load_id = runtime_load_id
        self.stream = TarUploadStream(files.path)
        self.sent = threading.Event()
        self.decided = threading.Event()
        self.loading = False
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self.run, name="reef-weight-upload", daemon=True)

    def start(self) -> None:
        """Send the files, and return once they are sent or the request failed."""
        self.thread.start()
        self.sent.wait()

    def body(self) -> Iterator[bytes]:
        yield from self.stream.iter_chunks()
        self.sent.set()
        self.decided.wait()
        if not self.loading:
            raise UploadAbortedError("the staged weights were discarded")

    def run(self) -> None:
        query = remote.weight_query("full", None, self.runtime_load_id)
        try:
            self.backend.control.call(*remote.WEIGHTS, upload_stream=self.body(), query=query)
        except Exception as exc:
            self.error = exc
        finally:
            self.stream.close()
            self.sent.set()

    def load(self) -> None:
        if self.decided.is_set():
            raise ReefError("a staged load ends once")
        # ``run`` stores the failure before it sets ``sent``, which ``start`` waited for.
        failed_before_load = self.error is not None
        self.loading = True
        self.decided.set()
        self.thread.join()
        if self.error is None:
            self.backend.full_load_id = self.runtime_load_id
            return
        if not failed_before_load and not isinstance(self.error, ComponentUnreachableError):
            raise self.error
        # The upload was lost, such as with a component that restarted or a proxy that closed the idle connection.
        # A load can repeat, so send the files again while the engines are paused.
        logger.warning("the staged weight upload failed; uploading the files again: %s", self.error)
        if not failed_before_load:
            # The component may have started the load, which leaves its engines uncertain. It loads nothing into such
            # engines, so replace them first. This raises while that load still runs.
            self.backend.recover()
        self.backend.load_weight_files(self.files, adapter_name=None, runtime_load_id=self.runtime_load_id)

    def discard(self) -> None:
        self.decided.set()
        self.stream.close()
        self.thread.join()


class RemoteInferenceBackend(InferenceBackend):
    """Receiver operations of a remote component, called over its control routes.

    ``load_weight_files`` packs the directory into a tar file on the control
    plane's node and uploads it; the component unpacks and loads it. With
    ``inference.remote.shared-filesystem``, full weights and adapters travel as
    their path instead, and the component reads them in place.
    ``recover`` also covers a component that restarted and so lost the
    engines of ``service``: it starts them again and initializes them with
    the last runtime load ID that ``initialize_version`` set. ``pause`` then
    has no engine to pause and returns, because the restarted engines start
    paused.

    ``full_load_id`` is the runtime load ID of the last full-weight load that the component confirmed to this
    object, or None. ``resume`` names it, so a load request that this object gave up cannot start to serve.
    """

    def __init__(self, control: RemoteControl, service: RemoteInferenceService) -> None:
        self.control = control
        self.service = service
        self.initial_version: str | None = None
        self.full_load_id: str | None = None

    def initialize_version(self, runtime_load_id: str) -> None:
        self.control.call(*remote.INITIALIZE, payload={"runtime_load_id": runtime_load_id})
        self.initial_version = runtime_load_id

    def inference_url(self) -> str:
        """The engine group's URL on the component, which forwards inference requests to the group's engines."""
        return self.control.url

    def runtime_load_ids(self) -> Sequence[str]:
        answer = self.control.call(*remote.LOAD_IDS)
        return remote.loaded_versions(answer)

    def pause(self) -> None:
        # A component that lost the engines runs none that generate; ``recover`` starts them paused.
        if self.service.engines_lost():
            return
        if self.service.request_pinning:
            health = self.control.call(*remote.HEALTH, timeout_s=HEALTH_TIMEOUT_S)
            if health.get("binding_uncertain") is True:
                return
            # The component bounds its drain, so a later answer is lost. The caller must not wait for it as for an upload.
            self.control.call(*remote.PAUSE, timeout_s=self.service.drain_timeout_s + PAUSE_MARGIN_S)
            return
        self.control.call(*remote.PAUSE)

    def resume(self) -> None:
        query = None if self.full_load_id is None else {"runtime_load_id": self.full_load_id}
        self.control.call(*remote.RESUME, query=query)

    def recover(self) -> int:
        if self.service.request_pinning:
            health = self.control.call(*remote.HEALTH, timeout_s=HEALTH_TIMEOUT_S)
            if health.get("binding_uncertain") is True:
                self.abort()
        if self.service.engines_lost():
            engines = self.service.restart_engines()
            if self.initial_version is not None:
                self.initialize_version(self.initial_version)
            return engines
        answer = self.control.call(*remote.RECOVER)
        replaced = remote.replaced_engines(answer)
        if self.service.request_pinning and replaced:
            # A fresh component-owned stack has a fresh upstream route; old engine survivors cannot join it.
            self.abort()
            engines = self.service.restart_engines()
            if self.initial_version is not None:
                self.initialize_version(self.initial_version)
            return engines
        return replaced

    def abort(self) -> None:
        """Stop generation: a pinning component retires its whole engine stack, any other aborts the requests."""
        if self.service.request_pinning:
            self.control.call(*remote.STOP)
        else:
            self.control.call(*remote.ABORT)

    def unload_adapter(self, name: str) -> None:
        self.control.call(*remote.unload_adapter(name))

    def load_weight_files(self, files: WeightFiles, *, adapter_name: str | None, runtime_load_id: str | None) -> None:
        if (adapter_name is None) != (files.layout == "full"):
            raise ValueError("an adapter name is given exactly for adapter weight files")
        if not files.path.is_dir():
            raise RuntimeError(f"weight files directory does not exist: {files.path}")
        query = remote.weight_query(files.layout, adapter_name, runtime_load_id)
        if self.service.settings.shared_filesystem:
            self.control.call(*remote.WEIGHTS, query={**query, "path": str(files.path.resolve())})
        else:
            stream = TarUploadStream(files.path)
            try:
                self.control.call(*remote.WEIGHTS, upload_stream=stream.iter_chunks(), query=query)
            finally:
                stream.close()
        if files.layout == "full":
            self.full_load_id = runtime_load_id

    def can_load_adapters_while_serving(self) -> bool:
        if not self.service.adapter_loads_while_serving:
            return False
        health = self.control.call(*remote.HEALTH, timeout_s=HEALTH_TIMEOUT_S)
        return health.get("binding_uncertain") is not True and not remote.engines_lost(health, self.service.instance)

    def binding_uncertain(self) -> bool:
        if not self.service.request_pinning:
            return False
        health = self.control.call(*remote.HEALTH, timeout_s=HEALTH_TIMEOUT_S)
        return health.get("binding_uncertain") is True

    def stage_weight_files(self, files: WeightFiles, *, runtime_load_id: str) -> StagedWeightLoad:
        if files.layout != "full":
            raise ValueError("only full weights are staged")
        if self.service.settings.shared_filesystem:
            return super().stage_weight_files(files, runtime_load_id=runtime_load_id)
        if not files.path.is_dir():
            raise RuntimeError(f"weight files directory does not exist: {files.path}")
        staged = StagedUpload(self, files, runtime_load_id)
        staged.start()
        return staged


class RemoteInferenceService(InferenceService):
    """Start the engines of one engine group on a remote component and control them over HTTP.

    ``group`` is the name of the engine group, which matches ``ENGINE_GROUP_NAME``; its routes are under
    ``engine_group_url(settings.url, group)``. ``start`` asks the component to start ``engine_config`` with the backend
    that ``engine`` names (``inference.backend``) on ``num_gpus`` GPUs, replacing the engines that
    the group runs, and returns a connection without a control executor. The component refuses the start when its
    other groups leave fewer than ``num_gpus`` GPUs free. Weight
    files reach the engines through :class:`RemoteInferenceBackend`.
    ``instance`` is the component process that runs the engines; the engines
    are lost when the component reports another process or no engines in the group
    (``engines_lost``), and ``restart_engines`` starts them again.
    ``close`` stops the group's engines.
    ``adapter_loads_while_serving`` is what the component's last start answer says
    (``remote.adapter_loads_while_serving``), and False before the first start.

    ``request_pinning`` separates weight serving from uses that claim no artifact binding. Serving of published
    weights always sets it
    (``RemoteServingRuntimeFactory``): the component then keeps each admitted request on the weights that the
    request selected. Startup requires the positive serving-owner sequence set by ``set_owner_sequence``, sends
    the pinning configuration to the component, and fails unless the component confirms it. A training
    deployment's rollout engines (``from_config``) leave it false, because the trainer synchronizes its own
    rollouts with its weight updates. Plain endpoints also leave it false and claim no artifact binding.
    ``request_pinning`` is a bool, ``weight_layout`` is "full" or "adapter", and ``drain_timeout_s`` is a positive,
    finite drain bound in seconds; construction raises ``ValueError`` for any other value. Only pinned startup
    sends the last two values, and the component checks them again.
    """

    def __init__(
        self,
        settings: RemoteInferenceSettings,
        *,
        engine: str,
        engine_config: Mapping[str, Any],
        num_gpus: int,
        control_token: str,
        request_pinning: bool = False,
        weight_layout: WeightLayout = "full",
        drain_timeout_s: float = 300.0,
        group: str = DEFAULT_ENGINE_GROUP,
    ) -> None:
        if not engine:
            raise ValueError("remote inference needs the engine backend that the component starts")
        if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus <= 0:
            raise ValueError("remote inference needs a positive num_gpus")
        if not isinstance(request_pinning, bool):
            raise ValueError("request_pinning must be a bool")
        if weight_layout not in WEIGHT_LAYOUTS:
            raise ValueError(f"weight_layout must be one of {WEIGHT_LAYOUTS}, not {weight_layout!r}")
        if (
            isinstance(drain_timeout_s, bool)
            or not isinstance(drain_timeout_s, (int, float))
            or not math.isfinite(drain_timeout_s)
            or drain_timeout_s <= 0
        ):
            raise ValueError("drain_timeout_s must be a positive, finite number of seconds")
        self.settings = settings
        self.engine = engine
        self.engine_config = dict(engine_config)
        self.num_gpus = num_gpus
        self.group = group
        self.control = RemoteControl(engine_group_url(settings.url, group), control_token)
        self.started = False
        self.closed = False
        self.instance: str | None = None
        self.adapter_loads_while_serving = False
        self.request_pinning = request_pinning
        self.weight_layout = weight_layout
        self.drain_timeout_s = drain_timeout_s

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Build the service from a training deployment's inference input.

        ``config`` has ``remote`` (the ``inference.remote`` section), ``engine``
        (the ``inference.backend`` name), ``engine_config`` (that backend's own
        input) and ``num_gpus``. The control token is read from this process's
        environment. The service does not request ``request_pinning``: these are a trainer's rollout engines, which
        serve no published weights. They run on one component, so a section with more than one component raises
        ``ValueError`` before anything reads a token or starts an engine.
        """
        settings = RemoteInferenceSettings.from_mapping(config["remote"])
        if len(settings.components) > 1:
            raise ValueError(
                "a trainer's rollout engines run on one inference component, so inference.remote.components names one"
            )
        return cls(
            settings,
            engine=config["engine"],
            engine_config=config["engine_config"],
            num_gpus=config["num_gpus"],
            control_token=settings.token(settings.control_token_env, os.environ),
        )

    def set_owner_sequence(self, sequence: int) -> None:
        """Set the store's ordered ownership fence; only production serving enables it."""
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
            raise ValueError("the serving-owner sequence must be positive")
        if self.request_pinning:
            self.control.owner_sequence = sequence

    def start(self, resources: InferenceResources | None = None) -> InferenceConnection:
        """Start the engines; ``resources`` are unused, since the component reserves its own GPUs."""
        if self.started or self.closed:
            raise RuntimeError("inference service can only be started once")
        self.restart_engines()
        self.started = True
        return InferenceConnection(None)

    def restart_engines(self) -> int:
        """Start the group's engines on the component, replacing any that the group runs; return their number."""
        if self.request_pinning and self.control.owner_sequence is None:
            raise RuntimeError("request pinning needs a serving-owner sequence before engine startup")
        payload = remote.EngineStart(
            self.engine,
            self.engine_config,
            self.num_gpus,
            self.request_pinning,
            self.weight_layout,
            self.drain_timeout_s,
        ).to_json()
        answer = self.control.call(
            *remote.START,
            payload=payload,
            timeout_s=self.settings.startup_timeout_s,
        )
        self.instance = remote.started_instance(answer, pinned=self.request_pinning)
        self.adapter_loads_while_serving = remote.adapter_loads_while_serving(answer)
        return max(1, self.num_gpus // int(self.engine_config.get("gpus_per_engine") or self.num_gpus))

    def engines_lost(self) -> bool:
        """Whether the component restarted or stopped the engines; raise for engines that failed."""
        if not self.started or self.closed:
            raise RuntimeError("remote inference service is not running")
        answer = self.control.call(*remote.HEALTH, timeout_s=HEALTH_TIMEOUT_S)
        return remote.engines_lost(answer, self.instance)

    def backend(self, connection: InferenceConnection) -> InferenceBackend:
        return RemoteInferenceBackend(self.control, self)

    def health_answer(self) -> Mapping[str, Any]:
        if not self.started or self.closed:
            raise RuntimeError("remote inference service is not running")
        answer = self.control.call(*remote.HEALTH, timeout_s=HEALTH_TIMEOUT_S)
        if remote.engines_lost(answer, self.instance):
            raise RuntimeError("the remote inference component restarted and runs none of this service's engines")
        return answer

    def check_health(self) -> None:
        answer = self.health_answer()
        if self.request_pinning and (
            answer.get("request_pinning") is not True or answer.get("binding_uncertain") is not False
        ):
            raise RuntimeError("the inference component needs binding recovery")

    def check_engines_health(self) -> None:
        """Verify the component still runs healthy engines, even when a failed operation quarantined bindings."""
        answer = self.health_answer()
        if self.request_pinning and (
            answer.get("request_pinning") is not True or answer.get("engines_healthy") is not True
        ):
            raise RuntimeError("the remote inference engines are unhealthy")

    def poll(self) -> None:
        self.check_health()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.started:
                self.control.call(*remote.STOP, timeout_s=HEALTH_TIMEOUT_S)
        finally:
            self.control.close()
