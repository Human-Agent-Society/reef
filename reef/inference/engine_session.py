"""Acquisition, health watcher lifetime and shutdown of a saved-weight runtime's engines."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from reef.inference.engine_contracts import InferenceBackend
from reef.protocol.base import ReefError


@dataclass(frozen=True)
class OpenedEngines:
    """Engines that inference took: ``backend`` drives them, and ``attached`` is whether they ran already, under the
    weights and versions that a former inference worker gave them; false for engines that ``open`` started.

    Purpose: ``ServingEngines.open`` makes it; ``EngineSession.open`` reads it.
    """

    backend: InferenceBackend
    attached: bool

    def __post_init__(self) -> None:
        if not isinstance(self.backend, InferenceBackend):
            raise TypeError("opened engines need an InferenceBackend")
        if not isinstance(self.attached, bool):
            raise TypeError("attached is a bool")


class ServingEngines(ABC):
    """The engines of a serving runtime, which only the inference worker opens.

    Values: ``base_url`` is the engines' HTTP(S) address, known without opening them. ``open`` attaches to the
    engines that run, or starts them when none run (``OpenedEngines``). A runtime takes the engines of one
    successful ``open``. After an ``open`` that raised, the runtime may call it again, and that call must give
    engines in a known state: ``ComponentEngines`` then starts a new stack in place of a half-started one.
    ``check_health`` raises when the engines failed; the runtime calls it on a schedule after ``open``.
    ``request_pinning`` declares that the engines' receiver protects each request's weights.
    ``close`` releases what ``open`` took and stops no engine that serves requests.

    Purpose: a ``SavedWeightServingRuntime`` holds one and opens it in ``InferenceRuntime.open``. A process that
    runs no inference worker never opens it, so it only sends requests to ``base_url``.
    """

    @property
    @abstractmethod
    def base_url(self) -> str: ...

    @property
    def request_pinning(self) -> bool:
        """Whether the engines' receiver keeps each admitted request on the weights that the request selected.

        True declares all of the following; a ``SavedWeightServingRuntime`` refuses engines that do not declare it.
        The receiver admits a request only under a model name that the engines serve now, and refuses any other
        name before generation. Before the engines pause, load weights or unload an adapter, every admitted request
        has ended, also one whose client disconnected. When the receiver cannot confirm that a generation ended, it
        admits nothing until the engines are replaced. ``InferenceBackend.recover`` replaces every engine or none.
        The default declares nothing: an implementation returns True only for a receiver that enforces these rules.
        """
        return False

    def set_owner_sequence(self, sequence: int) -> None:
        """Set the durable serving-owner sequence for a receiver that fences control calls."""
        return

    @abstractmethod
    def open(self) -> OpenedEngines: ...

    @abstractmethod
    def check_health(self) -> None:
        """Raise when the engines failed."""

    def check_engines_health(self) -> None:
        """Raise when the engines themselves failed, even if the receiver quarantined its bindings."""
        self.check_health()

    def close(self) -> None:
        """Release what ``open`` took; the default holds nothing."""
        return


@dataclass(frozen=True)
class WatchedEngines:
    """The ready backend and its started health thread, published together by ``EngineSession.open``."""

    backend: InferenceBackend
    watcher: threading.Thread


class EngineSession:
    """Resources held by one saved-weight serving runtime.

    ``engines_open`` records the obligation to close the engines, including after a partial start.
    ``running`` is available only after startup and remains available until the engines close.
    The runtime shares ``lock`` for changes to the engines and bindings. Its watcher waits on
    ``stopping`` between health checks and checks it again under the lock before any recovery.
    """

    def __init__(self, engines: ServingEngines) -> None:
        self.engines = engines
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.engines_open = False
        self.running: WatchedEngines | None = None

    @property
    def backend(self) -> InferenceBackend:
        """The backend of the current successful open, including while a load is in progress."""
        running = self.running
        if running is None:
            raise ReefError(
                "the serving runtime is not open: only the inference worker, which opens it, changes the engines"
            )
        return running.backend

    def open(
        self,
        version: str,
        prepare: Callable[[OpenedEngines], None],
        watcher: threading.Thread,
    ) -> None:
        """Open once, retrying the whole startup with a fresh, unstarted watcher after a failed attempt."""
        with self.lock:
            if self.stopping.is_set():
                raise ReefError("the serving runtime shut down")
            if self.running is not None:
                return
            opened = self.engines.open()
            self.engines_open = True
            if not opened.attached:
                opened.backend.initialize_version(version)
            prepare(opened)
            watcher.start()
            # A failed thread start leaves nothing joinable and must never count as a successful open.
            self.running = WatchedEngines(opened.backend, watcher)

    def shutdown(self) -> None:
        """Stop the watcher before releasing the engines. A failed close can be retried."""
        self.stopping.set()
        # Wait for any concurrent start, then release the lock so a pending recovery can observe the stop.
        with self.lock:
            running = self.running
        if running is not None:
            running.watcher.join()
        with self.lock:
            if self.engines_open:
                self.engines.close()
                self.engines_open = False
                self.running = None
