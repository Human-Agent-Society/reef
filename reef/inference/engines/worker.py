"""The worker that owns the serving engines of one inference service: weight loads, pauses, recovery and shutdown.

An engine integration (``reef.inference.engines.sglang``, ``reef.inference.engines.vllm``) launches its engines as Ray actors and
subclasses ``EngineWorker`` for the steps that differ between engines: starting the engines, the URL that serves
them, and relaunching dead ones. Every other operation is the same for each engine and lives here once.

Ray is imported inside the calls, so importing this module loads no Ray.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any

from reef.execution.lifecycle import release_after_failure
from reef.inference.engines.process import retire_engines
from reef.inference.engines.recovery import InferenceControl, InferenceEngineGroup

logger = logging.getLogger(__name__)

#: The longest wait, in seconds, for each live engine actor to answer a health check.
HEALTH_CHECK_SECONDS = 30.0


def failed_engine_slots(all_engines: Sequence[Any], *, timeout_seconds: float = HEALTH_CHECK_SECONDS) -> list[int]:
    """Return slot indices whose non-None engine actor fails ``check_health`` or times out."""
    import ray

    probe_errors = (ray.exceptions.RayError, RuntimeError, TimeoutError, OSError)
    pending: dict[Any, int] = {}
    failed: list[int] = []
    for index, engine in enumerate(all_engines):
        if engine is None:
            continue
        try:
            ref = engine.check_health.remote()
        except probe_errors as error:
            logger.warning("engine slot %d failed health check submission; retiring for recovery: %s", index, error)
            failed.append(index)
            continue
        pending[ref] = index
    if not pending:
        return sorted(failed)
    deadline = time.monotonic() + timeout_seconds
    while pending:
        remaining = max(0.0, deadline - time.monotonic())
        ready, _ = ray.wait(list(pending), num_returns=len(pending), timeout=remaining)
        if not ready:
            for index in pending.values():
                logger.warning("engine slot %d timed out during health check; retiring for recovery", index)
                failed.append(index)
            break
        for ref in ready:
            index = pending.pop(ref)
            try:
                ray.get([ref])
            except probe_errors as error:
                logger.warning("engine slot %d failed health check; retiring for recovery: %s", index, error)
                failed.append(index)
    return sorted(failed)


def gathered(calls: Iterable[Any], *, timeout_seconds: float | None = None) -> list[Any]:
    """The results of the Ray object references ``calls``, in their order. Raises the first call's error."""
    import ray

    references = list(calls)
    if timeout_seconds is None:
        return ray.get(references)
    return ray.get(references, timeout=timeout_seconds)


def refusal(result: Any) -> str | None:
    """The message of an engine answer that refused an operation, or None for any other answer.

    An engine refuses with a mapping whose ``success`` is False; its ``message``, when present, says why.
    """
    if isinstance(result, dict) and result.get("success") is False:
        return str(result.get("message", result))
    return None


class EngineWorker(ABC):
    """The engine actors of one inference service, and the operations of Reef's control contract on them.

    Values: ``engine_name`` is the engine's display name in errors, such as ``"SGLang"``. ``pause_mode`` is the
    engine's pause mode for a weight load, ``"in_place"`` or ``"retract"``. ``all_engines`` holds one slot per
    engine: an engine actor, or None for an engine that was retired and awaits recovery. ``closed`` is True after
    ``shutdown``. ``control`` serializes pause, resume, recovery and termination.

    Purpose: an integration's worker subclass makes it when the inference service starts its engines; the control
    actor of ``reef.inference.engines.control`` calls its operations, one at a time. A retracting pause leaves no
    reusable prefix-cache entry: each engine actor's ``pause_generation`` resets its own cache in that mode.

    A subclass sets the attributes that ``start_engines`` needs, then calls ``__init__``. When ``start_engines``
    raises, ``__init__`` shuts the worker down and raises the error again.
    """

    def __init__(self, engine_name: str, pause_mode: str) -> None:
        self.engine_name = engine_name
        self.pause_mode = pause_mode
        self.closed = False
        try:
            self.start_engines()
            self.control = InferenceControl(EngineSlots(self))
        except BaseException as failure:
            release_after_failure(failure, self.shutdown)
            raise

    @abstractmethod
    def start_engines(self) -> None:
        """Launch every engine and wait until each serves."""

    @property
    @abstractmethod
    def all_engines(self) -> list[Any]:
        """One slot per engine, as the class docstring defines; the same list on each read, changed in place."""

    @abstractmethod
    def relaunch_dead_engines(self) -> None:
        """Launch a new engine in each empty slot of ``all_engines``, serving the base model."""

    @abstractmethod
    def inference_url(self) -> str | None:
        """The URL that serves every engine, or None before the engines serve."""

    @abstractmethod
    def stop_router(self) -> None:
        """Stop the router processes that the worker launched beside its engines."""

    @property
    def engines(self) -> list[Any]:
        """The live engine actors, in slot order."""
        return [engine for engine in self.all_engines if engine is not None]

    def live_engines(self, operation: str) -> list[Any]:
        """Every engine actor when all slots are live; ``RuntimeError`` when any slot is empty for ``operation``."""
        engines = self.engines
        if not engines:
            raise RuntimeError(f"no {self.engine_name} engines can {operation}")
        if len(engines) < len(self.all_engines):
            raise RuntimeError(
                f"{len(self.all_engines) - len(engines)} of {len(self.all_engines)} {self.engine_name} "
                f"engines are down and cannot {operation}"
            )
        return engines

    def get_runtime_load_ids(self) -> list[str]:
        return gathered(engine.get_runtime_load_id.remote() for engine in self.engines)

    def load_adapter_from_disk(self, lora_name: str, lora_path: str, runtime_load_id: str | None = None) -> None:
        """Load one adapter directory into every engine and serve it as ``runtime_load_id``.

        The engines read the directory themselves. The caller lets no request name the adapter before this call
        returns, so no request observes an engine mid-load; requests of other adapters can run meanwhile. The
        ``runtime_load_id`` belongs to the engine, so such a request can report it too. ``RuntimeError`` when an
        engine refuses the adapter.
        """
        engines = self.live_engines("load an adapter")
        results = gathered(
            engine.load_lora_adapter_from_disk.remote(lora_name=lora_name, lora_path=lora_path) for engine in engines
        )
        for result in results:
            if (message := refusal(result)) is not None:
                raise RuntimeError(f"{self.engine_name} refused adapter {lora_name!r}: {message}")
        if runtime_load_id is not None:
            gathered(engine.set_runtime_load_id.remote(runtime_load_id) for engine in engines)

    def load_weights_from_disk(self, model_path: str, runtime_load_id: str | None = None) -> None:
        """Reload every engine's weights from a Hugging Face directory and serve them as ``runtime_load_id``.

        The engines read the directory themselves. Generation is already paused by the caller. ``RuntimeError``
        when an engine refuses the weights.
        """
        engines = self.live_engines("load weights")
        results = gathered(
            engine.update_weights_from_disk.remote(model_path=model_path, runtime_load_id=runtime_load_id)
            for engine in engines
        )
        for result in results:
            if (message := refusal(result)) is not None:
                raise RuntimeError(f"{self.engine_name} refused weights from {model_path!r}: {message}")

    def pause_generation_for_update(self) -> Any:
        return self.control.pause()

    def continue_generation_after_update(self) -> Any:
        return self.control.resume()

    def terminate_updatable_engines(self) -> int:
        return self.control.terminate()

    def updatable_engines(self) -> list[Any]:
        return self.engines

    def recover_updatable_engines(self) -> int:
        return self.control.recover()

    def check_health(self) -> None:
        """Raise if a live engine actor is unreachable or its server process stopped.

        Only live engines are probed. A None slot is an engine the worker already retired (an aborted weight
        update) and will replace through recovery; reporting it here again would turn an in-progress, recoverable
        publication into a deployment failure.
        """
        engines = self.engines
        if engines:
            gathered((engine.check_health.remote() for engine in engines), timeout_seconds=HEALTH_CHECK_SECONDS)

    def shutdown(self) -> None:
        """Retire every engine and stop the router. A second call does nothing."""
        if self.closed:
            return
        self.closed = True
        all_engines = self.all_engines
        retire_engines([engine for engine in all_engines if engine is not None])
        all_engines[:] = [None] * len(all_engines)
        self.stop_router()


class EngineSlots(InferenceEngineGroup):
    """The engine operations of ``InferenceControl`` on the slots of one ``EngineWorker``.

    Values: ``worker`` is the worker whose ``all_engines`` the operations read and change.
    """

    def __init__(self, worker: EngineWorker) -> None:
        self.worker = worker

    def retire_failed_slots(self) -> int:
        """Retire every non-None slot that fails ``check_health``, leaving it None; return how many were retired."""
        all_engines = self.worker.all_engines
        failed = failed_engine_slots(all_engines)
        if failed:
            retire_engines([all_engines[index] for index in failed])
            for index in failed:
                all_engines[index] = None
        return len(failed)

    def pause(self) -> Any:
        """Retire failed engine slots, then pause every remaining live engine in the worker's pause mode."""
        self.retire_failed_slots()
        engines = self.worker.engines
        return (
            []
            if not engines
            else gathered(engine.pause_generation.remote(self.worker.pause_mode) for engine in engines)
        )

    def resume(self) -> Any:
        return gathered(engine.continue_generation.remote() for engine in self.worker.engines)

    def recover(self) -> int:
        self.retire_failed_slots()
        dead = sum(engine is None for engine in self.worker.all_engines)
        if dead:
            self.worker.relaunch_dead_engines()
        return dead - sum(engine is None for engine in self.worker.all_engines)

    def require_live_slots(self) -> None:
        """Raise ``RuntimeError`` when any slot in ``worker.all_engines`` is ``None``."""
        all_engines = self.worker.all_engines
        missing = sum(engine is None for engine in all_engines)
        if missing:
            raise RuntimeError(
                f"{missing} of {len(all_engines)} {self.worker.engine_name} engine slots are empty after recovery"
            )

    def terminate(self) -> int:
        all_engines = self.worker.all_engines
        slots = [index for index, engine in enumerate(all_engines) if engine is not None]
        retire_engines([all_engines[index] for index in slots])
        for index in slots:
            all_engines[index] = None
        return len(slots)


__all__ = ["HEALTH_CHECK_SECONDS", "EngineSlots", "EngineWorker", "gathered", "refusal"]
