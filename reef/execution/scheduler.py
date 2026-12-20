"""Shared async rollout scheduler with separate sandbox and model-call limits and one HTTP session."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import math
from collections.abc import Awaitable, Callable, Coroutine, Hashable
from dataclasses import dataclass
from typing import Any, TypeVar

import aiohttp

T = TypeVar("T")


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_non_negative_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def _require_positive_finite(value: object, name: str) -> float:
    number = _require_non_negative_finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


@dataclass(frozen=True)
class SchedulerStats:
    """Snapshot of scheduler concurrency and terminal task counts."""

    active_sandboxes: int
    active_model_calls: int
    queued_sandboxes: int
    queued_model_calls: int
    completed: int
    failed: int
    cancelled: int


class AsyncRolloutScheduler:
    """Run sandbox operations and model calls on one event loop with independent limits.

    Sandbox slots and model-call slots use separate semaphores so slow sandboxes never starve model calls and
    model-call backpressure never blocks sandbox cleanup. All model calls share one ``aiohttp.ClientSession`` pool.

    When ``sandbox_semaphore`` is supplied, each sandbox operation acquires both the local ``max_sandboxes``
    semaphore and ``sandbox_semaphore``, so at most ``min(max_sandboxes, external_permits)`` sandboxes run
    concurrently in this scheduler.
    """

    def __init__(
        self,
        *,
        max_sandboxes: int,
        max_model_calls: int,
        request_timeout_seconds: float = 60.0,
        sandbox_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self.max_sandboxes = _require_positive_int(max_sandboxes, "max_sandboxes")
        self.max_model_calls = _require_positive_int(max_model_calls, "max_model_calls")
        self.request_timeout_seconds = _require_positive_finite(request_timeout_seconds, "request_timeout_seconds")
        if sandbox_semaphore is not None and not isinstance(sandbox_semaphore, asyncio.Semaphore):
            raise TypeError(
                f"sandbox_semaphore must be an asyncio.Semaphore or None, got {type(sandbox_semaphore).__name__}"
            )
        self._sandbox_semaphore = asyncio.Semaphore(self.max_sandboxes)
        self._external_sandbox_semaphore = sandbox_semaphore
        self._model_call_semaphore = asyncio.Semaphore(self.max_model_calls)
        self._session: aiohttp.ClientSession | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._once_tasks: dict[Hashable, asyncio.Task[Any]] = {}
        self._counted_cancels: set[asyncio.Task[Any]] = set()
        self._admitted: contextvars.ContextVar[bool] = contextvars.ContextVar("reef_scheduler_admitted", default=False)
        self._draining = False
        self._cancelling = False
        self._closed = False
        self._idle_waiters: set[asyncio.Event] = set()
        self._active_sandboxes = 0
        self._active_model_calls = 0
        self._queued_sandboxes = 0
        self._queued_model_calls = 0
        self._completed = 0
        self._failed = 0
        self._cancelled = 0

    @property
    def draining(self) -> bool:
        """Whether the scheduler has stopped accepting new work."""
        return self._draining

    async def open(self) -> aiohttp.ClientSession:
        """Create (or return) the shared ``aiohttp.ClientSession`` bounded by ``max_model_calls``."""
        if self._closed:
            raise RuntimeError("scheduler is closed")
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=self.max_model_calls)
            timeout = aiohttp.ClientTimeout(total=self.request_timeout_seconds)
            self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._session

    async def close(self) -> None:
        """Close the shared HTTP session if it is open."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def __aenter__(self) -> AsyncRolloutScheduler:
        await self.open()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    def begin_drain(self) -> None:
        """Stop accepting new work while allowing in-flight operations to finish."""
        self._draining = True

    def submit(self, coro: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        """Schedule a tracked task on the current loop; refuse once draining."""
        if self._closed:
            coro.close()
            raise RuntimeError("scheduler is closed")
        if self._draining:
            coro.close()
            raise RuntimeError("scheduler is draining")

        started = False

        async def _run_admitted() -> T:
            nonlocal started
            started = True
            token = self._admitted.set(True)
            try:
                return await coro
            finally:
                self._admitted.reset(token)

        def _on_done(done_task: asyncio.Task[T]) -> None:
            if not started and done_task.cancelled():
                coro.close()
            self._task_done(done_task)

        task = asyncio.create_task(_run_admitted())
        self._tasks.add(task)
        task.add_done_callback(_on_done)
        return task

    def _add_task(self, task: asyncio.Task[Any]) -> None:
        self._tasks.add(task)
        if self._cancelling and task.cancelling() == 0:
            task.cancel()

    def _discard_task(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not self._tasks:
            for waiter in self._idle_waiters:
                waiter.set()

    async def _wait_until_idle(self, seconds: float, idle_event: asyncio.Event) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        while self._tasks:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            idle_event.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(idle_event.wait(), timeout=remaining)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._discard_task(task)
        if not task.cancelled():
            task.exception()
        was_counted = task in self._counted_cancels
        self._counted_cancels.discard(task)
        if task.cancelled() and not was_counted:
            self._cancelled += 1

    def submit_sandbox(self, fn: Callable[[], Awaitable[T]]) -> asyncio.Task[T]:
        """Admit and schedule one sandbox operation immediately; refuse once draining."""
        if self._closed:
            raise RuntimeError("scheduler is closed")
        if self._draining:
            raise RuntimeError("scheduler is draining")
        return self.submit(self._run_sandbox(fn))

    async def run_sandbox_once(self, key: Hashable, fn: Callable[[], Awaitable[T]]) -> T:
        """Run ``fn`` under ``max_sandboxes`` once per ``key`` and share its task among callers.

        Cancelling a caller does not cancel the shared task. If the shared task itself is cancelled
        (for example during ``drain``), it is removed from the cache so it does not poison future calls.
        """
        existing = self._once_tasks.get(key)
        if existing is None or existing.cancelled():
            task = self.submit_sandbox(fn)

            def _evict_if_cancelled(done_task: asyncio.Task[Any]) -> None:
                if done_task.cancelled() and self._once_tasks.get(key) is done_task:
                    self._once_tasks.pop(key, None)

            task.add_done_callback(_evict_if_cancelled)
            self._once_tasks[key] = task
            existing = task
        return await asyncio.shield(existing)

    def submit_model_call(self, fn: Callable[[aiohttp.ClientSession], Awaitable[T]]) -> asyncio.Task[T]:
        """Admit and schedule one model call immediately; refuse once draining."""
        if self._closed:
            raise RuntimeError("scheduler is closed")
        if self._draining:
            raise RuntimeError("scheduler is draining")
        return self.submit(self._run_model_call(fn))

    async def run_sandbox(self, fn: Callable[[], Awaitable[T]]) -> T:
        """Run one sandbox operation under ``max_sandboxes`` without consuming a model-call slot."""
        if self._closed:
            raise RuntimeError("scheduler is closed")
        current = asyncio.current_task()
        if current in self._tasks or self._admitted.get():
            added_child = current is not None and current not in self._tasks
            if added_child and current is not None:
                self._add_task(current)
            try:
                return await self._run_sandbox(fn)
            finally:
                if added_child and current is not None:
                    self._discard_task(current)
                    self._counted_cancels.discard(current)
        if self._draining:
            raise RuntimeError("scheduler is draining")
        return await self.submit(self._run_sandbox(fn))

    async def _run_sandbox(self, fn: Callable[[], Awaitable[T]]) -> T:
        self._queued_sandboxes += 1
        acquired = False
        try:
            async with contextlib.AsyncExitStack() as stack:
                await stack.enter_async_context(self._sandbox_semaphore)
                if self._external_sandbox_semaphore is not None:
                    await stack.enter_async_context(self._external_sandbox_semaphore)
                self._queued_sandboxes -= 1
                acquired = True
                self._active_sandboxes += 1
                try:
                    result = await fn()
                except Exception:
                    self._failed += 1
                    raise
                else:
                    self._completed += 1
                    return result
                finally:
                    self._active_sandboxes -= 1
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None:
                self._counted_cancels.add(current)
            self._cancelled += 1
            raise
        finally:
            if not acquired:
                self._queued_sandboxes -= 1

    async def run_model_call(self, fn: Callable[[aiohttp.ClientSession], Awaitable[T]]) -> T:
        """Run one model call under ``max_model_calls`` using the shared ``aiohttp.ClientSession``."""
        if self._closed:
            raise RuntimeError("scheduler is closed")
        current = asyncio.current_task()
        if current in self._tasks or self._admitted.get():
            added_child = current is not None and current not in self._tasks
            if added_child and current is not None:
                self._add_task(current)
            try:
                return await self._run_model_call(fn)
            finally:
                if added_child and current is not None:
                    self._discard_task(current)
                    self._counted_cancels.discard(current)
        if self._draining:
            raise RuntimeError("scheduler is draining")
        return await self.submit(self._run_model_call(fn))

    async def _run_model_call(self, fn: Callable[[aiohttp.ClientSession], Awaitable[T]]) -> T:
        session = await self.open()
        self._queued_model_calls += 1
        acquired = False
        try:
            async with self._model_call_semaphore:
                self._queued_model_calls -= 1
                acquired = True
                self._active_model_calls += 1
                try:
                    result = await fn(session)
                except Exception:
                    self._failed += 1
                    raise
                else:
                    self._completed += 1
                    return result
                finally:
                    self._active_model_calls -= 1
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None:
                self._counted_cancels.add(current)
            self._cancelled += 1
            raise
        finally:
            if not acquired:
                self._queued_model_calls -= 1

    async def drain(self, grace_seconds: float, *, cancel_timeout_seconds: float = 5.0) -> bool:
        """Stop admissions, wait up to ``grace_seconds`` for tracked tasks, cancel stragglers, and close HTTP.

        The cancellation cleanup wait is bounded by ``cancel_timeout_seconds``. Tasks that still do not exit
        remain tracked in ``self._tasks`` until they finish. The HTTP session is closed even if ``drain`` is
        cancelled.
        """
        grace = _require_non_negative_finite(grace_seconds, "grace_seconds")
        cancel_timeout = _require_non_negative_finite(cancel_timeout_seconds, "cancel_timeout_seconds")
        self.begin_drain()
        drained_cleanly = True
        idle_event = asyncio.Event()
        self._idle_waiters.add(idle_event)
        try:
            await self._wait_until_idle(grace, idle_event)
            if self._tasks:
                drained_cleanly = False
                self._cancelling = True
                for task in list(self._tasks):
                    if task.cancelling() == 0:
                        task.cancel()
                await self._wait_until_idle(cancel_timeout, idle_event)
        finally:
            self._idle_waiters.discard(idle_event)
            self._closed = True
            await self.close()
        return drained_cleanly

    def stats(self) -> SchedulerStats:
        """Return a snapshot of current concurrency and outcome counters."""
        return SchedulerStats(
            active_sandboxes=self._active_sandboxes,
            active_model_calls=self._active_model_calls,
            queued_sandboxes=self._queued_sandboxes,
            queued_model_calls=self._queued_model_calls,
            completed=self._completed,
            failed=self._failed,
            cancelled=self._cancelled,
        )


__all__ = ["AsyncRolloutScheduler", "SchedulerStats"]
