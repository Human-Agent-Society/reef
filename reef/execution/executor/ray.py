"""Ray actor lifecycle and RPC, with no tensor transport or training semantics."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from time import monotonic
from typing import Any

from reef.core.closing import CloseErrors
from reef.execution.executor.base import (
    ExecutorFuture,
    ExecutorLaunch,
    LaunchCancellation,
    SubmittingExecutor,
    WorkerSpec,
    check_rank,
    resolve_class,
)
from reef.execution.executor.failure import ExecutorFailedError, ExecutorFailure, ExecutorFailureListener, FailureState
from reef.execution.executor.ray_runtime import RayRuntimeLease, acquire_ray_runtime
from reef.execution.lifecycle import release_after_failure

#: How often a waiting future re-checks the executor for a terminal failure.
FAILURE_POLL_S = 0.1


def _require_ray() -> Any:
    import ray

    return ray


class RayExecutorFuture(ExecutorFuture):
    """One or more Ray object references, resolved under a deadline and failure watch."""

    def __init__(
        self,
        references: Any,
        *,
        timeout: float | None = None,
        failure_state: FailureState | None = None,
        rank: int | None = None,
        cancellation: LaunchCancellation | None = None,
    ) -> None:
        self._references = references
        self._timeout = timeout
        self._failure_state = failure_state
        self._rank = rank
        self.cancellation = cancellation

    def result(self, timeout: float | None = None) -> Any:
        ray = _require_ray()
        budget = self._timeout if timeout is None else timeout
        deadline = None if budget is None else monotonic() + budget

        def cancel_after_ready_check(cause: BaseException | None = None) -> None:
            refs = list(self._references) if isinstance(self._references, (list, tuple)) else [self._references]
            ready, _ = ray.wait(refs, num_returns=len(refs), timeout=0)
            if ready:
                ray.get(ready)
            if cause is not None:
                raise InterruptedError("executor launch cancelled") from cause
            raise InterruptedError("executor launch cancelled")

        while True:
            try:
                if self.cancellation is not None and self.cancellation.is_cancelled():
                    cancel_after_ready_check()
                remaining = None if deadline is None else max(0.0, deadline - monotonic())
                if self._failure_state is not None:
                    # Wake up regularly so a failure elsewhere in the group ends the wait.
                    self._failure_state.check()
                if self._failure_state is not None or self.cancellation is not None:
                    remaining = FAILURE_POLL_S if remaining is None else min(FAILURE_POLL_S, remaining)
                try:
                    return ray.get(self._references, timeout=remaining)
                except ray.exceptions.GetTimeoutError as exc:
                    if self.cancellation is not None and self.cancellation.is_cancelled():
                        cancel_after_ready_check(exc)
                    if deadline is not None and monotonic() >= deadline:
                        raise TimeoutError("executor RPC timed out; worker work may still be running") from exc
            except ray.exceptions.RayActorError as exc:
                if self._failure_state is None:
                    raise
                failure = ExecutorFailure("RayExecutor", f"Ray worker unavailable: {type(exc).__name__}", self._rank)
                self._failure_state.fail(failure)
                raise ExecutorFailedError(self._failure_state.failure or failure) from exc


def actor_options(config: ExecutorLaunch, spec: WorkerSpec) -> dict[str, Any]:
    """Ray actor options for one worker: executor defaults, per-worker overrides, node placement."""
    options = {"max_restarts": 0, "max_task_retries": 0, **config.options, **spec.options}
    if options["max_task_retries"] != 0:
        raise ValueError("RayExecutor requires max_task_retries=0 to avoid replaying mutating RPCs")
    if config.node_id is not None:
        if "scheduling_strategy" in options:
            raise ValueError("RayExecutor cannot combine node_id with a scheduling_strategy option")
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        options["scheduling_strategy"] = NodeAffinitySchedulingStrategy(node_id=config.node_id, soft=False)
    return options


class RayExecutor(SubmittingExecutor):
    """Launch Ray actors, or attach an existing group without taking ownership.

    Attached executors retain only configuration, actor handles, and lifecycle
    flags so they can travel between Ray processes with their parent objects.
    """

    def _init_executor(self) -> None:
        self._runtime_lease: RayRuntimeLease | None = None
        self._workers: tuple[Any, ...] = ()
        self._owned = True
        self._init_monitor_state()
        if not self.config.workers:
            return
        cancellation = self.config.cancellation
        ray = _require_ray()
        workers: list[Any] = []
        try:
            if cancellation is not None and cancellation.is_cancelled():
                raise InterruptedError("executor launch cancelled")
            self._runtime_lease = acquire_ray_runtime()
            for spec in self.config.workers:
                if cancellation is not None and cancellation.is_cancelled():
                    if workers:
                        self._ensure_open()
                        references = [worker.__ray_ready__.remote() for worker in workers]
                        RayExecutorFuture(
                            references,
                            timeout=0,
                            failure_state=self._failure_state,
                            cancellation=cancellation,
                        ).result()
                    raise InterruptedError("executor launch cancelled")
                options = actor_options(self.config, spec)
                concurrency_groups = options.pop("concurrency_groups", None)
                worker_cls = resolve_class(spec.worker_cls)
                actor_class = (
                    ray.remote(worker_cls)
                    if concurrency_groups is None
                    else ray.remote(concurrency_groups=concurrency_groups)(worker_cls)
                )
                workers.append(actor_class.options(**options).remote(*spec.args, **dict(spec.kwargs)))
            self._workers = tuple(workers)
            # Actor constructors run asynchronously. Readiness makes constructor
            # failures part of launch, so all already-created actors are freed.
            if cancellation is None:
                self.check_health(timeout=self.config.launch_timeout_s)
            else:
                self._ensure_open()
                references = [worker.__ray_ready__.remote() for worker in self._workers]
                RayExecutorFuture(
                    references,
                    timeout=self.config.launch_timeout_s,
                    failure_state=self._failure_state,
                    cancellation=cancellation,
                ).result()
            self._start_monitor()
        except BaseException as failure:
            actions: list[Callable[[], object]] = [partial(ray.kill, worker, no_restart=True) for worker in workers]
            if self._runtime_lease is not None:
                actions.append(self._runtime_lease.close)
            release_after_failure(failure, *actions)
            raise

    @classmethod
    def from_workers(cls, workers: Sequence[Any], *, owned: bool = False) -> RayExecutor:
        executor = cls(ExecutorLaunch(backend=cls))
        executor._workers = tuple(workers)
        executor._owned = owned
        return executor

    @property
    def workers(self) -> tuple[Any, ...]:
        """Actor handles for integrations that must pass them to a Ray library."""
        return self._workers

    # -- Serialization -----------------------------------------------------

    def _init_monitor_state(self) -> None:
        self._monitor_stop = threading.Event()
        self._monitor_lock = threading.Lock()
        self._monitor_thread: threading.Thread | None = None

    def __getstate__(self):
        # Threads, the runtime lease, and launch cancellation belong to the launching process.
        state = {
            key: value
            for key, value in self.__dict__.items()
            if key not in ("_monitor_stop", "_monitor_lock", "_monitor_thread", "_runtime_lease")
        }
        if state["config"].cancellation is not None:
            state["config"] = replace(state["config"], cancellation=None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._runtime_lease = None
        self._init_monitor_state()

    # -- Failure monitoring ------------------------------------------------

    def register_failure_listener(self, listener: ExecutorFailureListener) -> None:
        super().register_failure_listener(listener)
        self._start_monitor()

    def _start_monitor(self) -> None:
        with self._monitor_lock:
            if self._closed or not self._workers or self._monitor_thread is not None:
                return
            self._monitor_thread = threading.Thread(target=self._monitor_workers, daemon=True, name="reef-ray-monitor")
            self._monitor_thread.start()

    def _monitor_workers(self) -> None:
        ray = _require_ray()
        try:
            pending = {worker.__ray_ready__.remote(): rank for rank, worker in enumerate(self._workers)}
            while not self._monitor_stop.wait(0.2):
                if self.failure is not None:
                    self.shutdown()
                    return
                ready, _ = ray.wait(list(pending), num_returns=len(pending), timeout=0.2)
                for ref in ready:
                    rank = pending.pop(ref)
                    try:
                        ray.get(ref)
                    except Exception as exc:
                        # A queued health RPC timing out is NOT worker death.
                        # Completed health requests only fail on actor/runtime failure.
                        self._fail(f"Ray worker unavailable: {type(exc).__name__}", rank=rank)
                        self.shutdown()
                        return
                    if not self._monitor_stop.is_set():
                        pending[self._workers[rank].__ray_ready__.remote()] = rank
        except Exception as exc:
            if not self._monitor_stop.is_set():
                self._fail(f"Ray monitor unavailable: {type(exc).__name__}")
                self.shutdown()

    # -- RPC ----------------------------------------------------------------

    def _submit(
        self, rank: int, method: str, args: tuple[Any, ...], kwargs: dict[str, Any], timeout: float | None
    ) -> ExecutorFuture:
        check_rank(rank, len(self._workers))
        # Ray's actor-method protocol is dynamic; keep .remote() at this edge.
        reference = getattr(self._workers[rank], method).remote(*args, **kwargs)
        return RayExecutorFuture(reference, timeout=timeout, failure_state=self._failure_state, rank=rank)

    def _submit_all(
        self,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        timeout: float | None,
        *,
        concurrency_group: str | None = None,
    ) -> ExecutorFuture:
        references = []
        for worker in self._workers:
            actor_method = getattr(worker, method)
            if concurrency_group is not None:
                actor_method = actor_method.options(concurrency_group=concurrency_group)
            references.append(actor_method.remote(*args, **kwargs))
        return RayExecutorFuture(references, timeout=timeout, failure_state=self._failure_state)

    def check_health(self, timeout: float | None = None) -> None:
        self.collective_rpc("__ray_ready__", timeout=timeout)

    def collective_rpc_in_group(
        self,
        method: str,
        concurrency_group: str,
        *,
        timeout: float | None = None,
    ) -> list[Any]:
        """Invoke ``method`` on all workers inside ``concurrency_group`` and wait for results."""
        self._ensure_open()
        return self._submit_all(method, (), {}, timeout, concurrency_group=concurrency_group).result()

    def shutdown(self) -> None:
        with self._monitor_lock:
            if self._closed:
                return
            self._closed = True
            self._monitor_stop.set()
            self._failure_state.close()
        if self._monitor_thread is not None and self._monitor_thread is not threading.current_thread():
            self._monitor_thread.join(timeout=2)
        try:
            if self._owned and self._workers:
                self._kill_workers()
        finally:
            if self._runtime_lease is not None:
                self._runtime_lease.close()

    def _kill_workers(self) -> None:
        ray = _require_ray()
        errors = CloseErrors()
        for worker in self._workers:
            errors.attempt(ray.kill, worker, no_restart=True)
        errors.raise_first()
