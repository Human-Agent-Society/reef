"""Process stack lifecycle and readiness orchestration for ``reef serve``.

Coordinates executor creation, dependency-ordered startup, log draining,
exit monitoring, and reverse-order shutdown.
"""

from __future__ import annotations

import codecs
import copy
import json
import os
import signal
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

from reef.core.config import interpolate_config
from reef.deploy.execution import process_executor_config, process_executor_selection
from reef.deploy.process import DEFAULT_GRACE_TIMEOUT_SECONDS, log_status
from reef.execution.executor.base import Executor, LaunchCancellation
from reef.execution.executor.config import ExecutorSelection, role_executor_settings, select_executor
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.ray_runtime import RayRuntimeLease, acquire_ray_runtime
from reef.execution.lifecycle import release_after_failure
from reef.routing.managed.containers import ContainerCommandError
from reef.routing.managed.deployment_controller import RoutingDeploymentController
from reef.routing.managed.deployment_controller_policy import RoutingDeploymentError
from reef.routing.managed.policy import RouterPolicyError
from reef.routing.managed.reef_lifecycle_client import RoutingControlError
from reef.routing.managed.registry import RoutingOwnershipError

_WATCHDOG_INTERVAL = 5


class StackLaunchCancellation(LaunchCancellation):
    """Observes a stack's stop intent during executor construction without signal-handler locks."""

    def __init__(self, stack: _Stack) -> None:
        self.stack = stack

    def is_cancelled(self) -> bool:
        return self.stack._stopping.is_set() or self.stack.stop_requested

    def is_forced(self) -> bool:
        return bool(self.stack.force_stop_requested)


class _Stack:
    """Dependency orchestration over Executor RPCs, independent of placement.

    ``routing_controller`` is None for an ordinary deployment, which keeps its behavior unchanged. Otherwise
    the stack begins router startup in the background (``begin_start``) before it launches the processes, so
    the router may still be starting while they launch; once they are ready, ``complete_start`` joins that
    startup and opens admission. The stack ticks the controller while running, forwards stop intent to it,
    and shuts it down before the executors. Controller shutdown releases its registry lock. The outer
    orchestrator releases the separate control directory after the executors of the processes shut down.

    ``listeners`` maps a process name to the listening socket that the process inherits and serves on; the
    process's executor owns and closes the socket from the time it is created.
    """

    def __init__(
        self,
        config: dict[str, Any],
        processes: Sequence[dict[str, Any]],
        run_dir: Path,
        ready_timeout_default: int,
        config_path: str | Path,
        source_root: Path | None = None,
        routing_controller: RoutingDeploymentController | None = None,
        listeners: Mapping[str, socket.socket] | None = None,
    ) -> None:
        self.config = copy.deepcopy(config)
        self.listeners = dict(listeners or {})
        self.processes = processes
        self.run_dir = run_dir
        self.ready_timeout_default = ready_timeout_default
        self.config_path = Path(config_path)
        # Where the recipe cookbook lives (see ``recipe_source_root``); every process gets it on ``PYTHONPATH``.
        self.source_root = source_root
        self.routing_controller = routing_controller
        self._executors: dict[str, Executor] = {}
        self._log_offsets: dict[str, int] = {}
        self.log_decoders: dict[str, codecs.IncrementalDecoder] = {}
        self.log_locks: dict[str, threading.Lock] = {}
        self._stopping = threading.Event()
        self._unexpected_exit = threading.Event()
        self._closed = False
        self.stop_requested = False
        self.force_stop_requested = False
        self._ray_runtime: RayRuntimeLease | None = None

    def _is_alive(self, name: str) -> bool:
        executor = self._executors.get(name)
        if executor is None:
            return False
        status = executor.rpc(0, "status", timeout=10)
        return name in status and status[name] is None

    def _drain_log(self, name: str, *, final: bool = False) -> None:
        executor = self._executors[name]
        # Shutdown can overlap the watchdog's last RPC. Only one reader can advance this process's offset.
        with self.log_locks.setdefault(name, threading.Lock()):
            offset = self._log_offsets.get(name, 0)
            decoder = self.log_decoders.setdefault(name, codecs.getincrementaldecoder("utf-8")("replace"))
            # Drain through the first observed end. A busy writer cannot keep a watchdog pass alive forever.
            end = None
            while end is None or offset < end:
                chunk, size = executor.rpc(0, "read_log", args=(name, offset), timeout=10)
                if end is None:
                    end = size
                if not chunk:
                    break
                with (self.run_dir / f"{name}.log").open("ab") as handle:
                    handle.write(chunk)
                offset += len(chunk)
                self._log_offsets[name] = offset
                # A code point can straddle two chunks or two polls. The mirror survives a terminal hangup.
                with suppress(OSError, ValueError):
                    print(decoder.decode(chunk), end="", flush=True)
            if final:
                with suppress(OSError, ValueError):
                    print(decoder.decode(b"", final=True), end="", flush=True)

    def _wait_ready(self, process: Mapping[str, Any], executor: Executor, deadline: float) -> None:
        """Wait until the process is ready. A process that had to wait as a standby gets its whole timeout again from
        the end of that wait, because the length of the wait says nothing about its own start."""
        timeout = process.get("ready_timeout", self.ready_timeout_default)
        standby_reported = False
        while not self._stopping.is_set() and not self.stop_requested:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"process {process['name']!r} did not become ready within {timeout}s")
            try:
                ready = executor.rpc(
                    0, "probe", args=(process["name"], min(5, remaining)), timeout=min(5, remaining) + 2
                )
            except Exception as failure:
                # A failed probe can be the first observation of a child's exit.
                # Preserve its last output without replacing the startup error.
                release_after_failure(failure, partial(self._drain_log, process["name"]))
                raise
            self._drain_log(process["name"])
            if ready:
                return
            since_standby = executor.rpc(0, "seconds_since_standby", args=(process["name"],), timeout=10)
            if since_standby is not None:
                deadline = max(deadline, time.monotonic() - since_standby + float(timeout))
                if not standby_reported:
                    log_status(f"{process['name']}: standby, until no other instance holds the control lease")
                    standby_reported = True
            self._stopping.wait(min(0.25, max(0, deadline - time.monotonic())))
        raise InterruptedError("stack stopped during startup")

    def _prepare_processes(self, processes: Sequence[dict[str, Any]]) -> None:
        # Only prepare eligible processes: an explicitly managed Ray head may
        # itself be an upstream dependency. Placement does not load models.
        selections = [process_executor_selection(self.config, process) for process in processes]
        ray_processes = any(
            issubclass(Executor.get_class(selection.settings.backend), RayExecutor) for selection in selections
        )
        ray_roles = any(
            select_executor(role_executor_settings(self.config, role), role=role).settings.backend == "ray"
            for role in ("training", "rollout")
            if role in self.config.get("execution", {})
        )
        if processes and self._ray_runtime is None and (ray_processes or ray_roles):
            address = os.environ.get("RAY_ADDRESS") or self.config.get("reef", {}).get("ray_address")
            address = interpolate_config(self.config, address) if address else None
            # Local Slime drivers connect to an explicitly supplied cluster
            # themselves, after their dependencies (possibly a Ray head) are ready.
            # Without an address, own one runtime without reserving driver GPUs.
            if ray_processes or not address or address == "local":
                on_main_thread = threading.current_thread() is threading.main_thread()
                previous_sigterm = signal.getsignal(signal.SIGTERM) if on_main_thread else None
                try:
                    self._ray_runtime = acquire_ray_runtime(address)
                finally:
                    # ray.init() replaces the driver's SIGTERM handler.
                    if on_main_thread and previous_sigterm is not None:
                        signal.signal(signal.SIGTERM, previous_sigterm)
                address = self._ray_runtime.address
                if self._stopping.is_set() or self.stop_requested:
                    raise InterruptedError("stack stopped during startup")
            self.config.setdefault("reef", {})["ray_address"] = address
        # Publish all eligible endpoints before any of their processes start.
        for process, selection in zip(processes, selections, strict=True):
            if self._stopping.is_set() or self.stop_requested:
                raise InterruptedError("stack stopped during startup")
            self._prepare_process(process, selection)

    def _prepare_process(self, process: Mapping[str, Any], selection: ExecutorSelection) -> None:
        name = process["name"]
        for dependency in process.get("depends_on") or []:
            if not self._is_alive(dependency):
                raise RuntimeError(f"process {name!r} requires healthy dependency {dependency!r}")
        log_status(f"{name}: executor={selection.settings.backend} ({selection.reason})")
        address = self.config.get("reef", {}).get("ray_address")
        if address:
            process = {**process, "env": {"RAY_ADDRESS": address, **process.get("env", {})}}
        executor = Executor.create(
            process_executor_config(
                self.config,
                process,
                self.run_dir / name,
                self.ready_timeout_default,
                self.config_path,
                selection=selection,
                source_root=self.source_root,
                listener=self.listeners.pop(name, None),
                cancellation=StackLaunchCancellation(self),
            )
        )
        # Register immediately: prepare/start/readiness failures must release it.
        self._executors[name] = executor
        info = executor.rpc(0, "describe", timeout=30)
        endpoint = process.get("endpoint")
        if endpoint:
            host = interpolate_config(self.config, process.get("advertise_host", info["host"]))
            host = f"[{host}]" if ":" in host and not host.startswith("[") else host
            endpoint = interpolate_config(self.config, endpoint).replace("{host}", host)
            self.config.setdefault("endpoints", {})[name] = endpoint

    def _start_process(self, process: Mapping[str, Any], config: dict[str, Any]) -> None:
        name = process["name"]
        executor = self._executors[name]
        if self._stopping.is_set() or self.stop_requested:
            raise InterruptedError("stack stopped during startup")
        executor.rpc(0, "prepare", args=(config,), timeout=30)
        if self._stopping.is_set() or self.stop_requested:
            raise InterruptedError("stack stopped during startup")
        deadline = time.monotonic() + float(process.get("ready_timeout", self.ready_timeout_default))
        executor.rpc(0, "start", timeout=30)
        info = executor.rpc(0, "describe", timeout=30)
        with (self.run_dir / f"{name}.worker.json").open("w") as handle:
            json.dump(info, handle)
        self._wait_ready(process, executor, deadline)
        endpoint = config.get("endpoints", {}).get(name)
        log_status(f"{name}: ready" + (f" at {endpoint}" if endpoint else ""))

    def start(self) -> None:
        try:
            if self.routing_controller is not None:
                self.routing_controller.begin_start()
            # Launch/readiness tasks never mutate the deployment config. The
            # coordinator alone publishes addresses and unlocks dependents.
            with ThreadPoolExecutor(max_workers=max(1, len(self.processes)), thread_name_prefix="reef-start") as pool:
                try:
                    pending = list(self.processes)
                    running: dict[Future[None], str] = {}
                    ready: set[str] = set()
                    while pending or running:
                        if self._stopping.is_set() or self.stop_requested:
                            raise InterruptedError("stack stopped during startup")
                        eligible = [svc for svc in pending if ready.issuperset(svc.get("depends_on", []))]
                        self._prepare_processes(eligible)
                        for process in eligible:
                            pending.remove(process)
                            future = pool.submit(self._start_process, process, copy.deepcopy(self.config))
                            running[future] = process["name"]
                        done, _ = wait(running, timeout=0.25, return_when=FIRST_COMPLETED)
                        for future in done:
                            future.result()
                            ready.add(running.pop(future))
                        # Readiness is not a permanent liveness guarantee. A
                        # previously ready process may die while peers load.
                        for name in ready:
                            if not self._is_alive(name):
                                raise RuntimeError(f"process {name!r} exited during startup")
                except BaseException:
                    # Wake peer readiness loops before joining launch tasks.
                    # Join first so none can create a process after cleanup.
                    self._stopping.set()
                    raise
            if self.routing_controller is not None:
                self.routing_controller.complete_start()
        except BaseException as exc:
            if isinstance(exc, InterruptedError) and self.routing_controller is None and self.stop_requested:
                log_status("received signal during startup, shutting down")
            self.shutdown()
            raise
        log_status(f"stack up. logs: {self.run_dir}/*.log")

    def stop_for_worker_failure(self) -> None:
        # A poll can finish after an intentional shutdown. Preserve the original cause.
        if self._stopping.is_set():
            return
        self._unexpected_exit.set()
        self._stopping.set()
        if self.routing_controller is not None:
            self.routing_controller.request_stop()

    def _watchdog(self) -> None:
        while not self._stopping.is_set():
            for name in list(self._executors):
                try:
                    alive = self._is_alive(name)
                    if not alive:
                        # Stop before a final log RPC or terminal write can block.
                        self.stop_for_worker_failure()
                    self._drain_log(name)
                except Exception as exc:
                    self.stop_for_worker_failure()
                    log_status(f"{name}: execution backend failed: {exc}")
                    alive = False
                if not alive:
                    if self._unexpected_exit.is_set():
                        log_status(f"{name}: exited; bringing down the stack")
                    return
            self._stopping.wait(_WATCHDOG_INTERVAL)

    def block(self) -> None:
        def _request_stop(signum: int, frame: FrameType | None) -> None:
            # A signal can interrupt Event.wait/set or stderr while its lock is
            # held. Record intent only; the main loop performs locking and I/O.
            if self.stop_requested:
                self.force_stop_requested = True
            self.stop_requested = True
            if self.routing_controller is not None:
                self.routing_controller.request_stop(force=self.force_stop_requested)

        signal.signal(signal.SIGTERM, _request_stop)
        signal.signal(signal.SIGINT, _request_stop)
        # _run_orchestrator handles SIGHUP for the whole lifecycle: a routed deployment's policy reload, or a hangup.
        self.run_until_stopped()

    def run_until_stopped(self) -> None:
        watcher = threading.Thread(target=self._watchdog, daemon=True)
        watcher.start()
        while not self._stopping.is_set():
            if self.stop_requested:
                self._stopping.set()
                log_status("received signal, shutting down (press Ctrl-C again to skip the grace period)")
                break
            if self.routing_controller is not None:
                try:
                    self.routing_controller.tick()
                except InterruptedError:
                    if not self.routing_controller.stop_requested:
                        self._unexpected_exit.set()
                    self._stopping.set()
                except (
                    RoutingDeploymentError,
                    RoutingControlError,
                    RouterPolicyError,
                    RoutingOwnershipError,
                    ContainerCommandError,
                    OSError,
                ) as exc:
                    self._unexpected_exit.set()
                    self._stopping.set()
                    log_status(f"routing deployment failed: {exc}")
            self._stopping.wait(timeout=0.1)
        watcher.join(timeout=15)

    def shutdown(self, grace: float = DEFAULT_GRACE_TIMEOUT_SECONDS) -> None:
        if self._closed:
            return
        self._closed = True
        self._stopping.set()
        previous_sigint = None
        previous_sigterm = None
        try:
            if threading.current_thread() is threading.main_thread():

                def force_stop_during_shutdown(signum: int, frame: FrameType | None) -> None:
                    # Signal handlers only record intent; the grace loop performs I/O and forced cleanup.
                    self.force_stop_requested = True
                    if self.routing_controller is not None:
                        self.routing_controller.request_stop(force=True)

                previous_sigint = signal.signal(signal.SIGINT, force_stop_during_shutdown)
                previous_sigterm = signal.signal(signal.SIGTERM, force_stop_during_shutdown)
            if self.routing_controller is not None:
                try:
                    self.routing_controller.request_stop(force=self.force_stop_requested)
                    self.routing_controller.shutdown()
                    if self.routing_controller.failed:
                        self._unexpected_exit.set()
                except Exception as exc:
                    self._unexpected_exit.set()
                    log_status(f"routing cleanup incomplete: {exc}")
            ordered = list(reversed(self._executors.items()))
            # Signal every dependent before its dependencies, with one grace window.
            for name, executor in ordered:
                try:
                    executor.rpc(0, "request_stop", timeout=10)
                except Exception as exc:
                    log_status(f"{name}: stop RPC failed: {exc}")
            deadline = time.monotonic() + max(0, grace)
            pending = ordered
            while pending and not self.force_stop_requested and time.monotonic() < deadline:
                living = []
                for name, executor in pending:
                    if self.force_stop_requested:
                        break
                    try:
                        if executor.rpc(0, "tree_alive", timeout=min(2, max(0.01, deadline - time.monotonic()))):
                            living.append((name, executor))
                    except Exception:
                        living.append((name, executor))
                if not self.force_stop_requested:
                    pending = living
                if pending and not self.force_stop_requested:
                    time.sleep(min(0.05, max(0, deadline - time.monotonic())))
            if pending and self.force_stop_requested:
                log_status("received another signal, forcing process cleanup")
            for name, executor in ordered:
                try:
                    executor.rpc(0, "shutdown", kwargs={"grace": 0}, timeout=15)
                    self._drain_log(name, final=True)
                except Exception as exc:
                    log_status(f"{name}: process cleanup failed: {exc}")
                finally:
                    try:
                        executor.shutdown()
                    except Exception as exc:
                        log_status(f"{name}: executor cleanup failed: {exc}")
            if self._ray_runtime is not None:
                self._ray_runtime.close()
            # A listener whose process never started is released with the stack.
            for listener in self.listeners.values():
                listener.close()
            self.listeners.clear()
        finally:
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)

    @property
    def exit_code(self) -> int:
        return int(self._unexpected_exit.is_set())
