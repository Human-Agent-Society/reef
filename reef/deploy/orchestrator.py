"""Process orchestrator behind ``reef serve``.

Starts the processes of a deployment concurrently while honoring readiness dependencies,
mirrors child output, watches for unexpected exits, and tears the stack down
in reverse order on signal. Assembly of the Reef HTTP application itself
lives in :mod:`reef.deploy.server.startup`; CLI syntax lives in :mod:`reef.deploy.cli`.
"""

from __future__ import annotations

import copy
import ipaddress
import json
import os
import re
import signal
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

import yaml

from reef.config.layout import (
    MODEL_SETTING_REPLACEMENT,
    RECIPE_SECTIONS,
    REMOVED_MODEL_SETTINGS,
    component_config_arguments,
    normalize_component_config,
    normalize_component_layout,
    reject_null_settings,
    translate_layout,
    translate_override_key,
    translate_references,
)
from reef.config.loading import (
    DeployConfigError,
    config_value,
    interpolate_config,
    interpolate_environment,
    load_config,
    recipe_source_root,
)
from reef.config.parsing import normalize_service_config, service_config_from_mapping, service_override
from reef.config.settings import ServiceSettings, service_config_arguments
from reef.control.recipe.errors import RecipeConfigError
from reef.core.errors import InternalError, RuntimeConfigError
from reef.deploy.cli import (
    PROVIDERS,
    InvalidOverrideError,
    _apply_overrides,
    _parse_overrides,
    build_serve_parser,
    native_override,
    object_override_path,
)
from reef.deploy.diagnostics import startup_report
from reef.deploy.execution import process_executor_config, process_executor_selection, validate_processes
from reef.deploy.generator import attach_generator_process
from reef.deploy.inference import assemble_provider_processes, command_line_config, resolve_model_paths
from reef.deploy.process import DEFAULT_GRACE_TIMEOUT_SECONDS, log_status
from reef.deploy.training import apply_configured_model, assemble_training_processes, local_model_required
from reef.execution.executor import Executor
from reef.execution.executor.config import ExecutorSelection, role_executor_settings, select_executor
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.ray_runtime import RayRuntimeLease, acquire_ray_runtime
from reef.execution.listener import bind_listener, inherited_listener
from reef.routing.managed.containers import ContainerCommandError, DockerComposeRuntime
from reef.routing.managed.deployment_controller import RoutingDeploymentController, RoutingDeploymentError
from reef.routing.managed.policy import RouterPolicyError
from reef.routing.managed.reef_lifecycle_client import RoutingControlError
from reef.routing.managed.registry import RoutingOwnershipError

_WATCHDOG_INTERVAL = 5


class DeployStartupError(InternalError):
    """A deployment failed to start; includes its reason and local log location."""


def _write_resolved_config(config: dict[str, Any]) -> Path:
    """Write the resolved config to a temp file so child processes pick it up via ``REEF_CONFIG``."""
    fd, tmp = tempfile.mkstemp(suffix=".yaml", prefix="reef-override-")
    with os.fdopen(fd, "w") as handle:
        yaml.safe_dump(config, handle, default_flow_style=False, sort_keys=False)
    return Path(tmp)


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

    def _drain_log(self, name: str) -> None:
        executor = self._executors[name]
        content, offset = executor.rpc(0, "read_log", args=(name, self._log_offsets.get(name, 0)), timeout=10)
        self._log_offsets[name] = offset
        if content:
            with (self.run_dir / f"{name}.log").open("a") as handle:
                handle.write(content)
            print(content, end="", flush=True)

    def _wait_ready(self, process: Mapping[str, Any], executor: Executor, deadline: float) -> None:
        while not self._stopping.is_set() and not self.stop_requested:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timeout = process.get("ready_timeout", self.ready_timeout_default)
                raise TimeoutError(f"process {process['name']!r} did not become ready within {timeout}s")
            try:
                ready = executor.rpc(
                    0, "probe", args=(process["name"], min(5, remaining)), timeout=min(5, remaining) + 2
                )
            except Exception:
                # A failed probe can be the first observation of a child's exit.
                # Preserve its last output without replacing the startup error.
                with suppress(Exception):
                    self._drain_log(process["name"])
                raise
            self._drain_log(process["name"])
            if ready:
                return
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
                self._ray_runtime = acquire_ray_runtime(address)
                address = self._ray_runtime.address
            self.config.setdefault("reef", {})["ray_address"] = address
        # Publish all eligible endpoints before any of their processes start.
        for process, selection in zip(processes, selections, strict=True):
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
        except BaseException:
            self.shutdown()
            raise
        log_status(f"stack up. logs: {self.run_dir}/*.log")

    def _watchdog(self) -> None:
        while not self._stopping.is_set():
            for name in list(self._executors):
                try:
                    alive = self._is_alive(name)
                    self._drain_log(name)
                except Exception as exc:
                    log_status(f"{name}: execution backend failed: {exc}")
                    alive = False
                if not alive:
                    if self._stopping.is_set():
                        return
                    log_status(f"{name}: exited; bringing down the stack")
                    self._unexpected_exit.set()
                    self._stopping.set()
                    if self.routing_controller is not None:
                        self.routing_controller.request_stop()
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
        # A routed deployment's SIGHUP (policy reload) is handled by _run_orchestrator for the whole lifecycle.
        self.run_until_stopped()

    def run_until_stopped(self) -> None:
        watcher = threading.Thread(target=self._watchdog, daemon=True)
        watcher.start()
        while not self._stopping.is_set():
            if self.stop_requested:
                log_status("received signal, shutting down (press Ctrl-C again to skip the grace period)")
                self._stopping.set()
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
                    log_status(f"routing deployment failed: {exc}")
                    self._unexpected_exit.set()
                    self._stopping.set()
            self._stopping.wait(timeout=0.1)
        watcher.join(timeout=15)

    def shutdown(self, grace: float = DEFAULT_GRACE_TIMEOUT_SECONDS) -> None:
        if self._closed:
            return
        self._closed = True
        self._stopping.set()
        if self.routing_controller is not None:
            try:
                self.routing_controller.request_stop(force=self.force_stop_requested)
                self.routing_controller.shutdown()
                if self.routing_controller.failed:
                    self._unexpected_exit.set()
            except Exception as exc:
                log_status(f"routing cleanup incomplete: {exc}")
                self._unexpected_exit.set()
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
                try:
                    if executor.rpc(0, "tree_alive", timeout=min(2, max(0.01, deadline - time.monotonic()))):
                        living.append((name, executor))
                except Exception:
                    living.append((name, executor))
            pending = living
            if pending and not self.force_stop_requested:
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        if pending and self.force_stop_requested:
            log_status("received another signal, forcing process cleanup")
        for name, executor in ordered:
            try:
                executor.rpc(0, "shutdown", kwargs={"grace": 0}, timeout=15)
                self._drain_log(name)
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

    @property
    def exit_code(self) -> int:
        return int(self._unexpected_exit.is_set())


def _component_selection(
    config: dict[str, Any], overrides: dict[str, str], config_path: Path
) -> tuple[dict[str, Any], Path | None]:
    """Resolve only selection inputs before loading component definitions."""
    selected = _apply_overrides(config, overrides)
    reef = selected.get("reef", {})
    if not isinstance(reef, Mapping):
        raise DeployConfigError("reef must be an object")
    runtime = selected.setdefault("reef", {}).get("runtime")
    if isinstance(runtime, dict) and isinstance(runtime.get("type"), str):
        runtime["type"] = interpolate_config(
            selected, interpolate_environment({"type": runtime["type"]}, config_path)["type"]
        )
    source_root = recipe_source_root(config_path)
    if source_root is not None and str(source_root) not in sys.path:
        sys.path.append(str(source_root))
    return selected, source_root


@dataclass(frozen=True)
class ResolvedConfig:
    """A configuration as every reader of a configuration file resolves it, before ``reef serve`` adds processes.

    Values: ``config`` is the configuration in the resolved layout, with the overrides, the references and the
    environment applied and the settings normalized; ``service_config_from_mapping`` accepts it. ``source_root`` is
    the directory that the recipe cookbook resolves from (``recipe_source_root``), or None. ``weight_training`` is
    True exactly when the deployment names a training backend (``training.backend``).

    Purpose: ``resolve_config`` makes it. ``assemble_processes`` adds the processes of ``reef serve`` to ``config``
    (training processes when ``weight_training``), and ``load_service_settings`` reads only the settings.
    """

    config: dict[str, Any]
    source_root: Path | None
    weight_training: bool


#: A ``${...}`` reference to a value of a recipe section, which a deployment file does not hold.
RECIPE_REFERENCE = re.compile(rf"\$\{{(?:{'|'.join(RECIPE_SECTIONS)})[.}}][^}}]*\}}?")


def resolve_config(config: Mapping[str, Any], overrides: dict[str, str] | None, source: str | Path) -> ResolvedConfig:
    """Resolve a public layout, its selected schemas, ``overrides`` and the environment of the file ``source``.

    It adds no process, starts nothing and downloads no model. Raise ``DeployConfigError`` for an invalid
    configuration, an unknown override, or an override of a recipe section.
    """
    resolved_config_path = Path(source).resolve()
    config = translate_layout(config)
    overrides = {translate_override_key(key): value for key, value in (overrides or {}).items()}
    removed = {".".join(path) for path in REMOVED_MODEL_SETTINGS}
    for key in overrides:
        if key.replace("-", "_") in removed:
            raise DeployConfigError(f"--{key} was removed: {MODEL_SETTING_REPLACEMENT}")
        if key.partition(".")[0] in RECIPE_SECTIONS:
            raise DeployConfigError(
                f"--{key} sets a recipe, and the deployment file holds none: set it in a recipe file and mount it "
                "with reef scenario mount (docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)"
            )
    selected, source_root = _component_selection(config, overrides or {}, resolved_config_path)
    if source_root is not None:
        log_status(f"recipe package resolves from {source_root}")
    try:
        arguments = component_config_arguments(selected)
        config = normalize_component_layout(config, arguments)
        for key, value in (overrides or {}).items():
            if (
                service_override(key, value) is None
                and native_override(key) is None
                and object_override_path(key, (*service_config_arguments(), *arguments)) is None
                and not any(f"--{key}" in (*argument.flags, *argument.negative_flags) for argument in arguments)
            ):
                raise DeployConfigError(f"unknown configuration flag --{key}")
        config = _apply_overrides(config, overrides or {}, arguments=arguments)
        config = translate_references(config, arguments)
        recipe_reference = RECIPE_REFERENCE.search(json.dumps(config))
        if recipe_reference is not None:
            raise DeployConfigError(
                f"{recipe_reference[0]} refers to a recipe, and the deployment file holds none: give the value itself"
            )
        config = interpolate_environment(config, resolved_config_path)
        # A deployment trains weights exactly when it names a training backend; ${VAR} is applied by now.
        training = bool(config_value(config, "reef", "training_backend"))
        reject_null_settings(config, arguments)
        host = config.get("reef", {}).get("host")
        if isinstance(host, str) and not host.strip():
            raise DeployConfigError("--reef.host must be non-empty")
        normalized_config = normalize_component_config(normalize_service_config(config), arguments)
        if training:
            apply_configured_model(normalized_config)
    except DeployConfigError:
        raise
    except ValueError as exc:
        raise DeployConfigError(f"config {resolved_config_path}: {exc}") from exc
    return ResolvedConfig(normalized_config, source_root, training)


def resolve_deployment_config(
    config: Mapping[str, Any], overrides: dict[str, str] | None, source: str | Path
) -> tuple[dict[str, Any], Path | None]:
    """Resolve the configuration (``resolve_config``) and add the processes that ``reef serve`` starts.

    It starts no process and downloads no model. Raise ``DeployConfigError`` as ``resolve_config`` does, or when
    the processes cannot be assembled.

    It serves nothing, so for ``reef.port`` 0 it checks that ``reef.host`` is an IP address and names a loopback
    port that was free when it checked, as an example: ``reef serve`` binds its own (``load_deployment``).
    """
    resolved = resolve_config(config, overrides, source)
    settings = service_config_from_mapping(resolved.config)
    if settings.port == 0:
        try:
            ipaddress.ip_address(settings.host.strip() or "0.0.0.0")
        except ValueError as exc:
            raise DeployConfigError(f"reef.port 0 needs reef.host to be an IP address, not {settings.host!r}") from exc
        with bind_listener("127.0.0.1", 0) as example:
            resolved.config["reef"]["port"] = example.getsockname()[1]
    assemble_processes(resolved, source)
    return resolved.config, resolved.source_root


def bind_reef_port(resolved: ResolvedConfig) -> socket.socket | None:
    """For ``reef.port`` 0, bind the Reef server's listener and write its port to ``resolved.config``; return the
    listener, which the caller owns. Return None for any other port, which the server binds itself.

    Raise ``ValueError`` when ``reef.host`` is not an address, and ``OSError`` when the bind fails.
    """
    settings = service_config_from_mapping(resolved.config)
    if settings.port != 0:
        return None
    listener = bind_listener(settings.host, 0)
    resolved.config["reef"]["port"] = listener.getsockname()[1]
    return listener


def assemble_processes(resolved: ResolvedConfig, source: str | Path) -> None:
    """Add the processes that ``reef serve`` starts to ``resolved.config``; raise ``DeployConfigError`` when they
    cannot be assembled from it."""
    try:
        if resolved.weight_training:
            assemble_training_processes(resolved.config)
        else:
            assemble_provider_processes(resolved.config)
        attach_generator_process(resolved.config)
    except DeployConfigError:
        raise
    except ValueError as exc:
        raise DeployConfigError(f"config {Path(source).resolve()}: {exc}") from exc


def load_service_settings(
    config_path: str | os.PathLike[str], *, overrides: Mapping[str, str] | None = None
) -> ServiceSettings:
    """The ``ServiceSettings`` of the configuration file at ``config_path``, read as ``reef serve -c`` reads it.

    ``reef serve`` and this function resolve the file in the same steps (``resolve_config``): its layout, the
    selected components, ``overrides`` (the ``--key value`` flags of ``reef serve``, by key), the environment and
    the normalization. ``reef serve`` then adds the processes that it starts and downloads the model that its host
    loads. This function does neither, so a process that embeds Reef's services reads the file and starts nothing.
    Raise ``DeployConfigError`` when ``config_path`` is empty or the configuration is invalid.
    """
    if not os.fspath(config_path).strip():
        raise DeployConfigError("the config path must be non-empty")
    path = Path(config_path).expanduser().resolve()
    resolved = resolve_config(load_config(path, interpolate_env=False), dict(overrides or {}), path)
    return service_config_from_mapping(resolved.config)


def _config_source(config_path: Path | None) -> str:
    """Name the selected file or the command line for the startup log."""
    if config_path is None:
        return "config: command line"
    return f"config: {config_path}"


@dataclass(frozen=True)
class LoadedDeployment:
    """A deployment's configuration as ``reef serve`` reads it, and checks it.

    Values: ``path`` is the resolved config file, or ``<cwd>/<command line>`` for a configuration from the command
    line (``from_file`` false). ``given`` is the configuration as written; ``resolved`` is it in the resolved layout
    with ``overrides`` (``resolve_deployment_config``), and ``source_root`` the directory its relative paths
    name, or None. ``processes`` are the processes that ``reef serve`` starts (``validate_processes``). ``source`` names the configuration
    for the startup log. ``listener`` is the Reef server's listening socket when ``reef.port`` was 0: it is bound
    to the port that ``resolved`` names. It is None when the configuration names a port, which the server binds
    itself.

    Purpose: ``load_deployment`` makes it for both ``reef serve`` and ``reef serve --service``, so that one
    service reads and checks the configuration as the whole deployment does.
    """

    path: Path
    from_file: bool
    given: Mapping[str, Any]
    resolved: dict[str, Any]
    source_root: Path | None
    processes: list[dict[str, Any]]
    source: str
    listener: socket.socket | None


def load_deployment(config_path: str | None, overrides: dict[str, str] | None) -> LoadedDeployment:
    """Read the configuration at ``config_path``, or from the command line, apply ``overrides`` and check the
    processes; raise as ``resolve_deployment_config`` and ``validate_processes``.

    When ``reef.port`` is 0, bind the Reef server's listener first and resolve the configuration with the bound
    port, so that every address the deployment publishes names a port that is already held. Raise ``OSError``
    when the listener cannot be bound.
    """
    path = Path(config_path).expanduser().resolve() if config_path else Path.cwd() / "<command line>"
    given = load_config(path, interpolate_env=False) if config_path else command_line_config(os.environ)
    source = _config_source(path if config_path else None)
    resolved = resolve_config(given, overrides, path)
    try:
        listener = bind_reef_port(resolved)
    except ValueError as exc:
        raise DeployConfigError(f"reef.port 0: {exc}") from exc
    try:
        assemble_processes(resolved, path)
        processes = validate_processes(resolved.config, path)
    except BaseException:
        if listener is not None:
            listener.close()
        raise
    return LoadedDeployment(
        path, config_path is not None, given, resolved.config, resolved.source_root, processes, source, listener
    )


def run_one_service(config_path: str | None, overrides: dict[str, str] | None, service: str) -> int:
    """Run the one service ``service`` of the deployment in this process, until a signal stops it.

    The process starts no other process: the inference engines, the other services and the shared store run on
    their own. It reads and checks the configuration as ``reef serve`` does (``load_deployment``).
    """
    loaded = load_deployment(config_path, overrides)
    log_status(loaded.source)
    if local_model_required(loaded.resolved):
        resolve_model_paths(loaded.resolved)
    settings = service_config_from_mapping(loaded.resolved)
    from aiohttp import web

    from reef.deploy.server.services import build_service_app

    log_status(f"service: {service}")
    try:
        app = build_service_app(service, settings)
    except (RecipeConfigError, RuntimeConfigError):
        raise
    except ValueError as exc:
        raise DeployConfigError(str(exc)) from exc
    if loaded.listener is not None:
        web.run_app(app, sock=loaded.listener, handler_cancellation=True)
    else:
        web.run_app(app, host=settings.host, port=settings.port, handler_cancellation=True)
    return 0


def _run_orchestrator(
    config_path: str | None, overrides: dict[str, str] | None = None, *, print_config: bool = False
) -> int:
    loaded = load_deployment(config_path, overrides)
    log_status(loaded.source)
    report = startup_report(
        loaded.given,
        loaded.resolved,
        overrides or {},
        environ=os.environ,
        from_file=loaded.from_file,
        include_defaults=print_config,
    )
    if print_config:
        # Settings are final here; a model path is shown as written, since
        # downloads and hardware checks happen only at a real start.
        print("\n".join([loaded.source, *report]))
        if loaded.listener is not None:
            loaded.listener.close()
        return 0
    for line in report:
        log_status(line)
    config, processes, source_root = loaded.resolved, loaded.processes, loaded.source_root
    if local_model_required(config):
        resolve_model_paths(config)
    temp_config_path: Path | None = None
    routing_controller: RoutingDeploymentController | None = None
    # Routing is always owned by this process: it runs the router container and the Reef server together.
    if config_value(config, "reef", "routing_manifest"):
        settings = service_config_from_mapping(config)
        if settings.routing_deployment.lifecycle != "managed":
            raise DeployConfigError("external routing runs only with reef serve --service inference")
        if any(process_executor_selection(config, process).settings.backend != "uni" for process in processes):
            raise DeployConfigError("managed routing requires uni execution for every process")
        if len(processes) != 1 or processes[0]["name"] != "reef":
            raise DeployConfigError("managed routing requires a record-only Reef server with external providers")
        routing_controller = RoutingDeploymentController(
            settings.routing_deployment, settings.routed_service(), DockerComposeRuntime()
        )
    preparation_sigterm = signal.getsignal(signal.SIGTERM)
    preparation_sigint = signal.getsignal(signal.SIGINT)
    # Ordinary deployments never touch SIGHUP, which some platforms lack.
    preparation_sighup = signal.getsignal(signal.SIGHUP) if routing_controller is not None else signal.SIG_DFL

    def stop_routing_preparation(signum: int, frame: FrameType | None) -> None:
        if routing_controller is not None:
            routing_controller.request_stop(force=routing_controller.stop_requested)

    def request_policy_reload(signum: int, frame: FrameType | None) -> None:
        # Intent only. The controller applies a reload once the deployment is ready, and never after a stop.
        # Owning SIGHUP from preparation to the last cleanup keeps its default action from killing the owner.
        if routing_controller is not None:
            routing_controller.request_reload()

    if routing_controller is not None:
        signal.signal(signal.SIGTERM, stop_routing_preparation)
        signal.signal(signal.SIGINT, stop_routing_preparation)
        signal.signal(signal.SIGHUP, request_policy_reload)
    try:
        if routing_controller is not None:
            routing_controller.prepare()
            if routing_controller.stop_requested:
                raise DeployStartupError("routing deployment interrupted during preparation")
            config["reef"]["routing_manifest"] = str(routing_controller.directory / "manifest.yaml")
            processes[0].setdefault("env", {})["REEF_ROUTING_CONTROL_FILE"] = str(
                routing_controller.directory / "control.json"
            )
        # Processes read the resolved layout, never the public file; a routed Reef server reads the rendered manifest.
        temp_config_path = _write_resolved_config(config)
        resolved_config_path = temp_config_path
        run_dir = Path(config_value(config, "run_dir", default="/tmp/reef-stack") or "/tmp/reef-stack")
        run_dir.mkdir(parents=True, exist_ok=True)
        ready_timeout_default = int(config_value(config, "ready_timeout", default="3600") or "3600")

        # Only the arguments a deployment needs: the Reef server serves on the listener bound for reef.port 0.
        stack_options: dict[str, Any] = {}
        if routing_controller is not None:
            stack_options["routing_controller"] = routing_controller
        if loaded.listener is not None:
            stack_options["listeners"] = {"reef": loaded.listener}
        stack = _Stack(
            config,
            processes,
            run_dir,
            ready_timeout_default,
            resolved_config_path,
            source_root=source_root,
            **stack_options,
        )

        def interrupt_startup(signum: int, frame: FrameType | None) -> None:
            if routing_controller is not None:
                stack.force_stop_requested = stack.stop_requested
                stack.stop_requested = True
                routing_controller.request_stop(force=stack.force_stop_requested)
            else:
                log_status("received signal during startup, shutting down")
                raise KeyboardInterrupt

        # block() installs the steady-state handler only after every process is
        # ready. Until then, interruption must unwind start() and stop its peers.
        previous_sigterm = signal.signal(signal.SIGTERM, interrupt_startup)
        previous_sigint = signal.getsignal(signal.SIGINT)
        if routing_controller is not None:
            signal.signal(signal.SIGINT, interrupt_startup)
        try:
            try:
                stack.start()
            except Exception as exc:
                raise DeployStartupError(
                    f"deployment startup failed: {exc}\n  logs: {run_dir.resolve()}/*.log"
                ) from exc
            stack.block()
        except KeyboardInterrupt:
            # Startup signals unwind the launch tasks before final cleanup.
            stack._stopping.set()
        finally:
            try:
                stack.shutdown()
            finally:
                signal.signal(signal.SIGTERM, previous_sigterm)
                signal.signal(signal.SIGINT, previous_sigint)
        return stack.exit_code
    finally:
        try:
            if routing_controller is not None and not routing_controller.closed:
                routing_controller.shutdown()
        finally:
            if routing_controller is not None:
                # The Reef server has stopped by now; its control socket directory can go.
                try:
                    routing_controller.release_control_directory()
                except (OSError, RoutingDeploymentError) as exc:
                    log_status(f"routing control directory cleanup incomplete: {exc}")
                finally:
                    # Only after the last routing cleanup do these signals act on the process as before.
                    signal.signal(signal.SIGTERM, preparation_sigterm)
                    signal.signal(signal.SIGINT, preparation_sigint)
                    signal.signal(signal.SIGHUP, preparation_sighup)
            if temp_config_path is not None:
                temp_config_path.unlink(missing_ok=True)
            if loaded.listener is not None:
                loaded.listener.close()


def provider_overrides(
    provider: str, environ: Mapping[str, str], overrides: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The overrides that ``--provider`` stands for: the provider's URL and key (``PROVIDERS``). A key of None comes
    from ``REEF_UPSTREAM_API_KEY`` or ``--inference.upstream-api-key``, and is required."""
    url, key = PROVIDERS[provider]
    if key is None:
        key = environ.get("REEF_UPSTREAM_API_KEY", "").strip()
        for name, value in (overrides or {}).items():
            declared = service_override(name, value)
            if declared is not None and declared[0].name == "upstream_api_key":
                key = value.strip()
        if not key:
            raise DeployConfigError(
                f"--provider {provider}: set REEF_UPSTREAM_API_KEY to the {provider} key or pass "
                "--inference.upstream-api-key"
            )
    return {"inference.upstream-url": url, "inference.upstream-api-key": key}


def _resolve_config(config: str | None) -> str | None:
    """Select a config file, or return None for configuration-free provider startup."""
    if config is not None and not config.strip():
        raise DeployConfigError("--config must name a non-empty file path")
    return config


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--help" in argv or "-h" in argv:
        bootstrap = build_serve_parser(service_arguments=False)
        selection, extras = bootstrap.parse_known_args([arg for arg in argv if arg not in ("--help", "-h")])
        help_config = None
        if selection.config:
            path = Path(selection.config or "reef.yaml")
            config = translate_layout(load_config(path, interpolate_env=False)) if selection.config else {}
            help_config, _ = _component_selection(config, _parse_overrides(extras), path.resolve())
        build_serve_parser(config=help_config).parse_args(argv)
    # Discover the file without applying defaults or converting
    # public values before YAML and environment references are available.
    parser = build_serve_parser(service_arguments=False)
    args, extras = parser.parse_known_args(argv)
    try:
        overrides = _parse_overrides(extras)
        if args.model is not None:
            raise DeployConfigError(
                "reef serve --model was removed: each scenario names its model. Start Reef with "
                "--provider or -c <file>, and create each scenario with its model (reef scenario mount --model, or "
                "the model of POST /reef/scenarios)"
            )
        if args.provider:
            # An explicit --key beats what the provider fills in.
            provider_defaults = provider_overrides(args.provider, os.environ, overrides)
            for key, value in overrides.items():
                provider_defaults.pop(key, None)
                provider_defaults[key] = value
            overrides = provider_defaults
        config_path = _resolve_config(args.config)
        if args.service is not None and not args.print_config:
            exit_code = run_one_service(config_path, overrides, args.service)
        else:
            exit_code = _run_orchestrator(config_path, overrides, print_config=args.print_config)
    except InvalidOverrideError as exc:
        parser.error(str(exc))
    sys.exit(exit_code)


def run_service(config_path: str | Path | None = None) -> int:
    """Run the Reef server process from the orchestrator's config (``REEF_CONFIG``)."""
    selected_config = config_path or os.environ.get("REEF_CONFIG")
    if selected_config is None:
        raise SystemExit("[reef] ERROR: the Reef server process requires REEF_CONFIG")
    settings = service_config_from_mapping(load_config(selected_config))
    from reef.deploy.server.startup import build_app
    from reef.routing.lifecycle import LifecycleSettings

    control_file = os.environ.get("REEF_ROUTING_CONTROL_FILE")
    lifecycle = LifecycleSettings.load(Path(control_file)) if control_file else None
    if settings.routing_manifest is not None and lifecycle is None:
        raise ValueError("a managed Reef server requires its orchestrator control file")
    # Inherited when reef serve bound the port for reef.port 0; reef.port in REEF_CONFIG names the bound port.
    listener = inherited_listener(os.environ)
    app = build_app(settings, lifecycle=lifecycle)
    from aiohttp import web

    if lifecycle is None:
        if listener is not None:
            web.run_app(app, sock=listener, handler_cancellation=True)
        else:
            web.run_app(app, host=settings.host, port=settings.port, handler_cancellation=True)
        return 0
    import asyncio

    from reef.control.api.app import CONTROL_APPLICATION
    from reef.routing.lifecycle import serve_managed

    # Private control on its Unix socket first, then the public listener; requests cancel on disconnect.
    asyncio.run(
        serve_managed(
            app,
            app[CONTROL_APPLICATION],
            host=settings.host,
            port=settings.port,
            listener=listener,
            control_socket=Path(lifecycle.control_socket),
            shutdown_timeout_seconds=settings.routing_deployment.finalization_timeout_seconds,
        )
    )
    return 0
