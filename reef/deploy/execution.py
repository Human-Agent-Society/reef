"""Check the processes that ``reef serve`` starts and their dependencies, then select their executors."""

from __future__ import annotations

import math
import re
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.core.errors import DeployConfigError
from reef.deploy.process import ProcessWorker, RayProcessWorker
from reef.execution.executor.base import Executor, ExecutorLaunch, WorkerSpec
from reef.execution.executor.config import (
    ExecutorSelection,
    ExecutorSettings,
    executor_settings,
    in_ray_placement_group,
    role_executor_settings,
    select_executor,
)
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.uniproc import UniProcExecutor


def process_resources(settings: ExecutorSettings, process: Mapping[str, Any]) -> dict[str, Any]:
    resources = process.get("resources", {})
    if not isinstance(resources, Mapping):
        raise ValueError("resources must be an object of worker launch options")
    result = dict(resources)
    for name, value in (
        ("num_cpus", settings.resources.cpus_per_worker),
        ("num_gpus", settings.resources.gpus_per_worker),
    ):
        if value is None:
            continue
        if (name in result and result[name] != value) or (
            name in settings.options and settings.options[name] != value
        ):
            raise ValueError(f"the process's {name} conflicts with executor resources")
        result[name] = value
    return result


def process_executor_selection(config: Mapping[str, Any], process: Mapping[str, Any]) -> ExecutorSelection:
    # A process's role names the execution.<role> selector it defaults to; only the generator has its own.
    role = process.get("role", "services")
    settings = (
        executor_settings(config, process["executor"])
        if "executor" in process
        else role_executor_settings(config, role)
    )
    resources = process_resources(settings, process)
    local_cuda = process.get("cuda") is not None or "CUDA_VISIBLE_DEVICES" in (process.get("env") or {})
    return select_executor(
        settings,
        role=role,
        requires_resources=bool(resources),
        local_cuda=local_cuda,
        in_ray_placement_group=settings.backend == "auto" and not local_cuda and in_ray_placement_group(),
    )


def process_executor_config(
    config: Mapping[str, Any],
    process: Mapping[str, Any],
    run_dir: Path,
    timeout: int,
    config_path: Path,
    *,
    selection: ExecutorSelection | None = None,
    source_root: Path | None = None,
    listener: socket.socket | None = None,
) -> ExecutorLaunch:
    """The launch of the executor that runs ``process``; ``listener`` is the socket it serves on, or None.

    A listener passes to the process as an inherited descriptor, so a process with one runs in this
    process's executor (uni). Raise ``ValueError`` when the selected executor or the process options are
    invalid.
    """
    selected = selection or process_executor_selection(config, process)
    settings = selected.settings
    backend = Executor.get_class(settings.backend)
    resources = process_resources(settings, process)
    if issubclass(backend, UniProcExecutor) and (settings.options or resources):
        raise ValueError("local process execution uses cuda for visibility; resource reservations require Ray/custom")
    if listener is not None and not issubclass(backend, UniProcExecutor):
        raise ValueError("a process that inherits its listening socket must run on uni execution")
    if issubclass(backend, RayExecutor):
        if process.get("cuda") is not None or "CUDA_VISIBLE_DEVICES" in (process.get("env") or {}):
            raise ValueError("Ray processes must use resources.num_gpus, not cuda/CUDA_VISIBLE_DEVICES")
        options = {**settings.options, **resources}
        env_vars = options.get("runtime_env", {}).get("env_vars", {})
        if "CUDA_VISIBLE_DEVICES" in env_vars:
            raise ValueError("a Ray process runtime_env must not override CUDA_VISIBLE_DEVICES")
        if options.get("max_restarts", 0) != 0 or options.get("max_task_retries", 0) != 0:
            raise ValueError("process executors must not replay process launches")
    worker_class = RayProcessWorker if issubclass(backend, RayExecutor) else ProcessWorker
    return ExecutorLaunch(
        backend=backend,
        options=settings.options,
        launch_timeout_s=float(process.get("ready_timeout", timeout)),
        workers=(
            WorkerSpec(
                worker_class,
                args=(dict(config), [dict(process)], run_dir, timeout, config_path),
                kwargs={
                    "source_root": source_root,
                    **({"listeners": {process["name"]: listener}} if listener is not None else {}),
                },
                options=resources,
            ),
        ),
    )


def _command_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(argument, str) for argument in value)
        and bool(value[0].strip())
    )


def validate_processes(config: Mapping[str, Any], config_path: str | Path) -> list[dict[str, Any]]:
    """The processes ``reef serve`` starts, checked before any of them starts, in dependency order."""
    processes = config.get("processes")
    if not isinstance(processes, list) or not processes:
        raise DeployConfigError(f"config {config_path} must declare a non-empty 'processes' list")
    names: list[str] = []
    for index, process in enumerate(processes):
        if not isinstance(process, dict):
            raise DeployConfigError(
                f"config {config_path}: processes[{index}] must be an object, not {type(process).__name__}"
            )
        name = process.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DeployConfigError(f"config {config_path}: processes[{index}] must have a non-empty 'name'")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise DeployConfigError(f"invalid process name {name!r}; use letters, digits, '_' or '-'")
        command = process.get("command")
        valid_string = isinstance(command, str) and bool(command.strip())
        valid_list = _command_list(command)
        if not valid_string and not valid_list:
            raise DeployConfigError(
                f"config {config_path}: processes[{index}] must have a non-empty 'command' string or list of strings"
            )
        names.append(name)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise DeployConfigError(
            f"config {config_path}: process names must be unique; duplicated: {', '.join(duplicates)}"
        )
    endpoints = config.get("endpoints", {})
    if not isinstance(endpoints, Mapping):
        raise DeployConfigError("endpoints must be an object")
    for process in processes:
        dependencies = process.get("depends_on", [])
        if not isinstance(dependencies, list) or any(not isinstance(dep, str) for dep in dependencies):
            raise DeployConfigError(f"process {process['name']!r}: depends_on must be a list of names")
        if any(dep not in names for dep in dependencies):
            raise DeployConfigError(f"process {process['name']!r}: unknown dependency")
        if "ready" in process and not isinstance(process["ready"], str) and not _command_list(process["ready"]):
            raise DeployConfigError(
                f"process {process['name']!r}: ready must be a string or non-empty list of strings"
            )
        for field in ("cwd", "endpoint", "advertise_host"):
            if field in process and not isinstance(process[field], str):
                raise DeployConfigError(f"process {process['name']!r}: {field} must be a string")
        if process.get("role", "services") not in ("services", "generator"):
            raise DeployConfigError(f"process {process['name']!r}: role must be services or generator")
        if not isinstance(process.get("env", {}), Mapping):
            raise DeployConfigError(f"process {process['name']!r}: env must be an object")
        try:
            ready_timeout = float(process.get("ready_timeout", config.get("ready_timeout", 3600)))
            if not math.isfinite(ready_timeout):
                raise ValueError("ready_timeout must be finite")
            if ready_timeout <= 0:
                raise ValueError("ready_timeout must be positive")
            process_executor_config(config, process, Path("."), 3600, Path(config_path))
        except (ValueError, TypeError, ImportError, AttributeError) as exc:
            raise DeployConfigError(f"process {process['name']!r}: {exc}") from exc

    # Stable dependency order, rather than relying on hand-ordered YAML lists.
    by_name = {process["name"]: process for process in processes}
    ordered: list[dict[str, Any]] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visiting:
            raise DeployConfigError(f"process dependency cycle at {name!r}")
        if name in visited:
            return
        visiting.add(name)
        for dependency in by_name[name].get("depends_on", []):
            visit(dependency)
        visiting.remove(name)
        visited.add(name)
        ordered.append(by_name[name])

    for name in names:
        visit(name)
    return ordered
