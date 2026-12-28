"""The Harbor agent configuration of a harness tree that plays a task in the task's container."""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping
from pathlib import Path

from harbor.models.task.config import TaskConfig

from reef.harness.adapters.descriptor import AdapterDescriptor, InstallSpec
from reef.harness.harbor.agent import AGENT_SETUP_TIMEOUT_SECONDS, CONTAINER_ROOT, TreeAgent, can_run_in_task_container
from reef.harness.runs.run import headless_env


def adapter_agent_kwargs(
    descriptor: AdapterDescriptor, install: InstallSpec, files_dir: Path, timeout: float, *, deps: tuple[str, ...] = ()
) -> dict[str, object]:
    """The keyword arguments of an ``AdapterAgent`` for ``descriptor``, whose install is ``install``."""
    return {
        "install_kind": install.kind,
        "repository": install.repository,
        "ref": install.ref,
        "extras": list(install.extras),
        "overrides": list(install.overrides),
        "package": install.package,
        "version": install.version,
        "binary": descriptor.binary,
        "argv": list(descriptor.container_argv or descriptor.argv),
        "env": {**headless_env(descriptor, Path(CONTAINER_ROOT)), **descriptor.container_env},
        "writable_paths": list(descriptor.writable_paths),
        "sessions": descriptor.trajectory_path,
        "trajectory_format": descriptor.trajectory_format,
        "files_dir": str(files_dir),
        "timeout_s": timeout,
        "task_skills": descriptor.task_skills_path,
        "task_on_stdin": descriptor.task_on_stdin,
        "deps": list(dict.fromkeys((*descriptor.deps, *deps))),
        "packages": list(install.packages),
        "commands": dict(install.commands),
    }


def tree_agent(
    descriptor: AdapterDescriptor,
    *,
    api: str,
    tree_dir: Path,
    files_dir: Path,
    timeout: float,
    bridge: bool = False,
    deps: tuple[str, ...] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """The Harbor agent configuration that runs the tree in ``tree_dir``, with the placeholders of the model binding,
    as ``TaskRolloutRunner``'s ``agent``. ``bridge`` bridges the container's loopback to the binding's loopback URL
    (``TreeAgent``). ``env`` holds the variables that Harbor sets for each command of the agent; the adapter's own
    variables win over them. ``ValueError`` for an adapter that cannot run in a task's container."""
    install = descriptor.install
    if install is None or not can_run_in_task_container(descriptor):
        raise ValueError(f"adapter {descriptor.name!r} cannot play a Harbor task directory in the task's container")
    return {
        "import_path": f"{TreeAgent.__module__}:{TreeAgent.__name__}",
        "override_setup_timeout_sec": AGENT_SETUP_TIMEOUT_SECONDS,
        "kwargs": {
            **adapter_agent_kwargs(descriptor, install, files_dir, timeout, deps=deps),
            "adapter": descriptor.name,
            "tree_dir": str(tree_dir),
            "model": "{model}",
            "base_url": "{base_url}",
            "api_key": "{api_key}",
            "api": api,
            "bridge": bridge,
        },
        **({"env": dict(env)} if env else {}),
    }


def task_agent_tools(descriptor: AdapterDescriptor, task: Path) -> tuple[str, ...]:
    """The settings of the Harbor task directory ``task`` that ``TreeAgent`` does not give ``descriptor``'s agent.

    ``mcp_servers`` for an adapter that names no ``task_mcp``, or none for the transport of one of the servers;
    ``mcp_servers headers`` for a server with HTTP headers, which no adapter's agent gets; and ``skills_dir`` for
    an adapter that names no ``task_skills_path``.
    """
    environment = TaskConfig.model_validate_toml((task / "task.toml").read_text(encoding="utf-8")).environment
    mcp, servers = descriptor.task_mcp, environment.mcp_servers
    return (
        *(
            ("mcp_servers",)
            if servers and (mcp is None or any(server.transport not in mcp.entries for server in servers))
            else ()
        ),
        *(("mcp_servers headers",) if any(server.headers for server in servers) else ()),
        *(("skills_dir",) if environment.skills_dir and descriptor.task_skills_path is None else ()),
    )


def trial_directory(trial_uri: str | None) -> Path | None:
    """The local trial directory that Harbor's ``file://`` trial URI names, or ``None``."""
    if trial_uri is None or not trial_uri.startswith("file://"):
        return None
    path = Path(urllib.parse.unquote(urllib.parse.urlparse(trial_uri).path))
    return path if path.is_dir() else None


__all__ = [
    "adapter_agent_kwargs",
    "task_agent_tools",
    "tree_agent",
    "trial_directory",
]
