"""Run Harbor task directories with prompt-adapter agents in task containers.

Split out from ``reef.harness.harbor.agent`` with zero back-references.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import urllib.parse
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from harbor.models.task.config import TaskConfig

from reef.core.tasks.harbor import HarborTaskError, primary_reward, task_instruction
from reef.execution.sandbox.environment import run_sync
from reef.execution.sandbox.process import ProgramLaunchError
from reef.harness.adapters.descriptor import AdapterDescriptor, InstallSpec
from reef.harness.harbor.agent import (
    AGENT_SETUP_TIMEOUT_SECONDS,
    CONTAINER_ROOT,
    SESSIONS_DIR,
    AdapterAgent,
    TreeAgent,
    can_run_in_task_container,
)
from reef.harness.harbor.rollouts import COMMAND_FILE, ReefEvalLab, TaskLab, TaskRolloutError
from reef.harness.runs.run import TaskResult, TaskRunError, headless_env, write_rendered
from reef.harness.runs.trajectory import reader_for


def adapter_agent_kwargs(
    descriptor: AdapterDescriptor, install: InstallSpec, files_dir: Path, timeout: float, *, deps: tuple[str, ...] = ()
) -> dict[str, object]:
    """The keyword arguments of an ``AdapterAgent`` for ``descriptor``, whose install is ``install``."""
    return {
        "install_kind": install.kind,
        "repository": install.repository,
        "ref": install.ref,
        "extras": list(install.extras),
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


def run_harbor_task(
    descriptor: AdapterDescriptor,
    files: Mapping[str, str],
    task: str,
    *,
    timeout: float = 600.0,
    keep_dir: Path | None = None,
    lab: TaskLab | None = None,
    work_directory: Path | None = None,
) -> TaskResult:
    """Run one run of ``descriptor``'s agent on the Harbor task directory ``task``, in the task's container.

    ``files`` is the rendered tree; its model binding must name an address that the container reaches.
    ``lab`` runs the trial (reef-eval's Lab under a fresh directory by default, the seam a test replaces).
    The result's trajectory is one ``verifier`` event, then the adapter's reading of the agent's session files;
    ``exit_code``, ``stdout`` and ``stderr`` are the agent command's, and an agent that never ran reports exit
    code 1 with the trial's error. ``keep_dir`` receives a copy of the session files. ``work_directory`` is the
    directory under which the run has its own directory while it runs, made when it is missing, or None for the
    system's temp directory; the Docker daemon must see it at the same path. On macOS it has no effect: the run is
    under ``~/.reef/runs``. A worker on another host gets None, because the path is the driver's. ``TaskRunError`` when
    the adapter cannot run in a container, the run's directory cannot be made, or the trial cannot start.
    """
    if not can_run_in_task_container(descriptor):
        raise TaskRunError(
            f"adapter {descriptor.name!r} cannot play a Harbor task directory in the task's container: "
            "it needs an npm, uv or git install, and a command that takes the task as text"
        )
    install = descriptor.install
    if install is None:
        raise TaskRunError(f"adapter {descriptor.name!r} declares no install")
    reader = reader_for(descriptor.trajectory_format)  # fail before the container starts
    task_path = Path(task)
    try:
        task_instruction(task_path)
    except HarborTaskError as exc:
        raise TaskRunError(f"{task!r} is not a Harbor task directory: {exc}") from exc
    # Harbor bind-mounts the trial's directories into the task's container. Docker on macOS runs in a VM that
    # shares the home directory with the host and, under colima, not the temp directory.
    parent = Path.home() / ".reef" / "runs" if sys.platform == "darwin" else work_directory
    try:
        if parent is not None:
            parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"reef-task-run-{descriptor.name}-", dir=parent))
    except OSError as exc:
        raise TaskRunError(f"cannot create a run directory in {parent or tempfile.gettempdir()}: {exc}") from exc
    try:
        tree_dir = work / "tree"
        try:
            write_rendered(descriptor, files, tree_dir, CONTAINER_ROOT)
        except ProgramLaunchError as exc:
            raise TaskRunError(str(exc)) from exc
        tree_dir.mkdir(exist_ok=True)
        agent = {
            "import_path": f"{AdapterAgent.__module__}:{AdapterAgent.__name__}",
            "override_setup_timeout_sec": AGENT_SETUP_TIMEOUT_SECONDS,
            "kwargs": adapter_agent_kwargs(descriptor, install, tree_dir, timeout),
        }
        runner = lab or ReefEvalLab(work / "lab")
        try:
            row = run_sync(
                runner.run(
                    task_path,
                    agent,
                    key=uuid.uuid4().hex,
                    tags={},
                    overrides={"environment": {"type": "docker"}},
                )
            )
        except TaskRolloutError as exc:
            raise TaskRunError(str(exc)) from exc
        trial = trial_directory(row.trial_uri)
        agent_dir = None if trial is None else trial / "agent"
        command = None if agent_dir is None else agent_dir / COMMAND_FILE
        sessions = None if agent_dir is None else agent_dir / SESSIONS_DIR
        if command is not None and command.is_file():
            ran = json.loads(command.read_text(encoding="utf-8"))
            exit_code, stdout, stderr = int(ran["exit_code"]), str(ran["stdout"]), str(ran["stderr"])
        else:
            exit_code, stdout, stderr = 1, "", row.error
        rewards = dict(row.rewards)
        verifier = {
            "type": "verifier",
            "task": task,
            "rewards": rewards,
            "reward": primary_reward(rewards),
            "failed": not rewards,
            "error": row.error,
        }
        session_events: tuple[dict[str, Any], ...] = ()
        if sessions is not None and sessions.is_dir():
            session_events = reader(sessions)
            if keep_dir is not None and any(sessions.iterdir()):
                shutil.copytree(sessions, keep_dir, symlinks=True)
        return TaskResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            trajectory=(verifier, *session_events),
            residue=(),
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


__all__ = [
    "adapter_agent_kwargs",
    "run_harbor_task",
    "task_agent_tools",
    "tree_agent",
    "trial_directory",
]
