"""Run lifecycle: render, launch headless, collect, clean up exactly.

One run is one process of the harness binary inside a throwaway root:
the rendered files land under the root, the descriptor's relocation
environment points the binary's whole configuration at it, the binary runs
headless in an empty ``workspace/`` working directory, and the trajectory is
read back before the root is removed. The bundled harnesses re-read their
whole configuration at process start and accept environment variables that
relocate their config and session roots, so the inverse of a run is
exactly "delete the root" - no shared state survives.

``launch_agent`` is the launch itself: write the rendered files, prepare the
writable directories and run the process. A task runs it in a throwaway
root; harness evolution runs the deployment's coding agent with it in a
step's workspace. ``read_session`` reads back the agent's session log.

Cleanup is audited, not assumed: every file found under the root that the
run did not write, is not under ``workspace/`` (the task's own output
area), and does not match the descriptor's cleanup whitelist is reported as
``residue``. The whitelist is where adapter traps live - opencode's boot
mutates its own config directory (npm install, ``.gitignore``), and both
harnesses write session storage; those are declared, everything else is a
finding.
"""

from __future__ import annotations

import os
import secrets
import shutil
import stat
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from reef.core.plain_files import copy_plain_tree
from reef.execution.processes import CURRENT_PROCESS_SCOPE
from reef.execution.sandbox.environment import execute
from reef.execution.sandbox.process import (
    LocalExecutor,
    ProcessOutcome,
    ProgramExecutor,
    ProgramLaunchError,
    ProgramOutputError,
    ProgramTimeoutError,
)
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runs.trajectory import TrajectoryError, reader_for, session_copy
from reef.protocol.base import ReefError


class TaskRunError(ReefError):
    """The run could not be launched or torn down."""


class TaskTimeoutError(TaskRunError):
    """The run started and did not end within its time limit, so the tree, not the environment, failed it."""


class TaskOutputError(TaskRunError):
    """The run ended, and Reef cannot read what its own processes left, so the tree, not the environment, failed it."""


class TrajectoryKeepError(ReefError):
    """The run completed but its trajectory could not be kept, so the step has no record of it."""


#: The file under an agent's home that holds its standard input.
STDIN_FILE = "reef-stdin.txt"
#: What a shell exits with when it cannot run a command, or does not find it.
SHELL_LAUNCH_FAILURES = (126, 127)


@dataclass(frozen=True)
class TaskResult:
    """One headless invocation's observable outcome."""

    exit_code: int
    stdout: str
    stderr: str
    trajectory: tuple[dict[str, Any], ...]
    residue: tuple[str, ...]


def repair_modes(root: Path) -> None:
    """Give the owner of the directory ``root`` access to each entry in it again, where a run took it away.

    Links stay as they are, and so does an entry of another owner.
    """
    if root.is_symlink():
        return
    with suppress(OSError):
        root.chmod(stat.S_IMODE(root.stat().st_mode) | stat.S_IRWXU)
    # The walk opens a directory only after the loop below has repaired it.
    for directory, directories, files in os.walk(root):
        for names, access in ((directories, stat.S_IRWXU), (files, stat.S_IRUSR | stat.S_IWUSR)):
            for name in names:
                path = os.path.join(directory, name)
                with suppress(OSError):
                    mode = os.lstat(path).st_mode
                    if not stat.S_ISLNK(mode) and mode & access != access:
                        os.chmod(path, stat.S_IMODE(mode) | access)


def files_below(root: Path) -> Iterator[str]:
    """The path of each file below ``root``, relative to it. Leave out one whose path is too long to open."""
    for directory, _, names in os.walk(root):
        for name in names:
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                yield Path(path).relative_to(root).as_posix()


def remove_any_tree(root: Path) -> None:
    """Remove the directory ``root``, whatever its permissions are and however deep it is.

    ``shutil.rmtree`` enters one directory within another, so a deep enough tree stops it. This moves each directory up
    to ``root`` before it enters it.
    """
    root.chmod(stat.S_IRWXU)
    waiting = [root]
    while waiting:
        directory = waiting.pop()
        with os.scandir(directory) as entries:
            for entry in list(entries):
                if entry.is_dir(follow_symlinks=False):
                    # The move of a directory also writes its entry for the one above.
                    os.chmod(entry.path, stat.S_IRWXU)
                    moved = root / f"reef-removed-{uuid4().hex}"
                    os.rename(entry.path, moved)
                    waiting.append(moved)
                else:
                    os.unlink(entry.path)
        if directory != root:
            directory.rmdir()
    root.rmdir()


def remove_run_root(root: Path) -> None:
    """Remove a root, also one that its run damaged. A link in its place goes, and what it leads to stays."""

    if root.is_symlink():
        root.unlink()
    if not root.exists():
        return

    try:
        shutil.rmtree(root)
    except (OSError, RecursionError):
        if not root.exists() and not root.is_symlink():
            return
        try:
            remove_any_tree(root)
        except OSError as exc:
            raise TaskRunError(f"cannot remove run root {root}: {exc}") from exc


def keep_trajectory(source: Path, target: Path) -> None:
    """Copy the trajectory directory out of the root; a crash before any event leaves nothing to keep."""
    if not source.is_dir():
        return
    try:
        # Executors may create the writable session directory before the harness starts.
        if not any(source.iterdir()):
            return
        # Links are copied as links so an evolved tool cannot pull an outside file into the record, and a pipe is left
        # out. An existing target is refused so a kept record is never merged over.
        copy_plain_tree(source, target, keep_links=True)
    except OSError as exc:
        raise TrajectoryKeepError(f"cannot keep run trajectory under {target}: {exc}") from exc


def whitelisted(path: str, patterns: tuple[str, ...]) -> bool:
    pure = PurePosixPath(path)
    for pattern in patterns:
        # "dir/**" whitelists a whole subtree; other patterns are plain
        # glob matches against the root-relative path.
        if pattern.endswith("/**"):
            prefix = pattern[:-3]
            if path == prefix or path.startswith(prefix + "/"):
                return True
        elif pure.match(pattern):
            return True
    return False


def headless_env(descriptor: AdapterDescriptor, root: Path) -> dict[str, str]:
    """The descriptor's relocation environment pointed at ``root``, and ``root`` as ``HOME`` unless the descriptor
    relocates it itself: config discovery that ignores the relocation variables still lands inside ``root``, not in
    the operator's real home."""
    env = {key: value.replace("{root}", str(root)) for key, value in descriptor.env.items()}
    env.setdefault("HOME", str(root))
    return env


def headless_argv(
    descriptor: AdapterDescriptor, binary: str, task: str, root: Path, *, resume: bool = False
) -> list[str]:
    """The descriptor's headless invocation of ``binary``, with ``task`` in its ``{task}`` slots and ``root``,
    the run root, in its ``{root}`` slots, such as the path of the plugin a flag loads.

    With ``resume`` the invocation continues the agent's last session in ``root`` (the descriptor's
    ``resume_argv``). ``ProgramLaunchError`` when the adapter declares no such invocation."""
    if resume:
        if not descriptor.resume_argv:
            raise ProgramLaunchError(f"adapter {descriptor.name!r} cannot continue a session: it has no resume_argv")
        template = descriptor.resume_argv
    else:
        template = descriptor.argv
    return [binary, *(token.replace("{root}", str(root)).replace("{task}", task) for token in template)]


def headless_command(
    descriptor: AdapterDescriptor, binary: str, instruction: str, root: Path
) -> tuple[list[str], str | None]:
    """The arguments and the standard input that give ``instruction`` to the agent, as ``launch_agent`` takes them.

    An agent that reads its task from stdin (``task_on_stdin``) gets it there: pi takes an argument that starts with
    "-" or "@" for an option or a file, and Linux refuses an argument over 128 KiB.
    """
    if not descriptor.task_on_stdin:
        return headless_argv(descriptor, binary, instruction, root), None
    without_task = replace(descriptor, argv=tuple(token for token in descriptor.argv if token != "{task}"))
    return headless_argv(without_task, binary, "", root), instruction


def write_rendered(descriptor: AdapterDescriptor, files: Mapping[str, str], directory: Path, root: str) -> None:
    """Write the rendered ``files`` under ``directory``, with ``{root}`` in each config file as ``root``.

    ``ProgramLaunchError`` for a path that leaves ``directory`` or a file that cannot be written.
    """
    for relative, text in descriptor.place_root(files, root).items():
        relative_path = PurePosixPath(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ProgramLaunchError(f"render path {relative!r} escapes the run root")
        target = directory / relative_path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        except (OSError, UnicodeEncodeError) as exc:
            raise ProgramLaunchError(f"cannot write render path {relative!r}: {exc}") from exc


def launch_agent(
    descriptor: AdapterDescriptor,
    executor: ProgramExecutor,
    argv: Sequence[str],
    files: Mapping[str, str],
    env: Mapping[str, str],
    *,
    root: Path,
    home: Path,
    cwd: Path,
    timeout: float,
    stdin: str | None = None,
    writable: Sequence[Path] = (),
    readonly: Sequence[Path] = (),
) -> ProcessOutcome:
    """Run ``argv`` as ``descriptor``'s agent over the rendered ``files``, and wait for it.

    ``root`` holds everything the process may see, and ``cwd``, its working
    directory, is writable. ``files`` are written under ``home``, with
    ``{root}`` as ``home``, and stay read-only; the descriptor's state
    directories under ``home`` (``writable_paths``) and ``writable`` stay
    writable, and ``readonly`` names more paths the process only reads.
    ``stdin`` is the process's standard input, which is empty without it.
    Raises ``ProgramTimeoutError`` as the executor does, and ``ProgramLaunchError``
    when a file cannot be written or the process cannot start.
    """
    shell_name = f"reef-launch-{secrets.token_hex(8)}"
    if stdin is not None:
        # A shell opens the input where the process runs, so this works in every executor: bwrap's own standard input
        # holds the environment, and a cloud sandbox has the run root's files but no pipe from here.
        files = {**files, STDIN_FILE: stdin}
        script = 'input=$1; shift; exec "$@" <"$input"'
        argv = ["/bin/sh", "-c", script, shell_name, str(home.absolute() / STDIN_FILE), *argv]
    write_rendered(descriptor, files, home, str(home))
    state = tuple(home / PurePosixPath(relative) for relative in descriptor.writable_paths)
    try:
        cwd.mkdir(parents=True, exist_ok=True)
        for path in state:
            path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ProgramLaunchError(f"cannot prepare writable run state: {exc}") from exc
    outcome = execute(
        executor,
        list(argv),
        root=root,
        workspace=cwd,
        env=dict(env),
        timeout=timeout,
        writable_paths=(*state, *writable),
        readonly_paths=(*(home / PurePosixPath(relative) for relative in files), *readonly),
    )
    # The shell starts its own error with its $0, a name that the agent never sees. Without such an error the agent ran,
    # and the exit code is its own.
    if outcome.exit_code in SHELL_LAUNCH_FAILURES and f"{shell_name}: " in outcome.stderr:
        raise ProgramLaunchError(f"could not run harness binary: {outcome.stderr.strip()}")
    return outcome


def read_session(descriptor: AdapterDescriptor, home: Path) -> list[Mapping[str, Any]]:
    """The session log of the agent whose home is ``home``, read by the descriptor's trajectory reader."""
    reader = reader_for(descriptor.trajectory_format)
    with session_copy(home / descriptor.trajectory_path) as sessions:
        return list(reader(sessions))


def run_task(
    descriptor: AdapterDescriptor,
    files: Mapping[str, str],
    task: str,
    *,
    binary: str | None = None,
    timeout: float = 600.0,
    executor: ProgramExecutor | None = None,
    keep_dir: Path | None = None,
) -> TaskResult:
    """Run one headless run of ``descriptor``'s harness over ``files``.

    ``binary`` overrides the descriptor's binary name (the seam hermetic
    tests drive a fake harness through); ``task``, the instruction or the task directory the adapter takes,
    substitutes into the
    descriptor's argv template. ``executor`` decides how the process runs
    (the default local subprocess, or a sandbox); the rendered files,
    relocation environment, trajectory read, and residue collection are the
    same for every executor. Only an executor that runs on the Reef host
    keeps the descriptor's ``host_env`` from the service and, on macOS, makes
    the root of an adapter with ``is_root_bind_mounted`` under
    ``~/.reef/runs`` rather than the temp directory. The run root is removed before this returns, success
    or failure; ``keep_dir`` receives a copy of the trajectory directory
    first, so a step record can hold what the root held, unless the active
    ``ProcessScope`` is closed (cancelled), and a copy that
    fails raises ``TrajectoryKeepError`` rather than a ``TaskRunError``.
    """
    executor = executor or LocalExecutor()
    # Adapters can validate a conditional boundary (for example, remote task
    # containers with a sandboxed runner). Otherwise keep the default refusal
    # to nest an adapter's local container inside bubblewrap.
    if descriptor.execution_validator is not None:
        try:
            descriptor.execution_validator(files, executor)
        except ProgramLaunchError as exc:
            raise TaskRunError(str(exc)) from exc
    elif descriptor.self_isolating and not executor.runs_on_host:
        raise TaskRunError(
            f"adapter {descriptor.name!r} isolates runs in its own container, which runs only on the Reef "
            "host; set sandbox.harness-runs.provider to none and let the adapter's container be the boundary"
        )
    reader = reader_for(descriptor.trajectory_format)  # fail before any disk work
    # Docker on macOS runs in a VM that shares the home directory with the host, and colima does not share the temp
    # directory, so a root the binary bind-mounts from lives under the home there. Linux Docker shares every path,
    # and an executor off the Reef host runs no local container.
    if descriptor.is_root_bind_mounted and executor.runs_on_host and sys.platform == "darwin":
        parent = Path.home() / ".reef" / "runs"
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise TaskRunError(f"cannot create the run root directory {parent}: {exc}") from exc
    else:
        parent = None
    root = Path(tempfile.mkdtemp(prefix=f"reef-run-{descriptor.name}-", dir=parent))
    try:
        env = headless_env(descriptor, root)
        if executor.runs_on_host:
            # Host tools the relocated HOME would hide keep the service's own settings; a sandbox forwards only
            # its explicit env_from.
            for key, default in descriptor.host_env.items():
                value = os.environ.get(key) or default.replace("{home}", str(Path.home()))
                if value:
                    env[key] = value
        argv, stdin = headless_command(descriptor, binary or descriptor.binary, task, root)
        try:
            outcome = launch_agent(
                descriptor,
                executor,
                argv,
                files,
                env,
                root=root,
                home=root,
                cwd=root / "workspace",
                timeout=timeout,
                stdin=stdin,
            )
        except ProgramTimeoutError as exc:
            raise TaskTimeoutError(str(exc)) from exc
        except ProgramOutputError as exc:
            raise TaskOutputError(str(exc)) from exc
        except ProgramLaunchError as exc:
            raise TaskRunError(str(exc)) from exc
        # A run that could hide its log from Reef would have no score, and the evaluation would drop its pair.
        repair_modes(root)
        with session_copy(root / descriptor.trajectory_path) as sessions:
            try:
                trajectory = reader(sessions)
            # The agent can also make a directory with the name of a log. The copy holds nothing else that is not a file.
            except (TrajectoryError, IsADirectoryError) as exc:
                # The runner of a task directory writes the log itself. Any other log is the agent's own.
                if descriptor.takes_task_directory:
                    raise
                raise TaskOutputError(str(exc)) from exc
        written = {*([] if stdin is None else [STDIN_FILE]), *(str(PurePosixPath(relative)) for relative in files)}
        residue = tuple(
            sorted(
                relative
                for relative in files_below(root)
                if relative not in written
                and not relative.startswith("workspace/")
                and not whitelisted(relative, descriptor.cleanup_whitelist)
            )
        )
        return TaskResult(
            exit_code=outcome.exit_code,
            stdout=outcome.stdout,
            stderr=outcome.stderr,
            trajectory=trajectory,
            residue=residue,
        )
    finally:
        try:
            scope = CURRENT_PROCESS_SCOPE.get()
            if keep_dir is not None and (scope is None or not scope.closed):
                # A run that hid its log and then failed must still end with its own failure.
                repair_modes(root)
                keep_trajectory(root / descriptor.trajectory_path, keep_dir)
        finally:
            remove_run_root(root)
