"""The processes that ``reef serve`` starts run inside an Executor worker, locally or on a remote node.

Only this boundary owns Popen, process groups and node-local readiness probes.
The deployment orchestrator exchanges serializable metadata and RPCs.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import yaml

from reef.core.config import interpolate_config
from reef.execution import owner_guard
from reef.execution.group_guard import GroupGuard
from reef.execution.listener import LISTENER_FD_ENV
from reef.execution.process_key import PROCESS_KEY_ENV
from reef.execution.standby import STANDBY_FILE_ENV, seconds_since_standby

DEFAULT_GRACE_TIMEOUT_SECONDS = 30
_PROCESS_REAP_TIMEOUT = 5


def log_status(message: str) -> None:
    """Print one status line of the deployment to stderr."""
    # A hung-up terminal raises OSError, a closed stream ValueError. Neither should interrupt cleanup.
    with contextlib.suppress(OSError, ValueError):
        print(f"[reef] {message}", file=sys.stderr)


def _command_argv(config: Mapping[str, Any], command: str | Sequence[str]) -> list[str]:
    if isinstance(command, str):
        return shlex.split(interpolate_config(config, command))
    return [interpolate_config(config, argument) for argument in command]


def _with_path_entry(current: str | None, entry: Path) -> str:
    """``current`` with ``entry`` appended once, in ``os.pathsep`` form."""
    entries = [item for item in (current or "").split(os.pathsep) if item]
    if str(entry) not in entries:
        entries.append(str(entry))
    return os.pathsep.join(entries)


class ProcessWorker:
    """Own a set of node-local process trees (one per deployment worker).

    ``routing_owner_descriptors`` lists, in start order, the write end of each managed routing Reef server's
    owner pipe; it starts empty and holds at most one per such child. The child inherits only the read end,
    so it sees end of file when this worker closes the write end or dies. ``shutdown`` closes and clears
    them after its termination attempts (SIGTERM, the grace period, SIGKILL and a bounded wait to reap each
    leader), whether or not every process was confirmed to have exited.

    ``listeners`` maps a process name to the listening socket that the process serves on (``reef.execution.
    listener``). The process inherits the socket under ``LISTENER_FD_ENV``; this worker closes its own copy once
    it has tried to start the process, so only the child holds the port afterwards.

    ``guard`` stops the process groups when this worker's process ends without ``shutdown``, such as by SIGKILL.
    """

    def __init__(
        self,
        config: dict[str, Any],
        processes: Sequence[dict[str, Any]],
        run_dir: Path,
        ready_timeout_default: int,
        config_path: str | Path,
        source_root: Path | None = None,
        listeners: Mapping[str, socket.socket] | None = None,
    ) -> None:
        self.config = config
        self.processes = processes
        self.listeners = dict(listeners or {})
        self.run_dir = run_dir.resolve()
        self.ready_timeout_default = ready_timeout_default
        self.config_path = Path(config_path).resolve()
        self.source_root = source_root
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        # Every POSIX process starts a fresh session, so its process-group ID
        # is the leader PID. Keep that identity after the leader exits:
        # launchers such as Ray and SGLang can leave workers alive after their
        # direct child has gone, and shutdown must still reach those workers.
        self._process_groups: dict[str, int] = {}
        self.guard = GroupGuard()
        self._log_fps: dict[str, TextIO] = {}
        self.log_starts: dict[str, int] = {}
        self._names = [process["name"] for process in processes]
        #: The random key of each process, which its readiness probe expects (``reef.execution.process_key``).
        self.process_keys = {name: uuid.uuid4().hex for name in self._names}
        self.routing_owner_descriptors: list[int] = []

    def _pid_file(self, name: str) -> Path:
        return self.run_dir / f"{name}.pid"

    def _log_file(self, name: str) -> Path:
        return self.run_dir / f"{name}.log"

    def standby_file(self, name: str) -> Path:
        # Two deployments can share a run directory during an upgrade, so each supervisor has its own file.
        return self.run_dir / f"{name}.{os.getpid()}.standby"

    def _is_alive(self, name: str) -> bool:
        proc = self._procs.get(name)
        return proc is not None and proc.poll() is None

    def _process_env(self, process: Mapping[str, Any]) -> dict[str, str]:
        """The environment a process and its ready probe run under.

        Append the recipe source root so inherited packages keep precedence.
        A process's explicit env map can still replace the whole variable.
        """
        env = dict(os.environ)
        env["REEF_CONFIG"] = str(self.config_path)
        if self.source_root is not None:
            env["PYTHONPATH"] = _with_path_entry(env.get("PYTHONPATH"), self.source_root)
        for k, v in (process.get("env") or {}).items():
            env[k] = interpolate_config(self.config, str(v))
        env[PROCESS_KEY_ENV] = self.process_keys[process["name"]]
        cuda = process.get("cuda")
        if cuda is not None:
            env["CUDA_VISIBLE_DEVICES"] = interpolate_config(self.config, str(cuda))
        return env

    def _start_process(self, process: Mapping[str, Any]) -> None:
        name = process["name"]
        if self._is_alive(name):
            log_status(f"{name}: already running (pid {self._procs[name].pid})")
            return
        command = _command_argv(self.config, process["command"])
        env = self._process_env(process)
        # A report that an earlier run left does not speak for this process.
        self.standby_file(name).unlink(missing_ok=True)
        env[STANDBY_FILE_ENV] = str(self.standby_file(name))
        log_status(f"starting {name}: {shlex.join(command)}")
        # The handle outlives this scope (closed in stop()); a context manager
        # would close it under the running process.
        log_fp = open(self._log_file(name), "a")  # noqa: SIM115
        self._log_fps[name] = log_fp
        self.log_starts[name] = os.fstat(log_fp.fileno()).st_size
        # Logs stay on the worker node and are tailed through Executor RPC.
        read_descriptor: int | None = None
        write_descriptor: int | None = None
        managed_http = name == "reef" and "REEF_ROUTING_CONTROL_FILE" in (process.get("env") or {})
        if managed_http:
            read_descriptor, write_descriptor = os.pipe()
            env["REEF_ROUTING_OWNER_FD"] = str(read_descriptor)
        listener = self.listeners.pop(name, None)
        if listener is not None:
            env[LISTENER_FD_ENV] = str(listener.fileno())
        inherited = tuple(
            descriptor
            for descriptor in (read_descriptor, None if listener is None else listener.fileno())
            if descriptor is not None
        )
        try:
            proc = self._spawn(
                command,
                env=env,
                cwd=interpolate_config(self.config, process["cwd"]) if process.get("cwd") else None,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                **({"pass_fds": inherited} if inherited else {}),
            )
        except OSError as exc:
            if write_descriptor is not None:
                os.close(write_descriptor)
            raise OSError(exc.errno, f"process {name!r} could not start: {exc.strerror}", exc.filename) from exc
        finally:
            if read_descriptor is not None:
                os.close(read_descriptor)
            if listener is not None:
                listener.close()
        if write_descriptor is not None:
            self.routing_owner_descriptors.append(write_descriptor)
        self._procs[name] = proc
        if os.name == "posix":
            self._process_groups[name] = proc.pid
        self._pid_file(name).write_text(str(proc.pid))

    def _spawn(self, command: Sequence[str], **options: Any) -> subprocess.Popen[bytes]:
        return self.guard.spawn(command, **options)

    def start(self) -> None:
        for process in self.processes:
            self._start_process(process)
        log_status(f"stack up. logs: {self.run_dir}/*.log")

    def _safe_process_group(self, name: str, proc: subprocess.Popen[bytes]) -> int | None:
        """Return the spawn-time PGID only when it is safe to signal."""
        pgid = self._process_groups.get(name)
        if os.name != "posix" or pgid is None or pgid <= 1 or pgid != proc.pid or pgid == os.getpgrp():
            return None

        # A process group may outlive its leader, but the numeric PID can be
        # reused once that group disappears.  If the leader has exited and a
        # process with its PID is present again, the stored PGID is stale and
        # must never be signalled.  ``getpgid`` raising is the expected state
        # while descendants keep the original leaderless group alive.
        leader_exited = proc.poll() is not None
        try:
            current_pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            if not leader_exited and proc.poll() is None:
                return None
        except PermissionError:
            return None
        else:
            if leader_exited or current_pgid != pgid:
                return None
        return pgid

    def _process_tree_alive(self, name: str, proc: subprocess.Popen[bytes]) -> bool:
        """Whether a managed leader or one of its process-group children lives."""
        # Reap an exited direct child before probing the group; otherwise its
        # zombie can make killpg(..., 0) report a group that has already gone.
        proc.poll()
        pgid = self._safe_process_group(name, proc)
        if pgid is None:
            return proc.returncode is None
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return proc.returncode is None
        except PermissionError:
            # The group still exists even if the current process unexpectedly
            # lost permission to signal it.
            return True
        return True

    def _signal_process_tree(self, name: str, proc: subprocess.Popen[bytes], signum: int) -> None:
        """Signal one process's whole tree, with a direct-child test fallback."""
        pgid = self._safe_process_group(name, proc)
        if pgid is not None:
            try:
                os.killpg(pgid, signum)
                return
            except ProcessLookupError:
                pass
            except PermissionError:
                log_status(f"could not signal {name} process group {pgid}; falling back to leader {proc.pid}")
        if proc.poll() is None:
            if signum == signal.SIGTERM:
                proc.terminate()
            else:
                proc.kill()

    def shutdown(self, grace: float = DEFAULT_GRACE_TIMEOUT_SECONDS) -> None:
        """Kill process groups in reverse order: SIGTERM → wait → SIGKILL."""
        deadline = time.monotonic() + max(0, grace)
        targets = []
        for name in reversed(self._names):
            proc = self._procs.get(name)
            if proc is None or not self._process_tree_alive(name, proc):
                continue
            pgid = self._safe_process_group(name, proc)
            identity = f"process group {pgid}" if pgid is not None else f"pid {proc.pid}"
            log_status(f"stopping {name} ({identity})")
            self._signal_process_tree(name, proc, signal.SIGTERM)
            targets.append((name, proc))

        # Every group gets the full grace window concurrently. Waiting for
        # leaders one by one would both miss descendants and let an early
        # process consume the entire shared deadline.
        pending = targets
        while pending and time.monotonic() < deadline:
            pending = [(name, proc) for name, proc in pending if self._process_tree_alive(name, proc)]
            if pending:
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))

        pending = [(name, proc) for name, proc in pending if self._process_tree_alive(name, proc)]
        kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
        for name, proc in pending:
            log_status(f"{name}: process tree did not exit in {grace}s, SIGKILL")
            self._signal_process_tree(name, proc, kill_signal)

        reap_deadline = time.monotonic() + _PROCESS_REAP_TIMEOUT
        for name in reversed(self._names):
            proc = self._procs.get(name)
            if proc is None:
                continue
            if proc.poll() is None:
                try:
                    proc.wait(timeout=max(0, reap_deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    log_status(f"{name}: leader pid {proc.pid} could not be reaped after SIGKILL")
            group = self._process_groups.get(name)
            if group is not None and not self._process_tree_alive(name, proc):
                self.guard.remove(group)
            self._pid_file(name).unlink(missing_ok=True)
            self.standby_file(name).unlink(missing_ok=True)
        # The guard has a last try at a group that is left.
        self.guard.close()
        for descriptor in self.routing_owner_descriptors:
            os.close(descriptor)
        self.routing_owner_descriptors.clear()
        # A listener whose process never started is released with the deployment.
        for listener in self.listeners.values():
            listener.close()
        self.listeners.clear()
        for fp in self._log_fps.values():
            with contextlib.suppress(OSError):
                fp.close()

    def describe(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "pids": {name: proc.pid for name, proc in self._procs.items()},
            "run_dir": str(self.run_dir),
        }

    @property
    def host(self) -> str:
        return "127.0.0.1"

    def prepare(self, config: dict[str, Any]) -> dict[str, Any]:
        """Snapshot resolved endpoints on the execution node, before spawning."""
        self.config = config
        self.run_dir.mkdir(parents=True, exist_ok=True)
        managed_routing = any("REEF_ROUTING_CONTROL_FILE" in (process.get("env") or {}) for process in self.processes)
        if managed_routing:
            self.run_dir.chmod(0o700)
        self.config_path = self.run_dir / "runtime.yaml"
        fd = os.open(self.config_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            if managed_routing:
                os.fchmod(handle.fileno(), 0o600)
            yaml.safe_dump(config, handle, sort_keys=False)
        return self.describe()

    def probe(self, name: str, timeout: float = 5.0) -> bool:
        process = next(candidate for candidate in self.processes if candidate["name"] == name)
        if not self._is_alive(name):
            proc = self._procs.get(name)
            exit_status = f" (exit code {proc.returncode})" if proc is not None else ""
            raise RuntimeError(f"process {name!r} exited before ready{exit_status}")
        ready = process.get("ready")
        if not ready:
            return True
        with subprocess.Popen(
            interpolate_config(self.config, ready) if isinstance(ready, str) else _command_argv(self.config, ready),
            shell=isinstance(ready, str),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=self._process_env(process),
            cwd=interpolate_config(self.config, process["cwd"]) if process.get("cwd") else None,
            start_new_session=os.name == "posix",
        ) as probe:
            try:
                return probe.wait(timeout=timeout) == 0 and self._is_alive(name)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(probe.pid, signal.SIGKILL)
                else:
                    probe.kill()
                probe.wait()
                return False

    def seconds_since_standby(self, name: str) -> float | None:
        """The seconds since the standby wait of the process ended: 0 while it waits, None when it never waited."""
        return seconds_since_standby(self.standby_file(name))

    def status(self) -> dict[str, Any]:
        return {name: proc.poll() for name, proc in self._procs.items()}

    def request_stop(self, force: bool = False) -> None:
        signum = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
        for name in reversed(self._names):
            proc = self._procs.get(name)
            if proc is not None and self._process_tree_alive(name, proc):
                self._signal_process_tree(name, proc, signum)

    def tree_alive(self) -> bool:
        return any(self._process_tree_alive(name, proc) for name, proc in self._procs.items())

    def read_log(self, name: str, offset: int = 0) -> tuple[bytes, int]:
        """Read one chunk and report the current log length. Both offsets count bytes since this start.

        A rotation that empties the file (``copytruncate`` of logrotate) leaves it shorter than what was read. The next
        byte to read is then the first one of the file, and the offsets go on counting from before the rotation."""
        path = self._log_file(name)
        start = self.log_starts.get(name)
        if start is None or not path.exists():
            return b"", offset
        with path.open("rb") as handle:
            length = os.fstat(handle.fileno()).st_size
            if length < start + offset:
                start = self.log_starts[name] = -offset
            size = length - start
            handle.seek(start + offset)
            return handle.read(min(65536, max(0, size - offset))), size


class RayProcessWorker(ProcessWorker):
    """Ray assigns the node and CUDA visibility; child processes inherit both."""

    def __init__(
        self,
        config: dict[str, Any],
        processes: Sequence[dict[str, Any]],
        run_dir: Path,
        ready_timeout_default: int,
        config_path: str | Path,
        source_root: Path | None = None,
    ) -> None:
        if os.name != "posix":
            raise ValueError("Ray process supervision requires POSIX")
        self._leases: list[int] = []
        node_dir = Path(tempfile.mkdtemp(prefix="reef-process-"))
        super().__init__(
            config, processes, node_dir, ready_timeout_default, node_dir / "runtime.yaml", source_root=source_root
        )

    def _spawn(self, command: Sequence[str], **options: Any) -> subprocess.Popen[bytes]:
        read_fd, write_fd = os.pipe()
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(owner_guard.SCRIPT),
                    str(read_fd),
                    "--grace-seconds",
                    "1",
                    "--stop-on-signal",
                    "--retire-group-after-exit",
                    "--guard-in-child",
                    "--",
                    *command,
                ],
                pass_fds=(read_fd,),
                start_new_session=True,
                **options,
            )
        except BaseException:
            os.close(write_fd)
            raise
        finally:
            os.close(read_fd)
        self._leases.append(write_fd)
        return proc

    def shutdown(self, grace: float = DEFAULT_GRACE_TIMEOUT_SECONDS) -> None:
        try:
            super().shutdown(grace=grace)
        finally:
            for fd in self._leases:
                with contextlib.suppress(OSError):
                    os.close(fd)
            self._leases.clear()

    @property
    def host(self) -> str:
        from ray.util import get_node_ip_address

        return get_node_ip_address()
