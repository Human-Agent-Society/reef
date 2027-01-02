"""Process, port and Ray actor helpers shared by the native inference integrations."""

from __future__ import annotations

import errno
import ipaddress
import logging
import os
import random
import signal
import socket
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

import requests

from reef.core.errors import InternalError

logger = logging.getLogger(__name__)

#: Startup attempts for one engine while other processes keep holding its probed ports.
PORT_CONFLICT_ATTEMPTS = 3
#: A relaunch skips 1 to ``PORT_CONFLICT_SPREAD - 1`` extra port ranges, chosen at random.
PORT_CONFLICT_SPREAD = 16
#: After a failed engine stops, a port counts as held only if it stays held this long.
PORT_RELEASE_SECONDS = 30.0
#: How often a held port is checked again during ``PORT_RELEASE_SECONDS``.
PORT_RECHECK_SECONDS = 1.0
#: Unique per-launch token inherited by an engine's child and worker processes so shutdown can still find and
#: stop reparented orphans after the launcher exits, without detaching the engine from its owner's process group.
ENGINE_PROCESS_TOKEN_ENV = "REEF_ENGINE_PROCESS_TOKEN"
#: Prevents ``setproctitle`` (used by vLLM ``EngineCore`` workers) from overwriting ``/proc/<pid>/environ``
#: and erasing ``REEF_ENGINE_PROCESS_TOKEN``.
PRESERVE_ENVIRON_ENV = "SPT_NOENV"
#: Poll interval when waiting for stopping engine processes to exit.
STOP_POLL_SECONDS = 0.05
PROC_ROOT = Path("/proc")


class PortConflictError(InternalError, RuntimeError):
    """Another process listens on the port of an engine's server."""


def node_address_and_port(
    start_port: int = 15000, consecutive: int = 1, *, host: str | None = None
) -> tuple[str, int]:
    """The explicit or default serving address and the first port of a free range of ``consecutive`` ports."""
    import ray

    address = host if host is not None else os.environ.get("REEF_INFERENCE_HOST") or ray.util.get_node_ip_address()
    address = address.strip("[]")
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    for port in range(start_port, 65536 - consecutive):
        with suppress(OSError):
            with ExitStack() as stack:
                for offset in range(consecutive):
                    sock = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
                    sock.bind((address, port + offset))
            return (f"[{address}]" if family == socket.AF_INET6 else address), port
    raise RuntimeError("no free inference port range")


def ports_in_use(address: str, ports: Iterable[int]) -> list[int]:
    """The ``ports`` on ``address`` that a live socket holds.

    The check binds with ``SO_REUSEADDR``, so a port that a closed server left
    in TIME_WAIT counts as free.
    """
    address = address.strip("[]")
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    held_ports = []
    for port in ports:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((address, port))
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                held_ports.append(port)
    return held_ports


def socket_address(address: str) -> str:
    """``address`` with an IPv4 address that is written as IPv6 (``::ffff:127.0.0.1``) in its IPv4 form."""
    ip = ipaddress.ip_address(address)
    mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
    return address if mapped is None else str(mapped)


def check_server_owner(address: str, port: int, server_pid: int) -> None:
    """Raise :class:`PortConflictError` if a process outside ``server_pid``'s tree listens on ``port``.

    A probe reserves nothing, so another server can answer the engine's
    readiness check. SGLang binds its HTTP port only after the model loads.
    vLLM binds its port with ``SO_REUSEADDR`` early but listens only after the
    load, and on Linux another server can bind the same port and listen first.
    Call this after the server answers. An IPv4 connection goes to an IPv4
    listener before one on ``::``, so a listener on ``::`` cannot answer for a
    server that holds an IPv4 one on an IPv4 address. A listener with no visible process,
    such as one in another container on the host network, counts as another
    process. Without ``psutil``, or when it cannot read the socket table, the
    check logs a warning and passes.

    Raises:
        PortConflictError: Another process listens on ``address:port`` or on a wildcard address.
        RuntimeError: Nothing listens on the port, or the server process exited. The engine
            failed, and the port check of :class:`EngineStartup` decides whether to relaunch it.
    """
    try:
        import psutil
    except ModuleNotFoundError:
        logger.warning("psutil is not installed, so the owner of port %d is not checked", port)
        return

    resolved = {
        socket_address(str(info[4][0]))
        for info in socket.getaddrinfo(address.strip("[]"), port, type=socket.SOCK_STREAM)
    }
    addresses = {"0.0.0.0", "::", *resolved}
    try:
        listeners = [
            (socket_address(connection.laddr.ip), connection.pid)
            for connection in psutil.net_connections(kind="tcp")
            if connection.status == psutil.CONN_LISTEN
            and connection.laddr.port == port
            and socket_address(connection.laddr.ip) in addresses
        ]
        # Read the tree after the sockets, so that a process that holds a listener is already in it.
        server_pids = {server_pid, *(child.pid for child in psutil.Process(server_pid).children(recursive=True))}
    except psutil.AccessDenied:
        # A check that cannot run must not fail every startup on this host; keep the unchecked behavior.
        logger.warning("cannot read the socket table to check the owner of port %d; not checked", port)
        return
    except psutil.NoSuchProcess as error:
        raise RuntimeError(f"inference process exited after its server answered on port {port}") from error
    if not any(":" in ip for ip in resolved) and any(":" not in ip and pid in server_pids for ip, pid in listeners):
        listeners = [(ip, pid) for ip, pid in listeners if ":" not in ip]
    if not listeners:
        raise RuntimeError(f"nothing listens on inference port {address}:{port} after the server answered")
    if any(pid not in server_pids for _, pid in listeners):
        raise PortConflictError(f"another process listens on inference port {address}:{port}")


def local_gpu_id(physical_gpu: int) -> int:
    """The index of ``physical_gpu`` within this process's visible devices."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return physical_gpu
    devices = [int(value.strip()) for value in visible.split(",") if value.strip()]
    if physical_gpu in devices:
        return devices.index(physical_gpu)
    if 0 <= physical_gpu < len(devices):
        return physical_gpu
    raise ValueError(f"GPU {physical_gpu} is outside CUDA_VISIBLE_DEVICES")


def parse_proc_stat(stat_text: str) -> tuple[str, int, str] | None:
    """Return ``(state, ppid, start_time)`` from a ``/proc/<pid>/stat`` line, or None if malformed."""
    end_comm = stat_text.rfind(")")
    if end_comm == -1:
        return None
    fields = stat_text[end_comm + 1 :].split()
    if len(fields) < 20:
        return None
    start_time = fields[19]
    if not (start_time.isascii() and start_time.isdigit()):
        return None
    try:
        return fields[0], int(fields[1]), start_time
    except ValueError:
        return None


def proc_entries(proc_root: Path | None = None) -> dict[int, tuple[str, int, str]]:
    """Map each readable PID under ``proc_root`` to its ``(state, ppid, start_time)``."""
    root = PROC_ROOT if proc_root is None else proc_root
    entries: dict[int, tuple[str, int, str]] = {}
    try:
        children = list(root.iterdir())
    except OSError:
        return entries
    for entry in children:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        with suppress(OSError):
            parsed = parse_proc_stat((entry / "stat").read_text(encoding="utf-8", errors="replace"))
            if parsed is not None:
                entries[pid] = parsed
    return entries


def proc_descendant_pids(root_pid: int, entries: Mapping[int, tuple[str, int, str]]) -> set[int]:
    """Return live non-zombie recursive descendant PIDs of ``root_pid`` from ``entries``."""
    children_by_parent: dict[int, list[int]] = {}
    for pid, (state, ppid, _) in entries.items():
        if state != "Z":
            children_by_parent.setdefault(ppid, []).append(pid)
    descendants: set[int] = set()
    stack = list(children_by_parent.get(root_pid, ()))
    while stack:
        pid = stack.pop()
        if pid in descendants:
            continue
        descendants.add(pid)
        stack.extend(children_by_parent.get(pid, ()))
    return descendants


def proc_tagged_pids(
    token: str,
    *,
    token_env: str = ENGINE_PROCESS_TOKEN_ENV,
    proc_root: Path | None = None,
    entries: Mapping[int, tuple[str, int, str]] | None = None,
) -> list[int]:
    """Return live non-zombie PIDs (excluding this process) with ``token_env == token`` in ``proc_root``."""
    root = PROC_ROOT if proc_root is None else proc_root
    self_pid = os.getpid()
    needle = f"{token_env}={token}".encode()
    snapshot = proc_entries(root) if entries is None else entries
    matches: list[int] = []
    for pid, (state, _, _) in snapshot.items():
        if pid == self_pid or state == "Z":
            continue
        with suppress(OSError):
            environ = (root / str(pid) / "environ").read_bytes()
            if needle in environ.split(b"\0"):
                matches.append(pid)
    return matches


def collect_proc_targets(
    process: subprocess.Popen[bytes],
    *,
    tracked: Mapping[int, str] | None = None,
    token: str | None = None,
    token_env: str = ENGINE_PROCESS_TOKEN_ENV,
    proc_root: Path | None = None,
) -> dict[int, str]:
    """Return live non-zombie targets (excluding this process) mapped to their ``/proc/<pid>/stat`` start time.

    Keeps previously tracked PIDs only when their start time still matches, and excludes reused PIDs (and their
    subtrees) when discovering descendants or tagged processes.
    """
    root = PROC_ROOT if proc_root is None else proc_root
    self_pid = os.getpid()
    entries = proc_entries(root)
    targets: dict[int, str] = {}
    rejected: set[int] = set()
    if tracked:
        for pid, start_time in tracked.items():
            if pid == self_pid:
                continue
            entry = entries.get(pid)
            if entry is None or entry[0] == "Z":
                continue
            if entry[2] != start_time:
                rejected.add(pid)
                continue
            targets[pid] = start_time
    descendant_entries = {pid: entry for pid, entry in entries.items() if pid not in rejected} if rejected else entries
    roots = set(targets)
    if process.poll() is None:
        roots.add(process.pid)
    for root_pid in roots:
        for pid in proc_descendant_pids(root_pid, descendant_entries):
            if pid != self_pid:
                targets.setdefault(pid, descendant_entries[pid][2])
    if token is not None:
        for pid in proc_tagged_pids(token, token_env=token_env, proc_root=root, entries=descendant_entries):
            if pid != self_pid:
                targets.setdefault(pid, descendant_entries[pid][2])
    return targets


def signal_proc_targets(
    targets: Mapping[int, str],
    sig: int,
    *,
    proc_root: Path | None = None,
    skip_pid: int | None = None,
) -> None:
    """Send ``sig`` to each target PID whose current ``/proc/<pid>/stat`` start time still matches."""
    root = PROC_ROOT if proc_root is None else proc_root
    for pid, start_time in targets.items():
        if pid == skip_pid:
            continue
        with suppress(OSError):
            parsed = parse_proc_stat((root / str(pid) / "stat").read_text(encoding="utf-8", errors="replace"))
            if parsed is None or parsed[0] == "Z" or parsed[2] != start_time:
                continue
            os.kill(pid, sig)


def wait_proc_targets(
    process: subprocess.Popen[bytes],
    targets: dict[int, str],
    *,
    token: str | None,
    token_env: str,
    timeout: float,
    proc_root: Path | None = None,
) -> dict[int, str]:
    """Wait up to ``timeout`` seconds for ``process`` and ``targets`` to exit and return surviving targets."""
    root = PROC_ROOT if proc_root is None else proc_root
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if process.poll() is None:
            remaining = max(0.0, deadline - time.monotonic())
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=min(remaining, STOP_POLL_SECONDS))
        remaining_targets = collect_proc_targets(
            process, tracked=targets, token=token, token_env=token_env, proc_root=root
        )
        for pid, start_time in remaining_targets.items():
            targets.setdefault(pid, start_time)
        if process.poll() is not None and not remaining_targets:
            return {}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return remaining_targets
        time.sleep(min(STOP_POLL_SECONDS, remaining))


def terminate_launcher(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        with suppress(ProcessLookupError, OSError):
            process.terminate()


def kill_launcher(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        with suppress(ProcessLookupError, OSError):
            process.kill()


def require_stopped(process: subprocess.Popen[bytes], survivors: Iterable[int], *, timeout: float) -> None:
    """Raise ``TimeoutError`` when ``process`` still runs or ``survivors`` names the PID of another process."""
    surviving_pids = sorted({*survivors, *([process.pid] if process.poll() is None else [])})
    if surviving_pids:
        raise TimeoutError(f"engine process tree did not stop within {timeout:g}s: surviving pids {surviving_pids}")


def stop_process_tree_proc(
    process: subprocess.Popen[bytes],
    *,
    token: str | None,
    token_env: str,
    timeout: float,
    proc_root: Path | None = None,
) -> None:
    """Stop ``process``, its descendants, and tagged processes using ``proc_root`` and ``os.kill``.

    Raises ``TimeoutError`` if ``process`` or any identity-matching target survives past the final deadline.
    """
    root = PROC_ROOT if proc_root is None else proc_root
    targets = collect_proc_targets(process, token=token, token_env=token_env, proc_root=root)
    terminate_launcher(process)
    signal_proc_targets(targets, signal.SIGTERM, proc_root=root, skip_pid=process.pid)
    survivors = wait_proc_targets(process, targets, token=token, token_env=token_env, timeout=timeout, proc_root=root)
    if not survivors and process.poll() is not None:
        return
    kill_launcher(process)
    signal_proc_targets(survivors, signal.SIGKILL, proc_root=root, skip_pid=process.pid)
    remaining = wait_proc_targets(process, targets, token=token, token_env=token_env, timeout=timeout, proc_root=root)
    require_stopped(process, remaining, timeout=timeout)


def stop_process_direct(process: subprocess.Popen[bytes], *, timeout: float) -> None:
    """Terminate ``process``, wait up to ``timeout`` seconds, then kill and wait again if still running.

    Raises ``TimeoutError`` if ``process`` survives past the final deadline.
    """
    if process.poll() is not None:
        return
    wait_seconds = max(0.0, timeout)
    with suppress(ProcessLookupError, OSError):
        process.terminate()
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=wait_seconds)
        return
    if process.poll() is not None:
        return
    with suppress(ProcessLookupError, OSError):
        process.kill()
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=wait_seconds)
    if process.poll() is None:
        raise TimeoutError(f"engine process tree did not stop within {timeout:g}s: surviving pids {[process.pid]}")


def tagged_processes(token: str, *, token_env: str = ENGINE_PROCESS_TOKEN_ENV) -> list[Any]:
    """Return live non-zombie processes (excluding this process) with ``token_env == token``.

    Returns ``psutil.Process`` objects when optional ``psutil`` is installed, integer PIDs from ``/proc`` on Linux
    when ``psutil`` is absent, and an empty list on non-Linux hosts without ``psutil``.
    """
    try:
        import psutil
    except ModuleNotFoundError:
        if PROC_ROOT.is_dir():
            return proc_tagged_pids(token, token_env=token_env)
        return []

    self_pid = os.getpid()
    matches: list[Any] = []
    for proc in psutil.process_iter():
        if proc.pid == self_pid:
            continue
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
            if proc.status() == psutil.STATUS_ZOMBIE:
                continue
            if proc.environ().get(token_env) == token:
                matches.append(proc)
    return matches


def has_live_processes(
    process: subprocess.Popen[bytes],
    *,
    token: str | None = None,
    token_env: str = ENGINE_PROCESS_TOKEN_ENV,
) -> bool:
    """Return True if ``process`` is alive or any live non-zombie process carries ``token_env == token``.

    Without ``psutil`` on non-Linux hosts, only ``process.poll() is None`` is checked.
    """
    return process.poll() is None or (token is not None and bool(tagged_processes(token, token_env=token_env)))


def stop_process_tree(
    process: subprocess.Popen[bytes],
    *,
    token: str | None = None,
    token_env: str = ENGINE_PROCESS_TOKEN_ENV,
    timeout: float = 10.0,
) -> None:
    """Stop ``process``, its descendants, and any processes carrying ``token_env == token``.

    Sends SIGTERM first, waits up to ``timeout`` seconds for exit (treating zombies as exited), then sends
    SIGKILL to any surviving targets and waits up to ``timeout`` seconds more. When optional ``psutil`` is absent,
    uses ``/proc`` on Linux and stops ``process`` directly on non-Linux hosts. Raises ``TimeoutError`` if ``process``
    or any identity-matching target survives past the final deadline.
    """
    if token is None and process.poll() is not None:
        return
    try:
        import psutil
    except ModuleNotFoundError:
        if PROC_ROOT.is_dir():
            stop_process_tree_proc(process, token=token, token_env=token_env, timeout=timeout)
        else:
            stop_process_direct(process, timeout=timeout)
        return

    self_pid = os.getpid()
    process_errors = (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError)

    def _is_live(proc: psutil.Process) -> bool:
        with suppress(*process_errors):
            return bool(proc.is_running()) and proc.status() != psutil.STATUS_ZOMBIE
        return False

    def _collect(tracked: dict[int, psutil.Process] | None = None) -> dict[int, psutil.Process]:
        targets = {pid: proc for pid, proc in tracked.items() if pid != self_pid and _is_live(proc)} if tracked else {}
        if process.poll() is None:
            with suppress(*process_errors):
                for child in psutil.Process(process.pid).children(recursive=True):
                    if child.pid != self_pid and _is_live(child):
                        targets[child.pid] = child
        if token is not None:
            for proc in tagged_processes(token, token_env=token_env):
                targets[proc.pid] = proc
        return targets

    def _wait(targets: dict[int, psutil.Process]) -> dict[int, psutil.Process]:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if process.poll() is None:
                remaining = max(0.0, deadline - time.monotonic())
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=min(remaining, STOP_POLL_SECONDS))
            remaining_targets = _collect(targets)
            targets.update(remaining_targets)
            if process.poll() is not None and not remaining_targets:
                return {}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return remaining_targets
            time.sleep(min(STOP_POLL_SECONDS, remaining))

    targets = _collect()
    terminate_launcher(process)
    for pid, proc in targets.items():
        if pid == process.pid:
            continue
        with suppress(*process_errors):
            proc.terminate()
    _wait(targets)

    survivors = _collect(targets)
    if process.poll() is None:
        with suppress(*process_errors):
            launcher = psutil.Process(process.pid)
            if launcher.pid != self_pid and _is_live(launcher):
                survivors[launcher.pid] = launcher
    if not survivors and process.poll() is not None:
        return
    kill_launcher(process)
    for pid, proc in survivors.items():
        if pid == process.pid:
            continue
        with suppress(*process_errors):
            proc.kill()
    remaining = _wait(survivors)
    require_stopped(process, remaining, timeout=timeout)


def engine_session() -> requests.Session:
    """An HTTP session for an engine's own address, which ignores the proxies of the environment.

    An engine listens on this host or next to it. A proxy from ``http_proxy`` cannot reach that address, or answers
    for it.
    """
    session = requests.Session()
    session.trust_env = False
    return session


def wait_ready(url: str, process: Any, timeout: float, *, path: str = "/health_generate") -> None:
    """Poll ``url + path`` until it answers 200, the process dies, or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        if not process.is_alive():
            raise RuntimeError(f"inference process exited before becoming ready at {url}")
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise RuntimeError(f"inference process timed out waiting for readiness at {url}")
        return budget

    with engine_session() as session:
        while True:
            try:
                response = session.get(url + path, timeout=min(5, remaining()))
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(min(1, remaining()))
    # The child can exit or the deadline can pass during the request or session cleanup.
    remaining()


def retire_engines(engines: Sequence[Any], *, timeout: float = 30) -> None:
    """Ask each engine actor to shut down, then kill it; failures never block retirement."""
    import ray

    # Remote calls can race a dead actor or a stopped runtime.
    actor_errors = (ray.exceptions.RayError, OSError, RuntimeError, ValueError)
    pending = []
    for engine in engines:
        with suppress(*actor_errors):
            pending.append(engine.shutdown.remote())
    if pending:
        with suppress(*actor_errors):
            ray.get(pending, timeout=timeout)
    for engine in engines:
        with suppress(*actor_errors):
            ray.kill(engine, no_restart=True)


class EngineGroup(ABC):
    """Engine actors that serve on port ranges probed on their own hosts.

    Each slot holds the one actor of one engine.
    """

    #: One actor per slot; ``None`` marks a slot that has no actor yet.
    all_engines: list[Any]
    #: The host and the port range that each slot's latest ``init`` received; the server port comes first.
    port_ranges: dict[int, tuple[str, range]]

    @abstractmethod
    def launch_actor(self, index: int) -> Any:
        """Start the actor of engine ``index`` on the placement reserved for it, and return the actor."""

    def start_engines(self, cursors: dict[str, int]) -> dict[int, Any]:
        """Launch an actor for every empty slot; return each new slot's pending ``init`` call.

        ``cursors`` holds the next port to probe on each host, so the engines of one deployment never take the same
        ports.
        """
        created = [index for index, engine in enumerate(self.all_engines) if engine is None]
        for index in created:
            self.all_engines[index] = self.launch_actor(index)
        return self.init_engines(created, cursors)

    @abstractmethod
    def init_engines(self, slots: list[int], cursors: dict[str, int]) -> dict[int, Any]:
        """Probe a port range from ``cursors`` for each of ``slots`` and call ``init`` on the slot's actor.

        Returns:
            The pending ``init`` call of each slot in ``slots``.
        """

    def recover(self) -> None:
        """Relaunch the dead engines, and wait until they serve."""
        startup = EngineStartup()
        startup.start(self)
        startup.wait()


class EngineStartup:
    """Wait for engines to start, and relaunch an engine whose ports another process holds.

    A probe reserves nothing, so another process on the host can bind a probed
    port before the engine does. When an engine's ``init`` fails, the startup
    stops that engine and checks its port range on its host. A port counts as
    held only if it stays held for ``port_release_seconds``, because the
    engine's own processes can still be exiting. If another process holds a
    port, or the ``init`` raised :class:`PortConflictError`, the engine starts
    again on a new range, at most ``PORT_CONFLICT_ATTEMPTS`` times per engine.
    The startup raises any other failure unchanged.
    """

    def __init__(
        self, random_source: random.Random | None = None, port_release_seconds: float = PORT_RELEASE_SECONDS
    ) -> None:
        #: The next port to probe on each host, shared by every engine this startup launches.
        self.cursors: dict[str, int] = {}
        # A fresh generator seeds from the OS; a trainer may seed the global one identically in every stack.
        self.random_source = random.Random() if random_source is None else random_source
        self.port_release_seconds = port_release_seconds
        self.pending: dict[Any, tuple[EngineGroup, int]] = {}

    def start(self, group: EngineGroup) -> None:
        """Launch the empty slots of ``group``; :meth:`wait` waits for them."""
        for slot, ref in group.start_engines(self.cursors).items():
            self.pending[ref] = (group, slot)

    def wait(self) -> None:
        """Return when every started engine is ready; raise the first failure that is not a port conflict."""
        import ray

        attempts: dict[tuple[EngineGroup, int], int] = {}
        while self.pending:
            ready, _ = ray.wait(list(self.pending), num_returns=1)
            group, slot = self.pending.pop(ready[0])
            try:
                ray.get(ready[0])
            except ray.exceptions.RayTaskError as error:
                # Stop the engine first: its own sockets must not count as held.
                ray.get(group.all_engines[slot].shutdown.remote())
                host, ports = group.port_ranges[slot]
                if isinstance(error, PortConflictError):
                    held_addresses = [f"{host}:{ports.start}"]
                else:
                    held_addresses = self.held_addresses(group, slot)
                if not held_addresses:
                    raise
                attempt = attempts.get((group, slot), 1)
                if attempt >= PORT_CONFLICT_ATTEMPTS:
                    raise RuntimeError(
                        f"inference engine ports {', '.join(held_addresses)} were held by other processes "
                        f"after {attempt} startup attempts"
                    ) from error
                attempts[(group, slot)] = attempt + 1
                logger.warning(
                    "inference engine ports %s are held by other processes; starting attempt %d of %d on new ports",
                    ", ".join(held_addresses),
                    attempt + 1,
                    PORT_CONFLICT_ATTEMPTS,
                )
                # Skip whole ranges at random so two stacks that collided pick different ranges.
                skipped = len(ports) * self.random_source.randrange(1, PORT_CONFLICT_SPREAD)
                self.cursors[host] = max(self.cursors.get(host, 0), ports.stop) + skipped
                self.pending[group.init_engines([slot], self.cursors)[slot]] = (group, slot)

    def held_addresses(self, group: EngineGroup, slot: int) -> list[str]:
        """The ``host:port`` pairs of the engine in ``slot`` that stay held for ``port_release_seconds``.

        A stopped engine's own processes can hold a socket until they finish
        exiting. Another process that uses the port holds it for its whole life.
        """
        import ray

        host, ports = group.port_ranges[slot]
        held_ports = list(ports)
        deadline = time.monotonic() + self.port_release_seconds
        while True:
            # Check again only the ports that are still held, so a released port never counts.
            held_ports = ray.get(group.all_engines[slot].ports_in_use.remote(host, held_ports))
            if not held_ports or time.monotonic() >= deadline:
                break
            time.sleep(PORT_RECHECK_SECONDS)
        return [f"{host}:{port}" for port in held_ports]


class RayHealthProbe:
    """Keep one outstanding RPC; a busy actor is not presumed dead."""

    def __init__(self) -> None:
        self.pending: Any = None

    def poll(self, actor: Any, method: str) -> None:
        import ray

        if self.pending is None:
            self.pending = getattr(actor, method).remote()
        ready, _ = ray.wait([self.pending], timeout=0)
        if not ready:
            return
        pending, self.pending = self.pending, None
        result = ray.get(pending)
        if isinstance(result, dict) and result.get("ok") is False and result.get("recoverable") is not True:
            raise RuntimeError(f"model component failed its health check: {result!r}")


__all__ = [
    "ENGINE_PROCESS_TOKEN_ENV",
    "PRESERVE_ENVIRON_ENV",
    "EngineGroup",
    "EngineStartup",
    "PortConflictError",
    "RayHealthProbe",
    "check_server_owner",
    "engine_session",
    "has_live_processes",
    "local_gpu_id",
    "node_address_and_port",
    "ports_in_use",
    "retire_engines",
    "stop_process_tree",
    "wait_ready",
]
