"""Process, port and Ray actor helpers shared by the native inference integrations."""

from __future__ import annotations

import errno
import logging
import os
import random
import socket
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from contextlib import ExitStack, suppress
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
#: Poll interval when waiting for stopping engine processes to exit.
STOP_POLL_SECONDS = 0.05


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


def check_server_owner(address: str, port: int, server_pid: int) -> None:
    """Raise :class:`PortConflictError` if a process outside ``server_pid``'s tree listens on ``port``.

    A probe reserves nothing, so another server can answer the engine's
    readiness check. SGLang binds its HTTP port only after the model loads.
    vLLM binds its port with ``SO_REUSEADDR`` early but listens only after the
    load, and on Linux another server can bind the same port and listen first.
    Call this after the server answers. A listener with no visible process,
    such as one in another container on the host network, counts as another
    process.

    Raises:
        PortConflictError: Another process listens on ``address:port`` or on a wildcard address.
        RuntimeError: Nothing listens on the port, or the server process exited. The engine
            failed, and the port check of :class:`EngineStartup` decides whether to relaunch it.
    """
    import psutil

    resolved = {info[4][0] for info in socket.getaddrinfo(address.strip("[]"), port, type=socket.SOCK_STREAM)}
    addresses = {"0.0.0.0", "::", *resolved}
    try:
        listener_pids = [
            connection.pid
            for connection in psutil.net_connections(kind="tcp")
            if connection.status == psutil.CONN_LISTEN
            and connection.laddr.port == port
            and connection.laddr.ip in addresses
        ]
        # Read the tree after the sockets, so that a process that holds a listener is already in it.
        server_pids = {server_pid, *(child.pid for child in psutil.Process(server_pid).children(recursive=True))}
    except psutil.AccessDenied:
        # A check that cannot run must not fail every startup on this host; keep the unchecked behavior.
        logger.warning("cannot read the socket table to check the owner of port %d; not checked", port)
        return
    except psutil.NoSuchProcess as error:
        raise RuntimeError(f"inference process exited after its server answered on port {port}") from error
    if not listener_pids:
        raise RuntimeError(f"nothing listens on inference port {address}:{port} after the server answered")
    if any(pid not in server_pids for pid in listener_pids):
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


def tagged_processes(token: str, *, token_env: str = ENGINE_PROCESS_TOKEN_ENV) -> list[Any]:
    """Return live non-zombie processes (excluding this process) with ``token_env == token``."""
    import psutil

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
    """Return True if ``process`` is alive or any live non-zombie process carries ``token_env == token``."""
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
    SIGKILL to any surviving targets and waits up to ``timeout`` seconds more.
    """
    if token is None and process.poll() is not None:
        return
    import psutil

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

    def _wait(targets: dict[int, psutil.Process]) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if process.poll() is None:
                remaining = max(0.0, deadline - time.monotonic())
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=min(remaining, STOP_POLL_SECONDS))
            remaining_targets = _collect(targets)
            targets.update(remaining_targets)
            if process.poll() is not None and not remaining_targets:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(STOP_POLL_SECONDS, remaining))

    targets = _collect()
    if process.poll() is None:
        with suppress(ProcessLookupError, OSError):
            process.terminate()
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
    if process.poll() is None:
        with suppress(ProcessLookupError, OSError):
            process.kill()
    for pid, proc in survivors.items():
        if pid == process.pid:
            continue
        with suppress(*process_errors):
            proc.kill()
    _wait(survivors)


def wait_ready(url: str, process: Any, timeout: float, *, path: str = "/health_generate") -> None:
    """Poll ``url + path`` until it answers 200, the process dies, or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    with requests.Session() as session:
        while process.is_alive() and time.monotonic() < deadline:
            try:
                response = session.get(url + path, timeout=5)
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
    raise RuntimeError(f"inference process did not become ready at {url}")


def retire_engines(engines: Sequence[Any], *, timeout: float = 30) -> None:
    """Ask each engine actor to shut down, then kill it; failures never block retirement."""
    import ray

    pending = []
    for engine in engines:
        with suppress(Exception):
            pending.append(engine.shutdown.remote())
    if pending:
        with suppress(Exception):
            ray.get(pending, timeout=timeout)
    for engine in engines:
        with suppress(Exception):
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
    "EngineGroup",
    "EngineStartup",
    "PortConflictError",
    "RayHealthProbe",
    "check_server_owner",
    "has_live_processes",
    "local_gpu_id",
    "node_address_and_port",
    "ports_in_use",
    "retire_engines",
    "stop_process_tree",
    "wait_ready",
]
