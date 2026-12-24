"""Run task processes in a cloud sandbox that reaches the Reef host only through a tunnel.

A cloud sandbox (an E2B microVM, a Modal Sandbox) has the internet but no route to the machine Reef runs on. A
:class:`RemoteExecutor` is the deployment's setting for one provider; :meth:`RemoteExecutor.open` starts one
sandbox and answers a :class:`RemoteSession`, which launches any number of processes in it until it is closed.
Each process's root is copied in before it starts and copied back once it ends, so the caller reads what it wrote
as a local run leaves it; :meth:`RemoteSession.pull` refreshes a directory while a process still runs. Every
process runs in a bubblewrap jail (:func:`protected_command`) that keeps the sandbox's filesystem read-only except
the directories the run declares.

A port in ``forward_ports`` is reachable inside the sandbox at the same loopback address it has on the Reef host,
so no URL handed to a process changes. The sandbox runs :mod:`reef.execution.sandbox.relay` on that port; a
:class:`TunnelPump` on the Reef host polls the relay over the provider's public address for each request a
process made, sends it to the local port, and streams the answer back. Only the forwarded ports are reachable
this way, and every credential stays on the Reef side of them. A request to the relay carries its secret and the
headers that the provider requires at that address (:meth:`RemoteSession.tunnel_headers`), and never follows a
redirect.

A sandbox carries its deployment as ``owner``; a Reef that stopped mid run never closed its sandbox, so before a
process starts its first sandbox it stops the ones its deployment left (:meth:`RemoteExecutor.reap_once`), and
never another deployment's.

A provider's executor module (:mod:`reef.execution.sandbox.e2b.executor`,
:mod:`reef.execution.sandbox.modal.executor`) implements the sandbox's start, its file and command
primitives, and the launch of one process. :mod:`reef.execution.sandbox.config` selects a provider for an
executor, and :mod:`reef.execution.sandbox.task_environment` names the Harbor task environments.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import re
import secrets
import shlex
import shutil
import socket
import tarfile
import tempfile
import threading
from abc import abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Self

from aiohttp import ClientConnectionError, ClientPayloadError, ClientResponseError, ClientSession, ClientTimeout

from reef.execution.sandbox.bwrap import TOOL_ISOLATION
from reef.execution.sandbox.process import (
    ISOLATION_ENV,
    ProcessOutcome,
    ProgramExecutor,
    ProgramLaunchError,
    SandboxProgram,
    SandboxUnavailableError,
)
from reef.execution.sandbox.relay import ANSWER_SECONDS, REOFFER_SECONDS

logger = logging.getLogger(__name__)

RELAY_SCRIPT = Path(__file__).with_name("relay.py")
#: Where a process's root lands in the sandbox: one directory per root, named as the local one.
REMOTE_BASE = "/home/user/reef"
#: What every remote run jail unshares and mounts before the run's binds; the startup probe shares it.
#: The root is bound first, so that the later mounts stay visible.
REMOTE_ISOLATION: tuple[str, ...] = (
    "--unshare-user",
    "--unshare-pid",
    "--unshare-ipc",
    "--unshare-uts",
    "--die-with-parent",
    "--new-session",
    "--ro-bind",
    "/",
    "/",
    "--proc",
    "/proc",
    "--dev",
    "/dev",
    "--tmpfs",
    "/tmp",
    "--clearenv",
)
#: The PATH in a remote run jail, which clears the sandbox's environment.
REMOTE_PATH = "/usr/local/bin:/usr/bin:/bin"
#: The first sandbox port a relay's tunnel listens on; the provider exposes it at a public address.
TUNNEL_PORT_BASE = 21080
#: Concurrent polls per forwarded port: a long request (a trial) must not hold up the calls it makes itself.
POLLERS = 8
#: How long a sandbox outlives the run it was opened for, so the copy back and the close still find it.
SANDBOX_MARGIN_S = 600
#: How long a new relay has to answer before the session gives up on it.
RELAY_READY_S = 60.0
#: The (provider, owner) pairs this process has reaped: each once, before its first sandbox.
REAPED_OWNERS: set[tuple[str, str]] = set()
REAP_LOCK = threading.Lock()
#: Headers that describe one connection and never cross the tunnel.
HOP_BY_HOP = frozenset(
    {"connection", "content-length", "host", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade"}
)
#: The header with the relay's secret; :mod:`reef.execution.sandbox.relay` reads it.
RELAY_SECRET_HEADER = "x-relay-secret"
#: Maximum number of recent request IDs retained in :attr:`TunnelPump.taken` for redelivery deduplication.
MAX_TAKEN_REQUESTS = 1024
#: How long the reply POST may wait to hand one piece of a reply to the relay before the pump gives the reply up.
#: Waiting for the Reef host's next piece does not count, so a long, healthy stream keeps going.
REPLY_WRITE_TIMEOUT_S = 30.0
#: How long an unconfirmed request ID stays in :attr:`TunnelPump.unresolved` before expiring past the relay lifetime.
UNRESOLVED_RETENTION_S = ANSWER_SECONDS + REOFFER_SECONDS
#: An HTTP header name: an RFC 9110 token.
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
#: A header value of the tunnel: visible ASCII characters, with spaces only between them.
HEADER_VALUE = re.compile(r"[!-~]+(?: +[!-~]+)*")
#: The Harbor environment types that run a task's containers on a cloud provider, each with the environment
#: variables its credentials come from. A process that runs Harbor tasks in one of them needs these variables.
REMOTE_TASK_ENVIRONMENTS: Mapping[str, tuple[str, ...]] = {
    "e2b": ("E2B_API_KEY",),
    "modal": ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"),
}


def deployment_owner(anchor: Path) -> str:
    """Which Reef deployment a sandbox belongs to: this host and one of the deployment's own state directories."""
    return hashlib.sha256(f"{socket.gethostname()}:{anchor.resolve()}".encode()).hexdigest()[:16]


def remote_root(root: Path) -> str:
    return f"{REMOTE_BASE}/{root.name}"


def remote_command(argv: Sequence[str], env: Mapping[str, str], root: Path) -> tuple[str, dict[str, str]]:
    """The command line and environment for the sandbox: the root's local path becomes its sandbox path, the
    binary is resolved in the sandbox's image, and the host's ``PATH`` stays behind."""
    local, remote = str(root), remote_root(root)
    args = [arg.replace(local, remote) for arg in argv]
    envs = {name: value.replace(local, remote) for name, value in env.items() if name != "PATH"}
    return shlex.join(args), envs


def protected_command(
    command: str,
    env: Mapping[str, str],
    root: Path,
    workspace: Path,
    writable_paths: Sequence[Path],
    readonly_paths: Sequence[Path],
) -> str:
    """Keep the sandbox's filesystem read-only except the run's declared output directories.

    The PID namespace retires tool children when the command is stopped. Bubblewrap
    also prevents privilege escalation, so sudo cannot undo the read-only mounts.
    """
    arguments = ["bwrap", *REMOTE_ISOLATION]
    remote = remote_root(root)
    for path in (workspace, *writable_paths):
        target = f"{remote}/{path.relative_to(root).as_posix()}"
        arguments.extend(("--bind", target, target))
    for path in readonly_paths:
        target = f"{remote}/{path.relative_to(root).as_posix()}"
        arguments.extend(("--ro-bind", target, target))
    for name, value in {
        "PATH": REMOTE_PATH,
        **env,
        ISOLATION_ENV: "bwrap",
        "REEF_NATIVE_ENFORCE": "bwrap",
    }.items():
        arguments.extend(("--setenv", name, value))
    arguments.extend(
        ("--chdir", f"{remote}/{workspace.relative_to(root).as_posix()}", "--", "/bin/sh", "-c", f"exec {command}")
    )
    return f"exec {shlex.join(arguments)}"


def pack(directory: Path) -> bytes:
    """``directory``'s contents as a gzipped tar, paths relative to it."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(directory.iterdir()):
            archive.add(path, arcname=path.name)
    return buffer.getvalue()


def keep_safe(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
    """tarfile's ``data`` filter, skipping what it refuses instead of failing the whole copy: a process leaves
    such things in its home (pulseaudio's runtime link to an absolute path), and the rest must still come back."""
    try:
        return tarfile.data_filter(member, path)
    except tarfile.FilterError:
        logger.debug("left %s in the sandbox: it would land outside the copy", member.name)
        return None


def unpack(data: bytes, directory: Path) -> None:
    """Replace ``directory``'s contents with the archive's; a member that would land outside it, or link there,
    is left out."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reef-copy-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "root"
        staged.mkdir()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            archive.extractall(staged, filter=keep_safe)
        if directory.exists():
            shutil.rmtree(directory)
        staged.replace(directory)


def probe_command(binary: str) -> str:
    """The startup check of a remote sandbox: a tool jail starts inside the run jail, and ``binary`` is on ``PATH``.

    The run jail is :func:`protected_command`'s. The tool jail is the native enforcer's (``TOOL_ISOLATION``)
    without network, over a read-only root that comes before its /proc bind.
    """
    run_jail = ["bwrap", *REMOTE_ISOLATION, "--setenv", "PATH", REMOTE_PATH, "--"]
    tool_jail = ["bwrap", "--ro-bind", "/", "/", *TOOL_ISOLATION, "--unshare-net", "--", "/bin/true"]
    command = shlex.join([*run_jail, *tool_jail])
    if binary:
        command += f" && command -v {shlex.quote(binary)} >/dev/null"
    return command


def parse_forward_ports(section: Mapping[str, object]) -> tuple[int, ...]:
    """``sandbox.forward_ports``: distinct TCP ports, in order; ``SandboxUnavailableError`` for another value."""
    ports = section.get("forward_ports", [])
    if not isinstance(ports, (list, tuple)) or any(
        isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535 for port in ports
    ):
        raise SandboxUnavailableError("sandbox.forward_ports must list TCP ports between 1 and 65535")
    return tuple(dict.fromkeys(ports))


def check_options(provider: str, section: Mapping[str, object], provider_options: frozenset[str]) -> None:
    """Refuse an option no remote sandbox takes, and the local sandbox's ``egress_hosts`` and ``limits``."""
    unknown = set(section) - provider_options - {"forward_ports", "env_from", "egress_hosts", "limits"}
    if unknown:
        raise SandboxUnavailableError(f"unknown {provider} sandbox options: {', '.join(sorted(unknown))}")
    if section.get("egress_hosts") or section.get("limits"):
        raise SandboxUnavailableError(
            f"{provider} does not implement sandbox.egress_hosts or sandbox.limits; "
            "it uses the image's resources and permits outbound internet"
        )


@dataclass(frozen=True)
class RemoteExecutor(ProgramExecutor):
    """Launch each process in a cloud sandbox of one provider; :meth:`open` keeps one sandbox for several.

    Values: ``npm_package`` (``<package>@<version>``) is the program a built image installs, or ``""`` for an
    image the deployment names; ``timeout_s`` (positive) bounds how long a sandbox lives past its margin;
    ``forward_ports`` are distinct Reef host loopback ports the sandbox reaches through the tunnel; ``owner``
    names the deployment on every sandbox it starts, for :meth:`reap`, or is ``""`` for none; ``binary`` is the
    program's binary in the image; ``env`` is the deployment's explicit environment for every process. A
    subclass adds its provider's credentials and image, and implements :meth:`open`, :meth:`reap`,
    :meth:`preflight`, :meth:`has_image` and :meth:`with_program`.

    Purpose: :mod:`reef.execution.sandbox.config` builds one from a deployment's sandbox section; a caller binds it to a
    program with :meth:`for_program` and runs processes through :meth:`launch` or :meth:`open_session`.
    """

    #: The provider's name, as a deployment selects it.
    provider: ClassVar[str] = ""
    #: The sandbox section's options that only this provider reads.
    provider_options: ClassVar[frozenset[str]] = frozenset()
    #: The provider option that names an image holding the program, for an error message.
    image_option: ClassVar[str] = ""

    npm_package: str = ""
    timeout_s: float = 3600.0
    forward_ports: tuple[int, ...] = ()
    owner: str = ""
    binary: str = ""
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    validated: bool = field(default=False, init=False, compare=False, repr=False)

    @classmethod
    @abstractmethod
    def from_config(cls, section: Mapping[str, object], environ: Mapping[str, str]) -> Self:
        """Parse the deployment's sandbox section without copying the host environment into the sandbox."""

    @abstractmethod
    def has_image(self) -> bool:
        """Whether the sandbox's image is known: one the deployment names, or one built for a program."""

    @abstractmethod
    def with_program(self, program: SandboxProgram, binary: str) -> Self:
        """This executor with an image built for ``program`` (which has an ``npm_package``), launching ``binary``."""

    @abstractmethod
    def open(self) -> RemoteSession:
        """Start a sandbox from the image with a relay on each forwarded port."""

    @abstractmethod
    def reap(self) -> int:
        """Stop this deployment's running sandboxes and answer how many; without an ``owner`` none is touched."""

    def for_program(self, program: SandboxProgram, *, binary: str | None = None) -> tuple[ProgramExecutor, str]:
        """Resolve the program in the sandbox's image, without installing it on the Reef host."""
        if program.self_isolating:
            raise SandboxUnavailableError(
                f"{program.name!r} manages its own containers on the Reef host and cannot run in a "
                f"{self.provider} sandbox"
            )
        remote_binary = binary or self.binary or program.binary
        if self.has_image():
            bound = self if remote_binary == self.binary else replace(self, binary=remote_binary)
            return bound, remote_binary
        if not program.npm_package:
            raise SandboxUnavailableError(
                f"running {program.name!r} in {self.provider} requires an explicit {self.image_option} containing "
                "its binary, bubblewrap and python3"
            )
        return self.with_program(program, remote_binary), remote_binary

    def open_session(self, *, forward_ports: tuple[int, ...] = (), timeout_s: float) -> ProgramExecutor:
        """One sandbox for the run, each forwarded port reachable inside it through the tunnel.

        The sandbox lives at least as long as this executor's own ``timeout_s``: a run may launch several
        processes, each within ``timeout_s``.
        """
        ports = tuple(dict.fromkeys((*self.forward_ports, *forward_ports)))
        return replace(self, forward_ports=ports, timeout_s=max(self.timeout_s, timeout_s)).open()

    def labels(self) -> dict[str, str]:
        """The tags every sandbox this executor starts carries."""
        return {"reef": "sandbox", **({"reef_owner": self.owner} if self.owner else {})}

    def reap_once(self) -> None:
        """Stop this deployment's leftovers the first time this process opens a sandbox; a failed look is
        logged and tried again next time. Held under a lock, so no sandbox of this process starts meanwhile."""
        if not self.owner:
            return
        key = (self.provider, self.owner)
        with REAP_LOCK:
            if key in REAPED_OWNERS:
                return
            try:
                stopped = self.reap()
            except Exception as exc:
                logger.warning("could not look for %s sandboxes a previous run left: %s", self.provider, exc)
                return
            REAPED_OWNERS.add(key)
        if stopped:
            logger.warning(
                "stopped %d %s sandbox(es) a previous run of this deployment left running", stopped, self.provider
            )

    def launch(
        self,
        argv: Sequence[str],
        *,
        root: Path,
        workspace: Path,
        env: Mapping[str, str],
        timeout: float,
        writable_paths: Sequence[Path] = (),
        readonly_paths: Sequence[Path] = (),
    ) -> ProcessOutcome:
        session = replace(self, timeout_s=max(self.timeout_s, timeout)).open()
        try:
            return session.launch(
                argv,
                root=root,
                workspace=workspace,
                env=env,
                timeout=timeout,
                writable_paths=writable_paths,
                readonly_paths=readonly_paths,
            )
        finally:
            session.close()


class RemoteSession(ProgramExecutor):
    """One running cloud sandbox: launch processes in it, pull what they wrote, close it when done.

    ``env`` is the deployment's explicit environment; every process gets it over the caller's. A subclass
    implements the provider's primitives (:meth:`write_file`, :meth:`read_file`, :meth:`run`, :meth:`start`,
    :meth:`public_url`, :meth:`stop`) and :meth:`launch`, and overrides :meth:`tunnel_headers` for a provider that
    requires headers at a public address; this class forwards ports, copies roots and closes.
    """

    #: The provider's name, for messages.
    provider: ClassVar[str] = ""

    def __init__(self, *, env: Mapping[str, str] | None = None) -> None:
        self.env = dict(env or {})
        self.closed = False
        self.pumps: list[TunnelPump] = []

    @abstractmethod
    def write_file(self, path: str, data: bytes, *, as_root: bool = False) -> None:
        """Write ``data`` to ``path`` in the sandbox."""

    @abstractmethod
    def read_file(self, path: str) -> bytes:
        """The bytes of ``path`` in the sandbox."""

    @abstractmethod
    def run(self, command: str, *, as_root: bool = False) -> None:
        """Run the shell ``command`` in the sandbox to its end; raise when it fails."""

    @abstractmethod
    def start(self, command: str, *, as_root: bool = False) -> None:
        """Start the shell ``command`` in the sandbox and return while it runs."""

    @abstractmethod
    def public_url(self, port: int) -> str:
        """The ``https`` address at which the provider exposes the sandbox's ``port``."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the sandbox."""

    def tunnel_headers(self) -> dict[str, str]:
        """The headers that the provider requires on each request to a :meth:`public_url`, besides the relay's
        secret; none by default.

        :meth:`forward` gives them to the port's :class:`TunnelPump`, which sends them to the relay only, never to
        the Reef host's port. They must hold no credential of the deployment, such as the provider's API key.
        """
        return {}

    def preflight(self) -> None:
        return None

    def open_session(self, *, forward_ports: tuple[int, ...] = (), timeout_s: float) -> ProgramExecutor:
        """The session itself: it is already open, and its owner closes it."""
        return self

    def forward(self, port: int, tunnel_port: int) -> None:
        """Make the Reef host's ``127.0.0.1:port`` answer at the same address inside the sandbox."""
        secret = secrets.token_urlsafe(32)
        secret_file = f"/root/reef-relay-{port}.secret"
        try:
            self.write_file("/root/reef-relay.py", RELAY_SCRIPT.read_bytes(), as_root=True)
            self.write_file(secret_file, secret.encode(), as_root=True)
            self.run(f"chmod 600 {secret_file}", as_root=True)
            self.start(
                f"python3 /root/reef-relay.py --port {port} --tunnel-port {tunnel_port} --secret-file {secret_file}",
                as_root=True,
            )
            pump = TunnelPump(self.public_url(tunnel_port), secret, port, tunnel_headers=self.tunnel_headers())
        except Exception as exc:
            raise ProgramLaunchError(f"the {self.provider} relay for port {port} did not start: {exc}") from exc
        pump.start()
        self.pumps.append(pump)

    def push(self, root: Path) -> None:
        """Copy ``root`` into the sandbox at its sandbox path."""
        remote = remote_root(root)
        archive = f"/tmp/reef-push-{root.name}.tgz"
        self.write_file(archive, pack(root))
        # The sandbox's user owns the copy: a root that kept the host's owner could not write it in the jail.
        self.run(
            f"mkdir -p {shlex.quote(remote)} && tar xzf {archive} --no-same-owner -C {shlex.quote(remote)}"
            f" && rm -f {archive}"
        )

    def pull(self, root: Path, relative: str = "") -> None:
        """Replace ``root / relative`` with what the sandbox holds there now."""
        remote = remote_root(root) + (f"/{relative}" if relative else "")
        archive = f"/tmp/reef-pull-{secrets.token_hex(6)}.tgz"
        self.run(f"tar czf {archive} -C {shlex.quote(remote)} .")
        try:
            data = self.read_file(archive)
        finally:
            self.run(f"rm -f {archive}")
        unpack(data, root / relative if relative else root)

    def close(self) -> None:
        if self.closed:
            return
        for pump in self.pumps:
            pump.stop()
        self.pumps.clear()
        try:
            self.stop()
        except Exception as exc:
            raise ProgramLaunchError(
                f"could not stop the {self.provider} sandbox; its provider timeout still applies"
            ) from exc
        self.closed = True


def loopback_url(port: int, target: object) -> str:
    """The URL of the request target ``target`` on this host's loopback port ``port``.

    ``target`` is the request target that a sandbox's relay recorded, so the sandbox chooses it. A target in origin
    form, text that starts with ``/``, names a path of the port. Any other target changes the URL's host:
    ``@host/`` makes ``127.0.0.1:<port>`` the user information of a URL of ``host``, and the request would leave this
    host for an address that only the Reef host reaches. Raise ``ValueError`` for a target that is not text starting
    with ``/``.
    """
    if not isinstance(target, str) or not target.startswith("/"):
        raise ValueError(f"the relayed request target {target!r} is not a path of the Reef host's port")
    return f"http://127.0.0.1:{port}{target}"


class TunnelPump:
    """Answer the relay's requests from the Reef host: poll ``/next``, send each to the local port, and stream the
    answer back in a single raw ``POST /reply/<id>`` request. Runs its own event loop on a thread.

    Values: ``url`` is the relay's public address and ``port`` the Reef host's loopback port. ``headers`` holds
    ``tunnel_headers`` and the relay's ``secret`` in :data:`RELAY_SECRET_HEADER`. In ``tunnel_headers``, each name
    is an HTTP token and each value visible ASCII text (:data:`HEADER_VALUE`). No two names are equal ignoring case,
    and no name is :data:`RELAY_SECRET_HEADER`. The constructor raises ``ValueError`` for other headers; its message
    names a header and never its value. ``taken`` is an ordered set-like mapping holding at most
    :data:`MAX_TAKEN_REQUESTS` confirmed request IDs (oldest evicted first). ``active`` holds IDs currently running
    inside :meth:`serve`. ``unresolved`` maps IDs whose reply delivery ended without confirmation to their monotonic
    expiry time (``UNRESOLVED_RETENTION_S`` beyond completion) so completed-request churn cannot evict them while the
    relay may still reoffer them.
    Purpose: :meth:`RemoteSession.forward` makes one for each forwarded port. Each request to the relay (``/ready``,
    ``/next``, ``/reply``) carries ``headers`` and never follows a redirect: a redirect fails the request, so no
    header reaches another address. Reply requests stream one JSON header line followed by raw bytes without
    base64 encoding or per-chunk round-trips. A request to the local port carries only the headers that the
    sandbox's process sent.
    """

    def __init__(
        self,
        url: str,
        secret: str,
        port: int,
        *,
        pollers: int = POLLERS,
        tunnel_headers: Mapping[str, str] | None = None,
    ) -> None:
        folded_names: set[str] = set()
        for name, value in (tunnel_headers or {}).items():
            if not isinstance(name, str) or not HEADER_NAME.fullmatch(name):
                raise ValueError(f"the tunnel header name {name!r} is not an HTTP token")
            if not isinstance(value, str) or not HEADER_VALUE.fullmatch(value):
                raise ValueError(f"the value of the tunnel header {name} is not visible ASCII text")
            folded_name = name.lower()
            if folded_name == RELAY_SECRET_HEADER:
                raise ValueError(f"a tunnel header cannot replace {RELAY_SECRET_HEADER}")
            if folded_name in folded_names:
                raise ValueError(f"the tunnel header {name} occurs twice, ignoring case")
            folded_names.add(folded_name)
        self.url = url
        self.port = port
        self.pollers = pollers
        self.active: set[str] = set()
        self.unresolved: dict[str, float] = {}
        self.taken: OrderedDict[str, None] = OrderedDict()
        self.headers = {**(tunnel_headers or {}), RELAY_SECRET_HEADER: secret}
        self.ready = threading.Event()
        self.failure: str | None = None
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_until_complete, args=(self.main(),), daemon=True)
        self.task: asyncio.Task[None] | None = None

    def start(self, timeout: float = RELAY_READY_S) -> None:
        self.thread.start()
        if not self.ready.wait(timeout) or self.failure is not None:
            self.stop()
            raise ProgramLaunchError(f"the sandbox relay did not answer at {self.url}: {self.failure or 'timed out'}")

    def stop(self) -> None:
        task = self.task
        if task is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(task.cancel)
        if self.thread.is_alive():
            self.thread.join(timeout=10)
        if not self.thread.is_alive() and not self.loop.is_closed():
            self.loop.close()

    async def main(self) -> None:
        self.task = asyncio.current_task()
        try:
            async with ClientSession(trust_env=True) as tunnel, ClientSession(auto_decompress=False) as local:
                if not await self.wait_ready(tunnel):
                    return
                self.ready.set()
                await asyncio.gather(*(self.poll(tunnel, local) for _ in range(self.pollers)))
        except asyncio.CancelledError:
            return
        finally:
            self.ready.set()

    async def wait_ready(self, tunnel: ClientSession) -> bool:
        deadline = self.loop.time() + RELAY_READY_S
        while self.loop.time() < deadline:
            try:
                async with tunnel.get(f"{self.url}/ready", headers=self.headers, allow_redirects=False) as response:
                    if response.status == 200:
                        # A poll made before the relay listened failed; the tunnel is up now.
                        self.failure = None
                        return True
                    self.failure = f"HTTP {response.status}"
            except Exception as exc:
                self.failure = str(exc) or type(exc).__name__
            await asyncio.sleep(0.5)
        return False

    def prune_unresolved(self) -> None:
        """Drop unconfirmed request IDs older than the relay's answer lifetime."""
        now = self.loop.time()
        while self.unresolved:
            oldest_id, expires_at = next(iter(self.unresolved.items()))
            if expires_at > now:
                break
            self.unresolved.pop(oldest_id)

    async def poll(self, tunnel: ClientSession, local: ClientSession) -> None:
        while True:
            try:
                async with tunnel.get(
                    f"{self.url}/next", headers=self.headers, allow_redirects=False, timeout=ClientTimeout(total=60)
                ) as response:
                    if response.status == 204:
                        continue
                    if response.status != 200:
                        await asyncio.sleep(1)
                        continue
                    request = await response.json()
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(1)
                continue
            request_id = request["id"]
            self.prune_unresolved()
            if request_id in self.active or request_id in self.unresolved:
                continue
            if request_id in self.taken:
                self.taken.move_to_end(request_id)
                continue
            settled = False
            self.active.add(request_id)
            try:
                settled = await self.serve(tunnel, local, request)
            finally:
                self.active.discard(request_id)
                self.prune_unresolved()
                if settled:
                    self.taken[request_id] = None
                    self.taken.move_to_end(request_id)
                    while len(self.taken) > MAX_TAKEN_REQUESTS:
                        self.taken.popitem(last=False)
                else:
                    self.unresolved[request_id] = self.loop.time() + UNRESOLVED_RETENTION_S

    async def serve(self, tunnel: ClientSession, local: ClientSession, request: Mapping[str, Any]) -> bool:
        reply = f"{self.url}/reply/{request['id']}"
        stream_timeout = ClientTimeout(total=None, connect=30, sock_connect=30, sock_read=3600)

        async def send_buffered(status: int, response_headers: Mapping[str, str], body_bytes: bytes) -> None:
            payload = json.dumps({"status": status, "headers": dict(response_headers)}).encode("utf-8") + b"\n"
            payload += body_bytes
            for attempt in range(3):
                try:
                    async with tunnel.post(
                        reply,
                        data=payload,
                        headers=self.headers,
                        allow_redirects=False,
                        timeout=ClientTimeout(total=30),
                    ) as response:
                        if response.status == 410:
                            response.close()
                            return
                        if response.status >= 300:
                            response.close()
                            raise ClientResponseError(
                                response.request_info,
                                response.history,
                                status=response.status,
                                message=response.reason or "",
                                headers=response.headers,
                            )
                        await response.read()
                    return
                except ClientResponseError as exc:
                    if (exc.status < 500 and exc.status != 429) or attempt == 2:
                        raise
                except (ClientConnectionError, ClientPayloadError, TimeoutError):
                    if attempt == 2:
                        raise
                await asyncio.sleep(0.25 * (attempt + 1))

        headers = {
            name: value for name, value in (request.get("headers") or {}).items() if name.lower() not in HOP_BY_HOP
        }
        body = base64.b64decode(request.get("body") or "")
        upstream_failed = False
        body_started = False
        stream_finished = False
        # The deadline of the reply POST in flight: armed while one piece waits to reach the relay, so a relay that
        # stops reading ends the POST, and cleared while the pump waits for the Reef host.
        write_deadline: asyncio.Timeout | None = None

        def handing(piece_due: bool) -> None:
            if write_deadline is not None:
                write_deadline.reschedule(self.loop.time() + REPLY_WRITE_TIMEOUT_S if piece_due else None)

        try:
            try:
                url = loopback_url(self.port, request.get("path") or "/")
            except ValueError as refused:
                await send_buffered(400, {"Content-Type": "text/plain"}, str(refused).encode("utf-8"))
                return True
            async with local.request(
                str(request.get("method") or "GET"),
                url,
                headers=headers,
                data=body or None,
                timeout=ClientTimeout(total=None, sock_read=3600),
            ) as response:
                head = {
                    "status": response.status,
                    "headers": {n: v for n, v in response.headers.items() if n.lower() not in HOP_BY_HOP},
                }
                head_line = json.dumps(head).encode("utf-8") + b"\n"

                async def body_chunks() -> AsyncIterator[bytes]:
                    nonlocal upstream_failed, body_started, stream_finished
                    # The head goes out with the first body byte, or when the upstream ends with no body. A body
                    # that fails before its first byte then reaches the caller as a 502, not as the upstream's
                    # status. The POST asks for the next piece only once it has written the last one.
                    try:
                        async for chunk in response.content.iter_any():
                            if not chunk:
                                continue
                            if not body_started:
                                body_started = True
                                handing(True)
                                yield head_line
                            handing(True)
                            yield chunk
                            handing(False)
                    except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError):
                        upstream_failed = True
                        raise
                    # The upstream ended. aiohttp still writes the last chunk and waits for it to drain, so the
                    # deadline stays armed until the POST ends.
                    handing(True)
                    if not body_started:
                        yield head_line
                    stream_finished = True

                for attempt in range(3):
                    stream_finished = False
                    write_deadline = None
                    try:
                        async with (
                            asyncio.timeout(None) as write_deadline,
                            tunnel.post(
                                reply,
                                data=body_chunks(),
                                headers=self.headers,
                                allow_redirects=False,
                                chunked=True,
                                timeout=stream_timeout,
                            ) as relay_response,
                        ):
                            if relay_response.status == 410:
                                relay_response.close()
                                return True
                            if relay_response.status >= 300:
                                relay_response.close()
                                raise ClientResponseError(
                                    relay_response.request_info,
                                    relay_response.history,
                                    status=relay_response.status,
                                    message=relay_response.reason or "",
                                    headers=relay_response.headers,
                                )
                            await relay_response.read()
                        return True
                    except ClientResponseError as exc:
                        if (exc.status < 500 and exc.status != 429) or body_started or attempt == 2:
                            raise
                    except (ClientConnectionError, ClientPayloadError, TimeoutError) as exc:
                        if upstream_failed:
                            raise
                        if write_deadline is not None and write_deadline.expired():
                            raise
                        if stream_finished:
                            # The whole stream reached the transport before the POST failed. Either the relay took
                            # it and its 200 was lost, or the relay refused the head and closed the connection. The
                            # buffered 502 below tells the two apart: a relay that took the head answers it with 410.
                            logger.debug("the sandbox tunnel lost the end of a reply: %s", exc)
                            raise
                        if body_started or attempt == 2:
                            raise
                    await asyncio.sleep(0.25 * (attempt + 1))
        except asyncio.CancelledError:
            raise
        except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as exc:
            logger.warning("the sandbox tunnel response was interrupted: %s", exc)
            # Even after body bytes went out, the relay may have passed none on: it refuses an oversized head and
            # closes the connection, and a reply POST that stalled never had its head read. The 502 below then
            # reaches the caller; a relay that did take the head answers it with 410.
            # An upstream that failed after its head went out leaves the relay's answer cut short. One that failed
            # before it sent no head, so the 502 below answers the caller.
            if upstream_failed and body_started:
                return False
            if isinstance(exc, ClientResponseError) and exc.status == 410:
                return True
            try:
                error_body = f"the Reef host did not answer: {exc}".encode()
                await send_buffered(502, {"Content-Type": "text/plain"}, error_body)
                return True
            except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as failure:
                logger.debug("the sandbox tunnel lost a reply: %s", failure)
                return False
        return True


__all__ = [
    "REMOTE_TASK_ENVIRONMENTS",
    "RemoteExecutor",
    "RemoteSession",
    "TunnelPump",
    "deployment_owner",
    "loopback_url",
    "pack",
    "probe_command",
    "protected_command",
    "remote_command",
    "remote_root",
    "unpack",
]
