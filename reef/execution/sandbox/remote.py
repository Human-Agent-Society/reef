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

A run of whole containers needs no jail, since the sandbox itself holds it: :meth:`RemoteSession.write_tree`,
:meth:`RemoteSession.execute` and :meth:`RemoteSession.read_tree` copy a directory in, run one command as root, and copy
an untrusted directory out. :meth:`RemoteSession.forward_to` gives such a run another :class:`RelayDestination` than a
port, at another address than the loopback one, and :meth:`RemoteSession.limit_network` closes its internet. A
provider needs :meth:`RemoteSession.limit_network`, :meth:`RemoteSession.execute` and
:meth:`RemoteSession.read_stream` for it.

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
import os
import re
import secrets
import shlex
import shutil
import socket
import struct
import tarfile
import tempfile
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager, suppress
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, ClassVar, Self
from urllib.parse import quote

from aiohttp import (
    ClientConnectionError,
    ClientPayloadError,
    ClientResponse,
    ClientResponseError,
    ClientSession,
    ClientTimeout,
    DummyCookieJar,
)
from yarl import URL

from reef.execution.sandbox.bwrap import TOOL_ISOLATION
from reef.execution.sandbox.process import (
    ISOLATION_ENV,
    ProcessOutcome,
    ProgramExecutor,
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxProgram,
    SandboxUnavailableError,
)
from reef.execution.sandbox.relay import ANSWER_SECONDS, REOFFER_SECONDS, validate_answer_seconds
from reef.execution.sandbox.untrusted_archive import UntrustedArchiveError, unpack_untrusted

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
#: The most provider calls at the same time when one operation covers several ports or sandboxes.
PROVIDER_CALL_THREADS = 8
#: The (provider, owner) pairs this process has reaped: each once, before its first sandbox.
REAPED_OWNERS: set[tuple[str, str]] = set()
#: The tag that names the process that started a sandbox, and its value for this process. A failed sweep lets this
#: process open sandboxes before the next sweep, so the reaper never stops a sandbox that carries this value.
PROCESS_LABEL = "reef_process"
PROCESS_ID = secrets.token_hex(16)
REAP_LOCK = threading.Lock()
#: Headers that describe one connection and never cross the tunnel.
HOP_BY_HOP = frozenset(
    {"connection", "content-length", "host", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade"}
)
#: The most bytes of each output stream that :meth:`RemoteSession.execute` returns: the last ones.
MAX_OUTPUT_BYTES = 1024 * 1024
#: The most seconds that a sandbox takes to pack or unpack a tree. The read or the write of a packed one has no limit of
#: its own: the owner of the session ends it with :meth:`RemoteSession.close`.
TREE_COPY_S = 1800.0
#: The characters that a URL keeps as they are: visible ASCII.
VISIBLE_ASCII = "".join(map(chr, range(0x21, 0x7F)))
#: The header with the relay's secret; :mod:`reef.execution.sandbox.relay` reads it.
RELAY_SECRET_HEADER = "x-relay-secret"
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


@dataclass
class PreflightState:
    """Mutable outcome of a remote executor's startup check.

    Values: ``validated`` is a bool that starts False and becomes True once ``preflight`` confirms the remote image
    can start the tool jail and run the binary.
    Purpose: ``RemoteExecutor`` holds one instance so frozen executor dataclasses never mutate attributes with
    ``object.__setattr__`` after initialization.
    """

    validated: bool = False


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
    #: Whether a session of this provider can limit its sandbox's network after the start
    #: (:meth:`RemoteSession.limit_network`).
    limits_network: ClassVar[bool] = False

    npm_package: str = ""
    timeout_s: float = 3600.0
    forward_ports: tuple[int, ...] = ()
    owner: str = ""
    binary: str = ""
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    preflight_state: PreflightState = field(default_factory=PreflightState, init=False, compare=False, repr=False)

    @property
    def validated(self) -> bool:
        """Whether ``preflight`` already verified this executor's image and binary."""
        return self.preflight_state.validated

    def mark_validated(self) -> None:
        """Record that ``preflight`` succeeded for this executor."""
        self.preflight_state.validated = True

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
        """Stop this deployment's running sandboxes that another process started (``is_leftover``) and answer how
        many; without an ``owner`` none is touched."""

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
        """The tags of this deployment's sandboxes, which a listing for ``reap`` asks for."""
        return {"reef": "sandbox", **({"reef_owner": self.owner} if self.owner else {})}

    def started_labels(self) -> dict[str, str]:
        """The tags of a sandbox that this executor starts: ``labels`` and the ID of this process."""
        return {**self.labels(), PROCESS_LABEL: PROCESS_ID}

    def is_leftover(self, tags: Mapping[str, str]) -> bool:
        """Whether ``reap`` stops a sandbox with ``tags``: it has this executor's non-empty owner, and another
        process, or a build without ``PROCESS_LABEL``, started it."""
        return bool(self.owner) and tags.get("reef_owner") == self.owner and tags.get(PROCESS_LABEL) != PROCESS_ID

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
    requires headers at a public address; this class forwards ports, copies roots and closes. A subclass whose
    executor has ``limits_network`` also implements :meth:`limit_network`, :meth:`execute` and :meth:`read_stream`;
    without them, these methods raise :class:`ProgramLaunchError`.

    :meth:`forward_all` starts several ports at the same time, so the primitives and :meth:`forward` must accept calls
    from several threads.
    """

    #: The provider's name, for messages.
    provider: ClassVar[str] = ""

    def __init__(self, *, env: Mapping[str, str] | None = None) -> None:
        self.env = dict(env or {})
        #: Whether the sandbox is gone, and whether :meth:`close` was called; the lock guards both and the pumps.
        self.closed = False
        self.closing = False
        self.close_lock = threading.Lock()
        self.pumps: list[TunnelPump] = []
        #: Whether the relay script is in the sandbox; the lock lets one of several ports write it.
        self.relay_written = False
        self.relay_lock = threading.Lock()
        #: Optional per-session override for the relay and tunnel response deadline (defaults to ``ANSWER_SECONDS``).
        self.answer_seconds: float | None = None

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

    def forward_all(self, ports: Sequence[int]) -> None:
        """Forward each of the distinct ``ports``: the one at index ``i`` through the sandbox port
        ``TUNNEL_PORT_BASE + i``, with one call of :meth:`forward`.

        Several ports start at the same time, each in a copy of the caller's context. When one fails, wait for the
        starts that already run, stop every pump of the session and raise the first error.
        """
        if len(ports) < 2:
            for port in ports:
                self.forward(port, TUNNEL_PORT_BASE)
            return
        with ThreadPoolExecutor(min(len(ports), PROVIDER_CALL_THREADS), thread_name_prefix="reef-forward") as pool:
            starts = [
                pool.submit(copy_context().run, self.forward, port, TUNNEL_PORT_BASE + i)
                for i, port in enumerate(ports)
            ]
            try:
                for start in as_completed(starts):
                    start.result()
            except BaseException:
                pool.shutdown(cancel_futures=True)
                self.stop_pumps()
                raise

    def forward(self, port: int, tunnel_port: int) -> None:
        """Make the Reef host's ``127.0.0.1:port`` answer at the same address inside the sandbox."""
        self.forward_to(LoopbackPort(port), port, tunnel_port)

    def forward_to(
        self, destination: RelayDestination, port: int, tunnel_port: int, *, address: str = "127.0.0.1"
    ) -> None:
        """Make ``destination`` answer at ``http://<address>:<port>`` inside the sandbox.

        ``address`` is an IPv4 address that the sandbox has now, such as the one of a container bridge, or ``0.0.0.0``
        for each of them. ``tunnel_port`` is the sandbox port that the provider exposes for the relay; no two forwards
        of a session share it.
        """
        secret = secrets.token_urlsafe(32)
        secret_file = f"/root/reef-relay-{tunnel_port}.secret"
        try:
            with self.relay_lock:
                if not self.relay_written:
                    self.write_file("/root/reef-relay.py", RELAY_SCRIPT.read_bytes(), as_root=True)
                    self.relay_written = True
            self.write_file(secret_file, secret.encode(), as_root=True)
            self.run(f"chmod 600 {secret_file}", as_root=True)
            answer_seconds = None if self.answer_seconds is None else validate_answer_seconds(self.answer_seconds)
            answer_option = "" if answer_seconds is None else f" --answer-seconds {answer_seconds}"
            self.start(
                f"python3 /root/reef-relay.py --port {port} --tunnel-port {tunnel_port} --secret-file {secret_file}"
                f" --address {shlex.quote(address)}{answer_option}",
                as_root=True,
            )
            if answer_seconds is None:
                pump = TunnelPump(
                    self.public_url(tunnel_port), secret, destination, tunnel_headers=self.tunnel_headers()
                )
            else:
                pump = TunnelPump(
                    self.public_url(tunnel_port),
                    secret,
                    destination,
                    tunnel_headers=self.tunnel_headers(),
                    answer_seconds=answer_seconds,
                )
        except Exception as exc:
            raise ProgramLaunchError(f"the {self.provider} relay for port {port} did not start: {exc}") from exc
        pump.start()
        with self.close_lock:
            if not self.closing:
                self.pumps.append(pump)
                return
        pump.stop()
        raise ProgramLaunchError(f"the {self.provider} sandbox is closed")

    def limit_network(self, hosts: Sequence[str]) -> None:
        """From now on, let the sandbox reach only ``hosts``: names, IP addresses and CIDR ranges. With none, the
        sandbox has no internet. The Reef host still reaches the sandbox, so the relays go on.

        Raise :class:`ProgramLaunchError` when the limit is not in place, also for a provider without
        ``RemoteExecutor.limits_network``.
        """
        raise ProgramLaunchError(f"a {self.provider} sandbox cannot limit its network after the start")

    def execute(self, command: str, *, env: Mapping[str, str], timeout: float) -> ProcessOutcome:
        """Run the shell ``command`` as root to its end, also for hours, outside the jail of :meth:`launch`.

        ``env`` is added to the sandbox's own environment; the deployment's ``env`` is not. A nonzero exit is an
        outcome, not an error. The outcome holds the end of each output stream, at most :data:`MAX_OUTPUT_BYTES`.

        A command that is killed ends with the processes that it started, except those in a session of their own, such
        as a container of a daemon. These end with the sandbox.

        Raises:
            ProgramTimeoutError: The command ran for ``timeout`` seconds, and was killed.
            ProgramLaunchError: The sandbox was lost, such as by a :meth:`close` in another thread.
        """
        raise ProgramLaunchError(f"a {self.provider} sandbox runs no command outside the jail")

    def read_stream(self, path: str) -> Generator[bytes, None, None]:
        """The bytes of ``path`` in the sandbox, read as root, piece by piece. Closing it stops the read."""
        raise ProgramLaunchError(f"a {self.provider} sandbox cannot give a file piece by piece")

    def write_tree(self, directory: Path, remote: str) -> None:
        """Copy the contents of ``directory`` to the absolute sandbox path ``remote``, owned by root.
        Preserve the host task's modes, including which scripts its runner can execute. Existing files
        stay unless the copy holds the same name."""
        target = shlex.quote(remote)
        with self.copy_archive() as archive:
            try:
                self.write_file(archive, pack(directory), as_root=True)
            except Exception as exc:
                raise ProgramLaunchError(f"could not copy {remote} to the {self.provider} sandbox: {exc}") from exc
            outcome = self.execute(
                f"mkdir -p {target} && tar xzpf {archive} --no-same-owner -C {target}", env={}, timeout=TREE_COPY_S
            )
        if outcome.exit_code != 0:
            raise ProgramLaunchError(
                f"could not copy {remote} to the {self.provider} sandbox: {outcome.stderr.strip()[-500:]}"
            )

    def read_tree(self, remote: str, directory: Path, *, max_bytes: int, max_files: int) -> None:
        """Copy the sandbox directory ``remote`` into the new ``directory``.

        The sandbox is not trusted. Raise :class:`ProgramLaunchError`, and leave no ``directory``, when the copy has
        more than ``max_bytes``, compressed or unpacked, or more than ``max_files`` members; nothing is read further.
        A member is a file, a directory or a link. Leave out each member that would land outside the copy, each link
        that does not lead to something in it, and each device and pipe (:func:`unpack_untrusted`).

        While it runs, the file system of ``directory`` needs room for the packed and the unpacked copy. A caller can
        call it again after an error.
        """
        if os.path.lexists(directory):
            raise FileExistsError(f"{directory} exists already")
        source = shlex.quote(remote)
        with self.copy_archive() as archive:
            outcome = self.execute(
                f"test -d {source} || exit 2; tar czf {archive} -C {source} .", env={}, timeout=TREE_COPY_S
            )
            # GNU tar answers 1 when a file changed while it read it, as a container that still runs does to its logs.
            if outcome.exit_code not in (0, 1):
                raise ProgramLaunchError(
                    f"could not pack {remote} in the {self.provider} sandbox: {outcome.stderr.strip()[-500:]}"
                )
            directory.parent.mkdir(parents=True, exist_ok=True)
            try:
                with tempfile.TemporaryFile(prefix="reef-copy-", dir=directory.parent) as packed:
                    self.download(archive, packed, max_bytes)
                    packed.seek(0)
                    unpack_untrusted(packed, directory, max_bytes=max_bytes, max_files=max_files)
            except UntrustedArchiveError as exc:
                raise ProgramLaunchError(f"Reef refused {remote} of the {self.provider} sandbox: {exc}") from exc

    @contextmanager
    def copy_archive(self) -> Iterator[str]:
        """The sandbox path of a new archive for one copy of a tree. It is removed at the end, also after a failure."""
        archive = f"/root/reef-copy-{secrets.token_hex(6)}.tgz"
        try:
            yield archive
        finally:
            with suppress(ProgramLaunchError, ProgramTimeoutError):
                self.execute(f"rm -f {archive}", env={}, timeout=60.0)

    def download(self, path: str, target: BinaryIO, max_bytes: int) -> None:
        """Write the sandbox's file ``path`` to ``target``; stop with an error after ``max_bytes``."""
        received = 0
        try:
            with closing(self.read_stream(path)) as chunks:
                for chunk in chunks:
                    received += len(chunk)
                    if received > max_bytes:
                        raise UntrustedArchiveError(f"it holds more than {max_bytes} bytes")
                    target.write(chunk)
        except UntrustedArchiveError:
            raise
        except Exception as exc:
            raise ProgramLaunchError(f"could not read {path} of the {self.provider} sandbox: {exc}") from exc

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

    def stop_pumps(self) -> None:
        for pump in self.pumps:
            pump.stop()
        self.pumps.clear()

    def close(self) -> None:
        """Stop the tunnel and the sandbox. Any thread can call it, more than once, also while another thread waits in a
        call of the session: that call then fails."""
        with self.close_lock:
            if self.closed:
                return
            self.closing = True
            self.stop_pumps()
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


class RelayDestination(ABC):
    """Where a :class:`TunnelPump` sends the requests that the processes of a sandbox made.

    Purpose: the pump asks it for the URL of each request, so one relay can reach a whole port of the Reef host
    (:class:`LoopbackPort`) or only some routes of a service. The sandbox chooses the method and the target, so an
    implementation answers a URL only for a request that it accepts.

    The pump requests exactly the URL that :meth:`url` answers. It resolves no ``..`` in the path, decodes no
    percent-encoding, and gives the process each redirect without following it. The service behind the URL can resolve
    them, so an implementation that accepts only some paths refuses a target with a ``.`` or ``..`` segment, also a
    percent-encoded one.
    """

    @abstractmethod
    def url(self, method: str, target: object) -> str:
        """The absolute URL for the request target ``target`` that the sandbox chose; ``ValueError`` refuses it, and
        the process gets HTTP 400 with the error's text."""


@dataclass(frozen=True)
class LoopbackPort(RelayDestination):
    """Each path of one loopback port of the Reef host (:func:`loopback_url`).

    Values: ``port`` is a TCP port on which a service of the Reef host listens.
    Purpose: :meth:`RemoteSession.forward` makes the port answer at the same address inside the sandbox.
    """

    port: int

    def url(self, method: str, target: object) -> str:
        return loopback_url(self.port, target)


class TunnelPump:
    """Answer the relay's requests from the Reef host: poll ``/next``, send each to the destination, stream the
    answer back as ``/reply`` pieces. Runs its own event loop on a thread.

    Values: ``url`` is the relay's public address, and ``destination`` answers where each request goes. ``headers`` holds
    ``tunnel_headers`` and the relay's ``secret`` in :data:`RELAY_SECRET_HEADER`. In ``tunnel_headers``, each name
    is an HTTP token and each value visible ASCII text (:data:`HEADER_VALUE`). No two names are equal ignoring case,
    and no name is :data:`RELAY_SECRET_HEADER`. The constructor raises ``ValueError`` for other headers; its message
    names a header and never its value. ``active`` holds the IDs currently being answered, and ``completed`` maps
    each finished ID to when it may be forgotten, so a reoffered request is answered once without leaking memory: an
    ID whose reply the relay took is kept ``COMPLETED_RETENTION_S``, one whose reply was lost as long as the relay
    can offer it again (``UNANSWERED_RETENTION_S``), and never more than ``MAX_COMPLETED_REQUESTS`` IDs. A reply
    upload that the relay stops reading for ``UPLOAD_STALL_S`` fails, so it cannot hold a poller.
    Purpose: :meth:`RemoteSession.forward_to` makes one for each destination. Each request to the relay (``/ready``,
    ``/next``, ``/reply``) carries ``headers`` and never follows a redirect: a redirect fails the request, so no
    header reaches another address. A request to the destination carries only the headers that the sandbox's process
    sent. The process gets a redirect or a cookie of the destination as it is: the pump neither follows nor keeps one.
    """

    STREAM_CONTENT_TYPE = "application/x-reef-reply-stream"
    COMPLETED_RETENTION_S = 120.0
    #: The relay gives a request out again until its process gives up on the answer.
    UNANSWERED_RETENTION_S = ANSWER_SECONDS + REOFFER_SECONDS
    MAX_COMPLETED_REQUESTS = 4096
    UPLOAD_STALL_S = 60.0

    def __init__(
        self,
        url: str,
        secret: str,
        destination: RelayDestination,
        *,
        pollers: int = POLLERS,
        tunnel_headers: Mapping[str, str] | None = None,
        answer_seconds: float | None = None,
    ) -> None:
        self.answer_seconds = None if answer_seconds is None else validate_answer_seconds(answer_seconds)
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
        self.destination = destination
        self.pollers = pollers
        self.active: set[str] = set()
        self.completed: OrderedDict[str, float] = OrderedDict()
        self.headers = {**(tunnel_headers or {}), RELAY_SECRET_HEADER: secret}
        self.ready = threading.Event()
        self.failure: str | None = None
        self.loop = asyncio.new_event_loop()
        # A session may close before the pump starts. Create the coroutine only in its consumer.
        self.thread = threading.Thread(target=lambda: self.loop.run_until_complete(self.main()), daemon=True)
        self.task: asyncio.Task[None] | None = None

    def evict_completed(self) -> None:
        now = self.loop.time()
        while self.completed and (
            len(self.completed) > self.MAX_COMPLETED_REQUESTS or next(iter(self.completed.values())) <= now
        ):
            self.completed.popitem(last=False)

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
            async with (
                ClientSession(trust_env=True) as tunnel,
                ClientSession(auto_decompress=False, cookie_jar=DummyCookieJar()) as local,
            ):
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
            self.evict_completed()
            if request_id in self.active or request_id in self.completed:
                continue
            self.active.add(request_id)
            answered = False
            try:
                answered = await self.serve(tunnel, local, request)
            finally:
                self.active.discard(request_id)
                retention = (
                    self.COMPLETED_RETENTION_S
                    if answered
                    else (
                        self.UNANSWERED_RETENTION_S
                        if self.answer_seconds is None
                        else self.answer_seconds + REOFFER_SECONDS
                    )
                )
                self.completed[request_id] = self.loop.time() + retention
                self.completed.move_to_end(request_id)
                self.evict_completed()

    async def serve(self, tunnel: ClientSession, local: ClientSession, request: Mapping[str, Any]) -> bool:
        """Answer ``request`` on the relay: whether the relay took an answer for it, a reply or an abort."""
        reply = f"{self.url}/reply/{request['id']}"
        stream_headers = {**self.headers, "Content-Type": self.STREAM_CONTENT_TYPE}
        answer_seconds = ANSWER_SECONDS if self.answer_seconds is None else self.answer_seconds

        def pack_frame(tag: bytes, payload: bytes) -> bytes:
            return tag + struct.pack("!I", len(payload)) + payload

        async def post_stream(body_stream: AsyncIterator[bytes]) -> None:
            # aiohttp asks for the next frame only once it wrote the last one: a frame that stays unwritten for
            # UPLOAD_STALL_S means that the relay stopped reading, which no read timeout notices.
            written_since: list[float | None] = [None]

            async def watched_body() -> AsyncIterator[bytes]:
                async for frame in body_stream:
                    written_since[0] = self.loop.time()
                    yield frame
                    written_since[0] = None

            async def send() -> ClientResponse:
                try:
                    return await tunnel.post(
                        reply,
                        data=watched_body(),
                        headers=stream_headers,
                        allow_redirects=False,
                        timeout=ClientTimeout(total=None, sock_connect=30, sock_read=answer_seconds),
                    )
                except AttributeError as exc:
                    # When the relay closes the connection while the body still streams, aiohttp can drop the
                    # connection's protocol before it reads the answer, and raise AttributeError: the reply failed.
                    raise ClientConnectionError("the relay closed the reply connection") from exc

            upload = asyncio.ensure_future(send())
            try:
                while not upload.done():
                    await asyncio.wait({upload}, timeout=min(1.0, self.UPLOAD_STALL_S))
                    since = written_since[0]
                    if not upload.done() and since is not None and self.loop.time() - since >= self.UPLOAD_STALL_S:
                        raise TimeoutError(f"the relay read none of the reply for {self.UPLOAD_STALL_S:g} seconds")
            finally:
                if not upload.done():
                    upload.cancel()
                    await asyncio.gather(upload, return_exceptions=True)
            response = upload.result()
            async with response:
                if response.status == 410:
                    return
                if response.status >= 300:
                    raise ClientResponseError(
                        response.request_info,
                        response.history,
                        status=response.status,
                        message=response.reason or "",
                        headers=response.headers,
                    )
                await response.read()

        async def static_reply(status: int, headers: Mapping[str, str], body: bytes) -> AsyncIterator[bytes]:
            yield pack_frame(b"H", json.dumps({"status": status, "headers": dict(headers)}).encode("utf-8"))
            if body:
                yield pack_frame(b"D", body)
            yield pack_frame(b"E", b"")

        async def abort_reply() -> AsyncIterator[bytes]:
            yield pack_frame(b"X", b"")

        async def try_abort() -> bool:
            # The abort follows a reply that failed, often on a connection that the relay closed: try it on a new
            # connection again, as a lost abort would leave the process waiting for an answer that never comes.
            for attempt in range(3):
                try:
                    await post_stream(abort_reply())
                    return True
                except ClientResponseError as failure:
                    if (failure.status < 500 and failure.status != 429) or attempt == 2:
                        logger.debug("the sandbox tunnel lost an abort reply: %s", failure)
                        return False
                except (ClientConnectionError, ClientPayloadError, TimeoutError) as failure:
                    if attempt == 2:
                        logger.debug("the sandbox tunnel lost an abort reply: %s", failure)
                        return False
                await asyncio.sleep(0.25 * (attempt + 1))
            return False

        headers = {
            name: value for name, value in (request.get("headers") or {}).items() if name.lower() not in HOP_BY_HOP
        }
        body = base64.b64decode(request.get("body") or "")
        method = str(request.get("method") or "GET")
        try:
            try:
                accepted = self.destination.url(method, request.get("path") or "/")
            except ValueError as refused:
                await post_stream(static_reply(400, {"Content-Type": "text/plain"}, str(refused).encode("utf-8")))
                return True
            # The URL as the destination accepted it: yarl would resolve its dot segments. A character that a request
            # line cannot hold is percent-encoded.
            url = URL(quote(accepted, safe=VISIBLE_ASCII), encoded=True)
            try:
                async with local.request(
                    method,
                    url,
                    headers=headers,
                    data=body or None,
                    allow_redirects=False,
                    timeout=ClientTimeout(total=None, sock_read=answer_seconds),
                ) as response:
                    head = {
                        "status": response.status,
                        "headers": {n: v for n, v in response.headers.items() if n.lower() not in HOP_BY_HOP},
                    }

                    async def relay_body() -> AsyncIterator[bytes]:
                        yield pack_frame(b"H", json.dumps(head).encode("utf-8"))
                        try:
                            async for chunk in response.content.iter_any():
                                if chunk:
                                    yield pack_frame(b"D", chunk)
                        except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as exc:
                            logger.warning("the sandbox tunnel response was interrupted: %s", exc)
                            yield pack_frame(b"X", b"")
                            return
                        yield pack_frame(b"E", b"")

                    try:
                        await post_stream(relay_body())
                    except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as exc:
                        logger.warning("the sandbox tunnel reply failed: %s", exc)
                        return await try_abort()
                    return True
            except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as exc:
                logger.warning("the sandbox tunnel response was interrupted: %s", exc)
                await post_stream(
                    static_reply(
                        502,
                        {"Content-Type": "text/plain"},
                        f"the Reef host did not answer: {exc}".encode(),
                    )
                )
                return True
        except asyncio.CancelledError:
            raise
        except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as failure:
            logger.debug("the sandbox tunnel lost a reply: %s", failure)
            return False


__all__ = [
    "REMOTE_TASK_ENVIRONMENTS",
    "LoopbackPort",
    "RelayDestination",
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
