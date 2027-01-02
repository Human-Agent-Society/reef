"""Run one run of a Harbor task directory with a prompt adapter's agent inside the task's container.

A prompt adapter's ``run.task`` command takes the task as text. For a
Harbor task directory, Reef runs one Harbor trial instead: Harbor starts the
task's container, :class:`AdapterAgent` installs the adapter's pinned agent
in it, copies in the rendered tree, and runs the adapter's command there with
the task's instruction as ``{task}``, in the task's working directory. The
task's verifier then scores the container. The agent's session files come
back, and the adapter's trajectory reader reads them.

The run's trajectory starts with one ``verifier`` event that holds the
task and its rewards, so
``reef.evaluation.harness.scoring.VerifierRewardScorer`` reads the reward of every
task run the same way. The adapter needs no section for this: it uses
the adapter's ``install``, ``dirs``, ``run.task`` and ``sessions``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import json
import logging
import re
import secrets
import shlex
import shutil
import tempfile
import urllib.parse
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, override

import aiohttp
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import MCPServerConfig

from reef.core.plain_files import write_new_text
from reef.execution.sandbox import relay as sandbox_relay
from reef.execution.sandbox.process import ProgramLaunchError
from reef.execution.sandbox.tunnel import HOP_BY_HOP, loopback_url
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.deps import DEP_RUNTIMES
from reef.harness.harbor import bridge_client
from reef.harness.harbor.agent_bundle import (
    BUNDLE_PREFIX,
    CONTAINER_AGENT_ROOT,
    GIT_BUNDLE_PREFIX,
    ContainerLibc,
    agent_bundle,
    agent_cache_directory,
    git_agent_bundle,
)
from reef.harness.harbor.deps import DEP_DIR, DEP_PATH, PRIVATE_DEP_DIR, install_deps, runtime_command
from reef.harness.harbor.node_runtime import (
    MUSL_CHECK,
    PLATFORM_COMMAND,
    node_archive,
    node_build_name,
    node_cache_directory,
    node_cpu,
)
from reef.harness.harbor.rollouts import COMMAND_FILE
from reef.harness.harbor.shared_agent import LINK_GIT_AGENT, LINK_NPM_AGENT
from reef.harness.harbor.uv_runtime import (
    glibc_version,
    python_pip_platform,
    relay_python_archive,
    uv_archive,
    uv_build_name,
    uv_cache_directory,
)
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import write_rendered
from reef.harness.runs.trajectory import reader_for, session_copy
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

logger = logging.getLogger(__name__)

#: Where the rendered tree goes in the task's container: the run root of ``run.task``.
CONTAINER_ROOT = "/reef-run"
#: Where the instruction of an agent that reads its task from stdin waits in the task's container, outside the run
#: root, for the time of its command.
CONTAINER_INSTRUCTION = "/tmp/reef-instruction.md"
#: The directory under the agent's log directory that receives the agent's session files.
SESSIONS_DIR = "sessions"
#: The exit code of the command that ends an agent's run when the agent left no session directory.
NO_SESSIONS = 66
#: The ATIF document of the run under the agent's log directory, and the pattern of it and its continuations.
TRAJECTORY_FILE = "trajectory.json"
TRAJECTORY_FILES = "trajectory*.json"
#: Harbor's time limit for the setup of an adapter's agent. The first setup on a host also builds the agent's bundle
#: there, which can take minutes, and Harbor's default of 360 s counts that time too. Harbor gives its own Hermes agent
#: the same 1200 s.
AGENT_SETUP_TIMEOUT_SECONDS = 1200.0
#: The longest that a run whose command failed or reached the task's time limit still collects the agent's files.
FAILED_RUN_COLLECT_SECONDS = 120.0
#: The install kinds an agent can have in a task's container.
CONTAINER_INSTALL_KINDS = frozenset({"npm", "uv", "git"})
#: Where Reef puts uv in a task's container, under the agent user's own home.
CONTAINER_UV = "$HOME/.local/bin/uv"
#: Where a git agent's checkout (``src``) and venv (``venv``) live in a task's container, outside the user's home.
CONTAINER_GIT_AGENT = f"{CONTAINER_AGENT_ROOT}/{GIT_BUNDLE_PREFIX}"
#: Where the standalone Python 3.12 that Reef uploads lives in a task's container, and where its archive waits.
CONTAINER_PYTHON = f"{CONTAINER_AGENT_ROOT}/python"
CONTAINER_PYTHON_ARCHIVE = "/tmp/reef-python.tar.gz"
#: Where an npm agent lives in a task's container: ``npm`` is the npm prefix of the bundle that Reef uploads, and
#: ``node`` the Node that Reef uploads into a glibc image. It is outside the user's home, which a task can keep small.
CONTAINER_NPM_PREFIX = f"{CONTAINER_AGENT_ROOT}/{BUNDLE_PREFIX}"
#: Where a glibc image gets the Node that Reef uploads, and where the uploaded archives wait for their unpacking.
CONTAINER_NODE = f"{CONTAINER_AGENT_ROOT}/node"
CONTAINER_NODE_ARCHIVE = "/tmp/reef-node.tar.gz"
CONTAINER_AGENT_ARCHIVE = "/tmp/reef-agent.tar.gz"
#: The shell command that succeeds when the container's ``python3`` can run the bridge's relay and its client.
RELAY_PYTHON_CHECK = DEP_RUNTIMES["python3"].check
#: The shell command that drops ``SSL_CERT_DIR`` when it names no directory. uv trusts no certificate then, and it
#: uses its own certificates without the variable. Modal sets the variable also for an image with no certificates.
UV_CERTIFICATES = '{ [ -d "${SSL_CERT_DIR:-/}" ] || unset SSL_CERT_DIR; }'
#: Where Reef uploads the uv archive in a task's container, until uv is installed.
CONTAINER_UV_ARCHIVE = "/tmp/reef-uv.tar.gz"
#: Manifest written into a pre-baked container image so ``AdapterAgent`` skips uploading and unpacking runtimes.
PREBAKED_MANIFEST_FILE = f"{CONTAINER_AGENT_ROOT}/prebaked.json"
#: The shell command that puts an npm agent on the PATH: the agent's commands, then the uploaded Node. A musl image
#: has no uploaded Node, and the Node of its packages is on the PATH already.
NPM_AGENT_PATH = f'export PATH="{CONTAINER_NPM_PREFIX}/bin:{CONTAINER_NODE}/bin:$PATH"'
#: Where the bridge's relay lives in a task's container, and the loopback port on which it answers the bridge client.
RELAY_DIR = "/tmp/reef-relay"
RELAY_TUNNEL_PORT = 47811
#: The exchanges that the bridge keeps waiting at once: the model calls that it can answer at the same time.
BRIDGE_POLLERS = 4
#: The longest answer, as ASCII JSON in shell quotes, that the bridge gives to the next exchange as an argument. A
#: longer one is uploaded as a file first. Linux refuses an argument over 128 KiB, and the command is one argument.
INLINE_ANSWER_BYTES = 96 * 1024
#: How long the bridge waits before it tries a failed exchange or upload again.
BRIDGE_RETRY_SECONDS = 1.0
#: Maximum wait for an exchange or upload, and for retries after its first failure.
BRIDGE_FAILURE_SECONDS = 300.0
#: How long the bridge waits for the relay to answer after it starts.
RELAY_READY_SECONDS = 60.0


def prebaked_manifest(
    install_kind: str,
    *,
    package: str = "",
    version: str = "",
    binary: str = "",
    repository: str = "",
    ref: str = "",
    packages: Sequence[str] = (),
    commands: Mapping[str, str] | None = None,
    extras: Sequence[str] = (),
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the canonical manifest describing a pre-baked container runtime and agent layer."""
    if install_kind == "uv":
        return {"install_kind": "uv", "version": version}
    if install_kind == "git":
        manifest: dict[str, Any] = {"install_kind": "git", "repository": repository, "ref": ref, "binary": binary}
        if extras:
            manifest["extras"] = list(extras)
        if overrides:
            manifest["overrides"] = list(overrides)
        return manifest
    return {
        "install_kind": "npm",
        "package": package,
        "version": version,
        "binary": binary,
        "packages": list(packages),
        "commands": dict(sorted((commands or {}).items())),
    }


def can_run_in_task_container(descriptor: AdapterDescriptor) -> bool:
    """Whether ``descriptor``'s agent can play a Harbor task directory in the task's container.

    The agent needs an install that works in any glibc container (npm, uv, or git), and
    its command must take the task as text: an adapter whose ``{task}`` is
    the task directory runs the task through its own runner.
    """
    return (
        not descriptor.takes_task_directory
        and descriptor.install is not None
        and descriptor.install.kind in CONTAINER_INSTALL_KINDS
    )


async def exchange_with_relay(environment: BaseEnvironment, command: str) -> dict[str, Any]:
    """Return the relay's next call or an empty dict for a successful idle poll."""
    result = await environment.exec(command=command, timeout_sec=120)
    if result.return_code != 0:
        raise ProgramLaunchError(f"the bridge client exited with code {result.return_code}")
    output = (result.stdout or "").strip()
    if not output:
        return {}
    try:
        request = json.loads(output)
    except json.JSONDecodeError as error:
        raise ProgramLaunchError("the relay returned invalid JSON") from error
    # The ID becomes both a file name and a command argument on the next exchange.
    key = request.get("id") if isinstance(request, dict) else None
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ProgramLaunchError("the relay's output is not a call")
    return request


async def retry_bridge[T](attempt: Callable[[], Awaitable[T]], action: str, concurrent_polls: asyncio.Event) -> T:
    """Retry one exchange or upload. A successful poll resets the deadline, even when the relay is idle."""
    failure: Exception | None = None
    try:
        async with asyncio.timeout(BRIDGE_FAILURE_SECONDS) as limit:
            while True:
                try:
                    return await attempt()
                except Exception as error:
                    if failure is None:
                        concurrent_polls.set()
                        limit.reschedule(asyncio.get_running_loop().time() + BRIDGE_FAILURE_SECONDS)
                        logger.warning("%s failed, retrying: %s", action, error)
                    failure = error
                await asyncio.sleep(BRIDGE_RETRY_SECONDS)
    except TimeoutError as expired:
        if failure is None:
            failure = expired
    # Harbor scores a TimeoutError as the agent running out of time. Keep other sandbox errors intact.
    if isinstance(failure, TimeoutError):
        raise ProgramLaunchError(f"{action} timed out after {BRIDGE_FAILURE_SECONDS:g} s: {failure}") from failure
    raise failure


class BridgedAgent(BaseInstalledAgent):
    """An installed agent with a loopback tunnel to the trial's capture proxy.

    Values: ``bridge_port`` is the proxy port on the worker or None for direct access.
    The deps tuple holds the supported command names requested by the adapter and artifact, and private_deps the
    runtimes that Reef's own configuration of the agent starts from ``PRIVATE_DEP_DIR``.
    Purpose: share dependency setup and the relay between adapter trees and local ACP releases.
    """

    bridge_port: int | None

    def __init__(self, *args: Any, deps: Sequence[str] = (), private_deps: Sequence[str] = (), **kwargs: Any) -> None:
        self.deps = tuple(deps)
        self.private_deps = tuple(private_deps)
        super().__init__(*args, **kwargs)

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        await install_deps(environment, self.deps, self.private_deps)
        await super().setup(environment)

    async def relay_python(self, environment: BaseEnvironment) -> str:
        """Return the sandbox Python for the relay. An agent that installs Python can override this."""
        return "python3"

    @contextlib.asynccontextmanager
    async def bridged(self, environment: BaseEnvironment) -> AsyncIterator[None]:
        """Forward calls from the container's loopback port to the same port on this host while the command runs.

        Without ``bridge_port``, the command runs directly. Otherwise, one poller waits for the first call.
        The other pollers start when that poller receives a call or encounters an error. If the relay fails
        to start or a poller exhausts its retries, the command cannot continue.
        """
        if self.bridge_port is None:
            yield
            return
        tunnel_port = RELAY_TUNNEL_PORT + 1 if self.bridge_port == RELAY_TUNNEL_PORT else RELAY_TUNNEL_PORT
        await self.exec_as_agent(environment, command=f"mkdir -p {RELAY_DIR}/replies && chmod 700 {RELAY_DIR}")
        with tempfile.TemporaryDirectory(prefix="reef-relay-") as staging:
            secret_file = Path(staging) / "secret"
            secret_file.write_text(secrets.token_hex(16), encoding="utf-8")
            # Wait for all uploads before removing staging so a sibling cannot lose secret_file mid-upload.
            results = await asyncio.gather(
                environment.upload_file(Path(sandbox_relay.__file__), f"{RELAY_DIR}/relay.py"),
                environment.upload_file(Path(bridge_client.__file__), f"{RELAY_DIR}/client.py"),
                environment.upload_file(secret_file, f"{RELAY_DIR}/secret"),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        python = await self.relay_python(environment)
        await self.exec_as_agent(
            environment,
            command=(
                f"nohup {python} {RELAY_DIR}/relay.py --port {self.bridge_port} --tunnel-port {tunnel_port} "
                f"--tunnel-host 127.0.0.1 --secret-file {RELAY_DIR}/secret >{RELAY_DIR}/relay.log 2>&1 &"
            ),
        )
        client = f"{python} {RELAY_DIR}/client.py {tunnel_port} {RELAY_DIR}/secret"
        deadline = asyncio.get_running_loop().time() + RELAY_READY_SECONDS
        while (await environment.exec(command=f"{client} ready")).return_code != 0:
            if asyncio.get_running_loop().time() > deadline:
                raise ProgramLaunchError(f"the bridge's relay did not answer in {RELAY_READY_SECONDS:.0f} s")
            await asyncio.sleep(0.5)
        async with aiohttp.ClientSession(auto_decompress=False) as local:
            # An idle exchange uses a Python process in the agent's container.
            concurrent_polls = asyncio.Event()
            taken: set[str] = set()
            command_error: Exception | None = None
            failure: Exception | None = None
            try:
                async with asyncio.TaskGroup() as loops:
                    pollers = [
                        loops.create_task(
                            self.relay_calls(environment, client, local, concurrent_polls, taken, primary=index == 0)
                        )
                        for index in range(BRIDGE_POLLERS)
                    ]
                    try:
                        yield
                    except Exception as error:
                        command_error = error
                        raise
                    finally:
                        for poller in pollers:
                            poller.cancel()
            except* Exception as failed:
                # Prefer the command's own error when it fails alongside a poller.
                failure = command_error if command_error is not None else failed.exceptions[0]
            if failure is not None:
                # Raised outside the handler, so that the error keeps its own context.
                raise failure

    async def relay_calls(
        self,
        environment: BaseEnvironment,
        client: str,
        local: aiohttp.ClientSession,
        concurrent_polls: asyncio.Event,
        taken: set[str],
        *,
        primary: bool,
    ) -> None:
        """Return the previous answer and fetch the next call through Harbor's exec.

        Pollers share ``taken`` so a repeated call ID never triggers a second model request.
        If an upload or exchange fails, retry with the same answer.
        """
        if not primary:
            await concurrent_polls.wait()
        reply = ""
        while True:
            exchange = functools.partial(exchange_with_relay, environment, f"{client} {reply}".rstrip())
            request = await retry_bridge(exchange, "a bridge exchange", concurrent_polls)
            reply = ""
            if not request:
                continue
            concurrent_polls.set()
            if request["id"] in taken:
                continue
            taken.add(request["id"])
            piece = json.dumps(await self.answer(local, request))
            inline = shlex.quote(piece)
            if len(inline) <= INLINE_ANSWER_BYTES:
                reply = f"{request['id']} {inline}"
                continue
            path = f"{RELAY_DIR}/replies/{request['id']}.json"
            with tempfile.TemporaryDirectory(prefix="reef-relay-") as staging:
                staged = Path(staging) / "piece.json"
                staged.write_text(piece, encoding="utf-8")
                upload = functools.partial(environment.upload_file, staged, path)
                await retry_bridge(upload, "bridge answer upload", concurrent_polls)
            reply = f"{request['id']} {path}"

    async def answer(self, local: aiohttp.ClientSession, request: Mapping[str, Any]) -> dict[str, Any]:
        """The relay's one piece that answers ``request`` from this host's ``bridge_port``: the whole answer. A
        request whose target is not a path of that port gets the status 400, and no request leaves this host
        (``loopback_url``)."""
        headers = {
            name: value for name, value in (request.get("headers") or {}).items() if name.lower() not in HOP_BY_HOP
        }
        body = base64.b64decode(request.get("body") or "")
        if self.bridge_port is None:
            raise ProgramLaunchError("an agent without a bridge port answers no relayed call")
        try:
            url = loopback_url(self.bridge_port, request.get("path") or "/")
        except ValueError as refused:
            data = str(refused).encode()
            return {
                "status": 400,
                "headers": {"Content-Type": "text/plain"},
                "data": base64.b64encode(data).decode(),
                "end": True,
                "sequence": 0,
            }
        try:
            async with local.request(
                str(request.get("method") or "GET"),
                url,
                headers=headers,
                data=body or None,
                timeout=aiohttp.ClientTimeout(total=None, sock_read=3600),
            ) as response:
                data = await response.read()
                answer = {
                    "status": response.status,
                    "headers": {
                        name: value for name, value in response.headers.items() if name.lower() not in HOP_BY_HOP
                    },
                }
        except (aiohttp.ClientError, TimeoutError) as exc:
            data = f"the Reef host did not answer: {exc}".encode()
            answer = {"status": 502, "headers": {"Content-Type": "text/plain"}}
        return {**answer, "data": base64.b64encode(data).decode(), "end": True, "sequence": 0}


class AdapterAgent(BridgedAgent):
    """A Harbor agent that runs one Reef adapter's binary in a task's container.

    Values: ``package`` and ``version`` name the package to install, and
    ``install_kind`` its channel: ``npm``, ``uv`` for uv itself, or ``git``
    for a checkout of ``repository`` at ``ref``, installed editable into a venv with ``extras``;
    ``binary`` is the command the package installs; ``argv`` is the adapter's
    ``run.task`` argument template, with ``{task}`` slots; ``task_on_stdin``
    leaves the ``{task}`` tokens out and hands the agent the instruction
    through stdin instead; ``env`` is the
    run environment, already pointed at ``CONTAINER_ROOT``;
    ``writable_paths`` are directories under the root that the agent writes;
    ``sessions`` is the session directory under the root; ``files_dir`` is a
    local directory that holds the rendered tree as it lands under the root;
    ``timeout_s`` bounds the command. ``task_skills`` is the directory under
    the root where the agent reads a task's skills, or ``None`` when it reads
    none: a run copies the task's ``skills_dir``, which Harbor names, there
    before the tree, so the tree's file wins on one path. ``bridge_port`` is the loopback port of
    the rollout's capture proxy on this host when the container cannot reach
    it: the agent then bridges the container's ``127.0.0.1:<bridge_port>`` to
    it while the command runs (:meth:`bridged`). ``packages`` and
    ``commands`` are the npm install's more packages and commands, which an
    npm agent's bundle holds (``agent_bundle``). ``shared_agent`` is true when the container has the agent's prepared
    files at ``SHARED_AGENT_MOUNT`` (``reef.harness.harbor.shared_agent``).
    Purpose: it is the base of ``TreeAgent``, which the agent spec of a Harbor
    trial names (``tree_agent``); Harbor builds it with these keyword arguments.
    """

    #: Harbor refuses a task with a ``skills_dir`` for an agent that does not declare this. ``run`` copies the
    #: task's skills for an adapter with ``task_skills``; ``task_agent_tools`` names the task for another adapter.
    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(skills=True)

    def __init__(
        self,
        logs_dir: Path,
        *,
        package: str,
        version: str,
        binary: str,
        argv: Sequence[str],
        env: Mapping[str, str],
        writable_paths: Sequence[str],
        sessions: str,
        trajectory_format: str,
        files_dir: str,
        timeout_s: float,
        install_kind: str = "npm",
        repository: str = "",
        ref: str = "",
        task_skills: str | None = None,
        bridge_port: int | None = None,
        task_on_stdin: bool = False,
        packages: Sequence[str] = (),
        commands: Mapping[str, str] | None = None,
        extras: Sequence[str] = (),
        overrides: Sequence[str] = (),
        shared_agent: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir, version=version, **kwargs)
        self.shared_agent = shared_agent
        self.reader = reader_for(trajectory_format)
        if install_kind not in CONTAINER_INSTALL_KINDS:
            raise ValueError(f"install kind {install_kind!r} cannot install in a task's container")
        if install_kind == "git" and not (repository and ref):
            raise ValueError("a git install needs a repository and a ref")
        self.install_kind = install_kind
        self.repository = repository
        self.extras = tuple(extras)
        self.overrides = tuple(overrides)
        self.ref = ref
        self.task_skills = task_skills
        self.bridge_port = bridge_port
        self.package = package
        self.binary = binary
        self.argv = tuple(argv)
        self.task_on_stdin = task_on_stdin
        self.packages = tuple(packages)
        self.commands = dict(commands or {})
        self.env = dict(env)
        self.writable_paths = tuple(writable_paths)
        self.sessions = sessions
        self.files_dir = Path(files_dir)
        self.timeout_s = timeout_s

    @staticmethod
    @override
    def name() -> str:
        return "reef-adapter"

    @override
    def get_version_command(self) -> str | None:
        if self.install_kind == "uv":
            return f'"{CONTAINER_UV}" --version'
        if self.install_kind == "git":
            return f'"{CONTAINER_GIT_AGENT}/venv/bin/{self.binary}" --version'
        return f"{NPM_AGENT_PATH}; {shlex.quote(self.binary)} --version"

    def prebaked_spec(self) -> dict[str, Any]:
        """Return the pre-baked runtime manifest matching this agent's pinned configuration."""
        return prebaked_manifest(
            self.install_kind,
            package=self.package,
            version=str(self._version),
            binary=self.binary,
            repository=self.repository,
            ref=self.ref,
            packages=self.packages,
            commands=self.commands,
            extras=self.extras,
            overrides=self.overrides,
        )

    async def has_prebaked_runtime(self, environment: BaseEnvironment) -> bool:
        """Return True when the container already holds this agent's exact pre-baked runtime and binary."""
        marker = shlex.quote(PREBAKED_MANIFEST_FILE)
        if self.install_kind == "uv":
            check = f'[ -x "{CONTAINER_UV}" ] && cat {marker}'
        elif self.install_kind == "git":
            check = (
                f'[ -x "{CONTAINER_GIT_AGENT}/venv/bin/{self.binary}" ] && '
                f'[ -x "{CONTAINER_PYTHON}/bin/python3" ] && cat {marker}'
            )
        else:
            check = f"{NPM_AGENT_PATH} && command -v {shlex.quote(self.binary)} >/dev/null && cat {marker}"
        result = await environment.exec(command=check)
        if result.return_code != 0:
            return False
        output = (result.stdout or "").strip()
        if not output:
            return False
        try:
            found = json.loads(output)
        except json.JSONDecodeError:
            return False
        return isinstance(found, dict) and found == self.prebaked_spec()

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        if self.install_kind == "uv":
            await self.install_uv(environment, str(self._version))
        elif self.install_kind == "git":
            await self.install_git_agent(environment)
        else:
            await self.install_npm_agent(environment)

    async def install_git_agent(self, environment: BaseEnvironment) -> None:
        """Put the git agent and standalone Python under ``CONTAINER_AGENT_ROOT`` from bundles built on the host.

        Reef clones the pinned ref and installs its dependencies on the host for the container's CPU and C library
        (``git_agent_bundle``), and uploads the standalone Python for that platform (``relay_python_archive``), so the
        container needs no git, no download tool, and no name resolution. Skips all work if the container image
        already holds the matching pre-baked runtime manifest.

        With ``shared_agent``, the container only links to the files that the Docker host prepared once.
        """
        if self.shared_agent:
            linked = await environment.exec(command=LINK_GIT_AGENT, user="root")
            if linked.return_code == 0:
                return
        if await self.has_prebaked_runtime(environment):
            return
        musl = (await environment.exec(command=MUSL_CHECK)).return_code == 0
        if musl:
            machine = ((await environment.exec(command="uname -m")).stdout or "").strip()
            pip_platform = python_pip_platform(machine, musl=True)
        else:
            platform = (await environment.exec(command=PLATFORM_COMMAND)).stdout or ""
            machine, glibc = glibc_version(platform)
            pip_platform = python_pip_platform(machine, musl=False, glibc=glibc)
        py_archive, bundle = await asyncio.gather(
            asyncio.to_thread(relay_python_archive, machine, musl, uv_cache_directory()),
            asyncio.to_thread(
                git_agent_bundle,
                self.repository,
                self.ref,
                self.binary,
                pip_platform,
                agent_cache_directory(),
                extras=self.extras,
                overrides=self.overrides,
            ),
        )
        await asyncio.gather(
            environment.upload_file(py_archive, CONTAINER_PYTHON_ARCHIVE),
            environment.upload_file(bundle, CONTAINER_AGENT_ARCHIVE),
        )
        root = shlex.quote(CONTAINER_AGENT_ROOT)
        await self.exec_as_root(
            environment,
            command=(
                f"set -euo pipefail; mkdir -p {root} && rm -rf {CONTAINER_PYTHON} {CONTAINER_GIT_AGENT} && "
                f"tar -xzf {CONTAINER_PYTHON_ARCHIVE} -C {root} && tar -xzf {CONTAINER_AGENT_ARCHIVE} -C {root} && "
                f"rm -f {CONTAINER_PYTHON_ARCHIVE} {CONTAINER_AGENT_ARCHIVE}"
            ),
        )
        await self.exec_as_agent(
            environment,
            command=(
                f'set -euo pipefail; {UV_CERTIFICATES}; "{CONTAINER_GIT_AGENT}/venv/bin/{self.binary}" --version'
            ),
        )

    async def install_npm_agent(self, environment: BaseEnvironment) -> None:
        """Put the npm agent under ``CONTAINER_AGENT_ROOT`` in the container, from a bundle that Reef built on its host.

        npm on the host installed the package for the container's CPU and C library (``agent_bundle``), so the
        container reaches no package registry: a task can break its network. The container unpacks the bundle and
        runs the package's install scripts offline with ``npm rebuild``. A glibc image also gets the Node that Reef
        uploads. The Node builds for musl need libraries that a bare musl image lacks, so a musl image uses the Node
        of its packages.

        With ``shared_agent``, all of this happened once on the Docker host, and the container only links to the result.
        """
        if self.shared_agent:
            linked = await environment.exec(command=LINK_NPM_AGENT, user="root")
            if linked.return_code == 0:
                return
        if await self.has_prebaked_runtime(environment):
            return
        root = shlex.quote(CONTAINER_AGENT_ROOT)
        if (await environment.exec(command=MUSL_CHECK)).return_code == 0:
            libc: ContainerLibc = "musl"
            cpu = node_cpu((await environment.exec(command="uname -m")).stdout or "")
            await self.ensure_system_dependencies(environment, ("nodejs", "npm"))
            unpack_node = f"mkdir -p {root}"
            bundle = await asyncio.to_thread(
                agent_bundle,
                self.package,
                str(self._version),
                cpu,
                libc,
                agent_cache_directory(),
                self.packages,
                self.commands,
            )
            await environment.upload_file(bundle, CONTAINER_AGENT_ARCHIVE)
        else:
            libc = "glibc"
            platform = (await environment.exec(command=PLATFORM_COMMAND)).stdout or ""
            # The container needs no download tool for Node: a task can replace curl, or hold a glibc that is too
            # old for the official build.
            name = node_build_name(platform)
            cpu = node_cpu(platform.splitlines()[0])
            archive, bundle = await asyncio.gather(
                asyncio.to_thread(node_archive, name, node_cache_directory()),
                asyncio.to_thread(
                    agent_bundle,
                    self.package,
                    str(self._version),
                    cpu,
                    libc,
                    agent_cache_directory(),
                    self.packages,
                    self.commands,
                ),
            )
            await asyncio.gather(
                environment.upload_file(archive, CONTAINER_NODE_ARCHIVE),
                environment.upload_file(bundle, CONTAINER_AGENT_ARCHIVE),
            )
            unpack_node = (
                f"mkdir -p {CONTAINER_NODE} && "
                f"tar -xzf {CONTAINER_NODE_ARCHIVE} -C {CONTAINER_NODE} --strip-components=1"
            )
        # Root unpacks under a directory that every user reads; the agent user may have a small home or none.
        await self.exec_as_root(
            environment,
            command=(
                f"set -euo pipefail; {unpack_node} && tar -xzf {CONTAINER_AGENT_ARCHIVE} -C {root} && "
                f"{NPM_AGENT_PATH} && node --version && "
                # Task npm settings such as NPM_CONFIG_IGNORE_SCRIPTS belong to the task alone.
                f'env -i HOME={root} PATH="$PATH" npm rebuild --global --prefix={CONTAINER_NPM_PREFIX} '
                "--ignore-scripts=false --no-audit --no-fund && "
                f"rm -f {CONTAINER_NODE_ARCHIVE} {CONTAINER_AGENT_ARCHIVE}"
            ),
        )
        await self.exec_as_agent(
            environment, command=f"set -euo pipefail; {NPM_AGENT_PATH} && command -v {shlex.quote(self.binary)}"
        )

    async def install_uv(self, environment: BaseEnvironment, version: str) -> None:
        """Put uv ``version`` at ``CONTAINER_UV`` in the container.

        Reef downloads the build of the container's machine on its own host and uploads it, so the container needs
        no download tool. The build is static: it runs on a glibc image and on a musl image.
        """
        if await self.has_prebaked_runtime(environment):
            return
        machine = await environment.exec(command="uname -m")
        name = uv_build_name(version, machine.stdout or "")
        archive = await asyncio.to_thread(uv_archive, name, uv_cache_directory())
        await environment.upload_file(archive, CONTAINER_UV_ARCHIVE)
        await self.exec_as_agent(
            environment,
            command=(
                f'set -euo pipefail; mkdir -p "$HOME/.local/bin" && '
                f'tar -xzf {CONTAINER_UV_ARCHIVE} -C "$HOME/.local/bin" --strip-components=1 && '
                f'"{CONTAINER_UV}" --version'
            ),
        )
        await self.exec_as_root(environment, command=f"rm -f {CONTAINER_UV_ARCHIVE}")

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        directories = [CONTAINER_ROOT, *(f"{CONTAINER_ROOT}/{path}" for path in self.writable_paths)]
        prepare = f"mkdir -p {' '.join(map(shlex.quote, directories))}"
        if self.skills_dir and self.task_skills is not None:
            # The task's skills land before the tree, so the tree's file wins on one path.
            skills = shlex.quote(f"{CONTAINER_ROOT}/{self.task_skills}")
            prepare += f" && mkdir -p {skills} && cp -R {shlex.quote(self.skills_dir)}/. {skills}/"
        await self.exec_as_root(environment, command=prepare)
        await environment.upload_dir(self.files_dir, CONTAINER_ROOT)
        # The agent may run as a user other than root, and it writes its sessions under the root.
        open_files = f"chmod -R a+rwX {CONTAINER_ROOT}"
        stdin = "/dev/null"
        argv = self.argv
        if self.task_on_stdin:
            # Linux refuses an argument over 128 KiB, and the command is one argument of the container's shell.
            with tempfile.TemporaryDirectory(prefix="reef-instruction-") as staging:
                staged = Path(staging) / "instruction.md"
                staged.write_text(instruction, encoding="utf-8")
                await environment.upload_file(staged, CONTAINER_INSTRUCTION)
            open_files += f" && chmod a+r {CONTAINER_INSTRUCTION}"
            stdin, argv = CONTAINER_INSTRUCTION, tuple(token for token in argv if token != "{task}")
        await self.exec_as_root(environment, command=open_files)
        arguments = " ".join(
            shlex.quote(token.replace("{root}", CONTAINER_ROOT).replace("{task}", instruction)) for token in argv
        )
        # The agent resolves from the user's own home before the run environment moves HOME to the root. uv keeps
        # its cache and Pythons there too, so the program's dependencies install once per container.
        if self.install_kind == "git":
            find_agent = f'agent="{CONTAINER_GIT_AGENT}/venv/bin/{self.binary}"'
        elif self.install_kind == "uv":
            find_agent = (
                f'{UV_CERTIFICATES} && agent="{CONTAINER_UV}" && export UV_CACHE_DIR="$HOME/.cache/uv" '
                'UV_PYTHON_INSTALL_DIR="$HOME/.local/share/uv/python"'
            )
        else:
            find_agent = f'{NPM_AGENT_PATH} && agent="$(command -v {shlex.quote(self.binary)})"'
        env = dict(self.env)
        if self.deps:
            if "PATH" in env:
                env["PATH"] = f"{DEP_DIR}:{env['PATH']}"
            else:
                find_agent += f" && {DEP_PATH}"
        assignments = " ".join(shlex.quote(f"{name}={value}") for name, value in env.items())
        command = f'{find_agent} && env {assignments} "$agent" {arguments} <{stdin}'
        try:
            async with self.bridged(environment):
                result = await environment.exec(command=command, timeout_sec=int(self.timeout_s))
        except BaseException as ended:
            # Harbor cancels the run at the task's time limit, so the lines after the command do not run. Collect
            # the run's files anyway, so the verifier still reads only Reef's ATIF files.
            try:
                # The record replaces one that the agent may have left, so the verifier reads that the run did not end.
                write_new_text(
                    self.logs_dir / COMMAND_FILE, json.dumps({"exit_code": None, "stdout": "", "stderr": ""}) + "\n"
                )
                async with asyncio.timeout(FAILED_RUN_COLLECT_SECONDS):
                    await self.collect_run_files(environment)
            except Exception:
                self.logger.warning("the files of the ended agent run were not collected", exc_info=True)
                raise ended from None  # Harbor tells a time limit from a failure by this error.
            raise
        ran = {"exit_code": result.return_code, "stdout": result.stdout or "", "stderr": result.stderr or ""}
        write_new_text(self.logs_dir / COMMAND_FILE, json.dumps(ran) + "\n")
        await self.collect_run_files(environment)

    async def collect_run_files(self, environment: BaseEnvironment) -> None:
        """Bring the agent's session files back, and remove from the container what only Reef may leave there."""
        # Only Reef writes the ATIF files that the verifier reads. Harbor's upload adds files but removes none.
        planted = shlex.quote(str(self.environment_logs_dir)) + "/" + TRAJECTORY_FILES
        instruction = f"{CONTAINER_INSTRUCTION} " if self.task_on_stdin else ""
        sessions = f"{CONTAINER_ROOT}/{self.sessions}"
        # One command removes the files and looks for the sessions: each command in a container costs 0.1 s or more.
        found = await environment.exec(
            command=f"rm -f {instruction}{planted} || exit 1; [ -d {shlex.quote(sessions)} ] || exit {NO_SESSIONS}",
            user="root",
        )
        removed = found.return_code in (0, NO_SESSIONS)
        # A run whose files did not go fails, and its sessions still come back to show what it did.
        if found.return_code == 0 or (not removed and await environment.is_dir(sessions)):
            await self.download_sessions(environment, sessions)
        if not removed:
            raise RuntimeError(f"the files of the agent run were not removed: {found.stderr or found.stdout}")

    async def download_sessions(self, environment: BaseEnvironment, sessions: str) -> None:
        """Replace the session directory of the logs with the container's directory ``sessions``."""
        # The container can write the log directory, so the download goes beside it and takes its place there.
        with tempfile.TemporaryDirectory(prefix=".reef-sessions-", dir=self.logs_dir.parent) as staging:
            downloaded, kept = Path(staging) / SESSIONS_DIR, self.logs_dir / SESSIONS_DIR
            await environment.download_dir(sessions, downloaded)
            if kept.is_dir() and not kept.is_symlink():
                shutil.rmtree(kept)
            else:
                kept.unlink(missing_ok=True)
            if downloaded.is_dir():
                downloaded.rename(kept)

    @override
    async def relay_python(self, environment: BaseEnvironment) -> str:
        """Use the image's Python or installed container Python when possible, else stage a private interpreter."""
        if (await environment.exec(command=RELAY_PYTHON_CHECK)).return_code == 0:
            return "python3 -I"
        if "python3" in (*self.deps, *self.private_deps):
            # The setup uploaded the same build already.
            return f"{runtime_command('python3')} -I"
        container_python = f"{CONTAINER_PYTHON}/bin/python3"
        container_check = (
            f'[ -x "{container_python}" ] && '
            f'"{container_python}" -I -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"'
        )
        if (await environment.exec(command=container_check)).return_code == 0:
            return f'"{container_python}" -I'
        machine = (await environment.exec(command="uname -m")).stdout or ""
        musl = (await environment.exec(command=MUSL_CHECK)).return_code == 0
        archive = await asyncio.to_thread(relay_python_archive, machine.strip(), musl, uv_cache_directory())
        packed = f"{RELAY_DIR}/python.tar.gz"
        await environment.upload_file(archive, packed)
        python = f"{RELAY_DIR}/python/bin/python3 -I"
        await self.exec_as_agent(
            environment,
            command=f"tar -xzf {packed} -C {RELAY_DIR} && rm -f {packed} && {python} --version",
        )
        return python

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        """Write the run's ATIF documents beside the session files, for the task's verifier (RFC #1290).

        Harbor uploads the log directory to the container before the verifier starts. Harbor's context stays as it
        is: Reef reads the session files, not Harbor's token counts. A session that does not convert writes no ATIF,
        and the run goes on.
        """
        for planted in self.logs_dir.glob(TRAJECTORY_FILES):
            planted.unlink()
        try:
            with session_copy(self.logs_dir / SESSIONS_DIR) as sessions:
                documents = self.reader.to_atif(sessions)
        except Exception:
            self.logger.warning("the agent's sessions do not convert to ATIF", exc_info=True)
            return
        names = [TRAJECTORY_FILE, *(f"trajectory.cont-{index}.json" for index in range(1, len(documents)))]
        for index, document in enumerate(documents):
            if index + 1 < len(names):
                document = {**document, "continued_trajectory_ref": names[index + 1]}
            write_new_text(self.logs_dir / names[index], json.dumps(document, ensure_ascii=False))


class TreeAgent(AdapterAgent):
    """An ``AdapterAgent`` that renders one harness tree for its model when Harbor builds it.

    Values: ``adapter`` names the adapter, and ``tree_dir`` is the directory of the tree. ``mcp_servers``, which
    Harbor passes, are the MCP servers of the task: the render writes them into the agent's config
    (``task_mcp_overlays``). ``model``, ``base_url``,
    ``api_key`` and ``api`` are the values of a ``ModelBinding``, with the token limits that ``extra_env``, the
    environment that Harbor gives the agent (``tree_agent``'s ``env``), sets (``ModelBinding.with_env_limits``).
    ``files_dir`` receives the rendered tree. ``bridge`` bridges the container's loopback to ``base_url``, a loopback
    URL of this host, as ``AdapterAgent``'s ``bridge_port``. The other values are ``AdapterAgent``'s.
    Purpose: ``tree_agent`` names this class. The runner fills the placeholders of the binding in the agent's
    configuration, and the tree stays in a directory so that the runner does not fill them in the tree's own text.
    """

    #: Harbor refuses a task with MCP servers for an agent that does not declare ``mcp_servers``. The render writes
    #: them for an adapter with ``task_mcp``; ``task_agent_tools`` names the task for another adapter. No adapter's
    #: agent gets a server's HTTP headers, so ``mcp_http_headers`` stays false.
    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(skills=True, mcp_servers=True)

    def __init__(
        self,
        logs_dir: Path,
        *,
        adapter: str,
        tree_dir: str,
        model: str,
        base_url: str,
        api_key: str,
        api: str,
        files_dir: str,
        bridge: bool = False,
        **kwargs: Any,
    ) -> None:
        descriptor = get_adapter(adapter)
        binding = ModelBinding(base_url, model, api_key, api).with_env_limits(kwargs.get("extra_env") or {})
        servers, private_deps = with_private_runtimes(kwargs.get("mcp_servers") or ())
        files = render_tree(
            HarnessTree.read(Path(tree_dir)),
            descriptor,
            binding.config_overlays(descriptor),
            task_overlays=task_mcp_overlays(descriptor, servers),
        )
        write_rendered(descriptor, files, Path(files_dir), CONTAINER_ROOT)
        if bridge:
            kwargs["bridge_port"] = urllib.parse.urlparse(base_url).port
        super().__init__(logs_dir, files_dir=files_dir, private_deps=private_deps, **kwargs)


def merge_mcp_servers(
    task: Sequence[Mapping[str, Any]], toolsets: Sequence[Sequence[Mapping[str, Any]]]
) -> list[dict[str, Any]]:
    """Combine Harbor MCP server entries in task order, then toolset order, for a copy of a task.

    Each toolset contains at least one entry. Raise ``ValueError`` for invalid server entries, unknown fields,
    unsupported headers and empty or repeated names. The caller must trust the commands as it trusts task code.
    The adapter checks transport support after the caller applies any transport conversions.
    """
    if any(not servers for servers in toolsets):
        raise ValueError("A toolset needs at least one MCP server")
    result: list[dict[str, Any]] = []
    names: set[str] = set()
    for servers in (task, *toolsets):
        for entry in servers:
            if not isinstance(entry, Mapping) or not set(entry) <= MCPServerConfig.model_fields.keys():
                raise ValueError("Expected a Harbor MCP server entry")
            try:
                server = MCPServerConfig.model_validate(entry)
            except ValueError:
                raise ValueError("Invalid MCP server configuration") from None
            if server.headers:
                raise ValueError("Harness adapters do not support MCP headers")
            if not server.name.strip() or server.name in names:
                raise ValueError(f"Empty or duplicate MCP server name: {server.name!r}")
            names.add(server.name)
            result.append(server.model_dump(exclude_none=True, exclude={"headers"}))
    return result


def with_private_runtimes(servers: Sequence[MCPServerConfig]) -> tuple[list[MCPServerConfig], tuple[str, ...]]:
    """``servers`` with each stdio command that names a runtime of ``DEP_RUNTIMES`` replaced by its launcher, and the
    names of those runtimes.

    A task's image can lack ``python3``, and an agent drops a server that does not start without failing its run. The
    launcher prefers the image's own runtime.
    """
    started = [
        (
            server.model_copy(update={"command": f"{PRIVATE_DEP_DIR}/{server.command}"})
            if server.transport == "stdio" and server.command in DEP_RUNTIMES
            else server
        )
        for server in servers
    ]
    names = (server.command for server in servers if server.transport == "stdio" and server.command in DEP_RUNTIMES)
    return started, tuple(dict.fromkeys(names))


def task_mcp_overlays(
    descriptor: AdapterDescriptor, servers: Sequence[MCPServerConfig]
) -> tuple[tuple[str, dict[str, Any]], ...]:
    """The ``(config target, data)`` pair that gives ``descriptor``'s agent the MCP ``servers`` of a task, as
    ``render_tree``'s ``task_overlays``, or nothing without servers.

    ``ValueError`` when the adapter declares no ``run.task.mcp``, or no entry for the transport of a server.
    """
    if not servers:
        return ()
    mcp = descriptor.task_mcp
    if mcp is None:
        raise ValueError(f"adapter {descriptor.name!r} does not give its agent the MCP servers of a task")
    entries: dict[str, Any] = {}
    for server in servers:
        if server.transport not in mcp.entries:
            raise ValueError(
                f"adapter {descriptor.name!r} cannot use the {server.transport} MCP server {server.name!r}"
            )
        entries[server.name] = mcp.entry(
            server.transport, command=server.command or "", args=server.args, url=server.url or ""
        )
    return ((mcp.target, {mcp.key: entries}),)


__all__ = [
    "CONTAINER_ROOT",
    "PREBAKED_MANIFEST_FILE",
    "AdapterAgent",
    "TreeAgent",
    "can_run_in_task_container",
    "merge_mcp_servers",
    "prebaked_manifest",
    "task_mcp_overlays",
    "with_private_runtimes",
]
