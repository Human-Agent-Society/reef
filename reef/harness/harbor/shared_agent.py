"""One prepared copy of an npm or git agent on a Docker host, mounted read-only into the container of each trial.

The files of an installed agent are the same in every trial. ``shared_agent_image`` prepares them once per Docker host
as an image that holds only the agent and its Node or Python, and Docker mounts that image into each container: no
trial uploads, unpacks, rebuilds or removes them. An npm package's install scripts run, and a git agent's Python files
are compiled, in the build of the image, without a network and apart from every task, so no task can change what
another task's agent runs.

A trial without the mount installs the agent from the host's archives instead (``reef.harness.harbor.agent``): on a
Docker too old for image mounts, when the build fails, and in a container that cannot run the prepared Node or Python,
such as a musl image.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

from reef.core.errors import ReefError
from reef.harness.harbor.agent_bundle import (
    BUNDLE_PREFIX,
    CONTAINER_AGENT_ROOT,
    GIT_BUNDLE_PREFIX,
    AgentBundleError,
    agent_bundle,
    agent_cache_directory,
    git_agent_bundle,
)
from reef.harness.harbor.node_runtime import NodeRuntimeError, node_archive, node_cache_directory
from reef.harness.harbor.uv_runtime import (
    UvRuntimeError,
    python_pip_platform,
    relay_python_archive,
    uv_cache_directory,
)

logger = logging.getLogger(__name__)

#: Where a trial's container gets the prepared files: ``node`` and ``npm``, or ``python`` and ``git``, the directories
#: that an install makes under ``CONTAINER_AGENT_ROOT``.
SHARED_AGENT_MOUNT = f"{CONTAINER_AGENT_ROOT}/shared"
#: The image in which the install scripts run. Its digest covers amd64 and arm64.
BUILD_IMAGE = "debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c"
#: The first versions that mount an image: Docker Engine 28 (API 1.48) and Docker Compose 2.35.
IMAGE_MOUNT_API = (1, 48)
IMAGE_MOUNT_COMPOSE = (2, 35)
#: npm's and Node's name of the processor of a Docker daemon.
DAEMON_CPUS = {"amd64": "x64", "arm64": "arm64"}
#: The Linux name of the same processors.
DAEMON_MACHINES = {"x64": "x86_64", "arm64": "aarch64"}
#: How long one query of the Docker daemon, and one build of an image, may take.
QUERY_TIMEOUT_SECONDS = 60.0
BUILD_TIMEOUT_SECONDS = 900.0
#: After a failed build, trials install the agent themselves for this long before one tries the build again.
FAILED_BUILD_PAUSE_SECONDS = 600.0
#: npm finds its global prefix from the real path of Node, which is in the read-only mount. npm's own configuration
#: names the writable directory instead, so an agent's ``npm install --global`` works as with an installed Node.
NPM_DOCKERFILE = f"""\
FROM {BUILD_IMAGE} AS build
ADD node.tar.gz /node/
ADD agent.tar.gz {CONTAINER_AGENT_ROOT}/
RUN --network=none set -eu; mv /node/* {CONTAINER_AGENT_ROOT}/node; \\
  echo prefix={CONTAINER_AGENT_ROOT}/node > {CONTAINER_AGENT_ROOT}/node/lib/node_modules/npm/npmrc; \\
  env -i HOME={CONTAINER_AGENT_ROOT} PATH={CONTAINER_AGENT_ROOT}/{BUNDLE_PREFIX}/bin:{CONTAINER_AGENT_ROOT}/node/bin:$PATH \\
  npm rebuild --global --prefix={CONTAINER_AGENT_ROOT}/{BUNDLE_PREFIX} --ignore-scripts=false --no-audit --no-fund
FROM scratch
COPY --from=build {CONTAINER_AGENT_ROOT}/ /
"""
#: The oldest glibc whose containers use a prepared git agent: its Python wheels are of this platform, so they run with
#: every later glibc too. A container with an older one installs the agent itself.
SHARED_GLIBC = (2, 28)
#: Without the compiled files, every trial compiles the modules that the agent imports. They hold no time of their
#: source, which is in the same read-only image.
GIT_DOCKERFILE = f"""\
FROM {BUILD_IMAGE} AS build
ADD python.tar.gz {CONTAINER_AGENT_ROOT}/
ADD agent.tar.gz {CONTAINER_AGENT_ROOT}/
RUN --network=none cd {CONTAINER_AGENT_ROOT}; \\
  python/bin/python3 -m compileall -q -j 0 --invalidation-mode unchecked-hash python {GIT_BUNDLE_PREFIX} > /dev/null || true
FROM scratch
COPY --from=build {CONTAINER_AGENT_ROOT}/ /
"""
#: The root command that puts the prepared npm agent at the paths of an installed one. Node runs first: in a container that
#: cannot run it, or that already holds an agent, the command fails and has changed nothing. The directories that
#: ``npm install --global`` and ``corepack enable`` write to are the container's own.
LINK_NPM_AGENT = (
    f"set -eu; umask 022; shared={SHARED_AGENT_MOUNT}; cd {CONTAINER_AGENT_ROOT}; "
    f"[ ! -e node ] && [ ! -e {BUNDLE_PREFIX} ] && $shared/node/bin/node --version && "
    "mkdir -p node/bin node/lib/node_modules && "
    "ln -s $shared/node/bin/* node/bin/ && ln -s $shared/node/lib/node_modules/* node/lib/node_modules/ && "
    f"ln -s $shared/node/include $shared/node/share node/ && ln -s $shared/{BUNDLE_PREFIX} {BUNDLE_PREFIX}"
)
#: The same for a prepared git agent. Its Python names the container's glibc, and does not run in a musl container.
LINK_GIT_AGENT = (
    f"set -eu; umask 022; shared={SHARED_AGENT_MOUNT}; cd {CONTAINER_AGENT_ROOT}; "
    f"[ ! -e python ] && [ ! -e {GIT_BUNDLE_PREFIX} ] && "
    "$shared/python/bin/python3 -c 'import os, sys; "
    'glibc = os.confstr("CS_GNU_LIBC_VERSION").split()[1].split("."); '
    f"sys.exit(tuple(map(int, glibc[:2])) < {SHARED_GLIBC})' && "
    f"ln -s $shared/python python && ln -s $shared/{GIT_BUNDLE_PREFIX} {GIT_BUNDLE_PREFIX}"
)


class DockerCommandError(ReefError):
    """A ``docker`` command that prepares a shared agent failed, or gave an answer that Reef cannot read."""


def docker(*arguments: str, timeout: float = QUERY_TIMEOUT_SECONDS) -> str:
    """The output of one ``docker`` command, with the daemon that Harbor's own commands use."""
    try:
        return subprocess.run(
            ["docker", *arguments], check=True, capture_output=True, text=True, timeout=timeout
        ).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise DockerCommandError(f"docker {arguments[0]} failed: {error.stderr.strip()[-500:]}") from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DockerCommandError(f"docker {arguments[0]} failed: {error}") from error


def version_pair(text: str) -> tuple[int, int]:
    """The first two numbers of a version such as ``v2.35.0`` or ``1.48``."""
    try:
        major, minor = text.strip().lstrip("v").split(".")[:2]
        return int(major), int(minor)
    except ValueError as error:
        raise DockerCommandError(f"no version: {text!r}") from error


class SharedAgent(ABC):
    """An agent that one image can hold for all trials of a Docker host. Equal values name the same image."""

    dockerfile: ClassVar[str]

    @property
    @abstractmethod
    def label(self) -> str:
        """The agent and its version, for a person who lists the images."""

    @abstractmethod
    def archives(self, cpu: str) -> dict[str, Path]:
        """The archives that ``dockerfile`` adds, by the name it uses, for a daemon of ``cpu``."""


@dataclass(frozen=True)
class NpmAgent(SharedAgent):
    """What the npm install of an adapter's agent names: the arguments of ``agent_bundle`` without the platform."""

    package: str
    version: str
    packages: tuple[str, ...] = ()
    commands: tuple[tuple[str, str], ...] = ()

    @classmethod
    def of(
        cls, package: str, version: str, packages: Sequence[str] = (), commands: Mapping[str, str] | None = None
    ) -> NpmAgent:
        return cls(package, version, tuple(packages), tuple(sorted((commands or {}).items())))

    dockerfile = NPM_DOCKERFILE

    @property
    @override
    def label(self) -> str:
        return f"{self.package}@{self.version}"

    @override
    def archives(self, cpu: str) -> dict[str, Path]:
        bundle = agent_bundle(
            self.package, self.version, cpu, "glibc", agent_cache_directory(), self.packages, dict(self.commands)
        )
        return {"node.tar.gz": node_archive(cpu, node_cache_directory()), "agent.tar.gz": bundle}


@dataclass(frozen=True)
class GitAgent(SharedAgent):
    """What the git install of an adapter's agent names: the arguments of ``git_agent_bundle`` without the platform."""

    repository: str
    ref: str
    binary: str
    extras: tuple[str, ...] = ()
    overrides: tuple[str, ...] = ()

    dockerfile = GIT_DOCKERFILE

    @property
    @override
    def label(self) -> str:
        return f"{self.repository}@{self.ref}"

    @override
    def archives(self, cpu: str) -> dict[str, Path]:
        machine = DAEMON_MACHINES[cpu]
        bundle = git_agent_bundle(
            self.repository,
            self.ref,
            self.binary,
            python_pip_platform(machine, musl=False, glibc=SHARED_GLIBC),
            agent_cache_directory(),
            extras=self.extras,
            overrides=self.overrides,
        )
        return {"python.tar.gz": relay_python_archive(machine, False, uv_cache_directory()), "agent.tar.gz": bundle}


class SharedAgents:
    """The prepared agents of the Docker daemon that this process uses.

    Purpose: ``shared_agents`` is the one value of a process. Trials on several threads ask it for the same agent at
    once; one of them builds the image, and the others wait for it. Processes share the images through the daemon.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.build_locks: dict[SharedAgent, threading.Lock] = {}
        self.cpu: str | None = None
        self.retry_at: dict[SharedAgent, float] = {}

    def image(self, agent: SharedAgent) -> str | None:
        """The ID of the image that holds ``agent``, built on the first call, or None when a trial has to install the
        agent itself. The ID names the exact content, and Docker never pulls it from a registry."""
        with self.lock:
            build_lock = self.build_locks.setdefault(agent, threading.Lock())
        with build_lock:
            if time.monotonic() < self.retry_at.get(agent, 0.0):
                return None
            try:
                return self.prepared_image(agent)
            except (DockerCommandError, AgentBundleError, NodeRuntimeError, UvRuntimeError, OSError) as error:
                self.retry_at[agent] = time.monotonic() + FAILED_BUILD_PAUSE_SECONDS
                logger.warning(
                    "each trial installs %s itself, because Reef cannot prepare it once for this Docker host: %s",
                    agent.label,
                    error,
                )
                return None

    def prepared_image(self, agent: SharedAgent) -> str:
        archives = agent.archives(self.daemon_cpu())
        # Two package names can give one archive name, in the caches of two hosts that share a daemon.
        content = "\0".join((agent.dockerfile, *(archive.name for archive in archives.values()), agent.label))
        tag = f"reef-shared-agent:{hashlib.sha256(content.encode()).hexdigest()[:24]}"
        # An operator can remove the image between two trials, so each trial asks for it.
        if found := docker("image", "ls", "--quiet", "--no-trunc", tag):
            return found.splitlines()[0]
        with tempfile.TemporaryDirectory(prefix="shared-agent-", dir=archives["agent.tar.gz"].parent) as context:
            for name, archive in archives.items():
                link_or_copy(archive, Path(context) / name)
            (Path(context) / "Dockerfile").write_text(agent.dockerfile, encoding="utf-8")
            docker(
                "build",
                "--quiet",
                f"--label=reef.agent={agent.label}",
                f"--output=type=image,name={tag},compression=uncompressed",
                context,
                timeout=BUILD_TIMEOUT_SECONDS,
            )
        built = docker("image", "ls", "--quiet", "--no-trunc", tag)
        if not built:
            raise DockerCommandError(f"docker built no image {tag}")
        return built.splitlines()[0]

    def daemon_cpu(self) -> str:
        """The processor of the daemon, once it is known that Docker can mount an image."""
        if self.cpu is None:
            system, processor, api = docker(
                "version", "--format", "{{.Server.Os}} {{.Server.Arch}} {{.Server.APIVersion}}"
            ).split()
            compose = docker("compose", "version", "--short")
            if system != "linux" or processor not in DAEMON_CPUS:
                raise DockerCommandError(f"no agent runs on a {system} {processor} daemon")
            if version_pair(api) < IMAGE_MOUNT_API or version_pair(compose) < IMAGE_MOUNT_COMPOSE:
                raise DockerCommandError(
                    f"Docker API {api} with Compose {compose} cannot mount an image; it needs Engine 28 and Compose 2.35"
                )
            self.cpu = DAEMON_CPUS[processor]
        return self.cpu


def link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


#: The prepared agents of this process.
shared_agents = SharedAgents()


__all__ = [
    "LINK_GIT_AGENT",
    "LINK_NPM_AGENT",
    "SHARED_AGENT_MOUNT",
    "GitAgent",
    "NpmAgent",
    "SharedAgent",
    "SharedAgents",
    "shared_agents",
]
