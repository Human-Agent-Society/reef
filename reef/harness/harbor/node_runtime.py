"""The Node.js that Reef gives an npm agent in a glibc task container, and the Node of the Reef host.

Reef downloads one Node build on its own host, checks it, and uploads it into
the container. The container then needs no download tool and no package
manager for Node: a task can replace ``curl`` or hold an old glibc, and the
agent still runs. A musl image takes the Node of its own packages
(``reef.harness.harbor.agent``).

The host's own build runs npm on the host, which installs an agent for a
container's platform (``reef.harness.harbor.agent_bundle``).
"""

from __future__ import annotations

import gzip
import hashlib
import lzma
import os
import platform
import re
import shutil
import tarfile
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from reef.protocol.base import ReefError

#: The Node release that every build below is of.
NODE_VERSION = "v24.24.0"
#: The oldest glibc that the official Node builds of ``NODE_VERSION`` run on.
OFFICIAL_GLIBC = (2, 28)
#: The oldest glibc that the build for old x64 systems runs on.
OLD_GLIBC = (2, 17)
#: The shell command that prints a container's machine and, on its last line, its glibc version.
PLATFORM_COMMAND = "uname -m; getconf GNU_LIBC_VERSION 2>/dev/null || ldd --version 2>&1 | head -n 1"
#: The shell test that passes on a musl image, such as Alpine, as Harbor's own npm agents test it. musl's ldd
#: prints its version and exits 1, so its exit code is dropped: with pipefail it would fail the pipe.
MUSL_CHECK = "{ ldd --version 2>&1 || true; } | grep -qi musl || [ -f /etc/alpine-release ]"
#: How long one read of the download may wait.
DOWNLOAD_TIMEOUT_SECONDS = 120.0


class NodeRuntimeError(ReefError):
    """No Node build fits the container, or the build cannot be downloaded or fails its checksum."""


@dataclass(frozen=True)
class NodeBuild:
    """One published build of Node ``NODE_VERSION`` for Linux.

    Values: ``url`` is the address of its ``.tar.xz`` archive, and ``sha256`` is the SHA-256 of that archive as
    the publisher's ``SHASUMS256.txt`` gives it, in lowercase hexadecimal.
    Purpose: ``NODE_BUILDS`` holds the builds; ``node_archive`` downloads and checks one.
    """

    url: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.url.endswith(".tar.xz"):
            raise ValueError(f"a Node build is a .tar.xz archive, not {self.url!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be 64 lowercase hexadecimal digits")


#: The builds by name. ``x64`` and ``arm64`` are nodejs.org's own for Linux. ``x64-glibc-217`` is the Node project's
#: unofficial build for x64 Linux systems with a glibc from 2.17, which the official x64 build does not run on.
#: ``darwin-arm64`` and ``darwin-x64`` are nodejs.org's own for a Reef host on macOS; no container gets them.
NODE_BUILDS = {
    "darwin-arm64": NodeBuild(
        f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-darwin-arm64.tar.xz",
        "b44dda7ea8b483f634fc68905757ce3f75f20a52467d748a12dfc364eb605960",
    ),
    "darwin-x64": NodeBuild(
        f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-darwin-x64.tar.xz",
        "9f749d88dc6e897408052afabe47634f9543b3f79a1e019324cbc8adba4c4862",
    ),
    "x64": NodeBuild(
        f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-linux-x64.tar.xz",
        "e18f625c59096773a08eabc889e41a9b44a265478ca3ad36441b66f8216dde17",
    ),
    "arm64": NodeBuild(
        f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-linux-arm64.tar.xz",
        "1d72b6c0f94bed300f455af7a57c373b1b899cf6768c51176b336a200db5de31",
    ),
    "x64-glibc-217": NodeBuild(
        f"https://unofficial-builds.nodejs.org/download/release/{NODE_VERSION}/"
        f"node-{NODE_VERSION}-linux-x64-glibc-217.tar.xz",
        "49e08a93c946511a92b25ee77e35b7856089c5c8c654c01f69a59b8b273e4855",
    ),
}
#: The names of ``uname -m`` by the architecture of a build.
MACHINES = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
#: One download at a time: the rollouts of an evaluation start together and ask for the same build.
download_lock = threading.Lock()


def node_build_name(platform: str) -> str:
    """The name in ``NODE_BUILDS`` of the build for a container whose ``PLATFORM_COMMAND`` printed ``platform``.

    The official build of the machine for a glibc from ``OFFICIAL_GLIBC``; ``x64-glibc-217`` for an x64 machine
    with a glibc from ``OLD_GLIBC``. ``NodeRuntimeError`` for another machine, an older glibc, or an output with no
    glibc version.
    """
    lines = [line.strip() for line in platform.splitlines() if line.strip()]
    version = re.search(r"(\d+)\.(\d+)\s*$", lines[-1]) if len(lines) >= 2 else None
    architecture = MACHINES.get(lines[0]) if lines else None
    if version is None or architecture is None:
        raise NodeRuntimeError(f"Reef has no Node build for a container that reports {platform.strip()!r}")
    glibc = (int(version.group(1)), int(version.group(2)))
    if glibc >= OFFICIAL_GLIBC:
        return architecture
    if architecture == "x64" and glibc >= OLD_GLIBC:
        return "x64-glibc-217"
    raise NodeRuntimeError(f"Reef has no Node build for {architecture} with glibc {glibc[0]}.{glibc[1]}")


def node_cpu(machine: str) -> str:
    """npm's name, ``x64`` or ``arm64``, of the machine that ``uname -m`` names as ``machine``. ``NodeRuntimeError``
    for another machine."""
    cpu = MACHINES.get(machine.strip())
    if cpu is None:
        raise NodeRuntimeError(f"Reef has no Node build for a machine that reports {machine.strip()!r}")
    return cpu


def host_node(cache: Path) -> Path:
    """The directory in ``cache`` with the Node of this host, unpacked on the first call: ``bin/node`` and
    ``lib/node_modules/npm``. The official build of the host's system and machine. ``NodeRuntimeError`` for a
    system other than Linux and macOS, another machine, or a download that fails."""
    cpu = node_cpu(platform.machine())
    system = platform.system()
    if system not in ("Linux", "Darwin"):
        raise NodeRuntimeError(f"Reef has no Node build for a {system} host")
    name = cpu if system == "Linux" else f"darwin-{cpu}"
    archive = node_archive(name, cache)
    directory = cache / f"host-{NODE_VERSION}-{name}"
    with download_lock:
        if not directory.is_dir():
            with tempfile.TemporaryDirectory(prefix="node-host-", dir=cache) as work:
                with tarfile.open(archive, "r:gz") as tar:
                    tar.extractall(work, filter="tar")
                (unpacked,) = Path(work).iterdir()
                unpacked.replace(directory)
    return directory


def node_cache_directory() -> Path:
    """The directory on this host that keeps the downloaded builds: ``reef/node`` under the user's cache."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "reef" / "node"


def node_archive(name: str, cache: Path) -> Path:
    """The ``.tar.gz`` archive of the build ``name`` in ``cache``, downloaded on the first call.

    The archive holds the files of the published ``.tar.xz``, whose SHA-256 is the build's. It is gzip because a
    task image has gzip more often than xz. ``NodeRuntimeError`` when the download fails or the checksum differs;
    no archive is kept then.
    """
    build = NODE_BUILDS[name]
    system = "" if name.startswith("darwin-") else "linux-"
    archive = cache / f"node-{NODE_VERSION}-{system}{name}.tar.gz"
    with download_lock:
        if archive.is_file():
            return archive
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="node-download-", dir=cache) as work:
            published, repacked = Path(work) / "node.tar.xz", Path(work) / "node.tar.gz"
            digest = hashlib.sha256()
            try:
                with (
                    urllib.request.urlopen(build.url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response,
                    published.open("wb") as file,
                ):
                    while chunk := response.read(1 << 20):
                        digest.update(chunk)
                        file.write(chunk)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise NodeRuntimeError(f"cannot download {build.url}: {exc}") from exc
            if digest.hexdigest() != build.sha256:
                raise NodeRuntimeError(f"{build.url} does not have the SHA-256 {build.sha256}")
            with lzma.open(published) as source, gzip.open(repacked, "wb", compresslevel=3) as target:
                shutil.copyfileobj(source, target, 1 << 20)
            repacked.replace(archive)
    return archive


__all__ = [
    "NODE_BUILDS",
    "NODE_VERSION",
    "PLATFORM_COMMAND",
    "NodeBuild",
    "NodeRuntimeError",
    "host_node",
    "node_archive",
    "node_build_name",
    "node_cache_directory",
    "node_cpu",
]
