"""Checked Linux archives for uv agents, git agents, and the model relay, plus the host's own uv.

The host fetches the same standalone CPython distribution that uv uses, so a task container with no Python or no
network access can still start the relay or run a host-built git agent. The host's own uv build installs a git agent
for a container's Linux platform (``reef.harness.harbor.agent_bundle``).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import re
import tarfile
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from reef.protocol.base import ReefError

#: The uv release that every build below is of. The python adapter's ``install.version`` is this release.
UV_VERSION = "0.13.4"
#: How long one read of the download may wait.
DOWNLOAD_TIMEOUT_SECONDS = 120.0
#: The oldest glibc that the standalone Linux glibc Python builds and ``manylinux_2_17`` wheels run on.
MINIMUM_GLIBC = (2, 17)
#: The ``manylinux_2_<minor>`` targets that ``uv pip install --python-platform`` accepts, in ascending order.
MANYLINUX_MINORS = (17, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40)


class UvRuntimeError(ReefError):
    """A uv or Python build is unsupported, unavailable or fails verification."""


@dataclass(frozen=True)
class UvBuild:
    """One published build of uv ``UV_VERSION``.

    Values: a value belongs to the type if and only if ``url`` ends with ``.tar.gz`` and names an archive holding
    ``uv`` and ``uvx`` in one top-level directory, and ``sha256`` is its 64-character lowercase hexadecimal SHA-256
    digest as published in Astral's ``.sha256`` file.
    Purpose: ``UV_BUILDS`` holds the builds; ``uv_archive`` downloads and checks one, and ``host_uv`` unpacks the
    build of this host.
    """

    url: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.url.endswith(".tar.gz"):
            raise ValueError(f"a uv build is a .tar.gz archive, not {self.url!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be 64 lowercase hexadecimal digits")


RELEASE = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}"
#: Astral's published builds by name. ``x86_64`` and ``aarch64`` are static Linux (musl) builds; ``darwin-arm64`` and
#: ``darwin-x64`` are for a Reef host on macOS, and no container gets them.
UV_BUILDS = {
    "darwin-arm64": UvBuild(
        f"{RELEASE}/uv-aarch64-apple-darwin.tar.gz",
        "e0b1d4743ce64c55d9f0f4a444afa6b81125680070ee04e853fcd0f6c1ebf8f1",
    ),
    "darwin-x64": UvBuild(
        f"{RELEASE}/uv-x86_64-apple-darwin.tar.gz",
        "7be2dcd316122f4b3e5a0a7889f6248266c14425374e105ff7dc9779184603a6",
    ),
    "x86_64": UvBuild(
        f"{RELEASE}/uv-x86_64-unknown-linux-musl.tar.gz",
        "28d4385f9f9d1d1c7654d85b3855e0e2615b2f6cc13136a2edff858bbdc16ff1",
    ),
    "aarch64": UvBuild(
        f"{RELEASE}/uv-aarch64-unknown-linux-musl.tar.gz",
        "253a17cadcb659ae77a0fe3b9a2f1c14297528d480c421899e61e64d64f24e8f",
    ),
}
#: The architecture of a build by the name that ``uname -m`` prints.
MACHINES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
#: One lock per pinned digest. A Python download must not delay a different runtime.
download_locks: dict[str, threading.Lock] = {}


def uv_build_name(version: str, machine: str) -> str:
    """The name in ``UV_BUILDS`` of the build of uv ``version`` for a container whose ``uname -m`` printed
    ``machine``. ``UvRuntimeError`` for a version other than ``UV_VERSION`` or for another machine."""
    if version != UV_VERSION:
        raise UvRuntimeError(f"Reef has the checksums of uv {UV_VERSION}, not of uv {version}")
    name = MACHINES.get(machine.strip())
    if name is None:
        raise UvRuntimeError(f"Reef has no uv build for a container that reports {machine.strip()!r}")
    return name


def host_uv(cache: Path) -> Path:
    """The ``uv`` executable of this host in ``cache``, unpacked on the first call.

    Uses the build of ``UV_VERSION`` for this host's operating system and architecture. ``UvRuntimeError`` for a system
    other than Linux and macOS, another machine, or a download that fails.
    """
    arch = MACHINES.get(platform.machine().strip())
    if arch is None:
        raise UvRuntimeError(f"Reef has no uv build for a host that reports {platform.machine().strip()!r}")
    system = platform.system()
    if system == "Linux":
        name = arch
    elif system == "Darwin":
        name = "darwin-arm64" if arch == "aarch64" else "darwin-x64"
    else:
        raise UvRuntimeError(f"Reef has no uv build for a {system} host")
    archive = uv_archive(name, cache)
    directory = cache / f"host-{UV_VERSION}-{name}"
    with download_locks.setdefault(f"host-{UV_VERSION}-{name}", threading.Lock()):
        if not directory.is_dir():
            unpack_archive(archive, directory)
    return directory / "uv"


def unpack_archive(archive: Path, directory: Path) -> None:
    """Make ``directory`` the one top directory of the ``.tar.gz`` ``archive``, whose checksum the caller verified.

    Another process can do the same at once. A rename makes the directory whole, so the first one stays, and it holds
    the same files.
    """
    with tempfile.TemporaryDirectory(prefix=f"{directory.name}-", dir=directory.parent) as work:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(work, filter="tar")
        (unpacked,) = Path(work).iterdir()
        try:
            unpacked.replace(directory)
        except OSError:
            if not directory.is_dir():
                raise


def uv_cache_directory() -> Path:
    """The directory on this host that keeps the downloaded builds: ``reef/uv`` under the user's cache."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "reef" / "uv"


def uv_archive(name: str, cache: Path) -> Path:
    """The published ``.tar.gz`` archive of the build ``name`` in ``cache``, downloaded on the first call.

    ``UvRuntimeError`` when the download fails or the checksum differs; no archive is kept then.
    """
    build = UV_BUILDS[name]
    system = "" if name.startswith("darwin-") else "linux-"
    return checked_archive(build.url, build.sha256, cache / f"uv-{UV_VERSION}-{system}{name}.tar.gz")


#: SHA-256 digests of Astral's CPython install_only_stripped release assets, by Linux architecture and libc.
PYTHON_RELEASE = "20261124"
PYTHON_VERSION = "3.12.16"
PYTHON_MINOR = "3.12"
PYTHON_DIGESTS = {
    ("x86_64", "gnu"): "7e1adaea26c959d13aa1120be1ae62a1ea1bb52adcb382679fffe9217e22adff",
    ("x86_64", "musl"): "da7afb8381ddd5c4356c9c09cd54fe2f79f868c181f04df94264e7965f472db7",
    ("aarch64", "gnu"): "518e24b37e356775d82d5609cd9d48e27e211381a39ae416381ba696bf76c25c",
    ("aarch64", "musl"): "58c596296e8d5a60474e04ff2d9ae601d706860cde2e5a92f065c57d2ce90b2b",
}


def glibc_version(platform_output: str) -> tuple[str, tuple[int, int]]:
    """The ``(arch, (major, minor))`` of a glibc container whose ``PLATFORM_COMMAND`` printed ``platform_output``.
    ``UvRuntimeError`` for another machine or an output with no glibc version."""
    lines = [line.strip() for line in platform_output.splitlines() if line.strip()]
    match = re.search(r"(\d+)\.(\d+)\s*$", lines[-1]) if len(lines) >= 2 else None
    arch = MACHINES.get(lines[0]) if lines else None
    if match is None or arch is None:
        raise UvRuntimeError(f"Reef has no Python build for a container that reports {platform_output.strip()!r}")
    return arch, (int(match.group(1)), int(match.group(2)))


def python_pip_platform(machine: str, *, musl: bool, glibc: tuple[int, int] | None = None) -> str:
    """The ``uv pip install --python-platform`` target triple for Linux ``machine``.

    For ``musl``, returns ``<arch>-unknown-linux-musl``. For glibc, selects the newest ``manylinux_2_<minor>`` in
    ``MANYLINUX_MINORS`` that does not exceed ``glibc``, so every selected wheel runs on the container's libc.
    ``UvRuntimeError`` when ``machine`` is unsupported or ``glibc`` is older than ``MINIMUM_GLIBC``.
    """
    arch = MACHINES.get(machine.strip())
    if arch is None:
        raise UvRuntimeError(f"Reef has no Python wheel platform for a container that reports {machine.strip()!r}")
    if musl:
        return f"{arch}-unknown-linux-musl"
    if glibc is None or glibc < MINIMUM_GLIBC:
        label = "unknown" if glibc is None else f"{glibc[0]}.{glibc[1]}"
        raise UvRuntimeError(f"Reef has no Python wheel platform for {arch} with glibc {label}")
    if glibc[0] > 2:
        minor = MANYLINUX_MINORS[-1]
    else:
        minor = max(candidate for candidate in MANYLINUX_MINORS if candidate <= glibc[1])
    return f"{arch}-manylinux_2_{minor}"


def relay_python_archive(machine: str, musl: bool, cache: Path) -> Path:
    """Return the checked, relocatable CPython archive for the task's machine and C library."""
    cpu = MACHINES.get(machine)
    if cpu is None:
        raise UvRuntimeError(f"Reef has no relay Python for a container that reports {machine!r}")
    libc = "musl" if musl else "gnu"
    name = f"cpython-{PYTHON_VERSION}+{PYTHON_RELEASE}-{cpu}-unknown-linux-{libc}-install_only_stripped.tar.gz"
    url = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PYTHON_RELEASE}/{name}"
    return checked_archive(url, PYTHON_DIGESTS[cpu, libc], cache / name)


def checked_archive(url: str, sha256: str, archive: Path) -> Path:
    """Download once on the host and publish only a complete archive with the pinned digest."""
    with download_locks.setdefault(sha256, threading.Lock()):
        # Other processes share the cache. Replace a damaged entry only after verifying its replacement.
        with contextlib.suppress(FileNotFoundError), archive.open("rb") as cached:
            if hashlib.file_digest(cached, "sha256").hexdigest() == sha256:
                return archive
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="runtime-download-", dir=archive.parent) as work:
            published = Path(work) / archive.name
            digest = hashlib.sha256()
            try:
                with (
                    urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response,
                    published.open("wb") as file,
                ):
                    while chunk := response.read(1 << 20):
                        digest.update(chunk)
                        file.write(chunk)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise UvRuntimeError(f"cannot download {url}: {exc}") from exc
            if digest.hexdigest() != sha256:
                raise UvRuntimeError(f"{url} does not have the SHA-256 {sha256}")
            published.replace(archive)
    return archive


__all__ = [
    "MANYLINUX_MINORS",
    "MINIMUM_GLIBC",
    "PYTHON_MINOR",
    "PYTHON_VERSION",
    "UV_BUILDS",
    "UV_VERSION",
    "UvBuild",
    "UvRuntimeError",
    "glibc_version",
    "host_uv",
    "python_pip_platform",
    "relay_python_archive",
    "uv_archive",
    "uv_build_name",
    "uv_cache_directory",
]
