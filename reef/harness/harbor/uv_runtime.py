"""Checked Linux archives for uv agents and the model relay.

The host fetches the same standalone CPython distribution that uv uses.
A task without Python can then start the relay with no network access.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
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


class UvRuntimeError(ReefError):
    """A uv or Python build is unsupported, unavailable or fails verification."""


@dataclass(frozen=True)
class UvBuild:
    """One published static build of uv ``UV_VERSION`` for Linux.

    Values: ``url`` is the address of its ``.tar.gz`` archive, which holds ``uv`` and ``uvx`` in one directory, and
    ``sha256`` is the SHA-256 of that archive as the publisher's ``.sha256`` file gives it, in lowercase
    hexadecimal.
    Purpose: ``UV_BUILDS`` holds the builds; ``uv_archive`` downloads and checks one.
    """

    url: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.url.endswith(".tar.gz"):
            raise ValueError(f"a uv build is a .tar.gz archive, not {self.url!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be 64 lowercase hexadecimal digits")


RELEASE = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}"
#: Astral's static (musl) builds by architecture.
UV_BUILDS = {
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


def uv_cache_directory() -> Path:
    """The directory on this host that keeps the downloaded builds: ``reef/uv`` under the user's cache."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "reef" / "uv"


def uv_archive(name: str, cache: Path) -> Path:
    """The published ``.tar.gz`` archive of the build ``name`` in ``cache``, downloaded on the first call.

    ``UvRuntimeError`` when the download fails or the checksum differs; no archive is kept then.
    """
    build = UV_BUILDS[name]
    return checked_archive(build.url, build.sha256, cache / f"uv-{UV_VERSION}-linux-{name}.tar.gz")


#: SHA-256 digests of Astral's CPython install_only_stripped release assets, by Linux architecture and libc.
PYTHON_RELEASE = "20261124"
PYTHON_VERSION = "3.12.16"
PYTHON_DIGESTS = {
    ("x86_64", "gnu"): "7e1adaea26c959d13aa1120be1ae62a1ea1bb52adcb382679fffe9217e22adff",
    ("x86_64", "musl"): "da7afb8381ddd5c4356c9c09cd54fe2f79f868c181f04df94264e7965f472db7",
    ("aarch64", "gnu"): "518e24b37e356775d82d5609cd9d48e27e211381a39ae416381ba696bf76c25c",
    ("aarch64", "musl"): "58c596296e8d5a60474e04ff2d9ae601d706860cde2e5a92f065c57d2ce90b2b",
}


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
    "UV_BUILDS",
    "UV_VERSION",
    "UvBuild",
    "UvRuntimeError",
    "relay_python_archive",
    "uv_archive",
    "uv_build_name",
    "uv_cache_directory",
]
