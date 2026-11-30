"""The ripgrep that Reef gives an npm agent in a task container.

Some agents search files with ``rg`` and download it on first use when the
PATH has none: opencode does for its ``skill``, ``glob`` and ``grep`` tools.
A task container can have no network, and the download then fails every one
of those calls. Reef downloads one ripgrep build on its own host, checks it,
and uploads it into the container next to the agent's commands
(``reef.harness.harbor.agent``), which come first on the agent's PATH.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from reef.core.errors import ReefError

#: The ripgrep release that every build below is of: the release that opencode downloads.
RIPGREP_VERSION = "15.1.0"
#: How long one read of the download may wait.
DOWNLOAD_TIMEOUT_SECONDS = 120.0


class RipgrepRuntimeError(ReefError):
    """The ripgrep build cannot be downloaded or fails its checksum."""


@dataclass(frozen=True)
class RipgrepBuild:
    """One published build of ripgrep ``RIPGREP_VERSION`` for Linux.

    Values: ``target`` is its Rust target, which names its ``.tar.gz`` archive (``url``) and the archive's one
    directory (``directory``) that holds ``rg``; ``sha256`` is the SHA-256 of the archive as the publisher's
    ``.sha256`` file gives it, in lowercase hexadecimal; ``musl`` is whether the build also runs on a musl image.
    Purpose: ``RIPGREP_BUILDS`` holds the builds; ``ripgrep_archive`` downloads and checks one.
    """

    target: str
    sha256: str
    musl: bool

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be 64 lowercase hexadecimal digits")

    @property
    def directory(self) -> str:
        """The directory in the archive that holds ``rg``."""
        return f"ripgrep-{RIPGREP_VERSION}-{self.target}"

    @property
    def url(self) -> str:
        return f"https://github.com/BurntSushi/ripgrep/releases/download/{RIPGREP_VERSION}/{self.directory}.tar.gz"


#: The builds by npm's name of the CPU, the builds that opencode itself downloads. The x64 build is static: it runs
#: on a glibc image and on a musl image. ripgrep publishes no musl build for arm64.
RIPGREP_BUILDS = {
    "x64": RipgrepBuild(
        "x86_64-unknown-linux-musl", "1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599", musl=True
    ),
    "arm64": RipgrepBuild(
        "aarch64-unknown-linux-gnu", "2b661c6ef508e902f388e9098d9c4c5aca72c87b55922d94abdba830b4dc885e", musl=False
    ),
}
#: One download at a time: the rollouts of an evaluation start together and ask for the same build.
download_lock = threading.Lock()


def ripgrep_build(cpu: str, libc: str) -> RipgrepBuild | None:
    """The build for a container with npm's ``cpu`` and ``libc`` (``glibc`` or ``musl``), or None when ripgrep
    publishes none that runs there."""
    build = RIPGREP_BUILDS.get(cpu)
    if build is None or (libc == "musl" and not build.musl):
        return None
    return build


def ripgrep_cache_directory() -> Path:
    """The directory on this host that keeps the downloaded builds: ``reef/ripgrep`` under the user's cache."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "reef" / "ripgrep"


def ripgrep_archive(build: RipgrepBuild, cache: Path) -> Path:
    """The published ``.tar.gz`` archive of ``build`` in ``cache``, downloaded on the first call.

    ``RipgrepRuntimeError`` when the download fails or the checksum differs; no archive is kept then.
    """
    archive = cache / f"{build.directory}.tar.gz"
    with download_lock:
        if archive.is_file():
            return archive
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ripgrep-download-", dir=cache) as work:
            published = Path(work) / "ripgrep.tar.gz"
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
                raise RipgrepRuntimeError(f"cannot download {build.url}: {exc}") from exc
            if digest.hexdigest() != build.sha256:
                raise RipgrepRuntimeError(f"{build.url} does not have the SHA-256 {build.sha256}")
            published.replace(archive)
    return archive


__all__ = [
    "RIPGREP_BUILDS",
    "RIPGREP_VERSION",
    "RipgrepBuild",
    "RipgrepRuntimeError",
    "ripgrep_archive",
    "ripgrep_build",
    "ripgrep_cache_directory",
]
