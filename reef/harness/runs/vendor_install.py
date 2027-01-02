"""Server-side resolution of the harness binary through the vendor's channel.

Reef runs evaluation runs with the binary pinned in the adapter
descriptor: its ``install`` section names the vendor's channel, the pinned
version, and where the installed binary lands under the install prefix. This
module installs the pin there unless it is already installed, with the
vendor's own command, so a harness-evolving deployment does not ask its
operator to install the agent by hand before ``reef serve``.

Reef still never hosts or proxies binary bytes: the install runs the vendor's
own command. An adapter that declares no ``install`` section (reef's native
loop) resolves to its bare binary name and is found on ``PATH`` as
before, and an explicit ``harness.binary`` skips this module entirely.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from reef.execution.sandbox.process import SandboxProgram
from reef.harness.adapters.descriptor import AdapterDescriptor, InstallSpec, with_extras
from reef.protocol.base import ReefError

#: Where per-adapter install prefixes live; ``REEF_HARNESS_PREFIX`` moves the
#: root, and an adapter's own prefix is that root plus the adapter name.
DEFAULT_PREFIX_ROOT = "~/.local/share/reef-harness"

#: Environment override for :data:`DEFAULT_PREFIX_ROOT`.
PREFIX_ENV = "REEF_HARNESS_PREFIX"

#: Beside the prefix, the ``git`` kind's installed ``repository@ref``, because
#: ``--version`` reports the package version, which a ref moves independently of.
PIN_FILE = ".reef-install-pin"

#: In the prefix, the empty file whose ``flock`` an install holds.
LOCK_FILE = ".reef-install-lock"

#: A vendor install clones, builds and downloads; a version probe only execs.
INSTALL_TIMEOUT_S = 900.0
VERSION_TIMEOUT_S = 60.0


class VendorInstallError(ReefError):
    """The pinned harness binary is neither installed nor installable here."""


def install_prefix(descriptor: AdapterDescriptor) -> Path:
    """The install prefix this adapter's binary lives under."""
    root = os.environ.get(PREFIX_ENV, "").strip() or DEFAULT_PREFIX_ROOT
    return Path(root).expanduser().absolute() / descriptor.name


def resolve_binary(descriptor: AdapterDescriptor, *, prefix: Path | None = None) -> str:
    """The binary an evaluation run launches, installing it if needed.

    An adapter without an ``install`` section resolves to its descriptor's
    bare binary name, left for ``PATH`` to answer. Otherwise the pinned
    binary under ``prefix`` answers when it is already current, and the
    vendor's own install command runs when it is absent or off the pin.
    """
    install = descriptor.install
    if install is None:
        return descriptor.binary
    root = prefix if prefix is not None else install_prefix(descriptor)
    binary = root / install.binary_path
    with install_lock(root):
        with tempfile.TemporaryDirectory(prefix="reef-probe-") as probe_root:
            pinned = is_pinned(install, binary, root, env=version_probe_env(descriptor, Path(probe_root)))
        if pinned:
            return str(binary)
        root.mkdir(parents=True, exist_ok=True)
        install_pinned(install, root)
    if not os.access(binary, os.X_OK):
        raise VendorInstallError(
            f"installing {pin_label(install)} left no executable at {binary}; "
            f"install the harness binary yourself and set harness.binary to its path"
        )
    return str(binary)


@contextmanager
def install_lock(prefix: Path) -> Iterator[None]:
    """Hold ``prefix`` for one probe and install, against the other threads and processes of this host.

    Two installs into one prefix remove each other's files, and a probe can find a half-written install. A prefix that
    this process cannot write, or whose filesystem has no locks, is probed without one.
    """
    if os.name == "nt":
        yield
        return
    # Reef imports on platforms without fcntl.
    import fcntl

    lock = None
    try:
        with contextlib.suppress(OSError):
            prefix.mkdir(parents=True, exist_ok=True)
            lock = os.open(prefix / LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o660)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        if lock is not None:
            os.close(lock)


class AdapterProgram(SandboxProgram):
    """An adapter's harness binary as the program an executor runs.

    ``prefix`` overrides the adapter's install prefix (:func:`install_prefix`).
    """

    def __init__(self, descriptor: AdapterDescriptor, *, prefix: Path | None = None) -> None:
        self.descriptor = descriptor
        self.prefix = prefix
        install = descriptor.install
        self.name = descriptor.name
        self.binary = descriptor.binary
        self.self_isolating = descriptor.self_isolating
        self.npm_package = (
            f"{install.package}@{install.version}" if install is not None and install.kind == "npm" else ""
        )
        self.version = "" if install is None else install.version

    def host_binary(self) -> str:
        return resolve_binary(self.descriptor, prefix=self.prefix)

    def host_install_dir(self) -> Path | None:
        if self.descriptor.install is None:
            return None
        return self.prefix if self.prefix is not None else install_prefix(self.descriptor)


def version_probe_env(descriptor: AdapterDescriptor, root: Path) -> dict[str, str]:
    """The descriptor's env for a ``--version`` probe, with ``{root}`` as ``root``, and each directory of the
    adapter's ``dirs`` (``writable_paths``) made under ``root``.

    ``root`` is a scratch directory the caller removes. The probe keeps the
    adapter's offline and update guards, and a binary that writes its state
    on ``--version`` (hermes, opencode) writes it there, not in the home
    directory of whoever runs the install, the doctor or the service. A
    value that names the root but is no directory, such as opencode's config
    text, only has the root filled in."""
    for directory in descriptor.writable_paths:
        (root / directory).mkdir(parents=True, exist_ok=True)
    return {key: value.replace("{root}", str(root)) for key, value in descriptor.env.items()}


def pin_label(install: InstallSpec) -> str:
    """The pin as an operator reads it: a package at a version, a repository at a ref with its extras."""
    if install.kind == "git":
        return with_extras(f"{install.repository}@{install.ref}", install.extras)
    return f"{install.package}@{install.version}"


def is_pinned(install: InstallSpec, binary: Path, prefix: Path, *, env: Mapping[str, str]) -> bool:
    """Whether the installed binary already answers the descriptor's pin.

    An executable at the expected path whose ``--version`` reports the
    pinned version, and, for the ``git`` kind, whose recorded ref matches too.
    """
    if not os.access(binary, os.X_OK):
        return False
    if install.kind == "git" and installed_ref(prefix) != pin_label(install):
        return False
    reported = f" {reported_version(binary, env=env)} "
    if install.kind == "git":
        # A Python CLI prints its version inside a label ("Hermes Agent
        # v0.21.0"), so the match is a substring.
        return install.version in reported
    return f" {install.version} " in reported


def installed_ref(prefix: Path) -> str:
    try:
        return prefix.joinpath(PIN_FILE).read_text(encoding="utf-8").rstrip("\n")
    except OSError:
        return ""


def reported_version(binary: Path, *, env: Mapping[str, str]) -> str:
    """What ``--version`` prints, or ``""`` when the binary cannot answer."""
    try:
        completed = subprocess.run(
            [str(binary), "--version"],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.rstrip("\n")


def install_pinned(install: InstallSpec, prefix: Path) -> None:
    if install.kind == "git":
        install_git(install, prefix)
        return
    if install.kind == "uv":
        install_uv(install, prefix)
        return
    run_install_command(["npm", "install", "--prefix", str(prefix), f"{install.package}@{install.version}"])


def install_uv(install: InstallSpec, prefix: Path) -> None:
    """uv from PyPI at the pinned version, in a venv of its own that the interpreter running Reef builds."""
    venv = prefix / "venv"
    shutil.rmtree(venv, ignore_errors=True)
    run_install_command([sys.executable, "-m", "venv", str(venv)])
    run_install_command(
        [str(venv / "bin" / "python"), "-m", "pip", "install", "--quiet", f"{install.package}=={install.version}"]
    )


def install_git(install: InstallSpec, prefix: Path) -> None:
    """A checkout at the pinned ref, installed editable into its own venv.

    The recorded ref goes first, so an interrupted install never reads back
    as current, and the checkout and venv are cleared before the clone, which
    refuses a non-empty target. The checkout's ``.git`` goes so the agent's
    own startup update check has nothing to fetch. The venv is built by the
    interpreter running Reef.
    """
    prefix.joinpath(PIN_FILE).unlink(missing_ok=True)
    source = prefix / "src"
    venv = prefix / "venv"
    shutil.rmtree(source, ignore_errors=True)
    shutil.rmtree(venv, ignore_errors=True)
    run_install_command(
        ["git", "clone", "--quiet", "--depth", "1", "--branch", install.ref, install.repository, str(source)]
    )
    shutil.rmtree(source / ".git", ignore_errors=True)
    run_install_command([sys.executable, "-m", "venv", str(venv)])
    run_install_command(
        [
            str(venv / "bin" / "python"),
            "-m",
            "pip",
            "install",
            "--quiet",
            "-e",
            with_extras(str(source), install.extras),
        ]
    )
    prefix.joinpath(PIN_FILE).write_text(f"{pin_label(install)}\n", encoding="utf-8")


def run_install_command(command: Sequence[str]) -> None:
    """Run one install step, raising with the vendor's own last words on failure."""
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=INSTALL_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as error:
        raise VendorInstallError(
            f"{command[0]} is required to install the pinned harness binary but is not on PATH"
        ) from error
    except (OSError, subprocess.SubprocessError) as error:
        raise VendorInstallError(f"{command[0]} install step failed: {error}") from error
    if completed.returncode != 0:
        lines = (completed.stderr or completed.stdout).strip().splitlines()
        detail = lines[-1] if lines else ""
        raise VendorInstallError(f"{command[0]} exited {completed.returncode}: {detail}".rstrip(": "))


__all__ = [
    "DEFAULT_PREFIX_ROOT",
    "PIN_FILE",
    "PREFIX_ENV",
    "AdapterProgram",
    "VendorInstallError",
    "install_prefix",
    "resolve_binary",
    "version_probe_env",
]
