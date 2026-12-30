"""An npm or git agent that Reef installs on its own host for a task container's platform.

For an npm agent, npm on the host installs the package for Linux, for the container's CPU and C library, without
running a script of the package; in the container, ``npm rebuild`` runs the install scripts offline. For a git agent,
Reef clones the pinned ref on the host, removes ``.git``, installs it editable with ``uv pip install`` for the
container's Linux platform, wires its venv to the standalone Python that Reef uploads under ``CONTAINER_AGENT_ROOT``,
and rewrites script shebangs and editable path references for that fixed location.

Reef keeps each result as one archive in its cache and uploads it into each container, so the container needs no
package registry, no git, and no name resolution: a task can break its network or leave little room in the user's home
(``reef.harness.harbor.agent``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from reef.harness.adapters.descriptor import with_extras
from reef.harness.harbor.node_runtime import host_node, node_cache_directory
from reef.harness.harbor.uv_runtime import PYTHON_MINOR, PYTHON_VERSION, host_uv, uv_cache_directory
from reef.protocol.base import ReefError

#: The C library of a container, as npm names it.
ContainerLibc = Literal["glibc", "musl"]
#: Where Reef unpacks host-built agents and their uploaded runtimes in a task's container, outside the user's home.
CONTAINER_AGENT_ROOT = "/opt/reef"
#: The directory of an npm bundle archive: ``npm/bin`` and ``npm/lib/node_modules``.
BUNDLE_PREFIX = "npm"
#: The directory of a git bundle archive: ``git/src`` and ``git/venv``.
GIT_BUNDLE_PREFIX = "git"
#: How long one host install command (npm, git, or uv) may take.
INSTALL_TIMEOUT_SECONDS = 900.0
#: One lock per archive. The rollouts of an evaluation start together and ask for the same bundle, which one of them
#: builds. The build of one agent must not delay another agent: each waits within its own trial's setup time limit.
build_locks: dict[Path, threading.Lock] = {}


class AgentBundleError(ReefError):
    """The host cannot build an offline agent bundle for the container's platform."""


def agent_cache_directory() -> Path:
    """The directory on this host that keeps the agent bundles and download caches: ``reef/agents`` under the user's
    cache."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "reef" / "agents"


def root_owned(member: tarfile.TarInfo) -> tarfile.TarInfo:
    """``member`` owned by root and readable (plus searchable/executable when owner-executable) by every user, so that
    the container's root unpacks files that no host user owns and any agent user can run."""
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    if not member.issym():
        member.mode |= 0o444
        if member.isdir() or (member.mode & 0o100):
            member.mode |= 0o111
    return member


def agent_bundle(
    package: str,
    version: str,
    cpu: str,
    libc: ContainerLibc,
    cache: Path,
    packages: Sequence[str] = (),
    commands: Mapping[str, str] | None = None,
) -> Path:
    """The ``.tar.gz`` archive in ``cache`` of the npm package ``package`` at ``version``, installed for Linux on
    ``cpu`` (``x64`` or ``arm64``) with ``libc``; built on the first call for these values.

    The archive holds the npm global prefix as ``BUNDLE_PREFIX``: the package and ``packages`` (each
    ``name@version``) with their dependencies for that platform, and their commands under ``bin``. No install script
    ran. ``commands`` maps more command names to files under the prefix, where ``{cpu}`` is ``cpu``: ``bin`` links
    each name to its file, as npm links a package's own commands. ``AgentBundleError`` when npm fails or runs past
    ``INSTALL_TIMEOUT_SECONDS``, or installs no file of a command; no archive is kept then. For ``glibc``, npm also fails when a package needs a Node
    that the pinned release does not satisfy: the host and a glibc container run that release. ``NodeRuntimeError``
    when the host has no Node build.
    """
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", package).strip("-")
    links = {command: path.replace("{cpu}", cpu) for command, path in (commands or {}).items()}
    # More packages or commands make another archive of the same agent.
    extras = json.dumps([list(packages), sorted(links.items())]) if packages or links else ""
    tag = f"-{hashlib.sha256(extras.encode()).hexdigest()[:12]}" if extras else ""
    archive = cache / f"{name}@{version}{tag}-linux-{cpu}-{libc}.tar.gz"
    with build_locks.setdefault(archive, threading.Lock()):
        if archive.is_file():
            return archive
        node = host_node(node_cache_directory())
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="agent-build-", dir=cache) as work:
            prefix = Path(work) / BUNDLE_PREFIX
            command = [
                str(node / "bin" / "node"),
                str(node / "lib" / "node_modules" / "npm" / "bin" / "npm-cli.js"),
                "install",
                "--global",
                f"--prefix={prefix}",
                "--os=linux",
                f"--cpu={cpu}",
                f"--libc={libc}",
                # A script of the package would run for the host, not for the container: the container runs them.
                "--ignore-scripts",
                # This npm runs on the Node release that a glibc container gets, so the check of the packages'
                # engines is that container's. A musl container has the Node of its image, which the host cannot check.
                *(["--engine-strict"] if libc == "glibc" else []),
                "--no-audit",
                "--no-fund",
                f"--cache={cache / 'npm-cache'}",
                f"{package}@{version}",
                *packages,
            ]
            try:
                subprocess.run(command, check=True, capture_output=True, text=True, timeout=INSTALL_TIMEOUT_SECONDS)
            except subprocess.CalledProcessError as exc:
                raise AgentBundleError(
                    f"npm cannot install {package}@{version} for linux {cpu} {libc}: {exc.stderr.strip()[-500:]}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise AgentBundleError(
                    f"npm did not install {package}@{version} in {INSTALL_TIMEOUT_SECONDS:.0f} s"
                ) from exc
            for command_name, path in links.items():
                if not (prefix / path).is_file():
                    raise AgentBundleError(f"npm installed no {path} for the command {command_name!r}")
                (prefix / "bin").mkdir(exist_ok=True)
                (prefix / "bin" / command_name).symlink_to(f"../{path}")
            packed = Path(work) / "bundle.tar.gz"
            with tarfile.open(packed, "w:gz", compresslevel=3) as tar:
                tar.add(prefix, arcname=BUNDLE_PREFIX, filter=root_owned)
            packed.replace(archive)
    return archive


def rewrite_script_shebang(script: Path, container_python: str) -> None:
    """Point a Python entry-point ``script`` at ``container_python`` instead of the host interpreter.

    Handles both direct ``#!...python...`` shebangs and the ``#!/bin/sh`` ``'''exec'`` trampoline that pip and uv write
    for long interpreter paths or paths with spaces. Leaves non-Python scripts unchanged.
    """
    raw = script.read_bytes()
    trampoline_end = b"\n' '''\n"
    if raw.startswith(b"#!/bin/sh\n'''exec' ") and trampoline_end in raw:
        rest = raw.split(trampoline_end, 1)[1]
        script.write_bytes(f"#!{container_python}\n".encode() + rest)
        return
    if not raw.startswith(b"#!"):
        return
    first_line, sep, rest = raw.partition(b"\n")
    if b"python" not in first_line.lower():
        return
    tokens = first_line[2:].strip().split()
    flags: list[bytes] = []
    seen_python = False
    for token in tokens:
        if not seen_python:
            if b"python" in token.lower():
                seen_python = True
        elif token.startswith(b"-"):
            flags.append(token)
    header = f"#!{container_python}".encode()
    if flags:
        header += b" " + b" ".join(flags)
    script.write_bytes(header + sep + rest)


def rewrite_editable_paths(site_packages: Path, host_source: Path, container_source: str) -> None:
    """Replace references to the host staging checkout ``host_source`` in editable install metadata under
    ``site_packages`` with ``container_source``."""
    resolved = host_source.resolve()
    uri_replacements = sorted({host_source.as_uri(), resolved.as_uri()}, key=len, reverse=True)
    path_replacements = sorted({str(host_source), str(resolved)}, key=len, reverse=True)
    container_uri = f"file://{container_source}"
    targets = [
        *site_packages.glob("*.pth"),
        *site_packages.glob("__editable__*.py"),
        *site_packages.glob("*.dist-info/direct_url.json"),
    ]
    for target in targets:
        text = target.read_text(encoding="utf-8")
        updated = text
        for old in uri_replacements:
            updated = updated.replace(old, container_uri)
        for old in path_replacements:
            updated = updated.replace(old, container_source)
        if updated != text:
            target.write_text(updated, encoding="utf-8")


def git_agent_bundle(
    repository: str,
    ref: str,
    binary: str,
    pip_platform: str,
    cache: Path,
    *,
    extras: Sequence[str] = (),
    overrides: Sequence[str] = (),
) -> Path:
    """The ``.tar.gz`` archive in ``cache`` of the git repository ``repository`` at ``ref``, installed editable for
    Linux ``pip_platform`` (such as ``x86_64-manylinux_2_39`` or ``aarch64-unknown-linux-musl``); built on the first
    call for these inputs. ``extras`` are the optional dependency groups to install with it; ``overrides`` are PEP 440
    requirements passed via ``uv pip install --override`` (for example so ``--no-build`` can fall back to an older
    wheel-bearing version on ``manylinux_2_17``).

    The archive holds ``GIT_BUNDLE_PREFIX`` (``git/src`` without ``.git``, and ``git/venv`` wired to the standalone
    Python at ``CONTAINER_AGENT_ROOT/python/bin/python3.12``). ``AgentBundleError`` when git or uv fails, runs past
    ``INSTALL_TIMEOUT_SECONDS``, or installs no ``binary`` script; no archive is kept then. ``UvRuntimeError`` when
    the host has no uv build.
    """
    repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repository.rstrip("/").rsplit("/", 1)[-1]).strip("-") or "agent"
    ref_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", ref).strip("-") or "ref"
    digest_parts = [with_extras(repository, extras), ref, pip_platform, PYTHON_VERSION, *overrides]
    digest = hashlib.sha256("\0".join(digest_parts).encode()).hexdigest()[:12]
    archive = cache / f"{repo_slug}@{ref_slug}-{pip_platform}-{digest}.tar.gz"
    with build_locks.setdefault(archive, threading.Lock()):
        if archive.is_file():
            return archive
        uv = host_uv(uv_cache_directory())
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="git-agent-build-", dir=cache) as work:
            root = Path(work) / GIT_BUNDLE_PREFIX
            source = root / "src"
            venv = root / "venv"
            clone = ["git", "clone", "--quiet", "--depth", "1", "--branch", ref, repository, str(source)]
            try:
                subprocess.run(clone, check=True, capture_output=True, text=True, timeout=INSTALL_TIMEOUT_SECONDS)
            except FileNotFoundError as exc:
                raise AgentBundleError(f"git is required on the host to bundle {repository}@{ref}") from exc
            except subprocess.CalledProcessError as exc:
                raise AgentBundleError(
                    f"git cannot clone {repository}@{ref}: {(exc.stderr or exc.stdout).strip()[-500:]}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise AgentBundleError(
                    f"git did not clone {repository}@{ref} in {INSTALL_TIMEOUT_SECONDS:.0f} s"
                ) from exc
            shutil.rmtree(source / ".git", ignore_errors=True)
            env = dict(os.environ)
            if env.get("SSL_CERT_DIR") and not Path(env["SSL_CERT_DIR"]).is_dir():
                env.pop("SSL_CERT_DIR")
            env["UV_PYTHON_INSTALL_DIR"] = str(cache / "uv-python")
            host_python = (
                sys.executable
                if f"{sys.version_info.major}.{sys.version_info.minor}" == PYTHON_MINOR
                else PYTHON_MINOR
            )
            override_args: list[str] = []
            if overrides:
                override_file = Path(work) / "overrides.txt"
                override_file.write_text("\n".join(overrides) + "\n", encoding="utf-8")
                override_args = ["--override", str(override_file)]
            install_command = [
                str(uv),
                "pip",
                "install",
                "--no-config",
                # Cross-platform host builds must resolve pre-built wheels for pip_platform rather than compiling
                # source distributions against the host's toolchain and C library.
                "--no-build",
                *override_args,
                "--python",
                host_python,
                "--prefix",
                str(venv),
                "--python-version",
                PYTHON_MINOR,
                "--python-platform",
                pip_platform,
                "--cache-dir",
                str(cache / "uv-cache"),
                "--editable",
                with_extras(str(source), extras),
            ]
            try:
                subprocess.run(
                    install_command,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=INSTALL_TIMEOUT_SECONDS,
                    env=env,
                )
            except subprocess.CalledProcessError as exc:
                raise AgentBundleError(
                    f"uv cannot install {repository}@{ref} for {pip_platform}: "
                    f"{(exc.stderr or exc.stdout).strip()[-500:]}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise AgentBundleError(
                    f"uv did not install {repository}@{ref} for {pip_platform} in {INSTALL_TIMEOUT_SECONDS:.0f} s"
                ) from exc
            (venv / ".lock").unlink(missing_ok=True)
            site_packages = venv / "lib" / f"python{PYTHON_MINOR}" / "site-packages"
            if not site_packages.is_dir():
                raise AgentBundleError(f"uv install of {repository}@{ref} left no site-packages at {site_packages}")
            container_base = f"{CONTAINER_AGENT_ROOT}/{GIT_BUNDLE_PREFIX}"
            container_python = f"{container_base}/venv/bin/python"
            rewrite_editable_paths(site_packages, source, f"{container_base}/src")
            (venv / "pyvenv.cfg").write_text(
                f"home = {CONTAINER_AGENT_ROOT}/python/bin\n"
                f"include-system-site-packages = false\n"
                f"version = {PYTHON_VERSION}\n",
                encoding="utf-8",
            )
            bin_dir = venv / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            for entry in bin_dir.iterdir():
                if not entry.is_symlink() and entry.is_file():
                    rewrite_script_shebang(entry, container_python)
            for link_name, target in (
                ("python", f"{CONTAINER_AGENT_ROOT}/python/bin/python{PYTHON_MINOR}"),
                ("python3", "python"),
                (f"python{PYTHON_MINOR}", "python"),
            ):
                link = bin_dir / link_name
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to(target)
            if not (bin_dir / binary).is_file():
                raise AgentBundleError(f"{repository}@{ref} installed no {binary!r} executable under {bin_dir}")
            packed = Path(work) / "bundle.tar.gz"
            with tarfile.open(packed, "w:gz", compresslevel=3) as tar:
                tar.add(root, arcname=GIT_BUNDLE_PREFIX, filter=root_owned)
            packed.replace(archive)
    return archive


__all__ = [
    "BUNDLE_PREFIX",
    "CONTAINER_AGENT_ROOT",
    "GIT_BUNDLE_PREFIX",
    "AgentBundleError",
    "ContainerLibc",
    "agent_bundle",
    "agent_cache_directory",
    "git_agent_bundle",
]
