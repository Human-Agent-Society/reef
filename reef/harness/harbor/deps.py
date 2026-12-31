"""Provide checked dependencies to the agent without a package manager in the sandbox.

A dependency is one static executable (``DEP_BUILDS``), a directory of files that Reef provides, such as Python
(``DEP_RUNTIMES``), or an archive that the deployment keeps for any other command. The agent finds the dependencies
that its harness declares on its PATH. The runtimes that only Reef's own configuration needs, such as the Python of
an MCP server, stay off the PATH in ``PRIVATE_DEP_DIR``.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import re
import shlex
import tarfile
import tempfile
import threading
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from harbor.environments.base import BaseEnvironment

from reef.core.values import strict_json_object
from reef.harness.deps import DEP_BUILDS, DEP_RUNTIMES, dependency_names
from reef.harness.harbor.node_runtime import MACHINES, MUSL_CHECK
from reef.harness.harbor.uv_runtime import relay_python_archive, uv_cache_directory

DEP_ROOT = "/opt/reef/deps"
DEP_DIR = f"{DEP_ROOT}/bin"
DEP_PATH = f'export PATH="{DEP_DIR}:$PATH"'
#: One launcher for each runtime that Reef's own configuration names, under the name of its command.
PRIVATE_DEP_DIR = f"{DEP_ROOT}/private"
#: The directory in which the deployment keeps the archives of the dependencies that Reef does not provide itself.
DEP_ARCHIVES = "REEF_DEP_ARCHIVES"
DEFAULT_DEP_ARCHIVES = "/opt/reef/archives"
#: The file of that directory that gives the SHA-256 of the archive of each command and CPU.
ARCHIVE_INDEX = "index.json"
#: The directory of such an archive that holds the command.
ARCHIVE_ROOT = "runtime"
download_lock = threading.Lock()


def dependency_binary(name: str, cpu: str) -> Path:
    """Cache only the checked executable. A damaged cache entry fails before upload."""
    build = DEP_BUILDS[name][cpu]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "reef" / "deps"
    target = cache / f"{name}-{build.binary_sha256}"
    with download_lock:
        if target.is_file():
            if hashlib.sha256(target.read_bytes()).hexdigest() != build.binary_sha256:
                target.unlink(missing_ok=True)
                raise ValueError(f"wrong SHA-256 for cached {name} on Linux {cpu}")
            return target
        with urllib.request.urlopen(build.url, timeout=120) as response:
            data = response.read(32 << 20)
        if hashlib.sha256(data).hexdigest() != build.archive_sha256:
            raise ValueError(f"wrong SHA-256 for {name} on Linux {cpu}")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            info = tar.getmember(build.member)
            source = tar.extractfile(info) if info.isfile() else None
            if source is None:
                raise ValueError(f"expected a regular file for {name}")
            binary = source.read()
        if hashlib.sha256(binary).hexdigest() != build.binary_sha256:
            raise ValueError(f"wrong SHA-256 for unpacked {name} on Linux {cpu}")
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as work:
            staged = Path(work) / name
            staged.write_bytes(binary)
            staged.replace(target)
        return target


def operator_archive(name: str, cpu: str) -> Path:
    """The checked archive of the operator dependency ``name`` for ``cpu``.

    The deployment chooses both the file and its expected digest: the index of the archive directory names a command
    and gives the SHA-256 of its archive for each CPU. No artifact supplies a path, a URL or a digest.
    """
    root = Path(os.environ.get(DEP_ARCHIVES, DEFAULT_DEP_ARCHIVES))
    index = root / ARCHIVE_INDEX
    hint = f"Preinstall {name} in the task image or add an archive for it to {index}"
    try:
        entry = strict_json_object(index.read_bytes()).get(name)
    except FileNotFoundError:
        raise ValueError(f"Missing archive index {index}. {hint}") from None
    except (OSError, ValueError) as error:
        raise ValueError(f"Unreadable archive index {index}: {error}. {hint}") from None
    expected = entry.get(cpu) if isinstance(entry, dict) else None
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError(f"{index} has no SHA-256 for {name} on Linux {cpu}. {hint}")
    archive = root / f"{name}-{cpu}-{expected}.tar.gz"
    if not archive.is_file():
        raise ValueError(f"Missing worker archive for {name} on Linux {cpu}: {archive}")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong SHA-256 for {name} on Linux {cpu}")
    return archive


def runtime_archive(name: str, machine: str, musl: bool) -> Path:
    """The checked archive of the runtime ``name`` for a sandbox's machine and C library, from the host's cache."""
    if name == "python3":
        return relay_python_archive(machine, musl, uv_cache_directory())
    cpu = MACHINES.get(machine)
    if musl or cpu is None:
        raise ValueError(f"No {name} archive for this Linux platform ({machine}, musl={musl})")
    return operator_archive(name, cpu)


def runtime_command(name: str) -> str:
    """The path in the sandbox of the executable of the runtime ``name`` that Reef uploads."""
    if name in DEP_RUNTIMES:
        runtime = DEP_RUNTIMES[name]
        return f"{DEP_ROOT}/{name}/{runtime.root}/{runtime.command}"
    return f"{DEP_ROOT}/{name}/{ARCHIVE_ROOT}/bin/{name}"


def runtime_check(name: str) -> str:
    """The shell command that succeeds when the sandbox has a build of its own that serves."""
    if name in DEP_RUNTIMES:
        return DEP_RUNTIMES[name].check
    return f"command -v {name} >/dev/null && {name} --version >/dev/null 2>&1"


async def run_as_root(environment: BaseEnvironment, command: str, failure: str) -> None:
    result = await environment.exec(command=command, user="root")
    if result.return_code:
        raise RuntimeError(f"{failure}: {(result.stderr or result.stdout or '').strip()[-500:]}")


async def upload_runtime(environment: BaseEnvironment, name: str, machine: str) -> None:
    """Unpack the runtime ``name`` under ``DEP_ROOT`` and check that it starts."""
    musl = (await environment.exec(command=MUSL_CHECK)).return_code == 0
    archive = await asyncio.to_thread(runtime_archive, name, machine, musl)
    packed = f"{DEP_ROOT}/reef-dep-{name}.tar.gz" if name != "python3" else f"/tmp/reef-dep-{name}.tar.gz"
    await environment.upload_file(archive, packed)
    target = f"{DEP_ROOT}/{name}"
    await run_as_root(
        environment,
        f"rm -rf {target} && mkdir -p {target} && tar -xzf {packed} -C {target} && rm -f {packed} && "
        f"{runtime_command(name)} --version",
        f"cannot install harness dependency {name}",
    )


async def install_deps(environment: BaseEnvironment, deps: Sequence[str], private: Sequence[str] = ()) -> None:
    """Stage the dependencies once in Harbor's agent environment, leaving the task's own commands intact.

    ``deps`` go on the agent's PATH. A runtime goes there only when the sandbox has none that serves. ``private``
    names runtimes: each gets a launcher in ``PRIVATE_DEP_DIR`` that runs the sandbox's own build, or else the
    uploaded one. The processes that the uploaded one starts find the launcher first on their PATH.
    """
    if not deps and not private:
        return
    names = dependency_names(list(deps))
    private = [name for name in dependency_names(list(private)) if name in DEP_RUNTIMES]
    reported = await environment.exec(command="uname -m")
    machine = (reported.stdout or "").strip()
    cpu = MACHINES.get(machine)
    if reported.return_code or cpu is None:
        raise ValueError(f"unsupported harness dependency architecture {reported.stdout!r}")
    await run_as_root(environment, f"mkdir -p {DEP_DIR} {PRIVATE_DEP_DIR}", f"cannot create {DEP_DIR}")
    for name in names:
        if name not in DEP_BUILDS:
            continue
        binary = await asyncio.to_thread(dependency_binary, name, cpu)
        target = f"{DEP_DIR}/{name}"
        await environment.upload_file(binary, target)
        await run_as_root(environment, f"chmod 755 {target}", f"cannot install harness dependency {name}")
    for name in dict.fromkeys((*(name for name in names if name not in DEP_BUILDS), *private)):
        own = (await environment.exec(command=runtime_check(name))).return_code == 0
        if not own:
            await upload_runtime(environment, name, machine)
            if name in names:
                await run_as_root(
                    environment,
                    f"ln -sf {runtime_command(name)} {DEP_DIR}/{name}",
                    f"cannot install harness dependency {name}",
                )
        if name in private:
            # An agent can put the launcher's directory first on the server's PATH, as Hermes does. The launcher would
            # then find itself, and never start the runtime.
            start = f'export PATH="${{PATH#{PRIVATE_DEP_DIR}:}}"; exec {name} "$@"'
            if not own:
                start = f'PATH="{PRIVATE_DEP_DIR}:$PATH" exec {runtime_command(name)} "$@"'
            launcher = f"{PRIVATE_DEP_DIR}/{name}"
            await run_as_root(
                environment,
                f"printf '%s\\n' '#!/bin/sh' {shlex.quote(start)} >{launcher} && chmod 755 {launcher}",
                f"cannot install harness dependency {name}",
            )
