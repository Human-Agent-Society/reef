"""Provide checked, static dependencies on the agent's PATH without a package manager in the sandbox."""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import tarfile
import tempfile
import threading
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from harbor.environments.base import BaseEnvironment

from reef.harness.deps import DEP_BUILDS, dependency_names
from reef.harness.harbor.node_runtime import MACHINES

DEP_DIR = "/opt/reef/deps/bin"
DEP_PATH = f'export PATH="{DEP_DIR}:$PATH"'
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


async def install_deps(environment: BaseEnvironment, deps: Sequence[str]) -> None:
    """Stage the dependencies once in Harbor's agent environment, leaving the task's own commands intact."""
    if not deps:
        return
    names = dependency_names(list(deps))
    machine = await environment.exec(command="uname -m")
    cpu = MACHINES.get((machine.stdout or "").strip())
    if machine.return_code or cpu is None:
        raise ValueError(f"unsupported harness dependency architecture {machine.stdout!r}")
    if (await environment.exec(command=f"mkdir -p {DEP_DIR}", user="root")).return_code:
        raise RuntimeError(f"cannot create {DEP_DIR}")
    for name in names:
        binary = await asyncio.to_thread(dependency_binary, name, cpu)
        target = f"{DEP_DIR}/{name}"
        await environment.upload_file(binary, target)
        if (await environment.exec(command=f"chmod 755 {target}", user="root")).return_code:
            raise RuntimeError(f"cannot install harness dependency {name}")
