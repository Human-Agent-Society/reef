"""Shared tasks, sandboxes and helpers for the tests of agents in Harbor tasks."""

from __future__ import annotations

import shlex
from pathlib import Path
from types import SimpleNamespace

from reef.harness.harbor.agent import (
    CONTAINER_PYTHON,
    MUSL_CHECK,
    NO_SESSIONS,
    RELAY_PYTHON_CHECK,
)
from reef.harness.harbor.node_runtime import (
    PLATFORM_COMMAND,
)


class RecordingEnvironment:
    """A task container that keeps each command an agent runs in it and each file it uploads, and holds no session
    directory. ``events`` is both, in order. The container lacks the commands ``missing``, installs packages with
    ``manager``, and is a musl image when ``musl``. ``platform`` is what its ``PLATFORM_COMMAND`` prints."""

    def __init__(
        self,
        *,
        missing: tuple[str, ...] = (),
        manager: str = "apt-get",
        musl: bool = False,
        platform: str = "x86_64\nglibc 2.39\n",
        container_python: bool = False,
    ) -> None:
        self.missing = missing
        self.manager = manager
        self.musl = musl
        self.platform = platform
        self.container_python = container_python
        self.commands: list[str] = []
        self.uploads: dict[str, str] = {}
        self.events: list[str] = []
        self.stream_handle = SimpleNamespace(provider="modal")

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        self.commands.append(command)
        self.events.append(command)
        if command.startswith("for manager in "):
            return SimpleNamespace(return_code=0, stdout=self.manager, stderr="")
        if command == PLATFORM_COMMAND:
            return SimpleNamespace(return_code=0, stdout=self.platform, stderr="")
        if command == "uname -m":
            return SimpleNamespace(return_code=0, stdout=self.platform.splitlines()[0] + "\n", stderr="")
        if command.startswith(f'[ -x "{CONTAINER_PYTHON}/bin/python3" ]'):
            return SimpleNamespace(return_code=0 if self.container_python else 1, stdout="", stderr="")
        if command.endswith(f"|| exit {NO_SESSIONS}"):
            sessions = shlex.split(command)[-5]
            return SimpleNamespace(return_code=0 if await self.is_dir(sessions) else NO_SESSIONS, stdout="", stderr="")
        absent = any(command.startswith(f"command -v {name} >/dev/null") for name in self.missing)
        absent = absent or (command == RELAY_PYTHON_CHECK and "python3" in self.missing)
        failed = absent or (command == MUSL_CHECK and not self.musl)
        return SimpleNamespace(return_code=1 if failed else 0, stdout="", stderr="")

    async def upload_dir(self, source, target) -> None:
        pass

    async def upload_file(self, source, target) -> None:
        self.uploads[target] = Path(source).read_text()

    async def is_dir(self, path) -> bool:
        return False
