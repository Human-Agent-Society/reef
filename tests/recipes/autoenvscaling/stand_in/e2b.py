"""A stand-in of the ``e2b`` package for the round script of AutoEnvScaling. A sandbox is a directory below
``REEF_TEST_E2B``, and its commands run on this machine, where ``bin/`` stands in for bubblewrap and Claude Code.

``events.txt`` lists the calls that change something. ``failures.json`` maps a call to the errors that it raises next,
each a class of this module and its text. ``stops.json`` lists calls after which the process that made them ends, as a
container that is killed does. ``start_looks.json`` is the number of looks, one each 0.2 seconds, at whether a run
started.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

HOME = Path(os.environ["REEF_TEST_E2B"])
ROOT = "/home/user/reef"
SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"


class SandboxException(Exception): ...  # noqa: N818


class AuthenticationException(Exception): ...  # noqa: N818


class SandboxState(Enum):
    RUNNING = "running"


@dataclass(frozen=True)
class SandboxQuery:
    metadata: Mapping[str, str]
    state: Sequence[SandboxState]


def fail(call: str) -> None:
    """Raise the error that a test set for ``call``."""
    path = HOME / "failures.json"
    failures = json.loads(path.read_text())
    if failures.get(call):
        kind, text = failures[call].pop(0)
        path.write_text(json.dumps(failures))
        raise globals()[kind](text)


def done(call: str) -> None:
    """Note ``call``, and end the process when a test set a stop after it."""
    with (HOME / "events.txt").open("a") as events:
        events.write(f"{call}\n")
    path = HOME / "stops.json"
    stops = json.loads(path.read_text())
    if call in stops:
        stops.remove(call)
        path.write_text(json.dumps(stops))
        sys.stderr.write(f"stopped after {call}\n")
        sys.stderr.flush()
        os._exit(1)


class Template:
    def from_node_image(self, variant: str) -> Template:
        return self

    def apt_install(self, package: str) -> Template:
        return self

    def npm_install(self, package: str, *, g: bool) -> Template:
        return self

    @staticmethod
    def alias_exists(alias: str, *, api_key: str) -> bool:
        fail("alias_exists")
        return (HOME / "template").exists()

    @staticmethod
    def build(template: Template, *, name: str, cpu_count: int, memory_mb: int, api_key: str) -> None:
        fail("build")
        (HOME / "template").write_text(name)
        done("build")


class FileType(Enum):
    FILE = "file"
    SYMLINK = "symlink"


@dataclass(frozen=True)
class EntryInfo:
    type: FileType
    size: int


class Files:
    def __init__(self, root: Path) -> None:
        self.root = root

    def place(self, path: str) -> Path:
        assert path.startswith(f"{ROOT}/")
        return self.root / path.removeprefix(f"{ROOT}/")

    def exists(self, path: str) -> bool:
        return self.place(path).exists()

    def get_info(self, path: str) -> EntryInfo:
        place = self.place(path)
        return EntryInfo(FileType.SYMLINK if place.is_symlink() else FileType.FILE, place.stat().st_size)

    def read(self, path: str, *, format: str) -> bytearray:
        fail("read")
        return bytearray(self.place(path).read_bytes())

    def write(self, path: str, data: str | bytes) -> None:
        place = self.place(path)
        place.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            place.write_bytes(data)
            return
        # The paths of a sandbox, this machine's stand-in programs, and polls that do not slow a test down.
        text = data.replace(ROOT, str(self.root)).replace(SYSTEM_PATH, f"{HOME}/bin:{SYSTEM_PATH}")
        place.write_text(text.replace("POLL_SECONDS = 1.0", "POLL_SECONDS = 0.02"))

    def write_files(self, entries: Sequence[Mapping[str, str]]) -> None:
        for entry in entries:
            self.write(entry["path"], entry["data"])

    def rename(self, old: str, new: str) -> None:
        fail("rename")
        self.place(old).rename(self.place(new))
        done("rename")


class Commands:
    def __init__(self, root: Path) -> None:
        self.root = root

    def run(self, command: str, *, envs: Mapping[str, str]) -> None:
        fail("run")
        (self.root.parent / "envs.json").write_text(json.dumps(dict(envs)))
        environ = {"PATH": f"{HOME}/bin:{SYSTEM_PATH}", **envs}
        looks = json.loads((HOME / "start_looks.json").read_text())
        command = command.replace(ROOT, str(self.root)).replace("seq 100", f"seq {looks}")
        subprocess.run(["/bin/bash", "-c", command], env=environ, check=True)
        done("run")


class Pages:
    def __init__(self, found: Sequence[Sandbox]) -> None:
        self.found = found

    def next_items(self) -> list[Sandbox]:
        return list(self.found)


class Sandbox:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.sandbox_id = directory.name
        self.files = Files(directory / "root")
        self.commands = Commands(directory / "root")

    @staticmethod
    def running() -> list[tuple[Sandbox, dict[str, Any]]]:
        found = [(path.parent, json.loads(path.read_text())) for path in sorted(HOME.glob("sandboxes/*/create.json"))]
        return [(Sandbox(path), create) for path, create in found if not (path / "killed").exists()]

    @staticmethod
    def list(*, query: SandboxQuery, api_key: str) -> Pages:
        fail("list")
        return Pages([box for box, create in Sandbox.running() if create["metadata"] == dict(query.metadata)])

    @staticmethod
    def connect(sandbox_id: str, *, timeout: int, api_key: str) -> Sandbox:
        return Sandbox(HOME / "sandboxes" / sandbox_id)

    @staticmethod
    def create(**options: Any) -> Sandbox:
        fail("create")
        directory = HOME / "sandboxes" / uuid.uuid4().hex
        (directory / "root").mkdir(parents=True)
        (directory / "create.json").write_text(json.dumps(options))
        done("create")
        return Sandbox(directory)

    def kill(self, **options: object) -> None:
        fail("kill")
        (self.directory / "killed").touch()
        done("kill")
