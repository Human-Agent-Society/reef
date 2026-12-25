"""A ``RemoteSession`` whose sandbox is a directory of this computer: its commands run here, as the caller's user."""

from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import ClassVar

from reef.execution.sandbox.process import ProcessOutcome
from reef.execution.sandbox.remote import RemoteSession


class LocalSession(RemoteSession):
    """``home`` stands in for the sandbox's ``/root``. ``public_url`` gives the port on the loopback address."""

    provider: ClassVar[str] = "local"

    def __init__(self, home: Path) -> None:
        super().__init__()
        self.home = home
        self.relays: list[subprocess.Popen[bytes]] = []
        self.pieces_read = 0

    def here(self, text: str) -> str:
        return text.replace("/root/", f"{self.home}/").replace("python3 ", f"{sys.executable} ")

    def write_file(self, path: str, data: bytes, *, as_root: bool = False) -> None:
        Path(self.here(path)).write_bytes(data)

    def read_file(self, path: str) -> bytes:
        return Path(self.here(path)).read_bytes()

    def read_stream(self, path: str) -> Generator[bytes, None, None]:
        with Path(self.here(path)).open("rb") as file:
            while piece := file.read(1024):
                self.pieces_read += 1
                yield piece

    def run(self, command: str, *, as_root: bool = False) -> None:
        subprocess.run(["/bin/sh", "-c", self.here(command)], check=True)

    def start(self, command: str, *, as_root: bool = False) -> None:
        self.relays.append(
            subprocess.Popen(["/bin/sh", "-c", f"exec {self.here(command)}"], stdout=subprocess.DEVNULL)
        )

    def execute(
        self, command: str, *, env: Mapping[str, str], timeout: float, stopped: threading.Event | None = None
    ) -> ProcessOutcome:
        # The tar of macOS adds a file for the attributes of each file, unless COPYFILE_DISABLE is set.
        ran = subprocess.run(
            ["/bin/sh", "-c", self.here(command)],
            env={"PATH": "/usr/bin:/bin", "COPYFILE_DISABLE": "1", **env},
            capture_output=True,
            text=True,
        )
        return ProcessOutcome(ran.returncode, ran.stdout, ran.stderr)

    def public_url(self, port: int) -> str:
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        for relay in self.relays:
            relay.kill()
            relay.wait()

    def launch(self, argv, **options) -> ProcessOutcome:
        raise AssertionError("no test launches a jailed process here")
