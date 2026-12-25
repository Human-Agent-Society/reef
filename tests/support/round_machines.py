"""A cloud sandbox provider for the rounds of ``sandbox.recipe-rounds`` that starts no sandbox: it keeps what a round did
with its sandbox, and answers what a test sets."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self

from tests.support.remote_sandbox_plugin import StandInRemoteExecutor

from reef.execution.processes import ProcessScope
from reef.execution.sandbox import round_machine
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError
from reef.execution.sandbox.remote import RelayDestination, RemoteSession


@dataclass
class Machine:
    """What one stand-in sandbox does, and what was done with it.

    Values: ``answers`` maps a part of a command to its outcome or its error; another command ends with exit code 0.
    ``left`` holds the files of the jobs directory. ``steps`` lists each call in order, and ``commands`` each executed
    command with its environment and timeout. ``timeout_s`` and ``owner`` are those of the executor that opened it.
    ``stopping`` is a process scope that the Harbor run asks to stop: the run then waits for its own stop.
    """

    answers: dict[str, ProcessOutcome | Exception] = field(default_factory=dict)
    left: dict[str, str] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    commands: list[tuple[str, dict[str, str], float]] = field(default_factory=list)
    timeout_s: float = 0.0
    owner: str = ""
    hosts: tuple[str, ...] | None = None
    destination: RelayDestination | None = None
    listens: tuple[str, int] | None = None
    task: dict[str, str] = field(default_factory=dict)
    stopping: ProcessScope | None = None
    close_error: Exception | None = None


class MachineSession(RemoteSession):
    """The session of a ``Machine``."""

    provider: ClassVar[str] = "machine"

    def __init__(self, machine: Machine) -> None:
        super().__init__()
        self.machine = machine

    def forward_to(
        self, destination: RelayDestination, port: int, tunnel_port: int, *, address: str = "127.0.0.1"
    ) -> None:
        self.machine.steps.append("forward")
        self.machine.destination, self.machine.listens = destination, (address, port)

    def limit_network(self, hosts: Sequence[str]) -> None:
        self.machine.steps.append("limit")
        self.machine.hosts = tuple(hosts)
        if (error := self.machine.answers.get("limit")) is not None:
            assert isinstance(error, Exception)
            raise error

    def execute(
        self, command: str, *, env: Mapping[str, str], timeout: float, stopped: threading.Event | None = None
    ) -> ProcessOutcome:
        step = next(
            (
                name
                for name in ("command -v dockerd", "docker build", "harbor run", "docker info", "iptables")
                if name in command
            ),
            command,
        )
        self.machine.steps.append(step)
        self.machine.commands.append((command, dict(env), timeout))
        if step == "harbor run" and self.machine.stopping is not None:
            assert stopped is not None and not stopped.is_set()
            self.machine.stopping.request_stop()
            assert stopped.wait(5)
            raise ProgramLaunchError("the command was killed")
        answer = self.machine.answers.get(step, ProcessOutcome(0, "", ""))
        if isinstance(answer, Exception):
            raise answer
        return answer

    def write_tree(self, directory: Path, remote: str) -> None:
        self.machine.steps.append("write")
        self.machine.task = {
            str(path.relative_to(directory)): path.read_text() for path in directory.rglob("*") if path.is_file()
        }

    def read_tree(self, remote: str, directory: Path, *, max_bytes: int, max_files: int) -> None:
        self.machine.steps.append("read")
        assert max_bytes == round_machine.MAX_LEFT_BYTES and max_files == round_machine.MAX_LEFT_FILES
        if isinstance(error := self.machine.answers.get("read"), Exception):
            raise error
        directory.mkdir()
        for relative, text in self.machine.left.items():
            path = directory / "job" / "trial" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def start(self, command: str, *, as_root: bool = False) -> None:
        assert as_root
        self.machine.steps.append("start")
        self.machine.commands.append((command, {}, 0.0))

    def close(self) -> None:
        self.machine.steps.append("close")
        if self.machine.close_error is not None:
            raise self.machine.close_error

    def write_file(self, path: str, data: bytes, *, as_root: bool = False) -> None:
        raise NotImplementedError

    def read_file(self, path: str) -> bytes:
        raise NotImplementedError

    def run(self, command: str, *, as_root: bool = False) -> None:
        raise NotImplementedError

    def public_url(self, port: int) -> str:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def launch(self, *args: object, **kwargs: object) -> ProcessOutcome:
        raise NotImplementedError


@dataclass(frozen=True)
class MachineExecutor(StandInRemoteExecutor):
    """A provider whose sandboxes are ``machine``, and which can limit their network."""

    provider: ClassVar[str] = "machine"
    provider_options: ClassVar[frozenset[str]] = frozenset({"image", "api_key"})
    image_option: ClassVar[str] = "image"
    limits_network: ClassVar[bool] = True

    image: str = "docker-and-harbor"
    machine: Machine = field(default_factory=Machine, compare=False)

    @classmethod
    def from_config(cls, section: Mapping[str, object], environ: Mapping[str, str]) -> Self:
        return cls(image=str(section.get("image", "")))

    def has_image(self) -> bool:
        return bool(self.image)

    def open(self) -> RemoteSession:
        self.machine.steps.append("open")
        self.machine.timeout_s, self.machine.owner = self.timeout_s, self.owner
        if isinstance(error := self.machine.answers.get("open"), Exception):
            raise error
        return MachineSession(self.machine)


#: ``tests.support.round_machines:MachineExecutor``, as a deployment names it.
MACHINE_PROVIDER = f"{__name__}:MachineExecutor"
