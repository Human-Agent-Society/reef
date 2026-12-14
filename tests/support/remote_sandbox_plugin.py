"""A cloud sandbox provider that a deployment names by reference, for the tests of provider selection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Self

from reef.execution.sandbox.process import SandboxProgram
from reef.execution.sandbox.remote import RemoteExecutor, RemoteSession

#: The reference a deployment writes in ``sandbox.harness-runs.provider`` or ``sandbox.harness-agent.provider``.
STAND_IN_PROVIDER = "tests.support.remote_sandbox_plugin:StandInRemoteExecutor"


@dataclass(frozen=True)
class StandInRemoteExecutor(RemoteExecutor):
    """A third-party provider that starts no sandbox: it keeps the ``region`` option of the sandbox section."""

    provider: ClassVar[str] = "stand-in"
    provider_options: ClassVar[frozenset[str]] = frozenset({"region"})

    region: str = ""

    @classmethod
    def from_config(cls, section: Mapping[str, object], environ: Mapping[str, str]) -> Self:
        return cls(region=str(section.get("region", "")))

    def has_image(self) -> bool:
        return True

    def with_program(self, program: SandboxProgram, binary: str) -> Self:
        return self

    def open(self) -> RemoteSession:
        raise NotImplementedError("the stand-in provider starts no sandbox")

    def preflight(self) -> None:
        return None

    def reap(self) -> int:
        return 0
