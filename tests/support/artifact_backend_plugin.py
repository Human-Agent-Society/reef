"""Artifact backends that a deployment names in ``storage.artifact_backend``, for assembly tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from reef.artifact.backend import ArtifactBackend, RepositoryBackend, RepositoryBackendContext
from reef.artifact.memory import InMemoryRepositoryBackend


class MemoryArtifactBackend(ArtifactBackend):
    """In-memory scenario backends whose snapshots live under the context's cache directory."""

    def __init__(self, context: RepositoryBackendContext, *, label: str) -> None:
        super().__init__()
        self.context = context
        self.label = label
        self.archived: set[str] = set()

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
        return cls(context, label=str(config["label"]))

    def build_backend(self, scenario: str) -> InMemoryRepositoryBackend:
        return InMemoryRepositoryBackend(scenario, directory=self.context.cache_dir / "snapshots")

    def archive_persisted_registration(self, scenario: str) -> tuple[str, ...]:
        self.archived.add(scenario)
        return ()

    def has_archived_registration(self, scenario: str) -> bool:
        return scenario in self.archived


class RegisteredArtifactBackend(MemoryArtifactBackend):
    """A backend whose store holds the registrations of the scenarios that its ``registered`` setting names."""

    def __init__(self, context: RepositoryBackendContext, *, registered: tuple[str, ...]) -> None:
        super().__init__(context, label="registered")
        self.registered = registered

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
        return cls(context, registered=tuple(config["registered"]))

    def persisted_registrations(self) -> tuple[str, ...]:
        return self.registered


class UnreachableArtifactBackend(ArtifactBackend):
    """A backend whose store cannot be reached when the service starts."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
        raise ConnectionError(f"artifact store {Path(context.work_dir).name} is unreachable")

    def build_backend(self, scenario: str) -> InMemoryRepositoryBackend:
        raise NotImplementedError

    def has_archived_registration(self, scenario: str) -> bool:
        raise NotImplementedError


class TestArtifactBackend(ArtifactBackend):
    """The base of an artifact backend that a test makes directly. No deployment names it, and it archives no
    registration."""

    __test__ = False

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
        raise NotImplementedError("a test makes this backend directly")

    def has_archived_registration(self, scenario: str) -> bool:
        return False


class FixedArtifactBackend(TestArtifactBackend):
    """Gives the same backend for each scenario: a test's own ``RepositoryBackend`` in a dispatcher."""

    def __init__(self, backend: RepositoryBackend) -> None:
        super().__init__()
        self.backend = backend

    def build_backend(self, scenario: str) -> RepositoryBackend:
        return self.backend
