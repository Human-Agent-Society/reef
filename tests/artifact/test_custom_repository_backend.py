"""A repository backend of code outside Reef serves a scenario with a durable commit history."""

from collections.abc import Mapping
from pathlib import Path

import pytest
from tests.support.artifact_backend_plugin import FixedArtifactBackend

from reef.artifact import Artifact, InMemoryRepositoryBackend, RepositoryBackend, SnapshotRef
from reef.artifact.repository import StoredFiles
from reef.control.dispatcher import build_default_dispatcher
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class IncompleteBackend(RepositoryBackend):
    """A custom backend that implements every abstract method but ``commit_snapshot``."""

    def __init__(self, delegate: InMemoryRepositoryBackend) -> None:
        self.delegate = delegate

    def resolve_snapshot(self, revision: str) -> SnapshotRef:
        return self.delegate.resolve_snapshot(revision)

    def artifact_snapshot(self, artifact_id: str) -> SnapshotRef:
        return self.delegate.artifact_snapshot(artifact_id)

    def bind_artifact_id(self, artifact_id: str, ref: SnapshotRef) -> None:
        self.delegate.bind_artifact_id(artifact_id, ref)

    def register(self, root: Artifact, *, metadata: Mapping[str, object]) -> SnapshotRef:
        return self.delegate.register(root, metadata=metadata)

    def metadata(self) -> Mapping[str, object] | None:
        return self.delegate.metadata()

    def current(self) -> SnapshotRef:
        return self.delegate.current()

    def materialize(self, ref: SnapshotRef) -> Artifact:
        return self.delegate.materialize(ref)

    def publish(self, artifact: Artifact, *, expected_parent: SnapshotRef, advance_head: bool = True) -> SnapshotRef:
        return self.delegate.publish(artifact, expected_parent=expected_parent, advance_head=advance_head)

    def store_content(self, name: str, directory: Path) -> None:
        self.delegate.store_content(name, directory)

    def materialize_content(self, name: str) -> Path:
        return self.delegate.materialize_content(name)

    def discard_content(self, name: str) -> None:
        self.delegate.discard_content(name)

    def discard_all_content(self) -> None:
        self.delegate.discard_all_content()

    def publish_parts(
        self,
        parts: Mapping[str | None, StoredFiles],
        *,
        metadata: Mapping[str, object],
        expected_parent: SnapshotRef,
        advance_head: bool,
    ) -> SnapshotRef:
        return self.delegate.publish_parts(
            parts, metadata=metadata, expected_parent=expected_parent, advance_head=advance_head
        )


class DelegatingBackend(IncompleteBackend):
    """A custom backend that passes each call to an in-memory backend."""

    def commit_snapshot(self, ref: SnapshotRef, *, expected_parent: SnapshotRef) -> None:
        self.delegate.commit_snapshot(ref, expected_parent=expected_parent)


def test_backend_requires_a_commit_implementation():
    with pytest.raises(TypeError, match="commit_snapshot"):
        IncompleteBackend(InMemoryRepositoryBackend("math"))  # type: ignore[abstract]


def test_custom_backend_can_create_and_recover_scenario_with_commit_log(tmp_path):
    backend = DelegatingBackend(InMemoryRepositoryBackend("math"))
    for _ in range(2):
        dispatcher = build_default_dispatcher(
            backend_factory=FixedArtifactBackend(backend),
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
        )
        try:
            scenario = dispatcher.get_or_create_scenario("math")
            assert scenario.store.durable
            assert scenario.current_snapshot() == backend.current()
        finally:
            dispatcher.close()


class OldContractBackend(DelegatingBackend):
    """A backend of the old contract: ``bind_artifact_id`` returns the earlier binding and checks no content."""

    def bind_artifact_id(self, artifact_id: str, ref: SnapshotRef) -> None:
        return ref  # type: ignore[return-value]


def test_a_backend_of_the_old_binding_contract_is_refused_and_binds_nothing_unseen(tmp_path, monkeypatch):
    from reef.artifact import repository

    backend = OldContractBackend(InMemoryRepositoryBackend("math"))
    monkeypatch.setattr(repository, "artifact_components", lambda snapshot: ("weights-1",))
    snapshot = Artifact.local(tmp_path)
    with pytest.raises(TypeError, match=r"OldContractBackend\.bind_artifact_id returned"):
        backend.bind_artifact_ids(snapshot)
