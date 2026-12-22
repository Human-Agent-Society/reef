"""A repository backend of code outside Reef serves a scenario with a durable commit history."""

from collections.abc import Mapping

import pytest
from tests.support.artifact_backend_plugin import FixedArtifactBackend

from reef.artifact.artifact import Artifact
from reef.artifact.backend import RepositoryBackend, StoredFiles
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.core.snapshot import SnapshotRef
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class IncompleteBackend(RepositoryBackend):
    """A custom backend that implements every abstract method but ``commit_snapshot``."""

    def __init__(self, delegate: InMemoryRepositoryBackend) -> None:
        self.delegate = delegate
        self.contents = delegate.contents

    def resolve_snapshot(self, revision: str) -> SnapshotRef:
        return self.delegate.resolve_snapshot(revision)

    def artifact_snapshot(self, artifact_id: str) -> SnapshotRef:
        return self.delegate.artifact_snapshot(artifact_id)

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
        dispatcher = assemble_dispatcher(
            backend_factory=FixedArtifactBackend(backend),
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
        ).start()
        try:
            scenario = dispatcher.lifecycle.registry.get_or_create("math")
            assert scenario.store.durable
            assert scenario.repository.require_current_artifact() == backend.current()
        finally:
            dispatcher.close()
