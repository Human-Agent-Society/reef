"""The scenario's committed snapshots as files: the head that a harness step builds on.

``ScenarioArtifactFiles`` reads the commit history and the artifact
repository of one scenario. It is what ``reef.train.harness_backend.job_values.CommittedArtifacts``
names: the harness backend reads its head tree through it, and the scenario
factory hands it to the recipe when it builds the trainers.
"""

from __future__ import annotations

from reef.artifact.artifact import Artifact, ArtifactNotFoundError
from reef.artifact.components import ScenarioComponents, TextFileTree
from reef.artifact.repository import Repository
from reef.control.trainers.trainer_types import record_component
from reef.core.snapshot import SnapshotRef
from reef.core.trainer_stores import TrainerStores
from reef.storage.scenario.store import ScenarioStore
from reef.train.harness_backend.job_values import ArtifactTextFiles, CommittedArtifacts


class ScenarioArtifactFiles(CommittedArtifacts):
    """One scenario's snapshots, read through its commit history and artifact repository.

    A component's head is its training start, as the scenario committer keeps
    it: the snapshot of the newest ``"train_from"`` or ``"sync"`` record for
    the component or of the newest training commit that made an artifact for
    it, whichever is later. An activation moves what serves, not the head, so a step builds on
    the latest tree it made even when the activation rule held that tree.
    Before any such record, and without a durable history, the head is the
    repository's current snapshot: the snapshot the scenario was created on, as
    the catalog lists it. ``stores`` says which component owns the records that name none; it is None in a scenario of
    one component.
    """

    def __init__(
        self,
        *,
        name: str,
        store: ScenarioStore,
        repository: Repository,
        components: ScenarioComponents,
        stores: TrainerStores | None = None,
    ) -> None:
        self.name = name
        self.store = store
        self.repository = repository
        self.components = components
        self.stores = stores

    def head(self, component: str) -> ArtifactTextFiles:
        history = self.store.history() if self.store.durable else ()
        starts = [record for record in history if record.sets_training_start]
        if self.stores is not None:
            starts = [record for record in starts if record_component(record, self.stores) == component]
        ref = starts[-1].snapshot if starts else self.repository.require_current_artifact()
        return self.files(ref, component)

    def artifact(self, artifact_id: str, component: str) -> ArtifactTextFiles:
        refs = [self.repository.start_artifact, self.repository.require_current_artifact()]
        refs.extend(record.snapshot for record in self.store.history())
        for ref in dict.fromkeys(refs):
            artifact = self.repository.snapshot(ref)
            selected = self.components.component_artifact(artifact, component)
            if selected.artifact_id == artifact_id:
                return ArtifactTextFiles(artifact_id, dict(TextFileTree().read_files(selected) or {}))
        raise ArtifactNotFoundError(
            f"scenario {self.name!r} has no artifact {artifact_id!r} of component {component!r}"
        )

    def files(self, ref: SnapshotRef, component: str) -> ArtifactTextFiles:
        """Return the selected component's ID and text files from a stored snapshot."""
        artifact = self.repository.snapshot(ref)
        selected = self.components.component_artifact(artifact, component)
        return ArtifactTextFiles(selected.artifact_id, dict(TextFileTree().read_files(selected) or {}))


def component_files(components: ScenarioComponents, artifact: Artifact, component: str) -> dict[str, str]:
    """``component``'s text files in ``artifact``, as the snapshot stores them: the harness source tree."""
    return dict(TextFileTree().read_files(components.component_artifact(artifact, component)) or {})


__all__ = ["ScenarioArtifactFiles", "component_files"]
