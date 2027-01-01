"""Training publications which require automatic evaluation, ordered within each scenario."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from reef.storage.scenario.commits import CommitRecord

AUTOMATIC_START_PREFIX = "reef-automatic:"
PENDING_EVALUATIONS = "pending-automatic-evaluations"


@dataclass(frozen=True)
class NewArtifact:
    """An artifact that a training commit published: the scenario, the artifact's ID, the component whose artifact
    it is (None for a scenario with one component), and ``revision``, the storage revision of the commit's snapshot.

    ``NewArtifacts`` makes it. ``ArtifactEvaluations`` evaluates it with the scenario's settings when the commit
    made the artifact, and skips a component that the snapshot carried from an earlier commit.
    """

    scenario: str
    artifact_id: str
    component: str | None
    revision: str
    commit_number: int | None = None

    @property
    def key(self) -> str:
        """Ordered state document key within one scenario generation."""
        if self.commit_number is None:
            raise ValueError("a pending evaluation must name its training commit")
        return f"{self.commit_number:020}/{self.component or ''}"

    @classmethod
    def published(cls, commit: CommitRecord) -> tuple[Self, ...]:
        """The automatic evaluation candidates announced by a training commit."""
        # Only training makes the artifacts that Reef evaluates on its own: an activation or a new training start
        # names one that exists, and a person who imports an artifact decides what to do with it.
        if not commit.trained_artifact or commit.isolated:
            return ()
        revision = commit.snapshot.revision
        selected = commit.artifact_ids
        if selected is None:
            # A recovered local snapshot has no catalog artifact to evaluate.
            return ()
        names = tuple(selected) if commit.component is None else (commit.component,)
        made = []
        for name in names:
            component = None if len(selected) == 1 and commit.component is None else name
            made.append(cls(commit.scenario, selected[name], component, revision, commit.commit_number))
        return tuple(made)
