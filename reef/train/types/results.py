from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from reef.artifact.artifact import Artifact


@dataclass(frozen=True)
class NoArtifactPublication:
    """The publication of a commit that publishes nothing. It has one value."""


@dataclass(frozen=True)
class SavedArtifactPublication:
    """The publication of a commit that publishes durable bytes.

    Values: ``artifact`` is the snapshot to publish, and ``component`` is None
    or the non-empty name of the snapshot component that ``artifact`` replaces;
    the committer carries the other components forward. Purpose:
    ``TrainingCommit.publication`` makes the value, and the scenario committer
    publishes it. The published version, not a runtime load ID, names it.
    """

    artifact: Artifact
    component: str | None = None


# A closed sum type, deliberately not a base class: an empty base would be
# instantiable and would leave every ``isinstance`` chain open, so a type
# checker could not prove a new member is handled everywhere it must be.
ArtifactPublication = NoArtifactPublication | SavedArtifactPublication


@dataclass(frozen=True)
class TrainingCommit:
    """One commit's worth of training: the trainer state to commit, its metrics and what it publishes.

    ``state`` is the trainer state the commit records, a mapping, or ``None``
    for a commit outside a training step that keeps the current state; a
    training step's result needs a mapping (``Trainer.prepare_commit``
    refuses ``None``). ``metrics`` is a mapping. ``artifact`` names the files to publish, or is ``None`` for a
    commit that publishes nothing, such as a job submission or a job's end. The checkpoint of a training job is an
    artifact of stored content (``Artifact.stored``), which the committer publishes by name; a tree that the
    committing process holds is an artifact with a local path.
    ``training_job_id`` names the training job the commit is about, if any. ``train_from`` is the ID of the artifact
    that the job's request named as its start, or ``None``: with it, ``artifact`` does not become the trainer's
    training start (``JobLoop.publish``). Only a commit that publishes an artifact has it.

    ``isolated`` is true for a candidate checkpoint with a named start. This excludes it from automatic
    activation. For other checkpoints the scenario's activation rule decides whether ``artifact`` serves.
    ``changed_kinds`` holds the harness node kinds that
    ``artifact`` changes from the tree it was trained from, and the rule reads
    it. It is empty for weights and for a commit that publishes nothing.

    ``component`` names the snapshot component ``artifact`` replaces. A scenario
    serving several components requires it; the committer carries the other
    components from the active selection. A flat scenario may leave
    it unset.
    """

    state: Mapping[str, Any] | None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    artifact: Artifact | None = None
    training_job_id: str | None = None
    train_from: str | None = None
    changed_kinds: frozenset[str] = frozenset()
    component: str | None = None
    isolated: bool = False

    def __post_init__(self) -> None:
        if self.state is not None and not isinstance(self.state, Mapping):
            raise TypeError("state must be a mapping or None")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        if self.component is not None:
            if not isinstance(self.component, str) or not self.component:
                raise ValueError("component must be a non-empty string or None")
            if self.artifact is None:
                raise ValueError("component names the artifact a step publishes; set artifact")
        if self.training_job_id is not None and (
            not isinstance(self.training_job_id, str) or not self.training_job_id
        ):
            raise ValueError("training_job_id must be a non-empty string or None")
        if self.train_from is not None and (
            not isinstance(self.train_from, str) or not self.train_from or self.artifact is None
        ):
            raise ValueError(
                "train_from must be a non-empty artifact ID on a commit that publishes an artifact, or None"
            )
        if not isinstance(self.isolated, bool) or (self.isolated and self.train_from is None):
            raise ValueError("isolated must be a boolean and requires train_from when true")
        if not isinstance(self.changed_kinds, frozenset) or any(
            not isinstance(kind, str) or not kind for kind in self.changed_kinds
        ):
            raise ValueError("changed_kinds must be a frozenset of non-empty kind names")
        if self.changed_kinds and self.artifact is None:
            raise ValueError("changed_kinds describe the artifact a step publishes; set artifact")

    @property
    def publication(self) -> ArtifactPublication:
        if self.artifact is not None:
            return SavedArtifactPublication(self.artifact, self.component)
        return NoArtifactPublication()
