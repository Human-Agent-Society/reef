"""Provider-neutral experiment logging contracts for Reef scenarios."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.artifact.artifact import Artifact
from reef.core.artifact_selection import ArtifactSelection


@dataclass(frozen=True, slots=True)
class TrainingExperimentContext:
    """The training starts and run position known before one training commit.

    ``source_artifacts`` is an immutable, nonempty component-to-artifact-ID
    mapping. It names each trainer's start before the commit. ``commit_number``
    is the number that the commit takes in the scenario's commit history. The committer
    makes the context; experiment trackers use it to associate metrics.
    """

    scenario: str
    recipe: str
    commit_number: int
    source_artifacts: ArtifactSelection
    run_segment: int = 0
    run_step: int = 0
    backend: str | None = None
    backend_config: Mapping[str, Any] | None = None
    #: The snapshot component whose trainer made the step, when the scenario runs several trainers.
    component: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_artifacts, ArtifactSelection):
            raise TypeError("source_artifacts must be an ArtifactSelection")


@dataclass(frozen=True, slots=True)
class TrainingExperimentEvent:
    """One committed training result with the component training starts after it.

    ``produced_artifacts`` is an ``ArtifactSelection``. Only the changed
    component advances; a step without an artifact keeps its previous start.
    ``checkpoint`` is the snapshot that the commit published, bound to the scenario's repository and not made
    local, or None for a commit that published none. A tracker that uploads a checkpoint's files makes it local
    (``Artifact.materialize``), which reads them from the artifact store, and takes the directory of
    ``context.component``.
    Commit observers make these events; trackers record their IDs and metrics.
    """

    context: TrainingExperimentContext
    produced_artifacts: ArtifactSelection
    metrics: Mapping[str, Any]
    outcome: str
    training_job_id: str | None = None
    checkpoint: Artifact | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.produced_artifacts, ArtifactSelection):
            raise TypeError("produced_artifacts must be an ArtifactSelection")
        if self.checkpoint is not None and not isinstance(self.checkpoint, Artifact):
            raise TypeError("checkpoint must be an Artifact or None")


@dataclass(frozen=True, slots=True)
class TrainFromExperimentEvent:
    """A committed new training start, which ends one training-curve segment and opens the next.

    ``commit_number`` is the commit number of the ``"train_from"`` commit, which numbers the
    next segment, and ``run_segment`` is the segment it ends.
    ``start_artifacts`` is the complete ``ArtifactSelection`` of training starts
    after the change. Only the selected component changes. ``component`` names
    the trainer in a scenario of several components.
    The commit observer makes the value and the tracker reads it in
    :meth:`ExperimentTracker.record_train_from`.
    """

    scenario: str
    recipe: str
    commit_number: int
    run_segment: int
    start_artifacts: ArtifactSelection
    component: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.start_artifacts, ArtifactSelection):
            raise TypeError("start_artifacts must be an ArtifactSelection")


@dataclass(frozen=True, slots=True)
class ExperimentRun:
    """The run of an experiment tracker that records the training of one scenario segment.

    Values: ``tracker`` names the tracker, such as ``"wandb"``; ``project`` and ``run_id`` name the run in it.
    These three are non-empty strings. ``entity`` is the tracker's account or team, and ``url`` the run's web page;
    each is None or a non-empty string, None when the tracker does not know it.

    Purpose: ``ExperimentTracker.experiment_run`` makes it. Control writes ``to_dict()`` into the work item of
    each training job that the run records (``reef.train.service.worker.JobExperimentRecorder``), and the job listing
    reads it back with ``from_dict``.
    """

    tracker: str
    project: str
    run_id: str
    entity: str | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        for value, name in ((self.tracker, "tracker"), (self.project, "project"), (self.run_id, "run_id")):
            if not isinstance(value, str) or not value:
                raise ValueError(f"an experiment run's {name} is a non-empty string")
        for optional, name in ((self.entity, "entity"), (self.url, "url")):
            if optional is not None and (not isinstance(optional, str) or not optional):
                raise ValueError(f"an experiment run's {name} is a non-empty string or None")

    def to_dict(self) -> dict[str, str | None]:
        """The run as ``{tracker, project, entity, run_id, url}``; ``from_dict`` of the result is an equal value."""
        return {
            "tracker": self.tracker,
            "project": self.project,
            "entity": self.entity,
            "run_id": self.run_id,
            "url": self.url,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ExperimentRun:
        """Read the object that ``to_dict`` wrote; ``ValueError`` for another key set or a malformed value."""
        keys = {"tracker", "project", "entity", "run_id", "url"}
        if set(value) != keys:
            raise ValueError(f"an experiment run has the keys {sorted(keys)}, not {sorted(value)}")
        tracker, project, run_id = value["tracker"], value["project"], value["run_id"]
        entity, url = value["entity"], value["url"]
        if not isinstance(tracker, str) or not isinstance(project, str) or not isinstance(run_id, str):
            raise ValueError("an experiment run's tracker, project and run_id are strings")
        if (entity is not None and not isinstance(entity, str)) or (url is not None and not isinstance(url, str)):
            raise ValueError("an experiment run's entity and url are strings or None")
        return cls(tracker, project, run_id, entity, url)


class ExperimentLogger:
    """Scenario-scoped, provider-neutral metric logger.

    Recipe and stage code choose a namespace but never import a concrete
    tracking SDK. Implementations must isolate provider failures internally;
    observability is never part of a scenario's update transaction.
    """

    def log(self, metrics: Mapping[str, Any], *, namespace: str) -> None:
        return None


class NullExperimentLogger(ExperimentLogger):
    """No-op logger used when experiment tracking is disabled."""


class ExperimentTracker:
    """Process-level provider that binds scenario loggers and commit events.

    Implementations must treat tracking as a side effect. The storage observer
    isolates event failures, and commit preparation isolates correlation failures,
    so tracking never becomes part of the durable update transaction.
    """

    @property
    def operational_metrics_enabled(self) -> bool:
        """Whether the dispatcher should periodically sample operational metrics."""
        return False

    def bind_scenario(
        self,
        *,
        scenario: str,
        recipe: str,
        source_artifacts: ArtifactSelection,
        run_segment: int,
    ) -> ExperimentLogger:
        return NullExperimentLogger()

    def correlation_metrics(self, context: TrainingExperimentContext) -> Mapping[str, Any]:
        return {}

    def experiment_run(self, context: TrainingExperimentContext) -> ExperimentRun | None:
        """The run that records the training of ``context``, when this tracker has it open in this process; None
        otherwise. The default tracker records nothing, so it returns None."""
        return None

    def record(self, event: TrainingExperimentEvent) -> None:
        return None

    def record_train_from(self, event: TrainFromExperimentEvent) -> None:
        return None

    def close(self) -> None:
        pass


class NullExperimentTracker(ExperimentTracker):
    """No-op tracker used when experiment tracking is disabled."""


__all__ = [
    "ExperimentLogger",
    "ExperimentRun",
    "ExperimentTracker",
    "NullExperimentLogger",
    "NullExperimentTracker",
    "TrainFromExperimentEvent",
    "TrainingExperimentContext",
    "TrainingExperimentEvent",
]
