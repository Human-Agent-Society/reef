"""Checkpoints and progress reported by a training component."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

JobState = Literal["running", "finished", "failed"]


@dataclass(frozen=True)
class TrainingAttempt:
    """One dispatch of a training job within a backend's run scope.

    Values: the queue's job ID, creation sequence and attempt number. A retry advances the attempt
    number. Recreating a retained or deleted job ID gets a new creation sequence.

    Purpose: a recoverable training component binds external work and stop requests to this identity.
    """

    job_id: str
    created_sequence: int
    attempt_count: int


@dataclass(frozen=True)
class SavedCheckpoint:
    """A checkpoint a job saved: the step that saved it, where it is, what Reef publishes of it, and its metrics.

    ``step`` is a non-negative int, counted within the job. ``path`` is a
    non-empty directory path as the component wrote it, which a later job
    can start from. ``metrics`` is the backend's telemetry for the training that led to this
    checkpoint, a mapping that encodes as JSON, which Reef records without
    reading.

    Exactly one of ``artifact_path`` and ``content`` is a non-empty string, and the other is None:

    - In the value that a component makes, ``artifact_path`` is the local directory that Reef publishes as a
      snapshot: the weights that serving loads, without the training state that only the component reads (for
      example ``path`` itself, or its Hugging Face export). The component does not change the directory after it
      reports the checkpoint. ``changed_parts`` is empty.
    - In the value that the training service writes into the jobs queue, ``content`` is the name under which
      the training service stored the files of that directory in the artifact store of the job's scenario
      (``StoredContents.store``), and ``changed_parts`` is ``TrainingComponent.changed_parts`` of the
      checkpoint, a frozenset of non-empty strings.

    A component makes the first value; ``TrainingJobWorker`` makes the second of it, and ``JobLoop`` reads the
    second: control commits the checkpoint by ``content`` and reads no path of the training service.
    """

    step: int
    path: str
    artifact_path: str | None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    changed_parts: frozenset[str] = frozenset()
    content: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.step, int) or isinstance(self.step, bool) or self.step < 0:
            raise ValueError("SavedCheckpoint.step must be a non-negative int")
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("SavedCheckpoint.path must be a non-empty string")
        named = [value for value in (self.artifact_path, self.content) if value is not None]
        if len(named) != 1 or not isinstance(named[0], str) or not named[0]:
            raise ValueError("SavedCheckpoint names exactly one of artifact_path and content, a non-empty string")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("SavedCheckpoint.metrics must be a mapping")
        if not isinstance(self.changed_parts, frozenset) or not all(
            isinstance(part, str) and part for part in self.changed_parts
        ):
            raise TypeError("SavedCheckpoint.changed_parts must be a frozenset of non-empty strings")
        json.dumps(dict(self.metrics), allow_nan=False)


@dataclass(frozen=True)
class JobStatus:
    """What a component reports about one job.

    ``job_id`` is the job's non-empty ID. ``state`` is ``running``,
    ``finished`` or ``failed``. ``checkpoints`` are the checkpoints saved so
    far, in increasing step order; once ``state`` is not ``running``, the list
    is complete. ``metrics`` is the backend's telemetry, a mapping that encodes
    as JSON, which Reef records without reading. ``error`` is a non-empty
    string exactly when the job failed. A finished job without checkpoints
    trained nothing, for example because its objective skipped the job's data.
    ``TrainingComponent.status`` makes the value; ``JobLoop.poll`` reads it.
    """

    job_id: str
    state: JobState
    checkpoints: tuple[SavedCheckpoint, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("JobStatus.job_id must be a non-empty string")
        if self.state not in ("running", "finished", "failed"):
            raise ValueError(f"JobStatus.state must be running, finished or failed, got {self.state!r}")
        if (self.error is not None) != (self.state == "failed"):
            raise ValueError("JobStatus.error must be set exactly when the job failed")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise ValueError("JobStatus.error must be a non-empty string")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("JobStatus.metrics must be a mapping")
        json.dumps(dict(self.metrics), allow_nan=False)
        if not all(isinstance(checkpoint, SavedCheckpoint) for checkpoint in self.checkpoints):
            raise TypeError("JobStatus.checkpoints must hold SavedCheckpoint values")
        steps = [checkpoint.step for checkpoint in self.checkpoints]
        if steps != sorted(set(steps)):
            raise ValueError("JobStatus.checkpoints must be in increasing step order")
