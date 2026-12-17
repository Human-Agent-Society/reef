"""Snapshot starts and the files a local training job needs after a restart."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.protocol.snapshot import RootSource
from reef.protocol.training.jobs import JobPayload, JobStatus, SavedCheckpoint

#: The first characters of a start that names a snapshot (``SnapshotStart.to_text``). No component's own start
#: begins with them.
SNAPSHOT_START_PREFIX = "snapshot:"


#: The submitted job, which a restarted component resumes from.
JOB_FILE = "job.json"
#: The job's end: its state, metrics and error. A job without it has not ended.
RESULT_FILE = "result.json"
#: The checkpoints a job saved so far, in step order.
CHECKPOINTS_FILE = "checkpoints.json"


@dataclass(frozen=True)
class SnapshotStart:
    """A job's start that names a snapshot of the job's scenario, for the training service to resolve.

    Values: ``revision`` is the non-empty revision of the snapshot. ``root`` is the ``RootSource`` of the job's
    component when the snapshot is the scenario's root and the job is the first of a new trainer; else None, for a
    snapshot that a ``train-from`` or a request's ``train_from`` names.

    ``to_text()`` is ``SNAPSHOT_START_PREFIX`` and the value as JSON; ``from_text`` of it is an equal value.
    ``from_text(text)`` is None for a text without the prefix, which is a component's own start, and raises
    ``ValueError`` for a text with the prefix that ``to_text`` did not write.

    Purpose: control's ``reef.train.service.worker.JobQueueComponent`` makes the text as the start of a job. The
    training service reads it when it takes the job (``reef.train.service.worker.resolved_job``): it gives the job's
    component of the snapshot to ``TrainingComponent.root_start`` (with ``root``) or ``import_start``.
    """

    revision: str
    root: RootSource | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.revision, str) or not self.revision:
            raise ValueError("SnapshotStart.revision must be a non-empty string")
        if self.root is not None and not isinstance(self.root, RootSource):
            raise TypeError("SnapshotStart.root must be a RootSource or None")

    def to_text(self) -> str:
        value = {"revision": self.revision, "root": None if self.root is None else self.root.to_dict()}
        return SNAPSHOT_START_PREFIX + json.dumps(value, separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_text(cls, text: str) -> SnapshotStart | None:
        if not text.startswith(SNAPSHOT_START_PREFIX):
            return None
        value = json.loads(text.removeprefix(SNAPSHOT_START_PREFIX))
        if not isinstance(value, dict) or set(value) != {"revision", "root"}:
            raise ValueError(f"a snapshot start holds revision and root, not {text!r}")
        return cls(value["revision"], None if value["root"] is None else RootSource.from_dict(value["root"]))


@dataclass(frozen=True)
class Submission:
    """One local job description for a worker without a data store.

    The payload describes a job without request details or source counts.
    The scenario and optional request ID are nonempty strings. The path names
    the local data directory and task paths follow sample order. The job
    directory supplies the job ID and the component supplies the backend.
    """

    payload: JobPayload
    scenario: str
    request_id: str | None
    path: Path
    task_paths: tuple[Path, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.payload, JobPayload) or self.payload.request is not None or self.payload.sources:
            raise ValueError("a local job holds a payload without a request or source counts")
        if not isinstance(self.scenario, str) or not self.scenario:
            raise ValueError("TrainingJob.scenario must be a non-empty string")
        if self.request_id is not None and (not isinstance(self.request_id, str) or not self.request_id):
            raise ValueError("TrainingJob.request_id must be a non-empty string or None")
        if not isinstance(self.path, Path):
            raise TypeError("LocalJobData.path must be a Path")
        if not isinstance(self.task_paths, tuple) or not all(isinstance(path, Path) for path in self.task_paths):
            raise TypeError("LocalJobData.task_paths must be a tuple of Path")

    def to_dict(self) -> dict[str, object]:
        """Store the local copies alongside the data reference."""
        job = self.payload
        return {
            "scenario": self.scenario,
            "start": job.start,
            "data": {**job.data, "path": str(self.path), "task_paths": [str(path) for path in self.task_paths]},
            "parameters": dict(job.parameters),
            "request_id": self.request_id,
            "component": job.component,
            "previous_job_id": job.previous_job_id,
            "train_from_artifact_id": job.train_from_artifact_id,
            "model": job.model,
        }

    @classmethod
    def from_dict(cls, backend: str, submitted: Mapping[str, Any]) -> Submission:
        """Restore a job. Older submissions omit the optional identifiers and model."""
        data = dict(submitted["data"])
        path = Path(data.pop("path"))
        paths = tuple(Path(item) for item in data.pop("task_paths"))
        payload = JobPayload(
            backend,
            submitted["start"],
            data,
            submitted["parameters"],
            component=submitted.get("component"),
            previous_job_id=submitted.get("previous_job_id"),
            train_from_artifact_id=submitted.get("train_from_artifact_id"),
            model=submitted.get("model"),
        )
        return cls(payload, submitted["scenario"], submitted.get("request_id"), path, paths)


def encode_checkpoints(saved: tuple[SavedCheckpoint, ...]) -> dict[str, object]:
    """Store local checkpoint paths in step order."""
    return {
        "checkpoints": [
            {"step": item.step, "path": item.path, "artifact_path": item.artifact_path, "metrics": dict(item.metrics)}
            for item in saved
        ]
    }


def decode_checkpoints(value: Mapping[str, Any] | None) -> tuple[SavedCheckpoint, ...]:
    """An absent checkpoint file means the job has saved no checkpoints."""
    if value is None:
        return ()
    return tuple(
        SavedCheckpoint(entry["step"], entry["path"], entry["artifact_path"], entry["metrics"])
        for entry in value["checkpoints"]
    )


def encode_result(metrics: Mapping[str, object], *, error: str | None = None) -> dict[str, object]:
    """Only failed jobs store an error."""
    if error is None:
        return {"state": "finished", "metrics": dict(metrics)}
    return {"state": "failed", "metrics": dict(metrics), "error": error}


def decode_result(job_id: str, checkpoints: tuple[SavedCheckpoint, ...], result: Mapping[str, Any]) -> JobStatus:
    """Combine the final result and checkpoint files for a job."""
    return JobStatus(job_id, result["state"], checkpoints, metrics=result["metrics"], error=result.get("error"))
