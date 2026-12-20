"""A training job bound to a store's data reader. The queue keeps only its serializable payload."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reef.core.training_request import SourceCounts
from reef.core.work.jobs import JobPayload, JobRequestSummary, JobSource
from reef.protocol.training import JobDataKind
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import JobDataRef


@dataclass(frozen=True)
class TrainingJob(JobSource):
    """One bounded training job: its data directory, the weights it starts from, and the backend's parameters.

    A value has a non-empty ``job_id``, a non-empty ``backend`` name, ``start``
    (the non-empty start: one that the component made, such as ``SavedCheckpoint.path``, or in a job that control
    queued the name of a snapshot, ``SnapshotStart.to_text``, which the training service replaces by the component's
    start of that snapshot before the component reads the job),
    ``data`` (the reference to the job data directory that the job trains, ``reef.storage.data.job_data``; a component
    that trains on Reef's host reads it with ``job.read_data()`` and cuts it into optimizer batches by its own batch
    size, and a component that runs the job elsewhere gives that place ``data_uri``),
    ``parameters``, a mapping that encodes as JSON, and ``scenario``, the non-empty name of the scenario whose
    trainer submits the job. The jobs of one scenario can run at the same time when the component has
    ``concurrent_jobs``; each starts from its own ``start``.
    ``request_id`` is the ID of the training request that the job trains, or None. Reef's job listing reads it; a
    component does not need it. ``component`` is the scenario component that the job trains, or None when the
    trainer names none. ``previous_job_id`` is the last job whose end the trainer committed, or None before the
    first: a component whose state advances also in a job that saves no checkpoint, such as a harness, continues the
    state after it. ``train_from_artifact_id`` is the artifact that ``start`` came from, or None when the trainer did
    not give it. Reef's job listing reads it; a component does not need it. ``model`` is the model that the
    scenario names, or None for a scenario that names none; a harness binds its runs to it.

    Reef makes the value and names the job with ``job_id_for``, so a retry of
    the same request has the same ID. A component reads it in ``submit``.
    """

    job_id: str
    backend: str
    start: str
    data: JobDataRef
    parameters: Mapping[str, Any] = field(default_factory=dict)
    scenario: str = field(kw_only=True)
    request_id: str | None = field(default=None, kw_only=True)
    component: str | None = field(default=None, kw_only=True)
    previous_job_id: str | None = field(default=None, kw_only=True)
    train_from_artifact_id: str | None = field(default=None, kw_only=True)
    model: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("TrainingJob.job_id must be a non-empty string")
        if not isinstance(self.scenario, str) or not self.scenario:
            raise ValueError("TrainingJob.scenario must be a non-empty string")
        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError("TrainingJob.backend must be a non-empty string")
        if not isinstance(self.start, str) or not self.start:
            raise ValueError("TrainingJob.start must be a non-empty string")
        if not isinstance(self.data, JobDataRef):
            raise TypeError("TrainingJob.data must be a JobDataRef")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("TrainingJob.parameters must be a mapping")
        for name in ("request_id", "component", "previous_job_id", "train_from_artifact_id", "model"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"TrainingJob.{name} must be a non-empty string or None")
        json.dumps(dict(self.parameters), allow_nan=False)

    @property
    def data_dir(self) -> Path:
        """The local job data directory: read it with ``read_data``. The first read copies it from a remote store."""
        return self.data.path

    def read_data(self) -> JobData:
        """The job's data, without a request: its samples in job order, each task with its local directory. The
        read copies the directory and the tasks' directories from a remote store when the host does not hold them."""
        return self.data.read()

    @property
    def data_uri(self) -> str:
        """The URI of the job data directory, which a component that runs a container mounts."""
        return self.data.uri

    @property
    def data_id(self) -> str:
        """The ``JobData.data_id`` of the job's data. Reading it copies nothing."""
        return self.data.data_id

    @property
    def sample_count(self) -> int:
        """The number of the job's samples. Reading it copies nothing."""
        return self.data.sample_count

    @property
    def kind(self) -> JobDataKind | None:
        """The kind of the job's samples, or None for a job without samples."""
        return self.data.kind

    def job_payload(self, request: JobRequestSummary | None, sources: SourceCounts) -> JobPayload:
        """Describe the data by reference. Only the local job keeps its reader."""
        return JobPayload(
            self.backend,
            self.start,
            self.data.to_dict(),
            dict(self.parameters),
            request,
            self.component,
            self.previous_job_id,
            self.train_from_artifact_id,
            self.model,
            sources,
        )
