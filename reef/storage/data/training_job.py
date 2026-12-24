"""A training job bound to a store's data reader. The queue keeps only its serializable payload."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from reef.core.training_request import SourceCounts
from reef.core.work.jobs import JobPayload, JobRequestSummary, JobSource
from reef.storage.data.job_data import JobDataRef


@dataclass(frozen=True)
class TrainingJob(JobSource):
    """One bounded training job: its data directory, the weights it starts from, and the backend's parameters.

    The strings ``job_id``, ``backend``, ``start`` and ``scenario`` are non-empty. They identify the job, its
    backend, its starting weights and the scenario whose trainer submits it. Control queues a snapshot name
    (``SnapshotStart.to_text``). The training service replaces it with the component's start for that snapshot,
    such as ``SavedCheckpoint.path``. Concurrent jobs each have their own start.

    ``data`` is a ``JobDataRef``. A local backend reads ``job.data.read()`` and divides the samples into optimizer
    batches. A remote backend can mount ``job.data.uri``. The ``parameters`` mapping must encode as JSON without
    non-finite numbers.

    Each remaining field is either None or a non-empty string. None means the corresponding value is absent.
    The job listing uses ``request_id`` for the training request and ``train_from_artifact_id`` for the artifact
    that supplied the start. The trainer names the scenario component in ``component``. A harness binds its runs
    to ``model`` and can continue state from ``previous_job_id``, the last job whose end the trainer committed,
    even if that job saved no checkpoint.

    Reef makes the value and names the job: ``request_job_id`` for the job of a request, so a retry of the same
    request has the same ID, and ``job_id_for`` for data without a request. A component reads it in ``submit``.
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

    def job_payload(self, request: JobRequestSummary | None, sources: SourceCounts) -> JobPayload:
        """Return the queue payload with the supplied request summary and source counts.

        Copy the job's backend, start, parameters, component, previous job ID, source artifact ID and model.
        Encode the data reference without its reader. The queue item carries the job ID and scenario separately.
        """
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
