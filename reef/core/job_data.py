"""The data of one training job, the trajectories and tasks that Reef gives a training component, and its outcome.

Reef submits one training job for each ``JobData`` value. The training
framework cuts the value's items into its own optimizer batches. When the job
ends, its ``JobOutcome`` is what the training pipeline learns about it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from reef.protocol.samples import (
    FILES_DIGEST_PATTERN,
    SAMPLE_KINDS,
    Sample,
    SampleKind,
    TaskFiles,
    TaskSample,
    TrajectorySample,
    check_record_ids,
    sample_from_dict,
    sample_to_dict,
)
from reef.protocol.training.requests import TrainingRequest


@dataclass(frozen=True)
class WrittenSamples:
    """The samples of one job that its ``JobData`` does not hold, because they are already in its data directory.

    Values: ``kind`` is the one kind of every sample, or None when the job has no sample. ``count`` is their
    number, a non-negative int, and it is 0 exactly when ``kind`` is None.

    Purpose: the training pipeline sets ``JobData.written_samples`` when it writes a job's samples in batches, so
    that it holds one batch and not the job (``reef.control.trainers.pipeline``). ``Jobs.job_parameters`` reads the kind
    from it, since it cannot read the samples.
    """

    kind: SampleKind | None
    count: int

    def __post_init__(self) -> None:
        if self.kind is not None and self.kind not in SAMPLE_KINDS:
            raise ValueError(f"WrittenSamples.kind must be one of {SAMPLE_KINDS} or None")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError("WrittenSamples.count must be a non-negative int")
        if (self.count == 0) != (self.kind is None):
            raise ValueError("WrittenSamples.count is 0 exactly when its kind is None")

    def to_dict(self) -> dict[str, Any]:
        """``{kind, count}``: the value as JSON values, which ``JobData.to_dict`` holds under ``written_samples``."""
        return {"kind": self.kind, "count": self.count}


@dataclass(frozen=True)
class JobData:
    """The data of one training job: an ID, the samples in order, and the training request, if any.

    Values: ``data_id`` is the ID that the training pipeline assigns,
    ``<scenario>:data:<number>`` for automatic data and
    ``<scenario>:request:<request id>`` for a request's data.
    ``samples`` is a tuple of ``TrajectorySample`` and ``TaskSample`` values in
    the order of the jobs class; it can be empty, for a harness step
    that runs a request with no held samples. ``request`` is the training request that
    the data carries, or None. The constructor refuses other sample types.
    ``written_samples`` is None for data that holds its samples. Otherwise the samples are in the job's data
    directory already, ``samples`` is empty, and it describes them (``WrittenSamples``): only the training
    pipeline writes a job's samples in batches, and only for a stage that builds job data in batches.
    Purpose: ``Jobs.make_job_data`` makes it, and the training component
    (``TrainingJob.data``) or the harness backend reads it. The consuming
    algorithm decides which sample kinds it supports and refuses the others
    explicitly.

    One job's data holds samples of one kind: ``Jobs.job_parameters`` and the job data directory refuse data
    with both trajectories and tasks. The component reads the samples from that directory
    (``reef.storage.data.job_data``), so they must hold only JSON values (``to_dict``).
    """

    data_id: str
    samples: tuple[Sample, ...] = ()
    request: TrainingRequest | None = field(default=None, kw_only=True)
    written_samples: WrittenSamples | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.data_id, str) or not self.data_id:
            raise ValueError("JobData.data_id must be a non-empty string")
        if self.request is not None and not isinstance(self.request, TrainingRequest):
            raise TypeError("JobData.request must be a TrainingRequest or None")
        if not isinstance(self.samples, tuple):
            raise TypeError("JobData.samples must be a tuple")
        for index, sample in enumerate(self.samples):
            if not isinstance(sample, (TrajectorySample, TaskSample)):
                raise TypeError(f"JobData.samples[{index}] must be a TrajectorySample or TaskSample")
        if self.written_samples is not None:
            if not isinstance(self.written_samples, WrittenSamples):
                raise TypeError("JobData.written_samples must be a WrittenSamples or None")
            if self.samples:
                raise ValueError("JobData holds its samples or names the written ones, not both")

    @property
    def sample_count(self) -> int:
        """The number of samples of the job, whether the data holds them or names the written ones."""
        return self.written_samples.count if self.written_samples is not None else len(self.samples)

    @property
    def sample_kind(self) -> SampleKind | None:
        """The one kind of the job's samples, or None when it has none; ``ValueError`` for data that holds both."""
        if self.written_samples is not None:
            return self.written_samples.kind
        kinds: set[SampleKind] = {
            "task" if isinstance(sample, TaskSample) else "trajectory" for sample in self.samples
        }
        if len(kinds) > 1:
            raise ValueError(f"job data {self.data_id!r} holds both trajectories and tasks")
        return next(iter(kinds), None)

    def to_dict(self) -> dict[str, Any]:
        """The value as JSON values; ``from_dict`` reads them back to an equal value.

        Precondition: every trajectory, every task's ``metadata`` and the
        request hold only JSON values (strings, finite numbers, booleans,
        None, lists, and objects with string keys). The result holds the same
        values, so it is JSON exactly when the precondition holds.
        """
        samples = [sample_to_dict(sample) for sample in self.samples]
        value: dict[str, Any] = {"data_id": self.data_id, "samples": samples, "request": self.request_to_dict()}
        if self.written_samples is not None:
            value["written_samples"] = self.written_samples.to_dict()
        return value

    def request_to_dict(self) -> dict[str, Any] | None:
        """The training request as JSON values, as ``to_dict`` holds it under ``request``; None without a request.

        A caller that names the data without its samples, such as the identity of a training job
        (``reef.control.trainers.job_loop.JobLoop.job_id``), reads the request with it and holds no sample.
        """
        if self.request is None:
            return None
        return {"id": self.request.id, **self.request.to_json()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> JobData:
        """Read the value that ``to_dict`` wrote.

        Raise ``ValueError`` for a malformed value: a missing key, a value of
        the wrong type, an unknown sample kind, or a sample or request that fails
        its own checks.
        """
        try:
            samples = [sample_from_dict(entry) for entry in value["samples"]]
            request_value = value["request"]
            request = (
                None
                if request_value is None
                else TrainingRequest.from_json(request_value, request_id=request_value["id"])
            )
            written = value.get("written_samples")
            return cls(
                value["data_id"],
                tuple(samples),
                request=request,
                written_samples=None if written is None else WrittenSamples(written["kind"], written["count"]),
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed job data: {exc!r}") from exc


def trajectories(data: JobData) -> tuple[TrajectorySample, ...]:
    """Read the ATIF trajectory samples in the data's order; task samples require a rollout-capable algorithm.

    ``TypeError`` for a sample of another kind: the function does not filter mixed data.
    """
    found: list[TrajectorySample] = []
    for index, sample in enumerate(data.samples):
        if not isinstance(sample, TrajectorySample):
            raise TypeError(
                f"this algorithm requires trajectories; unsupported sample {index}: {type(sample).__name__}"
            )
        found.append(sample)
    return tuple(found)


def trajectory_groups(data: JobData) -> tuple[tuple[TrajectorySample, ...], ...]:
    """Read explicit, contiguous comparison groups without reordering trajectory rows.

    ``ValueError`` for a trajectory without a ``group_id``, and for a group whose trajectories are not contiguous.
    ``TypeError`` for a sample that is not a trajectory (``trajectories``).
    """
    groups: dict[str, list[TrajectorySample]] = {}
    previous: str | None = None
    for item in trajectories(data):
        if item.group_id is None:
            raise ValueError("group-relative training requires a group_id on every trajectory")
        if item.group_id in groups and item.group_id != previous:
            raise ValueError("comparison group trajectories must be contiguous")
        groups.setdefault(item.group_id, []).append(item)
        previous = item.group_id
    return tuple(tuple(group) for group in groups.values())


@dataclass(frozen=True)
class JobOutcome:
    """How one training job ended.

    Values: ``job_id`` and ``backend`` (the training component's name) are non-empty strings; ``event`` is
    ``finished`` or ``failed``; ``metrics`` is the component's telemetry for the whole job, a mapping that
    encodes as JSON and that Reef records without reading, such as a task job's ``rollout_rewards``;
    ``error`` is a non-empty string exactly when ``event`` is ``failed``. Purpose: the weight trainer's job
    loop makes it when it commits a job's end and keeps the last one in its state; the trainer's record selection gives it to
    the samples class's stage (``SampleStage.job_ended``).
    """

    job_id: str
    backend: str
    event: Literal["finished", "failed"]
    metrics: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        for name, value in (("job_id", self.job_id), ("backend", self.backend)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"JobOutcome.{name} must be a non-empty string")
        if self.event not in ("finished", "failed"):
            raise ValueError(f"JobOutcome.event must be finished or failed, got {self.event!r}")
        if (self.error is not None) != (self.event == "failed"):
            raise ValueError("JobOutcome.error must be set exactly when the job failed")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise ValueError("JobOutcome.error must be a non-empty string")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("JobOutcome.metrics must be a mapping")
        metrics = dict(self.metrics)
        json.dumps(metrics, allow_nan=False)
        object.__setattr__(self, "metrics", metrics)

    def to_dict(self) -> dict[str, Any]:
        """The value as a JSON object; ``from_dict`` of the result is an equal value."""
        value: dict[str, Any] = {
            "job_id": self.job_id,
            "backend": self.backend,
            "event": self.event,
            "metrics": dict(self.metrics),
        }
        if self.error is not None:
            value["error"] = self.error
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> JobOutcome:
        """Read ``to_dict``'s object; ``ValueError`` for another key set or a malformed value."""
        if not isinstance(value, Mapping):
            raise ValueError("a job outcome must be an object")
        keys = {"job_id", "backend", "event", "metrics"} | ({"error"} if "error" in value else set())
        if set(value) != keys:
            raise ValueError(f"a job outcome has the keys {sorted(keys)}, not {sorted(value)}")
        return cls(value["job_id"], value["backend"], value["event"], value["metrics"], value.get("error"))


__all__ = [
    "FILES_DIGEST_PATTERN",
    "SAMPLE_KINDS",
    "JobData",
    "JobOutcome",
    "Sample",
    "SampleKind",
    "TaskFiles",
    "TaskSample",
    "TrajectorySample",
    "WrittenSamples",
    "check_record_ids",
    "sample_from_dict",
    "sample_to_dict",
    "trajectories",
    "trajectory_groups",
]
