"""The data of one training job, the trajectories and tasks that Reef gives a training component, and its outcome.

Reef submits one training job for each ``JobData`` value. The training
framework cuts the value's items into its own optimizer batches. When the job
ends, its ``JobOutcome`` is what the trainer learns about it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from reef.protocol.samples import Sample, SampleKind, TaskSample, TrajectorySample, sample_from_dict, sample_to_dict
from reef.protocol.training.images import has_image_content
from reef.protocol.training.modalities import TEXT_AND_IMAGES, TEXT_ONLY
from reef.protocol.training.requests import TrainingRequest


def sample_modalities(sample: Sample) -> frozenset[str]:
    """The modalities of ``sample``: ``text``, and ``image`` for a trajectory that holds an image."""
    has_image = isinstance(sample, TrajectorySample) and has_image_content(sample.trajectory)
    return TEXT_AND_IMAGES if has_image else TEXT_ONLY


@dataclass(frozen=True)
class JobData:
    """The data of one training job: an ID, the samples in order, and the training request, if any.

    Values: ``data_id`` is the ID that the trainer assigns,
    ``<scenario>:request:<request id>``.
    ``samples`` is a tuple of ``TrajectorySample`` and ``TaskSample`` values in
    the order that they train in; it can be empty, for a harness step
    that runs a request with no held samples. ``request`` is the training request that
    the data carries, or None. The constructor refuses other sample types.
    Purpose: control's trainer makes it, and the training component
    (``TrainingJob.data``) or the harness backend reads it. The consuming
    algorithm decides which sample kinds it supports and refuses the others
    explicitly.

    One job's data holds samples of one kind: the job data directory refuses data
    with both trajectories and tasks. The component reads the samples from that directory
    (``reef.storage.data.job_data``), so they must hold only JSON values (``to_dict``).
    """

    data_id: str
    samples: tuple[Sample, ...] = ()
    request: TrainingRequest | None = field(default=None, kw_only=True)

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

    @property
    def sample_count(self) -> int:
        """The number of samples of the job, in the order chosen by the recipe."""
        return len(self.samples)

    @property
    def sample_kind(self) -> SampleKind | None:
        """The one kind of the job's samples, or None when it has none; ``ValueError`` for data that holds both."""
        kinds: set[SampleKind] = {
            "task" if isinstance(sample, TaskSample) else "trajectory" for sample in self.samples
        }
        if len(kinds) > 1:
            raise ValueError(f"job data {self.data_id!r} holds both trajectories and tasks")
        return next(iter(kinds), None)

    @property
    def modalities(self) -> frozenset[str]:
        """The modalities of the job's samples (``reef.protocol.training.modalities``). The job runs only where each of
        them trains."""
        return TEXT_ONLY.union(*(sample_modalities(sample) for sample in self.samples))

    def to_dict(self) -> dict[str, Any]:
        """The value as JSON values; ``from_dict`` reads them back to an equal value.

        Precondition: every trajectory, every task's ``metadata`` and the
        request hold only JSON values (strings, finite numbers, booleans,
        None, lists, and objects with string keys). The result holds the same
        values, so it is JSON exactly when the precondition holds.
        """
        samples = [sample_to_dict(sample) for sample in self.samples]
        value: dict[str, Any] = {"data_id": self.data_id, "samples": samples, "request": self.request_to_dict()}
        return value

    def request_to_dict(self) -> dict[str, Any] | None:
        """The training request as JSON values, as ``to_dict`` holds it under ``request``; None without a request."""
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
            return cls(
                value["data_id"],
                tuple(samples),
                request=request,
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


def group_attempts(group: Sequence[TrajectorySample]) -> tuple[tuple[TrajectorySample, ...], ...]:
    """Partition a comparison group's samples into attempts, grouping consecutive segments of one attempt.

    ``reef.core.trajectory.rendering.rendered_job_data`` and ``reef.samples.recorded.make_policy_rows`` split a
    multi-turn trajectory that does not extend one prefix into ``n >= 2`` consecutive samples marked ``training["segment"] = {"index": i, "count": n}`` for
    ``0 <= i < n``. Unsegmented samples remain 1-element tuples. ``ValueError``: a segment mark is malformed,
    does not start at index 0, is truncated before ``count`` samples, breaks the consecutive
    ``0..count - 1`` run with matching ``count``, or crosses a ``group_id`` boundary.
    """

    def segment_mark(sample: TrajectorySample) -> tuple[int, int] | None:
        segment = sample.training.get("segment")
        if segment is None:
            return None
        if not isinstance(segment, Mapping) or set(segment) != {"index", "count"}:
            raise ValueError("training segment must be a mapping with keys 'index' and 'count'")
        index, count = segment["index"], segment["count"]
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 2
            or not 0 <= index < count
        ):
            raise ValueError(
                "training segment must hold integer index and count with count >= 2 and 0 <= index < count, "
                f"got {segment!r}"
            )
        return index, count

    attempts: list[tuple[TrajectorySample, ...]] = []
    position = 0
    while position < len(group):
        first = segment_mark(group[position])
        if first is None:
            attempts.append((group[position],))
            position += 1
            continue
        index, count = first
        if index != 0:
            raise ValueError(f"multi-segment attempt must start at segment index 0, got index {index} of {count}")
        end = position + count
        if end > len(group):
            raise ValueError(
                f"multi-segment attempt declares {count} segments, "
                f"but only {len(group) - position} remain in the group"
            )
        for offset in range(1, count):
            mark = segment_mark(group[position + offset])
            if mark != (offset, count):
                raise ValueError(
                    f"expected segment {offset} of {count} at group offset {position + offset}, got {mark!r}"
                )
            if group[position + offset].group_id != group[position].group_id:
                raise ValueError(
                    "segments of one attempt must share the same group_id, "
                    f"got {group[position].group_id!r} and {group[position + offset].group_id!r}"
                )
        attempts.append(tuple(group[position:end]))
        position = end
    return tuple(attempts)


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
    loop makes it when it commits a job's end and keeps the last one in its state.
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


__all__ = ["JobData", "JobOutcome", "sample_modalities", "trajectories", "trajectory_groups"]
