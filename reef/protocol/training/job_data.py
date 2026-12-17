"""The data of one training job, the trajectories and tasks that Reef gives a training component, and its outcome.

Reef submits one training job for each ``JobData`` value. The training
framework cuts the value's items into its own optimizer batches. When the job
ends, its ``JobOutcome`` is what the training pipeline learns about it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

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
from reef.protocol.training import JobDataKind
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


JOB_DATA_FORMAT = 2
JOB_FILE = "job.json"
SAMPLES_FILE = "samples.jsonl"


def job_data_kind(data: JobData) -> JobDataKind | None:
    """The kind of the samples of ``data``, or None for data without samples; ``ValueError`` for mixed kinds."""
    return data.sample_kind


def sample_line(sample: Sample) -> dict[str, Any]:
    """The line of ``samples.jsonl`` for ``sample``. A task's line names its directory in the task file store in
    place of its local path. ``ValueError`` for a task whose directory the store does not keep."""
    entry = sample_to_dict(sample)
    if isinstance(sample, TaskSample):
        if sample.files is None:
            raise ValueError(f"the task file store does not keep the task directory {sample.task_path}")
        entry = {key: value for key, value in entry.items() if key != "task_path"}
        entry["files"] = {**entry["files"], "name": sample.task_path.name}
    return entry


def sample_lines(data: JobData) -> Iterator[dict[str, Any]]:
    """The lines of ``samples.jsonl`` for ``data``, in job order (``sample_line``). It holds one line at a time: a
    request can name tens of thousands of trajectories, whose content is gigabytes."""
    for sample in data.samples:
        yield sample_line(sample)


def job_data_key(data: JobData) -> str:
    """The SHA-256 of the lines of ``data`` (``sample_lines``): equal for two jobs of the same samples, whatever
    their data IDs and requests. A task's digest stands for its files, so the key reads no task file."""
    digest = hashlib.sha256()
    for entry in sample_lines(data):
        digest.update(key_encoding(entry))
    return digest.hexdigest()


def key_encoding(entry: Mapping[str, Any]) -> bytes:
    """The bytes of the line ``entry`` that a job data key adds to its digest. One definition keeps the key of a
    directory that ``write_job_data_rows`` writes equal to the ``job_data_key`` of the same samples."""
    return json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class WrittenJobData:
    """What one written job data directory holds.

    Values: ``key`` is its ``job_data_key``, 64 hexadecimal characters. ``sample_count`` is its number of samples,
    a non-negative int. ``kind`` is the kind of those samples, or None when it has none.

    Purpose: ``write_job_data_rows`` returns it, and ``DataStore.write_job_directory`` reads it to make the
    ``JobDataRef`` of the directory.
    """

    key: str
    sample_count: int
    kind: JobDataKind | None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or len(self.key) != 64:
            raise ValueError("WrittenJobData.key must be a SHA-256 digest of 64 characters")
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) or self.sample_count < 0:
            raise ValueError("WrittenJobData.sample_count must be a non-negative int")
        if self.kind is not None and self.kind not in get_args(JobDataKind):
            raise ValueError("WrittenJobData.kind must be trajectory, task or None")


def job_file(written: WrittenJobData) -> bytes:
    """The bytes of ``job.json`` of the directory that ``written`` describes."""
    header = {
        "format": JOB_DATA_FORMAT,
        "key": written.key,
        "sample_count": written.sample_count,
        "kind": written.kind,
    }
    return json.dumps(header).encode("utf-8")


def parse_job_header(text: str, directory: Path) -> Mapping[str, Any]:
    """Decode the job header and report an unsupported format at its source directory."""
    header = json.loads(text)
    if not isinstance(header, Mapping) or header.get("format") != JOB_DATA_FORMAT:
        raise ValueError(f"{directory} is no job data directory of format {JOB_DATA_FORMAT}")
    return header


def sample_text(entry: Mapping[str, object], *, sort_keys: bool) -> str:
    """Encode a row in insertion order for serial writes or digest order for batches."""
    return json.dumps(entry, sort_keys=sort_keys, allow_nan=False, separators=(",", ":"))


def task_files_from_lines(lines: Iterable[str]) -> tuple[TaskFiles, ...]:
    """Read the file store references in the same order as the job's tasks."""
    return tuple(
        TaskFiles(entry["partition"], entry["digest"]) for entry in (json.loads(line)["files"] for line in lines)
    )


def decode_samples(lines: Iterable[str], task_paths: Sequence[Path], directory: Path) -> Iterator[Sample]:
    """Restore a local path per task and stream the samples without reading any files."""
    paths = iter(task_paths)
    for line in lines:
        entry = json.loads(line)
        if entry.get("kind") == "task":
            path = next(paths, None)
            if path is None:
                raise ValueError(f"{directory} holds more tasks than the {len(task_paths)} task paths")
            files = {key: value for key, value in entry["files"].items() if key != "name"}
            entry = {**entry, "files": files, "task_path": str(path)}
        try:
            yield sample_from_dict(entry)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed job data: {exc!r}") from exc
    if next(paths, None) is not None:
        raise ValueError(f"{directory} holds fewer tasks than the {len(task_paths)} task paths")


__all__ = [
    "FILES_DIGEST_PATTERN",
    "JOB_DATA_FORMAT",
    "JOB_FILE",
    "SAMPLES_FILE",
    "SAMPLE_KINDS",
    "JobData",
    "JobOutcome",
    "Sample",
    "SampleKind",
    "TaskFiles",
    "TaskSample",
    "TrajectorySample",
    "WrittenJobData",
    "WrittenSamples",
    "check_record_ids",
    "decode_samples",
    "job_data_key",
    "job_data_kind",
    "job_file",
    "key_encoding",
    "parse_job_header",
    "sample_from_dict",
    "sample_line",
    "sample_lines",
    "sample_text",
    "sample_to_dict",
    "task_files_from_lines",
    "trajectories",
    "trajectory_groups",
]
