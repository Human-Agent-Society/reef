"""The messages of the ``jobs`` and ``training_checks`` queues (``reef.protocol.training.queues``).

Control adds a training job to the ``jobs`` queue as a ``JobPayload``. The training worker records each checkpoint
that it stored as a ``StoredCheckpoint`` progress entry, and ends the item with a ``JobResult``. Control asks the
training service a question through the ``training_checks`` queue with a ``CheckPayload``, which holds one of
``JobCheckPayload``, ``ArtifactCheckPayload`` and ``ArchiveCheckPayload``; the JSON key ``check`` names which. The
check worker answers with a ``CheckResult``. ``reef.protocol.training.queues`` states both queues (``JOBS_CONTRACT``,
``CHECKS_CONTRACT``).
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, Literal, Self, TypeVar, get_args

from reef.protocol.base import JsonValue
from reef.protocol.message import (
    Message,
    MessageError,
    read_int,
    read_object,
    read_optional_object,
    read_optional_text,
    read_string,
    read_text,
    read_texts,
)
from reef.protocol.training import JobDataKind, SourceCounts, TrainingSource, source_fields

JobState = Literal["running", "finished", "failed"]


def job_id_for(backend: str, start: str, data_identity: object, parameters: Mapping[str, Any]) -> str:
    """The ID of a job: a hash of its backend, start, data and parameters, so a retry gets the same ID.

    ``data_identity`` is a JSON value that names the data, not the job data's
    process-local number: a reload numbers the same rows again.
    """
    encoded = json.dumps(
        {"backend": backend, "start": start, "data": data_identity, "parameters": dict(parameters)},
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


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
      (``RepositoryBackend.store_content``), and ``changed_parts`` is ``TrainingComponent.changed_parts`` of the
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


@dataclass(frozen=True)
class JobRequestSummary(Message):
    """The training request that a job trains, as the job listing shows it.

    JSON keys:

    - ``id`` (string): the non-empty ID of the training request (``POST /reef/train``).
    - ``text`` (string): the request's text; empty when the queue of training requests no longer held the request
      when control added the job.
    - ``parameters`` (object): the training parameters that the request gave; ``{}`` when it gave none. Missing or
      null reads as ``{}``.

    Purpose: control makes it in ``JobQueueComponent.submit`` from the request's item; the job listing (``job_json``)
    shows it, and the training manager and ``cancel_request_jobs`` read its ``id``.
    """

    id: str
    text: str
    parameters: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise MessageError("id must be a non-empty string")
        if not isinstance(self.text, str):
            raise MessageError("text must be a string")
        if not isinstance(self.parameters, Mapping):
            raise MessageError("parameters must be a JSON object")

    def to_json(self) -> dict[str, JsonValue]:
        return {"id": self.id, "text": self.text, "parameters": dict(self.parameters)}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(read_text(value, "id"), read_string(value, "text"), read_object(value, "parameters", {}))


def read_source_counts(value: object) -> SourceCounts:
    """Read only the summary. A job need not retain the request queue item."""
    if not isinstance(value, list) or not value:
        raise MessageError("sources must be a non-empty list")
    counts: dict[TrainingSource, int] = {}
    for entry in value:
        if not isinstance(entry, dict):
            raise MessageError("each source must be an object")
        source = TrainingSource.from_json(entry)
        if source in counts:
            raise MessageError("duplicate training source")
        counts[source] = read_int(entry, "count", minimum=1)
    return tuple(counts.items())


class JobSource(ABC):
    """A job that can describe its inputs without serializing its reader or opening any files."""

    job_id: str

    @abstractmethod
    def job_payload(self, request: JobRequestSummary | None, sources: SourceCounts) -> JobPayload:
        """Return the message for this job and the optional request it trains."""


JobT = TypeVar("JobT", bound=JobSource)


class JobLoader(ABC, Generic[JobT]):
    """Bind a message to a runtime job. Parsing a message alone never opens a directory."""

    @abstractmethod
    def open_training_job(self, job_id: str, scenario: str, payload: JobPayload) -> JobT:
        """Return a job with a reader for the directory named by the payload."""


@dataclass(frozen=True)
class JobPayload(Message):
    """The payload of a ``jobs`` item: one training job for the training service to run.

    JSON keys:

    - ``backend`` (string): the non-empty name of the training component that runs the job; the item's kind names it
      too.
    - ``start`` (string): the non-empty start of the job: a start that the component made, or the name of a snapshot
      of the scenario (``SnapshotStart.to_text``). The training service replaces a snapshot name by the component's
      own start before the component reads the job.
    - ``data`` (object): the job data directory in the data store (``JobDataRef.to_dict``), with the keys ``data_id``,
      ``uri`` and ``key`` (non-empty strings), ``sample_count`` (integer from 0) and ``kind`` (``"trajectory"``,
      ``"task"``, or null for data without samples). Each of these keys must be present.
    - ``parameters`` (object): the job's training parameters.
    - ``sources`` (list of object): the request's selectors (kind, name and scenario when applicable) with a
      positive ``count`` each. Absent for automatic jobs, old jobs and requests with no samples.
    - ``request`` (object, a ``JobRequestSummary``, or null): the training request that the job trains; null for a job
      that the training mode ``auto`` made without a request, and in a job check. Missing reads as null.
    - ``component`` (string or null): the non-empty name of the scenario component that the job trains. Missing reads
      as null.
    - ``previous_job_id`` (string or null): the non-empty ID of the last job whose end the trainer committed. Missing
      reads as null.
    - ``train_from_artifact_id`` (string or null): the non-empty ID of the artifact that the start came from. Missing
      reads as null.
    - ``model`` (string or null): the non-empty model that the scenario names, or null for the deployment's. Missing
      reads as null.

    Purpose: control makes it of a ``TrainingJob`` in ``JobQueueComponent.submit`` (``JobPayload.of``); the training
    service's workers make the ``TrainingJob`` of it again (``training_job``), and the job listing (``job_json``) reads
    it.
    """

    nullable_fields: ClassVar[tuple[str, ...]] = (
        "component",
        "request",
        "previous_job_id",
        "train_from_artifact_id",
        "model",
    )

    backend: str
    start: str
    data: Mapping[str, JsonValue]
    parameters: Mapping[str, JsonValue]
    request: JobRequestSummary | None = None
    component: str | None = None
    previous_job_id: str | None = None
    train_from_artifact_id: str | None = None
    model: str | None = None
    sources: SourceCounts = ()

    def __post_init__(self) -> None:
        for name, value in (("backend", self.backend), ("start", self.start)):
            if not isinstance(value, str) or not value:
                raise MessageError(f"{name} must be a non-empty string")
        if not isinstance(self.data, Mapping):
            raise MessageError("data must be a JSON object")
        for key in ("data_id", "uri", "key"):
            read_text(self.data, key)
        read_int(self.data, "sample_count")
        if "kind" not in self.data or self.data["kind"] not in (None, *get_args(JobDataKind)):
            raise MessageError("the kind of a job's data must be trajectory, task or null")
        if not isinstance(self.parameters, Mapping):
            raise MessageError("parameters must be a JSON object")
        if self.request is not None and not isinstance(self.request, JobRequestSummary):
            raise MessageError("request must be a JobRequestSummary or None")
        for name, text in (
            ("component", self.component),
            ("previous_job_id", self.previous_job_id),
            ("train_from_artifact_id", self.train_from_artifact_id),
            ("model", self.model),
        ):
            if text is not None and (not isinstance(text, str) or not text):
                raise MessageError(f"{name} must be a non-empty string or null")

    @classmethod
    def of(cls, job: JobSource, request: JobRequestSummary | None = None, sources: SourceCounts = ()) -> JobPayload:
        """Describe a job without copying the data or retaining the store that reads it."""
        return job.job_payload(request, sources)

    @property
    def sample_count(self) -> int:
        """The number of samples in the job's data."""
        return read_int(self.data, "sample_count")

    @property
    def sample_kind(self) -> str | None:
        """The kind of the job's samples, ``"trajectory"`` or ``"task"``; None for data without samples."""
        return read_optional_text(self.data, "kind")

    def training_job(self, job_id: str, scenario: str, data_store: JobLoader[JobT]) -> JobT:
        """Ask the caller's store to bind this payload to the job's data directory."""
        return data_store.open_training_job(job_id, scenario, self)

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "backend": self.backend,
            "start": self.start,
            "data": dict(self.data),
            "parameters": dict(self.parameters),
            "request": None if self.request is None else self.request.to_json(),
            "component": self.component,
            "previous_job_id": self.previous_job_id,
            "train_from_artifact_id": self.train_from_artifact_id,
            "model": self.model,
            **source_fields(self.sources),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        request = read_optional_object(value, "request")
        return cls(
            read_text(value, "backend"),
            read_text(value, "start"),
            read_object(value, "data"),
            read_object(value, "parameters"),
            None if request is None else JobRequestSummary.from_json(request),
            read_optional_text(value, "component"),
            read_optional_text(value, "previous_job_id"),
            read_optional_text(value, "train_from_artifact_id"),
            read_optional_text(value, "model"),
            read_source_counts(value["sources"]) if "sources" in value else (),
        )


@dataclass(frozen=True)
class StoredCheckpoint(Message):
    """A progress entry of a ``jobs`` item: one checkpoint of the job, whose files the training service stored.

    An entry that another release of Reef wrote with an ``artifact_path`` key and no ``content`` key does not parse.

    JSON keys:

    - ``step`` (integer): the step of the job that saved the checkpoint, from 0.
    - ``path`` (string): the non-empty path of the checkpoint in the training service; only the component reads it.
    - ``content`` (string): the non-empty name of the stored content that holds the checkpoint's files in the artifact
      store of the job's scenario.
    - ``metrics`` (object): the training metrics that the component reported for the checkpoint.
    - ``changed_parts`` (list of string): the parts of the artifact that the checkpoint changed
      (``TrainingComponent.changed_parts``), sorted, each non-empty.

    Purpose: the training service's ``TrainingJobWorker`` appends one for each checkpoint that it stored;
    ``JobQueueComponent.status`` in control reads the job's checkpoints of them, and the job listing (``job_json``)
    shows them.
    """

    checkpoint: SavedCheckpoint

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint, SavedCheckpoint) or self.checkpoint.content is None:
            raise MessageError("a progress entry holds a checkpoint whose files are stored content")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "step": self.checkpoint.step,
            "path": self.checkpoint.path,
            "content": self.checkpoint.content,
            "metrics": dict(self.checkpoint.metrics),
            "changed_parts": list[JsonValue](sorted(self.checkpoint.changed_parts)),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        try:
            step = read_int(value, "step")
            parts = read_texts(value, "changed_parts")
            path = read_text(value, "path")
            metrics = read_object(value, "metrics")
            content = read_text(value, "content")
        except MessageError as exc:
            # Keep the prefix of the error that a job of another release fails with (``JobQueueComponent.status``).
            raise MessageError(f"a checkpoint's {exc}") from exc
        return cls(SavedCheckpoint(step, path, None, metrics, frozenset(parts), content))


@dataclass(frozen=True)
class JobResult(Message):
    """The result of a finished ``jobs`` item.

    JSON keys:

    - ``state`` (string): always ``"finished"``.
    - ``metrics`` (object): the training metrics that the component reported for the whole job. Missing or null reads
      as ``{}``.

    Purpose: the training service's ``TrainingJobWorker`` stores it when the component reports the job finished;
    ``JobQueueComponent.status`` in control reads the metrics, and the job listing (``job_json``) shows the result.
    """

    metrics: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, Mapping):
            raise MessageError("metrics must be a JSON object")

    def to_json(self) -> dict[str, JsonValue]:
        return {"state": "finished", "metrics": dict(self.metrics)}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if read_string(value, "state") != "finished":
            raise MessageError('state must be "finished"')
        return cls(read_object(value, "metrics", {}))


def check_tag(value: Mapping[str, JsonValue], tag: str) -> None:
    """Raise ``MessageError`` unless the key ``check`` of ``value`` is ``tag``."""
    if value.get("check") != tag:
        raise MessageError(f'check must be "{tag}"')


@dataclass(frozen=True)
class JobCheckPayload(Message):
    """A training check that asks the component whether it can train a job (``TrainingComponent.check_job``).

    JSON keys:

    - ``check`` (string): always ``"job"``.
    - ``job_id`` (string): the non-empty ID of the job, also in the item's ID ``job:<job ID>``.
    - ``job`` (object, a ``JobPayload``): the job, whose ``request`` control leaves null.

    Purpose: control asks it in ``JobQueueComponent.submit`` before it adds the job; the training service's
    ``TrainingCheckWorker`` answers it.
    """

    #: The value of the JSON key ``check``.
    tag: ClassVar[str] = "job"
    job_id: str
    job: JobPayload

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise MessageError("job_id must be a non-empty string")
        if not isinstance(self.job, JobPayload):
            raise MessageError("job must be a JobPayload")

    @classmethod
    def of(cls, job: JobSource) -> JobCheckPayload:
        """The check of ``job``, without its request."""
        return cls(job.job_id, JobPayload.of(job))

    def to_json(self) -> dict[str, JsonValue]:
        return {"check": self.tag, "job_id": self.job_id, "job": self.job.to_json()}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        check_tag(value, cls.tag)
        return cls(read_text(value, "job_id"), JobPayload.from_json(read_object(value, "job")))


@dataclass(frozen=True)
class ArtifactCheckPayload(Message):
    """A training check that asks the component whether it can read an artifact of a remote store
    (``TrainingComponent.check_remote_artifact``).

    JSON keys:

    - ``check`` (string): always ``"artifact"``.
    - ``names`` (object): the names of the artifact as the import gave them.

    Purpose: control asks it in ``JobQueueComponent.check_remote_artifact`` and waits for the answer; the training
    service's ``TrainingCheckWorker`` answers it.
    """

    #: The value of the JSON key ``check``.
    tag: ClassVar[str] = "artifact"
    names: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        if not isinstance(self.names, Mapping):
            raise MessageError("names must be a JSON object")

    def to_json(self) -> dict[str, JsonValue]:
        return {"check": self.tag, "names": dict(self.names)}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        check_tag(value, cls.tag)
        return cls(read_object(value, "names"))


@dataclass(frozen=True)
class ArchiveCheckPayload(Message):
    """A training check that asks the training service to move aside what its component keeps for the deleted scenario
    of the item (``TrainingComponent.archive_scenario``).

    JSON keys:

    - ``check`` (string): always ``"archive"``. There is no other key.

    Purpose: control asks it in ``JobQueueComponent.archive_scenario`` when it deletes a scenario; the training
    service's ``TrainingCheckWorker`` runs it. Control's cleanup reads only the item's state, not its result.
    """

    #: The value of the JSON key ``check``.
    tag: ClassVar[str] = "archive"

    def to_json(self) -> dict[str, JsonValue]:
        return {"check": self.tag}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        check_tag(value, cls.tag)
        return cls()


#: One training check.
TrainingCheck = JobCheckPayload | ArtifactCheckPayload | ArchiveCheckPayload


@dataclass(frozen=True)
class CheckPayload(Message):
    """The payload of a ``training_checks`` item: one question that control asks the training service.

    The JSON is the JSON of one ``JobCheckPayload``, ``ArtifactCheckPayload`` or ``ArchiveCheckPayload``. Its key
    ``check`` names which; an object with another ``check`` does not parse.

    JSON keys:

    - ``check`` (string): ``"job"``, ``"artifact"`` or ``"archive"``.
    - ``job_id`` (string): only when ``check`` is ``"job"``; see ``JobCheckPayload``.
    - ``job`` (object, a ``JobPayload``): only when ``check`` is ``"job"``; see ``JobCheckPayload``.
    - ``names`` (object): only when ``check`` is ``"artifact"``; see ``ArtifactCheckPayload``.

    Purpose: control adds the checks in ``JobQueueComponent`` (``submit``, ``check_remote_artifact``,
    ``archive_scenario``); the training service's ``TrainingCheckWorker`` answers them.
    """

    check: TrainingCheck

    def __post_init__(self) -> None:
        if not isinstance(self.check, JobCheckPayload | ArtifactCheckPayload | ArchiveCheckPayload):
            raise MessageError("check must be a job, an artifact or an archive check")

    def to_json(self) -> dict[str, JsonValue]:
        return self.check.to_json()

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        tag = value.get("check")
        if tag == JobCheckPayload.tag:
            return cls(JobCheckPayload.from_json(value))
        if tag == ArtifactCheckPayload.tag:
            return cls(ArtifactCheckPayload.from_json(value))
        if tag == ArchiveCheckPayload.tag:
            return cls(ArchiveCheckPayload.from_json(value))
        raise MessageError(f"a training check is of a job, of an artifact or an archive, not {tag!r}")


@dataclass(frozen=True)
class CheckResult(Message):
    """The result of a ``training_checks`` item: the component's answer.

    JSON keys:

    - ``refusal`` (string or null): the message of the ``ValueError`` with which the component refused; null when it
      accepted. An archive always answers null. Missing reads as null.

    Purpose: the training service's ``TrainingCheckWorker`` stores it; control's ``JobQueueComponent`` reads it and
    raises ``ValueError`` with the refusal.
    """

    refusal: str | None

    def __post_init__(self) -> None:
        if self.refusal is not None and not isinstance(self.refusal, str):
            raise MessageError("refusal must be a string or null")

    def to_json(self) -> dict[str, JsonValue]:
        return {"refusal": self.refusal}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(None if value.get("refusal") is None else read_string(value, "refusal"))
