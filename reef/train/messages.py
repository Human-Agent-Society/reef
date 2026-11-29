"""The messages of the ``jobs`` and ``training_checks`` queues (``reef.train.job_queue``).

Control adds a training job to the ``jobs`` queue as a ``JobPayload``. The training worker records each checkpoint
that it stored as a ``StoredCheckpoint`` progress entry, and ends the item with a ``JobResult``. Control asks the
training service a question through the ``training_checks`` queue with a ``CheckPayload``, which holds one of
``JobCheckPayload``, ``ArtifactCheckPayload`` and ``ArchiveCheckPayload``; the JSON key ``check`` names which. The
check worker answers with a ``CheckResult``. ``reef.train.job_queue`` states both queues (``JOBS_CONTRACT``,
``CHECKS_CONTRACT``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Self, get_args

from reef.core.messages import (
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
from reef.core.values import JsonValue
from reef.storage.data.job_data import JobDataKind
from reef.storage.data.store import DataStore
from reef.train.component import SavedCheckpoint, TrainingJob


@dataclass(frozen=True)
class JobRequestSummary(Message):
    """The training request that a job trains, as the job listing shows it.

    Values and JSON keys:

    - ``id`` (string): the non-empty ID of the training request (``POST /reef/train``).
    - ``text`` (string): the request's text; empty when the queue of training requests no longer held the request
      when control added the job.
    - ``parameters`` (object): the training parameters that the request gave; ``{}`` when it gave none. A stored
      summary without the key reads as ``{}``.

    Purpose: ``JobQueueComponent.submit`` makes it from the request's item; the job listing (``job_json``) shows it,
    and the training manager and ``cancel_request_jobs`` read its ``id``.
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


@dataclass(frozen=True)
class JobPayload(Message):
    """The payload of a ``jobs`` item: one training job for the training service to run.

    Values and JSON keys:

    - ``backend`` (string): the non-empty name of the training component that runs the job; the item's kind names
      it too.
    - ``start`` (string): the non-empty start of the job: a start that the component made, or the name of a
      snapshot of the scenario (``SnapshotStart.to_text``), which the training service replaces by the component's
      own start before the component reads the job.
    - ``data`` (object): the job data directory in the data store, as ``JobDataRef.to_dict`` gives it:
      ``data_id``, ``uri`` and ``key`` (non-empty strings), ``sample_count`` (integer from 0) and ``kind``
      (``"trajectory"``, ``"task"`` or null for data without samples).
    - ``parameters`` (object): the job's training parameters.
    - ``request`` (object or null): the training request that the job trains (``JobRequestSummary``); null for a
      job that the training mode ``auto`` made without a request, and in a job check.
    - ``component``, ``previous_job_id``, ``train_from_artifact_id`` (string or null): the scenario component that
      the job trains, the last job whose end the trainer committed, and the artifact that the start came from.
      Each is a non-empty string or null; a missing key reads as null.

    Purpose: ``JobQueueComponent`` makes it of a ``TrainingJob`` (``of``). The training workers make the
    ``TrainingJob`` of it again (``training_job``), and the job listing (``job_json``) reads it.
    """

    backend: str
    start: str
    data: Mapping[str, JsonValue]
    parameters: Mapping[str, JsonValue]
    request: JobRequestSummary | None = None
    component: str | None = None
    previous_job_id: str | None = None
    train_from_artifact_id: str | None = None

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
        ):
            if text is not None and (not isinstance(text, str) or not text):
                raise MessageError(f"{name} must be a non-empty string or null")

    @classmethod
    def of(cls, job: TrainingJob, request: JobRequestSummary | None = None) -> JobPayload:
        """The payload of ``job``, with ``request``, the summary of the training request that it trains."""
        return cls(
            job.backend,
            job.start,
            job.data.to_dict(),
            dict(job.parameters),
            request,
            job.component,
            job.previous_job_id,
            job.train_from_artifact_id,
        )

    @property
    def sample_count(self) -> int:
        """The number of samples in the job's data."""
        return read_int(self.data, "sample_count")

    @property
    def sample_kind(self) -> str | None:
        """The kind of the job's samples, ``"trajectory"`` or ``"task"``; None for data without samples."""
        return read_optional_text(self.data, "kind")

    def training_job(self, job_id: str, scenario: str, data_store: DataStore) -> TrainingJob:
        """The ``TrainingJob`` ``job_id`` of ``scenario`` of this payload, with its data directory opened in
        ``data_store`` (``DataStore.open_job_directory``, which records the directory's use)."""
        return TrainingJob(
            job_id,
            self.backend,
            self.start,
            data_store.open_job_directory(self.data),
            self.parameters,
            scenario=scenario,
            request_id=None if self.request is None else self.request.id,
            component=self.component,
            previous_job_id=self.previous_job_id,
            train_from_artifact_id=self.train_from_artifact_id,
        )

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
        )


@dataclass(frozen=True)
class StoredCheckpoint(Message):
    """A progress entry of a ``jobs`` item: one checkpoint of the job, whose files the training service stored.

    Values: ``checkpoint`` is a ``SavedCheckpoint`` whose ``content`` names the stored files (so its
    ``artifact_path`` is None). JSON keys:

    - ``step`` (integer from 0): the step of the job that saved the checkpoint.
    - ``path`` (string): the non-empty path of the checkpoint in the training service, which only the component
      reads.
    - ``content`` (string): the non-empty name of the stored content that holds the checkpoint's files in the
      artifact store of the job's scenario.
    - ``metrics`` (object): the training metrics that the component reported for the checkpoint.
    - ``changed_parts`` (list of strings): the parts of the artifact that the checkpoint changed
      (``TrainingComponent.changed_parts``), sorted, each non-empty.

    A malformed entry raises ``MessageError`` with a text that starts with "a checkpoint's", such as an entry that
    another release of Reef wrote with an ``artifact_path`` and no ``content``.

    Purpose: ``TrainingJobWorker`` appends one for each checkpoint that it stored. ``JobQueueComponent.status``
    reads the job's checkpoints of them, and the job listing (``job_json``) shows them.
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

    Values and JSON keys: ``state`` (string) is always ``"finished"``; ``metrics`` (object) holds the training
    metrics that the component reported for the whole job. A stored result without ``metrics`` reads as ``{}``.

    Purpose: ``TrainingJobWorker`` stores it when the component reports the job finished;
    ``JobQueueComponent.status`` reads the metrics, and the job listing (``job_json``) shows the result.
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

    Values and JSON keys: ``check`` (string) is ``"job"``; ``job_id`` (string) is the non-empty ID of the job, also
    in the item's ID ``job:<job ID>``; ``job`` (object) is the job's ``JobPayload``, whose ``request`` control
    leaves null.

    Purpose: ``JobQueueComponent.submit`` asks it before it adds the job; ``TrainingCheckWorker`` answers it.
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
    def of(cls, job: TrainingJob) -> JobCheckPayload:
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

    Values and JSON keys: ``check`` (string) is ``"artifact"``; ``names`` (object) holds the names of the artifact
    as the import gave them.

    Purpose: ``JobQueueComponent.check_remote_artifact`` asks it and waits for the answer; ``TrainingCheckWorker``
    answers it.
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
    """A training check that asks the training service to move aside what its component keeps for the deleted
    scenario of the item (``TrainingComponent.archive_scenario``).

    Values and JSON keys: ``check`` (string) is ``"archive"``; there is no other key.

    Purpose: ``JobQueueComponent.archive_scenario`` asks it when control deletes a scenario; ``TrainingCheckWorker``
    runs it. Control's cleanup reads only the item's state, not its result.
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

    Values: ``check`` is a ``JobCheckPayload``, an ``ArtifactCheckPayload`` or an ``ArchiveCheckPayload``, and the
    JSON is the JSON of ``check``. Its key ``check`` (string) names the type: ``"job"``, ``"artifact"`` or
    ``"archive"``; the other keys depend on it. ``from_json`` reads the key ``check`` and parses the object as that
    type; it raises ``MessageError`` for another ``check``.

    Purpose: ``JobQueueComponent`` adds the checks; ``TrainingCheckWorker`` answers them.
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

    Values and JSON keys: ``refusal`` (string or null) is the message of the ``ValueError`` with which the component
    refused, or null when it accepted. An archive always answers null. A stored result without the key reads as
    null.

    Purpose: ``TrainingCheckWorker`` stores it; ``JobQueueComponent`` reads it and raises ``ValueError`` with the
    refusal.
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


__all__ = [
    "ArchiveCheckPayload",
    "ArtifactCheckPayload",
    "CheckPayload",
    "CheckResult",
    "JobCheckPayload",
    "JobPayload",
    "JobRequestSummary",
    "JobResult",
    "StoredCheckpoint",
    "TrainingCheck",
]
