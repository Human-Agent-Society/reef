"""The messages of the ``jobs`` and ``training_checks`` queues (``reef.core.work.training``).

Control adds a training job to the ``jobs`` queue as a ``JobPayload``. The training worker records each checkpoint
that it stored as a ``StoredCheckpoint`` progress entry, and ends the item with a ``JobResult``. Control asks the
training service a question through the ``training_checks`` queue with a ``CheckPayload``, which holds one of
``DraftCheckPayload``, ``JobCheckPayload``, ``ArtifactCheckPayload`` and ``ArchiveCheckPayload``; the JSON key ``check`` names which. The
check worker answers with a ``CheckResult``. ``reef.core.work.training`` states both queues (``JOBS_CONTRACT``,
``CHECKS_CONTRACT``).
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Generic, Self, TypeVar, cast

from reef.core.messages import (
    DeclarativeMessage,
    Message,
    message_field,
    read_int,
    read_object,
    read_optional_object,
    read_optional_text,
    read_string,
    read_text,
    read_texts,
)
from reef.core.training_jobs import SavedCheckpoint
from reef.core.training_request import SourceCounts, source_fields
from reef.protocol.base import JsonValue, MessageError
from reef.protocol.samples import SAMPLE_KINDS, SampleKind
from reef.protocol.training import TrainingSource


def request_job_id(backend: str, scenario: str, component: str | None, request_id: str) -> str:
    """The ID of the one job that trains the request ``request_id`` of ``scenario`` for its component ``component``.

    The start, the data and the parameters are not in it: they can change between two submissions of the request, and
    the request still has one job.
    """
    identity = {"backend": backend, "scenario": scenario, "component": component, "request_id": request_id}
    return hashlib.sha256(json.dumps(identity, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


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
    shows it, and ``cancel_request_jobs`` reads its ``id``.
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
      positive ``count`` each. Absent for old jobs and requests with no samples.
    - ``request`` (object, a ``JobRequestSummary``, or null): the training request that the job trains; null for a job
      that an older Reef made without a request, and in a job check. Missing reads as null.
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
        if "kind" not in self.data or self.data["kind"] not in (None, *SAMPLE_KINDS):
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

    def training_job(self, job_id: str, scenario: str, loader: JobLoader[JobT]) -> JobT:
        """The job of this payload, with its data directory opened by ``loader``."""
        return loader.open_training_job(job_id, scenario, self)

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
    - ``job_id`` (string): the non-empty ID of the job, also in the item's ID (``item_id``).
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

    @property
    def item_id(self) -> str:
        """The ID of the check's queue item: ``job:<job ID>:<hash of the job>``. The job of a request keeps its ID when
        its start or its parameters change before a component accepts it, and the changed job needs its own answer.
        The hash takes the data's ``key``, which names its content, and not the place of the directory."""
        job = {**self.job.to_json(), "data": self.job.data["key"]}
        encoded = json.dumps(job, separators=(",", ":"), sort_keys=True).encode()
        return f"job:{self.job_id}:{hashlib.sha256(encoded).hexdigest()}"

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
class DraftCheckPayload(Message):
    """A training check that asks the component about a job whose data is not written yet
    (``TrainingComponent.check_draft``).

    JSON keys:

    - ``check`` (string): always ``"draft"``.
    - ``job_id`` (string): the non-empty ID that the job will have.
    - ``parameters`` (object): the parameters that the job will have, with the component's defaults.
    - ``sample_kind`` (string): ``"trajectory"`` or ``"task"``, the kind of the samples.

    The kind of the item names the component.

    Purpose: control asks it in ``JobQueueComponent.check_draft`` before it writes the data of a request, which can
    take half an hour; the training service's ``TrainingCheckWorker`` answers it. The check of the whole job
    (``JobCheckPayload``) still follows.
    """

    #: The value of the JSON key ``check``.
    tag: ClassVar[str] = "draft"
    job_id: str
    parameters: Mapping[str, JsonValue]
    sample_kind: SampleKind

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise MessageError("job_id must be a non-empty string")
        if not isinstance(self.parameters, Mapping):
            raise MessageError("parameters must be a JSON object")
        if self.sample_kind not in SAMPLE_KINDS:
            raise MessageError("sample_kind must be trajectory or task")

    @property
    def item_id(self) -> str:
        """The ID of the check's queue item: ``draft:<job ID>:<hash of the payload>``, so a draft with other
        parameters gets its own answer."""
        encoded = json.dumps(self.to_json(), separators=(",", ":"), sort_keys=True).encode()
        return f"draft:{self.job_id}:{hashlib.sha256(encoded).hexdigest()}"

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "check": self.tag,
            "job_id": self.job_id,
            "parameters": dict(self.parameters),
            "sample_kind": self.sample_kind,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        check_tag(value, cls.tag)
        return cls(
            read_text(value, "job_id"),
            read_object(value, "parameters"),
            cast(SampleKind, read_text(value, "sample_kind")),
        )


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
TrainingCheck = DraftCheckPayload | JobCheckPayload | ArtifactCheckPayload | ArchiveCheckPayload


@dataclass(frozen=True)
class CheckPayload(Message):
    """The payload of a ``training_checks`` item: one question that control asks the training service.

    The JSON is the JSON of one ``DraftCheckPayload``, ``JobCheckPayload``, ``ArtifactCheckPayload`` or ``ArchiveCheckPayload``. Its key
    ``check`` names which; an object with another ``check`` does not parse.

    JSON keys:

    - ``check`` (string): ``"draft"``, ``"job"``, ``"artifact"`` or ``"archive"``.
    - ``job_id`` (string): only when ``check`` is ``"draft"`` or ``"job"``; see ``DraftCheckPayload`` and ``JobCheckPayload``.
    - ``parameters`` (object): only when ``check`` is ``"draft"``; see ``DraftCheckPayload``.
    - ``sample_kind`` (string): only when ``check`` is ``"draft"``; see ``DraftCheckPayload``.
    - ``job`` (object, a ``JobPayload``): only when ``check`` is ``"job"``; see ``JobCheckPayload``.
    - ``names`` (object): only when ``check`` is ``"artifact"``; see ``ArtifactCheckPayload``.

    Purpose: control adds the checks in ``JobQueueComponent`` (``check_draft``, ``submit``, ``check_remote_artifact``,
    ``archive_scenario``); the training service's ``TrainingCheckWorker`` answers them.
    """

    check: TrainingCheck

    def __post_init__(self) -> None:
        if not isinstance(self.check, TrainingCheck):
            raise MessageError("check must be a draft, a job, an artifact or an archive check")

    def to_json(self) -> dict[str, JsonValue]:
        return self.check.to_json()

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        tag = value.get("check")
        if tag == DraftCheckPayload.tag:
            return cls(DraftCheckPayload.from_json(value))
        if tag == JobCheckPayload.tag:
            return cls(JobCheckPayload.from_json(value))
        if tag == ArtifactCheckPayload.tag:
            return cls(ArtifactCheckPayload.from_json(value))
        if tag == ArchiveCheckPayload.tag:
            return cls(ArchiveCheckPayload.from_json(value))
        raise MessageError(f"a training check is of a draft, of a job, of an artifact or an archive, not {tag!r}")


@dataclass(frozen=True)
class CheckResult(DeclarativeMessage):
    """The result of a ``training_checks`` item: the component's answer.

    Purpose: the training service's ``TrainingCheckWorker`` stores it; control's ``JobQueueComponent`` reads it and
    raises ``ValueError`` with the refusal.
    """

    refusal: str | None = message_field(
        "refusal",
        kind="optional_string",
        default=None,
        doc_type="string or null",
        description=(
            "the message of the ``ValueError`` with which the component refused; null when it accepted. An archive "
            "always answers null. Missing reads as null."
        ),
    )
    modalities: tuple[str, ...] = message_field(
        "modalities",
        kind="texts",
        default=(),
        omit_default=True,
        doc_type="list of string",
        description=(
            "what the job of an accepted draft can train on (``reef.protocol.training.modalities``), sorted; absent "
            "for every other answer."
        ),
    )
    parameters: Mapping[str, JsonValue] | None = message_field(
        "parameters",
        kind="optional_object",
        default=None,
        omit_none=True,
        doc_type="object",
        description=(
            "the parameters of an accepted job with every name resolved (``JobParameterResolver``), with which control "
            "queues the job; absent for every other answer, and when the component resolves none."
        ),
    )
