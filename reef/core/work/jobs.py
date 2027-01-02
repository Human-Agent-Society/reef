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
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

from reef.core.message_fields import INTEGER, OBJECT, STRING, TEXT, FieldCodec, TextSetCodec, choice, listed, nullable
from reef.core.messages import (
    DeclarativeMessage,
    Message,
    ReferenceKey,
    message_field,
    nested,
    read_int,
    read_optional_text,
    read_text,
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


class JobRequestSummary(DeclarativeMessage):
    """The training request that a job trains, as the job listing shows it.

    Purpose: control makes it in ``JobQueueComponent.submit`` from the request's item; the job listing (``job_json``)
    shows it, and ``cancel_request_jobs`` reads its ``id``.
    """

    id: str = message_field("id", TEXT, "the non-empty ID of the training request (``POST /reef/train``).")
    text: str = message_field(
        "text",
        STRING,
        "the request's text; empty when the queue of training requests no longer held the request when control added "
        "the job.",
    )
    parameters: Mapping[str, JsonValue] = message_field(
        "parameters",
        OBJECT,
        "the training parameters that the request gave; ``{}`` when it gave none. Missing or null reads as ``{}``.",
        default={},
        null_is_missing=True,
    )


class JobSourcesCodec(FieldCodec[SourceCounts]):
    """A non-empty list of distinct training sources, each with a positive ``count`` (``source_fields``)."""

    json_type = "list of object"

    def read(self, value: object, key: str) -> SourceCounts:
        if not isinstance(value, list) or not value:
            raise MessageError(f"{key} must be a non-empty list", key=key)
        counts: dict[TrainingSource, int] = {}
        for entry in value:
            if not isinstance(entry, dict):
                raise MessageError("each source must be an object", key=key)
            source = TrainingSource.from_json(entry)
            if source in counts:
                raise MessageError("duplicate training source", key=key)
            counts[source] = read_int(entry, "count", minimum=1)
        return tuple(counts.items())

    def write(self, value: SourceCounts) -> JsonValue:
        return source_fields(value)["sources"]

    def check(self, value: object, key: str) -> None:
        """Control counts the sources of a request that it checked, so this only refuses another type."""
        if not isinstance(value, tuple):
            raise MessageError(f"{key} must be a tuple of sources and counts", key=key)


class JobDataCodec(FieldCodec[dict[str, JsonValue]]):
    """The place of a job's data (``JobDataRef.to_dict``), as a JSON object that can hold more keys."""

    json_type = "object"

    def read(self, value: object, key: str) -> dict[str, JsonValue]:
        data = OBJECT.read(value, key)
        for name in ("data_id", "uri", "key"):
            read_text(data, name)
        read_int(data, "sample_count")
        if "kind" not in data or data["kind"] not in (None, *SAMPLE_KINDS):
            raise MessageError("the kind of a job's data must be trajectory, task or null", key="kind")
        return data

    def write(self, value: dict[str, JsonValue]) -> JsonValue:
        return dict(value)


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


class JobPayload(DeclarativeMessage):
    """The payload of a ``jobs`` item: one training job for the training service to run.

    Purpose: control makes it of a ``TrainingJob`` in ``JobQueueComponent.submit`` (``JobPayload.of``); the training
    service's workers make the ``TrainingJob`` of it again (``training_job``), and the job listing (``job_json``) reads
    it.
    """

    backend: str = message_field(
        "backend",
        TEXT,
        "the non-empty name of the training component that runs the job; the item's kind names it too.",
    )
    start: str = message_field(
        "start",
        TEXT,
        "the non-empty start of the job: a start that the component made, or the name of a snapshot of the scenario "
        "(``SnapshotStart.to_text``). The training service replaces a snapshot name by the component's own start "
        "before the component reads the job.",
    )
    data: Mapping[str, JsonValue] = message_field(
        "data",
        JobDataCodec(),
        "the job data directory in the data store (``JobDataRef.to_dict``), with the keys ``data_id``, ``uri`` and "
        '``key`` (non-empty strings), ``sample_count`` (integer from 0) and ``kind`` (``"trajectory"``, '
        '``"task"``, or null for data without samples). Each of these keys must be present.',
    )
    parameters: Mapping[str, JsonValue] = message_field("parameters", OBJECT, "the job's training parameters.")
    request: JobRequestSummary | None = message_field(
        "request",
        nullable(nested(JobRequestSummary)),
        "the training request that the job trains; null for a job that an older Reef made without a request, and in a "
        "job check. Missing reads as null.",
        default=None,
    )
    component: str | None = message_field(
        "component",
        nullable(TEXT),
        "the non-empty name of the scenario component that the job trains. Missing reads as null.",
        default=None,
    )
    previous_job_id: str | None = message_field(
        "previous_job_id",
        nullable(TEXT),
        "the non-empty ID of the last job whose end the trainer committed. Missing reads as null.",
        default=None,
    )
    train_from_artifact_id: str | None = message_field(
        "train_from_artifact_id",
        nullable(TEXT),
        "the non-empty ID of the artifact that the start came from. Missing reads as null.",
        default=None,
    )
    model: str | None = message_field(
        "model",
        nullable(TEXT),
        "the non-empty model that the scenario names, or null for the deployment's. Missing reads as null.",
        default=None,
    )
    sources: SourceCounts = message_field(
        "sources",
        JobSourcesCodec(),
        "the request's selectors (kind, name and scenario when applicable) with a positive ``count`` each. Absent for "
        "old jobs and requests with no samples.",
        default=(),
        omit_default=True,
    )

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


class StoredCheckpoint(DeclarativeMessage):
    """A progress entry of a ``jobs`` item: one checkpoint of the job, whose files the training service stored.

    An entry that another release of Reef wrote with an ``artifact_path`` key and no ``content`` key does not parse.

    Purpose: the training service's ``TrainingJobWorker`` appends one for each checkpoint that it stored;
    ``JobQueueComponent.status`` in control reads the job's checkpoints of them, and the job listing (``job_json``)
    shows them.
    """

    step: int = message_field("step", INTEGER, "the step of the job that saved the checkpoint, from 0.")
    path: str = message_field(
        "path",
        TEXT,
        "the non-empty path of the checkpoint in the training service; only the component reads it.",
    )
    content: str = message_field(
        "content",
        TEXT,
        "the non-empty name of the stored content that holds the checkpoint's files in the artifact store of the "
        "job's scenario.",
    )
    metrics: Mapping[str, JsonValue] = message_field(
        "metrics", OBJECT, "the training metrics that the component reported for the checkpoint."
    )
    changed_parts: frozenset[str] = message_field(
        "changed_parts",
        TextSetCodec(),
        "the parts of the artifact that the checkpoint changed (``TrainingComponent.changed_parts``), sorted, each "
        "non-empty.",
    )

    @classmethod
    def of(cls, checkpoint: SavedCheckpoint) -> Self:
        """The entry of ``checkpoint``; ``MessageError`` for one whose files are not stored content."""
        if checkpoint.content is None:
            raise MessageError("a progress entry holds a checkpoint whose files are stored content", key="content")
        return cls(checkpoint.step, checkpoint.path, checkpoint.content, checkpoint.metrics, checkpoint.changed_parts)

    def check_values(self) -> None:
        try:
            _ = self.checkpoint
        except ValueError as error:
            raise MessageError(str(error)) from error

    @property
    def checkpoint(self) -> SavedCheckpoint:
        """The checkpoint as control commits it: by its content."""
        return SavedCheckpoint(self.step, self.path, None, self.metrics, self.changed_parts, self.content)

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        try:
            return super().from_json(value)
        except MessageError as error:
            # ``JobQueueComponent.status`` fails a job of another release with this text.
            raise MessageError(f"a checkpoint's {error}", key=error.key) from error


class JobResult(DeclarativeMessage, constants={"state": "finished"}):
    """The result of a finished ``jobs`` item.

    Purpose: the training service's ``TrainingJobWorker`` stores it when the component reports the job finished;
    ``JobQueueComponent.status`` in control reads the metrics, and the job listing (``job_json``) shows the result.
    """

    metrics: Mapping[str, JsonValue] = message_field(
        "metrics",
        OBJECT,
        "the training metrics that the component reported for the whole job. Missing or null reads as ``{}``.",
        default={},
        null_is_missing=True,
    )


class JobCheckPayload(DeclarativeMessage, constants={"check": "job"}):
    """A training check that asks the component whether it can train a job (``TrainingComponent.check_job``).

    Purpose: control asks it in ``JobQueueComponent.submit`` before it adds the job; the training service's
    ``TrainingCheckWorker`` answers it.
    """

    job_id: str = message_field("job_id", TEXT, "the non-empty ID of the job, also in the item's ID (``item_id``).")
    job: JobPayload = message_field("job", nested(JobPayload), "the job, whose ``request`` control leaves null.")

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


class DraftCheckPayload(DeclarativeMessage, constants={"check": "draft"}):
    """A training check that asks the component about a job whose data is not written yet
    (``TrainingComponent.check_draft``).

    The kind of the item names the component.

    Purpose: control asks it in ``JobQueueComponent.check_draft`` before it writes the data of a request, which can
    take half an hour; the training service's ``TrainingCheckWorker`` answers it. The check of the whole job
    (``JobCheckPayload``) still follows.
    """

    job_id: str = message_field("job_id", TEXT, "the non-empty ID that the job will have.")
    parameters: Mapping[str, JsonValue] = message_field(
        "parameters", OBJECT, "the parameters that the job will have, with the component's defaults."
    )
    sample_kind: SampleKind = message_field(
        "sample_kind", choice(SAMPLE_KINDS), '``"trajectory"`` or ``"task"``, the kind of the samples.'
    )

    @property
    def item_id(self) -> str:
        """The ID of the check's queue item: ``draft:<job ID>:<hash of the payload>``, so a draft with other
        parameters gets its own answer."""
        encoded = json.dumps(self.to_json(), separators=(",", ":"), sort_keys=True).encode()
        return f"draft:{self.job_id}:{hashlib.sha256(encoded).hexdigest()}"


class ArtifactCheckPayload(DeclarativeMessage, constants={"check": "artifact"}):
    """A training check that asks the component whether it can read an artifact of a remote store
    (``TrainingComponent.check_remote_artifact``).

    Purpose: control asks it in ``JobQueueComponent.check_remote_artifact`` and waits for the answer; the training
    service's ``TrainingCheckWorker`` answers it.
    """

    names: Mapping[str, JsonValue] = message_field(
        "names", OBJECT, "the names of the artifact as the import gave them."
    )


class ArchiveCheckPayload(DeclarativeMessage, constants={"check": "archive"}):
    """A training check that asks the training service to move aside what its component keeps for the deleted scenario
    of the item (``TrainingComponent.archive_scenario``).

    Purpose: control asks it in ``JobQueueComponent.archive_scenario`` when it deletes a scenario; the training
    service's ``TrainingCheckWorker`` runs it. Control's cleanup reads only the item's state, not its result.
    """


#: One training check.
TrainingCheck = DraftCheckPayload | JobCheckPayload | ArtifactCheckPayload | ArchiveCheckPayload
#: The type of each training check, by the value of its key ``check``.
TRAINING_CHECKS: Mapping[str, type[TrainingCheck]] = {
    str(check.constants["check"]): check
    for check in (DraftCheckPayload, JobCheckPayload, ArtifactCheckPayload, ArchiveCheckPayload)
}


@dataclass(frozen=True)
class CheckPayload(Message):
    """The payload of a ``training_checks`` item: one question that control asks the training service.

    The JSON is the JSON of one type of ``TRAINING_CHECKS``. Its key ``check`` names which; an object with another
    ``check`` does not parse.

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
        check = TRAINING_CHECKS.get(tag) if isinstance(tag, str) else None
        if check is None:
            raise MessageError(
                f"a training check is of a draft, of a job, of an artifact or an archive, not {tag!r}", key="check"
            )
        return cls(check.from_json(value))

    @classmethod
    def unknown_keys(cls, value: Mapping[str, JsonValue]) -> tuple[str, ...]:
        """The keys that the named check does not know; none for an unknown check, which ``from_json`` refuses."""
        check = TRAINING_CHECKS.get(str(value.get("check")))
        return () if check is None else check.unknown_keys(value)

    @classmethod
    def reference_keys(cls) -> tuple[ReferenceKey, ...]:
        """The key ``check``, then the other keys of each check, with the check that has them."""
        names = ", ".join(f'``"{name}"``' for name in TRAINING_CHECKS)
        others = tuple(
            (key, json_type, f'only when ``check`` is ``"{name}"``: {text}')
            for name, check in TRAINING_CHECKS.items()
            for key, json_type, text in check.reference_keys()
            if key != "check"
        )
        return (("check", "string", f"one of {names}."), *others)


class CheckResult(DeclarativeMessage):
    """The result of a ``training_checks`` item: the component's answer.

    Purpose: the training service's ``TrainingCheckWorker`` stores it; control's ``JobQueueComponent`` reads it and
    raises ``ValueError`` with the refusal.
    """

    refusal: str | None = message_field(
        "refusal",
        nullable(STRING),
        "the message of the ``ValueError`` with which the component refused; null when it accepted. An archive always "
        "answers null. Missing reads as null.",
        default=None,
    )
    modalities: tuple[str, ...] = message_field(
        "modalities",
        listed(TEXT),
        "what the job of an accepted draft can train on (``reef.protocol.training.modalities``), sorted; absent for "
        "every other answer.",
        default=(),
        omit_default=True,
    )
    parameters: Mapping[str, JsonValue] | None = message_field(
        "parameters",
        nullable(OBJECT),
        "the parameters of an accepted job with every name resolved (``JobParameterResolver``), with which control "
        "queues the job; absent for every other answer, and when the component resolves none.",
        default=None,
        omit_default=True,
    )
