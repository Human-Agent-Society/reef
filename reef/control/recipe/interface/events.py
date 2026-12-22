"""The events that control gives a recipe, one scenario at a time and in order.

Each event is a frozen value with a JSON form (``to_json``, ``event_from_json``), so that a recipe in its own process
reads the same events as a recipe in control's process.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from reef.core.activation import MadeArtifact
from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.index import RecordLink
from reef.core.work.samples import MadeSet, SetToMake
from reef.protocol.records import AgentRecord
from reef.protocol.training.job_data import JobOutcome
from reef.samples.staleness import ServedArtifacts


class RecipeEvent(ABC):
    """One event of a scenario that control gives its recipe.

    Values: a subclass is a frozen dataclass whose ``kind`` names it in JSON. Operations: ``to_json`` gives a JSON
    object with ``kind`` and the fields; ``event_from_json`` reads it back, so that
    ``event_from_json(event.to_json()) == event``. Purpose: control makes the events; a recipe handles each in turn
    (``RecipeAlgorithm.handle``).
    """

    kind: ClassVar[str]

    @abstractmethod
    def fields_json(self) -> dict[str, Any]:
        """The event's fields as JSON, without ``kind``."""

    def to_json(self) -> dict[str, Any]:
        """The event as a JSON object: ``kind`` and its fields."""
        return {"kind": self.kind, **self.fields_json()}


@dataclass(frozen=True)
class RecordArrived(RecipeEvent):
    """A record of the scenario: a model call, a report, the end of a trajectory, or an uploaded trajectory.

    Values: ``record`` is the ``AgentRecord``. ``replay`` is true when control gives again a retained record that no
    job consumed, after a start, a reload or a new recipe; a recipe rebuilds its state from such records. ``link`` is
    the record's place in its trajectory tree, which the store made when it wrote the record
    (``DataStore.record_links``), or None for a record that the store did not link, such as one that a test gives: a
    recipe then links the record by its content (``TrajectoryIndex.add``).
    """

    kind: ClassVar[str] = "record"
    record: AgentRecord
    replay: bool = False
    link: RecordLink | None = None

    def fields_json(self) -> dict[str, Any]:
        link = None if self.link is None else {"parent": self.link.parent, "entry_count": self.link.entry_count}
        return {"record": self.record.to_json(), "replay": self.replay, "link": link}


@dataclass(frozen=True)
class TimePassed(RecipeEvent):
    """Time passed: ``now`` is the current time in seconds since the epoch, a finite float."""

    kind: ClassVar[str] = "time"
    now: float

    def __post_init__(self) -> None:
        if not isinstance(self.now, (int, float)) or isinstance(self.now, bool) or not math.isfinite(self.now):
            raise ValueError("now is a finite number of seconds")

    def fields_json(self) -> dict[str, Any]:
        return {"now": self.now}


@dataclass(frozen=True)
class SampleServiceStarted(RecipeEvent):
    """Control queues the samples of the recipe's record sets for the samples service from now on: the recipe asks
    for them (``RequestSamples``) and gets them in ``SamplesMade``, in place of making them itself. It has no
    fields."""

    kind: ClassVar[str] = "sample_service_started"

    def fields_json(self) -> dict[str, Any]:
        return {}


@dataclass(frozen=True)
class TrainingModeChanged(RecipeEvent):
    """The scenario's training mode changed: ``training_mode`` is ``auto`` or ``manual``, the mode of the jobs that
    start from now on. A recipe gets it only for a mode that it supports (``RecipeFacts.training_modes``)."""

    kind: ClassVar[str] = "training_mode_changed"
    training_mode: str

    def __post_init__(self) -> None:
        if self.training_mode not in ("auto", "manual"):
            raise ValueError("training_mode is auto or manual")

    def fields_json(self) -> dict[str, Any]:
        return {"training_mode": self.training_mode}


@dataclass(frozen=True)
class ServedChanged(RecipeEvent):
    """The artifacts that the scenario serves changed: ``served`` is their new ``ServedArtifacts``."""

    kind: ClassVar[str] = "served"
    served: ServedArtifacts

    def fields_json(self) -> dict[str, Any]:
        return {"served": self.served.to_json()}


@dataclass(frozen=True)
class JobEnded(RecipeEvent):
    """A job of the scenario ended.

    Values: ``job_id`` is the job's non-empty ID and ``outcome`` its ``JobOutcome``. ``request_id`` is the non-empty
    ID of the training request that the job answered, or None for an automatic job. ``artifact_id`` is the non-empty
    ID of the artifact of the job's last checkpoint, or None for a job that published none. Both come from the
    scenario's commit history, and both are None when the history does not hold the job's commits.
    ``recipe_call_id`` is the non-empty call ID of the receiving trainer's ``RequestTraining`` that filed the
    request. It is None for other requests, automatic jobs and events that predate the field.
    """

    kind: ClassVar[str] = "job_ended"
    job_id: str
    outcome: JobOutcome
    request_id: str | None = None
    artifact_id: str | None = None
    recipe_call_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("job_id is a non-empty string")
        for name, value in (
            ("request_id", self.request_id),
            ("artifact_id", self.artifact_id),
            ("recipe_call_id", self.recipe_call_id),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} is a non-empty string or None")
        if self.recipe_call_id is not None and self.request_id is None:
            raise ValueError("a recipe_call_id requires a request_id")

    def fields_json(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "outcome": self.outcome.to_dict(),
            "request_id": self.request_id,
            "artifact_id": self.artifact_id,
            **({"recipe_call_id": self.recipe_call_id} if self.recipe_call_id is not None else {}),
        }


@dataclass(frozen=True)
class ArtifactMade(RecipeEvent):
    """Training made an artifact: ``artifact_id`` is the non-empty ID by which control names it while it decides, and
    ``made`` what changed (``MadeArtifact``). Control decides before it publishes the artifact, so for a training
    step's artifact the ID names the commit (``<scenario>:commit:<number>``). ``request_id`` is the non-empty ID of
    the training request whose job made the artifact, or None for an automatic job."""

    kind: ClassVar[str] = "artifact_made"
    artifact_id: str
    made: MadeArtifact
    request_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id is a non-empty string")
        if self.request_id is not None and (not isinstance(self.request_id, str) or not self.request_id):
            raise ValueError("request_id is a non-empty string or None")

    def fields_json(self) -> dict[str, Any]:
        return {"artifact_id": self.artifact_id, "made": self.made.to_json(), "request_id": self.request_id}


@dataclass(frozen=True)
class ArtifactEvaluated(RecipeEvent):
    """An evaluation of an artifact finished: ``artifact_id`` is its non-empty ID, ``evaluation`` its scores, and
    ``mean_score`` the evaluation's mean score by its request's weighting (a collection weights its benchmarks), a
    finite number, or None when no rollout has a score. ``request_id`` is the non-empty ID of the training request whose
    job made the artifact, or None for an artifact of an automatic job or of no job. ``source_uri`` is the non-empty
    URI from which the artifact was imported, or None for an artifact of no import."""

    kind: ClassVar[str] = "artifact_evaluated"
    artifact_id: str
    evaluation: PolicyEvaluation
    mean_score: float | None = None
    request_id: str | None = None
    source_uri: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id is a non-empty string")
        for name, value in (("request_id", self.request_id), ("source_uri", self.source_uri)):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} is a non-empty string or None")
        score = self.mean_score
        if score is not None and (
            isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
        ):
            raise ValueError("mean_score is a finite number or None")

    def fields_json(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "evaluation": self.evaluation.to_json(),
            "mean_score": self.mean_score,
            "request_id": self.request_id,
            "source_uri": self.source_uri,
        }


@dataclass(frozen=True)
class TrainingRequested(RecipeEvent):
    """A training request of the scenario (``POST /reef/train``): ``request`` is the ``TrainingRequest``."""

    kind: ClassVar[str] = "training_request"
    request: TrainingRequest

    def fields_json(self) -> dict[str, Any]:
        return {"request_id": self.request.id, "request": self.request.to_json()}


@dataclass(frozen=True)
class RecordsConsumed(RecipeEvent):
    """A commit of the scenario named ``record_ids``, records that the recipe skipped (``SkipRecords``): control gives
    none of them again, also after a restart.

    Values: ``record_ids`` is a non-empty tuple of distinct non-empty record IDs. Purpose: control gives it after the
    commit is durable, so that the recipe can forget the records.
    """

    kind: ClassVar[str] = "records_consumed"
    record_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.record_ids or not all(isinstance(record_id, str) and record_id for record_id in self.record_ids):
            raise ValueError("record_ids is a non-empty tuple of non-empty record IDs")
        if len(set(self.record_ids)) != len(self.record_ids):
            raise ValueError("record_ids are distinct")

    def fields_json(self) -> dict[str, Any]:
        return {"record_ids": list(self.record_ids)}


@dataclass(frozen=True)
class JobSlotFree(RecipeEvent):
    """The scenario's trainer can submit one job now, and no training request waits for it.

    Values: ``data_id`` is the non-empty ID that control gives the job's data. ``sample_count`` is a positive int,
    the fewest samples of an automatic job, or None when control starts no automatic job now. Purpose: control gives
    it when it reserves the next job; the recipe answers ``StartJob`` of the samples that it trains next, or nothing.
    """

    kind: ClassVar[str] = "job_slot_free"
    data_id: str
    sample_count: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.data_id, str) or not self.data_id:
            raise ValueError("data_id is a non-empty string")
        if self.sample_count is not None and (
            not isinstance(self.sample_count, int) or isinstance(self.sample_count, bool) or self.sample_count < 1
        ):
            raise ValueError("sample_count is a positive int or None")

    def fields_json(self) -> dict[str, Any]:
        return {"data_id": self.data_id, "sample_count": self.sample_count}


@dataclass(frozen=True)
class CallFinished(RecipeEvent):
    """A call that the recipe asked control to make finished (``CallModel``, ``GenerateTasks``).

    Values: ``call_id`` is the non-empty ID that the recipe gave the call. Exactly one of ``result``, a JSON object,
    and ``error``, a non-empty message, is not None. A training failure after acceptance can carry the
    non-empty ``request_id`` of the committed request. On confirmed cancellation the error can carry
    ``cancelled_id``, the non-empty ID of the cancelled job or evaluation.
    """

    kind: ClassVar[str] = "call_finished"
    call_id: str
    result: Mapping[str, Any] | None = None
    error: str | None = None
    request_id: str | None = None
    cancelled_id: str | None = None

    def __post_init__(self) -> None:
        if self.cancelled_id is not None and (
            self.error is None or not isinstance(self.cancelled_id, str) or not self.cancelled_id
        ):
            raise ValueError("a cancelled call needs an error and a non-empty ID")
        if self.request_id is not None and (
            self.error is None or not isinstance(self.request_id, str) or not self.request_id
        ):
            raise ValueError("a failed training call needs a non-empty request ID")
        if not isinstance(self.call_id, str) or not self.call_id:
            raise ValueError("call_id is a non-empty string")
        if (self.result is None) == (self.error is None):
            raise ValueError("a finished call has a result or an error, not both")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise ValueError("error is a non-empty message")

    def fields_json(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "result": None if self.result is None else dict(self.result),
            "error": self.error,
            **({"cancelled_id": self.cancelled_id} if self.cancelled_id else {}),
            **({"request_id": self.request_id} if self.request_id is not None else {}),
        }


@dataclass(frozen=True)
class CommandGiven(RecipeEvent):
    """A client gave the recipe a command, such as a retry of a step that the recipe waits on.

    Values: ``command`` is one of the recipe's own command names (``RecipeFacts.commands``). ``arguments`` is the
    JSON object that the client sent with it; the recipe defines its keys, and control does not read them.
    """

    kind: ClassVar[str] = "command"
    command: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command:
            raise ValueError("command is a non-empty string")
        if not isinstance(self.arguments, Mapping):
            raise ValueError("arguments is a JSON object")

    def fields_json(self) -> dict[str, Any]:
        return {"command": self.command, "arguments": dict(self.arguments)}


@dataclass(frozen=True)
class SamplesMade(RecipeEvent):
    """The samples service made the samples of record sets that the recipe asked for (``RequestSamples``).

    Values: ``sets`` is a non-empty tuple of the ``SetToMake`` that the recipe sent, and ``made`` holds what the
    service made of each, in the same order: ``made[i].set_id == sets[i].set_id``. A ``made`` that is not ``ready``
    holds no samples: the set cannot train (``skipped``), or the scenario no longer holds a record of it
    (``missing``).
    """

    kind: ClassVar[str] = "samples_made"
    sets: tuple[SetToMake, ...]
    made: tuple[MadeSet, ...]

    def __post_init__(self) -> None:
        if not self.sets or len(self.sets) != len(self.made):
            raise ValueError("samples made name one or more sets, each with what the service made of it")
        if any(sent.set_id != made.set_id for sent, made in zip(self.sets, self.made, strict=True)):
            raise ValueError("what the service made of a set names the set's ID")

    def fields_json(self) -> dict[str, Any]:
        return {"sets": [sent.to_json() for sent in self.sets], "made": [made.to_json() for made in self.made]}


def event_from_json(value: Mapping[str, Any]) -> RecipeEvent:
    """The event that ``RecipeEvent.to_json`` wrote as ``value``.

    Raise ``ValueError`` for an unknown ``kind``, and ``KeyError``, ``TypeError`` or ``ValueError`` for malformed fields.
    """
    kind = value["kind"]
    if kind == RecordArrived.kind:
        link = value["link"]
        return RecordArrived(
            AgentRecord.from_json(value["record"]),
            value["replay"],
            None if link is None else RecordLink(link["parent"], link["entry_count"]),
        )
    if kind == TimePassed.kind:
        return TimePassed(value["now"])
    if kind == SampleServiceStarted.kind:
        return SampleServiceStarted()
    if kind == TrainingModeChanged.kind:
        return TrainingModeChanged(value["training_mode"])
    if kind == ServedChanged.kind:
        return ServedChanged(ServedArtifacts.from_json(value["served"]))
    if kind == JobEnded.kind:
        return JobEnded(
            value["job_id"],
            JobOutcome.from_dict(value["outcome"]),
            value["request_id"],
            value["artifact_id"],
            recipe_call_id=value.get("recipe_call_id"),
        )
    if kind == ArtifactMade.kind:
        return ArtifactMade(value["artifact_id"], MadeArtifact.from_json(value["made"]), value.get("request_id"))
    if kind == ArtifactEvaluated.kind:
        return ArtifactEvaluated(
            value["artifact_id"],
            PolicyEvaluation.from_json(value["evaluation"]),
            value.get("mean_score"),
            value.get("request_id"),
            value.get("source_uri"),
        )
    if kind == TrainingRequested.kind:
        return TrainingRequested(TrainingRequest.from_json(value["request"], request_id=value["request_id"]))
    if kind == RecordsConsumed.kind:
        return RecordsConsumed(tuple(value["record_ids"]))
    if kind == JobSlotFree.kind:
        return JobSlotFree(value["data_id"], value["sample_count"])
    if kind == SamplesMade.kind:
        return SamplesMade(
            tuple(SetToMake.from_json(entry) for entry in value["sets"]),
            tuple(MadeSet.from_json(entry) for entry in value["made"]),
        )
    if kind == CommandGiven.kind:
        return CommandGiven(value["command"], dict(value["arguments"]))
    if kind == CallFinished.kind:
        return CallFinished(
            value["call_id"],
            value["result"],
            value["error"],
            request_id=value.get("request_id"),
            cancelled_id=value.get("cancelled_id"),
        )
    raise ValueError(f"unknown recipe event kind {kind!r}")
