"""The decisions that a recipe gives control. Control checks each decision before it acts on it.

Each decision is a frozen value with a JSON form (``to_json``, ``decision_from_json``). A decision names only what
control gave the recipe or what the recipe made: records, samples, artifacts and calls of its own scenario.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from reef.control.recipe.interface.plan import JobPlan
from reef.core.work.samples import SetToMake
from reef.protocol.base import JsonValue
from reef.protocol.samples import Sample, sample_from_dict, sample_to_dict
from reef.protocol.training import command_sets
from reef.samples.generated_tasks.results import TaskRolloutResult
from reef.samples.generated_tasks.training import TaskToStore


def check_deadline(deadline: float | None) -> None:
    """A finite UTC time in seconds since the epoch, or None for a call without a deadline."""
    if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
        raise ValueError("deadline must be finite epoch seconds")


def check_ids(ids: tuple[str, ...], name: str) -> None:
    """Raise ``ValueError`` unless ``ids`` is a non-empty tuple of distinct non-empty strings."""
    if not ids or not all(isinstance(item, str) and item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{name} is a non-empty tuple of distinct non-empty IDs")


def check_name(value: object, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} is a non-empty string")


class RecipeDecision(ABC):
    """One decision that a recipe gives control.

    Values: a subclass is a frozen dataclass whose ``kind`` names it in JSON. Operations: ``to_json`` gives a JSON
    object with ``kind`` and the fields; ``decision_from_json`` reads it back, so that
    ``decision_from_json(decision.to_json()) == decision``. Purpose: ``RecipeAlgorithm.handle`` returns decisions;
    control checks and carries them out.
    """

    kind: ClassVar[str]

    @abstractmethod
    def fields_json(self) -> dict[str, Any]:
        """The decision's fields as JSON, without ``kind``."""

    def to_json(self) -> dict[str, Any]:
        """The decision as a JSON object: ``kind`` and its fields."""
        return {"kind": self.kind, **self.fields_json()}


@dataclass(frozen=True)
class SampleSet:
    """The samples of one record set: a group of records whose samples a recipe makes together.

    Values: ``set_id`` is the set's non-empty ID, the ID of one of its records. ``samples`` is a tuple of
    ``Sample``. Control names sample ``i`` of the set ``<set_id>:<i>``, prefixed with the trainer's component when
    the scenario has several. Purpose: a ``MakeSamples`` decision holds one or more.
    """

    set_id: str
    samples: tuple[Sample, ...]

    def __post_init__(self) -> None:
        check_name(self.set_id, "set_id")

    def to_json(self) -> dict[str, Any]:
        """This set as a JSON object, which ``from_json`` reads back."""
        return {"set_id": self.set_id, "samples": [sample_to_dict(sample) for sample in self.samples]}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> SampleSet:
        """The set that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(value["set_id"], tuple(sample_from_dict(sample) for sample in value["samples"]))


@dataclass(frozen=True)
class MakeSamples(RecipeDecision):
    """The records ``record_ids`` become the samples of ``sets``, which train together; the records are consumed.

    Values: ``record_ids`` is a non-empty tuple of distinct record IDs. ``sets`` is a non-empty tuple of
    ``SampleSet`` with distinct IDs. When the sets hold more than one sample, the samples form one group, named
    after the first set. ``stale`` is true when the recipe finds the samples stale against the served artifacts;
    control stores them with the stale mark. Control stores the samples and marks the records consumed.
    """

    kind: ClassVar[str] = "make_samples"
    record_ids: tuple[str, ...]
    sets: tuple[SampleSet, ...]
    stale: bool = False

    def __post_init__(self) -> None:
        check_ids(self.record_ids, "record_ids")
        check_ids(tuple(sample_set.set_id for sample_set in self.sets), "the IDs of sets")

    def fields_json(self) -> dict[str, Any]:
        return {
            "record_ids": list(self.record_ids),
            "sets": [sample_set.to_json() for sample_set in self.sets],
            "stale": self.stale,
        }


@dataclass(frozen=True)
class MakeNamedSample(RecipeDecision):
    """The recipe made the sample ``sample`` from no record set, such as a generated task, under the non-empty
    ``name``; it trains by itself. Control names it ``name``, prefixed as ``SampleSet`` samples are. ``stale`` is as
    in ``MakeSamples``."""

    kind: ClassVar[str] = "make_named_sample"
    name: str
    sample: Sample
    stale: bool = False

    def __post_init__(self) -> None:
        check_name(self.name, "name")

    def fields_json(self) -> dict[str, Any]:
        return {"name": self.name, "sample": sample_to_dict(self.sample), "stale": self.stale}


@dataclass(frozen=True)
class SkipRecords(RecipeDecision):
    """The records ``record_ids`` train nothing, for the non-empty ``reason``; control releases them."""

    kind: ClassVar[str] = "skip_records"
    record_ids: tuple[str, ...]
    reason: str

    def __post_init__(self) -> None:
        check_ids(self.record_ids, "record_ids")
        check_name(self.reason, "reason")

    def fields_json(self) -> dict[str, Any]:
        return {"record_ids": list(self.record_ids), "reason": self.reason}


@dataclass(frozen=True)
class MarkStale(RecipeDecision):
    """The stored samples ``sample_ids`` are stale: no automatic job takes them."""

    kind: ClassVar[str] = "mark_stale"
    sample_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        check_ids(self.sample_ids, "sample_ids")

    def fields_json(self) -> dict[str, Any]:
        return {"sample_ids": list(self.sample_ids)}


@dataclass(frozen=True)
class StartJob(RecipeDecision):
    """Start a job of the samples that ``plan`` names, with the job parameters ``parameters``.

    Values: ``plan`` is a ``JobPlan``. ``parameters`` is a JSON object, the job's parameters (its ``objective`` and
    others), which the training backend checks. ``request_id`` is the training request that the job answers, or
    None for an automatic job.
    """

    kind: ClassVar[str] = "start_job"
    plan: JobPlan
    parameters: Mapping[str, Any] = field(default_factory=dict)
    request_id: str | None = None

    def __post_init__(self) -> None:
        if self.request_id is not None:
            check_name(self.request_id, "request_id")

    def fields_json(self) -> dict[str, Any]:
        return {"plan": self.plan.to_json(), "parameters": dict(self.parameters), "request_id": self.request_id}


@dataclass(frozen=True)
class Activate(RecipeDecision):
    """The artifact ``artifact_id`` serves."""

    kind: ClassVar[str] = "activate"
    artifact_id: str

    def __post_init__(self) -> None:
        check_name(self.artifact_id, "artifact_id")

    def fields_json(self) -> dict[str, Any]:
        return {"artifact_id": self.artifact_id}


@dataclass(frozen=True)
class KeepInactive(RecipeDecision):
    """The artifact ``artifact_id`` does not serve."""

    kind: ClassVar[str] = "keep_inactive"
    artifact_id: str

    def __post_init__(self) -> None:
        check_name(self.artifact_id, "artifact_id")

    def fields_json(self) -> dict[str, Any]:
        return {"artifact_id": self.artifact_id}


@dataclass(frozen=True)
class CallModel(RecipeDecision):
    """Call the model ``model`` with the chat request ``request``; the result arrives as ``CallFinished(call_id)``.

    Values: ``call_id`` is a non-empty ID that the recipe chooses. ``model`` is the non-empty name of a model that
    the deployment configures. ``request`` is the JSON body of an OpenAI chat completion request.
    """

    kind: ClassVar[str] = "call_model"
    call_id: str
    model: str
    request: Mapping[str, Any]

    def __post_init__(self) -> None:
        check_name(self.call_id, "call_id")
        check_name(self.model, "model")

    def fields_json(self) -> dict[str, Any]:
        return {"call_id": self.call_id, "model": self.model, "request": dict(self.request)}


@dataclass(frozen=True)
class RequestSamples(RecipeDecision):
    """Ask the samples service for the samples of the record sets ``sets``; the results arrive as ``SamplesMade``.

    Values: ``sets`` is a non-empty tuple of ``SetToMake`` with distinct set IDs. Control queues them as
    ``make_samples`` items, with the trainer's samples class and its config, and gives each set's result back. A set
    of an item that the queue lost is queued again; a set of an item that failed comes back ``skipped``.
    """

    kind: ClassVar[str] = "request_samples"
    sets: tuple[SetToMake, ...]

    def __post_init__(self) -> None:
        check_ids(tuple(record_set.set_id for record_set in self.sets), "the IDs of sets")

    def fields_json(self) -> dict[str, Any]:
        return {"sets": [record_set.to_json() for record_set in self.sets]}


@dataclass(frozen=True)
class GenerateTasks(RecipeDecision):
    """Ask the deployment's task generator for one round; the result arrives as ``CallFinished(call_id)``.

    Values: ``call_id`` is a non-empty ID that the recipe chooses; ``request`` is the generator's JSON request.
    """

    kind: ClassVar[str] = "generate_tasks"
    call_id: str
    request: Mapping[str, Any]

    def __post_init__(self) -> None:
        check_name(self.call_id, "call_id")

    def fields_json(self) -> dict[str, Any]:
        return {"call_id": self.call_id, "request": dict(self.request)}


@dataclass(frozen=True)
class StartEvaluation(RecipeDecision):
    """Start an evaluation of an artifact of the recipe's scenario; its end arrives as ``CallFinished(call_id)``.

    At or after ``deadline`` (epoch seconds), control may only cancel this call. None imposes no cutoff.

    Values: ``call_id`` is a non-empty ID that the recipe chooses. ``request`` is the JSON body of an evaluation
    request of the scenario, ``artifact_id`` when it evaluates an artifact and the evaluation's settings, without
    ``start_id``: control makes the start ID from ``call_id``. So a ``call_id`` starts at most one evaluation, and a decision that repeats a
    ``call_id`` with the same ``request`` gets the end of the first one.

    The ``result`` of the ``CallFinished`` of an evaluation that finished is ``{"evaluation_id": <ID>,
    "mean_score": <number or null>, "evaluation": <PolicyEvaluation JSON>}``. Its ``error`` says why control refused
    the request, or why the evaluation failed.
    If ``cancel`` is True, cancel this same call and report how it ended.
    """

    kind: ClassVar[str] = "start_evaluation"
    call_id: str
    request: Mapping[str, Any]
    cancel: bool = False
    deadline: float | None = None

    def __post_init__(self) -> None:
        check_deadline(self.deadline)
        check_name(self.call_id, "call_id")
        if type(self.cancel) is not bool:
            raise ValueError("cancel must be a boolean")
        if "start_id" in self.request:
            raise ValueError("the request of StartEvaluation names no start_id: control makes it from call_id")

    def fields_json(self) -> dict[str, Any]:
        return {
            **({"deadline": self.deadline} if self.deadline is not None else {}),
            "call_id": self.call_id,
            "request": dict(self.request),
            **({"cancel": self.cancel} if self.cancel else {}),
        }


@dataclass(frozen=True)
class ProcessTrajectories(RecipeDecision):
    """Ask the deployment's trajectory processor for one run; its end arrives as ``CallFinished(call_id)``.

    At or after ``deadline`` (epoch seconds), control may only cancel this call. None imposes no cutoff.

    Values: ``call_id`` is a non-empty ID that the recipe chooses. ``request`` is the processor's JSON request, such
    as the evaluation whose trajectories the run reads and the steps that it applies. Control does not read it. A
    ``call_id`` starts at most one run, and a decision that repeats a ``call_id`` gets the end of the first one.

    The ``result`` of the ``CallFinished`` of a run that finished is the processor's JSON result, such as the name of
    the trajectory set that the run wrote and its counts. Its ``error`` says why the processor refused the request,
    why the run failed, or that the deployment has no trajectory processor.
    """

    kind: ClassVar[str] = "process_trajectories"
    call_id: str
    request: Mapping[str, Any]
    deadline: float | None = None

    def __post_init__(self) -> None:
        check_deadline(self.deadline)
        check_name(self.call_id, "call_id")

    def fields_json(self) -> dict[str, Any]:
        return {
            **({"deadline": self.deadline} if self.deadline is not None else {}),
            "call_id": self.call_id,
            "request": dict(self.request),
        }


@dataclass(frozen=True)
class RequestTraining(RecipeDecision):
    """File a training request of the recipe's scenario; control answers with ``CallFinished(call_id)``.

    At or after ``deadline`` (epoch seconds), control may only cancel this call. None imposes no cutoff.

    Values: ``call_id`` is a non-empty ID that the recipe chooses. ``request`` is the JSON body of a training request
    (``POST /reef/train``): its ``text``, its trajectory sets or benchmarks in ``sets``, ``train_from`` and
    ``parameters``. Control makes the request's ID from ``call_id``. So a ``call_id`` files at most one request, and
    a decision that repeats a ``call_id`` gets the answer of the first one.

    The ``result`` of the ``CallFinished`` of a request that control queued is ``{"request_id": <ID>, "samples":
    <count>}``. Its ``error`` says why control refused the request. The request then trains as one that a client
    filed: the recipe plans its job (``TrainingRequested``) and gets the job's end (``JobEnded``).
    A non-empty ``cancel_request_id`` asks control to cancel the previously accepted request of this call.
    """

    kind: ClassVar[str] = "request_training"
    call_id: str
    request: Mapping[str, Any]
    cancel_request_id: str | None = None
    deadline: float | None = None

    def __post_init__(self) -> None:
        check_deadline(self.deadline)
        check_name(self.call_id, "call_id")
        command_sets(self.request)
        if self.cancel_request_id is not None:
            check_name(self.cancel_request_id, "cancel_request_id")

    def fields_json(self) -> dict[str, Any]:
        return {
            **({"deadline": self.deadline} if self.deadline is not None else {}),
            "call_id": self.call_id,
            "request": dict(self.request),
            **({"cancel_request_id": self.cancel_request_id} if self.cancel_request_id else {}),
        }


@dataclass(frozen=True)
class SaveTaskResults(RecipeDecision):
    """Save the first rollout result of each train task of ``results`` in the trainer's generated-task store.

    Values: ``results`` is a non-empty tuple of ``TaskRolloutResult`` with distinct task names. Control saves each
    one unless its task has a result, and saves a result whose write failed again before it runs the next generation
    job. Purpose: a generated-task stage gives the results of a task job's end.
    """

    kind: ClassVar[str] = "save_task_results"
    results: tuple[TaskRolloutResult, ...]

    def __post_init__(self) -> None:
        check_ids(tuple(result.task_name for result in self.results), "the task names of results")

    def fields_json(self) -> dict[str, Any]:
        return {"results": [result.document() for result in self.results]}


@dataclass(frozen=True)
class StorePublishedTasks(RecipeDecision):
    """Store each sample of a published train task of ``tasks`` as the trainer's sample.

    Values: ``tasks`` is a non-empty tuple of ``TaskToStore`` with distinct pairs of task name and use. Control reads
    each task's files from the trainer's generated-task store and stores the sample of its use under
    ``sample_name``, as ``MakeNamedSample`` does; a task whose files cannot be read now is left out. Purpose: a
    generated-task stage names the samples that it needs, so the stage reads no task file.
    """

    kind: ClassVar[str] = "store_published_tasks"
    tasks: tuple[TaskToStore, ...]

    def __post_init__(self) -> None:
        check_ids(tuple(f"{task.task.name}@{task.use_index}" for task in self.tasks), "the uses of tasks")

    def fields_json(self) -> dict[str, Any]:
        return {"tasks": [task.to_json() for task in self.tasks]}


@dataclass(frozen=True)
class WriteTaskDocuments(RecipeDecision):
    """Write each document of ``documents`` to the trainer's generated-task store.

    Values: ``documents`` is a non-empty tuple of pairs ``(key, text)`` with distinct non-empty keys. A document is
    written once: control writes each one, and an identical document that the store holds changes nothing
    (``TaskStore.write_document``). Purpose: a generated-task stage's training pool keeps its uses, retirements and
    reviews.
    """

    kind: ClassVar[str] = "write_task_documents"
    documents: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        check_ids(tuple(key for key, _ in self.documents), "the keys of documents")
        if not all(isinstance(text, str) for _, text in self.documents):
            raise ValueError("a document is text")

    def fields_json(self) -> dict[str, Any]:
        return {"documents": [{"key": key, "text": text} for key, text in self.documents]}


@dataclass(frozen=True)
class WithdrawSamples(RecipeDecision):
    """The stored samples ``sample_ids`` no longer train: control removes each one that is the trainer's own and
    that no job of the trainer trained, and keeps the others.

    Values: ``sample_ids`` is a non-empty tuple of distinct sample IDs. Purpose: a generated-task stage withdraws the
    waiting samples of the tasks that its training pool retired.
    """

    kind: ClassVar[str] = "withdraw_samples"
    sample_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        check_ids(self.sample_ids, "sample_ids")

    def fields_json(self) -> dict[str, Any]:
        return {"sample_ids": list(self.sample_ids)}


@dataclass(frozen=True)
class PutState(RecipeDecision):
    """Store the JSON value ``value`` under the non-empty ``key`` of the recipe's own state; None deletes it.

    The recipe reads the value back with ``ControlQueries.state(key)``, also after a restart of control. The state
    belongs to the trainer of the scenario, not to the recipe class: a recipe that replaces another on the scenario
    reads what the other stored, so a recipe names its keys after itself.
    """

    kind: ClassVar[str] = "put_state"
    key: str
    value: JsonValue

    def __post_init__(self) -> None:
        check_name(self.key, "key")
        try:
            json.dumps(self.value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"the value of the state {self.key!r} is a JSON value with finite numbers") from exc

    def fields_json(self) -> dict[str, Any]:
        return {"key": self.key, "value": self.value}


@dataclass(frozen=True)
class LogMetrics(RecipeDecision):
    """Log the finite numbers ``values``, by name, to experiment tracking under the non-empty ``namespace``."""

    kind: ClassVar[str] = "log_metrics"
    namespace: str
    values: Mapping[str, float]

    def __post_init__(self) -> None:
        check_name(self.namespace, "namespace")
        for name, value in self.values.items():
            check_name(name, "a metric name")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"metric {name!r} is a finite number")

    def fields_json(self) -> dict[str, Any]:
        return {"namespace": self.namespace, "values": dict(self.values)}


def decision_from_json(value: Mapping[str, Any]) -> RecipeDecision:
    """The decision that ``RecipeDecision.to_json`` wrote as ``value``.

    Raise ``ValueError`` for an unknown ``kind``, and ``KeyError``, ``TypeError`` or ``ValueError`` for malformed fields.
    """
    kind = value["kind"]
    if kind == MakeSamples.kind:
        return MakeSamples(
            tuple(value["record_ids"]), tuple(SampleSet.from_json(entry) for entry in value["sets"]), value["stale"]
        )
    if kind == MakeNamedSample.kind:
        return MakeNamedSample(value["name"], sample_from_dict(value["sample"]), value["stale"])
    if kind == SkipRecords.kind:
        return SkipRecords(tuple(value["record_ids"]), value["reason"])
    if kind == MarkStale.kind:
        return MarkStale(tuple(value["sample_ids"]))
    if kind == StartJob.kind:
        return StartJob(JobPlan.from_json(value["plan"]), dict(value["parameters"]), value["request_id"])
    if kind == Activate.kind:
        return Activate(value["artifact_id"])
    if kind == KeepInactive.kind:
        return KeepInactive(value["artifact_id"])
    if kind == CallModel.kind:
        return CallModel(value["call_id"], value["model"], dict(value["request"]))
    if kind == RequestSamples.kind:
        return RequestSamples(tuple(SetToMake.from_json(entry) for entry in value["sets"]))
    if kind == GenerateTasks.kind:
        return GenerateTasks(value["call_id"], dict(value["request"]))
    if kind == ProcessTrajectories.kind:
        return ProcessTrajectories(value["call_id"], dict(value["request"]), deadline=value.get("deadline"))
    if kind == RequestTraining.kind:
        return RequestTraining(
            value["call_id"],
            dict(value["request"]),
            value.get("cancel_request_id", None),
            deadline=value.get("deadline"),
        )
    if kind == StartEvaluation.kind:
        return StartEvaluation(
            value["call_id"], dict(value["request"]), value.get("cancel", False), deadline=value.get("deadline")
        )
    if kind == SaveTaskResults.kind:
        return SaveTaskResults(tuple(TaskRolloutResult.from_document(result) for result in value["results"]))
    if kind == StorePublishedTasks.kind:
        return StorePublishedTasks(tuple(TaskToStore.from_json(entry) for entry in value["tasks"]))
    if kind == WriteTaskDocuments.kind:
        return WriteTaskDocuments(tuple((entry["key"], entry["text"]) for entry in value["documents"]))
    if kind == WithdrawSamples.kind:
        return WithdrawSamples(tuple(value["sample_ids"]))
    if kind == PutState.kind:
        return PutState(value["key"], value["value"])
    if kind == LogMetrics.kind:
        return LogMetrics(value["namespace"], dict(value["values"]))
    raise ValueError(f"unknown recipe decision kind {kind!r}")
