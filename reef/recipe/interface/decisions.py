"""The decisions that a recipe gives control. Control checks each decision before it acts on it.

Each decision is a frozen value with a JSON form (``to_json``, ``decision_from_json``). A decision names only what
control gave the recipe or what the recipe made: records, samples, artifacts and calls of its own scenario.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from reef.core.job_data import Sample, sample_from_dict, sample_to_dict
from reef.core.values import JsonValue
from reef.recipe.interface.plan import JobPlan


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
class MakeSamples(RecipeDecision):
    """The records ``record_ids`` become the samples ``samples``, which train together; the records are consumed.

    Values: ``record_ids`` is a non-empty tuple of distinct record IDs. ``samples`` is a tuple of ``Sample``, empty
    when the records make no sample. Control stores the samples and marks the records consumed.
    """

    kind: ClassVar[str] = "make_samples"
    record_ids: tuple[str, ...]
    samples: tuple[Sample, ...]

    def __post_init__(self) -> None:
        check_ids(self.record_ids, "record_ids")

    def fields_json(self) -> dict[str, Any]:
        return {"record_ids": list(self.record_ids), "samples": [sample_to_dict(sample) for sample in self.samples]}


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
class PutState(RecipeDecision):
    """Store the JSON value ``value`` under the non-empty ``key`` of the recipe's own state; None deletes it."""

    kind: ClassVar[str] = "put_state"
    key: str
    value: JsonValue

    def __post_init__(self) -> None:
        check_name(self.key, "key")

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
        return MakeSamples(tuple(value["record_ids"]), tuple(sample_from_dict(sample) for sample in value["samples"]))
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
    if kind == GenerateTasks.kind:
        return GenerateTasks(value["call_id"], dict(value["request"]))
    if kind == PutState.kind:
        return PutState(value["key"], value["value"])
    if kind == LogMetrics.kind:
        return LogMetrics(value["namespace"], dict(value["values"]))
    raise ValueError(f"unknown recipe decision kind {kind!r}")
