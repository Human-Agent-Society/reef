"""Serving requests, the routes that completed requests publish, and the stops of replaced routes.

Control selects artifacts under its control lease. Inference publishes routes and finishes their work under its work lease.
The newest request of a scenario supplies its startup status and stays through queue cleanup.
Direct route writes retain their control lease checks for callers that manage routes without startup work.

The messages of the ``serving`` and ``inference-owner`` work queues and their contracts (``SERVING_CONTRACT`` and
``INFERENCE_OWNER_CONTRACT``) are also here.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from typing import Literal, Self

from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ReefError
from reef.core.messages import (
    EmptyMessage,
    Message,
    MessageError,
    read_int,
    read_number,
    read_object,
    read_optional_number,
    read_optional_object,
    read_string,
    read_text,
    read_texts,
    stored_object,
)
from reef.core.served_models import ScenarioModel, ScheduledStop, ServedArtifact, ServedBesideArtifact
from reef.storage.coordination.contracts import QueueContract, WorkKind
from reef.storage.coordination.work_queue import JsonValue, WorkItem

SERVING_QUEUE = "serving"
SERVING_KIND = "serve"
STOP_SERVING_KIND = "stop_serving"
#: The kind of an item that asks inference to serve one artifact, with no route: an evaluation rollout's model.
SERVE_ARTIFACT_KIND = "serve_artifact"
INFERENCE_OWNER_QUEUE = "inference-owner"
#: The metadata key of a serving request that control made to retry a failed request by itself: the number of such
#: retries of the same payload in a row, a positive int. A request without the key has the count 0.
AUTOMATIC_RETRIES = "automatic_retries"
#: The payload key of a serving request that a person made to deploy the scenario's engines again (RFC #1299): a
#: number that makes the request new. A comparison of payloads leaves it out, and recovery does not copy it.
REDEPLOY = "redeploy"
#: The metadata key of a serving request that recovery queued again after an inference owner took over: true. The
#: startup status shows such a request as starting, not pending.
RECOVERY = "recovery"
#: The error of serving work that a newer request replaced: the serving worker gives it to held work, and a new
#: request gives it to queued work.
REPLACED = "a newer serving request replaced this work"
#: The key of a startup report in a progress entry of a ``serve`` item.
STARTUP_KEY = "startup"
#: The phases of an artifact's startup, in their order (RFC #1283): ``prepare`` (the serving work waits, deploys the
#: engine, and converts or quantizes the weights), ``start`` (a machine and the weights) and ``load`` (GPU memory,
#: kernels, CUDA graphs and warm-up). ``reef.inference.startup`` reports them.
StartupPhase = Literal["prepare", "start", "load"]
#: The phases, in the order of a startup.
PHASES: tuple[StartupPhase, ...] = ("prepare", "start", "load")


def serving_serial_key(scenario: str) -> str:
    """The serial key of ``scenario``'s serving requests: its work runs in order, and the work of other scenarios
    can run at the same time (RFC #1299)."""
    return f"{SERVING_QUEUE}:{scenario}"


def automatic_retry_count(request: WorkItem) -> int:
    """The number of automatic retries in a row that ``request``, a serving request, continues:
    ``metadata[AUTOMATIC_RETRIES]``, or 0 without the key. Raise ``ReefError`` for a value that is no non-negative
    int."""
    count = request.metadata.get(AUTOMATIC_RETRIES, 0)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ReefError(f"serving request {request.id} has an invalid automatic retry count {count!r}")
    return count


def is_recovery(item: WorkItem) -> bool:
    """Whether recovery queued the serving request ``item`` again: its metadata has a true ``RECOVERY``."""
    return bool(item.metadata.get(RECOVERY))


def read_selection(value: Mapping[str, JsonValue], key: str) -> ArtifactSelection:
    """The ``ArtifactSelection`` of the JSON object at ``key``, which maps component names to artifact IDs."""
    try:
        return ArtifactSelection.from_dict(value.get(key))
    except ValueError as error:
        raise MessageError(f"{key} must be an artifact selection: {error}") from error


@dataclass(frozen=True)
class ServeRequest(Message):
    """What one scenario serves: the JSON of a ``serve`` payload that is not a withdrawal.

    Each key of ``beside`` is the artifact ID that its ``selection`` maps its ``component`` to.

    JSON keys:

    - ``artifact_id`` (string): the non-empty ID of the artifact that the scenario's model name ``active`` serves.
    - ``selection`` (object): the artifact selection that loads ``artifact_id``: each component name mapped to an
      artifact ID (a string).
    - ``aliases`` (list of string): more non-empty model names that serve ``artifact_id``; can be empty.
    - ``beside`` (object): each artifact that the scenario serves at its own route, under its ID as model name. It maps
      the artifact ID to an object with ``selection`` (an object of component name to artifact ID, the selection that
      loads the artifact) and ``component`` (string, the component name of the artifact); can be empty.
    - ``serving_config`` (object): the serving fields of the served component (RFC #1097); ``{}`` when the scenario
      sets none. Missing or null reads as ``{}``.
    - ``redeploy`` (integer): a number from 0, ``time.time_ns()``, that makes the request new when a person asked to
      deploy the engines again (RFC #1299); the engines then start again for the same selection too. Left out when
      null. Readers check only whether it is present; a comparison of payloads leaves it out.
    - ``model`` (string): the non-empty model that the scenario named when it was created (``Scenario.named_model``):
      it answers a snapshot without weights, and the runtime serves a snapshot's weights with it. Left out for a
      scenario that uses the deployment's model.

    Purpose: control makes it in ``ServedModelsPublisher.desired``; inference's ``ServingWorker`` starts it and
    publishes its routes, and the startup status (``startup_status``) reads the models that it serves.
    """

    artifact_id: str
    selection: ArtifactSelection
    aliases: tuple[str, ...]
    beside: Mapping[str, ServedBesideArtifact]
    serving_config: Mapping[str, JsonValue]
    redeploy: int | None = None
    model: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id must be a non-empty string")
        if not isinstance(self.selection, ArtifactSelection):
            raise TypeError("selection is an ArtifactSelection")
        if not isinstance(self.aliases, tuple) or not all(isinstance(name, str) and name for name in self.aliases):
            raise ValueError("aliases are a tuple of non-empty model names")
        if not isinstance(self.beside, Mapping) or not all(
            isinstance(served, ServedBesideArtifact) and served.artifact_id == artifact_id
            for artifact_id, served in self.beside.items()
        ):
            raise ValueError("beside maps artifact IDs to the ServedBesideArtifact of that ID")
        if not isinstance(self.serving_config, Mapping):
            raise TypeError("serving_config is a JSON object")
        if self.redeploy is not None and (
            isinstance(self.redeploy, bool) or not isinstance(self.redeploy, int) or self.redeploy < 0
        ):
            raise ValueError("redeploy is None or an integer from 0")
        if self.model is not None and (not isinstance(self.model, str) or not self.model):
            raise ValueError("model is None or a non-empty string")

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {
            "artifact_id": self.artifact_id,
            "selection": dict(self.selection.components),
            "aliases": list(self.aliases),
            "beside": {
                artifact_id: {"selection": dict(served.selection.components), "component": served.component}
                for artifact_id, served in self.beside.items()
            },
            "serving_config": dict(self.serving_config),
        }
        if self.redeploy is not None:
            value[REDEPLOY] = self.redeploy
        if self.model is not None:
            value["model"] = self.model
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        beside: dict[str, ServedBesideArtifact] = {}
        for artifact_id, stored in read_object(value, "beside").items():
            entry = stored_object(stored, f"beside {artifact_id}")
            component, selection = read_text(entry, "component"), read_selection(entry, "selection")
            try:
                beside[artifact_id] = ServedBesideArtifact(component, artifact_id, selection)
            except ValueError as error:
                raise MessageError(f"beside {artifact_id} is not valid: {error}") from error
        return cls(
            read_text(value, "artifact_id"),
            read_selection(value, "selection"),
            read_texts(value, "aliases"),
            beside,
            read_object(value, "serving_config", {}),
            None if REDEPLOY not in value else read_int(value, REDEPLOY),
            None if "model" not in value else read_text(value, "model"),
        )


@dataclass(frozen=True)
class ServePayload(Message):
    """The payload of a ``serve`` item: what a scenario serves, or a withdrawal.

    The JSON is either the JSON of a ``ServeRequest`` or the empty object ``{}``, a withdrawal: the scenario serves
    nothing. A reader parses any object that has a key as a ``ServeRequest``, which checks these keys.

    JSON keys:

    - ``artifact_id`` (string): the non-empty ID of the artifact that the scenario's model name ``active`` serves.
    - ``selection`` (object): the artifact selection that loads ``artifact_id``: each component name mapped to an
      artifact ID (a string).
    - ``aliases`` (list of string): more non-empty model names that serve ``artifact_id``; can be empty.
    - ``beside`` (object): each artifact that the scenario serves at its own route, under its ID as model name. It maps
      the artifact ID to an object with ``selection`` (component name to artifact ID) and ``component`` (string);
      can be empty.
    - ``serving_config`` (object): the serving fields of the served component; ``{}`` when the scenario sets none.
    - ``redeploy`` (integer): left out unless a person asked to deploy the engines again; then a number that makes
      the request new, so that the engines start again for the same selection.

    A withdrawal has none of these keys.

    Purpose: control stores it as the scenario's newest serving request (``ServedModelsWriter.request``), and the
    inference owner adds a copy when it takes over; inference's ``ServingWorker``, its recovery and the startup status
    read it.
    """

    request: ServeRequest | None

    def __post_init__(self) -> None:
        if self.request is not None and not isinstance(self.request, ServeRequest):
            raise TypeError("request is a ServeRequest or None")

    @property
    def redeploy(self) -> int | None:
        """The ``redeploy`` number of the request; None for a withdrawal."""
        return None if self.request is None else self.request.redeploy

    def without_redeploy(self) -> ServePayload:
        """The payload with no ``redeploy`` number: the selection that it asks for."""
        return self if self.request is None else ServePayload(replace(self.request, redeploy=None))

    def to_json(self) -> dict[str, JsonValue]:
        return {} if self.request is None else self.request.to_json()

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(ServeRequest.from_json(value) if value else None)


#: The payload of a withdrawal: the scenario serves nothing.
WITHDRAWAL = ServePayload(None)


@dataclass(frozen=True)
class ServeResult(Message):
    """The result of a finished ``serve`` item: the routes that it published.

    The object is empty for a withdrawal and for a request that a newer one replaced before it published.

    JSON keys:

    - ``<model name>`` (object, a ``ServedArtifact``): the route of one non-empty model name (``active``, an alias, or
      the ID of an artifact served beside): exactly the keys ``artifact_id``, ``url`` and ``model_name`` (non-empty
      strings).

    Purpose: inference stores it when it publishes the request's routes (``ServedModelsWriter.complete_request``);
    control's ``StoreChangesWatcher`` reads whether it published any.
    """

    routes: Mapping[str, ServedArtifact]

    def __post_init__(self) -> None:
        if not isinstance(self.routes, Mapping) or not all(
            isinstance(name, str) and name and isinstance(served, ServedArtifact)
            for name, served in self.routes.items()
        ):
            raise ValueError("routes map non-empty model names to served artifacts")

    def to_json(self) -> dict[str, JsonValue]:
        return {name: dict(served.to_json()) for name, served in self.routes.items()}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls({name: ServedArtifact.from_json(served) for name, served in value.items()})


@dataclass(frozen=True)
class StartupReport(Message):
    """A progress entry of a ``serve`` item: one report of an artifact's startup (RFC #1283).

    JSON keys:

    - ``startup`` (object): the report. Its keys are ``artifact_id`` (string), the non-empty ID of the artifact that
      starts, the selected one or one served beside it; ``phase`` (string), ``"prepare"``, ``"start"`` or ``"load"``
      (``PHASES``); ``detail`` (string or null), a short note of what the phase does now, such as "Quantizing to
      NVFP4"; ``estimate_seconds`` (number or null), a finite guess of the seconds until the engine is warm; and
      ``at`` (number), the finite time of the report, in seconds since the epoch. A missing ``detail`` or
      ``estimate_seconds`` reads as null.

    Purpose: an inference runtime reports it (``reef.inference.startup.report_startup``), and inference's
    ``ServingWorker`` adds it to the item's progress; the startup status (``startup_status``) reads the reports back as
    phases (``reported_steps``).
    """

    artifact_id: str
    phase: StartupPhase
    detail: str | None
    estimate_seconds: float | None
    at: float

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id must be a non-empty string")
        if self.phase not in PHASES:
            raise ValueError(f"a startup phase is one of {PHASES}, not {self.phase!r}")
        if self.detail is not None and not isinstance(self.detail, str):
            raise ValueError("a startup report's detail is text or None")
        numbers = (self.at,) if self.estimate_seconds is None else (self.at, self.estimate_seconds)
        if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in numbers):
            raise ValueError("a startup report's at and estimate_seconds are finite numbers")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            STARTUP_KEY: {
                "artifact_id": self.artifact_id,
                "phase": self.phase,
                "detail": self.detail,
                "estimate_seconds": self.estimate_seconds,
                "at": self.at,
            }
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        entry = read_object(value, STARTUP_KEY)
        phase = next((name for name in PHASES if name == entry.get("phase")), None)
        if phase is None:
            raise MessageError(f"phase must be one of {PHASES}")
        return cls(
            read_text(entry, "artifact_id"),
            phase,
            None if entry.get("detail") is None else read_string(entry, "detail"),
            read_optional_number(entry, "estimate_seconds"),
            read_number(entry, "at"),
        )


@dataclass(frozen=True)
class ServeArtifactRequest(Message):
    """The payload of a ``serve_artifact`` item: an artifact to serve with no route, such as an evaluation candidate.

    JSON keys:

    - ``selection`` (object): the artifact selection that loads the artifact: each component name mapped to an
      artifact ID (a string).
    - ``component`` (string): the non-empty name of the component of the selection to serve.

    - ``serving_config`` (object): the serving fields at admission. An empty object selects deployment defaults.
      Older items omit it and use the current serving request.
    - ``evaluation_id`` (string): the non-empty ID of the evaluation. Older items omit it.

    - ``rollout_seed`` (object): the first planned ``EvaluationRollout``, only when control prepares a dedicated
      evaluation. Control uses it to admit the first tasks once inference finishes this item.

    Purpose: control prepares one dedicated server before admitting rollouts. Otherwise the evaluation service
    adds a request in ``EvaluationRolloutWorker.served_candidate``. Inference's
    ``ServingWorker`` starts the artifact.
    """

    selection: ArtifactSelection
    component: str
    serving_config: Mapping[str, JsonValue] | None = None
    evaluation_id: str | None = None
    rollout_seed: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if self.rollout_seed is not None and (not self.evaluation_id or not isinstance(self.rollout_seed, Mapping)):
            raise ValueError("rollout_seed needs an evaluation ID and an object")
        if self.serving_config is not None and not isinstance(self.serving_config, Mapping):
            raise TypeError("serving_config must be an object")
        if self.evaluation_id is not None and (not isinstance(self.evaluation_id, str) or not self.evaluation_id):
            raise ValueError("evaluation_id must be a non-empty string")
        if not isinstance(self.selection, ArtifactSelection):
            raise TypeError("selection is an ArtifactSelection")
        if not isinstance(self.component, str) or not self.component:
            raise ValueError("component must be a non-empty string")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "selection": dict(self.selection.components),
            "component": self.component,
            **({"serving_config": dict(self.serving_config)} if self.serving_config is not None else {}),
            **({"rollout_seed": dict(self.rollout_seed)} if self.rollout_seed is not None else {}),
            **({"evaluation_id": self.evaluation_id} if self.evaluation_id is not None else {}),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(
            read_selection(value, "selection"),
            read_text(value, "component"),
            read_object(value, "serving_config") if "serving_config" in value else None,
            read_text(value, "evaluation_id") if "evaluation_id" in value else None,
            read_optional_object(value, "rollout_seed"),
        )


@dataclass(frozen=True)
class ServeArtifactResult(Message):
    """The result of a ``serve_artifact`` item: how to reach the served artifact.

    JSON keys:

    - ``served`` (object, a ``ServedArtifact``, or null): the route of the started artifact, with exactly the keys
      ``artifact_id``, ``url`` and ``model_name`` (non-empty strings); null for a runtime with no address that another
      process can call. The key must be present.

    Purpose: inference's ``ServingWorker`` stores it (``serve_artifact``); the evaluation service's
    ``EvaluationRolloutWorker.served_candidate`` that asked reads it.
    """

    served: ServedArtifact | None

    def __post_init__(self) -> None:
        if self.served is not None and not isinstance(self.served, ServedArtifact):
            raise TypeError("served is a ServedArtifact or None")

    def to_json(self) -> dict[str, JsonValue]:
        return {"served": None if self.served is None else dict(self.served.to_json())}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if "served" not in value:
            raise MessageError("served must be a served artifact or null")
        served = value["served"]
        return cls(None if served is None else ServedArtifact.from_json(served))


SERVE_KIND_CONTRACT = WorkKind(
    SERVING_KIND,
    "Serve a scenario's selected artifact and the artifacts beside it, and publish their routes; an empty payload "
    "withdraws the scenario's routes at once.",
    ServePayload,
    ServeResult,
    StartupReport,
)
STOP_SERVING_KIND_CONTRACT = WorkKind(
    STOP_SERVING_KIND,
    "Stop serving an artifact whose scheduled stop is due, when no route uses its engine any more.",
    ScheduledStop,
    EmptyMessage,
    EmptyMessage,
)
SERVE_ARTIFACT_KIND_CONTRACT = WorkKind(
    SERVE_ARTIFACT_KIND,
    "Serve one artifact with no route, such as an evaluation candidate, and give the address that reaches it.",
    ServeArtifactRequest,
    ServeArtifactResult,
    EmptyMessage,
)
SERVING_CONTRACT = QueueContract(
    SERVING_QUEUE,
    "The serving work of the inference owner. Control adds a serve item for each new selection of a scenario, with "
    "the serial key serving:<scenario>, so that the work of one scenario runs in order. The inference owner adds a "
    "stop_serving item for each due stop, with the scenario 'serving' and the serial key 'serving', so that the "
    "stops run one at a time. When it takes over, it adds a copy of each finished serve item. Control adds one "
    "serve_artifact item per dedicated evaluation before admitting rollouts. Other rollouts request their own "
    "starts. The serial key is serve_evaluation:<scenario>:<evaluation_id> when "
    "dedicated_evaluation is true in the serving config. Shared starts use serve_artifact:<scenario>:<artifact_id>.",
    ("control", "inference", "evaluation"),
    ("inference",),
    (SERVE_KIND_CONTRACT, STOP_SERVING_KIND_CONTRACT, SERVE_ARTIFACT_KIND_CONTRACT),
    {
        AUTOMATIC_RETRIES: "On a serve item that control made to retry a failed request of the same payload: the "
        "number of such retries in a row, an integer from 1; no key means 0. Control reads it to compute the next "
        "retry delay.",
        RECOVERY: "On a serve item that the inference owner added again after it took over: true. The startup "
        "status shows such an item as starting, not pending.",
    },
)
INFERENCE_OWNER_KIND_CONTRACT = WorkKind(
    INFERENCE_OWNER_QUEUE,
    "Hold the inference runtime: only the inference worker that holds this item starts and stops engines.",
    EmptyMessage,
    EmptyMessage,
    EmptyMessage,
)
INFERENCE_OWNER_CONTRACT = QueueContract(
    INFERENCE_OWNER_QUEUE,
    "The ownership of the inference runtime. Each inference worker asks for the one item, with the scenario "
    "'inference' and the serial key inference-owner. The worker that takes it owns the runtime while it renews the "
    "item's work lease.",
    ("inference",),
    ("inference",),
    (INFERENCE_OWNER_KIND_CONTRACT,),
)


class ControlLeaseConflictError(ReefError):
    """A control write carried a ``control_lease_number`` that is not the current one."""


class ServedModels(ABC):
    """Read access to ``served_models``.

    Values: the state is a partial function from ``ScenarioModel`` to ``ServedArtifact``, a function from scenario
    name to the override that its routes serve with (a JSON object, empty when the scenario sets no serving field), a
    finite set of ``ScheduledStop`` rows, and ``changed_sequence``, an integer that increases at each change of any
    of them.

    Purpose: inference replicas read the served artifact of a request's key (``read``) and the override that the
    handler applies to the request (``read_serving_config``).
    Readers find route changes by ``changed_sequence`` and startup work by ``current_request``.
    """

    @abstractmethod
    def read(self, key: ScenarioModel) -> ServedArtifact | None:
        """The served artifact of ``key``, or None when the scenario serves nothing under that name."""

    @abstractmethod
    def read_scenario(self, scenario: str) -> Mapping[str, ServedArtifact]:
        """Every row of ``scenario``, by name."""

    @abstractmethod
    def read_serving_config(self, scenario: str) -> Mapping[str, JsonValue]:
        """The override of the served component that ``scenario``'s routes serve with (RFC #1097): what the last
        published request carried, and ``{}`` before one or after a withdrawal."""

    @abstractmethod
    def read_traffic_weights(self, scenario: str) -> Mapping[str, int]:
        """The weight of each artifact in ``scenario``'s traffic split, and ``{}`` without a split."""

    @abstractmethod
    def changed_sequence(self) -> int:
        """The number of changes so far; it increases at each write, removal and stop change."""

    @abstractmethod
    def current_request(self, scenario: str) -> WorkItem | None:
        """The newest serving request for ``scenario``, or None before its first request.

        Its payload (``ServePayload``) is a withdrawal, or describes the scenario's desired artifacts.
        The work item supplies startup status; its result is ready only after its routes were published.
        """


class ServedModelsWriter(ServedModels):
    """Writes of serving work and routes, with the lease of the operation's owner.

    Control selects work with ``request``. Inference completes startup and cleanup with ``complete_request`` and ``complete_stop``.
    Direct operations ``write``, ``delete``, ``schedule_stop`` and ``delete_stop`` check ``control_lease_number``.
    A stale control number raises ``ControlLeaseConflictError`` without a change. Reads require no lease.
    """

    @abstractmethod
    def write(self, key: ScenarioModel, served: ServedArtifact, *, control_lease_number: int) -> None:
        """Make ``served`` the row of ``key``."""

    @abstractmethod
    def write_traffic_weights(self, scenario: str, weights: Mapping[str, int], *, control_lease_number: int) -> None:
        """Make ``weights`` the traffic split of ``scenario``. Empty ``weights`` remove the split.

        An artifact can have a weight before it has a route: inference then gives its requests to the active
        artifact (``InferenceReplica.route``). A withdrawal of the scenario also removes the split.
        """

    @abstractmethod
    def delete(self, key: ScenarioModel, *, control_lease_number: int) -> ServedArtifact | None:
        """Remove the row of ``key``; return the removed value, or None when there was none."""

    @abstractmethod
    def schedule_stop(self, stop: ScheduledStop, *, control_lease_number: int) -> None:
        """Add ``stop``; a stop of the same served artifact is replaced."""

    @abstractmethod
    def due_stops(self, now: float) -> tuple[ScheduledStop, ...]:
        """The scheduled stops with ``stop_after <= now``, oldest first."""

    @abstractmethod
    def delete_stop(self, served: ServedArtifact, *, control_lease_number: int) -> None:
        """Remove the scheduled stop of ``served``, if there is one."""

    def is_referenced(self, served: ServedArtifact) -> bool:
        """Whether any published route uses ``served``'s engine URL and model name."""
        return any((route.url, route.model_name) == (served.url, served.model_name) for route in self.all_served())

    @abstractmethod
    def all_served(self) -> frozenset[ServedArtifact]:
        """Every served artifact that some row names."""

    @abstractmethod
    def request(
        self,
        scenario: str,
        payload: ServePayload,
        *,
        control_lease_number: int,
        stop_delay_seconds: float = 0.0,
        retry_failed: bool = False,
        automatic_retries: int = 0,
        now: float | None = None,
    ) -> WorkItem:
        """Select ``payload`` for ``scenario`` under the control lease and return its serving work.

        An unchanged payload returns the current item, except a failed item when ``retry_failed`` is true. The
        comparison is of the JSON of the two payloads without ``redeploy``, and a payload with a ``redeploy`` number
        always makes a new item.
        A new item that retries a failed item of the same payload records the non-negative int
        ``automatic_retries`` as ``metadata[AUTOMATIC_RETRIES]`` when it is positive. Every other new item has no
        such key, so its count is 0.
        A new request fails earlier queued work with the error ``REPLACED`` and gets a new ID. Held work finishes
        without publishing.
        Each scenario's serving work has its own serial key (``serving_serial_key``). A runtime that serves more than
        one work at once locks the engines that scenarios share.
        A withdrawal (``WITHDRAWAL``) removes the routes and the serving config immediately and records a completed
        request.
        Unreferenced withdrawn routes stop after the finite, non-negative ``stop_delay_seconds``.
        """

    @abstractmethod
    def complete_request(
        self,
        item: WorkItem,
        worker_id: str,
        models: Mapping[str, ServedArtifact],
        *,
        serving_config: Mapping[str, JsonValue],
        stop_delay_seconds: float,
        owner: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        """Publish ``models`` and ``serving_config`` for ``item.scenario`` and finish its serving work in one
        transaction.

        The item must be held by ``worker_id`` in the same attempt; otherwise raise ``WorkLeaseLostError``.
        When supplied, ``owner`` must also be held in the same attempt.
        Superseded work finishes with an empty result and changes no route. Schedule its unreferenced endpoints for cleanup.
        Each model name is non-empty. Schedule unreferenced replaced routes after ``stop_delay_seconds``.
        The delay must be finite and non-negative.
        The returned finished item's result maps model names to their serialized served artifacts.
        """

    @abstractmethod
    def complete_stop(
        self,
        item: WorkItem,
        worker_id: str,
        stop: ScheduledStop,
        *,
        owner: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        """Remove ``stop`` and finish its held cleanup work in one transaction.

        A later stop of the same endpoint stays when its ``stop_after`` differs.
        An expired lease or another attempt raises ``WorkLeaseLostError`` without changing anything.
        When supplied, ``owner`` must also be held in the same attempt.
        """

    @abstractmethod
    def recover_completed(
        self,
        owner: WorkItem,
        worker_id: str,
        *,
        stop_delay_seconds: float,
        kept: Collection[ServedArtifact],
        now: float | None = None,
    ) -> None:
        """Queue completed current selections again after an inference owner takes over.

        ``owner`` is a held item of the inference-owner queue and kind, in the same attempt.
        ``kept`` holds the routes that stay until the queued selections replace them: before the runtime opens, the
        routes at a URL that it serves (``InferenceRuntime.handler_for``); after, the routes whose engines still serve
        them (``InferenceRuntime.adopt``). Remove current selections' other routes and schedule cleanup after the
        finite, non-negative delay.
        Failed, unfinished, and withdrawn requests keep their state.
        A later call queues a selection again only after its queued work completes, so the inference worker can call
        it before and after it opens the runtime.
        """


__all__ = [
    "AUTOMATIC_RETRIES",
    "INFERENCE_OWNER_CONTRACT",
    "INFERENCE_OWNER_KIND_CONTRACT",
    "INFERENCE_OWNER_QUEUE",
    "PHASES",
    "RECOVERY",
    "REDEPLOY",
    "REPLACED",
    "SERVE_ARTIFACT_KIND",
    "SERVE_ARTIFACT_KIND_CONTRACT",
    "SERVE_KIND_CONTRACT",
    "SERVING_CONTRACT",
    "SERVING_KIND",
    "SERVING_QUEUE",
    "STARTUP_KEY",
    "STOP_SERVING_KIND",
    "STOP_SERVING_KIND_CONTRACT",
    "WITHDRAWAL",
    "ControlLeaseConflictError",
    "ServeArtifactRequest",
    "ServeArtifactResult",
    "ServePayload",
    "ServeRequest",
    "ServeResult",
    "ServedModels",
    "ServedModelsWriter",
    "StartupPhase",
    "StartupReport",
    "automatic_retry_count",
    "is_recovery",
    "read_selection",
    "serving_serial_key",
]
