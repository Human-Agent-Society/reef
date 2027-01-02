"""The serving and inference-owner queues, route keys and served artifacts.

Control decides what each scenario serves and writes it to the ``served_models`` table
(``reef.storage.coordination.served_models``). An inference service reads that table on each request and sends the request to
the engine that the value names. The ``artifact_id`` of the value is the only identity that crosses services.

Reef's engines serve each load under its own model name: an adapter by its scenario and load, and full weights by
their load. Every artifact therefore has its own value, and the inference component refuses a name that it no longer
serves before any output. It also changes no weights while a request that it admitted still generates, so a request
answered under a value's name was answered by its artifact. A runtime that serves an immutable provider or sampler
revision gives the same guarantee without the component.

A scenario whose snapshot loads no weights, such as a record-only or harness scenario, is answered by the deployment's
configured model. The value of each artifact that it serves names that artifact at that model
(``InferenceRuntime.endpoint_model_name``) and identifies no weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Self

from reef.core.artifact_selection import ArtifactSelection, validate_component_name
from reef.core.message_fields import (
    INTEGER,
    NUMBER,
    OBJECT,
    STRING,
    TEXT,
    FieldCodec,
    TypeCodec,
    choice,
    listed,
    nullable,
)
from reef.core.messages import (
    DeclarativeMessage,
    EmptyMessage,
    Message,
    ReferenceKey,
    message_field,
    read_object,
    read_text,
    stored_object,
)
from reef.core.serving import PHASES, ServedArtifact, StartupPhase
from reef.core.work.queue import QueueContract, WorkItem, WorkKind
from reef.protocol.base import JsonValue, MessageError, ReefError, require_text

#: The name of a scenario's active artifact in ``ScenarioModel``.
ACTIVE = "active"
#: Seconds of route cache allowance before a stop. Handlers that register calls instead recheck the
#: binding against the shared store before sending, even on a cache hit.
CACHE_SECONDS = 5.0


@dataclass(frozen=True)
class ScenarioModel:
    """The key of one row of ``served_models``: a model that a scenario serves.

    Values: ``scenario`` is a non-empty scenario name. ``name`` is ``ACTIVE`` for the scenario's active artifact, an
    artifact ID for an artifact served beside the active one, or the name of an auxiliary model that the scenario
    configures, such as a judge. ``name`` is a non-empty string.

    Purpose: inference writes ``served_models`` under it; an inference replica reads the row of the request's key.
    """

    scenario: str
    name: str = ACTIVE

    def __post_init__(self) -> None:
        require_text(self.scenario, "scenario")
        require_text(self.name, "name")


@dataclass(frozen=True)
class ServedBesideArtifact:
    """An artifact that a scenario serves at its own route, beside its active selection.

    Values: ``component`` is a component name (``validate_component_name``). ``artifact_id`` is a non-empty artifact
    ID. ``selection`` is an ``ArtifactSelection`` that maps ``component`` to ``artifact_id``.

    Purpose: scenario history builds these values (``ScenarioArtifactCatalog.served_beside``); control puts them in a serving request
    (``ServeRequest.beside``), and the serving worker loads the selection to answer the artifact's route.
    """

    component: str
    artifact_id: str
    selection: ArtifactSelection

    def __post_init__(self) -> None:
        validate_component_name(self.component)
        if not isinstance(self.selection, ArtifactSelection):
            raise TypeError("a served artifact requires an ArtifactSelection")
        if self.selection.components.get(self.component) != self.artifact_id:
            raise ValueError("a served artifact must occur in its selection")


class SelectionCodec(TypeCodec[ArtifactSelection]):
    """A JSON object of component name to artifact ID."""

    def decode(self, value: object) -> ArtifactSelection:
        return ArtifactSelection.from_dict(value)

    def write(self, value: ArtifactSelection) -> JsonValue:
        return dict[str, JsonValue](value.components)


class ServedArtifactCodec(TypeCodec[ServedArtifact]):
    """The JSON object of a ``ServedArtifact``, with exactly its keys."""

    def decode(self, value: object) -> ServedArtifact:
        return ServedArtifact.from_json(value)

    def write(self, value: ServedArtifact) -> JsonValue:
        return dict[str, JsonValue](value.to_json())


SELECTION = SelectionCodec(ArtifactSelection, "object")
SERVED_ARTIFACT = ServedArtifactCodec(ServedArtifact, "object, a ``ServedArtifact``")


class ScheduledStop(DeclarativeMessage):
    """The payload of a ``stop_serving`` item: a withdrawn artifact and its fallback deadline.

    Purpose: the serving worker keeps a withdrawn endpoint until this deadline. A runtime that opts in can
    release it earlier once no route or registered call uses it.
    """

    served: ServedArtifact = message_field(
        "served",
        SERVED_ARTIFACT,
        "the served artifact to stop, with exactly the keys ``artifact_id``, ``url`` and ``model_name`` (non-empty "
        "strings).",
    )
    stop_after: float = message_field("stop_after", NUMBER, "the fallback stop deadline in seconds since the epoch.")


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


class BesideCodec(FieldCodec[dict[str, ServedBesideArtifact]]):
    """The artifacts served beside the active one: each artifact ID to its ``selection`` and ``component``."""

    json_type = "object"

    def read(self, value: object, key: str) -> dict[str, ServedBesideArtifact]:
        beside: dict[str, ServedBesideArtifact] = {}
        for artifact_id, stored in OBJECT.read(value, key).items():
            entry = stored_object(stored, f"{key} {artifact_id}")
            component = read_text(entry, "component")
            selection = SELECTION.read(entry.get("selection"), "selection")
            try:
                beside[artifact_id] = ServedBesideArtifact(component, artifact_id, selection)
            except ValueError as error:
                raise MessageError(f"{key} {artifact_id} is not valid: {error}", key=key) from error
        return beside

    def write(self, value: dict[str, ServedBesideArtifact]) -> JsonValue:
        return {
            artifact_id: {"selection": SELECTION.write(served.selection), "component": served.component}
            for artifact_id, served in value.items()
        }

    def unknown_keys(self, value: object) -> tuple[str, ...]:
        entries = value.values() if isinstance(value, Mapping) else ()
        known = {"selection", "component"}
        return tuple(sorted({key for entry in entries if isinstance(entry, Mapping) for key in entry.keys() - known}))

    def check(self, value: object, key: str) -> None:
        if not isinstance(value, Mapping) or not all(
            isinstance(served, ServedBesideArtifact) and served.artifact_id == artifact_id
            for artifact_id, served in value.items()
        ):
            raise MessageError(f"{key} maps artifact IDs to the ServedBesideArtifact of that ID", key=key)


class ServeRequest(DeclarativeMessage):
    """What one scenario serves: the JSON of a ``serve`` payload that is not a withdrawal.

    Each key of ``beside`` is the artifact ID that its ``selection`` maps its ``component`` to.

    Purpose: control makes it in ``ServedModelsPublisher.desired``; inference's ``ServingWorker`` starts it and
    publishes its routes, and the startup status (``StartupStatus``) reads the models that it serves.
    """

    artifact_id: str = message_field(
        "artifact_id", TEXT, "the non-empty ID of the artifact that the scenario's model name ``active`` serves."
    )
    selection: ArtifactSelection = message_field(
        "selection",
        SELECTION,
        "the artifact selection that loads ``artifact_id``: each component name mapped to an artifact ID (a string).",
    )
    aliases: tuple[str, ...] = message_field(
        "aliases", listed(TEXT), "more non-empty model names that serve ``artifact_id``; can be empty."
    )
    beside: Mapping[str, ServedBesideArtifact] = message_field(
        "beside",
        BesideCodec(),
        "each artifact that the scenario serves at its own route, under its ID as model name. It maps the artifact "
        "ID to an object with ``selection`` (an object of component name to artifact ID, the selection that loads "
        "the artifact) and ``component`` (string, the component name of the artifact); can be empty.",
    )
    serving_config: Mapping[str, JsonValue] = message_field(
        "serving_config",
        OBJECT,
        "the serving fields of the served component (RFC #1097); ``{}`` when the scenario sets none. Missing or null "
        "reads as ``{}``.",
        missing={},
        null_is_missing=True,
    )
    redeploy: int | None = message_field(
        REDEPLOY,
        INTEGER,
        "a number from 0, ``time.time_ns()``, that makes the request new when a person asked to deploy the engines "
        "again (RFC #1299); the engines then start again for the same selection too. Left out when null. Readers "
        "check only whether it is present; a comparison of payloads leaves it out.",
        default=None,
        omit_default=True,
    )
    model: str | None = message_field(
        "model",
        TEXT,
        "the non-empty model that the scenario named when it was created (``Scenario.named_model``): it answers a "
        "snapshot without weights, and the runtime serves a snapshot's weights with it. Left out for a scenario that "
        "uses the deployment's model.",
        default=None,
        omit_default=True,
    )


@dataclass(frozen=True)
class ServePayload(Message):
    """The payload of a ``serve`` item: what a scenario serves, or a withdrawal.

    The JSON is either the JSON of a ``ServeRequest`` or the empty object ``{}``, a withdrawal: the scenario serves
    nothing. A reader parses any object that has a key as a ``ServeRequest``, which checks these keys.

    Purpose: control stores it as the scenario's newest serving request (``ServingRequests.request``), and the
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

    @classmethod
    def unknown_keys(cls, value: Mapping[str, JsonValue]) -> tuple[str, ...]:
        return ServeRequest.unknown_keys(value)

    @classmethod
    def reference_keys(cls) -> tuple[ReferenceKey, ...]:
        return ServeRequest.reference_keys()


#: The payload of a withdrawal: the scenario serves nothing.
WITHDRAWAL = ServePayload(None)


@dataclass(frozen=True)
class ServeResult(Message):
    """The result of a finished ``serve`` item: the routes that it published.

    The object is empty for a withdrawal and for a request that a newer one replaced before it published. A
    replaced request still publishes when its routes drop a published one.

    JSON keys:

    - ``<model name>`` (object, a ``ServedArtifact``): the route of one non-empty model name (``active``, an alias, or
      the ID of an artifact served beside): exactly the keys ``artifact_id``, ``url`` and ``model_name`` (non-empty
      strings).

    Purpose: inference stores it when it publishes the request's routes (``ServingRequests.complete_request``);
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


class StartupReport(DeclarativeMessage):
    """A progress entry of a ``serve`` item: one report of an artifact's startup (RFC #1283).

    The JSON holds the fields in one object at the key ``startup``.

    Purpose: an inference runtime reports it (``reef.inference.startup.report_startup``), and inference's
    ``ServingWorker`` adds it to the item's progress; the startup status (``StartupStatus``) reads the reports back as
    phases (``reported_steps``).
    """

    artifact_id: str = message_field(
        "artifact_id",
        TEXT,
        "the non-empty ID of the artifact that starts, the selected one or one served beside it.",
    )
    phase: StartupPhase = message_field(
        "phase", choice(PHASES), '``"prepare"``, ``"start"`` or ``"load"`` (``PHASES``).'
    )
    detail: str | None = message_field(
        "detail",
        nullable(STRING),
        'a short note of what the phase does now, such as "Quantizing to NVFP4". Missing reads as null.',
        missing=None,
    )
    estimate_seconds: float | None = message_field(
        "estimate_seconds",
        nullable(NUMBER),
        "a finite guess of the seconds until the engine is warm. Missing reads as null.",
        missing=None,
    )
    at: float = message_field("at", NUMBER, "the finite time of the report, in seconds since the epoch.")

    def to_json(self) -> dict[str, JsonValue]:
        return {STARTUP_KEY: super().to_json()}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return super().from_json(read_object(value, STARTUP_KEY))

    @classmethod
    def reference_keys(cls) -> tuple[ReferenceKey, ...]:
        keys = "; ".join(
            f"``{key}`` ({json_type}), {text.rstrip('.')}" for key, json_type, text in super().reference_keys()
        )
        return ((STARTUP_KEY, "object", f"the report. Its keys are {keys}."),)


class ServeArtifactRequest(DeclarativeMessage):
    """The payload of a ``serve_artifact`` item: an artifact to serve with no route, such as an evaluation candidate.

    Purpose: control prepares one dedicated server before admitting rollouts. Otherwise the evaluation service
    adds a request in ``EvaluationRolloutWorker.served_candidate``. Inference's
    ``ServingWorker`` starts the artifact.
    """

    selection: ArtifactSelection = message_field(
        "selection",
        SELECTION,
        "the artifact selection that loads the artifact: each component name mapped to an artifact ID (a string).",
    )
    component: str = message_field("component", TEXT, "the non-empty name of the component of the selection to serve.")
    serving_config: Mapping[str, JsonValue] | None = message_field(
        "serving_config",
        OBJECT,
        "the serving fields at admission. An empty object selects deployment defaults. Older items omit it and use "
        "the current serving request.",
        default=None,
        omit_default=True,
    )
    rollout_seed: Mapping[str, JsonValue] | None = message_field(
        "rollout_seed",
        nullable(OBJECT),
        "the first planned ``EvaluationRollout``, only when control prepares a dedicated evaluation. Control uses it "
        "to admit the first tasks once inference finishes this item.",
        default=None,
        omit_default=True,
    )
    evaluation_id: str | None = message_field(
        "evaluation_id",
        TEXT,
        "the non-empty ID of the evaluation. Older items omit it.",
        default=None,
        omit_default=True,
    )

    def check_values(self) -> None:
        if self.rollout_seed is not None and self.evaluation_id is None:
            raise MessageError("rollout_seed needs an evaluation ID", key="evaluation_id")


class ServeArtifactResult(DeclarativeMessage):
    """The result of a ``serve_artifact`` item: how to reach the served artifact.

    Purpose: inference's ``ServingWorker`` stores it (``serve_artifact``); the evaluation service's
    ``EvaluationRolloutWorker.served_candidate`` that asked reads it.
    """

    served: ServedArtifact | None = message_field(
        "served",
        nullable(SERVED_ARTIFACT),
        "the route of the started artifact, with exactly the keys ``artifact_id``, ``url`` and ``model_name`` "
        "(non-empty strings); null for a runtime with no address that another process can call. The key must be "
        "present.",
    )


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
    "Stop an unreferenced endpoint at its deadline, or earlier if the runtime opts in and all calls have ended.",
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
    "the serial key serving:<scenario>, so that the work of one scenario runs in order. The inference owner runs "
    "one stop_serving item at a time. Early stops omit the 'serving' serial key so a deferred stop cannot delay "
    "other deadlines. When the owner takes over, it adds a copy of each finished serve item. Control adds one "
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
