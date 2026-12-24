"""The inference service: answers model requests and reports artifact startup.

An inference replica holds no scenario. For each request it reads the ``ServedArtifact`` of the request's
``ScenarioModel`` from ``served_models``, keeps it for the whole request, sends the request to the engine at its URL
under its model name (``EngineClients``), appends the request's ``AgentRecord`` to the scenario's record store, and
returns the answer with the record's ID. The request that it sends and records is the body that the engine's handler
gives for the client's body (``InferenceHandler.request_payload``). Control selects artifacts; the inference
worker starts them and writes ``served_models``. The one-process layout runs the same routes.

Routes:

- ``/v1/chat/completions``, ``/v1/responses``, ``/v1/messages`` and ``/v1/messages/count_tokens``: a recorded call.
  ``x-reef-scenario`` names the scenario; the request's ``model`` names a row of the scenario (an artifact served
  beside the active one), and any other ``model`` means ``active``. ``x-reef-tag-*`` pairs go to the record's
  metadata. With ``x-reef-rollout``, the call is one of Reef's own rollouts: no record. With
  ``x-reef-client-records-cut``, a stream that the client cuts gets no record here: the client appends the record of
  what it delivered (``POST /reef/records``), such as a gateway that ends a stream with its own text.
- ``/reef/scenarios/{s}/evaluation/v1/...`` and ``/reef/scenarios/{s}/components/{c}/evaluation/v1/...``: an
  evaluation rollout's call to the active model; no record. The first also answers the ``src`` script of a recipe's
  round while the round runs it (``reef.control.recipe.rounds.access``).
- ``/reef/scenarios/{s}/artifacts/{a}/v1/...``: a recorded call to the row named ``a``;
  ``/reef/scenarios/{s}/artifacts/{a}/evaluation/v1/...``: the same call, unrecorded.
- ``/reef/scenarios/{s}/models/{name}/v1/...``: a call to the model outside Reef that ``inference.models`` names
  ``name`` (``reef.inference.named_models``); no record, no artifact and no engine. The ``src`` script of a recipe's
  round calls it while the round runs it.
- ``GET /reef/scenarios/{s}/inference/status?model=active``: the current artifact's startup state, or
  ``not_serving`` for a scenario that serves nothing; 404 ``scenario_not_found`` for an unknown scenario.
- ``GET /reef/scenarios/{s}/inference/target?model=active``: an exact binding for one non-streaming artifact chat call.
  Both binding headers opt in to strict validation and disable replica retries; other calls keep the existing rules.

Rules:

- A call in a dialect that the engine does not serve goes to it as Chat Completions, and its answer comes back in the
  caller's dialect (``reef.inference.dialects``). The record keeps the caller's dialect.
- A body that the engine's handler refuses (``request_payload``), or that Chat Completions cannot express: 400.
- No row: 503 while its artifact starts or after startup fails; 404 for an unknown model.
  A replica that cannot read ``served_models`` and has no recent cached read answers 503.
- An engine that refuses the request with a 4xx: that status and the engine's message, which an agent reads to
  repair its next call; an engine that fails otherwise or cannot be reached: 502; one that does not answer within
  the timeout: 504. A refusal of the selected model name (HTTP 421) is the exception: the next rule retries it.
- A non-streaming answer that the engine aborted, and an engine's refusal of the selected model name (HTTP 421)
  before any output, are retried once after the replica reads the row again, without running the split again. A
  request that selected its artifact keeps it: the split's artifact, the named row, or the artifact whose ID is the
  request's ``model``. When no row serves that artifact at the retry: 503 with ``Retry-After``. Any other request
  reads the row for its model again, so its retry can reach a new active artifact. A second abort: 409; a second
  refusal: 503 with ``Retry-After``. A stream is never retried after its response started.
- A scenario's traffic split (``TrafficWeights``) selects the row of a request that means ``active``: the replica puts
  the conversation in a bucket, and each bucket belongs to one artifact. A request without an identified conversation,
  a rollout's call and a request that names a row skip the split. The replica selects the model. The engine of the
  artifact selects its own replica.
- A record that cannot be appended: 503. A replica never answers a recorded request without its record. A stream goes
  out as the engine sends it, so its record is appended when it ends, and its receipt is the stream's last frame.
  A stream that fails after its headers went out gets no terminal event and no receipt: the replica closes the
  connection, so the client reads a transport error, and the record keeps the incomplete delivery. A stream that the
  engine aborted keeps its terminal event, without a receipt.
- A non-streaming call whose client disconnects before the engine answers: the replica cancels its call to the
  engine, appends no record and ends the call with status 499, which no client reads. It looks at the connection
  every ``CLIENT_CHECK_SECONDS``.
- A call to a named model goes to the provider with the provider's model ID and key, within the time limit of
  the model. The answer is the provider's. The errors have the statuses of an engine's errors. Of the provider's
  headers, only the content type of a stream reaches the client.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

import aiohttp
from aiohttp import web
from sqlalchemy.exc import SQLAlchemyError

from reef.artifact.backend import ArtifactBackend
from reef.core.errors import (
    CLIENT_DISCONNECT_ERROR,
    INFERENCE_ABORT_ERROR,
    STREAM_CANCELLED_ERROR,
    MissingResourceError,
    ResourceConflictError,
    ScenarioNotFoundError,
    ServiceUnavailableError,
    UpstreamStatusError,
    inference_aborted,
)
from reef.core.http.errors import raised_answer, translate_model_error
from reef.core.http.public import ROUTES
from reef.core.http.wire import (
    ARTIFACT_HEADER,
    ATTEMPT_HEADER,
    BINDING_HEADER,
    CLIENT_RECORDS_CUT_HEADER,
    RECORD_HEADER,
    SESSION_KEY_HEADER,
    HeaderError,
    RequestHeaders,
    parse_request_headers,
    with_request_tags,
)
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, SERVE_KIND_CONTRACT, is_recovery
from reef.inference.api.served_models import (
    NotServedError,
    ServedModelsCache,
    StaleServedModelsError,
    TrafficChoice,
    conversation_bucket,
    provider_response,
    read_object,
    row_for_model,
)
from reef.inference.api.streaming import UNSET_AGGREGATED_TEXT, SSERelay, receipt_sse_events, stream_record
from reef.inference.connections import ProviderConnections
from reef.inference.contracts import InferenceHandler
from reef.inference.dialects import ModelCall, model_call
from reef.inference.engine_contracts import EngineClients
from reef.inference.named_models import NamedModel, NamedModels
from reef.inference.replicas import EngineReplicas, StartupSteps
from reef.inference.startup import reported_steps, startup_error
from reef.inference.types import (
    REQUEST_SESSION_KEY,
    EngineState,
    InferenceArtifact,
    InferenceStream,
    RuntimeLoadMismatchError,
)
from reef.protocol.base import JsonValue, MessageError, ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.coordination.served_models import ServingStatus
from reef.storage.scenario.store import ScenarioStorage

logger = logging.getLogger(__name__)
#: How often a non-streaming call looks whether its client is still connected, while it waits for the engine.
CLIENT_CHECK_SECONDS = 1.0
#: The status of a call whose client disconnected before the engine answered. No client reads it; the access log does.
CLIENT_CLOSED_REQUEST_STATUS = 499
#: The operations of the model routes that an inference replica answers: the model calls, and Anthropic's token count.
INFERENCE_OPERATIONS = (
    "inference.post_chat_completions",
    "inference.post_responses",
    "inference.post_messages",
    "inference.post_count_tokens",
)
#: The paths of ``INFERENCE_OPERATIONS``: the model call routes of a client (``MODEL_CALL_ROUTES`` of
#: ``reef_client.provider_protocol``), and the token count.
INFERENCE_PATHS = tuple(ROUTES[operation].path for operation in INFERENCE_OPERATIONS)


async def answer_while_connected(
    request: web.Request, call: Coroutine[Any, Any, dict[str, Any]]
) -> dict[str, Any] | None:
    """The result of ``call``, or None when the client of ``request`` disconnects before it ends.

    ``call`` is cancelled when the client disconnects and when this wait is cancelled, which closes its connection to
    the backend. What ``call`` raises, this raises.
    """
    running = asyncio.ensure_future(call)
    try:
        # A handler is not cancelled when its client disconnects, so the wait looks at the connection.
        while not (await asyncio.wait({running}, timeout=CLIENT_CHECK_SECONDS))[0]:
            if request.transport is None:
                return None
        return running.result()
    finally:
        running.cancel()


class KnownScenarios(ABC):
    """Which scenarios exist, for the inference status read.

    Values: ``has(scenario)`` is True when the deployment holds the scenario ``scenario``, and False otherwise. It
    reads without loading the scenario and changes nothing.

    Purpose: ``InferenceReplica.startup_status`` asks it for a scenario without a serving request, to answer
    ``scenario_not_found`` (404) for an unknown scenario and the state ``not_serving`` for a known one.
    ``RegisteredScenarios`` reads the artifact store; control's app reads its scenario registry.
    """

    @abstractmethod
    def has(self, scenario: str) -> bool: ...


@dataclass(frozen=True)
class RegisteredScenarios(KnownScenarios):
    """The scenarios whose registration the deployment's artifact store holds (``ArtifactBackend.has_registration``).

    Values: ``artifacts`` is the deployment's artifact store. Purpose: the inference service's ``KnownScenarios``.
    """

    artifacts: ArtifactBackend

    def has(self, scenario: str) -> bool:
        return self.artifacts.has_registration(scenario, fresh=True)


@dataclass
class InferenceReplica:
    """One inference replica.

    Values: ``cache`` reads local routes. ``serving_status`` reads startup work through the deployment's queue
    transport. ``storage`` holds each scenario's records and commit history. ``scenarios`` tells which scenarios
    exist (``KnownScenarios``); None means that the replica cannot tell, and then it reads every scenario as known.
    ``engines`` gives the handler of each row's engine; ``timeout_seconds`` is the positive time that the replica
    waits for an engine; ``for_codex`` is whether streams are rewritten for a Codex client. ``connections`` is the
    replica's own outbound session (``ProviderConnections``), which it gives to each handler that answers a request
    and to the handlers that this handler gives the call to.
    ``named_models`` are the models outside Reef that scripts call by name (``answer_named``).

    Purpose: ``add_inference_routes`` routes model requests to ``answer`` and status reads to ``startup_status``, and
    opens ``connections`` when the app starts and closes them when it stops.
    """

    cache: ServedModelsCache
    serving_status: ServingStatus
    storage: ScenarioStorage
    engines: EngineClients
    timeout_seconds: float = 300.0
    for_codex: bool = False
    connections: ProviderConnections = field(default_factory=ProviderConnections)
    scenarios: KnownScenarios | None = None
    named_models: NamedModels = field(default_factory=lambda: NamedModels({}))

    def __post_init__(self) -> None:
        if not self.timeout_seconds > 0:
            raise ValueError("timeout_seconds is positive")

    def route(
        self, scenario: str, payload: Mapping[str, Any], session_key: str | None, *, refresh: bool
    ) -> tuple[ServedArtifact, TrafficChoice | None, Mapping[str, JsonValue]]:
        """The row that answers ``payload``, with the choice of the scenario's traffic split and the scenario's
        serving config from the same cached read.

        The choice is None when the scenario has no split, the request names another row, Reef cannot identify the
        conversation, or the selected artifact has no route, as while it starts. Then ``row_for_model`` gives the row. Only a split computes
        a bucket.
        """
        serving = self.cache.serving(scenario, refresh=refresh)
        weights = serving.traffic_weights
        model = payload.get("model")
        names_row = isinstance(model, str) and model != ACTIVE and model in serving.rows
        bucket = conversation_bucket(scenario, payload, session_key) if weights.is_split and not names_row else None
        if bucket is not None:
            artifact_id = weights.artifact_for(bucket)
            selected = serving.rows.get(artifact_id)
            if selected is not None:
                return selected, TrafficChoice(artifact_id, bucket, weights), serving.serving_config
            # The artifact has no route yet, or the scenario stopped serving it: the active artifact answers.
        return row_for_model(scenario, serving.rows, model), None, serving.serving_config

    def record(
        self,
        parsed: RequestHeaders,
        payload: Mapping[str, Any],
        response: Mapping[str, Any],
        artifact_id: str,
        traffic: TrafficChoice | None = None,
    ) -> str:
        """Append the record of one request that the artifact ``artifact_id`` answered; return its ID.

        The stored payload also names ``artifact_id``. With ``traffic``, ``metadata.traffic`` holds the bucket and the
        weights.
        """
        recorded = with_request_tags(payload, parsed)
        if traffic is not None:
            metadata = {
                **(recorded.get("metadata") or {}),
                "traffic": {"bucket": traffic.bucket, "weights": dict(traffic.weights.by_artifact)},
            }
            recorded = {**recorded, "metadata": metadata}
        item = AgentRecord.create(
            scenario=parsed.scenario,
            request_type=RequestType.INFERENCE,
            payload={
                **recorded,
                "artifact_id": artifact_id,
                "response": provider_response(response),
            },
            artifact_id=artifact_id,
        )
        store = self.storage.open(parsed.scenario)
        try:
            store.records.append(item)
        finally:
            store.close()
        return item.agent_record_id

    def record_stream(
        self,
        parsed: RequestHeaders,
        payload: Mapping[str, Any],
        upstream: InferenceStream,
        raw_body: bytes,
        artifact_id: str,
        traffic: TrafficChoice | None,
        *,
        complete: bool,
        error: str | None,
        aggregated_text: str | object | None,
    ) -> str:
        """Build the stream record off the event loop and append it via ``record``."""
        captured = stream_record(upstream, raw_body, complete=complete, error=error, aggregated_text=aggregated_text)
        return self.record(parsed, payload, captured, artifact_id, traffic)

    def startup_status(
        self, scenario: str, model: str = ACTIVE, *, check_scenario: bool = True
    ) -> dict[str, JsonValue]:
        """Read the current serving work's artifact, state, and safe error without changing it, and for a ready
        artifact its engine's state (``engine_state``, RFC #1269).

        The model is ``active``, an active artifact alias, or an artifact served beside it. An artifact that a
        published route of the model serves already is ``ready``, whatever the state of the work: one request serves
        the active artifact and each beside one, and the start of one does not change the others.

        A scenario without a serving request, or whose current request withdraws its routes, has the state
        ``not_serving`` when ``scenarios`` knows it, and raises ``ScenarioNotFoundError`` (404) otherwise.
        ``requested_artifact_id`` is the artifact that the request asks for (also ``artifact_id``),
        ``served_artifact_id`` the artifact of the model's published route, and ``generation`` the
        ``created_sequence`` of the current request: it increases each time control asks for another serving.
        Each is None when there is none. Unknown models answer 404; an unreadable or invalid work item answers 503.
        """
        try:
            item = self.serving_status.current_request(scenario)
        except (SQLAlchemyError, ReefError, OSError, ValueError) as exc:
            logger.warning("Could not read inference startup status for %s: %s", scenario, type(exc).__name__)
            raise ServiceUnavailableError("Inference startup status is unavailable.") from exc
        try:
            request = None if item is None else SERVE_KIND_CONTRACT.payload_of(item).request
            reports = () if item is None else SERVE_KIND_CONTRACT.progress_of(item)
        except MessageError as exc:
            logger.warning("The serving request of %s is not valid: %s", scenario, exc)
            raise ServiceUnavailableError("Inference startup status is unavailable.") from exc
        if item is None or request is None:
            if check_scenario and self.scenarios is not None:
                try:
                    known = self.scenarios.has(scenario)
                except (ReefError, OSError) as exc:
                    logger.warning("Could not check scenario registration for %s: %s", scenario, type(exc).__name__)
                    raise ServiceUnavailableError("Inference startup status is unavailable.") from exc
                if not known:
                    raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            try:
                route = self.cache.read_named(scenario, model)
            except (NotServedError, StaleServedModelsError, LookupError):
                route = None
            return {
                "artifact_id": None,
                "requested_artifact_id": None,
                "served_artifact_id": None if route is None else route.artifact_id,
                "generation": None if item is None else item.created_sequence,
                "state": "not_serving",
                "error": None,
                "engine": None,
                "engine_detail": None,
                "engine_replicas": None,
                "startup": None,
            }
        artifact_id = request.artifact_id
        if model not in (ACTIVE, artifact_id) and model not in request.aliases:
            if model not in request.beside:
                raise MissingResourceError(f"scenario {scenario!r} serves no model {model!r}")
            artifact_id = model
        try:
            route = self.cache.read_named(scenario, model)
        except (NotServedError, StaleServedModelsError, LookupError):
            if model == request.artifact_id:
                try:
                    route = self.cache.read_named(scenario, ACTIVE)
                except (NotServedError, StaleServedModelsError, LookupError):
                    route = None
            else:
                route = None
        served_artifact_id = None if route is None else route.artifact_id
        if item.state == "finished" or (route is not None and route.artifact_id == artifact_id):
            # A published route serves the artifact already: the request that starts another artifact beside it, or
            # its failure, does not change this artifact's state.
            state = "ready"
        elif item.state == "failed":
            state = "failed"
        elif item.state == "queued" and item.started_at is None and not is_recovery(item):
            state = "pending"
        else:
            state = "starting"
        engine, detail, steps, replicas = (
            self.engine_state(scenario, model) if state == "ready" else (None, None, None, None)
        )
        if state in ("pending", "starting"):
            steps = reported_steps(reports, artifact_id, item.created_at, None)
        return {
            "artifact_id": artifact_id,
            "requested_artifact_id": artifact_id,
            "served_artifact_id": served_artifact_id,
            "generation": item.created_sequence,
            "state": state,
            "error": startup_error(item.error) if state == "failed" else None,
            "engine": engine,
            "engine_detail": detail,
            "engine_replicas": None if replicas is None else replicas.to_json(),
            "startup": None if steps is None else steps.to_json(),
        }

    def engine_state(
        self, scenario: str, model: str
    ) -> tuple[EngineState | None, str | None, StartupSteps | None, EngineReplicas | None]:
        """The state of the engine of ``model``'s route (``InferenceHandler.engine_state``), for a starting engine or
        one with starting replicas what it does now (``engine_detail``) and its phases (``engine_steps``), and its
        replicas (``engine_replicas``); None without a route or a handler."""
        try:
            served = self.cache.read(scenario, model)
            handler = self.engines.handler(served)
        except (NotServedError, StaleServedModelsError, LookupError):
            return None, None, None, None
        engine, replicas = handler.engine_state(served), handler.engine_replicas(served)
        # A warm engine that adds replicas also says how the replicas that start go on.
        if engine != "starting" and (replicas is None or replicas.starting == 0):
            return engine, None, None, replicas
        return engine, handler.engine_detail(served), handler.engine_steps(served), replicas

    async def resolve(
        self,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        name: str | None,
        refresh: bool,
        use_split: bool = False,
        session_key: str | None = None,
    ) -> tuple[ServedArtifact, TrafficChoice | None, Mapping[str, JsonValue]]:
        """The serving row for ``name``, else for ``payload``, with the traffic-split choice (when ``use_split``)
        and the scenario's serving config, read once off the event loop. A missing route answers 503 during startup
        or after failure, and 404 for an unknown model."""
        try:
            if name is not None:
                serving = await asyncio.to_thread(self.cache.serving, scenario, refresh=refresh)
                row = serving.rows.get(name)
                if row is None:
                    raise NotServedError(f"scenario {scenario!r} serves no artifact {name!r}")
                return row, None, serving.serving_config
            if use_split:
                return await asyncio.to_thread(self.route, scenario, payload, session_key, refresh=refresh)
            serving = await asyncio.to_thread(self.cache.serving, scenario, refresh=refresh)
            return row_for_model(scenario, serving.rows, payload.get("model")), None, serving.serving_config
        except NotServedError as exc:
            # A model call to a scenario that serves nothing, or to no scenario, answers 404 as it always has.
            unserved = f"scenario {scenario!r} has no inference startup request"
            status = await asyncio.to_thread(
                self.startup_status, scenario, ACTIVE if name is None else name, check_scenario=False
            )
            if status["state"] == "not_serving":
                raise MissingResourceError(unserved) from exc
            # Keep the provider JSON body (and Retry-After header while starting).
            if status["state"] in ("pending", "starting"):
                raise web.HTTPServiceUnavailable(
                    text=json.dumps(
                        {"error": {"type": "inference_starting", "message": "The inference engine is starting."}}
                    ),
                    content_type="application/json",
                    headers={"Retry-After": "30"},
                ) from exc
            if status["state"] == "failed":
                raise web.HTTPServiceUnavailable(
                    text=json.dumps({"error": {"type": "inference_start_failed", "message": status["error"]}}),
                    content_type="application/json",
                ) from exc
            raise ServiceUnavailableError("The inference route is unavailable.") from exc
        except StaleServedModelsError as exc:
            raise ServiceUnavailableError(str(exc)) from exc

    async def row_for_retry(
        self, scenario: str, payload: Mapping[str, Any], *, kept_row: str | None, kept_artifact: str | None
    ) -> tuple[ServedArtifact, Mapping[str, JsonValue]]:
        """The row and serving config for the retry of a request to ``scenario``, read again without running the
        split.

        At most one of ``kept_row`` and ``kept_artifact`` is set. ``kept_row`` is the row that the request selected:
        the artifact of a split's choice, or a named route's row. ``kept_artifact`` is the artifact that the
        request's ``model`` named and that was selected for the first attempt. Such a request keeps its artifact:
        the retry reads the row ``kept_row``, or the row for ``payload``'s model, which must still serve
        ``kept_artifact``. When that row is gone, or serves another artifact, the retry answers 503 with
        ``Retry-After``; a new request selects again. Any other request reads the row for its model again, as
        ``resolve`` reads it without a split, so its retry can reach a new active artifact.
        """
        if kept_row is None and kept_artifact is None:
            served, _, config = await self.resolve(scenario, payload, name=None, refresh=True)
            return served, config
        gone = f"artifact {kept_row or kept_artifact!r} of scenario {scenario!r} has no route any more"
        try:
            serving = await asyncio.to_thread(self.cache.serving, scenario, refresh=True)
            if kept_row is not None:
                found = serving.rows.get(kept_row)
                if found is None:
                    raise NotServedError(f"scenario {scenario!r} serves no artifact {kept_row!r}")
                return found, serving.serving_config
            # The row of the model's name, else the active row, as at the first read.
            served = row_for_model(scenario, serving.rows, kept_artifact)
        except NotServedError as exc:
            # Keep HTTPServiceUnavailable so Retry-After is preserved.
            raise web.HTTPServiceUnavailable(text=gone, headers={"Retry-After": "1"}) from exc
        except StaleServedModelsError as exc:
            raise ServiceUnavailableError(str(exc)) from exc
        if served.artifact_id != kept_artifact:
            # The artifact lost its row: the model now reaches the active artifact, which is another one.
            raise web.HTTPServiceUnavailable(text=gone, headers={"Retry-After": "1"})
        return served, serving.serving_config

    def handler(self, served: ServedArtifact) -> InferenceHandler:
        """The handler of ``served``'s engine, which sends its calls through ``connections``; 503 without one."""
        try:
            handler = self.engines.handler(served)
        except LookupError as exc:
            raise ServiceUnavailableError(str(exc)) from exc
        handler.use_connections(self.connections)
        return handler

    def model_call(
        self, served: ServedArtifact, path: str, payload: Mapping[str, Any], serving_config: Mapping[str, JsonValue]
    ) -> ModelCall:
        """The call of the client's ``payload`` to ``path`` for the engine of ``served``, under the row's model name
        and with the scenario's ``serving_config`` (``reef.inference.dialects``); 400 when its handler refuses it."""
        try:
            return model_call(
                self.handler(served), path, payload, model_name=served.model_name, serving_config=serving_config
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

    async def forward(
        self,
        served: ServedArtifact,
        call: ModelCall,
        *,
        serving_config: Mapping[str, JsonValue],
    ) -> dict[str, Any]:
        """The answer of the engine of ``served`` to ``call``. The handler gets
        ``serving_config``, the override that its ``request_payload`` received, in ``InferenceArtifact``. An engine's
        4xx keeps its status and message; a 5xx, an unreachable engine or an answer that is not usable (no JSON
        object, or one without a usable sample or another field that the handler reads) is 502, and an engine
        that does not answer in time 504.
        ``RuntimeLoadMismatchError`` when the engine refuses the row's model name (421); ``answer`` then retries
        once."""
        try:
            return await asyncio.wait_for(
                call.send(
                    InferenceArtifact(
                        served.artifact_id, served_model=served.model_name, serving_config=serving_config
                    )
                ),
                timeout=self.timeout_seconds,
            )
        except UpstreamStatusError as exc:
            if exc.status == 421:
                raise RuntimeLoadMismatchError("the engine refused the selected binding") from exc
            raise
        # A timeout of the connection is both a TimeoutError and a ClientError.
        # Keep plain-text 502/504; RequestStatusError adds a "<code>: " prefix on model routes.
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text=f"the engine at {served.url} did not answer in time") from exc
        except (aiohttp.ClientError, TypeError, json.JSONDecodeError) as exc:
            raise web.HTTPBadGateway(text=f"the engine at {served.url} failed: {exc}") from exc

    def bound_target(self, scenario: str, name: str) -> tuple[ServedArtifact, Mapping[str, JsonValue], str]:
        """Read one exact serving row and its settings without the stale-read fallback.

        Return the row, settings and their scenario-scoped SHA-256 binding ID. Refuse missing or changing state.
        The ID identifies configuration, not a lease, credential, reservation or idempotency key.
        """
        table = self.cache.table
        try:
            sequence = table.changed_sequence()
            served = table.read_scenario(scenario).get(name)
            config = table.read_serving_config(scenario)
            after = table.changed_sequence()
        except (SQLAlchemyError, ReefError, OSError) as exc:
            raise ServiceUnavailableError("The serving state could not be read.") from exc
        if sequence != after:
            raise ServiceUnavailableError("The serving state changed during target resolution.")
        if served is None:
            raise MissingResourceError("The requested model has no serving route.")
        value = [1, scenario, name, served.to_json(), config]
        binding_id = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return served, config, binding_id

    async def answer(
        self,
        request: web.Request,
        path: str,
        *,
        scenario: str | None = None,
        name: str | None = None,
        record: bool,
        rollout: bool = False,
        single_attempt: bool = False,
    ) -> web.StreamResponse:
        """Answer one model request; see the module rules. ``scenario`` overrides the scenario header (a route
        names it), ``name`` the row; ``record`` keeps a record; ``rollout`` marks a call of Reef's own rollouts, which
        does not stream."""
        headers = {name.lower(): value for name, value in request.headers.items()}
        if scenario is not None:
            if scenario != scenario.strip():
                raise ValueError("scenario path parameter must not have leading or trailing whitespace")
            headers["x-reef-scenario"] = scenario
        try:
            parsed = parse_request_headers(headers, RequestType.INFERENCE)
        except HeaderError as exc:
            raise ValueError(str(exc)) from exc
        payload = await read_object(request)
        # A request without the header, or with an empty one, has no session key.
        session_key = request.headers.get(SESSION_KEY_HEADER) or None
        binding_id = request.headers.get(BINDING_HEADER)
        attempt_id = request.headers.get(ATTEMPT_HEADER)
        strict = single_attempt
        if not strict and (binding_id is not None or attempt_id is not None):
            raise ValueError("Use the chat completions attempt route with binding headers.")
        strict_config: Mapping[str, JsonValue] = {}
        if strict:
            if (
                name is None
                or path != "/v1/chat/completions"
                or payload.get("stream", False) is not False
                or binding_id is None
                or re.fullmatch(r"[0-9a-f]{64}", binding_id) is None
                or attempt_id is None
                or re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", attempt_id) is None
            ):
                raise ValueError("Use both binding headers on a non-streaming artifact chat call.")
            served, strict_config, current_binding = await asyncio.to_thread(self.bound_target, parsed.scenario, name)
            if binding_id != current_binding:
                raise ResourceConflictError("The serving binding changed. Resolve the target again.")
            traffic = None
            serving_config = strict_config
        else:
            served, traffic, serving_config = await self.resolve(
                parsed.scenario,
                payload,
                name=name,
                refresh=False,
                use_split=not rollout,
                session_key=session_key,
            )
        streaming = payload.get("stream") is True
        if streaming and rollout:
            raise ValueError("a rollout's call does not stream; send it without stream")
        # A retry keeps an artifact that the request selected: a split's choice, a named route's row, or the artifact
        # whose ID the body's model is. Any other request reads its row again, which can name a new active artifact.
        kept_row = name if traffic is None else traffic.artifact_id
        model = payload.get("model")
        body_names_artifact = kept_row is None and model != ACTIVE and model == served.artifact_id
        kept_artifact = served.artifact_id if body_names_artifact else None
        # Each attempt builds its body and handler from its row: a row read again can name another engine.
        attempts = 1 if strict else 2
        # The handler reads the key in this task, or in a copy of its context: the engine call and a thread copy it
        # when they start, so the key is set before them.
        session = REQUEST_SESSION_KEY.set(session_key)
        try:
            for attempt in range(attempts):
                call = self.model_call(served, path, payload, serving_config)
                try:
                    # A bound attempt runs at most once, so no handler sends it again after a lost connection.
                    with self.connections.while_call_runs(sends_once=strict):
                        if streaming:
                            return await self.relay_stream(
                                request,
                                path,
                                parsed,
                                call,
                                served,
                                record=record,
                                traffic=traffic,
                                serving_config=serving_config,
                                client_records_cut=request.headers.get(CLIENT_RECORDS_CUT_HEADER, "").strip().lower()
                                in ("1", "true"),
                            )
                        answered = await answer_while_connected(
                            request, self.forward(served, call, serving_config=serving_config)
                        )
                    if answered is None:
                        return web.Response(status=CLIENT_CLOSED_REQUEST_STATUS, reason="Client Closed Request")
                    response = answered
                except RuntimeLoadMismatchError as exc:
                    if attempt == attempts - 1:
                        # Keep HTTPServiceUnavailable so Retry-After is preserved.
                        raise web.HTTPServiceUnavailable(text=str(exc), headers={"Retry-After": "1"}) from exc
                    served, serving_config = await self.row_for_retry(
                        parsed.scenario, payload, kept_row=kept_row, kept_artifact=kept_artifact
                    )
                    continue
                if not inference_aborted(response):
                    break
                if attempt == attempts - 1:
                    raise ResourceConflictError(INFERENCE_ABORT_ERROR)
                served, serving_config = await self.row_for_retry(
                    parsed.scenario, payload, kept_row=kept_row, kept_artifact=kept_artifact
                )
        finally:
            REQUEST_SESSION_KEY.reset(session)
        reply_headers = {ARTIFACT_HEADER: served.artifact_id}
        if binding_id is not None and attempt_id is not None:
            reply_headers.update({BINDING_HEADER: binding_id, ATTEMPT_HEADER: attempt_id})
        if record:
            try:
                reply_headers[RECORD_HEADER] = await asyncio.to_thread(
                    self.record, parsed, call.recorded, response, served.artifact_id, traffic
                )
            except Exception as exc:
                logger.exception("could not append the record of a request to %s", parsed.scenario)
                raise ServiceUnavailableError("the record store cannot take the request's record") from exc
        return web.json_response(provider_response(response), headers=reply_headers)

    async def relay_stream(
        self,
        request: web.Request,
        path: str,
        parsed: RequestHeaders,
        call: ModelCall,
        served: ServedArtifact,
        *,
        record: bool,
        traffic: TrafficChoice | None = None,
        serving_config: Mapping[str, JsonValue],
        client_records_cut: bool = False,
    ) -> web.StreamResponse:
        """Stream the engine's answer to ``call`` to the client and, for a recorded call, append its record at the end, once. An
        SSE stream gets the record's receipt before its terminal event. The handler gets ``serving_config``, the
        override that its ``request_payload`` received, in ``InferenceArtifact``.

        The stream is complete when the engine answered with a 2xx status, reported no error or abort, ended an SSE
        stream with a successful terminal event, and delivered a promised capture
        (``InferenceStream.record_response_pending``). After the client response started, a failure (the engine's
        error, a transport error, a handler's ``RuntimeLoadMismatchError``, the timeout, a missing capture or
        terminal event) ends it without its terminal event and closes the connection, so the client reads a
        transport error and no receipt.
        An engine abort keeps its terminal event, without a receipt.
        An exception before the client response started is raised again: an engine's 4xx keeps its status and
        message, and its refusal of the row's model name (421) is ``RuntimeLoadMismatchError``. That error leaves
        this method only then, so the caller can retry the refusal without a second response.
        With ``client_records_cut``, a stream that the client cuts (a reset of its connection or a cancelled handler)
        gets no record, unless the engine reported a failure first: the client appends it. A cut after the record was
        appended, while the receipt goes out, leaves Reef's record.
        """
        deadline = asyncio.get_running_loop().time() + self.timeout_seconds
        try:
            upstream = await asyncio.wait_for(
                call.open_stream(
                    InferenceArtifact(
                        served.artifact_id, served_model=served.model_name, serving_config=serving_config
                    )
                ),
                timeout=self.timeout_seconds,
            )
        except UpstreamStatusError as exc:
            if exc.status == 421:
                raise RuntimeLoadMismatchError("the engine refused the selected binding") from exc
            raise
        # A timeout of the connection is both a TimeoutError and a ClientError.
        # Keep plain-text 502/504; RequestStatusError adds a "<code>: " prefix on model routes.
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text=f"the engine at {served.url} did not answer in time") from exc
        except aiohttp.ClientError as exc:
            raise web.HTTPBadGateway(text=f"the engine at {served.url} failed: {exc}") from exc
        body = bytearray()
        complete = False
        error: str | None = None
        recorded = False
        client_cut = False
        response: web.StreamResponse | None = None
        relay: SSERelay | None = None
        captured_stream = upstream.record_response_pending or upstream.record_response is not None
        try:
            headers = {
                key: value
                for key, value in upstream.headers.items()
                if key.lower() not in (RECORD_HEADER, ARTIFACT_HEADER, "content-length", "transfer-encoding")
            }
            headers[ARTIFACT_HEADER] = served.artifact_id
            content_type = next((value for key, value in headers.items() if key.lower() == "content-type"), "")
            response = web.StreamResponse(status=upstream.status, headers=headers)
            await response.prepare(request)
            relay = (
                SSERelay(path, response, for_codex=self.for_codex, captured_stream=captured_stream)
                if "text/event-stream" in content_type.lower()
                else None
            )
            async with asyncio.timeout_at(deadline):
                async for chunk in upstream.chunks:
                    if record and upstream.record_response is None:
                        body.extend(chunk)
                    if relay is None:
                        await response.write(chunk)
                    else:
                        terminal = await relay.feed(chunk)
                        if terminal and not captured_stream:
                            # Ordinary opaque proxies keep their terminal-frame contract; they are not qualified pins.
                            break
                if relay is not None and (captured_stream or relay.terminal is None):
                    await relay.finish()
            if not 200 <= upstream.status < 300:
                error = f"the engine's stream returned HTTP {upstream.status}"
            elif upstream.record_response_pending and upstream.record_response is None:
                error = "the engine's stream ended without its promised capture"
            elif upstream.record_response is not None and inference_aborted(upstream.record_response):
                error = INFERENCE_ABORT_ERROR
            elif relay is not None and relay.error is not None:
                error = relay.error
            elif relay is not None and relay.terminal is None:
                error = "the engine's SSE stream ended without a terminal event"
            else:
                complete = True
            if relay is not None and relay.terminal is not None:
                if complete:
                    frames: tuple[bytes, ...] = (relay.terminal,)
                    if record:
                        recorded = True
                        raw_body = b"" if upstream.record_response is not None else bytes(body)
                        record_id = await asyncio.to_thread(
                            self.record_stream,
                            parsed,
                            call.recorded,
                            upstream,
                            raw_body,
                            served.artifact_id,
                            traffic,
                            complete=True,
                            error=None,
                            aggregated_text=relay.aggregated_text,
                        )
                        frames = receipt_sse_events(path, relay.chat_identity, relay.terminal, record_id)
                    for frame in frames:
                        await response.write(frame)
                elif error == INFERENCE_ABORT_ERROR:
                    await response.write(relay.terminal)
        except ConnectionResetError:
            # The engine's stream can reset too: only a reset of the client's connection is a client cut.
            client_cut = request.transport is None or request.transport.is_closing()
            if response is None:
                raise
            complete = False
            error = CLIENT_DISCONNECT_ERROR
        except (aiohttp.ClientError, ValueError, RuntimeLoadMismatchError, TimeoutError) as exc:
            if response is None or not response.prepared:
                # Setup failed before the client response started: the error is the answer.
                raise
            complete = False
            error = "the engine's stream timed out" if isinstance(exc, TimeoutError) else str(exc)
        except asyncio.CancelledError:
            client_cut = True
            complete = False
            error = STREAM_CANCELLED_ERROR
            raise
        finally:
            await upstream.close()
            if error is not None:
                logger.warning("stream of %s for %s ended early: %s", path, parsed.scenario, error)
            # A stream that the engine failed keeps its record, also when the client cut it afterwards.
            engine_failed = (relay is not None and relay.error is not None) or (
                upstream.record_response is not None and inference_aborted(upstream.record_response)
            )
            if record and not recorded and not (client_cut and client_records_cut and not engine_failed):
                raw_body = b"" if upstream.record_response is not None else bytes(body)
                try:
                    await asyncio.to_thread(
                        self.record_stream,
                        parsed,
                        call.recorded,
                        upstream,
                        raw_body,
                        served.artifact_id,
                        traffic,
                        complete=complete,
                        error=error,
                        # A complete stream that no relay read, such as SSE sent as text/plain, keeps the text
                        # that ``stream_record`` reads from its body.
                        aggregated_text=UNSET_AGGREGATED_TEXT if complete and relay is None else None,
                    )
                except Exception:
                    logger.exception("could not append the record of a stream of %s", parsed.scenario)
        if response.prepared and 200 <= upstream.status < 300 and not complete and error != INFERENCE_ABORT_ERROR:
            # Standard SDKs accept a clean HTTP EOF even without an SSE terminal event.
            transport = request.transport
            if transport is not None:
                transport.abort()
        return response

    async def answer_named(self, request: web.Request, name: str, path: str) -> web.StreamResponse:
        """Answer one call to the model ``name`` of ``named_models``; see the module rules.

        ``UnknownNamedModelError`` (404) for another name, and 400 for a body or an API that the model cannot take. A
        provider's 4xx keeps its status and message. A 5xx, a redirect, an answer that is no JSON object and a failed
        connection are 502, and a call beyond the model's time limit is 504. The limit covers the whole stream.
        The log gets the name and the status of a failed call, never the text of the provider or of the request.
        """
        named = self.named_models.get(name)
        payload = await read_object(request)
        # The handler sends nothing about the artifact: this value only fills the argument of the call.
        artifact = InferenceArtifact(name)
        deadline = asyncio.get_running_loop().time() + named.timeout_seconds
        try:
            call = named.call(path, payload)
            if payload.get("stream") is not True:
                async with asyncio.timeout_at(deadline):
                    response = await answer_while_connected(request, call.send(artifact))
                if response is None:
                    return web.Response(status=CLIENT_CLOSED_REQUEST_STATUS, reason="Client Closed Request")
                return web.json_response(response)
            async with asyncio.timeout_at(deadline):
                upstream = await call.open_stream(artifact)
        except UpstreamStatusError as exc:
            # The middleware logs the text of an error that it translates, so the answer is made here.
            answer = translate_model_error(named.handler.visible_error(exc))
            if answer is None:
                raise
            if exc.status == HTTPStatus.TOO_EARLY:
                # The script reads it as "try again"; the other model routes answer 400 for it.
                answer.set_status(exc.status)
            logger.warning("model %s failed (HTTP %d)", name, answer.status)
            raise raised_answer(answer) from exc
        # A timeout of the connection is both a TimeoutError and a ClientError.
        # Keep plain-text 502/504; RequestStatusError adds a "<code>: " prefix on model routes.
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text=f"model {name!r} did not answer in time") from exc
        except aiohttp.ClientError as exc:
            raise web.HTTPBadGateway(text=f"model {name!r} cannot be reached: {type(exc).__name__}") from exc
        return await self.relay_named_stream(request, path, named, upstream, deadline)

    async def relay_named_stream(
        self, request: web.Request, path: str, named: NamedModel, upstream: InferenceStream, deadline: float
    ) -> web.StreamResponse:
        """Send the open stream ``upstream`` of the model ``named`` to the client until its terminal event, at most
        until ``deadline`` on the running loop's clock. Close ``upstream`` in any case.

        A stream that fails, or ends without a terminal event, ends without one, and its connection closes: the
        client reads a transport error. ``upstream`` is an event stream (``NamedModelHandler``, ``ConvertedCall``).
        """
        response = web.StreamResponse(status=upstream.status, headers={"Content-Type": "text/event-stream"})
        error: str | None = None
        try:
            await response.prepare(request)
            async with asyncio.timeout_at(deadline):
                relay = SSERelay(path, response, for_codex=False, captured_stream=False)
                async for chunk in named.handler.visible_events(upstream.chunks):
                    if await relay.feed(chunk):
                        break
                if relay.terminal is None:
                    await relay.finish()
                if relay.error is not None:
                    error = relay.error
                elif relay.terminal is None:
                    error = "the stream ended without a terminal event"
                else:
                    # A client that stops reading holds this write.
                    await response.write(relay.terminal)
        except ConnectionResetError:
            error = CLIENT_DISCONNECT_ERROR
        except TimeoutError:
            error = "the stream timed out"
        except (aiohttp.ClientError, ValueError) as exc:
            error = type(exc).__name__
        finally:
            await upstream.close()
        if error is not None:
            logger.warning("stream of model %s ended early: %s", named.name, error)
            if request.transport is not None:
                request.transport.abort()
        return response


__all__ = ["INFERENCE_OPERATIONS", "INFERENCE_PATHS", "InferenceReplica", "KnownScenarios", "RegisteredScenarios"]
