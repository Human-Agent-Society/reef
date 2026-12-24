"""The startup status of a scenario's artifact, as the inference service reports it.

``GET /reef/scenarios/{s}/inference/status?model=active`` answers it: the current artifact's startup state, or
``not_serving`` for a scenario that serves nothing; 404 ``scenario_not_found`` for an unknown scenario. A model call
without a route reads it to choose its answer (``InferenceReplica.resolve``).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from sqlalchemy.exc import SQLAlchemyError

from reef.artifact.backend import ArtifactBackend
from reef.core.errors import MissingResourceError, ScenarioNotFoundError, ServiceUnavailableError
from reef.core.work.inference import ACTIVE, SERVE_KIND_CONTRACT, is_recovery
from reef.inference.api.served_models import NotServedError, ServedModelsCache, StaleServedModelsError
from reef.inference.engine_contracts import EngineClients
from reef.inference.replicas import EngineReplicas, StartupSteps
from reef.inference.startup import reported_steps, startup_error
from reef.inference.types import EngineState
from reef.protocol.base import JsonValue, MessageError, ReefError
from reef.storage.coordination.served_models import ServingStatus

logger = logging.getLogger(__name__)


class KnownScenarios(ABC):
    """Which scenarios exist, for the inference status read.

    Values: ``has(scenario)`` is True when the deployment holds the scenario ``scenario``, and False otherwise. It
    reads without loading the scenario and changes nothing.

    Purpose: ``StartupStatus.read`` asks it for a scenario without a serving request, to answer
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
class StartupStatus:
    """The startup status of the artifacts of each scenario of one inference replica.

    Values: ``cache`` reads local routes. ``serving_status`` reads startup work through the deployment's queue
    transport. ``engines`` gives the handler of each row's engine, which tells the state of the engine.
    ``scenarios`` tells which scenarios exist (``KnownScenarios``); None means that the replica cannot tell, and then
    it reads every scenario as known.

    Purpose: ``add_inference_routes`` routes status reads to ``read``, and ``InferenceReplica.resolve`` reads the
    status of a model without a route.
    """

    cache: ServedModelsCache
    serving_status: ServingStatus
    engines: EngineClients
    scenarios: KnownScenarios | None = None

    def read(self, scenario: str, model: str = ACTIVE, *, check_scenario: bool = True) -> dict[str, JsonValue]:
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


__all__ = ["KnownScenarios", "RegisteredScenarios", "StartupStatus"]
