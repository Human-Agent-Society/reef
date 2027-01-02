"""Build the inference HTTP app of a test from a coordination store, scenario storage and engine clients."""

from __future__ import annotations

from aiohttp import web

from reef.core.http.web import service_application
from reef.inference.api.app import add_inference_routes
from reef.inference.api.row_selection import RowSelection
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.api.startup_status import KnownScenarios, StartupStatus
from reef.inference.engine_contracts import EngineClients
from reef.inference.named_models import NamedModels
from reef.storage.coordination.store import Coordination
from reef.storage.scenario.store import ScenarioStorage


def build_inference_app(
    coordination: Coordination,
    storage: ScenarioStorage,
    engines: EngineClients,
    *,
    tokens: str | tuple[str, ...] | None,
    evaluation_tokens: str | tuple[str, ...] | None = None,
    max_cache_age_seconds: float = 300.0,
    timeout_seconds: float = 300.0,
    stream_rewrites: tuple[str, ...] = (),
    scenarios: KnownScenarios | None = None,
    named_models: NamedModels | None = None,
    record_token_ids: bool = True,
) -> web.Application:
    """The inference HTTP app: model routes, startup status, and ``/healthz`` behind the service tokens.
    ``scenarios`` tells the status read which scenarios exist (``StartupStatus.scenarios``).
    ``named_models`` are the models of ``inference.models``. ``record_token_ids`` is that setting of the deployment."""
    cache = ServedModelsCache(coordination.served_models, max_cache_age_seconds=max_cache_age_seconds)
    replica = InferenceReplica(
        RowSelection(cache, StartupStatus(cache, coordination.serving_requests, engines, scenarios)),
        storage,
        engines,
        timeout_seconds,
        stream_rewrites,
        named_models=NamedModels({}) if named_models is None else named_models,
        record_token_ids=record_token_ids,
    )
    app = service_application(tokens, evaluation_tokens=evaluation_tokens)
    add_inference_routes(app, replica)
    return app
