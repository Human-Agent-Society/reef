"""HTTP application assembly for the Reef inference service.

Split out from ``reef.inference.api.service`` with zero back-references.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable

from aiohttp import web

from reef.control.recipe.rounds.access import require_open_round
from reef.core.errors import MissingResourceError
from reef.core.http.auth import round_credential
from reef.core.http.errors import MODEL_ROUTES
from reef.core.http.public import ROUTES
from reef.core.http.web import add_public_route
from reef.core.http.wire import ROLLOUT_HEADER
from reef.core.work.inference import ACTIVE
from reef.inference.api.row_selection import RowSelection, StartingScenarioListener
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import INFERENCE_OPERATIONS, INFERENCE_PATHS, InferenceReplica
from reef.inference.api.startup_status import KnownScenarios, StartupStatus
from reef.inference.connections import ProviderConnections
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.dialects import load_litellm
from reef.inference.engine_clients import DeploymentEngineClients
from reef.inference.engine_contracts import EngineClients, FixedEngineClients
from reef.inference.named_models import NamedModels
from reef.storage.coordination.store import Coordination
from reef.storage.scenario.store import ScenarioStorage


def add_inference_routes(app: web.Application, replica: InferenceReplica) -> None:
    """Add the model routes of ``replica`` (see the module rules) to ``app``, and open the replica's provider
    connections, and those of its named models, while ``app`` runs: they close after the app's requests end.
    For engines whose calls Reef converts, load the converter in a thread when ``app`` starts, so that no client
    waits the seconds that it takes."""
    app.cleanup_ctx.append(replica.connections.while_app_runs)
    app.cleanup_ctx.append(replica.named_models.connections.while_app_runs)

    async def converter(app: web.Application) -> AsyncIterator[None]:
        loading = asyncio.create_task(asyncio.to_thread(load_litellm))
        yield
        await loading

    if replica.engines.converts_calls:
        app.cleanup_ctx.append(converter)

    def checked(route: str) -> str:
        path = "/v1/" + route
        if path not in INFERENCE_PATHS:
            raise MissingResourceError(f"{path} is not an inference route")
        return path

    def recorded(path: str) -> Callable[[web.Request], Awaitable[web.StreamResponse]]:
        async def inference(request: web.Request) -> web.StreamResponse:
            rollout = request.headers.get(ROLLOUT_HEADER, "").strip().lower() in ("1", "true")
            return await replica.answer(request, path, record=not rollout, rollout=rollout)

        return inference

    async def startup_status(request: web.Request) -> web.Response:
        status = await asyncio.to_thread(
            replica.rows.status.read, request.match_info["scenario"], request.query.get("model", ACTIVE)
        )
        return web.json_response(status, headers={"Cache-Control": "no-store"})

    async def target(request: web.Request) -> web.Response:
        name = request.query.get("model", ACTIVE)
        if not name or len(name) > 256:
            raise ValueError("model must contain 1 to 256 characters.")
        served, _, binding_id = await asyncio.to_thread(
            replica.rows.bound_target, request.match_info["scenario"], name
        )
        return web.json_response(
            {
                "contract_version": 1,
                "model": name,
                "artifact_id": served.artifact_id,
                "binding_id": binding_id,
                "protocol": "openai_chat_completions",
                "streaming": False,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def scenario_inference(request: web.Request) -> web.StreamResponse:
        """A call to ``/v1/*`` with the scenario in the path, answered and recorded as the same call to ``/v1/*``.

        A harness that a client installed sends no scenario header: its model binding names the scenario in its
        base URL (``reef.harness.sync``).
        """
        path = checked(request.match_info["route"])
        rollout = request.headers.get(ROLLOUT_HEADER, "").strip().lower() in ("1", "true")
        return await replica.answer(
            request, path, scenario=request.match_info["scenario"], record=not rollout, rollout=rollout
        )

    async def check_round(request: web.Request) -> None:
        """Refuse the round token of a script whose round no longer runs it: the token does not say so itself."""
        credential = round_credential(request)
        if credential is not None:
            await asyncio.to_thread(require_open_round, replica.storage, credential)

    async def named_model(request: web.Request) -> web.StreamResponse:
        path = checked(request.match_info["route"])
        await check_round(request)
        return await replica.answer_named(request, request.match_info["model"], path)

    async def evaluation(request: web.Request) -> web.StreamResponse:
        path = checked(request.match_info["route"])
        await check_round(request)
        return await replica.answer(request, path, scenario=request.match_info["scenario"], record=False, rollout=True)

    async def artifact(request: web.Request) -> web.StreamResponse:
        path = checked(request.match_info["route"])
        return await replica.answer(
            request,
            path,
            scenario=request.match_info["scenario"],
            name=request.match_info["artifact_id"],
            record=True,
            single_attempt="attempt" in request.match_info,
        )

    async def artifact_evaluation(request: web.Request) -> web.StreamResponse:
        path = checked(request.match_info["route"])
        return await replica.answer(
            request,
            path,
            scenario=request.match_info["scenario"],
            name=request.match_info["artifact_id"],
            record=False,
            rollout=True,
            single_attempt="attempt" in request.match_info,
        )

    # Model clients read the errors of the model routes as a provider's errors (``MODEL_ROUTES``).
    model_routes = app.setdefault(MODEL_ROUTES, set())
    for operation in INFERENCE_OPERATIONS:
        model_routes.add(add_public_route(app, operation, recorded(ROUTES[operation].path)))
    add_public_route(app, "inference.get_startup_status", startup_status)
    add_public_route(app, "inference.get_target", target)
    model_routes.add(add_public_route(app, "inference.post_scenario_inference", scenario_inference))
    model_routes.add(add_public_route(app, "inference.post_evaluation", evaluation))
    model_routes.add(add_public_route(app, "inference.post_component_evaluation", evaluation))
    model_routes.add(add_public_route(app, "inference.post_named_model", named_model))
    # Register before the broad routes. Older replicas reject these suffixes before executing a model.
    model_routes.add(add_public_route(app, "inference.post_artifact_attempt", artifact))
    model_routes.add(add_public_route(app, "inference.post_artifact_evaluation_attempt", artifact_evaluation))
    model_routes.add(add_public_route(app, "inference.post_artifact", artifact))
    model_routes.add(add_public_route(app, "inference.post_artifact_evaluation", artifact_evaluation))


def deployment_replica(
    coordination: Coordination,
    storage: ScenarioStorage,
    runtime: InferenceRuntime | None,
    *,
    upstream_api_key: str | None,
    inference_timeout_s: float,
    stream_rewrites: tuple[str, ...],
    inference_handler: InferenceHandler | None = None,
    connection_limit: int | None = None,
    scenarios: KnownScenarios | None = None,
    named_models: NamedModels | None = None,
    on_starting: StartingScenarioListener | None = None,
) -> InferenceReplica:
    """The replica that answers a deployment's model routes. The inference service and the one-process app both
    build it here, so the routes behave the same in both layouts.

    The replica waits ``runtime.inference_timeout_s`` for an engine, or ``inference_timeout_s``
    (``inference.timeout_s``) without a runtime. It reaches each row's engine through ``runtime``, and an engine at
    another URL through a proxy that sends ``upstream_api_key`` (``inference.upstream_api_key``).
    ``inference_handler``, when given, answers every request instead. The replica's provider connections open at
    most ``connection_limit`` connections at once (``inference.connection_limit``), or any number when it is None.
    ``scenarios`` tells the status read which scenarios exist (``StartupStatus.scenarios``). ``named_models`` are
    the models of ``inference.models``; None is a deployment without one. ``on_starting``, when given, is called
    with the scenario name when a model call sees ``pending`` or ``starting``.
    """
    timeout_seconds = inference_timeout_s if runtime is None else runtime.inference_timeout_s
    engines: EngineClients = (
        DeploymentEngineClients(runtime, provider_key=upstream_api_key or None, timeout_seconds=timeout_seconds)
        if inference_handler is None
        else FixedEngineClients(inference_handler)
    )
    cache = ServedModelsCache(coordination.served_models)
    return InferenceReplica(
        RowSelection(
            cache,
            StartupStatus(cache, coordination.serving_requests, engines, scenarios),
            on_starting=on_starting,
        ),
        storage,
        engines,
        timeout_seconds,
        stream_rewrites,
        ProviderConnections(connection_limit),
        NamedModels({}) if named_models is None else named_models,
    )


__all__ = [
    "add_inference_routes",
    "deployment_replica",
]
