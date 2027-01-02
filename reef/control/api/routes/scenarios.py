"""HTTP routes of the scenarios: the reads of what each scenario stores, and the changes that control makes to a
scenario, its uploaded recipe directories and its training work."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.evaluations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.operations.recipe_rounds import check_recipe_run, start_recipe_run
from reef.control.operations.scenario_update import settings_digest, update_scenario
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.recipe.sources import MAX_SOURCE_BYTES, RecipeSourceError, RecipeSources, check_source_digest
from reef.control.scenario.registration import ItemStart, ModelStart
from reef.control.scenario.scenario import Scenario
from reef.core.errors import MissingResourceError, RequestStatusError, ResourceConflictError, ScenarioNotFoundError
from reef.core.http.auth import holds_service_token
from reef.core.http.errors import error_response
from reef.core.http.payload import query_int, read_body, read_object
from reef.core.http.scenarios import (
    ScenarioRequestError,
    artifact_selection,
    check_update,
    creation_fields,
    restore_commit,
    scenario_response,
    update_component,
)
from reef.core.http.web import add_public_route
from reef.protocol.records import RequestType
from reef.train.service.job_queue import cancel_scenario_job

#: A strong quoted validator. The digest of a scenario's settings is one.
STRONG_ETAG_PATTERN = re.compile(r'"([\x21\x23-\x7e]+)"')


def if_match_digest(request: web.Request) -> str | None:
    """The one strong quoted validator of the ``If-Match`` header of ``request``, without its quotes, or None without
    the header. Raise ``ValueError`` for a weak or unquoted validator, a wildcard, a list, or a repeated header."""
    headers = request.headers.getall("If-Match", ())
    if not headers:
        return None
    match = STRONG_ETAG_PATTERN.fullmatch(headers[0].strip())
    if match is None or len(headers) > 1:
        raise ValueError("If-Match must be the single strong quoted ETag of the scenario's settings")
    return match.group(1)


def require_same_start(scenario: Scenario, item_id: str | None, model: str | None) -> None:
    """Raise ``ResourceConflictError`` when a creation request names another start than that of the existing
    ``scenario``: the artifact item ``item_id``, or the ``model``. None is a start that the request does not name."""
    if model is not None and scenario.model != model:
        has = "was created without a model" if scenario.model is None else f"serves the model {scenario.model!r}"
        raise ResourceConflictError(
            f"scenario {scenario.name!r} {has}; a scenario's model is set when it is created: send no model, or "
            "use another scenario"
        )
    if item_id is not None and scenario.start.item != item_id:
        item = scenario.start.item
        has = "was not created from an artifact item" if item is None else f"was created from the item {item!r}"
        raise ResourceConflictError(
            f"scenario {scenario.name!r} {has}; a scenario's start is set when it is created: send no artifact_id, "
            "or use another scenario"
        )


def register_scenario_reads(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The reads of what each scenario stores, which every service with the scenarios' stores answers."""

    async def list_scenarios(request: web.Request) -> web.Response:
        owner = request.query.get("owner") or None
        scenarios = await asyncio.to_thread(request_handling.dispatcher.scenarios.list, owner=owner)
        return web.json_response({"scenarios": list(scenarios)})

    async def scenario_settings(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            request_handling.dispatcher.settings.scenario_settings, request.match_info["scenario"]
        )
        return web.json_response(result, headers={"Cache-Control": "no-store", "ETag": f'"{settings_digest(result)}"'})

    async def list_artifacts(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        artifacts = await asyncio.to_thread(request_handling.dispatcher.artifacts.list_artifacts, scenario)
        return web.json_response({"scenario": scenario, "artifacts": artifacts})

    async def record_list(request: web.Request) -> web.Response:
        request_type = request.query.get("request_type")
        result = await asyncio.to_thread(
            request_handling.dispatcher.records.read_records,
            request.match_info["scenario"],
            after_sequence=query_int(request, "after_sequence", 0),
            limit=query_int(request, "limit", 50),
            # An unknown type is a ValueError, which answers HTTP 400.
            request_type=None if request_type is None else RequestType(request_type),
        )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def read_commits(request: web.Request) -> dict[str, Any]:
        """The page of commits that ``request`` asks for, under the key ``commits``."""
        return await asyncio.to_thread(
            request_handling.dispatcher.records.read_commits,
            request.match_info["scenario"],
            after_commit_number=query_int(request, "after_commit_number", 0),
            limit=query_int(request, "limit", 50),
            record_ids=tuple(request.query.getall("record_id", [])),
        )

    async def commit_list(request: web.Request) -> web.Response:
        return web.json_response(await read_commits(request), headers={"Cache-Control": "no-store"})

    async def operation_list(request: web.Request) -> web.Response:
        # The same page as ``commit_list``, under the key ``operations``.
        result = await read_commits(request)
        result["operations"] = result.pop("commits")
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def record_detail(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            request_handling.dispatcher.records.read_record,
            request.match_info["scenario"],
            request.match_info["record_id"],
        )
        if result is None:
            return error_response(
                404,
                "record_not_found",
                "Trace body is unavailable. It may have expired or never been retained.",
                retryable=False,
                headers={"Cache-Control": "no-store"},
            )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def scenario_contract(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        contract = await asyncio.to_thread(request_handling.dispatcher.settings.scenario_contract, scenario)
        return web.json_response(contract, headers={"Cache-Control": "no-store"})

    add_public_route(app, "scenarios.get_scenarios", list_scenarios)
    add_public_route(app, "scenarios.get_scenario_settings", scenario_settings)
    add_public_route(app, "scenarios.get_scenario_contract", scenario_contract)
    add_public_route(app, "scenarios.get_record_list", record_list)
    add_public_route(app, "scenarios.get_commit_list", commit_list)
    add_public_route(app, "scenarios.get_operation_list", operation_list)
    add_public_route(app, "scenarios.get_record_detail", record_detail)
    add_public_route(app, "scenarios.get_artifacts", list_artifacts)


def register_scenario_writes(
    app: web.Application,
    *,
    request_handling: RequestHandling,
    evaluations: ArtifactEvaluations,
    imports: ArtifactImports,
) -> None:
    """The changes of scenarios, which only control makes: create (from the default start, or from an artifact item
    through ``imports``), update, delete, activate, serve, train from an artifact, the recipe routes, and cancel a
    training job or request."""
    register_scenario_changes(app, request_handling=request_handling, evaluations=evaluations, imports=imports)
    register_recipe_source_routes(app, request_handling=request_handling)
    register_training_cancels(app, request_handling=request_handling)


def register_scenario_changes(
    app: web.Application,
    *,
    request_handling: RequestHandling,
    evaluations: ArtifactEvaluations,
    imports: ArtifactImports,
) -> None:
    """The routes that create, update, delete, restore and redeploy a scenario, and train it from an artifact.

    The create route takes ``serves``, a boolean that is true by default. With false, the new scenario serves
    nothing: no artifact answers its inference requests until an update sets ``served`` to one or more artifacts
    (``ScenarioServing.set_served``). An update with an empty ``served`` makes a scenario serve nothing again.

    Create takes ``activation`` too, checked as in an update and stored with the new scenario; an existing scenario
    keeps its rule.

    Create also takes ``recipe_run``, the body of ``POST /reef/scenarios/{scenario}/recipe-runs``, with the service
    token (``holds_service_token``); another request gets 403. The run is checked before anything changes
    (``check_recipe_run``) and starts last. The request holds the scenario's lock from the creation to the start, so a
    run that Reef refuses creates no scenario and changes no existing one."""

    async def create_scenario(request: web.Request) -> web.Response:
        payload = await read_object(request)
        try:
            name, owner, artifact_id, component, serves, model = creation_fields(payload)
        except ScenarioRequestError as exc:
            raise ValueError(str(exc)) from exc
        dispatcher = request_handling.dispatcher
        activation = await asyncio.to_thread(dispatcher.settings.creation_activation, name, payload.get("activation"))
        run_start = None
        if "recipe_run" in payload:
            if not holds_service_token(request):
                raise RequestStatusError("only the service token starts a recipe run", code="forbidden", status=403)
            run_start = await asyncio.to_thread(check_recipe_run, dispatcher.live, name, payload["recipe_run"])
        target = None if component is None else component.strip()
        requested_item = None if artifact_id is None else artifact_id.strip()
        requested_model = None if model is None else model.strip()
        # An existing scenario keeps its root, so its item is not read again: it can be gone.
        item_id = None if dispatcher.scenarios.has(name) else requested_item

        # Create, set the owner and start the run in one worker call, so that a client disconnect
        # cannot stop midway.
        def run_create() -> tuple[dict[str, object], int]:
            start: ItemStart | ModelStart | None
            if item_id is not None:
                # The root snapshot holds the item, read from the owner whose data items the scenario uses (RFC #1028).
                start = imports.item_start(dispatcher, owner or name, target, item_id)
            else:
                start = None if requested_model is None else ModelStart(requested_model)
            # One hold of the lock from the first check to the start of the run: no other request can start a run
            # that refuses this one after it changed the scenario.
            with dispatcher.lifecycle.registry.lock_for(name):
                scenario, created = dispatcher.lifecycle.create_scenario(
                    name, start, serves=serves, owner=owner, activation=activation
                )
                if not created:
                    require_same_start(scenario, requested_item, requested_model)
                if run_start is not None and not created:
                    # Refuse the run before the scenario changes.
                    scenario_recipe_runs(scenario).require_no_run()
                if owner is not None and not created:
                    # A new owner loads the scenario again.
                    dispatcher.settings.set_scenario_owner(name, owner)
                    scenario = dispatcher.lifecycle.registry.require(name)
                components = scenario.active_artifact_ids()
                answer = scenario_response(
                    scenario.name, dispatcher.settings.scenario_owner(name), components, scenario.start
                )
                if run_start is not None:
                    answer["recipe_run"] = start_recipe_run(dispatcher.lifecycle.access, name, run_start).document()
                return answer, 201 if created else 200

        answer, status = await asyncio.to_thread(run_create)
        return web.json_response(answer, status=status)

    async def post_update(request: web.Request) -> web.Response:
        payload = await read_object(request)
        check_update(payload)
        component = update_component(payload)
        # A disconnected client can cancel the await, but cannot interrupt the update between its two writes.
        result = await asyncio.to_thread(
            update_scenario,
            request_handling.dispatcher,
            evaluations,
            request.match_info["scenario"],
            payload,
            component,
            expected_digest=if_match_digest(request),
        )
        return web.json_response(result)

    async def delete_scenario(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            request_handling.dispatcher.lifecycle.delete_scenario, request.match_info["scenario"]
        )
        return web.json_response(result)

    async def restore_selection(request: web.Request) -> web.Response:
        payload = await read_object(request)
        commit_number = restore_commit(payload)
        scenario = request.match_info["scenario"]
        components = await asyncio.to_thread(request_handling.dispatcher.serving.restore, scenario, commit_number)
        return web.json_response({"scenario": scenario, "components": dict(components)})

    async def redeploy_scenario(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        await asyncio.to_thread(request_handling.dispatcher.serving.redeploy, scenario)
        return web.json_response({"scenario": scenario})

    async def train_from_artifact(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        artifact_id, component = artifact_selection(await read_object(request))
        start = await asyncio.to_thread(
            request_handling.dispatcher.artifacts.train_from, scenario, artifact_id, component
        )
        return web.json_response(
            {"scenario": scenario, "component": start.component, "artifact_id": start.artifact_id}
        )

    add_public_route(app, "scenarios.post_create_scenario", create_scenario)
    add_public_route(app, "scenarios.post_update_scenario", post_update)
    add_public_route(app, "scenarios.delete_scenario", delete_scenario)
    add_public_route(app, "scenarios.post_restore_selection", restore_selection)
    add_public_route(app, "scenarios.post_train_from_artifact", train_from_artifact)
    add_public_route(app, "scenarios.post_redeploy_scenario", redeploy_scenario)


def register_recipe_source_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The routes of the recipe sources, which only a request with the service token uses."""

    def kept_sources(digest: str) -> tuple[str, RecipeSources]:
        try:
            check_source_digest(digest)
        except RecipeSourceError as exc:
            raise ValueError(str(exc)) from exc
        sources = request_handling.dispatcher.live.recipe_sources
        if sources is None:
            raise NotImplementedError("this deployment keeps no recipe sources: set reef.recipe-sources")
        return digest, sources

    async def put_recipe_source(request: web.Request) -> web.Response:
        if not holds_service_token(request):
            raise RequestStatusError(
                "only the service token puts a recipe source: it is code that a recipe runs",
                code="forbidden",
                status=403,
            )
        digest, sources = kept_sources(request.match_info["sha256"])
        data = await read_body(request.clone(client_max_size=MAX_SOURCE_BYTES))
        try:
            await asyncio.to_thread(sources.put, digest, data)
        except RecipeSourceError as exc:
            # Keep HTTP 422 until REQUEST_ERROR_STATUSES in reef/core/errors.py includes 422.
            raise web.HTTPUnprocessableEntity(text=str(exc)) from exc
        return web.json_response({"sha256": digest, "size": len(data)})

    async def read_recipe_source(request: web.Request) -> web.Response:
        if not holds_service_token(request):
            raise RequestStatusError("only the service token reads the recipe sources", code="forbidden", status=403)
        digest, sources = kept_sources(request.match_info["sha256"])
        if not await asyncio.to_thread(sources.contains, digest):
            raise MissingResourceError(f"no recipe source {digest}")
        return web.json_response({"sha256": digest})

    add_public_route(app, "scenarios.put_recipe_source", put_recipe_source)
    add_public_route(app, "scenarios.get_recipe_source", read_recipe_source)


def register_training_cancels(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The routes that cancel a scenario's training job or training request."""

    async def cancel_job(request: web.Request) -> web.Response:
        scenario, job_id = request.match_info["scenario"], request.match_info["job_id"]
        dispatcher = request_handling.dispatcher
        if not await asyncio.to_thread(dispatcher.scenarios.has, scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        job = await asyncio.to_thread(cancel_scenario_job, dispatcher.coordination.work_queue, scenario, job_id)
        if job is None:
            raise MissingResourceError(f"scenario {scenario!r} has no training job {job_id!r}")
        return web.json_response({"scenario": scenario, "job": job})

    async def cancel_request(request: web.Request) -> web.Response:
        scenario, request_id = request.match_info["scenario"], request.match_info["request_id"]
        cancelled = await asyncio.to_thread(request_handling.dispatcher.records.cancel_request, scenario, request_id)
        if cancelled is None:
            raise MissingResourceError(f"scenario {scenario!r} has no training request {request_id!r}")
        return web.json_response(cancelled.to_json(scenario, request_id))

    add_public_route(app, "scenarios.post_cancel_job", cancel_job)
    add_public_route(app, "scenarios.post_cancel_request", cancel_request)


__all__ = ["register_scenario_reads", "register_scenario_writes"]
