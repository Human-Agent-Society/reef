"""HTTP routes of the scenarios: the reads of what each scenario stores, and the changes that control makes to a
scenario, its recipe and its training work."""

from __future__ import annotations

import asyncio
from typing import Any

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.recipe.sources import MAX_SOURCE_BYTES, RecipeSourceError, RecipeSources, check_source_digest
from reef.control.scenario.factory import ModelStart
from reef.core.errors import ScenarioNotFoundError
from reef.core.http.auth import holds_service_token
from reef.core.http.payload import read_object
from reef.core.http.scenarios import (
    ScenarioRequestError,
    TrafficWeights,
    artifact_selection,
    check_update,
    creation_fields,
    restore_commit,
    scenario_response,
    update_component,
)
from reef.core.http.web import add_public_route
from reef.core.recipe_commands import DirectCommand
from reef.protocol.records import RequestType
from reef.train.service.job_queue import cancel_scenario_job


def register_scenario_reads(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The reads of what each scenario stores, which every service with the scenarios' stores answers."""

    async def list_scenarios(request: web.Request) -> web.Response:
        return web.json_response({"scenarios": list(request_handling.dispatcher.list_scenarios())})

    async def scenario_settings(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            request_handling.dispatcher.settings.scenario_settings, request.match_info["scenario"]
        )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def list_artifacts(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        artifacts = await asyncio.to_thread(request_handling.dispatcher.list_artifacts, scenario)
        return web.json_response({"scenario": scenario, "artifacts": artifacts})

    async def record_list(request: web.Request) -> web.Response:
        request_type = request.query.get("request_type")
        result = await asyncio.to_thread(
            request_handling.dispatcher.records.read_records,
            request.match_info["scenario"],
            after_sequence=int(request.query.get("after_sequence", "0")),
            limit=int(request.query.get("limit", "50")),
            # An unknown type is a ValueError, which answers HTTP 400.
            request_type=None if request_type is None else RequestType(request_type),
        )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def read_commits(request: web.Request) -> dict[str, Any]:
        """The page of commits that ``request`` asks for, under the key ``commits``."""
        return await asyncio.to_thread(
            request_handling.dispatcher.records.read_commits,
            request.match_info["scenario"],
            after_commit_number=int(request.query.get("after_commit_number", "0")),
            limit=int(request.query.get("limit", "50")),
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
            return web.json_response(
                {"error": "Trace body is unavailable. It may have expired or never been retained."},
                status=404,
                headers={"Cache-Control": "no-store"},
            )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def scenario_contract(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        contract = request_handling.dispatcher.settings.scenario_contract(scenario)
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
    register_recipe_routes(app, request_handling=request_handling)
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

    Create and update take ``recipe``: the recipe that the scenario mounts (``ScenarioSettings.recipe``), or null
    to unmount it. A mounted recipe runs in the control process, so only a request with the service token sets it
    (``holds_service_token``); another request gets 403."""

    def require_service_token(request: web.Request) -> None:
        if not holds_service_token(request):
            raise web.HTTPForbidden(
                text="only the service token sets recipe: a mounted recipe runs in the control process"
            )

    async def create_scenario(request: web.Request) -> web.Response:
        payload = await read_object(request)
        try:
            name, owner, artifact_id, component, serves, model = creation_fields(payload)
        except ScenarioRequestError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        dispatcher = request_handling.dispatcher
        if "recipe" in payload:
            require_service_token(request)
            # A refused recipe registers no scenario.
            await asyncio.to_thread(dispatcher.check_recipe, name, payload["recipe"])
        target = None if component is None else component.strip()
        # An existing scenario keeps its root: creation is idempotent.
        item_id = artifact_id.strip() if isinstance(artifact_id, str) and not dispatcher.has_scenario(name) else None

        # Run creation, owner update, and recipe mount in one worker call so client disconnect cannot stop midway.
        def run_create() -> tuple[dict[str, object], int]:
            if item_id is not None:
                # The root snapshot holds the item, read from the owner whose data items the scenario uses (RFC #1028).
                scenario, created = imports.create_from_item(
                    dispatcher, name, owner or name, target, item_id, serves=serves
                )
            else:
                start = None if model is None else ModelStart(model.strip())
                scenario, created = dispatcher.create_scenario(
                    name, start, serves=serves, recipe=payload.get("recipe")
                )
                if start is not None and scenario.model != start.model:
                    # An existing scenario keeps the model of its root.
                    raise web.HTTPConflict(
                        text=f"scenario {name!r} serves the model {scenario.model!r}; a scenario's model is set when it is "
                        "created"
                    )
            if owner is not None:
                # The default owner is the scenario's own name. A new owner loads the scenario again.
                dispatcher.settings.set_scenario_owner(name, owner)
                scenario = dispatcher.registry.require(name)
            mounted: dict[str, object] = {}
            if "recipe" in payload:
                mounted = dispatcher.set_recipe(name, payload["recipe"])
                scenario = dispatcher.registry.require(name)
            components = dict(scenario.artifact_selection().artifact_ids)
            return scenario_response(scenario.name, dispatcher.scenario_owner(name), components, mounted), (
                201 if created else 200
            )

        answer, status = await asyncio.to_thread(run_create)
        return web.json_response(answer, status=status)

    async def update_scenario(request: web.Request) -> web.Response:
        payload = await read_object(request)
        check_update(payload)
        if "recipe" in payload:
            require_service_token(request)
        component = update_component(payload)
        name = request.match_info["scenario"]
        result: dict[str, object] = {"scenario": name}
        if "recipe" in payload:
            # First, so that the other settings apply to the scenario that runs the new recipe.
            result.update(await asyncio.to_thread(request_handling.dispatcher.set_recipe, name, payload["recipe"]))
        changes: dict[str, object] = {
            key: payload[key] for key in ("artifact_evaluation", "activation") if key in payload
        }
        if changes:
            result.update(await asyncio.to_thread(evaluations.configure, name, changes))
        if "serving_config" in payload:
            result.update(
                await asyncio.to_thread(
                    request_handling.dispatcher.settings.set_serving_config, name, payload["serving_config"]
                )
            )
        if "samples_config" in payload:
            result.update(
                await asyncio.to_thread(
                    request_handling.dispatcher.settings.set_samples_config, name, payload["samples_config"]
                )
            )
        if "served" in payload:
            if not isinstance(payload["served"], dict):
                raise ValueError("served must map artifact IDs to weights that sum to 100, or be empty")
            served = TrafficWeights.from_json(payload["served"]).by_artifact
            result.update(
                await asyncio.to_thread(request_handling.dispatcher.serving.set_served, name, served, component)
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
            request_handling.dispatcher.settings.train_from, scenario, artifact_id, component
        )
        return web.json_response(
            {"scenario": scenario, "component": start.component, "artifact_id": start.artifact_id}
        )

    add_public_route(app, "scenarios.post_create_scenario", create_scenario)
    add_public_route(app, "scenarios.post_update_scenario", update_scenario)
    add_public_route(app, "scenarios.delete_scenario", delete_scenario)
    add_public_route(app, "scenarios.post_restore_selection", restore_selection)
    add_public_route(app, "scenarios.post_train_from_artifact", train_from_artifact)
    add_public_route(app, "scenarios.post_redeploy_scenario", redeploy_scenario)


def register_recipe_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The routes of a scenario's recipe: give it a command and read its runs. Also the routes of the recipe sources,
    which only a request with the service token uses."""

    async def give_recipe_command(request: web.Request) -> web.Response:
        command = DirectCommand.from_json(await read_object(request))
        answer = await asyncio.to_thread(
            request_handling.dispatcher.commands.give_recipe_command,
            request.match_info["scenario"],
            command.command,
            command.arguments,
            command.component,
        )
        return web.json_response(answer)

    async def read_recipe_run(request: web.Request) -> web.Response:
        # A trainer can keep its state in memory, so only control answers this read.
        if len(request.query.getall("request_id", [])) > 1:
            raise ValueError("request_id must appear only once")
        summary = await asyncio.to_thread(
            request_handling.dispatcher.commands.read_recipe_run,
            request.match_info["scenario"],
            request.match_info.get("run_id"),
            request.query.get("component"),
            request_id=request.query.get("request_id"),
        )
        headers = {"Cache-Control": "no-store"}
        if summary is None:
            return web.json_response({"error": "Unknown recipe run."}, status=404, headers=headers)
        return web.json_response(summary, headers=headers)

    def kept_sources(digest: str) -> tuple[str, RecipeSources]:
        try:
            check_source_digest(digest)
        except RecipeSourceError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        sources = request_handling.dispatcher.live.recipe_sources
        if sources is None:
            raise web.HTTPNotImplemented(text="this deployment keeps no recipe sources: set reef.recipe_sources")
        return digest, sources

    async def put_recipe_source(request: web.Request) -> web.Response:
        if not holds_service_token(request):
            raise web.HTTPForbidden(text="only the service token puts a recipe source: it is code that a recipe runs")
        digest, sources = kept_sources(request.match_info["sha256"])
        data = await request.clone(client_max_size=MAX_SOURCE_BYTES).read()
        try:
            await asyncio.to_thread(sources.put, digest, data)
        except RecipeSourceError as exc:
            raise web.HTTPUnprocessableEntity(text=str(exc)) from exc
        return web.json_response({"sha256": digest, "size": len(data)})

    async def read_recipe_source(request: web.Request) -> web.Response:
        if not holds_service_token(request):
            raise web.HTTPForbidden(text="only the service token reads the recipe sources")
        digest, sources = kept_sources(request.match_info["sha256"])
        if not await asyncio.to_thread(sources.contains, digest):
            raise web.HTTPNotFound(text=f"no recipe source {digest}")
        return web.json_response({"sha256": digest})

    add_public_route(app, "scenarios.post_give_recipe_command", give_recipe_command)
    add_public_route(app, "scenarios.get_recipe_runs", read_recipe_run)
    add_public_route(app, "scenarios.get_recipe_run", read_recipe_run)
    add_public_route(app, "scenarios.put_recipe_source", put_recipe_source)
    add_public_route(app, "scenarios.get_recipe_source", read_recipe_source)


def register_training_cancels(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The routes that cancel a scenario's training job or training request."""

    async def cancel_job(request: web.Request) -> web.Response:
        scenario, job_id = request.match_info["scenario"], request.match_info["job_id"]
        dispatcher = request_handling.dispatcher
        if not await asyncio.to_thread(dispatcher.has_scenario, scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        job = await asyncio.to_thread(cancel_scenario_job, dispatcher.queue, scenario, job_id)
        if job is None:
            raise web.HTTPNotFound(text=f"scenario {scenario!r} has no training job {job_id!r}")
        return web.json_response({"scenario": scenario, "job": job})

    async def cancel_request(request: web.Request) -> web.Response:
        scenario, request_id = request.match_info["scenario"], request.match_info["request_id"]
        cancelled = await asyncio.to_thread(request_handling.dispatcher.records.cancel_request, scenario, request_id)
        if cancelled is None:
            raise web.HTTPNotFound(text=f"scenario {scenario!r} has no training request {request_id!r}")
        return web.json_response(cancelled.to_json(scenario, request_id))

    add_public_route(app, "scenarios.post_cancel_job", cancel_job)
    add_public_route(app, "scenarios.post_cancel_request", cancel_request)


__all__ = ["register_scenario_reads", "register_scenario_writes"]
