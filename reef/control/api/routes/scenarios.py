from __future__ import annotations

import asyncio
import functools

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.recipe.host import ProcessHost
from reef.control.recipe.sources import MAX_SOURCE_BYTES, RecipeSourceError, RecipeSources, check_source_digest
from reef.control.scenario.factory import ModelStart
from reef.core.errors import ScenarioNotFoundError
from reef.core.http.auth import holds_service_token
from reef.core.http.payload import read_object
from reef.core.records_types import RequestType
from reef.inference.api.service import TrafficWeights
from reef.storage.data.metadata import check_owner
from reef.train.service.worker import cancel_scenario_job


def register_scenario_reads(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The reads of what each scenario stores, which every service with the scenarios' stores answers."""

    async def list_scenarios(request: web.Request) -> web.Response:
        return web.json_response({"scenarios": list(request_handling.dispatcher.list_scenarios())})

    async def scenario_settings(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(request_handling.dispatcher.scenario_settings, request.match_info["scenario"])
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def list_artifacts(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        artifacts = await asyncio.to_thread(request_handling.dispatcher.list_artifacts, scenario)
        return web.json_response({"scenario": scenario, "artifacts": artifacts})

    async def record_list(request: web.Request) -> web.Response:
        request_type = request.query.get("request_type")
        result = await asyncio.to_thread(
            request_handling.dispatcher.read_records,
            request.match_info["scenario"],
            after_sequence=int(request.query.get("after_sequence", "0")),
            limit=int(request.query.get("limit", "50")),
            # An unknown type is a ValueError, which answers HTTP 400.
            request_type=None if request_type is None else RequestType(request_type),
        )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def commit_list(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            request_handling.dispatcher.read_commits,
            request.match_info["scenario"],
            after_commit_number=int(request.query.get("after_commit_number", "0")),
            limit=int(request.query.get("limit", "50")),
            record_ids=tuple(request.query.getall("record_id", [])),
        )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def operation_list(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            request_handling.dispatcher.read_commits,
            request.match_info["scenario"],
            after_commit_number=int(request.query.get("after_commit_number", "0")),
            limit=int(request.query.get("limit", "50")),
            record_ids=tuple(request.query.getall("record_id", [])),
        )
        result["operations"] = result.pop("commits")
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def record_detail(request: web.Request) -> web.Response:
        result = await asyncio.to_thread(
            request_handling.dispatcher.read_record,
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
        contract = request_handling.dispatcher.scenario_contract(scenario)
        return web.json_response(contract, headers={"Cache-Control": "no-store"})

    app.router.add_get("/reef/scenarios", list_scenarios)
    app.router.add_get("/reef/scenarios/{scenario}/settings", scenario_settings)
    app.router.add_get("/reef/scenarios/{scenario}/contract", scenario_contract)
    app.router.add_get("/reef/scenarios/{scenario}/records", record_list)
    app.router.add_get("/reef/scenarios/{scenario}/commits", commit_list)
    app.router.add_get("/reef/scenarios/{scenario}/operations", operation_list)
    app.router.add_get("/reef/scenarios/{scenario}/records/{record_id}", record_detail)
    app.router.add_get("/reef/scenarios/{scenario}/artifacts", list_artifacts)


def register_scenario_writes(
    app: web.Application,
    *,
    request_handling: RequestHandling,
    evaluations: ArtifactEvaluations,
    imports: ArtifactImports,
) -> None:
    """The changes of scenarios, which only control makes: create (from the default start, or from an artifact item
    through ``imports``), update, delete, activate, serve, train from an artifact, and cancel a job.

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
        unknown = sorted(set(payload) - {"name", "owner", "artifact_id", "component", "serves", "recipe", "model"})
        if unknown:
            raise web.HTTPBadRequest(
                text=f"unknown keys {unknown}: a scenario is created from name, owner, artifact_id, component, "
                "serves, recipe and model; artifact_id names the artifact item of the owner that a new scenario starts "
                "from, and model the model that it serves"
            )
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            raise web.HTTPBadRequest(text="name must be a non-empty string")
        name = name.strip()
        owner = payload.get("owner")
        if owner is not None:
            check_owner(owner)
        artifact_id, component = payload.get("artifact_id"), payload.get("component")
        for key, value in (("artifact_id", artifact_id), ("component", component)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise web.HTTPBadRequest(text=f"{key} must be a non-empty string")
        serves = payload.get("serves", True)
        if not isinstance(serves, bool):
            raise web.HTTPBadRequest(text="serves must be a boolean: false creates a scenario that serves nothing")
        if component is not None and artifact_id is None:
            raise web.HTTPBadRequest(text="component names where artifact_id lands: give artifact_id too")
        model = payload.get("model")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise web.HTTPBadRequest(text="model must be a non-empty string")
        if model is not None and artifact_id is not None:
            raise web.HTTPBadRequest(text="a scenario starts from artifact_id or from model, not both")
        dispatcher = request_handling.dispatcher
        if "recipe" in payload:
            require_service_token(request)
            # A refused recipe registers no scenario.
            await asyncio.to_thread(dispatcher.check_recipe, name, payload["recipe"])
        target = None if component is None else component.strip()
        # An existing scenario keeps its root: creation is idempotent.
        item_id = artifact_id.strip() if isinstance(artifact_id, str) and not dispatcher.has_scenario(name) else None
        if item_id is not None:
            # The root snapshot holds the item, read from the owner whose data items the scenario uses (RFC #1028).
            scenario, created = await asyncio.to_thread(
                imports.create_from_item, dispatcher, name, owner or name, target, item_id, serves=serves
            )
        else:
            start = None if model is None else ModelStart(model.strip())
            scenario, created = await asyncio.to_thread(
                functools.partial(dispatcher.create_scenario, name, start, serves=serves, recipe=payload.get("recipe"))
            )
            if start is not None and scenario.model != start.model:
                # An existing scenario keeps the model of its root.
                raise web.HTTPConflict(
                    text=f"scenario {name!r} serves the model {scenario.model!r}; a scenario's model is set when it is "
                    "created"
                )
        if owner is not None:
            # The default owner is the scenario's own name. A new owner loads the scenario again.
            await asyncio.to_thread(dispatcher.set_scenario_owner, name, owner)
            scenario = await asyncio.to_thread(dispatcher.registry.require, name)
        mounted: dict[str, object] = {}
        if "recipe" in payload:
            mounted = await asyncio.to_thread(dispatcher.set_recipe, name, payload["recipe"])
            scenario = await asyncio.to_thread(dispatcher.registry.require, name)
        components = dict(scenario.artifact_selection().artifact_ids)
        answer: dict[str, object] = {
            "scenario": scenario.name,
            "owner": dispatcher.scenario_owner(name),
            "components": components,
            **mounted,
        }
        if len(components) == 1:
            answer["artifact_id"] = next(iter(components.values()))
        return web.json_response(answer, status=201 if created else 200)

    async def update_scenario(request: web.Request) -> web.Response:
        payload = await read_object(request)
        if "training_mode" in payload:
            # The recipe is the one source of the mode (RFC #2117).
            raise ValueError(
                "a scenario runs the training_mode of its recipe: mount a recipe with config.training_mode "
                "(POST /reef/scenarios/{scenario}/update with recipe)"
            )
        settings = {
            "artifact_evaluation",
            "activation",
            "serving_config",
            "served",
            "component",
            "samples_config",
            "recipe",
        }
        if not payload or set(payload) - settings:
            raise ValueError(
                "expected artifact_evaluation, activation, serving_config, served, samples_config or recipe "
                "settings"
            )
        if "recipe" in payload:
            require_service_token(request)
        component = payload.get("component")
        if "component" in payload and ("served" not in payload or not isinstance(component, str) or not component):
            raise ValueError("component is the non-empty name of the component whose served artifacts change")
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
                    request_handling.dispatcher.set_serving_config, name, payload["serving_config"]
                )
            )
        if "samples_config" in payload:
            result.update(
                await asyncio.to_thread(
                    request_handling.dispatcher.set_samples_config, name, payload["samples_config"]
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
        result = await asyncio.to_thread(request_handling.dispatcher.delete_scenario, request.match_info["scenario"])
        return web.json_response(result)

    async def read_artifact_selection(request: web.Request) -> tuple[str, str | None]:
        """The ``artifact_id`` and the optional ``component`` that a train-from names."""
        payload = await read_object(request)
        artifact_id = payload.get("artifact_id")
        component = payload.get("component")
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ValueError("artifact_id must be a non-empty string")
        if component is not None and (not isinstance(component, str) or not component.strip()):
            raise ValueError("component must be a non-empty string")
        return artifact_id.strip(), None if component is None else component.strip()

    async def restore_selection(request: web.Request) -> web.Response:
        payload = await read_object(request)
        if set(payload) != {"commit_number"}:
            raise ValueError("restore takes one commit_number naming the scenario selection to restore")
        commit_number = payload["commit_number"]
        if not isinstance(commit_number, int) or isinstance(commit_number, bool) or commit_number < 0:
            raise ValueError("restore commit_number must be a non-negative integer")
        scenario = request.match_info["scenario"]
        components = await asyncio.to_thread(request_handling.dispatcher.serving.restore, scenario, commit_number)
        return web.json_response({"scenario": scenario, "components": dict(components)})

    async def redeploy_scenario(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        await asyncio.to_thread(request_handling.dispatcher.serving.redeploy, scenario)
        return web.json_response({"scenario": scenario})

    async def give_recipe_command(request: web.Request) -> web.Response:
        payload = await read_object(request)
        unknown = sorted(set(payload) - {"command", "arguments", "component"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}: expected command, arguments, component")
        command, arguments, component = payload.get("command"), payload.get("arguments", {}), payload.get("component")
        if not isinstance(command, str) or not command:
            raise ValueError("command must be a non-empty string")
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        if component is not None and (not isinstance(component, str) or not component):
            raise ValueError("component must be a non-empty string")
        answer = await asyncio.to_thread(
            request_handling.dispatcher.give_recipe_command,
            request.match_info["scenario"],
            command,
            arguments,
            component,
        )
        return web.json_response(answer)

    async def read_recipe_run(request: web.Request) -> web.Response:
        # A trainer can keep its state in memory, so only control answers this read.
        if len(request.query.getall("request_id", [])) > 1:
            raise ValueError("request_id must appear only once")
        summary = await asyncio.to_thread(
            request_handling.dispatcher.read_recipe_run,
            request.match_info["scenario"],
            request.match_info.get("run_id"),
            request.query.get("component"),
            request_id=request.query.get("request_id"),
        )
        headers = {"Cache-Control": "no-store"}
        if summary is None:
            return web.json_response({"error": "Unknown recipe run."}, status=404, headers=headers)
        return web.json_response(summary, headers=headers)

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
        cancelled = await asyncio.to_thread(request_handling.dispatcher.cancel_request, scenario, request_id)
        if cancelled is None:
            raise web.HTTPNotFound(text=f"scenario {scenario!r} has no training request {request_id!r}")
        return web.json_response(
            {"scenario": scenario, "request_id": request_id, "queued": cancelled.queued, "job": cancelled.job}
        )

    async def train_from_artifact(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        artifact_id, component = await read_artifact_selection(request)
        start = await asyncio.to_thread(request_handling.dispatcher.train_from, scenario, artifact_id, component)
        return web.json_response(
            {"scenario": scenario, "component": start.component, "artifact_id": start.artifact_id}
        )

    def kept_sources(digest: str) -> tuple[str, RecipeSources]:
        try:
            check_source_digest(digest)
        except RecipeSourceError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        host = request_handling.dispatcher.live.recipe_host
        if not isinstance(host, ProcessHost) or host.sources is None:
            raise web.HTTPNotImplemented(
                text="this deployment keeps no recipe sources: its recipe host (reef.recipe_host) sets sources"
            )
        return digest, host.sources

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

    app.router.add_put("/reef/recipe-sources/{sha256}", put_recipe_source)
    app.router.add_get("/reef/recipe-sources/{sha256}", read_recipe_source)
    app.router.add_post("/reef/scenarios", create_scenario)
    app.router.add_post("/reef/scenarios/{scenario}/update", update_scenario)
    app.router.add_delete("/reef/scenarios/{scenario}", delete_scenario)
    app.router.add_post("/reef/scenarios/{scenario}/restore", restore_selection)
    app.router.add_post("/reef/scenarios/{scenario}/train-from", train_from_artifact)
    app.router.add_post("/reef/scenarios/{scenario}/redeploy", redeploy_scenario)
    app.router.add_post("/reef/scenarios/{scenario}/recipe/commands", give_recipe_command)
    app.router.add_get("/reef/scenarios/{scenario}/recipe/runs", read_recipe_run)
    app.router.add_get("/reef/scenarios/{scenario}/recipe/runs/{run_id}", read_recipe_run)
    app.router.add_post("/reef/scenarios/{scenario}/jobs/{job_id}/cancel", cancel_job)
    app.router.add_post("/reef/scenarios/{scenario}/requests/{request_id}/cancel", cancel_request)


__all__ = ["register_scenario_reads", "register_scenario_writes"]
