"""HTTP routes of the data service's scenario reads: an artifact's files and the scenario's training jobs.

``reef.control.operations.scenario_files`` handles each route; this module reads the request and writes the response.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.data import download_seconds
from reef.control.operations.scenario_files import artifact_file, artifact_files
from reef.core.errors import MissingResourceError, ScenarioNotFoundError
from reef.core.http.auth import holds_download_signature, holds_service_token, signed_download_url
from reef.core.http.web import add_public_route
from reef.train.service.job_queue import scenario_job, scenario_jobs, scenario_requests

ARTIFACT_FILE = web.ResponseKey("artifact_file", Path)


def register_scenario_file_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    dispatcher = request_handling.dispatcher

    async def files(request: web.Request) -> web.Response | web.FileResponse:
        """The artifact's file list, with the backend's URL of each file when it signs them; with ``path``, that file;
        with ``signed=1``, a signed URL of either. ``expires_in`` sets the life of the URLs, except that the backend's
        URLs of a listing that a download signature opens end when the signature ends."""
        scenario, artifact_id = request.match_info["scenario"], request.match_info["artifact_id"]
        component = request.query.get("component") or None
        path = request.query.get("path", "")
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, download_seconds(request))
            return web.json_response({"url": url, "expires_at": expires_at})
        if not path:
            # The signature does not cover ``expires_in``: a backend URL lives no longer than the signed link.
            signed_until = (
                int(request.query["expires"])
                if holds_download_signature(request) and not holds_service_token(request)
                else None
            )
            listing = await asyncio.to_thread(
                artifact_files,
                dispatcher,
                scenario,
                artifact_id,
                component,
                download_seconds(request),
                sign_urls=holds_service_token(request) or holds_download_signature(request),
                signed_until=signed_until,
            )
            return web.json_response(listing, headers={"Cache-Control": "no-store"})
        file = await asyncio.to_thread(artifact_file, dispatcher, scenario, artifact_id, component, path)
        response = web.FileResponse(file, headers={"Content-Disposition": f'attachment; filename="{file.name}"'})
        # aiohttp copies the path to a plain Path and opens it later in prepare().
        response[ARTIFACT_FILE] = file
        return response

    async def jobs(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        if not await asyncio.to_thread(dispatcher.scenarios.has, scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        listing = await asyncio.to_thread(scenario_jobs, dispatcher.coordination.work_queue, scenario)
        return web.json_response({"scenario": scenario, "jobs": listing}, headers={"Cache-Control": "no-store"})

    async def job(request: web.Request) -> web.Response:
        scenario, job_id = request.match_info["scenario"], request.match_info["job_id"]
        if not await asyncio.to_thread(dispatcher.scenarios.has, scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        found = await asyncio.to_thread(scenario_job, dispatcher.coordination.work_queue, scenario, job_id)
        if found is None:
            raise MissingResourceError(f"scenario {scenario!r} has no job {job_id!r}")
        return web.json_response(found, headers={"Cache-Control": "no-store"})

    async def requests(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        if not await asyncio.to_thread(dispatcher.scenarios.has, scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        listing = await asyncio.to_thread(scenario_requests, dispatcher.coordination.work_queue, scenario)
        return web.json_response({"scenario": scenario, "requests": listing}, headers={"Cache-Control": "no-store"})

    add_public_route(app, "scenario_files.get_files", files)
    add_public_route(app, "scenario_files.get_jobs", jobs)
    add_public_route(app, "scenario_files.get_job", job)
    add_public_route(app, "scenario_files.get_requests", requests)


__all__ = ["register_scenario_file_routes"]
