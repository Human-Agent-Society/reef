from __future__ import annotations

import asyncio

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.operations.harness import harness_artifacts, harness_manifest
from reef.control.operations.harness_imports import HarnessImports
from reef.core.http.auth import page_query
from reef.core.http.payload import read_object
from reef.core.http.web import add_public_route
from reef.harness.adapters import available_adapters, get_adapter
from reef.harness.adapters.descriptor import DescriptorError
from reef.protocol.harness import HarnessSyncRequest
from reef.protocol.http.headers import scenario_header


def register_harness_routes(
    app: web.Application, *, request_handling: RequestHandling, imports: HarnessImports
) -> None:
    """The routes that a harness client calls: the active tree, the snapshots, the import of a person's files, and the
    adapters. Control's app and the harness service's app both serve them; ``imports`` commits an import."""

    dispatcher = request_handling.dispatcher

    async def manifest(request: web.Request) -> web.Response:
        form = request.query.get("form", "rendered")
        service_url = request.query.get("service_url") or None
        root = request.query.get("root") or None
        answer = await asyncio.to_thread(
            harness_manifest,
            dispatcher,
            scenario_header(request.headers),
            form,
            service_url,
            root,
            artifact_id=request.query.get("artifact_id") or None,
            inference_url=request_handling.inference_url,
        )
        return web.json_response(answer, headers={"x-reef-artifact-id": answer["artifact_id"]})

    async def import_files(request: web.Request) -> web.Response:
        body = await read_object(request)
        scenario_name = scenario_header(request.headers)
        answer = await asyncio.to_thread(imports.import_files, scenario_name, HarnessSyncRequest.from_json(body))
        return web.json_response(answer.to_json(), headers={"x-reef-artifact-id": answer.artifact_id})

    async def artifacts(request: web.Request) -> web.Response:
        catalog = await asyncio.to_thread(harness_artifacts, dispatcher, scenario_header(request.headers))
        # Each row names its step's page, the step being its position oldest first; the link carries a page key in
        # place of the token.
        query = page_query(request, catalog["scenario"])
        rows = [
            {**row, "page_path": f"/reef/harness/artifacts/{step}/page?{query}"}
            for step, row in enumerate(catalog["artifacts"])
        ]
        return web.json_response({**catalog, "artifacts": rows})

    async def adapters(request: web.Request) -> web.Response:
        names = await asyncio.to_thread(available_adapters)
        entries = []
        for name in names:
            try:
                descriptor = await asyncio.to_thread(get_adapter, name)
            except DescriptorError:
                continue
            install = descriptor.install
            entries.append(
                {
                    "name": name,
                    "binary": descriptor.binary,
                    "trajectory_format": descriptor.trajectory_format,
                    "model_bindings": sorted(descriptor.model_binding),
                    "install": (
                        None
                        if install is None
                        else {"kind": install.kind, "package": install.package, "version": install.version}
                    ),
                }
            )
        return web.json_response({"adapters": entries})

    add_public_route(app, "harness.get_manifest", manifest)
    add_public_route(app, "harness.post_import_files", import_files)
    add_public_route(app, "harness.get_artifacts", artifacts)
    add_public_route(app, "harness.get_adapters", adapters)


__all__ = ["register_harness_routes"]
