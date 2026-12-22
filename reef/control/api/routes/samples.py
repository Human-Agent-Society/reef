from __future__ import annotations

import asyncio
from typing import cast

from aiohttp import web

from reef.control.dispatcher_records import DispatcherRecords
from reef.control.operations.sample_processing import get_processing, list_processing, read_processing_log
from reef.control.operations.samples import MAX_SAMPLES_PER_PAGE, list_samples, read_next_job
from reef.control.scenario.access import ScenarioAccess
from reef.core.http.web import add_public_route
from reef.protocol.samples import SAMPLE_KINDS, SampleKind
from reef.storage.coordination.work_queue import WorkQueue


def register_sample_reads(
    app: web.Application,
    *,
    records: DispatcherRecords,
    access: ScenarioAccess,
    queue: WorkQueue,
    retention_seconds: float,
) -> None:
    """The list of a scenario's samples."""

    async def samples(request: web.Request) -> web.Response:
        try:
            after = int(request.query.get("after", "0"))
            limit = int(request.query.get("limit", str(MAX_SAMPLES_PER_PAGE)))
        except ValueError:
            raise web.HTTPBadRequest(text="after and limit must be integers") from None
        kind = request.query.get("kind")
        if kind is not None and kind not in SAMPLE_KINDS:
            raise web.HTTPBadRequest(text=f"kind is one of {', '.join(SAMPLE_KINDS)}")
        listing = await asyncio.to_thread(
            list_samples,
            records,
            request.match_info["scenario"],
            after_sequence=after,
            limit=limit,
            kind=None if kind is None else cast(SampleKind, kind),
        )
        return web.json_response(listing)

    async def processing(request: web.Request) -> web.Response:
        try:
            before = int(request.query["before"]) if "before" in request.query else None
            limit = int(request.query.get("limit", "50"))
        except ValueError:
            raise web.HTTPBadRequest(text="before and limit must be integers") from None
        changed = request.query.get("changed", "false")
        if changed not in ("true", "false"):
            raise web.HTTPBadRequest(text="changed must be true or false")
        listing = await asyncio.to_thread(
            list_processing,
            queue,
            access,
            retention_seconds,
            request.match_info["scenario"],
            state=request.query.get("state"),
            before=before,
            limit=limit,
            changed=changed == "true",
        )
        return web.json_response(listing)

    async def processing_detail(request: web.Request) -> web.Response:
        task = await asyncio.to_thread(
            get_processing, queue, request.match_info["scenario"], request.match_info["task_id"]
        )
        if task is None:
            raise web.HTTPNotFound(text="sample processing task not found")
        return web.json_response(task)

    async def processing_log(request: web.Request) -> web.Response:
        try:
            attempt = int(request.query["attempt"]) if "attempt" in request.query else None
            after = int(request.query.get("after", "-1"))
            limit = int(request.query.get("limit", "500"))
        except ValueError:
            raise web.HTTPBadRequest(text="attempt, after and limit must be integers") from None
        log = await asyncio.to_thread(
            read_processing_log,
            queue,
            request.match_info["scenario"],
            request.match_info["task_id"],
            attempt=attempt,
            after=after,
            limit=limit,
        )
        if log is None:
            raise web.HTTPNotFound(text="sample processing task not found")
        return web.json_response(log)

    add_public_route(app, "samples.get_samples", samples)
    add_public_route(app, "samples.get_processing", processing)
    add_public_route(app, "samples.get_processing_detail", processing_detail)
    add_public_route(app, "samples.get_processing_log", processing_log)


def register_next_job_route(app: web.Application, *, access: ScenarioAccess) -> None:
    """The read of a trainer's next automatic job, which is the trainer's state that control holds."""

    async def next_job(request: web.Request) -> web.Response:
        listing = await asyncio.to_thread(
            read_next_job,
            access,
            request.match_info["scenario"],
            request.query.get("component") or None,
        )
        return web.json_response(listing)

    add_public_route(app, "samples.get_next_job", next_job)


__all__ = ["register_next_job_route", "register_sample_reads"]
