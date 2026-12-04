from __future__ import annotations

import asyncio
import json
from typing import cast

from aiohttp import web

from reef.api.payload import read_object
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.core.evaluation import CALLERS, Caller


def caller_query(request: web.Request) -> Caller:
    """The ``caller`` query of a call or trajectory route: ``agent`` when absent. ``ValueError``, which answers HTTP
    400, for another value than a ``Caller``."""
    caller = request.query.get("caller", "agent")
    if caller not in CALLERS:
        raise ValueError(f"caller is one of {', '.join(CALLERS)}")
    return cast(Caller, caller)


def query_flag(request: web.Request, name: str) -> bool:
    """The boolean query parameter ``name`` of ``request``: True for ``true``, and False for ``false`` or when the
    query does not give it. Raise ``ValueError``, which answers HTTP 400, for any other value."""
    value = request.query.get(name, "false")
    if value not in ("true", "false"):
        raise ValueError(f"{name} is true or false")
    return value == "true"


def register_evaluation_reads(app: web.Application, *, evaluations: ArtifactEvaluations) -> None:
    """The reads of stored evaluations and their rollouts."""

    async def evaluation(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        scenario = request.match_info["scenario"]
        stored = await asyncio.to_thread(evaluations.get, scenario, evaluation_id)
        if stored is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        [view] = await asyncio.to_thread(
            evaluations.status_json,
            scenario,
            [stored],
            score_levels=query_flag(request, "score_levels"),
            include_task_digests=query_flag(request, "task_digests"),
        )
        return web.json_response(view, headers={"Cache-Control": "no-store"})

    async def rollouts(request: web.Request) -> web.Response:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        # ``calls=false`` leaves out the call totals: such a read reads the queue only. A ValueError answers HTTP 400.
        calls = request.query.get("calls", "true")
        if calls not in ("true", "false"):
            raise ValueError("calls is true or false")
        if "limit" in request.query:
            offset = int(request.query.get("offset", "0"))
            limit = int(request.query["limit"])
            state = request.query.get("state", "all")
            sort = request.query.get("sort", "task")
            if offset < 0 or not 1 <= limit <= 500:
                raise ValueError("offset must be at least 0, and limit must be from 1 to 500")
            if state not in ("all", "running", "failed") or sort not in ("task", "score"):
                raise ValueError("state is all, running or failed, and sort is task or score")
            page = await asyncio.to_thread(
                evaluations.rollout_page_json,
                scenario,
                evaluation_id,
                offset=offset,
                limit=limit,
                calls=calls == "true",
                state=state,
                benchmark=request.query.get("benchmark"),
                lowest_first=sort == "score",
            )
        else:
            views = await asyncio.to_thread(evaluations.rollouts_json, scenario, evaluation_id, calls=calls == "true")
            page = None if views is None else {"rollouts": views}
        if page is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        return web.json_response(
            {"scenario": scenario, "evaluation_id": evaluation_id, **page},
            headers={"Cache-Control": "no-store"},
        )

    async def calls(request: web.Request) -> web.Response:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        # A path number that is not an integer is a ValueError, which answers HTTP 400.
        task_index, repeat = int(request.match_info["task_index"]), int(request.match_info["repeat"])
        views = await asyncio.to_thread(
            evaluations.calls_json, scenario, evaluation_id, task_index, repeat, caller_query(request)
        )
        if views is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        return web.json_response(
            {
                "scenario": scenario,
                "evaluation_id": evaluation_id,
                "task_index": task_index,
                "repeat": repeat,
                "calls": views,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def call(request: web.Request) -> web.Response:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        task_index, repeat, attempt, index = (
            int(request.match_info[name]) for name in ("task_index", "repeat", "attempt", "index")
        )
        key = (task_index, repeat, attempt, index)
        caller = caller_query(request)
        view = await asyncio.to_thread(
            evaluations.call_json, scenario, evaluation_id, task_index, repeat, attempt, index, caller
        )
        if view is None:
            raise web.HTTPNotFound(text=f"evaluation {evaluation_id!r} keeps no call {'/'.join(map(str, key))}")
        return web.json_response(view, headers={"Cache-Control": "no-store"})

    async def trajectories(request: web.Request) -> web.Response:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        task_index, repeat = int(request.match_info["task_index"]), int(request.match_info["repeat"])
        views = await asyncio.to_thread(
            evaluations.trajectories_json, scenario, evaluation_id, task_index, repeat, caller_query(request)
        )
        if views is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        return web.json_response(
            {
                "scenario": scenario,
                "evaluation_id": evaluation_id,
                "task_index": task_index,
                "repeat": repeat,
                "trajectories": views,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def export(request: web.Request) -> web.StreamResponse:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        attempts = request.query.get("attempts")
        if attempts not in (None, "all"):
            raise ValueError("attempts is 'all', or absent for the scored attempt of each rollout")
        items = await asyncio.to_thread(evaluations.exported_rollouts, scenario, evaluation_id)
        if items is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"})
        await response.prepare(request)
        # One rollout's calls at a time, so the memory of an export does not grow with the evaluation.
        for item in items:
            lines = await asyncio.to_thread(
                evaluations.rollout_trajectories, scenario, evaluation_id, item, every_attempt=attempts == "all"
            )
            for trajectory in lines:
                await response.write(json.dumps(trajectory, ensure_ascii=False).encode() + b"\n")
        await response.write_eof()
        return response

    async def newest(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        # A limit that is not a positive integer is a ValueError, which answers HTTP 400.
        limit = int(request.query.get("limit", "50"))
        if request.query.get("summary") == "true":
            views = await asyncio.to_thread(evaluations.summaries_json, scenario, limit=limit)
        else:
            listed = await asyncio.to_thread(evaluations.newest_for_list, scenario, limit=limit)
            views = await asyncio.to_thread(evaluations.status_json, scenario, listed)
        return web.json_response(
            {"scenario": scenario, "evaluations": views},
            headers={"Cache-Control": "no-store"},
        )

    app.router.add_get("/reef/scenarios/{scenario}/evaluations", newest)
    app.router.add_get("/reef/scenarios/{scenario}/evaluations/{evaluation_id}", evaluation)
    app.router.add_get("/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts", rollouts)
    app.router.add_get(
        "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls", calls
    )
    app.router.add_get(
        "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls/{attempt}/{index}",
        call,
    )
    app.router.add_get(
        "/reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/trajectories",
        trajectories,
    )
    app.router.add_get("/reef/scenarios/{scenario}/evaluations/{evaluation_id}/trajectories", export)


def register_evaluation_writes(app: web.Application, *, evaluations: ArtifactEvaluations) -> None:
    """The start, the cancel, the retry and the resume of an evaluation, which control accepts."""

    async def capabilities(request: web.Request) -> web.Response:
        supported = await asyncio.to_thread(evaluations.supports_keyed_start, request.match_info["scenario"])
        return web.json_response({"evaluation_start_id": supported}, headers={"Cache-Control": "no-store"})

    async def start(request: web.Request) -> web.Response:
        body = await read_object(request)
        stored = await asyncio.to_thread(evaluations.start, request.match_info["scenario"], body)
        return web.json_response(stored.to_json(), status=202)

    async def cancel(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        stored = await asyncio.to_thread(evaluations.cancel, request.match_info["scenario"], evaluation_id)
        if stored is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        return web.json_response(stored.to_json())

    async def retry(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        # The body is optional: an empty one runs the rollouts again with the same request.
        changes = await read_object(request) if request.body_exists else {}
        stored = await asyncio.to_thread(evaluations.retry, request.match_info["scenario"], evaluation_id, changes)
        if stored is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        return web.json_response(stored.to_json(), status=202)

    async def resume(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        # The body is optional: an empty one runs the rollouts again with the same request.
        changes = await read_object(request) if request.body_exists else {}
        stored = await asyncio.to_thread(evaluations.resume, request.match_info["scenario"], evaluation_id, changes)
        if stored is None:
            raise web.HTTPNotFound(text=f"no evaluation {evaluation_id!r}")
        return web.json_response(stored.to_json(), status=202)

    app.router.add_get("/reef/scenarios/{scenario}/evaluation-capabilities", capabilities)
    app.router.add_post("/reef/scenarios/{scenario}/evaluations", start)
    app.router.add_post("/reef/scenarios/{scenario}/evaluations/{evaluation_id}/cancel", cancel)
    app.router.add_post("/reef/scenarios/{scenario}/evaluations/{evaluation_id}/retry", retry)
    app.router.add_post("/reef/scenarios/{scenario}/evaluations/{evaluation_id}/resume", resume)


__all__ = ["register_evaluation_reads", "register_evaluation_writes"]
