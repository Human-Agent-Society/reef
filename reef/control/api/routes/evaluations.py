"""HTTP routes of the artifact evaluations: the reads of stored evaluations, their rollouts and calls, and the
writes that start, cancel, retry and resume an evaluation."""

from __future__ import annotations

import asyncio
import json
from typing import cast

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.evaluations.reads.owners import OwnerEvaluations
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.control.evaluations.service import ArtifactEvaluations
from reef.core.errors import MissingResourceError
from reef.core.evaluation.calls import CALLERS, Caller
from reef.core.http.json_answer import json_response, page_response
from reef.core.http.paging import page_cursor, query_before, query_page_limit
from reef.core.http.payload import query_int, read_object
from reef.core.http.web import add_public_route
from reef.storage.scenario.evaluations import EVALUATION_STATES, EvaluationPosition, EvaluationState


def caller_query(request: web.Request) -> Caller:
    """The ``caller`` query of a call or trajectory route: ``agent`` when absent. ``ValueError``, which answers HTTP
    400, for another value than a ``Caller``."""
    caller = request.query.get("caller", "agent")
    if caller not in CALLERS:
        raise ValueError(f"caller is one of {', '.join(CALLERS)}")
    return cast(Caller, caller)


def conversation_query(request: web.Request) -> tuple[int, int] | None:
    """The ``attempt`` and ``conversation`` queries of a trajectory route, or None when both are absent. ``ValueError``,
    which answers HTTP 400, for one without the other, an attempt below 1 or a conversation below 0."""
    attempt, conversation = request.query.get("attempt"), request.query.get("conversation")
    if attempt is None and conversation is None:
        return None
    if attempt is None or conversation is None:
        raise ValueError("attempt and conversation are given together")
    chosen = (int(attempt), int(conversation))
    if chosen[0] < 1 or chosen[1] < 0:
        raise ValueError("attempt is at least 1 and conversation at least 0")
    return chosen


def state_query(request: web.Request) -> EvaluationState | None:
    """The ``state`` query of a list of evaluations, or None without one. ``ValueError``, which answers HTTP 400, for
    another value than an ``EvaluationState``."""
    state = request.query.get("state") or None
    if state is not None and state not in EVALUATION_STATES:
        raise ValueError(f"state is one of {', '.join(EVALUATION_STATES)}")
    return cast(EvaluationState | None, state)


def before_query(request: web.Request) -> EvaluationPosition | None:
    """The ``before`` query of a list of evaluations, which ``position_cursor`` made, or None without one."""
    position = query_before(request, (float, str))
    return None if position is None else EvaluationPosition(*position)


def position_cursor(position: EvaluationPosition | None) -> str | None:
    """The ``next`` of a list of evaluations whose next page is after ``position``."""
    return None if position is None else page_cursor(position.created_at, position.evaluation_id)


def register_owner_evaluation_reads(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The route that lists the evaluations of every scenario of an owner."""
    dispatcher = request_handling.dispatcher
    evaluations = OwnerEvaluations(dispatcher.storage, dispatcher.coordination.work_queue)

    async def owner_evaluations(request: web.Request) -> web.Response:
        owner = request.match_info["owner"]
        limit, state, before = query_page_limit(request), state_query(request), before_query(request)
        scenarios = await asyncio.to_thread(dispatcher.scenarios.owned, owner)
        views, following = await asyncio.to_thread(
            evaluations.page_json, scenarios, limit=limit, state=state, before=before
        )
        return json_response(
            {"owner": owner, "evaluations": views, "next": position_cursor(following)},
            headers={"Cache-Control": "no-store"},
        )

    add_public_route(app, "evaluations.get_owner_evaluations", owner_evaluations)


def register_evaluation_reads(app: web.Application, *, evaluation_reads: EvaluationReads) -> None:
    """The reads of stored evaluations and their rollouts."""
    register_evaluation_list_reads(app, evaluation_reads=evaluation_reads)
    register_rollout_reads(app, evaluation_reads=evaluation_reads)
    register_rollout_call_reads(app, evaluation_reads=evaluation_reads)


def register_evaluation_list_reads(app: web.Application, *, evaluation_reads: EvaluationReads) -> None:
    """The routes that list the newest evaluations of a scenario, read one evaluation, and find one by its start ID."""

    async def newest(request: web.Request) -> web.Response:
        scenario = request.match_info["scenario"]
        views, following = await asyncio.to_thread(
            evaluation_reads.page_json,
            scenario,
            # A limit that is not a positive integer is a ValueError, which answers HTTP 400. It has no maximum: this
            # list took any limit before it had pages.
            limit=query_int(request, "limit", 50),
            state=state_query(request),
            before=before_query(request),
            summary=request.query.get("summary") == "true",
        )
        return json_response(
            {"scenario": scenario, "evaluations": views, "next": position_cursor(following)},
            headers={"Cache-Control": "no-store"},
        )

    async def evaluation(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        scenario = request.match_info["scenario"]
        stored = await asyncio.to_thread(evaluation_reads.get, scenario, evaluation_id)
        if stored is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        score_levels = request.query.get("score_levels", "false")
        if score_levels not in ("true", "false"):
            raise ValueError("score_levels is true or false")
        # The detail read of one evaluation gives its pinned task digests; the list and the summaries stay compact.
        [view] = await asyncio.to_thread(
            evaluation_reads.status_json,
            scenario,
            [stored],
            score_levels=score_levels == "true",
            include_task_digests=True,
        )
        return json_response(view, headers={"Cache-Control": "no-store"})

    async def find_start(request: web.Request) -> web.Response:
        scenario, start_id = request.match_info["scenario"], request.match_info["start_id"]
        found = await asyncio.to_thread(evaluation_reads.find_start, scenario, start_id)
        if found is None:
            raise MissingResourceError(f"no evaluation start {start_id!r}")
        return json_response(found.to_json(), headers={"Cache-Control": "no-store"})

    add_public_route(app, "evaluations.get_start", find_start)
    add_public_route(app, "evaluations.get_newest", newest)
    add_public_route(app, "evaluations.get_evaluation", evaluation)


def register_rollout_reads(app: web.Application, *, evaluation_reads: EvaluationReads) -> None:
    """The routes that read the rollouts of an evaluation, as a JSON list or page, or as an export of trajectories."""

    async def rollouts(request: web.Request) -> web.Response:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        # ``calls=false`` leaves out the call totals: such a read reads the queue only. A ValueError answers HTTP 400.
        calls = request.query.get("calls", "true")
        if calls not in ("true", "false"):
            raise ValueError("calls is true or false")
        if "limit" in request.query:
            offset = query_int(request, "offset", 0)
            limit = query_int(request, "limit", 0)
            state = request.query.get("state", "all")
            sort = request.query.get("sort", "task")
            if offset < 0 or not 1 <= limit <= 500:
                raise ValueError("offset must be at least 0, and limit must be from 1 to 500")
            if state not in ("all", "running", "failed") or sort not in ("task", "score"):
                raise ValueError("state is all, running or failed, and sort is task or score")
            page = await asyncio.to_thread(
                evaluation_reads.rollout_page_json,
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
            views = await asyncio.to_thread(
                evaluation_reads.rollouts_json, scenario, evaluation_id, calls=calls == "true"
            )
            page = None if views is None else {"rollouts": views}
        if page is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        return json_response(
            {"scenario": scenario, "evaluation_id": evaluation_id, **page},
            headers={"Cache-Control": "no-store"},
        )

    async def export(request: web.Request) -> web.StreamResponse:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        attempts = request.query.get("attempts")
        if attempts not in (None, "all"):
            raise ValueError("attempts is 'all', or absent for the scored attempt of each rollout")
        items = await asyncio.to_thread(evaluation_reads.exported_rollouts, scenario, evaluation_id)
        if items is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"})
        if request.method == "HEAD":
            return response
        await response.prepare(request)
        # One rollout's calls at a time, so the memory of an export does not grow with the evaluation.
        for item in items:
            lines = await asyncio.to_thread(
                evaluation_reads.rollout_trajectories, scenario, evaluation_id, item, every_attempt=attempts == "all"
            )
            for trajectory in lines:
                await response.write(json.dumps(trajectory, ensure_ascii=False).encode() + b"\n")
        await response.write_eof()
        return response

    add_public_route(app, "evaluations.get_rollouts", rollouts)
    add_public_route(app, "evaluations.get_export", export)


def register_rollout_call_reads(app: web.Application, *, evaluation_reads: EvaluationReads) -> None:
    """The routes that read the model calls and the trajectories of one rollout."""

    async def calls(request: web.Request) -> web.Response:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        # A path number that is not an integer is a ValueError, which answers HTTP 400.
        task_index, repeat = int(request.match_info["task_index"]), int(request.match_info["repeat"])
        conversations = request.query.get("conversations", "false")
        if conversations not in ("true", "false"):
            raise ValueError("conversations is true or false")
        views = await asyncio.to_thread(
            evaluation_reads.calls_json,
            scenario,
            evaluation_id,
            task_index,
            repeat,
            caller_query(request),
            conversations=conversations == "true",
        )
        if views is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        return await page_response(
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
            evaluation_reads.call_json, scenario, evaluation_id, task_index, repeat, attempt, index, caller
        )
        if view is None:
            raise MissingResourceError(f"evaluation {evaluation_id!r} keeps no call {'/'.join(map(str, key))}")
        return json_response(view, headers={"Cache-Control": "no-store"})

    async def trajectories(request: web.Request) -> web.Response:
        scenario, evaluation_id = request.match_info["scenario"], request.match_info["evaluation_id"]
        task_index, repeat = int(request.match_info["task_index"]), int(request.match_info["repeat"])
        views = await asyncio.to_thread(
            evaluation_reads.trajectories_json,
            scenario,
            evaluation_id,
            task_index,
            repeat,
            caller_query(request),
            chosen=conversation_query(request),
        )
        if views is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        return await page_response(
            {
                "scenario": scenario,
                "evaluation_id": evaluation_id,
                "task_index": task_index,
                "repeat": repeat,
                "trajectories": views,
            },
            headers={"Cache-Control": "no-store"},
        )

    add_public_route(app, "evaluations.get_calls", calls)
    add_public_route(app, "evaluations.get_call", call)
    add_public_route(app, "evaluations.get_trajectories", trajectories)


def register_evaluation_writes(app: web.Application, *, evaluations: ArtifactEvaluations) -> None:
    """The start, the cancel, the retry and the resume of an evaluation, which control accepts."""

    async def capabilities(request: web.Request) -> web.Response:
        packages = request.query.get("harbor_packages", "0")
        if packages not in ("0", "1"):
            raise ValueError("harbor_packages must be 0 or 1")
        result = await asyncio.to_thread(
            evaluations.capabilities, request.match_info["scenario"], harbor_packages=packages == "1"
        )
        return json_response(result, headers={"Cache-Control": "no-store"})

    async def start(request: web.Request) -> web.Response:
        body = await read_object(request)
        stored = await asyncio.to_thread(evaluations.start, request.match_info["scenario"], body)
        return json_response(stored.to_json(), status=202)

    async def cancel(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        stored = await asyncio.to_thread(evaluations.cancel, request.match_info["scenario"], evaluation_id)
        if stored is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        return json_response(stored.to_json())

    async def retry(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        # The body is optional: an empty one runs the failed rollouts again with the same request.
        changes = await read_object(request) if request.body_exists else {}
        timed_out = changes.pop("timed_out", False)
        if not isinstance(timed_out, bool):
            raise ValueError("timed_out is true or false")
        expected_attempts = changes.pop("expected_attempts", None)
        stored = await asyncio.to_thread(
            evaluations.run_again,
            request.match_info["scenario"],
            evaluation_id,
            "retry",
            changes,
            expected_attempts=expected_attempts,
            timed_out=timed_out,
        )
        if stored is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        return json_response(stored.to_json(), status=202)

    async def resume(request: web.Request) -> web.Response:
        evaluation_id = request.match_info["evaluation_id"]
        # The body is optional: an empty one runs the rollouts again with the same request.
        changes = await read_object(request) if request.body_exists else {}
        stored = await asyncio.to_thread(
            evaluations.run_again, request.match_info["scenario"], evaluation_id, "resume", changes
        )
        if stored is None:
            raise MissingResourceError(f"no evaluation {evaluation_id!r}")
        return json_response(stored.to_json(), status=202)

    add_public_route(app, "evaluations.get_capabilities", capabilities)
    add_public_route(app, "evaluations.post_start", start)
    add_public_route(app, "evaluations.post_cancel", cancel)
    add_public_route(app, "evaluations.post_retry", retry)
    add_public_route(app, "evaluations.post_resume", resume)


__all__ = ["register_evaluation_reads", "register_evaluation_writes", "register_owner_evaluation_reads"]
