"""The routes of recipe runs (RFC #2370): a person starts, reads and stops a scenario's recipe run, and reads what its
rounds printed, with the service token, and the scripts of each round call the round routes with their round token.

Every route needs a round token (``reef.core.http.auth.round_token_for``) whose round is open in the token's phase
(``reef.control.operations.recipe_rounds.open_round``). ``src`` reads and writes its state (``state/src``) and proposes
candidates; the tests read it, and read and write their own state (``state/tests``). Both read the round and the
scenario's records, read where a training stands, and set when the next round opens or finish the run. ``src`` alone
registers trajectory sets and trains (``reef.control.operations.recipe_actions``), and registers tasks, which both
read (``reef.control.operations.recipe_tasks``). Both read the files of an artifact. ``src`` alone imports edited
files as a new one and proposes candidates (``reef.control.operations.recipe_artifacts``).
Both start evaluations; the tests read those of both scripts, and ``src`` its own
(``reef.control.operations.recipe_evaluations``).
"""

from __future__ import annotations

import asyncio
from functools import partial

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.data import archive_response
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.control.evaluations.service import ArtifactEvaluations
from reef.control.operations import recipe_actions, recipe_artifacts, recipe_evaluations, recipe_sets, recipe_tasks
from reef.control.operations.recipe_rounds import (
    RoundPermissionError,
    check_recipe_run,
    open_round,
    read_recipe_run,
    read_round_output,
    start_recipe_run,
    stop_recipe_run,
)
from reef.control.recipe.rounds.models import StateNamespace, round_phase_of
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.core.errors import MissingResourceError, RequestStatusError
from reef.core.http.auth import RoundCredential, RoundPhase, holds_service_token, round_credential
from reef.core.http.payload import query_int, read_object
from reef.core.http.web import add_public_route
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.base import JsonValue, require_text
from reef.protocol.records import RequestType

#: The most records of one page of ``GET .../records``.
MAX_RECORD_PAGE = 100

#: The state namespace of each script that owns one: ``src`` writes ``state``, the tests write ``tests_state``.
NAMESPACES: dict[str, StateNamespace] = {"src": "state", "tests": "tests_state"}


def credential_of(request: web.Request) -> RoundCredential:
    credential = round_credential(request)
    if credential is None:
        raise RoundPermissionError("the round routes take a round token")
    return credential


def owner_of(request: web.Request) -> str:
    owner = request.match_info["owner"]
    if owner not in NAMESPACES:
        raise MissingResourceError("a round's state belongs to src or tests")
    return owner


def check_access(credential: RoundCredential, owner: str, *, writes: bool) -> StateNamespace:
    # Called after open_round: a token of a round that moved on gets round_closed, not round_forbidden.
    if owner == "tests" and credential.phase != "tests":
        raise RoundPermissionError("only the tests read the tests' state")
    if writes and credential.phase != owner:
        raise RoundPermissionError(f"only {owner} writes its state")
    return NAMESPACES[owner]


def script_of(request: web.Request, credential: RoundCredential) -> RoundPhase:
    # A script names its own evaluations unless it asks for the other script's.
    return round_phase_of(request.query.get("script", credential.phase))


def require_service_token(request: web.Request) -> None:
    if not holds_service_token(request):
        raise RequestStatusError(
            "only the service token starts, reads and stops recipe runs", code="forbidden", status=403
        )


def register_run_routes(app: web.Application, dispatcher: Dispatcher) -> None:
    """Install the routes that start, read and stop recipe runs with the service token."""

    def read_runs(scenario: str, run_id: str | None) -> dict[str, JsonValue]:
        if run_id is not None:
            return read_recipe_run(dispatcher.lifecycle.access, dispatcher.coordination.work_queue, scenario, run_id)
        with dispatcher.lifecycle.access.locked(scenario) as current:
            return {"runs": [run.document() for run in scenario_recipe_runs(current).runs()]}

    async def post_start(request: web.Request) -> web.Response:
        require_service_token(request)
        body = await read_object(request, strict=True)
        scenario = request.match_info["scenario"]
        start = await asyncio.to_thread(check_recipe_run, dispatcher.live, scenario, body)
        run = await asyncio.to_thread(start_recipe_run, dispatcher.lifecycle.access, scenario, start)
        return web.json_response(run.document(), status=201)

    async def get_runs(request: web.Request) -> web.Response:
        require_service_token(request)
        body = await asyncio.to_thread(read_runs, request.match_info["scenario"], request.match_info.get("run_id"))
        return web.json_response(body, headers={"Cache-Control": "no-store"})

    async def get_output(request: web.Request) -> web.Response:
        require_service_token(request)
        scenario, run_id = request.match_info["scenario"], request.match_info["run_id"]
        try:
            round_number = int(request.match_info["round"])
            attempt = query_int(request, "attempt", 0) if "attempt" in request.query else None
        except ValueError:
            raise ValueError("a round and an attempt are integers") from None
        if round_number < 0:
            raise ValueError("a round is an integer from 0")
        body = await asyncio.to_thread(
            read_round_output, dispatcher.lifecycle.access, scenario, run_id, round_number, attempt
        )
        return web.json_response(body, headers={"Cache-Control": "no-store"})

    async def post_stop(request: web.Request) -> web.Response:
        require_service_token(request)
        scenario, run_id = request.match_info["scenario"], request.match_info["run_id"]
        run = await asyncio.to_thread(stop_recipe_run, dispatcher.lifecycle.access, scenario, run_id)
        return web.json_response(run.document())

    add_public_route(app, "recipe_runs.post_start", post_start)
    add_public_route(app, "recipe_runs.get_runs", get_runs)
    add_public_route(app, "recipe_runs.get_run", get_runs)
    add_public_route(app, "recipe_runs.get_output", get_output)
    add_public_route(app, "recipe_runs.post_stop", post_stop)


def register_state_routes(app: web.Application, dispatcher: Dispatcher) -> None:
    """Install the routes that read a round, and read and write the state of its scripts."""

    def read_round(credential: RoundCredential) -> dict[str, JsonValue]:
        with dispatcher.lifecycle.access.locked(credential.scenario) as current:
            _, record = open_round(current, credential)
            return record.answer()

    def read_state(credential: RoundCredential, owner: str, key: str | None) -> dict[str, JsonValue]:
        with dispatcher.lifecycle.access.locked(credential.scenario) as current:
            rounds, _ = open_round(current, credential)
            namespace = check_access(credential, owner, writes=False)
            if key is None:
                return {"keys": list(rounds.state_keys(namespace))}
            return {"key": key, "value": rounds.read_state(namespace, key)}

    def write_state(credential: RoundCredential, owner: str, key: str, value: JsonValue) -> None:
        with dispatcher.lifecycle.access.locked(credential.scenario) as current:
            rounds, _ = open_round(current, credential)
            rounds.write_state(check_access(credential, owner, writes=True), key, value)

    async def get_round(request: web.Request) -> web.Response:
        record = await asyncio.to_thread(read_round, credential_of(request))
        return web.json_response(record, headers={"Cache-Control": "no-store"})

    async def get_state(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await asyncio.to_thread(read_state, credential, owner_of(request), request.match_info.get("key"))
        return web.json_response(body, headers={"Cache-Control": "no-store"})

    async def put_state(request: web.Request) -> web.Response:
        credential = credential_of(request)
        owner = owner_of(request)
        body = await read_object(request, strict=True)
        if set(body) != {"value"}:
            raise ValueError("the body is an object with the one key value")
        key = request.match_info["key"]
        await asyncio.to_thread(write_state, credential, owner, key, body["value"])
        return web.json_response({"key": key, "value": body["value"]})

    async def delete_state(request: web.Request) -> web.Response:
        credential = credential_of(request)
        owner = owner_of(request)
        key = request.match_info["key"]
        await asyncio.to_thread(write_state, credential, owner, key, None)
        return web.json_response({"key": key, "value": None})

    add_public_route(app, "recipe_rounds.get_round", get_round)
    add_public_route(app, "recipe_rounds.get_state_keys", get_state)
    add_public_route(app, "recipe_rounds.get_state", get_state)
    add_public_route(app, "recipe_rounds.put_state", put_state)
    add_public_route(app, "recipe_rounds.delete_state", delete_state)


def register_data_routes(app: web.Application, dispatcher: Dispatcher) -> None:
    """Install the routes of the scenario's records, trajectory sets and tasks."""

    async def get_records(request: web.Request) -> web.Response:
        credential = credential_of(request)
        try:
            after_sequence = query_int(request, "after_sequence", 0)
            limit = query_int(request, "limit", 50)
        except ValueError:
            raise ValueError("after_sequence and limit are integers") from None
        if after_sequence < 0 or not 1 <= limit <= MAX_RECORD_PAGE:
            raise ValueError(f"after_sequence is an integer from 0, and limit one from 1 to {MAX_RECORD_PAGE}")
        request_type = request.query.get("request_type")
        page = await asyncio.to_thread(
            recipe_actions.read_records,
            dispatcher,
            credential,
            after_sequence=after_sequence,
            limit=limit,
            # An unknown type is a ValueError, which answers HTTP 400.
            request_type=None if request_type is None else RequestType(request_type),
        )
        return web.json_response(page, headers={"Cache-Control": "no-store"})

    async def get_record(request: web.Request) -> web.Response:
        credential = credential_of(request)
        record_id = request.match_info["record_id"]
        record = await asyncio.to_thread(recipe_actions.read_record, dispatcher, credential, record_id)
        if record is None:
            raise MissingResourceError(f"scenario {credential.scenario!r} keeps no record {record_id!r}")
        return web.json_response(record, headers={"Cache-Control": "no-store"})

    async def post_set(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        return web.json_response(await asyncio.to_thread(recipe_sets.register_set, dispatcher, credential, body))

    async def get_set(request: web.Request) -> web.Response:
        credential = credential_of(request)
        made = await asyncio.to_thread(recipe_sets.registered_set, dispatcher, credential, request.match_info["key"])
        return web.json_response(made, headers={"Cache-Control": "no-store"})

    async def post_tasks(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        return web.json_response(await asyncio.to_thread(recipe_tasks.register_tasks, dispatcher, credential, body))

    async def get_tasks(request: web.Request) -> web.Response:
        credential = credential_of(request)
        after, limit = query_int(request, "after", 0), query_int(request, "limit", MAX_QUERY_LIMIT)
        if after < 0 or not 1 <= limit <= MAX_QUERY_LIMIT:
            raise ValueError(f"after is an integer from 0, and limit one from 1 to {MAX_QUERY_LIMIT}")
        benchmark = require_text(request.query.get("benchmark"), "benchmark")
        page = await asyncio.to_thread(
            recipe_tasks.list_tasks, dispatcher, credential, benchmark, after=after, limit=limit
        )
        return web.json_response(page, headers={"Cache-Control": "no-store"})

    async def get_task_archive(request: web.Request) -> web.StreamResponse:
        credential = credential_of(request)
        item_id = request.match_info["item_id"]
        return await archive_response(
            request, dispatcher.data, partial(recipe_tasks.task_archive, dispatcher, credential, item_id)
        )

    add_public_route(app, "recipe_rounds.get_records", get_records)
    add_public_route(app, "recipe_rounds.get_record", get_record)
    add_public_route(app, "recipe_rounds.post_set", post_set)
    add_public_route(app, "recipe_rounds.get_set", get_set)
    add_public_route(app, "recipe_rounds.post_tasks", post_tasks)
    add_public_route(app, "recipe_rounds.get_tasks", get_tasks)
    add_public_route(app, "recipe_rounds.get_task_archive", get_task_archive)


def register_action_routes(app: web.Application, dispatcher: Dispatcher) -> None:
    """Install the routes that train, handle artifacts, propose a candidate, and end a round or its run."""

    async def post_propose(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        if set(body) != {"artifact_id"}:
            raise ValueError("the body is an object with the one key artifact_id")
        artifact_id = require_text(body["artifact_id"], "artifact_id")
        record = await asyncio.to_thread(recipe_artifacts.propose, dispatcher, credential, artifact_id)
        return web.json_response(record)

    async def post_train(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        return web.json_response(await asyncio.to_thread(recipe_actions.train, dispatcher, credential, body))

    async def get_training(request: web.Request) -> web.Response:
        credential = credential_of(request)
        progress = await asyncio.to_thread(recipe_actions.training, dispatcher, credential, request.match_info["key"])
        return web.json_response(progress, headers={"Cache-Control": "no-store"})

    async def get_artifact_tree(request: web.Request) -> web.Response:
        credential = credential_of(request)
        artifact_id = request.match_info["artifact_id"]
        tree = await asyncio.to_thread(recipe_artifacts.read_tree, dispatcher, credential, artifact_id)
        return web.json_response(tree, headers={"Cache-Control": "no-store"})

    async def post_artifact(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        return web.json_response(
            await asyncio.to_thread(recipe_artifacts.import_artifact, dispatcher, credential, body)
        )

    async def post_resume(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        return web.json_response(await asyncio.to_thread(recipe_actions.resume_when, dispatcher, credential, body))

    async def post_finish(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        return web.json_response(await asyncio.to_thread(recipe_actions.finish, dispatcher, credential, body))

    add_public_route(app, "recipe_rounds.post_propose", post_propose)
    add_public_route(app, "recipe_rounds.post_train", post_train)
    add_public_route(app, "recipe_rounds.get_training", get_training)
    add_public_route(app, "recipe_rounds.get_artifact_tree", get_artifact_tree)
    add_public_route(app, "recipe_rounds.post_artifact", post_artifact)
    add_public_route(app, "recipe_rounds.post_resume", post_resume)
    add_public_route(app, "recipe_rounds.post_finish", post_finish)


def register_evaluation_routes(
    app: web.Application,
    dispatcher: Dispatcher,
    *,
    evaluations: ArtifactEvaluations,
    evaluation_reads: EvaluationReads,
) -> None:
    """Install the routes that start and read a round's evaluations."""

    async def post_evaluation(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request, strict=True)
        return web.json_response(
            await asyncio.to_thread(recipe_evaluations.evaluate, dispatcher, evaluations, credential, body)
        )

    async def get_evaluation(request: web.Request) -> web.Response:
        credential = credential_of(request)
        page_size = recipe_evaluations.MAX_TASK_PAGE
        after, limit = query_int(request, "after", 0), query_int(request, "limit", page_size)
        if after < 0 or not 1 <= limit <= page_size:
            raise ValueError(f"after is an integer from 0, and limit one from 1 to {page_size}")
        read = await asyncio.to_thread(
            recipe_evaluations.evaluation,
            dispatcher,
            evaluation_reads,
            credential,
            script_of(request, credential),
            request.match_info["key"],
            after=after,
            limit=limit,
        )
        return web.json_response(read, headers={"Cache-Control": "no-store"})

    async def get_evaluation_rollout(request: web.Request) -> web.Response:
        credential = credential_of(request)
        try:
            task_index, repeat = int(request.match_info["task_index"]), int(request.match_info["repeat"])
        except ValueError:
            raise ValueError("the path names a rollout by its task_index and repeat, two integers") from None
        messages = request.query.get("messages", "false")
        if messages not in ("true", "false"):
            raise ValueError("messages is true or false")
        read = await asyncio.to_thread(
            recipe_evaluations.rollout,
            dispatcher,
            evaluation_reads,
            credential,
            script_of(request, credential),
            request.match_info["key"],
            task_index,
            repeat,
            messages=messages == "true",
        )
        return web.json_response(read, headers={"Cache-Control": "no-store"})

    add_public_route(app, "recipe_rounds.post_evaluation", post_evaluation)
    add_public_route(app, "recipe_rounds.get_evaluation", get_evaluation)
    add_public_route(app, "recipe_rounds.get_evaluation_rollout", get_evaluation_rollout)


def register_recipe_round_routes(
    app: web.Application,
    *,
    request_handling: RequestHandling,
    evaluations: ArtifactEvaluations,
    evaluation_reads: EvaluationReads,
) -> None:
    """Install the recipe run routes and the round routes of control's app. ``evaluations`` starts the evaluations of a
    round, and ``evaluation_reads`` reads them."""
    dispatcher = request_handling.dispatcher
    register_run_routes(app, dispatcher)
    register_state_routes(app, dispatcher)
    register_data_routes(app, dispatcher)
    register_action_routes(app, dispatcher)
    register_evaluation_routes(app, dispatcher, evaluations=evaluations, evaluation_reads=evaluation_reads)
