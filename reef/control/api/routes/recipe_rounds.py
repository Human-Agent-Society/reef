"""The routes that the scripts of a recipe's round call with their round token (RFC #2370).

Every route needs a round token (``reef.core.http.auth.round_token_for``) whose round is open in the token's phase
(``reef.control.operations.recipe_rounds.open_round``). ``src`` reads and writes its state (``state/src``) and proposes
candidates; the tests read it, and read and write their own state (``state/tests``). Both read the round.
"""

from __future__ import annotations

import asyncio

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.operations.recipe_rounds import RoundPermissionError, StateNamespace, open_round, require_phase
from reef.core.http.auth import RoundCredential, round_credential
from reef.core.http.payload import read_object
from reef.core.http.web import add_public_route
from reef.core.values import JsonValue, require_text

#: The state namespace of each script that owns one: ``src`` writes ``state``, the tests write ``tests_state``.
NAMESPACES: dict[str, StateNamespace] = {"src": "state", "tests": "tests_state"}


def register_recipe_round_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    """Install the round routes of control's app."""
    dispatcher = request_handling.dispatcher

    def credential_of(request: web.Request) -> RoundCredential:
        credential = round_credential(request)
        if credential is None:
            raise RoundPermissionError("the round routes take a round token")
        return credential

    def namespace_of(request: web.Request, credential: RoundCredential, *, writes: bool) -> StateNamespace:
        owner = request.match_info["owner"]
        if owner not in NAMESPACES:
            raise web.HTTPNotFound(text="a round's state belongs to src or tests")
        if owner == "tests" and credential.phase != "tests":
            raise RoundPermissionError("only the tests read the tests' state")
        if writes and credential.phase != owner:
            raise RoundPermissionError(f"only {owner} writes its state")
        return NAMESPACES[owner]

    def read_round(credential: RoundCredential) -> dict[str, JsonValue]:
        with dispatcher.registry.lock_for(credential.scenario):
            _, record = open_round(dispatcher, credential)
            return record.document()

    def read_state(credential: RoundCredential, namespace: StateNamespace, key: str | None) -> dict[str, JsonValue]:
        with dispatcher.registry.lock_for(credential.scenario):
            rounds, _ = open_round(dispatcher, credential)
            if key is None:
                return {"keys": list(rounds.state_keys(namespace))}
            return {"key": key, "value": rounds.read_state(namespace, key)}

    def write_state(credential: RoundCredential, namespace: StateNamespace, key: str, value: JsonValue) -> None:
        with dispatcher.registry.lock_for(credential.scenario):
            rounds, _ = open_round(dispatcher, credential)
            rounds.write_state(namespace, key, value)

    def propose(credential: RoundCredential, artifact_id: str) -> dict[str, JsonValue]:
        require_phase(credential, "src", "propose a candidate")
        with dispatcher.registry.lock_for(credential.scenario):
            rounds, record = open_round(dispatcher, credential)
            # An artifact of another scenario, or no artifact at all, is refused here.
            dispatcher.registry.require(credential.scenario).artifact_snapshot(artifact_id)
            return rounds.propose(record, artifact_id).document()

    async def get_round(request: web.Request) -> web.Response:
        record = await asyncio.to_thread(read_round, credential_of(request))
        return web.json_response(record, headers={"Cache-Control": "no-store"})

    async def get_state(request: web.Request) -> web.Response:
        credential = credential_of(request)
        namespace = namespace_of(request, credential, writes=False)
        body = await asyncio.to_thread(read_state, credential, namespace, request.match_info.get("key"))
        return web.json_response(body, headers={"Cache-Control": "no-store"})

    async def put_state(request: web.Request) -> web.Response:
        credential = credential_of(request)
        namespace = namespace_of(request, credential, writes=True)
        body = await read_object(request)
        if set(body) != {"value"}:
            raise ValueError("the body is an object with the one key value")
        key = request.match_info["key"]
        await asyncio.to_thread(write_state, credential, namespace, key, body["value"])
        return web.json_response({"key": key, "value": body["value"]})

    async def delete_state(request: web.Request) -> web.Response:
        credential = credential_of(request)
        namespace = namespace_of(request, credential, writes=True)
        key = request.match_info["key"]
        await asyncio.to_thread(write_state, credential, namespace, key, None)
        return web.json_response({"key": key, "value": None})

    async def post_propose(request: web.Request) -> web.Response:
        credential = credential_of(request)
        body = await read_object(request)
        if set(body) != {"artifact_id"}:
            raise ValueError("the body is an object with the one key artifact_id")
        artifact_id = require_text(body["artifact_id"], "artifact_id")
        record = await asyncio.to_thread(propose, credential, artifact_id)
        return web.json_response(record)

    add_public_route(app, "recipe_rounds.get_round", get_round)
    add_public_route(app, "recipe_rounds.get_state_keys", get_state)
    add_public_route(app, "recipe_rounds.get_state", get_state)
    add_public_route(app, "recipe_rounds.put_state", put_state)
    add_public_route(app, "recipe_rounds.delete_state", delete_state)
    add_public_route(app, "recipe_rounds.post_propose", post_propose)
