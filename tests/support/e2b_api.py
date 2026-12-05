"""A local stand-in for hosted E2B's API that the E2B SDK calls to create a sandbox, with E2B's idempotency keys: the
create of a sandbox (``POST /v2/sandboxes``), the list of sandboxes by metadata, and the connect to a sandbox."""

from __future__ import annotations

import contextlib
import urllib.parse
from collections.abc import AsyncIterator, Sequence
from typing import Literal

from aiohttp import web
from aiohttp.test_utils import TestServer

#: What the stand-in does when it runs a create call:
#: - ``create`` makes a sandbox and answers 201;
#: - ``lost-reply`` makes a sandbox, keeps its 201 for the key, and answers 502, as a gateway that lost the reply;
#: - ``dropped-reply`` makes a sandbox, keeps its 201 for the key, and closes the connection without an answer;
#: - ``capacity`` keeps a 503 refusal for want of capacity for the key, and answers it;
#: - ``unknown`` makes a sandbox, keeps no outcome for the key, and answers 502;
#: - ``unknown-nothing`` makes no sandbox, keeps no outcome for the key, and answers 502;
#: - ``in-progress`` makes a sandbox and answers 504 with an HTML page, as a gateway that timed out; the call still
#:   runs for the next ``in_progress_calls`` calls with the key, which get 409 ``idempotency_in_progress``, and then
#:   keeps its 201 for the key.
CreateRun = Literal["create", "lost-reply", "dropped-reply", "capacity", "unknown", "unknown-nothing", "in-progress"]
#: The API key that the stand-in accepts.
API_KEY = "e2b_key"


class FakeE2BApi:
    """The E2B API of one test, with E2B's idempotency rules for ``POST /v2/sandboxes``.

    Values: ``runs`` holds what the stand-in does for each create call that it runs, in order. It runs a call whose
    ``Idempotency-Key`` it has not seen, and a call without a key. A call with a seen key is not run: the stand-in
    answers the kept answer of the key, or 422 ``idempotency_outcome_unknown`` for a key without an outcome.
    ``keys`` holds the ``Idempotency-Key`` header of each create call (None without one), in order, and
    ``sandboxes`` maps the ID of each sandbox that the stand-in made to its metadata. ``listed`` holds the metadata
    filter of each list call. ``kept`` maps each seen key to its kept answer, ``(status, body)``, or to None for a
    key without an outcome. ``running`` maps the key of each call that still runs to the number of calls with the key
    that still get 409. Each request must carry ``API_KEY``.
    """

    def __init__(self, runs: Sequence[CreateRun], in_progress_calls: int = 0) -> None:
        self.runs = list(runs)
        self.in_progress_calls = in_progress_calls
        self.running: dict[str, int] = {}
        self.keys: list[str | None] = []
        self.sandboxes: dict[str, dict[str, str]] = {}
        self.listed: list[dict[str, str]] = []
        self.kept: dict[str, tuple[int, dict[str, object]] | None] = {}

    def sandbox_body(self, sandbox_id: str) -> dict[str, object]:
        return {"sandboxID": sandbox_id, "templateID": "template-1", "clientID": "client-1", "envdVersion": "0.2.0"}

    def app(self) -> web.Application:
        async def create(request: web.Request) -> web.StreamResponse:
            assert request.headers["X-API-Key"] == API_KEY
            body = await request.json()
            key = request.headers.get("Idempotency-Key")
            self.keys.append(key)
            if key is not None and self.running.get(key, 0) > 0:
                self.running[key] -= 1
                in_progress = {"code": 409, "message": "in progress", "error_code": "idempotency_in_progress"}
                return web.json_response(in_progress, status=409, headers={"Should-Retry": "true"})
            if key is not None and key in self.kept:
                kept = self.kept[key]
                if kept is None:
                    outcome_unknown = {
                        "code": 422,
                        "message": "outcome unknown",
                        "error_code": "idempotency_outcome_unknown",
                    }
                    return web.json_response(outcome_unknown, status=422, headers={"Should-Retry": "false"})
                return web.json_response(kept[1], status=kept[0], headers={"Should-Retry": "false"})
            run = self.runs.pop(0)
            answer: tuple[int, dict[str, object]] | None
            if run == "capacity":
                answer = (503, {"code": 503, "message": "no nodes available"})
            elif run == "unknown-nothing":
                answer = None
            else:
                sandbox_id = f"sandbox-{len(self.sandboxes) + 1}"
                self.sandboxes[sandbox_id] = dict(body["metadata"])
                answer = None if run == "unknown" else (201, self.sandbox_body(sandbox_id))
            if key is not None:
                self.kept[key] = answer
            if run == "in-progress":
                assert key is not None
                self.running[key] = self.in_progress_calls
                return web.Response(status=504, text="<html>504 Gateway Time-out</html>", content_type="text/html")
            if run in ("lost-reply", "unknown", "unknown-nothing"):
                return web.Response(status=502, text="<html>502 Bad Gateway</html>", content_type="text/html")
            if run == "dropped-reply":
                assert request.transport is not None
                request.transport.close()
                return web.Response(status=201)
            assert answer is not None
            return web.json_response(answer[1], status=answer[0], headers={"Should-Retry": "false"})

        async def listing(request: web.Request) -> web.Response:
            assert request.headers["X-API-Key"] == API_KEY
            wanted = dict(urllib.parse.parse_qsl(request.query.get("metadata", "")))
            self.listed.append(wanted)
            return web.json_response(
                [
                    {
                        **self.sandbox_body(sandbox_id),
                        "metadata": metadata,
                        "startedAt": "2026-01-01T00:00:00Z",
                        "endAt": "2026-01-01T01:00:00Z",
                        "expiresAt": "2026-01-01T01:00:00Z",
                        "cpuCount": 2,
                        "memoryMB": 512,
                        "diskSizeMB": 1024,
                        "state": "running",
                        "pausedRetentionSeconds": None,
                    }
                    for sandbox_id, metadata in self.sandboxes.items()
                    if wanted.items() <= metadata.items()
                ]
            )

        async def connect(request: web.Request) -> web.Response:
            assert request.headers["X-API-Key"] == API_KEY
            sandbox_id = request.match_info["sandbox"]
            if sandbox_id not in self.sandboxes:
                return web.json_response({"code": 404, "message": "not found"}, status=404)
            return web.json_response(self.sandbox_body(sandbox_id), status=200)

        app = web.Application()
        app.router.add_post("/v2/sandboxes", create)
        app.router.add_get("/v2/sandboxes", listing)
        app.router.add_post("/v2/sandboxes/{sandbox}/connect", connect)
        return app


@contextlib.asynccontextmanager
async def serving(api: FakeE2BApi) -> AsyncIterator[str]:
    """Serve ``api`` on a free local port for the time of the block, and yield its URL."""
    server = TestServer(api.app())
    await server.start_server()
    try:
        yield str(server.make_url("")).rstrip("/")
    finally:
        await server.close()


__all__ = ["API_KEY", "CreateRun", "FakeE2BApi", "serving"]
