"""A local stand-in for the AgentENV API that a trial on AgentENV calls: the status of a template, the create of a
sandbox from a template or from an image (cold), the read and the deletion of a sandbox."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Mapping, Sequence

from aiohttp import web
from aiohttp.test_utils import TestServer

from reef.execution.sandbox.agentenv.build import AgentEnvTemplates

#: The answer of the stand-in to one create call: ``(status, body)``, with a JSON body for a mapping and an HTML page
#: for a string; ``"drop"``, which closes the connection before any answer; ``"slow"``, which answers 201 after one
#: second; or ``"redirect"``, which answers 307 to the stand-in's ``/elsewhere``.
ColdAnswer = tuple[int, Mapping[str, object] | str] | str
#: The API key that the stand-in accepts.
API_KEY = "key"
#: The answer of E2B's create call for a new sandbox, with the fields that the E2B SDK reads.
TEMPLATE_SANDBOX = {
    "sandboxID": "sandbox-1",
    "templateID": "template-1",
    "clientID": "client-1",
    "envdVersion": "0.2.0",
    "envdAccessToken": "token-1",
}
#: AgentENV's refusal of a create call when no worker can place the sandbox, which ends with a newline.
CAPACITY_REFUSAL = (503, '{"code":503,"message":"no nodes available","error_code":"sandbox_capacity_unavailable"}\n')


class FakeAgentEnvApi:
    """The AgentENV API of one test.

    Values: ``cold_answers`` holds the answers to the cold starts (``POST /sandboxes-cold``), and ``template_answers``
    the answers to the creates from a template (``POST /sandboxes``), in order; the last one repeats. ``statuses`` maps
    a template ID to the status of its build; to an HTTP status that its read answers; to ``"slow"``, which answers
    ``ready`` after one second; or to ``"redirect"``, which answers 307 to ``/elsewhere``. A template that it lacks
    answers 404. ``cold_bodies`` and ``template_bodies`` keep the JSON body of each create, ``waits`` the ``Prefer``
    header of each create of both kinds (None without one), ``workers`` its ``X-Agentenv-Workers`` header, ``deleted``
    the ID of each deleted sandbox, and ``followed`` the method of each request to ``/elsewhere``, in order. Each
    request to the API must carry ``API_KEY``.

    ``sandbox_reads`` maps a sandbox ID to the answer of its read (``GET /sandboxes/<id>``): 200 with the value of
    ``X-Agentenv-Node-Drain``, or no header for "". Another ID answers 404. ``delete_answers`` holds the statuses of the
    deletes in order, or ``"drop"``, which closes the connection; the last one repeats.
    """

    def __init__(
        self,
        cold_answers: Sequence[ColdAnswer] = ((201, {"sandboxID": "sandbox-1"}),),
        statuses: Mapping[str, str | int] | None = None,
        template_answers: Sequence[ColdAnswer] = ((201, TEMPLATE_SANDBOX),),
    ) -> None:
        self.cold_answers = list(cold_answers)
        self.template_answers = list(template_answers)
        self.statuses = dict(statuses or {})
        self.cold_bodies: list[dict[str, object]] = []
        self.template_bodies: list[dict[str, object]] = []
        self.waits: list[str | None] = []
        self.workers: list[str | None] = []
        self.deleted: list[str] = []
        self.followed: list[str] = []
        self.sandbox_reads: dict[str, str] = {}
        self.delete_answers: list[int | str] = [204]

    def app(self) -> web.Application:
        async def answer(
            request: web.Request, answers: list[ColdAnswer], bodies: list[dict[str, object]]
        ) -> web.StreamResponse:
            assert request.headers["X-API-Key"] == API_KEY
            bodies.append(await request.json())
            self.waits.append(request.headers.get("Prefer"))
            self.workers.append(request.headers.get("X-Agentenv-Workers"))
            reply = answers.pop(0) if len(answers) > 1 else answers[0]
            if reply == "drop":
                assert request.transport is not None
                request.transport.close()
                return web.Response(status=201)
            if reply == "slow":
                await asyncio.sleep(1)
                return web.json_response({**TEMPLATE_SANDBOX, "sandboxID": "late"}, status=201)
            if reply == "redirect":
                return web.Response(status=307, headers={"Location": "/elsewhere"})
            status, body = reply
            if isinstance(body, str):
                return web.Response(status=status, text=body, content_type="text/html")
            return web.json_response(dict(body), status=status)

        async def cold(request: web.Request) -> web.StreamResponse:
            return await answer(request, self.cold_answers, self.cold_bodies)

        async def template(request: web.Request) -> web.StreamResponse:
            return await answer(request, self.template_answers, self.template_bodies)

        async def status(request: web.Request) -> web.Response:
            assert request.headers["X-API-Key"] == API_KEY
            template = request.match_info["template"]
            assert request.match_info["build"] == template
            answer = self.statuses.get(template)
            if answer is None:
                return web.json_response({"message": "template not found"}, status=404)
            if answer == "invalid-json":
                return web.Response(body=b"{", content_type="application/json")
            if answer == "missing-status":
                return web.json_response({})
            if answer == "redirect":
                return web.Response(status=307, headers={"Location": "/elsewhere"})
            if answer == "slow":
                await asyncio.sleep(1)
                answer = "ready"
            if isinstance(answer, int):
                return web.json_response({"message": "refused"}, status=answer)
            return web.json_response({"templateID": template, "buildID": template, "status": answer})

        async def read(request: web.Request) -> web.Response:
            assert request.headers["X-API-Key"] == API_KEY
            sandbox = request.match_info["sandbox"]
            drain = self.sandbox_reads.get(sandbox)
            if drain is None:
                return web.json_response({"code": 404, "message": f"sandbox {sandbox} not found"}, status=404)
            headers = {"X-Agentenv-Node-Drain": drain} if drain else {}
            return web.json_response({"sandboxID": sandbox}, headers=headers)

        async def delete(request: web.Request) -> web.Response:
            assert request.headers["X-API-Key"] == API_KEY
            self.deleted.append(request.match_info["sandbox"])
            reply = self.delete_answers.pop(0) if len(self.delete_answers) > 1 else self.delete_answers[0]
            if reply == "drop":
                assert request.transport is not None
                request.transport.close()
            if reply == 404:
                return web.json_response({"code": 404, "error_code": "sandbox_absent"}, status=404)
            return web.Response(status=204 if reply == "drop" else int(reply))

        async def elsewhere(request: web.Request) -> web.Response:
            self.followed.append(request.method)
            return web.json_response({"sandboxID": "elsewhere", "status": "ready"}, status=201)

        app = web.Application()
        app.router.add_post("/sandboxes-cold", cold)
        app.router.add_post("/sandboxes", template)
        app.router.add_post("/v2/sandboxes", template)
        app.router.add_get("/templates/{template}/builds/{build}/status", status)
        app.router.add_get("/sandboxes/{sandbox}", read)
        app.router.add_delete("/sandboxes/{sandbox}", delete)
        app.router.add_route("*", "/elsewhere", elsewhere)
        return app


@contextlib.asynccontextmanager
async def serving(api: FakeAgentEnvApi) -> AsyncIterator[AgentEnvTemplates]:
    """Serve ``api`` on a free local port for the time of the block, and yield the deployment that reaches it."""
    server = TestServer(api.app())
    await server.start_server()
    try:
        yield AgentEnvTemplates(str(server.make_url("")).rstrip("/"), API_KEY)
    finally:
        await server.close()


__all__ = [
    "API_KEY",
    "CAPACITY_REFUSAL",
    "TEMPLATE_SANDBOX",
    "ColdAnswer",
    "FakeAgentEnvApi",
    "serving",
]
