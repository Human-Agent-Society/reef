"""``reef.execution.sandbox.agentenv.images``: AgentENV's answers about the snapshot of a template, its create call
(``create_sandbox``), and the native start of a sandbox from a prepared image, on a local stand-in for the AgentENV
API."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import aiohttp
import pytest
from tests.support.agentenv import CAPACITY_REFUSAL, ColdAnswer, DeploymentAttempt, FakeAgentEnvApi, serving

from reef.execution.sandbox.agentenv.attempts import SandboxAttempt, attempt_scope
from reef.execution.sandbox.agentenv.build import AgentEnvTemplates
from reef.execution.sandbox.agentenv.images import ColdSandbox, SandboxCreateError, is_missing_snapshot
from reef.execution.sandbox.process import SandboxCapacityError, SandboxRequestError

#: A synthetic image of a task's environment, by digest.
IMAGE = "registry.example:5000/tasks/add@sha256:" + "a" * 64


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "message", "missing"),
    [
        (400, "400: template checked-0 not found", True),
        (400, "400: worker error: template checked-0 not found", True),
        (500, "500: worker error: snapshot 'checked-0' is not ready", True),
        # Another template, a longer ID, or the same text with another status is not this template's answer.
        (400, "400: template checked-1 not found", False),
        (400, "400: template checked-0-copy not found", False),
        (400, "400: subtemplate checked-0 not found", False),
        (500, "500: template checked-0 not found", False),
        (400, "400: snapshot 'checked-0' is not ready", False),
        (404, "404: template checked-0 not found", False),
        (503, "503: no nodes available", False),
        (400, "400: cpuCount must be at most 16", False),
    ],
)
def test_only_agentenvs_answers_of_a_missing_snapshot_of_the_template_count(
    status: int, message: str, missing: bool
) -> None:
    assert is_missing_snapshot(status, message, "checked-0") is missing


def cold_sandbox(**changes: object) -> ColdSandbox:
    """The cold start of ``IMAGE`` for a trial of an allowlisted task with 2 CPUs and 4096 MB, with ``changes``."""
    fields: dict[str, object] = {
        "image": IMAGE,
        "timeout_seconds": 4920,
        "allow_internet_access": True,
        "network": {"allow_out": ["pypi.org"], "deny_out": ["0.0.0.0/0"]},
        "metadata": {"environment_name": "add", "session_id": "t__env"},
        "env_vars": {"TASK_SETTING": "from-the-task"},
        "cpu_count": 2,
        "memory_mb": 4096,
    }
    return ColdSandbox(**{**fields, **changes})


def cold_start(api: FakeAgentEnvApi, wait_seconds: float = 30.0) -> str:
    """``cold_sandbox().create`` on ``api``, served on a free local port, with a deadline ``wait_seconds`` after the
    call on the module's clock."""

    async def run() -> str:
        async with serving(api) as templates:
            return await cold_sandbox().create(templates, wait_seconds)

    return asyncio.run(run())


@pytest.mark.unit
def test_a_cold_start_sends_the_values_of_the_template_start_and_returns_the_sandbox() -> None:
    api = FakeAgentEnvApi([(201, {"sandboxID": "sandbox-7", "templateID": "cold"})])
    assert cold_start(api) == "sandbox-7"
    assert api.cold_bodies == [
        {
            "image": IMAGE,
            "timeout": 4920,
            # Deleted at the end of its lifetime, as a template's sandbox of a trial is.
            "autoPause": False,
            "secure": True,
            "allowInternetAccess": True,
            "network": {"allowOut": ["pypi.org"], "denyOut": ["0.0.0.0/0"]},
            "metadata": {"environment_name": "add", "session_id": "t__env"},
            "envVars": {"TASK_SETTING": "from-the-task"},
            "cpuCount": 2,
            "memoryMB": 4096,
        }
    ]
    # No internet at creation, and AgentENV's default resources, are sent as they are.
    plain = cold_sandbox(allow_internet_access=False, network=None, cpu_count=None, memory_mb=None).body()
    assert plain["allowInternetAccess"] is False
    assert not {"network", "cpuCount", "memoryMB"} & set(plain)


@pytest.mark.unit
def test_a_create_call_joins_its_open_attempt_and_sends_only_the_headers_of_that_attempt() -> None:
    api = FakeAgentEnvApi([(201, {"sandboxID": f"sandbox-{n}"}) for n in (1, 2, 3, 4)])
    plain = SandboxAttempt()
    east = DeploymentAttempt(headers={"X-Placement": "east"})
    west = DeploymentAttempt(headers={"X-Placement": "west"})

    async def create(templates: AgentEnvTemplates, attempt: SandboxAttempt | None) -> None:
        with attempt_scope(attempt):
            await cold_sandbox().create(templates, 30.0)

    async def run() -> None:
        async with serving(api) as templates:
            await create(templates, None)
            await create(templates, plain)
            await asyncio.gather(create(templates, east), create(templates, west))

    asyncio.run(run())
    # Concurrent attempts must send only their own headers.
    first, second, *together = api.extra_headers
    assert first == second == {}
    assert sorted(together, key=str) == [{"X-Placement": "east"}, {"X-Placement": "west"}]
    assert plain.sandbox_ids == {"sandbox-2"}
    assert len(east.sandbox_ids) == len(west.sandbox_ids) == 1 and east.sandbox_ids != west.sandbox_ids


@pytest.mark.unit
@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": "other"},
        {"x-api-key": "other"},
        {"Prefer": "wait=0"},
        {"Authorization": "Bearer other"},
        {"X-Placement": "east\r\nX-API-Key: other"},
        {"X-Placement\r\nX-API-Key": "other"},
        # The Kelvin sign folds to "k" but is not a header character.
        {"X-" + chr(0x212A) + "ind": "other"},
    ],
    ids=[
        "api-key",
        "api-key-lowercase",
        "prefer",
        "authorization",
        "line-break-in-value",
        "line-break-in-name",
        "non-ascii-name",
    ],
)
def test_a_create_call_sends_nothing_for_a_header_that_the_attempt_cannot_add(headers: dict[str, str]) -> None:
    api = FakeAgentEnvApi()
    attempt = DeploymentAttempt(headers=headers)

    async def run() -> None:
        async with serving(api) as templates:
            with attempt_scope(attempt), pytest.raises(ValueError, match="cannot add the header"):
                await cold_sandbox().create(templates, 30.0)

    asyncio.run(run())
    # Nothing reached AgentENV, so the attempt stays unpinned.
    assert api.cold_bodies == [] and not attempt.pinned and attempt.creating == 0


@pytest.mark.unit
def test_a_cold_start_refuses_a_network_option_that_it_cannot_send() -> None:
    with pytest.raises(ValueError, match="cannot apply the network options block_dns"):
        cold_sandbox(network={"deny_out": ["0.0.0.0/0"], "block_dns": True})


@pytest.mark.unit
@pytest.mark.parametrize(("seconds_left", "wait"), [(30.0, "wait=20"), (5.5, "wait=0")])
def test_a_create_call_stays_open_and_asks_agentenv_to_hold_it_until_shortly_before_its_deadline(
    monkeypatch: pytest.MonkeyPatch, seconds_left: float, wait: str
) -> None:
    from reef.execution.sandbox.agentenv import images as agentenv_images

    # A stopped clock: the call has ``seconds_left`` until its deadline. AgentENV answers after one second.
    monkeypatch.setattr(agentenv_images, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    api = FakeAgentEnvApi(["slow"])
    assert cold_start(api, wait_seconds=seconds_left) == "late"
    # RFC 7240: the hold ends ANSWER_MARGIN_SECONDS before the deadline, so AgentENV's refusal arrives in time.
    assert (api.waits, len(api.cold_bodies)) == ([wait], 1)


@pytest.mark.unit
def test_a_create_call_is_not_sent_after_its_deadline() -> None:
    api = FakeAgentEnvApi()
    with pytest.raises(TimeoutError, match="before it was sent"):
        cold_start(api, wait_seconds=-1.0)
    assert api.cold_bodies == []


@pytest.mark.unit
def test_a_cold_start_does_not_resend_after_payload_error_on_201() -> None:
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from reef.execution.sandbox.agentenv.build import AgentEnvTemplates

    requests = 0

    async def truncated_201(request: web.Request) -> web.StreamResponse:
        nonlocal requests
        requests += 1
        response = web.StreamResponse(status=201, headers={"Content-Length": "100"})
        await response.prepare(request)
        await response.write(b'{"sandboxID": "s')
        assert request.transport is not None
        request.transport.close()
        return response

    async def run() -> None:
        app = web.Application()
        app.router.add_post("/sandboxes-cold", truncated_201)
        server = TestServer(app)
        await server.start_server()
        try:
            templates = AgentEnvTemplates(str(server.make_url("")).rstrip("/"), "key")
            with pytest.raises(SandboxCreateError, match="lost its answer") as failed:
                await cold_sandbox().create(templates, 30.0)
            assert failed.value.status is None
        finally:
            await server.close()

    asyncio.run(run())
    assert requests == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("answer", "raised", "match"),
    [
        # Refusals that prove that AgentENV made no sandbox: a rate limit, and a capacity refusal with its
        # ``error_code``.
        ((429, {"message": "too many requests"}), SandboxCapacityError, "HTTP 429"),
        (CAPACITY_REFUSAL, SandboxCapacityError, "HTTP 503"),
        ((400, {"message": "cpuCount must be at most 16"}), SandboxRequestError, "at most 16"),
        # Any other 503 proves nothing: a proxy can answer it after AgentENV began to make the sandbox.
        ((503, "<html>503 Service Temporarily Unavailable</html>"), SandboxCreateError, "HTTP 503"),
        ((503, {"message": "upstream connect error or disconnect/reset before headers"}), SandboxCreateError, "503"),
        ((503, {"message": "no nodes available", "error_code": "upstream_reset"}), SandboxCreateError, "503"),
        ((503, {"code": 503, "message": "no nodes available"}), SandboxCreateError, "503"),
        # A gateway or proxy stopped waiting, or the connection dropped: AgentENV can still start the sandbox, so the
        # caller sends the request once and raises SandboxCreateError instead of leaking another sandbox or deferring
        # forever.
        ((502, "<html>502 Bad Gateway</html>"), SandboxCreateError, "HTTP 502"),
        ((504, "<html>Gateway Time-out</html>"), SandboxCreateError, "HTTP 504"),
        ((500, "<html>Internal Server Error</html>"), SandboxCreateError, "HTTP 500"),
        ("slow", SandboxCreateError, "in time"),
        ("drop", SandboxCreateError, "lost its answer"),
        ((201, {"templateID": "cold"}), SandboxCreateError, "named no sandbox ID"),
        # A redirect is not followed: the create is not sent again, and the API key goes to no other address.
        ("redirect", SandboxCreateError, "HTTP 307"),
        # A credential or service error keeps its meaning.
        ((401, {"message": "invalid API key"}), SandboxCreateError, "HTTP 401"),
        ((403, {"message": "image not allowed"}), SandboxCreateError, "HTTP 403"),
        ((500, {"message": "image pull failed"}), SandboxCreateError, "image pull failed"),
    ],
    ids=[
        "rate",
        "capacity",
        "bad-request",
        "proxy-503",
        "other-503",
        "other-503-code",
        "503-without-code",
        "bad-gateway",
        "gateway",
        "proxy-500",
        "slow",
        "dropped",
        "no-id",
        "redirect",
        "unauthorized",
        "forbidden",
        "service",
    ],
)
def test_a_create_call_raises_by_its_answer_and_is_sent_once(
    answer: ColdAnswer, raised: type[Exception], match: str
) -> None:
    api = FakeAgentEnvApi([answer])
    with pytest.raises(raised, match=match) as failed:
        cold_start(api, wait_seconds=0.2 if answer == "slow" else 30.0)
    assert (len(api.cold_bodies), api.followed) == (1, [])
    if isinstance(failed.value, SandboxCreateError):
        # The status of the answer, or None when no answer was read.
        assert failed.value.status == (answer[0] if isinstance(answer, tuple) else {"redirect": 307}.get(answer))


@pytest.mark.unit
def test_only_a_ready_template_is_ready() -> None:
    statuses: dict[str, str | int] = {"ready-1": "ready", "building-1": "building", "failed-1": "error"}
    api = FakeAgentEnvApi(statuses={**statuses, "denied-1": 403, "moved-1": "redirect", "slow-1": "slow"})

    async def read(*templates: str, wait_seconds: float = 30.0) -> list[bool]:
        async with serving(api) as deployment:
            return [await deployment.is_ready(template, wait_seconds) for template in templates]

    assert asyncio.run(read(*statuses, "gone-1")) == [True, False, False, False]
    # A refused read, and a redirect, which the read does not follow with the API key, raise.
    with pytest.raises(aiohttp.ClientResponseError, match="403"):
        asyncio.run(read("denied-1"))
    with pytest.raises(aiohttp.ClientResponseError, match="redirected"):
        asyncio.run(read("moved-1"))
    assert api.followed == []
    # A read that gets no answer in its time ends.
    with pytest.raises(TimeoutError):
        asyncio.run(read("slow-1", wait_seconds=0.2))
