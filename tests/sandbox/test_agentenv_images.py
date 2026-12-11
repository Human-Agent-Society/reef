"""``reef.execution.sandbox.agentenv.images``: AgentENV's answers about the snapshot of a template, its create call
(``create_sandbox``), and the native start of a sandbox from a prepared image, on a local stand-in for the AgentENV
API."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import aiohttp
import pytest
from tests.support.agentenv import CAPACITY_REFUSAL, ColdAnswer, FakeAgentEnvApi, serving

from reef.execution.sandbox.agentenv.attempts import SandboxAttempt, SandboxRestart, attempt_scope, track_create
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
def test_a_create_call_joins_its_restartable_attempt_and_asks_for_current_workers_after_a_move() -> None:
    api = FakeAgentEnvApi([(201, {"sandboxID": f"sandbox-{n}"}) for n in (1, 2, 3)])
    first, moved = SandboxAttempt(), SandboxAttempt(current_workers_only=True)

    async def run() -> None:
        async with serving(api) as templates:
            await cold_sandbox().create(templates, 30.0)
            with attempt_scope(first):
                await cold_sandbox().create(templates, 30.0)
            with attempt_scope(moved):
                await cold_sandbox().create(templates, 30.0)

    asyncio.run(run())
    # Only an attempt after a moved one asks for a worker of the current release.
    assert api.workers == [None, None, "current"]
    assert (first.sandbox_ids, moved.sandbox_ids) == ({"sandbox-2"}, {"sandbox-3"})


@pytest.mark.unit
def test_inflight_or_ambiguous_create_prevents_an_automatic_move() -> None:
    async def exercise() -> None:
        attempt = SandboxAttempt(sandbox_ids={"running"})
        source = FakeAgentEnvApi()
        source.sandbox_reads = {"running": "replace"}
        async with serving(source) as templates:
            restart = SandboxRestart(templates, attempt)
            arrived, release = asyncio.Event(), asyncio.Event()

            async def lost_reply() -> str:
                arrived.set()
                await release.wait()
                raise TimeoutError

            with attempt_scope(attempt):
                create = asyncio.create_task(track_create(lost_reply(), lambda error: False))
                await arrived.wait()
                assert not await restart.requested()
                release.set()
                with pytest.raises(TimeoutError):
                    await create
                assert not await restart.requested()

    asyncio.run(exercise())


@pytest.mark.unit
def test_a_sandbox_restart_reads_the_replacement_and_counts_only_a_stop_that_agentenv_shows() -> None:
    api = FakeAgentEnvApi()
    api.sandbox_reads = {"kept": "", "moved": "replace"}
    attempt = SandboxAttempt(sandbox_ids={"gone", "kept"})

    async def run() -> list[object]:
        async with serving(api) as templates:
            restart = SandboxRestart(templates, attempt)
            # "gone" answers 404 and leaves the attempt; "kept" runs on a worker that stays.
            outcomes: list[object] = [await restart.requested(), set(attempt.sandbox_ids)]
            attempt.hold("moved")
            outcomes.append(await restart.requested())
            # A refused delete and a lost answer leave the outcome unknown; 204 and 404 show the sandboxes gone.
            api.delete_answers = [503, "drop"]
            outcomes += [await restart.stop(), set(attempt.sandbox_ids)]
            api.delete_answers = [204, 404]
            outcomes += [await restart.stop(), set(attempt.sandbox_ids)]
            return outcomes

    assert asyncio.run(run()) == [False, {"kept"}, True, False, {"kept", "moved"}, True, set()]
    assert api.deleted[0] == "kept" and api.deleted[-2:] == ["kept", "moved"]
    assert set(api.deleted[1:-2]) == {"moved"}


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
