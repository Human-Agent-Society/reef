"""``reef.execution.sandbox.agentenv.attempts``: the sandbox handoff of the sandboxes that Reef's AgentENV create calls
make, on a local stand-in for the AgentENV API."""

from __future__ import annotations

import asyncio
import time

import pytest
from tests.support.agentenv import API_KEY, FakeAgentEnvApi, serving

from reef.core.values import JsonValue
from reef.execution.sandbox.agentenv.attempts import (
    AgentEnvHandoff,
    AgentEnvSandboxes,
    SandboxAttempt,
    attempt_scope,
    track_create,
)
from reef.execution.sandbox.agentenv.build import AgentEnvTemplates
from reef.execution.sandbox.agentenv.images import create_sandbox
from reef.execution.sandbox.handoff import HandoffRecordError

#: The API URL of a deployment that no test serves.
URL = "http://agentenv.test"


@pytest.mark.unit
def test_an_attempt_keeps_only_its_own_sandboxes_and_a_next_owner_stops_them_on_its_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("reef.execution.sandbox.agentenv.attempts.CHECK_SECONDS", 0.01)
    api = FakeAgentEnvApi(template_answers=[(201, {"sandboxID": f"sandbox-{n}"}) for n in (1, 2, 3)])
    api.sandbox_reads = {"sandbox-2": "replace"}

    async def run() -> tuple[str, JsonValue, bool]:
        async with serving(api) as templates:

            async def create() -> None:
                await create_sandbox(templates, "/sandboxes", {"templateID": "task"}, time.monotonic() + 30)

            # A sandbox outside each attempt, such as an interactive session, joins none.
            await create()
            with AgentEnvHandoff().attempt(0) as sandboxes:
                await create()
                await asyncio.wait_for(sandboxes.move_requested(), 5)
            # After a moved attempt, each create asks for a worker of the current release.
            with AgentEnvHandoff().attempt(1):
                await create()
            record = sandboxes.record()
            # The next owner, as in another process, has the record and the deployment of its own process.
            monkeypatch.setenv("E2B_API_URL", templates.api_url)
            monkeypatch.setenv("E2B_API_KEY", API_KEY)
            return templates.api_url, record, await AgentEnvHandoff().recover(record).stop()

    url, record, gone = asyncio.run(run())
    assert record == {"endpoint": url, "sandboxes": ["sandbox-2"]} and gone
    assert (api.workers, api.deleted) == ([None, None, "current"], ["sandbox-2"])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("record", "process_url"),
    [
        # No record of AgentENV sandboxes, or one with an ID that cannot name a sandbox.
        ({"service": "other", "sandboxes": ["sandbox-1"]}, URL),
        ({"endpoint": URL, "sandboxes": []}, URL),
        ({"endpoint": URL, "sandboxes": ["../templates"]}, URL),
        # The sandboxes of another deployment, or a process that names none: the API key goes to no address.
        ({"endpoint": "http://elsewhere.test", "sandboxes": ["sandbox-1"]}, URL),
        ({"endpoint": URL, "sandboxes": ["sandbox-1"]}, None),
    ],
)
def test_a_next_owner_refuses_a_record_that_it_cannot_stop_on_its_own_deployment(
    monkeypatch: pytest.MonkeyPatch, record: JsonValue, process_url: str | None
) -> None:
    monkeypatch.setenv("E2B_API_KEY", API_KEY)
    if process_url is None:
        monkeypatch.delenv("E2B_API_URL", raising=False)
    else:
        monkeypatch.setenv("E2B_API_URL", process_url)
    with pytest.raises(HandoffRecordError):
        AgentEnvHandoff().recover(record)


@pytest.mark.unit
def test_a_create_in_flight_with_an_unknown_outcome_or_on_another_deployment_keeps_the_attempt_where_it_is() -> None:
    async def exercise() -> None:
        api = FakeAgentEnvApi()
        api.sandbox_reads = {"running": "replace"}
        async with serving(api) as templates:
            attempt = SandboxAttempt(templates=templates, sandbox_ids={"running"})
            sandboxes = AgentEnvSandboxes(attempt)
            arrived, release = asyncio.Event(), asyncio.Event()

            async def lost_reply() -> str:
                arrived.set()
                await release.wait()
                raise TimeoutError

            with attempt_scope(attempt):
                create = asyncio.create_task(track_create(templates, lost_reply(), lambda error: False))
                await arrived.wait()
                assert not await sandboxes.requested() and sandboxes.record() is None
                release.set()
                with pytest.raises(TimeoutError):
                    await create
                assert not await sandboxes.requested() and sandboxes.record() is None

            # A record names one deployment, so a sandbox on a second one pins the attempt too.
            other = SandboxAttempt(templates=templates, sandbox_ids={"running"})

            async def made() -> str:
                return "elsewhere-1"

            with attempt_scope(other):
                await track_create(AgentEnvTemplates(URL, API_KEY), made(), lambda error: False)
            assert other.pinned and other.sandbox_ids == {"running"} and AgentEnvSandboxes(other).record() is None

    asyncio.run(exercise())


@pytest.mark.unit
def test_the_sandboxes_read_the_replacement_and_count_only_a_stop_that_agentenv_shows() -> None:
    api = FakeAgentEnvApi()
    api.sandbox_reads = {"kept": "", "moved": "replace"}

    async def run() -> list[object]:
        async with serving(api) as templates:
            attempt = SandboxAttempt(templates=templates, sandbox_ids={"gone", "kept"})
            sandboxes = AgentEnvSandboxes(attempt)
            # "gone" answers 404 and leaves the attempt; "kept" runs on a worker that stays.
            outcomes: list[object] = [await sandboxes.requested(), set(attempt.sandbox_ids)]
            attempt.sandbox_ids.add("moved")
            outcomes.append(await sandboxes.requested())
            # A refused delete and a lost answer leave the outcome unknown; 204 and 404 show the sandboxes gone.
            api.delete_answers = [503, "drop"]
            outcomes += [await sandboxes.stop(), set(attempt.sandbox_ids)]
            api.delete_answers = [204, 404]
            outcomes += [await sandboxes.stop(), set(attempt.sandbox_ids)]
            return outcomes

    assert asyncio.run(run()) == [False, {"kept"}, True, False, {"kept", "moved"}, True, set()]
    assert api.deleted[0] == "kept" and api.deleted[-2:] == ["kept", "moved"]
    assert set(api.deleted[1:-2]) == {"moved"}
