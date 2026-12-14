"""``reef.execution.sandbox.agentenv.attempts``: the sandboxes that Reef's AgentENV create calls make in an open
attempt."""

from __future__ import annotations

import asyncio

import pytest

from reef.execution.sandbox.agentenv.attempts import SandboxAttempt, attempt_scope, track_create
from reef.execution.sandbox.agentenv.build import AgentEnvTemplates

#: Two deployments that no test serves.
TEMPLATES = AgentEnvTemplates("http://agentenv.test", "key")
OTHER_TEMPLATES = AgentEnvTemplates("http://elsewhere.test", "key")


async def made(sandbox_id: str) -> str:
    return sandbox_id


async def failed(error: Exception) -> str:
    raise error


def refused(error: BaseException) -> bool:
    return isinstance(error, LookupError)


@pytest.mark.unit
def test_an_attempt_takes_its_fields_only_by_keyword() -> None:
    # A positional value cannot become the attempt's deployment.
    with pytest.raises(TypeError, match="positional"):
        SandboxAttempt(True)  # type: ignore[misc]


@pytest.mark.unit
def test_a_create_joins_only_the_open_attempt_and_a_refusal_keeps_it_movable() -> None:
    attempt = SandboxAttempt()

    async def run() -> None:
        # Outside each attempt, a create joins none.
        await track_create(TEMPLATES, made("interactive"), refused)
        with attempt_scope(attempt):
            await track_create(TEMPLATES, made("sandbox-1"), refused)
            with pytest.raises(LookupError):
                await track_create(TEMPLATES, failed(LookupError("no capacity")), refused)

    asyncio.run(run())
    assert (attempt.templates, attempt.sandbox_ids, attempt.can_move) == (TEMPLATES, {"sandbox-1"}, True)


@pytest.mark.unit
def test_a_create_in_flight_keeps_the_attempt_and_an_unknown_outcome_pins_it() -> None:
    attempt = SandboxAttempt(templates=TEMPLATES, sandbox_ids={"running"})

    async def run() -> None:
        arrived, release = asyncio.Event(), asyncio.Event()

        async def lost_reply() -> str:
            arrived.set()
            await release.wait()
            raise TimeoutError

        with attempt_scope(attempt):
            create = asyncio.create_task(track_create(TEMPLATES, lost_reply(), refused))
            await arrived.wait()
            assert not attempt.can_move and attempt.creating == 1
            release.set()
            with pytest.raises(TimeoutError):
                await create

    asyncio.run(run())
    assert attempt.pinned and not attempt.can_move and attempt.sandbox_ids == {"running"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("templates", "sandbox_id", "error"),
    # The attempt names the sandboxes of one deployment, and only IDs that can name a sandbox in AgentENV's API.
    [(OTHER_TEMPLATES, "elsewhere-1", None), (TEMPLATES, "../templates", ValueError)],
)
def test_a_sandbox_that_the_attempt_cannot_name_pins_it(
    templates: AgentEnvTemplates, sandbox_id: str, error: type[Exception] | None
) -> None:
    attempt = SandboxAttempt(templates=TEMPLATES, sandbox_ids={"running"})

    async def run() -> None:
        with attempt_scope(attempt):
            await track_create(templates, made(sandbox_id), refused)

    if error is None:
        asyncio.run(run())
    else:
        with pytest.raises(error):
            asyncio.run(run())
    assert attempt.pinned and attempt.sandbox_ids == {"running"}
