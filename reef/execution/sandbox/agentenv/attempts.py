"""The sandboxes that Reef's AgentENV create calls make in an open attempt of restartable work.

The owner of the attempt makes a ``SandboxAttempt`` and opens it around the attempt's work (``attempt_scope``). Each
create of ``create_sandbox`` and of the Compose start in that work adds its sandbox and deployment to the attempt
(``track_create``). A create that is in flight, a create with an unknown outcome, a sandbox on a second deployment,
and a hosted E2B create of the same work keep the attempt where it is (``SandboxAttempt.can_move``). Reef reads the
attempt nowhere else: a deployment's ``SandboxHandoff`` (``reef.execution.sandbox.handoff``) reads it and stops its
sandboxes.

With ``current_workers_only``, each create of the attempt asks AgentENV for a worker of the current release
(``WORKERS_HEADER``, and ``WORKERS_ENVIRONMENT`` for ``aenv``). The owner chooses the value.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from reef.execution.sandbox.agentenv.build import AgentEnvTemplates

#: The header of a create that asks for a worker of the current release only; its value is ``current``.
WORKERS_HEADER = "X-Agentenv-Workers"
#: The variable that makes ``aenv compose up`` send ``WORKERS_HEADER``; its value is ``current``.
WORKERS_ENVIRONMENT = "AENV_WORKERS"


def valid_sandbox_id(sandbox_id: str) -> bool:
    """Whether ``sandbox_id`` can name a sandbox in a path of AgentENV's API: it is not empty, has no ``/``, and is
    not ``.`` or ``..``."""
    return bool(sandbox_id) and "/" not in sandbox_id and sandbox_id not in (".", "..")


@dataclass
class SandboxAttempt:
    """The AgentENV sandboxes of one attempt of restartable work.

    Values: ``current_workers_only`` is whether each create of the attempt asks for a worker of the current release.
    ``templates`` is the deployment of the attempt's sandboxes, or None before a create made one. ``sandbox_ids`` holds
    the ID of each sandbox that a create of the attempt made on ``templates``, until the owner shows it gone; it is
    empty while ``templates`` is None. ``creating`` counts the attempt's creates in flight, from 0. ``pinned`` is
    whether the attempt has a sandbox that it cannot name: a create ended with an unknown outcome, made a sandbox on a
    second deployment, or was a hosted E2B create.
    Purpose: the owner of the attempt makes one and opens it (``attempt_scope``). Reef's AgentENV create calls read the
    open one (``current_attempt``) and add each new sandbox (``track_create``). The owner reads it, and removes each
    sandbox that it showed gone.
    """

    current_workers_only: bool = False
    templates: AgentEnvTemplates | None = None
    sandbox_ids: set[str] = field(default_factory=set)
    creating: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.sandbox_ids and self.templates is None:
            raise ValueError("the sandboxes of an attempt need their AgentENV deployment")

    @property
    def can_move(self) -> bool:
        """Whether ``sandbox_ids`` names each sandbox that the attempt can have: one sandbox or more, no create in
        flight, and not ``pinned``."""
        return self.creating == 0 and not self.pinned and bool(self.sandbox_ids)


#: The attempt that the running code belongs to. An asyncio task, and a thread of ``asyncio.to_thread``, starts with
#: the value of the code that made it.
ATTEMPT: ContextVar[SandboxAttempt | None] = ContextVar("reef_sandbox_attempt", default=None)


@contextmanager
def attempt_scope(attempt: SandboxAttempt | None) -> Iterator[None]:
    """Make ``attempt`` the open attempt (``current_attempt``) for the block."""
    token = ATTEMPT.set(attempt)
    try:
        yield
    finally:
        ATTEMPT.reset(token)


def current_attempt() -> SandboxAttempt | None:
    """The attempt of the running code, or None outside each ``attempt_scope``."""
    return ATTEMPT.get()


def create_headers() -> dict[str, str]:
    """The headers that a create of the open attempt adds: ``WORKERS_HEADER`` when it asks for current workers."""
    attempt = current_attempt()
    return {WORKERS_HEADER: "current"} if attempt is not None and attempt.current_workers_only else {}


async def track_create(
    templates: AgentEnvTemplates, create: Awaitable[str], refused: Callable[[BaseException], bool]
) -> str:
    """Await ``create``, a create call on ``templates``' deployment, and return the ID of its sandbox.

    Outside an open attempt (``current_attempt``), only that. In one, the sandbox joins the attempt, and the attempt
    cannot move while the call is in flight. An error for which ``refused`` is False leaves the outcome unknown and
    pins the attempt. ``refused`` is True only for an error that shows that AgentENV made no sandbox. An invalid
    sandbox ID raises ``ValueError`` and pins the attempt too. A sandbox on another deployment than the attempt's first
    one pins it, because the attempt names the sandboxes of one deployment."""
    attempt = current_attempt()
    if attempt is None:
        return await create
    attempt.creating += 1
    try:
        sandbox_id = await create
        if not valid_sandbox_id(sandbox_id):
            raise ValueError("AgentENV returned an invalid sandbox ID")
        if attempt.templates is None:
            attempt.templates = templates
        if attempt.templates == templates:
            attempt.sandbox_ids.add(sandbox_id)
        else:
            attempt.pinned = True
        return sandbox_id
    except BaseException as error:
        if not refused(error):
            attempt.pinned = True
        raise
    finally:
        attempt.creating -= 1


__all__ = [
    "WORKERS_ENVIRONMENT",
    "WORKERS_HEADER",
    "SandboxAttempt",
    "attempt_scope",
    "create_headers",
    "current_attempt",
    "track_create",
    "valid_sandbox_id",
]
