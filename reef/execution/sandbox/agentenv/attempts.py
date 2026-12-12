"""The sandboxes that Reef's AgentENV create calls make in an open attempt of restartable work.

The owner of the attempt makes a ``SandboxAttempt`` and opens it around the attempt's work (``attempt_scope``). Each
create of ``create_sandbox`` and of the Compose start in that work adds its sandbox and deployment to the attempt
(``track_create``). A create that is in flight, a create with an unknown outcome, a sandbox on a second deployment,
and a hosted E2B create of the same work keep the attempt where it is (``SandboxAttempt.can_move``). Reef reads the
attempt nowhere else: a deployment's ``SandboxHandoff`` (``reef.execution.sandbox.handoff``) reads it and stops its
sandboxes.

A deployment can subclass ``SandboxAttempt`` to add headers to each ``create_sandbox`` call and variables to each
``aenv compose up``. The values come from deployment code, never from a task. Reef checks them before each create, so
they cannot replace the API key, standard HTTP headers or the configuration of ``aenv``.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from reef.execution.sandbox.agentenv.build import AgentEnvTemplates

#: An attempt can add ASCII extension headers except ``X-API-Key``.
ATTEMPT_HEADER = re.compile(r"X-[A-Za-z0-9-]+", re.ASCII | re.IGNORECASE)
#: The variable names that an attempt can give ``aenv compose up``.
ATTEMPT_VARIABLE = re.compile(r"AENV_[A-Z0-9_]+")
#: Reserved parts of a variable name, separated by underscores.
RESERVED_VARIABLE_WORDS = frozenset({"API", "AUTH", "CONFIG", "CREDENTIALS", "HOME", "KEY", "SECRET", "TOKEN", "URL"})
#: Characters that could end a header line or split a value.
CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")


def valid_sandbox_id(sandbox_id: str) -> bool:
    """Whether ``sandbox_id`` can name a sandbox in a path of AgentENV's API: it is not empty, has no ``/``, and is
    not ``.`` or ``..``."""
    return bool(sandbox_id) and "/" not in sandbox_id and sandbox_id not in (".", "..")


@dataclass(kw_only=True)
class SandboxAttempt:
    """The AgentENV sandboxes of one attempt of restartable work.

    Values: ``templates`` identifies the first deployment, or None before the first sandbox.
    ``sandbox_ids`` tracks its sandboxes until the owner confirms deletion. It is empty when ``templates`` is None.
    ``creating`` counts pending creates, starting at zero. An unknown result, a second deployment or a hosted E2B
    create sets ``pinned`` because the owner cannot account for every sandbox.

    Purpose: The owner opens an ``attempt_scope``. Each create uses the attempt's options and records the new
    sandbox with ``track_create``. The owner uses these records to stop the sandboxes before a retry.
    """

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

    def create_headers(self) -> dict[str, str]:
        """Return extra headers for ``create_sandbox``, empty by default. Names must match ``ATTEMPT_HEADER``
        and exclude ``X-API-Key``. Values cannot contain control characters."""
        return {}

    def compose_environment(self) -> dict[str, str]:
        """Return extra variables for ``aenv compose up``, empty by default. Names must match ``ATTEMPT_VARIABLE``
        and exclude ``RESERVED_VARIABLE_WORDS``. Values cannot contain control characters."""
        return {}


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
    """The open attempt's ``SandboxAttempt.create_headers``, or none outside an attempt. Raise ``ValueError`` for a
    header that the method does not allow."""
    attempt = current_attempt()
    headers: dict[str, str] = {} if attempt is None else attempt.create_headers()
    for name, value in headers.items():
        if (
            ATTEMPT_HEADER.fullmatch(name) is None
            or name.casefold() == "x-api-key"
            or CONTROL_CHARACTER.search(value) is not None
        ):
            raise ValueError(f"an attempt cannot add the header {name!r} to an AgentENV create")
    return headers


def compose_environment() -> dict[str, str]:
    """The open attempt's ``SandboxAttempt.compose_environment``, or none outside an attempt. Raise ``ValueError`` for
    a variable that the method does not allow."""
    attempt = current_attempt()
    variables: dict[str, str] = {} if attempt is None else attempt.compose_environment()
    for name, value in variables.items():
        if (
            ATTEMPT_VARIABLE.fullmatch(name) is None
            or not RESERVED_VARIABLE_WORDS.isdisjoint(name.split("_"))
            or CONTROL_CHARACTER.search(value) is not None
        ):
            raise ValueError(f"an attempt cannot give aenv compose up the variable {name!r}")
    return variables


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
    "SandboxAttempt",
    "attempt_scope",
    "compose_environment",
    "create_headers",
    "current_attempt",
    "track_create",
    "valid_sandbox_id",
]
