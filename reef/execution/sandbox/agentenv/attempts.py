"""The handoff of an attempt's AgentENV sandboxes when a release replaces their worker (``SandboxHandoff`` of
``reef.execution.sandbox.handoff``).

A release of an AgentENV deployment replaces its old workers. Before it drains one, it verifies that workers of the new
release can take the work. While that worker drains, the gateway answers each control request about one of its
sandboxes with ``X-Agentenv-Node-Drain: replace`` (``NODE_DRAIN_HEADER``). AgentENV itself stops no sandbox: an
interactive session, a paused conversation or a sandbox of an unknown owner drains normally.

``AgentEnvHandoff`` opens a ``SandboxAttempt`` for each attempt of restartable work (``attempt_scope``). Each sandbox
that Reef's AgentENV create calls make in the attempt joins it with its deployment (``track_create``, from
``create_sandbox`` and the Compose start). Other sandboxes do not join it, so an attempt that makes no AgentENV sandbox
reads and sends nothing. ``AgentEnvSandboxes`` reads every ``CHECK_SECONDS`` whether AgentENV replaces the worker of
one of the attempt's sandboxes (``requested``), and deletes the sandboxes until AgentENV shows each one gone
(``stop``). A create of an attempt that follows a moved one asks for a worker of the current release only
(``WORKERS_HEADER``, and ``WORKERS_ENVIRONMENT`` for ``aenv``). A record names the deployment and the sandboxes. A
next owner stops them only on the deployment of its own process (``E2B_API_URL``), so the API key goes to no address
that a record names.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from urllib.parse import quote

import aiohttp

from reef.core.values import JsonValue
from reef.execution.sandbox.agentenv.build import AgentEnvTemplates
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff

logger = logging.getLogger(__name__)

#: The header of AgentENV's answer about a sandbox whose worker a release replaces now; its value is ``replace``.
NODE_DRAIN_HEADER = "X-Agentenv-Node-Drain"
#: The header of a create that asks for a worker of the current release only; its value is ``current``.
WORKERS_HEADER = "X-Agentenv-Workers"
#: The variable that makes ``aenv compose up`` send ``WORKERS_HEADER``; its value is ``current``.
WORKERS_ENVIRONMENT = "AENV_WORKERS"
#: The longest wait of one read or delete of a sandbox, in seconds.
REQUEST_SECONDS = 10.0
#: The seconds between two reads of whether AgentENV replaces the worker of a running attempt's sandbox.
CHECK_SECONDS = 60.0


def valid_sandbox_id(sandbox_id: str) -> bool:
    """Whether ``sandbox_id`` can name a sandbox in a path of AgentENV's API: it is not empty, has no ``/``, and is
    not ``.`` or ``..``."""
    return bool(sandbox_id) and "/" not in sandbox_id and sandbox_id not in (".", "..")


@dataclass
class SandboxAttempt:
    """The AgentENV sandboxes of one attempt of restartable work.

    Values: ``current_workers_only`` is whether each create of the attempt asks for a worker of the current release.
    ``templates`` is the deployment of the attempt's sandboxes, or None before a create made one. ``sandbox_ids`` holds
    the ID of each sandbox that a create of the attempt made on ``templates`` and that AgentENV did not show gone; it
    is empty while ``templates`` is None. ``creating`` counts the attempt's creates in flight, from 0. ``pinned`` is
    whether a create ended with an unknown outcome or made a sandbox on a second deployment: the attempt then stays
    where it is (``can_move``).
    Purpose: ``AgentEnvHandoff`` makes one and opens it (``attempt_scope``). Reef's AgentENV create calls read the open
    one (``current_attempt``) and add each new sandbox (``track_create``). ``AgentEnvSandboxes`` reads and empties it.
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

    Outside an open attempt (``current_attempt``), only that. In one, the sandbox joins the attempt. While the call is
    in flight, the attempt cannot move. An error of the call for which ``refused`` is False leaves the outcome unknown,
    and pins the attempt where it is. ``refused`` is True only for an error that shows that AgentENV made no sandbox.
    An invalid sandbox ID raises ``ValueError`` and pins the attempt too. A sandbox on another deployment than the
    attempt's first one pins it, because a record names one deployment."""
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


@dataclass(frozen=True)
class AgentEnvSandboxes(AttemptSandboxes):
    """The sandboxes of one attempt on AgentENV (``AttemptSandboxes``).

    Values: ``attempt`` is the attempt.
    Purpose: ``AgentEnvHandoff`` gives one to the owner of the attempt. Its record is the JSON object
    ``{"endpoint": <the deployment's API URL>, "sandboxes": [<sandbox ID>, ...]}``, with the IDs sorted.
    """

    attempt: SandboxAttempt

    async def move_requested(self) -> None:
        while True:
            await asyncio.sleep(CHECK_SECONDS)
            if await self.requested():
                return

    def record(self) -> JsonValue | None:
        templates = self.attempt.templates
        if templates is None or not self.attempt.can_move:
            return None
        return {"endpoint": templates.api_url, "sandboxes": [*sorted(self.attempt.sandbox_ids)]}

    async def requested(self) -> bool:
        """Whether AgentENV answers, about one sandbox of the attempt, that a release replaces its worker, and the
        attempt can move: the answer of ``GET /sandboxes/<id>`` is 200 with ``NODE_DRAIN_HEADER`` ``replace``. A
        sandbox that AgentENV shows gone leaves the attempt. Every other answer, and a read that fails, asks for
        nothing: the attempt keeps running. An attempt that cannot move reads nothing."""
        templates = self.attempt.templates
        if templates is None or not self.attempt.can_move:
            return False
        for sandbox_id in sorted(self.attempt.sandbox_ids):
            try:
                status, drain = await self.call(templates, "GET", sandbox_id)
            except (TimeoutError, aiohttp.ClientError) as error:
                logger.warning("could not read AgentENV sandbox %s: %s", sandbox_id, error)
                continue
            if status == 404:
                self.attempt.sandbox_ids.discard(sandbox_id)
            elif status == 200 and drain == "replace":
                logger.info("AgentENV replaces the worker of sandbox %s", sandbox_id)
                return self.attempt.can_move
        return False

    async def stop(self) -> bool:
        """Delete each sandbox of the attempt. A sandbox whose delete answered 204, or 404 (its worker has no such
        sandbox, or the gateway holds its worker's report that it is gone), is gone and leaves the attempt. Any other
        answer, and a call that fails, leaves the outcome unknown and the sandbox in the attempt."""
        templates = self.attempt.templates
        if templates is None:
            return True
        gone = True
        for sandbox_id in sorted(self.attempt.sandbox_ids):
            try:
                status, _ = await self.call(templates, "DELETE", sandbox_id)
            except (TimeoutError, aiohttp.ClientError) as error:
                logger.warning("the delete of AgentENV sandbox %s has no known outcome: %s", sandbox_id, error)
                gone = False
                continue
            if status in (204, 404):
                self.attempt.sandbox_ids.discard(sandbox_id)
            else:
                logger.warning("AgentENV answered %d to the delete of sandbox %s; it tries again", status, sandbox_id)
                gone = False
        return gone

    @staticmethod
    async def call(templates: AgentEnvTemplates, method: str, sandbox_id: str) -> tuple[int, str]:
        """One ``method`` of ``/sandboxes/<sandbox_id>`` on ``templates``' deployment: the status and
        ``NODE_DRAIN_HEADER`` of its answer. The API key goes only to ``templates.api_url``: a redirect is not
        followed. A 404 counts only with AgentENV's own body for the sandbox; any other 404 answers 503."""
        async with (
            aiohttp.ClientSession(
                headers={"X-API-Key": templates.api_key},
                timeout=aiohttp.ClientTimeout(total=REQUEST_SECONDS),
            ) as session,
            session.request(
                method, f"{templates.api_url}/sandboxes/{quote(sandbox_id, safe='')}", allow_redirects=False
            ) as response,
        ):
            if response.status == 404:
                # An ingress or an older gateway can return its own 404. Only the scheduler's
                # absence record or the worker's response for this sandbox confirms deletion.
                try:
                    raw = await response.content.read(1025)
                    detail = json.loads(raw) if len(raw) <= 1024 else None
                except (UnicodeDecodeError, ValueError):
                    detail = None
                if not (
                    isinstance(detail, dict)
                    and detail.get("code") == 404
                    and (
                        detail.get("error_code") == "sandbox_absent"
                        or detail.get("message") == f"sandbox {sandbox_id} not found"
                    )
                ):
                    return 503, ""
            return response.status, response.headers.get(NODE_DRAIN_HEADER, "")


class AgentEnvHandoff(SandboxHandoff):
    """The handoff of the sandboxes that Reef's AgentENV create calls make (``SandboxHandoff``).

    Values: it has none. The deployment of an attempt is the one of its first create. A record is stopped only on the
    deployment of this process (``AgentEnvTemplates.from_environ``).
    Purpose: an AgentENV deployment gives one to its evaluation worker (``EvaluationRolloutWorker``). It reads no
    configuration and sends nothing for an attempt that makes no AgentENV sandbox and for work that has no record.
    """

    @contextmanager
    def attempt(self, handoffs: int) -> Iterator[AttemptSandboxes]:
        """Open a ``SandboxAttempt`` for the block. After a moved attempt (``handoffs`` above 0), each create of the
        attempt asks for a worker of the current release only."""
        attempt = SandboxAttempt(current_workers_only=handoffs > 0)
        with attempt_scope(attempt):
            yield AgentEnvSandboxes(attempt)

    def recover(self, record: JsonValue) -> AttemptSandboxes:
        """The sandboxes of ``record`` (``AgentEnvSandboxes``). Raise ``HandoffRecordError`` when ``record`` is no
        such object with one valid sandbox ID or more, when this process names no AgentENV deployment
        (``E2B_API_URL`` and ``E2B_API_KEY``), or when the record's endpoint is not that deployment's API URL."""
        endpoint = record.get("endpoint") if isinstance(record, dict) else None
        listed = record.get("sandboxes") if isinstance(record, dict) else None
        if not isinstance(endpoint, str) or not isinstance(listed, list) or not listed:
            raise HandoffRecordError("the record of the moved attempt is not a record of AgentENV sandboxes")
        sandbox_ids = {value for value in listed if isinstance(value, str) and valid_sandbox_id(value)}
        if len(sandbox_ids) != len(listed):
            raise HandoffRecordError("the record of the moved attempt has an invalid AgentENV sandbox ID")
        try:
            templates = AgentEnvTemplates.from_environ(os.environ)
        except ValueError as error:
            raise HandoffRecordError(
                f"the sandboxes of the moved attempt are on {endpoint}, and this process names no AgentENV deployment"
            ) from error
        if templates.api_url != endpoint:
            raise HandoffRecordError(
                f"the sandboxes of the moved attempt are on {endpoint}, not on this process's AgentENV deployment"
            )
        return AgentEnvSandboxes(SandboxAttempt(templates=templates, sandbox_ids=sandbox_ids))


__all__ = [
    "ATTEMPT",
    "CHECK_SECONDS",
    "NODE_DRAIN_HEADER",
    "REQUEST_SECONDS",
    "WORKERS_ENVIRONMENT",
    "WORKERS_HEADER",
    "AgentEnvHandoff",
    "AgentEnvSandboxes",
    "SandboxAttempt",
    "attempt_scope",
    "create_headers",
    "current_attempt",
    "track_create",
    "valid_sandbox_id",
]
