"""The sandboxes of one restartable attempt on AgentENV, and AgentENV's request to start the attempt again elsewhere.

A release of an AgentENV deployment replaces its old workers. Before it drains one, it verifies that workers of the new
release can take the work. While that worker drains, the gateway answers each control request about one of its
sandboxes with ``X-Agentenv-Node-Drain: replace`` (``NODE_DRAIN_HEADER``). AgentENV itself stops no sandbox: an
interactive session, a paused conversation or a sandbox of an unknown owner drains normally.

An owner that can run its work again from the start, such as the evaluation worker for one rollout attempt, opens a
``SandboxAttempt`` for the attempt (``attempt_scope``). Each sandbox that Reef's AgentENV create calls make in the
attempt joins it (``create_sandbox`` and the Compose start). The owner's ``SandboxRestart`` then reads whether AgentENV
replaces the worker of one of those sandboxes (``requested``), and after the owner stopped the attempt's work, deletes
the sandboxes and shows each one gone (``stop``). A create of an attempt that follows a moved one asks AgentENV for a
worker of the current release only (``WORKERS_HEADER``, and ``WORKERS_ENVIRONMENT`` for ``aenv``).
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from urllib.parse import quote

import aiohttp

from reef.execution.sandbox.agentenv.build import AgentEnvTemplates

logger = logging.getLogger(__name__)

#: The header of AgentENV's answer about a sandbox whose worker a release replaces now; its value is ``replace``.
NODE_DRAIN_HEADER = "X-Agentenv-Node-Drain"
#: The header of a create that asks for a worker of the current release only; its value is ``current``.
WORKERS_HEADER = "X-Agentenv-Workers"
#: The variable that makes ``aenv compose up`` send ``WORKERS_HEADER``; its value is ``current``.
WORKERS_ENVIRONMENT = "AENV_WORKERS"
#: The longest wait of one read or delete of a sandbox, in seconds.
REQUEST_SECONDS = 10.0


class SourceRecorder(ABC):
    """The durable record of an attempt's sandboxes before its owner stops them, so that a later owner of the same
    work can finish the stop after a crash.

    Purpose: the owner of a restartable attempt gives one to its ``SandboxAttempt``; ``SandboxRestart.record_source``
    calls ``record`` before the owner cancels the attempt's work.
    """

    @abstractmethod
    def record(self, endpoint: str, sandbox_ids: Sequence[str]) -> None:
        """Keep ``endpoint``, the AgentENV API URL, and ``sandbox_ids``, the attempt's sandboxes, for the next owner.
        Raise when the record is not kept: the owner then keeps the attempt's work running and moves nothing."""


@dataclass
class SandboxAttempt:
    """The sandboxes of one attempt of restartable work.

    Values: ``current_workers_only`` is whether each create of the attempt asks for a worker of the current release.
    ``sandbox_ids`` holds the ID of each sandbox that a create of the attempt made and that AgentENV did not show gone.
    ``creating`` counts the attempt's creates in flight, from 0, and ``unknown_create`` is whether a create ended
    with an unknown outcome (``track_create``): either keeps the attempt where it is (``can_move``). ``source`` records
    the sandboxes before a move (``SourceRecorder``), or is None for an owner that keeps no record.
    Purpose: the owner of the attempt makes one and opens it (``attempt_scope``); Reef's AgentENV create calls read
    the open one (``current_attempt``) and add each new sandbox (``track_create``); ``SandboxRestart`` reads and
    empties it.
    """

    current_workers_only: bool = False
    sandbox_ids: set[str] = field(default_factory=set)
    creating: int = 0
    unknown_create: bool = False
    source: SourceRecorder | None = field(default=None, repr=False)

    def hold(self, sandbox_id: str) -> None:
        self.sandbox_ids.add(sandbox_id)

    @property
    def can_move(self) -> bool:
        return self.creating == 0 and not self.unknown_create and bool(self.sandbox_ids)


async def track_create(create: Awaitable[str], refused: Callable[[BaseException], bool]) -> str:
    """Keep an attempt on its source while a create is in flight or its outcome is unknown."""
    attempt = current_attempt()
    if attempt is None:
        return await create
    attempt.creating += 1
    try:
        sandbox_id = await create
        if not sandbox_id or "/" in sandbox_id or sandbox_id in (".", ".."):
            raise ValueError("AgentENV returned an invalid sandbox ID")
        attempt.hold(sandbox_id)
        return sandbox_id
    except BaseException as error:
        if not refused(error):
            attempt.unknown_create = True
        raise
    finally:
        attempt.creating -= 1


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


@dataclass(frozen=True)
class SandboxRestart:
    """AgentENV's side of one restartable attempt: whether its sandboxes must move, and the proof that they stopped.

    Values: ``templates`` is the AgentENV deployment of the attempt's sandboxes, and ``attempt`` the attempt.
    Purpose: the owner of the attempt (``reef.evaluation.service.worker.run_while_held``) asks ``requested`` from time
    to time. After it said yes, the owner stops the attempt's work and calls ``stop`` until it is true.
    """

    templates: AgentEnvTemplates
    attempt: SandboxAttempt

    def record_source(self) -> None:
        """Record the deployment and the sandboxes of the attempt with its ``SourceRecorder``, when it has one. Raise
        what the recorder raises."""
        if self.attempt.source is not None:
            self.attempt.source.record(self.templates.api_url, sorted(self.attempt.sandbox_ids))

    async def requested(self) -> bool:
        """Whether AgentENV answers, about one sandbox of the attempt, that a release replaces its worker: the answer
        of ``GET /sandboxes/<id>`` is 200 with ``NODE_DRAIN_HEADER`` ``replace``. A sandbox that AgentENV answers 404
        for leaves the attempt. Every other answer, and a read that fails, asks for nothing: the attempt keeps
        running."""
        if not self.attempt.can_move:
            return False
        for sandbox_id in sorted(self.attempt.sandbox_ids):
            try:
                status, drain = await self.call("GET", sandbox_id)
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
        """Delete each sandbox of the attempt, and give whether AgentENV showed each one gone: its delete answered 204,
        or 404 (its worker has no such sandbox, or the gateway holds its worker's report that it is gone). Such a
        sandbox leaves the attempt. Any other answer, and a call that fails, leaves the outcome unknown and the
        sandbox in the attempt: the result is then False, and a later call tries again."""
        gone = True
        for sandbox_id in sorted(self.attempt.sandbox_ids):
            try:
                status, _ = await self.call("DELETE", sandbox_id)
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

    async def call(self, method: str, sandbox_id: str) -> tuple[int, str]:
        """One ``method`` of ``/sandboxes/<sandbox_id>``: the status and ``NODE_DRAIN_HEADER`` of its answer. The API
        key goes only to ``templates.api_url``: a redirect is not followed."""
        async with (
            aiohttp.ClientSession(
                headers={"X-API-Key": self.templates.api_key},
                timeout=aiohttp.ClientTimeout(total=REQUEST_SECONDS),
            ) as session,
            session.request(
                method, f"{self.templates.api_url}/sandboxes/{quote(sandbox_id, safe='')}", allow_redirects=False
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


__all__ = [
    "ATTEMPT",
    "NODE_DRAIN_HEADER",
    "REQUEST_SECONDS",
    "WORKERS_ENVIRONMENT",
    "WORKERS_HEADER",
    "SandboxAttempt",
    "SandboxRestart",
    "SourceRecorder",
    "attempt_scope",
    "create_headers",
    "current_attempt",
]
