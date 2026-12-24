"""Authenticate remote engine requests and serialize control operations for each group."""

import asyncio
import hmac
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress

from aiohttp import web

from reef.core.http import remote
from reef.core.http.remote import ENGINE_GROUP_NAME, OWNER_SEQUENCE_HEADER
from reef.inference.remote.engine_group import EngineGroup

#: Longest wait, in seconds, of a pinned or owner-fenced control call for an earlier one.
CONTROL_WAIT_S = 30.0


def authorize(request: web.Request, token: str) -> None:
    if not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {token}"):
        raise web.HTTPUnauthorized(text="invalid or missing bearer token")


async def control_call[T](group: EngineGroup, function: Callable[[], T], *, mutates: bool = True) -> T:
    """Wait for the worker thread even on cancellation so the caller keeps the group lock.

    Cancellation of a mutation also quarantines a pinned group. A cancelled read leaves its pins intact.
    """
    task = asyncio.create_task(asyncio.to_thread(function))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
            if mutates and group.pins.enabled:
                group.pins.quarantine()
        except Exception:
            break
    if cancelled:
        # Retrieve a thread exception without allowing another mutation to overtake the thread.
        with suppress(Exception):
            task.result()
        raise asyncio.CancelledError
    return task.result()


class EngineControl:
    """The control state shared by engine and weight routes in one server process.

    ``token`` is the server's nonempty bearer token for control requests. ``groups`` starts empty
    and maps each requested name matching ``ENGINE_GROUP_NAME`` to one group. ``owner_sequence``
    starts at zero and tracks the greatest accepted positive sequence across engine restarts.

    ``authorized_group`` rejects bad credentials with HTTP 401 and invalid names with 404.
    It finds or creates the group and returns it after ``check_owner`` accepts the request.
    A missing required sequence, invalid sequence or superseded owner raises HTTP 412.
    A higher sequence quarantines all pinned groups. ``lock`` rechecks ownership after
    acquisition, yields exclusive access until exit and raises HTTP 503 on timeout.
    """

    def __init__(self, token: str) -> None:
        if not isinstance(token, str) or not token:
            raise ValueError("the remote inference component needs a non-empty control token")
        self.token = token
        self.groups: dict[str, EngineGroup] = {}
        self.owner_sequence = 0

    def authorized_group(self, request: web.Request) -> EngineGroup:
        """Authenticate the request and check its owner before the route reads or changes the group."""
        authorize(request, self.token)
        name = request.match_info["group"]
        if not ENGINE_GROUP_NAME.fullmatch(name):
            raise web.HTTPNotFound(text=f"engine group name {name!r} must match {ENGINE_GROUP_NAME.pattern}")
        group = self.groups.get(name)
        if group is None:
            group = self.groups[name] = EngineGroup(name)
        self.check_owner(request, group)
        return group

    def check_owner(self, request: web.Request, group: EngineGroup | None, *, required: bool = False) -> None:
        """Fence delayed calls before waits and again before mutation, using the durable owner take sequence.

        ``group`` is the group that the request names, or None for a component route. A new high mark
        immediately closes the admission of every pinned group. Its owner must restart/reload before publishing
        routes. The mark lives with the component; a component restart loses it. Resetting the coordination store
        requires a component restart because its sequence may then be below this high mark.
        """
        value = request.headers.get(OWNER_SEQUENCE_HEADER)
        if value is None and not (required or (group is not None and group.pins.enabled)):
            return
        try:
            sequence = remote.owner_sequence(value)
        except ValueError as exc:
            raise web.HTTPPreconditionFailed(text=str(exc)) from exc
        if sequence < self.owner_sequence:
            raise web.HTTPPreconditionFailed(text="the inference owner has been superseded")
        if sequence > self.owner_sequence:
            self.owner_sequence = sequence
            for pinned in self.groups.values():
                if pinned.pins.enabled:
                    pinned.pins.quarantine()

    @asynccontextmanager
    async def lock(self, request: web.Request, group: EngineGroup) -> AsyncIterator[None]:
        """Bound waiting callers while an earlier mutation of ``group`` retains exclusive ownership of its thread.

        A timed-out waiter cannot kill or overtake that mutation. Health remains readable; an indefinitely
        wedged native call requires operator recovery of the component, not an unsafe overlapping restart.
        """
        try:
            if group.pins.enabled or OWNER_SEQUENCE_HEADER in request.headers:
                await asyncio.wait_for(group.lock.acquire(), min(CONTROL_WAIT_S, group.pins.drain_timeout_s))
            else:
                await group.lock.acquire()
        except TimeoutError as exc:
            raise web.HTTPServiceUnavailable(
                text="an earlier control operation is still running", headers={"Retry-After": "1"}
            ) from exc
        try:
            self.check_owner(request, group)
            yield
        finally:
            group.lock.release()
