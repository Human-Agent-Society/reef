"""A deployment's call policies for ``HttpInferenceHandler``, as code outside Reef writes them."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from reef.plugins.inference_runtime import InferenceArtifact, UpstreamCallPolicy, UpstreamLimit, UpstreamStatusError


class CallLimit(UpstreamCallPolicy):
    """Run at most ``limit`` calls at once, and refuse any other call with a 429.

    ``limit`` is an integer of 0 or more; 0 refuses every call. ``active`` is the number of calls in their scope,
    from 0 to ``limit``.
    """

    def __init__(self, limit: int) -> None:
        if limit < 0:
            raise ValueError("limit must be 0 or more")
        self.limit = limit
        self.active = 0
        # One handler can serve several event loops, in more than one thread.
        self.lock = threading.Lock()

    @asynccontextmanager
    async def admit(self, artifact: InferenceArtifact | None, path: str) -> AsyncIterator[None]:
        with self.lock:
            if self.active >= self.limit:
                raise UpstreamStatusError(
                    f"the limit of {self.limit} concurrent calls is reached",
                    status=429,
                    retry_after_seconds=1.0,
                    limit=UpstreamLimit.RATE,
                )
            self.active += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1


class RecordingPolicy(UpstreamCallPolicy):
    """Keep what the handler tells a policy, for the calls of one event loop.

    ``entries`` is the number of calls that asked to start, 0 or more. ``active`` is the number of calls inside their
    scope, from 0 to ``entries``. ``exits`` has one element for each call that left its scope, in the order of the
    exits: the exception that the exit got, or None. The list is empty before the first exit. So
    ``active + len(exits) <= entries``, with equality when no entry waits or was cancelled. An entry waits until
    ``free`` is set; it is set at the start.
    """

    def __init__(self) -> None:
        self.entries = 0
        self.active = 0
        self.exits: list[BaseException | None] = []
        self.free = asyncio.Event()
        self.free.set()

    @asynccontextmanager
    async def admit(self, artifact: InferenceArtifact | None, path: str) -> AsyncIterator[None]:
        self.entries += 1
        await self.free.wait()
        self.active += 1
        failure: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            failure = exc
            raise
        finally:
            self.active -= 1
            self.exits.append(failure)
