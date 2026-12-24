"""Outbound HTTP connection pool and per-call trace state for inference handlers.

The runtime and backend contracts are in ``reef.inference.contracts``; this module holds only the connections.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

import aiohttp

#: The outbound HTTP session pool of the call running in this context, or None. ``ProviderConnections.while_call_runs``
#: sets it for a call of the inference service. ``ArtifactEndpoint`` sets it on its shared event loop so concurrent
#: calls reuse connections without mutating a shared handler's ``connections`` field.
REQUEST_PROVIDER_CONNECTIONS: ContextVar[ProviderConnections | None] = ContextVar(
    "REQUEST_PROVIDER_CONNECTIONS", default=None
)
#: True while a call runs that must reach the provider at most once (``ProviderConnections.while_call_runs``): an HTTP
#: handler then does not send it again after a lost idle connection (``HttpInferenceHandler.send``).
REQUEST_SENDS_ONCE: ContextVar[bool] = ContextVar("REQUEST_SENDS_ONCE", default=False)


#: How long an idle provider connection stays open for reuse. Many HTTP servers close an idle connection after 5
#: seconds (Node.js and uvicorn by default), so Reef closes it first; sgl-router waits 3 seconds too. A server that
#: closes sooner can still close a connection as a call starts: ``HttpInferenceHandler`` sends that call again.
PROVIDER_KEEPALIVE_SECONDS = 3.0


class ConnectionUse:
    """Whether one call through a ``ProviderConnections`` session took an idle connection from its pool, and whether
    it followed a redirect.

    Values: ``reused`` and ``redirected`` are bools, false until the session takes a pooled connection for the call
    or follows a redirect of it.
    Purpose: ``HttpInferenceHandler.send`` makes one per POST and gives it as the call's ``trace_request_ctx``; the
    session's trace sets the flags, and ``send`` reads them to decide whether a closed connection had read the call.
    A redirected call had response headers, so ``send`` never sends it again.
    """

    def __init__(self) -> None:
        self.reused = False
        self.redirected = False


async def mark_connection_reused(
    session: aiohttp.ClientSession,
    context: SimpleNamespace,
    params: aiohttp.TraceConnectionReuseconnParams,
) -> None:
    """aiohttp's ``on_connection_reuseconn`` signal of a ``ProviderConnections`` session: set ``reused`` of the
    call's ``ConnectionUse``, which aiohttp keeps as ``trace_request_ctx`` of ``context``. A call that gave none is
    left alone."""
    use = context.trace_request_ctx
    if isinstance(use, ConnectionUse):
        use.reused = True


async def mark_request_redirected(
    session: aiohttp.ClientSession,
    context: SimpleNamespace,
    params: aiohttp.TraceRequestRedirectParams,
) -> None:
    """aiohttp's ``on_request_redirect`` signal of a ``ProviderConnections`` session: set ``redirected`` of the
    call's ``ConnectionUse``. A call that gave none is left alone."""
    use = context.trace_request_ctx
    if isinstance(use, ConnectionUse):
        use.redirected = True


class ProviderConnections:
    """The outbound HTTP session that one inference service shares among the calls of its handlers.

    Values: ``connection_limit`` is None or a positive int. ``session`` is None, or an open ``aiohttp.ClientSession``
    on the event loop ``loop``; ``loop`` is None exactly when ``session`` is None. The session's connector opens at
    most ``connection_limit`` connections at once, or any number when it is None (``limit=0``): with no limit a call
    never waits for a free connection, and with one a call waits for one within its own timeout. It keeps an idle
    connection for ``PROVIDER_KEEPALIVE_SECONDS``. The session keeps no cookies, so a provider cannot carry state from
    one call to another, and it sets no timeout: each call sets its own. It marks the ``ConnectionUse`` of a call that
    takes an idle connection from the pool.

    Purpose: an inference service (``InferenceReplica``) makes one, opens it on its event loop at startup and closes
    it at shutdown. It gives it to each handler before a call (``InferenceHandler.use_connections``), and also to the
    handlers that this handler gives the call to (``while_call_runs``). An HTTP handler sends the call through
    ``session_on_running_loop``, or through a session of its own for that call when this is None, such as outside the
    service or on another event loop.

    Operations: ``open`` makes the session on the running loop, and raises ``RuntimeError`` when it is open.
    ``close`` closes the session and its connections and sets both values to None; it does nothing when the session is
    not open. ``while_app_runs`` is an aiohttp cleanup context (``app.cleanup_ctx``): it opens the session when the app
    starts and closes it after the app's requests end. ``while_call_runs`` is a context manager for one call and the
    read of its stream: inside it ``REQUEST_PROVIDER_CONNECTIONS`` is this value and ``REQUEST_SENDS_ONCE`` is
    ``sends_once``, and after it, also after an error or a cancellation, both have their earlier values. With
    ``sends_once`` True, each HTTP handler of the call sends it at most once. A task that starts inside it keeps both
    values, so its later calls also use the session until ``close``. ``close`` does not wait for such a task: it ends
    a call of the task that still uses the session, and a later call of the task makes a session of its own.
    ``session_on_running_loop`` is the session when it is open and the running loop is ``loop``, else None.
    """

    def __init__(self, connection_limit: int | None = None) -> None:
        if connection_limit is not None and (
            isinstance(connection_limit, bool) or not isinstance(connection_limit, int) or connection_limit < 1
        ):
            raise ValueError("connection_limit must be None or a positive integer")
        self.connection_limit = connection_limit
        self.session: aiohttp.ClientSession | None = None
        self.loop: asyncio.AbstractEventLoop | None = None

    async def open(self) -> None:
        if self.session is not None:
            raise RuntimeError("the provider connections are open")
        self.loop = asyncio.get_running_loop()
        trace = aiohttp.TraceConfig()
        trace.on_connection_reuseconn.append(mark_connection_reused)
        trace.on_request_redirect.append(mark_request_redirected)
        self.session = aiohttp.ClientSession(
            trace_configs=[trace],
            connector=aiohttp.TCPConnector(
                limit=self.connection_limit or 0, keepalive_timeout=PROVIDER_KEEPALIVE_SECONDS
            ),
            cookie_jar=aiohttp.DummyCookieJar(),
            timeout=aiohttp.ClientTimeout(),
        )

    async def close(self) -> None:
        session, self.session, self.loop = self.session, None, None
        if session is not None:
            await session.close()

    async def while_app_runs(self, app: object) -> AsyncIterator[None]:
        await self.open()
        try:
            yield
        finally:
            await self.close()

    @contextmanager
    def while_call_runs(self, *, sends_once: bool = False) -> Iterator[None]:
        token = REQUEST_PROVIDER_CONNECTIONS.set(self)
        sends_once_token = REQUEST_SENDS_ONCE.set(sends_once)
        try:
            yield
        finally:
            REQUEST_SENDS_ONCE.reset(sends_once_token)
            REQUEST_PROVIDER_CONNECTIONS.reset(token)

    def session_on_running_loop(self) -> aiohttp.ClientSession | None:
        if self.session is None or self.loop is not asyncio.get_running_loop():
            return None
        return self.session
