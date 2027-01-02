"""Host-side transport for a sandbox relay.

A session owns each pump and stops it before shutting down the sandbox. The pump polls the
relay, applies the destination's URL policy and returns framed responses to that same relay.
The uploaded relay has no dependency on this module.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import struct
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any
from urllib.parse import quote

from aiohttp import (
    ClientConnectionError,
    ClientError,
    ClientPayloadError,
    ClientResponse,
    ClientResponseError,
    ClientSession,
    ClientTimeout,
    DummyCookieJar,
    TCPConnector,
)
from yarl import URL

from reef.execution.sandbox.process import ProgramLaunchError
from reef.execution.sandbox.relay import (
    ANSWER_SECONDS,
    REOFFER_SECONDS,
    validate_answer_seconds,
)

logger = logging.getLogger(__name__)

#: Concurrent polls per forwarded port. Each takes one request in a round trip, so they bound the rate of new calls and
#: not the number of open ones.
POLLERS = 8
#: The most open polls and calls of a port together. Each holds two connections of the Reef host, and the sandbox
#: chooses how many calls it makes.
MAX_OPEN_CALLS = 256
#: How long a new relay has to answer before the session gives up on it.
RELAY_READY_S = 60.0
#: Headers that describe one connection and never cross the tunnel.
HOP_BY_HOP = frozenset(
    {"connection", "content-length", "host", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade"}
)
#: The characters that a URL keeps as they are: visible ASCII.
VISIBLE_ASCII = "".join(map(chr, range(0x21, 0x7F)))
#: The header with the relay's secret; :mod:`reef.execution.sandbox.relay` reads it.
RELAY_SECRET_HEADER = "x-relay-secret"
#: An HTTP header name: an RFC 9110 token.
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
#: A header value of the tunnel: visible ASCII characters, with spaces only between them.
HEADER_VALUE = re.compile(r"[!-~]+(?: +[!-~]+)*")


def loopback_url(port: int, target: object) -> str:
    """The URL of the request target ``target`` on this host's loopback port ``port``.

    ``target`` is the request target that a sandbox's relay recorded, so the sandbox chooses it. A target in origin
    form, text that starts with ``/``, names a path of the port. Any other target changes the URL's host:
    ``@host/`` makes ``127.0.0.1:<port>`` the user information of a URL of ``host``, and the request would leave this
    host for an address that only the Reef host reaches. Raise ``ValueError`` for a target that is not text starting
    with ``/``.
    """
    if not isinstance(target, str) or not target.startswith("/"):
        raise ValueError(f"the relayed request target {target!r} is not a path of the Reef host's port")
    return f"http://127.0.0.1:{port}{target}"


class RelayDestination(ABC):
    """Where a :class:`TunnelPump` sends the requests that the processes of a sandbox made.

    Purpose: the pump asks it for the URL of each request, so one relay can reach a whole port of the Reef host
    (:class:`LoopbackPort`) or only some routes of a service. The sandbox chooses the method and the target, so an
    implementation answers a URL only for a request that it accepts.

    The pump requests exactly the URL that :meth:`url` answers. It resolves no ``..`` in the path, decodes no
    percent-encoding, and gives the process each redirect without following it. The service behind the URL can resolve
    them, so an implementation that accepts only some paths refuses a target with a ``.`` or ``..`` segment, also a
    percent-encoded one.
    """

    @abstractmethod
    def url(self, method: str, target: object) -> str:
        """The absolute URL for the request target ``target`` that the sandbox chose; ``ValueError`` refuses it, and
        the process gets HTTP 400 with the error's text."""


@dataclass(frozen=True)
class LoopbackPort(RelayDestination):
    """Each path of one loopback port of the Reef host (:func:`loopback_url`).

    Values: ``port`` is a TCP port on which a service of the Reef host listens.
    Purpose: :meth:`RemoteSession.forward` makes the port answer at the same address inside the sandbox.
    """

    port: int

    def url(self, method: str, target: object) -> str:
        return loopback_url(self.port, target)


def pack_frame(tag: bytes, payload: bytes) -> bytes:
    return tag + struct.pack("!I", len(payload)) + payload


async def static_reply(status: int, headers: Mapping[str, str], body: bytes) -> AsyncIterator[bytes]:
    yield pack_frame(b"H", json.dumps({"status": status, "headers": dict(headers)}).encode("utf-8"))
    if body:
        yield pack_frame(b"D", body)
    yield pack_frame(b"E", b"")


async def abort_reply() -> AsyncIterator[bytes]:
    yield pack_frame(b"X", b"")


async def relay_body(response: ClientResponse) -> AsyncIterator[bytes]:
    """Frame a response as headers, body chunks and a final end or abort marker."""
    head = {
        "status": response.status,
        "headers": {n: v for n, v in response.headers.items() if n.lower() not in HOP_BY_HOP},
    }
    yield pack_frame(b"H", json.dumps(head).encode("utf-8"))
    try:
        async for chunk in response.content.iter_any():
            if chunk:
                yield pack_frame(b"D", chunk)
    except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as exc:
        logger.warning("the sandbox tunnel response was interrupted: %s", exc)
        yield pack_frame(b"X", b"")
        return
    yield pack_frame(b"E", b"")


@dataclass(frozen=True)
class RelayReply:
    """Upload the answer to one request, including an abort if a streamed reply fails.

    Values: the relay session, URL and headers belong to this request. The answer deadline limits
    response reads. The separate stall limit bounds how long one frame can wait to be written.
    Purpose: keep upload cancellation and retry on the reply side, without resending the local request.
    """

    tunnel: ClientSession
    url: str
    headers: Mapping[str, str]
    answer_seconds: float
    stall_seconds: float
    loop: asyncio.AbstractEventLoop

    async def post_stream(self, body_stream: AsyncIterator[bytes]) -> None:
        # aiohttp asks for the next frame only once it wrote the last one: a frame that stays unwritten for
        # the stall limit means that the relay stopped reading, which no read timeout notices.
        written_since: list[float | None] = [None]

        async def watched_body() -> AsyncIterator[bytes]:
            async for frame in body_stream:
                written_since[0] = self.loop.time()
                yield frame
                written_since[0] = None

        async def send() -> ClientResponse:
            try:
                return await self.tunnel.post(
                    self.url,
                    data=watched_body(),
                    headers=self.headers,
                    allow_redirects=False,
                    timeout=ClientTimeout(total=None, sock_connect=30, sock_read=self.answer_seconds),
                )
            except AttributeError as exc:
                # When the relay closes the connection while the body still streams, aiohttp can drop the
                # connection's protocol before it reads the answer, and raise AttributeError: the reply failed.
                raise ClientConnectionError("the relay closed the reply connection") from exc

        upload = asyncio.ensure_future(send())
        try:
            while not upload.done():
                await asyncio.wait({upload}, timeout=min(1.0, self.stall_seconds))
                since = written_since[0]
                if not upload.done() and since is not None and self.loop.time() - since >= self.stall_seconds:
                    raise TimeoutError(f"the relay read none of the reply for {self.stall_seconds:g} seconds")
        finally:
            if not upload.done():
                upload.cancel()
                await asyncio.gather(upload, return_exceptions=True)
        response = upload.result()
        async with response:
            if response.status == 410:
                return
            if response.status >= 300:
                raise ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=response.reason or "",
                    headers=response.headers,
                )
            await response.read()

    async def try_abort(self) -> bool:
        # The abort follows a reply that failed, often on a connection that the relay closed: try it on a new
        # connection again, as a lost abort would leave the process waiting for an answer that never comes.
        for attempt in range(3):
            try:
                await self.post_stream(abort_reply())
                return True
            except ClientResponseError as failure:
                if (failure.status < 500 and failure.status != 429) or attempt == 2:
                    logger.debug("the sandbox tunnel lost an abort reply: %s", failure)
                    return False
            except (ClientConnectionError, ClientPayloadError, TimeoutError) as failure:
                if attempt == 2:
                    logger.debug("the sandbox tunnel lost an abort reply: %s", failure)
                    return False
            await asyncio.sleep(0.25 * (attempt + 1))
        return False


class TunnelPump:
    """Answer the relay's requests from the Reef host: poll ``/next``, send each to the destination, stream the
    answer back as ``/reply`` pieces. Runs its own event loop on a thread.

    Values: ``url`` is the relay's public address, and ``destination`` answers where each request goes. ``headers`` holds
    ``tunnel_headers`` and the relay's ``secret`` in :data:`RELAY_SECRET_HEADER`. In ``tunnel_headers``, each name
    is an HTTP token and each value visible ASCII text (:data:`HEADER_VALUE`). No two names are equal ignoring case,
    and no name is :data:`RELAY_SECRET_HEADER`. The constructor raises ``ValueError`` for other headers; its message
    names a header and never its value. ``active`` maps the ID of each request
    that is being answered to its task, ``room`` counts the places that are left of :data:`MAX_OPEN_CALLS`, and ``completed`` maps
    each finished ID to when it may be forgotten, so a reoffered request is answered once without leaking memory: an
    ID whose reply the relay took is kept ``COMPLETED_RETENTION_S``, one whose reply was lost as long as the relay
    can offer it again (``UNANSWERED_RETENTION_S``), and never more than ``MAX_COMPLETED_REQUESTS`` IDs. A reply
    upload that the relay stops reading for ``UPLOAD_STALL_S`` fails, so it cannot hold a place.
    Purpose: :meth:`RemoteSession.forward_to` makes one for each destination. Each request to the relay (``/ready``,
    ``/next``, ``/departed``, ``/reply``) carries ``headers`` and never follows a redirect: a redirect fails the request, so no
    header reaches another address. A request to the destination carries only the headers that the sandbox's process
    sent. The process gets a redirect or a cookie of the destination as it is: the pump neither follows nor keeps one.
    """

    STREAM_CONTENT_TYPE = "application/x-reef-reply-stream"
    COMPLETED_RETENTION_S = 120.0
    #: The relay gives a request out again until its process gives up on the answer.
    UNANSWERED_RETENTION_S = ANSWER_SECONDS + REOFFER_SECONDS
    MAX_COMPLETED_REQUESTS = 4096
    UPLOAD_STALL_S = 60.0

    def __init__(
        self,
        url: str,
        secret: str,
        destination: RelayDestination,
        *,
        pollers: int = POLLERS,
        tunnel_headers: Mapping[str, str] | None = None,
        answer_seconds: float | None = None,
    ) -> None:
        self.answer_seconds = None if answer_seconds is None else validate_answer_seconds(answer_seconds)
        folded_names: set[str] = set()
        for name, value in (tunnel_headers or {}).items():
            if not isinstance(name, str) or not HEADER_NAME.fullmatch(name):
                raise ValueError(f"the tunnel header name {name!r} is not an HTTP token")
            if not isinstance(value, str) or not HEADER_VALUE.fullmatch(value):
                raise ValueError(f"the value of the tunnel header {name} is not visible ASCII text")
            folded_name = name.lower()
            if folded_name == RELAY_SECRET_HEADER:
                raise ValueError(f"a tunnel header cannot replace {RELAY_SECRET_HEADER}")
            if folded_name in folded_names:
                raise ValueError(f"the tunnel header {name} occurs twice, ignoring case")
            folded_names.add(folded_name)
        self.url = url
        self.destination = destination
        self.pollers = pollers
        self.active: dict[str, asyncio.Task[bool]] = {}
        self.room = asyncio.Semaphore(MAX_OPEN_CALLS)
        self.completed: OrderedDict[str, float] = OrderedDict()
        self.headers = {**(tunnel_headers or {}), RELAY_SECRET_HEADER: secret}
        self.ready = threading.Event()
        self.failure: str | None = None
        self.loop = asyncio.new_event_loop()
        # A session may close before the pump starts. Create the coroutine only in its consumer.
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.task: asyncio.Task[None] | None = None

    def evict_completed(self) -> None:
        now = self.loop.time()
        while self.completed and (
            len(self.completed) > self.MAX_COMPLETED_REQUESTS or next(iter(self.completed.values())) <= now
        ):
            self.completed.popitem(last=False)

    def start(self, timeout: float = RELAY_READY_S) -> None:
        self.thread.start()
        if not self.ready.wait(timeout) or self.failure is not None:
            self.stop()
            raise ProgramLaunchError(f"the sandbox relay did not answer at {self.url}: {self.failure or 'timed out'}")

    def stop(self) -> None:
        task = self.task
        if task is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(task.cancel)
        if self.thread.is_alive():
            self.thread.join(timeout=10)
        if not self.thread.is_alive() and not self.loop.is_closed():
            self.loop.close()

    def run(self) -> None:
        """Report early exit to start() before signalling readiness, including unexpected client errors."""
        task = self.loop.create_task(self.main())
        self.task = task
        # Wait for completion without re-raising a startup error on the background thread.
        self.loop.run_until_complete(asyncio.wait((task,)))
        if self.ready.is_set():
            task.result()
            return
        if task.cancelled():
            self.failure = "cancelled before the relay answered"
        elif (error := task.exception()) is not None:
            self.failure = str(error) or type(error).__name__
        elif self.failure is None:
            self.failure = "stopped before the relay answered"
        self.ready.set()

    async def main(self) -> None:
        try:
            async with (
                # ``room`` bounds the connections; the limit of aiohttp, 100, would let calls keep out the polls.
                ClientSession(trust_env=True, connector=TCPConnector(limit=0)) as tunnel,
                ClientSession(
                    auto_decompress=False, cookie_jar=DummyCookieJar(), connector=TCPConnector(limit=0)
                ) as local,
            ):
                if not await self.wait_ready(tunnel):
                    return
                self.ready.set()
                try:
                    await asyncio.gather(
                        self.follow_departures(tunnel), *(self.poll(tunnel, local) for _ in range(self.pollers))
                    )
                finally:
                    calls = list(self.active.values())
                    for call in calls:
                        call.cancel()
                    await asyncio.gather(*calls, return_exceptions=True)
        except asyncio.CancelledError:
            return

    async def wait_ready(self, tunnel: ClientSession) -> bool:
        deadline = self.loop.time() + RELAY_READY_S
        while self.loop.time() < deadline:
            try:
                async with tunnel.get(f"{self.url}/ready", headers=self.headers, allow_redirects=False) as response:
                    if response.status == 200:
                        # A poll made before the relay listened failed; the tunnel is up now.
                        self.failure = None
                        return True
                    self.failure = f"HTTP {response.status}"
            except (ClientError, OSError, ValueError, RuntimeError) as exc:
                self.failure = str(exc) or type(exc).__name__
            await asyncio.sleep(0.5)
        return False

    async def poll(self, tunnel: ClientSession, local: ClientSession) -> None:
        """Take one request of the relay after another. Each runs in a task of its own, so that a long call holds up no
        other, and has a place in ``room`` from its poll to its end."""
        while True:
            await self.room.acquire()
            call: asyncio.Task[bool] | None = None
            try:
                request = await self.ask_relay(tunnel, "/next")
                if request is not None:
                    if not isinstance(request, dict) or not isinstance(request.get("id"), str):
                        raise ValueError("the relay gave out no request")
                    call = self.start_call(tunnel, local, request)
            except (ClientError, OSError, ValueError, RuntimeError):
                await asyncio.sleep(1)
            finally:
                if call is None:
                    self.room.release()

    async def follow_departures(self, tunnel: ClientSession) -> None:
        """End the call of each process that left. This needs no place in ``room``, which such calls can fill."""
        known = 0
        while True:
            try:
                answer = await self.ask_relay(tunnel, f"/departed/{known}")
                if answer is not None:
                    if not isinstance(answer, dict):
                        raise ValueError("the relay gave out no departures")
                    departed = answer.get("departed")
                    if not isinstance(departed, list) or not all(isinstance(item, str) for item in departed):
                        raise ValueError("the relay gave out no departures")
                    self.end_departed(departed)
                    known = int(answer["count"])
            except (ClientError, OSError, ValueError, RuntimeError):
                await asyncio.sleep(1)

    async def ask_relay(self, tunnel: ClientSession, path: str) -> object:
        """The JSON that the relay gives out at ``path``, or None when it had nothing for the length of a poll."""
        async with tunnel.get(
            f"{self.url}{path}", headers=self.headers, allow_redirects=False, timeout=ClientTimeout(total=60)
        ) as response:
            if response.status == 204:
                return None
            if response.status != 200:
                raise RuntimeError(f"the relay answered HTTP {response.status}")
            return await response.json()

    def start_call(
        self, tunnel: ClientSession, local: ClientSession, request: Mapping[str, Any]
    ) -> asyncio.Task[bool] | None:
        """Start the call of ``request``, or return None for a request that has one or needs none any more."""
        request_id = request["id"]
        self.evict_completed()
        if request_id in self.active or request_id in self.completed:
            return None
        call = self.loop.create_task(self.serve(tunnel, local, request))
        self.active[request_id] = call
        call.add_done_callback(partial(self.end_call, request_id))
        return call

    def end_departed(self, departed: Iterable[str]) -> None:
        """End the calls of the requests ``departed``. A departure can arrive before its request, which then never
        starts."""
        for request_id in departed:
            call = self.active.get(request_id)
            if call is not None:
                call.cancel()
            else:
                self.complete(request_id, answered=True)

    def end_call(self, request_id: str, call: asyncio.Task[bool]) -> None:
        self.room.release()
        self.active.pop(request_id)
        error = None if call.cancelled() else call.exception()
        if error is not None:
            logger.error("a call through the sandbox tunnel failed", exc_info=error)
        self.complete(request_id, answered=not call.cancelled() and error is None and call.result())

    def complete(self, request_id: str, *, answered: bool) -> None:
        """Keep the ID of a request that needs no call any more, for as long as the relay can give it out again."""
        retention = (
            self.COMPLETED_RETENTION_S
            if answered
            else (
                self.UNANSWERED_RETENTION_S if self.answer_seconds is None else self.answer_seconds + REOFFER_SECONDS
            )
        )
        self.completed[request_id] = self.loop.time() + retention
        self.completed.move_to_end(request_id)
        self.evict_completed()

    async def serve(self, tunnel: ClientSession, local: ClientSession, request: Mapping[str, Any]) -> bool:
        """Answer ``request`` on the relay: whether the relay took an answer for it, a reply or an abort."""
        reply = f"{self.url}/reply/{request['id']}"
        stream_headers = {**self.headers, "Content-Type": self.STREAM_CONTENT_TYPE}
        answer_seconds = ANSWER_SECONDS if self.answer_seconds is None else self.answer_seconds

        upload = RelayReply(tunnel, reply, stream_headers, answer_seconds, self.UPLOAD_STALL_S, self.loop)
        headers = {
            name: value for name, value in (request.get("headers") or {}).items() if name.lower() not in HOP_BY_HOP
        }
        body = base64.b64decode(request.get("body") or "")
        method = str(request.get("method") or "GET")
        try:
            try:
                accepted = self.destination.url(method, request.get("path") or "/")
            except ValueError as refused:
                await upload.post_stream(
                    static_reply(400, {"Content-Type": "text/plain"}, str(refused).encode("utf-8"))
                )
                return True
            # The URL as the destination accepted it: yarl would resolve its dot segments. A character that a request
            # line cannot hold is percent-encoded.
            url = URL(quote(accepted, safe=VISIBLE_ASCII), encoded=True)
            try:
                try:
                    response = await local.request(
                        method,
                        url,
                        headers=headers,
                        data=body or None,
                        allow_redirects=False,
                        timeout=ClientTimeout(total=None, sock_read=answer_seconds),
                    )
                except ValueError as refused:
                    # HTTP cannot carry the request, such as one with a line break in a header. Nothing was sent.
                    await upload.post_stream(
                        static_reply(400, {"Content-Type": "text/plain"}, str(refused).encode("utf-8"))
                    )
                    return True
                async with response:
                    try:
                        await upload.post_stream(relay_body(response))
                    except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as exc:
                        logger.warning("the sandbox tunnel reply failed: %s", exc)
                        return await upload.try_abort()
                    return True
            except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as exc:
                logger.warning("the sandbox tunnel response was interrupted: %s", exc)
                await upload.post_stream(
                    static_reply(
                        502,
                        {"Content-Type": "text/plain"},
                        f"the Reef host did not answer: {exc}".encode(),
                    )
                )
                return True
        except asyncio.CancelledError:
            raise
        except (ClientConnectionError, ClientPayloadError, ClientResponseError, TimeoutError) as failure:
            logger.debug("the sandbox tunnel lost a reply: %s", failure)
            return False
