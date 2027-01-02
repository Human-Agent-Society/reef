"""HTTP request execution and inference proxy runtime construction.

This protocol adapter supports external providers and managed inference
endpoints without importing a native model framework. Request payloads and
streamed responses retain the provider's format.
"""

from __future__ import annotations

import asyncio
import email.utils
import gzip
import json
import math
import time
import zlib
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from datetime import UTC
from typing import Any

import aiohttp
from reef_client.provider_protocol import provider_headers

from reef.artifact.artifact import Artifact
from reef.core.config import config_option
from reef.core.errors import UpstreamLimit, UpstreamStatusError
from reef.core.http.wire import ARTIFACT_HEADER, SERVED_MODEL_HEADER, decode_header_value
from reef.core.serving import ServedArtifact
from reef.inference.connections import (
    REQUEST_PROVIDER_CONNECTIONS,
    REQUEST_SENDS_ONCE,
    ConnectionUse,
    ProviderConnections,
)
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.registry import RuntimeFactory, RuntimeRegistry, config_secret, config_string
from reef.inference.residency import ADAPTER_NAME_PREFIX
from reef.inference.types import (
    FULL_WEIGHT_NAME_PREFIX,
    InferenceArtifact,
    InferenceStream,
    converted_apis,
    normalize_provider_apis,
)

#: Hop-by-hop headers that describe one connection and must not be forwarded.
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "content-length",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

#: The ``error.metadata.limit_source`` of OpenRouter's temporary limit on the requests of a key in flight.
OPENROUTER_IN_FLIGHT_LIMIT = "openrouter_in_flight_budget"
#: The ``error.metadata.limit_source`` values of OpenRouter's credits and key limits, which the same request cannot
#: pass again on its own.
OPENROUTER_PAYMENT_LIMITS = ("openrouter_credits", "openrouter_key_limit")
#: The ``error.metadata.reason`` of a request that costs more than OpenRouter's budget allows, alone or with
#: ``limit_source`` ``openrouter_credits``.
OPENROUTER_OVER_BUDGET = "weight_exceeds_budget"
#: The ``error.metadata.limit_source`` values of OpenRouter's 403 for a spending cap: a guardrail's, a workspace's or
#: the key's budget.
OPENROUTER_BUDGET_LIMITS = ("openrouter_guardrail_budget", "openrouter_workspace_budget", "openrouter_key_limit")
#: The error ``code`` and ``type`` with which OpenAI answers 429 for an account whose quota ran out.
OPENAI_QUOTA_CODE = "insufficient_quota"
#: The ``error.metadata`` field of OpenRouter's 403 for an input that its moderation flagged.
OPENROUTER_MODERATION_FIELD = "flagged_input"

#: The error of a call whose ``UpstreamCallPolicy`` broke its contract.
SUPPRESSED_CALL_ERROR = "an UpstreamCallPolicy suppressed the error of a call; its scope must let the error pass"

# -- Provider refusals --------------------------------------------------------


def retry_after_seconds(value: str | None, now: float) -> float | None:
    """The wait in seconds that the ``Retry-After`` header value ``value`` asks for at the epoch time ``now``.

    ``value`` is a number of whole seconds or an HTTP date (RFC 9110). A date that has passed asks for no wait (0).
    None for no value and for any other value, also a number or a date out of range.
    """
    if value is None:
        return None
    text = value.strip()
    if text.isascii() and text.isdigit():
        seconds = float(text)
        return seconds if math.isfinite(seconds) else None
    try:
        moment = email.utils.parsedate_to_datetime(text)
        # An HTTP date is in GMT; a date that names no zone reads as one.
        epoch_seconds = (moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None
    return max(0.0, epoch_seconds - now)


def upstream_limit(status: int, body: str, *, retry_after: float | None) -> UpstreamLimit | None:
    """The limit that refused a request with ``status``, the error body ``body`` and the ``Retry-After`` wait
    ``retry_after``. It reads structured fields only, never a message.

    - A 429 is ``RATE``; one whose error ``code`` or ``type`` is ``OPENAI_QUOTA_CODE`` is ``PAYMENT``.
    - A 402 whose ``error.metadata.limit_source`` is ``OPENROUTER_IN_FLIGHT_LIMIT`` is ``RATE``.
    - A 402 whose ``limit_source`` is in ``OPENROUTER_PAYMENT_LIMITS``, or whose ``error.metadata.reason`` is
      ``OPENROUTER_OVER_BUDGET``, is ``PAYMENT``, also with a ``Retry-After``.
    - Any other 402 is ``RATE`` with a ``Retry-After`` wait, else ``PAYMENT``, whatever its body holds.
    - A 403 whose ``limit_source`` is in ``OPENROUTER_BUDGET_LIMITS`` is ``PAYMENT``, also with a ``Retry-After``.
      A 403 whose ``error.metadata`` has ``OPENROUTER_MODERATION_FIELD`` refused the content, not the key, so it is
      None. Any other 403 is ``ACCESS``.
    - A 401 is ``ACCESS``.
    - Any other status is None.
    """
    if status == 401:
        return UpstreamLimit.ACCESS
    if status not in (402, 403, 429):
        return None
    try:
        reply = json.loads(body)
    except ValueError:
        reply = None
    error = reply.get("error") if isinstance(reply, dict) else None
    error = error if isinstance(error, dict) else {}
    if status == 429:
        quota = OPENAI_QUOTA_CODE in (error.get("code"), error.get("type"))
        return UpstreamLimit.PAYMENT if quota else UpstreamLimit.RATE
    metadata = error.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    source = metadata.get("limit_source")
    source = source if isinstance(source, str) else None
    if status == 403:
        if source in OPENROUTER_BUDGET_LIMITS:
            return UpstreamLimit.PAYMENT
        return None if OPENROUTER_MODERATION_FIELD in metadata else UpstreamLimit.ACCESS
    if source == OPENROUTER_IN_FLIGHT_LIMIT:
        return UpstreamLimit.RATE
    if source in OPENROUTER_PAYMENT_LIMITS or metadata.get("reason") == OPENROUTER_OVER_BUDGET or retry_after is None:
        return UpstreamLimit.PAYMENT
    return UpstreamLimit.RATE


# -- Request headers ----------------------------------------------------------


class UpstreamRequestHeaders(ABC):
    """Produce request headers for one artifact-bound upstream call.

    ``HttpInferenceHandler`` asks for the headers of each call just before it sends the call, on the event loop and in
    the context of the call. So a method must not block, and it can return other values for each call:

    - ``REQUEST_SESSION_KEY.get()`` is the session key of the call, or None.
    - A context variable that the deployment's ``RequestAuthorizer`` set in ``authorize`` has its value here, for a
      request that the inference service answers. A call of an evaluation has no client request, so it reads the
      default.
    - An implementation with a credential that expires refreshes it outside this call, and returns the current one.

    The handler itself writes no header value to an error or a log. It passes on the provider's error text, which can
    repeat a credential.
    """

    @abstractmethod
    def headers(self, artifact: InferenceArtifact, path: str) -> Mapping[str, str]:
        """Return identity and authentication headers for the selected route."""

    def external_headers(self, path: str) -> Mapping[str, str]:
        """Headers for an external model call with no Reef artifact identity."""
        return {}


def artifact_identity_headers(artifact: InferenceArtifact) -> dict[str, str]:
    """Reef identity headers for one selected, optionally materialized artifact.

    The artifact ID is always present, and the local path when the artifact has one. ``SERVED_MODEL_HEADER``
    carries ``served_model`` when that is a full-weight or adapter name that Reef gave the engines; a provider's
    own model name stays in the request body only.
    """
    headers = {ARTIFACT_HEADER: artifact.artifact_id}
    if artifact.served_model is not None and artifact.served_model.startswith(
        (FULL_WEIGHT_NAME_PREFIX, ADAPTER_NAME_PREFIX)
    ):
        headers[SERVED_MODEL_HEADER] = artifact.served_model
    if artifact.local_path is not None:
        headers["x-reef-artifact-path"] = str(artifact.local_path)
    return headers


class ArtifactRequestHeaders(UpstreamRequestHeaders):
    """Attach the selected Reef artifact identity."""

    def headers(self, artifact: InferenceArtifact, path: str) -> Mapping[str, str]:
        return artifact_identity_headers(artifact)


class ProviderRequestHeaders(UpstreamRequestHeaders):
    """Attach artifact identity and provider authentication.

    Values: the object holds ``api_key``, a non-empty provider credential.
    Purpose: an :class:`HttpInferenceHandler` that calls a provider asks it
    for the headers of each call. ``headers(artifact, path)`` returns the
    identity headers of ``artifact`` followed by
    :func:`~reef_client.provider_protocol.provider_headers` for ``path``.
    """

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("api_key must be non-empty")
        self._api_key = api_key

    def headers(self, artifact: InferenceArtifact, path: str) -> Mapping[str, str]:
        return {**artifact_identity_headers(artifact), **self.external_headers(path)}

    def external_headers(self, path: str) -> Mapping[str, str]:
        return provider_headers(path, self._api_key)


# -- Call policy --------------------------------------------------------------


class UpstreamCallPolicy(ABC):
    """Decide when each upstream call of an ``HttpInferenceHandler`` starts, and learn when and how it ends.

    A call is one ``post_json`` or one ``post_stream`` of the handler. It lasts until the JSON answer is read, or until
    the returned stream is closed. One client request can make several calls, and each call gets its own scope. The one
    automatic send on another connection (``HttpInferenceHandler.send``) stays in the scope of its call.

    Purpose: a deployment limits its concurrent calls, or stops the calls to a provider that fails. The policy gets no
    payload and no credential. A handler refuses a request for its content in ``InferenceHandler.request_payload``.
    One handler can run calls on several event loops, so a policy must not share an ``asyncio`` lock or semaphore
    among them.
    """

    @abstractmethod
    def admit(self, artifact: InferenceArtifact | None, path: str) -> AbstractAsyncContextManager[None]:
        """The scope of one call to ``path`` under the handler's upstream URL. ``artifact`` is None for a model outside
        Reef.

        The handler enters the scope before it makes the headers of the call, in the context of the request, so
        ``REQUEST_SESSION_KEY.get()`` is the session key of the call, or None.

        The entry returns when the call may start. It may wait. The handler's ``timeout_s`` does not count this wait,
        and not every caller has a limit of its own, so an entry that waits needs one. A cancellation can end the wait.
        An error that the entry raises refuses the call: nothing is sent, the caller gets that error, and the exit does
        not run, so the entry must hold nothing then. An ``UpstreamStatusError`` with status 429, ``limit``
        ``UpstreamLimit.RATE`` and ``retry_after_seconds`` gives the client a 429 with ``Retry-After``. An evaluation
        then holds its calls to that model for the wait, and fails the call after a few refusals. So a limit that
        evaluations reach should wait instead of refuse.

        After an entry that returned, the exit runs once, when the call ends. It gets the exception that ended the
        call, or none. For a buffered call that is what ``post_json`` raises, also a cancellation. For a stream it is
        the failure before the stream opened, also a cancellation, or the error that the last read of its body raised.
        It is none for a stream that was read to its end, that its owner closed earlier, or whose read was cancelled.
        A cancellation of the close can take the place of each. An error event in a stream with a 2xx status is not
        reported.

        The exit must let the exception pass and raise none of its own. It can run in another task than the entry, and
        that task can be cancelled, so the exit releases what the entry took before it awaits anything.
        """


# -- HTTP handler -------------------------------------------------------------


class UpstreamChunks(AsyncIterator[bytes]):
    """The body of one open provider response, in chunks as they arrive.

    Values: ``content`` reads the body. ``idle_timeout_s`` is None or the positive seconds that one read waits for the
    next bytes. ``failure`` is the error that the last read raised, or None. The constructor refuses any other
    ``idle_timeout_s``.
    Purpose: ``HttpInferenceHandler.post_stream`` gives it as the ``chunks`` of the stream, and the stream's ``close``
    gives ``failure`` to the ``UpstreamCallPolicy``.

    A read returns the next non-empty chunk, or ends the iteration at the end of the body. It raises ``TimeoutError``
    when no byte arrives in ``idle_timeout_s`` seconds, and the reader's own error for a body that fails. A read that
    is cancelled or times out takes no bytes, so the next read goes on from the same place.
    """

    def __init__(self, content: aiohttp.StreamReader, idle_timeout_s: float | None) -> None:
        if idle_timeout_s is not None and not 0 < idle_timeout_s < math.inf:
            raise ValueError("idle_timeout_s must be None or a positive finite number")
        self.content = content
        self.idle_timeout_s = idle_timeout_s
        self.failure: Exception | None = None

    async def __anext__(self) -> bytes:
        self.failure = None
        try:
            if self.idle_timeout_s is None:
                chunk = await self.content.readany()
            else:
                chunk = await self.read_within(self.idle_timeout_s)
        except Exception as exc:
            self.failure = exc
            raise
        if not chunk:
            raise StopAsyncIteration
        return chunk

    async def read_within(self, idle_timeout_s: float) -> bytes:
        """The next non-empty chunk, or no bytes at the end of the body. ``TimeoutError`` when neither arrives in
        ``idle_timeout_s`` seconds."""
        limit = asyncio.timeout(idle_timeout_s)
        try:
            async with limit:
                return await self.content.readany()
        except TimeoutError as exc:
            if not limit.expired():
                raise
            # A loop that stood still sees the end of the limit together with what arrived before it.
            chunk = self.content.read_nowait()
            if chunk or self.content.is_eof():
                return chunk
            # A converted call shows this text to its client; asyncio's own error has none.
            raise TimeoutError(f"the provider's stream sent nothing for {idle_timeout_s:g} seconds") from exc


class HttpInferenceHandler(InferenceHandler):
    """POST native inference requests to an HTTP provider.

    UpstreamRequestHeaders implementations provide artifact identity, provider
    authentication, or deployment-specific headers.

    ``inference`` returns the provider's JSON object. A provider status of 300 or more, after redirects, raises
    ``UpstreamStatusError`` with that status, the provider's ``Retry-After`` wait (``retry_after_seconds``) and the
    limit that its reply names (``upstream_limit``); the handler sends each request once. A successful status
    whose body is not one JSON object raises ``UpstreamStatusError`` with status 502 and ``is_unusable_answer``,
    since the provider failed and not the caller.
    ``connections`` is the inference service's shared session (``ProviderConnections``, set by ``use_connections``),
    or None. A call goes through that session when it is open on the running event loop, else through the session of
    ``REQUEST_PROVIDER_CONNECTIONS`` when that one is, else through a session that the call makes and closes. Each
    call keeps its own timeout of ``timeout_s`` seconds. A call on an idle connection of the shared pool that fails
    with ``ServerDisconnectedError`` or ``ClientOSError`` before its response headers arrive is sent once more
    (``send``), unless ``REQUEST_SENDS_ONCE`` is True; no call is sent again after its headers arrived.
    ``inference_stream`` owns its provider response, and a session of its own, until it returns: on any failure or
    cancellation before then it releases them and re-raises. The returned ``InferenceStream`` then owns them, and its
    ``close`` releases the response, which gives a completely read connection back to the shared session, and closes
    a session of its own.
    ``native_apis`` are the dialects that the provider is known to serve (``InferenceHandler.native_apis``), or None.

    ``connect_timeout_s`` is None or the positive seconds of one attempt to open a connection: the TCP connect, which
    can try several addresses of the host at once, and the TLS handshake. It does not count the DNS lookup or the wait
    for a free connection of the pool. A host with several addresses can get several attempts, each with this limit.
    When the last attempt times out, the call raises ``aiohttp.ConnectionTimeoutError``.
    ``stream_idle_timeout_s`` is None or the positive seconds that a read of an open stream waits for the next bytes; a
    longer silence raises ``TimeoutError``. It starts after the response headers, so ``timeout_s`` alone limits a
    buffered call and the wait for the headers of a stream: a provider sends nothing before a buffered generation ends.
    For a provider that sends its headers before its first token, the value must exceed the longest time to the first
    token. ``timeout_s`` still limits the whole call. ``allow_redirects`` False makes a redirect an
    ``UpstreamStatusError`` with status 502. ``call_policy`` is the ``UpstreamCallPolicy`` of the calls, or None to
    start each call at once.
    """

    def __init__(
        self,
        upstream_url: str,
        *,
        request_headers: UpstreamRequestHeaders | None = None,
        timeout_s: float = 300.0,
        error_label: str = "inference upstream",
        native_apis: tuple[str, ...] | None = None,
        connect_timeout_s: float | None = None,
        stream_idle_timeout_s: float | None = None,
        allow_redirects: bool = True,
        call_policy: UpstreamCallPolicy | None = None,
    ) -> None:
        upstream = upstream_url.rstrip("/")
        if not upstream:
            raise ValueError("upstream_url must be non-empty")
        if not timeout_s > 0:
            raise ValueError("timeout_s must be positive")
        if connect_timeout_s is not None and not 0 < connect_timeout_s < math.inf:
            raise ValueError("connect_timeout_s must be None or a positive finite number")
        if stream_idle_timeout_s is not None and not 0 < stream_idle_timeout_s < math.inf:
            raise ValueError("stream_idle_timeout_s must be None or a positive finite number")
        self._upstream_url = upstream
        self._request_headers = request_headers if request_headers is not None else ArtifactRequestHeaders()
        self._timeout_s = timeout_s
        self._error_label = error_label
        self._native_apis = native_apis
        self.connect_timeout_s = connect_timeout_s
        self.stream_idle_timeout_s = stream_idle_timeout_s
        self.allow_redirects = allow_redirects
        self.call_policy = call_policy
        self.connections: ProviderConnections | None = None

    @property
    def native_apis(self) -> tuple[str, ...] | None:
        return self._native_apis

    def use_connections(self, connections: ProviderConnections) -> None:
        self.connections = connections

    @classmethod
    def from_config(
        cls, upstream_url: str, *, model_path: str, timeout_s: float, **config: Any
    ) -> HttpInferenceHandler:
        """Build a plain HTTP handler; model_path is for tokenizer-aware subclasses."""
        if config:
            raise ValueError(f"default HTTP inference handler does not accept config keys: {sorted(config)}")
        return cls(upstream_url, timeout_s=timeout_s)

    def post_arguments(self, artifact: InferenceArtifact | None, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """The keyword arguments of one ``session.post`` call: the upstream URL of ``path``, ``payload`` as JSON,
        ``allow_redirects``, and the headers for ``artifact``, or only the provider's headers without one."""
        headers = (
            self._request_headers.external_headers(path)
            if artifact is None
            else self._request_headers.headers(artifact, path)
        )
        return {
            "url": f"{self._upstream_url}{path}",
            "json": payload,
            "headers": dict(headers),
            "allow_redirects": self.allow_redirects,
        }

    def status_error(self, status: int, body: str, retry_after: str | None = None) -> UpstreamStatusError:
        """The error of a provider's answer with ``status``, 300 or more, the text ``body`` and the ``Retry-After``
        header value. A redirect that the handler did not follow is the provider's failure, with status 502."""
        # Only the wait of the header leaves the reply: no other provider header reaches the error.
        wait_seconds = retry_after_seconds(retry_after, time.time())
        return UpstreamStatusError(
            f"{self._error_label} returned {status}: {body[:400]}",
            status=status if status >= 400 else 502,
            retry_after_seconds=wait_seconds,
            limit=upstream_limit(status, body, retry_after=wait_seconds),
        )

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json(path, payload, artifact=artifact)

    async def send(self, session: aiohttp.ClientSession, arguments: Mapping[str, Any]) -> aiohttp.ClientResponse:
        """The response of a POST of ``arguments`` through ``session``, once its headers arrive. The call, its
        response headers and body take at most ``timeout_s`` seconds in all.

        A call that took an idle connection from the pool of a ``ProviderConnections`` session (``ConnectionUse``)
        and fails with ``ServerDisconnectedError`` or ``ClientOSError`` before its response headers arrive is sent
        once more, on another connection, within the time left. A server that closes an idle kept-alive connection as
        a call starts has not read the call. A call on a new connection, a call that followed a redirect, and a call
        through a session without that pool are not sent again: a provider may have read it. A call while
        ``REQUEST_SENDS_ONCE`` is True is not sent again either: the server may have read it before it closed, and
        the call must not run twice. Any other failure, and a failure of the second send, propagates.
        """
        deadline = time.monotonic() + self._timeout_s
        use = ConnectionUse()
        try:
            return await session.post(
                **arguments,
                timeout=aiohttp.ClientTimeout(total=self._timeout_s, sock_connect=self.connect_timeout_s),
                trace_request_ctx=use,
            )
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError):
            remaining_seconds = deadline - time.monotonic()
            if not use.reused or use.redirected or remaining_seconds <= 0 or REQUEST_SENDS_ONCE.get():
                raise
        return await session.post(
            **arguments, timeout=aiohttp.ClientTimeout(total=remaining_seconds, sock_connect=self.connect_timeout_s)
        )

    def _shared_session(self) -> aiohttp.ClientSession | None:
        shared = None if self.connections is None else self.connections.session_on_running_loop()
        if shared is not None:
            return shared
        scoped = REQUEST_PROVIDER_CONNECTIONS.get()
        return None if scoped is None else scoped.session_on_running_loop()

    async def open_call(
        self,
        scope: AsyncExitStack[bool | None],
        artifact: InferenceArtifact | None,
        path: str,
        payload: dict[str, Any],
        *,
        auto_decompress: bool,
    ) -> aiohttp.ClientResponse:
        """Admit one call and send it (``send``). ``scope`` then holds the scope of ``call_policy`` and, without a
        shared session, the session of this call; it closes the session first. The caller owns the response. Without
        ``auto_decompress`` the call asks for an answer without a content encoding."""
        if self.call_policy is not None:
            await scope.enter_async_context(self.call_policy.admit(artifact, path))
        session = self._shared_session()
        if session is None:
            session = await scope.enter_async_context(aiohttp.ClientSession())
        # The headers are made after the admission, whose wait can outlive a credential.
        arguments = {**self.post_arguments(artifact, path, payload), "auto_decompress": auto_decompress}
        if not auto_decompress:
            others = {name: value for name, value in arguments["headers"].items() if name.lower() != "accept-encoding"}
            arguments["headers"] = {**others, "Accept-Encoding": "identity"}
        return await self.send(session, arguments)

    async def post_json(
        self, path: str, payload: dict[str, Any], *, artifact: InferenceArtifact | None = None
    ) -> dict[str, Any]:
        """POST to the provider. External models omit the Reef artifact."""
        async with AsyncExitStack() as scope:
            async with await self.open_call(scope, artifact, path, payload, auto_decompress=True) as response:
                if response.status >= 300:
                    # An error body that is not UTF-8 keeps the provider's status, as a stream's error body does.
                    body = (await response.read()).decode(errors="replace")
                    raise self.status_error(response.status, body, response.headers.get("Retry-After"))
                try:
                    value = await response.json()
                except (aiohttp.ContentTypeError, ValueError) as exc:
                    # A successful status with an unreadable body is the provider's failure, not the caller's.
                    raise UpstreamStatusError(
                        f"{self._error_label} returned a body that is not JSON", status=502, is_unusable_answer=True
                    ) from exc
            if not isinstance(value, dict):
                raise UpstreamStatusError(
                    f"{self._error_label} response must be a JSON object", status=502, is_unusable_answer=True
                )
            return value
        raise RuntimeError(SUPPRESSED_CALL_ERROR)

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        return await self.post_stream(path, payload, artifact=artifact)

    async def post_stream(
        self, path: str, payload: dict[str, Any], *, artifact: InferenceArtifact | None = None
    ) -> InferenceStream:
        """Open the provider stream. Its owner closes it after consuming or cancelling it.

        Reef and its clients read the events as they arrive, so the call asks for a stream without a content encoding,
        whatever the deployment's headers say. A provider that compresses it all the same raises
        ``UpstreamStatusError`` with status 502 and ``is_unusable_answer``."""
        async with AsyncExitStack() as scope:
            response = await self.open_call(scope, artifact, path, payload, auto_decompress=False)
            # A stream read to its end gives its connection back to the pool; any other closes its connection.
            scope.callback(response.release)
            if response.status >= 300:
                body = error_text(await response.read(), response.headers.get("Content-Encoding"))
                raise self.status_error(response.status, body, response.headers.get("Retry-After"))
            encodings = ",".join(response.headers.getall("Content-Encoding", ())).lower().split(",")
            if any(encoding.strip() not in {"", "identity"} for encoding in encodings):
                raise UpstreamStatusError(
                    f"{self._error_label} compressed a stream that was asked for without compression",
                    status=502,
                    is_unusable_answer=True,
                )
            # The stream owns the call from here on: its close leaves the scope.
            stream_scope = scope.pop_all()
            chunks = UpstreamChunks(response.content, self.stream_idle_timeout_s)

            async def close() -> None:
                failure = chunks.failure
                if failure is None:
                    await stream_scope.__aexit__(None, None, None)
                else:
                    # A policy written as a generator sets this traceback on the error, which the reader still holds.
                    await stream_scope.__aexit__(type(failure), failure, failure.__traceback__)

            return InferenceStream(
                status=response.status,
                headers={
                    decode_header_value(name): decode_header_value(value)
                    for name, value in response.headers.items()
                    if decode_header_value(name).lower() not in HOP_BY_HOP_HEADERS
                },
                chunks=chunks,
                close=close,
            )
        raise RuntimeError(SUPPRESSED_CALL_ERROR)


def error_text(body: bytes, content_encoding: str | None) -> str:
    """The text of a provider's error body that a session read without decompressing it (``post_stream``).

    A ``gzip`` or ``deflate`` body is decompressed first, so the provider's message reaches the caller: a client maps
    a known message, such as a context that is too long, to its own error. Another encoding, and a body that does not
    decompress, stay as they are. Undecodable bytes are replaced."""
    encoding = (content_encoding or "").strip().lower()
    try:
        if encoding == "gzip":
            body = gzip.decompress(body)
        elif encoding == "deflate":
            body = zlib.decompress(body)
    except (OSError, EOFError, zlib.error):
        pass
    return body.decode(errors="replace")


# -- Proxy runtime ------------------------------------------------------------


class InferenceProxyRuntime(InferenceRuntime):
    """Inference runtime that wraps an HTTP inference handler.

    Returned by the ``inference_proxy`` runtime type, for a deployment that trains no weights.
    Holds an HttpInferenceHandler with provider-native auth
    and exposes it via inference_handler, which forwards each request to the
    provider in its native format. It binds no weights: nothing ties a Reef
    artifact to what the provider serves under ``model_path``. So
    ``served_artifact`` gives no route for any artifact, and
    ``activate_checkpoint`` refuses every snapshot whose weights the runtime
    would load. A snapshot without a weight component, such as a record-only or
    harness snapshot, routes to the provider's model (``endpoint_model_name``).
    """

    def __init__(
        self,
        *,
        model_path: str = "",
        base_url: str,
        api_key: str | None = None,
        api: str | None = None,
        apis: Sequence[str] | None = None,
        inference_timeout_s: float = 300.0,
    ) -> None:
        super().__init__(base_url=base_url, inference_timeout_s=inference_timeout_s)
        self._apis = normalize_provider_apis(api=api, apis=apis, label="inference proxy api")
        self._api = self._apis[0]
        self._model_path = model_path
        self._api_key = api_key
        self._inference_handler = HttpInferenceHandler(
            self.base_url,
            request_headers=ProviderRequestHeaders(api_key) if api_key else None,
            timeout_s=self.inference_timeout_s,
            error_label="inference provider",
            native_apis=None if apis is None else self._apis,
        )

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def provider_key(self) -> str | None:
        return self._api_key

    @property
    def api(self) -> str:
        """The provider's primary API dialect (``openai``, ``responses``, or
        ``anthropic``). The proxy forwards whatever path a client calls; this
        tells single-dialect callers which dialect to speak."""
        return self._api

    @property
    def apis(self) -> tuple[str, ...]:
        """The API dialects the upstream proxy endpoint serves, in preference order, starting with ``api``."""
        return self._apis

    @property
    def client_apis(self) -> tuple[str, ...]:
        native = self._inference_handler.native_apis
        return self._apis if native is None else converted_apis(native)

    @property
    def inference_handler(self) -> InferenceHandler:
        return self._inference_handler

    def activate_checkpoint(self, artifact: Artifact, *, scenario: str | None = None) -> str:
        """Refuse the snapshot with ``ValueError``: the proxy loads no weights, so its provider's model would answer
        under the snapshot's artifact ID. The refusal does not change on a retry, so a startup fails for good."""
        raise ValueError(
            f"an inference proxy loads no weights, so it cannot serve the weights of artifact {artifact.artifact_id}; "
            "serve weight snapshots with a runtime that loads them"
        )

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        """None for every artifact: the proxy binds no artifact's weights to the provider's model."""
        return None

    def endpoint_model_name(self, scenario: str, model: str | None = None) -> str | None:
        """The provider's model for a snapshot without weights: the scenario's ``model``, else ``served_model_name``
        (by default ``model_path``); None when neither names one. The provider gets each request under that name."""
        return model or self.served_model_name(scenario) or None


@dataclass(frozen=True)
class InferenceProxySettings:
    """Connection configuration owned by the inference proxy adapter.

    Values: ``base_url`` is a non-empty provider base URL; ``api`` is None or one of ``PROVIDER_APIS``;
    ``apis`` is a tuple of supported dialects from ``PROVIDER_APIS`` (empty when unset, in which case ``api`` or
    ``openai`` applies alone); ``timeout_s`` > 0. Purpose: ``InferenceProxyRuntimeFactory`` parses and builds
    an ``InferenceProxyRuntime`` from it.
    """

    base_url: str = config_option("", help="Inference provider base URL.")
    api: str | None = config_option(None, help="Primary provider API format.")
    apis: tuple[str, ...] = config_option((), help="Supported provider API formats, in preference order.")
    api_key: str | None = config_option(None, help="Provider credential.")
    api_key_env: str | None = config_option(None, help="Environment variable containing the provider credential.")
    timeout_s: float = config_option(300.0, help="Inference request timeout in seconds.")

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValueError("runtime.base_url must be a non-empty string")
        if self.timeout_s <= 0:
            raise ValueError("runtime.timeout_s must be positive")
        normalize_provider_apis(api=self.api, apis=self.apis or None, label="runtime.api")


class InferenceProxyRuntimeFactory(RuntimeFactory):
    """Build an :class:`InferenceProxyRuntime` from a runtime config section."""

    kind = "inference_proxy"

    def config_type(self) -> type:
        return InferenceProxySettings

    def __call__(
        self,
        config: Mapping[str, Any],
        model_path: str,
        environ: Mapping[str, str],
    ) -> InferenceRuntime:
        configured_apis = config["apis"]
        return InferenceProxyRuntime(
            model_path=model_path,
            base_url=config_string(config, "base_url"),
            api_key=config_secret(config, environ, "api_key", "api_key_env"),
            api=config["api"],
            apis=configured_apis or None,
            inference_timeout_s=config["timeout_s"],
        )


def resolve_proxy_runtime(
    values: Mapping[str, str],
    runtime: InferenceRuntime | None,
) -> InferenceRuntime | None:
    """Prefer an injected runtime, else build a proxy from environment values.

    Construction goes through the runtime registry's ``inference_proxy`` kind,
    the same factory the YAML config path uses.
    """
    if runtime is not None:
        return runtime
    base_url = _env_value(values, "REEF_UPSTREAM_URL")
    if base_url is None:
        return None
    config: dict[str, object] = {"type": "inference_proxy", "base_url": base_url}
    api_key = _env_value(values, "REEF_UPSTREAM_API_KEY")
    if api_key is not None:
        config["api_key"] = api_key
    api = _env_value(values, "REEF_UPSTREAM_API")
    if api is not None:
        config["api"] = api
    apis_raw = _env_value(values, "REEF_UPSTREAM_APIS")
    if apis_raw is not None:
        config["apis"] = [entry.strip() for entry in apis_raw.split(",") if entry.strip()]
    timeout_raw = _env_value(values, "REEF_INFERENCE_TIMEOUT_S")
    if timeout_raw is not None:
        config["timeout_s"] = float(timeout_raw)
    built = RuntimeRegistry().build(config, model_path="", environ=values)
    if not isinstance(built, InferenceRuntime):
        raise TypeError("inference proxy factory must return an InferenceRuntime")
    return built


def _env_value(values: Mapping[str, str], name: str) -> str | None:
    return values.get(name, "").strip() or None


__all__ = [
    "ArtifactRequestHeaders",
    "HttpInferenceHandler",
    "InferenceProxyRuntime",
    "InferenceProxyRuntimeFactory",
    "InferenceProxySettings",
    "ProviderRequestHeaders",
    "UpstreamCallPolicy",
    "UpstreamRequestHeaders",
    "artifact_identity_headers",
    "resolve_proxy_runtime",
    "retry_after_seconds",
    "upstream_limit",
]
