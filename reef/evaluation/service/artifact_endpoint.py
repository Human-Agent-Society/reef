"""A loopback endpoint that answers model calls from one artifact, for the rollouts that evaluate it.

An artifact evaluation runs its rollouts against an artifact that the scenario may not serve. A runtime that
answers each call from the artifact that the call names (``InferenceRuntime.serves_any_artifact``) can
answer them without loading the artifact: ``ArtifactEndpoint`` hands each call to the runtime's handler with that
artifact, under the runtime's inference admission. Reef's serving takes no part, and no call is a record.

The endpoint reads each call whole and answers it whole, so no output of a call reaches the agent before the
answer. So this endpoint, and no other layer of the evaluation, sends a call again that a provider's rate limit
refused (``ArtifactEndpoint.answer``). The endpoints of one process share the waits after rate limits
(``ProviderCooldowns``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import math
import random
import threading
import time
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Coroutine, Mapping
from contextlib import AbstractContextManager, nullcontext
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from reef_client.provider_protocol import MODEL_CALL_ROUTES

from reef.artifact.artifact import Artifact
from reef.core.errors import InferenceUnavailableError, ReefError, UpstreamLimit, UpstreamStatusError
from reef.core.evaluation import EvaluationCall, EvaluationTrajectory
from reef.core.serving import ServedArtifact
from reef.inference.connections import REQUEST_PROVIDER_CONNECTIONS, ProviderConnections
from reef.inference.contracts import (
    REQUEST_SESSION_KEY,
    InferenceAdmissionHandle,
    InferenceArtifact,
    InferenceHandler,
    InferenceRuntime,
    InferenceStream,
)
from reef.inference.http import upstream_limit

logger = logging.getLogger(__name__)

#: The most tries of one call that a provider's rate limit refuses (``UpstreamLimit.RATE``), the first one included.
RATE_LIMIT_TRIES = 5
#: The latest start of a try, in seconds after the call arrived. The runtime's ``inference_timeout_s`` from the call's
#: arrival also bounds every try. The endpoint makes no wait that ends later: it answers at once.
RATE_LIMIT_SECONDS = 60.0
#: The wait before the second try, in seconds. Each later wait doubles, up to ``RATE_LIMIT_MAX_WAIT_SECONDS``. Each
#: wait is a random 50 % to 100 % of that, so that the rollouts that one limit refused do not try again together.
RATE_LIMIT_FIRST_WAIT_SECONDS = 1.0
RATE_LIMIT_MAX_WAIT_SECONDS = 16.0
#: The HTTP statuses and bounded jittered retry parameters for transient upstream failures (provider 502/503/504 and
#: exact body-read EOF/disconnect errors before any bytes are sent to the caller).
TRANSIENT_HTTP_STATUSES = (502, 503, 504)
TRANSIENT_ERROR_TRIES = 4
#: The latest start of a transient retry, in seconds after the call arrived, matching ``RATE_LIMIT_SECONDS``.
TRANSIENT_RETRY_SECONDS = 60.0
TRANSIENT_FIRST_WAIT_SECONDS = 1.0
TRANSIENT_MAX_WAIT_SECONDS = 16.0
#: Minimum time left before ``inference_timeout_s`` to start another transient retry; skips a doomed retry that would
#: otherwise time out and hide the previous transient refusal.
TRANSIENT_MIN_RETRY_WINDOW_SECONDS = 1.0
TRANSIENT_TRANSPORT_ERRORS = (
    aiohttp.ClientPayloadError,
    aiohttp.ServerDisconnectedError,
    IncompleteRead,
    ConnectionResetError,
    EOFError,
)
#: How often, in seconds, a wait between two tries checks whether the endpoint closed.
CLOSE_CHECK_SECONDS = 0.1
#: The HTTP statuses of a refusal that can name a limit: access, payment, a spending cap and a rate limit.
REFUSAL_STATUSES = (401, 402, 403, 429)
#: The error of a call that came after its rollout ended, with no provider refusal before.
CLOSED_ERROR = "the evaluation endpoint closed: its rollout ended"

#: The request fields that ask an engine for the sampled tokens' log probabilities and token IDs, by route. Chat
#: Completions takes OpenAI's ``logprobs`` and the ``return_token_ids`` of vLLM, SGLang and Reef's own handlers, with
#: SGLang's ``return_prompt_token_ids``. Anthropic Messages has no such fields: Reef's token-native handlers take the
#: same two as an extension. OpenAI Responses asks for log probabilities in ``include``.
LOG_PROB_FIELDS: dict[str, dict[str, Any]] = {
    "/v1/chat/completions": {"logprobs": True, "return_token_ids": True, "return_prompt_token_ids": True},
    "/v1/messages": {"logprobs": True, "return_token_ids": True},
}
RESPONSES_LOG_PROBS = "message.output_text.logprobs"


def log_prob_request(path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """The call ``payload`` to ``path``, one of ``MODEL_CALL_ROUTES``, that also asks for log probabilities and token
    IDs: the fields of ``LOG_PROB_FIELDS`` over the caller's, or for ``/v1/responses`` ``RESPONSES_LOG_PROBS`` added
    to its ``include``. The other fields keep the caller's values."""
    if path != "/v1/responses":
        return {**payload, **LOG_PROB_FIELDS[path]}
    include = payload.get("include")
    included = list(include) if isinstance(include, list) else []
    return {**payload, "include": included if RESPONSES_LOG_PROBS in included else [*included, RESPONSES_LOG_PROBS]}


def refusal_limit(status: int, body: Mapping[str, Any] | None) -> UpstreamLimit | None:
    """The limit that refused a call that an ``ArtifactEndpoint`` answered with ``status`` and the JSON object ``body``
    (None for any other body).

    Only a status of ``REFUSAL_STATUSES`` names a limit: the ``UpstreamLimit`` whose value is the error's ``code``.
    Without that code, as an older endpoint answered, a 429 is ``RATE``, a 402 ``PAYMENT``, a 401 ``ACCESS`` and a 403
    None. Any other answer is None, also a 200 or a 5xx whose body has such an error ``code``.
    """
    if status not in REFUSAL_STATUSES:
        return None
    error = body.get("error") if body is not None else None
    code = error.get("code") if isinstance(error, Mapping) else None
    if isinstance(code, str) and code in {limit.value for limit in UpstreamLimit}:
        return UpstreamLimit(code)
    return {429: UpstreamLimit.RATE, 402: UpstreamLimit.PAYMENT, 401: UpstreamLimit.ACCESS}.get(status)


def call_limit(refusal: UpstreamStatusError) -> UpstreamLimit | None:
    """The limit of a handler's refusal: the handler's own, else the default of its status and ``Retry-After``
    (``upstream_limit``), as for an older handler that names none. Only a status of ``REFUSAL_STATUSES`` has one. A
    403 has only the handler's own limit, because only its body tells a refused key from refused content."""
    if refusal.status not in REFUSAL_STATUSES:
        return None
    if refusal.limit is not None or refusal.status == 403:
        return refusal.limit
    return upstream_limit(refusal.status, "", retry_after=refusal.retry_after_seconds)


class ProviderCooldowns:
    """The waits after rate limits, by route, that the evaluation calls of one process share.

    Values: ``until`` maps ``(id(handler), model)`` of each route that waits to a weak reference to the handler and
    the ``time.monotonic()`` time at which the wait ends. The weak reference keeps no handler or credential alive, and
    gives no wait to a new handler that got a dead one's ``id``. The handler holds one provider address and credential,
    so a route names no secret. ``hold`` drops each wait that ended or whose handler is gone; ``lock`` guards
    ``until``. Purpose: ``LocalCandidateEndpoints`` gives one to each ``ArtifactEndpoint`` that it opens. Each try
    reads its route's wait (``resume_at``), and each rate limit's refusal extends it (``hold``).
    """

    def __init__(self) -> None:
        self.until: dict[tuple[int, str], tuple[weakref.ref[InferenceHandler], float]] = {}
        self.lock = threading.Lock()

    def resume_at(self, handler: InferenceHandler, model: str) -> float:
        """The ``time.monotonic()`` time at which the wait of the route ``(handler, model)`` ends; 0.0 for a route
        that never waited."""
        with self.lock:
            entry = self.until.get((id(handler), model))
        return entry[1] if entry is not None and entry[0]() is handler else 0.0

    def hold(self, handler: InferenceHandler, model: str, until: float) -> None:
        """Make the route ``(handler, model)`` wait at least until the ``time.monotonic()`` time ``until``, and drop
        each wait that ended or whose handler is gone."""
        now = time.monotonic()
        key = (id(handler), model)
        with self.lock:
            self.until = {
                other: entry for other, entry in self.until.items() if entry[1] > now and entry[0]() is not None
            }
            current = self.until.get(key)
            if current is None or current[0]() is not handler or current[1] < until:
                self.until[key] = (weakref.ref(handler), until)


class OpenedStream:
    """An answer of the candidate's engine that the endpoint relays as it comes.

    Values: ``stream`` is the handler's open stream, and ``admission`` the runtime's inference admission that the call
    holds until the stream ends. Purpose: ``ArtifactEndpoint.answer`` gives one for a call that asks for a stream, and
    the endpoint's server relays its chunks and then closes it, which ends the stream and releases the admission.
    """

    def __init__(self, stream: InferenceStream, admission: InferenceAdmissionHandle) -> None:
        self.stream = stream
        self.admission: InferenceAdmissionHandle | None = admission

    async def prefetch_first_chunk(self, timeout_seconds: float | None) -> OpenedStream:
        """Read the first chunk of ``self.stream`` before headers are sent to the client so an early EOF or disconnect
        can still be retried. Keeps ``self.stream`` and its recording fields intact, replacing only ``chunks``."""
        iterator = aiter(self.stream.chunks)
        try:
            reading = anext(iterator)
            first = await (
                reading if timeout_seconds is None else asyncio.wait_for(reading, max(timeout_seconds, 0.0))
            )
        except StopAsyncIteration:
            self.stream.chunks = iterator
            return self

        async def prefetched_chunks() -> AsyncIterator[bytes]:
            yield first
            async for chunk in iterator:
                yield chunk

        self.stream.chunks = prefetched_chunks()
        return self

    async def close(self) -> None:
        try:
            await self.stream.close()
        finally:
            if self.admission is not None:
                self.admission.release()
                self.admission = None


class ArtifactEndpoint:
    """An OpenAI endpoint on loopback that answers every call from ``artifact`` with ``runtime``'s handler.

    Values: ``runtime`` is an ``InferenceRuntime`` that serves artifacts on request, and ``artifact``
    the materialized artifact that every call samples. ``served`` is the value that reaches an engine that answers
    for the artifact, or None for the runtime's own handler. A call to a path outside ``MODEL_CALL_ROUTES`` gets 404, a
    body that is not a JSON object 400, a runtime that admits no call 503, a handler refusal its own status, and
    any other handler failure 502 with the reason. A call that a rate limit refused is sent again (``answer``). A call
    whose body asks for a stream (``"stream": true``) gets the engine's own stream as it comes, its bytes unchanged
    (``InferenceHandler.inference_stream``); a handler with no stream of its own gives its JSON answer as one piece.
    With ``log_probs``, each call asks the engine for log probabilities and token IDs (``log_prob_request``); the engine
    must accept those fields, as Reef's token-native handlers and SGLang's and vLLM's OpenAI servers do.
    ``cooldowns`` holds the rate-limit waits that this endpoint shares with others, or its own when None.
    ``session_key`` is the session key of every call, which the handler reads (``REQUEST_SESSION_KEY``), or None. ``closed`` is
    set from the exit on, so that no call waits or is sent after its rollout ended. Purpose: the artifact
    evaluation service points its rollouts at ``url``. Use it as a context manager: it binds its loopback port and sets
    ``url`` when it is entered, and closes the port when it exits. Raise ``ValueError`` at construction when the
    runtime cannot serve ``artifact`` on request.
    """

    def __init__(
        self,
        runtime: InferenceRuntime,
        artifact: Artifact,
        served: ServedArtifact | None = None,
        *,
        log_probs: bool = False,
        cooldowns: ProviderCooldowns | None = None,
        session_key: str | None = None,
    ) -> None:
        if not runtime.serves_any_artifact:
            raise ValueError(f"the runtime serves only its current artifact, not {artifact.ref.revision!r}")
        self.runtime = runtime
        self.artifact = artifact
        self.served = served
        self.log_probs = log_probs
        self.cooldowns = ProviderCooldowns() if cooldowns is None else cooldowns
        self.session_key = session_key
        self.server: ThreadingHTTPServer | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._connections = ProviderConnections()
        self._inflight_lock = threading.Lock()
        self._inflight_count = 0
        self._inflight_futures: set[concurrent.futures.Future[Any]] = set()
        self._inflight_tasks: set[asyncio.Task[Any]] = set()
        self._inflight_done = threading.Event()
        self._inflight_done.set()
        self.url = ""
        self.closed = threading.Event()

    async def answer(self, path: str, payload: dict[str, Any]) -> tuple[int, Mapping[str, Any] | OpenedStream]:
        """The status and the body that answer the call ``payload`` to ``path``: for a call that asks for a stream,
        an ``OpenedStream`` with status 200, which the caller relays and closes.

        Each try waits first for its route (``ProviderCooldowns``). A call that a rate limit refused
        (``UpstreamLimit.RATE``) is sent again unchanged, after a jittered wait that doubles from
        ``RATE_LIMIT_FIRST_WAIT_SECONDS`` and is never shorter than the provider's ``Retry-After``; that wait also
        holds the route. Rate-limit tries start at most ``RATE_LIMIT_TRIES`` times, within ``RATE_LIMIT_SECONDS`` and
        the runtime's ``inference_timeout_s`` of the call's arrival; a try after a wait gets only the time left, also
        when its admission comes late (``call_handler``). A transient upstream status in ``TRANSIENT_HTTP_STATUSES``
        (502, 503, 504, except an ``is_unusable_answer`` error) or a body-read EOF/disconnect in
        ``TRANSIENT_TRANSPORT_ERRORS`` before any bytes reach the caller retries at most ``TRANSIENT_ERROR_TRIES``
        times after ``max(retry_after_seconds or 0.0, backoff_seconds)``, within ``TRANSIENT_RETRY_SECONDS`` and
        ``inference_timeout_s`` (skipping a retry that would leave less than ``TRANSIENT_MIN_RETRY_WINDOW_SECONDS``),
        without holding ``ProviderCooldowns`` for peer calls. When a wait would pass these limits, or a transient
        retry times out, the endpoint returns the last refusal (``refused``) or transport error at once. It sends no
        other failure again. The error body of a refusal names the limit as its ``code`` (``call_limit``). No try
        starts once ``closed`` is set: the call then gets its last refusal, or 503 with ``CLOSED_ERROR`` when the
        provider refused none.
        """
        if self.log_probs:
            payload = log_prob_request(path, payload)
        streams = payload.get("stream") is True
        try:
            handler, sent = self.route(payload)
        except ValueError as exc:
            return 502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}}
        model = str(sent.get("model", ""))
        arrived = time.monotonic()
        latest_start = arrived + RATE_LIMIT_SECONDS
        transient_latest_start = arrived + TRANSIENT_RETRY_SECONDS
        deadline = arrived + self.runtime.inference_timeout_s
        refusal: UpstreamStatusError | None = None
        limit: UpstreamLimit | None = None
        transport_error: Exception | None = None
        refused_at = own_resume_at = arrived
        rate_tries, rate_wait_seconds = 0, RATE_LIMIT_FIRST_WAIT_SECONDS
        transient_tries, transient_wait_seconds = 0, TRANSIENT_FIRST_WAIT_SECONDS
        total_tries, waited, waiting_on_rate_limit = 0, False, False
        while True:
            route_resume_at = self.cooldowns.resume_at(handler, model)
            resume_at = max(own_resume_at, route_resume_at)
            rate_bounded = waiting_on_rate_limit or route_resume_at > own_resume_at
            start_limit = latest_start if rate_bounded else transient_latest_start
            if resume_at > time.monotonic():
                too_late = resume_at > start_limit or resume_at >= deadline
                too_short = not rate_bounded and deadline - resume_at < TRANSIENT_MIN_RETRY_WINDOW_SECONDS
                if too_late or too_short:
                    break
                waited = True
                while not self.closed.is_set() and (left_seconds := resume_at - time.monotonic()) > 0:
                    await asyncio.sleep(min(left_seconds, CLOSE_CHECK_SECONDS))
                if self.closed.is_set():
                    break
                # Read the route again: another call can have made it wait longer.
                continue
            now = time.monotonic()
            plain_first_try = total_tries == 0 and not waited
            # The rollout can have ended, and the loop can wake late: check both just before each try.
            if self.closed.is_set() or (
                not plain_first_try
                and (
                    now > start_limit
                    or now >= deadline
                    or (not rate_bounded and deadline - now < TRANSIENT_MIN_RETRY_WINDOW_SECONDS)
                )
            ):
                break
            total_tries += 1
            bounds = None if plain_first_try else (start_limit, deadline)
            try:
                reply = await self.call_handler(handler, path, sent, bounds, streams=streams)
            except InferenceUnavailableError as exc:
                return 503, {"error": {"message": str(exc)}}
            except UpstreamStatusError as exc:
                refusal, limit, transport_error, refused_at = exc, call_limit(exc), None, time.monotonic()
            except TRANSIENT_TRANSPORT_ERRORS as exc:
                transport_error, refusal, limit, refused_at = exc, None, None, time.monotonic()
            except TimeoutError as exc:
                if transient_tries > 0 and not waiting_on_rate_limit:
                    break
                return 502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}}
            except (ValueError, OSError, aiohttp.ClientError) as exc:
                return 502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}}
            else:
                if reply is None:
                    # The try sent nothing: the rollout ended, or its time ran out while it waited for its admission.
                    break
                return 200, reply
            if limit is UpstreamLimit.RATE:
                rate_refusal = refusal
                if rate_refusal is None:
                    break
                rate_tries += 1
                waiting_on_rate_limit = True
                # The route waits for the later of the jittered backoff and the provider's Retry-After, also after the
                # last try, so that no peer call reaches the provider before it.
                backoff_seconds = rate_wait_seconds * random.uniform(0.5, 1.0)
                own_resume_at = refused_at + max(rate_refusal.retry_after_seconds or 0.0, backoff_seconds)
                self.cooldowns.hold(handler, model, own_resume_at)
                rate_wait_seconds = min(2 * rate_wait_seconds, RATE_LIMIT_MAX_WAIT_SECONDS)
                logger.info(
                    "a rate limit refused try %d of a call to artifact %s", rate_tries, self.artifact.artifact_id
                )
                if rate_tries >= RATE_LIMIT_TRIES:
                    break
                continue
            is_transient_status = (
                refusal is not None and not refusal.is_unusable_answer and refusal.status in TRANSIENT_HTTP_STATUSES
            )
            if is_transient_status or transport_error is not None:
                transient_tries += 1
                waiting_on_rate_limit = False
                if transient_tries >= TRANSIENT_ERROR_TRIES:
                    break
                backoff_seconds = transient_wait_seconds * random.uniform(0.5, 1.0)
                provider_wait = 0.0 if refusal is None else (refusal.retry_after_seconds or 0.0)
                wait_seconds = max(provider_wait, backoff_seconds)
                own_resume_at = refused_at + wait_seconds
                transient_wait_seconds = min(2 * transient_wait_seconds, TRANSIENT_MAX_WAIT_SECONDS)
                if (
                    own_resume_at > transient_latest_start
                    or own_resume_at >= deadline
                    or deadline - own_resume_at < TRANSIENT_MIN_RETRY_WINDOW_SECONDS
                ):
                    break
                logger.warning(
                    "transient error on try %d/%d of a call to artifact %s (%s); retrying in %.2f s",
                    transient_tries,
                    TRANSIENT_ERROR_TRIES,
                    self.artifact.artifact_id,
                    transport_error if transport_error is not None else refusal,
                    wait_seconds,
                )
                continue
            break
        if refusal is None and transport_error is None and self.closed.is_set():
            return 503, {"error": {"message": CLOSED_ERROR}}
        if transport_error is not None:
            return 502, {
                "error": {
                    "message": (
                        f"the runtime could not answer from the artifact after {transient_tries} attempts: "
                        f"{transport_error}"
                    )
                }
            }
        return self.refused(refusal, limit, refused_at, handler, model, transient_tries=transient_tries)

    def route(self, payload: dict[str, Any]) -> tuple[InferenceHandler, dict[str, Any]]:
        """The handler that answers the call ``payload``, and the payload that it sends: the runtime's own handler and
        ``payload``, or for ``served`` the runtime's handler of that engine and ``payload`` with the deployment's
        values and the engine's model name. Raise ``ValueError`` when the runtime has no handler of ``served``."""
        if self.served is None:
            return self.runtime.inference_handler, payload
        # A runtime that started the engine in another process has no handler of its own here.
        reached = self.runtime.handler_for(self.served.url)
        if reached is None:
            raise ValueError(f"the runtime has no handler for {self.served.url}")
        # The candidate samples with the deployment's values, as a client's call to a served artifact does.
        body = reached.request_payload(payload, serving_config={})
        return reached, reached.address_model(body, self.served.model_name)

    async def call_handler(
        self,
        handler: InferenceHandler,
        path: str,
        payload: dict[str, Any],
        bounds: tuple[float, float] | None,
        *,
        streams: bool = False,
    ) -> dict[str, Any] | OpenedStream | None:
        """One try: the answer of ``handler`` to ``payload`` at ``path``, under one inference admission of the runtime.
        With ``streams``, the answer is the handler's open stream (``OpenedStream``), which keeps the admission until
        it is closed.

        ``bounds`` is None for a first try without a wait, which keeps the handler's own timeout. A try after a wait
        gives its latest start and its deadline, ``time.monotonic()`` times: it waits for its admission until the
        deadline, and its call ends by then; a stream must open by then. None, with no call, when the rollout ended or
        a bound passed before the admission came. Raise as the admission and the handler do."""
        if bounds is None:
            admission = await self.runtime.acquire_inference()
        else:
            try:
                admission = await asyncio.wait_for(self.runtime.acquire_inference(), bounds[1] - time.monotonic())
            except TimeoutError:
                return None
        held: InferenceAdmissionHandle | None = admission
        try:
            now = time.monotonic()
            if self.closed.is_set() or (bounds is not None and (now > bounds[0] or now >= bounds[1])):
                return None
            # The handler reads the key in this task, or in a copy of its context.
            session = REQUEST_SESSION_KEY.set(self.session_key)
            try:
                artifact = InferenceArtifact.from_artifact(self.artifact)
                if not streams:
                    call = handler.inference(artifact, path, payload)
                    return await (call if bounds is None else asyncio.wait_for(call, bounds[1] - now))
                opening = handler.inference_stream(artifact, path, payload)
                stream = await (opening if bounds is None else asyncio.wait_for(opening, bounds[1] - now))
                opened = OpenedStream(stream, admission)
                held = None
                try:
                    return await opened.prefetch_first_chunk(None if bounds is None else bounds[1] - time.monotonic())
                except BaseException:
                    await opened.close()
                    raise
            finally:
                REQUEST_SESSION_KEY.reset(session)
        finally:
            if held is not None:
                held.release()

    def refused(
        self,
        refusal: UpstreamStatusError | None,
        limit: UpstreamLimit | None,
        refused_at: float,
        handler: InferenceHandler,
        model: str,
        *,
        transient_tries: int = 0,
    ) -> tuple[int, Mapping[str, Any]]:
        """The answer to a call that ``refusal`` refused at the ``time.monotonic()`` time ``refused_at``, for
        ``limit`` (``call_limit``): its ``retry_after_seconds`` is what is left of the provider's ``Retry-After``, in
        whole seconds rounded up. For None, a call that the route ``(handler, model)`` held before its first try, it is
        a 429 whose wait is what is left of the route's wait."""
        until: float | None
        if refusal is None:
            status, limit, until = 429, UpstreamLimit.RATE, self.cooldowns.resume_at(handler, model)
            error: dict[str, Any] = {"message": "Reef holds the calls to this model after a rate limit refused one"}
        else:
            status, wait = refusal.status, refusal.retry_after_seconds
            until = None if wait is None else refused_at + wait
            if status in TRANSIENT_HTTP_STATUSES and transient_tries > 1:
                message = f"{refusal} (after {transient_tries} attempts)"
            else:
                message = str(refusal)
            error = {"message": message}
        if limit is not None:
            error["code"] = limit.value
        if until is not None:
            error["retry_after_seconds"] = math.ceil(max(0.0, until - time.monotonic()))
        return status, {"error": error}

    def __enter__(self) -> ArtifactEndpoint:
        endpoint = self
        self.closed.clear()
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop_ready.set()
            loop.run_forever()

        loop_thread = threading.Thread(target=run_loop, name="reef-artifact-endpoint-loop", daemon=True)
        loop_thread.start()
        loop_ready.wait()
        self._loop = loop
        self._loop_thread = loop_thread
        try:
            asyncio.run_coroutine_threadsafe(self._connections.open(), loop).result(timeout=5.0)
        except BaseException:
            self._stop_loop()
            raise

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                # The Anthropic SDK posts /v1/messages?beta=true: a route is the path without its query.
                route = urlsplit(self.path).path
                if route not in MODEL_CALL_ROUTES:
                    self.reply(404, {"error": {"message": f"no route {self.path}"}})
                    return
                try:
                    payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                except json.JSONDecodeError as exc:
                    self.reply(400, {"error": {"message": f"the request is not JSON: {exc}"}})
                    return
                if not isinstance(payload, dict):
                    self.reply(400, {"error": {"message": "the request is not a JSON object"}})
                    return
                # Check closed state and register this call atomically so __exit__ cannot stop the loop mid-submit.
                with endpoint._inflight_lock:
                    active_loop = endpoint._loop
                    if endpoint.closed.is_set() or active_loop is None or active_loop.is_closed():
                        self.reply(503, {"error": {"message": CLOSED_ERROR}})
                        return
                    endpoint._inflight_count += 1
                    endpoint._inflight_done.clear()
                self._reply_started = False
                call_future: concurrent.futures.Future[tuple[int, Mapping[str, Any]] | None] | None = None
                try:
                    try:
                        # Run answer, stream relay, and stream close in one coroutine so cancellation cannot drop
                        # an OpenedStream between separate loop submissions.
                        call_future = asyncio.run_coroutine_threadsafe(
                            endpoint._track_task(self.handle_post(route, payload)), active_loop
                        )
                    except RuntimeError:
                        self.reply(503, {"error": {"message": CLOSED_ERROR}})
                        return
                    with endpoint._inflight_lock:
                        endpoint._inflight_futures.add(call_future)
                    try:
                        result = call_future.result(timeout=3600.0)
                    except concurrent.futures.CancelledError:
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(503, {"error": {"message": CLOSED_ERROR}})
                        return
                    except concurrent.futures.TimeoutError:
                        call_future.cancel()
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(504, {"error": {"message": "the model call timed out"}})
                        else:
                            logger.warning("a stream of artifact %s timed out", endpoint.artifact.artifact_id)
                        return
                    except Exception as exc:
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(
                                502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}}
                            )
                        return
                    if result is not None:
                        status, body = result
                        with endpoint._inflight_lock:
                            already_started = self._reply_started
                            if not already_started:
                                self._reply_started = True
                        if not already_started:
                            self.reply(status, body)
                finally:
                    with endpoint._inflight_lock:
                        if call_future is not None:
                            endpoint._inflight_futures.discard(call_future)
                        endpoint._inflight_count -= 1
                        if endpoint._inflight_count == 0:
                            endpoint._inflight_done.set()

            async def handle_post(self, route: str, payload: dict[str, Any]) -> tuple[int, Mapping[str, Any]] | None:
                token = REQUEST_PROVIDER_CONNECTIONS.set(endpoint._connections)
                try:
                    status, body = await endpoint.answer(route, payload)
                    if not isinstance(body, OpenedStream):
                        return status, body
                    try:
                        sent = await self.relay(body.stream)
                    finally:
                        await body.close()
                    if not sent:
                        return 503, {"error": {"message": CLOSED_ERROR}}
                    return None
                finally:
                    REQUEST_PROVIDER_CONNECTIONS.reset(token)

            async def relay(self, stream: InferenceStream) -> bool:
                """Send ``stream`` as it comes: the engine's content type and bytes, unchanged. The answer has no length, so
                it ends when the connection closes, as an HTTP/1.0 answer does. A chunk that the client cannot take,
                or a rollout that ended, ends it early; so does a stream that fails, which the client reads as a cut
                answer. Returns False when shutdown or another branch claimed the response before headers were sent."""
                with endpoint._inflight_lock:
                    if endpoint.closed.is_set() or self._reply_started:
                        return False
                    self._reply_started = True
                self.send_response(stream.status)
                headers = {name.lower(): value for name, value in stream.headers.items()}
                self.send_header("Content-Type", headers.get("content-type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                session = REQUEST_SESSION_KEY.set(endpoint.session_key)
                try:
                    async for chunk in stream.chunks:
                        if endpoint.closed.is_set():
                            return True
                        # Offload synchronous socket writes so a slow client cannot stall the shared event loop.
                        await asyncio.to_thread(self.wfile.write, chunk)
                except Exception as exc:
                    # The client already has the head: a failure can only end the answer.
                    logger.warning(
                        "a stream of artifact %s ended early: %s: %s",
                        endpoint.artifact.artifact_id,
                        type(exc).__name__,
                        exc,
                    )
                finally:
                    REQUEST_SESSION_KEY.reset(session)
                return True

            def reply(self, status: int, body: Mapping[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                # Only a refusal tells the agent when to try again: no 200 or 5xx body gets the header.
                error = body.get("error") if status in REFUSAL_STATUSES else None
                wait = error.get("retry_after_seconds") if isinstance(error, Mapping) else None
                if isinstance(wait, int) and not isinstance(wait, bool) and wait >= 0:
                    self.send_header("Retry-After", str(wait))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
            threading.Thread(target=self.server.serve_forever, name="reef-artifact-endpoint", daemon=True).start()
        except BaseException:
            self._stop_loop()
            raise
        return self

    async def _track_task(self, coro: Coroutine[Any, Any, Any]) -> Any:
        task = asyncio.current_task()
        if task is not None:
            self._inflight_tasks.add(task)
        try:
            return await coro
        finally:
            if task is not None:
                self._inflight_tasks.discard(task)

    async def _cancel_inflight_tasks(self) -> None:
        pending = list(self._inflight_tasks)
        for task in pending:
            if task.cancelling() == 0:
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _stop_loop(self) -> None:
        # Let in-flight calls finish returning their final response; cancel and drain tasks while the loop still runs.
        if not self._inflight_done.wait(timeout=5.0):
            with self._inflight_lock:
                pending = list(self._inflight_futures)
            for future in pending:
                future.cancel()
        loop = self._loop
        thread = self._loop_thread
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(self._cancel_inflight_tasks(), loop).result(timeout=5.0)
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning("timed out draining artifact endpoint tasks for %s", self.artifact.artifact_id)
        self._inflight_done.wait(timeout=5.0)
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(self._connections.close(), loop).result(timeout=5.0)
            except (RuntimeError, concurrent.futures.TimeoutError):
                logger.warning("timed out closing artifact endpoint connections for %s", self.artifact.artifact_id)
        self._loop = None
        self._loop_thread = None
        if loop is None:
            return
        if not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5.0)
        if not loop.is_closed() and (thread is None or not thread.is_alive()):
            loop.close()

    def __exit__(self, *exc_info: object) -> None:
        # Mark closed under _inflight_lock so no new call can be registered after _stop_loop begins.
        with self._inflight_lock:
            self.closed.set()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        self._stop_loop()


class CandidateArtifacts(ABC):
    """Finds the candidate of an evaluation rollout, and keeps the rollout's calls.

    ``candidate(scenario, artifact_id, component)`` returns the runtime of ``scenario`` and the materialized
    artifact that ``artifact_id`` names for ``component``. It raises ``ReefError`` for a scenario without a
    runtime, and as ``Scenario.resolve_artifact`` does for an unknown artifact or component.
    ``candidate_task(scenario, task_name)`` returns the directory of one of its tasks here.
    ``task_owner(scenario)`` returns the owner that the record of ``scenario`` stores, whose data holds its tasks.
    ``add_evaluation_call(scenario, evaluation_id, artifact_id, call)`` keeps one call of a rollout to the candidate
    ``artifact_id`` as a record item of the scenario's owner (``reef.storage.scenario.record_items.evaluation_call_item``).
    ``add_evaluation_trajectory(scenario, evaluation_id, trajectory)`` keeps one trajectory that a rollout's verifier
    wrote as a trajectory item of that owner (``reef.storage.scenario.record_items.evaluation_trajectory_item``).

    Purpose: the dispatcher implements it; ``LocalCandidateEndpoints`` calls it for each rollout.
    """

    @abstractmethod
    def candidate_task(self, scenario: str, task_name: str) -> Path:
        """The directory of the Harbor task ``task_name`` of ``scenario`` on this process's file system, which the task
        file store fetches when another process stored it. ``ReefError`` for a task that the scenario does not use."""

    def candidate_task_for_digest(self, scenario: str, task_name: str, digest: str, *, stored: bool = False) -> Path:
        """The directory of the pinned version of ``task_name`` in the scenario's owner's task file store. With
        ``stored``, it is the directory of the stored files (``TaskFileStore.stored_path``), for a template build."""
        raise ReefError("this candidate provider cannot read a task by files digest")

    def candidate_task_version(
        self, scenario: str, task_name: str, *, stored: bool = False
    ) -> tuple[Path, str | None]:
        """The current task directory and its stored files digest, or None when the digest is unavailable. With
        ``stored``, the directory is that of the stored files (``TaskFileStore.stored_path``); the default provider
        has one directory for both."""
        return self.candidate_task(scenario, task_name), None

    def task_owner(self, scenario: str) -> str | None:
        """The owner that the record of ``scenario`` stores (``ScenarioSettings.owner``); None when the scenario does
        not exist or its record stores no owner. It never puts the scenario's name in place of a missing owner."""
        return None

    def hold_task(self, task_directory: Path) -> AbstractContextManager[None]:
        """Keep ``task_directory``, which ``candidate_task_version`` or ``candidate_task_for_digest`` returned, on
        disk until the block ends (``TaskFileStore.hold``). The default holds nothing."""
        return nullcontext()

    @abstractmethod
    def candidate(
        self, scenario: str, artifact_id: str, component: str | None
    ) -> tuple[InferenceRuntime, Artifact]: ...

    @abstractmethod
    def add_evaluation_call(
        self, scenario: str, evaluation_id: str, artifact_id: str, call: EvaluationCall
    ) -> None: ...

    @abstractmethod
    def add_evaluation_trajectory(
        self, scenario: str, evaluation_id: str, trajectory: EvaluationTrajectory
    ) -> None: ...


__all__ = [
    "CLOSED_ERROR",
    "ArtifactEndpoint",
    "CandidateArtifacts",
    "ProviderCooldowns",
    "call_limit",
    "log_prob_request",
    "refusal_limit",
]
