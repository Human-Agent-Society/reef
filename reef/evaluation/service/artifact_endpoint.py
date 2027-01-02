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
import logging
import math
import random
import threading
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from http.client import IncompleteRead
from typing import Any, Self

import aiohttp

from reef.artifact.artifact import Artifact
from reef.core.errors import InferenceUnavailableError, UpstreamLimit, UpstreamStatusError
from reef.core.serving import ServedArtifact
from reef.evaluation.service.artifact_endpoint_server import (
    CLOSED_ERROR,
    REFUSAL_STATUSES,
    ArtifactCallResponder,
    ArtifactEndpointServer,
    OpenedStream,
)
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.dialects import ModelCall, model_call
from reef.inference.http import upstream_limit
from reef.inference.training_capture import provider_response
from reef.inference.types import REQUEST_SESSION_KEY, InferenceAdmissionHandle, InferenceArtifact, RequestRefusedError
from reef.protocol.base import JsonValue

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
#: The HTTP status of an engine that does not hold the selected model now, as while it loads weights, and refuses the
#: call before any output. The inference service holds such a call too (``reef.inference.api.service``).
BINDING_REFUSED_STATUS = 421
#: The wait before the second try of such a call, and the longest wait, in seconds. These tries cost the engine nothing,
#: so only ``TRANSIENT_RETRY_SECONDS`` and ``inference_timeout_s`` end them.
BINDING_FIRST_WAIT_SECONDS = 0.05
BINDING_MAX_WAIT_SECONDS = 1.0
TRANSIENT_TRANSPORT_ERRORS = (
    aiohttp.ClientPayloadError,
    aiohttp.ServerDisconnectedError,
    IncompleteRead,
    ConnectionResetError,
    EOFError,
)
#: How often, in seconds, a wait between two tries checks whether the endpoint closed.
CLOSE_CHECK_SECONDS = 0.1

#: The request fields that ask an engine for the sampled tokens' log probabilities and token IDs, by route. Chat
#: Completions takes OpenAI's ``logprobs`` and the ``return_token_ids`` of vLLM, SGLang and Reef's own handlers, with
#: SGLang's ``return_prompt_token_ids``. Anthropic Messages has no such fields: Reef's token-native handlers take the
#: same two as an extension. OpenAI Responses asks for log probabilities in ``include``.
LOG_PROB_FIELDS: dict[str, dict[str, Any]] = {
    "/v1/chat/completions": {"logprobs": True, "return_token_ids": True, "return_prompt_token_ids": True},
    "/v1/messages": {"logprobs": True, "return_token_ids": True},
}
RESPONSES_LOG_PROBS = "message.output_text.logprobs"
#: What SGLang's OpenAI server says, with status 400, of ``return_token_ids`` and ``return_prompt_token_ids`` in a call
#: that asks for a stream. It gives token IDs in a whole answer only.
STREAM_REFUSAL = "is not supported with streaming"


def log_prob_request(path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """The call ``payload`` to ``path``, one of ``MODEL_CALL_ROUTES``, that also asks for log probabilities and token
    IDs: the fields of ``LOG_PROB_FIELDS`` over the caller's, or for ``/v1/responses`` ``RESPONSES_LOG_PROBS`` added
    to its ``include``. The other fields keep the caller's values."""
    if path != "/v1/responses":
        return {**payload, **LOG_PROB_FIELDS[path]}
    include = payload.get("include")
    included = list(include) if isinstance(include, list) else []
    return {**payload, "include": included if RESPONSES_LOG_PROBS in included else [*included, RESPONSES_LOG_PROBS]}


def refuses_stream(failure: object) -> bool:
    """True when ``failure`` is an engine's refusal to stream a field of ``LOG_PROB_FIELDS`` (``STREAM_REFUSAL``)."""
    return isinstance(failure, UpstreamStatusError) and failure.status == 400 and STREAM_REFUSAL in str(failure)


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


@dataclass
class CallTries:
    """The state of the tries of one call that ``ArtifactEndpoint.answer`` sends.

    Values: ``rate_latest_start``, ``transient_latest_start`` and ``deadline`` are the ``time.monotonic()`` times at
    which the call arrived plus ``RATE_LIMIT_SECONDS``, ``TRANSIENT_RETRY_SECONDS`` and the runtime's
    ``inference_timeout_s``; they do not change. ``refusal`` is the handler's last refusal and ``limit`` its limit
    (``call_limit``), or ``transport_error`` the last transport error of ``TRANSIENT_TRANSPORT_ERRORS``: at most one of
    ``refusal`` and ``transport_error`` is set, and ``limit`` is None without ``refusal``. ``refused_at`` is the time
    of that failure, and ``own_resume_at`` the time before which the next try does not start; both are the arrival
    before the first failure. ``rate_tries`` and ``transient_tries`` count the tries that a rate limit and a
    transient failure refused, and ``rate_wait_seconds`` and ``transient_wait_seconds`` are their next backoffs before
    jitter. ``binding_tries`` and ``binding_wait_seconds`` are the same for ``BINDING_REFUSED_STATUS``.
    ``sent_tries`` counts the tries sent, ``waited`` is True after any wait, and ``waiting_on_rate_limit`` is True
    when the last failure was a rate limit. Purpose: ``answer`` makes one for each call (``arriving``);
    ``wait_for_route``, ``send_try`` and ``plan_next_try`` read and change it, and ``answer`` builds the final error
    from it.
    """

    rate_latest_start: float
    transient_latest_start: float
    deadline: float
    refusal: UpstreamStatusError | None
    limit: UpstreamLimit | None
    transport_error: Exception | None
    refused_at: float
    own_resume_at: float
    rate_tries: int
    rate_wait_seconds: float
    transient_tries: int
    transient_wait_seconds: float
    binding_tries: int
    binding_wait_seconds: float
    sent_tries: int
    waited: bool
    waiting_on_rate_limit: bool

    @classmethod
    def arriving(cls, arrived: float, inference_timeout_s: float) -> CallTries:
        """The state of a call that arrived at the ``time.monotonic()`` time ``arrived`` and has sent no try. It reads
        the module's limits now, not at import."""
        return cls(
            rate_latest_start=arrived + RATE_LIMIT_SECONDS,
            transient_latest_start=arrived + TRANSIENT_RETRY_SECONDS,
            deadline=arrived + inference_timeout_s,
            refusal=None,
            limit=None,
            transport_error=None,
            refused_at=arrived,
            own_resume_at=arrived,
            rate_tries=0,
            rate_wait_seconds=RATE_LIMIT_FIRST_WAIT_SECONDS,
            transient_tries=0,
            transient_wait_seconds=TRANSIENT_FIRST_WAIT_SECONDS,
            binding_tries=0,
            binding_wait_seconds=BINDING_FIRST_WAIT_SECONDS,
            sent_tries=0,
            waited=False,
            waiting_on_rate_limit=False,
        )

    @property
    def plain_first_try(self) -> bool:
        """True for the first try when it did not wait: it keeps the handler's own timeout and has no bounds."""
        return self.sent_tries == 0 and not self.waited

    def may_start(self, start: float, latest_start: float, *, rate_bounded: bool) -> bool:
        """True when a try may start at the ``time.monotonic()`` time ``start``: not after ``latest_start``, before
        ``deadline`` and, unless ``rate_bounded``, at least ``TRANSIENT_MIN_RETRY_WINDOW_SECONDS`` before
        ``deadline``. The last condition skips a transient retry that would time out and hide the previous
        failure."""
        return (
            start <= latest_start
            and start < self.deadline
            and (rate_bounded or self.deadline - start >= TRANSIENT_MIN_RETRY_WINDOW_SECONDS)
        )


class ArtifactEndpoint(ArtifactCallResponder):
    """An OpenAI endpoint on loopback that answers every call from ``artifact`` with ``runtime``'s handler.

    Values: ``runtime`` is an ``InferenceRuntime`` that serves artifacts on request, and ``artifact``
    the materialized artifact that every call samples. ``served`` is the value that reaches an engine that answers
    for the artifact, or None for the runtime's own handler. When ``artifact`` is None, ``served`` is the route that
    the scenario serves now: every call samples the model of ``served``, under its artifact ID, as the inference
    service sends a client's call. Any runtime with a handler for the route's URL can answer then. A call to a path outside ``MODEL_CALL_ROUTES`` gets 404, a
    body that is not a JSON object 400, a runtime that admits no call or has no handler for the route 503, a handler
    refusal its own status, a body that the handler refuses (``RequestRefusedError``, or a ``ValueError`` before the
    handler gets the call) 400 with the reason, as the inference service answers it, and any other handler failure 502
    with the reason. A call that a rate limit refused is sent again (``answer``). A call
    whose body asks for a stream (``"stream": true``) gets the engine's own stream as it comes, its bytes unchanged
    (``InferenceHandler.inference_stream``); a handler with no stream of its own gives its JSON answer as one piece.
    With ``log_probs``, each call asks the engine for log probabilities and token IDs (``log_prob_request``); the engine
    must accept those fields, as Reef's token-native handlers and SGLang's and vLLM's OpenAI servers do. SGLang's
    server refuses to stream them: the endpoint then asks for the whole answer and makes the agent's stream from it,
    for that call and each later one (``asks_whole``).
    ``binding_lost`` is True after a call ended with ``BINDING_REFUSED_STATUS``, as when a publish withdrew the model
    for good. A later call then gets its first such refusal at once, and an answer clears it.
    ``cooldowns`` holds the rate-limit waits that this endpoint shares with others, or its own when None.
    ``session_key`` is the session key of every call, which the handler reads (``REQUEST_SESSION_KEY``), or None.
    ``closed`` is set from the exit on, so that no call waits or is sent after its rollout ended. ``server`` is the
    ``ArtifactEndpointServer`` that owns the loopback socket, event loop, connection pool, and in-flight tracking.
    Purpose: the artifact evaluation service points its rollouts at ``url``. Use it as a context manager: it binds its
    loopback port and sets ``url`` when it is entered, and closes the port when it exits. Raise ``ValueError`` at
    construction when the runtime cannot serve ``artifact`` on request, or without both ``artifact`` and ``served``.
    """

    def __init__(
        self,
        runtime: InferenceRuntime,
        artifact: Artifact | None,
        served: ServedArtifact | None = None,
        *,
        log_probs: bool = False,
        cooldowns: ProviderCooldowns | None = None,
        session_key: str | None = None,
        serving_config: Mapping[str, JsonValue] | None = None,
    ) -> None:
        if artifact is not None and not runtime.serves_any_artifact:
            raise ValueError(f"the runtime serves only its current artifact, not {artifact.ref.revision!r}")
        self.runtime = runtime
        self.served = served
        self.serving_config = dict(serving_config or {})
        if artifact is not None:
            sampled = InferenceArtifact(artifact.artifact_id, artifact.local_path, serving_config=self.serving_config)
        elif served is not None:
            sampled = InferenceArtifact(
                served.artifact_id, served_model=served.model_name, serving_config=self.serving_config
            )
        else:
            raise ValueError("an endpoint without an artifact needs the served model that it reaches")
        super().__init__(sampled, session_key)
        self.log_probs = log_probs
        self.asks_whole = False
        self.binding_lost = False
        self.cooldowns = ProviderCooldowns() if cooldowns is None else cooldowns
        self.server = ArtifactEndpointServer(self)

    @property
    def url(self) -> str:
        return self.server.url

    def __enter__(self) -> Self:
        self.server.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server.close()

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
        without holding ``ProviderCooldowns`` for peer calls. A ``BINDING_REFUSED_STATUS`` retries within the same
        times, with no limit on the tries. When a wait would pass these limits, or a transient retry times out, the endpoint returns the last refusal (``refused``) or transport error at once. It sends no
        other failure again. The error body of a refusal names the limit as its ``code`` (``call_limit``). No try
        starts once ``closed`` is set: the call then gets its last refusal, or 503 with ``CLOSED_ERROR`` when the
        provider refused none.

        Each try has three steps, and ``CallTries`` holds the state between them: wait for the route
        (``wait_for_route``), send the try (``send_try``), then plan the next try from its failure (``plan_next_try``).
        """
        if self.log_probs:
            payload = log_prob_request(path, payload)
        streams = payload.get("stream") is True
        try:
            call = self.model_call(path, payload)
        except UpstreamStatusError as exc:
            # Chat Completions, which the engine serves, cannot express the request.
            return exc.status, {"error": {"message": str(exc)}}
        except InferenceUnavailableError as exc:
            return 503, {"error": {"message": str(exc)}}
        except ValueError as exc:
            return 400, {"error": {"message": str(exc)}}
        call.asks_whole = self.asks_whole
        handler = call.handler
        model = str(call.addressed(call.recorded).get("model", ""))
        tries = CallTries.arriving(time.monotonic(), self.runtime.inference_timeout_s)
        while True:
            latest_start = await self.wait_for_route(tries, handler, model)
            if latest_start is None:
                break
            bounds = None if tries.plain_first_try else (latest_start, tries.deadline)
            tries.sent_tries += 1
            outcome = await self.send_try(tries, call, bounds, streams=streams)
            if isinstance(outcome, tuple):
                return outcome
            if self.log_probs and streams and not call.asks_whole and refuses_stream(outcome):
                # The engine read no prompt: the whole answer is asked for as if this try had not been sent.
                self.asks_whole = call.asks_whole = True
                tries.sent_tries -= 1
                continue
            if outcome is None or not self.plan_next_try(tries, outcome, handler, model):
                break
        if tries.refusal is not None and tries.refusal.status == BINDING_REFUSED_STATUS:
            self.binding_lost = True
        if tries.refusal is None and tries.transport_error is None and self.closed.is_set():
            return 503, {"error": {"message": CLOSED_ERROR}}
        if tries.transport_error is not None:
            return 502, {
                "error": {
                    "message": (
                        f"the runtime could not answer from the artifact after {tries.transient_tries} attempts: "
                        f"{tries.transport_error}"
                    )
                }
            }
        return self.refused(
            tries.refusal, tries.limit, tries.refused_at, handler, model, transient_tries=tries.transient_tries
        )

    async def wait_for_route(self, tries: CallTries, handler: InferenceHandler, model: str) -> float | None:
        """Wait until the next try of ``tries`` may start, and give the latest start of that try, a
        ``time.monotonic()`` time.

        The try waits for the later of its own wait (``CallTries.own_resume_at``) and the wait of the route
        ``(handler, model)`` (``ProviderCooldowns``). It reads the route again after each wait, because another call can
        have made it wait longer. A try is bounded by the rate limit (``CallTries.rate_latest_start``) when the last
        refusal was a rate limit or when the route waits longer than the call itself; else by the transient-error
        limits (``CallTries.transient_latest_start`` and ``TRANSIENT_MIN_RETRY_WINDOW_SECONDS``). Set
        ``CallTries.waited`` when it waits. None, at once, when the wait would end after those bounds
        (``CallTries.may_start``), and None when ``closed`` is set. A try other than a plain first try also gets None
        when its bounds passed before it could start: the loop can wake late. Raise nothing."""
        while True:
            route_resume_at = self.cooldowns.resume_at(handler, model)
            resume_at = max(tries.own_resume_at, route_resume_at)
            rate_bounded = tries.waiting_on_rate_limit or route_resume_at > tries.own_resume_at
            latest_start = tries.rate_latest_start if rate_bounded else tries.transient_latest_start
            if resume_at <= time.monotonic():
                break
            if not tries.may_start(resume_at, latest_start, rate_bounded=rate_bounded):
                return None
            tries.waited = True
            while not self.closed.is_set() and (left_seconds := resume_at - time.monotonic()) > 0:
                try:
                    await asyncio.sleep(min(left_seconds, CLOSE_CHECK_SECONDS))
                except asyncio.CancelledError:
                    if self.closed.is_set():
                        return None
                    raise
            if self.closed.is_set():
                return None
        now = time.monotonic()
        # The rollout can have ended, and the loop can wake late: check both just before each try.
        if self.closed.is_set() or (
            not tries.plain_first_try and not tries.may_start(now, latest_start, rate_bounded=rate_bounded)
        ):
            return None
        return latest_start

    async def send_try(
        self,
        tries: CallTries,
        call: ModelCall,
        bounds: tuple[float, float] | None,
        *,
        streams: bool,
    ) -> tuple[int, Mapping[str, Any] | OpenedStream] | Exception | None:
        """Send one try of ``call`` (``call_handler`` with ``bounds`` and
        ``streams``), and sort its result.

        The result is one of three. A status and a body that answer the call: 200 with the handler's answer, 503
        when the runtime admits no call (``InferenceUnavailableError``), 400 with the reason for a body that the
        handler refuses (``RequestRefusedError``), or 502 with the reason for another ``ValueError``, an ``OSError``
        or an ``aiohttp.ClientError``. A failure that a later try can correct: the handler's refusal
        (``UpstreamStatusError``) or a transport error of ``TRANSIENT_TRANSPORT_ERRORS``. None when the call must stop
        and give its last failure: the try sent nothing, or a try after a transient error (and not after a rate limit,
        ``tries``) timed out. Any other timeout is a 502. Raise what ``call_handler`` raises outside these types."""
        try:
            reply = await self.call_handler(call, bounds, streams=streams)
        except InferenceUnavailableError as exc:
            return 503, {"error": {"message": str(exc)}}
        except UpstreamStatusError as exc:
            return exc
        except TRANSIENT_TRANSPORT_ERRORS as exc:
            return exc
        except TimeoutError as exc:
            if tries.transient_tries + tries.binding_tries > 0 and not tries.waiting_on_rate_limit:
                return None
            return 502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}}
        except RequestRefusedError as exc:
            return 400, {"error": {"message": str(exc)}}
        except (ValueError, OSError, aiohttp.ClientError) as exc:
            return 502, {"error": {"message": f"the runtime could not answer from the artifact: {exc}"}}
        if reply is None:
            # The try sent nothing: the rollout ended, or its time ran out while it waited for its admission.
            return None
        self.binding_lost = False
        return 200, reply if isinstance(reply, OpenedStream) else provider_response(reply)

    def plan_next_try(self, tries: CallTries, failure: Exception, handler: InferenceHandler, model: str) -> bool:
        """Record ``failure``, the refusal or the transport error of the last try (``send_try``), in ``tries``, and
        plan the next try: True when the call tries again, False when it gives this failure.

        A rate limit's refusal (``UpstreamLimit.RATE``, ``call_limit``) sets the try's wait to the later of a jittered
        backoff and the provider's ``Retry-After``. That wait also holds the route ``(handler, model)``, also after
        the last try, so that no peer call reaches the provider before it. The call tries again until
        ``RATE_LIMIT_TRIES`` tries were refused. A transient failure (a status of ``TRANSIENT_HTTP_STATUSES`` that is
        not ``is_unusable_answer``, or a transport error) sets the same kind of wait from its own backoff, without
        holding the route. The call tries again while it made fewer than ``TRANSIENT_ERROR_TRIES`` tries and the wait
        ends within the transient bounds (``CallTries.may_start``). A ``BINDING_REFUSED_STATUS`` has a shorter backoff
        and no limit on the tries within these bounds. Any other refusal gives False. Each backoff
        doubles after it is used. Raise nothing."""
        if isinstance(failure, UpstreamStatusError):
            tries.refusal, tries.limit, tries.transport_error = failure, call_limit(failure), None
        else:
            tries.transport_error, tries.refusal, tries.limit = failure, None, None
        tries.refused_at = time.monotonic()
        if isinstance(failure, UpstreamStatusError) and tries.limit is UpstreamLimit.RATE:
            tries.rate_tries += 1
            tries.waiting_on_rate_limit = True
            backoff_seconds = tries.rate_wait_seconds * random.uniform(0.5, 1.0)
            tries.own_resume_at = tries.refused_at + max(failure.retry_after_seconds or 0.0, backoff_seconds)
            self.cooldowns.hold(handler, model, tries.own_resume_at)
            tries.rate_wait_seconds = min(2 * tries.rate_wait_seconds, RATE_LIMIT_MAX_WAIT_SECONDS)
            logger.info(
                "a rate limit refused try %d of a call to artifact %s",
                tries.rate_tries,
                self.sampled_artifact.artifact_id,
            )
            return tries.rate_tries < RATE_LIMIT_TRIES
        if isinstance(failure, UpstreamStatusError) and failure.status == BINDING_REFUSED_STATUS:
            tries.binding_tries += 1
            tries.waiting_on_rate_limit = False
            tries.own_resume_at = tries.refused_at + tries.binding_wait_seconds * random.uniform(0.5, 1.0)
            tries.binding_wait_seconds = min(2 * tries.binding_wait_seconds, BINDING_MAX_WAIT_SECONDS)
            if tries.binding_tries == 1:
                logger.info(
                    "the engine does not hold artifact %s now; trying again", self.sampled_artifact.artifact_id
                )
            return not self.binding_lost and tries.may_start(
                tries.own_resume_at, tries.transient_latest_start, rate_bounded=False
            )
        if isinstance(failure, UpstreamStatusError) and (
            failure.is_unusable_answer or failure.status not in TRANSIENT_HTTP_STATUSES
        ):
            return False
        tries.transient_tries += 1
        tries.waiting_on_rate_limit = False
        if tries.transient_tries >= TRANSIENT_ERROR_TRIES:
            return False
        backoff_seconds = tries.transient_wait_seconds * random.uniform(0.5, 1.0)
        provider_wait_seconds = (
            (failure.retry_after_seconds or 0.0) if isinstance(failure, UpstreamStatusError) else 0.0
        )
        wait_seconds = max(provider_wait_seconds, backoff_seconds)
        tries.own_resume_at = tries.refused_at + wait_seconds
        tries.transient_wait_seconds = min(2 * tries.transient_wait_seconds, TRANSIENT_MAX_WAIT_SECONDS)
        if not tries.may_start(tries.own_resume_at, tries.transient_latest_start, rate_bounded=False):
            return False
        logger.warning(
            "transient error on try %d/%d of a call to artifact %s (%s); retrying in %.2f s",
            tries.transient_tries,
            TRANSIENT_ERROR_TRIES,
            self.sampled_artifact.artifact_id,
            failure,
            wait_seconds,
        )
        return True

    def model_call(self, path: str, payload: dict[str, Any]) -> ModelCall:
        """The call of ``payload`` to ``path`` for the route's handler, with the admitted serving fields
        (``reef.inference.dialects``). Only a remote engine needs its own model address."""
        if self.served is None:
            handler = self.runtime.inference_handler
        else:
            reached = self.runtime.handler_for(self.served.url)
            if reached is None:
                raise InferenceUnavailableError(f"the runtime has no handler for {self.served.url}")
            handler = reached
        return model_call(
            handler,
            path,
            payload,
            model_name=None if self.served is None else self.served.model_name,
            serving_config=self.serving_config,
        )

    async def call_handler(
        self,
        call: ModelCall,
        bounds: tuple[float, float] | None,
        *,
        streams: bool = False,
    ) -> dict[str, Any] | OpenedStream | None:
        """One try: the answer to ``call``, under one inference admission of the runtime.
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
            session = (
                None if REQUEST_SESSION_KEY.get() == self.session_key else REQUEST_SESSION_KEY.set(self.session_key)
            )
            try:
                artifact = self.sampled_artifact
                if not streams:
                    answer = call.send(artifact)
                    return await (answer if bounds is None else asyncio.wait_for(answer, bounds[1] - now))
                opening = call.open_stream(artifact)
                stream = await (opening if bounds is None else asyncio.wait_for(opening, bounds[1] - now))
                opened = OpenedStream(stream, admission)
                held = None
                try:
                    return await opened.prefetch_first_chunk(None if bounds is None else bounds[1] - time.monotonic())
                except BaseException:
                    await opened.close()
                    raise
            finally:
                if session is not None:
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


__all__ = [
    "BINDING_REFUSED_STATUS",
    "ArtifactEndpoint",
    "ProviderCooldowns",
    "call_limit",
    "log_prob_request",
    "refusal_limit",
]
