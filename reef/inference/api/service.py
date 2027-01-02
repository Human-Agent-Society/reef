"""The inference service: answers model requests.

An inference replica holds no scenario. For each request it reads the ``ServedArtifact`` of the request's
``ScenarioModel`` from ``served_models``, keeps it for the whole request, sends the request to the engine at its URL
under its model name (``EngineClients``), appends the request's ``AgentRecord`` to the scenario's record store, and
returns the answer with the record's ID. The request that it sends and records is the body that the engine's handler
gives for the client's body (``InferenceHandler.request_payload``). Control selects artifacts; the inference
worker starts them and writes ``served_models``. The one-process layout runs the same routes.

Routes:

- ``/v1/chat/completions``, ``/v1/responses``, ``/v1/messages`` and ``/v1/messages/count_tokens``: a recorded call.
  ``x-reef-scenario`` names the scenario; the request's ``model`` names a row of the scenario (an artifact served
  beside the active one), and any other ``model`` means ``active``. ``x-reef-tag-*`` pairs go to the record's
  metadata. With ``x-reef-rollout``, the call is one of Reef's own rollouts: no record. With
  ``x-reef-client-records-cut``, a stream that the client cuts gets no record here: the client appends the record of
  what it delivered (``POST /reef/records``), such as a gateway that ends a stream with its own text.
- ``/reef/scenarios/{s}/evaluation/v1/...`` and ``/reef/scenarios/{s}/components/{c}/evaluation/v1/...``: an
  evaluation rollout's call to the active model; no record. The first also answers the ``src`` script of a recipe's
  round while the round runs it (``reef.control.recipe.rounds.access``).
- ``/reef/scenarios/{s}/artifacts/{a}/v1/...``: a recorded call to the row named ``a``;
  ``/reef/scenarios/{s}/artifacts/{a}/evaluation/v1/...``: the same call, unrecorded.
- ``/reef/scenarios/{s}/models/{name}/v1/...``: a call to the model outside Reef that ``inference.models`` names
  ``name`` (``reef.inference.named_models``); no record, no artifact and no engine. The ``src`` script of a recipe's
  round calls it while the round runs it.
- ``GET /reef/scenarios/{s}/inference/status?model=active``: the current artifact's startup state, or
  ``not_serving`` for a scenario that serves nothing; 404 ``scenario_not_found`` for an unknown scenario
  (``reef.inference.api.startup_status``).
- ``GET /reef/scenarios/{s}/inference/target?model=active``: an exact binding for one non-streaming artifact chat call.
  Both binding headers opt in to strict validation and disable replica retries; other calls keep the existing rules.

Rules:

- A call in a dialect that the engine does not serve goes to it as Chat Completions, and its answer comes back in the
  caller's dialect (``reef.inference.dialects``). The record keeps the caller's dialect.
- A body that the engine's handler refuses (``request_payload``), or that Chat Completions cannot express: 400.
- No row: 503 while its artifact starts or after startup fails; 404 for an unknown model.
  A replica that cannot read ``served_models`` and has no recent cached read answers 503.
- An engine that refuses the request with a 4xx: that status and the engine's message, which an agent reads to
  repair its next call; an engine that fails otherwise or cannot be reached: 502; one that does not answer within
  the timeout: 504. A refusal of the selected model name (HTTP 421) is the exception: the next rule holds the call.
- An engine refuses the selected model name (HTTP 421) before any output, as while it loads weights. The replica holds
  such a call and tries it again, at once and then after growing waits, until the engine accepts it. After
  ``REFUSAL_HOLD_SECONDS``, or at the call's own time limit when that is earlier: 503 with ``Retry-After``. A hold
  ends when the client disconnects. A call with binding headers is not held: its first refusal is the 503.
- A non-streaming answer that the engine aborted is retried once, also after a hold. A refusal of that retry starts a
  new hold. A second abort: 409.
- Before each of these retries the replica reads the row again, without running the split again. A request that
  selected its artifact keeps it: the split's artifact, the named row, or the artifact whose ID is the request's
  ``model``. When no row serves that artifact at the retry: 503 with ``Retry-After`` at once. Any other request
  reads the row for its model again, so its retry can reach a new active artifact. A stream is never retried after
  its response started.
- A scenario's traffic split (``TrafficWeights``) selects the row of a request that means ``active``: the replica puts
  the conversation in a bucket, and each bucket belongs to one artifact. A request without an identified conversation,
  a rollout's call and a request that names a row skip the split. The replica selects the model. The engine of the
  artifact selects its own replica.
- A record that cannot be appended: 503. A replica never answers a recorded request without its record. A stream goes
  out as the engine sends it, so its record is appended when it ends, and its receipt is the stream's last frame.
  A stream that fails after its headers went out gets no terminal event and no receipt: the replica closes the
  connection, so the client reads a transport error, and the record keeps the incomplete delivery. A stream that the
  engine aborted keeps its terminal event, without a receipt.
- A non-streaming call whose client disconnects before the engine answers: the replica cancels its call to the
  engine, appends no record and ends the call with status 499, which no client reads. It looks at the connection
  every ``CLIENT_CHECK_SECONDS``.
- A call to a named model goes to the provider with the provider's model ID and key, within the time limit of
  the model. The answer is the provider's. The errors have the statuses of an engine's errors. Of the provider's
  headers, only the content type of a stream reaches the client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

import aiohttp
from aiohttp import web

from reef.core.errors import (
    CLIENT_DISCONNECT_ERROR,
    INFERENCE_ABORT_ERROR,
    ResourceConflictError,
    ServiceUnavailableError,
    UpstreamStatusError,
    inference_aborted,
)
from reef.core.http.errors import raised_answer, translate_model_error
from reef.core.http.json_answer import json_response
from reef.core.http.public import ROUTES
from reef.core.http.wire import (
    ARTIFACT_HEADER,
    ATTEMPT_HEADER,
    BINDING_HEADER,
    CLIENT_RECORDS_CUT_HEADER,
    RECORD_HEADER,
    SESSION_KEY_HEADER,
    HeaderError,
    decode_header_value,
    parse_request_headers,
)
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE
from reef.inference.api.call_records import CallRecords, write_record
from reef.inference.api.row_selection import RowSelection
from reef.inference.api.served_models import read_object
from reef.inference.api.stream_relay import StreamRelay
from reef.inference.api.streaming import SSERelay
from reef.inference.connections import ProviderConnections
from reef.inference.contracts import InferenceHandler
from reef.inference.dialects import ModelCall, model_call
from reef.inference.engine_contracts import EngineClients
from reef.inference.named_models import NamedModel, NamedModels
from reef.inference.training_capture import provider_response
from reef.inference.types import REQUEST_SESSION_KEY, InferenceArtifact, InferenceStream, RuntimeLoadMismatchError
from reef.protocol.base import JsonValue
from reef.protocol.records import RequestType
from reef.storage.scenario.store import ScenarioStorage

logger = logging.getLogger(__name__)
#: How often a non-streaming call looks whether its client is still connected, while it waits for the engine.
CLIENT_CHECK_SECONDS = 1.0
#: The longest time that the replica holds a call that the engine refuses, as during a weight load. Loads of large
#: models are not measured: measure one before you raise this.
REFUSAL_HOLD_SECONDS = 60.0
#: The wait before the second retry of a refused call. Each later wait doubles, up to ``MAX_REFUSAL_WAIT_SECONDS``.
FIRST_REFUSAL_WAIT_SECONDS = 0.05
MAX_REFUSAL_WAIT_SECONDS = 1.0
#: The status of a call whose client disconnected before the engine answered. No client reads it; the access log does.
CLIENT_CLOSED_REQUEST_STATUS = 499
#: The operations of the model routes that an inference replica answers: the model calls, and Anthropic's token count.
INFERENCE_OPERATIONS = (
    "inference.post_chat_completions",
    "inference.post_responses",
    "inference.post_messages",
    "inference.post_count_tokens",
)
#: The paths of ``INFERENCE_OPERATIONS``: the model call routes of a client (``MODEL_CALL_ROUTES`` of
#: ``reef_client.provider_protocol``), and the token count.
INFERENCE_PATHS = tuple(ROUTES[operation].path for operation in INFERENCE_OPERATIONS)


async def answer_while_connected(
    request: web.Request, call: Coroutine[Any, Any, dict[str, Any]]
) -> dict[str, Any] | None:
    """The result of ``call``, or None when the client of ``request`` disconnects before it ends.

    ``call`` is cancelled when the client disconnects and when this wait is cancelled, which closes its connection to
    the backend. What ``call`` raises, this raises.
    """
    running = asyncio.ensure_future(call)
    try:
        # Embedded servers can disable handler cancellation. Detect their disconnects by polling too.
        while not (await asyncio.wait({running}, timeout=CLIENT_CHECK_SECONDS))[0]:
            if request.transport is None:
                return None
        return running.result()
    finally:
        running.cancel()


@dataclass
class RefusalHold:
    """The time for which the replica holds one call that the engine refuses.

    Values: ``call_ends_at`` is when the call's own time limit ends, on the running loop's clock. ``ends_at`` is when
    the hold ends: None before the first refusal. ``next_wait`` is the wait before the next retry, in seconds.

    Purpose: ``InferenceReplica.answer`` makes one for each call, and another after an aborted answer, and waits in it
    after each refusal. One more retry follows the wait that reaches ``ends_at``, so a pause that ends during that
    wait does not fail the call.
    """

    call_ends_at: float
    ends_at: float | None = None
    next_wait: float = 0.0

    async def wait(self) -> bool:
        """Wait until the next retry is due and return True, or return False at once when the hold has ended."""
        now = asyncio.get_running_loop().time()
        if self.ends_at is None:
            self.ends_at = min(now + REFUSAL_HOLD_SECONDS, self.call_ends_at)
        if now >= self.ends_at:
            return False
        await asyncio.sleep(min(self.next_wait, self.ends_at - now))
        self.next_wait = min(max(2 * self.next_wait, FIRST_REFUSAL_WAIT_SECONDS), MAX_REFUSAL_WAIT_SECONDS)
        return True


@dataclass
class InferenceReplica:
    """One inference replica.

    Values: ``rows`` gives the row of ``served_models`` that answers each request (``RowSelection``). ``storage``
    holds each scenario's records and commit history; ``records`` appends the record of a call to it
    (``CallRecords``), and ``streams`` relays a streaming call and appends its record (``StreamRelay``). The replica
    makes both from its other values.
    ``engines`` gives the handler of each row's engine; ``timeout_seconds`` is the positive time that the replica
    waits for an engine; ``stream_rewrites`` are the names of the changes to its streams
    (``run.stream_rewrites`` of the adapter). ``connections`` is the
    replica's own outbound session (``ProviderConnections``), which it gives to each handler that answers a request
    and to the handlers that this handler gives the call to.
    ``named_models`` are the models outside Reef that scripts call by name (``answer_named``).
    ``record_token_ids`` says whether a record keeps the token IDs that its client did not ask for (``CallRecords``).

    Purpose: ``add_inference_routes`` routes model requests to ``answer``, and opens ``connections`` when the app
    starts and closes them when it stops.
    """

    rows: RowSelection
    storage: ScenarioStorage
    engines: EngineClients
    timeout_seconds: float = 300.0
    stream_rewrites: tuple[str, ...] = ()
    connections: ProviderConnections = field(default_factory=ProviderConnections)
    named_models: NamedModels = field(default_factory=lambda: NamedModels({}))
    record_token_ids: bool = True
    records: CallRecords = field(init=False)
    streams: StreamRelay = field(init=False)

    def __post_init__(self) -> None:
        if not self.timeout_seconds > 0:
            raise ValueError("timeout_seconds is positive")
        self.records = CallRecords(self.storage, self.record_token_ids)
        self.streams = StreamRelay(self.records, self.timeout_seconds, self.stream_rewrites)

    def handler(self, served: ServedArtifact) -> InferenceHandler:
        """The handler of ``served``'s engine, which sends its calls through ``connections``; 503 without one."""
        try:
            handler = self.engines.handler(served)
        except LookupError as exc:
            raise ServiceUnavailableError(str(exc)) from exc
        handler.use_connections(self.connections)
        return handler

    def model_call(
        self, served: ServedArtifact, path: str, payload: Mapping[str, Any], serving_config: Mapping[str, JsonValue]
    ) -> ModelCall:
        """The call of the client's ``payload`` to ``path`` for the engine of ``served``, under the row's model name
        and with the scenario's ``serving_config`` (``reef.inference.dialects``); 400 when its handler refuses it."""
        try:
            return model_call(
                self.handler(served), path, payload, model_name=served.model_name, serving_config=serving_config
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

    async def forward(
        self,
        scenario: str,
        served: ServedArtifact,
        call: ModelCall,
        *,
        serving_config: Mapping[str, JsonValue],
    ) -> dict[str, Any]:
        """The answer of the engine of ``served`` to ``call``. The handler gets
        ``serving_config``, the override that its ``request_payload`` received, in ``InferenceArtifact``. An engine's
        4xx keeps its status and message; a 5xx, an unreachable engine or an answer that is not usable (no JSON
        object, or one without a usable sample or another field that the handler reads) is 502, and an engine
        that does not answer in time 504.
        ``RuntimeLoadMismatchError`` when the engine refuses the row's model name (421); ``answer`` then holds
        the call."""
        try:
            async with self.rows.cache.hold(scenario, served, tracked=call.handler.tracks_requests):
                return await asyncio.wait_for(
                    call.send(
                        InferenceArtifact(
                            served.artifact_id, served_model=served.model_name, serving_config=serving_config
                        )
                    ),
                    timeout=self.timeout_seconds,
                )
        except UpstreamStatusError as exc:
            if exc.status == 421:
                raise RuntimeLoadMismatchError("the engine refused the selected binding") from exc
            raise
        # A timeout of the connection is both a TimeoutError and a ClientError.
        # Keep plain-text 502/504; RequestStatusError adds a "<code>: " prefix on model routes.
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text=f"the engine at {served.url} did not answer in time") from exc
        except (aiohttp.ClientError, TypeError, json.JSONDecodeError) as exc:
            raise web.HTTPBadGateway(text=f"the engine at {served.url} failed: {exc}") from exc

    async def answer(
        self,
        request: web.Request,
        path: str,
        *,
        scenario: str | None = None,
        name: str | None = None,
        record: bool,
        rollout: bool = False,
        single_attempt: bool = False,
    ) -> web.StreamResponse:
        """Answer one model request; see the module rules. ``scenario`` overrides the scenario header (a route
        names it), ``name`` the row; ``record`` keeps a record; ``rollout`` marks a call of Reef's own rollouts, which
        does not stream."""
        headers = {name.lower(): value for name, value in request.headers.items()}
        if scenario is not None:
            if scenario != scenario.strip():
                raise ValueError("scenario path parameter must not have leading or trailing whitespace")
            headers["x-reef-scenario"] = scenario
        try:
            parsed = parse_request_headers(headers, RequestType.INFERENCE)
        except HeaderError as exc:
            raise ValueError(str(exc)) from exc
        payload = await read_object(request)
        # A request without the header, or with an empty one, has no session key.
        raw_session_key = request.headers.get(SESSION_KEY_HEADER)
        session_key = decode_header_value(raw_session_key) if raw_session_key else None
        binding_id = request.headers.get(BINDING_HEADER)
        attempt_id = request.headers.get(ATTEMPT_HEADER)
        strict = single_attempt
        if not strict and (binding_id is not None or attempt_id is not None):
            raise ValueError("Use the chat completions attempt route with binding headers.")
        strict_config: Mapping[str, JsonValue] = {}
        if strict:
            if (
                name is None
                or path != "/v1/chat/completions"
                or payload.get("stream", False) is not False
                or binding_id is None
                or re.fullmatch(r"[0-9a-f]{64}", binding_id) is None
                or attempt_id is None
                or re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", attempt_id) is None
            ):
                raise ValueError("Use both binding headers on a non-streaming artifact chat call.")
            served, strict_config, current_binding = await asyncio.to_thread(
                self.rows.bound_target, parsed.scenario, name
            )
            if binding_id != current_binding:
                raise ResourceConflictError("The serving binding changed. Resolve the target again.")
            traffic = None
            serving_config = strict_config
        else:
            served, traffic, serving_config = await self.rows.resolve(
                parsed.scenario,
                payload,
                name=name,
                refresh=False,
                use_split=not rollout,
                session_key=session_key,
            )
        streaming = payload.get("stream") is True
        if streaming and rollout:
            raise ValueError("a rollout's call does not stream; send it without stream")
        # A retry keeps an artifact that the request selected: a split's choice, a named route's row, or the artifact
        # whose ID the body's model is. Any other request reads its row again, which can name a new active artifact.
        kept_row = name if traffic is None else traffic.artifact_id
        model = payload.get("model")
        body_names_artifact = kept_row is None and model != ACTIVE and model == served.artifact_id
        kept_artifact = served.artifact_id if body_names_artifact else None
        # Each attempt builds its body and handler from its row: a row read again can name another engine.
        hold = RefusalHold(asyncio.get_running_loop().time() + self.timeout_seconds)
        aborted = False
        # The handler reads the key in this task, or in a copy of its context: the engine call and a thread copy it
        # when they start, so the key is set before them.
        session = REQUEST_SESSION_KEY.set(session_key)
        try:
            while True:
                call = self.model_call(served, path, payload, serving_config)
                try:
                    # A bound attempt runs at most once, so no handler sends it again after a lost connection.
                    with self.connections.while_call_runs(sends_once=strict):
                        if streaming:
                            async with self.rows.cache.hold(
                                parsed.scenario, served, tracked=call.handler.tracks_requests
                            ):
                                return await self.streams.relay_stream(
                                    request,
                                    path,
                                    parsed,
                                    call,
                                    served,
                                    record=record,
                                    traffic=traffic,
                                    serving_config=serving_config,
                                    client_records_cut=request.headers.get(CLIENT_RECORDS_CUT_HEADER, "")
                                    .strip()
                                    .lower()
                                    in ("1", "true"),
                                )
                        answered = await answer_while_connected(
                            request, self.forward(parsed.scenario, served, call, serving_config=serving_config)
                        )
                    if answered is None:
                        return web.Response(status=CLIENT_CLOSED_REQUEST_STATUS, reason="Client Closed Request")
                    response = answered
                except RuntimeLoadMismatchError as exc:
                    if strict or not await hold.wait():
                        # Keep HTTPServiceUnavailable so Retry-After is preserved.
                        raise web.HTTPServiceUnavailable(text=str(exc), headers={"Retry-After": "1"}) from exc
                    if request.transport is None:
                        return web.Response(status=CLIENT_CLOSED_REQUEST_STATUS, reason="Client Closed Request")
                else:
                    if not inference_aborted(response):
                        break
                    if strict or aborted:
                        raise ResourceConflictError(INFERENCE_ABORT_ERROR)
                    aborted = True
                    # The refusals before this answer belong to another pause: a later one has its own hold.
                    hold = RefusalHold(hold.call_ends_at)
                served, serving_config = await self.rows.row_for_retry(
                    parsed.scenario, payload, kept_row=kept_row, kept_artifact=kept_artifact
                )
        finally:
            REQUEST_SESSION_KEY.reset(session)
        reply_headers = {ARTIFACT_HEADER: served.artifact_id}
        if binding_id is not None and attempt_id is not None:
            reply_headers.update({BINDING_HEADER: binding_id, ATTEMPT_HEADER: attempt_id})
        if record:
            try:
                reply_headers[RECORD_HEADER] = await write_record(
                    self.records.record, parsed, call.recorded, response, served.artifact_id, traffic
                )
            except Exception as exc:
                logger.exception("could not append the record of a request to %s", parsed.scenario)
                raise ServiceUnavailableError("the record store cannot take the request's record") from exc
        return json_response(provider_response(response), headers=reply_headers)

    async def answer_named(self, request: web.Request, name: str, path: str) -> web.StreamResponse:
        """Answer one call to the model ``name`` of ``named_models``; see the module rules.

        ``UnknownNamedModelError`` (404) for another name, and 400 for a body or an API that the model cannot take. A
        provider's 4xx keeps its status and message. A 5xx, a redirect, an answer that is no JSON object and a failed
        connection are 502, and a call beyond the model's time limit is 504. The limit covers the whole stream.
        The log gets the name and the status of a failed call, never the text of the provider or of the request.
        """
        named = self.named_models.get(name)
        payload = await read_object(request)
        # The handler sends nothing about the artifact: this value only fills the argument of the call.
        artifact = InferenceArtifact(name)
        deadline = asyncio.get_running_loop().time() + named.timeout_seconds
        try:
            call = named.call(path, payload)
            if payload.get("stream") is not True:
                async with asyncio.timeout_at(deadline):
                    response = await answer_while_connected(request, call.send(artifact))
                if response is None:
                    return web.Response(status=CLIENT_CLOSED_REQUEST_STATUS, reason="Client Closed Request")
                return json_response(response)
            async with asyncio.timeout_at(deadline):
                upstream = await call.open_stream(artifact)
        except UpstreamStatusError as exc:
            # The middleware logs the text of an error that it translates, so the answer is made here.
            answer = translate_model_error(named.handler.visible_error(exc))
            if answer is None:
                raise
            if exc.status == HTTPStatus.TOO_EARLY:
                # The script reads it as "try again"; the other model routes answer 400 for it.
                answer.set_status(exc.status)
            logger.warning("model %s failed (HTTP %d)", name, answer.status)
            raise raised_answer(answer) from exc
        # A timeout of the connection is both a TimeoutError and a ClientError.
        # Keep plain-text 502/504; RequestStatusError adds a "<code>: " prefix on model routes.
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text=f"model {name!r} did not answer in time") from exc
        except aiohttp.ClientError as exc:
            raise web.HTTPBadGateway(text=f"model {name!r} cannot be reached: {type(exc).__name__}") from exc
        return await self.relay_named_stream(request, path, named, upstream, deadline)

    async def relay_named_stream(
        self, request: web.Request, path: str, named: NamedModel, upstream: InferenceStream, deadline: float
    ) -> web.StreamResponse:
        """Send the open stream ``upstream`` of the model ``named`` to the client until its terminal event, at most
        until ``deadline`` on the running loop's clock. Close ``upstream`` in any case.

        A stream that fails, or ends without a terminal event, ends without one, and its connection closes: the
        client reads a transport error. ``upstream`` is an event stream (``NamedModelHandler``, ``ConvertedCall``).
        """
        response = web.StreamResponse(status=upstream.status, headers={"Content-Type": "text/event-stream"})
        error: str | None = None
        try:
            await response.prepare(request)
            async with asyncio.timeout_at(deadline):
                relay = SSERelay(path, response, stream_rewrites=(), captured_stream=False)
                async for chunk in named.handler.visible_events(upstream.chunks):
                    if await relay.feed(chunk):
                        break
                if relay.terminal is None:
                    await relay.finish()
                if relay.error is not None:
                    error = relay.error
                elif relay.terminal is None:
                    error = "the stream ended without a terminal event"
                else:
                    # A client that stops reading holds this write.
                    await response.write(relay.terminal)
        except ConnectionResetError:
            error = CLIENT_DISCONNECT_ERROR
        except TimeoutError:
            error = "the stream timed out"
        except (aiohttp.ClientError, ValueError) as exc:
            error = type(exc).__name__
        finally:
            await upstream.close()
        if error is not None:
            logger.warning("stream of model %s ended early: %s", named.name, error)
            if request.transport is not None:
                request.transport.abort()
        return response


__all__ = ["INFERENCE_OPERATIONS", "INFERENCE_PATHS", "InferenceReplica"]
