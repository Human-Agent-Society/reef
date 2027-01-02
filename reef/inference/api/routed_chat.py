"""The chat completions route for deployments that select external models with Semantic Router."""

from __future__ import annotations

import asyncio
import logging

from aiohttp import web

from reef.core.errors import (
    INFERENCE_ABORT_ERROR,
    ROUTED_CANCELLED_ERROR,
    ROUTED_DISCONNECT_ERROR,
    ScenarioNotFoundError,
    inference_aborted,
)
from reef.core.http.auth import client_credential
from reef.core.http.json_answer import json_response
from reef.core.http.payload import read_object
from reef.core.http.wire import ARTIFACT_HEADER, RECORD_HEADER, ROLLOUT_HEADER
from reef.inference.api.routed_inference import RoutedAttempt, RoutedInference
from reef.inference.api.streaming import SSERelay, receipt_sse_events, stream_record
from reef.inference.types import InferenceStream
from reef.protocol.records import AgentRecord
from reef.routing.adapter import RoutingAdapter
from reef.routing.lifecycle_app import REQUEST_ACCEPTANCE
from reef.routing.manifest import RoutingRequestError

logger = logging.getLogger(__name__)


def record_stream_and_persist(
    routed: RoutedInference,
    pending: RoutedAttempt,
    upstream: InferenceStream,
    raw_body: bytes,
    *,
    complete: bool,
    error: str | None = None,
    aggregated_text: str | None = None,
    aborted: bool | None = None,
) -> AgentRecord:
    captured = stream_record(upstream, raw_body, complete=complete, error=error, aggregated_text=aggregated_text)
    return routed.record_routed_stream(pending, captured, aborted=aborted)


async def relay_routed_stream(
    request: web.Request,
    routed: RoutedInference,
    stream_rewrites: tuple[str, ...],
    upstream: InferenceStream,
    pending: RoutedAttempt,
) -> web.StreamResponse:
    """Relay an open provider SSE stream and store its attempt before sending its receipt.

    A stream that fails, or ends without a terminal event, ends without a receipt, and its connection closes: the
    client reads a transport error. A stream that the engine aborted keeps its terminal frame and a normal end.
    A stream that ends early still gets one record. Closing the stream and recording the attempt also run
    when the client disconnects or the deployment cancels this request.
    """
    body = bytearray()
    error: str | None = None
    record_attempted = False
    unhandled = False
    response: web.StreamResponse | None = None
    try:
        # Only Reef issues receipts and artifact headers. This request selected an external target.
        headers = {
            name: value
            for name, value in upstream.headers.items()
            if name.lower()
            not in (
                RECORD_HEADER,
                ARTIFACT_HEADER,
                "content-length",
                "transfer-encoding",
            )
        }
        response = web.StreamResponse(status=upstream.status, headers=headers)
        await response.prepare(request)
        # An external target has no Reef capture: its stream ends at its terminal frame, as an opaque proxy's does.
        relay = SSERelay(request.path, response, stream_rewrites=stream_rewrites, captured_stream=False)
        async for chunk in upstream.chunks:
            if upstream.record_response is None:
                body.extend(chunk)
            if await relay.feed(chunk):
                break
        if relay.terminal is None:
            await relay.finish()
        if relay.terminal is None:
            error = "upstream SSE ended without a terminal event"
        elif upstream.record_response is not None and inference_aborted(upstream.record_response):
            error = INFERENCE_ABORT_ERROR
            await response.write(relay.terminal)
        # An external stream's abort finish_reason keeps its terminal frame and receipt; only other stream errors fail delivery.
        elif relay.stream_error is not None:
            error = relay.stream_error
        else:
            record_attempted = True
            raw_body = b"" if upstream.record_response is not None else bytes(body)
            item = await routed.persist(
                asyncio.to_thread(
                    record_stream_and_persist,
                    routed,
                    pending,
                    upstream,
                    raw_body,
                    complete=True,
                    aggregated_text=relay.aggregated_text,
                    aborted=relay.error == INFERENCE_ABORT_ERROR,
                )
            )
            for frame in receipt_sse_events(request.path, relay.chat_identity, relay.terminal, item.agent_record_id):
                await response.write(frame)
    except ConnectionResetError as exc:
        if response is None:
            error = f"{type(exc).__name__}: {exc}"
            unhandled = True
            raise
        error = ROUTED_DISCONNECT_ERROR
    except asyncio.CancelledError:
        error = ROUTED_CANCELLED_ERROR
        unhandled = True
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        unhandled = True
        raise
    except BaseException:
        unhandled = True
        raise
    finally:
        if error is not None:
            logger.warning("routed stream for record %s ended early: %s", pending.item.agent_record_id, error)
        try:
            try:
                await upstream.close()
            finally:
                if not record_attempted:
                    raw_body = b"" if upstream.record_response is not None else bytes(body)
                    await routed.persist(
                        asyncio.to_thread(
                            record_stream_and_persist,
                            routed,
                            pending,
                            upstream,
                            raw_body,
                            complete=False,
                            error=error,
                            aggregated_text=None,
                            aborted=None,
                        )
                    )
        except BaseException:
            unhandled = True
            raise
        finally:
            if (
                (unhandled or (error is not None and error != INFERENCE_ABORT_ERROR))
                and response is not None
                and response.prepared
                and request.transport is not None
            ):
                # Standard SDKs accept a clean HTTP EOF even without an SSE terminal event.
                request.transport.abort()
    return response


async def serve_routed_chat(
    request: web.Request, routing: RoutingAdapter | None, routed: RoutedInference, *, stream_rewrites: tuple[str, ...]
) -> web.StreamResponse:
    """Select a target under ``routing``, the policy that this request keeps, call it, and store each attempt."""
    try:
        if routing is None:
            raise RoutingRequestError("routing is unavailable", code="routing_unpublished", status=503)
        if request.headers.get(ROLLOUT_HEADER, "").strip().lower() in ("1", "true"):
            raise RoutingRequestError("routed deployments do not serve rollout calls", code="unsupported_rollout")
        scenario = routing.check_request(request.headers.items(), request.path)
        client_payload = await read_object(request, strict=True)
        # A client token creates no Scenario. A manifest can name one that does not exist: neither the router nor a
        # provider gets a client's messages for it.
        create = client_credential(request) is None
        if not create and not await asyncio.to_thread(routed.records.has_scenario, scenario.name):
            raise ScenarioNotFoundError(f"unknown scenario {scenario.name!r}")
        decision = await routed.select_route(routing, scenario, client_payload)
        handler = routing.handler_for(decision)
    finally:
        # The request has either failed or captured everything it needs from this routing policy.
        acceptance = request.app.get(REQUEST_ACCEPTANCE)
        task = asyncio.current_task()
        if acceptance is not None and task is not None:
            acceptance.release_selection(task)
    payload = {**client_payload, "model": decision.target.provider_model}
    # A Scenario that this request creates serves the model of its default target.
    scenario_model = routing.snapshot.targets[scenario.default_target].provider_model
    with routed.connections.while_call_runs():
        if payload.get("stream") is True:
            stream, pending = await routed.start_routed_stream(
                request.headers,
                payload,
                request.path,
                handler,
                decision=decision,
                scenario_model=scenario_model,
                create=create,
            )
            return await relay_routed_stream(request, routed, stream_rewrites, stream, pending)
        response, item = await routed.infer_routed(
            request.headers, payload, request.path, decision, handler, scenario_model=scenario_model, create=create
        )
    return json_response(response, headers={RECORD_HEADER: item.agent_record_id})
