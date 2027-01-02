"""Serve a request through its selected external target and record every provider attempt."""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from aiohttp import ClientError

from reef.core.cancellation import run_to_end
from reef.core.errors import ServiceUnavailableError, UpstreamStatusError, inference_aborted
from reef.core.http.wire import RequestHeaders, parse_request_headers, with_request_tags
from reef.core.records_types import FALLBACK_RECORD_KEY, UNENCODABLE_RECORD_ERRORS, fallback_record_payload
from reef.inference.chat_streaming import stored_stream_events
from reef.inference.connections import ProviderConnections
from reef.inference.http import HttpInferenceHandler
from reef.inference.types import InferenceStream
from reef.observability.operations import OperationMeasurement, OperationMetrics
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord, RequestType, inference_references
from reef.routing.adapter import RoutingAdapter, RoutingDecision
from reef.routing.lifecycle import PendingWrites
from reef.routing.manifest import RoutingScenario
from reef.routing.selection import TargetSelector

logger = logging.getLogger(__name__)
WriteResult = TypeVar("WriteResult")


@dataclass(frozen=True)
class InferenceRetryPolicy:
    """Retry delays start at ``initial_s`` and grow to ``max_s``; ``timeout_s`` bounds the retry loop."""

    initial_s: float = 0.05
    max_s: float = 1.0
    timeout_s: float = 300.0

    def __post_init__(self) -> None:
        if not 0 < self.initial_s <= self.max_s or self.timeout_s <= 0:
            raise ValueError("inference retry policy requires 0 < initial_s <= max_s and timeout_s > 0")


class InferenceRetryTimeoutError(ServiceUnavailableError):
    """The routed request exhausted its provider deadline.

    Its code is ``inference_retry_timeout``, and it is retryable.
    """

    code = "inference_retry_timeout"


@dataclass(frozen=True)
class RoutedAttempt:
    """One external provider attempt under its request's fixed routing decision.

    The record and decision name the same Scenario. The nonempty request ID and the earlier attempt IDs
    link retries. The start time is monotonic. A stream keeps its measurement until its record is stored.
    """

    item: AgentRecord
    decision: RoutingDecision
    request_id: str
    prior_attempt_ids: tuple[str, ...]
    started: float
    measurement: OperationMeasurement

    def __post_init__(self) -> None:
        if not isinstance(self.decision, RoutingDecision) or self.decision.scenario != self.item.scenario:
            raise ValueError("a routed attempt needs its own Scenario's decision")
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("a routed attempt needs a request ID")
        if type(self.started) not in (float, int) or not math.isfinite(self.started):
            raise ValueError("a routed attempt's start must be a finite monotonic reading")

    def result(
        self,
        response: Mapping[str, Any],
        *,
        execution: str,
        delivery: str,
        client_visible: bool,
    ) -> AgentRecord:
        """Capture the provider response and authoritative routing metadata in this attempt's record."""
        payload = dict(self.item.payload)
        if execution != "completed":
            payload.pop("training", None)
        payload["response"] = {key: value for key, value in response.items() if key != "training"}
        raw = payload.get("metadata")
        metadata = dict(raw) if isinstance(raw, Mapping) else {}
        metadata["routing"] = {
            **self.decision.metadata(),
            "request_id": self.request_id,
            "attempt_index": len(self.prior_attempt_ids) + 1,
            "prior_attempt_ids": list(self.prior_attempt_ids),
            "purpose": "serve",
            "execution_outcome": execution,
            "delivery_outcome": delivery,
            "elapsed_seconds": max(0.0, time.monotonic() - self.started),
            "client_visible": client_visible,
        }
        return replace(self.item, payload={**payload, "metadata": metadata})


@dataclass(frozen=True)
class RoutedScenario:
    """What one routed request reads of its Scenario when it starts.

    Values: ``operations`` measures the request. ``serving_config`` is the override that each provider call of the
    request carries. Purpose: ``RoutedRecords.open_scenario`` makes it; ``RoutedInference`` reads it.
    """

    operations: OperationMetrics
    serving_config: Mapping[str, JsonValue]


class RoutedRecords(ABC):
    """Where routed requests read their Scenario and store their records.

    Control supplies its dispatcher-backed implementation. ``ReplicaRecords`` serves the inference service, which
    has no dispatcher. Each operation can block, so ``RoutedInference`` calls them on a worker thread.
    """

    @abstractmethod
    def open_scenario(self, name: str, model: str, *, create: bool) -> RoutedScenario:
        """The Scenario ``name``. ``model`` is the provider model of the Scenario's default target, which a Scenario
        that this call creates serves. When ``create`` is false, the call creates none. Raise
        ``ScenarioNotFoundError`` when the deployment cannot serve the Scenario."""

    @abstractmethod
    def has_scenario(self, name: str) -> bool:
        """Whether the Scenario ``name`` exists. The read creates nothing. Raise ``ServiceUnavailableError`` when it
        cannot tell."""

    @abstractmethod
    def accept_record(self, item: AgentRecord) -> AgentRecord:
        """Store ``item`` in its Scenario and return the stored record."""


class RoutedInference:
    """Routed calls of a record-only deployment.

    ``records`` owns Scenario records. Pins resolve locally; the ``TargetSelector`` picks the target of
    automatic requests. ``writes`` tracks submitted writes across cancellation when it is given. The retry
    policy bounds aborted buffered calls. ``connections`` is the outbound session that the routed calls share
    (``ProviderConnections``): the owner of the app opens it while the app runs, and each call gives it to the
    target's handler (``HttpInferenceHandler.use_connections``) before it sends.
    """

    def __init__(
        self,
        records: RoutedRecords,
        selector: TargetSelector | None,
        retry: InferenceRetryPolicy,
        writes: PendingWrites | None,
        connections: ProviderConnections,
    ) -> None:
        self.records = records
        self.selector = selector
        self.retry = retry
        self.writes = writes
        self.connections = connections

    async def persist(self, write: Awaitable[WriteResult]) -> WriteResult:
        """Retain submitted writes through request cancellation and drain. Without ``writes``, a cancelled request
        ends only after its write, so the service closes its stores after it (``finish_requests_on_stop``)."""
        if self.writes is not None:
            return await self.writes.run(write)
        return await run_to_end(write)

    async def select_route(
        self, routing: RoutingAdapter, scenario: RoutingScenario, payload: Mapping[str, object]
    ) -> RoutingDecision:
        """Resolve a pin locally, or ask the selector once under the request's captured routing policy."""
        decision = routing.explicit_decision(scenario, payload)
        if decision is not None:
            return decision
        if self.selector is None:
            raise RuntimeError("routing has no target selector")
        return await self.selector.select(routing, scenario, payload)

    async def scenario(
        self, headers: Mapping[str, str], decision: RoutingDecision, model: str, *, create: bool
    ) -> tuple[RequestHeaders, RoutedScenario]:
        """Resolve the request's Scenario before its first provider call, creating it, when ``create`` is
        true, with ``model``, the model of its default target. Track implicit creation as a write."""
        parsed = parse_request_headers(headers, RequestType.INFERENCE)
        if parsed.scenario != decision.scenario:
            raise ValueError("a routed request's headers name another Scenario than its routing decision")
        return parsed, await self.persist(
            asyncio.to_thread(self.records.open_scenario, parsed.scenario, model, create=create)
        )

    @staticmethod
    def attempt(
        parsed: RequestHeaders,
        provider_payload: Mapping[str, Any],
        decision: RoutingDecision,
        request_id: str,
        prior_attempt_ids: tuple[str, ...],
        measurement: OperationMeasurement,
    ) -> RoutedAttempt:
        # Storage also reads artifact_id from legacy payloads. A routed external model has no Reef artifact.
        recorded_payload = {key: value for key, value in provider_payload.items() if key != "artifact_id"}
        tagged = with_request_tags(recorded_payload, parsed)
        item = AgentRecord.create(
            scenario=parsed.scenario,
            request_type=RequestType.INFERENCE,
            payload=tagged,
            references=inference_references(tagged),
        )
        return RoutedAttempt(item, decision, request_id, prior_attempt_ids, time.monotonic(), measurement)

    def accept_routed_record(self, item: AgentRecord, response: object) -> AgentRecord:
        """Store ``item`` in its scenario, falling back to an ASCII-JSON payload if its content cannot be stored."""
        try:
            return self.records.accept_record(item)
        except UNENCODABLE_RECORD_ERRORS as exc:
            request_body = {key: value for key, value in item.payload.items() if key != "response"}
            fallback_payload = fallback_record_payload(
                request_body,
                response,
                exc,
                artifact_id=item.artifact_id,
                kept_metadata_keys=("routing",),
            )
            fallback = replace(item, payload=fallback_payload, references=())
            stored = self.records.accept_record(fallback)
            logger.warning(
                "stored fallback record %s for routed call in %s: %s",
                item.agent_record_id,
                item.scenario,
                fallback_payload[FALLBACK_RECORD_KEY]["reason"],
            )
            return stored

    async def failed(self, attempt: RoutedAttempt, exc: BaseException) -> None:
        """Persist a failure before any provider output reached the client. Translate transport errors after the write."""
        execution = "error"
        if isinstance(exc, asyncio.CancelledError):
            execution = "cancelled"
        elif isinstance(exc, TimeoutError):
            execution = "timeout"
        failure_response = {"error_type": type(exc).__name__}
        item = attempt.result(failure_response, execution=execution, delivery="not_started", client_visible=False)
        await self.persist(asyncio.to_thread(self.accept_routed_record, item, failure_response))
        # ServerTimeoutError is both a TimeoutError and a ClientError. Its timeout takes precedence.
        if isinstance(exc, TimeoutError):
            raise InferenceRetryTimeoutError("routed inference timed out") from exc
        if isinstance(exc, ClientError):
            raise UpstreamStatusError("routed inference upstream connection failed", status=502) from exc

    async def infer_routed(
        self,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        path: str,
        decision: RoutingDecision,
        handler: HttpInferenceHandler,
        *,
        scenario_model: str,
        create: bool,
    ) -> tuple[dict[str, Any], AgentRecord]:
        """Serve a buffered call. Only a provider abort retries; each retry records its preceding attempts.
        ``scenario_model`` is the model of the Scenario's default target, and ``create`` lets the
        request create a missing Scenario (``scenario``)."""
        handler.use_connections(self.connections)
        parsed, scenario = await self.scenario(headers, decision, scenario_model, create=create)
        measurement = scenario.operations.start("serve/request")
        succeeded = False
        deadline = time.monotonic() + self.retry.timeout_s
        delay = self.retry.initial_s
        request_id = uuid.uuid4().hex
        prior_ids: tuple[str, ...] = ()
        try:
            while True:
                sent = handler.request_payload(payload, serving_config=scenario.serving_config)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise InferenceRetryTimeoutError("routed inference retry deadline exceeded")
                attempt = self.attempt(parsed, sent, decision, request_id, prior_ids, measurement)
                try:
                    response = await asyncio.wait_for(handler.post_json(path, sent), timeout=remaining)
                except BaseException as exc:
                    await self.failed(attempt, exc)
                    raise
                aborted = inference_aborted(response)
                item = attempt.result(
                    response,
                    execution="aborted" if aborted else "completed",
                    delivery="not_started" if aborted else "unconfirmed",
                    client_visible=not aborted,
                )
                stored = await self.persist(asyncio.to_thread(self.accept_routed_record, item, response))
                if not aborted:
                    succeeded = True
                    return dict(item.payload["response"]), stored
                prior_ids += (stored.agent_record_id,)
                scenario.operations.increment("serve/retries_total")
                await asyncio.sleep(min(delay, max(0.0, deadline - time.monotonic())))
                delay = min(delay * 2, self.retry.max_s)
        finally:
            measurement.finish(succeeded=succeeded)

    async def start_routed_stream(
        self,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        path: str,
        handler: HttpInferenceHandler,
        *,
        decision: RoutingDecision,
        scenario_model: str,
        create: bool,
    ) -> tuple[InferenceStream, RoutedAttempt]:
        """Open one SSE stream and transfer its lifetime and request measurement to the relay. ``scenario_model`` is
        the model of the Scenario's default target, and ``create`` lets the
        request create a missing Scenario (``scenario``)."""
        handler.use_connections(self.connections)
        parsed, scenario = await self.scenario(headers, decision, scenario_model, create=create)
        measurement = scenario.operations.start("serve/request")
        try:
            sent = handler.request_payload(payload, serving_config=scenario.serving_config)
            attempt = self.attempt(parsed, sent, decision, uuid.uuid4().hex, (), measurement)
            stream = None
            try:
                stream = await handler.post_stream(path, sent)
                content_type = next((v for k, v in stream.headers.items() if k.lower() == "content-type"), "")
                if "text/event-stream" not in content_type.lower():
                    raise UpstreamStatusError("routed streaming requires an SSE response", status=502)
                return stream, attempt
            except BaseException as exc:
                try:
                    if stream is not None:
                        await stream.close()
                finally:
                    await self.failed(attempt, exc)
                raise
        except BaseException:
            measurement.finish(succeeded=False)
            raise

    def record_routed_stream(
        self, pending: RoutedAttempt, response: Mapping[str, Any], *, aborted: bool | None = None
    ) -> AgentRecord:
        """Store the relayed stream once, tracking model aborts separately from interrupted delivery."""
        succeeded = False
        try:
            delivery = response.get("stream_delivery", response)
            complete = isinstance(delivery, Mapping) and delivery.get("complete") is True and not delivery.get("error")
            body = response.get("body")
            if aborted is None:
                body_events: list[Mapping[str, Any]] = []
                if isinstance(body, str):
                    try:
                        body_bytes = body.encode("utf-8")
                    except UnicodeEncodeError:
                        body_bytes = None
                    if body_bytes is not None:
                        body_events = list(stored_stream_events(body_bytes))
                is_aborted = inference_aborted(response) or any(inference_aborted(event) for event in body_events)
            else:
                is_aborted = inference_aborted(response) or aborted
            item = pending.result(
                response,
                execution="aborted" if is_aborted else "completed" if complete else "unknown",
                delivery="unconfirmed" if complete else "incomplete",
                client_visible=bool(body) or complete,
            )
            stored = self.accept_routed_record(item, response)
            succeeded = complete
            return stored
        finally:
            pending.measurement.finish(succeeded=succeeded)
