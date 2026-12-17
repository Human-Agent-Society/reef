"""Transport-independent request handling behind the aiohttp routes.

``RequestHandling`` normalizes typed Reef payloads, resolves the artifact
version before every provider call so concurrent publication cannot change
what gets recorded, and stores each exchange as a record. No aiohttp types appear here;
``reef.control.api.routes`` adapts these methods to HTTP. The harness operations are in
``reef.control.operations.harness``.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Mapping
from typing import Any, TypeVar

from reef.control.dispatcher import Dispatcher
from reef.control.scenario.factory import ModelStart
from reef.core.errors import ScenarioNotFoundError
from reef.inference.api.routed_inference import (
    InferenceRetryPolicy,
    InferenceRetryTimeoutError,
    RoutedInference,
    RoutedRecords,
    RoutedScenario,
)
from reef.inference.interfaces import ProviderConnections
from reef.protocol.http.headers import RequestHeaders, parse_request_headers, scenario_header, with_request_tags
from reef.protocol.http.records import import_record, normalize_request_payload
from reef.protocol.records import AgentRecord, RequestType
from reef.routing.lifecycle import PendingWrites
from reef.routing.manifest import RoutingAdapter
from reef.routing.selection import TargetSelector

logger = logging.getLogger(__name__)
WriteResult = TypeVar("WriteResult")


class DispatcherRecords(RoutedRecords):
    """The Scenarios and records of ``dispatcher``, which also creates a Scenario that does not exist yet, of the
    model of its default target."""

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.dispatcher = dispatcher

    def open_scenario(self, name: str, model: str) -> RoutedScenario:
        scenario = self.dispatcher.get_or_create_scenario(name, ModelStart(model))
        if scenario is None:
            raise ScenarioNotFoundError(f"unknown scenario {name!r}")
        return RoutedScenario(scenario.operations, scenario.served_serving_config())

    def accept_record(self, item: AgentRecord) -> AgentRecord:
        return self.dispatcher.accept_record(item)


class RequestHandling:
    """The request handling of one service app over ``dispatcher``.

    Values: ``inference_url`` is the address at which clients reach the inference service
    (``harness.inference_url``), or ``None``; a client's harness layer sends its model calls there, else to the
    address that the client gave.
    """

    def __init__(
        self,
        dispatcher: Dispatcher,
        *,
        inference_url: str | None = None,
        routing: RoutingAdapter | None = None,
        writes: PendingWrites | None = None,
        selector: TargetSelector | None = None,
        retry_policy: InferenceRetryPolicy | None = None,
        connection_limit: int | None = None,
    ) -> None:
        self._dispatcher = dispatcher
        self.routing = routing
        self.selector = selector
        self.routed = RoutedInference(
            DispatcherRecords(dispatcher),
            selector,
            retry_policy or InferenceRetryPolicy(),
            writes,
            ProviderConnections(connection_limit),
        )
        self.inference_url = None if inference_url is None else inference_url.rstrip("/")

    @property
    def dispatcher(self) -> Dispatcher:
        return self._dispatcher

    async def persist(self, write: Awaitable[WriteResult]) -> WriteResult:
        """Retain a managed child's submitted writes through request cancellation and drain."""
        return await self.routed.persist(write)

    def accept_request(
        self, headers: Mapping[str, str], payload: Mapping[str, Any], *, request_id: str | None = None
    ) -> tuple[str, str]:
        """Queue a training request (``Dispatcher.accept_request``); return its scenario and ID."""
        item = self._dispatcher.accept_request(scenario_header(headers), payload, request_id=request_id)
        return item.scenario, item.id

    def accept(
        self,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        *,
        request_type: RequestType,
        agent_record_id: str | None = None,
    ) -> AgentRecord:
        if request_type is RequestType.INFERENCE:
            raise ValueError("inference requests must use infer()")
        parsed = parse_request_headers(headers, request_type)
        return self._accept(parsed, payload, agent_record_id=agent_record_id)

    def import_record(self, headers: Mapping[str, str], body: Mapping[str, object]) -> AgentRecord:
        """Persist an existing inference or report through ordinary admission.

        A stable client ID makes uploads retryable. The scenario comes from
        the headers, and importing never invokes an inference handler.
        """
        return self._dispatcher.accept_record(self.prepare_import_record(headers, body))

    def import_records(self, headers: Mapping[str, str], body: Mapping[str, object]) -> tuple[AgentRecord, ...]:
        """Import a bounded, atomic batch using the existing record contract."""
        records = body.get("records")
        if body.keys() != {"records"} or not isinstance(records, list) or not 1 <= len(records) <= 1000:
            raise ValueError("body must contain only 'records', an array of 1 to 1000 record objects")
        items: list[AgentRecord] = []
        for record in records:
            if not isinstance(record, Mapping):
                raise ValueError("each record must be an object")
            items.append(self.prepare_import_record(headers, record))
        return self._dispatcher.accept_records(items)

    def prepare_import_record(self, headers: Mapping[str, str], body: Mapping[str, object]) -> AgentRecord:
        return import_record(headers, body)

    def _accept(
        self,
        parsed: RequestHeaders,
        payload: Mapping[str, Any],
        *,
        agent_record_id: str | None = None,
    ) -> AgentRecord:
        normalized_payload, references = normalize_request_payload(parsed.request_type, payload)
        normalized_payload = with_request_tags(normalized_payload, parsed)
        item = AgentRecord.create(
            scenario=parsed.scenario,
            request_type=parsed.request_type,
            payload=normalized_payload,
            agent_record_id=agent_record_id,
            references=references,
            artifact_id=normalized_payload.get("artifact_id"),
        )
        try:
            return self._dispatcher.accept_record(item)
        except Exception as exc:
            logger.warning(
                "dispatcher rejected %s record for scenario %r (record %s): %s: %s",
                parsed.request_type.value,
                parsed.scenario,
                item.agent_record_id,
                type(exc).__name__,
                exc,
            )
            raise


__all__ = [
    "InferenceRetryPolicy",
    "InferenceRetryTimeoutError",
    "RequestHandling",
    "normalize_request_payload",
]
