"""The record of a call that an inference replica answered (``CallRecords``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.http.wire import RequestHeaders, with_request_tags
from reef.inference.api.served_models import TrafficChoice, provider_response
from reef.inference.api.streaming import stream_record
from reef.inference.types import InferenceStream
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.scenario.store import ScenarioStorage


@dataclass(frozen=True)
class CallRecords:
    """The records of the calls that one inference replica answers.

    Values: ``storage`` holds each scenario's records. ``record`` appends the record of one answered request and
    returns its ID; ``record_stream`` first builds the answer of a stream from what the engine sent. Both write to
    the storage and block, so a caller on the event loop runs them on a thread.

    Purpose: ``InferenceReplica`` makes one, appends the record of a non-streaming call with it and gives it to its
    ``StreamRelay``, which appends the record of a stream when the stream ends.
    """

    storage: ScenarioStorage

    def record(
        self,
        parsed: RequestHeaders,
        payload: Mapping[str, Any],
        response: Mapping[str, Any],
        artifact_id: str,
        traffic: TrafficChoice | None = None,
    ) -> str:
        """Append the record of one request that the artifact ``artifact_id`` answered; return its ID.

        The stored payload also names ``artifact_id``. With ``traffic``, ``metadata.traffic`` holds the bucket and the
        weights.
        """
        recorded = with_request_tags(payload, parsed)
        if traffic is not None:
            metadata = {
                **(recorded.get("metadata") or {}),
                "traffic": {"bucket": traffic.bucket, "weights": dict(traffic.weights.by_artifact)},
            }
            recorded = {**recorded, "metadata": metadata}
        item = AgentRecord.create(
            scenario=parsed.scenario,
            request_type=RequestType.INFERENCE,
            payload={
                **recorded,
                "artifact_id": artifact_id,
                "response": provider_response(response),
            },
            artifact_id=artifact_id,
        )
        self.storage.append_record(item)
        return item.agent_record_id

    def record_stream(
        self,
        parsed: RequestHeaders,
        payload: Mapping[str, Any],
        upstream: InferenceStream,
        raw_body: bytes,
        artifact_id: str,
        traffic: TrafficChoice | None,
        *,
        complete: bool,
        error: str | None,
        aggregated_text: str | object | None,
    ) -> str:
        """Build the stream record off the event loop and append it via ``record``."""
        captured = stream_record(upstream, raw_body, complete=complete, error=error, aggregated_text=aggregated_text)
        return self.record(parsed, payload, captured, artifact_id, traffic)
