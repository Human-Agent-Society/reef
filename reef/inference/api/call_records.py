"""The record of a call that an inference replica answered (``CallRecords``)."""

from __future__ import annotations

import asyncio
import base64
import logging
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from reef.core.cancellation import wait_ended
from reef.core.http.wire import RequestHeaders, with_request_tags
from reef.core.records_types import FALLBACK_RECORD_KEY, UNENCODABLE_RECORD_ERRORS, fallback_record_payload
from reef.inference.api.served_models import TrafficChoice, provider_response
from reef.inference.api.streaming import stream_record
from reef.inference.types import InferenceStream
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType, inference_references
from reef.storage.scenario.store import ScenarioStorage

logger = logging.getLogger(__name__)


async def write_record[**Params](write: Callable[Params, str], /, *args: Params.args, **kwargs: Params.kwargs) -> str:
    """Keep a submitted record write alive until it settles, including time queued for a worker.

    Cancelling a bare to_thread await can discard the operation before a busy pool starts it. Wait
    through repeated cancellation so shutdown cannot close the store while it still has a writer.
    """
    pending = asyncio.create_task(asyncio.to_thread(write, *args, **kwargs))
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        await wait_ended(pending)
        if not pending.cancelled() and (error := pending.exception()) is not None:
            logger.error("Could not record a model call after its client disconnected", exc_info=error)
        raise


@dataclass(frozen=True)
class CallRecords:
    """The records of the calls that one inference replica answers.

    Values: ``storage`` holds each scenario's records. ``record`` appends the record of one answered request and
    returns its ID; ``record_stream`` first builds the answer of a stream from what the engine sent. Both write to
    the storage and block, so a caller on the event loop runs them on a thread. If the record's content cannot be
    linked or encoded (``UNENCODABLE_RECORD_ERRORS``), a fallback record carrying ``raw_record`` is stored instead;
    store-unavailable errors propagate.

    Purpose: ``InferenceReplica`` makes one, appends the record of a non-streaming call with it and gives it to its
    ``StreamRelay``, which appends the record of a stream when the stream ends.
    """

    storage: ScenarioStorage

    def prepare_payload(
        self, parsed: RequestHeaders, payload: Mapping[str, Any], traffic: TrafficChoice | None
    ) -> Mapping[str, Any]:
        """Apply request tags, parent, session digest, and traffic-split metadata to ``payload``."""
        recorded = with_request_tags(payload, parsed)
        if traffic is not None:
            existing_metadata = recorded.get("metadata")
            metadata = {
                **(existing_metadata if isinstance(existing_metadata, Mapping) else {}),
                "traffic": {"bucket": traffic.bucket, "weights": dict(traffic.weights.by_artifact)},
            }
            recorded = {**recorded, "metadata": metadata}
        return recorded

    def append(self, item: AgentRecord, *, retry: bool) -> None:
        """Retry a completed stream once before its receipt. The same ID and payload cover a lost commit reply."""
        try:
            self.storage.append_record(item)
        except (OSError, SQLAlchemyError, ReefError):
            if not retry:
                raise
            logger.warning("retrying the append of stream record %s", item.agent_record_id, exc_info=True)
            self.storage.append_record(item)

    def append_fallback(
        self,
        parsed: RequestHeaders,
        agent_record_id: str,
        request_body: object,
        response_body: object,
        error: BaseException,
        artifact_id: str,
        *,
        retry: bool = False,
    ) -> str:
        """Persist an ASCII-JSON fallback record for an answered call whose bodies cannot be linked or encoded."""
        fallback_payload = fallback_record_payload(
            request_body,
            response_body,
            error,
            artifact_id=artifact_id,
            kept_metadata_keys=("traffic",),
        )
        fallback = AgentRecord.create(
            scenario=parsed.scenario,
            request_type=RequestType.INFERENCE,
            agent_record_id=agent_record_id,
            payload=fallback_payload,
            references=(),
            artifact_id=artifact_id,
        )
        self.append(fallback, retry=retry)
        logger.warning(
            "stored fallback record %s for %s: %s",
            fallback.agent_record_id,
            parsed.scenario,
            fallback_payload[FALLBACK_RECORD_KEY]["reason"],
        )
        return fallback.agent_record_id

    def record(
        self,
        parsed: RequestHeaders,
        payload: Mapping[str, Any],
        response: Mapping[str, Any],
        artifact_id: str,
        traffic: TrafficChoice | None = None,
        *,
        retry: bool = False,
    ) -> str:
        """Append the record of one request that the artifact ``artifact_id`` answered; return its ID.

        The stored payload also names ``artifact_id``. With ``traffic``, ``metadata.traffic`` holds the bucket and the
        weights. When building, encoding, or linking the record raises ``UNENCODABLE_RECORD_ERRORS``, stores a fallback
        record carrying ``raw_record`` instead so the answered call is never lost.
        """
        agent_record_id = uuid.uuid4().hex
        recorded: object = payload
        cleaned_response: object = response
        try:
            tagged = self.prepare_payload(parsed, payload, traffic)
            recorded = tagged
            cleaned_response = provider_response(response)
            item = AgentRecord.create(
                scenario=parsed.scenario,
                request_type=RequestType.INFERENCE,
                agent_record_id=agent_record_id,
                payload={
                    **tagged,
                    "artifact_id": artifact_id,
                    "response": cleaned_response,
                },
                references=inference_references(tagged),
                artifact_id=artifact_id,
            )
            self.append(item, retry=retry)
            return item.agent_record_id
        except UNENCODABLE_RECORD_ERRORS as exc:
            return self.append_fallback(
                parsed, agent_record_id, recorded, cleaned_response, exc, artifact_id, retry=retry
            )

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
        try:
            captured = stream_record(
                upstream, raw_body, complete=complete, error=error, aggregated_text=aggregated_text
            )
        except UNENCODABLE_RECORD_ERRORS as exc:
            recorded: object = payload
            try:
                recorded = self.prepare_payload(parsed, payload, traffic)
            except UNENCODABLE_RECORD_ERRORS:
                recorded = payload
            raw_stream = {
                "stream": True,
                "status": upstream.status,
                "complete": complete,
                "body_base64": base64.b64encode(raw_body).decode("ascii"),
                **({"error": error} if error is not None else {}),
            }
            return self.append_fallback(
                parsed, uuid.uuid4().hex, recorded, raw_stream, exc, artifact_id, retry=complete
            )
        return self.record(parsed, payload, captured, artifact_id, traffic, retry=complete)
