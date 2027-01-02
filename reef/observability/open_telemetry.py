"""OpenTelemetry exporter for Reef's record tracing contract.

Importing this module imports the OpenTelemetry SDK. The factory loads it only
when ``observability.tracing.enabled`` is true, so the base installation does
not need the ``opentelemetry`` extra.

Every accepted inference record becomes the root span of its own trace, whose
ids derive from the scenario and record id. A feedback record joins the trace
of the first inference it references and links the others; a committed
training step adds one child span below every record it consumed, so a trace
viewer shows which version an exchange trained. The span attributes follow the
OpenTelemetry GenAI semantic conventions (``gen_ai.*``); Reef's own identifiers
use the ``reef.*`` prefix and the scenario also travels as ``session.id``.
Spans carry the exchange text itself, so the backend sees the scenario's traffic.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import queue
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from numbers import Real
from threading import Event, Lock, Thread
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.id_generator import IdGenerator, RandomIdGenerator
from opentelemetry.trace import Link, NonRecordingSpan, SpanContext, SpanKind, TraceFlags, set_span_in_context
from opentelemetry.util.types import Attributes, AttributeValue

from reef.core.threads import start_daemon_thread
from reef.core.trajectory.atif import exchange_messages
from reef.core.version import __version__
from reef.observability.tracing import TracingSettings
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.observer import RecordObserver

logger = logging.getLogger(__name__)

#: Instrumentation scope name reported with every span.
INSTRUMENTATION_SCOPE = "reef"
#: Span queue capacity for ``BatchSpanProcessor`` so large commits do not drop spans silently.
DEFAULT_MAX_SPAN_QUEUE_SIZE = 32768
#: Export batch size for ``BatchSpanProcessor``.
DEFAULT_MAX_EXPORT_BATCH_SIZE = 512
#: The bytes of spans in one export request. An OpenTelemetry Collector refuses a request above 20 MiB by default.
MAX_EXPORT_REQUEST_BYTES = 8 * 1024 * 1024
#: The bytes that ``span_bytes`` counts for the names, ids, times and short values of a span, and for each link.
SPAN_OVERHEAD_BYTES = 1024
LINK_OVERHEAD_BYTES = 256
#: The bytes that ``span_bytes`` counts for the name, each attribute key and each attribute value, besides the bytes
#: of a text: the tags and lengths, or the bytes of a number.
TEXT_OVERHEAD_BYTES = 16
#: The seconds of failed requests after which the rest of a batch is dropped. A request to a backend that is down
#: fails after 6 to 10 seconds, so a batch waits for one such request and not for each of its requests.
MAX_FAILED_EXPORT_SECONDS = 5.0
#: Maximum pending record/commit notifications waiting for the background trace worker.
DEFAULT_MAX_PENDING_EVENTS = 16384
#: Flush the span processor after this many emitted child spans within one commit.
COMMIT_SPAN_FLUSH_INTERVAL = DEFAULT_MAX_SPAN_QUEUE_SIZE // 2
#: Minimum interval in seconds between warnings about dropped trace events.
DROP_WARNING_INTERVAL_SECONDS = 30.0


def record_span_context(scenario: str, agent_record_id: str) -> SpanContext:
    """The trace and span ids a record's span carries; stable across restarts and hosts."""
    return _span_context("record", scenario, agent_record_id)


def commit_span_context(scenario: str, commit_number: int) -> SpanContext:
    """The trace and span ids a commit's span carries."""
    return _span_context("commit", scenario, str(commit_number))


def _span_context(*identity: str) -> SpanContext:
    digest = hashlib.sha256("\x00".join(identity).encode("utf-8")).digest()
    # The SDK treats zero ids as invalid; a digest prefix of all zeros is astronomically unlikely, but stay valid.
    trace_id = int.from_bytes(digest[:16], "big") or 1
    span_id = int.from_bytes(digest[16:24], "big") or 1
    return SpanContext(trace_id, span_id, is_remote=True, trace_flags=TraceFlags(TraceFlags.SAMPLED))


class PlannedIdGenerator(IdGenerator):
    """Hands the SDK the ids planned for the next span in the current context; random ids otherwise.

    The observer binds ``planned_var`` right before starting a span, so a record's span keeps the same ids on every
    host and after a restart without a global lock.
    """

    def __init__(self) -> None:
        self.planned_var: ContextVar[SpanContext | None] = ContextVar("reef_otel_planned_span_context", default=None)
        self._random = RandomIdGenerator()

    @property
    def planned(self) -> SpanContext | None:
        """The planned span context for the current thread or task."""
        return self.planned_var.get()

    @planned.setter
    def planned(self, value: SpanContext | None) -> None:
        self.planned_var.set(value)

    def generate_trace_id(self) -> int:
        planned = self.planned_var.get()
        if planned is None:
            return self._random.generate_trace_id()
        return planned.trace_id

    def generate_span_id(self) -> int:
        planned = self.planned_var.get()
        if planned is None:
            return self._random.generate_span_id()
        return planned.span_id


def attribute_bytes(texts: Iterable[object], attributes: Iterable[Attributes]) -> int:
    """About the encoded bytes of ``texts`` and of the key and each value of each of ``attributes``, lists included,
    not fewer than their encoded bytes. A text counts its UTF-8 bytes and ``TEXT_OVERHEAD_BYTES``; a number or a
    boolean counts ``TEXT_OVERHEAD_BYTES``."""
    parts = list(texts)
    for mapping in attributes:
        for key, value in (mapping or {}).items():
            parts.append(key)
            parts.extend(value if isinstance(value, Sequence) and not isinstance(value, str) else (value,))
    total = TEXT_OVERHEAD_BYTES * len(parts)
    for part in parts:
        if isinstance(part, str):
            total += len(part) if part.isascii() else len(part.encode("utf-8", "surrogatepass"))
    return total


def span_bytes(span: ReadableSpan) -> int:
    """About the bytes of ``span`` in an export request, not fewer than its encoded bytes: its name and the
    attributes of the span and of its links (``attribute_bytes``), and a fixed size for the rest."""
    attributes = (span.attributes, *(link.attributes for link in span.links))
    return SPAN_OVERHEAD_BYTES + LINK_OVERHEAD_BYTES * len(span.links) + attribute_bytes((span.name,), attributes)


def resource_bytes(resource: Resource) -> int:
    """About the bytes that a request adds once for the spans of ``resource``, not fewer than its encoded bytes: the
    attributes of the resource, such as ``service.name`` and those of ``OTEL_RESOURCE_ATTRIBUTES``, and a fixed size
    for the rest and the instrumentation scope."""
    return SPAN_OVERHEAD_BYTES + attribute_bytes((), (resource.attributes,))


class SizeLimitedSpanExporter(SpanExporter):
    """Send each batch to ``exporter`` in requests of at most ``max_request_bytes``, by the count of ``span_bytes`` and
    ``resource_bytes``.

    ``BatchSpanProcessor`` limits a batch by its number of spans only, and an inference span holds the text of its
    exchange. A backend refuses a request that is too large, and then every span in it is lost. A span that is
    larger than the limit goes in a request of its own.

    Values: ``exporter`` sends the requests, and this exporter alone uses it: ``shutdown`` shuts it down.
    ``max_request_bytes`` is a positive int. ``stopped`` is set by the first ``shutdown`` and never cleared.

    Purpose: ``OpenTelemetryRecordObserver`` gives it to its ``BatchSpanProcessor``, which calls ``export`` on its
    worker thread and ``shutdown`` when the observer closes.
    """

    def __init__(self, exporter: SpanExporter, max_request_bytes: int = MAX_EXPORT_REQUEST_BYTES) -> None:
        if max_request_bytes <= 0:
            raise ValueError("max_request_bytes of a span exporter is a positive int")
        self.exporter = exporter
        self.max_request_bytes = max_request_bytes
        self.stopped = Event()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Export ``spans`` in their order. ``FAILURE`` when a request failed or a span was dropped.

        The requests after a failed one are still sent, until the failed requests took ``MAX_FAILED_EXPORT_SECONDS``
        together. Then the rest of the batch is dropped, with a warning. After ``shutdown`` no request starts: the
        processor waits for its last batches only until its own shutdown timeout, and then shuts this exporter down.
        """
        result = SpanExportResult.SUCCESS
        failed_seconds = 0.0
        delivered_count = 0
        for request in self.requests(spans):
            if self.stopped.is_set():
                logger.warning(
                    "%d OpenTelemetry spans of a batch were not delivered: the exporter was shut down",
                    len(spans) - delivered_count,
                )
                return SpanExportResult.FAILURE
            if failed_seconds >= MAX_FAILED_EXPORT_SECONDS:
                logger.warning(
                    "%d OpenTelemetry spans of a batch were not delivered: the backend refused requests for %.0f s",
                    len(spans) - delivered_count,
                    failed_seconds,
                )
                return SpanExportResult.FAILURE
            started_at = time.monotonic()
            try:
                request_result = self.exporter.export(request)
            except OSError:
                # Some versions of the OTLP exporter raise the error of a lost connection. Each error of ``requests``
                # is an ``OSError``. The batch processor logs any other error, and the rest of the batch is lost.
                logger.exception("could not export %d OpenTelemetry spans", len(request))
                request_result = SpanExportResult.FAILURE
            if request_result is SpanExportResult.SUCCESS:
                delivered_count += len(request)
            else:
                result = SpanExportResult.FAILURE
                failed_seconds += time.monotonic() - started_at
        return result

    def requests(self, spans: Sequence[ReadableSpan]) -> Iterator[list[ReadableSpan]]:
        """The spans of each request, in the order of ``spans``."""
        request: list[ReadableSpan] = []
        request_bytes = 0
        # A request holds each resource of its spans once.
        resources: set[Resource] = set()
        for span in spans:
            size = span_bytes(span) + (0 if span.resource in resources else resource_bytes(span.resource))
            if request and request_bytes + size > self.max_request_bytes:
                yield request
                request, request_bytes, resources = [], 0, set()
                size = span_bytes(span) + resource_bytes(span.resource)
            request.append(span)
            request_bytes += size
            resources.add(span.resource)
        if request:
            yield request

    def shutdown(self) -> None:
        self.stopped.set()
        self.exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.exporter.force_flush(timeout_millis)


class OpenTelemetryRecordObserver(RecordObserver):
    """Export accepted records and commits as OpenTelemetry spans over OTLP/HTTP on a background thread."""

    def __init__(self, config: TracingSettings, *, span_exporter: SpanExporter | None = None) -> None:
        self.config = config
        if span_exporter is None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            span_exporter = OTLPSpanExporter(endpoint=config.endpoint, headers=config.request_headers())
        self._ids = PlannedIdGenerator()
        limits = SpanLimits()
        self._max_attributes = limits.max_span_attributes
        self._provider = TracerProvider(
            span_limits=limits,
            resource=Resource.create({"service.name": config.service_name, "service.version": __version__}),
            id_generator=self._ids,
            shutdown_on_exit=False,
        )
        self._processor = BatchSpanProcessor(
            SizeLimitedSpanExporter(span_exporter),
            max_queue_size=DEFAULT_MAX_SPAN_QUEUE_SIZE,
            max_export_batch_size=DEFAULT_MAX_EXPORT_BATCH_SIZE,
        )
        self._provider.add_span_processor(self._processor)
        self._tracer = self._provider.get_tracer(INSTRUMENTATION_SCOPE, __version__)
        self.pending: queue.Queue[AgentRecord | CommitRecord | None] = queue.Queue(maxsize=DEFAULT_MAX_PENDING_EVENTS)
        self.queue_lock = Lock()
        self.thread: Thread | None = None
        self.closed = False
        self.dropped_events = 0
        self.last_drop_log_at = 0.0

    def record_accepted(self, item: AgentRecord) -> None:
        self.enqueue(item)

    def record_committed(self, commit: CommitRecord) -> None:
        self.enqueue(commit)

    def enqueue(self, event: AgentRecord | CommitRecord) -> None:
        """Queue ``event`` for asynchronous span construction without blocking callers or locks."""
        with self.queue_lock:
            if self.closed:
                return
            if self.thread is None:
                self.thread = start_daemon_thread("reef-otel-traces", self.run_worker)
            # Under the lock, so close cannot stop the worker between the check and the put: an event queued after
            # the worker stopped would never be marked done, and flush would wait for it.
            try:
                self.pending.put_nowait(event)
                return
            except queue.Full:
                pass
        now = time.monotonic()
        with self.queue_lock:
            self.dropped_events += 1
            dropped = self.dropped_events
            should_log = now - self.last_drop_log_at >= DROP_WARNING_INTERVAL_SECONDS
            if should_log:
                self.last_drop_log_at = now
        if should_log:
            logger.warning("dropped OpenTelemetry trace event because queue is full (total dropped: %d)", dropped)

    def run_worker(self) -> None:
        while True:
            event = self.pending.get()
            try:
                if event is None:
                    return
                if isinstance(event, CommitRecord):
                    self.process_commit(event)
                else:
                    self.process_accepted(event)
            except Exception:
                logger.exception("OpenTelemetry record observer failed to export event")
            finally:
                self.pending.task_done()

    def process_accepted(self, item: AgentRecord) -> None:
        attributes: dict[str, AttributeValue] = {
            "session.id": item.scenario,
            "reef.scenario": item.scenario,
            "reef.agent_record_id": item.agent_record_id,
            "reef.request_type": item.request_type.value,
        }
        if item.artifact_id is not None:
            attributes["reef.artifact_id"] = item.artifact_id
        parent: SpanContext | None = None
        links: list[Link] = []
        kind = SpanKind.INTERNAL
        if item.request_type is RequestType.INFERENCE:
            kind = SpanKind.CLIENT
            attributes.update(self.inference_attributes(item.payload))
            model = attributes.get("gen_ai.request.model")
            name = f"chat {model}" if isinstance(model, str) else "chat"
        else:
            name = "feedback"
            attributes.update(self._report_attributes(item.payload))
            if item.references:
                attributes["reef.references"] = list(item.references)
                parent = record_span_context(item.scenario, item.references[0])
                links = [
                    Link(record_span_context(item.scenario, reference), {"reef.agent_record_id": reference})
                    for reference in item.references[1:]
                ]
        tags = tag_attributes(item.payload)
        # The SDK drops attributes past its limit: the first or the last ones, by its version. Only tags may go.
        room = len(tags) if self._max_attributes is None else max(0, self._max_attributes - len(attributes))
        attributes.update(itertools.islice(tags.items(), room))
        self._emit(
            name,
            planned=record_span_context(item.scenario, item.agent_record_id),
            parent=parent,
            kind=kind,
            attributes=attributes,
            links=links,
            timestamp_seconds=item.created_at,
        )

    def process_commit(self, commit: CommitRecord) -> None:
        attributes: dict[str, AttributeValue] = {
            "session.id": commit.scenario,
            "reef.scenario": commit.scenario,
            "reef.commit_number": commit.commit_number,
            "reef.commit_operation": commit.operation,
            "reef.checkpoint": commit.checkpoint,
            "reef.consumed_record_count": len(commit.consumed_ids),
            **commit_artifact_attributes(commit),
        }
        if commit.training_job_id is not None:
            attributes["reef.training_job_id"] = commit.training_job_id
        if commit.component is not None:
            attributes["reef.component"] = commit.component
        for key, value in (commit.metrics or {}).items():
            metric = _attribute_value(value)
            if metric is not None:
                attributes[f"reef.metrics.{key}"] = metric
        commit_context = commit_span_context(commit.scenario, commit.commit_number)
        self._emit(
            f"{commit.operation} commit {commit.commit_number}",
            planned=commit_context,
            parent=None,
            kind=SpanKind.INTERNAL,
            attributes=attributes,
            links=[],
            timestamp_seconds=commit.recorded_at,
        )
        consumed_attributes: dict[str, AttributeValue] = {
            "session.id": commit.scenario,
            "reef.scenario": commit.scenario,
            "reef.commit_number": commit.commit_number,
            **commit_artifact_attributes(commit),
        }
        if commit.training_job_id is not None:
            consumed_attributes["reef.training_job_id"] = commit.training_job_id
        if commit.component is not None:
            consumed_attributes["reef.component"] = commit.component
        for index, agent_record_id in enumerate(sorted(commit.consumed_ids)):
            if index > 0 and index % COMMIT_SPAN_FLUSH_INTERVAL == 0:
                self._processor.force_flush()
            self._emit(
                f"trained in commit {commit.commit_number}",
                planned=_span_context("consumed", commit.scenario, str(commit.commit_number), agent_record_id),
                parent=record_span_context(commit.scenario, agent_record_id),
                kind=SpanKind.INTERNAL,
                attributes={**consumed_attributes, "reef.agent_record_id": agent_record_id},
                links=[Link(commit_context)],
                timestamp_seconds=commit.recorded_at,
            )

    def flush(self) -> None:
        """Wait for queued events to turn into spans and flush the span processor."""
        self.pending.join()
        self._provider.force_flush()

    def close(self) -> None:
        with self.queue_lock:
            if self.closed:
                return
            self.closed = True
            thread = self.thread
        if thread is not None:
            self.pending.put(None)
            thread.join()
        self._provider.shutdown()

    def _emit(
        self,
        name: str,
        *,
        planned: SpanContext,
        parent: SpanContext | None,
        kind: SpanKind,
        attributes: Mapping[str, AttributeValue],
        links: Sequence[Link],
        timestamp_seconds: float,
    ) -> None:
        """Start and end one span at ``timestamp_seconds`` with the planned ids.

        Records carry one timestamp, so their spans have zero duration; the
        time is the moment the record was created, not when it was exported.
        """
        context = None if parent is None else set_span_in_context(NonRecordingSpan(parent))
        timestamp_nanoseconds = int(timestamp_seconds * 1_000_000_000)
        token = self._ids.planned_var.set(planned)
        try:
            span = self._tracer.start_span(
                name,
                context=context,
                kind=kind,
                attributes=attributes,
                links=links,
                start_time=timestamp_nanoseconds,
            )
        finally:
            self._ids.planned_var.reset(token)
        span.end(end_time=timestamp_nanoseconds)

    def inference_attributes(self, payload: Mapping[str, object]) -> dict[str, AttributeValue]:
        attributes: dict[str, AttributeValue] = {"gen_ai.operation.name": "chat"}
        model = payload.get("model")
        if isinstance(model, str) and model:
            attributes["gen_ai.request.model"] = model
        response = payload.get("response")
        response = response if isinstance(response, Mapping) else {}
        response_model = response.get("model")
        if isinstance(response_model, str) and response_model:
            attributes["gen_ai.response.model"] = response_model
        response_id = response.get("id")
        if isinstance(response_id, str) and response_id:
            attributes["gen_ai.response.id"] = response_id
        usage = response.get("usage")
        body = response.get("body")
        if not isinstance(usage, Mapping) and response.get("stream") is True and isinstance(body, str):
            usage = stream_token_usage(body)
        if isinstance(usage, Mapping):
            input_tokens = token_count(usage, "input_tokens", "prompt_tokens")
            if input_tokens is not None:
                attributes["gen_ai.usage.input_tokens"] = input_tokens
            output_tokens = token_count(usage, "output_tokens", "completion_tokens")
            if output_tokens is not None:
                attributes["gen_ai.usage.output_tokens"] = output_tokens
        finish_reasons = _finish_reasons(response)
        if finish_reasons:
            attributes["gen_ai.response.finish_reasons"] = finish_reasons
        request_messages, response_messages = exchange_messages(payload)
        attributes["gen_ai.input.messages"] = _json_text(request_messages)
        attributes["gen_ai.output.messages"] = _json_text(response_messages)
        return attributes

    def _report_attributes(self, payload: Mapping[str, Any]) -> dict[str, AttributeValue]:
        attributes: dict[str, AttributeValue] = {}
        score = _attribute_value(payload.get("score"))
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            attributes["reef.score"] = score
        feedback = payload.get("feedback")
        if feedback is not None:
            attributes["reef.feedback"] = feedback if isinstance(feedback, str) else _json_text(feedback)
        return attributes


def commit_artifact_attributes(commit: CommitRecord) -> dict[str, AttributeValue]:
    """Return component artifact IDs for a commit; none for a record of a local snapshot."""
    components = commit.artifact_ids
    if components is None:
        return {}
    attributes: dict[str, AttributeValue] = {
        f"reef.artifacts.{name}": artifact_id for name, artifact_id in components.items()
    }
    if commit.component is not None:
        attributes["reef.artifact_id"] = components[commit.component]
    return attributes


def tag_attributes(payload: Mapping[str, Any]) -> dict[str, AttributeValue]:
    """The tags of a record as span attributes. Reef stores the ``x-reef-tag-<name>`` headers as an object, which gives
    a ``reef.tag.<name>`` for each text in it. A list that the client's body sends gives one ``reef.tags``."""
    metadata = payload.get("metadata")
    tags = metadata.get("tags") if isinstance(metadata, Mapping) else None
    if isinstance(tags, Mapping):
        return {f"reef.tag.{name}": tag for name, tag in tags.items() if isinstance(tag, str)}
    if isinstance(tags, str) or not isinstance(tags, Sequence):
        return {}
    texts = [tag for tag in tags if isinstance(tag, str)]
    return {"reef.tags": texts} if texts else {}


def stream_token_usage(body: str) -> dict[str, int]:
    """Read cumulative token counts from a recorded provider SSE response without parsing delta chunks."""
    if '"usage"' not in body:
        return {}
    normalized = body.replace("\r\n", "\n").replace("\r", "\n") if "\r" in body else body
    counts: dict[str, int] = {}
    for frame in normalized.split("\n\n"):
        if '"usage"' not in frame:
            continue
        if ('"usage":null' in frame or '"usage": null' in frame) and frame.count('"usage"') == 1:
            continue
        data = "\n".join(line[5:].removeprefix(" ") for line in frame.split("\n") if line.startswith("data:"))
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, Mapping):
            continue
        if event.get("type") == "message_start":
            response = event.get("message")
        elif event.get("type") in ("response.completed", "response.incomplete"):
            response = event.get("response")
        else:
            response = event
        if not isinstance(response, Mapping):
            continue
        usage = response.get("usage")
        if not isinstance(usage, Mapping):
            continue
        # Streaming providers report cumulative totals, not per-chunk increments.
        for name, alias in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
            count = token_count(usage, name, alias)
            if count is not None:
                counts[name] = count
    return counts


def token_count(usage: Mapping[str, object], *keys: str) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _finish_reasons(response: Mapping[str, Any]) -> list[str]:
    choices = response.get("choices")
    if isinstance(choices, list):
        reasons = [choice.get("finish_reason") for choice in choices if isinstance(choice, Mapping)]
        return [reason for reason in reasons if isinstance(reason, str)]
    stop_reason = response.get("stop_reason")
    return [stop_reason] if isinstance(stop_reason, str) else []


def _attribute_value(value: object) -> AttributeValue | None:
    """A metric or score as an attribute: finite numbers, booleans and strings pass, everything else is dropped."""
    if isinstance(value, (bool, str)):
        return value
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        return value if isinstance(value, int) else number
    return None


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


__all__ = [
    "INSTRUMENTATION_SCOPE",
    "OpenTelemetryRecordObserver",
    "PlannedIdGenerator",
    "commit_span_context",
    "record_span_context",
]
