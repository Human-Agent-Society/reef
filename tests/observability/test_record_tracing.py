"""Record tracing: the storage observer, its OpenTelemetry exporter, and the wiring through a dispatcher."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Sequence
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.control.assembly import assemble_dispatcher
from reef.core import threads
from reef.core.artifact_selection import ArtifactSelection
from reef.core.http.wire import RequestHeaders, with_request_tags
from reef.core.snapshot import SnapshotRef
from reef.inference.api.streaming import stream_record
from reef.observability.factory import build_record_observer
from reef.observability.tracing import TracingSettings
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.observer import RecordObserver
from reef.storage.scenario.samples import consumed_sample_id
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.artifact_versions import ImportingComponent
from tests.support.coordination import memory_coordination
from tests.support.json_reads import count_json_reads
from tests.support.records import report, token_inference
from tests.support.request_training import train_on_request
from tests.support.runtime_stubs import live_objects
from tests.support.sse_streams import FakeStream
from tests.support.threads import FailingThread

# -- configuration -----------------------------------------------------------


@pytest.mark.property
def test_tracing_settings_defaults_to_disabled_and_rejects_unknown_settings() -> None:
    assert TracingSettings.from_mapping(None) == TracingSettings()
    assert TracingSettings.from_mapping({}).enabled is False
    for enabled in (False, True):
        for key in ("service-name", "service_name"):
            service = service_config_from_mapping(
                {"reef": {}, "observability": {"tracing": {key: "reef", "enabled": enabled}}}
            )
            settings = TracingSettings.from_mapping(service.tracing_config)
            assert settings.enabled is enabled
            assert settings.service_name == "reef"
    with pytest.raises(ValueError, match=r"observability\.tracing does not take exporter; it takes"):
        TracingSettings.from_mapping({"enabled": True, "exporter": "jaeger"})
    with pytest.raises(ValueError, match="headers must map header names to strings"):
        TracingSettings.from_mapping({"headers": {"Authorization": 1}})
    with pytest.raises(ValueError, match="endpoint must be a non-empty string"):
        TracingSettings.from_mapping({"endpoint": " "})
    with pytest.raises(ValueError, match="must be an object"):
        TracingSettings.from_mapping("http://localhost:4318")
    with pytest.raises(ValueError, match=r"set observability\.tracing\.authorization"):
        TracingSettings.from_mapping({"headers": {"authorization": "Basic abc"}})
    # The constructor checks the same conditions as the section reader.
    with pytest.raises(ValueError, match="service-name must be a non-empty string"):
        TracingSettings(service_name=" ")


@pytest.mark.integration
def test_tracing_settings_take_both_spellings_and_keep_the_header_names() -> None:
    for spelling in ("service-name", "service_name"):
        headers = {"x-team": "ml", "x_team": "a"}
        tracing = {
            "enabled": True,
            "endpoint": " http://collector:4318/v1/traces ",
            spelling: "reef-prod",
            "headers": headers,
        }
        settings = service_config_from_mapping({"reef": {}, "observability": {"tracing": tracing}})
        config = TracingSettings.from_mapping(settings.tracing_config)
        headers.clear()
        assert config.enabled and config.endpoint == "http://collector:4318/v1/traces"
        assert (config.service_name, config.headers) == ("reef-prod", {"x-team": "ml", "x_team": "a"})
        outgoing = config.request_headers()
        assert outgoing == {"x-team": "ml", "x_team": "a"}
        outgoing["x-team"] = "changed"
        assert config.request_headers() == {"x-team": "ml", "x_team": "a"}
    with pytest.raises(ValueError, match=r"observability\.tracing names service-name twice, in both spellings"):
        TracingSettings.from_mapping({"service-name": "a", "service_name": "b"})


@pytest.mark.integration
def test_tracing_credential_comes_from_config_or_environment_and_stays_out_of_repr() -> None:
    for literal in (None, "", " Basic configured-key "):
        for fallback in (None, "Basic environment-key"):
            environment = {} if fallback is None else {"REEF_TRACING_AUTHORIZATION": fallback}
            for headers in ({}, {"x-team": "ml"}):
                section: dict[str, object] = {"headers": headers} if headers else {}
                if literal is not None:
                    section["authorization"] = literal
                service = service_config_from_mapping({"reef": {}, "observability": {"tracing": section}})
                config = TracingSettings.from_mapping(service.tracing_config, environ=environment)
                selected = fallback if literal is None else literal.strip() or None
                expected = dict(headers)
                if selected:
                    expected["Authorization"] = selected
                assert config.authorization == selected
                assert config.request_headers() == (expected or None)
                assert "configured-key" not in repr(config) and "environment-key" not in repr(config)


@pytest.mark.integration
def test_disabled_tracing_builds_no_observer_and_needs_no_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "reef.observability.open_telemetry", None)
    assert build_record_observer(None) is None
    for config in ({}, {"observability": {"tracing": {"enabled": False, "endpoint": "http://c:4318"}}}):
        settings = service_config_from_mapping({"reef": {}, **config})
        assert settings.tracing_config == config.get("observability", {}).get("tracing", {})
        assert build_record_observer(settings.tracing_config) is None
    # Under the same missing dependency, enabling tracing must fail explicitly.
    with pytest.raises(ValueError, match="requires the OpenTelemetry SDK"):
        build_record_observer({"enabled": True})
    assert build_record_observer({"enabled": False}) is None


# -- OpenTelemetry exporter ----------------------------------------------------


def observer_and_exporter(**overrides):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from reef.observability.open_telemetry import OpenTelemetryRecordObserver

    exporter = InMemorySpanExporter()
    observer = OpenTelemetryRecordObserver(TracingSettings(enabled=True, **overrides), span_exporter=exporter)
    return observer, exporter


def finished_spans(observer, exporter):
    observer.close()
    return {span.name: span for span in exporter.get_finished_spans()}


@pytest.mark.integration
def test_traces_deliver_once_after_thread_start_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    observer, exporter = observer_and_exporter()
    event = token_inference("retry", model="qwen")
    with closing(observer):
        with monkeypatch.context() as fault:
            fault.setattr(threads, "Thread", FailingThread)
            with pytest.raises(RuntimeError, match="cannot start thread"):
                observer.record_accepted(event)
            assert observer.thread is None and observer.pending.empty()
        observer.record_accepted(event)
    (span,) = exporter.get_finished_spans()
    assert span.attributes["reef.agent_record_id"] == "retry"


@pytest.mark.integration
def test_service_tracing_settings_reach_the_otlp_collector(monkeypatch) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    # Read the protobuf as sent by the SDK, independently of any operator's compression settings.
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_COMPRESSION", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_COMPRESSION", raising=False)
    requests = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers, body))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", "0")
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Collector) as server:
        tracing = {
            "enabled": True,
            "endpoint": f"  http://127.0.0.1:{server.server_port}/collector/traces  ",
            "headers": {"x-team": "ml"},
            "service_name": "reef-prod",
        }
        settings = service_config_from_mapping({"reef": {}, "observability": {"tracing": tracing}})
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            observer = build_record_observer(
                settings.tracing_config, environ={"REEF_TRACING_AUTHORIZATION": "Basic env"}
            )
            assert observer is not None
            with closing(observer):
                observer.record_accepted(token_inference("i1", model="qwen"))
        finally:
            server.shutdown()
            worker.join()

    ((path, headers, body),) = requests
    assert path == "/collector/traces"
    assert headers["x-team"] == "ml" and headers["Authorization"] == "Basic env"
    (batch,) = ExportTraceServiceRequest.FromString(body).resource_spans
    assert {a.key: a.value.string_value for a in batch.resource.attributes}["service.name"] == "reef-prod"
    (span,) = [span for scope in batch.scope_spans for span in scope.spans]
    assert span.name == "chat qwen"
    assert {a.key: a.value.string_value for a in span.attributes}["reef.agent_record_id"] == "i1"


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.lists(st.integers(1, 12), min_size=1, max_size=8, unique=True))
@example([1, 2])
@example([2, 1, 4])
def test_feedback_and_training_join_the_referenced_inferences_across_observers(indices: list[int]) -> None:
    observer, exporter = observer_and_exporter()
    item = AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload={
            "model": "qwen",
            "system": "be brief",
            "messages": [{"role": "user", "content": "2+2?"}],
            "artifact_id": "artifact-3",
            "metadata": {"tags": ["eval", "smoke"]},
            "response": {
                "id": "chatcmpl-1",
                "model": "qwen-served",
                "choices": [{"message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 1},
            },
        },
        agent_record_id="i1",
        created_at=1_700_000_000.5,
        artifact_id="artifact-3",
    )
    from reef.observability.open_telemetry import commit_span_context, record_span_context

    ids = [f"i{i}" for i in indices]
    observer.record_accepted(item)
    span = finished_spans(observer, exporter)["chat qwen"]

    # Literal IDs: a report that a later process or release records joins this trace.
    assert span.context.trace_id == 0x62AB298D25D6F809E3C1DC678E10C866
    assert span.context.span_id == 0x161FDF4BF6304C74
    assert span.parent is None
    assert span.kind.name == "CLIENT"
    assert span.start_time == span.end_time == 1_700_000_000_500_000_000
    assert span.resource.attributes["service.name"] == "reef"
    assert dict(span.attributes) == {
        "session.id": "math",
        "reef.scenario": "math",
        "reef.agent_record_id": "i1",
        "reef.request_type": "inference",
        "reef.artifact_id": "artifact-3",
        "reef.tags": ("eval", "smoke"),
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "qwen",
        "gen_ai.response.model": "qwen-served",
        "gen_ai.response.id": "chatcmpl-1",
        "gen_ai.usage.input_tokens": 7,
        "gen_ai.usage.output_tokens": 1,
        "gen_ai.response.finish_reasons": ("stop",),
        "gen_ai.input.messages": '[{"content": "be brief", "role": "system"}, {"content": "2+2?", "role": "user"}]',
        "gen_ai.output.messages": '[{"content": "4", "role": "assistant"}]',
    }
    # Later processes receive only the IDs.
    observer, exporter = observer_and_exporter()
    for key in ids:
        observer.record_accepted(token_inference(key, model="qwen", messages=[{"role": "user", "content": "hi"}]))
    observer.record_accepted(report("r1", *ids, score=0.25, feedback="secret transcript"))
    observer.record_accepted(report("r2", feedback={"note": "good"}))
    observer.close()
    spans = {span.attributes["reef.agent_record_id"]: span for span in exporter.get_finished_spans()}

    assert json.loads(spans[ids[0]].attributes["gen_ai.input.messages"]) == [{"role": "user", "content": "hi"}]
    scored = spans["r1"]
    first = record_span_context("math", ids[0])
    assert scored.name == "feedback"
    assert scored.context.trace_id == first.trace_id == spans[ids[0]].context.trace_id
    assert scored.parent.span_id == first.span_id
    assert scored.context.span_id == record_span_context("math", "r1").span_id
    assert [link.context.trace_id for link in scored.links] == [spans[key].context.trace_id for key in ids[1:]]
    assert scored.attributes["reef.score"] == 0.25
    assert scored.attributes["reef.references"] == tuple(ids)
    assert scored.attributes["reef.feedback"] == "secret transcript"

    unreferenced = spans["r2"]
    assert unreferenced.parent is None
    assert unreferenced.context.trace_id == record_span_context("math", "r2").trace_id
    assert json.loads(unreferenced.attributes["reef.feedback"]) == {"note": "good"}
    assert len(exporter.get_finished_spans()) == len(ids) + 2
    assert [link.context.span_id for link in scored.links] == [spans[key].context.span_id for key in ids[1:]]
    records = spans
    observer, exporter = observer_and_exporter()
    commit = CommitRecord(
        scenario="math",
        commit_number=3,
        snapshot=SnapshotRef(revision="v3", parent_revision="v2"),
        selection=ArtifactSelection({"harness": "artifact:h3", "weights": "artifact:w2"}),
        checkpoint=True,
        algorithm_state=None,
        high_water_sequence=9,
        high_water_offset=0,
        consumed_ids=frozenset(set(ids)),
        recorded_at=1_700_000_100.0,
        metrics={"loss": 0.5, "selected": True, "label": "ok", "nan": float("nan"), "nested": {"x": 1}},
        training_job_id="job-3",
        component="harness",
    )
    observer.record_committed(commit)
    observer.close()
    spans = exporter.get_finished_spans()

    assert len(spans) == len(ids) + 1
    (step,) = [span for span in spans if span.name == "training commit 3"]
    assert step.context.trace_id == commit_span_context("math", 3).trace_id
    assert step.context.span_id == commit_span_context("math", 3).span_id
    assert step.parent is None
    assert step.attributes["reef.commit_number"] == 3
    assert step.attributes["reef.component"] == "harness"
    assert step.attributes["reef.artifact_id"] == "artifact:h3"
    assert step.attributes["reef.artifacts.weights"] == "artifact:w2"
    assert step.attributes["reef.consumed_record_count"] == len(ids)
    assert step.attributes["reef.training_job_id"] == "job-3"
    assert step.attributes["reef.metrics.loss"] == 0.5
    assert step.attributes["reef.metrics.selected"] is True
    assert step.attributes["reef.metrics.label"] == "ok"
    assert "reef.metrics.nan" not in step.attributes
    assert "reef.metrics.nested" not in step.attributes

    consumed = {span.attributes["reef.agent_record_id"]: span for span in spans if span.name == "trained in commit 3"}
    assert set(consumed) == set(ids)
    for agent_record_id, span in consumed.items():
        expected_parent = record_span_context("math", agent_record_id)
        assert span.context.trace_id == expected_parent.trace_id == records[agent_record_id].context.trace_id
        assert span.parent.span_id == records[agent_record_id].context.span_id
        assert span.parent.span_id == expected_parent.span_id
        assert [link.context.span_id for link in span.links] == [step.context.span_id]
        assert span.attributes["reef.artifact_id"] == "artifact:h3"
        assert span.attributes["reef.component"] == "harness"


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(0, 10**6), st.integers(0, 10**6))
@example(15, 5)
@example(0, 0)
def test_exported_usage_agrees_across_streaming_providers_and_prefers_captured_counts(prompt, output):
    usage = {"input_tokens": prompt, "output_tokens": output}
    chat = {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": output}}
    streams = {
        "chat": 'data: {"choices":[{"delta":{"content":"hello"}}],"usage":null}\n\n'
        f"data: {json.dumps(chat)}\n\ndata: [DONE]\n\n",
        "complete": 'event: response.completed\r\ndata: {"type":"response.completed",\r\n'
        'data: "response":' + json.dumps({"usage": usage}) + "}\r\n\r\n",
        "incomplete": "data: " + json.dumps({"type": "response.incomplete", "response": {"usage": usage}}) + "\n\n",
        "cumulative": "".join(
            f"data: {json.dumps(event)}\n\n"
            for event in (
                {"type": "message_start", "message": {"usage": {"input_tokens": prompt, "output_tokens": 0}}},
                {"type": "message_delta", "usage": {"output_tokens": output // 2}},
                {"type": "message_delta", "usage": {"output_tokens": output}},
                {"type": "message_stop"},
            )
        ),
    }
    observer, exporter = observer_and_exporter()
    with closing(observer):
        for name, body in streams.items():
            response = stream_record(FakeStream(), body.encode(), complete=True)
            observer.record_accepted(token_inference(name, model="qwen", response=response))
            assert response["body"] == body and "usage" not in response
        override = {"stream": True, "body": streams["chat"], "usage": {"input_tokens": prompt + 1, "output_tokens": 0}}
        observer.record_accepted(token_inference("captured", model="qwen", response=override))
    spans = {span.attributes["reef.agent_record_id"]: span.attributes for span in exporter.get_finished_spans()}
    for name in streams:
        assert spans[name]["gen_ai.usage.input_tokens"] == prompt
        assert spans[name]["gen_ai.usage.output_tokens"] == output
    assert spans["captured"]["gen_ai.usage.input_tokens"] == prompt + 1
    assert spans["captured"]["gen_ai.usage.output_tokens"] == 0


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.text(max_size=200))
@example("hello")
def test_streaming_records_without_usage_do_not_invent_token_counts(content: str) -> None:
    event = {"choices": [{"delta": {"content": content}}]}
    body = f": keepalive\n\ndata: {{broken json}}\n\ndata: {json.dumps(event)}\n\ndata: [DONE]\n\n"
    observer, exporter = observer_and_exporter()
    observer.record_accepted(token_inference("stream", model="qwen", response={"stream": True, "body": body}))
    attributes = finished_spans(observer, exporter)["chat qwen"].attributes
    assert "gen_ai.usage.input_tokens" not in attributes
    assert "gen_ai.usage.output_tokens" not in attributes


# -- storage observer ---------------------------------------------------------


class _CapturingObserver(RecordObserver):
    def __init__(self) -> None:
        self.accepted: list[str] = []
        self.committed: list[CommitRecord] = []
        self.closed = False

    def record_accepted(self, item: AgentRecord) -> None:
        self.accepted.append(item.agent_record_id)

    def record_committed(self, commit: CommitRecord) -> None:
        self.committed.append(commit)

    def close(self) -> None:
        self.closed = True


class _FailingObserver(_CapturingObserver):
    def record_accepted(self, item: AgentRecord) -> None:
        super().record_accepted(item)
        raise RuntimeError("collector down")

    def record_committed(self, commit: CommitRecord) -> None:
        super().record_committed(commit)
        raise RuntimeError("collector down")


@pytest.mark.integration
def test_storage_notifications_survive_failures_and_dispatcher_replay(tmp_path) -> None:
    observer: _CapturingObserver = _FailingObserver()
    second = _CapturingObserver()
    storage = SQLiteScenarioStorage(tmp_path / "records", observers=(observer, second))
    store = storage.open("math")
    try:
        first = store.records.append_result(token_inference("i1"))
        retry = store.records.append_result(token_inference("i1"))
        assert first.inserted and not retry.inserted
        assert store.records.append(report("r1", "i1")).agent_record_id == "r1"
        assert store.records.read("math", "i1") is not None
        commit = CommitRecord(
            scenario="math",
            commit_number=1,
            snapshot=SnapshotRef(revision="v1", parent_revision=None),
            checkpoint=False,
            algorithm_state=None,
            high_water_sequence=2,
            high_water_offset=0,
            consumed_ids=frozenset({"i1", "r1"}),
        )
        recorded = store.append_commit(expected_commit_number=0, commit=commit)
        assert store.history() == (recorded,)
    finally:
        store.close()
        storage.close()

    assert observer.accepted == ["i1", "r1"]
    assert [commit.commit_number for commit in observer.committed] == [1]
    assert observer.committed[0].consumed_ids == frozenset({"i1", "r1"})
    assert observer.closed
    assert second.accepted == observer.accepted
    assert second.committed == [recorded]
    assert second.closed
    # Run a complete job through the dispatcher with the same observer order.
    failed = _FailingObserver()
    observer = _CapturingObserver()
    component = ImportingComponent(tmp_path / "checkpoints")
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(component, component.inference),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "dispatched", observers=(failed, observer)),
        coordination=memory_coordination(),
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        assert scenario is not None
        served = scenario.serving_artifact_id()
        dispatcher.records.accept_record(token_inference("i1", artifact_id=served))
        dispatcher.records.accept_record(token_inference("i1", artifact_id=served))
        dispatcher.records.accept_record(report("r1", "i1"))
        dispatcher.records.accept_record(report("r1", "i1"))
        train_on_request(dispatcher, "math", "t1", request_id="q1")
    finally:
        dispatcher.close()

    assert observer.accepted == ["i1", "r1"]
    # The job's submission consumes the request and its sample; its checkpoint and its end commit after it.
    assert [(commit.scenario, commit.commit_number, commit.consumed_ids) for commit in observer.committed] == [
        ("math", 1, frozenset({"q1", consumed_sample_id("t1")})),
        ("math", 2, frozenset()),
        ("math", 3, frozenset()),
    ]
    assert observer.closed
    assert failed.closed and failed.accepted == observer.accepted and failed.committed == observer.committed


@pytest.mark.integration
@pytest.mark.parametrize("flush_first", [False, True])
def test_close_drains_large_commits_and_an_event_racing_with_shutdown(
    monkeypatch: pytest.MonkeyPatch, flush_first
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from reef.observability.open_telemetry import OpenTelemetryRecordObserver

    release_export = threading.Event()
    exporting = threading.Event()

    class BlockingExporter(InMemorySpanExporter):
        def export(self, spans):
            exporting.set()
            assert release_export.wait(timeout=60)
            return super().export(spans)

    exporter = BlockingExporter()
    observer = OpenTelemetryRecordObserver(TracingSettings(enabled=True), span_exporter=exporter)
    commit = CommitRecord(
        scenario="math",
        commit_number=1,
        snapshot=SnapshotRef(revision="v1", parent_revision=None),
        checkpoint=False,
        algorithm_state=None,
        high_water_sequence=5000,
        high_water_offset=0,
        consumed_ids=frozenset(f"r-{index}" for index in range(5000)),
        recorded_at=1_700_000_000.0,
    )
    workers = []
    process_commit = observer.process_commit

    def process(event) -> None:
        workers.append(threading.current_thread())
        process_commit(event)

    monkeypatch.setattr(observer, "process_commit", process)
    observer.record_committed(commit)
    # The spans exist while the exporter still blocks, so they wait in the queue of the span processor.
    observer.pending.join()
    if not flush_first:
        closing = threading.Event()
        put = observer.pending.put

        def signal_stop(event):
            if event is None:
                closing.set()
            put(event)

        monkeypatch.setattr(observer.pending, "put", signal_stop)
        shutdown = threading.Thread(target=observer.close)
        shutdown.start()
        try:
            assert exporting.wait(30) and closing.wait(30)
            assert shutdown.is_alive()
        finally:
            release_export.set()
            shutdown.join(30)
        assert not shutdown.is_alive()
        delivered = exporter.get_finished_spans()
        assert len(delivered) == 5001
        assert {
            span.attributes["reef.agent_record_id"] for span in delivered if span.name == "trained in commit 1"
        } == commit.consumed_ids
        return
    release_export.set()
    observer.flush()
    assert len(exporter.get_finished_spans()) == 5001 and workers == [observer.thread]
    closer = threading.Thread(target=observer.close)
    put_nowait = observer.pending.put_nowait

    def close_before_the_put(event) -> None:
        # A close that starts after the closed check and before the put.
        closer.start()
        closer.join(timeout=0.3)
        put_nowait(event)

    monkeypatch.setattr(observer.pending, "put_nowait", close_before_the_put)
    observer.record_accepted(token_inference("racing"))
    closer.join(timeout=5.0)
    assert not closer.is_alive()
    # The worker took the event before it stopped, so a flush has nothing to wait for.
    assert observer.pending.unfinished_tasks == 0
    assert observer.thread is not None and not observer.thread.is_alive()
    observer.record_accepted(token_inference("late"))
    spans = exporter.get_finished_spans()
    assert len(spans) == 5002 and spans[-1].attributes["reef.agent_record_id"] == "racing"
    assert {
        span.attributes["reef.agent_record_id"] for span in spans if span.name == "trained in commit 1"
    } == commit.consumed_ids


@pytest.mark.integration
@pytest.mark.parametrize(
    "text",
    ["x" * 984, "é" * 492, ("x" * 84,) * 10, ("",) * 62],
    ids=["ASCII", "two bytes for each character", "a list of texts", "a list of empty texts"],
)
@pytest.mark.parametrize("raises", [False, True], ids=["a request fails", "a request raises"])
def test_a_batch_is_exported_in_requests_below_the_size_limit(text: str | tuple[str, ...], raises: bool) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    from reef.observability.open_telemetry import SizeLimitedSpanExporter, resource_bytes, span_bytes

    class SecondRequestFails(SpanExporter):
        """Records the span names of each request; the second request fails, or raises when ``raises``."""

        def __init__(self) -> None:
            self.requests: list[list[str]] = []

        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            self.requests.append([span.name for span in spans])
            if len(self.requests) == 2 and raises:
                raise ConnectionError("the backend closed the connection")
            return SpanExportResult.FAILURE if len(self.requests) == 2 else SpanExportResult.SUCCESS

    small = [ReadableSpan(name=f"small-{index}", attributes={"text": text}) for index in range(5)]
    large = ReadableSpan(name="large", attributes={"text": text * 10})

    def batches(spans, capacity):
        names = [span.name for span in spans]
        return [names[i : i + capacity] for i in range(0, len(names), capacity)]

    for capacity in (1, 2, 3):
        budget = capacity * span_bytes(small[0]) + resource_bytes(small[0].resource)
        for position in range(len(small) + 1):
            exporter = SecondRequestFails()
            limited = SizeLimitedSpanExporter(exporter, max_request_bytes=budget)
            result = limited.export([*small[:position], large, *small[position:]])

            expected = [*batches(small[:position], capacity), ["large"], *batches(small[position:], capacity)]
            assert exporter.requests == expected, (capacity, position)
            assert result is SpanExportResult.FAILURE


@pytest.mark.property
@pytest.mark.parametrize(
    "name, attributes, link_attributes",
    [
        ("commit", {f"reef.metrics.{'k' * 1024}-{index}": 0.5 for index in range(64)}, ()),
        ("chat " + "m" * 4096, {"gen_ai.request.model": "m" * 4096}, ()),
        ("tags", {"reef.tags": ("",) * 12288}, ()),
        ("texts", {"text": "é" * 2048, "flag": True, "count": 2**62}, ()),
        ("feedback", {"reef.references": ("r" * 8192,) * 2}, ({"reef.agent_record_id": "r" * 8192},) * 2),
    ],
    ids=["long attribute keys", "a long name", "a list of empty texts", "texts and numbers", "long link references"],
)
def test_the_size_estimate_of_a_span_is_not_below_its_encoded_size(
    name: str, attributes: dict[str, str | int | tuple[str, ...]], link_attributes: tuple[dict[str, str], ...]
) -> None:
    # A batch of spans that each fit would otherwise go in one request that a backend refuses.
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.trace import Link, SpanContext

    from reef.observability.open_telemetry import span_bytes

    context = SpanContext(trace_id=2**128 - 1, span_id=2**64 - 1, is_remote=False)
    links = [Link(context, attributes) for attributes in link_attributes]
    for size in (0, 1, 127, 128, 16383, 16384):
        fields = attributes if size == 0 else {**attributes, "boundary": "x" * size}
        span = ReadableSpan(
            name=name, context=context, attributes=fields, links=links, start_time=2**63, end_time=2**63
        )
        assert span_bytes(span) >= encode_spans([span]).ByteSize(), (name, size)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 8192), st.integers(1, 16384), st.integers(2, 8), st.booleans())
@example(8192, 16384, 4, False)
def test_resource_limits_match_the_encoded_otlp_batches(
    resource_size: int, payload_size: int, count: int, alternate: bool
) -> None:
    # The service name and OTEL_RESOURCE_ATTRIBUTES have no length limit, and each request holds the resource once.
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExporter
    from opentelemetry.trace import SpanContext

    from reef.observability.open_telemetry import SizeLimitedSpanExporter, span_bytes

    resources = [Resource.create({"service.name": char * resource_size}) for char in "sé"]
    spans = [
        ReadableSpan(
            name=f"span-{index}",
            context=SpanContext(trace_id=1, span_id=index + 1, is_remote=False),
            attributes={"text": "x" * payload_size},
            resource=resources[index % 2 if alternate else 0],
            start_time=1,
            end_time=2,
        )
        for index in range(count)
    ]
    max_request_bytes = max(2 * span_bytes(spans[0]), max(encode_spans([s]).ByteSize() for s in spans))
    requests = list(SizeLimitedSpanExporter(SpanExporter(), max_request_bytes=max_request_bytes).requests(spans))
    assert [s for request in requests for s in request] == spans
    for request in requests:
        encoded = encode_spans(request)
        assert len(encoded.resource_spans) == len({s.resource for s in request})
        ids = [s.name for group in encoded.resource_spans for scope in group.scope_spans for s in scope.spans]
        assert sorted(ids) == sorted(s.name for s in request)
    assert max(encode_spans(request).ByteSize() for request in requests) <= max_request_bytes


@pytest.mark.integration
def test_export_budget_counts_only_failures_and_never_starts_after_shutdown(monkeypatch, caplog) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    from reef.observability import open_telemetry

    class ScriptedBackend(SpanExporter):
        def __init__(self, script: str):
            self.script = script
            self.requests: list[list[str]] = []
            self.elapsed = 0
            self.shutdown_count = 0

        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            action = self.script[len(self.requests)]
            self.requests.append([s.name for s in spans])
            if action == "S":
                limited.shutdown()
            if action == "O":
                self.elapsed += 1
                raise OSError("collector unavailable")
            if action in ("F", "X"):
                self.elapsed += 1 if action == "F" else 3
                return SpanExportResult.FAILURE
            self.elapsed += 10
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            self.shutdown_count += 1

    monkeypatch.setattr(open_telemetry, "MAX_FAILED_EXPORT_SECONDS", 2)
    # Slow successes do not count. Explicit failures and connection losses share the same budget.
    for script, sent, dropped in (
        ("X...", 1, 4),
        ("S..", 1, 2),
        (".F.O.", 4, 3),
        ("OF..", 2, 4),
        ("F.S.", 3, 2),
        ("...", 3, 0),
    ):
        caplog.clear()
        backend = ScriptedBackend(script)
        monkeypatch.setattr(open_telemetry, "time", SimpleNamespace(monotonic=lambda backend=backend: backend.elapsed))
        limited = open_telemetry.SizeLimitedSpanExporter(backend, max_request_bytes=1)
        spans = [ReadableSpan(name=f"span-{i}") for i in range(len(script))]
        assert limited.export(spans) is (SpanExportResult.FAILURE if dropped else SpanExportResult.SUCCESS)
        assert backend.requests == [[s.name] for s in spans[:sent]]
        assert backend.shutdown_count == int("S" in script)
        if dropped:
            message = f"{dropped} OpenTelemetry spans of a batch were not delivered"
            if "S" in script:
                message += ": the exporter was shut down"
                assert limited.export(spans) is SpanExportResult.FAILURE and len(backend.requests) == sent
            assert message in caplog.text
    with pytest.raises(ValueError, match="max_request_bytes"):
        open_telemetry.SizeLimitedSpanExporter(backend, max_request_bytes=0)


@pytest.mark.integration
def test_long_prompts_cross_otlp_requests_without_reordering_or_duplication() -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    from reef.observability.open_telemetry import MAX_EXPORT_REQUEST_BYTES, OpenTelemetryRecordObserver

    class RequestSizes(SpanExporter):
        """Records the encoded bytes of each request and the count of all spans; each request succeeds."""

        def __init__(self) -> None:
            self.request_bytes: list[int] = []
            self.ids: list[str] = []
            self.prompts: list[str] = []

        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            self.request_bytes.append(encode_spans(spans).ByteSize())
            for group in encode_spans(spans).resource_spans:
                for scope in group.scope_spans:
                    for span in scope.spans:
                        attributes = {a.key: a.value.string_value for a in span.attributes}
                        self.ids.append(attributes["reef.agent_record_id"])
                        self.prompts.append(attributes["gen_ai.input.messages"])
            return SpanExportResult.SUCCESS

    exporter = RequestSizes()
    observer = OpenTelemetryRecordObserver(TracingSettings(enabled=True), span_exporter=exporter)
    for i in range(20):
        observer.record_accepted(
            AgentRecord.create(
                scenario="math",
                agent_record_id=f"p{i}",
                request_type=RequestType.INFERENCE,
                payload={"model": "m", "messages": [{"role": "user", "content": "x" * 1024 * 1024}]},
            )
        )
    observer.close()

    assert exporter.ids == [f"p{i}" for i in range(20)]
    assert len(exporter.prompts) == 20
    for prompt in exporter.prompts:
        assert json.loads(prompt)[0]["content"] == "x" * (1024 * 1024)
    assert len(exporter.request_bytes) > 1
    assert max(exporter.request_bytes) <= MAX_EXPORT_REQUEST_BYTES


@pytest.mark.property
def test_stream_token_usage_skips_delta_chunks_without_json_loads(monkeypatch) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from reef.observability import open_telemetry

    read = count_json_reads(monkeypatch)
    chunks = [f'data: {{"choices":[{{"delta":{{"content":"t{index}"}}}}],"usage":null}}\n\n' for index in range(500)]
    chunks.append('data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":17}}\n\n')
    chunks.append("data: [DONE]\n\n")
    for count in (0, 1, 10, 100, 500):
        before = len(read)
        usage = open_telemetry.stream_token_usage("".join(chunks[:count] + chunks[-2:]))
        assert usage == {"input_tokens": 42, "output_tokens": 17}
        assert len(read) - before <= 2, count


@settings(max_examples=25, deadline=None)
@given(
    sent=st.dictionaries(
        st.from_regex(r"[a-z][a-z0-9_-]{0,8}", fullmatch=True), st.text("ab 1é", max_size=6), max_size=3
    ),
    body=st.one_of(
        st.none(), st.dictionaries(st.sampled_from(["run", "step"]), st.one_of(st.integers(), st.text("xy")))
    ),
)
@example(sent={"run": "7"}, body=None)
def test_a_trace_carries_the_tags_that_the_request_headers_set(
    sent: dict[str, str], body: dict[str, str | int] | None
) -> None:
    """Reef stores the tags of the headers as an object, and the traces read only a list."""
    pytest.importorskip("opentelemetry.sdk")
    payload = {"model": "m", "messages": [], **({} if body is None else {"metadata": {"tags": body}})}
    headers = RequestHeaders("s", RequestType.INFERENCE, tags=sent)
    observer, exporter = observer_and_exporter()

    observer.record_accepted(AgentRecord("r", "s", RequestType.INFERENCE, with_request_tags(payload, headers), 1.0))

    attributes = finished_spans(observer, exporter)["chat m"].attributes
    kept = {name: tag for name, tag in {**(body or {}), **sent}.items() if isinstance(tag, str)}
    assert {name: tag for name, tag in attributes.items() if name.startswith("reef.tag")} == {
        f"reef.tag.{name}": tag for name, tag in kept.items()
    }


def test_many_tags_do_not_push_the_record_out_of_its_span() -> None:
    pytest.importorskip("opentelemetry.sdk")
    observer, exporter = observer_and_exporter()
    tags = {f"t{i}": "v" for i in range(200)}
    payload = {"model": "m", "messages": [], "metadata": {"tags": tags}}

    observer.record_accepted(AgentRecord("r", "s", RequestType.INFERENCE, payload, 1.0))

    attributes = finished_spans(observer, exporter)["chat m"].attributes
    assert attributes["reef.agent_record_id"] == "r" and attributes["reef.scenario"] == "s"
    assert attributes["gen_ai.request.model"] == "m" and "reef.tag.t199" in attributes
