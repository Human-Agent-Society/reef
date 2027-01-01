"""Delivery to local test doubles under temporary outages and changing batch limits."""

from contextlib import closing
from unittest.mock import Mock, call, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import SnapshotRef
from reef.observability import wandb
from reef.observability.commits import CommitExperimentObserver
from reef.storage.scenario.commits import CommitRecord


# Fixes: 565edde61
@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(st.integers(1, 5), st.lists(st.integers(0, 299), min_size=1, max_size=8))
def test_failed_initializations_back_off_without_changing_the_run(failures, offsets):
    run = Mock(summary={})
    client = Mock()
    client.init.side_effect = [ConnectionError("offline")] * failures + [run]
    config = wandb.WandbSettings(enabled=True, project="test", mode="online")
    with (
        patch.object(wandb, "time") as clock,
        patch.object(wandb, "release_failed_run_id") as release,
        closing(wandb.WandbExperimentTracker(config, model=None, training_config={}, client=client)) as tracker,
    ):
        clock.monotonic.return_value = 0
        logger = tracker.bind_scenario(
            scenario="math", recipe="demo", source_artifacts=ArtifactSelection({"weights": "w"}), run_segment=0
        )
        for i in range(failures):
            now = i * wandb.INIT_RETRY_BACKOFF_SECONDS
            for offset in [0, *sorted(offsets)]:
                clock.monotonic.return_value = now + offset
                logger.log({"loss": 1}, namespace="progress")
            assert client.init.call_count == release.call_count == i + 1
            run.log.assert_not_called()
        clock.monotonic.return_value = failures * wandb.INIT_RETRY_BACKOFF_SECONDS
        logger.log({"loss": 0.5}, namespace="progress")
        assert len({call.kwargs["id"] for call in client.init.call_args_list}) == 1
        run.log.assert_called_once_with({"progress/event": 0, "progress/loss": 0.5})
        run_id = client.init.call_args.kwargs["id"]
        assert release.call_args_list == [call(run_id)] * failures
        clock.monotonic.return_value += 2 * wandb.INIT_RETRY_BACKOFF_SECONDS
        logger.log({"loss": 0.25}, namespace="progress")
        assert client.init.call_count == failures + 1
        run.log.assert_called_with({"progress/event": 1, "progress/loss": 0.25})
    run.finish.assert_called_once()


# Fixes: 89c9c437b
@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.tuples(st.text(max_size=100), st.integers(1, 50)), min_size=1, max_size=15), st.integers(1, 15000))
def test_split_requests_keep_each_span_once_and_only_oversized_singletons_can_exceed_the_limit(values, budget):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExportResult

    from reef.observability.open_telemetry import SizeLimitedSpanExporter, resource_bytes, span_bytes

    spans = [ReadableSpan(name=str(i), attributes={"text": text * count}) for i, (text, count) in enumerate(values)]
    exporter = Mock()
    exporter.export.return_value = SpanExportResult.SUCCESS
    limited = SizeLimitedSpanExporter(exporter, max_request_bytes=budget)
    assert limited.export(spans) == SpanExportResult.SUCCESS
    batches = [call.args[0] for call in exporter.export.call_args_list]
    assert [span for batch in batches for span in batch] == spans
    # Each batch consumes the longest prefix that fits; no request is split at equality.
    for index, batch in enumerate(batches):
        assert batch
        size = sum(span_bytes(span) for span in batch) + sum(resource_bytes(r) for r in {s.resource for s in batch})
        assert size <= budget or len(batch) == 1
        if index + 1 < len(batches):
            next_span = batches[index + 1][0]
            overhead = 0 if next_span.resource in {s.resource for s in batch} else resource_bytes(next_span.resource)
            assert size + span_bytes(next_span) + overhead > budget
    exact = sum(span_bytes(s) for s in spans) + sum(resource_bytes(r) for r in {s.resource for s in spans})
    exact_exporter = SizeLimitedSpanExporter(exporter, max_request_bytes=exact)
    assert list(exact_exporter.requests(spans)) == [spans]


# Fixes: c633193b4
@pytest.mark.property
@settings(deadline=None)
@given(
    st.lists(st.sampled_from(["restore", "activate", "serve", "stop_serving", "training"]), min_size=1, max_size=25)
)
def test_serving_and_restore_never_spend_an_experiment_step(operations):
    reports = Mock()
    store = Mock(durable=True)
    store.history.return_value = ()
    store.training_run_position.return_value = (0, 0)
    observer = CommitExperimentObserver(
        Mock(),
        scenario="s",
        recipe="r",
        source_artifacts=ArtifactSelection({"weights": "base"}),
        commit_number=0,
        store=store,
        reports=reports,
    )
    expected = []
    history = []
    for number, operation in enumerate(operations, 1):
        restored = {"weights": f"a{number}"} if operation == "restore" else None
        row = CommitRecord(
            scenario="s",
            commit_number=number,
            operation=operation,
            checkpoint=False,
            snapshot=SnapshotRef(f"a{number}", None),
            algorithm_state=None,
            high_water_sequence=0,
            high_water_offset=0,
            components=restored,
            selection=ArtifactSelection(restored) if restored else None,
        )
        observer.record_committed(row)
        history.append(row)
        observer.record_committed(row)
        if operation == "training":
            expected.append((number, len(expected)))
    contexts = [call.args[0].context for call in reports.put.call_args_list]
    assert [(context.commit_number, context.run_step) for context in contexts] == expected
    assert observer.run_step == len(expected)
    # Late acknowledgments can arrive out of order even after a new step has landed.
    for row in reversed(history):
        observer.record_committed(row)
    assert reports.put.call_count == observer.run_step == len(expected)
    assert observer.run_segment == 0 and observer.start_artifacts.components == {"weights": "base"}
    assert all(context.source_artifacts.components == {"weights": "base"} for context in contexts)
