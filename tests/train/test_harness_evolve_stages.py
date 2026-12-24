"""Harness evolution's job data: trace batching.

The trace pipeline pairs reports with their inference records and batches
every valid scored trace; the evolution backend (``HarnessBackend``)
consumes the batch. The stages are built from a ``pipeline`` section, as a
deployment configures them.
"""

from __future__ import annotations


import pytest
from tests.support.harness_stages import InferenceSamples, harness_stages

from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.trajectory.atif import recorded_payload, recorded_payloads, source_record_id
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.train.jobs.traces import TraceJobData


def _inference(agent_record_id: str, payload: dict) -> AgentRecord:
    return AgentRecord.create(
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload=payload,
        agent_record_id=agent_record_id,
    )


def _report(agent_record_id: str, score: object, references: list[str], feedback: object = None) -> AgentRecord:
    payload: dict = {"score": score, "references": references}
    if feedback is not None:
        payload["feedback"] = feedback
    return AgentRecord.create(
        scenario="s",
        request_type=RequestType.REPORT,
        payload=payload,
        agent_record_id=agent_record_id,
    )


def _processor() -> TrainingPipeline:
    return TrainingPipeline.of(harness_stages(), PipelineContext("s"))


def test_the_default_stages_train_reports_and_the_inference_stages_train_records() -> None:
    reported = TrainingPipeline.of(harness_stages(buffer_size=6, job_samples=2), PipelineContext("s"))
    assert (type(reported.classic_recipe.samples), type(reported.classic_recipe.jobs)) == (ReportSamples, TraceJobData)
    assert reported.facts.buffer_size == 6
    recorded = TrainingPipeline.of(harness_stages(inference=True, job_samples=2), PipelineContext("s"))
    assert (type(recorded.classic_recipe.samples), type(recorded.classic_recipe.jobs)) == (
        InferenceSamples,
        TraceJobData,
    )
    assert recorded.facts.buffer_size == 2, "the buffer takes one job's data"


def test_a_trace_job_takes_one_sample_unless_job_samples_is_set() -> None:
    defaulted = TraceJobData(PipelineContext("s"), None, None)
    assert (defaulted.job_samples, defaulted.buffer_size) == (1, 1), "each trace starts a step"
    configured = TraceJobData(PipelineContext("s"), 6, 3)
    assert (configured.job_samples, configured.buffer_size) == (3, 6)


def test_trace_processor_batches_a_failed_trace() -> None:
    processor = _processor()
    payload = {"messages": [{"role": "system", "content": "skill"}, {"role": "user", "content": "q"}]}
    processor.push(_inference("inf-1", payload))
    processor.push(_report("rep-1", 0.0, ["inf-1"]))
    assert processor.ready(1)
    batch = processor.build_job_data(1)
    assert isinstance(batch, JobData)
    assert len(batch.samples) == 1
    sample = batch.samples[0]
    assert source_record_id(sample) == "inf-1"
    assert sample.metadata.get("reward") == 0.0
    assert recorded_payload(sample)["messages"][0]["content"] == "skill"
    processor.job_data.acknowledge(batch.data_id)
    retention = processor.classic_recipe.stage.releasable_record_ids()
    assert "rep-1" in retention


def test_trace_processor_carries_the_task_a_report_names() -> None:
    processor = _processor()
    processor.push(_inference("inf-1", {"messages": []}))
    report = _report("rep-1", 1.0, ["inf-1"])
    task = {"name": "hello-file", "path": "/tasks/hello-file", "digest": "ab" * 32}
    named = AgentRecord.create(
        scenario="s",
        request_type=RequestType.REPORT,
        payload={**report.payload, "metadata": {"task": task}},
        agent_record_id="rep-1",
    )
    processor.push(named)
    sample = processor.build_job_data(1).samples[0]
    assert sample.metadata["task"] == task and sample.metadata["reward"] == 1.0


def test_trace_processor_batches_a_multi_reference_report_as_one_trajectory() -> None:
    """A report over a whole run becomes one sample: the trajectory keeps a
    summary of every referenced call in reference order, the payload is the
    last exchange that the steps project, and the feedback rides along verbatim."""
    processor = _processor()
    first = {"messages": [{"role": "user", "content": "first"}]}
    second = {"messages": [{"role": "user", "content": "second"}]}
    processor.push(_inference("inf-1", first))
    processor.push(_inference("inf-2", second))
    processor.push(_report("rep-1", 0.0, ["inf-1", "inf-2"], feedback={"reason": "wrong file"}))

    assert processor.ready(1)
    batch = processor.build_job_data(1)
    (sample,) = batch.samples
    assert source_record_id(sample) == "inf-2"
    assert recorded_payload(sample)["messages"][-1] == second["messages"][-1]
    assert recorded_payloads(sample) == ({}, {})
    assert sample.metadata.get("feedback") == {"reason": "wrong file"}
    assert sample.metadata.get("reward") == 0.0


def test_trace_processor_rejects_a_report_without_references() -> None:
    processor = _processor()
    with pytest.raises(ReportValidationError, match="references"):
        processor.push(_report("rep-1", 0.0, []))
    assert not processor.ready(1)


def test_trace_processor_refuses_a_non_finite_score() -> None:
    for bad in (float("inf"), float("-inf"), float("nan")):
        processor = _processor()
        processor.push(_inference("inf-1", {"messages": []}))
        with pytest.raises(ReportValidationError, match="finite"):
            processor.push(_report("rep-1", bad, ["inf-1"]))
        assert not processor.ready(1)


def _record_processor() -> TrainingPipeline:
    return TrainingPipeline.of(harness_stages(inference=True), PipelineContext("s"))


def test_record_driven_processor_batches_every_n_inferences_unscored() -> None:
    """The report-free policy: recorded traffic alone forms the batch, in
    arrival order, with score None on every sample."""
    processor = TrainingPipeline.of(harness_stages(inference=True, job_samples=2), PipelineContext("s"))
    first = {"messages": [{"role": "user", "content": "first"}]}
    second = {"messages": [{"role": "user", "content": "second"}]}
    processor.push(_inference("inf-1", first))
    assert not processor.ready(2)
    processor.push(_inference("inf-2", second))
    assert processor.ready(2)

    batch = processor.build_job_data(2)
    assert isinstance(batch, JobData)
    assert [source_record_id(s) for s in batch.samples] == ["inf-1", "inf-2"]
    assert [recorded_payload(s)["messages"] for s in batch.samples] == [first["messages"], second["messages"]]
    assert {s.metadata.get("reward") for s in batch.samples} == {None}

    # The stored samples consume their records; the job data consumes the samples.
    retention = processor.classic_recipe.stage.releasable_record_ids()
    assert retention == frozenset({"inf-1", "inf-2"})

    consumed = processor.job_data.acknowledge(batch.data_id)
    assert consumed == frozenset({"sample:s.inf-1:0", "sample:s.inf-2:0"})
    assert not processor.ready(2)


def test_record_driven_processor_releases_reports_untouched() -> None:
    processor = _record_processor()
    processor.push(_report("rep-1", 0.0, ["inf-0"], feedback="ignored"))
    assert not processor.ready(1)
    retention = processor.classic_recipe.stage.releasable_record_ids()
    assert retention == frozenset({"rep-1"})

    processor.push(_inference("inf-1", {"messages": []}))
    batch = processor.build_job_data(1)
    (sample,) = batch.samples
    assert sample.metadata.get("reward") is None
    assert sample.metadata.get("feedback") is None


def test_record_driven_processor_overflow_stays_pending_for_the_next_batch() -> None:
    processor = TrainingPipeline.of(harness_stages(inference=True, job_samples=2), PipelineContext("s"))
    for index in range(3):
        processor.push(_inference(f"inf-{index}", {"messages": []}))
    batch = processor.build_job_data(2)
    assert [source_record_id(s) for s in batch.samples] == ["inf-0", "inf-1"]
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:s.inf-0:0", "sample:s.inf-1:0"}
    # The overflow sample waits for the next job data.
    assert processor.status()["ready_samples"] == 1
    assert not processor.ready(2)
    processor.push(_inference("inf-3", {"messages": []}))
    assert [source_record_id(s) for s in processor.build_job_data(2).samples] == ["inf-2", "inf-3"]
