"""``ScoredRolloutSamples``: each scored rollout becomes one trajectory sample that trains by itself."""

from __future__ import annotations

import pytest
from tests.support.conversations import conversation

from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.train.jobs import DistillJobData


def rollout_pipeline(context: PipelineContext) -> TrainingPipeline:
    return TrainingPipeline(
        context,
        samples=ScoredRolloutSamples.from_config({}, context=context, environ={}),
        jobs=DistillJobData(context, None, None),
    )


def rollout_inference(agent_record_id: str) -> AgentRecord:
    """A served call of one turn, without training tensors, as the inference service records it."""
    record = conversation(agent_record_id, 1)
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        # The inference service records the artifact that answered.
        payload={**record.payload, "artifact_id": "artifact-3"},
        agent_record_id=agent_record_id,
        artifact_id="artifact-3",
        created_at=record.created_at,
    )


def rollout_report(agent_record_id: str, reference: str, score: float) -> AgentRecord:
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"score": score, "references": [reference]},
        agent_record_id=agent_record_id,
        references=(reference,),
    )


@pytest.mark.unit
def test_processor_emits_one_independently_scheduled_sample_per_rollout() -> None:
    processor = rollout_pipeline(PipelineContext("math"))
    processor.push(rollout_inference("i1"))
    processor.push(rollout_report("r1", "i1", 0.75))

    batch = processor.build_job_data(1)

    assert isinstance(batch, JobData)
    assert len(batch.samples) == 1
    sample = batch.samples[0]
    assert source_record_id(sample) == "i1"
    assert trajectory_reward(sample) == pytest.approx(0.75)
    # The sample is the rollout's ATIF trajectory: the training component renders its tokens and masks.
    assert not {"tokens", "loss_mask", "action_mask"} & set(sample.training)
    # The producing artifact and timestamp support the staleness check and queue-age reporting.
    assert sample.artifact_id == "artifact-3"
    assert sample.training["rollout_created_at"] == 123.0
    assert processor.samples.exclusive_sources, "every rollout owns its inference records"


@pytest.mark.unit
def test_processor_reads_the_producing_artifact_from_the_payload_of_a_record_without_an_artifact_id() -> None:
    # The producing artifact lives in payload["artifact_id"], set by the
    # inference service. The sample must still record it, or the staleness
    # check finds the sample stale and the sample never trains.
    inference = AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload={**conversation("i1", 1).payload, "artifact_id": "artifact-7"},
        agent_record_id="i1",
        artifact_id=None,
    )
    processor = rollout_pipeline(PipelineContext("math"))
    processor.push(inference)
    processor.push(rollout_report("r1", "i1", 0.5))

    batch = processor.build_job_data(1)

    assert batch.samples[0].artifact_id == "artifact-7"


@pytest.mark.unit
def test_processor_rejects_non_finite_report_scores() -> None:
    processor = rollout_pipeline(PipelineContext("math"))
    processor.push(rollout_inference("i1"))
    with pytest.raises(ReportValidationError, match="finite"):
        processor.push(rollout_report("r1", "i1", float("nan")))
    assert not processor.ready(1)
    assert processor.stage.releasable_record_ids().isdisjoint({"i1"})


@pytest.mark.unit
@pytest.mark.parametrize("dead_report_first", [True, False])
def test_invalid_eligibility_report_does_not_block_valid_feedback(dead_report_first: bool) -> None:
    # Invalid eligibility flags never claim or consume the source record;
    # a valid report is processed independently of arrival order.
    processor = rollout_pipeline(PipelineContext("math"))
    processor.push(rollout_inference("i1"))
    dead = AgentRecord.create(
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"score": 0.5, "references": ["i1"], "metadata": {"training": {"eligible": False}}},
        agent_record_id="dead",
        references=("i1",),
    )
    retry = rollout_report("retry", "i1", 0.5)
    for item in (dead, retry) if dead_report_first else (retry, dead):
        if item is dead:
            with pytest.raises(ReportValidationError, match="eligible"):
                processor.push(item)
        else:
            processor.push(item)
        processor.stage.releasable_record_ids()  # a read between arrivals must not latch the release

    batch = processor.build_job_data(1)
    assert [source_record_id(sample) for sample in batch.samples] == ["i1"]
    processor.acknowledge(batch.data_id)
    assert processor.stage.releasable_record_ids() == frozenset({"retry", "i1"})
