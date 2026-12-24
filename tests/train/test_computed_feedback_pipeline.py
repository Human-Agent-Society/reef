"""Focused unit tests for the computed-feedback pipeline's state machine.

These tests pin the mechanics of a pipeline with a judged ``TrajectorySamples`` stage of a toy recipe.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from tests.support.record_stages import Judge, JudgedTurns
from tests.support.trajectories import policy_trajectory

from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.trajectory.atif import source_record_id
from reef.execution.jobs import SupportsReceipt
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.staleness import ServedArtifacts
from reef.train.jobs.base import Jobs

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class _Job(SupportsReceipt):
    receipt: str


@dataclass(frozen=True)
class _Judgment(SupportsReceipt):
    receipt: str
    good: bool = True


class _ToySamples(JudgedTurns):
    """A record that ``track`` marks waits; a record whose payload names ``completes`` finishes that receipt. One-token
    stub samples; a judgment that is not good cannot train."""

    def tracks(self, record: AgentRecord) -> bool:
        return bool(record.payload.get("track"))

    def completes(self, record: AgentRecord) -> str | None:
        return record.payload.get("completes")

    def make_sample(self, record: AgentRecord, judgment: SupportsReceipt) -> TrajectorySample | None:
        if not isinstance(judgment, _Judgment) or not judgment.good:
            return None
        return policy_trajectory(
            source_agent_record_id=record.agent_record_id,
            tokens=(1, 2),
            loss_mask=(1,),
            rollout_log_probs=(-0.1,),
            reward=1.0,
            artifact_id=record.payload.get("version", "v1"),
        )


class ToyJobData(Jobs):
    """Batches the judged samples in the order that the stage selected them."""

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


class _ToyProcessor(TrainingPipeline):
    """Trains the judged records of ``_ToySamples``. Samples are one-token stubs."""

    def __init__(self, context: PipelineContext, *, judge: Judge | None) -> None:
        super().__init__(
            context,
            samples=_ToySamples(judge),
            jobs=ToyJobData(context, None, None),
        )


def _record(agent_record_id: str, **payload) -> AgentRecord:
    return AgentRecord.create(
        scenario="s", request_type=RequestType.INFERENCE, payload=payload, agent_record_id=agent_record_id
    )


def _engine() -> tuple[_ToyProcessor, Judge]:
    judge = Judge()
    return _ToyProcessor(PipelineContext("s"), judge=judge), judge


def test_track_complete_judge_batch_acknowledge() -> None:
    processor, judge = _engine()
    judge.answer(_Judgment("r1"))
    processor.push(_record("r1", track=True))
    assert not judge.asked
    processor.push(_record("r2", completes="r1", track=True))
    assert judge.asked == ["r1"]

    processor.produce()
    assert processor.ready(1)
    batch = processor.build_job_data(1)
    assert source_record_id(batch.samples[0]) == "r1"
    processor.job_data.acknowledge(batch.data_id)
    decision = processor.classic_recipe.stage.releasable_record_ids()
    assert "r1" in decision
    assert "r2" not in decision  # still tracked


def test_untracked_records_are_terminal_on_sight() -> None:
    processor, judge = _engine()
    processor.push(_record("noise"))
    assert "noise" in processor.classic_recipe.stage.releasable_record_ids()
    assert not judge.asked


def test_declined_judgments_retire_the_record() -> None:
    processor, judge = _engine()
    judge.answer(_Judgment("b", good=False))
    processor.push(_record("a", track=True))
    processor.push(_record("b", track=True))
    processor.push(_record("done", completes="a"))
    processor.push(_record("done2", completes="b"))
    processor.produce()
    assert not processor.ready(1)
    releasable = processor.classic_recipe.stage.releasable_record_ids()
    assert {"a", "b"} <= set(releasable)


def test_judged_samples_behind_the_serving_version_leave_the_buffer_before_a_batch() -> None:
    processor, judge = _engine()
    judge.answer(_Judgment("new"))
    judge.answer(_Judgment("old"))
    processor.push(_record("old", track=True, version="v1"))
    processor.push(_record("done1", completes="old"))
    processor.push(_record("new", track=True, version="v2"))
    processor.push(_record("done2", completes="new"))
    processor.produce()
    # A judging stage is on-policy: control marks the sample of v1 stale once v2 serves.
    processor.mark_stale(ServedArtifacts(("v1", "v2")))
    assert not processor.ready(2)  # the stale sample is not in the buffer
    assert {"old", "new"} <= processor.classic_recipe.stage.releasable_record_ids()
    assert [source_record_id(sample) for sample in processor.build_job_data(1).samples] == ["new"]


def test_correlate_only_mode_without_a_judge() -> None:
    processor = _ToyProcessor(PipelineContext("s"), judge=None)
    processor.push(_record("r1", track=True))
    processor.push(_record("r2", completes="r1"))
    assert "r1" in processor.classic_recipe.stage.releasable_record_ids()
    processor.close()
