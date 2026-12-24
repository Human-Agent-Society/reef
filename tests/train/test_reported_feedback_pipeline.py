"""Reported feedback contracts: existing references, sample assembly, and consumption."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import replace
from typing import Any

import pytest
from tests.support.records import inference, report
from tests.support.samples import made_task
from tests.support.step_report import StepReport

from reef.control.trainers.pipeline import TrainingPipeline
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import Report, ReportValidationError
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.report_context import ReportContext
from reef.samples.reports import GroupDecision, ReportGrouping, ReportSamples
from reef.train.jobs.base import Jobs


class NamedReportSamples(ReportSamples):
    """Each report becomes a task named after it, in the groups of ``grouping``; a terminal report owns its sources.
    ``fail_assembly`` breaks the training contract."""

    exclusive_sources = True

    def __init__(self, context: PipelineContext, grouping: ReportGrouping | None = None) -> None:
        super().__init__(context, grouping=grouping)
        self.assembled: list[str] = []
        self.fail_assembly = False

    def make_sample(self, context: ReportContext) -> Sample:
        if self.fail_assembly:
            raise ValueError("broken training data")
        self.assembled.append(context.report.agent_record_id)
        return made_task(context.report.agent_record_id, metadata={"report": context.report.agent_record_id})


def reports(job_data: JobData) -> tuple[str, ...]:
    """The reports whose tasks ``job_data`` holds."""
    return tuple(task.metadata["report"] for task in job_data.samples)


class SampleJobData(Jobs):
    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


class SamplePipeline(TrainingPipeline):
    """A reported-feedback pipeline over a ``NamedReportSamples`` stage (or ``tasks``), with ``batches``."""

    def __init__(
        self,
        *,
        grouping: ReportGrouping | None = None,
        report_type: type[Report] | None = None,
        admitted_report_type: type[Report] | None = None,
        tasks: type[NamedReportSamples] = NamedReportSamples,
        batches: type[SampleJobData] = SampleJobData,
    ) -> None:
        context = PipelineContext("math", report_type, admitted_report_type=admitted_report_type)
        self.sample_tasks = tasks(context, grouping)
        super().__init__(
            context,
            samples=self.sample_tasks,
            jobs=batches(context, None, None),
        )

    @property
    def assembled(self) -> list[str]:
        return self.sample_tasks.assembled

    @property
    def fail_assembly(self) -> bool:
        return self.sample_tasks.fail_assembly

    @fail_assembly.setter
    def fail_assembly(self, fail: bool) -> None:
        self.sample_tasks.fail_assembly = fail


class PairGrouping(ReportGrouping):
    """Groups by ``metadata.group`` (default ``g``) with slots from ``metadata.slot``; ready at two members."""

    def __init__(self) -> None:
        self.discard = False

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        metadata = context.report.payload.get("metadata", {})
        return metadata.get("group", "g"), metadata.get("slot")

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        if len(members) < 2:
            return GroupDecision.INCOMPLETE
        return GroupDecision.DISCARD if self.discard else GroupDecision.READY


class GroupPipeline(SamplePipeline):
    def __init__(self, *, batches: type[SampleJobData] = SampleJobData) -> None:
        super().__init__(grouping=PairGrouping(), batches=batches)

    @property
    def grouping_policy(self) -> PairGrouping:
        grouping = self.sample_tasks.grouping
        assert isinstance(grouping, PairGrouping)
        return grouping


def test_a_report_shaped_for_another_component_is_released_not_raised() -> None:
    """Ingress of a scenario with several components admits what any accepts; this trainer keeps only its own."""
    from reef.core.reports.scored_rollout import ScoredRolloutReport

    class StepOrRolloutReport(Report):
        """The wider contract of an ingress that several components share."""

        @classmethod
        def from_dict(cls, payload: Mapping[str, Any]) -> Report:
            try:
                return StepReport.from_dict(payload)
            except ReportValidationError:
                return ScoredRolloutReport.from_dict(payload)

    alone = SamplePipeline(report_type=StepReport)
    alone.push(inference("i1"))
    # Alone, the processor refuses a report of another shape, as ingress would have.
    with pytest.raises(ReportValidationError):
        alone.push(report("r0", "i1"))
    # Told what the scenario's ingress admits, it releases such a report as another component's.
    processor = SamplePipeline(
        report_type=StepReport,
        admitted_report_type=StepOrRolloutReport,
    )
    processor.push(inference("i1"))
    processor.push(inference("i2"))
    processor.push(report("r1", "i1"))  # the harness component's plain scored report
    assert processor.assembled == []
    assert "r1" in processor.classic_recipe.stage.releasable_record_ids()
    grid = AgentRecord.create(
        scenario="math",
        request_type=RequestType.REPORT,
        payload={
            "score": 1.0,
            "references": ["i2"],
            "metadata": {"step": 0, "group": 0, "rollout": 0},
        },
        agent_record_id="r2",
    )
    processor.push(grid)
    assert processor.assembled == ["r2"]
    # A report of its own shape naming an unknown inference still raises, as it did.
    with pytest.raises(ReportValidationError, match="unavailable"):
        processor.push(
            AgentRecord.create(
                scenario="math",
                request_type=RequestType.REPORT,
                payload={**grid.payload, "references": ["i9"]},
                agent_record_id="r3",
            )
        )


def test_the_default_sample_of_a_report_is_its_trajectory_with_the_score_and_feedback() -> None:
    scored = replace(report("r1", "i1", score=0.5), payload={"score": 0.5, "feedback": "close", "references": ["i1"]})
    sample = ReportSamples(PipelineContext("math")).make_sample(ReportContext(scored, 0.5, (inference("i1"),)))
    assert isinstance(sample, TrajectorySample)
    assert sample.metadata["reward"] == 0.5 and sample.metadata["feedback"] == "close"
    assert sample.metadata["source_agent_record_id"] == "i1"
    assert not hasattr(ReportSamples, "judge")


def test_operational_backlog_counts_the_reports_that_wait_in_the_stage() -> None:
    processor = GroupPipeline()
    processor.push(inference("i1"))
    processor.push(report("r1", "i1"))
    sample = processor.operational_metrics()
    assert sample["waiting_reports"] == 1
    assert sample["oldest_report_wait_seconds"] >= 0
    # A ready group's samples go to the sample store, so its reports leave the backlog before any job data.
    processor.push(inference("i2"))
    processor.push(report("r2", "i2"))
    assert processor.operational_metrics()["waiting_reports"] == 0
    batch = processor.build_job_data(1)
    processor.job_data.acknowledge(batch.data_id)
    assert processor.operational_metrics()["waiting_reports"] == 0


def test_inferences_wait_for_reports_and_batch_counts_completed_samples() -> None:
    processor = SamplePipeline()
    for record_id in ("i1", "i2", "i3"):
        processor.push(inference(record_id))
    assert not processor.ready(2)
    processor.push(report("r1", "i1"))
    assert not processor.ready(2)
    processor.push(report("r2", "i2"))
    assert reports(processor.build_job_data(2)) == ("r1", "r2")
    assert "i3" not in processor.classic_recipe.stage.releasable_record_ids()


def test_report_before_inference_fails_without_queuing_it() -> None:
    processor = SamplePipeline()
    with pytest.raises(ReportValidationError, match="unavailable"):
        processor.push(report("r1", "i1"))
    processor.push(inference("i1"))
    assert not processor.ready(1)
    assert processor.assembled == []
    processor.push(report("r1", "i1"))
    assert reports(processor.build_job_data(1)) == ("r1",)


@pytest.mark.parametrize("references", [(), ("i1", "i1"), ("i1", "missing")])
def test_invalid_references_do_not_create_a_sample(references: tuple[str, ...]) -> None:
    processor = SamplePipeline()
    processor.push(inference("i1"))
    with pytest.raises(ReportValidationError):
        processor.push(report("r1", *references))
    assert not processor.ready(1)
    assert processor.classic_recipe.stage.releasable_record_ids().isdisjoint({"i1"})


@pytest.mark.parametrize("request_type", [RequestType.INFERENCE, RequestType.REPORT])
def test_processor_rejects_cross_scenario_records(request_type: RequestType) -> None:
    processor = SamplePipeline()
    record = inference("i1") if request_type is RequestType.INFERENCE else report("r1", "i1")
    with pytest.raises(ReportValidationError, match="scenario"):
        processor.push(replace(record, scenario="other"))


@pytest.mark.parametrize("eligible", [True, False, None])
def test_reports_cannot_set_training_eligibility(eligible: object) -> None:
    processor = SamplePipeline()
    processor.push(inference("i1"))
    record = report("r1", "i1")
    record = replace(record, payload={**record.payload, "metadata": {"training": {"eligible": eligible}}})
    with pytest.raises(ReportValidationError, match="eligible"):
        processor.push(record)
    assert not processor.ready(1)


@pytest.mark.parametrize("score", [0.0, -1.0, 1.0])
def test_valid_feedback_is_assembled_without_score_filtering(score: float) -> None:
    processor = SamplePipeline()
    processor.push(inference("i1"))
    processor.push(report("r1", "i1", score=score))
    assert reports(processor.build_job_data(1)) == ("r1",)


def test_assembly_failure_protects_inputs_and_does_not_acknowledge_a_retry() -> None:
    processor = SamplePipeline()
    processor.push(inference("i1"))
    processor.fail_assembly = True
    for _ in range(2):
        with pytest.raises(ValueError, match="broken training data"):
            processor.push(report("r1", "i1"))
    assert processor.classic_recipe.stage.releasable_record_ids().isdisjoint({"i1", "r1"})
    assert not processor.ready(1)
    processor.fail_assembly = False
    processor.push(report("r1", "i1"))
    assert reports(processor.build_job_data(1)) == ("r1",)


def test_duplicate_reports_and_batch_polls_do_not_assemble_twice() -> None:
    processor = SamplePipeline()
    processor.push(inference("i1"))
    processor.push(report("r1", "i1"))
    processor.push(report("r1", "i1"))
    batch = processor.build_job_data(1)
    assert processor.build_job_data(1) is batch
    assert processor.assembled == ["r1"]
    processor.job_data.release(batch.data_id)
    # Released job data trains nothing: the next one holds the same sample.
    batch = processor.build_job_data(1)
    assert reports(batch) == ("r1",)
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:math.r1:0"}
    assert {"i1", "r1"} <= processor.classic_recipe.stage.releasable_record_ids()
    processor.push(report("late", "i1"))
    assert not processor.ready(1)
    assert processor.assembled == ["r1"]


def test_a_second_report_on_the_inference_of_a_live_report_ends_without_training() -> None:
    processor = GroupPipeline()
    processor.push(inference("i1"))
    processor.push(report("r1", "i1"))
    processor.push(report("r2", "i1"))
    # r2 ends at once. The live r1, which waits for its group, keeps i1.
    stage = processor.classic_recipe.stage
    assert stage.releasable_record_ids() == {"r2"}
    processor.push(inference("i3"))
    processor.push(report("r3", "i3"))
    assert processor.job_data.acknowledge(processor.build_job_data(1).data_id) == {
        "sample:math.r1:0",
        "sample:math.r3:0",
    }
    assert processor.assembled == ["r1", "r3"]
    assert not processor.ready(1)
    assert stage.releasable_record_ids() == {"i1", "r1", "r2", "i3", "r3"}
    stage.release_records(frozenset({"i1", "r1", "r2", "i3", "r3"}))
    assert stage.releasable_record_ids() == set()


def test_group_waits_for_complete_samples() -> None:
    processor = GroupPipeline()
    for index in (1, 2):
        processor.push(inference(f"i{index}"))
        processor.push(report(f"r{index}", f"i{index}"))
        assert processor.ready(1) == (index == 2)
    assert reports(processor.build_job_data(1)) == ("r1", "r2")


def test_group_discard_releases_all_members_and_refuses_later_members() -> None:
    processor = GroupPipeline()
    processor.grouping_policy.discard = True
    for index in (1, 2, 3):
        processor.push(inference(f"i{index}"))
        processor.push(report(f"r{index}", f"i{index}"))
    assert not processor.ready(1)
    assert processor.classic_recipe.stage.releasable_record_ids() == {"i1", "i2", "i3", "r1", "r2", "r3"}


def test_slot_retry_preserves_first_report() -> None:
    processor = GroupPipeline()
    for record_id, slot in (("first", "a"), ("retry", "a"), ("second", "b")):
        processor.push(inference(record_id))
        record = report(f"r-{record_id}", record_id)
        processor.push(replace(record, payload={**record.payload, "metadata": {"slot": slot}}))
    assert reports(processor.build_job_data(1)) == ("r-first", "r-second")
    assert {"r-retry", "retry"} <= processor.classic_recipe.stage.releasable_record_ids()


def test_groups_and_singleton_samples_train_together_in_store_order() -> None:
    class PrefixGrouping(ReportGrouping):
        def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
            record_id = context.report.agent_record_id
            return (record_id if record_id.startswith("g-") else None), None

        def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
            return GroupDecision.READY

    processor = SamplePipeline(grouping=PrefixGrouping())
    for record_id in ("g-z", "g-a", "single"):
        processor.push(inference(f"source-{record_id}"))
        processor.push(report(record_id, f"source-{record_id}"))
    # Job data takes the samples in the order their units became ready, not in group-key order.
    assert reports(processor.build_job_data(3)) == ("g-z", "g-a", "single")


def test_group_arrivals_after_reservation_are_left_for_the_next_batch() -> None:
    processor = GroupPipeline()
    for index in (1, 2):
        processor.push(inference(f"i{index}"))
        processor.push(report(f"r{index}", f"i{index}"))
    first = processor.build_job_data(1)
    processor.push(inference("i3"))
    processor.push(report("r3", "i3"))
    assert processor.build_job_data(1) is first
    assert processor.job_data.acknowledge(first.data_id) == {"sample:math.r1:0", "sample:math.r2:0"}
    stage = processor.classic_recipe.stage
    assert {"i1", "i2", "r1", "r2"} <= stage.releasable_record_ids()
    assert stage.releasable_record_ids().isdisjoint({"i3", "r3"})
    assert not processor.ready(1)
    processor.push(inference("i4"))
    processor.push(report("r4", "i4"))
    second = processor.build_job_data(1)
    assert reports(second) == ("r3", "r4")
    assert processor.job_data.acknowledge(second.data_id) == {"sample:math.r3:0", "sample:math.r4:0"}
    assert {"i3", "i4", "r3", "r4"} <= stage.releasable_record_ids()


def test_recipe_receives_items_and_omitting_one_does_not_lose_consumption() -> None:
    class SelectedJobData(SampleJobData):
        def make_job_data(self, samples, data_id):
            assert [task.source_agent_record_ids for task in samples] == [("i1", "r1"), ("i2", "r2")]
            return super().make_job_data(samples[:1], data_id)

    processor = GroupPipeline(batches=SelectedJobData)
    for index in (1, 2):
        processor.push(inference(f"i{index}"))
        processor.push(report(f"r{index}", f"i{index}"))
    batch = processor.build_job_data(1)
    assert reports(batch) == ("r1",)
    # The omitted sample is consumed with the job data all the same.
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:math.r1:0", "sample:math.r2:0"}
    assert {"i1", "i2", "r1", "r2"} <= processor.classic_recipe.stage.releasable_record_ids()
    assert not processor.ready(1)


def test_untyped_assembly_output_fails_and_keeps_report_retryable() -> None:
    class BrokenTasks(NamedReportSamples):
        def make_sample(self, context):
            return object() if self.fail_assembly else super().make_sample(context)

    processor = SamplePipeline(tasks=BrokenTasks)
    processor.push(inference("i1"))
    processor.fail_assembly = True
    with pytest.raises(TypeError, match="Sample"):
        processor.push(report("r1", "i1"))
    stage = processor.classic_recipe.stage
    assert stage.releasable_record_ids().isdisjoint({"i1", "r1"})
    processor.fail_assembly = False
    processor.push(report("r1", "i1"))
    assert processor.job_data.acknowledge(processor.build_job_data(1).data_id) == {"sample:math.r1:0"}
    assert {"i1", "r1"} <= stage.releasable_record_ids()
