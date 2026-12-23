"""Stage contracts: how the training pipeline drives its two stages, and what a commit records."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from tests.support.component_trainers import advance_job
from tests.support.record_stage import counting_jobs, inference, report
from tests.support.record_stages import EachRecordSamples, EachRecordStage
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.sample_entries import request_entries
from tests.support.samples import made_task, open_sample_store, sample_store
from tests.support.samples_service import make_samples
from tests.support.task_service_stubs import task_for
from tests.support.threshold_pipeline import ThresholdSamples, threshold_pipeline
from tests.support.trajectories import policy_trajectory

from reef.control.recipe.classic import REQUEST_BATCH_SAMPLES
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import JobReservation, PipelineStores
from reef.control.trainers.trainer import Trainer
from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.index import RecordLink
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import Sample, SampleResult, TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData, JobOutcome
from reef.samples.base import NoSamples, Samples, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.reports import (
    GroupDecision,
    ReportContext,
    ReportGrouping,
    ReportSamples,
    ReportStage,
    SkippedReport,
)
from reef.samples.service.worker import Selection
from reef.samples.sets import RecordSet, SingleRecordSet
from reef.samples.staleness import ServedArtifacts
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import JobDataRef, LocalJobData, StoredJobData, WrittenSamples, job_data_key
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import SampleStore, consumed_sample_id, stage_item_id
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.jobs.base import Jobs, JobsSettings


class RecordingSamples(EachRecordSamples):
    """Keeps the record IDs of every set that its stage forms, and skips the set."""

    def __init__(self) -> None:
        self.assembled: list[str] = []

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return RecordingStage(self)

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        self.assembled.extend(record_set.record_ids())
        return SampleResult.skipped()


class RecordingStage(EachRecordStage):
    """Forms a set of each inference record, except records whose ID starts with ``drop``: it ends those itself."""

    def __init__(self, samples: RecordingSamples) -> None:
        super().__init__(samples)
        self.ended: set[str] = set()
        self.released: set[str] = set()
        self.pending = False
        self.closed = False

    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        if record.agent_record_id.startswith("drop"):
            self.ended.add(record.agent_record_id)
            return
        super().push(record)

    def releasable_record_ids(self) -> frozenset[str]:
        return frozenset(self.ended)

    def release_records(self, agent_record_ids: frozenset[str]) -> None:
        self.released |= agent_record_ids
        self.ended -= agent_record_ids

    def background_jobs_running(self) -> bool:
        return self.pending

    def status(self) -> Mapping[str, Any]:
        return {"ended_records": len(self.ended)}

    def close(self) -> None:
        self.closed = True


class RecordingJobData(Jobs):
    """Makes job data of the samples as they come; in ``manual`` it takes requests."""

    def __init__(self, context: PipelineContext, job_samples: int | None = None) -> None:
        super().__init__(context, None, job_samples)

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


class RecordingPipeline(TrainingPipeline):
    """Sends records through ``RecordingSamples`` and ``RecordingJobData``. It never becomes ready."""

    def __init__(self, context: PipelineContext, stores: PipelineStores | None = None) -> None:
        self.recording = RecordingSamples()
        self.batches = RecordingJobData(context)
        super().__init__(context, stores=stores, samples=self.recording, jobs=self.batches)


class LaterSamples(Samples):
    """``finish`` gives the result of a record's set, which its stage forms at the next ``advance``, as the end of a
    background job does."""

    def __init__(self) -> None:
        self.finished: dict[Hashable, SampleResult] = {}

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return LaterStage(self)

    def finish(self, set_id: str, result: SampleResult) -> None:
        self.finished[set_id] = result

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        return self.finished.pop(record_set.set_id)


class LaterStage(SampleStage):
    """Holds each inference record until ``LaterSamples.finish`` gives the result of its set."""

    samples: LaterSamples

    def __init__(self, samples: LaterSamples) -> None:
        super().__init__(samples)
        self.waiting: dict[str, AgentRecord] = {}

    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        if record.request_type is not RequestType.INFERENCE:
            self.terminal.add(record.agent_record_id)
            return
        self.waiting[record.agent_record_id] = record

    def advance(self, now: float) -> None:
        for set_id in tuple(self.samples.finished):
            self.form(SingleRecordSet(set_id=set_id, record=self.waiting.pop(set_id)))

    def background_jobs_running(self) -> bool:
        return bool(self.waiting)


class WaitingPipeline(TrainingPipeline):
    """Holds each inference record as one set whose tasks ``LaterSamples`` makes later; jobs of ``job_samples``."""

    def __init__(
        self,
        context: PipelineContext | None = None,
        stores: PipelineStores | None = None,
        job_samples: int | None = None,
    ) -> None:
        context = PipelineContext("s") if context is None else context
        self.later_tasks = LaterSamples()
        self.batches = RecordingJobData(context, job_samples)
        super().__init__(context, stores=stores, samples=self.later_tasks, jobs=self.batches)


class DroppingThresholdSamples(ThresholdSamples):
    """A report samples class whose stage ends every record whose ID starts with ``drop``, so the record is
    releasable."""

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return DroppingStage(self, context)


class DroppingStage(ReportStage):
    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        if record.agent_record_id.startswith("drop"):
            self.end_report(record)
            return
        super().push(record)


def dropping_pipeline(context: PipelineContext, stores: PipelineStores | None = None) -> TrainingPipeline:
    return threshold_pipeline(context, stores=stores, job_samples=1, samples=DroppingThresholdSamples(context))


class PairGrouping(ReportGrouping):
    """Groups by ``metadata.group`` with slots from ``metadata.slot``; ready at two members."""

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        metadata = context.report.payload.get("metadata", {})
        return metadata.get("group"), metadata.get("slot")

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        return GroupDecision.READY if len(members) >= 2 else GroupDecision.INCOMPLETE


class PairSamples(ReportSamples):
    """Trains pairs of reports (``PairGrouping``); each report becomes a task named after it. Reports whose ID starts
    with ``skip`` cannot train."""

    exclusive_sources = True

    def __init__(self, context: PipelineContext) -> None:
        super().__init__(context, grouping=PairGrouping())
        self.fail_assembly = False

    def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
        if self.fail_assembly:
            raise ValueError("broken training data")
        if context.report.agent_record_id.startswith("skip"):
            return SkippedReport("test")
        return named_task(context.report.agent_record_id)


def named_task(name: str, **fields: Any) -> TaskSample:
    """A task sample whose metadata holds ``name``, so that its name survives a round trip through the data store."""
    return made_task(name, metadata={"name": name}, **fields)


def task_names(job_data: JobData) -> list[str]:
    return [sample.metadata["name"] for sample in job_data.samples]


class PairJobData(Jobs):
    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


class PairPipeline(TrainingPipeline):
    """Trains pairs of reports."""

    def __init__(self) -> None:
        context = PipelineContext("s")
        self.pair_tasks = PairSamples(context)
        super().__init__(context, samples=self.pair_tasks, jobs=PairJobData(context, None, None))


def slotted(record_id: str, reference: str, slot: str) -> AgentRecord:
    return report(record_id, reference, group="g", slot=slot)


@pytest.mark.unit
def test_the_inference_stage_forms_one_set_per_inference_record_in_arrival_order() -> None:
    stage = InferenceSamples().make_stage(PipelineContext("s"))
    for record_id in ("i1", "i2"):
        stage.push(inference(record_id))
    stage.push(report("r1", "i1"))
    assert [ready.unit.set_ids() for ready in stage.take_ready_units()] == [("i1",), ("i2",)]
    assert stage.take_ready_units() == ()
    assert stage.releasable_record_ids() == {"r1"} and not stage.background_jobs_running()


@pytest.mark.unit
def test_the_pipeline_keeps_requests_and_sends_records_through_its_stage() -> None:
    processor = RecordingPipeline(PipelineContext("s", training_mode="manual"))
    processor.push(inference("i1"))
    processor.push(inference("drop-1"))
    processor.queue_requests(
        [TrainingRequest.from_json({"text": "train-1", "session": "s-1", "artifact_id": "r-1"}, request_id="train-1")]
    )
    assert processor.classic_recipe.samples.assembled == ["i1"]
    assert len(processor.requests.queued) == 1
    assert processor.classic_recipe.stage.releasable_record_ids() == {"drop-1"}


@pytest.mark.unit
def test_the_pipeline_adds_its_stages_background_work_and_status_and_closes_them() -> None:
    processor = RecordingPipeline(PipelineContext("s", training_mode="manual"))
    assert not processor.background_jobs_running()
    processor.classic_recipe.stage.pending = True
    assert processor.background_jobs_running()
    assert processor.status() == {
        "ready_samples": 0,
        "buffer_size": None,
        "ended_records": 0,
    }
    processor.close()
    assert processor.classic_recipe.stage.closed


@pytest.mark.unit
def test_a_record_the_stage_ends_is_consumed_by_the_next_commit_and_then_released() -> None:
    records = memory_records("s")
    for record in (inference("i1"), inference("drop-1"), report("r1", "i1")):
        records.append(record)
    trainer = Trainer.build(
        "s",
        records,
        pipeline_factory=dropping_pipeline,
        job_loop=counting_jobs(),
        root=STUB_ROOT,
    )
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    assert result is not None
    prepared = trainer.jobs.prepare_commit(result)
    assert prepared.consumed_ids == {"i1", "r1", "drop-1", consumed_sample_id(stage_item_id("s", "r1:0"))}
    trainer.jobs.settle_commit(prepared)
    assert "drop-1" in trainer.consumed_record_ids
    assert (
        "drop-1" in trainer.pipeline.classic_recipe.stage.releasable_record_ids()
    ), "the commit does not reach the stage"
    make_samples(trainer)
    assert not trainer.pipeline.classic_recipe.stage.releasable_record_ids()


@pytest.mark.unit
def test_the_trainer_reports_the_stages_background_work() -> None:
    trainer = Trainer.build("s", memory_records("s"), pipeline_factory=RecordingPipeline)
    processor = trainer.pipeline
    assert isinstance(processor, RecordingPipeline)
    assert not trainer.pipeline.background_jobs_running()
    processor.classic_recipe.stage.pending = True
    assert trainer.pipeline.background_jobs_running()


@pytest.mark.unit
def test_a_retry_in_a_taken_slot_is_terminal_and_released() -> None:
    processor = PairPipeline()
    for record_id in ("i1", "i2", "i3"):
        processor.push(inference(record_id))
    processor.push(slotted("r1", "i1", "a"))
    processor.push(slotted("r2", "i2", "a"))
    processor.push(slotted("r3", "i3", "b"))
    batch = processor.build_job_data(1)
    assert task_names(batch) == ["r1", "r3"]
    stage = processor.classic_recipe.stage
    assert {"r2", "i2"} <= stage.releasable_record_ids()
    assert "r2" not in stage.set_samples


@pytest.mark.unit
def test_a_failed_assembly_keeps_the_report_and_leaves_its_slot_free() -> None:
    processor = PairPipeline()
    for record_id in ("i1", "i2"):
        processor.push(inference(record_id))
    processor.pair_tasks.fail_assembly = True
    with pytest.raises(ValueError, match="broken training data"):
        processor.push(slotted("r1", "i1", "a"))
    assert not processor.classic_recipe.stage.releasable_record_ids() & {"r1", "i1"}
    processor.pair_tasks.fail_assembly = False
    processor.push(slotted("r1", "i1", "a"))
    processor.push(slotted("r2", "i2", "b"))
    assert task_names(processor.build_job_data(1)) == ["r1", "r2"]


@pytest.mark.unit
def test_a_skipped_report_is_released_and_never_batched() -> None:
    processor = PairPipeline()
    processor.push(inference("i1"))
    processor.push(slotted("skip-1", "i1", "a"))
    assert {"skip-1", "i1"} <= processor.classic_recipe.stage.releasable_record_ids()
    assert not processor.ready(1)


@pytest.mark.unit
def test_a_batch_holds_the_tasks_of_every_report_in_a_group_in_arrival_order() -> None:
    processor = PairPipeline()
    for record_id in ("i1", "i2"):
        processor.push(inference(record_id))
    processor.push(slotted("r2", "i2", "b"))
    processor.push(slotted("r1", "i1", "a"))
    batch = processor.build_job_data(1)
    assert task_names(batch) == ["r2", "r1"]
    # The ready group's records are consumed when its samples are stored; the job data consumes the samples.
    stage = processor.classic_recipe.stage
    assert {"i1", "i2", "r1", "r2"} <= stage.releasable_record_ids()
    assert processor.job_data.acknowledge(batch.data_id) == {
        consumed_sample_id(stage_item_id("s", "r2:0")),
        consumed_sample_id(stage_item_id("s", "r1:0")),
    }
    assert not stage.set_samples


class LostLease(Selection):
    """A selection whose worker lost its item once ``lost`` is True: as a worker whose lease ran out while another
    worker took the trainer's next selection."""

    def __init__(self) -> None:
        super().__init__("selection")
        self.lost = False

    def progress(self, records_read: int, samples_created: int) -> None:
        return

    def check_lease(self) -> None:
        if self.lost:
            raise WorkLeaseLostError("lost")


@pytest.mark.unit
def test_a_samples_step_whose_worker_lost_its_lease_writes_nothing() -> None:
    """Two workers overlap on one trainer: the first started at artifact e:1, and the second judged e:2. The first
    must not store samples that it judged against e:1, nor a judgment, once its lease is gone."""
    processor = threshold_pipeline(PipelineContext("s"))
    selection = LostLease()
    processor.selection = selection
    processor.mark_stale(ServedArtifacts(("e:1",), commit_number=1))
    selection.lost = True
    processor.push(inference("i1", version="e:1"))
    with pytest.raises(WorkLeaseLostError):
        processor.push(report("r1", "i1"))
    assert processor.store.page() == ()
    with pytest.raises(WorkLeaseLostError):
        processor.mark_stale(ServedArtifacts(("e:1", "e:2"), commit_number=2))
    assert processor.store.judged_commit(processor.staleness_rule) == 1


@pytest.mark.unit
def test_a_pipeline_without_a_bound_is_judged_without_reading_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    context = PipelineContext("s")
    processor = TrainingPipeline(
        context, samples=ReportSamples(context), jobs=UploadJobData(context, 1, None), max_artifact_lag=None
    )
    processor.push(inference("i1", version="e:1"))
    processor.push(report("r1", "i1"))

    def refused(*args: object, **kwargs: object) -> None:
        raise AssertionError("a pipeline that judges no sample stale reads no listing")

    monkeypatch.setattr(SampleStore, "listing", refused)
    assert processor.mark_stale(ServedArtifacts(("e:1", "e:2"), commit_number=1))
    assert processor.judged(ServedArtifacts(("e:1", "e:2"), commit_number=1))
    assert [stored.stale for stored in processor.store.page()] == [False]


@pytest.mark.unit
def test_a_sample_that_the_samples_service_marks_stale_stays_stored_and_never_trains_automatically() -> None:
    processor = threshold_pipeline(PipelineContext("s"))
    processor.push(inference("i1", version="e:1"))
    processor.push(report("r1", "i1"))
    processor.push(inference("i2", version="e:2"))
    processor.push(report("r2", "i2"))
    assert processor.mark_stale(ServedArtifacts(("e:1", "e:2"), commit_number=3))
    batch = processor.build_job_data(1)
    assert [item.source_agent_record_ids for item in batch.samples] == [("i2", "r2")]
    # The stale sample stays in the store with its mark, and the records that made it stay consumed.
    assert [(stored.sample_id, stored.stale) for stored in processor.store.page()] == [
        (stage_item_id("s", "r1:0"), True),
        (stage_item_id("s", "r2:0"), False),
    ]
    assert {"r1", "i1"} <= processor.classic_recipe.stage.releasable_record_ids()
    # The judgment is stored once; judging again against the same artifacts changes nothing.
    assert processor.store.judged_commit(processor.staleness_rule) == 3
    assert not processor.mark_stale(ServedArtifacts(("e:1", "e:2"), commit_number=3))
    # A sample stored after the judgment is judged as it is stored: no reader sees it unmarked.
    processor.push(inference("i3", version="e:1"))
    processor.push(report("r3", "i3"))
    assert [stored.stale for stored in processor.store.read([stage_item_id("s", "r3:0")])] == [True]
    # A request can still name the stale sample: the client chose it.
    assert [
        stored.sample_id
        for stored, _ in request_entries(processor.sample_reads, training_request(stage_item_id("s", "r1:0")))
    ] == [stage_item_id("s", "r1:0")]


@pytest.mark.unit
def test_the_default_pipeline_makes_no_sample_and_no_batch() -> None:
    processor = TrainingPipeline(PipelineContext("s"))
    assert isinstance(processor.classic_recipe.samples, NoSamples)
    processor.push(inference("i1"))
    processor.push(report("r1", "i1"))
    assert processor.classic_recipe.stage.take_ready_units() == ()
    assert not processor.ready(1) and not processor.classic_recipe.stage.releasable_record_ids()


@pytest.mark.unit
def test_a_waiting_set_holds_its_records_and_settles_when_its_result_comes_back() -> None:
    processor = WaitingPipeline()
    processor.push(inference("i1"))
    processor.push(inference("i2"))
    assert not processor.ready(1) and processor.background_jobs_running()
    processor.later_tasks.finish("i2", SampleResult.skipped())
    processor.produce()
    assert not processor.ready(1) and processor.classic_recipe.stage.releasable_record_ids() == {"i2"}
    processor.later_tasks.finish("i1", SampleResult.ready((named_task("t1"),)))
    processor.produce()
    assert processor.ready(1), "the result alone makes a batch, without another record"
    assert not processor.background_jobs_running()
    assert task_names(processor.build_job_data(1)) == ["t1"]


@pytest.mark.unit
def test_the_trainer_reserves_a_batch_when_a_waiting_set_finishes() -> None:
    records = memory_records("s")
    records.append(inference("i1"))
    trainer = Trainer.build(
        "s",
        records,
        pipeline_factory=partial(WaitingPipeline, job_samples=1),
        job_loop=counting_jobs(),
        root=STUB_ROOT,
    )
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    assert trainer.holds_untrained_records(), "the trainer keeps polling while the set waits"
    processor = trainer.pipeline
    assert isinstance(processor, WaitingPipeline)
    processor.later_tasks.finish("i1", SampleResult.ready((named_task("t1"),)))
    make_samples(trainer)
    assert advance_job(trainer.jobs) is not None
    batch = trainer.pending_job_data
    assert batch is not None and task_names(batch) == ["t1"]


class InferenceSamples(EachRecordSamples):
    """Each inference set becomes one task named after its record."""

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        record_ids = record_set.record_ids()
        return SampleResult.ready((named_task(record_ids[0], source_agent_record_ids=record_ids),))


class UploadJobData(PairJobData):
    accepts_trajectories = True


TRAJECTORY = TrajectorySample({"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1}]})


def upload(samples: SampleStore, *trajectory_ids: str) -> None:
    """Upload ``TRAJECTORY`` under each of ``trajectory_ids`` for the training of the scenario."""
    metadata = {"kind": "trajectory", "scenarios": {samples.scenario: "train"}}
    samples.data.create(
        samples.owner, [NewItem(item_id, TRAJECTORY.trajectory, metadata) for item_id in trajectory_ids]
    )


@pytest.mark.unit
def test_uploaded_trajectories_train_in_store_order_and_count_as_one_sample_each() -> None:
    context = PipelineContext("s")
    processor = TrainingPipeline(
        context,
        samples=InferenceSamples(),
        jobs=UploadJobData(context, None, None),
    )
    upload(processor.store.store, "t1", "t2")
    processor.push(inference("i1"))
    assert processor.ready(2)
    # The task sample of i1 is another kind of sample, so it waits for a job of its own.
    assert processor.status()["ready_samples"] == 2

    batch = processor.build_job_data(2)
    assert batch.samples == (TRAJECTORY, TRAJECTORY)
    processor.job_data.release(batch.data_id)
    batch = processor.build_job_data(2)
    assert batch.samples == (TRAJECTORY, TRAJECTORY)
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:t1", "sample:t2"}

    # A trained trajectory that is uploaded again does not queue again; job data takes the samples in store order.
    upload(processor.store.store, "t1", "t3")
    batch = processor.build_job_data(1)
    assert task_names(batch) == ["i1"] and batch.samples[0].source_agent_record_ids == ("i1",)
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:s.i1:0"}
    batch = processor.build_job_data(1)
    assert batch.samples == (TRAJECTORY,)
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:t3"}
    assert "i1" in processor.classic_recipe.stage.releasable_record_ids()
    assert not processor.ready(1)


def upload_pipeline(context: PipelineContext, stores: PipelineStores | None = None) -> TrainingPipeline:
    return TrainingPipeline(context, stores=stores, jobs=UploadJobData(context, None, 1))


@pytest.mark.unit
def test_each_trainer_skips_only_the_samples_that_its_own_component_trained() -> None:
    storage = SQLiteScenarioStorage()
    session = storage.open("s")
    samples = sample_store(storage, "s", session)
    upload(samples, "t1", "t2")
    session.append_commit(
        expected_commit_number=0,
        commit=CommitRecord(
            scenario="s",
            commit_number=1,
            snapshot=SnapshotRef("snapshot:1", "base"),
            checkpoint=True,
            algorithm_state={},
            high_water_sequence=0,
            high_water_offset=0,
            consumed_ids=frozenset({consumed_sample_id("t1")}),
            component="a",
        ),
    )
    consumed = {}
    for component in ("a", "b"):
        trainer = Trainer.build(
            "s",
            session.records,
            pipeline_factory=upload_pipeline,
            job_loop=counting_jobs(),
            samples=samples.for_trainer(component),
            root=STUB_ROOT,
        )
        consumed[component] = trainer.jobs.prepare_commit(advance_job(trainer.jobs)).consumed_ids
    # Component a trained t1, so its next job takes t2; component b has not trained t1 yet.
    assert consumed == {"a": {consumed_sample_id("t2")}, "b": {consumed_sample_id("t1")}}
    session.close()
    storage.close()


@pytest.mark.unit
def test_a_pipeline_does_not_train_a_trajectory_that_its_task_to_job_stage_does_not_accept() -> None:
    context = PipelineContext("s")
    processor = TrainingPipeline(context, jobs=PairJobData(context, None, None))
    upload(processor.store.store, "t1")
    assert not processor.ready(1)
    assert processor.status()["ready_samples"] == 0


def ready_tasks(*names: str) -> SampleResult:
    return SampleResult.ready(tuple(named_task(name) for name in names))


@pytest.mark.unit
def test_producing_collects_later_results_without_reserving_or_replacing_a_batch() -> None:
    processor = WaitingPipeline(PipelineContext("s"))
    processor.push(inference("i1"))
    processor.later_tasks.finish("i1", ready_tasks("a", "b"))
    processor.produce()
    processor.advance()
    assert processor.status()["ready_samples"] == 2
    assert not processor.ready(3)
    batch = processor.build_job_data(2)

    processor.push(inference("i2"))
    processor.later_tasks.finish("i2", ready_tasks("c"))
    processor.produce()
    processor.advance()
    assert processor.build_job_data(2) is batch
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:s.i1:0", "sample:s.i1:1"}
    assert processor.status()["ready_samples"] == 1
    assert task_names(processor.build_job_data(1)) == ["c"]


@pytest.mark.unit
def test_samples_beyond_the_buffer_size_wait_and_stale_samples_leave_the_buffer() -> None:
    context = PipelineContext("s")
    later_tasks = LaterSamples()
    processor = TrainingPipeline(
        context,
        samples=later_tasks,
        jobs=UploadJobData(context, 1, None),
    )
    processor.push(inference("i1"))
    processor.push(inference("i2"))
    later_tasks.finish("i1", SampleResult.ready((TRAJECTORY,)))
    later_tasks.finish("i2", SampleResult.ready((TRAJECTORY,)))
    processor.produce()
    processor.advance()
    # Both units are stored and their records consumed; the buffer takes one sample, and the other waits.
    assert processor.status()["ready_samples"] == 1
    assert len(processor.store.page()) == 2
    assert processor.classic_recipe.stage.releasable_record_ids() == {"i1", "i2"}
    # Trajectories without a producing artifact become stale once the served artifact is known.
    processor.mark_stale(ServedArtifacts(("e:1",)))
    assert not processor.ready(1)
    assert processor.status()["ready_samples"] == 0
    assert len(processor.store.page()) == 2, "a stale sample stays in the store untrained"


@pytest.mark.unit
def test_the_records_of_an_artifact_served_beside_train_while_it_serves() -> None:
    context = PipelineContext("s")
    later_tasks = LaterSamples()
    processor = TrainingPipeline(context, samples=later_tasks, jobs=UploadJobData(context, 1, None))
    processor.push(inference("i1"))
    later_tasks.finish(
        "i1", SampleResult.ready((policy_trajectory("i1", [1], [1], [0.0], 1.0, artifact_id="beside"),))
    )
    processor.produce()
    processor.mark_stale(ServedArtifacts(("active",), frozenset({"beside"}), commit_number=1))
    assert processor.ready(1) and len(auto_ids(processor)) == 1
    # Once the artifact no longer serves beside the active one, its sample is stale.
    processor.mark_stale(ServedArtifacts(("active",), commit_number=2))
    assert not processor.ready(1) and auto_ids(processor) == ()


@pytest.mark.unit
def test_the_pipeline_is_ready_when_its_held_units_hold_the_asked_sample_count() -> None:
    processor = WaitingPipeline(PipelineContext("s"))
    for record_id in ("i1", "i2", "i3"):
        processor.push(inference(record_id))
    processor.later_tasks.finish("i1", ready_tasks("a", "b"))
    processor.later_tasks.finish("i2", SampleResult.skipped())
    processor.produce()
    assert not processor.ready(3), "one unit of two tasks and one skipped set hold two samples"
    assert processor.status()["ready_samples"] == 2
    processor.later_tasks.finish("i3", ready_tasks("c"))
    processor.produce()
    assert processor.ready(3)
    assert processor.status()["ready_samples"] == 3


@pytest.mark.unit
def test_a_batch_takes_the_buffer_size_in_store_order_and_the_rest_of_each_unit_it_touches() -> None:
    context = PipelineContext("s")
    later_tasks = LaterSamples()
    processor = TrainingPipeline(
        context,
        samples=later_tasks,
        jobs=PairJobData(context, 2, None),
    )
    for record_id in ("i1", "i2", "i3"):
        processor.push(inference(record_id))
    later_tasks.finish("i3", ready_tasks("c"))
    later_tasks.finish("i2", ready_tasks("b1", "b2"))
    later_tasks.finish("i1", ready_tasks("a1", "a2"))
    processor.produce()
    batch = processor.build_job_data(2)
    # Units go to the store in the order they became ready. The second unit passes the buffer size; the batch
    # keeps it whole and leaves the third unit held.
    assert task_names(batch) == ["c", "b1", "b2"]
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:s.i3:0", "sample:s.i2:0", "sample:s.i2:1"}
    assert processor.status()["ready_samples"] == 2
    assert task_names(processor.build_job_data(2)) == ["a1", "a2"]


@pytest.mark.unit
def test_samples_beyond_the_buffer_size_wait_for_the_next_job_data() -> None:
    context = PipelineContext("s")
    processor = TrainingPipeline(
        context,
        samples=InferenceSamples(),
        jobs=UploadJobData(context, 2, None),
    )
    processor.push(inference("i1"))
    reserved = processor.build_job_data(1)
    for record_id in ("i2", "i3", "i4"):
        processor.push(inference(record_id))
    upload(processor.store.store, "t1", "t2", "t3")
    processor.push(inference("i5"))
    processor.advance()
    # The reserved job data stays, nothing is dropped, and the buffer holds buffer_size samples of one kind.
    assert processor.build_job_data(1) is reserved
    assert {"i1", "i2", "i3", "i4", "i5"} <= processor.classic_recipe.stage.releasable_record_ids()
    assert processor.status()["ready_samples"] == 2
    assert processor.job_data.acknowledge(reserved.data_id) == {"sample:s.i1:0"}
    # Each later job data takes the next buffer_size samples in store order; the uploads wait for their own kind.
    jobs = []
    while processor.ready(1):
        batch = processor.build_job_data(1)
        jobs.append(sorted(processor.job_data.acknowledge(batch.data_id)))
    assert jobs == [
        ["sample:s.i2:0", "sample:s.i3:0"],
        ["sample:s.i4:0", "sample:s.i5:0"],
        ["sample:t1", "sample:t2"],
        ["sample:t3"],
    ]


@pytest.mark.unit
def test_the_pipeline_keeps_the_newest_unit_even_when_it_alone_is_over_the_buffer_size() -> None:
    context = PipelineContext("s")
    later_tasks = LaterSamples()
    processor = TrainingPipeline(
        context,
        samples=later_tasks,
        jobs=UploadJobData(context, 2, None),
    )
    processor.push(inference("i1"))
    later_tasks.finish("i1", ready_tasks("a", "b", "c"))
    processor.produce()
    assert processor.ready(1)
    assert task_names(processor.build_job_data(1)) == ["a", "b", "c"]


@pytest.mark.unit
def test_the_stage_sizes_are_its_own() -> None:
    sized = PairJobData(PipelineContext("s"), None, 3)
    assert (sized.job_samples, sized.buffer_size) == (3, 3), "the buffer holds the data of one job"
    configured = PairJobData(PipelineContext("s"), 5, 2)
    assert (configured.job_samples, configured.buffer_size) == (2, 5)
    unsized = PairJobData(PipelineContext("s"), None, None)
    assert (unsized.job_samples, unsized.buffer_size) == (None, None), "no job size holds every sample"
    with pytest.raises(ValueError, match="job_samples must be None or a positive int"):
        PairJobData(PipelineContext("s"), None, 0)
    with pytest.raises(ValueError, match="job_samples must be None or a positive int"):
        JobsSettings(job_samples=0)


class MadeSamples(RecordingSamples):
    """A samples class whose stage also makes samples from no record set (``made``) and keeps each job end that it
    reads (``ended``)."""

    def __init__(self) -> None:
        super().__init__()
        self.made: tuple[tuple[str, Sample], ...] = ()
        self.ended: list[JobOutcome] = []

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return MadeStage(self)


class MadeStage(RecordingStage):
    samples: MadeSamples

    def made_samples(self) -> tuple[tuple[str, Sample], ...]:
        made, self.samples.made = self.samples.made, ()
        return made

    def job_ended(self, outcome: JobOutcome) -> None:
        self.samples.ended.append(outcome)


def auto_ids(pipeline: TrainingPipeline) -> tuple[str, ...]:
    """The IDs of the samples that the pipeline's next automatic job takes."""
    return tuple(stored.sample_id for stored, _ in pipeline.sample_reads.auto_entries())


def training_request(*samples: str) -> TrainingRequest:
    """A queued request that names ``samples``."""
    payload = {"text": "train", "session": "s-1", "artifact_id": "r-1", "parameters": {"rollout": {}}}
    return TrainingRequest.from_json({**payload, **({"samples": list(samples)} if samples else {})}, request_id="t")


@pytest.mark.unit
def test_reservation_matches_the_written_rows_and_keeps_left_out_ids(tmp_path):
    request = training_request("trained", "left")
    data = StoredJobData("s:request:t", (), request=request, written_samples=WrittenSamples("trajectory", 1))
    directory = JobDataRef(tmp_path.as_uri(), "key", data.data_id, 1, "trajectory", LocalJobData(tmp_path))
    held = JobReservation(data, ("trained", "left"), {}, directory)
    for change in ({"kind": "task"}, {"sample_count": 2}, {"data_id": "other"}):
        with pytest.raises(ValueError, match="directory"):
            replace(held, directory=replace(directory, **change))
    for ids in ((), ("trained", "trained"), ("",), ("other",)):
        with pytest.raises(ValueError, match="sample"):
            replace(held, reserved_sample_ids=ids)


@pytest.mark.unit
def test_samples_that_a_stage_made_from_no_record_set_are_stored_and_train() -> None:
    context = PipelineContext("s")
    samples = MadeSamples()
    processor = TrainingPipeline(context, samples=samples, jobs=RecordingJobData(context))
    assert not processor.ready(1)
    samples.made = (("made/a", named_task("a")),)
    processor.produce()
    assert processor.ready(1)
    samples.made = (("made/a", named_task("a")),)
    processor.produce()
    assert auto_ids(processor) == ("s.made.a",), "a sample made again is stored once"
    (stored,) = processor.store.page()
    assert (stored.sample_id, stored.component, stored.group) == ("s.made.a", "", None)
    assert stored.sample.source_agent_record_ids == ()
    built = processor.build_job_data(1)
    assert task_names(built) == ["a"]
    assert processor.job_data.acknowledge(built.data_id) == {consumed_sample_id("s.made.a")}
    assert not processor.ready(1)
    outcome = JobOutcome("job", "stub", "finished")
    processor.job_ended(outcome)
    assert samples.ended == [outcome], "the job's end goes to the sample stage"


@pytest.mark.unit
@pytest.mark.parametrize("legacy_stripped", [False, True], ids=["captured", "legacy-stripped"])
@pytest.mark.parametrize("replay_before_commit", [False, True], ids=["live", "replay"])
@pytest.mark.parametrize("references", [("aborted",), ("aborted", "other")], ids=["single", "mixed"])
def test_aborted_report_references_are_released_and_stay_excluded_after_replay(
    replay_before_commit: bool, references: tuple[str, ...], legacy_stripped: bool
) -> None:
    records = memory_records("s")
    aborted = inference("aborted")
    aborted = replace(
        aborted,
        payload={
            **aborted.payload,
            "response": {"training": {"finish_reason": "abort", "tokens": [10, 20], "loss_mask": [1]}},
        },
    )
    if legacy_stripped:
        aborted = replace(
            aborted,
            payload={
                "response": {
                    "stop_reason": "end_turn",
                    "stream_delivery": {"complete": False, "error": "upstream engine aborted the generation"},
                }
            },
        )
    rejected_report = report("aborted-report", *references)
    for record in (aborted, inference("other"), rejected_report, inference("valid"), report("valid-report", "valid")):
        records.append(record)
    trainer = Trainer.build(
        "s",
        records,
        pipeline_factory=partial(threshold_pipeline, job_samples=1),
        job_loop=counting_jobs(),
        root=STUB_ROOT,
    )
    if replay_before_commit:
        trainer.data.restore_consumed_records(frozenset())
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    assert result is not None
    batch = trainer.pending_job_data
    assert batch is not None
    assert len(batch.samples) == 1
    assert batch.samples[0].source_agent_record_ids == ("valid", "valid-report")
    prepared = trainer.jobs.prepare_commit(result)
    assert prepared.consumed_ids == {
        "valid",
        "valid-report",
        "aborted-report",
        *references,
        consumed_sample_id(stage_item_id("s", "valid-report:0")),
    }
    trainer.jobs.settle_commit(prepared)
    make_samples(trainer)
    assert not trainer.pipeline.classic_recipe.stage.releasable_record_ids()

    restored = Trainer.build(
        "s",
        records,
        pipeline_factory=partial(threshold_pipeline, job_samples=1),
        job_loop=counting_jobs(),
        root=STUB_ROOT,
    )
    restored.data.restore_consumed_records(prepared.consumed_ids)
    records.append(report("later-report", "aborted"))
    make_samples(restored)
    assert advance_job(restored.jobs) is None
    assert "later-report" in restored.skipped_record_ids
    # Consumption changes training eligibility, not the stored diagnostic payload.
    assert records.read("s", "aborted") == aborted


@pytest.mark.unit
def test_a_request_names_stored_samples_of_one_kind_that_the_trainer_can_train() -> None:
    context = PipelineContext("s", training_mode="manual")
    processor = TrainingPipeline(context, jobs=UploadJobData(context, None, None))
    upload(processor.store.store, "upload")
    processor.store.write_record_samples(None, ("r1",), (("r1:0", named_task("task")),))
    processor.store.store.for_trainer("other").write_record_samples(None, ("r2",), (("other:r2:0", TRAJECTORY),))
    processor.sample_reads.check_request(training_request("upload"))
    with pytest.raises(ValueError, match="one kind"):
        processor.sample_reads.check_request(training_request("upload", "s.r1:0"))
    with pytest.raises(ValueError, match="cannot train the samples"):
        processor.sample_reads.check_request(training_request("s.other:r2:0"))
    with pytest.raises(ValueError, match="holds no samples"):
        processor.sample_reads.check_request(training_request("missing"))
    with pytest.raises(ValueError, match="names no samples"):
        processor.sample_reads.check_request(training_request())
    # A sample that left the scenario after the request was filed is left out of its job.
    assert [
        stored.sample_id for stored, _ in request_entries(processor.sample_reads, training_request("upload", "gone"))
    ] == ["upload"]


@pytest.mark.unit
def test_a_request_reads_its_samples_in_batches_and_a_poll_does_not_read_them_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = PipelineContext("s", training_mode="manual")
    processor = TrainingPipeline(context, jobs=UploadJobData(context, None, None))
    names = [f"upload-{index}" for index in range(MAX_QUERY_LIMIT + 1)]
    upload(processor.store.store, *names)
    data = processor.store.store.data
    read_many, reads = data.read_many, []

    def counted(owner: str, item_ids: Any, **options: Any) -> Any:
        reads.append((len(item_ids), options.get("content", True)))
        return read_many(owner, item_ids, **options)

    monkeypatch.setattr(data, "read_many", counted)
    read, held = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        held.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    request = training_request(*names)
    pages = [(MAX_QUERY_LIMIT, False), (1, False)]
    processor.sample_reads.check_request(request)
    assert reads == pages, "the check reads the listing of the samples, one page at a time, without content"
    processor.queue_requests([request])
    assert processor.sample_reads.holds_job_data(None) and processor.sample_reads.holds_job_data(None)
    assert reads == pages * 2, "the pipeline decides once whether it takes a queued request"
    assert held == [], "a check reads no sample content"
    # A sample that left the scenario does not stop the pipeline from taking the request.
    gone = replace(training_request("gone", names[0]), id="with-gone")
    processor.job_data.discard_request(request.id)
    processor.queue_requests([gone])
    assert processor.sample_reads.holds_job_data(None)


class BatchedUploadJobData(UploadJobData):
    """A stage that reads each sample on its own, as the distillation and generated-task stages do."""

    builds_job_data_in_batches = True


@pytest.mark.unit
def test_a_batching_stage_writes_a_requests_job_data_in_batches_and_holds_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control builds a request's job data, and a request can name gigabytes of trajectories. So a stage that
    reads each sample on its own writes the rows in batches, and the pipeline holds one batch, not the request."""
    context = PipelineContext("s", training_mode="manual")
    processor = TrainingPipeline(context, jobs=BatchedUploadJobData(context, None, None))
    names = [f"upload-{index}" for index in range(MAX_QUERY_LIMIT + 1)]
    upload(processor.store.store, *names)
    read, held = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        held.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    processor.queue_requests([training_request(*names)])
    data = processor.build_job_data(None)

    # The check of the queued request reads no content. The recipe reads the samples to plan the job, and the
    # pipeline reads them again to write the plan's rows.
    assert max(held) <= REQUEST_BATCH_SAMPLES, "every read holds one small batch of samples at a time"
    assert sum(held) == 2 * len(names), "the recipe's plan and the written rows each read the samples once"
    assert data.samples == (), "the rows are written, so the data holds none of them"
    assert isinstance(data, StoredJobData)
    assert StoredJobData.from_dict(data.to_dict()) == data
    assert data.written_samples == WrittenSamples("trajectory", len(names))
    assert (data.sample_count, data.sample_kind) == (len(names), "trajectory")
    # The job's parameters come from the kind of the written samples, which the data no longer holds.
    assert processor.classic_recipe.jobs.job_parameters(data, ()) == {"rollout": {}}

    directory = processor.job_data.pending.directory
    assert directory is not None and (directory.sample_count, directory.kind) == (len(names), "trajectory")
    rows = directory.read().samples
    assert [row.trajectory for row in rows] == [TRAJECTORY.trajectory] * len(names)
    # The batches give the key that the same rows give in one piece, so two jobs of equal rows still share one
    # directory and one job ID.
    assert directory.key == job_data_key(JobData(data.data_id, rows))


@pytest.mark.unit
def test_building_a_requests_job_data_again_reuses_its_directory_until_a_sample_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job that waits for the check of its component releases its data, and the worker polls every two seconds.
    So the pipeline keeps what it wrote and reads no sample content again while the request names the same ones."""
    context = PipelineContext("s", training_mode="manual")
    processor = TrainingPipeline(context, jobs=BatchedUploadJobData(context, None, None))
    names = [f"upload-{index}" for index in range(3)]
    upload(processor.store.store, *names)
    request = training_request(*names)
    other = replace(request, id="other")
    processor.queue_requests([request, other])
    first = processor.build_job_data(None)
    with pytest.raises(ValueError, match="reserved"):
        processor.job_data.discard_request(request.id)
    assert processor.job_data.discard_request(other.id) == {other.id}
    written = processor.job_data.pending.directory

    read, reads = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        reads.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    processor.job_data.release(first.data_id)
    again = processor.build_job_data(None)

    assert reads == [], "the poll reads no sample content again"
    assert processor.job_data.pending.directory == written, "it submits the job with the directory that it wrote"
    assert (again.data_id, again.written_samples) == (first.data_id, first.written_samples)
    assert processor.job_data.pending.reserved_sample_ids == tuple(names), "its commit consumes the same samples"

    # A sample that changed gives another directory, so the job trains what the request names now.
    processor.job_data.release(again.data_id)
    store = processor.store.store
    store.data.update(store.owner, [names[0]], {"group_id": "g1"})
    changed = processor.build_job_data(None)
    assert reads, "a changed sample is read again"
    assert processor.job_data.pending.directory != written, "and its rows give another directory"

    # A refresh may omit a reserved request before acknowledgement, then return a stale list.
    processor.queue_requests([])
    assert request.id in processor.job_data.acknowledge(changed.data_id)
    processor.queue_requests([request, other])
    assert not processor.sample_reads.holds_job_data(None)


@pytest.mark.unit
def test_the_data_of_a_failed_request_holds_no_sample_and_reads_none(monkeypatch: pytest.MonkeyPatch) -> None:
    context = PipelineContext("s", training_mode="manual")
    processor = TrainingPipeline(context, jobs=UploadJobData(context, None, None))
    upload(processor.store.store, "upload")
    request = training_request("upload")

    def refuse(store: SampleStore, sample_ids: Any) -> Any:
        raise AssertionError("a failed request reads no sample")

    monkeypatch.setattr(SampleStore, "read", refuse)
    # The queue gives the failure of a request that a client cancelled, or whose step failed.
    processor.queue_requests([request], {request.id: "cancelled by request"})
    assert processor.sample_reads.holds_job_data(None)
    data = processor.build_job_data(None)
    assert (data.data_id, data.samples, data.request) == (f"s:request:{request.id}", (), request)
    # The trainer releases the data and consumes the request alone (``TrainerJobs.skip_failed_request``).
    processor.job_data.release(data.data_id)
    assert processor.job_data.discard_request(request.id) == frozenset({request.id})
    assert not processor.sample_reads.holds_job_data(None)


class TaskJobData(RecordingJobData):
    """Recording job data that also trains the scenario's imported train tasks."""

    accepts_imported_tasks = True


@pytest.mark.unit
def test_imported_train_tasks_are_buffer_samples_of_a_stage_that_trains_them(tmp_path: Path) -> None:
    _session, samples = open_sample_store(tmp_path / "records", "s")
    tasks = {"task-a": ("record-1", 9000, "train"), "held": ("record-2", 9001, "eval")}
    samples.data.create(
        samples.owner,
        [
            NewItem(
                name,
                write_harbor_task(task_for(name, record, port), tmp_path),
                {"kind": "task", "scenarios": {"s": split}},
            )
            for name, (record, port, split) in tasks.items()
        ],
    )

    def pipeline(stage: type[RecordingJobData], **context: Any) -> TrainingPipeline:
        trainer_samples = samples.for_trainer("")
        built = PipelineContext("s", sample_listing=trainer_samples.store, **context)
        return TrainingPipeline(
            built, samples=RecordingSamples(), jobs=stage(built), stores=PipelineStores(samples=trainer_samples)
        )

    trains = pipeline(TaskJobData)
    assert trains.ready(1) and auto_ids(trains) == ("task-a",), "an eval task never trains"
    assert not pipeline(RecordingJobData).ready(1), "a stage that trains no imported task skips them"
    # A kind that the recipe gives no parameters trains only for a request that gives them.
    manual = pipeline(TaskJobData, job_parameters={"trajectory": {}}, training_mode="manual")
    manual.set_training_mode("auto")
    assert auto_ids(manual) == ()
    manual.set_training_mode("manual")
    manual.queue_requests([training_request("task-a")])
    data = manual.build_job_data(1)
    assert manual.classic_recipe.jobs.job_parameters(data, ()) == {"rollout": {}}
    with pytest.raises(ValueError, match="cannot train the samples"):
        manual.sample_reads.check_request(training_request("held"))


@pytest.mark.unit
def test_the_pipeline_holds_its_samples_class_and_the_stage_that_the_class_names() -> None:
    context = PipelineContext("s")
    samples = PairSamples(context)
    processor = TrainingPipeline(context, samples=samples, jobs=PairJobData(context, None, None))
    recipe = processor.classic_recipe
    assert recipe.samples is samples
    assert isinstance(recipe.stage, ReportStage) and recipe.stage.samples is samples
