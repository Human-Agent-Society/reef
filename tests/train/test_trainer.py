from __future__ import annotations

import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import fields, replace
from functools import partial

import pytest
from sqlalchemy import func, select
from tests.support.chat_templates import CharTemplate
from tests.support.component_trainers import advance_job
from tests.support.conversations import conversation
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.grouped_pg import GROUPED_PG_OBJECTIVE as _GROUPED_PG_OBJECTIVE
from tests.support.grouped_pg import ComparisonSetSamples, GroupedPolicyJobData, grouped_policy_pipeline
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.records import item_records, memory_records, token_inference
from tests.support.request_training import queue_trainer_request, request_trainer
from tests.support.runtime_stubs import (
    STUB_ROOT,
    RecordingComponent,
    StubInferenceRuntime,
    StubTrainingComponent,
    job_sized_stages,
    live_objects,
)
from tests.support.samples import open_sample_store, sample_store
from tests.support.samples_service import make_samples
from tests.support.serving import wait_for_serving
from tests.support.task_service_stubs import task_for
from tests.support.threshold_pipeline import ThresholdJobData, threshold_pipeline

from reef.artifact.components import ComponentSpec, ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.trainers.builder import TrainerSpec, build_trainers
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.trainers.trainer_types import CommittedJob, PendingTrainingResult, committed_jobs
from reef.core.errors import TrainingStartRefusedError
from reef.core.plugins import PluginConfigError
from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.atif import call_summary, source_record_id, trajectory_reward
from reef.core.trajectory.rendering import rendered_job_data
from reef.core.work.samples import ProducedSamples
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError
from reef.protocol.training.job_data import JobData, JobOutcome
from reef.samples.context import PipelineContext
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.samples.trajectories import TrajectorySamples
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot
from reef.train.jobs.distill import DistillJobData
from reef.train.jobs.sft import SFTJobData
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import TrainingCommit

NUM_GPUS = 0


def sao_pipeline(context: PipelineContext, *, accept_multi_turn: bool = False) -> TrainingPipeline:
    return TrainingPipeline(
        context,
        samples=ScoredRolloutSamples.from_config(
            {"accept_multi_turn_policy_samples": accept_multi_turn}, context=context, environ={}
        ),
        jobs=DistillJobData(context, None, None),
    )


def preparing_trainer(records: ItemRecordStore, **options) -> Trainer:
    """A trainer over ``records`` with the threshold pipeline, one sample a job, and a component whose jobs end in
    ``submit`` without a checkpoint."""
    values = {
        "pipeline_factory": partial(threshold_pipeline, job_samples=1),
        "job_loop": JobLoop(RecordingComponent(), scenario="math"),
        "root": STUB_ROOT,
    }
    return Trainer.build("math", records, **{**values, **options})


@pytest.mark.unit
def test_one_trainer_spec_is_bound_to_the_component_it_trains_or_to_the_records() -> None:
    stages = PipelineSettings.from_setting(None, spec=PipelineSpec(), environ={})
    spec = TrainerSpec(name="recipe", stages=stages)

    def components(*names: str) -> ScenarioComponents:
        return ScenarioComponents({name: ComponentSpec() for name in names})

    def build(served: ScenarioComponents) -> tuple[ComponentTrainer, ...]:
        return build_trainers(spec, "math", memory_records("math"), components=served, algorithm_states={})

    for served, bound in ((components(), "records"), (components("weights"), "weights")):
        (component_trainer,) = build(served)
        assert component_trainer.component == bound and not component_trainer.trainer.trains
        component_trainer.trainer.close()
    # Of several components, a trainer binds the one that its recipe trains, and a recipe that trains none the
    # records.
    (records,) = build(components("weights", "harness"))
    assert records.component == "records"
    records.trainer.close()
    spec = TrainerSpec(name="recipe", stages=stages, component="harness")
    (harness,) = build(components("weights", "harness"))
    assert harness.component == "harness"
    harness.trainer.close()


class ModelCallingSamples(TrajectorySamples):
    """Runs whose samples call a model, so the samples service makes two of them at once."""

    model_call_concurrency = 2


@pytest.mark.unit
@pytest.mark.parametrize(
    ("samples_class", "samples_in_process", "queued"),
    [(TrajectorySamples, False, True), (TrajectorySamples, True, False), (ModelCallingSamples, True, True)],
)
def test_a_trainer_sends_its_sets_to_the_samples_service_unless_its_process_makes_them_without_a_model(
    samples_class: type[TrajectorySamples], samples_in_process: bool, queued: bool
) -> None:
    stages = PipelineSettings.from_setting(None, spec=PipelineSpec(samples=samples_class), environ={})
    spec = TrainerSpec(
        name="recipe",
        stages=stages,
        sample_queue=memory_coordination().work_queue,
        samples_in_process=samples_in_process,
    )
    (records,) = build_trainers(
        spec, "math", memory_records("math"), components=ScenarioComponents({}), algorithm_states={}
    )
    assert (records.trainer.pipeline.sample_sets is not None) is queued
    records.trainer.close()


def finish(trainer: Trainer) -> None:
    """Commit the end of ``trainer``'s running job, when one runs: its job ended in ``submit``."""
    while trainer.job_running:
        ended = advance_job(trainer.jobs)
        assert ended is not None
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))


def record_commit(session: CommitHistoryScenarioStore, step: int, prepared) -> None:
    """Append ``prepared`` to the commit history as training step ``step``, as the scenario committer does, so the
    sample store counts the samples that the step trained."""
    session.append_commit(
        expected_commit_number=step - 1,
        commit=CommitRecord(
            scenario="math",
            commit_number=step,
            snapshot=SnapshotRef(f"snapshot:{step}", "base"),
            checkpoint=True,
            algorithm_state=prepared.algorithm_state,
            high_water_sequence=prepared.high_water_sequence,
            high_water_offset=prepared.high_water_offset,
            consumed_ids=prepared.consumed_ids,
        ),
    )


def served_call(agent_record_id: str, turns: int, *, filler: str = "") -> AgentRecord:
    """A call of the conversation ``filler`` names (``conversation``), which the inference service recorded as served
    by ``artifact-1``; a call with more turns continues a call of the same conversation with fewer."""
    record = conversation(agent_record_id, turns, filler=filler)
    return replace(record, payload={**record.payload, "artifact_id": "artifact-1"})


def report(agent_record_id: str, references: str | tuple[str, ...], score: float, **metadata) -> AgentRecord:
    reference_ids = (references,) if isinstance(references, str) else references
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"score": score, "references": list(reference_ids), "metadata": metadata},
        agent_record_id=agent_record_id,
        references=reference_ids,
    )


def one_pair_records() -> ItemRecordStore:
    """An in-memory store holding inference i1 and its report r1, scored 1."""
    records = memory_records("math")
    records.append(token_inference("i1"))
    records.append(report("r1", "i1", 1.0))
    return records


def positioned_inference(sequence: int) -> AgentRecord:
    payload = {"tokens": [sequence], "loss_mask": [1], "rollout_log_probs": [-0.2]}
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload=payload,
        agent_record_id=f"i{sequence}",
    )


def positioned_report(sequence: int, reference: str, score: float) -> AgentRecord:
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"score": score, "references": [reference]},
        agent_record_id=f"r{sequence}",
        references=(reference,),
    )


@pytest.mark.unit
def test_pairing_processor_uses_feedback_without_score_filtering() -> None:
    processor = threshold_pipeline(PipelineContext("math"))
    processor.push(token_inference("bad"))
    processor.push(token_inference("good"))
    processor.push(report("bad-r", "bad", 0.1))
    processor.push(report("good-r", "good", 1.0))
    assert [trajectory_reward(sample) for sample in processor.build_job_data(2).samples] == [0.1, 1.0]


@pytest.mark.unit
def test_pairing_processor_emits_policy_samples_for_spo() -> None:
    processor = threshold_pipeline(PipelineContext("math"))
    processor.push(token_inference("i1"))
    processor.push(report("r1", "i1", 0.8))

    batch = processor.build_job_data(1)
    assert isinstance(batch, JobData)
    assert batch.data_id == "math:data:1"
    (item,) = batch.samples
    assert source_record_id(item) == "i1"
    assert trajectory_reward(item) == 0.8
    # The sample is the ATIF trajectory of the call, which the training component renders: it carries no tensors.
    assert not {"tokens", "loss_mask", "rollout_log_probs"} & set(item.training)
    assert item.artifact_id is None
    assert item.metadata["report_agent_record_id"] == "r1"


@pytest.mark.unit
@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_pairing_processor_rejects_a_non_finite_score(bad_score: float) -> None:
    processor = threshold_pipeline(PipelineContext("math"))
    processor.push(token_inference("i1"))
    with pytest.raises(ReportValidationError, match="finite"):
        processor.push(report("r1", "i1", bad_score))
    assert not processor.ready(1)


@pytest.mark.unit
def test_pairing_processor_assembles_ordered_multi_reference_report() -> None:
    processor = threshold_pipeline(PipelineContext("math"), accept_multi_turn=True)
    # Two conversations: the report names two trajectories, and the sample holds the calls of both in order.
    first = served_call("i1", 1)
    second = served_call("i2", 1, filler=" again")
    final_report = report("r1", ("i1", "i2"), 0.75)

    processor.push(first)
    processor.push(second)
    assert not processor.ready(1)
    processor.push(final_report)

    batch = processor.build_job_data(1)
    (item,) = batch.samples
    assert source_record_id(item) == "i2"
    assert trajectory_reward(item) == 0.75
    # Both replies train: no agent step is copied context.
    agent_steps = [step for step in item.trajectory["steps"] if step["source"] == "agent"]
    assert [step.get("is_copied_context", False) for step in agent_steps] == [False, False]
    assert item.artifact_id == "artifact-1"
    # The trajectory keeps each call's summary: its settings, without the conversation that the steps hold.
    assert item.metadata["records"] == [call_summary(first), call_summary(second)]
    assert [record["payload"] for record in item.metadata["records"]] == [
        {"model": "m", "temperature": 0.5, "artifact_id": "artifact-1"}
    ] * 2
    processor.job_data.acknowledge(batch.data_id)
    assert processor.classic_recipe.stage.releasable_record_ids() == frozenset({"i1", "i2", "r1"})


@pytest.mark.unit
def test_a_pipeline_waits_for_references_before_it_rejects_a_report_of_several_trajectories() -> None:
    context = PipelineContext("math")
    processor = TrainingPipeline(
        context,
        samples=ScoredRolloutSamples.from_config({}, context=context, environ={}),
        jobs=DistillJobData(context, None, None),
    )
    processor.push(served_call("i1", 1))
    # i2 does not continue i1, so the report names two trajectories.
    multi_trajectory_report = report("r1", ("i1", "i2"), 1.0)
    with pytest.raises(ReportValidationError, match="unavailable"):
        processor.push(multi_trajectory_report)
    processor.push(served_call("i2", 1))
    with pytest.raises(ValueError, match="accept_multi_turn"):
        processor.push(multi_trajectory_report)
    assert processor.classic_recipe.stage.releasable_record_ids().isdisjoint({"i1", "i2", "r1"})


@pytest.mark.unit
def test_failed_multi_turn_assembly_preserves_inputs_and_other_live_reports() -> None:
    processor = threshold_pipeline(PipelineContext("math"))
    for record_id in ("i1", "i2", "i3"):
        processor.push(served_call(record_id, 1))
    processor.push(report("single", "i1", 1.0))
    with pytest.raises(ValueError, match="accept_multi_turn"):
        processor.push(report("multi", ("i2", "i3"), 1.0))
    # The single report's sample is stored, which consumes its records; the failed report keeps its inputs held.
    stage = processor.classic_recipe.stage
    assert {"i1", "single"} <= stage.releasable_record_ids()
    assert stage.releasable_record_ids().isdisjoint({"i2", "i3", "multi"})
    assert processor.job_data.acknowledge(processor.build_job_data(1).data_id) == {"sample:math.single:0"}
    assert stage.releasable_record_ids().isdisjoint({"i2", "i3", "multi"})


@pytest.mark.unit
def test_pairing_processor_rejects_report_eligibility_flags() -> None:
    processor = threshold_pipeline(PipelineContext("math"))
    processor.push(token_inference("i1"))
    with pytest.raises(ReportValidationError, match="eligible"):
        processor.push(report("r1", "i1", 0.0, training={"eligible": False}))
    assert not processor.ready(1)
    assert processor.classic_recipe.stage.releasable_record_ids().isdisjoint({"i1"})


@pytest.mark.unit
def test_pairing_retention_trains_one_report_per_inference_and_releases_it() -> None:
    processor = threshold_pipeline(PipelineContext("math"))
    processor.push(token_inference("i1"))
    processor.push(report("r1", "i1", 1.0))
    # r1's sample is stored, which consumes r1 and i1; r2 ends at once without training.
    processor.push(report("r2", "i1", 0.5))
    stage = processor.classic_recipe.stage
    assert stage.releasable_record_ids() == frozenset({"i1", "r1", "r2"})

    batch = processor.build_job_data(1)
    assert len(batch.samples) == 1 and trajectory_reward(batch.samples[0]) == 1.0
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:math.r1:0"}
    assert not processor.ready(1)
    assert stage.releasable_record_ids() == frozenset({"i1", "r1", "r2"})

    processor.push(report("late", "i1", 0.25))
    assert not processor.ready(1)
    assert stage.releasable_record_ids() == frozenset({"i1", "r1", "r2", "late"})


@pytest.mark.unit
def test_pairing_retention_keeps_low_score_feedback_until_its_sample_is_stored() -> None:
    processor = threshold_pipeline(PipelineContext("math"))
    processor.push(token_inference("i1"))
    stage = processor.classic_recipe.stage
    assert stage.releasable_record_ids().isdisjoint({"i1"})
    processor.push(report("low", "i1", 0.1))
    # The low-score sample is stored, so its records are consumed; the sample trains in the next job data.
    assert stage.releasable_record_ids() == {"i1", "low"}
    batch = processor.build_job_data(1)
    assert trajectory_reward(batch.samples[0]) == 0.1
    assert processor.job_data.acknowledge(batch.data_id) == {"sample:math.low:0"}


@pytest.mark.unit
def test_grpo_retention_releases_complete_comparison_set_after_acknowledgement() -> None:
    processor = grouped_policy_pipeline(PipelineContext("math"))
    for agent_record_id, score in (("i1", 0.2), ("i2", 0.8)):
        processor.push(token_inference(agent_record_id))
        processor.push(report("r" + agent_record_id, agent_record_id, score, comparison_set="set-a"))

    batch = processor.build_job_data(1)
    processor.job_data.acknowledge(batch.data_id)
    decision = processor.classic_recipe.stage.releasable_record_ids()
    assert decision == frozenset({"i1", "i2", "ri1", "ri2"})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("prepared_state", "prepared_job_id"),
    [({"steps": 2}, "job-1"), ({"steps": 1}, "job-2"), ({"steps": 1}, None)],
)
def test_prepared_snapshot_must_match_its_training_result(
    prepared_state: dict[str, int], prepared_job_id: str | None
) -> None:
    result = TrainingCommit({"steps": 1}, training_job_id="job-1")
    prepared = PreparedCommit(prepared_state, 0, 0, training_job_id=prepared_job_id)
    with pytest.raises(ValueError, match=r"prepared.*match.*result"):
        PendingTrainingResult(data=None, result=result, prepared_commit=prepared)


@pytest.mark.unit
def test_prepared_training_result_requires_a_state_mapping() -> None:
    with pytest.raises(TypeError, match=r"state.*mapping"):
        PendingTrainingResult(
            data=None,
            result=TrainingCommit(None),
            prepared_commit=PreparedCommit({}, 0, 0),
        )


@pytest.mark.unit
def test_the_trainer_builds_jobs_only_from_samples_that_the_samples_service_made() -> None:
    trainer = preparing_trainer(one_pair_records())

    # The trainer's own cycle reads the sample store only: no record became a sample yet.
    assert advance_job(trainer.jobs) is None
    assert trainer.pipeline_status()["ready_samples"] == 0

    # The samples service makes the samples; the next cycle builds the job from them.
    assert trainer.data.produce_samples() == ProducedSamples(
        changed=True, background=False, records_read=2, samples_created=1, record_sequences=(1, 2)
    )
    assert trainer.data.produce_samples() == ProducedSamples(
        changed=False, background=False, records_read=0, samples_created=0
    )
    result = advance_job(trainer.jobs)
    assert result is not None and len(trainer.pending_job_data.samples) == 1


def job_history(job_count: int) -> list[CommitRecord]:
    """The commits of ``job_count`` finished jobs, two for each: job ``n`` answers ``request-n`` in its submission, and
    the commit of its end names the record ``record-n``."""
    history: list[CommitRecord] = []
    before = JobLoopState("base")
    for job in range(1, job_count + 1):
        ended = JobOutcome(f"job-{job}", "recording", "finished")
        after = JobLoopState("base", finished_jobs=job, last_job=ended)
        request = {"training_request": {"id": f"request-{job}"}}
        for metrics, state, consumed in (
            (request, before, frozenset()),
            ({"training_job": {"event": "finished"}}, after, frozenset({f"record-{job}"})),
        ):
            history.append(
                CommitRecord(
                    scenario="math",
                    commit_number=len(history) + 1,
                    snapshot=SnapshotRef("a0", None),
                    checkpoint=False,
                    algorithm_state=state.to_dict(),
                    high_water_sequence=0,
                    high_water_offset=0,
                    training_job_id=ended.job_id,
                    metrics=metrics,
                    consumed_ids=consumed,
                )
            )
        before = after
    return history


@pytest.mark.unit
def test_a_trainer_reads_each_commit_of_its_history_once(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = preparing_trainer(memory_records("math"))
    folded: list[list[int]] = []
    ends: list[tuple[str, str | None]] = []

    def counted(records: list[CommitRecord], earlier: Mapping[str, CommittedJob]) -> dict[str, CommittedJob]:
        folded.append([record.commit_number for record in records])
        return committed_jobs(records, earlier)

    monkeypatch.setattr("reef.control.trainers.trainer_data.committed_jobs", counted)
    monkeypatch.setattr(
        trainer.pipeline,
        "job_ended",
        lambda outcome, request_id, artifact_id: ends.append((outcome.job_id, request_id)),
    )
    history = job_history(3)
    # The trainer was built from the state of the first job's commits, so they give no job end and no record.
    trainer.data.read_commits(history[:2], 2)
    assert trainer.committed_jobs == committed_jobs(history[:2]) and ends == []
    assert not trainer.committed_record_ids
    # The submission and the end of the second job come in two reads. The state of the submission holds the end of the
    # first job, which gets the request that the earlier commits name.
    trainer.data.read_commits(history[:3], 2)
    trainer.data.read_commits(history[:4], 2)
    trainer.data.read_commits(history[:4], 2)
    trainer.data.read_commits(history, 2)
    assert folded == [[1, 2], [3], [4], [5, 6]]
    assert ends == [("job-1", "request-1"), ("job-2", "request-2"), ("job-3", "request-3")]
    assert trainer.committed_jobs == committed_jobs(history) and trainer.read_commit_number == 6
    assert trainer.committed_record_ids == {"record-2", "record-3"} <= trainer.consumed_record_ids


@pytest.mark.unit
def test_a_commit_whose_read_failed_is_read_again(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = preparing_trainer(memory_records("math"))
    ends: list[tuple[str, str | None]] = []

    def fail_once(outcome: JobOutcome, request_id: str | None, artifact_id: str | None) -> None:
        ends.append((outcome.job_id, request_id))
        if outcome.job_id == "job-2" and ends.count(("job-2", "request-2")) == 1:
            raise OSError("the task store does not answer")

    monkeypatch.setattr(trainer.pipeline, "job_ended", fail_once)
    history = job_history(3)
    trainer.data.read_commits(history[:2])
    with pytest.raises(OSError, match="does not answer"):
        trainer.data.read_commits(history)
    assert trainer.committed_jobs == committed_jobs(history[:2]) and trainer.read_commit_number == 2
    trainer.data.read_commits(history)
    assert trainer.committed_jobs == committed_jobs(history) and trainer.read_commit_number == 6
    assert ends[-1] == ("job-3", "request-3")
    assert trainer.committed_record_ids == {"record-1", "record-2", "record-3"}


@pytest.mark.unit
def test_a_selection_names_the_tasks_that_read_and_stored_each_sample() -> None:
    from reef.samples.service.worker import Selection

    class Recording(Selection):
        def __init__(self) -> None:
            super().__init__("task-1")
            self.reports: list[tuple[int, int]] = []

        def progress(self, records_read: int, samples_created: int) -> None:
            self.reports.append((records_read, samples_created))

    trainer = preparing_trainer(one_pair_records())
    selection = Recording()
    produced = trainer.data.produce_samples(selection)
    assert produced.record_sequences == (1, 2) and selection.reports[-1] == (2, 1)
    store = trainer.pipeline.store.store
    (item,) = store.data.query(store.owner, ItemFilter(kind="trajectory", group=("stored_by_task", "task-1")))
    assert item.metadata["read_by_task"] == "task-1"
    assert trainer.pipeline.selection_task is None, "the task ends with the step"
    # A step outside a task names no task.
    assert trainer.data.produce_samples().record_sequences is None


@pytest.mark.unit
def test_trainer_takes_job_samples_and_buffers_one_job_only_with_a_backend() -> None:
    records = memory_records("math")
    for sequence in range(3):
        records.append(token_inference(f"i{sequence}"))
        records.append(report(f"r{sequence}", f"i{sequence}", 1.0))
    trainer = preparing_trainer(records, pipeline_factory=partial(threshold_pipeline, job_samples=2))
    assert (trainer.job_samples, trainer.pipeline.facts.buffer_size) == (2, 2)
    make_samples(trainer)
    assert advance_job(trainer.jobs) is not None
    data = trainer.pending_job_data
    assert data is not None and len(data.samples) == 2
    # The samples service read every record; the third sample waits in the buffer for the next job.
    assert trainer.pipeline_status() == {
        "ready_samples": 1,
        "buffer_size": 2,
        "job_samples": 2,
    }

    # A trainer that trains nothing has no job size, so its pipeline keeps every sample.
    observer = Trainer.build("math", records, pipeline_factory=threshold_pipeline)
    assert observer.job_samples is None
    assert observer.pipeline_status()["buffer_size"] is None


@pytest.mark.unit
def test_the_stage_config_sets_the_trainer_job_samples() -> None:
    def pipeline(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        return TrainingPipeline.of(
            PipelineSettings.from_setting(
                {"jobs": {"config": {"job_samples": 3}}},
                spec=PipelineSpec(jobs=ThresholdJobData),
                environ={},
            ),
            context,
            stores=stores,
        )

    trainer = preparing_trainer(memory_records("math"), pipeline_factory=pipeline)
    assert (trainer.job_samples, trainer.pipeline.facts.buffer_size) == (3, 3)


@pytest.mark.unit
def test_a_training_trainer_without_job_samples_is_refused() -> None:
    with pytest.raises(PluginConfigError, match=r"set recipe\.jobs\.job-samples"):
        Trainer.build(
            "math",
            memory_records("math"),
            pipeline_factory=threshold_pipeline,
            job_loop=JobLoop(RecordingComponent(), scenario="math"),
            root=STUB_ROOT,
        )


class _RefusingRoots(RecordingComponent):
    """A component that cannot start from any scenario root."""

    def root_start(self, root: ScenarioRoot) -> str:
        raise ValueError("the root holds other weights")


@pytest.mark.unit
def test_a_new_trainer_starts_from_its_root_and_a_refused_root_refuses_the_trainer() -> None:
    """A trainer without committed state starts at the component's start of its scenario's root; it needs the root,
    and a root that the component cannot start from is a ``TrainingStartRefusedError`` that names the root."""
    _, samples = open_sample_store(None, "math")
    trainer = request_trainer("math", RecordingComponent(), samples)
    assert JobLoopState.from_dict(trainer.state).start == "recording:base"
    with pytest.raises(ValueError, match="starts from the scenario's root: give root"):
        Trainer.build(
            "math",
            memory_records("math"),
            pipeline_factory=lambda context, stores: TrainingPipeline(
                context, stores=stores, jobs=SFTJobData(context, None, None)
            ),
            job_loop=JobLoop(RecordingComponent(), scenario="math"),
            training_mode="manual",
        )
    with pytest.raises(
        TrainingStartRefusedError, match=r"from its root snapshot local:.*: the root holds other weights"
    ):
        request_trainer("math", _RefusingRoots(), samples)
    # Committed state wins: the root is not read.
    committed = JobLoopState("committed").to_dict()
    restored = request_trainer("math", _RefusingRoots(), samples, state=committed)
    assert restored.state == committed


@pytest.mark.unit
@pytest.mark.parametrize(
    ("buffer_size", "max_job_samples", "message"),
    [
        (2, None, "ThresholdJobData buffer_size 2 is smaller than job_samples 3"),
        (None, 2, "ThresholdJobData holds at most 2 samples in one job's data, not job_samples 3"),
    ],
)
def test_trainer_refuses_job_samples_that_its_task_to_job_stage_cannot_hold(
    buffer_size, max_job_samples, message
) -> None:
    def pipeline(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        stage = ThresholdJobData(context, buffer_size, 3, max_job_samples=max_job_samples)
        return threshold_pipeline(context, stores=stores, jobs=stage)

    with pytest.raises(PluginConfigError, match=message):
        preparing_trainer(memory_records("math"), pipeline_factory=pipeline)


@pytest.mark.unit
def test_trainer_restores_algorithm_state_from_metadata() -> None:
    session, items = open_sample_store(None, "math")
    samples = items.for_trainer("")
    records = session.records
    for item in (
        token_inference("i1"),
        report("r1", "i1", 1.0),
        token_inference("i2"),
        report("r2", "i2", 0.5),
    ):
        records.append(item)

    def pipeline(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        return threshold_pipeline(
            PipelineContext(
                context.scenario,
                sample_listing=context.sample_listing,
                trainer=context.trainer,
                job_parameters=context.job_parameters,
            ),
            stores=stores,
            job_samples=1,
        )

    first = preparing_trainer(records, pipeline_factory=pipeline, samples=samples)
    make_samples(first)

    first_result = advance_job(first.jobs)
    assert first_result is not None
    assert source_record_id(first.pending_job_data.samples[0]) == "i1"
    prepared = first.jobs.prepare_commit(first_result)
    first.jobs.settle_commit(prepared)
    record_commit(session, 1, prepared)
    finish(first)
    assert JobLoopState.from_dict(first.state).finished_jobs == 1
    # The samples service read every record: both pairs are stored samples, and only i1's trained.
    assert first._data_offset == prepared.high_water_offset == 4

    # Recovery restores consumption independently of the retained record bodies; i2's stored sample trains next.
    recovered_state = first.algorithm_state_dict()
    second = preparing_trainer(records, pipeline_factory=pipeline, algorithm_state=recovered_state, samples=samples)

    second.data.restore_consumed_records(prepared.consumed_ids)
    assert second.state == recovered_state
    make_samples(second)
    second_result = advance_job(second.jobs)
    assert second_result is not None
    assert source_record_id(second.pending_job_data.samples[0]) == "i2"
    prepared = second.jobs.prepare_commit(second_result)
    second.jobs.settle_commit(prepared)
    finish(second)
    assert advance_job(second.jobs) is None
    session.close()


@pytest.mark.unit
def test_a_restored_trainer_trains_the_next_request_from_its_committed_state() -> None:
    """The committed state is all that a new trainer needs: it reads no root, and it counts on from the finished
    jobs."""
    session, samples = open_sample_store(None, "math")
    component = RecordingComponent()
    first = request_trainer("math", component, samples)
    queue_trainer_request(first, "t1", request_id="r1")
    first.jobs.settle_commit(first.jobs.prepare_commit(advance_job(first.jobs)))
    finish(first)
    state = first.algorithm_state_dict()
    assert JobLoopState.from_dict(state).finished_jobs == 1

    second = request_trainer("math", component, samples, state=state)
    assert second.state == state
    queue_trainer_request(second, "t2", request_id="r2")
    second.jobs.settle_commit(second.jobs.prepare_commit(advance_job(second.jobs)))
    finish(second)
    assert JobLoopState.from_dict(second.state).finished_jobs == 2
    assert [batch.request_id for batch in component.batches] == ["r1", "r2"]
    assert [sample.trajectory["session_id"] for sample in component.batches[1].samples] == ["t2"]
    session.close()


@pytest.mark.unit
def test_commit_retains_readable_records_and_recovery_skips_committed_consumption(tmp_path) -> None:
    storage = SQLiteScenarioStorage(tmp_path)
    first_inference = positioned_inference(1)
    first_report = positioned_report(2, first_inference.agent_record_id, 1.0)
    second_inference = positioned_inference(3)
    second_report = positioned_report(4, second_inference.agent_record_id, 0.5)

    with closing(storage.open("math")) as first_session:
        first_store = first_session.records
        for item in (first_inference, first_report, second_inference, second_report):
            first_store.append(item)
        first = preparing_trainer(first_store, samples=sample_store(storage, "math", first_session).for_trainer(""))
        make_samples(first)
        first_result = advance_job(first.jobs)
        assert first_result is not None
        prepared = first.jobs.prepare_commit(first_result)
        first.jobs.settle_commit(prepared)
        record_commit(first_session, 1, prepared)
        finish(first)
        first_state = first.algorithm_state_dict()

        assert first_store.read("math", first_inference.agent_record_id) == first_inference
        assert first_store.read("math", first_report.agent_record_id) == first_report
        assert first_store.read_for_audit("math", first_inference.agent_record_id).item == first_inference
        assert first_store.read_for_audit("math", first_report.agent_record_id).item == first_report
        assert [item.agent_record_id for item in first_store.replay("math")] == [
            first_inference.agent_record_id,
            first_report.agent_record_id,
            second_inference.agent_record_id,
            second_report.agent_record_id,
        ]

    with closing(storage.open("math")) as second_session:
        second_store = second_session.records
        second = preparing_trainer(
            second_store,
            algorithm_state=first_state,
            samples=sample_store(storage, "math", second_session).for_trainer(""),
        )
        second.data.restore_consumed_records(prepared.consumed_ids)
        assert second.state == first_state
        make_samples(second)
        second_result = advance_job(second.jobs)
        assert second_result is not None
        assert source_record_id(second.pending_job_data.samples[0]) == second_inference.agent_record_id
        prepared = second.jobs.prepare_commit(second_result)
        second.jobs.settle_commit(prepared)
        finish(second)
        assert second_store.count("math") == 4
        archived = second_store.audit_page("math")
        assert [entry.item for entry in archived] == [first_inference, first_report, second_inference, second_report]
        assert advance_job(second.jobs) is None
    storage.close()


@pytest.mark.integration
def test_a_grouped_recipe_trains_one_comparison_set_as_one_job(dispatcher_stack, tmp_path) -> None:
    initial = tmp_path / "initial"
    initial.mkdir()
    component = StubTrainingComponent(tmp_path / "checkpoints")
    inference_runtime = StubInferenceRuntime()

    # The minimal grouped pg recipe: the cookbook grouped-method shape the
    # define-a-recipe guide describes, kept local to this suite.
    class GroupedPgRecipe(WeightTrainingRecipe):
        @classmethod
        def default_parameters(cls, algorithm_backend):
            return {kind: {"objective": _GROUPED_PG_OBJECTIVE} for kind in ("trajectory", "task")}

        @classmethod
        def pipeline_spec(cls):
            return PipelineSpec(ComparisonSetSamples, GroupedPolicyJobData)

    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=live_objects(component, inference_runtime),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            recipes=FixedRecipe(
                GroupedPgRecipe(name="grouped_pg", pipeline_stages=job_sized_stages(GroupedPgRecipe.pipeline_spec()))
            ),
        ).start()
    )
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    wait_for_serving(dispatcher)
    serving = scenario.serving_artifact_id()
    for rid, score in (("i1", 0.2), ("i2", 0.8)):
        record = token_inference(rid)
        dispatcher.records.accept_record(replace(record, payload={**record.payload, "artifact_id": serving}))
        dispatcher.records.accept_record(report("r" + rid, rid, score, comparison_set="set-a"))

    deadline = time.monotonic() + 10
    while scenario.trainer.state["finished_jobs"] != 1:
        assert time.monotonic() < deadline, "the training job did not finish"
        time.sleep(0.001)
    [job] = component.submitted
    assert job.parameters == {"objective": _GROUPED_PG_OBJECTIVE}
    # The comparison set is one batch: the component computes its group-relative advantages from the job's data.
    assert [trajectory_reward(item) for item in job.data.read().samples] == [0.2, 0.8]
    prepared = prepare_slime_job(job.data.read(), _GROUPED_PG_OBJECTIVE, {}, StepScheduling(), step_size=1)
    assert prepared.payload is not None and prepared.payload["advantages"] == pytest.approx([-1.0, 1.0])
    assert scenario.repository.current_artifact == scenario.repository.checkpoint_artifact
    # After the root snapshot, the job's checkpoint is what the scenario serves.
    wait_for_serving(dispatcher)
    assert inference_runtime.activated[1:] == ["w1"]
    assert (
        scenario.served_artifact_id()
        == scenario.repository.materialize(scenario.repository.require_current_artifact()).artifact_id
    )


@pytest.mark.unit
def test_the_slime_sao_row_defaults_the_action_mask_to_the_loss_mask_of_a_rendered_rollout() -> None:
    """A record-made SAO sample carries no tensors and no action mask; once the training component renders it, the
    SAO row's action mask is the loss mask, so every trained token is an action."""
    processor = sao_pipeline(PipelineContext("math"), accept_multi_turn=True)
    processor.push(served_call("i1", 1))
    processor.push(served_call("i2", 3))
    processor.push(report("r1", "i2", 1.0))

    assert processor.ready(1)
    batch = processor.build_job_data(1)
    (sample,) = batch.samples
    assert "action_mask" not in sample.training
    rendered, left_out = rendered_job_data(batch, CharTemplate())
    assert left_out == ()
    prepared = prepare_slime_job(rendered, SLIME_ALGORITHMS["sao"], {}, StepScheduling(), step_size=1)
    assert prepared.payload is not None
    (row,) = prepared.payload["samples"]
    loss_mask, action_mask, producing_artifact_id = row[2], row[5], row[6]
    assert action_mask == loss_mask and any(action_mask)
    assert producing_artifact_id == "artifact-1"


def test_reported_samples_leave_rendering_and_tensor_validation_to_the_training_component() -> None:
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
    from reef.train.slime_backend.preparation import to_slime_rollout_data

    processor = sao_pipeline(PipelineContext("math"))
    processor.push(served_call("i1", 1))
    processor.push(report("r1", "i1", 1.0))
    batch = processor.build_job_data(1)
    (sample,) = batch.samples
    # The stage stores the trajectory without tensors; a job that is prepared without rendering it fails explicitly.
    assert "tokens" not in sample.training
    prepared = prepare_slime_job(batch, SLIME_ALGORITHMS["sao"], {}, StepScheduling(), step_size=1)
    assert prepared.payload is not None
    with pytest.raises(ValueError):
        to_slime_rollout_data(prepared.payload, resolve_loss_family(SLIME_ALGORITHMS["sao"]))
    assert processor.build_job_data(1) is batch
    # The job data trains nothing until it is acknowledged: released, the next job data holds the same sample.
    processor.job_data.release(batch.data_id)
    assert processor.build_job_data(1).samples == batch.samples


def test_capacity_loss_skips_orphan_report_and_remains_visible_after_restart(tmp_path, caplog):
    task_files = LocalTaskFileStore(None)
    with closing(SQLiteDataStore(tmp_path / "data", task_files)) as data:
        records = item_records(data)
        records.append(positioned_inference(1))
        records.append(positioned_report(2, "i1", 1.0))
        # Keep the report but evict its input before the processor sees either.
        with data.transaction() as connection:
            keep_bytes = connection.execute(
                select(func.length(data.items_table.c.content_json)).where(data.items_table.c.item_id == "math/r2")
            ).scalar_one()
        assert data.record_retention.prune(keep_bytes) == 1
        records.append(positioned_inference(3))
        records.append(positioned_report(4, "i3", 1.0))
        trainer = preparing_trainer(records)
        assert trainer.pipeline_status()["record_data_incomplete"] is True
        make_samples(trainer)
        result = advance_job(trainer.jobs)
        assert result is not None
        assert source_record_id(trainer.pending_job_data.samples[0]) == "i3"
        prepared = trainer.jobs.prepare_commit(result)
        assert "r2" in prepared.consumed_ids
        assert prepared.metrics["records/data_incomplete"] == 1
        trainer.jobs.settle_commit(prepared)
        finish(trainer)
        ended_state = trainer.algorithm_state_dict()
        assert advance_job(trainer.jobs) is None
        assert "Skipping report r2" in caplog.text
    with closing(SQLiteDataStore(tmp_path / "data", task_files)) as data:
        records = item_records(data)
        resumed = preparing_trainer(records, algorithm_state=ended_state)
        resumed.data.restore_consumed_records(prepared.consumed_ids)
        make_samples(resumed)
        assert advance_job(resumed.jobs) is None
        assert resumed.pipeline_status()["evicted_record_count"] == 1
        assert records.read("math", "i3") is not None


@pytest.mark.unit
def test_a_trainer_links_the_calls_that_it_reads_by_the_links_of_their_store() -> None:
    """The stage links each call that the trainer gives from its record store by the link that the store made when it
    wrote the call: the trajectory that the content of the calls gives, without a hash of their messages."""
    records = memory_records("math")
    for record in (
        conversation("call-1", 1),
        conversation("call-2", 2),
        conversation("retry-2", 2),
        conversation("call-3", 3),
        report("r1", "call-3", 1.0),
    ):
        records.append(record)
    trainer = preparing_trainer(records)
    make_samples(trainer)
    stage = trainer.pipeline.classic_recipe.stage
    assert stage.trajectories.trajectory("call-3") == ("call-1", "retry-2", "call-3")
    # A call that the index linked by its store's link has no list hash: the index hashed no messages.
    assert {call.list_sha256 for call in stage.trajectories.calls.values()} == {""}


def test_the_trainer_gives_the_stores_to_its_pipeline_and_only_their_reads_to_the_stages(tmp_path) -> None:
    session, samples = open_sample_store(tmp_path / "records", "math")
    trainer_samples = samples.for_trainer("agent")
    contexts: list[PipelineContext] = []

    def pipeline(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        contexts.append(context)
        return threshold_pipeline(context, stores=stores, job_samples=1)

    trainer = Trainer.build(
        "math", memory_records("math"), pipeline_factory=pipeline, task_storage=session.tasks, samples=trainer_samples
    )
    [context] = contexts
    assert (context.task_reads, context.sample_listing, context.trainer) == (
        session.tasks,
        trainer_samples.store,
        "agent",
    )
    assert not {"task_storage", "samples"} & {field.name for field in fields(PipelineContext)}
    assert trainer.pipeline.stores == PipelineStores(session.tasks, trainer_samples)
    assert trainer.pipeline.store is trainer_samples


@pytest.mark.unit
def test_a_batched_request_writes_and_records_its_directory_in_the_job_loops_data_store(tmp_path) -> None:
    session, samples = open_sample_store(tmp_path / "records", "math")
    job_store = SQLiteDataStore(
        tmp_path / "jobs",
        samples.data.task_files,
        job_directories=samples.data.job_directories.directories,
    )
    try:
        samples.data.create(
            samples.owner,
            [
                NewItem(
                    "t1",
                    {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1}]},
                    {"kind": "trajectory", "scenarios": {"math": "train"}},
                )
            ],
        )

        trainer = request_trainer(
            "math", RecordingComponent(), samples, data_store=job_store, task_storage=session.tasks
        )
        assert trainer.pipeline.facts.builds_job_data_in_batches
        request = TrainingRequest.from_json(
            {"text": "train", "session": "s-1", "artifact_id": "r-1", "parameters": {}, "samples": ["t1"]},
            request_id="req-1",
        )
        trainer.pipeline.queue_requests([request])
        trainer.pipeline.build_job_data(None)

        pending = trainer.pipeline.job_data.pending
        assert pending is not None and pending.directory is not None
        assert pending.directory.reader is job_store.job_directories
        with job_store.transaction() as connection:
            job_keys = list(connection.scalars(select(job_store.job_directory_table.c.key)))
        with samples.data.transaction() as connection:
            sample_keys = list(connection.scalars(select(samples.data.job_directory_table.c.key)))
        assert job_keys == [pending.directory.key]
        assert sample_keys == []
    finally:
        job_store.close()


@pytest.mark.unit
def test_a_batched_task_request_copies_task_files_to_a_separate_job_store(tmp_path) -> None:
    session, samples = open_sample_store(tmp_path / "records", "math")
    job_tasks = LocalTaskFileStore(tmp_path / "job-tasks")
    job_store = SQLiteDataStore(tmp_path / "jobs", job_tasks)
    try:
        samples.data.create(
            samples.owner,
            [
                NewItem(
                    "task-a",
                    write_harbor_task(task_for("task-a", "record-1", 9000), tmp_path),
                    {"kind": "task", "scenarios": {"math": "train"}},
                )
            ],
        )

        trainer = request_trainer(
            "math", RecordingComponent(), samples, data_store=job_store, task_storage=session.tasks
        )
        request = TrainingRequest.from_json(
            {"text": "train", "session": "s-1", "artifact_id": "r-1", "parameters": {}, "samples": ["task-a"]},
            request_id="req-task",
        )
        trainer.pipeline.queue_requests([request])
        trainer.pipeline.build_job_data(None)

        pending = trainer.pipeline.job_data.pending
        assert pending is not None and pending.directory is not None
        assert pending.directory.reader is job_store.job_directories
        assert pending.directory.read().sample_count == 1
        with job_store.transaction() as connection:
            job_keys = list(connection.scalars(select(job_store.job_directory_table.c.key)))
        assert job_keys == [pending.directory.key]
    finally:
        job_store.close()
        job_tasks.close()
