"""The generated-task recipe: rounds of generated tasks saved, stored as samples, trained as task jobs, and sent back."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self

import pytest
import sqlalchemy.exc
from tests.recipe.support import (
    DELAYED_LIMIT,
    DESCRIPTION,
    InlineWorker,
    ScriptedGenerator,
    finished_job,
    generated,
    handed_out_names,
    job_data_stage,
    rounds,
    scenario_session,
    stage_settings,
    submit_job,
    train_job,
)
from tests.support.harness_service import drive_job
from tests.support.polling import wait_until
from tests.support.runtime_stubs import StubFacts, StubInferenceRuntime, StubTrainingComponent
from tests.support.samples import data_storage
from tests.support.samples_service import make_samples
from tests.support.serving import wait_for_serving
from tests.support.task_service_stubs import StandInGenerator, task_for

from reef.artifact import DirectorySource, InMemoryRepositoryBackend, SnapshotRef
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.factory import read_trainer_spec
from reef.control.scenario.live_objects import LiveObjects, check_recipe_objects
from reef.core import AgentRecord, RequestType
from reef.core.job_data import DelayedSampleLimit, JobData, JobOutcome, TaskSample
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.core.tasks import HarborTask, read_harbor_task, write_harbor_task
from reef.core.training_capture import SamplingDistribution
from reef.core.training_request import TrainingRequest
from reef.execution.jobs import SupportsReceipt
from reef.execution.workers import SERVICE_NAMES
from reef.inference.http import InferenceProxyRuntime
from reef.recipe.base import WeightTrainingRecipe
from reef.recipe.errors import RecipeConfigError
from reef.recipe.generated_tasks import GeneratedTaskJobData, GeneratedTaskRecipe
from reef.recipe.generated_tasks import generation as generation_module
from reef.recipe.generated_tasks.generation import (
    DELIVERY_RECEIPT,
    DeliveryJob,
    DeliveryOutcome,
    GenerationJob,
    GenerationOutcome,
)
from reef.recipe.generated_tasks.generator import (
    FailedTask,
    GeneratedTaskResult,
    HeldOutTask,
    RejectedTask,
    RolledOutTask,
    TaskValidationResult,
)
from reef.recipe.generated_tasks.results import (
    DesignerReplies,
    TaskRolloutResult,
    delivered_generations,
    designer_replies,
    rollout_results,
)
from reef.recipe.generated_tasks.samples import GeneratedTaskSamples, GeneratedTaskSettings, StoredGeneratorState
from reef.recipe.generated_tasks.training import train_task_names
from reef.recipe.loading import load_recipe
from reef.samples import NoSamples, RecordSet, SampleResult, Samples
from reef.samples.context import PipelineContext
from reef.samples.generator.inputs import TaskGenerationRequest
from reef.samples.staleness import ServedArtifacts
from reef.storage.data.tasks import TaskStorage
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import consumed_sample_id, stage_item_id
from reef.storage.sql.coordination import memory_coordination
from reef.train.component import TrainingComponent, TrainingJob
from reef.train.pipeline import TrainingPipeline

MODULE = "tests.recipe.test_generated_tasks"
#: The module of the scripted generator that a pipeline section names.
SUPPORT_MODULE = "tests.recipe.support"
#: The ``rollout`` job parameter of the recipe's task jobs.
ROLLOUT = {"rollouts_per_task": 2}

# ------------------------------------------------------------------------------------------- the reported half


def inference(record_id: str) -> AgentRecord:
    payload = {
        "messages": [{"role": "user", "content": "ls"}],
        "response": {"choices": [{"message": {"role": "assistant", "content": "ls -la"}}]},
        "training": {
            "tokens": [1, 2, 3],
            "loss_mask": [0, 1, 1],
            "rollout_log_probs": [0.0, -0.5, -0.7],
            "artifact_id": "r1",
        },
    }
    return AgentRecord.create(
        scenario="tasks", request_type=RequestType.INFERENCE, payload=payload, agent_record_id=record_id
    )


def report(
    record_id: str,
    reference: str,
    task: str | None,
    score: float,
    *,
    arm: str | None = "plain",
    labels: Mapping[str, str] | None = None,
) -> AgentRecord:
    payload: dict[str, object] = {"score": score, "feedback": f"verifier reward {score}", "references": [reference]}
    metadata: dict[str, object] = {}
    if task is not None:
        metadata["task"] = {"name": task, "path": f"/tasks/{task}", "digest": "ab" * 32}
    if arm is not None:
        metadata["rollout"] = {"id": record_id, "labels": {"arm": arm, **(labels or {})}}
    if metadata:
        payload["metadata"] = metadata
    return AgentRecord.create(
        scenario="tasks", request_type=RequestType.REPORT, payload=payload, agent_record_id=record_id
    )


#: The trainer's sample count: the job_samples of ``GeneratedTaskJobData``, one task.
BATCH_SIZE = 1


def processor(**config: object) -> TrainingPipeline:
    context = PipelineContext("tasks")
    sample_settings, batch_settings = stage_settings({"buffer_size": 2, **config})
    return TrainingPipeline(
        context,
        record2sample=GeneratedTaskSamples(context, sample_settings),
        sample2job=job_data_stage(batch_settings, context),
    )


# ------------------------------------------------------------------------------------------------- the rounds


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: RolledOutTask(task_for("t-a", "r", 1), ()), "non-empty tuple"),
        (lambda: RolledOutTask(task_for("t-a", "r", 1), (float("nan"),)), "finite"),
        (lambda: FailedTask(task_for("t-a", "r", 1), "", True), "needs the error"),
        (lambda: RejectedTask(task_for("t-a", "r", 1), ""), "needs its reason"),
        (lambda: TaskRolloutResult("t-a", (1.0,), error="refused"), "no rewards"),
        (lambda: TaskRolloutResult("t-a"), "non-empty tuple"),
        (lambda: TaskRolloutResult("t-a", (1.0,), infrastructure_failure=True), "needs the error"),
        (lambda: TaskGenerationRequest((), "tasks", generation=-1), "non-negative"),
        (lambda: TaskValidationResult(("",)), "non-empty"),
    ],
)
def test_the_contract_values_refuse_what_the_recipe_cannot_run(build: Any, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        build()


def test_in_manual_mode_a_client_chooses_the_generated_tasks_that_train(tmp_path: Path) -> None:
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1, training_mode="manual")
    looked(p)
    assert handed_out_names(p) == [], "manual trains no generated task by itself"
    payload = {
        "text": "train it",
        "session": "s-1",
        "artifact_id": "r-1",
        "samples": [stage_item_id("tasks", "generated-tasks/harbor-00000-001")],
    }
    p.queue_requests([TrainingRequest.from_json(payload, request_id="train-1")])
    assert p.ready(BATCH_SIZE) and handed_out_names(p) == ["harbor-00000-001"]
    assert train_job(p) == ["harbor-00000-001"]
    assert set(rollout_results(p.record2sample.task_store)) == {"harbor-00000-001"}


def test_a_rollout_result_reads_back_from_its_document_as_the_generators_result() -> None:
    task = task_for("t-a", "r", 1)
    ran = TaskRolloutResult("t-a", (1.0, 0.0))
    failed = TaskRolloutResult("t-a", error="the sandbox is gone", infrastructure_failure=True)
    assert TaskRolloutResult.from_document(ran.document()) == ran and ran.generated(task) == RolledOutTask(
        task, (1.0, 0.0)
    )
    assert failed.generated(task) == FailedTask(task, "the sandbox is gone", True)
    with pytest.raises(ValueError, match="is not the result of"):
        ran.generated(task_for("t-b", "r", 1))


class SlowGenerator(ScriptedGenerator):
    """A generator whose generate call takes longer than a short deadline."""

    async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
        await asyncio.sleep(1.0)
        return await super().generate(request)


class OverlapGenerator(ScriptedGenerator):
    """A generator whose checks take a moment, and that counts the candidates it checks at once."""

    def __init__(self, *args: Any, delay: float = 0.05, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.delay = delay
        self.in_flight = 0
        self.most_in_flight = 0

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            return await super().validate(task)
        finally:
            self.in_flight -= 1


class DeferredWorker(InlineWorker):
    """Takes a round the moment it is submitted and runs it on ``finish``; the outcome lands on the next poll."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting: list[SupportsReceipt] = []

    def submit(self, job: SupportsReceipt) -> bool:
        self.submitted.append(job)
        self.waiting.append(job)
        return True

    def finish(self) -> None:
        """Run every job taken so far, on this thread; the next poll hands their outcomes back."""
        if self.generation is None:
            raise RuntimeError("no generation bound")
        jobs, self.waiting = self.waiting, []
        for job in jobs:
            self.outcomes.append(asyncio.run(self.generation.run(job)))


def task_storage(tmp_path: Path, scenario: str = "tasks") -> TaskStorage:
    """The task stores of a scenario session in a SQLite storage under ``tmp_path``."""
    return scenario_session(tmp_path, scenario)[0].tasks


def looked(p: TrainingPipeline) -> bool:
    """Look for job data three times: a generation's outcome lands on the look after its submit."""
    p.ready(BATCH_SIZE)
    p.ready(BATCH_SIZE)
    return p.ready(BATCH_SIZE)


def unfinished(p: TrainingPipeline) -> int:
    """The train tasks without a result."""
    stage = p.record2sample
    assert isinstance(stage, GeneratedTaskSamples)
    return stage.unfinished_task_count()


def generation_numbers(worker: InlineWorker | DeferredWorker) -> list[int]:
    """The generations that the worker took, in order."""
    return [job.generation for job in worker.submitted if isinstance(job, GenerationJob)]


@pytest.mark.parametrize("generation_deadline_seconds", [1800.0, float("inf")])
def test_the_first_look_for_a_batch_runs_round_zero_end_to_end(
    tmp_path: Path, generation_deadline_seconds: float
) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1) + generated(0, 2)])
    p, service = rounds(
        tmp_path, task_generator, buffer_size=3, generation_deadline_seconds=generation_deadline_seconds
    )
    status = p.status()["task_generation"]
    assert status["generator"] == "ScriptedGenerator"
    assert (status["next"], status["completed"], status["of"]) == (0, 0, 3)
    assert looked(p), "the three saved tasks are the next job's data"
    status = p.status()["task_generation"]
    assert (status["next"], status["completed"]) == (1, 1)
    assert p.status()["task_store"]["available"] == 3, "no task trained yet"

    assert task_generator.requests == [TaskGenerationRequest((), DESCRIPTION)]
    names = ["harbor-00000-000", "harbor-00000-001", "harbor-00000-002"]
    assert task_generator.validated == names
    data = p.build_job_data(BATCH_SIZE)
    assert [item.metadata["task"]["name"] for item in data.samples] == names
    assert all(isinstance(item, TaskSample) and (item.task_path / "instruction.md").is_file() for item in data.samples)
    assert service.writes == [] and service.rollout_requests == [], "Reef runs no rollout of a task job"
    assert task_generator.results == [], "no result before the job ends"

    train_job(p, dict.fromkeys(names, (0.25, 0.25)))
    (results,) = task_generator.results
    assert task_generator.result_generations == [0]
    assert [result.task.name for result in results] == names
    assert all(isinstance(result, RolledOutTask) and result.rollout_rewards == (0.25, 0.25) for result in results)
    store = p.record2sample.task_store
    saved = rollout_results(store)
    assert 0 in delivered_generations(store) and sorted(saved) == sorted(names)
    assert saved[names[0]].rollout_rewards == (0.25, 0.25)
    assert p.status()["task_store"]["trained"] == 3


@pytest.mark.unit
def test_eval_tasks_are_saved_without_rollouts(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)])
    pipeline, _ = rounds(tmp_path, task_generator, eval_fraction=1.0)
    assert not looked(pipeline), "no eval task is handed out"
    assert all(isinstance(result, HeldOutTask) for result in task_generator.results[0])
    assert pipeline.status()["task_store"] == {
        "train": 0,
        "eval": 2,
        "trained": 0,
        "available": 0,
        "rejected": 0,
        "pending": 0,
    }
    assert 0 in delivered_generations(pipeline.record2sample.task_store), "no train task waits to run"
    assert pipeline.record2sample.task_store.generation(0).is_complete
    pipeline.close()


@pytest.mark.unit
def test_a_check_that_cannot_run_is_retried_from_the_saved_candidates_then_skipped(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)], failing="harbor-00000-001")
    pipeline, _ = rounds(tmp_path, task_generator, rounds=1, generation_attempts=2)
    assert not looked(pipeline), "a generation whose attempts ran out hands out none of its tasks"
    assert len(task_generator.requests) == 1, "a retry continues from the saved candidates"
    assert task_generator.validated == ["harbor-00000-000", "harbor-00000-001", "harbor-00000-001"]
    assert pipeline.record2sample.task_store.generation(0).pending_indices == (1,)
    assert "the checks could not run" in pipeline.status()["task_generation"]["last_error"]
    task_generator.failing = None
    outcome = asyncio.run(pipeline.record2sample.run(GenerationJob(receipt="generation-00000", generation=0)))
    assert isinstance(outcome, GenerationOutcome) and len(outcome.tasks) == 2
    assert len(task_generator.requests) == 1
    assert pipeline.record2sample.task_store.generation(0).is_complete
    pipeline.close()


@pytest.mark.unit
def test_a_generation_past_its_deadline_is_skipped(tmp_path: Path) -> None:
    task_generator = SlowGenerator([generated(0, 0)])
    pipeline, _ = rounds(tmp_path, task_generator, generation_deadline_seconds=0.05)
    assert not looked(pipeline)
    assert pipeline.record2sample.task_store.generation(0).candidates is None
    assert pipeline.status()["task_generation"]["last_error"]
    pipeline.close()


def sourced(name: str, *record_ids: str, port: int, designer_record_id: str = "") -> HarborTask:
    """A task made from ``record_ids``; ``designer_record_id`` names the one that is the Designer's own record."""
    task = task_for(name, record_ids[0], port)
    metadata = {**task.metadata, "designer_record_id": designer_record_id} if designer_record_id else task.metadata
    return dataclasses.replace(task, source_agent_record_ids=record_ids, metadata=metadata)


@pytest.mark.unit
def test_a_task_joins_the_split_of_its_sources_and_a_task_that_joins_both_splits_is_refused(tmp_path: Path) -> None:
    follower = sourced("follower", "designer-1", "eval-source", port=9102, designer_record_id="designer-1")
    bridge = sourced("bridge", "train-source", "eval-source", port=9103)
    renamed = sourced("train-task", "other-source", port=9104)
    task_generator = ScriptedGenerator([(follower, bridge, renamed)])
    pipeline, _ = rounds(tmp_path, task_generator)
    store = pipeline.record2sample.task_store
    # The Designer's record is a source of a train task too; it must not join the follower to the train split.
    earlier = (
        sourced("train-task", "designer-1", "train-source", port=9100, designer_record_id="designer-1"),
        sourced("eval-task", "eval-source", port=9101),
    )
    store.begin_generation(generation=100, source_record_ids=())
    store.write_candidates(
        generation=100, directories=tuple(write_harbor_task(task, tmp_path / "earlier") for task in earlier)
    )
    store.publish_task(generation=100, index=0, split="train")
    store.publish_task(generation=100, index=1, split="eval")
    store.complete_generation(generation=100)

    assert not looked(pipeline)

    results = {result.task.name: result for result in task_generator.results[0]}
    assert isinstance(results["follower"], HeldOutTask)
    bridge, train_task = results["bridge"], results["train-task"]
    assert isinstance(bridge, RejectedTask) and "split conflict" in bridge.reason
    assert isinstance(train_task, RejectedTask) and "other files" in train_task.reason
    assert {task.name: task.split for task in store.tasks()} == {
        "train-task": "train",
        "eval-task": "eval",
        "follower": "eval",
    }
    assert store.path(store.tasks(split="train")[0].files_digest).joinpath("instruction.md").is_file()
    assert pipeline.status()["task_store"] == {
        "train": 1,
        "eval": 2,
        "trained": 0,
        "available": 1,
        "rejected": 2,
        "pending": 0,
    }
    pipeline.close()


def test_an_invalid_task_comes_back_with_its_errors_and_is_never_handed_out(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator(
        [generated(0, 0, 1)], invalid={"harbor-00000-000": "oracle check refused: the oracle scored 0"}
    )
    p, _ = rounds(tmp_path, task_generator)
    assert looked(p), "the valid task is handed out"
    assert handed_out_names(p) == ["harbor-00000-001"]
    assert p.status()["task_store"]["available"] == 1
    train_job(p)
    (results,) = task_generator.results
    assert results[0] == RejectedTask(results[0].task, "oracle check refused: the oracle scored 0")
    assert isinstance(results[1], RolledOutTask)


def test_a_round_that_ran_no_task_does_not_block_the_next_one(tmp_path: Path) -> None:
    worker = DeferredWorker()
    p, _ = rounds(tmp_path, ScriptedGenerator([]), worker=worker)
    assert not p.ready(BATCH_SIZE) and generation_numbers(worker) == [0]
    worker.finish()
    assert not p.ready(BATCH_SIZE), "round 0 lands without a task and round 1 starts on the same look"
    assert generation_numbers(worker) == [0, 1], "no batch can come; none was acknowledged"


def test_a_restarted_processor_carries_on_from_its_task_store(tmp_path: Path) -> None:
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0)]), rounds=2)
    assert looked(p) and p.status()["task_generation"]["completed"] == 1
    p.close()
    task_generator = ScriptedGenerator([generated(1, 0)])
    again, _ = rounds(tmp_path, task_generator, StandInGenerator(tmp_path / "tasks"), rounds=2)
    status = again.status()["task_generation"]
    assert (status["in_flight"], status["next"], status["completed"]) == (None, 1, 1)
    looked(again)
    assert again.status()["task_generation"]["completed"] == 1, "the saved task waits to train"
    train_job(again)
    looked(again)
    assert again.status()["task_generation"]["completed"] == 2
    looked(again)
    assert again.status()["task_generation"]["completed"] == 2, "the cap is reached"
    assert len(task_generator.requests) == 1


def test_results_that_the_generator_did_not_take_are_sent_again_by_a_later_job(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)], failing_results=True)
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    looked(p)
    train_job(p)
    p.ready(BATCH_SIZE)
    assert p.status()["task_generation"]["last_error"] == "the generator lost its state directory"
    assert 0 not in delivered_generations(p.record2sample.task_store)
    task_generator.failing_results = False
    assert asyncio.run(p.record2sample.deliver_results()) == ""
    assert task_generator.result_generations == [0, 0], "the second delivery reached it"
    assert 0 in delivered_generations(p.record2sample.task_store)
    assert asyncio.run(p.record2sample.deliver_results()) == "" and len(task_generator.results) == 2


def test_a_worker_that_refuses_a_round_stops_the_rounds_with_the_reason(tmp_path: Path) -> None:
    worker = InlineWorker()
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0)]), worker=worker, rounds=2)
    worker.close()
    assert not looked(p) and not p.background_jobs_running()
    assert generation_numbers(worker) == [0], "no round is tried after the refusal"
    assert "no further round runs" in p.status()["task_generation"]["last_error"]


def test_a_restart_hands_out_the_saved_tasks_that_did_not_train_without_generating_again(tmp_path: Path) -> None:
    first, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1)
    looked(first)
    first.close()
    # The first task trained, with its result, before the stop.
    session, _ = scenario_session(tmp_path)
    session.tasks.open("generated-tasks").write_document(
        key="rollout/harbor-00000-000", document=TaskRolloutResult("harbor-00000-000", (1.0, 0.0)).document()
    )
    session.append_commit(
        expected_commit_number=0,
        commit=CommitRecord(
            scenario="tasks",
            commit_number=1,
            snapshot=SnapshotRef("snapshot:1", "base"),
            checkpoint=True,
            algorithm_state={},
            high_water_sequence=1,
            high_water_offset=1,
            consumed_ids=frozenset({consumed_sample_id(stage_item_id("tasks", "generated-tasks/harbor-00000-000"))}),
            recorded_at=1000.0,
        ),
    )
    task_generator = ScriptedGenerator()
    restarted, _ = rounds(tmp_path, task_generator, rounds=1)
    assert unfinished(restarted) == 1, "the sibling that did not train waits"
    looked(restarted)
    assert handed_out_names(restarted) == ["harbor-00000-001"] and task_generator.requests == []
    assert task_generator.result_generations == [], "the sibling has no result yet, so the generation waits"
    train_job(restarted)
    assert task_generator.result_generations == [0]


def test_a_task_that_an_earlier_generation_published_is_rejected_as_a_duplicate(tmp_path: Path) -> None:
    first = generated(0, 0, 1)
    task_generator = ScriptedGenerator([first, (first[0], *generated(1, 5))])
    worker = DeferredWorker()
    p, _ = rounds(tmp_path, task_generator, worker=worker, rounds=2, jobs_per_round=1)
    for _ in range(3):
        p.ready(BATCH_SIZE)
        worker.finish()
    train_job(p)
    for _ in range(4):
        p.ready(BATCH_SIZE)
        worker.finish()
    train_job(p)
    worker.finish()
    p.ready(BATCH_SIZE)
    store = p.record2sample.task_store
    state = store.generation(1)
    assert state is not None and train_task_names(state) == ("harbor-00001-005",)
    assert state.candidates is not None and "is already published" in state.candidates[0].error
    assert task_generator.result_generations == [0, 1], "both generations get their results"


def test_a_restart_sends_results_that_the_generator_did_not_receive(tmp_path: Path) -> None:
    first, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0)], failing_results=True), rounds=1)
    looked(first)
    train_job(first)
    first.close()
    task_generator = ScriptedGenerator()
    worker = DeferredWorker()
    restarted, _ = rounds(tmp_path, task_generator, worker=worker, rounds=1)
    assert [job.receipt for job in worker.submitted] == ["delivery"], "no round is due, yet the results go out"
    worker.finish()
    restarted.ready(BATCH_SIZE)
    assert task_generator.result_generations == [0]
    assert 0 in delivered_generations(restarted.record2sample.task_store)


def test_a_generation_whose_results_fail_does_not_hold_back_later_ones(tmp_path: Path) -> None:
    task_generator = FirstResultsFail([generated(0, 0, 1), generated(1, 0, 1)])
    p, _ = rounds(tmp_path, task_generator, rounds=2)
    looked(p)
    train_job(p)
    looked(p)
    train_job(p)
    store = p.record2sample.task_store
    assert 0 not in delivered_generations(store) and 1 in delivered_generations(store)


class FailingGenerator(ScriptedGenerator):
    """A generator whose generate call fails to run at once."""

    async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
        self.requests.append(request)
        raise RuntimeError("the generator is down")


def test_a_generator_that_always_fails_stops_at_the_round_limit(tmp_path: Path) -> None:
    task_generator = FailingGenerator()
    p, _ = rounds(tmp_path, task_generator, rounds=3, generation_attempts=2)
    for _ in range(20):
        p.ready(BATCH_SIZE)
    assert len(task_generator.requests) == 6, "three rounds, two attempts each"
    assert p.record2sample.rounds_stopped


class FirstResultsFail(ScriptedGenerator):
    """A generator that cannot take the results of generation 0."""

    async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
        if generation == 0:
            raise RuntimeError("generation 0 is lost")
        await super().record_results(results, generation=generation)


# ------------------------------------------------------------------------------------------------- the task jobs


def test_saved_tasks_are_stored_as_samples_and_train_as_one_task_job(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1, 2)])
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    assert not p.ready(BATCH_SIZE), "the generation saves three tasks"
    assert p.ready(BATCH_SIZE), "the stored tasks make the next job"
    stored = p.store.page(kind="task")
    assert [task.sample_id for task in stored] == [
        f"tasks.generated-tasks.harbor-00000-00{index}" for index in range(3)
    ]
    assert all(task.component == "" for task in stored) and p.store.consumed_record_ids() == frozenset()
    names = ["harbor-00000-000", "harbor-00000-001"]
    assert handed_out_names(p) == names, "the job takes buffer_size tasks"
    built = p.build_job_data(BATCH_SIZE)
    assert [item.metadata["task"]["name"] for item in built.samples] == names
    assert p.acknowledge(built.data_id) == {f"sample:tasks.generated-tasks.{name}" for name in names}
    assert p.status()["task_store"]["trained"] == 2, "the submission's commit counted them trained"
    assert task_generator.result_generations == [] and unfinished(p) == 3, "no result before the job ends"
    assert p.ready(BATCH_SIZE) and handed_out_names(p) == ["harbor-00000-002"], "the next job takes the rest"


def test_a_job_end_saves_each_tasks_first_result_from_its_rewards_and_sends_the_generation(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)])
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    looked(p)
    ran, none_ran = train_job(p, {"harbor-00000-001": ()})
    store = p.record2sample.task_store
    saved = rollout_results(store)
    assert saved[ran] == TaskRolloutResult(ran, (1.0, 0.0))
    assert saved[none_ran] == TaskRolloutResult(
        none_ran, error="no rollout of the task ran", infrastructure_failure=True
    )
    assert task_generator.result_generations == [0] and 0 in delivered_generations(store)
    assert unfinished(p) == 0
    p.job_ended(JobOutcome("job", "tinker", "finished", {"rollout_rewards": {ran: [0.5, 0.5]}}))
    assert rollout_results(store)[ran].rollout_rewards == (1.0, 0.0), "a later run only trains"


def test_a_failed_job_gives_each_of_its_tasks_an_infrastructure_failure_with_the_jobs_error(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)])
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    looked(p)
    train_job(p, error="the sandbox provider is down")
    (results,) = task_generator.results
    assert results == tuple(FailedTask(result.task, "the sandbox provider is down", True) for result in results)
    assert len(results) == 2


def test_the_sample_to_job_stage_needs_the_generated_task_stage() -> None:
    context = PipelineContext("tasks")
    with pytest.raises(PluginConfigError, match="needs GeneratedTaskSamples, not NoSamples"):
        GeneratedTaskJobData.from_config({}, context=context, record2sample=NoSamples(), environ={})


# --------------------------------------------------------------------------------------- source sessions

SOURCES = {"source_tag": "Source=session", "source_records_per_round": 2}


def session(name: str, tags: Mapping[str, str]) -> tuple[AgentRecord, AgentRecord]:
    """A recorded session: one tagged model call and the report on it, without a task or an arm."""
    call = inference(f"rec-{name}")
    call = AgentRecord.create(
        scenario="tasks",
        request_type=RequestType.INFERENCE,
        payload={**call.payload, "metadata": {"tags": dict(tags)}},
        agent_record_id=call.agent_record_id,
    )
    return call, report(f"rep-{name}", call.agent_record_id, None, 0.5, arm=None)


def sessions(p: TrainingPipeline, *names: str, tags: Mapping[str, str] | None = None) -> None:
    for name in names:
        for record in session(name, {"source": "session"} if tags is None else tags):
            p.push(record)


def source_ids(request: TaskGenerationRequest) -> list[str]:
    return [record.agent_record_id for record in request.source_records]


def test_each_round_gives_the_generator_at_most_its_share_of_tagged_sessions(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator()
    p, _ = rounds(tmp_path, task_generator, **SOURCES)
    sessions(p, "a", "b", "c")
    sessions(p, "untagged", tags={"source": "other"})
    for _ in range(3):
        looked(p)
    # Each round ran no task, so the next one followed at once.
    assert [source_ids(request) for request in task_generator.requests] == [
        ["rec-a", "rep-a", "rec-b", "rep-b"],
        ["rec-c", "rep-c"],
        [],
    ]
    assert all(request.description == DESCRIPTION for request in task_generator.requests)
    store = p.record2sample.task_store
    assert store.generation(0).source_record_ids == ("rec-a", "rep-a", "rec-b", "rep-b")
    assert store.generation(2).source_record_ids == ()


def test_a_round_waits_until_its_least_share_of_sessions_waits(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator()
    p, _ = rounds(tmp_path, task_generator, min_source_records_per_round=2, **SOURCES)
    sessions(p, "a", "b", "c")
    for _ in range(3):
        looked(p)
    # One session waits after the first round: no round starts with it alone, and none starts with no session.
    assert [source_ids(request) for request in task_generator.requests] == [["rec-a", "rep-a", "rec-b", "rep-b"]]
    assert p.operational_metrics()["waiting_source_sessions"] == 1
    sessions(p, "d")
    looked(p)
    assert source_ids(task_generator.requests[-1]) == ["rec-c", "rep-c", "rec-d", "rep-d"]


def test_a_collection_round_starts_without_a_share_of_sessions(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator()
    p, _ = rounds(tmp_path, task_generator, min_source_records_per_round=2, collect_interval_seconds=60, **SOURCES)
    sessions(p, "a")
    stage = p.record2sample
    assert isinstance(stage, GeneratedTaskSamples)
    stage.advance(1000.0)
    stage.advance(1059.0)
    # One session waits, fewer than the share: no round starts before the interval.
    assert task_generator.requests == []
    stage.advance(1060.0)
    looked(p)
    # The collection round takes the session that waits.
    assert [source_ids(request) for request in task_generator.requests] == [["rec-a", "rep-a"]]


def test_a_source_sessions_records_stay_until_the_round_that_uses_it_finishes(tmp_path: Path) -> None:
    worker = DeferredWorker()
    p, _ = rounds(tmp_path, ScriptedGenerator(), worker=worker, **SOURCES)
    sessions(p, "a")
    sessions(p, "untagged", tags={})
    assert {
        "rec-untagged",
        "rep-untagged",
    } <= p.record2sample.releasable_record_ids(), "an untagged session is released"
    assert not {"rec-a", "rep-a"} & p.record2sample.releasable_record_ids()
    assert p.operational_metrics()["waiting_source_sessions"] == 1
    p.ready(BATCH_SIZE)
    assert [record.agent_record_id for record in worker.submitted[0].source_records] == ["rec-a", "rep-a"]
    assert not {"rec-a", "rep-a"} & p.record2sample.releasable_record_ids(), "the round runs"
    worker.finish()
    p.ready(BATCH_SIZE)
    assert {"rec-a", "rep-a"} <= p.record2sample.releasable_record_ids()


def test_without_a_share_of_sessions_the_rounds_read_only_the_description(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator()
    p, _ = rounds(tmp_path, task_generator, rounds=1, source_tag="source=session")
    sessions(p, "a")
    assert {"rec-a", "rep-a"} <= p.record2sample.releasable_record_ids()
    looked(p)
    assert task_generator.requests == [TaskGenerationRequest((), DESCRIPTION)]


def test_no_session_waits_once_the_rounds_are_over(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator()
    p, _ = rounds(tmp_path, task_generator, rounds=1, **SOURCES)
    for _ in range(3):
        looked(p)
    sessions(p, "late")
    assert {"rec-late", "rep-late"} <= p.record2sample.releasable_record_ids()
    assert len(task_generator.requests) == 1


def test_replayed_sessions_of_a_complete_generation_are_not_used_again_and_do_not_use_up_a_round(
    tmp_path: Path,
) -> None:
    config: dict[str, Any] = {"rounds": 2, "source_tag": "source=session", "source_records_per_round": 1}
    worker = DeferredWorker()
    first, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0)]), worker=worker, **config)
    sessions(first, "a")
    first.ready(BATCH_SIZE)
    worker.finish()
    first.ready(BATCH_SIZE)
    first.close()
    task_generator = ScriptedGenerator()
    restarted, _ = rounds(tmp_path, task_generator, **config)
    sessions(restarted, "a", "b")
    restarted.ready(BATCH_SIZE)
    # The saved task of session a trains; then the next round is due.
    train_job(restarted)
    for _ in range(6):
        restarted.ready(BATCH_SIZE)
    assert [source_ids(request) for request in task_generator.requests] == [["rec-b", "rep-b"]]


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"buffer_size": 0}, "buffer_size must be None or a positive int"),
        ({"rounds": 1, "description": "x"}, "recipe.samples.generator"),
        ({"source_records_per_round": 1}, "needs a source_tag"),
        ({"source_tag": "session"}, "name=value"),
        ({**SOURCES, "min_source_records_per_round": 3}, "from 0 to source_records_per_round"),
    ],
)
def test_a_processor_configuration_that_cannot_train_is_refused(config: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        processor(**config)


def test_rounds_need_a_description_the_generator_and_task_storage() -> None:
    def built(**config: object) -> GeneratedTaskSamples:
        context = PipelineContext("tasks")
        sample_settings, _ = stage_settings({"rounds": 1, **config})
        return GeneratedTaskSamples(context, sample_settings, task_generator=ScriptedGenerator())

    with pytest.raises(ValueError, match="description"):
        built()
    with pytest.raises(ValueError, match="generator_url"):
        built(description="x")
    with pytest.raises(ValueError, match="generator_url"):
        built(description="x", generator_url="${endpoints.generator}")
    with pytest.raises(ValueError, match="task storage"):
        built(description="x", generator_url="http://g:8910")


# ------------------------------------------------------------------------------------------------- the recipe


def training_recipe(**fields: Any) -> GeneratedTaskRecipe:
    return GeneratedTaskRecipe(**{"job_parameters": {"rollout": ROLLOUT}, **fields})


def training_live(component: TrainingComponent | None = None) -> LiveObjects:
    """The live objects that ``training_recipe`` runs on: a proxy runtime and ``component``, a stub by default."""
    runtime = InferenceProxyRuntime(model_path="Qwen/Qwen3-8B", base_url="http://127.0.0.1:8000")
    training_component = StubTrainingComponent() if component is None else component
    return LiveObjects(
        runtime=runtime, training_component=training_component, training_facts=StubFacts(training_component)
    )


def test_the_recipe_binds_the_objective_and_its_stages() -> None:
    assert GeneratedTaskRecipe.pipeline_spec().sample2job is GeneratedTaskJobData
    assert GeneratedTaskRecipe.default_parameters() == {}, "the deployment names the objective"
    assert GeneratedTaskRecipe.report is ScoredRolloutReport
    recipe = training_recipe()
    assert recipe.report_type is ScoredRolloutReport
    check_recipe_objects(recipe, training_live())
    assert recipe.parameters_by_kind()["task"]["rollout"] == ROLLOUT, "every job is a task job"
    built = recipe.stages().build(PipelineContext("one"))
    assert (
        isinstance(built.record2sample, GeneratedTaskSamples) and built.record2sample.worker is None
    ), "no round runs"
    assert isinstance(built.sample2job, GeneratedTaskJobData)
    assert (built.sample2job.job_samples, built.buffer_size) == (1, 4), "a job takes one to four tasks"
    built.close()


@pytest.mark.parametrize("job_parameters", [None, {}, {"rollout": 4}])
def test_the_recipe_refuses_jobs_without_the_rollout_job_parameter(job_parameters: Any) -> None:
    with pytest.raises(RecipeConfigError, match=r"needs the rollout parameter as an object"):
        check_recipe_objects(training_recipe(job_parameters=job_parameters), training_live())


def test_the_recipe_refuses_a_training_component_that_runs_no_task_jobs() -> None:
    class TrajectoryOnly(StubTrainingComponent):
        check_task_jobs = TrainingComponent.check_task_jobs

    with pytest.raises(RecipeConfigError, match="the stub training component trains no task jobs"):
        check_recipe_objects(training_recipe(), training_live(TrajectoryOnly()))


def generated_pipeline_recipe(environ: Mapping[str, str], pipeline: Mapping[str, Any]) -> WeightTrainingRecipe:
    return load_recipe(
        GeneratedTaskRecipe,
        {
            "data": {"job_parameters": {"rollout": ROLLOUT}},
            "model": {"path": "Qwen/Qwen3-8B"},
            "pipeline": pipeline,
        },
        environ,
    )


class CarryingComponent(StubTrainingComponent):
    """A stub component whose task jobs train up to ``DELAYED_LIMIT`` delayed samples."""

    def delayed_sample_limit(self, parameters: Mapping[str, object]) -> DelayedSampleLimit | None:
        return DELAYED_LIMIT


class RefusingComponent(StubTrainingComponent):
    """A stub component whose options do not allow the delayed samples of the objective."""

    def delayed_sample_limit(self, parameters: Mapping[str, object]) -> DelayedSampleLimit | None:
        raise ValueError("a task job that carries samples needs --use-tis")


def designer_pipeline(key: str = "designer_delay") -> dict[str, object]:
    """A pipeline section whose record-to-sample stage carries the Designer replies one round later."""
    return {"record2sample": {"module": "reef.recipe.generated_tasks:GeneratedTaskSamples", "config": {key: 1}}}


@pytest.mark.unit
@pytest.mark.parametrize("key", ["designer_delay", "designer-delay"])
def test_the_recipe_refuses_a_designer_delay_that_the_training_component_cannot_train(key: str) -> None:
    recipe = generated_pipeline_recipe({}, designer_pipeline(key))
    assert recipe.carries_delayed_samples()
    trains_none = r"GeneratedTaskRecipe\.carries_delayed_samples\), but the stub training component trains none"
    cannot_train = r"GeneratedTaskRecipe\.carries_delayed_samples\), which the stub training component cannot train"
    with pytest.raises(RecipeConfigError, match=trains_none):
        check_recipe_objects(recipe, training_live())
    with pytest.raises(RecipeConfigError, match=cannot_train + r": .* needs --use-tis"):
        check_recipe_objects(recipe, training_live(RefusingComponent()))
    check_recipe_objects(recipe, training_live(CarryingComponent()))
    # Control holds the facts and no component: the facts' limit decides there too.
    runtime = InferenceProxyRuntime(model_path="Qwen/Qwen3-8B", base_url="http://127.0.0.1:8000")
    check_recipe_objects(recipe, LiveObjects(runtime=runtime, training_facts=StubFacts(CarryingComponent())))
    with pytest.raises(RecipeConfigError, match=trains_none):
        check_recipe_objects(recipe, LiveObjects(runtime=runtime, training_facts=StubFacts(StubTrainingComponent())))
    # A scenario's own config can turn the replies on after the load: its trainer refuses them the same way, so
    # the scenario registry keeps the stored config (set_record2sample_config).
    with pytest.raises(RecipeConfigError, match=cannot_train):
        read_trainer_spec(recipe, training_live(RefusingComponent()))


@pytest.mark.unit
def test_the_recipe_gives_its_stages_the_delayed_sample_limit_of_the_training_backend(tmp_path: Path) -> None:
    recipe = generated_pipeline_recipe({}, designer_pipeline())
    spec = read_trainer_spec(recipe, training_live(CarryingComponent()))
    assert spec.delayed_sample_limit == DELAYED_LIMIT
    session, samples = scenario_session(tmp_path, "one")
    built = spec.stages.build(
        PipelineContext(
            "one",
            task_storage=session.tasks,
            samples=samples.for_trainer(""),
            delayed_sample_limit=spec.delayed_sample_limit,
        )
    )
    assert isinstance(built.sample2job, GeneratedTaskJobData)
    assert (built.sample2job.designer_delay, built.sample2job.delayed_sample_limit) == (1, DELAYED_LIMIT)
    built.close()
    plain = generated_pipeline_recipe({}, {})
    assert not plain.carries_delayed_samples(), "no Designer reply"
    assert read_trainer_spec(plain, training_live(CarryingComponent())).delayed_sample_limit is None


def test_the_pipeline_section_configures_the_stages_and_builds_the_generator_once_for_each_scenario(
    tmp_path: Path,
) -> None:
    generator = {"module": f"{SUPPORT_MODULE}:ScriptedGenerator", "config": {"count": 3}}
    environ = {"TASKS_KEY": "secret"}
    recipe = generated_pipeline_recipe(
        environ,
        {
            "record2sample": {
                "module": "reef.recipe.generated_tasks:GeneratedTaskSamples",
                "config": {
                    "rounds": 1,
                    "generator_url": "http://g:8910",
                    "description": "shell tasks",
                    "generator": generator,
                },
            },
            "sample2job": {
                "module": "reef.recipe.generated_tasks:GeneratedTaskJobData",
                "config": {"buffer_size": 2},
            },
        },
    )
    ScriptedGenerator.built.clear()
    session, samples = scenario_session(tmp_path, "one")
    built = recipe.stages().build(PipelineContext("one", task_storage=session.tasks, samples=samples.for_trainer("")))
    assert isinstance(built.record2sample, GeneratedTaskSamples)
    assert isinstance(built.record2sample.task_generator, ScriptedGenerator)
    [generator_arguments] = ScriptedGenerator.built
    state = generator_arguments.pop("state")
    assert generator_arguments == {"config": {"count": 3}, "scenario": "one", "environ": environ}
    store = built.record2sample.task_store
    assert store is not None
    batches = built.sample2job
    assert isinstance(batches, GeneratedTaskJobData) and batches.buffer_size == 2

    # The generator's state is in the stage's task store, apart from the stage's own documents.
    assert isinstance(state, StoredGeneratorState)
    store.write_document(key="delivered/0", document="the stage's document")
    state.write("cursor", "1")
    state.write("cursor", "2")
    state.write("open/00000", "open")
    assert (state.read("cursor"), state.read("delivered/0")) == ("2", None)
    assert state.keys() == ("cursor", "open/00000") and state.keys("open/") == ("open/00000",)
    state.remove("open/00000")
    state.remove("open/00000")
    assert store.state_document_keys() == ("cursor",) and store.documents() == {"delivered/0": "the stage's document"}
    directory = write_harbor_task(task_for("t-parent", "r", 1), tmp_path / "written")
    assert read_harbor_task(state.files(state.save_files(directory))) == read_harbor_task(directory)
    assert store.generations() == (), "the generator's saved files are no candidates"
    built.close()


def test_a_generator_without_the_task_storage_of_a_scenario_session_is_refused() -> None:
    generator = {"module": f"{SUPPORT_MODULE}:ScriptedGenerator"}
    record2sample = {"module": "reef.recipe.generated_tasks:GeneratedTaskSamples", "config": {"generator": generator}}
    recipe = generated_pipeline_recipe({}, {"record2sample": record2sample})
    ScriptedGenerator.built.clear()
    with pytest.raises(PluginConfigError, match="generator needs the task storage of a scenario session"):
        recipe.stages().build(PipelineContext("one"))
    assert ScriptedGenerator.built == []


@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        ({"record2sample": {"module": "reef.recipe.generated_tasks:GeneratedTaskJobData"}}, "inherits Samples"),
        ({"record2samples": {"module": "reef.recipe.generated_tasks:GeneratedTaskSamples"}}, "unknown key"),
    ],
)
def test_a_pipeline_section_that_names_no_usable_stage_is_refused(pipeline: Mapping[str, Any], message: str) -> None:
    with pytest.raises(RecipeConfigError, match=message):
        generated_pipeline_recipe({}, pipeline)


@pytest.mark.parametrize(
    ("generator", "message"),
    [
        (f"{SUPPORT_MODULE}:ScriptedGenerator.missing", "cannot import recipe.samples.generator"),
        ("reef.recipe.generated_tasks:GeneratedTaskRecipe", "must name a class that inherits TaskGenerator"),
        ("reef.recipe.generated_tasks:TaskGenerator", "names an abstract class"),
    ],
)
def test_a_generator_setting_that_names_no_usable_generator_is_refused(generator: str, message: str) -> None:
    # The round settings check the generator setting when the scenario's pipeline builds.
    recipe = generated_pipeline_recipe(
        {},
        {
            "record2sample": {
                "module": "reef.recipe.generated_tasks:GeneratedTaskSamples",
                "config": {"generator": {"module": generator}},
            }
        },
    )
    with pytest.raises(PluginConfigError, match=message):
        recipe.stages().build(PipelineContext("one"))


def test_the_rollout_settings_of_a_task_job_are_no_sample2job_config() -> None:
    sample2job = {"module": "reef.recipe.generated_tasks:GeneratedTaskJobData", "config": {"rollouts_per_task": 4}}
    recipe = generated_pipeline_recipe({}, {"sample2job": sample2job})
    with pytest.raises(PluginConfigError, match="unknown config fields: rollouts_per_task"):
        recipe.stages().build(PipelineContext("one"))


class ConfiglessSamples(Samples):
    """A record-to-sample stage that only code builds: it has no ``from_config``."""

    def push(self, record: AgentRecord) -> None:
        return

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        raise TypeError("ConfiglessSamples forms no record set")


def test_a_stage_without_from_config_cannot_be_named_in_the_pipeline_section() -> None:
    recipe = generated_pipeline_recipe({}, {"record2sample": {"module": f"{MODULE}:ConfiglessSamples"}})
    with pytest.raises(PluginConfigError, match="ConfiglessSamples cannot be built from a deployment file"):
        recipe.stages().build(PipelineContext("one"))


def fail_first_result_saves(
    store: Any, error: Exception, *, times: int | None = None
) -> tuple[Callable[..., None], list[Exception]]:
    """Make the save of the result of ``harbor-00000-000`` raise ``error``, ``times`` times or always.

    Returns the store's original ``write_document`` and the list of the errors raised so far."""
    write_document = store.write_document
    raised: list[Exception] = []

    def failing_write_document(*, key: str, document: str) -> None:
        if key == "rollout/harbor-00000-000" and (times is None or len(raised) < times):
            raised.append(error)
            raise error
        write_document(key=key, document=document)

    store.write_document = failing_write_document
    return write_document, raised


@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        sqlalchemy.exc.OperationalError("INSERT", {}, Exception("database is locked")),
    ],
    ids=["disk-full", "database-locked"],
)
def test_a_task_whose_result_cannot_be_saved_still_trains_and_the_next_job_saves_it(
    tmp_path: Path, error: Exception
) -> None:
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]))
    store = p.record2sample.task_store
    write_document, _ = fail_first_result_saves(store, error)
    looked(p)
    train_job(p)
    assert set(rollout_results(store)) == {"harbor-00000-001"}
    assert p.status()["task_store"]["trained"] == 2, "the job's submission committed, so both tasks trained"
    store.write_document = write_document
    assert asyncio.run(p.record2sample.run(DeliveryJob(receipt="delivery"))).error == ""
    assert 0 in delivered_generations(store), "the next job saved the result, so the feedback went out"


def test_rounds_continue_when_the_task_pool_drains_before_batches_per_round(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1), generated(1, 2, 3)])
    p, _ = rounds(tmp_path, task_generator, rounds=2, jobs_per_round=2)
    for _ in range(3):
        p.ready(BATCH_SIZE)
    train_job(p)
    for _ in range(3):
        p.ready(BATCH_SIZE)
    assert p.status()["task_generation"]["completed"] == 2, "no task waits for a job's end, so the next round starts"
    assert handed_out_names(p) == ["harbor-00001-002", "harbor-00001-003"]


@pytest.mark.unit
def test_with_no_jobs_per_round_the_next_round_follows_the_last_while_few_tasks_wait(tmp_path: Path) -> None:
    # Generation runs ahead of training: each round starts when the last one ends, while fewer than refill_tasks
    # saved tasks wait to train, and no job end has to come first.
    task_generator = ScriptedGenerator([generated(0, 0, 1), generated(1, 2, 3), generated(2, 4, 5)])
    p, _ = rounds(tmp_path, task_generator, rounds=3, jobs_per_round=0, refill_tasks=4)
    looked(p)
    looked(p)
    assert p.status()["task_generation"]["completed"] == 2, "the second round followed the first with no job"
    looked(p)
    assert p.status()["task_generation"]["completed"] == 2, "four saved tasks wait, so the third round waits"
    train_job(p)
    looked(p)
    assert p.status()["task_generation"]["completed"] == 3


@pytest.mark.unit
@pytest.mark.parametrize(("concurrency", "most"), [(None, 1), (2, 2)])
def test_a_generation_checks_up_to_validation_concurrency_candidates_at_once(
    tmp_path: Path, concurrency: int | None, most: int
) -> None:
    task_generator = OverlapGenerator([generated(0, 0, 1, 2, 3)])
    config = {} if concurrency is None else {"validation_concurrency": concurrency}
    p, _ = rounds(tmp_path, task_generator, rounds=1, **config)
    looked(p)
    assert task_generator.most_in_flight == most
    assert sorted(task_generator.validated) == [f"harbor-00000-00{index}" for index in range(4)]
    assert p.status()["task_generation"]["completed"] == 1
    assert p.status()["task_store"]["train"] == 4


@pytest.mark.unit
def test_a_generation_past_its_deadline_stops_the_checks_that_run(tmp_path: Path) -> None:
    task_generator = OverlapGenerator([generated(0, 0, 1, 2, 3)], delay=0.3)
    worker = DeferredWorker()
    p, _ = rounds(tmp_path, task_generator, worker=worker, validation_concurrency=2, generation_deadline_seconds=0.1)
    p.ready(BATCH_SIZE)
    (job,) = worker.waiting

    async def generation_then_wait() -> None:
        await p.record2sample.run(job)
        # A check left running would end within this wait.
        await asyncio.sleep(0.5)

    asyncio.run(generation_then_wait())
    assert task_generator.validated == [], "no check ran past the deadline"
    assert task_generator.in_flight == 0
    assert p.record2sample.task_store.generation(0).pending_indices == (0, 1, 2, 3)
    p.close()


@pytest.mark.unit
@pytest.mark.parametrize("generator_type", [ScriptedGenerator, OverlapGenerator])
def test_after_a_check_that_raises_no_further_check_starts(
    tmp_path: Path, generator_type: type[ScriptedGenerator]
) -> None:
    task_generator = generator_type([generated(0, 0, 1, 2)], failing="harbor-00000-000")
    p, _ = rounds(tmp_path, task_generator, rounds=1, generation_attempts=1)
    assert not looked(p)
    assert "the checks could not run" in p.status()["task_generation"]["last_error"]
    assert task_generator.validated == ["harbor-00000-000"]
    assert p.record2sample.task_store.generation(0).pending_indices == (0, 1, 2)


@pytest.mark.unit
@pytest.mark.parametrize("generator_type", [ScriptedGenerator, OverlapGenerator])
def test_one_check_at_a_time_runs_in_candidate_order_with_copies_apart(
    tmp_path: Path, generator_type: type[ScriptedGenerator]
) -> None:
    # The candidates are A, B, A, C; the first A is invalid, so its copy is checked again in its own turn.
    task_generator = generator_type([generated(0, 0, 1, 0, 3)], invalid={"harbor-00000-000": "no tests"})
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    looked(p)
    assert task_generator.validated == ["harbor-00000-000", "harbor-00000-001", "harbor-00000-000", "harbor-00000-003"]


@pytest.mark.unit
def test_a_check_that_raises_ends_the_attempt_when_the_checks_that_run_with_it_end(tmp_path: Path) -> None:
    task_generator = OverlapGenerator([generated(0, 0, 1, 2, 3)], failing="harbor-00000-000")
    p, _ = rounds(tmp_path, task_generator, rounds=1, validation_concurrency=2, generation_attempts=1)
    assert not looked(p), "a generation whose attempts ran out hands out none of its tasks"
    assert "the checks could not run" in p.status()["task_generation"]["last_error"]
    assert sorted(task_generator.validated) == ["harbor-00000-000", "harbor-00000-001"]
    assert p.record2sample.task_store.generation(0).pending_indices == (
        0,
        2,
        3,
    ), "the check that ran saved its outcome"
    assert task_generator.in_flight == 0


def test_a_generation_whose_task_result_failed_to_save_once_still_gets_its_feedback(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)])
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    _, raised = fail_first_result_saves(p.record2sample.task_store, OSError(28, "No space left on device"), times=1)
    looked(p)
    train_job(p)
    assert len(raised) == 1
    assert task_generator.result_generations == [0], "the delivery job saved the result again, then delivered"


def test_a_skipped_generation_is_finished_by_the_next_round(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)], failing="harbor-00000-001")
    p, _ = rounds(tmp_path, task_generator, rounds=3, generation_attempts=1)
    p.ready(BATCH_SIZE)
    p.ready(BATCH_SIZE)
    store = p.record2sample.task_store
    assert not store.generation(0).is_complete
    assert p.status()["task_store"]["train"] == 1 and p.status()["task_store"]["available"] == 0
    task_generator.failing = None
    for _ in range(3):
        p.ready(BATCH_SIZE)
    assert store.generation(0).is_complete and len(task_generator.requests) == 1
    assert p.status()["task_store"]["available"] == 2, "the same generation finished from its saved candidates"


def test_a_task_job_that_ran_across_a_restart_saves_its_rewards_when_it_ends(tmp_path: Path) -> None:
    first, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1)
    looked(first)
    first.acknowledge(first.build_job_data(BATCH_SIZE).data_id)
    first.close()
    task_generator = ScriptedGenerator()
    again, _ = rounds(tmp_path, task_generator, rounds=1)
    assert rollout_results(again.record2sample.task_store) == {}, "the running job's tasks wait for its end"
    rewards = {"harbor-00000-000": [1.0, 1.0], "harbor-00000-001": [0.0, 1.0]}
    again.job_ended(JobOutcome("job", "tinker", "finished", {"rollout_rewards": rewards}))
    saved = rollout_results(again.record2sample.task_store)
    assert {name: result.rollout_rewards for name, result in saved.items()} == {
        "harbor-00000-000": (1.0, 1.0),
        "harbor-00000-001": (0.0, 1.0),
    }


def test_the_end_of_the_next_job_gives_a_cancelled_jobs_tasks_a_failure(tmp_path: Path) -> None:
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1, buffer_size=1)
    looked(p)
    # A rollback cancels the first job, so its end never commits; the next job takes the other task.
    p.acknowledge(p.build_job_data(BATCH_SIZE).data_id)
    assert p.ready(BATCH_SIZE) and handed_out_names(p) == ["harbor-00000-001"]
    train_job(p)
    saved = rollout_results(p.record2sample.task_store)
    assert saved["harbor-00000-001"].rollout_rewards == (1.0, 0.0)
    assert saved["harbor-00000-000"].infrastructure_failure and unfinished(p) == 0


@pytest.mark.unit
def test_a_job_end_saves_the_results_of_its_own_tasks_and_leaves_the_tasks_of_the_next_job(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1, 2, 3)])
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    looked(p)
    assert submit_job(p) == ["harbor-00000-000", "harbor-00000-001"]
    # The trainer submits the next job before the samples service reads the first job's end.
    assert p.ready(BATCH_SIZE) and submit_job(p) == ["harbor-00000-002", "harbor-00000-003"]
    p.job_ended(finished_job("job-1", {"harbor-00000-000": (1.0, 0.0), "harbor-00000-001": ()}))
    store = p.record2sample.task_store
    assert rollout_results(store) == {
        "harbor-00000-000": TaskRolloutResult("harbor-00000-000", (1.0, 0.0)),
        "harbor-00000-001": TaskRolloutResult(
            "harbor-00000-001", error="no rollout of the task ran", infrastructure_failure=True
        ),
    }
    assert unfinished(p) == 2 and task_generator.result_generations == [], "the next job's tasks wait for its end"
    p.job_ended(finished_job("job-2", {"harbor-00000-002": (0.0, 1.0), "harbor-00000-003": (1.0, 1.0)}))
    assert rollout_results(store)["harbor-00000-002"].rollout_rewards == (0.0, 1.0) and unfinished(p) == 0
    assert task_generator.result_generations == [0]


def test_a_task_that_trained_before_its_result_was_saved_gets_it_when_the_restart_repeats_the_end(
    tmp_path: Path,
) -> None:
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1)
    # The first task's result is never saved, but both tasks train before the stop.
    fail_first_result_saves(p.record2sample.task_store, OSError(28, "No space left on device"))
    looked(p)
    train_job(p)
    p.close()
    task_generator = ScriptedGenerator()
    again, _ = rounds(tmp_path, task_generator, rounds=1)
    assert again.ready(BATCH_SIZE) is False and handed_out_names(again) == [], "a trained task does not run again"
    # The trainer starts with no running job, so it gives the stage the last job's end again.
    rewards = {"harbor-00000-000": [1.0, 0.0], "harbor-00000-001": [1.0, 0.0]}
    again.job_ended(JobOutcome("job", "tinker", "finished", {"rollout_rewards": rewards}))
    assert rollout_results(again.record2sample.task_store)["harbor-00000-000"].rollout_rewards == (1.0, 0.0)
    assert asyncio.run(again.record2sample.deliver_results()) == "" and task_generator.result_generations == [0]


def test_a_round_that_ran_out_of_attempts_is_retried_with_the_same_sessions(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1), generated(1, 5)], failing="harbor-00000-001")
    p, _ = rounds(tmp_path, task_generator, rounds=3, generation_attempts=1, **SOURCES)
    sessions(p, "a", "b", "c", "d")
    p.ready(BATCH_SIZE)
    p.ready(BATCH_SIZE)
    task_generator.failing = None
    for _ in range(3):
        looked(p)
    store = p.record2sample.task_store
    state = store.generation(0)
    assert state is not None and state.is_complete, "the next round finished the same generation"
    assert state.source_record_ids == ("rec-a", "rep-a", "rec-b", "rep-b")
    assert len(task_generator.requests) == 1


@pytest.mark.unit
@pytest.mark.parametrize("concurrency", [1, 2])
def test_an_identical_candidate_in_the_same_generation_is_rejected_as_a_duplicate(
    tmp_path: Path, concurrency: int
) -> None:
    task = generated(0, 0)
    task_generator = OverlapGenerator([task + task])
    p, _ = rounds(tmp_path, task_generator, rounds=1, validation_concurrency=concurrency)
    looked(p)
    state = p.record2sample.task_store.generation(0)
    assert state is not None and train_task_names(state) == ("harbor-00000-000",)
    assert state.candidates is not None and "is already published" in state.candidates[1].error
    assert task_generator.validated == ["harbor-00000-000"], "the copy is refused without a check"


def test_a_task_whose_submission_did_not_commit_is_handed_out_again_after_a_restart(tmp_path: Path) -> None:
    first, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1)
    assert looked(first) and handed_out_names(first) == ["harbor-00000-000", "harbor-00000-001"]
    # The process stops before the submission's commit, so no commit counts the tasks trained.
    TrainingPipeline.acknowledge(first, first.build_job_data(BATCH_SIZE).data_id)
    first.close()
    restarted, _ = rounds(tmp_path, ScriptedGenerator(), rounds=1)
    assert looked(restarted) and handed_out_names(restarted) == ["harbor-00000-000", "harbor-00000-001"]


def test_a_generation_outcome_that_is_incomplete_holds_no_task_and_names_its_error() -> None:
    with pytest.raises(ValueError, match="incomplete generation"):
        GenerationOutcome(receipt="generation-00000", generation=0, tasks=(), is_complete=False, error="")
    with pytest.raises(ValueError, match="non-negative"):
        GenerationJob(receipt="generation-x", generation=-1)


@pytest.mark.parametrize(
    ("undelivered", "error", "match"),
    [
        ((2, 1), "failed", "strictly increasing"),
        ((1, 1), "failed", "strictly increasing"),
        ((1,), "", "names its error"),
    ],
)
def test_an_outcome_holds_its_undelivered_generations_in_order_and_names_their_error(
    undelivered: tuple[int, ...], error: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        DeliveryOutcome(receipt=DELIVERY_RECEIPT, error=error, undelivered=undelivered)
    with pytest.raises(ValueError, match=match):
        GenerationOutcome(
            receipt="generation-00000", generation=0, tasks=(), is_complete=True, error=error, undelivered=undelivered
        )
    with pytest.raises(ValueError, match="receipt"):
        DeliveryOutcome(receipt="generation-00000", error="")


# ------------------------------------------------------------------------------------------- Designer replies

#: The sampling distribution of a served Designer call that kept its sample.
DISTRIBUTION = {"temperature": 0.6, "top_p": 1.0, "top_k": -1}


def designer_tasks(round_number: int, *indices: int) -> tuple[HarborTask, ...]:
    """Tasks of one round, each written by the Designer reply that the record ``designer-<round>-<index>`` holds."""
    return tuple(
        task_for(
            f"harbor-{round_number:05d}-{index:03d}",
            f"designer-{round_number}-{index}",
            9500 + 10 * round_number + index,
        )
        for index in indices
    )


def designer_call(
    record_id: str,
    *,
    artifact_id: str = "artifact-0",
    is_captured: bool = True,
    distribution: Mapping[str, object] = DISTRIBUTION,
) -> AgentRecord:
    """A served Designer call of ``artifact_id``, sampled from ``distribution``; ``is_captured`` keeps its sampled
    reply in ``response.training``."""
    response: dict[str, object] = {"choices": [{"message": {"role": "assistant", "content": "a task"}}]}
    if is_captured:
        response["training"] = {
            "tokens": [11, 12, 13, 14],
            "loss_mask": [1, 1],
            "rollout_log_probs": [-0.25, -0.5],
            "distribution": dict(distribution),
        }
    return AgentRecord.create(
        scenario="tasks",
        request_type=RequestType.INFERENCE,
        payload={"messages": [{"role": "user", "content": "write a task"}], "response": response},
        agent_record_id=record_id,
        created_at=1000.0,
        artifact_id=artifact_id,
    )


class DesignerGenerator(ScriptedGenerator):
    """A scripted generator that gives scripted advantages to the Designer replies of each generation."""

    def __init__(
        self,
        rounds: list[tuple[HarborTask, ...]],
        advantages: Mapping[int, Mapping[str, float]],
        *,
        failing_advantages: bool = False,
        **fields: Any,
    ) -> None:
        super().__init__(rounds, **fields)
        self.advantages = {generation: dict(values) for generation, values in advantages.items()}
        self.failing_advantages = failing_advantages

    def designer_advantages(self, generation: int) -> Mapping[str, float]:
        if self.failing_advantages:
            raise RuntimeError("the generation report is unreadable")
        return self.advantages.get(generation, {})


def carried(data: JobData) -> list[tuple[str, float]]:
    """The Designer record and the advantage of each reply that the job data carries, in order."""
    return [(item.trajectory.source_agent_record_ids[0], item.advantage) for item in data.delayed]


def stage_of(p: TrainingPipeline) -> GeneratedTaskSamples:
    stage = p.record2sample
    assert isinstance(stage, GeneratedTaskSamples)
    return stage


def test_a_round_waits_for_the_designer_replies_it_carries_and_its_first_job_trains_them(tmp_path: Path) -> None:
    advantages = {0: {"designer-0-0": 1.5, "designer-0-1": -1.5}, 1: {"designer-1-0": 0.0}}
    task_generator = DesignerGenerator([designer_tasks(0, 0, 1), designer_tasks(1, 0)], advantages)
    p, _ = rounds(tmp_path, task_generator, rounds=2, buffer_size=1, refill_tasks=2, designer_delay=1)
    for record_id in ("designer-0-0", "designer-0-1", "designer-1-0"):
        p.push(designer_call(record_id))
    stage = stage_of(p)
    looked(p)
    # The Designer's report on its reply ends the reply's record; the stage holds it until the delivery saves it.
    p.push(report("designer-report-0", "designer-0-0", None, 0.5, arm=None))
    assert "designer-report-0" in stage.releasable_record_ids()
    assert not {"designer-0-0", "designer-0-1", "designer-1-0"} & stage.releasable_record_ids()
    assert p.build_job_data(BATCH_SIZE).delayed == (), "round 0 carries no Designer reply"
    assert train_job(p) == ["harbor-00000-000"]
    looked(p)
    assert handed_out_names(p) == ["harbor-00000-001"]
    assert [stored.sample.metadata["task"]["name"] for stored in p.store.page(kind="task")] == [
        "harbor-00000-000",
        "harbor-00000-001",
    ], "round 1's task waits for designer/0, which needs the result of harbor-00000-001"
    assert p.build_job_data(BATCH_SIZE).delayed == ()
    train_job(p)
    looked(p)
    replies = designer_replies(stage.task_store, 0)
    assert replies is not None and replies.advantages == advantages[0]
    assert [item.trajectory.source_agent_record_ids for item in replies.samples] == [
        ("designer-0-0",),
        ("designer-0-1",),
    ]
    assert handed_out_names(p) == ["harbor-00001-000"], "designer/0 exists, so round 1's task trains"
    assert "designer-0-0" in stage.releasable_record_ids(), "the task store keeps its sample, so its report ends it"

    data = p.build_job_data(BATCH_SIZE)
    assert carried(data) == [("designer-0-0", 1.5), ("designer-0-1", -1.5)]
    reply = data.delayed[0].trajectory
    assert reply.metadata["reward"] == 1.5, "the reply's reward is the advantage that trains it"
    assert reply.training["tokens"] == [11, 12, 13, 14] and reply.training["distribution"] == DISTRIBUTION
    assert reply.artifact_id == "artifact-0"
    train_job(p)
    assert "designer-1-0" not in stage.releasable_record_ids(), "generation 1 is not delivered, so the stage holds it"
    assert stage.operational_metrics()["saved_designer_samples"] == 2


@pytest.mark.unit
def test_the_records_of_saved_replies_that_no_report_owns_end_once_their_generation_is_delivered(
    tmp_path: Path,
) -> None:
    advantages = {0: {"designer-0-0": 1.0, "designer-0-1": -1.0}}
    task_generator = DesignerGenerator([designer_tasks(0, 0, 1), designer_tasks(1, 0)], advantages)
    p, _ = rounds(tmp_path, task_generator, rounds=2, designer_delay=1)
    # No report owns the replies, as with SPADE's designer_report false; the second kept no sample.
    p.push(designer_call("designer-0-0"))
    p.push(designer_call("designer-0-1", is_captured=False))
    looked(p)
    stage = stage_of(p)
    replies = {"designer-0-0", "designer-0-1"}
    assert not replies & stage.releasable_record_ids(), "generation 0 is not delivered, so the stage holds them"
    assert train_job(p) == ["harbor-00000-000", "harbor-00000-001"]
    looked(p)
    assert stage.task_store is not None and designer_replies(stage.task_store, 0) is not None
    assert replies <= stage.releasable_record_ids(), "the task store keeps what trains of the replies"
    stage.release_records(frozenset(replies))
    assert not replies & stage.inferences.keys() and not replies & stage.releasable_record_ids()
    assert carried(p.build_job_data(BATCH_SIZE)) == [("designer-0-0", 1.0)]


def test_control_reads_the_carried_replies_from_the_task_store_without_the_records(tmp_path: Path) -> None:
    task_generator = DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 2.0}})
    p, _ = rounds(tmp_path, task_generator, rounds=2, designer_delay=1)
    p.push(designer_call("designer-0-0"))
    looked(p)
    train_job(p)
    looked(p)
    data = p.build_job_data(BATCH_SIZE)
    assert carried(data) == [("designer-0-0", 2.0)]
    # Control builds its own stages in another process: they read the scenario's store and no record.
    session, samples = scenario_session(tmp_path)
    context = PipelineContext(
        "tasks", task_storage=session.tasks, samples=samples.for_trainer(""), delayed_sample_limit=DELAYED_LIMIT
    )
    control = GeneratedTaskJobData.from_config(
        {"buffer_size": 1},
        context=context,
        record2sample=GeneratedTaskSamples(context, GeneratedTaskSettings(designer_delay=1)),
        environ={},
    )
    assert control.make_job_data(data.samples, "tasks:data:9").delayed == data.delayed


def test_a_round_that_published_no_train_task_passes_its_carry_to_the_next_round(tmp_path: Path) -> None:
    task_generator = DesignerGenerator(
        [designer_tasks(0, 0), designer_tasks(1, 0), designer_tasks(2, 0)],
        {0: {"designer-0-0": 2.0}},
        invalid={"harbor-00001-000": "oracle check refused: the oracle scored 0"},
    )
    p, _ = rounds(tmp_path, task_generator, rounds=3, designer_delay=1)
    p.push(designer_call("designer-0-0"))
    looked(p)
    assert train_job(p) == ["harbor-00000-000"]
    looked(p)
    data = p.build_job_data(BATCH_SIZE)
    assert [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00002-000"]
    assert carried(data) == [("designer-0-0", 2.0)]


def test_only_the_first_job_of_the_carrier_round_carries_the_replies(tmp_path: Path) -> None:
    task_generator = DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0, 1)], {0: {"designer-0-0": 1.0}})
    p, _ = rounds(tmp_path, task_generator, rounds=2, buffer_size=1, designer_delay=1)
    p.push(designer_call("designer-0-0"))
    looked(p)
    train_job(p)
    looked(p)
    assert carried(p.build_job_data(BATCH_SIZE)) == [("designer-0-0", 1.0)]
    assert train_job(p) == ["harbor-00001-000"]
    looked(p)
    data = p.build_job_data(BATCH_SIZE)
    assert [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00001-001"]
    assert data.delayed == (), "a committed job of round 1 carried them already"


def test_a_restart_before_the_carrying_commit_rebuilds_the_same_job_data(tmp_path: Path) -> None:
    advantages = {0: {"designer-0-0": 0.75}}
    records = [designer_call("designer-0-0")]
    first, _ = rounds(
        tmp_path, DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], advantages), designer_delay=1
    )
    first.push(records[0])
    looked(first)
    train_job(first)
    looked(first)
    data = first.build_job_data(BATCH_SIZE)
    assert carried(data) == [("designer-0-0", 0.75)]
    # The process stops before the submission's commit.
    TrainingPipeline.acknowledge(first, data.data_id)
    first.close()

    restarted, _ = rounds(tmp_path, DesignerGenerator([], advantages), designer_delay=1)
    # The trainer replays the retained records that no commit consumed before it selects the next job.
    restarted.push(records[0])
    looked(restarted)
    again = restarted.build_job_data(BATCH_SIZE)
    assert (again.samples, again.delayed) == (data.samples, data.delayed)
    assert {key: value for key, value in again.to_dict().items() if key != "data_id"} == {
        key: value for key, value in data.to_dict().items() if key != "data_id"
    }


def test_a_restart_before_the_delivery_holds_the_designer_records_for_it(tmp_path: Path) -> None:
    advantages = {0: {"designer-0-0": 0.75}}
    record = designer_call("designer-0-0")
    first, _ = rounds(
        tmp_path, DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], advantages), designer_delay=1
    )
    first.push(record)
    looked(first)
    first.push(report("designer-report-0", "designer-0-0", None, 0.5, arm=None))
    assert "designer-0-0" not in stage_of(first).releasable_record_ids(), "generation 0 is not delivered"
    # The job ends, and the process stops before the next look submits the delivery.
    train_job(first)
    assert designer_replies(stage_of(first).task_store, 0) is None
    first.close()

    restarted, _ = rounds(tmp_path, DesignerGenerator([designer_tasks(1, 0)], advantages), designer_delay=1)
    restarted.push(record)
    looked(restarted)
    replies = designer_replies(stage_of(restarted).task_store, 0)
    assert replies is not None and [item.advantage for item in replies.samples] == [0.75]
    assert carried(restarted.build_job_data(BATCH_SIZE)) == [("designer-0-0", 0.75)]


def test_a_failed_carrying_job_loses_its_replies_and_records_its_tasks_failures(tmp_path: Path) -> None:
    task_generator = DesignerGenerator(
        [designer_tasks(0, 0), designer_tasks(1, 0), designer_tasks(2, 0)],
        {0: {"designer-0-0": 1.0}, 1: {"designer-1-0": -1.0}},
    )
    p, _ = rounds(tmp_path, task_generator, rounds=3, designer_delay=1)
    for record_id in ("designer-0-0", "designer-1-0"):
        p.push(designer_call(record_id))
    looked(p)
    train_job(p)
    looked(p)
    assert carried(p.build_job_data(BATCH_SIZE)) == [("designer-0-0", 1.0)]
    assert train_job(p, error="the sandbox provider is down") == ["harbor-00001-000"]
    # The next look submits the delivery that the job's end asked for.
    looked(p)
    assert task_generator.results[1] == (
        FailedTask(task_generator.results[1][0].task, "the sandbox provider is down", True),
    )
    assert "designer-0-0" not in stage_of(p).held_designer_record_ids(), "the task store keeps its sample"
    data = p.build_job_data(BATCH_SIZE)
    assert [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00002-000"]
    assert carried(data) == [("designer-1-0", -1.0)], "generation 0's replies are not carried again"


def test_a_designer_record_without_its_sample_is_skipped_and_counted(tmp_path: Path) -> None:
    advantages = {0: {"designer-0-0": 1.0, "designer-0-9": 2.0}}
    p, _ = rounds(
        tmp_path, DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], advantages), designer_delay=1
    )
    # The served call kept no sample, and the stage never read the record of designer-0-9.
    p.push(designer_call("designer-0-0", is_captured=False))
    looked(p)
    train_job(p)
    looked(p)
    data = p.build_job_data(BATCH_SIZE)
    assert [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00001-000"]
    assert data.delayed == ()
    metrics = stage_of(p).operational_metrics()
    assert (metrics["saved_designer_samples"], metrics["uncaptured_designer_records"]) == (0, 1)
    assert metrics["missing_designer_records"] == 1


def test_the_job_data_holds_only_the_replies_that_the_training_component_trains(tmp_path: Path) -> None:
    advantages = {0: {f"designer-0-{index}": float(index) for index in range(3)}}
    task_generator = DesignerGenerator([designer_tasks(0, 0, 1, 2), designer_tasks(1, 0)], advantages)
    p, _ = rounds(tmp_path, task_generator, rounds=2, buffer_size=3, designer_delay=1)
    p.push(designer_call("designer-0-0", distribution={"temperature": 1.0, "top_p": 1.0, "top_k": -1}))
    for record_id in ("designer-0-1", "designer-0-2"):
        p.push(designer_call(record_id))
    looked(p)
    train_job(p)
    looked(p)
    stage = p.sample2job
    assert isinstance(stage, GeneratedTaskJobData)
    stage.delayed_sample_limit = DelayedSampleLimit(1, SamplingDistribution(0.6, 1.0, -1))
    # The first reply came from another distribution; of the others, the limit takes the first.
    assert carried(p.build_job_data(BATCH_SIZE)) == [("designer-0-1", 1.0)]


def test_the_pipeline_leaves_out_a_carried_reply_whose_data_is_stale(tmp_path: Path) -> None:
    p, _ = rounds(
        tmp_path,
        DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 1.0}}),
        designer_delay=1,
        max_artifact_lag=1,
    )
    p.push(designer_call("designer-0-0", artifact_id="artifact-0"))
    looked(p)
    train_job(p)
    looked(p)
    data = p.build_job_data(BATCH_SIZE, ServedArtifacts(("artifact-0", "artifact-1")))
    assert carried(data) == [("designer-0-0", 1.0)], "one artifact behind, within max_artifact_lag"
    p.release_job_data(data.data_id)
    data = p.build_job_data(BATCH_SIZE, ServedArtifacts(("artifact-0", "artifact-1", "artifact-2")))
    assert data.delayed == () and [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00001-000"]
    # The samples service never marks a task stale, whatever the lag.
    assert not stage_of(p).goes_stale


def test_a_training_request_carries_the_replies_of_its_round_and_leaves_out_the_stale_ones(tmp_path: Path) -> None:
    p, _ = rounds(
        tmp_path,
        DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 1.0}}),
        designer_delay=1,
        training_mode="manual",
    )
    # The replies of a job depend on every task of the job, so the stage builds the data of a request at once.
    assert not p.sample2job.builds_job_data_in_batches

    def request(task_name: str) -> TrainingRequest:
        payload = {
            "text": "train it",
            "session": "s-1",
            "artifact_id": "r-1",
            "samples": [stage_item_id("tasks", f"generated-tasks/{task_name}")],
        }
        return TrainingRequest.from_json(payload, request_id=f"train-{task_name}")

    p.push(designer_call("designer-0-0", artifact_id="artifact-0"))
    looked(p)
    p.queue_requests([request("harbor-00000-000")])
    assert train_job(p) == ["harbor-00000-000"]
    looked(p)
    p.queue_requests([request("harbor-00001-000")])
    data = p.build_job_data(BATCH_SIZE, ServedArtifacts(("artifact-0",)))
    assert p.pending_directory is None and data.request is not None
    assert carried(data) == [("designer-0-0", 1.0)]
    p.release_job_data(data.data_id)
    # A rebuild judges the reply again: one artifact behind is more than max_artifact_lag 0.
    data = p.build_job_data(BATCH_SIZE, ServedArtifacts(("artifact-0", "artifact-1")))
    assert data.delayed == () and [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00001-000"]


class InlineDesignerSamples(GeneratedTaskSamples):
    """The generated-task stage that a scenario of a dispatcher builds from its config, with a scripted Designer and
    an inline round worker: round 0 writes ``harbor-00000-000`` with the reply ``designer-0-0`` (advantage 1.0), and
    round 1 writes ``harbor-00001-000``."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        worker = InlineWorker()
        stage = cls(
            context,
            cls.settings_type.parse(config, plugin_class=cls),
            task_generator=DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 1.0}}),
            worker=worker,
        )
        worker.generation = stage
        return stage


class CheckedComponent(StubTrainingComponent):
    """A component whose task jobs train up to ``DELAYED_LIMIT`` delayed samples, and that keeps the data of each
    job that the training service asks it to check. It saves no checkpoint, so each job fails at once."""

    def __init__(self) -> None:
        super().__init__()
        self.checked: list[JobData] = []

    def delayed_sample_limit(self, parameters: Mapping[str, object]) -> DelayedSampleLimit | None:
        return DELAYED_LIMIT

    def check_job(self, job: TrainingJob) -> None:
        self.checked.append(job.read_data())


def checked_data(component: CheckedComponent, count: int) -> JobData:
    """The data of the ``count``-th job that ``component`` checked, once the training service asked."""
    wait_until(
        lambda: len(component.checked) >= count,
        interval_seconds=0.02,
        message=f"the training service did not check {count} jobs",
    )
    return component.checked[count - 1]


def imported_artifact(dispatcher: Dispatcher, tmp_path: Path, name: str) -> str:
    """Import full weights named ``name`` into scenario ``tasks``; the artifact's ID. Nothing serves it yet."""
    weights = tmp_path / "weights" / name
    weights.mkdir(parents=True)
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(name.encode())
    stored = tmp_path / "imports" / name
    stored.mkdir(parents=True)
    source = DirectorySource(weights, source_version="", link=False)
    imported = dispatcher.import_artifact(
        "tasks", source, None, source={"uri": weights.as_uri(), "version": ""}, directory=stored
    )
    return imported.artifact_id


@pytest.mark.unit
@pytest.mark.parametrize(("max_artifact_lag", "carried_replies"), [(0, []), (2, [("designer-0-0", 1.0)])])
def test_control_leaves_a_carried_reply_out_of_the_job_when_two_artifacts_served_after_the_one_that_drew_it(
    tmp_path: Path, max_artifact_lag: int, carried_replies: list[tuple[str, float]]
) -> None:
    """Scenario.prepare_job judges the carried replies against what the scenario serves when it builds the job."""
    stages = {
        "record2sample": {
            "module": f"{MODULE}:InlineDesignerSamples",
            "config": {
                "rounds": 2,
                "description": DESCRIPTION,
                "generator_url": "http://127.0.0.1:9",
                "designer_delay": 1,
                "max_artifact_lag": max_artifact_lag,
            },
        },
        "sample2job": {"module": "reef.recipe.generated_tasks:GeneratedTaskJobData", "config": {"buffer_size": 2}},
    }
    component = CheckedComponent()
    storage = data_storage(tmp_path / "records")
    dispatcher = Dispatcher(
        generated_pipeline_recipe({}, stages),
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(
            runtime=StubInferenceRuntime(),
            training_component=component,
            training_facts=StubFacts(component),
            data_store=storage.data,
        ),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        record_storage=storage.inner,
        hold_local_cycles=True,
        coordination=memory_coordination(),
        components=frozenset(SERVICE_NAMES) - {"samples"},
    )
    try:
        scenario = dispatcher.get_or_create_scenario("tasks")
        assert scenario is not None
        wait_for_serving(dispatcher, "tasks")
        drew_reply = scenario.serving_artifact_id()
        scenario.records.append_result(designer_call("designer-0-0", artifact_id=drew_reply))
        for _ in range(3):
            make_samples(scenario)
        # Round 0's job ends, and its generation's delivery saves the reply for round 1's first job.
        drive_job(scenario)
        for _ in range(3):
            make_samples(scenario)
        stage = scenario.trainer.pipeline.record2sample
        assert isinstance(stage, InlineDesignerSamples) and stage.task_store is not None
        assert designer_replies(stage.task_store, 0) is not None
        for name in ("B", "C"):
            dispatcher.activate("tasks", imported_artifact(dispatcher, tmp_path, name))
        assert scenario.served_artifacts().artifact_ids[0] == drew_reply
        assert len(scenario.served_artifacts().artifact_ids) == 3
        make_samples(scenario)

        assert scenario.prepare_job(None) is None, "the first submission waits for the training service's check"
        data = checked_data(component, 2)
        assert [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00001-000"]
        assert carried(data) == carried_replies
    finally:
        dispatcher.close()


def test_with_a_training_pool_only_the_first_job_of_the_carrier_round_carries_its_replies(tmp_path: Path) -> None:
    task_generator = DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 2.0}})
    p, _ = rounds(tmp_path, task_generator, rounds=2, designer_delay=1, pool_capacity=4, review_interval=0)
    p.push(designer_call("designer-0-0"))
    jobs = []
    for number in range(4):
        looked(p)
        data = p.build_job_data(BATCH_SIZE)
        uses = [(item.metadata["task"]["name"], item.metadata["task"].get("use_index", 0)) for item in data.samples]
        jobs.append((uses, carried(data)))
        p.acknowledge(data.data_id)
        p.job_ended(finished_job(f"job-{number}", {name: (1.0, 0.0) for name, _ in uses}))
    assert jobs[:2] == [
        ([("harbor-00000-000", 0)], []),
        ([("harbor-00000-000", 1), ("harbor-00001-000", 0)], [("designer-0-0", 2.0)]),
    ]
    # Each later use of a task of round 1 names the round too, and the round has trained: it carries nothing again.
    assert [reply for _, replies in jobs[2:] for reply in replies] == []
    assert ("harbor-00001-000", 1) in jobs[2][0]


def test_a_delivery_that_fails_lets_the_round_train_without_the_replies(tmp_path: Path) -> None:
    task_generator = DesignerGenerator(
        [designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 1.0}}, failing_results=True
    )
    p, _ = rounds(tmp_path, task_generator, rounds=2, designer_delay=1)
    p.push(designer_call("designer-0-0"))
    looked(p)
    train_job(p)
    looked(p)
    assert handed_out_names(p) == ["harbor-00001-000"], "no round waits for a delivery that failed"
    assert p.build_job_data(BATCH_SIZE).delayed == ()
    assert designer_replies(stage_of(p).task_store, 0) is None


def test_a_generator_that_gives_no_advantages_trains_no_reply_of_the_generation(tmp_path: Path) -> None:
    task_generator = DesignerGenerator(
        [designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 1.0}}, failing_advantages=True
    )
    p, _ = rounds(tmp_path, task_generator, rounds=2, designer_delay=1)
    p.push(designer_call("designer-0-0"))
    looked(p)
    train_job(p)
    looked(p)
    store = stage_of(p).task_store
    assert designer_replies(store, 0) == DesignerReplies({}) and 0 in delivered_generations(store)
    assert p.build_job_data(BATCH_SIZE).delayed == ()


def test_a_designer_reply_store_that_fails_leaves_the_generation_for_a_later_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_generator = DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 1.0}})
    p, _ = rounds(tmp_path, task_generator, rounds=2, designer_delay=1)
    p.push(designer_call("designer-0-0"))
    looked(p)

    def unsaved(*args: object) -> None:
        raise OSError("the task store is read-only")

    monkeypatch.setattr(generation_module, "save_designer_replies", unsaved)
    train_job(p)
    looked(p)
    store = stage_of(p).task_store
    # The generator took the results, but the replies were not saved: the generation waits for a later delivery.
    assert designer_replies(store, 0) is None and 0 not in delivered_generations(store)
    assert stage_of(p).status()["task_generation"]["last_error"] == "the task store is read-only"


def test_without_a_designer_delay_no_round_waits_and_no_job_carries_a_reply(tmp_path: Path) -> None:
    task_generator = DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], {0: {"designer-0-0": 1.0}})
    p, _ = rounds(tmp_path, task_generator, rounds=2)
    p.push(designer_call("designer-0-0"))
    looked(p)
    train_job(p)
    looked(p)
    assert p.build_job_data(BATCH_SIZE).delayed == ()
    store = stage_of(p).task_store
    assert designer_replies(store, 0) is None and 0 in delivered_generations(store)
    assert "saved_designer_samples" not in stage_of(p).operational_metrics()


def test_the_sample_to_job_stage_takes_the_delay_and_refuses_it_without_a_limit() -> None:
    context = PipelineContext("tasks")
    stage = GeneratedTaskSamples(context, GeneratedTaskSettings())
    built = GeneratedTaskJobData.from_config({}, context=context, record2sample=stage, environ={})
    assert built.designer_delay == 0 and built.task_store is None and built.builds_job_data_in_batches
    with pytest.raises(PluginConfigError, match="whose task jobs train delayed samples"):
        GeneratedTaskJobData(context, designer_delay=1)
    with pytest.raises(PluginConfigError, match="task storage and the samples"):
        GeneratedTaskJobData(PipelineContext("tasks", delayed_sample_limit=DELAYED_LIMIT), designer_delay=1)
    with pytest.raises(ValueError, match="designer_delay must be a non-negative integer"):
        GeneratedTaskSettings(designer_delay=-1)


def test_the_last_generations_replies_wait_in_the_task_store_for_a_run_that_continues(tmp_path: Path) -> None:
    advantages = {0: {"designer-0-0": 1.0}, 1: {"designer-1-0": -1.0}}
    task_generator = DesignerGenerator([designer_tasks(0, 0), designer_tasks(1, 0)], advantages)
    p, _ = rounds(tmp_path, task_generator, rounds=2, designer_delay=1)
    for record_id in ("designer-0-0", "designer-1-0"):
        p.push(designer_call(record_id))
    looked(p)
    assert train_job(p) == ["harbor-00000-000"]
    looked(p)
    assert train_job(p) == ["harbor-00001-000"]
    p.push(report("designer-report-0", "designer-0-0", None, 0.5, arm=None))
    p.push(report("designer-report-1", "designer-1-0", None, 0.5, arm=None))
    for _ in range(5):
        looked(p)
    stage = stage_of(p)
    assert stage.rounds_stopped and stage.held_designer_record_ids() == frozenset()
    # Generation 1 has no carrier round. Its reply waits in the task store, so its record ends.
    assert {"designer-0-0", "designer-1-0"} <= stage.releasable_record_ids()
    p.close()

    continued, _ = rounds(tmp_path, DesignerGenerator([designer_tasks(2, 0)], advantages), rounds=3, designer_delay=1)
    looked(continued)
    data = continued.build_job_data(BATCH_SIZE)
    assert [sample.metadata["task"]["name"] for sample in data.samples] == ["harbor-00002-000"]
    assert carried(data) == [("designer-1-0", -1.0)], "the continued run carries the reply without its record"
