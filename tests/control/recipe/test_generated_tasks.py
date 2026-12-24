"""The generated-task recipe: rounds of generated tasks saved, stored as samples, trained as task jobs, and sent back."""

from __future__ import annotations

import asyncio
import dataclasses
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy.exc
from tests.control.recipe.support import (
    DESCRIPTION,
    FailingTaskReads,
    InlineGenerations,
    ScriptedGenerator,
    finished_job,
    generated,
    generation_runner,
    handed_out_names,
    job_data_stage,
    rounds,
    scenario_session,
    stage_settings,
    submit_job,
    task_stage,
    train_job,
)
from tests.support.conversations import conversation
from tests.support.recipe_files import GENERATED_TASKS_MOUNT, flat_config, generated_task_recipe
from tests.support.runtime_stubs import STUB_ROOT, StubTrainingComponent
from tests.support.task_service_stubs import StandInGenerator, task_for

from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
from reef.control.scenario.live_objects import LiveObjects, check_recipe_objects
from reef.control.trainers.job_loop import JobLoop
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import Trainer
from reef.core.plugins import PluginConfigError
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import HarborTask, read_harbor_task, write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.core.values import deep_merge
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import SampleResult, TaskSample
from reef.protocol.samples.generator import TaskGenerationRequest
from reef.protocol.training.job_data import JobOutcome
from reef.samples.base import NoSamples, NoStage, Samples, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    DeliveryJob,
    GenerationJob,
    GenerationOutcome,
    failed_attempt_errors,
)
from reef.samples.generated_tasks.generator import (
    FailedTask,
    GeneratedTaskResult,
    HeldOutTask,
    RejectedTask,
    RolledOutTask,
    TaskValidationResult,
)
from reef.samples.generated_tasks.results import TaskRolloutResult, delivered_generations, rollout_results
from reef.samples.generated_tasks.samples import GeneratedTaskSamples
from reef.samples.generated_tasks.settings import StoredGeneratorState
from reef.samples.generated_tasks.training import train_task_names
from reef.samples.sets import RecordSet
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import GenerationState, TaskStorage
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.record_items import ItemRecordStore, used_records_named
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import consumed_sample_id, stage_item_id
from reef.storage.scenario.store import ScenarioStore
from reef.train.component import TrainingComponent
from reef.train.jobs.generated_tasks import GeneratedTaskJobData

MODULE = "tests.control.recipe.test_generated_tasks"
#: The module of the scripted generator that a pipeline section names.
SUPPORT_MODULE = "tests.control.recipe.support"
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
        samples=GeneratedTaskSamples(context, sample_settings),
        jobs=job_data_stage(batch_settings, context),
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
    assert set(rollout_results(task_stage(p).task_store)) == {"harbor-00000-001"}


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


class DeferredGenerations(InlineGenerations):
    """Takes a job the moment it is submitted and runs it on ``finish``; the outcome lands on the next poll."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting: list[GenerationJob | DeliveryJob] = []

    def submit(self, job: GenerationJob | DeliveryJob) -> bool:
        self.submitted.append(job)
        self.waiting.append(job)
        return True

    def finish(self) -> None:
        """Run every job taken so far, on this thread; the next poll hands their outcomes back."""
        if self.runner is None:
            raise RuntimeError("no generation bound")
        jobs, self.waiting = self.waiting, []
        for job in jobs:
            self.outcomes.append(asyncio.run(self.runner.run(job)))


def advance_stage(p: TrainingPipeline, now: float) -> None:
    """Advance the stage of ``p`` to the monotonic time ``now`` as control drives it: the stage first takes how the
    jobs before ended, then control runs the jobs that the stage submits (``TrainingPipeline.task_generations``)."""
    stage = task_stage(p)
    generations = p.task_generations()
    stage.generations_ended(tuple(generations.poll()))
    stage.advance(now)
    for job in stage.take_generation_jobs():
        generations.submit(job)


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
    stage = task_stage(p)
    if not stage.started:
        stage.start()
    return len(stage.unfinished)


def generation_numbers(worker: InlineGenerations | DeferredGenerations) -> list[int]:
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
    store = task_stage(p).task_store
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
    assert 0 in delivered_generations(task_stage(pipeline).task_store), "no train task waits to run"
    assert task_stage(pipeline).task_store.generation(0).is_complete
    pipeline.close()


@pytest.mark.unit
def test_a_check_that_cannot_run_is_retried_from_the_saved_candidates_then_skipped(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)], failing="harbor-00000-001")
    pipeline, _ = rounds(tmp_path, task_generator, rounds=1, generation_attempts=2)
    assert not looked(pipeline), "a generation whose attempts ran out hands out none of its tasks"
    assert len(task_generator.requests) == 1, "a retry continues from the saved candidates"
    assert task_generator.validated == ["harbor-00000-000", "harbor-00000-001", "harbor-00000-001"]
    assert task_stage(pipeline).task_store.generation(0).pending_indices == (1,)
    assert "the checks could not run" in pipeline.status()["task_generation"]["last_error"]
    task_generator.failing = None
    outcome = asyncio.run(generation_runner(pipeline).run(GenerationJob(receipt="generation-00000", generation=0)))
    assert isinstance(outcome, GenerationOutcome) and len(outcome.tasks) == 2
    assert len(task_generator.requests) == 1
    assert task_stage(pipeline).task_store.generation(0).is_complete
    pipeline.close()


@pytest.mark.unit
def test_a_generation_past_its_deadline_is_skipped(tmp_path: Path) -> None:
    task_generator = SlowGenerator([generated(0, 0)])
    pipeline, _ = rounds(tmp_path, task_generator, generation_deadline_seconds=0.05)
    assert not looked(pipeline)
    assert task_stage(pipeline).task_store.generation(0).candidates is None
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
    store = pipeline.task_runner().task_store
    # The stage reads its store before the earlier generation below is written, as a running stage would.
    assert task_stage(pipeline).start()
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
    worker = DeferredGenerations()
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
    assert 0 not in delivered_generations(task_stage(p).task_store)
    task_generator.failing_results = False
    assert asyncio.run(generation_runner(p).deliver_results()) == ""
    assert task_generator.result_generations == [0, 0], "the second delivery reached it"
    assert 0 in delivered_generations(task_stage(p).task_store)
    assert asyncio.run(generation_runner(p).deliver_results()) == "" and len(task_generator.results) == 2


def test_a_job_that_control_cannot_run_fails_its_round_which_does_not_count(tmp_path: Path) -> None:
    worker = InlineGenerations()
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0)]), worker=worker, rounds=2)
    worker.close()
    assert not looked(p)
    assert set(generation_numbers(worker)) == {0}, "each round tries generation 0 again"
    status = p.status()["task_generation"]
    assert status["completed"] == 0 and "generation-00000 did not finish" in status["last_error"]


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
    worker = DeferredGenerations()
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
    store = task_stage(p).task_store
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
    worker = DeferredGenerations()
    restarted, _ = rounds(tmp_path, task_generator, worker=worker, rounds=1)
    # The stage asks for nothing before control gives it its queue, after the start.
    assert worker.submitted == []
    restarted.ready(BATCH_SIZE)
    assert [job.receipt for job in worker.submitted] == ["delivery"], "no round is due, yet the results go out"
    worker.finish()
    restarted.ready(BATCH_SIZE)
    assert task_generator.result_generations == [0]
    assert 0 in delivered_generations(task_stage(restarted).task_store)


def test_a_generation_whose_results_fail_does_not_hold_back_later_ones(tmp_path: Path) -> None:
    task_generator = FirstResultsFail([generated(0, 0, 1), generated(1, 0, 1)])
    p, _ = rounds(tmp_path, task_generator, rounds=2)
    looked(p)
    train_job(p)
    looked(p)
    train_job(p)
    store = task_stage(p).task_store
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
    assert task_stage(p).rounds_stopped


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
    store = task_stage(p).task_store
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
        GeneratedTaskJobData.from_config({}, context=context, samples=NoSamples(), environ={})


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
    store = task_stage(p).task_store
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
    stage = task_stage(p)
    stage.advance(1000.0)
    stage.advance(1059.0)
    # One session waits, fewer than the share: no round starts before the interval.
    assert task_generator.requests == []
    stage.advance(1060.0)
    looked(p)
    # The collection round takes the session that waits.
    assert [source_ids(request) for request in task_generator.requests] == [["rec-a", "rep-a"]]


def test_a_source_sessions_records_stay_until_the_round_that_uses_it_finishes(tmp_path: Path) -> None:
    worker = DeferredGenerations()
    p, _ = rounds(tmp_path, ScriptedGenerator(), worker=worker, **SOURCES)
    sessions(p, "a")
    sessions(p, "untagged", tags={})
    assert {
        "rec-untagged",
        "rep-untagged",
    } <= task_stage(p).releasable_record_ids(), "an untagged session is released"
    assert not {"rec-a", "rep-a"} & task_stage(p).releasable_record_ids()
    assert p.classic_recipe.skipped == {"rec-untagged", "rep-untagged"}
    assert p.operational_metrics()["waiting_source_sessions"] == 1
    p.ready(BATCH_SIZE)
    assert [record.agent_record_id for record in worker.submitted[0].source_records] == ["rec-a", "rep-a"]
    assert not {"rec-a", "rep-a"} & task_stage(p).releasable_record_ids(), "the round runs"
    assert not {"rec-a", "rep-a"} & p.classic_recipe.skipped
    worker.finish()
    p.ready(BATCH_SIZE)
    assert {"rec-a", "rep-a"} <= task_stage(p).releasable_record_ids()
    assert {"rec-a", "rep-a"} <= p.classic_recipe.skipped, "the next commit names them"


def test_without_a_share_of_sessions_the_rounds_read_only_the_description(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator()
    p, _ = rounds(tmp_path, task_generator, rounds=1, source_tag="source=session")
    sessions(p, "a")
    assert {"rec-a", "rep-a"} <= task_stage(p).releasable_record_ids()
    looked(p)
    assert task_generator.requests == [TaskGenerationRequest((), DESCRIPTION)]


def test_no_session_waits_once_the_rounds_are_over(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator()
    p, _ = rounds(tmp_path, task_generator, rounds=1, **SOURCES)
    sessions(p, "a", "b", "left")
    assert not p.classic_recipe.skipped, "the sessions wait for a round"
    for _ in range(3):
        looked(p)
    assert {"rec-left", "rep-left"} <= p.classic_recipe.skipped, "no second round takes the third session"
    sessions(p, "late")
    assert {"rec-late", "rep-late"} <= task_stage(p).releasable_record_ids()
    assert {"rec-late", "rep-late"} <= p.classic_recipe.skipped
    assert len(task_generator.requests) == 1


def test_replayed_sessions_of_a_complete_generation_are_not_used_again_and_do_not_use_up_a_round(
    tmp_path: Path,
) -> None:
    config: dict[str, Any] = {"rounds": 2, "source_tag": "source=session", "source_records_per_round": 1}
    worker = DeferredGenerations()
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


def test_rounds_need_a_description_the_generator_and_task_storage(tmp_path: Path) -> None:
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
    # The samples service builds the class with the task storage alone; only the stage needs the samples.
    context = PipelineContext("tasks", task_reads=task_storage(tmp_path))
    sample_settings, _ = stage_settings({"rounds": 1, "description": "x", "generator_url": "http://g:8910"})
    samples = GeneratedTaskSamples(context, sample_settings, task_generator=ScriptedGenerator())
    with pytest.raises(ValueError, match="samples of a scenario session"):
        samples.make_stage(context)


# ---------------------------------------------------------------------------- replay from the trainer's records


def source_calls(
    name: str, call_count: int, *, filler: str = "", tags: Mapping[str, str] | None = None
) -> list[AgentRecord]:
    """The ``call_count`` calls of the conversation ``name``, each resending the calls before it, as an agent's calls
    do. Each call carries ``tags``, the tag of a source session by default; ``filler`` makes each message longer."""
    metadata = {"tags": dict({"source": "session"} if tags is None else tags)}
    calls = (
        conversation(f"{name}-{turns}", turns, scenario="tasks", filler=f" {name}{filler}")
        for turns in range(1, call_count + 1)
    )
    return [dataclasses.replace(call, payload={**call.payload, "metadata": metadata}) for call in calls]


def source_report(name: str, calls: Sequence[AgentRecord]) -> AgentRecord:
    """The report of the session ``name`` on the last of its ``calls``, which ends its one trajectory."""
    return report(f"rep-{name}", calls[-1].agent_record_id, None, 0.5, arm=None)


def replaying_trainer(
    tmp_path: Path,
    task_generator: ScriptedGenerator,
    worker: InlineGenerations,
    *,
    records: RecordStore | None = None,
    **config: object,
) -> tuple[Trainer, ScenarioStore]:
    """A trainer of scenario ``tasks`` that reads the records of the scenario session under ``tmp_path``, or
    ``records``, as the samples service runs it, with the generated-task stage of ``config``; ``worker`` runs the
    rounds. A second call with the same ``tmp_path`` is a restart."""
    scenario_store, samples = scenario_session(tmp_path)
    stores = PipelineStores(scenario_store.tasks, samples.for_trainer(""))
    sample_settings, batch_settings = stage_settings(
        {"buffer_size": 2, "rounds": 3, "description": DESCRIPTION, "generation_retry_seconds": 0, **config}
    )

    def stages(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        generation = GeneratedTaskSamples(
            context,
            sample_settings,
            task_generator=task_generator,
            generator_client=StandInGenerator(tmp_path / "tasks"),
        )
        pipeline = TrainingPipeline(
            context, samples=generation, jobs=job_data_stage(batch_settings, context), stores=stores
        )
        pipeline.use_generations(worker)
        worker.runner = generation_runner(pipeline)
        return pipeline

    trainer = Trainer.build(
        "tasks",
        scenario_store.records if records is None else records,
        pipeline_factory=stages,
        job_loop=JobLoop(StubTrainingComponent(), scenario="tasks"),
        root=STUB_ROOT,
        task_storage=stores.task_storage,
        samples=stores.samples,
    )
    return trainer, scenario_store


def replayed_records(scenario_store: ScenarioStore, record_ids: Sequence[str]) -> tuple[AgentRecord, ...]:
    """The records ``record_ids`` as a replay of the scenario's records reads them."""
    by_id = {record.agent_record_id: record for record in scenario_store.records.replay("tasks")}
    return tuple(by_id[record_id] for record_id in record_ids)


def test_sessions_that_wait_keep_their_call_ids_and_a_restart_resumes_the_same_round(tmp_path: Path) -> None:
    config: dict[str, Any] = {"generation_attempts": 1, **SOURCES}
    worker = DeferredGenerations()
    trainer, scenario_store = replaying_trainer(tmp_path, FailingGenerator(), worker, **config)
    session_calls = {"a": source_calls("a", 3), "b": source_calls("b", 2), "c": source_calls("c", 2)}
    session_calls["untagged"] = source_calls("untagged", 2, tags={"source": "other"})
    reports = {name: source_report(name, calls) for name, calls in session_calls.items()}
    for name in ("a", "b", "untagged"):
        scenario_store.records.append_many([*session_calls[name], reports[name]])
    # The report of session c comes later.
    scenario_store.records.append_many(session_calls["c"])
    trainer.data.produce_samples()
    stage = task_stage(trainer.pipeline)
    assert set(stage.inferences) == {call.agent_record_id for calls in session_calls.values() for call in calls}
    assert not any(call.payload for call in stage.inferences.values()), "the stage keeps no body of a stored call"
    # The first round reads the calls of its two sessions again, as a replay reads them.
    (first,) = worker.waiting
    a_and_b = [*(call.agent_record_id for call in session_calls["a"]), "rep-a"]
    a_and_b += [*(call.agent_record_id for call in session_calls["b"]), "rep-b"]
    assert isinstance(first, GenerationJob) and first.source_records == replayed_records(scenario_store, a_and_b)

    # The late report makes its session wait; a retry of a stored report adds no record.
    scenario_store.records.append(reports["c"])
    assert not scenario_store.records.append_result(reports["a"]).inserted
    assert trainer.data.produce_samples().records_read == 1
    assert [source.report.agent_record_id for source in stage.waiting_sources] == ["rep-c"]

    # The generation fails, so the next round takes the same sessions and reads their calls again.
    worker.finish()
    trainer.data.produce_samples()
    (retried,) = worker.waiting
    assert isinstance(retried, GenerationJob) and retried.source_records == first.source_records
    assert generation_numbers(worker) == [0, 0]
    trainer.close()

    # A restart replays the records: the sessions wait again, and the first round resumes generation 0.
    restarted_worker = DeferredGenerations()
    restarted, _ = replaying_trainer(tmp_path, ScriptedGenerator(), restarted_worker, **config)
    restarted.data.produce_samples()
    restarted_stage = task_stage(restarted.pipeline)
    (resumed,) = restarted_worker.waiting
    assert isinstance(resumed, GenerationJob)
    assert (resumed.generation, resumed.source_records) == (0, first.source_records)
    assert [source.report.agent_record_id for source in restarted_stage.waiting_sources] == ["rep-c"]
    assert not any(call.payload for call in restarted_stage.inferences.values())

    # Generation 0 completes: its reports are releasable, and the next round takes the late session.
    restarted_worker.finish()
    restarted.data.produce_samples()
    (late,) = restarted_worker.waiting
    assert isinstance(late, GenerationJob) and late.generation == 1
    late_ids = [*(call.agent_record_id for call in session_calls["c"]), "rep-c"]
    assert late.source_records == replayed_records(scenario_store, late_ids)
    assert {"rep-a", "rep-b"} <= restarted_stage.releasable_record_ids()
    restarted.close()


class CountedRecords(ItemRecordStore):
    """The record items of a scenario, with the record IDs that ``read`` was asked for (``reads``), and those of each
    ``read_many`` (``batches``), in order."""

    def __init__(self, data: DataStore, owner: str, scenario: str) -> None:
        super().__init__(data, owner, scenario, data.scenario_generation(owner, scenario))
        self.reads: list[str] = []
        self.batches: list[tuple[str, ...]] = []

    def read(self, scenario: str, agent_record_id: str) -> AgentRecord | None:
        self.reads.append(agent_record_id)
        return super().read(scenario, agent_record_id)

    def read_many(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        self.batches.append(tuple(agent_record_ids))
        return super().read_many(scenario, agent_record_ids)


def counted_trainer(
    tmp_path: Path, task_generator: ScriptedGenerator, worker: InlineGenerations, **config: object
) -> tuple[Trainer, ScenarioStore, CountedRecords]:
    """``replaying_trainer`` over the records of the scenario session under ``tmp_path``, which count their reads."""
    _, samples = scenario_session(tmp_path)
    counted = CountedRecords(samples.data, samples.owner, "tasks")
    trainer, scenario_store = replaying_trainer(tmp_path, task_generator, worker, records=counted, **config)
    return trainer, scenario_store, counted


def test_records_pushed_into_a_trainers_pipeline_keep_their_bodies(tmp_path: Path) -> None:
    worker = DeferredGenerations()
    trainer, _, counted = counted_trainer(tmp_path, ScriptedGenerator(), worker, **SOURCES)
    calls = source_calls("a", 2)
    pushed = [*calls, source_report("a", calls)]
    # No store holds these records, so the trainer's records cannot read them again: the stage keeps their bodies.
    for record in pushed:
        trainer.pipeline.push(record)
    trainer.pipeline.produce()
    (job,) = worker.waiting
    assert isinstance(job, GenerationJob) and job.source_records == tuple(pushed)
    assert counted.batches == [], "the round reads no body that the stage kept"
    trainer.close()


def test_a_round_reads_the_stored_calls_of_each_session_at_once_and_leaves_out_one_that_is_gone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    worker = DeferredGenerations()
    config = {**SOURCES, "source_records_per_round": 4, "min_source_records_per_round": 4}
    trainer, scenario_store, counted = counted_trainer(tmp_path, ScriptedGenerator(), worker, **config)
    # Scenario other of the same owner recorded the sessions x and y, which scenario tasks uses (RFC #1219).
    data, owner = counted.data, counted.owner
    other = ItemRecordStore(data, owner, "other", data.scenario_generation(owner, "other"))
    for name in ("x", "y"):
        calls = [dataclasses.replace(call, scenario="other") for call in source_calls(name, 2)]
        records = [*calls, dataclasses.replace(source_report(name, calls), scenario="other")]
        other.append_many(records)
        # One use at a time, so the trainer reads each session's calls before its report.
        for record in records:
            data.update(owner, [f"other/{record.agent_record_id}"], {"scenarios": {"tasks": "train"}})
    a_calls = source_calls("a", 3)
    scenario_store.records.append_many([*a_calls, source_report("a", a_calls)])
    trainer.data.produce_samples()
    # Three sessions wait for a fourth. Meanwhile scenario tasks stops using a call of x.
    data.update(owner, ["other/x-1"], {"scenarios": {"tasks": None}})
    b_calls = source_calls("b", 2)
    scenario_store.records.append_many([*b_calls, source_report("b", b_calls)])
    trainer.data.produce_samples()

    # The round reads the stored calls of each session in one read, in session order and call order. The trainer
    # reads only each report's reference alone, to check that it is stored.
    assert counted.batches == [
        ("other/x-1", "other/x-2"),
        ("other/y-1", "other/y-2"),
        ("a-1", "a-2", "a-3"),
        ("b-1", "b-2"),
    ]
    assert counted.reads == ["other/x-2", "other/y-2", "a-3", "b-2"]
    # Session x is left out, and the other sessions go to the generator in order, y with the IDs of its origin.
    assert "1 of its calls, such as 'other/x-1', are no longer stored" in caplog.text
    (job,) = worker.waiting
    y_ids = ["other/y-1", "other/y-2", "other/rep-y"]
    native_ids = ["a-1", "a-2", "a-3", "rep-a", "b-1", "b-2", "rep-b"]
    stored = {
        **{record.agent_record_id: record for record in scenario_store.records.replay("tasks")},
        **used_records_named(data, owner, "tasks", y_ids),
    }
    assert isinstance(job, GenerationJob)
    assert job.source_records == tuple(stored[record_id] for record_id in (*y_ids, *native_ids))
    trainer.close()


def test_a_replay_reads_no_call_to_tell_a_source_session_or_to_replay_a_complete_one(tmp_path: Path) -> None:
    worker = DeferredGenerations()
    trainer, scenario_store = replaying_trainer(tmp_path, ScriptedGenerator(), worker, **SOURCES)
    for name, call_count in (("a", 3), ("b", 2)):
        calls = source_calls(name, call_count)
        scenario_store.records.append_many([*calls, source_report(name, calls)])
    trainer.data.produce_samples()
    # Generation 0 takes both sessions and completes.
    worker.finish()
    trainer.data.produce_samples()
    trainer.close()

    _, samples = scenario_session(tmp_path)
    counted = CountedRecords(samples.data, samples.owner, "tasks")
    restarted_worker = DeferredGenerations()
    restarted, _ = replaying_trainer(tmp_path, ScriptedGenerator(), restarted_worker, records=counted, **SOURCES)
    restarted.data.produce_samples()
    # The trainer reads only the reference of each report, to check that it is stored. Telling the source sessions
    # reads no call, and the first round, of sessions that generation 0 used, reads none and submits nothing.
    assert counted.reads == ["a-3", "b-2"] and counted.batches == []
    assert restarted_worker.submitted == []
    restarted.close()


def decoded_bytes(records: RecordStore, scenario: str) -> int:
    """The traced bytes of all records of ``scenario``, decoded at once: what a stage that keeps every body holds."""
    tracemalloc.start()
    try:
        everything = records.replay(scenario)
        size = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert everything, "the records stay alive while they are measured"
    return size


@pytest.mark.integration
def test_a_cold_replay_holds_a_few_pages_of_call_bodies_and_keeps_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep twelve pages of calls plus their reports. Short pages limit the cost of tracing decoded bodies.
    page_size, call_count = 32, 8
    session_count = 12 * page_size // call_count
    scenario_store, _ = scenario_session(tmp_path)
    for index in range(session_count):
        calls = source_calls(f"s{index}", call_count, filler="x" * 5000)
        scenario_store.records.append_many([*calls, source_report(f"s{index}", calls)])
    all_bodies = decoded_bytes(scenario_store.records, "tasks")
    worker = DeferredGenerations()
    trainer, _ = replaying_trainer(tmp_path, ScriptedGenerator(), worker, **SOURCES)
    monkeypatch.setattr(trainer, "_DATA_READ_BATCH_SIZE", page_size)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        produced = trainer.data.produce_samples()
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    stage = task_stage(trainer.pipeline)
    assert produced.records_read == session_count * (call_count + 1)
    assert len(worker.waiting) == 1 and len(stage.waiting_sources) == session_count - 2, "the first round runs"
    # A stage that kept every body would keep all_bodies after the replay, and hold more at its peak.
    assert retained - before < all_bodies / 8
    assert peak - before < all_bodies / 2
    trainer.close()


# ------------------------------------------------------------------------------------------------- the recipe


def training_recipe(**fields: Any) -> WeightTrainingRecipe:
    return generated_task_recipe({"data": {"job_parameters": {"rollout": ROLLOUT}, **fields}})


def training_live(component: TrainingComponent | None = None) -> LiveObjects:
    """The live objects that ``training_recipe`` runs on: a proxy runtime and ``component``, a stub by default."""
    runtime = InferenceProxyRuntime(model_path="Qwen/Qwen3-8B", base_url="http://127.0.0.1:8000")
    training_component = StubTrainingComponent() if component is None else component
    return LiveObjects(runtime=runtime, training=training_component)


def test_the_recipe_binds_the_objective_and_its_stages() -> None:
    recipe = training_recipe()
    assert recipe.stages().jobs.plugin_class is GeneratedTaskJobData and recipe.trains_task_jobs
    assert generated_task_recipe().parameters_by_kind("slime") == {
        "trajectory": {},
        "task": {},
    }, "the recipe file names the objective"
    assert recipe.report_type is ScoredRolloutReport
    check_recipe_objects(recipe, training_live())
    assert recipe.parameters_by_kind("slime")["task"]["rollout"] == ROLLOUT, "every job is a task job"
    stages = dataclasses.replace(recipe.stages(), max_artifact_lag=0)
    built = TrainingPipeline.of(stages, PipelineContext("one"))
    classic = built.classic_recipe
    assert classic.max_artifact_lag is None, "tasks roll out with the weights that train them"
    assert isinstance(classic.samples, GeneratedTaskSamples) and task_stage(built).generations is None, "no round runs"
    assert isinstance(classic.jobs, GeneratedTaskJobData)
    assert (built.facts.job_samples, built.facts.buffer_size) == (1, 4), "a job takes one to four tasks"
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
        WeightTrainingRecipe,
        deep_merge(
            flat_config(GENERATED_TASKS_MOUNT),
            {
                "data": {"job_parameters": {"rollout": ROLLOUT}},
                "model": {"path": "Qwen/Qwen3-8B"},
                "pipeline": pipeline,
            },
        ),
        environ,
    )


def test_the_pipeline_section_configures_the_stages_and_the_runner_builds_the_generator_once(
    tmp_path: Path,
) -> None:
    generator = {"module": f"{SUPPORT_MODULE}:ScriptedGenerator", "config": {"count": 3}}
    environ = {"TASKS_KEY": "secret"}
    recipe = generated_pipeline_recipe(
        environ,
        {
            "samples": {
                "module": "reef.plugins.samples:GeneratedTaskSamples",
                "config": {
                    "rounds": 1,
                    "generator_url": "http://g:8910",
                    "description": "shell tasks",
                    "generator": generator,
                },
            },
            "jobs": {
                "module": "reef.train.jobs.generated_tasks:GeneratedTaskJobData",
                "config": {"buffer_size": 2},
            },
        },
    )
    ScriptedGenerator.built.clear()
    session, samples = scenario_session(tmp_path, "one")
    trainer_samples = samples.for_trainer("")
    built = TrainingPipeline.of(
        recipe.stages(),
        PipelineContext("one", task_reads=session.tasks, sample_listing=trainer_samples.store),
        stores=PipelineStores(session.tasks, trainer_samples),
    )
    assert isinstance(built.classic_recipe.samples, GeneratedTaskSamples)
    # Control builds no generator: the runner that runs the generations builds it, once.
    assert built.classic_recipe.samples.generator_name == "ScriptedGenerator" and ScriptedGenerator.built == []
    built.task_runner()
    assert ScriptedGenerator.built == [], "control's runner saves results and has no generator"
    runner = generation_runner(built)
    assert isinstance(runner.task_generator, ScriptedGenerator)
    [generator_arguments] = ScriptedGenerator.built
    state = generator_arguments.pop("state")
    assert generator_arguments == {"config": {"count": 3}, "scenario": "one", "environ": environ}
    store = runner.task_store
    assert store is not None
    batches = built.classic_recipe.jobs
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
    samples = {"module": "reef.plugins.samples:GeneratedTaskSamples", "config": {"generator": generator}}
    recipe = generated_pipeline_recipe({}, {"samples": samples})
    ScriptedGenerator.built.clear()
    with pytest.raises(PluginConfigError, match="generator needs the task storage of a scenario session"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("one"))
    assert ScriptedGenerator.built == []


@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        (
            {"samples": {"module": "reef.train.jobs.generated_tasks:GeneratedTaskJobData"}},
            "inherits Samples",
        ),
        ({"record2samples": {"module": "reef.plugins.samples:GeneratedTaskSamples"}}, "unknown key"),
    ],
)
def test_a_pipeline_section_that_names_no_usable_stage_is_refused(pipeline: Mapping[str, Any], message: str) -> None:
    with pytest.raises(RecipeConfigError, match=message):
        generated_pipeline_recipe({}, pipeline)


@pytest.mark.parametrize(
    ("generator", "message"),
    [
        (f"{SUPPORT_MODULE}:ScriptedGenerator.missing", "cannot import recipe.samples.generator"),
        ("reef.plugins.samples:WeightTrainingRecipe", "must name a class that inherits TaskGenerator"),
        ("reef.plugins.task_generator:TaskGenerator", "names an abstract class"),
    ],
)
def test_a_generator_setting_that_names_no_usable_generator_is_refused(generator: str, message: str) -> None:
    # The round settings check the generator setting when the scenario's pipeline builds.
    recipe = generated_pipeline_recipe(
        {},
        {
            "samples": {
                "module": "reef.plugins.samples:GeneratedTaskSamples",
                "config": {"generator": {"module": generator}},
            }
        },
    )
    with pytest.raises(PluginConfigError, match=message):
        TrainingPipeline.of(recipe.stages(), PipelineContext("one"))


def test_the_rollout_settings_of_a_task_job_are_no_jobs_config() -> None:
    jobs = {
        "module": "reef.train.jobs.generated_tasks:GeneratedTaskJobData",
        "config": {"rollouts_per_task": 4},
    }
    recipe = generated_pipeline_recipe({}, {"jobs": jobs})
    with pytest.raises(PluginConfigError, match="unknown config fields: rollouts_per_task"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("one"))


class ConfiglessSamples(Samples):
    """A samples class that only code builds: it has no ``from_config``."""

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return NoStage(self)

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        raise TypeError("ConfiglessSamples forms no record set")


def test_a_stage_without_from_config_cannot_be_named_in_the_pipeline_section() -> None:
    recipe = generated_pipeline_recipe({}, {"samples": {"module": f"{MODULE}:ConfiglessSamples"}})
    with pytest.raises(PluginConfigError, match="ConfiglessSamples cannot be built from a deployment file"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("one"))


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
    store = p.task_runner().task_store
    write_document, _ = fail_first_result_saves(store, error)
    looked(p)
    train_job(p)
    assert set(rollout_results(store)) == {"harbor-00000-001"}
    assert p.status()["task_store"]["trained"] == 2, "the job's submission committed, so both tasks trained"
    store.write_document = write_document
    # Control saves the results whose save failed before it submits the next job, such as this delivery.
    p.task_runner().save_unsaved_results()
    assert asyncio.run(generation_runner(p).run(DeliveryJob(receipt="delivery"))).error == ""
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
def test_a_generation_past_its_deadline_stops_the_checks_that_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_generator = OverlapGenerator([generated(0, 0, 1, 2, 3)], delay=3600)
    worker = DeferredGenerations()
    p, _ = rounds(tmp_path, task_generator, worker=worker, validation_concurrency=2, generation_deadline_seconds=60)
    p.ready(BATCH_SIZE)
    (job,) = worker.waiting

    async def expire_after_two_checks_start() -> None:
        generation = asyncio.create_task(generation_runner(p).run(job))
        async with asyncio.timeout(30):
            while task_generator.in_flight < 2:
                await asyncio.sleep(0)
        loop = asyncio.get_running_loop()
        loop_time = loop.time
        monkeypatch.setattr(loop, "time", lambda: loop_time() + 61)
        ended, _ = await asyncio.wait([generation], timeout=5)
        assert ended and not generation.result().is_complete
        assert task_generator.in_flight == 0, "no check runs past the deadline"

    asyncio.run(expire_after_two_checks_start())
    assert task_generator.validated == [] and task_generator.most_in_flight == 2
    assert task_stage(p).task_store.generation(0).pending_indices == (0, 1, 2, 3)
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
    assert task_stage(p).task_store.generation(0).pending_indices == (0, 1, 2)


@pytest.mark.unit
def test_one_check_at_a_time_runs_in_candidate_order_with_copies_apart(tmp_path: Path) -> None:
    # The candidates are A, B, A, C; the first A is invalid, so its copy is checked again in its own turn.
    task_generator = OverlapGenerator([generated(0, 0, 1, 0, 3)], invalid={"harbor-00000-000": "no tests"})
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    looked(p)
    assert task_generator.validated == ["harbor-00000-000", "harbor-00000-001", "harbor-00000-000", "harbor-00000-003"]


@pytest.mark.unit
class RaisesFirstGenerator(OverlapGenerator):
    """An overlapping generator whose other checks end only after the failing check raised, whichever check's task
    file was read first."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.raised = asyncio.Event()

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        if task.name == self.failing:
            try:
                return await super().validate(task)
            finally:
                self.raised.set()
        await self.raised.wait()
        return await super().validate(task)


def test_a_check_that_raises_ends_the_attempt_when_the_checks_that_run_with_it_end(tmp_path: Path) -> None:
    task_generator = RaisesFirstGenerator([generated(0, 0, 1, 2, 3)], failing="harbor-00000-000")
    p, _ = rounds(tmp_path, task_generator, rounds=1, validation_concurrency=2, generation_attempts=1)
    assert not looked(p), "a generation whose attempts ran out hands out none of its tasks"
    assert "the checks could not run" in p.status()["task_generation"]["last_error"]
    assert sorted(task_generator.validated) == ["harbor-00000-000", "harbor-00000-001"]
    assert task_stage(p).task_store.generation(0).pending_indices == (
        0,
        2,
        3,
    ), "the check that ran saved its outcome"
    assert task_generator.in_flight == 0


def test_a_generation_whose_task_result_failed_to_save_once_still_gets_its_feedback(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)])
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    _, raised = fail_first_result_saves(p.task_runner().task_store, OSError(28, "No space left on device"), times=1)
    looked(p)
    train_job(p)
    assert len(raised) == 1
    assert task_generator.result_generations == [0], "the delivery job saved the result again, then delivered"


def test_a_skipped_generation_is_finished_by_the_next_round(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)], failing="harbor-00000-001")
    p, _ = rounds(tmp_path, task_generator, rounds=3, generation_attempts=1)
    p.ready(BATCH_SIZE)
    p.ready(BATCH_SIZE)
    store = task_stage(p).task_store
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
    assert rollout_results(task_stage(again).task_store) == {}, "the running job's tasks wait for its end"
    rewards = {"harbor-00000-000": [1.0, 1.0], "harbor-00000-001": [0.0, 1.0]}
    again.job_ended(JobOutcome("job", "tinker", "finished", {"rollout_rewards": rewards}))
    saved = rollout_results(task_stage(again).task_store)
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
    saved = rollout_results(task_stage(p).task_store)
    assert saved["harbor-00000-001"].rollout_rewards == (1.0, 0.0)
    assert saved["harbor-00000-000"].infrastructure_failure and unfinished(p) == 0


@pytest.mark.unit
@pytest.mark.parametrize("error", [None, "too many rollouts failed"])
def test_a_job_whose_rewards_name_only_other_tasks_leaves_a_cancelled_jobs_task_waiting(
    tmp_path: Path, error: str | None
) -> None:
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1, buffer_size=1)
    looked(p)
    # A rollback cancels the first job. The next job, finished or refused, trains only an imported task.
    p.acknowledge(p.build_job_data(BATCH_SIZE).data_id)
    status = "finished" if error is None else "failed"
    p.job_ended(JobOutcome("job-2", "tinker", status, {"rollout_rewards": {"imported": []}}, error=error))
    assert "harbor-00000-000" not in rollout_results(task_stage(p).task_store), "the task waits for a later job's end"
    assert unfinished(p) == 2


@pytest.mark.unit
def test_a_job_end_saves_the_results_of_its_own_tasks_and_leaves_the_tasks_of_the_next_job(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1, 2, 3)])
    p, _ = rounds(tmp_path, task_generator, rounds=1)
    looked(p)
    assert submit_job(p) == ["harbor-00000-000", "harbor-00000-001"]
    # The trainer submits the next job before the samples service reads the first job's end.
    assert p.ready(BATCH_SIZE) and submit_job(p) == ["harbor-00000-002", "harbor-00000-003"]
    p.job_ended(finished_job("job-1", {"harbor-00000-000": (1.0, 0.0), "harbor-00000-001": ()}))
    store = task_stage(p).task_store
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
    fail_first_result_saves(p.task_runner().task_store, OSError(28, "No space left on device"))
    looked(p)
    train_job(p)
    p.close()
    task_generator = ScriptedGenerator()
    again, _ = rounds(tmp_path, task_generator, rounds=1)
    assert again.ready(BATCH_SIZE) is False and handed_out_names(again) == [], "a trained task does not run again"
    # The trainer starts with no running job, so it gives the stage the last job's end again.
    rewards = {"harbor-00000-000": [1.0, 0.0], "harbor-00000-001": [1.0, 0.0]}
    again.job_ended(JobOutcome("job", "tinker", "finished", {"rollout_rewards": rewards}))
    assert rollout_results(task_stage(again).task_store)["harbor-00000-000"].rollout_rewards == (1.0, 0.0)
    assert asyncio.run(generation_runner(again).deliver_results()) == "" and task_generator.result_generations == [0]


def test_a_round_that_ran_out_of_attempts_is_retried_with_the_same_sessions(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1), generated(1, 5)], failing="harbor-00000-001")
    p, _ = rounds(tmp_path, task_generator, rounds=3, generation_attempts=1, **SOURCES)
    sessions(p, "a", "b", "c", "d")
    p.ready(BATCH_SIZE)
    p.ready(BATCH_SIZE)
    task_generator.failing = None
    for _ in range(3):
        looked(p)
    store = task_stage(p).task_store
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
    state = task_stage(p).task_store.generation(0)
    assert state is not None and train_task_names(state) == ("harbor-00000-000",)
    assert state.candidates is not None and "is already published" in state.candidates[1].error
    assert task_generator.validated == ["harbor-00000-000"], "the copy is refused without a check"


def test_a_task_whose_submission_did_not_commit_is_handed_out_again_after_a_restart(tmp_path: Path) -> None:
    first, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), rounds=1)
    assert looked(first) and handed_out_names(first) == ["harbor-00000-000", "harbor-00000-001"]
    # The process stops before the submission's commit, so no commit counts the tasks trained.
    first.job_data.acknowledge(first.build_job_data(BATCH_SIZE).data_id)
    first.close()
    restarted, _ = rounds(tmp_path, ScriptedGenerator(), rounds=1)
    assert looked(restarted) and handed_out_names(restarted) == ["harbor-00000-000", "harbor-00000-001"]


def test_a_generation_outcome_that_is_incomplete_holds_no_task_and_names_its_error() -> None:
    with pytest.raises(ValueError, match="incomplete generation"):
        GenerationOutcome(receipt="generation-00000", generation=0, tasks=(), is_complete=False, error="")
    with pytest.raises(ValueError, match="non-negative"):
        GenerationJob(receipt="generation-x", generation=-1)


# ------------------------------------------------------------------------------- incomplete generations finish

#: One attempt for each round, and a round for each waiting session or two.
ONE_ATTEMPT = {**SOURCES, "rounds": 5, "generation_attempts": 1, "min_source_records_per_round": 1}


def stop_after_one_attempt(
    tmp_path: Path, task_generator: ScriptedGenerator, monkeypatch: pytest.MonkeyPatch | None = None
) -> None:
    """Run one attempt of generation 0 on session a, then stop the process before a retry. With ``monkeypatch``, the
    save of the generation's candidates fails after ``generate`` returned them."""
    worker = DeferredGenerations()
    p, _ = rounds(tmp_path, task_generator, worker=worker, **ONE_ATTEMPT)

    def failing_write_candidates(*, generation: int, directories: tuple[Path, ...]) -> GenerationState:
        raise OSError(28, "No space left on device")

    if monkeypatch is not None:
        monkeypatch.setattr(p.task_runner().task_store, "write_candidates", failing_write_candidates)
    sessions(p, "a")
    p.ready(BATCH_SIZE)
    worker.finish()
    p.ready(BATCH_SIZE)
    p.close()


def restart_with_a_and_b(tmp_path: Path, task_generator: ScriptedGenerator) -> TrainingPipeline:
    """Restart: the replay gives session a again, and session b, which arrived meanwhile, so one round could take
    both. Train the first round's task, then look for the next round's."""
    restarted, _ = rounds(tmp_path, task_generator, **ONE_ATTEMPT)
    sessions(restarted, "a", "b")
    looked(restarted)
    assert train_job(restarted) == ["harbor-00000-000"]
    looked(restarted)
    return restarted


def test_a_generation_whose_checks_never_ran_is_finished_after_a_restart_with_other_sessions(tmp_path: Path) -> None:
    # The checks of generation 0 cannot run (Docker is down) on its only attempt.
    stop_after_one_attempt(tmp_path, ScriptedGenerator([generated(0, 0)], failing="harbor-00000-000"))
    task_generator = ScriptedGenerator([generated(1, 0)])
    restarted = restart_with_a_and_b(tmp_path, task_generator)
    store = task_stage(restarted).task_store
    state = store.generation(0)
    assert state is not None and state.is_complete, "the restart finished generation 0 from its saved candidates"
    assert [source_ids(request) for request in task_generator.requests] == [["rec-b", "rep-b"]]
    assert [task.name for task in store.tasks()] == ["harbor-00000-000", "harbor-00001-000"]
    assert handed_out_names(restarted) == ["harbor-00001-000"], "each task is handed out once"
    assert {"rec-a", "rep-a"} <= task_stage(
        restarted
    ).releasable_record_ids(), "generation 0 no longer holds session a"
    assert task_generator.result_generations == [0]
    restarted.close()


def test_a_generation_whose_candidates_were_not_saved_is_generated_again_before_any_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The generator offered its tasks, then the save of the generation's last attempt fails.
    task_generator = ScriptedGenerator([generated(0, 0)])
    stop_after_one_attempt(tmp_path, task_generator, monkeypatch)
    restarted_generator = ScriptedGenerator([generated(0, 0), generated(1, 0)])
    restarted = restart_with_a_and_b(tmp_path, restarted_generator)
    requests = [*task_generator.requests, *restarted_generator.requests]
    assert [request.generation for request in requests] == [0, 0, 1], "no generate call skips generation 0"
    assert [source_ids(request) for request in requests] == [
        ["rec-a", "rep-a"],
        ["rec-a", "rep-a"],
        ["rec-b", "rep-b"],
    ]
    assert [task.name for task in task_stage(restarted).task_store.tasks()] == ["harbor-00000-000", "harbor-00001-000"]
    restarted.close()


@pytest.mark.parametrize("candidates_saved", [False, True], ids=["generate-failed", "checks-failed"])
def test_a_generation_keeps_its_number_when_retention_deleted_one_of_its_sessions(
    tmp_path: Path, candidates_saved: bool
) -> None:
    task_generator = (
        ScriptedGenerator([generated(0, 0)], failing="harbor-00000-000") if candidates_saved else FailingGenerator()
    )
    worker = DeferredGenerations()
    trainer, _, counted = counted_trainer(tmp_path, task_generator, worker, generation_attempts=1, **SOURCES)
    # Scenario other of the same owner recorded the sessions x and y, which scenario tasks uses.
    data, owner = counted.data, counted.owner
    other = ItemRecordStore(data, owner, "other", data.scenario_generation(owner, "other"))
    for name in ("x", "y"):
        calls = [dataclasses.replace(call, scenario="other") for call in source_calls(name, 2)]
        records = [*calls, dataclasses.replace(source_report(name, calls), scenario="other")]
        other.append_many(records)
        for record in records:
            data.update(owner, [f"other/{record.agent_record_id}"], {"scenarios": {"tasks": "train"}})
    trainer.data.produce_samples()
    worker.finish()
    # Before the retry, scenario tasks stops using a call of session x, as retention deletes it.
    data.update(owner, ["other/x-1"], {"scenarios": {"tasks": None}})
    task_generator.failing = None
    trainer.data.produce_samples()
    first, retried = worker.submitted
    assert isinstance(first, GenerationJob) and isinstance(retried, GenerationJob)
    assert (first.generation, retried.generation) == (0, 0)
    store = task_stage(trainer.pipeline).task_store
    state = store.generation(0)
    assert state is not None and len(state.source_record_ids) == 6, "the generation keeps the sources it began with"
    if candidates_saved:
        assert retried.source_records == (), "the saved candidates need no session"
        worker.finish()
        trainer.data.produce_samples()
        assert store.generation(0).is_complete
    else:
        retried_ids = [record.agent_record_id for record in retried.source_records]
        assert retried_ids == ["other/y-1", "other/y-2", "other/rep-y"], "session x is left out"
    trainer.close()


def test_a_store_of_older_reef_finishes_its_newest_incomplete_generation_first(tmp_path: Path) -> None:
    # Older Reef left generation 0 incomplete, then started generation 1 on other sessions; neither saved candidates.
    store = task_storage(tmp_path).open("generated-tasks")
    store.begin_generation(generation=0, source_record_ids=("rec-a", "rep-a"))
    store.begin_generation(generation=1, source_record_ids=("rec-a", "rep-a", "rec-b", "rep-b"))
    task_generator = ScriptedGenerator([generated(1, 0), generated(0, 0)])
    restarted, _ = rounds(tmp_path, task_generator, **ONE_ATTEMPT)
    sessions(restarted, "a", "b")
    looked(restarted)
    train_job(restarted)
    looked(restarted)
    # The generator was called for generation 1 last, so it gets the next call, with both of its sessions.
    assert [(request.generation, source_ids(request)) for request in task_generator.requests] == [
        (1, ["rec-a", "rep-a", "rec-b", "rep-b"]),
        (0, []),
    ], "generation 0 gets no session that the complete generation 1 used"
    assert restarted.status()["task_generation"]["ended"] == {}, "older Reef saved no failed attempt"
    restarted.close()


def test_a_generation_whose_checks_always_fail_ends_at_its_failure_limit_across_a_restart(tmp_path: Path) -> None:
    config = {**ONE_ATTEMPT, "generation_failure_limit": 3}
    worker = DeferredGenerations()
    p, _ = rounds(tmp_path, ScriptedGenerator([generated(0, 0)], failing="harbor-00000-000"), worker=worker, **config)
    sessions(p, "a")
    # Two rounds fail one attempt each, then the process stops.
    for _ in range(2):
        p.ready(BATCH_SIZE)
        worker.finish()
    p.ready(BATCH_SIZE)
    p.close()
    assert failed_attempt_errors(task_stage(p).task_store, 0) == ("the checks could not run",) * 2
    task_generator = ScriptedGenerator([generated(1, 0)], failing="harbor-00000-000")
    restarted, _ = rounds(tmp_path, task_generator, **config)
    sessions(restarted, "a", "b")
    looked(restarted)
    store = task_stage(restarted).task_store
    reason = "generation 0 ended after 3 failed attempts: the checks could not run"
    state = store.generation(0)
    assert state is not None and state.is_complete and state.candidates is not None
    assert [candidate.error for candidate in state.candidates] == [reason], "the pending candidate is rejected"
    assert restarted.status()["task_generation"]["ended"] == {0: reason}
    # Generation 0 released session a, and the next round started generation 1 on session b alone.
    assert {"rec-a", "rep-a"} <= task_stage(restarted).releasable_record_ids()
    assert [source_ids(request) for request in task_generator.requests] == [["rec-b", "rep-b"]]
    assert [task.name for task in store.tasks()] == ["harbor-00001-000"], "generation 0 published nothing"
    assert task_generator.result_generations == [0] and isinstance(task_generator.results[0][0], RejectedTask)
    restarted.close()


def test_a_generation_at_its_failure_limit_ends_without_an_attempt_and_without_candidates(tmp_path: Path) -> None:
    # The process stopped after it saved the last failed attempt of generation 0, before the end.
    store = task_storage(tmp_path).open("generated-tasks")
    store.begin_generation(generation=0, source_record_ids=())
    for attempt in range(2):
        store.write_document(key=f"failed-attempt/00000/{attempt:05d}", document="the generator is down")
    task_generator = ScriptedGenerator([generated(1, 0)])
    restarted, _ = rounds(tmp_path, task_generator, rounds=3, generation_failure_limit=2)
    looked(restarted)
    state = task_stage(restarted).task_store.generation(0)
    assert state is not None and state.is_complete and state.candidates == ()
    assert task_generator.result_generations[0] == 0 and task_generator.results[0] == (), "no candidate, no result"
    assert [request.generation for request in task_generator.requests] == [1]
    restarted.close()


def test_a_round_waits_the_retry_time_before_it_tries_an_incomplete_generation_again(tmp_path: Path) -> None:
    task_generator = FailingGenerator()
    p, _ = rounds(tmp_path, task_generator, generation_attempts=1, generation_retry_seconds=60)
    stage = task_stage(p)
    advance_stage(p, 1000.0)
    advance_stage(p, 1001.0)
    assert len(task_generator.requests) == 1 and stage.next_due() == 1061.0
    # Control reads the due time as seconds from now (RecipeProgress), on its own monotonic clock.
    now = time.monotonic()
    progress = p.recipe.progress()
    assert progress.due_in_seconds == pytest.approx(max(0.0, 1061.0 - now), abs=1.0)
    assert progress.background_work is False and progress.metrics["waiting_source_sessions"] == 0
    advance_stage(p, 1060.0)
    assert len(task_generator.requests) == 1, "a short outage does not use up the attempts"
    advance_stage(p, 1061.0)
    assert len(task_generator.requests) == 2 and stage.next_due() is None
    p.close()


def test_a_retry_wait_that_passed_is_no_longer_due(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {**SOURCES, "min_source_records_per_round": 1, "collect_interval_seconds": 600}
    p, _ = rounds(tmp_path, ScriptedGenerator(), generation_attempts=1, generation_retry_seconds=60, **config)
    stage = task_stage(p)

    def failing_begin_generation(*, generation: int, source_record_ids: tuple[str, ...]) -> GenerationState:
        raise OSError(28, "No space left on device")

    # A collection round fails before the store saves its generation, so no generation is incomplete.
    monkeypatch.setattr(p.task_runner().task_store, "begin_generation", failing_begin_generation)
    advance_stage(p, 1000.0)
    advance_stage(p, 1600.0)
    advance_stage(p, 1601.0)
    assert stage.next_due() == 1661.0
    advance_stage(p, 1700.0)
    # No round is due until the next collection, so the samples worker has no time to come back for.
    assert stage.next_due() is None
    p.close()


def test_a_finished_generation_waits_for_store_reads_to_recover(tmp_path: Path) -> None:
    reads = FailingTaskReads(scenario_session(tmp_path)[0].tasks)
    reads.failing[0] = False
    generator = ScriptedGenerator([generated(0, 0, 1)])
    pipeline, _ = rounds(tmp_path, generator, task_reads=reads, rounds=1)
    advance_stage(pipeline, 1.0)
    assert len(generator.requests) == 1
    reads.failing[0] = True
    advance_stage(pipeline, 2.0)
    reads.failing[0] = False
    assert looked(pipeline)
    assert pipeline.status()["task_generation"]["completed"] == 1
    assert not pipeline.background_jobs_running()
    assert len(generator.requests) == 1
    pipeline.close()


def test_a_stage_whose_store_cannot_be_read_loads_waits_and_starts_when_the_reads_come_back(tmp_path: Path) -> None:
    session, _ = scenario_session(tmp_path)
    reads = FailingTaskReads(session.tasks)
    task_generator = ScriptedGenerator([generated(0, 0, 1)])
    p, _ = rounds(tmp_path, task_generator, task_reads=reads, rounds=1)
    # The pipeline is built although the store does not answer; no round starts, and the status says why.
    assert not looked(p) and task_generator.requests == []
    status = p.status()["task_generation"]
    assert "cannot read its task store" in status["last_error"] and p.status()["task_store"] == {}
    reads.failing[0] = False
    assert looked(p) and len(task_generator.requests) == 1
    assert p.status()["task_generation"]["last_error"] == ""
    # A job end that comes while the store fails again waits, and the next step ends it.
    names = submit_job(p)
    reads.failing[0] = True
    p.job_ended(finished_job("job", dict.fromkeys(names, (1.0, 0.0))))
    assert unfinished(p) == 2
    # A status read recovers before the job can finish. A second outage must leave it pending.
    reads.failing[0] = False
    assert p.status()["task_generation"]["last_error"] == ""
    reads.failing[0] = True
    p.ready(BATCH_SIZE)
    reads.failing[0] = False
    looked(p)
    assert unfinished(p) == 0
    p.close()
