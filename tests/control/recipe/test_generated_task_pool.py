"""The generated-task training pool: tasks that train again, the pool reviews, and the tasks they retire."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from tests.control.recipe.support import (
    FailingTaskReads,
    ScriptedGenerator,
    finished_job,
    generated,
    handed_out_names,
    job_size,
    rounds,
    scenario_session,
    submit_job,
    train_job,
)

from reef.control.recipe.interface.decisions import SaveTaskResults, WriteTaskDocuments
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import Trainer
from reef.control.trainers.trainer_types import committed_jobs
from reef.core.plugins import PluginConfigError
from reef.protocol.training.job_data import JobOutcome
from reef.samples.generated_tasks.generator import RolledOutTask
from reef.samples.generated_tasks.pool import PoolReview, RetiredTask, pool_reviews, retired_tasks, task_uses
from reef.samples.generated_tasks.results import rollout_results
from reef.samples.generated_tasks.samples import GeneratedTaskSamples, GeneratedTaskStage
from reef.samples.generated_tasks.settings import GeneratedTaskSettings
from reef.samples.generated_tasks.training import TaskItem, TaskUse
from reef.storage.data.tasks import TaskStore, TaskStoreError
from reef.storage.scenario.samples import stage_item_id

TASK_A, TASK_B, TASK_C = "harbor-00000-000", "harbor-00000-001", "harbor-00000-002"
#: The review keys of a band and a spread, AutoEnvScaling's: a review retires a task whose pass rate is outside 0.25 to
#: 0.75, or whose rewards have a population standard deviation below 0.1. The defaults retire no task.
REVIEW_BAND = {"review_band_low": 0.25, "review_band_high": 0.75, "review_min_reward_std": 0.1}


def pool_pipeline(
    tmp_path: Path, task_generator: ScriptedGenerator, *, job_samples: int = 2, **config: object
) -> TrainingPipeline:
    """A generated-task pipeline (``rounds``) of one round unless ``config`` sets ``rounds``, whose jobs take
    ``job_samples`` tasks each. ``config`` adds to ``pipeline.samples.config``, such as the pool's keys."""
    built, _ = rounds(
        tmp_path, task_generator, **{"rounds": 1, "job_samples": job_samples, "buffer_size": job_samples, **config}
    )
    return built


def task_stage(stages: TrainingPipeline) -> GeneratedTaskStage:
    stage = stages.stage
    assert isinstance(stage, GeneratedTaskStage)
    return stage


def stage_items(stages: TrainingPipeline) -> dict[str, tuple[TaskItem, ...]]:
    """The trainer's samples of generated tasks, by task name, as the stage lists them (``task_items``)."""
    return task_stage(stages).task_items()


def task_store(stages: TrainingPipeline) -> TaskStore:
    store = task_stage(stages).task_store
    assert store is not None
    return store


def pool_store(stages: TrainingPipeline) -> TaskStore:
    """The task store to which control writes the documents that the stage's training pool keeps."""
    store = stages.task_runner().task_store
    assert store is not None
    return store


def look_until_ready(stages: TrainingPipeline) -> None:
    """Look for job data until a job is ready, three times at most: a round's tasks are stored on the look after the
    one that started the round."""
    for _ in range(3):
        if stages.ready(job_size(stages)):
            return


def handed_out(stages: TrainingPipeline) -> list[str]:
    """Look for job data once, then return the names of the tasks that the next job takes (``handed_out_names``)."""
    stages.ready(job_size(stages))
    return handed_out_names(stages)


def waiting(stages: TrainingPipeline) -> list[str]:
    """Look for job data, then return the names of the tasks whose sample waits, in the order that jobs take them."""
    stages.ready(job_size(stages))
    samples = stage_items(stages).values()
    untrained = sorted(
        (sample for found in samples for sample in found if not sample.train_counts),
        key=lambda sample: sample.sequence,
    )
    return [sample.task_name for sample in untrained]


def submit(stages: TrainingPipeline) -> list[str]:
    """``submit_job`` once a job is ready (``look_until_ready``)."""
    look_until_ready(stages)
    return submit_job(stages)


def train(stages: TrainingPipeline, job_id: str, rewards: Mapping[str, Sequence[float]] | None = None) -> list[str]:
    """``train_job`` of the job ``job_id`` once a job is ready (``look_until_ready``)."""
    look_until_ready(stages)
    return train_job(stages, rewards, job_id=job_id)


# ------------------------------------------------------------------------------------------------- reuse


@pytest.mark.unit
def test_without_pool_capacity_a_task_trains_once_and_leaves_the_pool(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]))
    assert train(stages, "job-1") == [TASK_A, TASK_B]
    assert waiting(stages) == [] and handed_out(stages) == []
    assert task_uses(task_store(stages).documents()) == {} and "training_pool" not in stages.status()


@pytest.mark.unit
def test_with_pool_capacity_a_task_returns_to_the_pool_after_its_job_ends(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]), pool_capacity=3, review_interval=0)
    assert train(stages, "job-1") == [TASK_A, TASK_B]
    assert train(stages, "job-2") == [TASK_C, TASK_A], "the tasks go back to the end of the pool"
    assert waiting(stages) == [TASK_B, TASK_C, TASK_A]
    uses = task_uses(task_store(stages).documents())
    assert [(use.job_id, use.use_index) for use in uses[TASK_A]] == [("job-1", 0), ("job-2", 1)]
    samples = stage_items(stages)[TASK_A]
    assert [sample.sample_id for sample in samples] == [
        stage_item_id("tasks", f"generated-tasks/{TASK_A}"),
        stage_item_id("tasks", f"generated-tasks/{TASK_A}@1"),
        stage_item_id("tasks", f"generated-tasks/{TASK_A}@2"),
    ]
    assert [sample.train_counts for sample in samples] == [{"": 1}, {"": 1}, {}], "each sample trains once"


@pytest.mark.unit
def test_a_repeated_job_end_saves_each_use_once(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), pool_capacity=2, review_interval=0)
    train(stages, "job-1", {TASK_A: (1.0, 1.0)})
    # The trainer gives the same end again, as after a restart.
    stages.job_ended(finished_job("job-1", {TASK_A: (0.0, 0.0), TASK_B: (0.0, 0.0)}))
    uses = task_uses(task_store(stages).documents())
    assert {name: [(use.use_index, use.rewards) for use in found] for name, found in uses.items()} == {
        TASK_A: [(0, (1.0, 1.0))],
        TASK_B: [(0, (1.0, 0.0))],
    }
    assert waiting(stages) == [TASK_A, TASK_B], "each task has one sample that waits"


@pytest.mark.unit
def test_a_job_end_repeated_while_the_next_job_runs_saves_nothing_for_the_next_job(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), pool_capacity=2, review_interval=0)
    train(stages, "job-1")
    assert submit(stages) == [TASK_A, TASK_B]
    stages.job_ended(finished_job("job-1", {TASK_A: (1.0, 0.0), TASK_B: (1.0, 0.0)}))
    stages.job_ended(finished_job("job-2", {TASK_A: (0.0, 0.0), TASK_B: (1.0, 1.0)}))
    uses = task_uses(task_store(stages).documents())
    assert [(use.job_id, use.use_index, use.rewards) for use in uses[TASK_A]] == [
        ("job-1", 0, (1.0, 0.0)),
        ("job-2", 1, (0.0, 0.0)),
    ]


@pytest.mark.unit
def test_a_job_end_given_again_while_the_next_job_runs_leaves_every_task_of_that_job(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]), pool_capacity=3, review_interval=0)
    train(stages, "job-1")
    assert waiting(stages) == [TASK_C, TASK_A, TASK_B]
    # The trainer starts with no running job and gives the stage job-1's end again, but control submits job-2 first.
    assert submit(stages) == [TASK_C, TASK_A]
    stages.job_ended(finished_job("job-1", {TASK_A: (1.0, 0.0), TASK_B: (1.0, 0.0)}))
    assert waiting(stages) == [TASK_B], "task C trains in job-2, so it does not wait again"
    stages.job_ended(finished_job("job-2", {TASK_C: (0.0, 1.0), TASK_A: (1.0, 1.0)}))
    store = task_store(stages)
    assert {
        name: [(use.job_id, use.rewards) for use in found] for name, found in task_uses(store.documents()).items()
    } == {
        TASK_A: [("job-1", (1.0, 0.0)), ("job-2", (1.0, 1.0))],
        TASK_B: [("job-1", (1.0, 0.0))],
        TASK_C: [("job-2", (0.0, 1.0))],
    }
    assert rollout_results(store)[TASK_C].rollout_rewards == (0.0, 1.0)
    assert waiting(stages) == [TASK_B, TASK_C, TASK_A]


@pytest.mark.unit
def test_first_rollout_results_still_reach_the_generator_in_pool_mode(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1)])
    stages = pool_pipeline(tmp_path, task_generator, pool_capacity=2, review_interval=0)
    train(stages, "job-1", {TASK_A: (0.5, 0.5), TASK_B: (1.0, 0.0)})
    train(stages, "job-2", {TASK_A: (0.0, 0.0), TASK_B: (0.0, 0.0)})
    (results,) = task_generator.results
    assert [(result.task.name, result.rollout_rewards) for result in results if isinstance(result, RolledOutTask)] == [
        (TASK_A, (0.5, 0.5)),
        (TASK_B, (1.0, 0.0)),
    ]
    assert rollout_results(task_store(stages))[TASK_A].rollout_rewards == (0.5, 0.5), "later uses only train"


@pytest.mark.unit
def test_a_failed_job_returns_its_tasks_with_uses_that_have_no_rewards(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]), pool_capacity=3, review_interval=0)
    assert submit(stages) == [TASK_A, TASK_B]
    stages.job_ended(JobOutcome("job-1", "tinker", "failed", error="the sampler is gone"))
    assert {
        name: [use.rewards for use in found] for name, found in task_uses(task_store(stages).documents()).items()
    } == {
        TASK_A: [()],
        TASK_B: [()],
    }
    assert waiting(stages) == [TASK_C, TASK_A, TASK_B]


@pytest.mark.unit
def test_invalid_rollout_rewards_do_not_block_the_next_job(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]))
    assert submit(stages) == [TASK_A, TASK_B]
    for invalid in ([], {TASK_A: 1}):
        with pytest.raises(TypeError, match="rollout_rewards"):
            stages.job_ended(JobOutcome("invalid", "tinker", "finished", {"rollout_rewards": invalid}))
    stages.job_ended(finished_job("valid", {TASK_A: (1.0,), TASK_B: (0.0,)}))
    assert rollout_results(task_store(stages))[TASK_A].rollout_rewards == (1.0,)
    stages.close()


@pytest.mark.unit
def test_a_malformed_committed_reward_map_does_not_block_replay(tmp_path: Path) -> None:
    session, _ = scenario_session(tmp_path)
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0)]), job_samples=1)
    assert submit(stages) == [TASK_A]
    trainer = Trainer(scenario="tasks", records=session.records, pipeline=stages, state={})
    (submission,) = session.history()
    trainer.data.read_commits([], committed_jobs([replace(submission, training_job_id="a")]))
    invalid = JobOutcome("a", "tinker", "failed", {"rollout_rewards": []}, error="invalid rewards")
    state = JobLoopState("base", (), 1, invalid)
    with pytest.raises(TypeError, match="rollout_rewards"):
        trainer.data.read_job_end(state)
    # The commit is immutable. Reading it again must not retry a permanent validation error.
    trainer.data.read_job_end(state)
    assert not rollout_results(task_store(stages))
    stages.close()
    session.close()


@pytest.mark.unit
@pytest.mark.parametrize("capacity", [0, 2])
def test_a_rewardless_end_uses_only_its_own_committed_tasks(tmp_path: Path, capacity: int) -> None:
    session, _ = scenario_session(tmp_path)
    reads = FailingTaskReads(session.tasks)
    reads.failing[0] = False
    stages = pool_pipeline(
        tmp_path, ScriptedGenerator([generated(0, 0, 1)]), job_samples=1, pool_capacity=capacity, task_reads=reads
    )
    assert submit(stages) == [TASK_A]
    assert submit(stages) == [TASK_B]
    trainer = Trainer(scenario="tasks", records=session.records, pipeline=stages, state={})
    first, second = session.history()
    jobs = committed_jobs([replace(first, training_job_id="a"), replace(second, training_job_id="b")])
    trainer.data.read_commits([], jobs)
    failed = JobOutcome("a", "tinker", "failed", {"rollout_rewards": {}}, error="sampler stopped")
    reads.failing[0] = True
    trainer.data.read_job_end(JobLoopState("base", (), 1, failed))
    reads.failing[0] = False
    stages.advance()
    assert set(rollout_results(task_store(stages))) == {TASK_A}
    trainer.data.read_job_end(JobLoopState("base", (), 2, finished_job("b", {TASK_B: (1.0,)})))
    assert rollout_results(task_store(stages))[TASK_B].rollout_rewards == (1.0,)
    stages.close()
    session.close()


@pytest.mark.unit
@pytest.mark.parametrize("capacity", [0, 2])
@pytest.mark.parametrize(("first_failed", "early_recovery"), [(False, False), (True, False), (True, True)])
def test_queued_job_ends_count_each_use_once_after_the_store_recovers(
    tmp_path: Path, capacity: int, first_failed: bool, early_recovery: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = FailingTaskReads(scenario_session(tmp_path)[0].tasks)
    reads.failing[0] = False
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        task_reads=reads,
        job_samples=1,
        pool_capacity=capacity,
    )
    assert submit(stages) == [TASK_A] and submit(stages) == [TASK_B]
    reads.failing[0] = True
    if first_failed:
        stages.job_ended(JobOutcome("first", "tinker", "failed", error="sampler stopped"))
    else:
        stages.job_ended(finished_job("first", {TASK_A: (1.0,)}))
    if early_recovery:
        reads.failing[0] = False
    stages.job_ended(finished_job("second", {TASK_B: (0.0,)}))
    reads.failing[0] = False
    if capacity and not early_recovery:
        store = pool_store(stages)
        write = store.write_document

        def interrupt(*, key: str, document: str) -> None:
            if key.startswith(f"use/{TASK_B}/"):
                raise OSError("connection reset")
            write(key=key, document=document)

        with monkeypatch.context() as patch:
            patch.setattr(store, "write_document", interrupt)
            with pytest.raises(OSError, match="connection reset"):
                look_until_ready(stages)
    look_until_ready(stages)
    saved = rollout_results(task_store(stages))
    assert saved[TASK_A].rollout_rewards == (() if first_failed else (1.0,))
    assert saved[TASK_B].rollout_rewards == (0.0,)
    if capacity:
        uses = task_uses(task_store(stages).documents())
        assert {name: [use.job_id for use in found] for name, found in uses.items()} == {
            TASK_A: ["first"],
            TASK_B: ["second"],
        }
        assert waiting(stages) == [TASK_A, TASK_B]
    else:
        assert waiting(stages) == []
    stages.close()


@pytest.mark.unit
def test_a_job_that_failed_after_its_rollouts_keeps_their_rewards_and_leaves_a_later_jobs_tasks(
    tmp_path: Path,
) -> None:
    stages = pool_pipeline(
        tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]), job_samples=1, pool_capacity=3, review_interval=0
    )
    # The trainer submits job-2 before the samples service reads the end of job-1, which refused to train.
    assert submit(stages) == [TASK_A] and submit(stages) == [TASK_B]
    metrics = {"rollout_rewards": {TASK_A: [1.0, 0.0]}, "failed_rollouts": 3}
    stages.job_ended(JobOutcome("job-1", "tinker", "failed", metrics, error="too many rollouts failed"))
    store = task_store(stages)
    uses = task_uses(store.documents())
    assert {name: [(use.job_id, use.rewards) for use in found] for name, found in uses.items()} == {
        TASK_A: [("job-1", (1.0, 0.0))],
    }
    result = rollout_results(store)[TASK_A]
    assert (result.rollout_rewards, result.error) == ((1.0, 0.0), "")
    assert waiting(stages) == [TASK_C, TASK_A], "task B still trains in job-2"


@pytest.mark.unit
def test_a_job_end_returns_a_cancelled_jobs_tasks_and_leaves_a_later_jobs_tasks(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]), job_samples=1, pool_capacity=3, review_interval=0
    )
    # A rollback cancels the first job, so its end never commits; the next job takes the next task.
    assert submit(stages) == [TASK_A]
    assert submit(stages) == [TASK_B]
    # The trainer submits the third job before the samples service reads the second job's end.
    assert submit(stages) == [TASK_C]
    stages.job_ended(finished_job("job-2", {TASK_B: (1.0, 0.0)}))
    uses = task_uses(task_store(stages).documents())
    assert {name: [use.job_id for use in found] for name, found in uses.items()} == {
        TASK_A: ["job-2"],
        TASK_B: ["job-2"],
    }
    assert uses[TASK_A][0].rewards == (), "the cancelled job ran no rollout that the end reports"
    assert waiting(stages) == [TASK_A, TASK_B], "task C still trains"
    stages.job_ended(finished_job("job-3", {TASK_C: (0.0, 1.0)}))
    assert task_uses(task_store(stages).documents())[TASK_C][0].rewards == (0.0, 1.0)
    assert waiting(stages) == [TASK_A, TASK_B, TASK_C]


@pytest.mark.unit
def test_two_job_ends_read_together_save_each_use_once(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]), job_samples=1, pool_capacity=3, review_interval=0
    )
    # The trainer submits the second job before the samples service reads the first job's end, and the service reads
    # both ends before it stores the next samples.
    assert submit(stages) == [TASK_A] and submit(stages) == [TASK_B]
    stages.job_ended(finished_job("job-1", {TASK_A: (1.0, 0.0)}))
    stages.job_ended(finished_job("job-2", {TASK_B: (0.0, 1.0)}))
    uses = task_uses(task_store(stages).documents())
    assert {name: [(use.job_id, use.rewards) for use in found] for name, found in uses.items()} == {
        TASK_A: [("job-1", (1.0, 0.0))],
        TASK_B: [("job-2", (0.0, 1.0))],
    }
    assert waiting(stages) == [TASK_C, TASK_A, TASK_B]


@pytest.mark.unit
def test_retry_after_a_sample_refresh_failure_submits_the_next_round_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = ScriptedGenerator([generated(0, 0), generated(1, 0)])
    stages = pool_pipeline(tmp_path, generator, rounds=2, jobs_per_round=1, job_samples=1, pool_capacity=2)
    assert submit(stages) == [TASK_A]

    def unavailable(*, key: str, document: str) -> None:
        raise OSError("write interrupted")

    generations = stages.task_generations()
    submissions = Mock(wraps=generations.submit)
    monkeypatch.setattr(generations, "submit", submissions)

    def failed_refresh() -> None:
        raise OSError("refresh interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(pool_store(stages), "write_document", unavailable)
        with pytest.raises(OSError, match="write interrupted"):
            stages.job_ended(finished_job("first", {TASK_A: (1.0,)}))
    with monkeypatch.context() as patch:
        patch.setattr(stages.sample_reads, "read_store", failed_refresh)
        with pytest.raises(OSError, match="refresh interrupted"):
            stages.produce()
    stages.produce()
    receipts = [call.args[0].receipt for call in submissions.call_args_list]
    assert receipts and len(receipts) == len(set(receipts))
    assert len(generator.requests) == 2
    stages.close()


@pytest.mark.unit
def test_generation_completion_waits_for_repeated_pool_write_failures(tmp_path: Path, monkeypatch) -> None:
    generator = ScriptedGenerator([generated(0, 0, 1), generated(1, 0)])
    stages = pool_pipeline(tmp_path, generator, rounds=2, jobs_per_round=1, job_samples=1, pool_capacity=3)
    assert submit(stages) == [TASK_A]
    assert submit(stages) == [TASK_B]
    stages.job_ended(finished_job("first", {TASK_A: (1.0,)}))
    stages.produce()
    assert len(generator.requests) == 2

    def unavailable(*, key: str, document: str) -> None:
        raise OSError("connection reset")

    with monkeypatch.context() as patch:
        patch.setattr(pool_store(stages), "write_document", unavailable)
        with pytest.raises(OSError, match="connection reset"):
            stages.job_ended(finished_job("second", {TASK_B: (0.0,)}))
        with pytest.raises(OSError, match="connection reset"):
            stages.produce()
    stages.produce()
    assert stages.status()["task_generation"]["completed"] == 2
    assert rollout_results(task_store(stages))[TASK_B].rollout_rewards == (0.0,)
    stages.close()


@pytest.mark.unit
def test_with_a_pool_rounds_keep_the_pace_of_jobs_per_round(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0), generated(1, 0)])
    stages = pool_pipeline(
        tmp_path, task_generator, rounds=2, jobs_per_round=2, job_samples=1, pool_capacity=5, review_interval=0
    )
    train(stages, "job-1")
    handed_out(stages)
    assert len(task_store(stages).generations()) == 1, "task A has its result, but it trains again, so a job end comes"
    train(stages, "job-2")
    handed_out(stages)
    assert len(task_store(stages).generations()) == 2


@pytest.mark.unit
def test_rounds_start_only_while_active_tasks_are_below_capacity(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1), generated(1, 0, 1), generated(2, 0, 1)])
    stages = pool_pipeline(tmp_path, task_generator, rounds=3, job_samples=1, pool_capacity=3, review_interval=0)
    train(stages, "job-1")
    handed_out(stages)
    assert len(task_store(stages).generations()) == 2, "two active tasks are below the capacity, so a round starts"
    for job in range(2, 6):
        train(stages, f"job-{job}")
    assert len(task_store(stages).generations()) == 2, "four active tasks fill the capacity, so no round starts"
    assert stages.status()["training_pool"]["active"] == 4


@pytest.mark.unit
def test_a_task_in_a_running_job_counts_as_active_for_the_capacity(tmp_path: Path) -> None:
    task_generator = ScriptedGenerator([generated(0, 0, 1, 2), generated(1, 0, 1, 2)])
    stages = pool_pipeline(tmp_path, task_generator, rounds=2, job_samples=1, pool_capacity=3, review_interval=0)
    train(stages, "job-1")
    assert submit(stages) == [TASK_B]
    assert waiting(stages) == [TASK_C, TASK_A]
    assert len(task_store(stages).generations()) == 1, "two waiting tasks and one task in a job fill the capacity"


# ------------------------------------------------------------------------------------------------- review


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "reason"),
    [
        ((1.0, 1.0), "above_band"),
        ((0.0, 0.0), "below_band"),
        ((0.5, 0.5), "no_reward_spread"),
        # The population standard deviation is 0.075; the sample standard deviation, 0.106, would keep the task.
        ((0.45, 0.6), "no_reward_spread"),
    ],
    ids=["above_band", "below_band", "no_reward_spread", "no_population_spread"],
)
def test_a_review_retires_a_task_outside_the_band_or_without_reward_spread(
    tmp_path: Path, rewards: tuple[float, float], reason: str
) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        pool_capacity=2,
        review_interval=1,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: rewards})
    store = task_store(stages)
    assert retired_tasks(store.documents()) == {TASK_A: RetiredTask(TASK_A, 0, rewards, reason)}
    assert pool_reviews(store.documents()) == (PoolReview(0, 1, 1, {TASK_A: reason}),)
    assert handed_out(stages) == [TASK_B], "a retired task is not handed out again"


@pytest.mark.unit
def test_a_review_retires_a_waiting_task_before_it_trains_again(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        job_samples=1,
        pool_capacity=2,
        review_interval=2,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (1.0, 1.0)})
    assert waiting(stages) == [TASK_B, TASK_A]
    train(stages, "job-2")
    assert set(retired_tasks(task_store(stages).documents())) == {TASK_A}
    assert handed_out(stages) == [TASK_B], "task A waited in the pool when the review retired it"
    assert waiting(stages) == [TASK_B], "the scenario no longer uses the sample of task A that waited"
    (trained,) = stage_items(stages)[TASK_A]
    assert trained.sample_id == stage_item_id("tasks", f"generated-tasks/{TASK_A}"), "the trained sample stays"


@pytest.mark.unit
def test_a_review_takes_a_retired_task_out_of_the_next_jobs_hand_out(tmp_path: Path) -> None:
    task_d, task_e = "harbor-00000-003", "harbor-00000-004"
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1, 2, 3, 4)]),
        pool_capacity=5,
        review_interval=2,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (1.0, 1.0)})
    assert submit(stages) == [TASK_C, task_d]
    # While job-2 runs, a look for job data finds the next job's tasks.
    assert handed_out(stages) == [task_e, TASK_A]
    stages.job_ended(finished_job("job-2", {TASK_C: (1.0, 0.0), task_d: (1.0, 0.0)}))
    assert set(retired_tasks(task_store(stages).documents())) == {TASK_A}
    assert handed_out(stages) == [task_e, TASK_B], "the next job takes the tasks without task A, in pool order"


@pytest.mark.unit
def test_a_job_whose_data_was_taken_before_the_review_trains_the_retired_task_once_more(tmp_path: Path) -> None:
    task_d, task_e = "harbor-00000-003", "harbor-00000-004"
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1, 2, 3, 4)]),
        pool_capacity=5,
        review_interval=2,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (1.0, 1.0)})
    assert submit(stages) == [TASK_C, task_d]
    # The trainer takes the next job's data as soon as job-2 ends, before the samples service reads that end.
    data = stages.build_job_data(2)
    stages.job_ended(finished_job("job-2", {TASK_C: (1.0, 0.0), task_d: (1.0, 0.0)}))
    assert set(retired_tasks(task_store(stages).documents())) == {TASK_A}
    stages.acknowledge(data.data_id)
    assert [sample.metadata["task"]["name"] for sample in data.samples] == [task_e, TASK_A]
    stages.job_ended(finished_job("job-3", {task_e: (1.0, 0.0), TASK_A: (1.0, 1.0)}))
    assert TASK_A not in waiting(stages), "the retired task trains no more"


@pytest.mark.unit
def test_a_later_review_leaves_a_retired_task_out(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        job_samples=1,
        pool_capacity=2,
        review_interval=1,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (1.0, 1.0)})
    train(stages, "job-2", {TASK_B: (0.0, 1.0)})
    assert pool_reviews(task_store(stages).documents()) == (
        PoolReview(0, 1, 1, {TASK_A: "above_band"}),
        PoolReview(1, 2, 1, {}),
    )


@pytest.mark.unit
def test_a_review_retires_a_task_whose_next_sample_is_not_stored_yet(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        job_samples=1,
        pool_capacity=2,
        review_interval=2,
        review_window=2,
        **REVIEW_BAND,
    )
    assert submit(stages) == [TASK_A] and submit(stages) == [TASK_B]
    # The samples service reads both ends before it stores the sample of task A's next use.
    stages.job_ended(finished_job("job-1", {TASK_A: (1.0, 1.0)}))
    stages.job_ended(finished_job("job-2", {TASK_B: (0.0, 1.0)}))
    assert set(retired_tasks(task_store(stages).documents())) == {TASK_A}
    assert waiting(stages) == [TASK_B]


@pytest.mark.unit
def test_a_pass_rate_on_a_band_edge_is_kept(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        pool_capacity=2,
        review_interval=1,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (1.0, 0.5), TASK_B: (0.5, 0.0)})
    assert pool_reviews(task_store(stages).documents()) == (PoolReview(0, 1, 2, {}),)
    assert handed_out(stages) == [TASK_A, TASK_B]


@pytest.mark.unit
def test_a_review_reads_only_the_most_recent_rewards(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        pool_capacity=2,
        review_interval=2,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (0.0, 0.0)})
    train(stages, "job-2", {TASK_A: (1.0, 0.0)})
    assert pool_reviews(task_store(stages).documents()) == (
        PoolReview(0, 2, 2, {}),
    ), "the older rewards of task A are below the band"


@pytest.mark.unit
def test_a_task_with_fewer_rewards_than_the_window_is_kept(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1, 2)]),
        pool_capacity=3,
        review_interval=1,
        review_window=4,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (1.0, 1.0)})
    assert pool_reviews(task_store(stages).documents()) == (PoolReview(0, 1, 3, {}),)
    assert retired_tasks(task_store(stages).documents()) == {}


@pytest.mark.unit
def test_a_review_runs_after_review_interval_jobs_and_not_before(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        pool_capacity=2,
        review_interval=2,
        review_window=2,
        **REVIEW_BAND,
    )
    reviews = []
    for job in range(1, 5):
        train(stages, f"job-{job}")
        reviews.append(len(pool_reviews(task_store(stages).documents())))
    assert reviews == [0, 1, 1, 2]
    assert [review.jobs for review in pool_reviews(task_store(stages).documents())] == [2, 4]


@pytest.mark.unit
def test_review_interval_zero_reuses_tasks_and_retires_none(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), pool_capacity=2, review_interval=0)
    for job in range(1, 4):
        assert train(stages, f"job-{job}", {TASK_A: (1.0, 1.0), TASK_B: (0.0, 0.0)}) == [TASK_A, TASK_B]
    store = task_store(stages)
    assert pool_reviews(store.documents()) == () and retired_tasks(store.documents()) == {}


@pytest.mark.unit
def test_a_review_with_the_default_band_and_spread_retires_no_task(tmp_path: Path) -> None:
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), pool_capacity=2, review_interval=1)
    train(stages, "job-1", {TASK_A: (1.0, 1.0), TASK_B: (0.0, 0.0)})
    store = task_store(stages)
    assert pool_reviews(store.documents()) == (PoolReview(0, 1, 2, {}),) and retired_tasks(store.documents()) == {}


# ------------------------------------------------------------------------------------------------- restart


@pytest.mark.unit
def test_a_restart_keeps_the_pool_order_and_leaves_retired_tasks_out(tmp_path: Path) -> None:
    config = {"pool_capacity": 3, "review_interval": 1, "review_window": 2, **REVIEW_BAND}
    first = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]), **config)
    train(first, "job-1", {TASK_A: (1.0, 1.0)})
    assert waiting(first) == [TASK_C, TASK_B]
    first.close()
    again = pool_pipeline(tmp_path, ScriptedGenerator(), **config)
    assert waiting(again) == [TASK_C, TASK_B], "the retired task stays out"
    assert again.status()["training_pool"]["active"] == 2


@pytest.mark.unit
def test_a_restart_makes_the_next_samples_that_a_stop_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"pool_capacity": 2, "review_interval": 0}
    first = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), **config)
    names = submit(first)
    # The service stops after the job's end saved the uses and the results and before the pipeline stored the next
    # samples.
    carry_out = first.decisions.carry_out
    monkeypatch.setattr(
        first.decisions,
        "carry_out",
        lambda decisions: carry_out([d for d in decisions if isinstance(d, (WriteTaskDocuments, SaveTaskResults))]),
    )
    first.job_ended(finished_job("job-1", dict.fromkeys(names, (1.0, 0.0))))
    monkeypatch.undo()
    assert waiting(first) == []
    first.close()
    again = pool_pipeline(tmp_path, ScriptedGenerator(), **config)
    assert waiting(again) == [TASK_A, TASK_B]


@pytest.mark.unit
def test_a_task_whose_files_cannot_be_read_is_left_out_and_the_others_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A job end and a load make the next sample of each task. A task whose files the store cannot give now is
    left out with an error, and the other tasks still train. The task comes back when the store gives its files."""
    config = {"pool_capacity": 2, "review_interval": 0}
    first = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), **config)
    look_until_ready(first)
    store = task_store(first)
    unreadable = {stored.files_digest for stored in store.tasks(split="train") if stored.name == TASK_A}
    path = type(store).path

    def failing_path(self: TaskStore, files_digest: str) -> Path:
        if files_digest in unreadable:
            raise TaskStoreError(f"no files for {files_digest}")
        return path(self, files_digest)

    monkeypatch.setattr(type(store), "path", failing_path)
    assert train(first, "job-1") == [TASK_A, TASK_B]
    assert waiting(first) == [TASK_B], "the job end makes the next sample of the readable task alone"
    assert f"generated task {TASK_A!r} of scenario 'tasks' is left out" in caplog.text
    first.close()
    again = pool_pipeline(tmp_path, ScriptedGenerator(), **config)
    assert waiting(again) == [TASK_B], "the load leaves the task out again"
    again.close()
    monkeypatch.undo()
    restored = pool_pipeline(tmp_path, ScriptedGenerator(), **config)
    assert waiting(restored) == [TASK_B, TASK_A]


@pytest.mark.unit
def test_a_pool_set_on_a_scenario_whose_tasks_trained_once_trains_them_again(tmp_path: Path) -> None:
    first = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1, 2)]))
    assert train(first, "job-1") == [TASK_A, TASK_B]
    first.close()
    again = pool_pipeline(tmp_path, ScriptedGenerator(), pool_capacity=3, review_interval=0)
    assert waiting(again) == [TASK_C, TASK_A, TASK_B], "the tasks with a first result go back to the pool"
    assert train(again, "job-2") == [TASK_C, TASK_A]
    uses = task_uses(task_store(again).documents())
    assert {name: [(use.job_id, use.use_index) for use in found] for name, found in uses.items()} == {
        TASK_A: [("job-2", 1)],
        TASK_C: [("job-2", 0)],
    }
    assert waiting(again) == [TASK_B, TASK_C, TASK_A]


@pytest.mark.unit
def test_a_restart_after_retirement_repeats_the_same_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"pool_capacity": 2, "review_interval": 1, "review_window": 2, **REVIEW_BAND}
    first = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), **config)
    store = pool_store(first)
    write_document = store.write_document

    def stopping_write_document(*, key: str, document: str) -> None:
        if key.startswith("review/"):
            raise OSError(28, "No space left on device")
        write_document(key=key, document=document)

    # The service stops after the review saved the retired task and before it saved the review.
    monkeypatch.setattr(store, "write_document", stopping_write_document)
    with pytest.raises(OSError, match="No space left"):
        train(first, "job-1", {TASK_A: (1.0, 1.0)})
    assert pool_reviews(store.documents()) == () and set(retired_tasks(store.documents())) == {TASK_A}
    first.close()
    again = pool_pipeline(tmp_path, ScriptedGenerator(), **config)
    # The trainer gives the stage the last job's end again.
    again.job_ended(finished_job("job-1", {TASK_A: (1.0, 1.0), TASK_B: (1.0, 0.0)}))
    restored = task_store(again)
    assert pool_reviews(restored.documents()) == (PoolReview(0, 1, 1, {TASK_A: "above_band"}),)
    assert retired_tasks(restored.documents()) == {TASK_A: RetiredTask(TASK_A, 0, (1.0, 1.0), "above_band")}
    assert waiting(again) == [TASK_B]


@pytest.mark.unit
def test_a_restart_after_a_stop_between_two_uses_reviews_every_use_of_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"pool_capacity": 2, "review_interval": 1, "review_window": 2, **REVIEW_BAND}
    first = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), **config)
    store = pool_store(first)
    write_document = store.write_document

    def stopping_write_document(*, key: str, document: str) -> None:
        if key == f"use/{TASK_B}/job-1":
            raise OSError(28, "No space left on device")
        write_document(key=key, document=document)

    # The service stops after it saved the use of task A in job-1 and before the use of task B.
    monkeypatch.setattr(store, "write_document", stopping_write_document)
    rewards = {TASK_A: (1.0, 0.0), TASK_B: (1.0, 1.0)}
    with pytest.raises(OSError, match="No space left"):
        train(first, "job-1", rewards)
    assert set(task_uses(store.documents())) == {TASK_A}
    first.close()
    again = pool_pipeline(tmp_path, ScriptedGenerator(), **config)
    assert pool_reviews(task_store(again).documents()) == (), "a start reviews nothing before the last job's end"
    # The trainer gives the stage the last job's end again.
    again.job_ended(finished_job("job-1", rewards))
    assert pool_reviews(task_store(again).documents()) == (PoolReview(0, 1, 1, {TASK_B: "above_band"}),)
    assert waiting(again) == [TASK_A]


@pytest.mark.unit
@pytest.mark.parametrize("restart", [False, True], ids=["same_service", "restart"])
def test_a_review_that_a_failed_write_cut_short_keeps_its_retirements_at_a_later_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restart: bool
) -> None:
    config = {"pool_capacity": 2, "review_interval": 2, "review_window": 2, **REVIEW_BAND}
    stages = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1)]), job_samples=1, **config)
    train(stages, "job-1", {TASK_A: (1.0, 1.0)})
    assert submit(stages) == [TASK_B]
    # The trainer submits job-3 before the samples service reads job-2's end.
    assert submit(stages) == [TASK_A]
    store = pool_store(stages)
    write_document = store.write_document

    def failing_write_document(*, key: str, document: str) -> None:
        if key.startswith("review/"):
            raise OSError("connection reset")
        write_document(key=key, document=document)

    # The review of job-2's end saves the retired task A, and then the database fails once.
    monkeypatch.setattr(store, "write_document", failing_write_document)
    with pytest.raises(OSError, match="connection reset"):
        stages.job_ended(finished_job("job-2", {TASK_B: (1.0, 0.0)}))
    monkeypatch.undo()
    if restart:
        # job-3 runs at the restart, so the trainer does not give job-2's end again.
        stages.close()
        stages = pool_pipeline(tmp_path, ScriptedGenerator(), job_samples=1, **config)
    stages.job_ended(finished_job("job-3", {TASK_A: (0.0, 0.0)}))
    store = task_store(stages)
    # The live pipeline retries the exact interrupted review. A restart reconstructs it at the next job.
    reviewed_jobs = 3 if restart else 2
    assert pool_reviews(store.documents()) == (PoolReview(0, reviewed_jobs, 1, {TASK_A: "above_band"}),)
    assert retired_tasks(store.documents()) == {TASK_A: RetiredTask(TASK_A, 0, (1.0, 1.0), "above_band")}
    assert waiting(stages) == [TASK_B]


@pytest.mark.unit
def test_a_restart_while_a_job_runs_leaves_the_tasks_of_that_job_to_its_end(tmp_path: Path) -> None:
    config = {"pool_capacity": 4, "review_interval": 0}
    task_d = "harbor-00000-003"
    first = pool_pipeline(tmp_path, ScriptedGenerator([generated(0, 0, 1, 2, 3)]), **config)
    assert submit(first) == [TASK_A, TASK_B]
    # The trainer submits job-2 before the samples service reads job-1's end.
    assert submit(first) == [TASK_C, task_d]
    first.job_ended(finished_job("job-1", {TASK_A: (1.0, 0.0), TASK_B: (1.0, 0.0)}))
    assert set(rollout_results(task_store(first))) == {TASK_A, TASK_B}, "job-2 still runs the rollouts of C and D"
    first.close()
    # job-2 runs at the restart, so the trainer does not give job-1's end again.
    again = pool_pipeline(tmp_path, ScriptedGenerator(), **config)
    assert waiting(again) == [TASK_A, TASK_B], "C and D wait for the end of job-2"
    again.job_ended(finished_job("job-2", {TASK_C: (0.0, 1.0), task_d: (1.0, 0.0)}))
    store = task_store(again)
    assert {
        name: [(use.job_id, use.rewards) for use in found] for name, found in task_uses(store.documents()).items()
    } == {
        TASK_A: [("job-1", (1.0, 0.0))],
        TASK_B: [("job-1", (1.0, 0.0))],
        TASK_C: [("job-2", (0.0, 1.0))],
        task_d: [("job-2", (1.0, 0.0))],
    }
    assert rollout_results(store)[TASK_C].rollout_rewards == (0.0, 1.0)
    assert waiting(again) == [TASK_A, TASK_B, TASK_C, task_d]


# ------------------------------------------------------------------------------------------------- settings and status


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"pool_capacity": -1}, "pool_capacity must be non-negative"),
        ({"pool_capacity": 4, "review_interval": -1}, "review_interval is an integer from 0"),
        ({"pool_capacity": 4, "review_interval": True}, "review_interval is an integer from 0"),
        ({"pool_capacity": 4, "review_window": 1}, "review_window is an integer from 2"),
        ({"pool_capacity": 4, "review_band_low": -0.1}, "between 0 and 1"),
        ({"pool_capacity": 4, "review_band_high": 1.5}, "between 0 and 1"),
        ({"pool_capacity": 4, "review_band_low": 0.8, "review_band_high": 0.5}, "must not be above"),
        ({"pool_capacity": 4, "review_min_reward_std": -0.1}, "review_min_reward_std must be a non-negative"),
        ({"review_window": 8}, "need a pool_capacity above 0"),
        # A key set to its default is still set: without a pool, no review runs.
        ({"review_interval": 0}, "need a pool_capacity above 0"),
        ({"review_window": 2}, "need a pool_capacity above 0"),
    ],
)
def test_a_malformed_pool_setting_is_refused(config: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GeneratedTaskSettings(**config)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fields", "error", "message"),
    [
        ({"task_name": ""}, ValueError, "task_name must be a non-empty string"),
        ({"job_id": " job-1"}, ValueError, "job_id must be a non-empty string"),
        ({"use_index": -1}, ValueError, "use_index is an integer from 0"),
        ({"use_index": True}, ValueError, "use_index is an integer from 0"),
        ({"rewards": [1.0]}, TypeError, "a task use's rewards must be a tuple of finite numbers"),
        ({"rewards": (1.0, float("nan"))}, ValueError, "rewards must be finite numbers"),
        ({"rewards": (True,)}, ValueError, "rewards must be finite numbers"),
    ],
)
def test_a_malformed_task_use_is_refused(fields: dict[str, Any], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        TaskUse(**{"task_name": TASK_A, "job_id": "job-1", "use_index": 0, "rewards": (1.0, 0.0), **fields})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fields", "error", "message"),
    [
        ({"task_name": ""}, ValueError, "task_name must be a non-empty string"),
        ({"review": -1}, ValueError, "review is an integer from 0"),
        ({"rewards": ()}, ValueError, "a retired task needs two or more rewards"),
        ({"rewards": (1.0,)}, ValueError, "a retired task needs two or more rewards"),
        ({"rewards": [1.0, 1.0]}, TypeError, "a retired task's rewards must be a tuple of finite numbers"),
        ({"rewards": (1.0, float("inf"))}, ValueError, "rewards must be finite numbers"),
        ({"rewards": (1.0, "1.0")}, ValueError, "rewards must be finite numbers"),
        ({"reason": "stale"}, ValueError, "reason must be one of below_band, above_band, no_reward_spread"),
    ],
)
def test_a_malformed_retired_task_is_refused(fields: dict[str, Any], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        RetiredTask(**{"task_name": TASK_A, "review": 0, "rewards": (1.0, 1.0), "reason": "above_band", **fields})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"pool_capacity": True}, "pool_capacity must be a valid int"),
        ({"refill_tasks": 2, "pool_capacity": 4}, "refill_tasks needs pool_capacity 0"),
        ({"refill_tasks": 1, "pool_capacity": 4}, "refill_tasks needs pool_capacity 0"),
    ],
)
def test_a_pool_config_that_cannot_run_is_refused(config: dict[str, object], message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        GeneratedTaskSettings.parse(config, plugin_class=GeneratedTaskSamples)


@pytest.mark.unit
def test_the_status_reports_retired_tasks_and_their_reasons(tmp_path: Path) -> None:
    stages = pool_pipeline(
        tmp_path,
        ScriptedGenerator([generated(0, 0, 1)]),
        pool_capacity=2,
        review_interval=1,
        review_window=2,
        **REVIEW_BAND,
    )
    train(stages, "job-1", {TASK_A: (0.0, 0.0)})
    assert handed_out(stages) == [TASK_B]
    assert stages.status()["training_pool"] == {
        "capacity": 2,
        "active": 1,
        "retired": 1,
        "reviews": 1,
        "last_review_retired": {TASK_A: "below_band"},
    }
