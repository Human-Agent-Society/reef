"""Learning-rate schedules, their progress, and the recipe's parameters of each job."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT, StubTrainingComponent, live_objects
from tests.support.staged_recipe import StagedRecipe
from tests.support.trainers import recipe_trainer
from tests.support.trajectories import policy_trajectory

from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.protocol.training.job_data import JobOutcome, TaskFiles, TaskSample
from reef.storage.scenario.samples import SampleKind
from reef.train.component import job_id_for
from reef.train.learning_rate import (
    LearningRateSchedule,
    LearningRateScheduleState,
    resolve_learning_rate_schedule_state,
)
from reef.train.types import JobData

SFT = LearningRateSchedule("sft", 2e-5, warmup_steps=4, decay_style="cosine", decay_steps=8, min_learning_rate=2e-6)
RL = LearningRateSchedule("rl", 1e-6, warmup_steps=2)
#: The staged recipe's stages with jobs of one sample.
ONE_SAMPLE_JOBS = PipelineSettings.from_setting(
    {"jobs": {"config": {"job_samples": 1}}}, spec=StagedRecipe.pipeline_spec(), environ={}
)


@pytest.mark.unit
def test_schedule_warms_up_then_decays_to_its_minimum_counted_in_optimizer_steps() -> None:
    # Warmup from the initial rate, inclusive of the peak at the last warmup step.
    assert [SFT.learning_rate(step) for step in range(5)] == pytest.approx([0.0, 5e-6, 1e-5, 1.5e-5, 2e-5])
    # Cosine over the next eight steps: halfway is the midpoint, the end is the minimum.
    assert SFT.learning_rate(8) == pytest.approx(2e-6 + 0.5 * (2e-5 - 2e-6))
    assert SFT.learning_rate(12) == pytest.approx(2e-6)
    assert SFT.learning_rate(500) == pytest.approx(2e-6)
    linear = LearningRateSchedule("linear", 1.0, decay_style="linear", decay_steps=4, min_learning_rate=0.2)
    assert [linear.learning_rate(step) for step in range(6)] == pytest.approx([1.0, 0.8, 0.6, 0.4, 0.2, 0.2])
    constant = LearningRateSchedule("flat", 3e-6, warmup_steps=3, initial_learning_rate=1e-6)
    assert constant.learning_rate(0) == pytest.approx(1e-6)
    assert constant.learning_rate(3) == constant.learning_rate(1000) == pytest.approx(3e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"name": " "}, "non-empty"),
        ({"peak_learning_rate": 0.0}, "positive"),
        ({"peak_learning_rate": math.inf}, "finite"),
        ({"min_learning_rate": 1.0}, "must not exceed the peak"),
        ({"warmup_steps": -1}, "non-negative integer"),
        ({"warmup_steps": True}, "non-negative integer"),
        ({"decay_style": "step"}, "decay_style must be one of"),
        ({"decay_style": "cosine"}, "needs positive decay_steps"),
        ({"decay_steps": 10}, "constant LearningRateSchedule takes no decay_steps"),
    ],
)
def test_schedule_rejects_invalid_values(values: dict[str, Any], message: str) -> None:
    arguments: dict[str, Any] = {"name": "schedule", "peak_learning_rate": 1e-5, **values}
    with pytest.raises(ValueError, match=message):
        LearningRateSchedule(**arguments)


@pytest.mark.unit
def test_a_job_continues_the_active_schedule_and_starts_another_at_step_zero() -> None:
    active = LearningRateScheduleState(SFT, completed_steps=6)
    # No request keeps the active schedule (or the backend's configured rate).
    assert resolve_learning_rate_schedule_state(active, None) is active
    assert resolve_learning_rate_schedule_state(None, None) is None
    # Selecting the active schedule again, as every retry and every restart does, continues it.
    assert resolve_learning_rate_schedule_state(active, SFT) is active
    # Another schedule starts fresh; the same curve under another name restarts it on purpose.
    assert resolve_learning_rate_schedule_state(active, RL) == LearningRateScheduleState(RL, 0)
    renamed = LearningRateSchedule.from_dict({**SFT.to_dict(), "name": "sft-again"})
    assert resolve_learning_rate_schedule_state(active, renamed) == LearningRateScheduleState(renamed, 0)

    assert active.learning_rates(3) == pytest.approx(tuple(SFT.learning_rate(step) for step in (6, 7, 8)))
    assert active.advanced(3) == LearningRateScheduleState(SFT, 9)
    assert LearningRateScheduleState.from_dict(active.advanced(3).to_dict()) == active.advanced(3)
    with pytest.raises(ValueError, match="must be a non-negative integer"):
        LearningRateScheduleState(SFT, -1)


@pytest.mark.unit
def test_a_schedule_with_unknown_or_missing_fields_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown or missing fields"):
        LearningRateSchedule.from_dict({**SFT.to_dict(), "unknown": 1})
    with pytest.raises(ValueError, match="unknown or missing fields"):
        LearningRateSchedule.from_dict({"name": "no-peak"})


@pytest.mark.unit
def test_the_parameters_take_part_in_the_job_identity() -> None:
    data = {"scenario": "math", "items": [["a", [1, 2], [1], [-0.1], 1.0]]}

    def identity(objective: str, schedule: LearningRateSchedule | None) -> str:
        parameters = {"objective": objective, "learning_rate_schedule": schedule and schedule.to_dict()}
        return job_id_for("stub", None, data, parameters)

    # A retry selects the same parameters: the same job.
    assert identity("sft", SFT) == identity("sft", SFT)
    # Another objective or schedule over the same rows is another job.
    assert identity("sft", None) != identity("sft", SFT)
    assert identity("sft", RL) != identity("sft", SFT)
    assert identity("other", SFT) != identity("sft", SFT)


def batch(name: str) -> JobData:
    return JobData(name, (policy_trajectory(f"s-{name}", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1"),))


def task(name: str) -> JobData:
    return JobData(name, (TaskSample(Path(name)),))


@pytest.mark.unit
def test_a_single_method_recipe_trains_every_job_with_its_default_objective() -> None:
    recipe = StagedRecipe(pipeline_stages=ONE_SAMPLE_JOBS)
    sft = {"objective": "sft"}
    assert recipe.parameters_by_kind("slime") == {"trajectory": sft, "task": sft}
    trainer = recipe_trainer(recipe, live_objects(), "scenario", memory_records("scenario"), root=STUB_ROOT)
    stage = trainer.pipeline.jobs
    assert stage.job_parameters(batch("b"), ()) == stage.job_parameters(task("t"), ()) == sft
    assert trainer.pipeline.context.job_parameters == {"trajectory": sft, "task": sft}


@pytest.mark.unit
def test_a_recipe_method_for_each_kind_reaches_the_component_through_the_default_build(tmp_path) -> None:
    class SupervisedThenPolicy(StagedRecipe):
        """Supervised trajectories with a warmup, then policy training on tasks with a lower rate."""

        def parameters_by_kind(self, algorithm_backend: str | None) -> Mapping[SampleKind, Mapping[str, Any]]:
            return {
                "trajectory": {"objective": "sft", "learning_rate_schedule": SFT.to_dict()},
                "task": {"objective": "rl-objective", "learning_rate_schedule": RL.to_dict()},
            }

    component = StubTrainingComponent()
    trainer = recipe_trainer(
        SupervisedThenPolicy(pipeline_stages=ONE_SAMPLE_JOBS),
        live_objects(component),
        "scenario",
        memory_records("scenario"),
        root=STUB_ROOT,
    )
    loop, stage = trainer.job_loop, trainer.pipeline.jobs
    assert loop is not None
    loop.submit(JobLoopState(component.base_start), batch("first"), stage.job_parameters(batch("first"), ()))
    finished = JobLoopState(component.base_start, finished_jobs=1, last_job=JobOutcome("j", "stub", "finished"))
    (tmp_path / "second").mkdir()
    task_files = loop.data_store.task_files
    digest = task_files.write("scenario", tmp_path / "second")
    second = JobData("second", (TaskSample(task_files.path("scenario", digest), files=TaskFiles("scenario", digest)),))
    loop.submit(finished, second, stage.job_parameters(second, ()))
    assert [job.parameters for job in component.submitted] == [
        {"objective": "sft", "learning_rate_schedule": SFT.to_dict()},
        {"objective": "rl-objective", "learning_rate_schedule": RL.to_dict()},
    ]


@pytest.mark.unit
def test_the_job_loop_refuses_a_value_that_is_no_training_component() -> None:
    with pytest.raises(TypeError, match="component must be a TrainingComponent"):
        JobLoop("sft", scenario="s")  # type: ignore[arg-type]
