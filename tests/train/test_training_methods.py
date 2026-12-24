"""The recipe's parameters of each job."""

from __future__ import annotations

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
from reef.control.trainers.job_loop import JobLoopState
from reef.protocol.samples import SampleKind, TaskFiles, TaskSample
from reef.protocol.training.job_data import JobData, JobOutcome
from reef.train.learning_rate import LearningRateSchedule

SFT = LearningRateSchedule("sft", 2e-5, warmup_steps=4, decay_style="cosine", decay_steps=8, min_learning_rate=2e-6)
RL = LearningRateSchedule("rl", 1e-6, warmup_steps=2)
#: The staged recipe's stages with jobs of one sample.
ONE_SAMPLE_JOBS = PipelineSettings.from_setting(
    {"jobs": {"config": {"job_samples": 1}}}, spec=StagedRecipe.pipeline_spec(), environ={}
)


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
    stage = trainer.pipeline.classic_recipe.jobs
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
    loop, stage = trainer.job_loop, trainer.pipeline.classic_recipe.jobs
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
