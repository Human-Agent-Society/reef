"""AutoEnvScaling's Tinker algorithm: mean-centered advantages within each task's rollouts."""

from __future__ import annotations

import dataclasses

import pytest
from tests.support.trajectories import policy_trajectory

from recipes.beta.autoenvscaling.tinker import AutoEnvScalingAlgorithm, AutoEnvScalingTinkerObjective
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.tinker_backend.objectives import resolve_objective
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss

OBJECTIVE = "recipes.beta.autoenvscaling.tinker:AutoEnvScalingTinkerObjective"


def sample(task: str, index: int, reward: float) -> TrajectorySample:
    """One rollout's sample in the task group ``task``, as a task job's rollout makes it."""
    trajectory = policy_trajectory(f"{task}-{index}", (1, 2, 3), (1, 1), (-0.1, -0.2), reward, artifact_id="r1")
    return dataclasses.replace(trajectory, group_id=task)


@pytest.mark.unit
def test_a_task_job_names_the_objective_by_its_dotted_reference_on_tinker() -> None:
    algorithm = resolve_objective(OBJECTIVE)
    assert type(algorithm) is AutoEnvScalingAlgorithm
    assert (algorithm.name, algorithm.loss_family) == ("autoenvscaling", "importance_sampling")
    assert (algorithm.supports_multiple_epochs, algorithm.rollout_unit) == (False, "sample")
    # The job trains Tinker's importance-sampling loss, which the algorithm inherits, and score centering admits it.
    assert isinstance(algorithm, ImportanceSamplingLoss) and algorithm.loss_fn == "importance_sampling"


@pytest.mark.unit
def test_the_reference_of_older_deployment_files_and_stored_jobs_names_the_algorithm() -> None:
    # Deployment files and stored jobs hold the reference with the class's older name.
    assert AutoEnvScalingTinkerObjective is AutoEnvScalingAlgorithm
    renamed = resolve_objective("recipes.beta.autoenvscaling.tinker:AutoEnvScalingAlgorithm")
    assert type(renamed) is type(resolve_objective(OBJECTIVE))


@pytest.mark.unit
def test_the_objective_centers_rewards_within_each_task_group() -> None:
    groups = ((1.0, 0.0), (0.5, 0.5), (1.0, 0.9))
    samples = [
        sample(f"harbor-00000-{number:03d}", index, reward)
        for number, rewards in enumerate(groups)
        for index, reward in enumerate(rewards)
    ]
    signal = resolve_objective(OBJECTIVE).prepare_job(JobData("d", tuple(samples)), {})
    assert signal.action == "train" and signal.advantages is not None
    assert signal.advantages[:4] == (0.5, -0.5, 0.0, 0.0)
    # Partial credit: a reward of 0.9 against 1.0 is not scaled up to a full success against a full failure.
    assert signal.advantages[4:] == pytest.approx((0.05, -0.05))
    assert signal.metrics["constant_groups"] == 1


@pytest.mark.unit
def test_a_job_whose_groups_are_all_constant_is_skipped_and_keeps_the_step_count() -> None:
    tasks = ("harbor-00000-000", "harbor-00000-001")
    data = JobData("d", tuple(sample(task, index, 1.0) for task in tasks for index in range(2)))
    signal = resolve_objective(OBJECTIVE).prepare_job(data, {"steps": 3})
    assert signal.action == "skip" and signal.next_algorithm_state == {"steps": 3}
