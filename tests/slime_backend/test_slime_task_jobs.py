"""Slime's task jobs: Harbor rollouts as the generate step of Slime's own loop, on the component's rollout group."""

from __future__ import annotations

import json
import math
from contextlib import closing, nullcontext
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support import slime_stack
from tests.support.job_data import job_data_ref
from tests.support.slime_component import finished
from tests.support.slime_stack import Stack, batch_for, parameters

from reef.execution.executor.placement import GpuBundles
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import LocalJobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.slime_backend import rollout_group as rollout_group_module
from reef.train.slime_backend import runner as runner_module
from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.jobs import DRIVER_ERROR_FILE, ROLLOUT_FILE
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.importance_sampling import ImportanceSamplingAlgorithm
from reef.train.slime_backend.reef_adapters.training_job.storage import RetentionSettings
from reef.train.slime_backend.rollout_group import SlimeRolloutGroup
from reef.train.slime_backend.rollout_state import (
    TASK_ROLLOUTS_FILE,
    TaskJobSource,
    read_task_rollout_results,
    read_task_rollout_results_since,
)
from reef.train.task_rollouts import TooManyRolloutsFailedError

OBJECTIVE = "slime_dataset"
FAMILY = "reef.train.slime_backend.objectives.native:SlimeNativeAlgorithm"
HARBOR = {"sandbox": "modal", "concurrency": 4}


class TaskRolloutGroup(SlimeRolloutGroup):
    """Stand in for the serving engines and write the rollout manager's result records.

    ``events`` receives the engine calls in order. ``root`` locates the task source.
    ``records`` collects the task source read on each generate call.
    ``outcomes`` is an initially empty queue of rollouts in the order to generate them.
    Each rollout is an ordered sequence of trial pairs and may be empty.
    Repeated pairs are allowed. A pair holds a nonnegative integer group index and a reward.
    A finite float reward, including zero, produces an assembled result.
    A reward of None reports a trial that did not produce a score or an assembled result.
    """

    def __init__(self, events: list[str], root: Path) -> None:
        super().__init__(SimpleNamespace(manager=None), colocated=True, router_url="http://router:3000")
        self.events = events
        self.root = root
        self.outcomes: list[tuple[tuple[int, float | None], ...]] = []
        self.records: list[dict[str, Any]] = []

    def queue_outcomes(self, *outcomes: list[tuple[int, float | None]]) -> None:
        """Validate all trial pairs, then append a copy of each rollout to the queue."""
        for outcome in outcomes:
            for group_index, reward in outcome:
                if type(group_index) is not int or group_index < 0:
                    raise ValueError("A trial group index must be a nonnegative integer.")
                if reward is not None and (type(reward) is not float or not math.isfinite(reward)):
                    raise ValueError("A trial reward must be a finite float or None.")
        self.outcomes.extend(tuple(outcome) for outcome in outcomes)

    def sync(self, actor_group) -> None:
        self.events.append("sync")

    def release(self) -> None:
        self.events.append("release")

    def generate(self, rollout_id: int) -> str:
        """Remove the first queued rollout, write its results, and return ``rollout-data-{rollout_id}``.

        If the queue is empty, write two trials in group 0, each with reward 1.0.
        """
        self.events.append(f"generate:{rollout_id}")
        record = read_json(self.root / DATASET_FILE)
        self.records.append(record)
        source = TaskJobSource.from_record(record)
        outcome = self.outcomes.pop(0) if self.outcomes else ((0, 1.0), (0, 1.0))
        with open(Path(source.job_directory) / TASK_ROLLOUTS_FILE, "a", encoding="utf-8") as results:
            for group_index, reward in outcome:
                assembled = reward is not None
                result = {
                    "token": source.token,
                    "task": source.tasks[0][0],
                    "group_index": group_index,
                    "reward": reward,
                    "assembled": assembled,
                    "error": "" if assembled else "the sandbox did not start",
                }
                results.write(json.dumps(result) + "\n")
        return f"rollout-data-{rollout_id}"

    def close(self) -> None:
        self.events.append("close")


def task(root: Path, name: str) -> TaskSample:
    path = root / name
    path.mkdir(parents=True)
    return TaskSample(path, metadata={"task": {"name": name}})


@pytest.fixture
def task_stack(tmp_path, monkeypatch):
    """A Slime component on the slime family, with a fake rollout group."""

    stack, events, group = new_task_stack(tmp_path, monkeypatch)
    with closing(stack.component):
        yield stack, events, group


def new_task_stack(tmp_path, monkeypatch):
    original = slime_stack.worker_args

    def worker_args(tmp_path, **overrides):
        return original(
            tmp_path,
            **{
                "loss_family": "slime",
                "loss_type": "policy_loss",
                "compute_advantages_and_returns": True,
                "rollout_batch_size": 2,
                **overrides,
            },
        )

    monkeypatch.setattr(slime_stack, "worker_args", worker_args)
    events: list[str] = []
    group = TaskRolloutGroup(events, tmp_path)
    stack = Stack(
        tmp_path,
        loss_family=FAMILY,
        rollout_group=group,
        rank_metrics=[{"rollout/raw_reward": 0.25}],
        hf_checkpoint=str(tmp_path / "model"),
    )
    group.root = stack.root
    return stack, events, group


def task_job(
    stack: Stack,
    root: Path,
    *,
    count: int = 3,
    save_interval: int | None = None,
    harbor_overrides: dict[str, Any] | None = None,
) -> TrainingJob:
    tasks = tuple(task(root / "tasks", f"task-{index}") for index in range(count))
    harbor = {**HARBOR, **(harbor_overrides or {})}
    job_parameters: dict[str, Any] = {"objective": OBJECTIVE, "harbor": harbor}
    if save_interval is not None:
        job_parameters["save_interval"] = save_interval
    return TrainingJob(
        "job-0", "slime", stack.start, job_data_ref(JobData("tasks", tasks)), job_parameters, scenario="s"
    )


@pytest.mark.integration
def test_a_task_job_runs_slimes_loop_over_its_tasks_and_reports_their_rewards(tmp_path, task_stack) -> None:
    from reef.train.slime_backend.reef_adapters.worker_hooks import OPTIMIZER_UPDATES_METRIC

    stack, events, group = task_stack
    stack.group.rank_metrics = [{"rollout/raw_reward": 0.25, OPTIMIZER_UPDATES_METRIC: 1}]
    job = task_job(stack, tmp_path, count=3)
    stack.component.submit(job)
    status = finished(stack.component, "job-0")
    assert status.state == "finished", status.error
    # Three tasks in batches of two: two rollouts of Slime's own sequence, so the last wraps to the first task.
    assert events == [event for rollout in range(2) for event in ("sync", f"generate:{rollout}", "release")]
    assert stack.group.train_calls == [(rollout, f"rollout-data-{rollout}") for rollout in range(2)]
    assert status.metrics["task_rollouts"] == 2
    assert [Path(checkpoint.path).name for checkpoint in status.checkpoints] == ["rollout_1"]
    # The rollout manager reads how to run Harbor from the record, which holds no training method.
    record = group.records[0]
    assert [name for name, _ in record["tasks"]] == ["task-0", "task-1", "task-2"]
    assert (record["skip_rollouts"], record["harbor"]["sandbox"]) == (0, "modal")
    assert status.metrics["rollout_rewards"] == {"task-0": [1.0] * 4, "task-1": [], "task-2": []}
    assert (status.metrics["rollout_samples"], status.metrics["removed_rollouts"]) == (4, 0)
    assert status.metrics["failed_by_cause"] == {}
    assert status.metrics["trained_steps"] == 2
    assert OPTIMIZER_UPDATES_METRIC not in status.metrics
    assert all(OPTIMIZER_UPDATES_METRIC not in checkpoint.metrics for checkpoint in status.checkpoints)


@pytest.mark.integration
def test_the_next_task_job_on_the_same_workers_runs_only_its_own_tasks(tmp_path, task_stack) -> None:
    stack, events, group = task_stack
    stack.component.submit(task_job(stack, tmp_path / "first", count=2))
    first = finished(stack.component, "job-0")
    assert first.state == "finished", first.error
    following = task_job(stack, tmp_path / "second", count=1)
    stack.component.submit(replace(following, job_id="job-1", start=first.checkpoints[-1].path))
    second = finished(stack.component, "job-1")
    assert second.state == "finished", second.error

    assert [(record["job_id"], [name for name, _ in record["tasks"]]) for record in group.records] == [
        ("job-0", ["task-0", "task-1"]),
        ("job-1", ["task-0"]),
    ]
    assert group.records[0]["token"] != group.records[1]["token"]
    # Both jobs name a task task-0. Each job reports only the rewards of its own rollouts.
    assert first.metrics["rollout_rewards"] == {"task-0": [1.0, 1.0], "task-1": []}
    assert second.metrics["rollout_rewards"] == {"task-0": [1.0, 1.0]}
    assert events == ["sync", "generate:0", "release", "sync", "generate:1", "release"]


@pytest.mark.integration
def test_a_task_reached_through_a_link_keeps_the_path_of_its_link(tmp_path, task_stack) -> None:
    # A launcher links copied task files into the directory of the job's mounts, and gives the job that path
    # (LocalJobData). Prepared task images name each task by it (TaskImages.for_task), not by the copy's real path.
    stack, _, group = task_stack
    copied = task(tmp_path / "copied", "task-0")
    (tmp_path / "mounts").mkdir()
    (tmp_path / "mounts" / "partition").symlink_to(tmp_path / "copied")
    linked = tmp_path / "mounts" / "partition" / "task-0"
    data = job_data_ref(JobData("tasks", (copied,)))
    data = replace(data, reader=LocalJobData(data.path, (linked,)))
    job = TrainingJob("job-0", "slime", stack.start, data, {"objective": OBJECTIVE, "harbor": HARBOR}, scenario="s")
    stack.component.submit(job)
    status = finished(stack.component, "job-0")
    assert status.state == "finished", status.error
    assert group.records[0]["tasks"] == [["task-0", str(linked)]]


@pytest.mark.integration
def test_a_group_left_with_two_samples_trains_with_the_others_removed(tmp_path, task_stack) -> None:
    stack, _, group = task_stack
    group.queue_outcomes([(0, 1.0), (0, 1.0), (1, None), (1, 1.0)])
    stack.component.submit(task_job(stack, tmp_path, count=2))
    status = finished(stack.component, "job-0")
    assert status.state == "finished", status.error
    assert (status.metrics["rollout_samples"], status.metrics["removed_rollouts"]) == (3, 1)


@pytest.mark.integration
def test_finite_checkpoint_reward_does_not_depend_on_trial_order(tmp_path, task_stack):
    from fractions import Fraction

    stack, _, group = task_stack
    # Check cancellation of opposite extreme values alongside genuine overflow of a
    # naive sum. Fraction computes the exact average of each finite binary input.
    batches = [
        (1e308, 1e308, None, None),
        (-1e308, -1e308, None, None),
        (1e308, 0.0, None, None),
        *sorted(set(permutations((1e308, 1e308, -1e308, -1e308)))),
    ]
    expected = []
    for scores in batches:
        group.queue_outcomes([(i // 2, score) for i, score in enumerate(scores)])
        scored = [Fraction(value) for value in scores if value is not None]
        expected.append(float(sum(scored) / len(scored)))
    stack.component.submit(task_job(stack, tmp_path, count=2 * len(batches), save_interval=1))
    status = finished(stack.component, "job-0")
    assert status.state == "finished", status.error
    assert status.metrics["rollout/raw_reward"] == expected[-1]
    assert [checkpoint.metrics["rollout/raw_reward"] for checkpoint in status.checkpoints] == expected
    assert [read_json(stack.storage._record_path(i))["reward"] for i in range(len(batches))] == expected


@pytest.mark.integration
def test_checkpoint_rewards_compare_scored_trials_and_keep_scored_zeros(tmp_path, task_stack, monkeypatch) -> None:
    stack, _, group = task_stack
    group.queue_outcomes(
        [(0, -0.8), (0, -0.6), (1, None), (1, None)],
        [(0, -0.7), (0, -0.6), (1, -0.6), (1, -0.5)],
        [(0, 0.8), (0, 0.6), (1, 0.0), (1, 0.0)],
    )
    worker_means = iter([-0.35, -0.6, 0.35])
    monkeypatch.setattr(stack.group, "async_pop_metrics", lambda: [{"rollout/raw_reward": next(worker_means)}])
    stack.component.submit(task_job(stack, tmp_path, count=6, save_interval=1))
    status = finished(stack.component, "job-0")
    assert status.state == "finished", status.error
    scores = [checkpoint.metrics["rollout/raw_reward"] for checkpoint in status.checkpoints]
    assert scores == pytest.approx([-0.7, -0.6, 0.35])
    assert status.metrics["rollout/raw_reward"] == pytest.approx(0.35)
    retention_scores = [read_json(stack.storage._record_path(i))["reward"] for i in range(3)]
    assert retention_scores == pytest.approx([-0.7, -0.6, 0.35])
    # Fit the latest pair, one older pair, and the reservation for a new pair.
    reservation = stack.storage.validate_capacity()["reservation_bytes"]
    stack.storage.config = RetentionSettings(
        policy="best_reward", max_storage_bytes=reservation + 4, min_free_space_bytes=0
    )
    assert stack.storage.validate_capacity()["delete"] == [0]


@pytest.mark.integration
@pytest.mark.parametrize(
    "outcome",
    [
        [(0, None), (0, None)],
        # A group of one sample has advantage 0 with Slime's group baseline.
        [(0, 1.0), (0, None), (1, 1.0), (1, None)],
    ],
)
def test_a_rollout_with_no_group_to_train_fails_the_job_before_the_workers_train(
    tmp_path, task_stack, outcome
) -> None:
    stack, events, group = task_stack
    group.queue_outcomes(outcome)
    stack.component.submit(task_job(stack, tmp_path, count=2))
    status = finished(stack.component, "job-0")
    assert status.state == "failed" and "the sandbox did not start" in status.error
    assert stack.group.train_calls == [] and not status.checkpoints
    # The engines released their memory first.
    assert events == ["sync", "generate:0", "release"]


@pytest.mark.integration
def test_a_rollout_over_max_failed_fraction_fails_before_training_with_metrics(tmp_path, task_stack) -> None:
    stack, events, group = task_stack
    # Group 0 still has 2 assembled samples, so check_rollout_can_train would allow it.
    group.queue_outcomes([(0, 1.0), (0, 1.0), (1, None)])
    job = task_job(stack, tmp_path, count=2, harbor_overrides={"max_failed_fraction": 0.25})
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    with pytest.raises(TooManyRolloutsFailedError, match="1 of 3") as caught:
        stack.component.run(job, directory)
    assert stack.group.train_calls == []
    assert events == ["sync", "generate:0", "release"]
    metrics = caught.value.metrics
    assert metrics == {
        "rollout_rewards": {"task-0": [1.0, 1.0], "task-1": []},
        "removed_rollouts": 1,
        "failed_rollouts": 1,
        "failed_by_cause": {"harness_error": 1},
        "scored_share": 2 / 3,
        "trained_steps": 0,
    }
    assert not (metrics.keys() & TooManyRolloutsFailedError.TRAINING_METRICS)


@pytest.mark.integration
def test_max_failed_fraction_uses_cumulative_rollouts_across_batches(tmp_path, task_stack) -> None:
    stack, _, group = task_stack
    # Batch 1: 4 scored. Batch 2: 2 scored + 2 failed (50% of batch 2, 25% of all 8 rollouts <= 0.30).
    group.queue_outcomes([(0, 1.0), (0, 1.0), (1, 1.0), (1, 1.0)], [(0, 1.0), (0, 1.0), (1, None), (1, None)])
    job = task_job(stack, tmp_path, count=4, harbor_overrides={"max_failed_fraction": 0.3})
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    metrics = stack.component.run(job, directory)
    assert len(stack.group.train_calls) == 2
    assert metrics["trained_steps"] == 2
    assert metrics["failed_rollouts"] == 2


@pytest.mark.integration
def test_max_failed_fraction_refuses_later_batch_with_trained_steps_and_cumulative_metrics(
    tmp_path, task_stack
) -> None:
    stack, _, group = task_stack
    # Batch 1: 2 scored (saves step 1). Batch 2: 2 scored + 3 failed (3/7 > 0.40).
    group.queue_outcomes([(0, 1.0), (0, 1.0)], [(0, 1.0), (0, 1.0), (1, None), (1, None), (1, None)])
    job = task_job(stack, tmp_path, count=4, save_interval=1, harbor_overrides={"max_failed_fraction": 0.4})
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    with pytest.raises(TooManyRolloutsFailedError, match="3 of 7") as caught:
        stack.component.run(job, directory)
    assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1]
    assert caught.value.metrics == {
        "rollout_rewards": {"task-0": [1.0, 1.0, 1.0, 1.0], "task-1": [], "task-2": [], "task-3": []},
        "removed_rollouts": 3,
        "failed_rollouts": 3,
        "failed_by_cause": {"harness_error": 3},
        "scored_share": 4 / 7,
        "trained_steps": 1,
    }


@pytest.mark.integration
def test_a_later_rollout_with_no_group_to_train_reports_the_steps_trained_before(tmp_path, task_stack) -> None:
    stack, _, group = task_stack
    # Batch 1 trains and saves step 1. No rollout of batch 2 gives a sample.
    group.queue_outcomes([(0, 1.0), (0, 1.0)], [(0, None), (0, None)])
    job = task_job(stack, tmp_path, count=4, save_interval=1)
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    with pytest.raises(JobFailedWithMetricsError, match="no prompt group has 2 samples") as caught:
        stack.component.run(job, directory)
    assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1]
    assert caught.value.metrics == {
        "rollout_rewards": {"task-0": [1.0, 1.0], "task-1": [], "task-2": [], "task-3": []},
        "removed_rollouts": 2,
        "failed_rollouts": 2,
        "failed_by_cause": {"harness_error": 2},
        "scored_share": 0.5,
        "trained_steps": 1,
    }


@pytest.mark.integration
def test_an_ordinary_loop_failure_after_a_step_records_trained_steps(tmp_path, task_stack, monkeypatch) -> None:
    stack, _, group = task_stack
    original_generate = group.generate

    def fail_on_second(rollout_id: int) -> str:
        if rollout_id == 1:
            raise RuntimeError("generate exploded")
        return original_generate(rollout_id)

    monkeypatch.setattr(group, "generate", fail_on_second)
    job = task_job(stack, tmp_path, count=4, save_interval=1)
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="generate exploded"):
        stack.component.run(job, directory)
    assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1]
    assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 1}}


@pytest.mark.integration
def test_metrics_collection_failure_after_async_train_records_trained_steps(tmp_path, task_stack, monkeypatch) -> None:
    stack, _, _ = task_stack

    def fail_pop_metrics():
        raise RuntimeError("metrics pop failed")

    monkeypatch.setattr(stack.group, "async_pop_metrics", fail_pop_metrics)
    job = task_job(stack, tmp_path, count=4, save_interval=1)
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="metrics pop failed"):
        stack.component.run(job, directory)
    assert stack.component.saved(directory) == ()
    assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 1}}


@pytest.mark.integration
@pytest.mark.parametrize("is_generated", [True, False])
def test_a_resumed_job_is_refused_first_only_for_a_rollout_that_was_generated(
    tmp_path, task_stack, monkeypatch, is_generated
) -> None:
    """The first driver dies after a rollout with failures: after it records the rollout's result count, or before.

    Before that record, a resumed driver cannot tell the rows from those of a rollout that did not finish."""
    stack, events, group = task_stack
    job = task_job(stack, tmp_path, count=2, harbor_overrides={"max_failed_fraction": 0.4})
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)
    group.queue_outcomes([(0, 1.0), (0, None)])

    class DriverDied(BaseException):
        """The end of the driver, which records nothing."""

    def die(*arguments, **options):
        raise DriverDied

    with monkeypatch.context() as patch:
        if is_generated:
            patch.setattr(runner_module, "check_rollout_failure_rate", die)
        else:
            patch.setattr(runner_module, "read_task_rollout_results_since", die_after_first_read(die))
        with pytest.raises(DriverDied):
            stack.component.run(job, directory)
    events.clear()
    if is_generated:
        with pytest.raises(TooManyRolloutsFailedError, match="1 of 2") as caught:
            stack.component.run(job, directory)
        assert caught.value.metrics["trained_steps"] == 0 and events == []
    else:
        group.queue_outcomes([(0, 1.0), (0, 1.0)])
        # The two rollouts with rewards bring the fraction to 1 of 4, within the limit.
        assert stack.component.run(job, directory)["trained_steps"] == 1


def die_after_first_read(die):
    """The reader of the results, which calls ``die`` on its second call: the read after the rollout generated."""
    reads: list[int] = []

    def read(directory: Path, offset: int):
        reads.append(offset)
        return die() if len(reads) == 2 else read_task_rollout_results_since(directory, offset)

    return read


@pytest.mark.integration
def test_a_resumed_job_trains_after_a_driver_that_died_during_a_row(tmp_path, task_stack) -> None:
    stack, _, _ = task_stack
    job = task_job(stack, tmp_path, count=2)
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)
    (directory / TASK_ROLLOUTS_FILE).write_text('{"token": "t", "ta')
    assert stack.component.run(job, directory)["trained_steps"] == 1
    assert len(read_task_rollout_results(directory)) == 2


@pytest.mark.integration
def test_max_failed_fraction_includes_rollouts_from_earlier_resumed_driver(tmp_path, task_stack, monkeypatch) -> None:
    stack, _, group = task_stack
    job = task_job(stack, tmp_path, count=4, save_interval=1, harbor_overrides={"max_failed_fraction": 0.4})
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)
    # First driver: 2 scored, 1 failed (1/3 <= 0.40).
    group.queue_outcomes([(0, 1.0), (0, 1.0), (1, None)])
    monkeypatch.setattr(stack.component, "stopping", lambda directory: len(stack.group.saved) == 1)
    stack.component.run(job, directory)
    assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1]
    # Second driver: 2 scored, 2 failed (cumulative 3/7 > 0.40).
    monkeypatch.setattr(stack.component, "stopping", lambda directory: False)
    group.queue_outcomes([(0, 1.0), (0, 1.0), (1, None), (1, None)])
    with pytest.raises(TooManyRolloutsFailedError, match="3 of 7") as caught:
        stack.component.run(job, directory)
    assert caught.value.metrics["trained_steps"] == 1
    assert caught.value.metrics["failed_rollouts"] == 3
    assert caught.value.metrics["failed_by_cause"] == {"harness_error": 3}


@pytest.mark.integration
def test_a_slime_job_reports_zero_trained_steps_when_stopped_before_training(
    tmp_path, task_stack, monkeypatch
) -> None:
    stack, events, _ = task_stack
    job = task_job(stack, tmp_path, count=2)
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    monkeypatch.setattr(stack.component, "stopping", lambda directory: True)
    metrics = stack.component.run(job, directory)
    assert metrics["trained_steps"] == 0
    assert events == [] and stack.group.train_calls == []


@pytest.mark.integration
@pytest.mark.parametrize("failure", [RuntimeError, SystemExit, KeyboardInterrupt])
def test_failed_generation_releases_engines_and_keeps_the_original_error(tmp_path, task_stack, monkeypatch, failure):
    stack, events, group = task_stack

    def generate(rollout_id):
        assert rollout_id == stack.component.next_rollout_id
        raise failure("generation stopped")

    def release():
        events.append("release")
        raise RuntimeError("release failed")

    monkeypatch.setattr(group, "generate", generate)
    monkeypatch.setattr(group, "release", release)
    job = task_job(stack, tmp_path)
    with pytest.raises(failure, match="generation stopped"):
        stack.component.run_slime_loop(job, tmp_path, 0, 1, None)
    if issubclass(failure, Exception):
        assert events == ["sync", "release"]
        assert not group.generation_interrupted
    else:
        assert events == ["sync"]
        assert group.generation_interrupted
    assert not stack.group.train_calls


@pytest.mark.integration
def test_a_failed_recovery_reports_the_step_that_the_workers_hold(tmp_path, task_stack, monkeypatch) -> None:
    stack, _, _ = task_stack
    job = task_job(stack, tmp_path, count=4, save_interval=1)
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    # A restart stopped the job after Megatron saved its first rollout and before the job recorded the checkpoint.
    write_json(directory / ROLLOUT_FILE, {"rollout_id": 0, "step": 1})
    stack.component.loaded_rollout_id = 0

    def fail_to_complete(job_id: str, rollout_id: int, *, reward: float | None) -> None:
        raise OSError("the disk is full")

    monkeypatch.setattr(stack.component.storage, "complete", fail_to_complete)
    with pytest.raises(OSError, match="the disk is full"):
        stack.component.run(job, directory)
    assert stack.component.saved(directory) == ()
    assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 1}}


@pytest.mark.integration
def test_a_resumed_task_job_skips_the_rollouts_it_saved(tmp_path, task_stack, monkeypatch) -> None:
    stack, _, group = task_stack
    job = task_job(stack, tmp_path, count=4, save_interval=1)
    # An earlier Reef accepted this key of Tinker's rollouts for a Slime job; the job goes on without it.
    harbor = {**HARBOR, "step_deadline_seconds": 30}
    job = replace(job, parameters={**job.parameters, "harbor": harbor})
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)
    # The first driver stops after its first checkpoint, one of the job's two rollouts.
    monkeypatch.setattr(stack.component, "stopping", lambda directory: len(stack.group.saved) == 1)
    stack.component.run(job, directory)
    assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1]
    first_token = group.records[0]["token"]
    monkeypatch.setattr(stack.component, "stopping", lambda directory: False)
    group.records.clear()
    stack.group.train_calls.clear()
    metrics = stack.component.run(job, directory)
    # The data source skips the saved rollout's tasks, under the new driver's token.
    assert [record["skip_rollouts"] for record in group.records] == [1]
    assert group.records[0]["token"] != first_token
    assert [rollout for rollout, _ in stack.group.train_calls] == [1]
    assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1, 2]
    assert metrics["rollout_samples"] == 4, "both drivers' rollouts report"
    assert metrics["trained_steps"] == 2


@pytest.mark.integration
def test_a_task_checkpoint_keeps_its_score_after_an_interrupted_save(tmp_path, task_stack, monkeypatch) -> None:
    stack, _, group = task_stack
    group.queue_outcomes([(0, -0.8), (0, -0.6), (1, None), (1, None)])
    job = task_job(stack, tmp_path, count=2)
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)

    def interrupt(*args, **kwargs) -> None:
        raise OSError("checkpoint catalog unavailable")

    with monkeypatch.context() as failure:
        failure.setattr(stack.storage, "complete", interrupt)
        with pytest.raises(OSError, match="checkpoint catalog unavailable"):
            stack.component.run(job, directory)

    # A new driver loads the checkpoint that the first driver's workers saved.
    restarted = Stack(tmp_path, start_rollout_id=1, loss_family=FAMILY, rollout_group=group, storage=stack.storage)
    try:
        metrics = restarted.component.run(job, directory)
        (checkpoint,) = restarted.component.saved(directory)
        assert checkpoint.metrics["rollout/raw_reward"] == pytest.approx(-0.7)
        assert metrics["rollout/raw_reward"] == pytest.approx(-0.7)
        assert read_json(stack.storage._record_path(0))["reward"] == pytest.approx(-0.7)
        assert restarted.group.train_calls == []
    finally:
        restarted.component.close()


@pytest.mark.integration
def test_a_task_job_is_checked_at_submit(tmp_path, task_stack) -> None:
    stack, events, _ = task_stack
    add = task(tmp_path / "a", "add")
    method = {"objective": OBJECTIVE}
    for items, job_parameters, message in (
        ((add,), method, "needs the harbor parameter"),
        ((add, *batch_for(0).samples), {**method, "harbor": HARBOR}, "both trajectories and tasks"),
        ((add, task(tmp_path / "b", "add")), {**method, "harbor": HARBOR}, "distinct names"),
        ((add,), {**method, "harbor": {"rollouts_per_task": 2}}, r"takes no \['rollouts_per_task'\]"),
        ((add,), {"objective": "sft", "harbor": HARBOR}, "needs the 'slime' loss family, not 'sft'"),
        ((add,), {**method, "harbor": HARBOR, "scheduling": {"shuffle": True}}, "remove learning_rate_schedule"),
        (
            (add,),
            {
                **method,
                "harbor": HARBOR,
                "learning_rate_schedule": {"name": "warmup", "peak_learning_rate": 1e-5, "warmup_steps": 2},
            },
            "remove learning_rate_schedule",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            stack.component.submit(
                TrainingJob(
                    "j",
                    "slime",
                    stack.component.base_start,
                    job_data_ref(JobData("d", items)),
                    job_parameters,
                    scenario="s",
                )
            )
    assert events == []


@pytest.mark.integration
def test_slimes_options_that_cannot_work_refuse_a_task_job_at_submit(tmp_path, task_stack) -> None:
    stack, events, _ = task_stack
    stack.args.group_rm = True
    with pytest.raises(ValueError, match="--group-rm"):
        stack.component.submit(task_job(stack, tmp_path))
    assert events == []


class ImportanceSamplingObjective(ImportanceSamplingAlgorithm):
    """A method that a deployment provides, on the importance_sampling family of its base."""

    name = "test-importance-sampling"

    def prepare_job(self, data, state):
        raise AssertionError("a checked job prepares nothing")


class ElsewhereObjective(SlimeAlgorithm):
    """A method by reference whose loss family Slime's built-ins do not name: the workers import its own class."""

    name = "elsewhere"
    loss_family = "only-on-another-backend"
    loss_type = "policy_loss"

    def validate_specific_args(self, args, source):
        pass

    def prepare_job(self, data, state):
        raise AssertionError("a refused job prepares nothing")


@pytest.mark.integration
def test_a_job_names_an_objective_whose_loss_family_slime_trains(tmp_path) -> None:
    stack = Stack(tmp_path, loss_family="importance_sampling")
    try:
        # A provided method's family, importance_sampling, is Slime's too. It trains trajectories.
        stack.component.check_job(
            TrainingJob(
                "j",
                "slime",
                stack.component.base_start,
                job_data_ref(batch_for(0)),
                parameters(f"{__name__}:ImportanceSamplingObjective"),
                scenario="s",
            )
        )
        # Its family is its own class; these workers train another family.
        with pytest.raises(ValueError, match="'importance_sampling', not 'only-on-another-backend'"):
            stack.component.submit(
                TrainingJob(
                    "j",
                    "slime",
                    stack.component.base_start,
                    job_data_ref(batch_for(0)),
                    parameters(f"{__name__}:ElsewhereObjective"),
                    scenario="s",
                )
            )
    finally:
        stack.component.close()
    plan = stack.storage.validate_capacity()
    assert not plan["blocked"], plan["reasons"]


class FakeManager:
    """The rollout manager's Ray handle: each remote call records its name."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def __getattr__(self, name: str) -> Any:
        manager = self

        class Method:
            def remote(self, *args: Any) -> str:
                manager.events.append(name)
                return name

        return Method()


class ActorGroup:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def update_weights(self) -> None:
        self.events.append("update_weights")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("colocated", "synced", "released"),
    [
        # Colocated engines take back their weights' memory, then their KV cache, around Slime's weight transfer.
        (True, ["onload_weights", "update_weights", "onload_kv"], ["offload"]),
        # Engines on their own GPUs keep their memory.
        (False, ["update_weights"], []),
    ],
)
def test_serving_memory_and_placements_survive_multiple_rollouts_before_driver_detach(
    monkeypatch, colocated, synced, released
):
    events: list[str] = []
    monkeypatch.setattr(rollout_group_module.ray, "get", lambda value: value)

    closes = []
    startup = SimpleNamespace(
        manager=FakeManager(events),
        placements={"actor": ("pg", [0, 1], [0, 1]), "critic": None, "rollout": ("pg", [0, 1], [0, 1])},
        close=lambda *, failed: closes.append(failed),
    )
    group = SlimeRolloutGroup(startup, colocated=colocated, router_url="http://router:3000")
    for rollout in range(3):
        assert group.placements["actor"] == GpuBundles("pg", [0, 1], [0, 1]) and group.placements["critic"] is None
        group.sync(ActorGroup(events))
        assert group.generate(rollout) == "generate"
        group.release()
        assert events == [*synced, "generate", *released] * (rollout + 1)
        assert not closes
    group.close()
    # Slime's failure cleanup detaches the driver while preserving the session.
    assert closes == [True]


def session_actor(error: Exception | None = None) -> SimpleNamespace:
    """An actor of the serving session. Its ready call gives ``error``, which the test's ``ray.get`` raises."""
    return SimpleNamespace(__ray_ready__=SimpleNamespace(remote=lambda: error))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("manager", "owner", "refusal"),
    [
        (session_actor(), session_actor(), None),
        (session_actor(RuntimeError("the manager died")), session_actor(), "the manager died"),
        (session_actor(), session_actor(RuntimeError("the owner died")), "the owner died"),
        # Slime owns no engines of this session.
        (session_actor(), None, "holds no serving owner"),
    ],
)
def test_the_session_passes_its_check_while_the_manager_and_the_owner_of_its_start_run(
    monkeypatch, manager, owner, refusal
) -> None:
    def get(errors: list[Exception | None], timeout: float) -> None:
        assert timeout == 30.0
        for error in errors:
            if error is not None:
                raise error

    # A later session with the same actor names runs, and does not stand in for the one that the driver attached to.
    monkeypatch.setattr(rollout_group_module.ray, "get_actor", lambda name, namespace: session_actor())
    monkeypatch.setattr(rollout_group_module.ray, "get", get)
    startup = SimpleNamespace(manager=manager, serving=owner)
    group = SlimeRolloutGroup(startup, colocated=True, router_url="http://router:3000")
    with nullcontext() if refusal is None else pytest.raises(RuntimeError, match=refusal):
        group.check_health(30.0)


# Fixes: 492b3e5c4, 61624ef29
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(-12, 12), st.integers(-12, 12), st.booleans())
@example(-3, 0, True)
def test_generated_task_jobs_train_with_only_the_scored_rewards_in_the_checkpoint(left, right, failed):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        stack, _, group = new_task_stack(root, patch)
        with closing(stack.component):
            rewards = [float(left), float(right), *([None, None] if failed else [0.0, 0.0])]
            group.queue_outcomes([(index // 2, score) for index, score in enumerate(rewards)])
            job = task_job(stack, root, count=2)
            stack.component.submit(job)
            status = finished(stack.component, job.job_id)
            assert status.state == "finished", status.error
            assert stack.group.train_calls == [(0, "rollout-data-0")]
            expected = (left + right) / (2 if failed else 4)
            assert status.metrics["rollout/raw_reward"] == expected
            assert read_json(stack.storage._record_path(0))["reward"] == expected


# Fixes: a9e8ef75a
@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.sampled_from([ValueError, OSError, RuntimeError]), st.booleans())
def test_the_rollout_failure_survives_an_attempt_to_release_colocated_engines(kind, release_fails):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        stack, events, group = new_task_stack(root, patch)
        with closing(stack.component):
            failure = kind("generation stopped")

            def generate(rollout_id):
                raise failure

            def release():
                events.append("release")
                if release_fails:
                    raise RuntimeError("cannot release")

            patch.setattr(group, "generate", generate)
            patch.setattr(group, "release", release)
            with pytest.raises(kind) as caught:
                stack.component.run_slime_loop(task_job(stack, root), root, 0, 1, None)
            assert caught.value is failure
            assert events == ["sync", "release"]
            assert not stack.group.train_calls


@pytest.mark.unit
@pytest.mark.parametrize(
    ("colocated", "record_lease", "expected_dirty"),
    [(True, "lease-1", True), (True, "lease-other", False), (False, "lease-1", False)],
    ids=["colocated-matching-lease", "colocated-other-lease", "separate-matching-lease"],
)
def test_closing_after_interrupted_generation_kills_manager_and_marks_colocated_session(
    tmp_path, monkeypatch, colocated, record_lease, expected_dirty
) -> None:
    events: list[tuple[Any, ...]] = []
    serving_file = tmp_path / rollout_group_module.SERVING_FILE
    record = {"session": "rollout:abc", "lease": record_lease, "config_digest": "d" * 64}
    write_json(serving_file, record)
    manager = SimpleNamespace(detach_training=SimpleNamespace(remote=lambda: events.append(("detach_manager",))))
    startup = SimpleNamespace(
        manager=manager,
        args=SimpleNamespace(rollout_cleanup_timeout=120),
        close=lambda *, failed: events.append(
            ("close", failed, startup.manager, startup.args.rollout_cleanup_timeout)
        ),
    )
    monkeypatch.setattr(
        rollout_group_module.ray,
        "kill",
        lambda actor, no_restart: events.append(("kill", actor, no_restart)),
    )
    group = SlimeRolloutGroup(
        startup,
        colocated=colocated,
        router_url="http://router:3000",
        serving_file=serving_file,
        lease="lease-1",
    )
    group.mark_generation_interrupted()
    group.close()

    assert events == [
        ("kill", manager, True),
        ("close", True, None, rollout_group_module.INTERRUPTED_DETACH_TIMEOUT_S),
    ]
    assert group.manager is None
    assert read_json(serving_file) == ({**record, "needs_dispose": True} if expected_dirty else record)


@pytest.mark.unit
def test_dispose_serving_still_stops_owner_when_manager_dispose_times_out(monkeypatch) -> None:
    events: list[tuple[str, str]] = []
    actors = {"rollout:s": "manager", "rollout:s:serving": "owner"}

    def make_actor(label: str) -> Any:
        def dispose(timeout_s: float) -> str:
            events.append(("dispose", label))
            if label == "manager":
                raise TimeoutError("manager busy")
            return "ok"

        return SimpleNamespace(dispose=SimpleNamespace(remote=dispose), label=label)

    handles = {name: make_actor(label) for name, label in actors.items()}
    monkeypatch.setattr(rollout_group_module.ray, "get_actor", lambda name, namespace: handles[name])
    monkeypatch.setattr(rollout_group_module.ray, "get", lambda value, timeout=None: value)
    monkeypatch.setattr(
        rollout_group_module.ray,
        "kill",
        lambda actor, no_restart: events.append(("kill", actor.label)),
    )

    with pytest.raises(TimeoutError, match="manager busy"):
        rollout_group_module.dispose_serving("rollout:s", 5.0)

    assert events == [
        ("dispose", "manager"),
        ("kill", "manager"),
        ("dispose", "owner"),
        ("kill", "owner"),
    ]
