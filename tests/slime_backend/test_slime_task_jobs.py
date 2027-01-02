"""Slime's task jobs: Harbor rollouts as the generate step of Slime's own loop, on the component's rollout group."""

from __future__ import annotations

import json
import math
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.execution.executor.placement import GpuBundles
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import LocalJobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.slime_backend import generated_results
from reef.train.slime_backend import rollout_group as rollout_group_module
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.jobs import DRIVER_ERROR_FILE
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.importance_sampling import ImportanceSamplingAlgorithm
from reef.train.slime_backend.objectives.native import TASK_ASYNC_ROLLOUT_PATH
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.rollout_group import SlimeRolloutGroup
from reef.train.slime_backend.rollout_state import (
    TASK_ROLLOUTS_FILE,
    TRAINED_GROUPS_FILE,
    RolloutCursorState,
    TaskBatch,
    TaskGroup,
    TaskJobSource,
    TaskPrompts,
    read_task_rollout_results_since,
)
from reef.train.task_rollouts import TooManyRolloutsFailedError
from tests.support import slime_stack
from tests.support.job_data import job_data_ref
from tests.support.slime_component import finished
from tests.support.slime_rollouts import read_task_rollout_results
from tests.support.slime_stack import Stack, batch_for, parameters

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
        assert record is not None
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


@contextmanager
def isolated_task_stack():
    """Each generated example owns fresh workers, storage and monkeypatches."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        stack, events, group = new_task_stack(root, patch)
        with closing(stack.component):
            yield root, stack, events, group, patch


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
def test_linked_tasks_keep_their_mount_and_fresh_reward_history_across_worker_reuse(tmp_path, task_stack):
    stack, events, group = task_stack
    stack.component.submit(task_job(stack, tmp_path / "first", count=2))
    first = finished(stack.component, "job-0")
    assert first.state == "finished", first.error

    # The second job shares the task name, but TaskImages keys on the link in the job's mounts.
    copied = task(tmp_path / "copied", "task-0")
    (tmp_path / "mounts").mkdir()
    (tmp_path / "mounts" / "partition").symlink_to(tmp_path / "copied")
    linked = tmp_path / "mounts" / "partition" / "task-0"
    data = job_data_ref(JobData("tasks", (copied,)))
    data = replace(data, reader=LocalJobData(data.path, (linked,)))
    group.queue_outcomes([(0, -2.0), (0, 0.0)])
    stack.component.submit(
        TrainingJob(
            "job-1",
            "slime",
            first.checkpoints[-1].path,
            data,
            {"objective": OBJECTIVE, "harbor": HARBOR},
            scenario="s",
        )
    )
    second = finished(stack.component, "job-1")
    assert second.state == "finished", second.error
    before, after = group.records
    assert [before["job_id"], after["job_id"]] == ["job-0", "job-1"]
    assert [name for name, _ in before["tasks"]] == ["task-0", "task-1"]
    assert after["tasks"] == [["task-0", str(linked)]]
    assert before["token"] != after["token"]
    assert first.metrics["rollout_rewards"] == {"task-0": [1.0, 1.0], "task-1": []}
    assert second.metrics["rollout_rewards"] == {"task-0": [-2.0, 0.0]}
    assert [read_json(stack.storage._record_path(i))["reward"] for i in range(2)] == [1.0, -1.0]
    assert events == ["sync", "generate:0", "release", "sync", "generate:1", "release"]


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
@pytest.mark.parametrize("prior,groups", [(0, 0), (0, 2), (1, 0), (2, 3)])
def test_no_group_can_train_on_singletons_or_failures_even_after_saved_steps(tmp_path, task_stack, prior, groups):
    stack, events, group = task_stack
    outcome = [(i, reward) for i in range(groups) for reward in (1.0, None)] or [(0, None)] * 2
    group.queue_outcomes(*([[(0, 1.0)] * 2] * prior), outcome)
    job = task_job(stack, tmp_path, count=2 * (prior + 1), save_interval=1)
    directory = stack.component.job_directory(job.job_id)
    if not prior:
        stack.component.submit(job)
        status = finished(stack.component, job.job_id)
        assert status.state == "failed" and status.error and "the sandbox did not start" in status.error
        assert not status.checkpoints
    else:
        directory.mkdir(parents=True)
        with pytest.raises(JobFailedWithMetricsError, match="no prompt group has 2 samples") as caught:
            stack.component.run(job, directory)
        failed = groups or 2
        scored = 2 * prior + groups
        assert caught.value.metrics == {
            "rollout_rewards": {f"task-{i}": [1.0] * scored if not i else [] for i in range(2 * (prior + 1))},
            "removed_rollouts": failed,
            "failed_rollouts": failed,
            "failed_by_cause": {"harness_error": failed},
            "scored_share": scored / (failed + scored),
            # This group returns outcomes without a model call, so no prompt repeats tokens.
            "reusable_prompt_tokens": 0,
            "recomputed_prompt_share": None,
            "trained_steps": prior,
        }
    assert [cp.step for cp in stack.component.saved(directory)] == list(range(1, prior + 1))
    assert stack.group.train_calls == [(i, f"rollout-data-{i}") for i in range(prior)]
    assert events == [event for i in range(prior + 1) for event in ("sync", f"generate:{i}", "release")]


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(st.integers(0, 3), st.integers(0, 1), st.integers(1, 4), st.booleans(), st.booleans())
@example(0, 0, 1, False, True)
@example(2, 0, 2, False, False)
@example(1, 0, 3, False, True)
@example(1, 1, 2, True, True)
def test_cumulative_failure_limit_is_inclusive_even_across_checkpoint_restarts(pairs, early, late, resume, exceed):
    before = 2 * pairs
    early = early if before else 0
    failed = early + late
    scored = before + 2
    total = scored + failed
    fraction = failed / total
    limit = math.nextafter(fraction, 0.0) if exceed else fraction
    # An earlier batch exactly at the combined failure rate would itself trip the lower limit.
    assume(not before or early / (before + early) <= limit)
    with isolated_task_stack() as (root, stack, events, group, patch):
        job = task_job(
            stack, root, count=4 if before else 2, save_interval=1, harbor_overrides={"max_failed_fraction": limit}
        )
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        if before:
            group.queue_outcomes([(0, 1.0)] * before + [(1, None)] * early)
            if resume:
                with patch.context() as stop:
                    stop.setattr(stack.component, "stopping", lambda _: len(stack.group.saved) == 1)
                    stack.component.run(job, directory)
                assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1]
        group.queue_outcomes([(0, 1.0)] * 2 + [(1, None)] * late)
        if exceed:
            with pytest.raises(TooManyRolloutsFailedError, match=f"{failed} of {total}") as caught:
                stack.component.run(job, directory)
            metrics = caught.value.metrics
            assert not (metrics.keys() & TooManyRolloutsFailedError.TRAINING_METRICS)
        else:
            metrics = stack.component.run(job, directory)
        trained = int(bool(before)) + int(not exceed)
        expected = {
            "rollout_rewards": {
                "task-0": [1.0] * scored,
                "task-1": [],
                **({"task-2": [], "task-3": []} if before else {}),
            },
            "removed_rollouts": failed,
            "failed_rollouts": failed,
            "failed_by_cause": {"harness_error": failed},
            "scored_share": scored / total,
            # This group returns outcomes without a model call, so no prompt repeats tokens.
            "reusable_prompt_tokens": 0,
            "recomputed_prompt_share": None,
            "trained_steps": trained,
        }
        assert (metrics if exceed else {k: metrics[k] for k in expected}) == expected
        assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == list(range(1, trained + 1))
        assert stack.group.train_calls == [(i, f"rollout-data-{i}") for i in range(trained)]
        assert events == [event for i in range(1 + bool(before)) for event in ("sync", f"generate:{i}", "release")]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(0, 3), st.booleans())
@example(1, False)
@example(0, True)
def test_driver_error_counts_the_trained_but_unpublished_step_only_after_async_train(saved, metrics):
    with isolated_task_stack() as (root, stack, events, group, patch):
        receiver, method = (stack.group, "async_pop_metrics") if metrics else (group, "generate")
        original = getattr(receiver, method)

        def fail(*args):
            if len(stack.group.saved) == saved:
                raise RuntimeError(f"{method} failed")
            return original(*args)

        patch.setattr(receiver, method, fail)
        job = task_job(stack, root, count=2 * (saved + 1), save_interval=1)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        with pytest.raises(RuntimeError, match=f"{method} failed"):
            stack.component.run(job, directory)
        trained = saved + int(metrics)
        assert [cp.step for cp in stack.component.saved(directory)] == list(range(1, saved + 1))
        assert stack.group.train_calls == [(i, f"rollout-data-{i}") for i in range(trained)]
        assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": trained}}
        assert events.count("release") == saved + 1


@pytest.mark.integration
@pytest.mark.parametrize("is_generated", [True, False])
def test_generated_boundary_counts_complete_rows_and_recovers_torn_tails(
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
            patch.setattr(generated_results, "check_rollout_failure_rate", die)
        else:
            patch.setattr(generated_results, "read_task_rollout_results_since", die_after_first_read(die))
        with pytest.raises(DriverDied):
            stack.component.run(job, directory)
    assert events == ["sync", "generate:0", "release"]
    assert not stack.group.train_calls
    assert len(read_task_rollout_results(directory)) == 2
    with (directory / TASK_ROLLOUTS_FILE).open("ab") as rows:
        rows.write(b'{"token": "t", "ta')
    events.clear()
    if is_generated:
        with pytest.raises(TooManyRolloutsFailedError, match="1 of 2") as caught:
            stack.component.run(job, directory)
        assert caught.value.metrics["trained_steps"] == 0 and events == []
    else:
        group.queue_outcomes([(0, 1.0), (0, 1.0)])
        # The two rollouts with rewards bring the fraction to 1 of 4, within the limit.
        assert stack.component.run(job, directory)["trained_steps"] == 1
        assert len(read_task_rollout_results(directory)) == 4
        assert events == ["sync", "generate:0", "release"]
        assert stack.group.train_calls == [(0, "rollout-data-0")]


def die_after_first_read(die):
    """The reader of the results, which calls ``die`` on its second call: the read after the rollout generated."""
    reads: list[int] = []

    def read(directory: Path, offset: int):
        reads.append(offset)
        return die() if len(reads) == 2 else read_task_rollout_results_since(directory, offset)

    return read


@pytest.mark.integration
def test_recovering_tasks_retry_catalog_publication_without_retraining_or_losing_scores(
    tmp_path, task_stack, monkeypatch
):
    stack, _, group = task_stack
    group.queue_outcomes([(0, -0.8), (0, -0.6), (1, None), (1, None)])
    job = task_job(stack, tmp_path, count=2)
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)

    def interrupt(*args, **kwargs):
        raise OSError("checkpoint catalog unavailable")

    restarted = Stack(tmp_path, start_rollout_id=1, loss_family=FAMILY, rollout_group=group, storage=stack.storage)
    for worker in (stack, restarted):
        # Jobs that require the optimizer state report a checkpoint only after its catalog write.
        worker.component.args.reef_load_optimizer_state = True
    with closing(restarted.component):
        with monkeypatch.context() as failure:
            failure.setattr(stack.storage, "complete", interrupt)
            # Both the initial save and the first attempt at recovery lose the catalog write.
            for worker in (stack, restarted):
                with pytest.raises(OSError, match="checkpoint catalog unavailable"):
                    worker.component.run(job, directory)
                assert not worker.component.saved(directory)
                assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 1}}
        assert stack.group.train_calls == [(0, "rollout-data-0")]
        metrics = restarted.component.run(job, directory)
        (checkpoint,) = restarted.component.saved(directory)
        assert checkpoint.metrics["rollout/raw_reward"] == pytest.approx(-0.7)
        assert metrics["rollout/raw_reward"] == pytest.approx(-0.7)
        assert read_json(stack.storage._record_path(0))["reward"] == pytest.approx(-0.7)
        assert restarted.group.train_calls == [] and len(group.records) == 1


@pytest.mark.integration
def test_resuming_tasks_skips_only_saved_rollouts_including_a_stop_before_generation(
    tmp_path, task_stack, monkeypatch
) -> None:
    stack, events, group = task_stack
    job = task_job(stack, tmp_path, count=4, save_interval=1)
    # An earlier Reef accepted this key of Tinker's rollouts for a Slime job; the job goes on without it.
    harbor = {**HARBOR, "step_deadline_seconds": 30}
    job = replace(job, parameters={**job.parameters, "harbor": harbor})
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)
    monkeypatch.setattr(stack.component, "stopping", lambda directory: True)
    assert stack.component.run(job, directory)["trained_steps"] == 0
    assert not (events or stack.group.train_calls or stack.component.saved(directory))
    # A driver stops after its first checkpoint, one of the job's two rollouts.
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
    assert events == ["sync", "generate:0", "release", "sync", "generate:1", "release"]
    assert len(read_task_rollout_results(directory)) == 4


class OverlappingRolloutGroup(TaskRolloutGroup):
    """Stand in for the serving engines of a job whose rollouts overlap training.

    Two batches of groups run at a time. ``order`` picks the position of the next group to finish among the running
    ones. The rows of every started group are written when it starts, so they come before the batch that trains it.
    Task ``task-N`` has the reward ``N``. Every ``sync`` publishes the next weight version.
    """

    def __init__(self, events: list[str], root: Path) -> None:
        super().__init__(events, root)
        self.version = 0
        self.order: Any = lambda running: 0
        self.token = ""
        self.cursor = RolloutCursorState()
        self.running: list[tuple[str, str, int, int]] = []
        self.started = 0
        self.trained: list[str] = []

    def sync(self, actor_group) -> None:
        super().sync(actor_group)
        self.version += 1

    def weight_version(self) -> int:
        return self.version

    def start_groups(self, source: TaskJobSource) -> None:
        batch_size = 2
        total = math.ceil(len(source.tasks) / batch_size) * batch_size
        prompts = TaskPrompts([name for name, _ in source.tasks], seed=0)
        room = 2 * batch_size - len(self.running)
        left = total - self.cursor.finished(len(prompts)) - len(self.running)
        if min(room, left) <= 0:
            return
        batch, _ = self.cursor.next_batch(prompts, min(room, left), shuffle=False)
        with open(Path(source.job_directory) / TASK_ROLLOUTS_FILE, "a", encoding="utf-8") as results:
            for prompt_id, name in batch:
                self.running.append((prompt_id, name, self.started, self.version))
                for _ in range(2):
                    row = {
                        "token": source.token,
                        "task": name,
                        "group_index": self.started,
                        "reward": float(name.removeprefix("task-")),
                        "assembled": True,
                        "error": "",
                    }
                    results.write(json.dumps(row) + "\n")
                self.started += 1

    def generate(self, rollout_id: int) -> str:
        self.events.append(f"generate:{rollout_id}")
        record = read_json(self.root / DATASET_FILE)
        assert record is not None
        source = TaskJobSource.from_record(record)
        if source.token != self.token:
            assert source.cursor_state is not None
            self.token, self.cursor, self.running = source.token, source.cursor_state, []
        self.start_groups(source)
        groups = []
        for _ in range(2):
            prompt_id, name, index, version = self.running.pop(self.order(len(self.running)))
            self.cursor.finish(prompt_id, status="completed")
            # A group that ran across an update has tokens of both weights.
            groups.append(TaskGroup(prompt_id, name, index, tuple(sorted({version, self.version}))))
        self.start_groups(source)
        TaskBatch(source.token, rollout_id, tuple(groups), self.cursor.to_record()).write(Path(source.job_directory))
        self.trained.extend(group.task for group in groups)
        return f"rollout-data-{rollout_id}"


@contextmanager
def overlapping_stack():
    with isolated_task_stack() as (root, stack, events, _, patch):
        group = OverlappingRolloutGroup(events, stack.root)
        stack.component.rollout_group = group
        stack.args.rollout_function_path = TASK_ASYNC_ROLLOUT_PATH
        stack.args.colocate = stack.args.offload_rollout = False
        stack.args.flush_cache_interval = 1
        yield root, stack, group, patch


def trained_rows(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / TRAINED_GROUPS_FILE).read_text().splitlines()]


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.integers(2, 9), st.integers(1, 3), st.lists(st.integers(0, 3), min_size=12, max_size=12), st.data())
def test_overlapping_rollouts_train_every_group_once_across_a_restart(count, interval, picks, data):
    with overlapping_stack() as (root, stack, group, patch):
        order = iter(picks)
        group.order = lambda running: min(next(order, 0), running - 1)
        job = task_job(stack, root, count=count, save_interval=interval)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        total = math.ceil(count / 2)
        stop_after = data.draw(st.integers(0, total // interval), label="checkpoints before the restart")
        patch.setattr(stack.component, "stopping", lambda _: len(stack.group.saved) >= stop_after)
        stack.component.run(job, directory)
        saved = stack.component.saved(directory)
        # Groups of steps after the last checkpoint train again, on weights that never saw them.
        kept = group.trained[: 2 * (saved[-1].step if saved else 0)]
        patch.setattr(stack.component, "stopping", lambda _: False)
        group.trained.clear()
        metrics = stack.component.run(job, directory)
        assert metrics["trained_steps"] == total
        names = [f"task-{index}" for index in range(count)]
        assert sorted(kept + group.trained) == sorted(names + names[: 2 * total - count])
        for checkpoint in stack.component.saved(directory):
            cursor = SlimeStart.read(Path(checkpoint.path)).rollout_cursor
            assert cursor is not None
            assert RolloutCursorState.from_record(cursor).finished(count) == 2 * checkpoint.step


@pytest.mark.integration
def test_overlapping_steps_report_the_rewards_and_the_weights_of_their_own_groups() -> None:
    with overlapping_stack() as (root, stack, group, _):
        # task-0 is slow: the other groups train first.
        group.order = lambda running: min(1, running - 1)
        job = task_job(stack, root, count=6, save_interval=1)
        stack.component.submit(job)
        status = finished(stack.component, job.job_id)
        assert status.state == "finished", status.error
        assert group.trained == ["task-1", "task-2", "task-3", "task-4", "task-5", "task-0"]
        assert [checkpoint.metrics["rollout/raw_reward"] for checkpoint in status.checkpoints] == [1.5, 3.5, 2.5]
        rows = trained_rows(stack.component.job_directory(job.job_id))
        assert [(row["step"], row["task"], row["weights_steps"]) for row in rows] == [
            (1, "task-1", [0]),
            (1, "task-2", [0]),
            (2, "task-3", [0, 1]),
            (2, "task-4", [0, 1]),
            (3, "task-5", [0, 2]),
            (3, "task-0", [0, 2]),
        ]
        assert [checkpoint.metrics["rollout/weights_age_max"] for checkpoint in status.checkpoints] == [0, 1, 2]


@pytest.mark.integration
@pytest.mark.parametrize("torn", ["", '{"step": 3, "rol'])
def test_a_step_that_trains_again_replaces_its_old_record_of_groups(torn) -> None:
    with overlapping_stack() as (root, stack, group, patch):
        job = task_job(stack, root, count=8, save_interval=2)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        train = stack.group.async_train

        def die_at_step_four(rollout_id, *args, **kwargs):
            if rollout_id == 3:
                raise RuntimeError("the workers died")
            return train(rollout_id, *args, **kwargs)

        with patch.context() as failure:
            failure.setattr(stack.group, "async_train", die_at_step_four)
            with pytest.raises(RuntimeError, match="the workers died"):
                stack.component.run(job, directory)
        # The step that failed has no rows.
        assert [row["step"] for row in trained_rows(directory)] == [1, 1, 2, 2, 3, 3]
        with (directory / TRAINED_GROUPS_FILE).open("a") as rows:
            rows.write(torn)
        # The groups of step 3 finish in another order this time.
        group.order = lambda running: running - 1
        stack.component.run(job, directory)
        rows = trained_rows(directory)
        assert [row["step"] for row in rows] == [1, 1, 2, 2, 3, 3, 4, 4]
        assert sorted(row["task"] for row in rows) == [f"task-{index}" for index in range(8)]


@pytest.mark.integration
def test_a_recovered_overlapping_rollout_publishes_its_cursor_without_training_again() -> None:
    with overlapping_stack() as (root, stack, group, patch):
        group.order = lambda running: min(1, running - 1)
        job = task_job(stack, root, count=6, save_interval=1)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)

        def interrupt(*args, **kwargs):
            raise OSError("checkpoint catalog unavailable")

        with patch.context() as failure:
            failure.setattr(stack.storage, "complete", interrupt)
            with pytest.raises(OSError, match="checkpoint catalog unavailable"):
                stack.component.run(job, directory)
        restarted = Stack(root, start_rollout_id=1, loss_family=FAMILY, rollout_group=group, storage=stack.storage)
        restarted.args.rollout_function_path = TASK_ASYNC_ROLLOUT_PATH
        with closing(restarted.component):
            restarted.component.run(job, directory)
            assert sorted(group.trained) == [f"task-{index}" for index in range(6)]
            assert [step for step, _ in restarted.group.train_calls] == [1, 2]


@pytest.mark.integration
def test_an_overlapping_job_publishes_each_checkpoint_with_its_cursor() -> None:
    with overlapping_stack() as (root, stack, _, _):
        job = task_job(stack, root, count=6, save_interval=1)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        published: dict[int, int] = {}

        def publish(job_id, checkpoint) -> None:
            cursor = SlimeStart.read(Path(checkpoint.path)).rollout_cursor
            assert cursor is not None
            published[checkpoint.step] = RolloutCursorState.from_record(cursor).finished(6)

        stack.component.publish_checkpoint = publish
        stack.component.run(job, directory)
        assert published == {1: 2, 2: 4, 3: 6}


@pytest.mark.integration
def test_a_step_counts_as_trained_when_its_record_of_groups_fails() -> None:
    with overlapping_stack() as (root, stack, _, patch):
        job = task_job(stack, root, count=4)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)

        def full_disk(*args, **kwargs):
            raise OSError("no space left")

        patch.setattr("reef.train.slime_backend.generated_results.GeneratedResults.record_groups", full_disk)
        with pytest.raises(OSError, match="no space left"):
            stack.component.run(job, directory)
        error = read_json(directory / DRIVER_ERROR_FILE)
        assert error is not None and error["metrics"]["trained_steps"] == 1


@pytest.mark.integration
def test_a_new_task_job_continues_the_plan_of_its_start_checkpoint_or_refuses() -> None:
    with overlapping_stack() as (root, stack, group, patch):
        group.order = lambda running: min(1, running - 1)
        job = task_job(stack, root, count=6, save_interval=1)

        def run(job_id: str, start: str, step: int) -> Path:
            directory = stack.component.job_directory(job_id)
            directory.mkdir(parents=True, exist_ok=True)
            options = {**job.parameters, "resume_step": step}
            stack.component.run(replace(job, job_id=job_id, start=start, parameters=options), directory)
            return directory

        with pytest.raises(ValueError, match="records no rollout cursor"):
            run("refused", job.start, 1)
        patch.setattr(stack.component, "stopping", lambda _: len(stack.group.saved) == 2)
        start = stack.component.saved(run("first", job.start, 0))[-1].path
        patch.setattr(stack.component, "stopping", lambda _: False)
        assert group.trained == ["task-1", "task-2", "task-3", "task-4"]
        for step, message in (
            (1, "records 4 finished task groups, not the 2 of 1 steps"),
            (4, "resume_step 4 exceeds the plan of 3 rollouts"),
        ):
            with pytest.raises(ValueError, match=message):
                run("refused", start, step)
        assert len(group.trained) == 4
        run("continued", start, 2)
        assert sorted(group.trained) == [f"task-{index}" for index in range(6)]


@pytest.mark.integration
def test_a_new_synchronous_task_job_skips_the_rollouts_before_its_resume_step(tmp_path, task_stack) -> None:
    stack, events, group = task_stack
    job = task_job(stack, tmp_path, count=6)
    stack.component.submit(replace(job, parameters={**job.parameters, "resume_step": 2}))
    status = finished(stack.component, job.job_id)
    assert status.state == "finished", status.error
    assert [record["skip_rollouts"] for record in group.records] == [2]
    assert [event for event in events if event.startswith("generate")] == ["generate:0"]
    assert [checkpoint.step for checkpoint in status.checkpoints] == [3]


@pytest.mark.integration
def test_rejected_task_submissions_leave_the_identifier_available_for_a_valid_retry(tmp_path, task_stack) -> None:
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
    job = replace(task_job(stack, tmp_path, count=2), job_id="j")
    stack.args.group_rm = True
    with pytest.raises(ValueError, match="--group-rm"):
        stack.component.submit(job)
    assert not events and not stack.group.train_calls
    stack.args.group_rm = False
    stack.component.submit(job)
    status = finished(stack.component, "j")
    assert status.state == "finished", status.error
    assert status.metrics["trained_steps"] == 1
    assert events == ["sync", "generate:0", "release"]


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
def test_objective_family_validation_does_not_reserve_capacity_or_prepare_workers(tmp_path) -> None:
    stack = Stack(tmp_path, loss_family="importance_sampling")
    with closing(stack.component):
        job = TrainingJob(
            "j",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0)),
            parameters(f"{__name__}:ElsewhereObjective"),
            scenario="s",
        )
        with pytest.raises(ValueError, match="'importance_sampling', not 'only-on-another-backend'"):
            stack.component.submit(job)
        stack.component.check_job(replace(job, parameters=parameters(f"{__name__}:ImportanceSamplingObjective")))
        assert not stack.group.train_calls and not stack.group.saved
        assert not stack.component.job_directory("j").exists()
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


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 120), st.booleans(), st.booleans())
@example(30, True, True)
def test_session_health_rechecks_the_attached_actor_pair_after_a_failure(timeout, manager_fails, owner_fails):
    with pytest.MonkeyPatch.context() as patch:
        manager = session_actor()
        owner = session_actor()
        startup = SimpleNamespace(manager=manager, serving=None)
        group = SlimeRolloutGroup(startup, colocated=True, router_url="http://router:3000")
        calls = []

        def get(errors, **options):
            assert options == {"timeout": timeout}
            calls.append(errors)
            for error in errors:
                if error:
                    raise error

        patch.setattr(
            rollout_group_module.ray,
            "get_actor",
            lambda *a, **k: pytest.fail("a replacement session cannot attest to this one"),
        )
        patch.setattr(rollout_group_module.ray, "get", get)
        with pytest.raises(RuntimeError, match="holds no serving owner"):
            group.check_health(timeout)
        assert not calls
        startup.serving = owner
        group.check_health(timeout)
        failures = [
            RuntimeError("the manager died") if manager_fails else None,
            RuntimeError("the owner died") if owner_fails else None,
        ]
        manager.__ray_ready__, owner.__ray_ready__ = [session_actor(error).__ray_ready__ for error in failures]
        first = next(filter(None, failures), None)
        with pytest.raises(RuntimeError, match=str(first)) if first else nullcontext():
            group.check_health(timeout)
        assert calls == [[None, None], failures]


# Fixes: 492b3e5c4, 61624ef29
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(-12, 12), st.integers(-12, 12), st.sampled_from([(None, None), (0.0, 0.0), (None, 1.0)]))
@example(-3, 0, (None, None))
@example(1, 1, (None, 1.0))
@example(0.8, 0.6, (0.0, 0.0))
def test_generated_task_jobs_train_with_only_the_scored_rewards_in_the_checkpoint(left, right, extra):
    with isolated_task_stack() as (root, stack, _, group, patch):
        batches = [(-0.8, -0.6, None, None), (-0.7, -0.6, -0.6, -0.5), (float(left), float(right), *extra)]
        scored = [[score for score in batch if score is not None] for batch in batches]
        expected = [math.fsum(batch) / len(batch) for batch in scored]
        # The workers' zero-filled means would rank the first two checkpoints in reverse order.
        worker_means = iter(math.fsum(batch) / 4 for batch in scored)
        patch.setattr(stack.group, "async_pop_metrics", lambda: [{"rollout/raw_reward": next(worker_means)}])
        for batch in batches:
            group.queue_outcomes([(index // 2, score) for index, score in enumerate(batch)])
        job = task_job(stack, root, count=6, save_interval=1)
        stack.component.submit(job)
        status = finished(stack.component, job.job_id)
        assert status.state == "finished", status.error
        assert stack.group.train_calls == [(i, f"rollout-data-{i}") for i in range(3)]
        assert status.metrics["rollout_samples"] == sum(map(len, scored))
        assert status.metrics["removed_rollouts"] == 2 + extra.count(None)
        assert status.metrics["rollout/raw_reward"] == pytest.approx(expected[-1])
        assert [checkpoint.metrics["rollout/raw_reward"] for checkpoint in status.checkpoints] == pytest.approx(
            expected
        )
        assert [read_json(stack.storage._record_path(i))["reward"] for i in range(3)] == pytest.approx(expected)
        reservation = stack.storage.validate_capacity()["reservation_bytes"]
        stack.storage.config = RetentionSettings(
            policy="best_reward", max_storage_bytes=reservation + 4, min_free_space_bytes=0
        )
        assert stack.storage.validate_capacity()["delete"] == [0]


# Fixes: a9e8ef75a
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sampled_from([ValueError, OSError, RuntimeError, SystemExit, KeyboardInterrupt]), st.booleans())
@example(SystemExit, True)
@example(KeyboardInterrupt, True)
def test_the_rollout_failure_survives_an_attempt_to_release_colocated_engines(kind, release_fails):
    with isolated_task_stack() as (root, stack, events, group, patch):
        failure = kind("generation stopped")

        def generate(rollout_id):
            assert rollout_id == stack.component.next_rollout_id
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
        interrupted = not issubclass(kind, Exception)
        assert group.generation_interrupted is interrupted
        assert events == (["sync"] if interrupted else ["sync", "release"])
        assert not stack.group.train_calls


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.booleans(), st.sampled_from([None, "lease-1", "lease-other"]), st.integers(1, 120))
@example(True, "lease-1", 120)
@example(True, "lease-other", 120)
@example(False, "lease-1", 120)
def test_closing_after_interrupted_generation_kills_manager_and_marks_colocated_session(
    colocated, lease, timeout
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        expected_dirty = colocated and lease in (None, "lease-1")
        events: list[tuple[Any, ...]] = []
        serving_file = tmp_path / rollout_group_module.SERVING_FILE
        record = {"session": "rollout:abc", "lease": "lease-1", "config_digest": "d" * 64}
        write_json(serving_file, record)
        manager = SimpleNamespace(detach_training=SimpleNamespace(remote=lambda: events.append(("detach_manager",))))
        startup: SimpleNamespace = SimpleNamespace(
            manager=manager,
            args=SimpleNamespace(rollout_cleanup_timeout=timeout),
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
            lease=lease,
        )
        group.mark_generation_interrupted()
        group.close()

        assert events == [
            ("kill", manager, True),
            ("close", True, None, min(timeout, rollout_group_module.INTERRUPTED_DETACH_TIMEOUT_S)),
        ]
        assert group.manager is None
        assert read_json(serving_file) == ({**record, "needs_dispose": True} if expected_dirty else record)


@pytest.mark.property
@pytest.mark.parametrize("timeouts", [set(), {"owner"}, {"manager"}, {"manager", "owner"}])
def test_dispose_serving_still_stops_owner_when_manager_dispose_times_out(monkeypatch, timeouts) -> None:
    events: list[tuple[str, str]] = []
    actors = {"rollout:s": "manager", "rollout:s:serving": "owner"}

    def make_actor(label: str) -> Any:
        def dispose(timeout_s: float) -> str:
            events.append(("dispose", label))
            assert timeout_s == 5.0
            if label in timeouts:
                raise TimeoutError(f"{label} busy")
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

    first = "manager" if "manager" in timeouts else "owner"
    with pytest.raises(TimeoutError, match=f"{first} busy") if timeouts else nullcontext():
        rollout_group_module.dispose_serving("rollout:s", 5.0)

    assert events == [
        ("dispose", "manager"),
        ("kill", "manager"),
        ("dispose", "owner"),
        ("kill", "owner"),
    ]
