"""Dataset jobs: Slime rolls a prompt dataset out, rewards and trains it with its own loop, on the serving session."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support import slime_stack
from tests.support.job_data import job_data_ref
from tests.support.slime_component import finished
from tests.support.slime_stack import Stack, batch_for

from reef.core.training_request import TrainingRequest
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.dataset import DATASET_FILE, DatasetSettings
from reef.train.slime_backend.jobs import ROLLOUT_FILE, continued_rollout_id
from reef.train.slime_backend.objectives.native import (
    DATASET_SOURCE_PATH,
    SLIME_SYNC_ROLLOUT_PATH,
    SlimeNativeAlgorithm,
)
from reef.train.slime_backend.rollout_group import SlimeRolloutGroup

OBJECTIVE = "slime_dataset"
FAMILY = "reef.train.slime_backend.objectives.native:SlimeNativeAlgorithm"


class DatasetRolloutGroup(SlimeRolloutGroup):
    """The serving session's engines: each rollout records when it synced, generated and released."""

    def __init__(self, events: list[str], *, rollouts_per_epoch: int, root: Path) -> None:
        super().__init__(SimpleNamespace(manager=None), colocated=True, router_url="http://router:3000")
        self.events = events
        self.per_epoch = rollouts_per_epoch
        self.root = root
        # The data source's record when each rollout generated.
        self.records: list[dict[str, Any]] = []

    def sync(self, actor_group) -> None:
        self.events.append("sync")

    def release(self) -> None:
        self.events.append("release")

    def rollouts_per_epoch(self) -> int:
        return self.per_epoch

    def generate(self, rollout_id: int) -> str:
        self.events.append(f"generate:{rollout_id}")
        self.records.append(read_json(self.root / DATASET_FILE))
        return f"rollout-data-{rollout_id}"

    def close(self) -> None:
        self.events.append("close")


def dataset_stack(
    tmp_path: Path, *, rollouts_per_epoch: int = 4, **overrides: object
) -> tuple[Stack, list[str], DatasetRolloutGroup]:
    events: list[str] = []
    group = DatasetRolloutGroup(events, rollouts_per_epoch=rollouts_per_epoch, root=tmp_path / "save")
    stack = Stack(
        tmp_path,
        loss_family=FAMILY,
        rollout_group=group,
        rank_metrics=[{"rollout/raw_reward": 0.25, "train/pg_loss": -0.1}],
        loss_family_override="slime",
        **overrides,
    )
    group.root = stack.root
    return stack, events, group


def dataset_job(
    stack: Stack,
    job_id: str,
    *,
    path: str = "/data/prompts.jsonl",
    epochs: int = 1,
    save_interval: int | None = 2,
) -> TrainingJob:
    parameters: dict[str, Any] = {
        "objective": OBJECTIVE,
        "dataset": {"path": path, "epochs": epochs},
    }
    if save_interval is not None:
        parameters["save_interval"] = save_interval
    return TrainingJob(
        job_id, "slime", stack.start, job_data_ref(JobData(f"data-{job_id}", ())), parameters, scenario="s"
    )


@pytest.fixture
def dataset_args(monkeypatch):
    """Stack's workers, started with the slime family instead of sft."""

    original = slime_stack.worker_args

    def worker_args(tmp_path, loss_family_override=None, **overrides):
        args = original(tmp_path, **overrides)
        if loss_family_override is not None:
            args.loss_family = loss_family_override
            args.loss_type = "policy_loss"
            args.compute_advantages_and_returns = True
        return args

    monkeypatch.setattr(slime_stack, "worker_args", worker_args)


@pytest.mark.unit
def test_dataset_settings_read_the_job_parameter() -> None:
    assert DatasetSettings.from_parameters({"dataset": {"path": "/d.jsonl"}}) == DatasetSettings(Path("/d.jsonl"), 1)
    assert DatasetSettings.from_parameters({"dataset": {"path": "/d.jsonl", "epochs": 3}}).epochs == 3
    for value, message in (
        (None, "an object with path"),
        ({"path": "/d.jsonl", "shuffle": True}, "an object with path"),
        ({"path": ""}, "non-empty string"),
        ({"path": "d.jsonl"}, "absolute path"),
        ({"path": "/d.jsonl", "epochs": 0}, "positive int"),
        ({"path": "/d.jsonl", "epochs": True}, "positive int"),
    ):
        with pytest.raises(ValueError, match=message):
            DatasetSettings.from_parameters({"dataset": value})


@pytest.mark.unit
def test_the_slime_family_serves_the_dataset_and_leaves_the_advantages_to_slime() -> None:
    family = SlimeNativeAlgorithm()
    args = Namespace(data_source_path="slime.data.data_source.RolloutDataSourceWithBuffer")
    family.configure_backend_args(args)
    assert args.data_source_path == DATASET_SOURCE_PATH
    with pytest.raises(ValueError, match="remove --data-source-path"):
        family.configure_backend_args(Namespace(data_source_path="my.source.Source"))
    family.validate_specific_args(native_args(), "test")
    with pytest.raises(RuntimeError, match="needs Slime's advantages"):
        family.validate_specific_args(Namespace(compute_advantages_and_returns=False), "test")


def native_args(**overrides: Any) -> Namespace:
    """Slime options that the slime family accepts: Slime's rollout function, and 2 steps of 4 samples per rollout."""
    values = {
        "loss_type": "policy_loss",
        "compute_advantages_and_returns": True,
        "advantage_estimator": "grpo",
        "use_critic": False,
        "rollout_function_path": SLIME_SYNC_ROLLOUT_PATH,
        "rollout_batch_size": 4,
        "n_samples_per_prompt": 2,
        "global_batch_size": 4,
    }
    return Namespace(**{**values, **overrides})


@pytest.mark.unit
@pytest.mark.parametrize(("estimator", "use_critic"), [("ppo", False), ("ppo", True), ("grpo", True)])
def test_native_job_options_reject_a_critic(estimator, use_critic) -> None:
    args = native_args(advantage_estimator=estimator, use_critic=use_critic)
    with pytest.raises(RuntimeError, match=r"cannot train a critic.*--advantage-estimator grpo"):
        SlimeNativeAlgorithm().validate_backend_args(args)


@pytest.mark.unit
@pytest.mark.parametrize("global_batch_size", [6, 12, 17])
def test_native_job_options_reject_rollouts_that_the_steps_do_not_divide(global_batch_size) -> None:
    # Dataset jobs and task jobs: 4 prompts of 4 samples make 16 samples, and Slime would drop those after the last
    # full step.
    args = native_args(rollout_batch_size=4, n_samples_per_prompt=4, global_batch_size=global_batch_size)
    with pytest.raises(ValueError, match=rf"--global-batch-size \({global_batch_size}\) must divide.*\(16\)"):
        SlimeNativeAlgorithm().validate_backend_args(args)
    # Reef cannot know the sample count of another rollout function before the rollout.
    args.rollout_function_path = "my.rollout"
    SlimeNativeAlgorithm().validate_backend_args(args)


@pytest.mark.unit
def test_a_checkpoint_of_a_rollout_that_reported_no_reward_has_no_reward_for_retention(tmp_path, dataset_args) -> None:
    stack, _, _ = dataset_stack(tmp_path)
    stack.group.rank_metrics = [{"train/pg_loss": -0.1}]
    try:
        stack.component.submit(dataset_job(stack, "job-0"))
        assert finished(stack.component, "job-0").state == "finished"
        # A reward of 0 would rank the checkpoint among the scored ones under the best_reward policy.
        assert read_json(stack.storage._record_path(1))["reward"] is None
    finally:
        stack.component.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rank_metrics", "expected_reward"),
    [
        ({"rollout/rewards": 0.3}, 0.3),
        ({"rollout/raw_reward": None, "rollout/rewards": 0.3}, 0.3),
        ({"rollout/raw_reward": 0.0}, 0.0),
        ({"rollout/rewards": 0.0}, 0.0),
    ],
)
def test_a_checkpoint_keeps_the_reward_that_its_rollout_reported(
    tmp_path, dataset_args, rank_metrics, expected_reward
) -> None:
    stack, _, _ = dataset_stack(tmp_path)
    stack.group.rank_metrics = [rank_metrics]
    try:
        stack.component.submit(dataset_job(stack, "job-0"))
        assert finished(stack.component, "job-0").state == "finished"
        # A reported reward, 0 included, is the checkpoint's reward; only a missing one gives none.
        assert read_json(stack.storage._record_path(1))["reward"] == expected_reward
    finally:
        stack.component.close()


@pytest.mark.unit
def test_a_dataset_job_trains_slimes_own_rollouts_and_saves_every_interval(tmp_path, dataset_args) -> None:
    stack, events, group = dataset_stack(tmp_path)
    try:
        stack.component.submit(dataset_job(stack, "job-0"))
        status = finished(stack.component, "job-0")
        assert status.state == "finished", status.error
        # Four rollouts of Slime's own sequence: sync, generate, release, train.
        assert events == [event for rollout in range(4) for event in ("sync", f"generate:{rollout}", "release")]
        assert stack.group.train_calls == [(rollout, f"rollout-data-{rollout}") for rollout in range(4)]
        # A checkpoint every two rollouts; its step counts the job's rollouts, with the rollout's reward.
        assert [(checkpoint.step, Path(checkpoint.path).name) for checkpoint in status.checkpoints] == [
            (2, "rollout_1"),
            (4, "rollout_3"),
        ]
        assert status.checkpoints[-1].metrics["rollout/raw_reward"] == 0.25
        assert [rollout for rollout, _ in stack.group.saved] == [1, 3]
        assert status.metrics["dataset_rollouts"] == 4
        # The data source served the job's dataset, from its first prompt.
        assert {(record["job_id"], record["path"], record["skip_rollouts"]) for record in group.records} == {
            ("job-0", "/data/prompts.jsonl", 0)
        }
    finally:
        stack.component.close()


@pytest.mark.unit
def test_a_resumed_dataset_job_skips_the_rollouts_it_saved(tmp_path, dataset_args, monkeypatch) -> None:
    stack, _, group = dataset_stack(tmp_path, rollouts_per_epoch=2)
    job = dataset_job(stack, "job-0", epochs=2)
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)
    try:
        # The first driver stops after its first checkpoint, two of the job's four rollouts.
        monkeypatch.setattr(stack.component, "stopping", lambda directory: len(stack.group.saved) == 1)
        stack.component.run(job, directory)
        assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [2]
        monkeypatch.setattr(stack.component, "stopping", lambda directory: False)
        group.records.clear()
        stack.group.train_calls.clear()
        metrics = stack.component.run(job, directory)
        # The data source skipped the two saved rollouts' prompts; the job trained the other two.
        assert {record["skip_rollouts"] for record in group.records} == {2}
        assert [rollout for rollout, _ in stack.group.train_calls] == [2, 3]
        assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [2, 4]
        assert metrics["rollout_id"] == 3
    finally:
        stack.component.close()


@pytest.mark.unit
def test_a_dataset_checkpoint_keeps_its_reward_after_an_interrupted_save(tmp_path, dataset_args, monkeypatch) -> None:
    stack, _, group = dataset_stack(tmp_path, rollouts_per_epoch=2)
    job = dataset_job(stack, "job-0")
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)

    def interrupt(*args, **kwargs) -> None:
        raise OSError("checkpoint catalog unavailable")

    with monkeypatch.context() as failure:
        failure.setattr(stack.storage, "complete", interrupt)
        with pytest.raises(OSError, match="checkpoint catalog unavailable"):
            stack.component.run(job, directory)
    stack.component.close()

    # A new driver loads the checkpoint that the first driver's workers saved, and records it with its reward.
    restarted = Stack(
        tmp_path,
        start_rollout_id=2,
        loss_family=FAMILY,
        rollout_group=group,
        storage=stack.storage,
        loss_family_override="slime",
    )
    try:
        metrics = restarted.component.run(job, directory)
        assert restarted.group.train_calls == []
        assert metrics["rollout/raw_reward"] == pytest.approx(0.25)
        assert read_json(stack.storage._record_path(1))["reward"] == pytest.approx(0.25)
    finally:
        restarted.component.close()


@pytest.mark.unit
@pytest.mark.parametrize(("failing_call", "started"), [("sync", None), ("generate", {"rollout_id": 0, "step": 1})])
def test_a_job_records_its_first_rollout_before_it_generates(
    tmp_path, dataset_args, monkeypatch, failing_call, started
) -> None:
    # A new driver takes the job of a failed idle driver only while the job has no such record.
    stack, _, group = dataset_stack(tmp_path)

    def fail(*arguments) -> None:
        raise RuntimeError(f"{failing_call} failed")

    monkeypatch.setattr(group, failing_call, fail)
    try:
        stack.component.submit(dataset_job(stack, "job-0"))
        status = finished(stack.component, "job-0")
        assert status.state == "failed" and f"{failing_call} failed" in status.error
        assert read_json(stack.component.job_directory("job-0") / ROLLOUT_FILE) == started
        assert not stack.group.train_calls
    finally:
        stack.component.close()


@pytest.mark.unit
def test_a_job_that_stopped_in_an_unsaved_rollout_resumes_after_its_last_checkpoint(
    tmp_path, dataset_args, monkeypatch
) -> None:
    stack, _, group = dataset_stack(tmp_path)
    job = dataset_job(stack, "job-0")
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)
    generate = group.generate

    def stop_in_the_third_rollout(rollout_id: int) -> str:
        if rollout_id == 2:
            raise RuntimeError("the engines stopped")
        return generate(rollout_id)

    with monkeypatch.context() as failure:
        failure.setattr(group, "generate", stop_in_the_third_rollout)
        with pytest.raises(RuntimeError, match="the engines stopped"):
            stack.component.run(job, directory)
    stack.component.close()

    # The job started its third rollout, but a new driver loads the checkpoint of the second one.
    assert read_json(directory / ROLLOUT_FILE) == {"rollout_id": 2, "step": 3}
    assert continued_rollout_id(job, directory, stack.storage.megatron_root) == 1
    restarted = Stack(
        tmp_path,
        start_rollout_id=2,
        loss_family=FAMILY,
        rollout_group=group,
        storage=stack.storage,
        loss_family_override="slime",
    )
    try:
        restarted.component.run(job, directory)
        assert [rollout for rollout, _ in restarted.group.train_calls] == [2, 3]
        assert [checkpoint.step for checkpoint in restarted.component.saved(directory)] == [2, 4]
    finally:
        restarted.component.close()


@pytest.mark.unit
def test_the_next_dataset_job_on_the_same_workers_has_its_own_prompts(tmp_path, dataset_args, monkeypatch) -> None:
    stack, events, group = dataset_stack(tmp_path, rollouts_per_epoch=2)
    checks: list[object] = []
    stack.group.check_health = lambda: checks.append("workers")
    monkeypatch.setattr(group, "check_health", checks.append)
    try:
        stack.component.submit(dataset_job(stack, "job-0", path="/data/a.jsonl"))
        first = finished(stack.component, "job-0")
        assert first.state == "finished", first.error
        stack.component.prepare_next_job()
        # The driver checks its workers, and the serving session with the timeout of a worker call.
        assert checks == ["workers", 600.0]
        stack.start = first.checkpoints[-1].path
        stack.component.submit(dataset_job(stack, "job-1", path="/data/b.jsonl"))
        second = finished(stack.component, "job-1")
        assert second.state == "finished", second.error

        assert [(record["job_id"], record["path"], record["skip_rollouts"]) for record in group.records] == [
            ("job-0", "/data/a.jsonl", 0),
            ("job-0", "/data/a.jsonl", 0),
            ("job-1", "/data/b.jsonl", 0),
            ("job-1", "/data/b.jsonl", 0),
        ]
        # The data source loads its prompts again when the token changes.
        tokens = [record["token"] for record in group.records]
        assert tokens[0] == tokens[1] and tokens[2] == tokens[3] and tokens[0] != tokens[2]
        # The engines take the workers' weights before each rollout, also before the first one of the second job.
        assert events == [event for rollout in range(4) for event in ("sync", f"generate:{rollout}", "release")]
        assert Path(second.checkpoints[-1].path).name == "rollout_3"

        def lost_session(timeout_s: float) -> None:
            raise RuntimeError("the serving session ended")

        monkeypatch.setattr(group, "check_health", lost_session)
        with pytest.raises(RuntimeError, match="the serving session ended"):
            stack.component.prepare_next_job()
    finally:
        stack.component.close()


@pytest.mark.unit
def test_the_first_dataset_job_after_a_load_without_the_optimizer_state_reports_it(tmp_path, dataset_args) -> None:
    stack, _, _ = dataset_stack(tmp_path, rollouts_per_epoch=1, start_rollout_id=3, no_load_optim=True)
    SlimeStart(2, None, {}, None).write(Path(stack.start))
    try:
        reported = []
        for job_id in ("job-0", "job-1"):
            stack.component.submit(dataset_job(stack, job_id))
            status = finished(stack.component, job_id)
            assert status.state == "finished", status.error
            reported.append(status.metrics.get("optimizer_restarted"))
            stack.start = status.checkpoints[-1].path
        assert reported == [1, None]
    finally:
        stack.component.close()


@pytest.mark.unit
def test_dataset_jobs_and_the_slime_family_go_together(tmp_path, dataset_args) -> None:
    stack, _, _ = dataset_stack(tmp_path)
    try:
        with pytest.raises(ValueError, match="trains only dataset jobs"):
            stack.component.submit(
                TrainingJob(
                    "job-0",
                    "slime",
                    stack.start,
                    job_data_ref(batch_for(0)),
                    {"objective": OBJECTIVE},
                    scenario="s",
                )
            )
        job = dataset_job(stack, "job-1")
        with pytest.raises(ValueError, match="has no samples"):
            stack.component.submit(
                TrainingJob("job-1", "slime", stack.start, job_data_ref(batch_for(0)), job.parameters, scenario="s")
            )
    finally:
        stack.component.close()
    stack = Stack(tmp_path / "sft")
    try:
        # A dataset job's objective names the family that Slime trains.
        job = dataset_job(stack, "job-0")
        with pytest.raises(ValueError, match="needs the 'slime' loss family"):
            stack.component.submit(replace(job, parameters={**job.parameters, "objective": "sft"}))
    finally:
        stack.component.close()


@pytest.mark.unit
def test_task_source_fills_a_rollout_that_spans_multiple_task_epochs(tmp_path, make_dataset_source) -> None:
    from reef.train.slime_backend.rollout_state import TaskJobSource
    from reef.train.task_rollouts import HarborSettings

    source_record = TaskJobSource(
        "job",
        "token",
        tuple((name, str(tmp_path / name)) for name in ("a", "b", "c")),
        HarborSettings(),
        str(tmp_path),
        30.0,
        1,
    )
    write_json(tmp_path / DATASET_FILE, source_record.to_record())
    # The job skips its first rollout of 8 groups, so the cursor starts at the third task.
    source = make_dataset_source(tmp_path, rollout_batch_size=8)

    groups = source.get_samples(8)
    assert [[sample.prompt for sample in group] for group in groups] == [
        [task, task] for task in ("c", "a", "b", "c", "a", "b", "c", "a")
    ]
    assert [group[0].group_index for group in groups] == list(range(8))
    assert [group[0].prompt for group in source.get_samples(2)] == ["b", "c"]


@pytest.mark.unit
def test_the_dataset_stage_makes_a_requests_job_with_its_parameters() -> None:
    from reef.train.jobs.dataset import DatasetJobData

    stage = DatasetJobData.__new__(DatasetJobData)
    stage.context = SimpleNamespace(job_parameters={"trajectory": {"objective": OBJECTIVE, "save_interval": 4}})
    request = TrainingRequest("train", "s", "r", id="r1", parameters={"dataset": {"path": "/d"}})
    data = JobData("scenario:request:r1", (), request=request)
    assert stage.make_job_data((), "scenario:request:r1").samples == ()
    assert stage.job_parameters(data, ()) == {"objective": OBJECTIVE, "save_interval": 4, "dataset": {"path": "/d"}}


@pytest.mark.unit
def test_the_dataset_stage_has_the_job_size_a_weight_trainer_requires() -> None:
    from reef.train.jobs.dataset import DatasetJobData

    # The stage sets its own job size, so its config needs none.
    stage = DatasetJobData(SimpleNamespace(scenario="s"))
    assert stage.job_samples == 1


@pytest.mark.unit
def test_the_data_source_loads_the_recorded_job_and_skips_its_trained_rollouts(tmp_path, make_dataset_source) -> None:
    root = tmp_path / "save"
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"input": f"q{index}", "label": str(index)}) + "\n" for index in range(6)))
    write_json(root / DATASET_FILE, {"job_id": "job-0", "path": str(prompts), "skip_rollouts": 2, "token": "a"})
    source = make_dataset_source(root, rollout_batch_size=2)
    assert len(source) == 6
    # Two rollouts of two prompts were trained: the next prompts are q4 and q5, each in a group of two.
    groups = source.get_samples(2)
    assert [[sample.label for sample in group] for group in groups] == [["4", "4"], ["5", "5"]]
    # The same record keeps its position.
    assert [group[0].label for group in source.get_samples(1)] == ["0"]
    # The next job's record loads its own file from the first prompt, without the groups that the last job left.
    source.buffer = [groups[0]]
    other = tmp_path / "other.jsonl"
    rows = [{"input": f"p{index}", "label": f"other-{index}"} for index in range(2)]
    other.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(root / DATASET_FILE, {"job_id": "job-1", "path": str(other), "skip_rollouts": 0, "token": "b"})
    assert [group[0].label for group in source.get_samples(2)] == ["other-0", "other-1"]
    assert len(source) == 2


@pytest.mark.unit
@pytest.mark.parametrize("epochs", [1, 2])
def test_a_dataset_job_rejects_an_incomplete_rollout_batch(
    tmp_path, dataset_args, make_dataset_source, monkeypatch, epochs
) -> None:
    stack, events, group = dataset_stack(tmp_path)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"input": f"q{index}", "label": str(index)}) + "\n" for index in range(5)))
    source = make_dataset_source(group.root, rollout_batch_size=4)
    monkeypatch.setattr(group, "rollouts_per_epoch", lambda: len(source) // 4)
    job = dataset_job(stack, "job-0", path=str(prompts), epochs=epochs)
    try:
        stack.component.submit(job)
        status = finished(stack.component, job.job_id)
        assert status.state == "failed", status
        assert status.error is not None
        assert "has 5 usable prompts, which do not fill batches of 4" in status.error
        assert not events
        assert not stack.group.train_calls
    finally:
        stack.component.close()
