"""Dataset jobs: Slime rolls a prompt dataset out, rewards and trains it with its own loop, on the serving session."""

from __future__ import annotations

import json
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.plugins.training_backend import SaveRoot
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.dataset import DATASET_FILE, DatasetSettings
from reef.train.slime_backend.jobs import ROLLOUT_FILE, continued_rollout_id
from reef.train.slime_backend.objectives.native import (
    DATASET_SOURCE_PATH,
    SLIME_SYNC_ROLLOUT_PATH,
    TASK_ASYNC_ROLLOUT_PATH,
    SlimeNativeAlgorithm,
)
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.rollout_group import SlimeRolloutGroup
from tests.support import slime_stack
from tests.support.job_data import job_data_ref
from tests.support.slime_component import finished
from tests.support.slime_stack import Stack, batch_for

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
        record = read_json(self.root / DATASET_FILE)
        assert record is not None
        self.records.append(record)
        return f"rollout-data-{rollout_id}"

    def close(self) -> None:
        self.events.append("close")


def dataset_stack(
    tmp_path: Path, *, rollouts_per_epoch: int = 4, **overrides: Any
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

    set_dataset_args(monkeypatch)


def set_dataset_args(monkeypatch):
    original = slime_stack.worker_args

    def worker_args(tmp_path, loss_family_override=None, **overrides):
        args = original(tmp_path, **overrides)
        if loss_family_override is not None:
            args.loss_family = loss_family_override
            args.loss_type = "policy_loss"
            args.compute_advantages_and_returns = True
        return args

    monkeypatch.setattr(slime_stack, "worker_args", worker_args)


@pytest.mark.integration
def test_dataset_settings_read_the_job_parameter() -> None:
    def read_dataset(value):
        params = SlimeJobParameters.from_parameters({"objective": OBJECTIVE, "dataset": value})
        return params.dataset

    assert read_dataset({"path": "/d.jsonl"}) == DatasetSettings(Path("/d.jsonl"), 1)
    assert read_dataset({"path": "/d.jsonl", "epochs": 3}) == DatasetSettings(Path("/d.jsonl"), 3)
    for value, message in (
        (None, "an object with path"),
        ({"path": "/d.jsonl", "shuffle": True}, "an object with path"),
        ({"path": ""}, "non-empty string"),
        ({"path": "d.jsonl"}, "absolute path"),
        ({"path": "/d.jsonl", "epochs": 0}, "positive int"),
        ({"path": "/d.jsonl", "epochs": True}, "positive int"),
    ):
        with pytest.raises(ValueError, match=message):
            read_dataset(value)


@pytest.mark.integration
def test_the_slime_family_serves_the_dataset_and_leaves_the_advantages_to_slime() -> None:
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

    family = resolve_loss_family(FAMILY)
    assert family is resolve_loss_family("slime")
    args = native_args(data_source_path="slime.data.data_source.RolloutDataSourceWithBuffer")
    family.configure_backend_args(args)
    assert args.data_source_path == DATASET_SOURCE_PATH
    with pytest.raises(ValueError, match="remove --data-source-path"):
        family.configure_backend_args(Namespace(data_source_path="my.source.Source"))
    family.validate_backend_args(args)
    with pytest.raises(RuntimeError, match="needs Slime's advantages"):
        family.validate_backend_args(native_args(compute_advantages_and_returns=False))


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


@pytest.mark.property
def test_native_job_options_reject_a_critic() -> None:
    algorithm = SlimeNativeAlgorithm()
    for estimator in ("ppo", "grpo"):
        for use_critic in (False, True):
            args = native_args(advantage_estimator=estimator, use_critic=use_critic)
            if estimator == "grpo" and not use_critic:
                algorithm.validate_backend_args(args)
            else:
                with pytest.raises(RuntimeError, match=r"cannot train a critic.*--advantage-estimator grpo"):
                    algorithm.validate_backend_args(args)


@pytest.mark.property
@pytest.mark.parametrize(("prompts", "samples"), [(1, 1), (3, 5), (4, 4)])
def test_native_rollouts_accept_exactly_the_divisors_of_the_sample_count(prompts, samples) -> None:
    algorithm = SlimeNativeAlgorithm()
    count = prompts * samples
    for size in range(1, count + 2):
        args = native_args(rollout_batch_size=prompts, n_samples_per_prompt=samples, global_batch_size=size)
        if count % size == 0:
            algorithm.validate_backend_args(args)
        else:
            with pytest.raises(ValueError, match=rf"--global-batch-size \({size}\) must divide.*\({count}\)"):
                algorithm.validate_backend_args(args)
        # Reef cannot know how many samples a custom rollout function will generate.
        args.rollout_function_path = "my.rollout"
        algorithm.validate_backend_args(args)


@pytest.mark.integration
def test_a_checkpoint_keeps_the_reward_that_its_rollout_reported(tmp_path, dataset_args, monkeypatch):
    # Vary raw and fallback rewards within a single job, so stale rank metrics cannot
    # leak into a later save. A raw zero wins even over a nonzero fallback.
    reports = [
        {"rollout/rewards": 0.3},
        {"rollout/raw_reward": None, "rollout/rewards": 0.3},
        {"rollout/raw_reward": 0.0, "rollout/rewards": 0.7},
        {"rollout/rewards": 0.0},
        {"train/pg_loss": -0.1},
        {"rollout/raw_reward": -0.5, "rollout/rewards": 0.9},
    ]
    stack, _, _ = dataset_stack(tmp_path, rollouts_per_epoch=len(reports))
    metrics = iter(reports)
    monkeypatch.setattr(stack.group, "async_pop_metrics", lambda: [next(metrics)])
    try:
        stack.component.submit(dataset_job(stack, "job-0", save_interval=1))
        status = finished(stack.component, "job-0")
        assert status.state == "finished", status.error
        assert len(status.checkpoints) == len(reports)
        assert [read_json(stack.storage._record_path(i))["reward"] for i in range(len(reports))] == [
            0.3,
            0.3,
            0.0,
            0.0,
            None,
            -0.5,
        ]
    finally:
        stack.component.close()


# Fixes: 492b3e5c4, 2739c6237
@pytest.mark.property
@pytest.mark.parametrize("lost_reply", [False, True])
@settings(max_examples=8, deadline=None)
@given(st.none() | st.integers(-100, 100).map(float))
@example(0.25)
@example(None)
def test_a_dataset_checkpoint_keeps_its_reward_after_an_interrupted_save(lost_reply, reward) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        set_dataset_args(patch)
        checkpoint, published = interrupt_and_resume(Path(directory).resolve(), reward, lost_reply=lost_reply)
        assert checkpoint.step == 2 and Path(checkpoint.path).name == "rollout_1"
        assert published == [("job-0", checkpoint)] * (2 if lost_reply else 1)


def interrupt_and_resume(tmp_path, reward, *, lost_reply):
    stack, _, group = dataset_stack(tmp_path, rollouts_per_epoch=2)
    expected_metrics = {} if reward is None else {"rollout/raw_reward": reward, "train/pg_loss": -0.1}
    stack.group.rank_metrics = [expected_metrics]
    job = dataset_job(stack, "job-0")
    directory = stack.component.job_directory("job-0")
    directory.mkdir(parents=True)

    published = []

    def publish(job_id, checkpoint):
        published.append((job_id, checkpoint))
        if lost_reply and len(published) == 1:
            raise TimeoutError("lost transfer reply")

    stack.component.publish_checkpoint = publish

    def interrupt(*args, **kwargs) -> None:
        raise OSError("checkpoint catalog unavailable")

    with pytest.MonkeyPatch.context() as failure:
        failure.setattr(stack.storage, "complete", interrupt)
        with pytest.raises(OSError, match="checkpoint catalog unavailable"):
            stack.component.run(job, directory)
    stack.component.close()

    assert not published
    if lost_reply:
        save = SaveRoot.of_options(stack.storage.hf_template, str(stack.storage.megatron_root))
        with pytest.raises(TimeoutError, match="lost transfer reply"):
            save.retry_publication("job-0", 1, 2, publish_checkpoint=publish)

    # The real driver checks capacity before it loads the job's last rollout.
    plan = stack.storage.validate_capacity()
    assert not plan["blocked"], plan["reasons"]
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
        restarted.component.publish_checkpoint = publish
        metrics = restarted.component.run(job, directory)
        assert restarted.group.train_calls == []
        checkpoint = restarted.component.saved(directory)[0]
        assert len(group.records) == 2
        assert stack.group.train_calls == [(i, f"rollout-data-{i}") for i in range(2)]
        assert [i for i, _ in stack.group.saved] == [1] and not restarted.group.saved
        assert checkpoint.metrics == expected_metrics
        assert metrics.get("rollout/raw_reward") == reward
        assert read_json(stack.storage._record_path(1))["reward"] == reward
        return checkpoint, published
    finally:
        restarted.component.close()


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    raw=st.none() | st.integers(-4, 4),
    trained=st.integers(-4, 4),
    pending=st.booleans(),
    legacy=st.booleans(),
)
@example(raw=0.0, trained=0.5, pending=True, legacy=False)
@example(raw=0.5, trained=0.0, pending=False, legacy=False)
@example(raw=None, trained=0.5, pending=False, legacy=False)
@example(raw=0.25, trained=0.5, pending=True, legacy=True)
def test_a_local_dataset_save_restores_each_reward_without_a_publication_hook(raw, trained, pending, legacy):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        set_dataset_args(patch)
        root = Path(directory).resolve()
        stack, _, group = dataset_stack(root, rollouts_per_epoch=2)
        # Such jobs report a checkpoint only after its catalog write.
        stack.component.args.reef_load_optimizer_state = True
        diagnostics = {} if raw is None else {"rollout/raw_reward": raw}
        if not legacy:
            diagnostics.update({"rollout/trained_reward": trained, "rollout/trained_rollouts": 3})
        stack.group.rank_metrics = [diagnostics]
        job = dataset_job(stack, "job-0")
        path = stack.component.job_directory("job-0")
        path.mkdir(parents=True)

        def interrupt(*args, **kwargs):
            raise OSError("local save interrupted")

        try:
            with pytest.MonkeyPatch.context() as failure:
                if pending:
                    failure.setattr(stack.storage, "complete", interrupt)
                else:
                    failure.setattr(stack.component, "record_rollout", interrupt)
                with pytest.raises(OSError, match="local save interrupted"):
                    stack.component.run(job, path)
        finally:
            stack.component.close()

        if legacy:
            journal = read_json(path / ROLLOUT_FILE)
            journal.pop("reward_metrics", None)
            write_json(path / ROLLOUT_FILE, journal)

        restarted = Stack(
            root,
            start_rollout_id=2,
            loss_family=FAMILY,
            rollout_group=group,
            storage=stack.storage,
            loss_family_override="slime",
        )
        try:
            metrics = restarted.component.run(job, path)
            assert not restarted.group.train_calls
            (checkpoint,) = restarted.component.saved(path)
            assert checkpoint.metrics == {"resumed": 1, **diagnostics}
            assert {key: value for key, value in metrics.items() if key.startswith("rollout/")} == diagnostics
            assert read_json(stack.storage._record_path(1))["reward"] == (raw if legacy else trained)
        finally:
            restarted.component.close()


@pytest.mark.integration
@pytest.mark.parametrize(("failing_call", "started"), [("sync", None), ("generate", {"rollout_id": 0, "step": 1})])
def test_job_start_is_durable_before_generation_even_if_it_fails(
    tmp_path, dataset_args, monkeypatch, failing_call, started
) -> None:
    # A new driver takes the job of a failed idle driver only while the job has no such record.
    stack, events, group = dataset_stack(tmp_path)

    directory = stack.component.job_directory("job-0")
    observed = []

    def fail(*arguments) -> None:
        observed.append(read_json(directory / ROLLOUT_FILE))
        raise RuntimeError(f"{failing_call} failed")

    monkeypatch.setattr(group, failing_call, fail)
    try:
        stack.component.submit(dataset_job(stack, "job-0"))
        status = finished(stack.component, "job-0")
        assert status.state == "failed" and status.error is not None and f"{failing_call} failed" in status.error
        assert read_json(stack.component.job_directory("job-0") / ROLLOUT_FILE) == started
        assert observed == [started]
        assert not stack.group.train_calls and not stack.group.saved and not status.checkpoints
        assert events == (["release"] if failing_call == "sync" else ["sync", "release"])
    finally:
        stack.component.close()


@pytest.mark.integration
def test_dataset_restart_replays_only_the_unsaved_suffix(tmp_path, dataset_args, monkeypatch) -> None:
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
        metrics = restarted.component.run(job, directory)
        assert metrics["trained_steps"] == 4
        assert stack.group.train_calls == [(0, "rollout-data-0"), (1, "rollout-data-1")]
        assert [r["skip_rollouts"] for r in group.records] == [0, 0, 2, 2]
        assert group.records[1]["token"] != group.records[2]["token"]
        assert [rollout for rollout, _ in restarted.group.train_calls] == [2, 3]
        assert [checkpoint.step for checkpoint in restarted.component.saved(directory)] == [2, 4]
    finally:
        restarted.component.close()


@pytest.mark.integration
def test_a_dataset_job_refuses_the_rollout_function_of_overlapping_task_jobs(tmp_path, dataset_args) -> None:
    stack, _, _ = dataset_stack(tmp_path)
    job = dataset_job(stack, "job-0")
    stack.component.check_job(job)
    stack.args.rollout_function_path = TASK_ASYNC_ROLLOUT_PATH
    with pytest.raises(ValueError, match="a dataset job cannot run with --rollout-function-path"):
        stack.component.check_job(job)


@pytest.mark.integration
def test_worker_reuse_resets_prompts_and_reports_optimizer_restart_exactly_once(
    tmp_path, dataset_args, monkeypatch
) -> None:
    stack, events, group = dataset_stack(tmp_path, rollouts_per_epoch=2, start_rollout_id=3, no_load_optim=True)
    SlimeStart(2, None, {}, None).write(Path(stack.start))
    checks: list[object] = []
    monkeypatch.setattr(stack.group, "check_health", lambda: checks.append("workers"), raising=False)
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

        assert first.metrics.get("optimizer_restarted") == 1
        assert second.metrics.get("optimizer_restarted") is None
        assert [item.step for job in (first, second) for item in job.checkpoints] == [2, 2]
        assert [i for i, _ in stack.group.train_calls] == list(range(3, 7))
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
        assert events == [event for rollout in range(3, 7) for event in ("sync", f"generate:{rollout}", "release")]
        assert Path(second.checkpoints[-1].path).name == "rollout_6"

        def lost_session(timeout_s: float) -> None:
            raise RuntimeError("the serving session ended")

        monkeypatch.setattr(group, "check_health", lost_session)
        with pytest.raises(RuntimeError, match="the serving session ended"):
            stack.component.prepare_next_job()
    finally:
        stack.component.close()


@pytest.mark.integration
def test_invalid_dataset_submissions_can_be_repaired_without_a_new_worker(tmp_path, dataset_args) -> None:
    stack, events, group = dataset_stack(tmp_path)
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
        assert not events and not stack.group.train_calls
        stack.component.submit(job)
        status = finished(stack.component, job.job_id)
        assert status.state == "finished", status.error
        assert [row["job_id"] for row in group.records] == [job.job_id] * 4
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


@pytest.mark.integration
def test_cyclic_task_cursor_spans_multiple_epochs_across_uneven_reads(tmp_path, make_dataset_source) -> None:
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

    consumed = 0
    for size in (8, 2, 1, 7, 3):
        groups = source.get_samples(size)
        positions = range(consumed, consumed + size)
        assert [[sample.prompt for sample in group] for group in groups] == [
            ["abc"[(i + 8) % 3]] * 2 for i in positions
        ]
        assert [[sample.group_index for sample in group] for group in groups] == [[i] * 2 for i in positions]
        assert [sample.index for group in groups for sample in group] == list(
            range(2 * consumed, 2 * (consumed + size))
        )
        consumed += size


@pytest.mark.integration
def test_dataset_cursor_wraps_and_discards_stale_groups_on_source_change(tmp_path, make_dataset_source) -> None:
    root = tmp_path / "save"
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"input": f"q{index}", "label": str(index)}) + "\n" for index in range(6)))
    write_json(root / DATASET_FILE, {"job_id": "job-0", "path": str(prompts), "skip_rollouts": 2, "token": "a"})
    source = make_dataset_source(root, rollout_batch_size=2)
    assert len(source) == 6
    # Two rollouts of two prompts were trained: the next prompts are q4 and q5, each in a group of two.
    groups = source.get_samples(2)
    assert [[sample.label for sample in group] for group in groups] == [["4", "4"], ["5", "5"]]
    assert [sample.index for group in groups for sample in group] == [8, 9, 10, 11]
    assert [group[0].group_index for group in groups] == [4, 5]
    # The same record keeps its position.
    assert [group[0].label for group in source.get_samples(1)] == ["0"]
    # The next job's record loads its own file from the first prompt, without the groups that the last job left.
    source.buffer = [groups[0]]
    other = tmp_path / "other.jsonl"
    rows = [{"input": f"p{index}", "label": f"other-{index}"} for index in range(2)]
    other.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(root / DATASET_FILE, {"job_id": "job-1", "path": str(other), "skip_rollouts": 0, "token": "b"})
    fresh = source.get_samples(2)
    assert [[s.label for s in group] for group in fresh] == [["other-0"] * 2, ["other-1"] * 2]
    assert [s.index for group in fresh for s in group] == [0, 1, 2, 3]
    assert not source.buffer
    assert [g[0].label for g in source.get_samples(2)] == ["other-0", "other-1"]
    assert len(source) == 2


@pytest.mark.integration
@pytest.mark.parametrize("epochs", [1, 2])
def test_incomplete_batch_stops_before_generation_until_data_is_repaired(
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
        assert not status.checkpoints and not stack.group.saved
        with prompts.open("a") as stream:
            for index in range(5, 8):
                print(json.dumps({"input": f"q{index}", "label": str(index)}), file=stream)
        repaired = replace(job, job_id="repaired")
        stack.component.submit(repaired)
        status = finished(stack.component, repaired.job_id)
        assert status.state == "finished", status.error
        assert status.metrics["dataset_rollouts"] == 2 * epochs
        assert [i for i, _ in stack.group.train_calls] == list(range(2 * epochs))
    finally:
        stack.component.close()


@contextmanager
def dataset_runner(**options):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        set_dataset_args(patch)
        stack, events, group = dataset_stack(Path(directory).resolve(), **options)
        try:
            yield stack, events, group
        finally:
            stack.component.close()


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(per_epoch=st.integers(1, 4), epochs=st.integers(1, 3), interval=st.integers(1, 5), offset=st.integers(0, 8))
@example(per_epoch=2, epochs=2, interval=2, offset=0)
@example(per_epoch=2, epochs=2, interval=2, offset=1)
@example(per_epoch=2, epochs=2, interval=2, offset=2)
@example(per_epoch=2, epochs=2, interval=2, offset=4)
@example(per_epoch=2, epochs=2, interval=2, offset=5)
@example(per_epoch=3, epochs=3, interval=3, offset=2)
def test_dataset_input_offset_is_applied_once(per_epoch, epochs, interval, offset):
    total = per_epoch * epochs
    # Sampling exactly the requested batch remains a fixed-consumption plan.
    with dataset_runner(rollouts_per_epoch=per_epoch, rollout_batch_size=2, over_sampling_batch_size=2) as (
        stack,
        events,
        group,
    ):
        job = dataset_job(stack, "job-0", epochs=epochs, save_interval=interval)
        job = replace(job, parameters={**job.parameters, "resume_step": offset})
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        if offset > total:
            with pytest.raises(ValueError, match=f"resume_step {offset} exceeds the plan of {total} rollouts"):
                stack.component.run(job, directory)
            assert not events and not group.records and not stack.group.train_calls
            return

        checkpoints = [step for step in range(offset + 1, total + 1) if step % interval == 0 or step == total]
        # Stop after the first save and replay the original request. The durable checkpoint
        # replaces its initial offset, even when the first interval was short.
        first = checkpoints[0] if checkpoints else total
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(stack.component, "stopping", lambda directory: bool(stack.group.saved))
            assert stack.component.run(job, directory)["trained_steps"] == first
        metrics = stack.component.run(job, directory)
        assert metrics["dataset_rollouts"] == metrics["trained_steps"] == total
        assert [record["skip_rollouts"] for record in group.records] == [offset] * (first - offset) + [first] * (
            total - first
        )
        assert events == [event for i in range(total - offset) for event in ("sync", f"generate:{i}", "release")]
        assert all(r["job_id"] == job.job_id and r["path"] == "/data/prompts.jsonl" for r in group.records)
        if total > first:
            assert metrics["rollout_id"] == total - offset - 1
        saved = stack.component.saved(directory)
        assert [(c.step, Path(c.path).name) for c in saved] == [
            (step, f"rollout_{step - offset - 1}") for step in checkpoints
        ]
        assert [c.metrics["rollout/raw_reward"] for c in saved] == [0.25] * len(saved)
        assert stack.group.train_calls == [(i, f"rollout-data-{i}") for i in range(total - offset)]
        assert [native for native, _ in stack.group.saved] == [step - offset - 1 for step in checkpoints]


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    batch=st.integers(1, 8),
    offset=st.integers(1, 3),
    option=st.sampled_from(
        ["partial_rollout", "over_sampling_batch_size", "dynamic_sampling_filter_path", "rollout_function_path"]
    ),
)
@example(batch=1, offset=1, option="partial_rollout")
@example(batch=1, offset=1, option="over_sampling_batch_size")
@example(batch=1, offset=1, option="dynamic_sampling_filter_path")
@example(batch=1, offset=1, option="rollout_function_path")
def test_dataset_offset_refuses_variable_prompt_consumption(batch, offset, option):
    variable = {
        "partial_rollout": True,
        "over_sampling_batch_size": batch + 1,
        "dynamic_sampling_filter_path": "filter",
        "rollout_function_path": "custom.generate",
    }
    with dataset_runner(rollout_batch_size=batch, **{option: variable[option]}) as (stack, events, group):
        job = dataset_job(stack, "job-0")
        resumed = replace(job, parameters={**job.parameters, "resume_step": offset})
        directory = stack.component.job_directory(job.job_id)
        with pytest.raises(ValueError, match="fixed number"):
            stack.component.run(resumed, directory)
        assert not events and not stack.group.train_calls and not (stack.root / DATASET_FILE).exists()

        # With no skipped inputs, even variable consumption can start at the first prompt.
        assert stack.component.run(job, directory)["trained_steps"] == 4
        assert [record["skip_rollouts"] for record in group.records] == [0] * 4
        assert [item.step for item in stack.component.saved(directory)] == [2, 4]
        assert len({record["token"] for record in group.records}) == 1
        assert stack.group.train_calls == [(i, f"rollout-data-{i}") for i in range(4)]
        assert [read_json(stack.storage._record_path(i))["reward"] for i in (1, 3)] == [0.25, 0.25]


@pytest.mark.integration
@pytest.mark.parametrize("shuffle", [False, True])
def test_fresh_dataset_workers_continue_the_same_prompt_groups_across_epochs(
    tmp_path, dataset_args, make_dataset_source, monkeypatch, shuffle
):
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.single_job import SaveRoot

    prompts = tmp_path / "input.jsonl"
    prompts.write_text("".join(json.dumps({"input": f"q{i % 3}", "label": str(i)}) + "\n" for i in range(6)))

    def attempt(name, offset, stop, progress):
        stack, _, group = dataset_stack(
            tmp_path / name,
            rollouts_per_epoch=3,
            rollout_batch_size=2,
            n_samples_per_prompt=2,
            rollout_shuffle=shuffle,
        )
        try:
            source = make_dataset_source(stack.root, rollout_batch_size=2)
            source.args.rollout_shuffle = shuffle
            root = SaveRoot(stack.root, stack.storage.megatron_root)
            start = root.write_base_start(schedule_progress=progress)
            samples = SlimeStart.read(start).scheduler_samples
            if offset:
                assert samples is not None
            else:
                samples = 0
            records = []
            generate = group.generate

            def sample(rollout_id):
                data = generate(rollout_id)
                groups = source.get_samples(2)
                records.append([(s.label, s.group_index, s.index) for batch in groups for s in batch])
                return data

            train = stack.group.async_train
            save = stack.group.save_model

            def update(rollout_id, data):
                nonlocal samples
                result = train(rollout_id, data)
                # Skip both updates before the first save and one after the next epoch starts.
                if offset + len(records) not in {1, 2, 5}:
                    samples += len(records[-1])
                return result

            def checkpoint(rollout_id, force_sync):
                save_scheduler_progress(root.megatron_root, rollout_id, samples)
                save(rollout_id, force_sync)

            monkeypatch.setattr(stack.group, "async_train", update)
            monkeypatch.setattr(stack.group, "save_model", checkpoint)
            monkeypatch.setattr(group, "generate", sample)
            monkeypatch.setattr(stack.component, "stopping", lambda directory: offset + len(records) == stop)
            job = dataset_job(stack, "job", path=str(prompts), epochs=3)
            job = replace(job, parameters={**job.parameters, "resume_step": offset})
            directory = stack.component.job_directory(job.job_id)
            directory.mkdir(parents=True)
            metrics = stack.component.run(job, directory)
            saved = []
            for item in stack.component.saved(directory):
                native = SlimeStart.read(Path(item.path)).rollout_id
                progress = root.schedule_progress(native)
                assert native == item.step - 1
                saved.append((item.step, progress["scheduler_samples"]))
            assert metrics["trained_steps"] == stop
            return records, saved, progress
        finally:
            stack.component.close()

    expected, steps, _ = attempt("baseline", 0, 9, None)
    assert steps == [(2, 0), (4, 8), (6, 12), (8, 20), (9, 24)]
    assert [index for batch in expected for _, _, index in batch] == list(range(36))
    actual, saved, progress = [], [], None
    for stop in [2, 4, 6, 8, 9, 9]:
        records, checkpoints, progress = attempt(f"worker-{len(saved)}", saved[-1][0] if saved else 0, stop, progress)
        actual.extend(records)
        saved.extend(checkpoints)
    assert actual == expected
    assert saved == steps
    for epoch in range(3):
        rows = [row for group in actual[epoch * 3 : epoch * 3 + 3] for row in group]
        assert sorted(int(label) for label, _, _ in rows) == [i // 2 for i in range(12)]
        assert [(group, index) for _, group, index in rows] == [
            (i // 2, i) for i in range(epoch * 12, (epoch + 1) * 12)
        ]
        assert all(left[0] == right[0] for left, right in zip(rows[::2], rows[1::2], strict=True))


# Fixes: cf04c91db, 5b94174a2
@pytest.mark.property
@given(st.integers(1, 16), st.integers(1, 16), st.integers(1, 32), st.booleans(), st.booleans())
def test_native_rollouts_require_an_actor_only_and_whole_steps(prompts, repeats, size, ppo, critic):
    args = native_args(
        advantage_estimator="ppo" if ppo else "grpo",
        use_critic=critic,
        rollout_batch_size=prompts,
        n_samples_per_prompt=repeats,
        global_batch_size=size,
    )
    algorithm = SlimeNativeAlgorithm()
    if ppo or critic:
        with pytest.raises(RuntimeError, match="cannot train a critic"):
            algorithm.validate_backend_args(args)
    elif (prompts * repeats) % size:
        with pytest.raises(ValueError, match="must divide the samples"):
            algorithm.validate_backend_args(args)
    else:
        algorithm.validate_backend_args(args)
    # Custom generation relaxes the divisibility check, never the actor-only requirement.
    args.rollout_function_path = "my.rollout"
    if ppo or critic:
        with pytest.raises(RuntimeError, match="cannot train a critic"):
            algorithm.validate_backend_args(args)
    else:
        algorithm.validate_backend_args(args)


@pytest.mark.integration
def test_dataset_retention_scores_only_rollouts_that_train(tmp_path, dataset_args, monkeypatch):
    pytest.importorskip("slime")
    from slime.data.batch_builder import BatchBuilder
    from slime.utils.types import Sample

    from reef.train.slime_backend.reef_adapters.batches import rank_reward_rows, trained_reward_metrics

    builder = BatchBuilder(
        SimpleNamespace(
            custom_reward_post_process_path=None,
            custom_convert_samples_to_train_data_path=None,
            reward_key=None,
            advantage_estimator="grpo",
            rewards_normalization=False,
        )
    )
    reports = []
    for removed in (0.0, 1.0):
        # Two active segments of one rollout, one removed, one fully masked, a second live
        # outcome and one sample that the custom plan drops. Ranks use different local order.
        samples = [
            Sample(
                index=i,
                rollout_id=rid,
                tokens=[1, 2],
                response_length=1,
                reward=score,
                remove_sample=i == 1,
                loss_mask=[int(i != 3)],
            )
            for i, (rid, score) in enumerate([(5, 1.0), (7, removed), (5, 1.0), (9, removed), (6, 0.0), (8, removed)])
        ]
        data = builder.convert(samples)
        ranks = []
        for partition in ([3, 0, 4], [2, 1]):
            rank = {
                "raw_reward": data["raw_reward"],
                "rollout_ids": [data["rollout_ids"][i] for i in partition],
                "partition": partition,
                "micro_batch_indices": [list(reversed(range(len(partition))))],
            }
            ranks.append(rank_reward_rows(rank, [sum(data["loss_masks"][i]) for i in partition]))
        reduced = [sum(pair) for pair in zip(*ranks, strict=True)]
        metrics = trained_reward_metrics(reduced, data["raw_reward"], 5)
        assert metrics == {"rollout/trained_reward": 0.5, "rollout/trained_rollouts": 2}
        reports.append({"rollout/raw_reward": sum(data["raw_reward"]) / len(samples), **metrics})
    stack, _, _ = dataset_stack(tmp_path, rollouts_per_epoch=len(reports))
    metrics_by_rollout = iter(reports)
    monkeypatch.setattr(stack.group, "async_pop_metrics", lambda: [next(metrics_by_rollout)])
    try:
        stack.component.submit(dataset_job(stack, "job-0", save_interval=1))
        status = finished(stack.component, "job-0")
        assert status.state == "finished", status.error
        assert [checkpoint.metrics["rollout/raw_reward"] for checkpoint in status.checkpoints] == [2 / 6, 5 / 6]
        assert [read_json(stack.storage._record_path(i))["reward"] for i in range(2)] == [0.5, 0.5]
    finally:
        stack.component.close()


@pytest.mark.property
def test_a_dataset_cursor_returns_the_same_groups_across_wraps_and_refused_reads(tmp_path, make_dataset_source):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"input":"a","label":"a"}\n{"input":"b","label":"b"}\n')
    write_json(tmp_path / DATASET_FILE, {"job_id": "job-0", "path": str(prompts), "skip_rollouts": 0, "token": "a"})

    @settings(max_examples=10, deadline=None)
    @given(st.lists(st.integers(0, 11), min_size=1, max_size=5))
    @example([7, 1])
    def read(sizes):
        source = make_dataset_source(tmp_path, rollout_batch_size=2)
        position = 0
        for count in sizes:
            for invalid in (-1, True, 0.5):
                with pytest.raises(ValueError, match="non-negative integer"):
                    source.get_samples(invalid)
            assert source.get_samples(0) == []
            groups = source.get_samples(count)
            assert [[(sample.label, sample.group_index, sample.index) for sample in group] for group in groups] == [
                [("ab"[i % 2], i, 2 * i + slot) for slot in (0, 1)] for i in range(position, position + count)
            ]
            position += count

    read()


@pytest.mark.property
@given(st.lists(st.tuples(st.integers(0, 6), st.booleans(), st.booleans()), max_size=30))
def test_reward_ignores_untrained_rows_and_segment_multiplicity(rows):
    from reef.train.slime_backend.reef_adapters.batches import rank_reward_rows, trained_reward_metrics

    # Ensure the generated step always has one active rollout. Give each rollout one distinct outcome.
    samples = [(0, True, True), *rows]
    selected = [i for i, (_, planned, _) in enumerate(samples) if planned]
    rewards = [rid / 8 if active else -20.0 for rid, _, active in samples]
    rank = {
        "raw_reward": rewards,
        "rollout_ids": [rid for rid, _, _ in samples],
        "partition": list(range(len(samples))),
        "micro_batch_indices": [selected[::2], selected[1::2]],
    }
    local = rank_reward_rows(rank, [int(active) for _, _, active in samples])
    metrics = trained_reward_metrics(local, rewards, len(selected))
    eligible = {rid for rid, planned, active in samples if planned and active}
    assert metrics["rollout/trained_rollouts"] == len(eligible)
    assert metrics["rollout/trained_reward"] == pytest.approx(sum(eligible) / (8 * len(eligible)))
