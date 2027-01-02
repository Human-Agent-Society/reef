"""Loss families, learning rate schedules, worker metrics and row versions of the Slime component."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.execution.executor import base
from reef.execution.executor.base import ExecutorFuture
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.learning_rate import LearningRateScheduleState
from reef.train.objectives import TrainingSignal, next_steps
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.objectives.base import SlimeAlgorithm, TrainResult
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.reef_adapters import startup
from reef.train.slime_backend.runner import start_slime_runner
from tests.support.chat_templates import CharTemplate
from tests.support.grouped_pg import PG_FAMILY
from tests.support.job_data import job_data_ref
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.slime_component_jobs import (
    REWARD_OBJECTIVE,
    WARMUP,
    first_job,
    fresh_workspace,
    sao_backend_args,
    settings,
    stack_factory,
    trajectory_runner,
    worker_launch,
)
from tests.support.slime_stack import batch_for, parameters, worker_args
from tests.support.trajectories import policy_trajectory

#: The algorithm of the critic-only family below, by dotted reference.
CRITIC_WARMUP_OBJECTIVE = "tests.slime_backend.test_slime_component_objectives:CriticWarmupObjective"


class CriticWarmupFamily(SlimeAlgorithm):
    """A supervised family trained as a critic-only warmup step: the actor never steps."""

    loss_family = "test-critic-warmup"
    loss_type = "sft_loss"
    advantages = "forbidden"

    def validate_specific_args(self, args, source):
        pass

    def train(self, rollout_id, rollout_data_refs, *, actor_group, critic_group, resolve):
        return TrainResult([], actor_trained=False)


class CriticWarmupObjective(CriticWarmupFamily):
    """``CriticWarmupFamily`` under its family's name, with a state that counts the jobs and no metrics."""

    name = "test-critic-warmup"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        return TrainingSignal("train", {"steps": next_steps(state)}, {})


# -- Loss families and learning-rate schedules


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(count=st.integers(1, 4), objective=st.sampled_from([REWARD_OBJECTIVE, CRITIC_WARMUP_OBJECTIVE]))
@example(count=1, objective=REWARD_OBJECTIVE)
@example(count=1, objective=CRITIC_WARMUP_OBJECTIVE)
def test_new_loss_families_require_fresh_workers_and_begin_with_fresh_state(count, objective):
    with fresh_workspace() as (tmp_path, stacks):
        supervised = stacks(tmp_path)
        for step in range(count):
            trained = supervised.run("sft", step=step)
        assert trained.state == "finished" and trained.metrics["trained_steps"] == trained.checkpoints[-1].step
        if objective == CRITIC_WARMUP_OBJECTIVE:
            supervised.component.close()
            warmup = stacks(tmp_path, loss_family=objective, start_rollout_id=count)
            second = warmup.run(objective, step=count)
            state = SlimeStart.read(Path(second.checkpoints[0].path))
            assert (state.objective, state.algorithm_state) == (objective, {"steps": 1})
            return
        job = TrainingJob(
            f"job-{count}",
            "slime",
            supervised.start,
            job_data_ref(batch_for(count)),
            parameters(objective),
            scenario="s",
        )
        with pytest.raises(ValueError, match="these Slime workers train the loss family 'sft', not 'pg'"):
            supervised.component.submit(job)
        supervised.component.close()
        # The next job's driver starts workers of the job's family, which continue the saved rollout.
        policy = stacks(tmp_path, loss_family=PG_FAMILY, start_rollout_id=count)
        assert policy.run(REWARD_OBJECTIVE, step=count).state == "finished"
        # Each job trained with its own family, and no job carried a worker switch.
        calls = [*supervised.processor.calls, *policy.processor.calls]
        assert ["advantages" in data for data in calls] == [False] * count + [True]
        assert [supervised.worker_switch(0), policy.worker_switch(0)] == [None, None]


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(epochs=st.integers(2, 20), unknown=st.text("abcxyz", min_size=3, max_size=10))
@example(epochs=2, unknown="nothing")
def test_schedule_support_and_objective_resolution_are_checked_before_driver_start(epochs, unknown):
    with worker_launch() as (tmp_path, calls, _), stack_factory() as stacks:
        stack = stacks(tmp_path)
        pg = SLIME_ALGORITHMS["pg"]
        assert stack.component.job_parameters({"objective": pg}).objective == pg
        assert (
            stack.component.job_parameters({"objective": "sao", "scheduling": {"epochs": epochs}}).objective == "sao"
        )
        with pytest.raises(ValueError, match=f"'tttd' does not support {epochs} epochs per job"):
            stack.component.job_parameters({"objective": "tttd", "scheduling": {"epochs": epochs}})
        # A class's loss family name is no name that the component knows: a job names the class by its reference.
        with pytest.raises(ValueError, match="unknown Slime objective 'pg'"):
            stack.component.job_parameters({"objective": "pg"})
        with pytest.raises(ValueError, match=f"unknown Slime objective '{unknown}'"):
            stack.component.job_parameters({"objective": unknown})
        with pytest.raises(ValueError, match=f"unknown Slime objective '{unknown}'"):
            start_slime_runner(settings(), *first_job(tmp_path, objective=unknown))
        assert "arguments" not in calls and not calls["events"]


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(first_updates=st.integers(0, 2), second_updates=st.integers(0, 2), after_restart=st.integers(1, 2))
@example(first_updates=0, second_updates=2, after_restart=2)
@example(first_updates=1, second_updates=2, after_restart=2)
@example(first_updates=2, second_updates=2, after_restart=2)
def test_schedule_tracks_the_sum_of_updates_across_restart_and_implicit_continuation(
    first_updates, second_updates, after_restart
):
    with fresh_workspace() as (tmp_path, stacks):
        stack = stacks(tmp_path, rank_metrics=[{"_reef_optimizer_updates": first_updates}])
        first = stack.run("sft", step=0, schedule=WARMUP)
        worker_switch = stack.worker_switch(0)
        assert worker_switch is not None
        assert worker_switch["learning_rate_schedule_state"] == LearningRateScheduleState(WARMUP, 0).to_dict()
        (checkpoint,) = first.checkpoints
        assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(
            WARMUP, first_updates
        )
        if first_updates:
            assert checkpoint.metrics["learning_rate"] == pytest.approx(2.5e-5 * (first_updates - 1))
            assert checkpoint.metrics["learning_rate_schedule"] == {"name": "warmup", "completed_steps": first_updates}
        else:
            assert "learning_rate" not in checkpoint.metrics
        stack.group.rank_metrics = [{"_reef_optimizer_updates": second_updates}]
        second = stack.run("sft", step=1, schedule=WARMUP)
        # With zero updates the workers retain the same schedule state.
        switch = stack.worker_switch(1)
        if first_updates:
            assert switch["learning_rate_schedule_state"]["completed_steps"] == first_updates
        else:
            assert switch is None
        assert SlimeStart.read(Path(second.checkpoints[0].path)).schedule_state == LearningRateScheduleState(
            WARMUP, first_updates + second_updates
        )
        stack.component.close()

        restarted = stacks(tmp_path, start_rollout_id=2, rank_metrics=[{"_reef_optimizer_updates": after_restart}])
        assert restarted.start == second.checkpoints[0].path
        restarted.run("sft", step=2, schedule=WARMUP)
        assert (
            restarted.worker_switch(0)["learning_rate_schedule_state"]["completed_steps"]
            == first_updates + second_updates
        )
        # A job that selects no schedule keeps the active one.
        restarted.run("sft", step=3)
        assert (
            restarted.worker_switch(1)["learning_rate_schedule_state"]["completed_steps"]
            == first_updates + second_updates + after_restart
        )


@pytest.mark.property
@hypothesis_settings(max_examples=8, deadline=None)
@given(world_size=st.integers(1, 6), rank_counts=st.lists(st.sampled_from([None, 0, 1, 2]), min_size=1, max_size=6))
@example(world_size=2, rank_counts=[1, 1])
@example(world_size=2, rank_counts=[2, 1])
@example(world_size=2, rank_counts=[1, None])
@example(world_size=2, rank_counts=[1])
@example(world_size=4, rank_counts=[0, 0, 0, 0])
@example(world_size=3, rank_counts=[2, 2, 2])
def test_schedule_progress_requires_consensus_across_the_entire_actor_group(world_size, rank_counts):
    with trajectory_runner() as stack:
        stack.group.world_size = world_size
        stack.group.rank_metrics = [
            {} if count is None else {"_reef_optimizer_updates": count} for count in rank_counts
        ]
        status = stack.run("sft", step=0, schedule=WARMUP)
        if len(rank_counts) == world_size and None not in rank_counts and len(set(rank_counts)) == 1:
            assert status.state == "finished"
            (checkpoint,) = status.checkpoints
            assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(
                WARMUP, rank_counts[0]
            )
            assert "_reef_optimizer_updates" not in checkpoint.metrics
        else:
            assert status.state == "failed" and "Actor ranks did not agree" in status.error
            assert status.checkpoints == ()
            assert stack.group.saved == []


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(rate=st.floats(1e-8, 1e-3))
@example(rate=1e-5)
def test_incompatible_decoupled_rates_fail_before_training_or_saving(rate):
    with trajectory_runner(decoupled_lr=rate) as stack:
        status = stack.run("sft", step=0, schedule=WARMUP)
        assert status.state == "failed" and "decoupled-lr" in status.error
        assert stack.group.train_calls == []
        assert status.checkpoints == () and not stack.group.saved and not stack.processor.calls


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(lengths=st.lists(st.integers(1, 4), min_size=1, max_size=4))
@example(lengths=[2, 2])
def test_critic_only_jobs_never_advance_the_actor_schedule_or_consume_its_switch(lengths):
    with trajectory_runner(loss_family=CRITIC_WARMUP_OBJECTIVE) as stack:
        for step, rows in enumerate(lengths):
            status = stack.run(
                CRITIC_WARMUP_OBJECTIVE, step=step, batch=batch_for(step, rewards=(1.0,) * rows), schedule=WARMUP
            )
            assert status.state == "finished", status.error
            (checkpoint,) = status.checkpoints
            assert "learning_rate" not in checkpoint.metrics
            state = SlimeStart.read(Path(checkpoint.path))
            assert state.schedule_state == LearningRateScheduleState(WARMUP, 0)
            assert state.algorithm_state == {"steps": step + 1}
            assert stack.worker_switch(step) == stack.worker_switch(0)
            assert not stack.group.train_calls


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    coef=st.floats(1e-6, 1),
    invalid=st.one_of(st.floats(-1, 0), st.sampled_from([float("inf"), float("nan")])),
    alpha=st.floats(0.1, 10),
)
@example(coef=0.1, invalid=0.0, alpha=2.0)
def test_loss_family_validation_is_isolated_from_the_deployment_and_other_jobs(coef, invalid, alpha):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        deployment = worker_args(
            tmp_path,
            loss_family=None,
            loss_type="policy_loss",
            compute_advantages_and_returns=True,
            kl_coef=coef,
            offload_train=False,
            custom_critic_args_hook_path=None,
        )
        tttd_family = resolve_loss_family("tttd")
        tttd, _ = startup.loss_family_arguments(deployment, tttd_family, ["--lr=1e-06"])
        assert (tttd.loss_family, tttd.loss_type) == ("tttd", "custom_loss")
        assert tttd.loss_family_ref == "reef.train.slime_backend.objectives.tttd.algorithm:TttdAlgorithm"
        # The family's checks run on its arguments: TTTD needs a positive --kl-coef.
        with pytest.raises(RuntimeError, match="positive finite --kl-coef"):
            startup.loss_family_arguments(
                worker_args(tmp_path, loss_family=None, kl_coef=invalid, compute_advantages_and_returns=True),
                tttd_family,
                [],
            )
        # A loss type that the deployment writes stays, and must agree with the family's.
        with pytest.raises(RuntimeError, match="requires --loss-type custom_loss"):
            startup.loss_family_arguments(deployment, tttd_family, ["--loss-type=policy_loss"])
        # The family's options come from its own flags.
        sao, sao_options = startup.loss_family_arguments(
            worker_args(tmp_path, loss_family=None, **vars(sao_backend_args(loss_type="sft_loss"))),
            resolve_loss_family(SLIME_ALGORITHMS["sao"]),
            [f"--sao-lambda-alpha={alpha}", "--lr=1e-06"],
        )
        assert (sao.loss_type, sao.sao_lambda_alpha, sao_options.lambda_alpha) == ("policy_loss", alpha, alpha)
        # The deployment's arguments stay as Slime parsed them.
        assert tttd.kl_coef == deployment.kl_coef == coef
        assert (deployment.loss_family, deployment.loss_type) == (None, "policy_loss")


# -- Worker results, metrics and the rows' versions


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(timeout=st.integers(1, 86400), rank=st.integers(1, 5))
@example(timeout=43200, rank=1)
def test_metrics_from_any_pipeline_rank_survive_the_configured_worker_timeout(timeout, rank):
    with fresh_workspace() as (tmp_path, stacks), pytest.MonkeyPatch.context() as monkeypatch:
        waits = []

        class TrainingResult(ExecutorFuture):
            def result(self, timeout=None):
                waits.append(timeout)
                return {"loss": 0.1}

        # Slime logs a train step on the last pipeline stage, not on rank 0.
        stack = stacks(
            tmp_path,
            train_timeout_s=float(timeout),
            rank_metrics=[
                {"train/step": 0, "perf/step_time": 1.5},
                *[{"train/step": 0} for _ in range(rank - 1)],
                {"train/step": 0, "train/loss": 1.25, "train/grad_norm": 2.0},
            ],
        )
        stack.group.train_result = [TrainingResult()]
        monkeypatch.setattr(base, "monotonic", lambda: 100.0)

        metrics = stack.run("sft", step=0).checkpoints[0].metrics

        assert waits == [float(timeout)]
        assert (metrics["loss"], metrics["train/loss"], metrics["train/grad_norm"]) == (0.1, 1.25, 2.0)
        assert metrics["perf/step_time"] == 1.5


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(known=st.integers(1, 7), index=st.integers(0, 7))
@example(known=2, index=2)
def test_an_unknown_producing_artifact_never_shifts_other_rows(known, index):
    with trajectory_runner() as stack:
        unknown = policy_trajectory("unknown", (10, 20, 21, 22), (1, 1, 1), (-0.1, -0.2, -0.3), 1.0)
        samples = list(batch_for(0, rewards=(1.0,) * known).samples)
        samples.insert(index, unknown)
        expected = [f"artifact-{i}" for i in range(known)]
        expected.insert(index, None)
        batch = JobData("mixed", tuple(samples))
        stack.run("sft", step=0, batch=batch)
        (data,) = stack.processor.calls
        # Training metadata, not a check: the artifact that produced each sample, or None when it is unknown.
        assert data["producing_artifact_ids"] == expected


@pytest.mark.property
@hypothesis_settings(max_examples=8, deadline=None)
@given(
    prompt=st.text("abcQ1é", min_size=1, max_size=6),
    reply=st.text("xyz02é", min_size=1, max_size=6),
    reward=st.one_of(st.none(), st.floats(0, 1)),
)
@example(prompt="q", reply="ab", reward=1.0)
@example(prompt="q", reply="ab", reward=None)
def test_sft_renders_recorded_and_uploaded_rows_with_identical_masks_and_artifact_ids(prompt, reply, reward):
    steps = [{"step_id": 1, "source": "user", "message": prompt}, {"step_id": 2, "source": "agent", "message": reply}]
    row = {"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": steps}
    tokens = [2, *(100 + ord(c) for c in prompt), 9, *(100 + ord(c) for c in reply)]
    recorded = TrajectorySample({**row, "extra": {"reef": {"reward": reward, "max_tokens": len(tokens)}}})
    uploaded = TrajectorySample(row)
    with trajectory_runner() as stack:
        stack.component.template = CharTemplate()
        data = JobData("mixed", (*batch_for(0).samples, uploaded, recorded))
        status = stack.run("sft", step=0, batch=data)
        assert status.state == "finished", status.error
        (call,) = stack.processor.calls
        assert call["producing_artifact_ids"] == ["artifact-0", "artifact-1", None, None]
        assert call["tokens"][2:] == [tokens, tokens]
        assert call["loss_masks"][2:] == [[1] * len(reply)] * 2
        assert call["rewards"][2:] == [0.0, reward or 0.0]
