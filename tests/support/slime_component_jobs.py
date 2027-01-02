"""Workers, settings and jobs for tests of the Slime component.

The component needs Ray, so importing this module skips a test module where Ray is missing.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.training.job_data import JobData, trajectories
from reef.storage.data.training_job import TrainingJob
from reef.train.learning_rate import LearningRateSchedule
from reef.train.objectives import TrainingSignal, next_steps
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.reef_adapters import startup
from reef.train.slime_backend.reef_adapters.preflight import PYTORCH_ALLOCATOR_ENVS, SLIME_EXPANDABLE_SEGMENTS_ENV
from reef.train.slime_backend.settings import SlimeSettings
from tests.support.grouped_pg import PgAlgorithm
from tests.support.job_data import job_data_ref
from tests.support.slime_component import FakeTrainGroup, checkpoint_storage
from tests.support.slime_stack import Stack, batch_for, parameters, worker_args

#: A policy algorithm over the suite's ``pg`` family, named by dotted reference like a cookbook method's.
REWARD_OBJECTIVE = "tests.support.slime_component_jobs:RewardObjective"
WARMUP = LearningRateSchedule("warmup", 1e-4, warmup_steps=4)


class RewardObjective(PgAlgorithm):
    """Every sample's reward as its advantage, over Slime's policy loss."""

    name = "test-reward-pg"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        advantages = tuple(trajectory_reward(item) for item in trajectories(batch))
        return TrainingSignal("train", {"steps": next_steps(state)}, {}, advantages)


@contextmanager
def stack_factory():
    """Build stacks and close their components after the test."""
    built: list[Stack] = []

    def build(tmp_path: Path, **options: Any) -> Stack:
        stack = Stack(tmp_path, **options)
        built.append(stack)
        return stack

    try:
        yield build
    finally:
        for stack in built:
            stack.component.close()


@contextmanager
def fresh_workspace():
    with TemporaryDirectory() as root, stack_factory() as build:
        yield Path(root).resolve(), build


@contextmanager
def trajectory_runner(**options):
    with fresh_workspace() as (root, build):
        yield build(root, **options)


@contextmanager
def worker_launch():
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        yield root, stub_workers(root, patch), patch


def stub_workers(tmp_path, monkeypatch):
    """Replace Slime's parser, the Ray resources and the workers; record what ``start_slime_runner`` gives them."""
    calls: dict[str, Any] = {"events": []}
    # Slime's parse of the deployment's options, which name no loss family.
    args = worker_args(
        tmp_path,
        loss_family=None,
        loss_type="policy_loss",
        num_rollout=1,
        debug_train_only=False,
        debug_rollout_only=False,
        colocate=False,
        offload_rollout=False,
        rollout_num_gpus=0,
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        reef_executor_backend="ray",
        custom_megatron_init_path=None,
        custom_critic_args_hook_path=None,
        megatron_lora_rank=0,
        use_critic=True,
        # A ppo critic: Slime offloads the trainer and turns off the CPU copy of its buffers.
        offload_train=True,
        disable_grad_buffers_cpu_backup=True,
        disable_param_buffers_cpu_backup=True,
        train_env_vars={},
        use_wandb=False,
        wandb_key=None,
        megatron_to_hf_mode="raw",
        no_save_optim=False,
        release_train=False,
        load=str(tmp_path / "megatron"),
        save=str(tmp_path / "megatron"),
        no_load_optim=False,
    )

    def parse(arguments):
        calls["arguments"] = list(arguments)
        return args

    class Resources:
        def __init__(self, received, **options):
            # The job's loss family applies to a copy of the deployment's arguments.
            calls["job_args"] = received
            calls["resources"] = options
            self.placement_groups = {"actor": "training-bundles", "critic": "training-bundles", "rollout": None}

        def start(self):
            calls["events"].append("start")

        def adopt(self, placement_groups):
            calls["events"].append(f"adopt:{placement_groups['actor']}")
            self.placement_groups = placement_groups

        def close(self):
            calls["events"].append("close")

    worker_class = type("ReefMegatronTrainRayActor", (), {})

    def create_groups(received, placement_groups, *, actor_cls, train_timeout_s):
        assert received is calls["job_args"] and actor_cls is worker_class
        calls["timeout"] = train_timeout_s
        calls["placement_groups"] = placement_groups
        if calls.get("group_error"):
            raise RuntimeError("workers failed to start")
        calls["groups"] = (FakeTrainGroup(args.save_hf), FakeTrainGroup(None))
        return calls["groups"]

    def storage(received, retention, check_capacity=True, jobs_root=None, reconcile=False):
        calls["retention"] = retention
        return checkpoint_storage(tmp_path, critic_root=tmp_path / "megatron-critic")

    from reef.train.slime_backend.reef_adapters import slime_arguments

    monkeypatch.setattr(startup, "parse_slime_args", parse)
    monkeypatch.setattr(
        startup,
        "configure_executors",
        lambda received, execution, arguments: calls.update(execution=execution),
    )
    monkeypatch.setattr(startup, "slime_executor_class", lambda backend: None)
    monkeypatch.setattr(slime_runner, "SlimeDeploymentResources", Resources)
    calls["resources_class"] = Resources
    monkeypatch.setattr(slime_runner, "create_train_groups", create_groups)
    monkeypatch.setattr(slime_component, "prepare_checkpoint_storage", storage)
    monkeypatch.setattr(slime_runner, "prepare_checkpoint_storage", storage)
    monkeypatch.setattr(slime_arguments, "configure_reef_loss_args", lambda received: None)
    # The worker class loads torch, Megatron and Slime's Ray actor; the fake groups never start it.
    worker_module = types.ModuleType("reef.train.slime_backend.reef_adapters.megatron.train_actor")
    worker_module.ReefMegatronTrainRayActor = worker_class  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    monkeypatch.setenv("PYTHONPATH", "/repo")
    for name in (
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "NCCL_NVLS_ENABLE",
        *startup.TASK_ENVIRONMENT_CREDENTIALS,
        *startup.TASK_ENVIRONMENT_ENDPOINTS,
        *PYTORCH_ALLOCATOR_ENVS,
        SLIME_EXPANDABLE_SEGMENTS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    calls["args"] = args
    return calls


def first_job(tmp_path: Path, rollout_id: int | None = None, objective: str = "sft") -> tuple[TrainingJob, Path]:
    """A job of ``objective`` in the save root ``tmp_path`` (``worker_args``) that continues rollout ``rollout_id``,
    or the startup weights, and its directory."""
    start = tmp_path / "reef-starts" / ("base" if rollout_id is None else f"rollout_{rollout_id}")
    SlimeStart(rollout_id, None, {}, None).write(start)
    job = TrainingJob("job-0", "slime", str(start), job_data_ref(batch_for(0)), parameters(objective), scenario="s")
    return job, tmp_path / "reef-jobs" / "job-0"


def settings(*arguments: str, **changes: Any) -> SlimeSettings:
    """The deployment's Slime settings, with ``arguments`` after the retention options and ``--seq-length``."""
    return SlimeSettings(
        arguments=(
            "--reef-checkpoint-policy=best_reward",
            "--reef-checkpoint-max-storage=100GiB",
            "--seq-length=4096",
            *arguments,
        ),
        execution={"execution": {"training": "ray"}},
        ray_address="ray://head:10001",
        namespace="test",
        train_timeout_s=43200.0,
        **changes,
    )


def start_args(tmp_path: Path, **overrides: object) -> SimpleNamespace:
    """The arguments that ``load_start_checkpoint`` reads and sets, for the save root ``tmp_path / "megatron"``."""
    values: dict[str, object] = {
        "save": str(tmp_path / "megatron"),
        "load": str(tmp_path / "megatron"),
        "no_load_optim": False,
        "no_load_rng": False,
        "finetune": False,
        "ckpt_step": None,
        "reef_load_optimizer_state": None,
    }
    return SimpleNamespace(**{**values, **overrides})


def sao_backend_args(**overrides) -> SimpleNamespace:
    values = {
        "loss_type": "policy_loss",
        "use_rollout_logprobs": False,
        "custom_advantage_function_path": "reef.train.slime_backend.objectives.sao.worker.sao_advantages",
        "custom_pg_loss_function_path": "reef.train.slime_backend.objectives.sao.worker.sao_loss",
        "use_critic": True,
        "eps_clip": 0.3,
        "eps_clip_high": 5.0,
        "critic_steps_per_actor": 2,
        "num_critic_only_steps": 0,
        "sao_length_adaptive_lambda": True,
        "sao_lambda_alpha": 1.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)
