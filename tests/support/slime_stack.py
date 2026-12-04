"""A Slime component over fake worker groups, and the job inputs that several Slime test modules share.

The component needs Ray, so importing this module skips a test module where Ray is missing.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from reef.train.component import JobStatus
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support.job_data import job_data_ref
from tests.support.objectives import SLIME_OBJECTIVES
from tests.support.slime_component import FakeTrainGroup, RecordingBatchProcessor, checkpoint_storage, finished
from tests.support.trajectories import policy_trajectory

from reef.train.component import TrainingJob
from reef.train.learning_rate import LearningRateSchedule
from reef.train.objectives import RecipeObjectives
from reef.train.slime_backend.component import SlimeJobRunner
from reef.train.slime_backend.reef_adapters.batches import WORKER_SWITCH_KEY
from reef.train.types import JobData

#: The suite's families and this module's test family, as one recipe declaration.
OBJECTIVES = RecipeObjectives(
    SLIME_OBJECTIVES.objectives,
    {
        **SLIME_OBJECTIVES.loss_families,
        "test-critic-warmup": "tests.slime_backend.test_slime_component:CriticWarmupFamily",
        "test-chunked-sft": "tests.slime_backend.test_slime_component:ChunkedFamily",
    },
)


def worker_args(tmp_path: Path, **overrides: object) -> SlimeArguments:
    """The arguments supervised (``sft``) workers started with, as far as the component reads them."""
    values: dict[str, object] = {
        "loss_family": "sft",
        "loss_type": "sft_loss",
        "advantage_estimator": "grpo",
        "rewards_normalization": True,
        "n_samples_per_prompt": 2,
        "rollout_batch_size": 1,
        "over_sampling_batch_size": None,
        "group_rm": False,
        "reward_key": None,
        "custom_generate_function_path": None,
        "data_source_path": None,
        "rollout_function_path": "slime.rollout.sglang_rollout.generate_rollout",
        "partial_rollout": False,
        "dynamic_sampling_filter_path": None,
        "rollout_top_p": 1.0,
        "use_rollout_routing_replay": False,
        "use_score_centering": False,
        "compute_advantages_and_returns": False,
        "use_rollout_logprobs": False,
        "custom_rollout_data_keys": ("producing_artifact_ids",),
        "reef_rollout_tensor_dtypes": {},
        "reef_external_batch_keys": (),
        "reef_rollout_log_skip_keys": (),
        "score_centering": False,
        "global_batch_size": 1,
        "num_steps_per_rollout": 1,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
        "hf_checkpoint": str(tmp_path / "model"),
        "save_hf": str(tmp_path / "hf" / "{rollout_id}"),
        "save": str(tmp_path / "megatron"),
        "megatron_to_hf_mode": "raw",
        "ref_load": None,
        "start_rollout_id": 0,
        "critic_save": None,
        "critic_save_interval": 1,
        "critic_steps_per_actor": None,
        "num_critic_only_steps": 0,
        "decoupled_lr": None,
    }
    values.update(overrides)
    return SlimeArguments(**values)


def batch_for(step: int, *, rewards: tuple[float, ...] = (1.0, 1.0)) -> JobData:
    return JobData(
        f"batch-{step}",
        tuple(
            policy_trajectory(
                f"s{step}-{index}", (1, 2, 3), (1, 1), (-0.2, -0.1), reward, artifact_id=f"artifact-{index}"
            )
            for index, reward in enumerate(rewards)
        ),
    )


def parameters(objective: str, schedule: LearningRateSchedule | None = None) -> dict[str, Any]:
    """A job's parameters with the default step schedule: one optimizer step per sample, two steps a batch."""
    if schedule is None:
        return {"objective": objective}
    return {"objective": objective, "learning_rate_schedule": schedule.to_dict()}


class Stack:
    """A Slime component over fake groups whose workers started with the supervised family.

    ``start`` follows the component's checkpoints the way Reef's job loop
    does: each job starts from the last checkpoint the previous job saved.
    """

    def __init__(
        self,
        tmp_path: Path,
        *,
        lora: bool = False,
        critic: bool = False,
        storage: CheckpointStorage | None = None,
        loss_family: str = "sft",
        rank_metrics: list[dict[str, Any]] | None = None,
        train_timeout_s: float = 600.0,
        rollout_group: Any = None,
        **overrides: object,
    ) -> None:
        self.args = worker_args(tmp_path, **overrides)
        self.root = Path(self.args.save_hf.format(rollout_id=0)).parent.parent
        if storage is None:
            storage = checkpoint_storage(self.root, critic_root=self.root / "megatron-critic" if critic else None)
        self.storage = storage
        self.group = FakeTrainGroup(
            self.args.save_hf, lora=lora, megatron_root=self.storage.megatron_root, rank_metrics=rank_metrics
        )
        self.critic = FakeTrainGroup(None, megatron_root=self.storage.critic_root) if critic else None
        self.processor = RecordingBatchProcessor()
        self.component = SlimeJobRunner(
            self.args,
            self.group,
            self.critic,
            batch_processor=self.processor,
            storage=self.storage,
            lora=lora,
            loss_family=loss_family,
            objectives=OBJECTIVES,
            train_timeout_s=train_timeout_s,
            rollout_group=rollout_group,
        )
        self.component.start_jobs()
        start_rollout_id = int(self.args.start_rollout_id or 0)
        self.start = (
            self.component.base_start
            if start_rollout_id == 0
            else str(self.root / "reef-starts" / f"rollout_{start_rollout_id - 1}")
        )

    def run(
        self,
        objective: str,
        *,
        step: int,
        batch: JobData | None = None,
        schedule: LearningRateSchedule | None = None,
    ) -> JobStatus:
        job_id = f"job-{step}"
        data = batch_for(step) if batch is None else batch
        self.component.submit(
            TrainingJob(job_id, "slime", self.start, job_data_ref(data), parameters(objective, schedule), scenario="s")
        )
        status = finished(self.component, job_id)
        if status.checkpoints:
            self.start = status.checkpoints[-1].path
        return status

    def worker_switch(self, job: int) -> Mapping[str, Any] | None:
        """What the job's data told the actor workers to switch to, if anything."""
        return self.processor.calls[job].get(WORKER_SWITCH_KEY)
