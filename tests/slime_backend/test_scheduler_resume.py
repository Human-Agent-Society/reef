from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import restore_scheduler_progress


class _CosineScheduler:
    """Megatron's scheduler as far as a resume sees it: a sample counter that sets the lr."""

    def __init__(self, max_lr: float, min_lr: float, decay_samples: int) -> None:
        self.max_lr, self.min_lr, self.decay_samples = max_lr, min_lr, decay_samples
        self.num_steps = 0

    def step(self, increment: int) -> None:
        self.num_steps += increment

    @property
    def lr(self) -> float:
        ratio = min(self.num_steps / self.decay_samples, 1.0)
        return self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * ratio))


def resume_args(**overrides):
    values = {"no_load_optim": True, "finetune": False, "rollout_batch_size": 128, "n_samples_per_prompt": 1}
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.unit
def test_a_resume_without_optimizer_state_continues_the_schedule() -> None:
    # gold-run-s: cosine over 60 steps of 128, resumed after 24 of them.
    uninterrupted = _CosineScheduler(2e-6, 2e-7, 60 * 128)
    for _ in range(24):
        uninterrupted.step(128)
    resumed = _CosineScheduler(2e-6, 2e-7, 60 * 128)

    assert restore_scheduler_progress(resume_args(), 24, resumed) == 24 * 128
    assert resumed.lr == pytest.approx(uninterrupted.lr)
    assert resumed.lr < 1.4e-6


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "start_rollout_id", "loaded_steps"),
    [
        # The optimizer, and with it the scheduler, came from the checkpoint.
        ({"no_load_optim": False}, 24, 0),
        # Fine-tuning starts a new schedule on purpose.
        ({"finetune": True}, 24, 0),
        ({}, 0, 0),
        # Something already set the scheduler; stepping again would double count.
        ({}, 24, 128),
    ],
)
def test_the_schedule_is_left_alone_when_there_is_nothing_to_restore(
    overrides, start_rollout_id, loaded_steps
) -> None:
    scheduler = _CosineScheduler(2e-6, 2e-7, 60 * 128)
    scheduler.num_steps = loaded_steps

    assert restore_scheduler_progress(resume_args(**overrides), start_rollout_id, scheduler) == 0
    assert scheduler.num_steps == loaded_steps


@pytest.mark.unit
@pytest.mark.parametrize("samples", [0, 49])
def test_resume_uses_confirmed_samples_including_partial_batches(tmp_path, samples):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_text(f"{samples}\n")
    args = resume_args(load=str(tmp_path), ckpt_step=3, rollout_batch_size=16)
    scheduler = _CosineScheduler(2e-6, 2e-7, 160)
    assert restore_scheduler_progress(args, 4, scheduler) == samples
    assert scheduler.num_steps == samples


@pytest.mark.unit
@pytest.mark.parametrize("value", [b"", b"-1", b"3.5", b"1\n2", b" 4", b"\xff"])
def test_malformed_counts_do_not_select_the_legacy_estimate(tmp_path, value):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_bytes(value)
    scheduler = _CosineScheduler(2e-6, 2e-7, 128)
    with pytest.raises(ValueError, match="invalid scheduler"):
        restore_scheduler_progress(resume_args(load=str(tmp_path)), 4, scheduler)
    assert scheduler.num_steps == 0


@pytest.mark.unit
@pytest.mark.parametrize(("confirmed", "consumed"), [(49, 0), (17, 16), (0, 64)])
@pytest.mark.parametrize("ckpt_step", [3, None])
def test_optimizer_override_keeps_runtime_bounds_at_the_confirmed_sample(tmp_path, confirmed, consumed, ckpt_step):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_text(f"{confirmed}\n")
    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path),
        ckpt_step=ckpt_step,
        no_load_optim=False,
        override_opt_param_scheduler=True,
        consumed_train_samples=consumed,
    )
    # Megatron applies the runtime bounds, then replaces the scheduler count with consumed_train_samples.
    resumed = _CosineScheduler(4e-6, 2e-7, 64)
    resumed.step(consumed)
    uninterrupted = _CosineScheduler(4e-6, 2e-7, 64)
    uninterrupted.step(confirmed)

    restore_scheduler_progress(args, 4, resumed)
    assert resumed.num_steps == confirmed
    assert resumed.lr == pytest.approx(uninterrupted.lr)
    assert restore_scheduler_progress(args, 4, resumed) == 0


@pytest.mark.unit
@pytest.mark.parametrize("source", ["legacy", "critic_init", "finetune", "stateless", "native"])
def test_optimizer_resume_leaves_other_schedules_untouched(tmp_path, source):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    if source != "legacy":
        (iteration / "reef_scheduler_samples.txt").write_text("49\n")
    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path / "new" if source == "critic_init" else tmp_path),
        no_load_optim=False,
        override_opt_param_scheduler=source != "native",
        finetune=source == "finetune",
        use_stateless_adam=source == "stateless",
    )
    scheduler = _CosineScheduler(4e-6, 2e-7, 64)
    scheduler.step(16)
    assert restore_scheduler_progress(args, 4, scheduler) == 0
    assert scheduler.num_steps == 16
