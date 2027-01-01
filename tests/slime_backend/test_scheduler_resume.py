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


@pytest.mark.property
@pytest.mark.parametrize(
    "overrides",
    [{}, {"no_load_optim": False}, {"finetune": True}],
)
def test_only_a_fresh_weights_only_schedule_replays_rollouts_once(overrides):
    uninterrupted = _CosineScheduler(2e-6, 2e-7, 60 * 128)
    # Check every resume point, including the start, end and first step past decay.
    for step in range(62):
        resumed = _CosineScheduler(2e-6, 2e-7, 60 * 128)
        expected = 0 if overrides else uninterrupted.num_steps
        args = resume_args(**overrides)
        assert restore_scheduler_progress(args, step, resumed) == expected
        assert restore_scheduler_progress(args, step + 1 if expected else step, resumed) == 0
        assert resumed.num_steps == expected
        assert resumed.lr == pytest.approx(2e-6 if overrides else uninterrupted.lr)
        uninterrupted.step(128)


@pytest.mark.property
@pytest.mark.parametrize("weights_only", [False, True])
@pytest.mark.parametrize("ckpt_step", [3, None])
def test_confirmed_progress_restores_every_partial_batch_and_signed_scheduler_adjustment(
    tmp_path, weights_only, ckpt_step
):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    uninterrupted = _CosineScheduler(4e-6, 2e-7, 64)
    # Simulate every offset from a completely skipped rollout through one past decay.
    for confirmed in range(66):
        (iteration / "reef_scheduler_samples.txt").write_text(f"{confirmed}\n")
        for consumed in (0,) if weights_only else (0, 16, 64):
            args = resume_args(
                load=str(tmp_path),
                save=str(tmp_path),
                ckpt_step=ckpt_step,
                rollout_batch_size=16,
                no_load_optim=weights_only,
                override_opt_param_scheduler=not weights_only,
                consumed_train_samples=consumed,
            )
            resumed = _CosineScheduler(4e-6, 2e-7, 64)
            resumed.step(consumed)
            assert restore_scheduler_progress(args, 4, resumed) == confirmed - consumed
            assert resumed.num_steps == confirmed and resumed.lr == pytest.approx(uninterrupted.lr)
            assert restore_scheduler_progress(args, 4, resumed) == 0
            assert resumed.num_steps == confirmed
        uninterrupted.step(1)


@pytest.mark.integration
@pytest.mark.parametrize("value", [b"", b"-1", b"3.5", b"1\n2", b" 4", b"\xff"])
def test_malformed_counts_do_not_select_the_legacy_estimate(tmp_path, value):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_bytes(value)
    scheduler = _CosineScheduler(2e-6, 2e-7, 128)
    with pytest.raises(ValueError, match="invalid scheduler"):
        restore_scheduler_progress(resume_args(load=str(tmp_path)), 4, scheduler)
    assert scheduler.num_steps == 0


@pytest.mark.integration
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
