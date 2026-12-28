"""Restore the scheduler's confirmed sample count after Megatron loads a checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reef.storage.durable_files import mkdir_durable, write_text
from reef.train.slime_backend.reef_adapters.training_job.storage import pending_scheduler_path, saved_progress


def save_scheduler_progress(root: Path, rollout_id: int, count: int) -> None:
    """Write before rank zero enters Megatron's save and publishes its iteration tracker."""
    if type(count) is not int or count < 0:
        raise ValueError("invalid scheduler sample count")
    pending = pending_scheduler_path(root, rollout_id)
    mkdir_durable(pending.parent)
    write_text(pending, f"{count}\n")


def scheduler_samples_to_restore(args: Any, start_rollout_id: int, scheduler: Any) -> int:
    """Return the signed adjustment to Megatron's scheduler sample count."""
    if scheduler is None or start_rollout_id <= 0 or getattr(args, "finetune", False):
        return 0
    # Stateless Adam restores its own scheduler, including a legitimate zero.
    if getattr(args, "use_stateless_adam", False):
        return 0
    root = getattr(args, "load", None)
    current = getattr(scheduler, "num_steps", 0)
    weights_only = getattr(args, "no_load_optim", False)
    if weights_only:
        if current != 0:
            return 0
    elif not getattr(args, "override_opt_param_scheduler", False) or root != getattr(args, "save", None):
        # A native optimizer restore owns its schedule. A separate --critic-init starts a new one.
        return 0
    if root:
        iteration = start_rollout_id - 1
        selected = getattr(args, "ckpt_step", None)
        if selected is not None and selected != iteration:
            raise ValueError("scheduler checkpoint does not match the loaded rollout")
        count, _ = saved_progress(Path(root), iteration)
        if count is not None:
            # With an override, Megatron can replace num_steps with a stale consumed_train_samples.
            # Step by the difference so it refreshes both lr and weight decay with the runtime bounds.
            return count - current
    if not weights_only:
        return 0
    # Keep the approximation only for legacy checkpoints without an exact count.
    per_rollout = int(getattr(args, "rollout_batch_size", 0) or 0) * int(getattr(args, "n_samples_per_prompt", 1) or 1)
    return start_rollout_id * per_rollout


def restore_scheduler_progress(
    args: Any, start_rollout_id: int, scheduler: Any, *, startup_samples: int | None = None
) -> int:
    """Apply the signed sample adjustment and return it."""
    if startup_samples is None:
        samples = scheduler_samples_to_restore(args, start_rollout_id, scheduler)
    else:
        if scheduler is None or scheduler.num_steps != 0 or getattr(args, "ckpt_step", None) is not None:
            raise ValueError("startup scheduler progress requires fresh weights and an empty scheduler")
        samples = startup_samples
    if samples:
        scheduler.step(increment=samples)
    return samples
