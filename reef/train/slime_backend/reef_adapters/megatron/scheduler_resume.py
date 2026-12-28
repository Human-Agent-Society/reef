"""Keep the scheduler's confirmed sample count when a Megatron checkpoint omits optimizer state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reef.storage.durable_files import mkdir_durable, write_text
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    SCHEDULER_SAMPLES,
    megatron_iteration_path,
    saved_progress,
)


def save_scheduler_progress(root: Path, rollout_id: int, count: int) -> None:
    """Write before rank zero enters Megatron's save and publishes its iteration tracker."""
    if type(count) is not int or count < 0:
        raise ValueError("invalid scheduler sample count")
    directory = megatron_iteration_path(root, rollout_id)
    if directory.is_symlink():
        raise ValueError(f"unsafe scheduler checkpoint directory: {directory}")
    mkdir_durable(directory)
    write_text(directory / SCHEDULER_SAMPLES, f"{count}\n")


def scheduler_samples_to_restore(args: Any, start_rollout_id: int, scheduler: Any) -> int:
    """Samples to step ``scheduler`` by after a resume; zero when there is nothing to restore."""
    if scheduler is None or not getattr(args, "no_load_optim", False) or getattr(args, "finetune", False):
        return 0
    if start_rollout_id <= 0 or getattr(scheduler, "num_steps", 0) != 0:
        return 0
    # Stateless Adam restores its own scheduler, including a legitimate zero.
    if getattr(args, "use_stateless_adam", False):
        return 0
    root = getattr(args, "load", None)
    if root:
        iteration = start_rollout_id - 1
        selected = getattr(args, "ckpt_step", None)
        if selected is not None and selected != iteration:
            raise ValueError("scheduler checkpoint does not match the loaded rollout")
        count, _ = saved_progress(Path(root), iteration)
        if count is not None:
            return count
    # Keep the approximation only for legacy checkpoints without an exact count.
    per_rollout = int(getattr(args, "rollout_batch_size", 0) or 0) * int(getattr(args, "n_samples_per_prompt", 1) or 1)
    return start_rollout_id * per_rollout


def restore_scheduler_progress(
    args: Any, start_rollout_id: int, scheduler: Any, *, startup_samples: int | None = None
) -> int:
    """Step ``scheduler`` to the resumed rollout and return the samples it was advanced by."""
    if startup_samples is None:
        samples = scheduler_samples_to_restore(args, start_rollout_id, scheduler)
    else:
        if scheduler is None or scheduler.num_steps != 0 or getattr(args, "ckpt_step", None) is not None:
            raise ValueError("startup scheduler progress requires fresh weights and an empty scheduler")
        samples = startup_samples
    if samples:
        scheduler.step(increment=samples)
    return samples
