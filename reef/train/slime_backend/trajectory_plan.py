"""Preflight the external batches and advance recipe schedules from confirmed worker progress."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import accumulate
from pathlib import Path
from typing import Any

from reef.train.learning_rate import LearningRateScheduleState
from reef.train.slime_backend.checkpoints import START_STATE, SlimeRound, SlimeStart
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.preparation import slime_payload_steps, to_slime_rollout_data
from reef.train.slime_backend.reef_adapters.batches import TrainingBatchProcessor
from reef.train.slime_backend.reef_adapters.worker_hooks import OPTIMIZER_UPDATES_METRIC


def trajectory_batches(
    payload: Mapping[str, Any],
    algorithm: SlimeAlgorithm,
    batch_processor: TrainingBatchProcessor,
    *,
    done: int,
    interval: int,
    missing_warmup_position: bool,
) -> tuple[list[tuple[int, int]], list[int] | None]:
    """Validate the exact rollout boundaries and payload slices the execution loop will use."""
    step_count = len(payload["external_step_sizes"])
    # Keep the original checkpoint boundaries even when the cursor falls inside an interval.
    runs = [
        (max(first, done), min(first + interval, step_count))
        for first in range(done - done % interval, step_count, interval)
    ]
    # Slime's --num-steps-per-rollout does not determine the boundaries of external data.
    for first, last in runs:
        algorithm.validate_rollout_steps(last - first)
    # Reuse the same step boundaries for preflight and training. A single rollout needs no index.
    offsets = list(accumulate(payload["external_step_sizes"], initial=0)) if len(runs) > 1 else None
    if done and missing_warmup_position:
        raise ValueError("resume_step with critic warm-up requires the saved rollout position")
    if type(algorithm).build_rollout_data is SlimeAlgorithm.build_rollout_data:
        # The policy builder preserves the rows and their token lengths.
        projection = {
            "rollout_ids": payload["rollout_ids"],
            "external_step_sizes": payload["external_step_sizes"],
        }
        if batch_processor.args.use_dynamic_batch_size:
            projection["tokens"] = [row[1] for row in payload["samples"]]
        batch_processor.check_external_steps(projection, done)
    else:
        # A custom builder can change the projected rows. Use the same payload slices as training.
        for first, last in runs:
            steps = slime_payload_steps(payload, first, last, rollout_offsets=offsets)
            batch_processor.check_external_steps(to_slime_rollout_data(steps, algorithm), 0, step_offset=first)
    return runs, offsets


def confirmed_updates(per_rank: Sequence[Mapping[str, Any] | None], world_size: int, planned_steps: int) -> int:
    """Require one integral count in the planned range and agreement from the entire actor group."""
    updates = [rank.get(OPTIMIZER_UPDATES_METRIC) if rank is not None else None for rank in per_rank]
    confirmed = updates[0] if updates else None
    if (
        len(updates) != world_size
        or not isinstance(confirmed, int | float)
        or not 0 <= confirmed <= planned_steps
        or int(confirmed) != confirmed
        or any(
            not isinstance(count, int | float) or isinstance(count, bool) or count != confirmed for count in updates
        )
    ):
        raise RuntimeError("Actor ranks did not agree on a valid optimizer update count.")
    return int(confirmed)


def recovered_schedule(
    starts_root: Path, rollout: SlimeRound, owned: bool, started: Mapping[str, Any]
) -> LearningRateScheduleState | None:
    """Use the confirmed schedule from the start or the intent recorded before the native save."""
    start_dir = starts_root / f"rollout_{rollout.rollout_id}"
    path = start_dir / START_STATE
    if starts_root.is_symlink() or start_dir.is_symlink() or path.is_symlink():
        raise RuntimeError(f"checkpoint start is unsafe: {path}")
    confirmed = None
    if "schedule_state" in started:
        confirmed = LearningRateScheduleState.from_dict(started["schedule_state"])
    if path.exists():
        if not owned or not path.is_file():
            raise RuntimeError(f"checkpoint start has no matching storage record: {path}")
        start = SlimeStart.read(start_dir)
        if (start.rollout_id, start.objective) != (rollout.rollout_id, rollout.objective):
            raise RuntimeError(f"checkpoint start has the wrong rollout or objective: {path}")
        recovered = start.schedule_state
        if confirmed is not None and confirmed != recovered:
            raise RuntimeError(f"checkpoint start disagrees with the confirmed schedule: {path}")
    elif confirmed is not None:
        recovered = confirmed
    else:
        # Legacy drivers did not persist the rank consensus before saving.
        return rollout.next_schedule
    if rollout.schedule_state is None:
        if recovered is None:
            return None
    elif (
        rollout.next_schedule is not None
        and recovered is not None
        and recovered.schedule == rollout.schedule_state.schedule
        and rollout.schedule_state.completed_steps
        <= recovered.completed_steps
        <= rollout.next_schedule.completed_steps
    ):
        return recovered
    raise RuntimeError(f"checkpoint start has invalid schedule progress: {path}")
