"""Check and replay a saved Slime export under the checkpoint store's publication lock.

Live jobs and a process retrying a finished job use the same synchronous callback
and validate the same files before and after it returns.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from reef.core.training_jobs import SavedCheckpoint
from reef.train.learning_rate import LearningRateScheduleState
from reef.train.local_jobs import saved_checkpoints
from reef.train.slime_backend.checkpoints import (
    JOBS_DIRECTORY,
    PUBLISHED_START,
    ROOT_ID_FILE,
    START_STATE,
    STARTS_DIRECTORY,
    SlimeStart,
    ensure_root_id,
    published_export_directory,
    write_published_start,
)
from reef.train.slime_backend.reef_adapters.training_job.catalog import same_checkpoint_state
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    CheckpointStorageError,
    hf_export_complete,
    recovered_start_path,
)
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

logger = logging.getLogger(__name__)
CheckpointPublisher = Callable[[str, SavedCheckpoint], None]


def check_publication_start(start: Path, export: Path, expected: SlimeStart, *, allow_missing: bool = False) -> None:
    """Check existing files before recovery writes a start, and require both files around the transfer."""
    state = start / START_STATE
    link = export / PUBLISHED_START
    if any(
        path.is_symlink() for path in (start.parent, start, state, export, link, start.parent.parent / ROOT_ID_FILE)
    ):
        raise ValueError("unsafe checkpoint start")
    written_at = published_export_directory(export, start) if not allow_missing or link.exists() else None
    if expected.rollout_id is None or not hf_export_complete(export, expected.rollout_id, written_at=written_at):
        raise CheckpointStorageError(f"incomplete checkpoint export for rollout {expected.rollout_id}")
    if (not allow_missing or state.exists()) and not same_checkpoint_state(
        asdict(SlimeStart.read(start)), asdict(expected)
    ):
        raise ValueError("the saved start disagrees with the publication")


def publish_saved_checkpoint(
    storage: CheckpointStorage,
    job_id: str,
    rollout_id: int,
    step: int,
    publish_checkpoint: Callable[[str, SavedCheckpoint], object],
) -> None:
    """Replay the same job checkpoint after a lost reply. A normal synchronous return acknowledges it."""

    def publish(record: Mapping[str, Any]) -> None:
        start = storage.root / STARTS_DIRECTORY / f"rollout_{rollout_id}"
        export = storage.pair_paths(rollout_id)[0]
        metadata = record["publication"]
        schedule = record.get("schedule_state")
        expected = SlimeStart(
            rollout_id,
            metadata["objective"],
            metadata["algorithm_state"],
            None if schedule is None else LearningRateScheduleState.from_dict(schedule),
            rollout_cursor=metadata.get("rollout_cursor"),
        )
        checkpoint = SavedCheckpoint(step, str(start), str(export), metadata["metrics"])
        directory = storage.root / JOBS_DIRECTORY / job_id

        def check_entry(*, required: bool = False) -> bool:
            saved = saved_checkpoints(directory)
            # Cancellation can leave an earlier step, but its paths must belong to another rollout.
            recorded = bool(saved and saved[-1].step == step)
            earlier = saved[:-1] if recorded else saved
            if any(
                entry.step >= step or entry.path == checkpoint.path or entry.artifact_path == checkpoint.artifact_path
                for entry in earlier
            ):
                raise ValueError(f"no matching saved checkpoint for job {job_id} step {step}")
            if not recorded:
                if required:
                    raise ValueError("the saved checkpoint disappeared during publication")
                return False
            if saved[-1] != checkpoint or not same_checkpoint_state(saved[-1].metrics, checkpoint.metrics):
                raise ValueError(f"no matching saved checkpoint for job {job_id} step {step}")
            return True

        # A crash or cancellation can leave a complete pair without a job entry. Finish only
        # missing start files in that case. Never change the terminal result or checkpoint list.
        recorded = check_entry()
        if not recorded:
            check_publication_start(start, export, expected, allow_missing=True)
            if not (export / PUBLISHED_START).exists():
                write_published_start(
                    export,
                    recovered_start_path(export, start),
                    root_id=ensure_root_id(storage.root),
                    relative_start=start.relative_to(storage.root).as_posix(),
                )
            if not (start / START_STATE).exists():
                expected.write(start)
        check_publication_start(start, export, expected)
        before = time.monotonic()
        try:
            # The publisher can mutate its metrics without changing the journal we compare against.
            result = publish_checkpoint(job_id, deepcopy(checkpoint))
            if result is not None:
                raise TypeError("a synchronous checkpoint publisher must return None")
            check_entry(required=recorded)
            check_publication_start(start, export, expected)
        except Exception:
            logger.exception("job %s step %d publication failed after %.3fs", job_id, step, time.monotonic() - before)
            raise
        logger.info("job %s step %d published in %.3fs", job_id, step, time.monotonic() - before)

    storage.finish_publication(job_id, rollout_id, step, publish=publish)
