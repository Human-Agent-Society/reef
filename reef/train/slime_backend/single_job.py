"""One job of the Slime backend in a process that no Reef service starts, such as the container of a job launcher.

Such a process has no training component. It gives Slime its options, keeps the files of the job under one save
root, and starts the job's runner itself. This module is what it needs from the backend:

- ``SaveRoot`` says where the backend keeps its starts, its jobs, its Megatron checkpoints and its checkpoint
  records, so that the process can copy and restore them.
- ``objective_family`` names the loss family of a job's objective.
- ``start_single_job`` starts the runner of the job.

Importing this module needs neither Ray nor Slime. ``start_single_job`` imports the runner, which needs both,
when it runs.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from reef.core.training_jobs import SavedCheckpoint
from reef.storage.data.training_job import TrainingJob
from reef.train.learning_rate import LearningRateScheduleState
from reef.train.local_jobs import LocalJobComponent, saved_checkpoints
from reef.train.slime_backend.arguments import NO_ROLLOUT_ENGINES, OptionValue, slime_arguments
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    START_STATE,
    SlimeStart,
    published_start,
    read_root_id,
    resolve_published_start,
    write_published_start,
)
from reef.train.slime_backend.dataset import save_root
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    MEGATRON_TRACKER,
    CheckpointStorage,
    CheckpointStorageError,
    RetentionSettings,
    checkpoint_record_path,
    hf_export_complete,
    megatron_iteration_path,
    same_checkpoint_state,
    saved_progress,
)
from reef.train.slime_backend.settings import SlimeSettings

logger = logging.getLogger(__name__)
CheckpointPublisher = Callable[[str, SavedCheckpoint], None]

#: The directory of the starts under a save root, and the name of the start that holds the startup weights.
STARTS_DIRECTORY = "reef-starts"
BASE_START = "base"
#: The directory of the jobs under a save root.
JOBS_DIRECTORY = "reef-jobs"


def objective_family(objective: str) -> str:
    """The name of the loss family of the algorithm that ``objective`` names (``SlimeAlgorithm.loss_family``).

    Two objectives train with the same kind of loss exactly when their names are equal: a subclass under another
    name keeps the family name of its base. The name is for that comparison. It is not the reference that the
    workers import a family by (``loss_family_reference``), which differs for a class of another package.
    ``ValueError`` when ``objective`` names no algorithm.
    """
    return resolve_objective(objective).loss_family


@dataclass(frozen=True)
class SaveRoot:
    """The directories of one save root of the Slime backend.

    Values: ``root`` is the save root, the directory two levels above the Hugging Face checkpoint template
    ``<root>/hf/{rollout_id}``. ``megatron_root`` is the directory of the Megatron checkpoints, which the Slime
    options ``load`` and ``save`` name. ``of_options`` gives both as absolute paths with the home directory
    expanded, as the backend's checkpoint storage reads them.
    Purpose: a process that runs one job reads the paths from it to copy a rollout's files out of the save root and
    to put them back before a later job. The backend's own component writes the same paths.
    """

    root: Path
    megatron_root: Path
    hf_template: str | None = None

    @classmethod
    def of_options(cls, save_hf: str, megatron_root: str) -> SaveRoot:
        """The save root of the Slime options ``save-hf``, a checkpoint template, and ``save``."""
        return cls(
            save_root(save_hf), Path(megatron_root).expanduser().resolve(), str(Path(save_hf).expanduser().absolute())
        )

    @property
    def base_start(self) -> Path:
        """The start of the startup weights."""
        return self.root / STARTS_DIRECTORY / BASE_START

    def rollout_start(self, rollout_id: int) -> Path:
        """The start that continues the saved rollout ``rollout_id``."""
        return self.root / STARTS_DIRECTORY / f"rollout_{rollout_id}"

    def job_directory(self, job_id: str) -> Path:
        """The directory of the job ``job_id``."""
        return self.root / JOBS_DIRECTORY / job_id

    def megatron_checkpoint(self, rollout_id: int) -> Path:
        """The Megatron checkpoint of the saved rollout ``rollout_id``."""
        return megatron_iteration_path(self.megatron_root, rollout_id)

    @property
    def megatron_tracker(self) -> Path:
        """The file in which Megatron names its latest checkpoint, as the decimal rollout ID."""
        return self.megatron_root / MEGATRON_TRACKER

    def checkpoint_record(self, rollout_id: int) -> Path:
        """The backend's record of the saved rollout ``rollout_id``."""
        return checkpoint_record_path(self.root, rollout_id)

    def publication_storage(self) -> CheckpointStorage:
        """Open the catalog for a decision alone, without reserving space or reconciling unrelated saves."""
        return CheckpointStorage(
            RetentionSettings(),
            hf_template=self.hf_template or str(self.root / "hf" / "{rollout_id}"),
            megatron_root=self.megatron_root,
        )

    def retry_publication(
        self, job_id: str, rollout_id: int, step: int, *, publish_checkpoint: CheckpointPublisher
    ) -> None:
        """Retry a recorded full-weight checkpoint without running workers or changing a terminal job result."""
        publish_saved_checkpoint(self.publication_storage(), job_id, rollout_id, step, publish_checkpoint)

    def abandon_publication(self, job_id: str, rollout_id: int, step: int) -> None:
        """Release this pending export for retention after deciding it need not reach its destination."""
        self.publication_storage().finish_publication(job_id, rollout_id, step, publish=None)

    def schedule_progress(self, rollout_id: int) -> dict[str, object]:
        """Return the exact counters to keep beside a weights-only export. Reject a missing native count."""
        start = SlimeStart.read(self.rollout_start(rollout_id))
        if start.rollout_id != rollout_id:
            raise ValueError("the start names a different rollout")
        samples, record = saved_progress(self.megatron_root, rollout_id)
        if samples is None or "scheduler_samples" not in record:
            raise ValueError("the checkpoint has no published scheduler sample count")
        schedule = None if start.schedule_state is None else start.schedule_state.to_dict()
        if "schedule_state" not in record or not same_checkpoint_state(record["schedule_state"], schedule):
            raise ValueError("the recipe schedule disagrees with the published checkpoint")
        return {"scheduler_samples": samples, "schedule_state": schedule, "next_rollout_id": rollout_id + 1}

    def write_base_start(self, *, schedule_progress: Mapping[str, object] | None = None) -> Path:
        """Start from weights. With progress from the same export, continue its schedules on fresh workers."""
        samples = None
        schedule = None
        next_rollout_id = None
        if schedule_progress is not None:
            if set(schedule_progress) != {"scheduler_samples", "schedule_state", "next_rollout_id"}:
                raise ValueError("invalid schedule progress fields")
            position = schedule_progress["next_rollout_id"]
            if type(position) is not int or position < 1:
                raise ValueError("invalid next rollout ID")
            next_rollout_id = position
            count = schedule_progress["scheduler_samples"]
            if type(count) is not int or count < 0:
                raise ValueError("invalid scheduler sample count")
            samples = count
            state = schedule_progress["schedule_state"]
            if state is not None:
                if not isinstance(state, Mapping) or set(state) != {"schedule", "completed_steps"}:
                    raise ValueError("invalid recipe schedule state")
                schedule = LearningRateScheduleState.from_dict(state)
        SlimeStart(None, None, {}, schedule, samples, next_rollout_id).write(self.base_start)
        return self.base_start


def check_publication_start(start: Path, export: Path, expected: SlimeStart, *, allow_missing: bool = False) -> None:
    """Check existing files before recovery writes a start, and require both files around the transfer."""
    state = start / START_STATE
    link = export / PUBLISHED_START
    if any(path.is_symlink() for path in (start.parent, start, state, export, link)):
        raise ValueError("unsafe checkpoint start")
    written_at = None
    if not allow_missing or link.exists():
        # The absolute start and export marker name the writer's mount. Import resolves the same
        # root and rollout on this worker, which may use another mount.
        root = start.parent.parent
        root_id = read_root_id(root)
        original = Path(published_start(export))
        resolved = str(original) if root_id is None else resolve_published_start(export, root=root, root_id=root_id)
        if resolved != str(start) or original.parts[-2:] != start.parts[-2:]:
            raise ValueError("no matching saved checkpoint for the published start")
        if original != start:
            written_at = original.parent.parent / export.relative_to(root)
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
                    start,
                    root_id=read_root_id(storage.root),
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


def saved_rollout_id(start: Path) -> int | None:
    """The rollout whose checkpoint the start directory ``start`` continues, or None for the startup weights."""
    return SlimeStart.read(start).rollout_id


def single_job_arguments(model_path: str, options: dict[str, OptionValue]) -> list[str]:
    """The Slime arguments of a job on the model at ``model_path``, with the Slime ``options`` of the process."""
    return slime_arguments({"model_path": model_path, "training_backend_options": options})


def start_single_job(
    job: TrainingJob,
    arguments: list[str],
    save: SaveRoot,
    *,
    rolls_out: bool,
    ray_address: str,
    namespace: str,
    train_timeout_seconds: float,
    publish_checkpoint: CheckpointPublisher | None = None,
) -> LocalJobComponent:
    """Start the workers of ``job`` on the Ray cluster at ``ray_address`` and return its runner.

    ``arguments`` are ``single_job_arguments``. With ``rolls_out`` the job uses Slime's own rollout loop, and the
    runner starts the rollout engines that the arguments give GPUs. Without it the job trains samples, and the
    runner starts no engine. The caller drives the runner with ``start_jobs``, ``submit``, ``status`` and ``close``.
    For full weights, ``publish_checkpoint(job_id, checkpoint)`` can durably copy each export. The caller
    bounds its duration, handles cancellation and makes retries idempotent by job and step.
    """
    from reef.train.slime_backend.runner import start_slime_runner

    settings = SlimeSettings(
        arguments=tuple(arguments) if rolls_out else (*arguments, NO_ROLLOUT_ENGINES),
        execution={"execution": {"training": "ray"}},
        ray_address=ray_address,
        namespace=namespace,
        train_timeout_s=train_timeout_seconds,
    )
    return start_slime_runner(
        settings, job, save.job_directory(job.job_id), serving=rolls_out, publish_checkpoint=publish_checkpoint
    )
