"""A save root of the Slime backend for a test of a process that runs one Slime job (``SaveRoot``).

Such a process copies a saved rollout out of its save root and puts it back before a later job. Its test needs a
save root that holds a saved rollout, and the answer of the backend to a save root that the process restored. Both
tools work on files only: they start no Ray, Slime or worker.
"""

from __future__ import annotations

from types import SimpleNamespace

from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.reef_adapters.startup import check_start_checkpoint
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage, RetentionSettings
from reef.train.slime_backend.single_job import SaveRoot

#: The disk that ``continues_rollout`` gives the storage check: empty, and large enough for any test.
EMPTY_DISK = SimpleNamespace(total=10**12, used=0, free=10**12)


def checkpoint_storage(save: SaveRoot) -> CheckpointStorage:
    return CheckpointStorage(
        RetentionSettings(),
        hf_template=str(save.root / "hf" / "{rollout_id}"),
        megatron_root=save.megatron_root,
        disk_usage=lambda path: EMPTY_DISK,
    )


def complete_rollout(save: SaveRoot, rollout_id: int, job_id: str) -> None:
    """Record in ``save`` that the job ``job_id`` saved the rollout ``rollout_id`` with its optimizer state.

    The test writes the two directories of the rollout first, with any content: the Megatron checkpoint
    (``SaveRoot.megatron_checkpoint``) and the export ``<root>/hf/<rollout_id>``. This function then writes what the
    backend writes when a save is complete: Megatron's tracker, which names the rollout as the latest, the backend's
    checkpoint record, and the start that continues the rollout (``SaveRoot.rollout_start``).
    ``CheckpointStorageError``: one of the two directories is missing.
    """
    save.megatron_tracker.write_text(str(rollout_id), encoding="utf-8")
    checkpoint_storage(save).complete(job_id, rollout_id, reward=0.0)
    SlimeStart(rollout_id, None, {}, None).write(save.rollout_start(rollout_id))


def continues_rollout(save: SaveRoot, rollout_id: int | None, load_optimizer_state: bool | None) -> bool:
    """Whether the workers of a job on ``save`` load the optimizer state when the job continues ``rollout_id``.

    The answer is the backend's own, as it gives it at the start of a job (``check_start_checkpoint``).
    ``rollout_id`` None is the startup weights. ``load_optimizer_state`` is the job's parameter. ``ValueError``: the
    workers cannot continue the rollout from ``save``, or the backend's storage check refuses ``save`` on an empty
    disk, which shows that the files of ``save`` are not the ones that the backend keeps.
    """
    reasons = checkpoint_storage(save).validate_capacity()["reasons"]
    if reasons:
        raise ValueError(f"the backend's storage check refuses the save root: {reasons}")
    return check_start_checkpoint(SimpleNamespace(save=str(save.megatron_root)), rollout_id, load_optimizer_state)
