"""Repair incomplete Slime saves after the writer releases its workers.

The storage owner holds its lock throughout reconciliation and alone writes the
completed record. Recovery can discard a partial save, leave an intent pending
for re-export, or return the committed asset paths to publish.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef.storage.durable_files import fsync_dir, write_text
from reef.train.local_jobs import RESULT_FILE, saved_checkpoints
from reef.train.slime_backend.checkpoints import rollout_start_name
from reef.train.slime_backend.reef_adapters.training_job.catalog import (
    CheckpointCatalog,
    publication_step,
    same_save,
)
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    EXPORT_ONLY,
    MEGATRON_TRACKER,
    CheckpointStorageError,
    hf_export_complete,
    latest_megatron_iteration,
    megatron_iteration_path,
    pending_scheduler_path,
)

logger = logging.getLogger(__name__)


def tombstone_path(original: Path, rollout_id: int, job_id: str) -> Path:
    return original.with_name(f".reef-delete-{rollout_id}-{job_id[:12]}")


def hf_staging_entries(hf_path: Path, rollout_id: int, job_id: str) -> tuple[list[Path], list[Path]]:
    """Return ``(staging_entries, tombstones)`` under ``hf_path.parent`` for an export of ``rollout_id``."""
    if not hf_path.parent.exists():
        return [], []
    tmp_pattern = re.compile(rf"\.{re.escape(hf_path.name)}\.[0-9a-f]{{32}}\.tmp")
    staging_name = f".reef-staging-{rollout_id}"
    tombstone_prefix = f".reef-delete-staging-{rollout_id}-{job_id[:12]}-"
    staging: list[Path] = []
    tombstones: list[Path] = []
    for entry in list(hf_path.parent.iterdir()):
        if entry.name.startswith(tombstone_prefix):
            tombstones.append(entry)
        elif entry.name == staging_name or tmp_pattern.fullmatch(entry.name):
            staging.append(entry)
    return staging, tombstones


def remove_hf_staging(hf_path: Path, rollout_id: int, job_id: str) -> None:
    """Remove HF staging directories and their tombstones left by an interrupted export of ``rollout_id``."""
    staging, tombstones = hf_staging_entries(hf_path, rollout_id, job_id)
    tombstone_prefix = f".reef-delete-staging-{rollout_id}-{job_id[:12]}-"
    tombstone_names = {entry.name for entry in tombstones}
    for entry in staging:
        if f"{tombstone_prefix}{entry.name.lstrip('.')}" in tombstone_names:
            raise CheckpointStorageError(f"checkpoint and tombstone state is unsafe: {entry}")
    for entry in tombstones:
        if entry.is_symlink():
            raise CheckpointStorageError(f"checkpoint and tombstone state is unsafe: {entry}")
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        fsync_dir(entry.parent)
    for entry in staging:
        tombstone = entry.with_name(f"{tombstone_prefix}{entry.name.lstrip('.')}")
        remove_asset_durable(entry, tombstone)


def remove_asset_durable(original: Path, tombstone: Path) -> None:
    """Remove ``original`` via ``tombstone`` so a crash mid-cleanup can finish on restart."""
    if original.is_symlink() or tombstone.is_symlink() or (original.exists() and tombstone.exists()):
        raise CheckpointStorageError(f"checkpoint and tombstone state is unsafe: {original}")
    if original.exists():
        os.replace(original, tombstone)
        fsync_dir(original.parent)
    if tombstone.exists():
        if tombstone.is_dir():
            shutil.rmtree(tombstone)
        else:
            tombstone.unlink()
        fsync_dir(tombstone.parent)


def clean_uncommitted_critics(
    meta_root: Path, job_id: str, rollout_id: int, critic_paths: Sequence[Path]
) -> tuple[Path, ...]:
    """Keep critic checkpoints confirmed by their tracker and remove any partial uncommitted critic directory."""
    committed: list[Path] = []
    removed_samples = False
    for critic_path in critic_paths:
        tracker_path = critic_path.parent / MEGATRON_TRACKER
        if tracker_path.is_symlink() or critic_path.is_symlink():
            raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {critic_path}")
        critic_tracker = latest_megatron_iteration(critic_path.parent)
        if critic_tracker is not None and critic_tracker > rollout_id:
            raise CheckpointStorageError(
                f"critic tracker in {critic_path.parent} names rollout {critic_tracker}, "
                f"past save intent rollout {rollout_id}"
            )
        if critic_tracker == rollout_id:
            if not critic_path.is_dir():
                raise CheckpointStorageError(
                    f"tracker names rollout {rollout_id} but checkpoint directory is missing: {critic_path}"
                )
            committed.append(critic_path)
        else:
            remove_asset_durable(critic_path, tombstone_path(critic_path, rollout_id, job_id))
            pending_file = pending_scheduler_path(critic_path.parent, rollout_id)
            if pending_file.exists():
                pending_file.unlink(missing_ok=True)
                removed_samples = True
    if removed_samples:
        fsync_dir(meta_root)
    return tuple(committed)


def prior_complete_rollout(
    root: Path, abandoned_rollout_id: int, complete_records: Sequence[Mapping[str, Any]]
) -> int | None:
    """Return the newest complete rollout in ``root`` before ``abandoned_rollout_id`` whose directory exists."""
    candidates = [
        rollout_id
        for record in complete_records
        if (rollout_id := int(record["rollout_id"])) < abandoned_rollout_id
        and (iteration := megatron_iteration_path(root, rollout_id)).is_dir()
        and not iteration.is_symlink()
    ]
    return max(candidates) if candidates else None


def restore_tracker(root: Path, abandoned_rollout_id: int, complete_records: Sequence[Mapping[str, Any]]) -> None:
    """Restore ``root``'s Megatron tracker to the newest complete checkpoint before ``abandoned_rollout_id``."""
    previous = prior_complete_rollout(root, abandoned_rollout_id, complete_records)
    tracker = root / MEGATRON_TRACKER
    if previous is not None:
        write_text(tracker, str(previous))
    else:
        tracker.unlink(missing_ok=True)
        fsync_dir(root)


def is_owner_terminal(jobs_root: Path | None, job_id: str) -> bool:
    """Return whether ``jobs_root`` is configured and holds a terminal result file for ``job_id``."""
    return jobs_root is not None and (jobs_root / job_id / RESULT_FILE).exists()


def is_rollout_reported(jobs_root: Path | None, job_id: str, rollout_id: int) -> bool:
    """Whether the job ``job_id`` reported the checkpoint of ``rollout_id``, which Reef can then already serve."""
    return jobs_root is not None and any(
        Path(checkpoint.path).name == rollout_start_name(rollout_id)
        for checkpoint in saved_checkpoints(jobs_root / job_id)
    )


def discard_terminal_intent(
    catalog: CheckpointCatalog,
    job_id: str,
    rollout_id: int,
    hf_path: Path,
    actor_path: Path,
    committed_critics: Sequence[Path],
) -> None:
    """Discard an abandoned Case-2 or Case-3 save whose owning job is terminal and restore affected trackers.

    Remove ``hf_path`` and restore critic trackers before the actor tracker so a crash mid-cleanup re-enters
    Case 3 (before the actor tracker moves) or Case 1 (after the actor tracker moves).
    """
    records, errors = catalog.records(allow_deleting=True)
    if errors:
        raise CheckpointStorageError(f"cannot restore checkpoint trackers: {'; '.join(errors)}")
    complete = [record for record in records if record["status"] == "COMPLETE"]
    remove_asset_durable(hf_path, tombstone_path(hf_path, rollout_id, job_id))
    for critic_path in committed_critics:
        restore_tracker(critic_path.parent, rollout_id, complete)
    restore_tracker(actor_path.parent, rollout_id, complete)
    for path in (actor_path, *committed_critics):
        remove_asset_durable(path, tombstone_path(path, rollout_id, job_id))
    for iteration in (actor_path, *committed_critics):
        pending_scheduler_path(iteration.parent, rollout_id).unlink(missing_ok=True)
    fsync_dir(catalog.meta_root)
    catalog.intent_path.unlink(missing_ok=True)
    fsync_dir(catalog.meta_root)


def pending_reconcile_paths(catalog: CheckpointCatalog, intent: Mapping[str, Any]) -> set[Path]:
    """Return non-symlink paths owned by a pending save intent, including partial assets, staging, and tombstones."""
    rollout_id, job_id = intent["rollout_id"], intent["job_id"]
    hf_path, actor_path, *critic_paths = catalog.intent_assets(intent)
    paths: set[Path] = set()
    for path in (hf_path, actor_path, *critic_paths):
        tombstone = tombstone_path(path, rollout_id, job_id)
        if not path.is_symlink():
            paths.add(path)
        if not tombstone.is_symlink():
            paths.add(tombstone)
    staging, tombstones = hf_staging_entries(hf_path, rollout_id, job_id)
    for entry in (*staging, *tombstones):
        if not entry.is_symlink():
            paths.add(entry)
    return paths


def pending_intent_known_paths(catalog: CheckpointCatalog, intent: Mapping[str, Any]) -> set[Path]:
    """Return the committed checkpoint directories owned by a Case-3 pending save intent."""
    rollout_id = intent["rollout_id"]
    hf_path, actor_path, *critic_paths = catalog.intent_assets(intent)
    known: set[Path] = set()
    if (
        actor_path.is_dir()
        and not actor_path.is_symlink()
        and latest_megatron_iteration(actor_path.parent) == rollout_id
    ):
        known.add(actor_path)
    if hf_export_complete(hf_path, rollout_id):
        known.add(hf_path)
    for critic_path in critic_paths:
        if (
            critic_path.is_dir()
            and not critic_path.is_symlink()
            and latest_megatron_iteration(critic_path.parent) == rollout_id
        ):
            known.add(critic_path)
    return known


def terminal_intent_clears_tracker(catalog: CheckpointCatalog, jobs_root: Path | None) -> bool:
    """Return whether a terminal owner's pending intent explains the actor tracker and clearing it removes it.

    Read-only: takes no lock, creates no directories, and modifies nothing on disk. Callers use this during
    submission to defer the base-start stale-tracker refusal until worker-safe reconciliation runs under
    ``driver_lock``.
    """
    if (
        jobs_root is None
        or catalog.meta_root.is_symlink()
        or catalog.records_root.is_symlink()
        or catalog.receipt_path.is_symlink()
        or catalog.receipt_path.exists()
    ):
        return False
    if (catalog.megatron_root / MEGATRON_TRACKER).is_symlink():
        return False
    tracker = latest_megatron_iteration(catalog.megatron_root)
    if tracker is None:
        return False
    try:
        intent = catalog.read_pending_intent()
    except (CheckpointStorageError, OSError, ValueError):
        return False
    if (
        intent is None
        or intent["rollout_id"] != tracker
        or not is_owner_terminal(jobs_root, intent["job_id"])
        or is_rollout_reported(jobs_root, intent["job_id"], tracker)
    ):
        return False
    if publication_step(intent) is not None and hf_export_complete(catalog.pair_paths(tracker)[0], tracker):
        return False
    actor_path = catalog.intent_assets(intent)[1]
    if actor_path.is_symlink() or not actor_path.is_dir():
        return False
    records, errors = catalog.records(allow_deleting=True)
    if errors:
        return False
    if any(int(record["rollout_id"]) == tracker for record in records):
        return False
    complete = [record for record in records if record["status"] == "COMPLETE"]
    return prior_complete_rollout(catalog.megatron_root, tracker, complete) is None


def recover_intent(
    catalog: CheckpointCatalog, jobs_root: Path | None, intent: Mapping[str, Any]
) -> tuple[Path, ...] | None:
    """Reconcile an interrupted save recorded in ``saving.json`` across the three crash states.

    Case 1 (actor tracker did not advance): remove partial HF, staging, actor, critic, and staged scheduler files
    and unlink the intent so the next driver retrains ``rollout_id``. When the job already reported the export
    (``is_rollout_reported``), Reef can serve it: remove only the partial actor and critic, and return the export
    alone so the caller can commit it as the checkpoint. When ``jobs_root`` is unset, leave a complete export pending.
    Case 2 (actor tracker advanced and HF export is complete): remove any uncommitted critic directory (without
    fabricating stale critic weights) and staging leftovers. When ``jobs_root`` is unset, leave the intent pending
    so preflight neither discards nor prematurely publishes an abandoned save. When the owning job has a terminal
    result file, requested no publication and did not report the rollout, discard the HF and native assets and
    restore affected trackers.
    Otherwise return the complete assets so the caller can commit the original metadata.
    Case 3 (actor tracker advanced and HF export is missing or incomplete): remove incomplete HF, staging, and
    uncommitted critic directories. When the caller supplied ``jobs_root`` (after confirming prior worker
    release) and the owning job has a terminal result file, durably discard the abandoned assets and restore
    affected critic and actor trackers so later jobs can proceed; otherwise keep the committed actor directory
    and the intent so the resumed job can re-export HF weights without blocking capacity checks.
    """
    rollout_id, job_id = intent["rollout_id"], intent["job_id"]
    assets = catalog.intent_assets(intent)
    hf_path, actor_path, *critic_paths = assets
    for path in assets:
        if path.is_symlink():
            raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {path}")
    for iteration in (actor_path, *critic_paths):
        if (iteration.parent / MEGATRON_TRACKER).is_symlink():
            raise CheckpointStorageError(f"unsafe Megatron tracker in {iteration.parent}")
    record = catalog.completed_record(job_id, rollout_id)
    if record is not None:
        # The intent of a lost Megatron save still promises the optimizer state.
        promised = {**intent, "has_optimizer_state": False} if EXPORT_ONLY in record else intent
        if not same_save(record, promised):
            raise CheckpointStorageError("published checkpoint disagrees with the save intent")
        pending_scheduler_path(actor_path.parent, rollout_id).unlink(missing_ok=True)
        remove_hf_staging(hf_path, rollout_id, job_id)
        catalog.intent_path.unlink(missing_ok=True)
        fsync_dir(catalog.meta_root)
        return None

    actor_tracker = latest_megatron_iteration(actor_path.parent)
    if actor_tracker is not None and actor_tracker > rollout_id:
        raise CheckpointStorageError(
            f"tracker in {actor_path.parent} names rollout {actor_tracker}, past save intent rollout {rollout_id}"
        )
    if actor_tracker != rollout_id:
        # Case 1: Megatron save did not finish; clean every partial artifact and staged count.
        for critic_path in critic_paths:
            critic_tracker = latest_megatron_iteration(critic_path.parent)
            if critic_tracker is not None and critic_tracker >= rollout_id:
                raise CheckpointStorageError(
                    f"critic tracker in {critic_path.parent} advanced to {critic_tracker} "
                    f"without actor rollout {rollout_id}"
                )
        reported = is_rollout_reported(jobs_root, job_id, rollout_id)
        if (reported or jobs_root is None) and hf_export_complete(hf_path, rollout_id):
            if not reported:
                return None
            for path in (actor_path, *critic_paths):
                remove_asset_durable(path, tombstone_path(path, rollout_id, job_id))
            logger.warning(
                "the Megatron save of rollout %d of job %s was lost after its export was reported: the export is its "
                "checkpoint, and the next workers start Adam again",
                rollout_id,
                job_id,
            )
            return (hf_path,)
        remove_hf_staging(hf_path, rollout_id, job_id)
        for path in (hf_path, actor_path, *critic_paths):
            remove_asset_durable(path, tombstone_path(path, rollout_id, job_id))
        for iteration in (actor_path, *critic_paths):
            pending_scheduler_path(iteration.parent, rollout_id).unlink(missing_ok=True)
        fsync_dir(catalog.meta_root)
        catalog.intent_path.unlink(missing_ok=True)
        fsync_dir(catalog.meta_root)
        return None

    if not actor_path.is_dir():
        raise CheckpointStorageError(
            f"tracker names rollout {rollout_id} but checkpoint directory is missing: {actor_path}"
        )
    remove_hf_staging(hf_path, rollout_id, job_id)
    committed_critics = clean_uncommitted_critics(catalog.meta_root, job_id, rollout_id, critic_paths)
    if hf_export_complete(hf_path, rollout_id):
        # Case 2: actor and HF export are complete. A terminal result alone cannot authorize
        # abandoning an export for which the caller requested durable publication.
        if jobs_root is None:
            return None
        if (
            publication_step(intent) is None
            and is_owner_terminal(jobs_root, job_id)
            and not is_rollout_reported(jobs_root, job_id, rollout_id)
        ):
            logger.warning(
                "discarding abandoned Case-2 save for rollout %d of terminal job %s",
                rollout_id,
                job_id,
            )
            discard_terminal_intent(catalog, job_id, rollout_id, hf_path, actor_path, committed_critics)
            return None
        if len(committed_critics) < len(critic_paths):
            missing = [str(path) for path in critic_paths if path not in committed_critics]
            logger.warning(
                "completing rollout %d of job %s without uncommitted critic checkpoint(s) %s; "
                "the critic will continue from its earlier checkpoint or cold-start",
                rollout_id,
                job_id,
                ", ".join(missing),
            )
        return (hf_path, actor_path, *committed_critics)

    # Case 3: actor committed, HF export missing or incomplete. Clean the incomplete HF directory. Discard the
    # abandoned assets and restore trackers when the owning job is terminal (confirmed after worker release);
    # otherwise retain the committed actor checkpoint and intent so the resumed job re-exports HF weights.
    remove_asset_durable(hf_path, tombstone_path(hf_path, rollout_id, job_id))
    if is_owner_terminal(jobs_root, job_id):
        logger.warning(
            "discarding abandoned Case-3 save for rollout %d of terminal job %s",
            rollout_id,
            job_id,
        )
        discard_terminal_intent(catalog, job_id, rollout_id, hf_path, actor_path, committed_critics)

    return None
