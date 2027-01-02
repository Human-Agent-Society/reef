"""Bound Slime checkpoint pairs with locked admission, protected recovery assets,
and restart-safe tombstone reclamation."""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import stat
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any

from reef.storage.durable_files import fsync_dir, mkdir_durable, read_json, write_json
from reef.train.slime_backend.checkpoints import ROOT_ID_FILE, ensure_root_id
from reef.train.slime_backend.reef_adapters.training_job.catalog import (
    CheckpointCatalog,
    Inventory,
    check_assets,
    finite_or_none,
    publication_step,
    same_checkpoint_state,
    same_save,
    validate_identity,
)
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    EXPORT_ONLY,
    MEGATRON_TRACKER,
    SCHEDULER_SAMPLES,
    CheckpointStorageError,
    checkpoint_record_path,
    critic_checkpoint_due,
    hf_export_complete,
    latest_megatron_iteration,
    pending_scheduler_path,
    read_scheduler_count,
    saved_progress,
)
from reef.train.slime_backend.reef_adapters.training_job.recovery import (
    clean_uncommitted_critics,
    pending_intent_known_paths,
    pending_reconcile_paths,
    recover_intent,
    remove_hf_staging,
    terminal_intent_clears_tracker,
    tombstone_path,
)
from reef.train.slime_backend.reef_adapters.training_job.retention import (
    RetentionCandidate,
    RetentionSettings,
    retention_plan,
)


class LockState(threading.local):
    """Per-thread set of checkpoint storage lock paths currently held by this thread."""

    def __init__(self) -> None:
        self.held: set[Path] = set()


LOCK_STATE = LockState()


def lock_publication(locks: ExitStack, path: Path, rollout_id: int) -> None:
    """Hold the record lock until the callback and the durable decision both finish."""
    handle = locks.enter_context(path.open("r+b"))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise CheckpointStorageError(f"checkpoint publication in progress for rollout {rollout_id}") from exc


class CheckpointStorage:
    """Own paired Slime HF and Megatron checkpoints under one local byte cap."""

    def __init__(
        self,
        config: RetentionSettings,
        *,
        hf_template: str,
        megatron_root: str | Path,
        critic_root: str | Path | None = None,
        source_hf: str | Path | None = None,
        source_megatron: str | Path | None = None,
        measure: Callable[[Path], int] | None = None,
        disk_usage: Callable[[Path], Any] = shutil.disk_usage,
        lora: bool = False,
        critic_save_interval: int = 1,
        saves_optimizer: bool = True,
        jobs_root: str | Path | None = None,
    ) -> None:
        self.config = config
        self._lora = bool(lora)
        self._saves_optimizer = saves_optimizer
        self.jobs_root = _optional_path(jobs_root)
        if (
            not isinstance(critic_save_interval, int)
            or isinstance(critic_save_interval, bool)
            or critic_save_interval < 1
        ):
            raise ValueError("critic_save_interval must be a positive integer")
        self.critic_save_interval = critic_save_interval
        template = Path(hf_template).expanduser()
        if "{rollout_id}" not in template.name:
            raise ValueError("HF checkpoint template must contain {rollout_id} in its basename")
        self.hf_root = template.parent.resolve()
        self.hf_template = str(self.hf_root / template.name)
        self.megatron_root = Path(megatron_root).expanduser().resolve()
        if self.hf_root == self.megatron_root or self.hf_root.parent != self.megatron_root.parent:
            raise ValueError("HF and Megatron checkpoints must use distinct directories under one checkpoint root")
        self.critic_root = None if critic_root is None else Path(critic_root).expanduser().resolve()
        if self.critic_root is not None and (
            self.critic_root in {self.hf_root, self.megatron_root}
            or self.critic_root.parent != self.megatron_root.parent
        ):
            raise ValueError("critic checkpoints must use a distinct directory under the same checkpoint root")
        self.root = self.hf_root.parent
        self.source_hf = _optional_path(source_hf)
        self.source_megatron = _optional_path(source_megatron)
        self.catalog = CheckpointCatalog(self.hf_template, self.megatron_root)
        self.meta_root = self.catalog.meta_root
        self.records_root = self.catalog.records_root
        self.estimate_path = self.meta_root / "estimate.json"
        self.intent_path = self.catalog.intent_path
        self.receipt_path = self.catalog.receipt_path
        self.lock_path = self.meta_root / "storage.lock"
        self._measure = measure or _allocated_bytes
        self._source_measure = (
            self._measure if measure is not None else lambda path: _allocated_bytes(path, follow_symlinks=True)
        )
        self._disk_usage = disk_usage

    def validate_capacity(self, *, active_rollouts: set[int] | None = None, reconcile: bool = True) -> dict[str, Any]:
        """Validate that the store can reserve the next checkpoint pair.

        Pass ``reconcile=False`` when prior worker release has not been confirmed
        so inspection neither publishes nor deletes in-progress checkpoints,
        staging directories, receipts, tombstones, or ``saving.json``.
        """
        with self.hold_lock():
            if reconcile:
                inventory = self._reconcile()
                deferred_paths: set[Path] = set()
            else:
                inventory, deferred_paths = self.inspect_without_reconcile()
            plan = self._plan(
                active_rollouts or set(),
                inventory,
                deferred_paths=deferred_paths,
                defer_pending=not reconcile,
            )
            if int(plan["reservation_bytes"]) <= 0:
                raise ValueError("cannot estimate one paired checkpoint from source or completed checkpoints")
            return plan

    def _estimate(self, records: list[dict[str, Any]]) -> int:
        # Retain the high-water mark after deletion so future reservations
        # cannot underestimate a previously observed checkpoint pair.
        persisted = (read_json(self.estimate_path) or {}).get("bytes", 0)
        persisted = persisted if isinstance(persisted, int) else 0
        return max(
            self._source_estimate,
            persisted,
            *(int(record["bytes"]) for record in records),
        )

    @contextmanager
    def admit(
        self,
        *,
        rollout_id: int,
        active_rollouts: set[int] | None = None,
    ) -> Iterator[dict[str, Any]]:
        # Hold the lock through the caller's train/save work so another job
        # cannot consume this reservation.
        with self.hold_lock():
            active = active_rollouts or set()
            inventory = self._reconcile()
            pending = self.read_pending_intent()
            if pending is not None:
                raise CheckpointStorageError(
                    f"rollout {pending['rollout_id']} of job {pending['job_id']} has an incomplete save; "
                    f"cannot admit rollout {rollout_id}"
                )
            if any(path.exists() or path.is_symlink() for path in self.asset_paths(rollout_id)):
                raise CheckpointStorageError(f"checkpoint pair target already exists for rollout {rollout_id}")
            plan, inventory = self.apply_plan_deletions(active, inventory)
            if not plan["blocked"]:
                # A previous attempt may have staged a count without starting a native save.
                for iteration in self.required_assets(rollout_id)[1:]:
                    pending_scheduler_path(iteration.parent, rollout_id).unlink(missing_ok=True)
            yield plan

    def apply_plan_deletions(
        self, active_rollouts: set[int], inventory: Inventory
    ) -> tuple[dict[str, Any], Inventory]:
        """Compute a capacity plan and apply evictions until the plan is clear or blocked."""
        plan = self._plan(active_rollouts, inventory)
        while not plan["blocked"] and plan["delete"]:
            records, errors = inventory
            catalog = {int(record["rollout_id"]): record for record in records}
            for candidate in plan["delete"]:
                self._delete(catalog.pop(int(candidate)))
            inventory = list(catalog.values()), errors
            plan = self._plan(active_rollouts, inventory)
        return plan, inventory

    def prepare_recovery_space(self, *, active_rollouts: set[int] | None = None) -> dict[str, Any]:
        """Reconcile and apply required evictions before re-exporting a Case-3 Hugging Face checkpoint."""
        with self.hold_lock():
            inventory = self._reconcile()
            plan, _ = self.apply_plan_deletions(active_rollouts or set(), inventory)
            return plan

    def check_rollout_owner(self, job_id: str, rollout_id: int) -> bool:
        return self.completed_record(job_id, rollout_id) is not None

    def completed_record(self, job_id: str, rollout_id: int) -> dict[str, Any] | None:
        return self.catalog.completed_record(job_id, rollout_id)

    def read_pending_intent(self) -> dict[str, Any] | None:
        return self.catalog.read_pending_intent()

    def saved_assets(self, rollout_id: int, assets: Sequence[Path]) -> dict[str, int | None]:
        """Identify the synchronized export and native saves, including each role's sample count."""
        check_assets(assets)
        export, *iterations = assets
        counts: dict[str, int | None] = {str(export.relative_to(self.root)): None}
        for iteration in iterations:
            root = iteration.parent
            if (root / MEGATRON_TRACKER).is_symlink() or latest_megatron_iteration(root) != rollout_id:
                raise CheckpointStorageError(f"tracker does not confirm rollout {rollout_id} in {root}")
            counts[str(iteration.relative_to(self.root))] = saved_progress(root, rollout_id)[0]
        return counts

    def begin_save(
        self,
        job_id: str,
        rollout_id: int,
        *,
        reward: float | None,
        schedule_state: Mapping[str, Any] | None,
        publication: Mapping[str, object] | None = None,
    ) -> None:
        """Persist the pre-save intent before workers write Megatron, Hugging Face, or critic checkpoints."""
        validate_identity(job_id, rollout_id)
        if self.meta_root.is_symlink() or self.intent_path.is_symlink():
            raise CheckpointStorageError("unsafe checkpoint save intent")
        if self.intent_path.exists():
            raise CheckpointStorageError(f"a previous save intent still exists: {self.intent_path}")
        if publication is not None:
            if self._lora:
                raise ValueError("checkpoint publication requires full weights")
            publication_step({"publication": publication})
        assets = [str(path.relative_to(self.root)) for path in self.required_assets(rollout_id)]
        root_id_path = self.root / ROOT_ID_FILE
        if root_id_path.is_symlink():
            raise CheckpointStorageError(f"unsafe checkpoint root id: {root_id_path}")
        ensure_root_id(self.root)
        write_json(
            self.intent_path,
            {
                "version": 1,
                "job_id": job_id,
                "rollout_id": rollout_id,
                "has_optimizer_state": self._saves_optimizer,
                "assets": assets,
                "reward": finite_or_none(reward),
                "schedule_state": schedule_state,
                **({"publication": publication} if publication is not None else {}),
            },
        )

    def is_hf_export_complete(self, rollout_id: int) -> bool:
        """Return whether the Hugging Face export for ``rollout_id`` carries its completion marker."""
        return hf_export_complete(self.pair_paths(rollout_id)[0], rollout_id)

    def matching_save_intent(self, job_id: str, rollout_id: int) -> dict[str, Any] | None:
        intent = self.read_pending_intent()
        if intent is not None and (intent["job_id"], intent["rollout_id"]) != (job_id, rollout_id):
            raise CheckpointStorageError(
                f"pending save intent belongs to rollout {intent['rollout_id']} of job {intent['job_id']}, "
                f"not rollout {rollout_id} of job {job_id}"
            )
        return intent

    def finish_pending_save(self, job_id: str, rollout_id: int) -> None:
        """Publish a Case-3 rollout after its Hugging Face export finishes, preserving the intent's metadata."""
        with self.hold_lock():
            intent = self.matching_save_intent(job_id, rollout_id)
            if intent is None:
                raise CheckpointStorageError(f"no pending save intent exists for rollout {rollout_id}")
            # Do not replace a receipt left by an interrupted catalog write.
            if (receipt := self.catalog.read_save_receipt()) is not None:
                self.finish_saved(receipt)
                return
            assets = self.catalog.intent_assets(intent)
            hf_path, actor_path, *critic_paths = assets
            check_assets((actor_path,))
            if not self.is_hf_export_complete(rollout_id):
                raise CheckpointStorageError(f"checkpoint HF export is incomplete for rollout {rollout_id}: {hf_path}")
            if (actor_path.parent / MEGATRON_TRACKER).is_symlink() or latest_megatron_iteration(
                actor_path.parent
            ) != rollout_id:
                raise CheckpointStorageError(f"tracker does not confirm rollout {rollout_id} in {actor_path.parent}")
            committed_critics = clean_uncommitted_critics(self.meta_root, job_id, rollout_id, critic_paths)
            committed_assets = (hf_path, actor_path, *committed_critics)
            remove_hf_staging(hf_path, rollout_id, job_id)
            self.write_save_receipt(
                job_id,
                rollout_id,
                committed_assets,
                intent,
                reward=intent["reward"],
                schedule_state=intent["schedule_state"],
            )

    def record_saved(
        self, job_id: str, rollout_id: int, *, reward: float | None, schedule_state: Mapping[str, Any] | None
    ) -> None:
        """Record the workers' successful synchronous saves while admission holds the storage lock."""
        required = self.required_assets(rollout_id)
        check_assets(required)
        intent = self.matching_save_intent(job_id, rollout_id)
        if intent is not None and not self.is_hf_export_complete(rollout_id):
            raise CheckpointStorageError(f"checkpoint HF export is incomplete for rollout {rollout_id}: {required[0]}")
        self.write_save_receipt(
            job_id, rollout_id, required, intent, reward=finite_or_none(reward), schedule_state=schedule_state
        )

    def write_save_receipt(
        self,
        job_id: str,
        rollout_id: int,
        assets: Sequence[Path],
        intent: Mapping[str, Any] | None,
        *,
        reward: float | None,
        schedule_state: Mapping[str, Any] | None,
    ) -> None:
        """Persist the synchronized assets and their metadata before publishing the catalog record."""
        receipt = {
            "job_id": job_id,
            "rollout_id": rollout_id,
            "has_optimizer_state": self._saves_optimizer if intent is None else intent["has_optimizer_state"],
            "assets": self.saved_assets(rollout_id, assets),
            "reward": reward,
            "schedule_state": schedule_state,
            **({"publication": intent["publication"]} if intent and "publication" in intent else {}),
        }
        write_json(self.receipt_path, receipt)
        self.finish_saved(receipt)

    def finish_saved(self, receipt: Mapping[str, Any], *, abandoning: bool = False) -> None:
        """Finish catalog publication before capacity checks classify the saved pair as unowned.

        The receipt describes the finished save. This driver's optimizer and critic settings apply to later saves.
        """
        rollout_id, job_id = receipt["rollout_id"], receipt["job_id"]
        validate_identity(job_id, rollout_id)
        publication_step(receipt)
        publication = receipt.get("publication")
        intent = self.read_pending_intent()
        assets = self.catalog.receipt_assets(receipt)
        if intent is not None:
            expected = self.catalog.intent_assets(intent)
            # Recovery can omit a critic only after removing its uncommitted save.
            if len(expected) > len(assets):
                critic = expected[-1]
                if (
                    not critic.exists()
                    and not critic.is_symlink()
                    and latest_megatron_iteration(critic.parent) != rollout_id
                ):
                    expected = expected[:-1]
            if not same_save(intent, receipt) or assets != expected:
                raise CheckpointStorageError("checkpoint save intent disagrees with the save receipt")
        record = self.completed_record(job_id, rollout_id)
        if (
            publication is not None
            and not abandoning
            and (record is None or record.get("publication_result") != "abandoned")
            and not self.is_hf_export_complete(rollout_id)
        ):
            raise CheckpointStorageError(f"incomplete checkpoint export for rollout {rollout_id}")
        if not same_checkpoint_state(receipt["assets"], self.saved_assets(rollout_id, assets)):
            raise CheckpointStorageError("checkpoint assets disagree with the save receipt")
        if record is None:
            self.complete(
                job_id,
                rollout_id,
                reward=receipt["reward"],
                schedule_state=receipt["schedule_state"],
                assets=assets,
                has_optimizer_state=receipt["has_optimizer_state"],
                publication=publication,
            )
        elif not same_save(record, receipt) or ("assets" in record and self.catalog.intent_assets(record) != assets):
            raise CheckpointStorageError("published checkpoint disagrees with the save receipt")
        self.receipt_path.unlink()
        self.intent_path.unlink(missing_ok=True)
        fsync_dir(self.meta_root)

    def complete(
        self,
        job_id: str,
        rollout_id: int,
        *,
        reward: float | None,
        schedule_state: Mapping[str, Any] | None = None,
        assets: Sequence[Path] | None = None,
        has_optimizer_state: bool | None = None,
        publication: Mapping[str, object] | None = None,
    ) -> None:
        """Publish the saved rollout. ``assets`` and ``has_optimizer_state`` default to this driver's settings."""
        assets = self.required_assets(rollout_id) if assets is None else assets
        check_assets(assets)
        published = self.completed_record(job_id, rollout_id)
        # The first asset is the HF export. Each native checkpoint owns its own scheduler.
        samples = {}
        for iteration in assets[1:]:
            count, record = saved_progress(iteration.parent, rollout_id)
            if "scheduler_samples" in record and (
                record.get("job_id") != job_id
                or "schedule_state" not in record
                or not same_checkpoint_state(record["schedule_state"], schedule_state)
            ):
                raise ValueError("the job or recipe schedule differs from the published checkpoint")
            if count is not None:
                pending = pending_scheduler_path(iteration.parent, rollout_id)
                if not record and pending.exists():
                    os.replace(pending, iteration / SCHEDULER_SAMPLES)
                    fsync_dir(iteration)
                    fsync_dir(pending.parent)
                samples[iteration.parent.name] = count
        # A crash after publication can leave the job without its rollout entry. The next
        # driver's optimizer policy describes future saves, never the checkpoint it loaded.
        if published is not None:
            return
        pair_bytes = sum(self._measure(path) for path in assets)
        previous = (read_json(self.estimate_path) or {}).get("bytes", 0)
        previous = previous if isinstance(previous, int) else 0
        write_json(self.estimate_path, {"bytes": max(previous, pair_bytes)})
        write_json(
            self._record_path(rollout_id),
            {
                "version": 1,
                "status": "COMPLETE",
                "job_id": job_id,
                "rollout_id": rollout_id,
                "bytes": pair_bytes,
                # A publication retry has no worker configuration. Persist the original paths even
                # when a saved critic has no scheduler count to identify it.
                **(
                    {"publication": publication, "assets": [str(path.relative_to(self.root)) for path in assets]}
                    if publication is not None
                    else {}
                ),
                "reward": finite_or_none(reward),
                # The next job's workers load the optimizer state only from a checkpoint that holds it.
                "has_optimizer_state": self._saves_optimizer if has_optimizer_state is None else has_optimizer_state,
                # An empty mapping records that neither role saved a count. Omission means a legacy record.
                "scheduler_samples": samples,
                "schedule_state": schedule_state,
            },
        )

    def recover_publication(
        self, job_id: str, rollout_id: int, step: int, *, cataloged: bool, abandoning: bool
    ) -> None:
        """Reconcile only this save, including a crash after writing its record but before clearing its journals."""
        receipt = self.catalog.read_save_receipt()
        intent = self.read_pending_intent()
        journals = [journal for journal in (receipt, intent) if journal is not None]
        if cataloged and all(journal["rollout_id"] != rollout_id for journal in journals):
            return
        for journal in journals:
            if journal["job_id"] != job_id or journal["rollout_id"] != rollout_id or publication_step(journal) != step:
                raise CheckpointStorageError(f"no matching publication for job {job_id} step {step}")
        if receipt is not None:
            self.finish_saved(receipt, abandoning=abandoning)
        elif intent is not None:
            if cataloged:
                self.reconcile_intent(intent)
            else:
                self.finish_pending_save(job_id, rollout_id)

    def check_publication_assets(self, record: Mapping[str, Any]) -> None:
        """Check each recorded native count even if a later save has advanced the tracker."""
        rollout_id = record["rollout_id"]
        if "scheduler_samples" in record and "schedule_state" not in record:
            raise CheckpointStorageError("missing schedule state for checkpoint scheduler samples")
        counts = record.get("scheduler_samples", {})
        if not isinstance(counts, dict):
            raise CheckpointStorageError("invalid checkpoint scheduler samples")
        # Older publications carry only the counted roles and the roots known to this driver.
        assets = self.catalog.intent_assets(record) if "assets" in record else self.asset_paths(rollout_id)
        roots = {path.parent.name for path in assets[1:]}
        for name in roots.union(counts):
            root = self.root / name
            if root.parent != self.root or root.name != name or name == ".." or root.is_symlink():
                raise CheckpointStorageError("invalid checkpoint scheduler root")
            count, _ = saved_progress(root, rollout_id)
            if counts.get(name) != count:
                raise CheckpointStorageError("scheduler sample count disagrees with the published checkpoint")

    def finish_publication(
        self, job_id: str, rollout_id: int, step: int, *, publish: Callable[[Mapping[str, Any]], None] | None
    ) -> None:
        """Resolve one pending pin. Only an explicit abandonment passes no publisher.

        Hold a nonblocking lock on the pending record itself across the callback. It cannot be replaced
        until the decision, and the kernel releases this lock on a crash. Other admissions need only
        the storage lock, which protects both the initial read and the atomic decision.
        """
        validate_identity(job_id, rollout_id)
        decision = "abandoned" if publish is None else "acknowledged"
        path = self._record_path(rollout_id)
        with ExitStack() as locks:
            with self.hold_lock():
                record = self.completed_record(job_id, rollout_id)
                pending = record is not None and type(step) is int and publication_step(record) == step
                if pending:
                    lock_publication(locks, path, rollout_id)
                if pending or (type(step) is int and record is None):
                    self.recover_publication(
                        job_id, rollout_id, step, cataloged=record is not None, abandoning=publish is None
                    )
                    record = self.completed_record(job_id, rollout_id)
                if record is None or type(step) is not int or record.get("publication", {}).get("step") != step:
                    raise CheckpointStorageError(f"no matching publication for job {job_id} step {step}")
                if record.get("publication_result") == decision:
                    return
                if publication_step(record) is None:
                    raise CheckpointStorageError(f"checkpoint publication already {record['publication_result']}")
                if publish is not None:
                    self.check_publication_assets(record)
                if not pending:
                    lock_publication(locks, path, rollout_id)
            if publish is not None:
                publish(record)
            with self.hold_lock():
                if not same_checkpoint_state(self.completed_record(job_id, rollout_id), record):
                    raise CheckpointStorageError("checkpoint changed during publication")
                if publish is not None:
                    self.check_publication_assets(record)
                write_json(path, {**record, "publication_result": decision})

    def _plan(
        self,
        active_rollouts: set[int],
        inventory: Inventory,
        *,
        deferred_paths: set[Path] | None = None,
        defer_pending: bool = False,
    ) -> dict[str, Any]:
        usage = self._disk_usage(self.root)
        records, errors = inventory
        reservation = self._estimate(records)
        pairs: dict[int, RetentionCandidate] = {}
        for record in records:
            if record["status"] == "COMPLETE":
                step = publication_step(record)
                pairs[int(record["rollout_id"])] = RetentionCandidate(
                    int(record["bytes"]), record.get("reward"), None if step is None else (record["job_id"], step)
                )
        protected = {*active_rollouts, *self._tracker_rollouts()}
        if records:
            # The tracker does not name an export whose Megatron save was lost.
            protected.add(max(int(record["rollout_id"]) for record in records))
        source_paths = {path for path in (self.source_hf, self._source_megatron_checkpoint) if path is not None}
        protected.update(
            rollout_id
            for rollout_id in pairs
            if source_paths.intersection(path.resolve() for path in self.asset_paths(rollout_id))
        )
        known_paths = {path for rollout_id in pairs for path in self.asset_paths(rollout_id)}
        pending_committed_bytes = 0
        unowned_deferred_bytes = 0
        if defer_pending:
            deferred = deferred_paths or set()
            unowned_deferred = deferred - known_paths
            known_paths.update(deferred)
            unowned_deferred_bytes = sum(self.measure_existing(path) for path in unowned_deferred)
        else:
            pending = self.read_pending_intent()
            if pending is not None:
                protected.add(pending["rollout_id"])
                pending_paths = pending_intent_known_paths(self.catalog, pending)
                known_paths.update(pending_paths)
                pending_committed_bytes = sum(self._measure(path) for path in pending_paths)
        return retention_plan(
            self.config,
            pairs,
            protected=protected,
            total_bytes=usage.total,
            free_bytes=usage.free,
            reservation=reservation,
            pending_committed_bytes=pending_committed_bytes,
            unowned_deferred_bytes=unowned_deferred_bytes,
            errors=errors,
            unknown=self._unknown_assets(known_paths),
        )

    def _delete(self, record: Mapping[str, Any]) -> None:
        self.catalog.validate_record(record)
        rollout_id = int(record["rollout_id"])
        if publication_step(record) is not None:
            raise CheckpointStorageError("cannot delete a checkpoint pending publication")
        # Persist intent before renames so reconciliation can finish after a crash.
        record = {**record, "status": "DELETING"}
        write_json(self._record_path(rollout_id), record)
        self._finish_delete(record)

    def measure_existing(self, path: Path) -> int:
        """Measure ``path`` in bytes, returning 0 if a live writer removes it mid-scan."""
        try:
            return self._measure(path)
        except FileNotFoundError:
            return 0

    def inspect_without_reconcile(self) -> tuple[Inventory, set[Path]]:
        """Read catalog records and pending recovery paths without mutating or deleting anything."""
        deferred_paths: set[Path] = set()
        if (receipt := self.catalog.read_save_receipt()) is not None:
            deferred_paths.update(path for path in self.catalog.receipt_assets(receipt) if not path.is_symlink())
        if (intent := self.read_pending_intent()) is not None:
            deferred_paths.update(pending_reconcile_paths(self.catalog, intent))
        records, errors = self.catalog.records(allow_deleting=True)
        if errors:
            return (records, errors), deferred_paths
        complete: list[dict[str, Any]] = []
        for record in records:
            if record["status"] == "DELETING":
                rollout_id, job_id = int(record["rollout_id"]), str(record["job_id"])
                for path in self.asset_paths(rollout_id):
                    tombstone = tombstone_path(path, rollout_id, job_id)
                    if not path.is_symlink():
                        deferred_paths.add(path)
                    if not tombstone.is_symlink():
                        deferred_paths.add(tombstone)
            else:
                complete.append(record)
        return (complete, []), deferred_paths

    def _reconcile(self) -> Inventory:
        if (receipt := self.catalog.read_save_receipt()) is not None:
            self.finish_saved(receipt)
        elif (intent := self.read_pending_intent()) is not None:
            self.reconcile_intent(intent)
        records, errors = self.catalog.records(allow_deleting=True)
        if errors:
            return records, errors
        for record in records:
            if record["status"] == "DELETING":
                self._finish_delete(record)
        return [record for record in records if record["status"] == "COMPLETE"], []

    def terminal_intent_clears_tracker(self) -> bool:
        """Check a terminal job's pending tracker without mutating it at submission."""
        return terminal_intent_clears_tracker(self.catalog, self.jobs_root)

    def reconcile_intent(self, intent: Mapping[str, Any]) -> None:
        """Commit a recovered save before clearing its journal. A failed commit must remain retryable."""
        assets = recover_intent(self.catalog, self.jobs_root, intent)
        if assets is None:
            return
        if len(assets) == 1:
            self.complete_export(intent, assets[0])
            # The second look finds the record, and ends the save.
            self.reconcile_intent(intent)
            return
        self.complete(
            intent["job_id"],
            intent["rollout_id"],
            reward=intent["reward"],
            schedule_state=intent["schedule_state"],
            assets=assets,
            has_optimizer_state=intent["has_optimizer_state"],
            publication=intent.get("publication"),
        )
        self.intent_path.unlink(missing_ok=True)
        fsync_dir(self.meta_root)

    def complete_export(self, intent: Mapping[str, Any], export: Path) -> None:
        """Record the export of ``intent`` as the whole checkpoint of a rollout whose Megatron save was lost."""
        rollout_id = intent["rollout_id"]
        samples = read_scheduler_count(pending_scheduler_path(self.megatron_root, rollout_id))
        if samples is None:
            raise CheckpointStorageError(f"the export of rollout {rollout_id} has no scheduler sample count")
        write_json(
            self._record_path(rollout_id),
            {
                "version": 1,
                "status": "COMPLETE",
                "job_id": intent["job_id"],
                "rollout_id": rollout_id,
                "bytes": self._measure(export),
                "assets": [str(export.relative_to(self.root))],
                EXPORT_ONLY: True,
                "reward": intent["reward"],
                "has_optimizer_state": False,
                "scheduler_samples": {self.megatron_root.name: samples},
                "schedule_state": intent["schedule_state"],
            },
        )

    def _finish_delete(self, record: Mapping[str, Any]) -> None:
        self.catalog.validate_record(record, deleting=True)
        rollout_id, job_id = int(record["rollout_id"]), str(record["job_id"])
        pairs = [(path, tombstone_path(path, rollout_id, job_id)) for path in self.asset_paths(rollout_id)]
        for original, tombstone in pairs:
            if original.is_symlink() or tombstone.is_symlink() or (original.exists() and tombstone.exists()):
                raise CheckpointStorageError(f"checkpoint and tombstone state is unsafe: {original}")
        for original, tombstone in pairs:
            if original.exists():
                os.replace(original, tombstone)
                fsync_dir(original.parent)
        for _, tombstone in pairs:
            if tombstone.exists():
                shutil.rmtree(tombstone)
                fsync_dir(tombstone.parent)
        self._record_path(rollout_id).unlink(missing_ok=True)
        fsync_dir(self.records_root)

    def _unknown_assets(self, known: set[Path]) -> list[str]:
        unknown: list[str] = []
        # The only control file in the managed roots is Megatron's tracker beside its checkpoints,
        # and the temporary file it is written through.
        roots = [(self.hf_root, None), (self.megatron_root, MEGATRON_TRACKER)]
        if self.critic_root is not None:
            roots.append((self.critic_root, MEGATRON_TRACKER))
        for root, control in roots:
            if root.exists():
                unknown.extend(
                    str(path)
                    for path in root.iterdir()
                    if path not in known
                    and (
                        control is None
                        or not (
                            path.name == control
                            or (
                                not path.is_symlink()
                                and path.is_file()
                                and path.name.startswith(f".{control}.")
                                and path.name.endswith(".tmp")
                            )
                        )
                    )
                )
        return unknown

    @cached_property
    def _source_estimate(self) -> int:
        """Size one paired checkpoint from whichever sources this job has.

        A cold start has only the HF source. Slime clears ``--load`` when the
        load root holds no checkpoint yet, so the first boot of a fresh
        deployment reaches here with ``source_megatron`` unset — and that is
        the case the estimate is *least* unsure about, since the multiplier
        below is derived from the HF model size alone. Requiring both sources
        refused every such boot outright ("cannot estimate one paired
        checkpoint from source or completed checkpoints").

        With no HF source the Megatron checkpoint stands in for the pair; it
        already holds the training state, and the first completed pair
        replaces this estimate with a measured one either way.
        """
        hf = self.source_hf if self.source_hf is not None and self.source_hf.exists() else None
        megatron = self._source_megatron_checkpoint
        if hf is None and megatron is None:
            return 0
        hf_bytes = self._source_measure(hf) if hf is not None else 0
        megatron_bytes = self._source_measure(megatron) if megatron is not None else 0
        # HF export + model, FP32 master weights, and two Adam moments; the
        # critic checkpoint (when configured) is a second full model plus
        # optimizer state of roughly the same footprint. With --no-save-optim
        # a pair is only the HF export and the Megatron model.
        if self._lora:
            return int(1.2 * max(hf_bytes, megatron_bytes))
        model_copies = 8 if self._saves_optimizer else 2
        training_state = model_copies * hf_bytes * (2 if self.critic_root is not None else 1)
        return max(hf_bytes + megatron_bytes, training_state)

    @cached_property
    def _source_megatron_checkpoint(self) -> Path | None:
        path = self.source_megatron
        if path is None or not path.exists():
            return None
        if re.fullmatch(r"iter_\d{7}", path.name):
            return path
        try:
            iteration = int((path / MEGATRON_TRACKER).read_text(encoding="utf-8").strip())
        except FileNotFoundError:
            return path if path.is_dir() else None
        except (IsADirectoryError, ValueError):
            return None
        candidate = path / f"iter_{iteration:07d}"
        return candidate.resolve() if candidate.is_dir() else None

    def _tracker_rollouts(self) -> set[int]:
        rollouts: set[int] = set()
        roots = [self.megatron_root] + ([self.critic_root] if self.critic_root is not None else [])
        for root in roots:
            tracker = root / MEGATRON_TRACKER
            try:
                rollouts.add(int(tracker.read_text(encoding="utf-8").strip()))
            except (FileNotFoundError, ValueError):
                continue
        return rollouts

    def pair_paths(self, rollout_id: int) -> tuple[Path, Path]:
        return self.catalog.pair_paths(rollout_id)

    def asset_paths(self, rollout_id: int) -> tuple[Path, ...]:
        """All storage-owned assets for one rollout: the pair plus, when a
        critic root is configured, the critic Megatron checkpoint.

        The critic asset participates in admission, retention accounting, and
        deletion, but record validation intentionally requires only the pair —
        records written before a critic root existed stay valid, and a missing
        critic checkpoint degrades to a value-model cold start, not a blocked
        store."""
        paths: tuple[Path, ...] = self.pair_paths(rollout_id)
        if self.critic_root is not None:
            paths = (*paths, self.critic_root / f"iter_{rollout_id:07d}")
        return paths

    def required_assets(self, rollout_id: int) -> tuple[Path, ...]:
        """The assets the saved rollout ``rollout_id`` must have written: the pair,
        plus the critic checkpoint on the rollouts its cadence saves it.

        :meth:`asset_paths` stays the full set the store owns, so a critic
        checkpoint from a denser earlier cadence is still recognized and
        retired with its rollout."""
        paths: tuple[Path, ...] = self.pair_paths(rollout_id)
        if self.critic_root is not None and critic_checkpoint_due(rollout_id, self.critic_save_interval):
            paths = (*paths, self.critic_root / f"iter_{rollout_id:07d}")
        return paths

    def _record_path(self, rollout_id: int) -> Path:
        return checkpoint_record_path(self.root, rollout_id)

    @contextmanager
    def hold_lock(self) -> Iterator[None]:
        """Acquire the checkpoint storage lock across multiple operations.

        Re-entrant within the current thread so callers can hold the lock across
        completion checks, Hugging Face re-export, and ``finish_pending_save``.
        """
        key = self.lock_path
        if key in LOCK_STATE.held:
            yield
            return
        mkdir_durable(self.meta_root)
        roots: tuple[Path, ...] = (self.root, self.hf_root, self.megatron_root, self.meta_root)
        if self.critic_root is not None:
            roots = (*roots, self.critic_root)
        if any(path.is_symlink() for path in roots):
            raise CheckpointStorageError("checkpoint storage paths must not be symlinks")
        if len({path.stat().st_dev for path in roots if path.exists()}) != 1:
            raise CheckpointStorageError("checkpoint pair paths must share one filesystem")
        descriptor = os.open(self.lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise CheckpointStorageError("checkpoint storage lock is not a regular file")
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            LOCK_STATE.held.add(key)
            try:
                yield
            finally:
                LOCK_STATE.held.discard(key)
        finally:
            os.close(descriptor)


def _optional_path(value: str | Path | None) -> Path | None:
    return None if value is None else Path(value).expanduser().resolve()


def _allocated_bytes(
    path: Path,
    *,
    follow_symlinks: bool = False,
    _seen: set[tuple[int, int]] | None = None,
) -> int:
    try:
        metadata = path.stat() if follow_symlinks else path.lstat()
    except FileNotFoundError:
        return 0
    if follow_symlinks:
        _seen = set() if _seen is None else _seen
        identity = metadata.st_dev, metadata.st_ino
        if identity in _seen:
            return 0
        _seen.add(identity)
    total = metadata.st_blocks * 512
    if not stat.S_ISDIR(metadata.st_mode):
        return total
    with os.scandir(path) as entries:
        for entry in entries:
            total += _allocated_bytes(
                Path(entry.path),
                follow_symlinks=follow_symlinks,
                _seen=_seen,
            )
    return total
