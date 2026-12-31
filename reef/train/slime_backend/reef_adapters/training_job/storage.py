"""Bound Slime checkpoint pairs with locked admission, protected recovery assets,
and restart-safe tombstone reclamation."""

from __future__ import annotations

import argparse
import fcntl
import logging
import math
import os
import re
import shutil
import stat
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from reef.core.errors import InternalError
from reef.storage.durable_files import fsync_dir, mkdir_durable, read_json, write_json

POLICIES = {"latest", "best_reward"}
Inventory = tuple[list[dict[str, Any]], list[str]]


class CheckpointStorageError(InternalError, RuntimeError):
    pass


#: The file Megatron keeps beside its checkpoints, naming the newest iteration.
MEGATRON_TRACKER = "latest_checkpointed_iteration.txt"
SCHEDULER_SAMPLES = "reef_scheduler_samples.txt"
#: Where the storage keeps a record of each saved rollout, under its checkpoint root.
RECORDS_DIRECTORY = Path(".reef-retention", "records")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetentionSettings:
    policy: str = "latest"
    max_storage_fraction: float | None = 0.8
    min_free_space_fraction: float = 0.1
    max_storage_bytes: int | None = None
    min_free_space_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"checkpoint retention policy must be one of {sorted(POLICIES)}, got {self.policy!r}")
        if self.max_storage_bytes is None and self.max_storage_fraction is None:
            raise ValueError("checkpoint retention requires a storage cap")
        if self.max_storage_bytes is not None and self.max_storage_bytes <= 0:
            raise ValueError("max_storage_bytes must be positive when set")
        if self.min_free_space_bytes is not None and self.min_free_space_bytes < 0:
            raise ValueError("min_free_space_bytes must be non-negative")
        if (self.max_storage_fraction is not None and not 0 < self.max_storage_fraction <= 1) or not (
            0 <= self.min_free_space_fraction < 1
        ):
            raise ValueError("checkpoint storage fractions are out of range")
        if self.max_storage_bytes is self.min_free_space_bytes is None and (
            (self.max_storage_fraction or 0) + self.min_free_space_fraction > 1
        ):
            raise ValueError("max_storage_fraction + min_free_space_fraction must not exceed 1")

    def capacity_bytes(self, total: int) -> int:
        configured = self.max_storage_bytes or int(total * (self.max_storage_fraction or 0))
        return min(configured, total - self.free_floor_bytes(total))

    def free_floor_bytes(self, total: int) -> int:
        return (
            int(total * self.min_free_space_fraction)
            if self.min_free_space_bytes is None
            else self.min_free_space_bytes
        )


def retention_options(arguments: Sequence[str]) -> tuple[RetentionSettings, list[str]]:
    """Split Reef's ``--reef-checkpoint-*`` options from ``arguments``; return their config and the other arguments.

    The sizes take a unit (``size_bytes``). An option that is not given keeps
    its ``RetentionSettings`` default. Raise ``ValueError`` for a config that
    ``RetentionSettings`` refuses.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--reef-checkpoint-policy", dest="policy")
    parser.add_argument("--reef-checkpoint-max-storage-fraction", dest="max_storage_fraction", type=float)
    parser.add_argument("--reef-checkpoint-min-free-space-fraction", dest="min_free_space_fraction", type=float)
    parser.add_argument("--reef-checkpoint-max-storage", dest="max_storage_bytes", type=size_bytes)
    parser.add_argument("--reef-checkpoint-min-free-space", dest="min_free_space_bytes", type=size_bytes)
    options, remaining = parser.parse_known_args(list(arguments))
    return RetentionSettings(**vars(options)), remaining


def size_bytes(value: str) -> int:
    """The positive byte count of a size with a unit: ``B``, decimal ``KB`` to ``TB``, or binary ``KiB`` to ``TiB``."""
    match = re.fullmatch(r"(\d+)\s*(B|[KMGT]i?B)", value.strip(), re.IGNORECASE)
    if match is None:
        raise argparse.ArgumentTypeError("size must include a unit such as GB or GiB")
    unit = match[2].upper()
    size = int(match[1]) * (1024 if "I" in unit else 1000) ** "BKMGT".index(unit[0])
    if size <= 0:
        raise argparse.ArgumentTypeError("size must be positive")
    return size


def checkpoint_record_path(root: Path, rollout_id: int) -> Path:
    """The record of the saved rollout ``rollout_id`` in the checkpoint storage whose checkpoint root is ``root``."""
    return root / RECORDS_DIRECTORY / f"{rollout_id:020d}.json"


def latest_megatron_iteration(megatron_root: Path) -> int | None:
    """The iteration that Megatron's tracker in ``megatron_root`` names, or ``None`` when the root has no tracker.

    A Slime component saves rollout ``N`` as iteration ``N``, so the iteration is also the latest saved rollout.
    """
    try:
        return int((megatron_root / MEGATRON_TRACKER).read_text(encoding="utf-8").strip())
    except (FileNotFoundError, ValueError):
        return None


def megatron_iteration_path(megatron_root: Path, rollout_id: int) -> Path:
    """The Megatron checkpoint of the saved rollout ``rollout_id`` in ``megatron_root``."""
    return megatron_root / f"iter_{rollout_id:07d}"


def pending_scheduler_path(root: Path, rollout_id: int) -> Path:
    """Keep rank zero's count outside Megatron's save target until the native save completes."""
    return root.parent / RECORDS_DIRECTORY.parent / f"{root.name}-{rollout_id}.samples"


def read_scheduler_count(path: Path) -> int | None:
    try:
        value = path.read_bytes()
    except FileNotFoundError:
        return None
    if not re.fullmatch(rb"[0-9]+\n?", value):
        raise ValueError(f"invalid scheduler sample count: {path}")
    return int(value)


def saved_progress(root: Path, rollout_id: int) -> tuple[int | None, dict[str, Any]]:
    """Read the native count, including before the driver can record a completed save.

    Once published, verify the count against the record. The actor and critic can skip different updates.
    A legacy record without a count cannot establish exact progress for an external start.
    """
    directory = megatron_iteration_path(root, rollout_id)
    path = directory / SCHEDULER_SAMPLES
    record_path = checkpoint_record_path(root.parent, rollout_id)
    pending = pending_scheduler_path(root, rollout_id)
    if any(item.is_symlink() for item in (directory, path, record_path, pending.parent, pending)):
        raise ValueError(f"unsafe scheduler sample count: {path}")
    record = read_json(record_path) or {}
    # Read the staged file first. If the driver already moved it, read its final location.
    count = None if record else read_scheduler_count(pending)
    if count is None:
        count = read_scheduler_count(path)
    elif not directory.is_dir() or latest_megatron_iteration(root) != rollout_id:
        raise ValueError("Megatron's tracker has not confirmed the staged scheduler sample count")
    if "scheduler_samples" in record:
        counts = record["scheduler_samples"]
        if (
            record.get("status") != "COMPLETE"
            or record.get("rollout_id") != rollout_id
            or not isinstance(counts, dict)
            # Stateless Adam can own just one role. Its count must be absent from both places.
            or (root.name in counts and type(counts[root.name]) is not int)
            or counts.get(root.name) != count
        ):
            raise ValueError(f"scheduler sample count disagrees with the published checkpoint: {path}")
    return count, record


def checkpoint_has_optimizer_state(megatron_root: Path, rollout_id: int) -> bool | None:
    """Whether the checkpoint of rollout ``rollout_id`` in ``megatron_root`` holds its optimizer state, as its record
    says.

    ``megatron_root`` is the actor's or the critic's Megatron root of a ``CheckpointStorage``, which keeps its
    records under the root's parent. The result is ``None`` when no record says: the rollout has no record, or the
    record has no ``has_optimizer_state``.
    """
    record = read_json(checkpoint_record_path(megatron_root.parent, rollout_id)) or {}
    has_optimizer_state = record.get("has_optimizer_state")
    return has_optimizer_state if isinstance(has_optimizer_state, bool) else None


def is_optimizer_state_loaded(megatron_root: Path, rollout_id: int, load_optimizer_state: bool | None) -> bool:
    """Whether the workers load the optimizer state of rollout ``rollout_id``'s checkpoint in ``megatron_root``.

    ``load_optimizer_state`` is the job's choice: ``True`` loads it, ``False`` starts Adam again, and ``None`` loads
    it when the checkpoint's record says that the checkpoint holds it (``checkpoint_has_optimizer_state``). The
    actor and the critic decide the same way. ``ValueError``: ``True`` for a checkpoint whose record does not say
    that it holds one.
    """
    has_optimizer_state = checkpoint_has_optimizer_state(megatron_root, rollout_id)
    if load_optimizer_state and not has_optimizer_state:
        stated = "states that it holds none" if has_optimizer_state is False else "does not say that it holds one"
        raise ValueError(
            f"load_optimizer_state is true, but the record of the checkpoint of rollout {rollout_id} in "
            f"{megatron_root} {stated}"
        )
    if load_optimizer_state is None:
        return bool(has_optimizer_state)
    return load_optimizer_state


def critic_checkpoint_due(rollout_id: int, interval: int) -> bool:
    """Whether the saved rollout ``rollout_id`` includes the critic checkpoint.

    Every ``interval``-th rollout does, counting from rollout 0; ``interval``
    1 is every rollout. The training component saves the critic on this
    cadence, and the storage requires the critic asset on the same rollouts.
    """
    return (rollout_id + 1) % interval == 0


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
    ) -> None:
        self.config = config
        self._lora = bool(lora)
        self._saves_optimizer = saves_optimizer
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
        self.meta_root = self.root / ".reef-retention"
        self.records_root = self.root / RECORDS_DIRECTORY
        self.estimate_path = self.meta_root / "estimate.json"
        self.receipt_path = self.meta_root / "saved.json"
        self.lock_path = self.meta_root / "storage.lock"
        self._measure = measure or _allocated_bytes
        self._source_measure = (
            self._measure if measure is not None else lambda path: _allocated_bytes(path, follow_symlinks=True)
        )
        self._disk_usage = disk_usage

    def validate_capacity(self, *, active_rollouts: set[int] | None = None) -> dict[str, Any]:
        with self._locked():
            active = active_rollouts or set()
            inventory = self._reclaim_unended_pairs(self._reconcile(), active)
            plan = self._plan(active, inventory)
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
        with self._locked():
            active = active_rollouts or set()
            inventory = self._reclaim_unended_pairs(self._reconcile(), active)
            if any(path.exists() or path.is_symlink() for path in self.asset_paths(rollout_id)):
                raise CheckpointStorageError(f"checkpoint pair target already exists for rollout {rollout_id}")
            plan = self._plan(active, inventory)
            while not plan["blocked"] and plan["delete"]:
                records, errors = inventory
                catalog = {int(record["rollout_id"]): record for record in records}
                for candidate in plan["delete"]:
                    self._delete(catalog.pop(int(candidate)))
                inventory = list(catalog.values()), errors
                plan = self._plan(active, inventory)
            if not plan["blocked"]:
                # A previous attempt may have staged a count without starting a native save.
                for iteration in self.required_assets(rollout_id)[1:]:
                    pending_scheduler_path(iteration.parent, rollout_id).unlink(missing_ok=True)
            yield plan

    def check_rollout_owner(self, job_id: str, rollout_id: int) -> bool:
        return self.completed_record(job_id, rollout_id) is not None

    def completed_record(self, job_id: str, rollout_id: int) -> dict[str, Any] | None:
        """Return the job's published record, rejecting a conflicting owner or rollout."""
        path = self._record_path(rollout_id)
        if (
            self.meta_root.is_symlink()
            or self.records_root.is_symlink()
            or path.is_symlink()
            or (path.exists() and not path.is_file())
        ):
            raise CheckpointStorageError(f"checkpoint record is unsafe: {path}")
        record = read_json(path)
        if record is None:
            return None
        self._validate_record(record)
        if (record["job_id"], record["rollout_id"], record["status"]) != (job_id, rollout_id, "COMPLETE"):
            raise CheckpointStorageError(f"checkpoint record has the wrong owner or rollout: {path}")
        return record

    @staticmethod
    def check_assets(assets: Sequence[Path]) -> None:
        """Require the directory of every asset that a save wrote."""
        for path in assets:
            if path.is_symlink() or not path.is_dir():
                raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {path}")

    def receipt_assets(self, receipt: Mapping[str, Any]) -> tuple[Path, ...]:
        """The export, the actor and any critic that the interrupted save wrote.

        This driver can train without that critic, or save it on another cadence. Only the receipt says which
        roles the earlier driver saved.
        """
        pair = self.pair_paths(receipt["rollout_id"])
        critics = tuple(path for name in receipt["assets"] if (path := self.root / name) not in pair)
        if len(critics) > 1 or any(
            path.name != pair[1].name or path.parent.resolve().parent != self.root for path in critics
        ):
            raise CheckpointStorageError("checkpoint assets disagree with the save receipt")
        return (*pair, *critics)

    def saved_assets(self, rollout_id: int, assets: Sequence[Path]) -> dict[str, int | None]:
        """Identify the synchronized export and native saves, including each role's sample count."""
        self.check_assets(assets)
        export, *iterations = assets
        counts: dict[str, int | None] = {str(export.relative_to(self.root)): None}
        for iteration in iterations:
            root = iteration.parent
            if (root / MEGATRON_TRACKER).is_symlink() or latest_megatron_iteration(root) != rollout_id:
                raise CheckpointStorageError(f"tracker does not confirm rollout {rollout_id} in {root}")
            counts[str(iteration.relative_to(self.root))] = saved_progress(root, rollout_id)[0]
        return counts

    def record_saved(
        self, job_id: str, rollout_id: int, *, reward: float | None, schedule_state: Mapping[str, Any] | None
    ) -> None:
        """Record the workers' successful synchronous saves while admission holds the storage lock."""
        receipt = {
            "job_id": job_id,
            "rollout_id": rollout_id,
            "has_optimizer_state": self._saves_optimizer,
            "assets": self.saved_assets(rollout_id, self.required_assets(rollout_id)),
            "reward": _finite_or_none(reward),
            "schedule_state": schedule_state,
        }
        write_json(self.receipt_path, receipt)
        self.finish_saved(receipt)

    def finish_saved(self, receipt: Mapping[str, Any]) -> None:
        """Finish catalog publication before capacity checks classify the saved pair as unowned.

        The receipt describes the finished save. This driver's optimizer and critic settings apply to later saves.
        """
        rollout_id, job_id = receipt["rollout_id"], receipt["job_id"]
        self.validate_identity(job_id, rollout_id)
        assets = self.receipt_assets(receipt)
        if receipt["assets"] != self.saved_assets(rollout_id, assets):
            raise CheckpointStorageError("checkpoint assets disagree with the save receipt")
        record = self.completed_record(job_id, rollout_id)
        if record is None:
            self.complete(
                job_id,
                rollout_id,
                reward=receipt["reward"],
                schedule_state=receipt["schedule_state"],
                assets=assets,
                has_optimizer_state=receipt["has_optimizer_state"],
            )
        elif (
            record.get("has_optimizer_state") is not receipt["has_optimizer_state"]
            or record.get("schedule_state") != receipt["schedule_state"]
            or record.get("reward") != receipt["reward"]
        ):
            raise CheckpointStorageError("published checkpoint disagrees with the save receipt")
        self.receipt_path.unlink()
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
    ) -> None:
        """Publish the saved rollout. ``assets`` and ``has_optimizer_state`` default to this driver's settings."""
        assets = self.required_assets(rollout_id) if assets is None else assets
        self.check_assets(assets)
        published = self.completed_record(job_id, rollout_id)
        # The first asset is the HF export. Each native checkpoint owns its own scheduler.
        samples = {}
        for iteration in assets[1:]:
            count, record = saved_progress(iteration.parent, rollout_id)
            if "scheduler_samples" in record and (
                record.get("job_id") != job_id
                or "schedule_state" not in record
                or record["schedule_state"] != schedule_state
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
                "reward": _finite_or_none(reward),
                # The next job's workers load the optimizer state only from a checkpoint that holds it.
                "has_optimizer_state": self._saves_optimizer if has_optimizer_state is None else has_optimizer_state,
                **(
                    {"scheduler_samples": samples, "schedule_state": schedule_state}
                    if samples or schedule_state is not None
                    else {}
                ),
            },
        )

    def _plan(self, active_rollouts: set[int], inventory: Inventory) -> dict[str, Any]:
        usage = self._disk_usage(self.root)
        free_floor = self.config.free_floor_bytes(usage.total)
        capacity = self.config.capacity_bytes(usage.total)
        records, errors = inventory
        reservation = self._estimate(records)
        errors = list(errors) + (["cannot estimate one paired checkpoint"] if reservation <= 0 else [])
        pairs = {int(record["rollout_id"]): record for record in records if record["status"] == "COMPLETE"}
        protected = set(active_rollouts)
        protected.update(self._tracker_rollouts())
        if pairs:
            protected.add(max(pairs))
        source_paths = {path for path in (self.source_hf, self._source_megatron_checkpoint) if path is not None}
        protected.update(
            rollout_id
            for rollout_id in pairs
            if source_paths.intersection(path.resolve() for path in self.asset_paths(rollout_id))
        )
        known_paths = {path for rollout_id in pairs for path in self.asset_paths(rollout_id)}
        unknown = self._unknown_assets(known_paths)
        live_sizes = {rollout_id: int(record["bytes"]) for rollout_id, record in pairs.items()}
        keep_ids = protected & live_sizes.keys()
        kept_bytes = sum(live_sizes[rollout_id] for rollout_id in keep_ids)
        live_bytes = sum(live_sizes.values())
        budget = min(
            capacity - reservation,
            usage.free + live_bytes - reservation - free_floor,
        )
        for rollout_id in sorted(
            (rollout_id for rollout_id in pairs if rollout_id not in protected),
            key=lambda rollout_id: self._rank_key(pairs[rollout_id]),
        ):
            if kept_bytes + live_sizes[rollout_id] <= budget:
                keep_ids.add(rollout_id)
                kept_bytes += live_sizes[rollout_id]
        blocked_reasons = errors + ([f"unowned checkpoint assets: {', '.join(unknown)}"] if unknown else [])
        if kept_bytes + reservation > capacity:
            blocked_reasons.append("protected checkpoints plus reservation exceed the managed storage cap")
        if usage.free + (live_bytes - kept_bytes) - reservation < free_floor:
            blocked_reasons.append("checkpoint reservation would violate the filesystem free-space floor")
        return {
            "blocked": bool(blocked_reasons),
            "reasons": blocked_reasons,
            "capacity_bytes": capacity,
            "min_free_bytes": free_floor,
            "filesystem_free_bytes": usage.free,
            "reservation_bytes": reservation,
            "delete": sorted(live_sizes.keys() - keep_ids),
        }

    def _rank_key(self, record: Mapping[str, Any]) -> tuple[Any, ...]:
        rollout_id = int(record["rollout_id"])
        if self.config.policy == "latest":
            return (-rollout_id,)
        if (metric := record.get("reward")) is None:
            return (1, 0.0, -rollout_id)
        return (0, -float(metric), -rollout_id)

    def _delete(self, record: Mapping[str, Any]) -> None:
        self._validate_record(record)
        rollout_id = int(record["rollout_id"])
        # Persist intent before renames so reconciliation can finish after a crash.
        record = {**record, "status": "DELETING"}
        write_json(self._record_path(rollout_id), record)
        self._finish_delete(record)

    def _reconcile(self) -> Inventory:
        if self.receipt_path.is_symlink():
            raise CheckpointStorageError("unsafe checkpoint save receipt")
        if (receipt := read_json(self.receipt_path)) is not None:
            self.finish_saved(receipt)
        records, errors = self._records(allow_deleting=True)
        if errors:
            return records, errors
        for record in records:
            if record["status"] == "DELETING":
                self._finish_delete(record)
        complete = [record for record in records if record["status"] == "COMPLETE"]
        self._reclaim_interrupted_partials(complete)
        return complete, []

    def _move_aside(self, path: Path, *, kind: str, rollout_id: int) -> Path:
        """Move ``path`` into ``.reef-retention/interrupted/`` instead of permanently deleting it."""
        quarantine = self.meta_root / "interrupted"
        mkdir_durable(quarantine)
        target = quarantine / f"{kind}-{rollout_id}"
        attempt = 1
        while target.exists() or target.is_symlink():
            target = quarantine / f"{kind}-{rollout_id}-{attempt}"
            attempt += 1
        os.replace(path, target)
        fsync_dir(path.parent)
        fsync_dir(quarantine)
        return target

    def _reclaim_interrupted_partials(self, complete: list[dict[str, Any]]) -> None:
        """Move aside unowned ``iter_XXXXXXX`` directories past Megatron's tracker left by an interrupted save.

        When the tracker file is missing, nothing is moved aside so a damaged tracker never triggers bulk cleanup.
        """
        known = {path for record in complete for path in self.asset_paths(int(record["rollout_id"]))}
        roots = [self.megatron_root] + ([self.critic_root] if self.critic_root is not None else [])
        for root in roots:
            if not root.exists():
                continue
            tracker = latest_megatron_iteration(root)
            if tracker is None:
                continue
            for entry in sorted(root.iterdir()):
                if entry.is_symlink() or not entry.is_dir():
                    continue
                match = re.fullmatch(r"iter_(\d{7})", entry.name)
                if match is None or entry in known:
                    continue
                iteration = int(match.group(1))
                if iteration <= tracker:
                    continue
                moved = self._move_aside(entry, kind=root.name, rollout_id=iteration)
                logger.warning(
                    "moved aside interrupted Megatron checkpoint %s to %s (no COMPLETE record; tracker=%s)",
                    entry,
                    moved,
                    tracker,
                )
                hf_path = Path(self.hf_template.format(rollout_id=iteration))
                if not hf_path.is_symlink() and hf_path.is_dir() and hf_path not in known:
                    moved_hf = self._move_aside(hf_path, kind=self.hf_root.name, rollout_id=iteration)
                    logger.warning(
                        "moved aside interrupted HF checkpoint %s to %s (no COMPLETE record)", hf_path, moved_hf
                    )

    def _reclaim_unended_pairs(self, inventory: Inventory, active_rollouts: set[int]) -> Inventory:
        """Move aside checkpoint pairs newer than ``active_rollouts`` from a job killed before its end commit."""
        if not active_rollouts:
            return inventory
        records, errors = inventory
        if errors:
            return inventory
        loaded = max(active_rollouts)
        unended = [record for record in records if int(record["rollout_id"]) > loaded]
        if not unended:
            return inventory
        kept = [record for record in records if int(record["rollout_id"]) <= loaded]
        for record in unended:
            rollout_id = int(record["rollout_id"])
            for asset in self.asset_paths(rollout_id):
                if asset.is_dir() and not asset.is_symlink():
                    moved = self._move_aside(asset, kind=asset.parent.name, rollout_id=rollout_id)
                    logger.warning(
                        "moved aside unended job checkpoint %s to %s (loaded rollout %s)", asset, moved, loaded
                    )
            record_path = self._record_path(rollout_id)
            if record_path.exists() and not record_path.is_symlink():
                self._move_aside(record_path, kind="record", rollout_id=rollout_id)
        self._reset_trackers(loaded)
        return kept, errors

    def _reset_trackers(self, loaded: int) -> None:
        """Reset Megatron tracker files that point past ``loaded`` back to the latest retained rollout ``<= loaded``."""
        roots = [self.megatron_root] + ([self.critic_root] if self.critic_root is not None else [])
        for root in roots:
            if not root.exists():
                continue
            tracker_value = latest_megatron_iteration(root)
            if tracker_value is None or tracker_value <= loaded:
                continue
            retained = [
                int(match.group(1))
                for entry in root.iterdir()
                if not entry.is_symlink()
                and entry.is_dir()
                and (match := re.fullmatch(r"iter_(\d{7})", entry.name)) is not None
                and int(match.group(1)) <= loaded
            ]
            tracker_path = root / MEGATRON_TRACKER
            if retained:
                target = max(retained)
                logger.warning("resetting %s from %s to %s", tracker_path, tracker_value, target)
                tracker_path.write_text(f"{target}\n", encoding="utf-8")
            else:
                logger.warning("removing stale %s pointing to %s", tracker_path, tracker_value)
                tracker_path.unlink(missing_ok=True)
            fsync_dir(root)

    def _finish_delete(self, record: Mapping[str, Any]) -> None:
        self._validate_record(record, deleting=True)
        rollout_id, job_id = int(record["rollout_id"]), str(record["job_id"])
        pairs = [(path, self._tombstone_path(path, rollout_id, job_id)) for path in self.asset_paths(rollout_id)]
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

    def _records(self, *, allow_deleting: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
        records: list[dict[str, Any]] = []
        errors: list[str] = []
        for path in sorted(self.records_root.glob("*.json")):
            try:
                if (record := read_json(path)) is None:
                    continue
                self._validate_record(record, deleting=allow_deleting and record.get("status") == "DELETING")
                if path != self._record_path(int(record["rollout_id"])):
                    raise CheckpointStorageError("checkpoint record has non-canonical identity")
                records.append(record)
            except (CheckpointStorageError, OSError, ValueError) as exc:
                errors.append(f"invalid checkpoint catalog record {path.name}: {exc}")
        return records, errors

    @staticmethod
    def validate_identity(job_id: object, rollout_id: object) -> None:
        if (
            type(rollout_id) is not int
            or rollout_id < 0
            or not isinstance(job_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id)
        ):
            raise CheckpointStorageError("checkpoint record has invalid identity")

    def _validate_record(self, record: Mapping[str, Any], *, deleting: bool = False) -> None:
        if record.get("version") != 1 or record.get("status") not in {"COMPLETE", "DELETING"}:
            raise CheckpointStorageError("unsupported checkpoint record")
        rollout_id, job_id = record.get("rollout_id"), record.get("job_id")
        self.validate_identity(job_id, rollout_id)
        size = record.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise CheckpointStorageError("checkpoint record has invalid byte count")
        if record.get("reward") is not None and _finite_or_none(record.get("reward")) is None:
            raise CheckpointStorageError("checkpoint record has invalid reward")
        # Records written before the field existed have none.
        if not isinstance(record.get("has_optimizer_state", False), bool):
            raise CheckpointStorageError("checkpoint record has invalid has_optimizer_state")
        if deleting != (record["status"] == "DELETING"):
            raise CheckpointStorageError("checkpoint record status mismatch")
        if not deleting and any(
            path.is_symlink() or not path.is_dir() for path in self.pair_paths(int(record["rollout_id"]))
        ):
            raise CheckpointStorageError("checkpoint record has missing or symlinked asset")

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
        """The recovery pair: the HF export and the actor Megatron checkpoint.

        These two always exist for a COMPLETE record (the recovery-pair
        invariant); the critic asset is additional and tracked by
        :meth:`asset_paths`.
        """
        hf = Path(self.hf_template.format(rollout_id=rollout_id))
        return hf, megatron_iteration_path(self.megatron_root, rollout_id)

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

    @staticmethod
    def _tombstone_path(original: Path, rollout_id: int, job_id: str) -> Path:
        return original.with_name(f".reef-delete-{rollout_id}-{job_id[:12]}")

    @contextmanager
    def _locked(self) -> Iterator[None]:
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
            yield
        finally:
            os.close(descriptor)


def _optional_path(value: str | Path | None) -> Path | None:
    return None if value is None else Path(value).expanduser().resolve()


def _finite_or_none(value: float | None) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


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
