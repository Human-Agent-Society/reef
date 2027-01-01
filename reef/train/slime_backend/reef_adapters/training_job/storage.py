"""Bound Slime checkpoint pairs with locked admission, protected recovery assets,
and restart-safe tombstone reclamation."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import math
import os
import re
import shutil
import stat
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from reef.core.errors import InternalError
from reef.storage.durable_files import fsync_dir, mkdir_durable, read_json, write_json, write_text
from reef.train.local_jobs import RESULT_FILE
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    ROOT_ID_FILE,
    STARTS_DIRECTORY,
    ensure_root_id,
    published_export_directory,
    read_root_id,
)

POLICIES = {"latest", "best_reward"}
Inventory = tuple[list[dict[str, Any]], list[str]]


class CheckpointStorageError(InternalError, RuntimeError):
    pass


#: The file Megatron keeps beside its checkpoints, naming the newest iteration.
MEGATRON_TRACKER = "latest_checkpointed_iteration.txt"
SCHEDULER_SAMPLES = "reef_scheduler_samples.txt"
#: Where the storage keeps a record of each saved rollout, under its checkpoint root.
RECORDS_DIRECTORY = Path(".reef-retention", "records")
#: Pre-save intent journal written before workers start writing checkpoints for a rollout.
INTENT_FILE = Path(".reef-retention", "saving.json")
#: Marker written inside an HF export directory only after all files finish writing.
HF_COMPLETE_MARKER = ".reef-complete"

logger = logging.getLogger(__name__)


class LockState(threading.local):
    """Per-thread set of checkpoint storage lock paths currently held by this thread."""

    def __init__(self) -> None:
        self.held: set[Path] = set()


LOCK_STATE = LockState()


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


def sync_hf_export_dir(output_dir: Path) -> None:
    """Fsync every regular file and subdirectory in ``output_dir``, then ``output_dir`` itself."""
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {output_dir}")
    if os.name == "nt":
        return
    for current, _subdirs, files in os.walk(output_dir, topdown=False, followlinks=False):
        current_path = Path(current)
        if current_path.is_symlink():
            raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {current_path}")
        for filename in sorted(files):
            file_path = current_path / filename
            if file_path.is_symlink():
                continue
            descriptor = os.open(file_path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                if stat.S_ISREG(os.fstat(descriptor).st_mode):
                    os.fsync(descriptor)
            finally:
                os.close(descriptor)
        fsync_dir(current_path)


def hf_export_marker_payload(output_dir: Path, rollout_id: int) -> dict[str, object]:
    """Build the completion marker bound to ``rollout_id``, ``output_dir``, and its save root ID when present."""
    directory = output_dir.resolve()
    root = directory.parent.parent
    root_id = None
    if root != directory.parent and directory.is_relative_to(root):
        root_id_path = root / ROOT_ID_FILE
        if root_id_path.is_symlink():
            raise CheckpointStorageError(f"unsafe checkpoint root id: {root_id_path}")
        # A crash can leave a receipt before the worker has written the start link.
        root_id = read_root_id(root)
    return {
        "version": 1,
        "rollout_id": rollout_id,
        "directory": str(directory),
        **({"root_id": root_id} if root_id is not None else {}),
    }


def write_hf_export_marker(output_dir: Path, rollout_id: int) -> None:
    """Sync ``output_dir``'s contents and parent directory, then write the durable completion marker inside it.

    Syncing here makes single-node full-weight exports durable before ``.reef-complete``
    appears. For multi-node exports on a shared filesystem, callers must also sync each
    writing node and wait on a barrier before rank 0 writes the marker (see
    ``ReefMegatronTrainRayActor.finish_full_hf_export``).
    """
    sync_hf_export_dir(output_dir)
    fsync_dir(output_dir.parent)
    write_json(output_dir / HF_COMPLETE_MARKER, hf_export_marker_payload(output_dir, rollout_id))


def hf_export_complete(output_dir: Path, rollout_id: int, *, written_at: Path | None = None) -> bool:
    """Check the rollout and the absolute export path on the mount that wrote the marker."""
    marker = output_dir / HF_COMPLETE_MARKER
    if output_dir.is_symlink() or marker.is_symlink():
        raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {output_dir}")
    if not output_dir.is_dir() or not marker.is_file():
        return False
    try:
        payload = read_json(marker)
    except (OSError, ValueError):
        return False
    if (
        payload is None
        or type(payload.get("version")) is not int
        or payload.get("version") != 1
        or type(payload.get("rollout_id")) is not int
        or payload.get("rollout_id") != rollout_id
        or not isinstance(payload.get("directory"), str)
    ):
        return False
    directory = output_dir.resolve()
    root = directory.parent.parent
    root_id_path = root / ROOT_ID_FILE
    if root_id_path.is_symlink():
        raise CheckpointStorageError(f"unsafe checkpoint root id: {root_id_path}")
    if "root_id" not in payload:
        # A legacy marker needs the writer's exact path, possibly from a validated start link.
        if written_at is None and payload["directory"] != str(directory):
            link = directory / PUBLISHED_START
            if link.is_symlink():
                raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {link}")
            if not link.is_file():
                return False
            start = root / STARTS_DIRECTORY / f"rollout_{rollout_id}"
            try:
                written_at = published_export_directory(directory, start)
            except (OSError, ValueError):
                return False
        return payload["directory"] == str(directory if written_at is None else written_at)
    try:
        root_id = read_root_id(root)
    except ValueError:
        return False
    original = Path(payload["directory"])
    if not (
        root_id is not None
        and payload["root_id"] == root_id
        and original.is_absolute()
        and ".." not in original.parts
        and original.parts[-2:] == directory.parts[-2:]
    ):
        return False
    if written_at is not None and written_at != directory:
        return payload["directory"] == str(written_at)
    return True


def recovered_start_path(export: Path, start: Path) -> Path:
    """Record the original writer's mount in a missing link after verifying the export under the publication lock.

    The relative path locates the start on this mount. Keep the absolute path consistent with the
    completion marker, so a later retry can still detect a link naming an unrelated mount.
    """
    marker = read_json(export / HF_COMPLETE_MARKER)
    if marker is None:
        raise CheckpointStorageError("the verified export lost its completion marker")
    return Path(marker["directory"]).parent.parent / start.relative_to(start.parent.parent)


def checkpoint_has_optimizer_state(megatron_root: Path, rollout_id: int) -> bool | None:
    """Whether the checkpoint of rollout ``rollout_id`` in ``megatron_root`` holds its optimizer state, as its record
    or an active pre-save intent says.

    ``megatron_root`` is the actor's or the critic's Megatron root of a ``CheckpointStorage``, which keeps its
    records and intent journal under the root's parent. The result is ``None`` when neither says: the rollout has no
    record or matching intent, or the record has no ``has_optimizer_state``.
    """
    record = read_json(checkpoint_record_path(megatron_root.parent, rollout_id)) or {}
    has_optimizer_state = record.get("has_optimizer_state")
    if isinstance(has_optimizer_state, bool):
        return has_optimizer_state
    intent_path = megatron_root.parent / INTENT_FILE
    if intent_path.parent.is_symlink() or intent_path.is_symlink():
        return None
    intent = read_json(intent_path)
    resolved_root = megatron_root.resolve()
    if (
        intent is not None
        and intent.get("version") == 1
        and intent.get("rollout_id") == rollout_id
        and isinstance(intent.get("has_optimizer_state"), bool)
        and isinstance(intent.get("assets"), list)
        and any(
            isinstance(name, str)
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and (megatron_root.parent / name).parent.resolve() == resolved_root
            for name in intent["assets"]
        )
    ):
        return intent["has_optimizer_state"]
    return None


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


def same_checkpoint_state(left: object, right: object) -> bool:
    """Compare the values as written to disk. Python equality conflates True, 1 and 1.0."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def same_save(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Only older catalogs without scheduler metadata can omit a null schedule."""
    if any("scheduler_samples" in item and "schedule_state" not in item for item in (left, right)):
        return False
    fields = ("job_id", "rollout_id", "has_optimizer_state", "schedule_state", "reward", "publication")
    return all(same_checkpoint_state(left.get(key), right.get(key)) for key in fields)


def publication_step(record: Mapping[str, object]) -> int | None:
    """The job step pinned until the caller durably publishes or explicitly abandons the export."""
    if "publication" not in record:
        if "publication_result" in record:
            raise CheckpointStorageError("publication result has no checkpoint step")
        return None
    publication = record["publication"]
    if not isinstance(publication, Mapping) or set(publication) != {"step", "metrics", "objective", "algorithm_state"}:
        raise CheckpointStorageError("invalid checkpoint publication metadata")
    step = publication["step"]
    if type(step) is not int or step < 1:
        raise CheckpointStorageError("invalid checkpoint publication step")
    if "publication_result" not in record:
        return step
    if record["publication_result"] not in ("acknowledged", "abandoned"):
        raise CheckpointStorageError("invalid checkpoint publication result")
    return None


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
        self.meta_root = self.root / ".reef-retention"
        self.records_root = self.root / RECORDS_DIRECTORY
        self.estimate_path = self.meta_root / "estimate.json"
        self.intent_path = self.root / INTENT_FILE
        self.receipt_path = self.meta_root / "saved.json"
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
        with self._locked():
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
        with self._locked():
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
        with self._locked():
            inventory = self._reconcile()
            plan, _ = self.apply_plan_deletions(active_rollouts or set(), inventory)
            return plan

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
        assets = receipt.get("assets")
        if not isinstance(assets, dict):
            raise CheckpointStorageError("invalid checkpoint save receipt assets")
        try:
            return self.intent_assets({"rollout_id": receipt["rollout_id"], "assets": list(assets)})
        except CheckpointStorageError as exc:
            raise CheckpointStorageError("checkpoint assets disagree with the save receipt") from exc

    def read_save_receipt(self) -> dict[str, Any] | None:
        """Read a completed save without substituting the recovering driver's settings."""
        if self.receipt_path.is_symlink():
            raise CheckpointStorageError("unsafe checkpoint save receipt")
        receipt = read_json(self.receipt_path)
        if receipt is not None:
            self.validate_identity(receipt.get("job_id"), receipt.get("rollout_id"))
            if (
                not isinstance(receipt.get("has_optimizer_state"), bool)
                or "schedule_state" not in receipt
                or "reward" not in receipt
                or (receipt["reward"] is not None and _finite_or_none(receipt["reward"]) is None)
                or "publication_result" in receipt
            ):
                raise CheckpointStorageError("invalid checkpoint save receipt")
            publication_step(receipt)
        return receipt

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

    def read_pending_intent(self) -> dict[str, Any] | None:
        """Return the validated active pre-save intent, or ``None`` when no intent journal exists."""
        if self.meta_root.is_symlink() or self.intent_path.is_symlink():
            raise CheckpointStorageError("unsafe checkpoint save intent")
        intent = read_json(self.intent_path)
        if intent is None:
            return None
        self.validate_intent(intent)
        return intent

    def validate_intent(self, intent: Mapping[str, Any]) -> None:
        """Validate the schema, identity, reward, optimizer flag, and asset paths of a save intent."""
        if intent.get("version") != 1:
            raise CheckpointStorageError("unsupported checkpoint save intent")
        self.validate_identity(intent.get("job_id"), intent.get("rollout_id"))
        if not isinstance(intent.get("has_optimizer_state"), bool):
            raise CheckpointStorageError("checkpoint save intent has invalid has_optimizer_state")
        if intent.get("reward") is not None and _finite_or_none(intent.get("reward")) is None:
            raise CheckpointStorageError("checkpoint save intent has invalid reward")
        if "publication_result" in intent:
            raise CheckpointStorageError("a save intent cannot acknowledge publication")
        publication_step(intent)
        self.intent_assets(intent)

    def intent_assets(self, intent: Mapping[str, Any]) -> tuple[Path, ...]:
        """Resolve the export, actor, and optional critic paths named by a save intent."""
        rollout_id = intent["rollout_id"]
        raw_assets = intent.get("assets")
        if not isinstance(raw_assets, list) or not all(isinstance(name, str) and name for name in raw_assets):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        if len(raw_assets) != len(set(raw_assets)):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in raw_assets):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        pair = self.pair_paths(rollout_id)
        resolved = tuple(self.root / name for name in raw_assets)
        if any(path not in resolved for path in pair):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        critics = tuple(path for path in resolved if path not in pair)
        if len(critics) > 1 or any(
            path.name != pair[1].name
            or path.parent.is_symlink()
            or path.parent.resolve().parent != self.root
            or path.parent.resolve() in {self.hf_root, self.megatron_root}
            for path in critics
        ):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        return (*pair, *critics)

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
        self.validate_identity(job_id, rollout_id)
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
                "reward": _finite_or_none(reward),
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
        with self._locked():
            intent = self.matching_save_intent(job_id, rollout_id)
            if intent is None:
                raise CheckpointStorageError(f"no pending save intent exists for rollout {rollout_id}")
            # Do not replace a receipt left by an interrupted catalog write.
            if (receipt := self.read_save_receipt()) is not None:
                self.finish_saved(receipt)
                return
            assets = self.intent_assets(intent)
            hf_path, actor_path, *critic_paths = assets
            self.check_assets((actor_path,))
            if not self.is_hf_export_complete(rollout_id):
                raise CheckpointStorageError(f"checkpoint HF export is incomplete for rollout {rollout_id}: {hf_path}")
            if (actor_path.parent / MEGATRON_TRACKER).is_symlink() or latest_megatron_iteration(
                actor_path.parent
            ) != rollout_id:
                raise CheckpointStorageError(f"tracker does not confirm rollout {rollout_id} in {actor_path.parent}")
            committed_critics = self.clean_uncommitted_critics(job_id, rollout_id, critic_paths)
            committed_assets = (hf_path, actor_path, *committed_critics)
            self.remove_hf_staging(hf_path, rollout_id, job_id)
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
        self.check_assets(required)
        intent = self.matching_save_intent(job_id, rollout_id)
        if intent is not None and not self.is_hf_export_complete(rollout_id):
            raise CheckpointStorageError(f"checkpoint HF export is incomplete for rollout {rollout_id}: {required[0]}")
        self.write_save_receipt(
            job_id, rollout_id, required, intent, reward=_finite_or_none(reward), schedule_state=schedule_state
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
        self.validate_identity(job_id, rollout_id)
        publication_step(receipt)
        publication = receipt.get("publication")
        intent = self.read_pending_intent()
        assets = self.receipt_assets(receipt)
        if intent is not None:
            expected = self.intent_assets(intent)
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
        elif not same_save(record, receipt) or ("assets" in record and self.intent_assets(record) != assets):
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
        self.check_assets(assets)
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
                "reward": _finite_or_none(reward),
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
        receipt = self.read_save_receipt()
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
        assets = self.intent_assets(record) if "assets" in record else self.asset_paths(rollout_id)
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
        self.validate_identity(job_id, rollout_id)
        decision = "abandoned" if publish is None else "acknowledged"
        path = self._record_path(rollout_id)
        with ExitStack() as locks:
            with self.hold_lock():
                record = self.completed_record(job_id, rollout_id)
                handle = None
                if record is not None and type(step) is int and publication_step(record) == step:
                    handle = locks.enter_context(path.open("r+b"))
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise CheckpointStorageError(
                            f"checkpoint publication in progress for rollout {rollout_id}"
                        ) from exc
                if type(step) is int and (record is None or publication_step(record) == step):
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
                if handle is None:
                    handle = locks.enter_context(path.open("r+b"))
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise CheckpointStorageError(
                            f"checkpoint publication in progress for rollout {rollout_id}"
                        ) from exc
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
        free_floor = self.config.free_floor_bytes(usage.total)
        capacity = self.config.capacity_bytes(usage.total)
        records, errors = inventory
        reservation = self._estimate(records)
        errors = list(errors) + (["cannot estimate one paired checkpoint"] if reservation <= 0 else [])
        pairs = {int(record["rollout_id"]): record for record in records if record["status"] == "COMPLETE"}
        pending_exports = {
            rollout_id: step for rollout_id, pair in pairs.items() if (step := publication_step(pair)) is not None
        }
        protected = set(active_rollouts) | pending_exports.keys()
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
                pending_paths = self.pending_intent_known_paths(pending)
                known_paths.update(pending_paths)
                pending_committed_bytes = sum(self._measure(path) for path in pending_paths)
        unknown = self._unknown_assets(known_paths)
        live_sizes = {rollout_id: int(record["bytes"]) for rollout_id, record in pairs.items()}
        keep_ids = protected & live_sizes.keys()
        kept_bytes = sum(live_sizes[rollout_id] for rollout_id in keep_ids)
        live_bytes = sum(live_sizes.values())
        cap_reservation = max(reservation, pending_committed_bytes)
        remaining_reserve = max(0, reservation - pending_committed_bytes)
        available_free = usage.free + unowned_deferred_bytes
        budget = min(
            capacity - cap_reservation,
            available_free + live_bytes - remaining_reserve - free_floor,
        )
        for rollout_id in sorted(
            (rollout_id for rollout_id in pairs if rollout_id not in protected),
            key=lambda rollout_id: self._rank_key(pairs[rollout_id]),
        ):
            if kept_bytes + live_sizes[rollout_id] <= budget:
                keep_ids.add(rollout_id)
                kept_bytes += live_sizes[rollout_id]
        blocked_reasons = errors + ([f"unowned checkpoint assets: {', '.join(unknown)}"] if unknown else [])
        if kept_bytes + cap_reservation > capacity:
            blocked_reasons.append("protected checkpoints plus reservation exceed the managed storage cap")
        if available_free + (live_bytes - kept_bytes) - remaining_reserve < free_floor:
            blocked_reasons.append("checkpoint reservation would violate the filesystem free-space floor")
        if blocked_reasons:
            for rollout_id, step in pending_exports.items():
                blocked_reasons.append(
                    f"pending checkpoint publication for job {pairs[rollout_id]['job_id']} step {step} "
                    f"(rollout {rollout_id})"
                )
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
        if (receipt := self.read_save_receipt()) is not None:
            deferred_paths.update(path for path in self.receipt_assets(receipt) if not path.is_symlink())
        if (intent := self.read_pending_intent()) is not None:
            deferred_paths.update(self.pending_reconcile_paths(intent))
        records, errors = self._records(allow_deleting=True)
        if errors:
            return (records, errors), deferred_paths
        complete: list[dict[str, Any]] = []
        for record in records:
            if record["status"] == "DELETING":
                rollout_id, job_id = int(record["rollout_id"]), str(record["job_id"])
                for path in self.asset_paths(rollout_id):
                    tombstone = self._tombstone_path(path, rollout_id, job_id)
                    if not path.is_symlink():
                        deferred_paths.add(path)
                    if not tombstone.is_symlink():
                        deferred_paths.add(tombstone)
            else:
                complete.append(record)
        return (complete, []), deferred_paths

    def pending_reconcile_paths(self, intent: Mapping[str, Any]) -> set[Path]:
        """Return non-symlink paths owned by a pending save intent, including partial assets, staging, and tombstones."""
        rollout_id, job_id = intent["rollout_id"], intent["job_id"]
        hf_path, actor_path, *critic_paths = self.intent_assets(intent)
        paths: set[Path] = set()
        for path in (hf_path, actor_path, *critic_paths):
            tombstone = self._tombstone_path(path, rollout_id, job_id)
            if not path.is_symlink():
                paths.add(path)
            if not tombstone.is_symlink():
                paths.add(tombstone)
        staging, tombstones = self.hf_staging_entries(hf_path, rollout_id, job_id)
        for entry in (*staging, *tombstones):
            if not entry.is_symlink():
                paths.add(entry)
        return paths

    def _reconcile(self) -> Inventory:
        if (receipt := self.read_save_receipt()) is not None:
            self.finish_saved(receipt)
        elif (intent := self.read_pending_intent()) is not None:
            self.reconcile_intent(intent)
        records, errors = self._records(allow_deleting=True)
        if errors:
            return records, errors
        for record in records:
            if record["status"] == "DELETING":
                self._finish_delete(record)
        return [record for record in records if record["status"] == "COMPLETE"], []

    def pending_intent_known_paths(self, intent: Mapping[str, Any]) -> set[Path]:
        """Return the committed checkpoint directories owned by a Case-3 pending save intent."""
        rollout_id = intent["rollout_id"]
        hf_path, actor_path, *critic_paths = self.intent_assets(intent)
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

    def terminal_intent_clears_tracker(self) -> bool:
        """Return whether a terminal owner's pending intent explains the actor tracker and clearing it removes it.

        Read-only: takes no lock, creates no directories, and modifies nothing on disk. Callers use this during
        submission to defer the base-start stale-tracker refusal until worker-safe reconciliation runs under
        ``driver_lock``.
        """
        if (
            self.jobs_root is None
            or self.meta_root.is_symlink()
            or self.records_root.is_symlink()
            or self.receipt_path.is_symlink()
            or self.receipt_path.exists()
        ):
            return False
        if (self.megatron_root / MEGATRON_TRACKER).is_symlink():
            return False
        tracker = latest_megatron_iteration(self.megatron_root)
        if tracker is None:
            return False
        try:
            intent = self.read_pending_intent()
        except (CheckpointStorageError, OSError, ValueError):
            return False
        if intent is None or intent["rollout_id"] != tracker or not self.is_owner_terminal(intent["job_id"]):
            return False
        if publication_step(intent) is not None and self.is_hf_export_complete(tracker):
            return False
        actor_path = self.intent_assets(intent)[1]
        if actor_path.is_symlink() or not actor_path.is_dir():
            return False
        records, errors = self._records(allow_deleting=True)
        if errors:
            return False
        if any(int(record["rollout_id"]) == tracker for record in records):
            return False
        complete = [record for record in records if record["status"] == "COMPLETE"]
        return self.prior_complete_rollout(self.megatron_root, tracker, complete) is None

    def reconcile_intent(self, intent: Mapping[str, Any]) -> None:
        """Reconcile an interrupted save recorded in ``saving.json`` across the three crash states.

        Case 1 (actor tracker did not advance): remove partial HF, staging, actor, critic, and staged scheduler files
        and unlink the intent so the next driver retrains ``rollout_id``.
        Case 2 (actor tracker advanced and HF export is complete): remove any uncommitted critic directory (without
        fabricating stale critic weights) and staging leftovers. When ``jobs_root`` is unset, leave the intent pending
        so preflight neither discards nor prematurely publishes an abandoned save. When the owning job has a terminal
        result file and requested no publication, discard the HF and native assets and restore affected trackers.
        Otherwise publish ``COMPLETE`` with the intent's metadata and unlink the intent.
        Case 3 (actor tracker advanced and HF export is missing or incomplete): remove incomplete HF, staging, and
        uncommitted critic directories. When the caller supplied ``jobs_root`` (after confirming prior worker
        release) and the owning job has a terminal result file, durably discard the abandoned assets and restore
        affected critic and actor trackers so later jobs can proceed; otherwise keep the committed actor directory
        and the intent so the resumed job can re-export HF weights without blocking capacity checks.
        """
        rollout_id, job_id = intent["rollout_id"], intent["job_id"]
        assets = self.intent_assets(intent)
        hf_path, actor_path, *critic_paths = assets
        for path in assets:
            if path.is_symlink():
                raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {path}")
        for iteration in (actor_path, *critic_paths):
            if (iteration.parent / MEGATRON_TRACKER).is_symlink():
                raise CheckpointStorageError(f"unsafe Megatron tracker in {iteration.parent}")
        record = self.completed_record(job_id, rollout_id)
        if record is not None:
            if not same_save(record, intent):
                raise CheckpointStorageError("published checkpoint disagrees with the save intent")
            self.remove_hf_staging(hf_path, rollout_id, job_id)
            self.intent_path.unlink(missing_ok=True)
            fsync_dir(self.meta_root)
            return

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
            self.remove_hf_staging(hf_path, rollout_id, job_id)
            for path in (hf_path, actor_path, *critic_paths):
                self.remove_asset_durable(path, self._tombstone_path(path, rollout_id, job_id))
            for iteration in (actor_path, *critic_paths):
                pending_scheduler_path(iteration.parent, rollout_id).unlink(missing_ok=True)
            fsync_dir(self.meta_root)
            self.intent_path.unlink(missing_ok=True)
            fsync_dir(self.meta_root)
            return

        if not actor_path.is_dir():
            raise CheckpointStorageError(
                f"tracker names rollout {rollout_id} but checkpoint directory is missing: {actor_path}"
            )
        self.remove_hf_staging(hf_path, rollout_id, job_id)
        committed_critics = self.clean_uncommitted_critics(job_id, rollout_id, critic_paths)
        if hf_export_complete(hf_path, rollout_id):
            # Case 2: actor and HF export are complete. A terminal result alone cannot authorize
            # abandoning an export for which the caller requested durable publication.
            if self.jobs_root is None:
                return
            if publication_step(intent) is None and self.is_owner_terminal(job_id):
                logger.warning(
                    "discarding abandoned Case-2 save for rollout %d of terminal job %s",
                    rollout_id,
                    job_id,
                )
                self.discard_terminal_intent(job_id, rollout_id, hf_path, actor_path, committed_critics)
                return
            if len(committed_critics) < len(critic_paths):
                missing = [str(path) for path in critic_paths if path not in committed_critics]
                logger.warning(
                    "completing rollout %d of job %s without uncommitted critic checkpoint(s) %s; "
                    "the critic will continue from its earlier checkpoint or cold-start",
                    rollout_id,
                    job_id,
                    ", ".join(missing),
                )
            self.complete(
                job_id,
                rollout_id,
                reward=intent["reward"],
                schedule_state=intent["schedule_state"],
                assets=(hf_path, actor_path, *committed_critics),
                has_optimizer_state=intent["has_optimizer_state"],
                publication=intent.get("publication"),
            )
            self.intent_path.unlink(missing_ok=True)
            fsync_dir(self.meta_root)
            return

        # Case 3: actor committed, HF export missing or incomplete. Clean the incomplete HF directory. Discard the
        # abandoned assets and restore trackers when the owning job is terminal (confirmed after worker release);
        # otherwise retain the committed actor checkpoint and intent so the resumed job re-exports HF weights.
        self.remove_asset_durable(hf_path, self._tombstone_path(hf_path, rollout_id, job_id))
        if self.is_owner_terminal(job_id):
            logger.warning(
                "discarding abandoned Case-3 save for rollout %d of terminal job %s",
                rollout_id,
                job_id,
            )
            self.discard_terminal_intent(job_id, rollout_id, hf_path, actor_path, committed_critics)

    def is_owner_terminal(self, job_id: str) -> bool:
        """Return whether ``jobs_root`` is configured and holds a terminal result file for ``job_id``."""
        return self.jobs_root is not None and (self.jobs_root / job_id / RESULT_FILE).exists()

    def discard_terminal_intent(
        self,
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
        records, errors = self._records(allow_deleting=True)
        if errors:
            raise CheckpointStorageError(f"cannot restore checkpoint trackers: {'; '.join(errors)}")
        complete = [record for record in records if record["status"] == "COMPLETE"]
        self.remove_asset_durable(hf_path, self._tombstone_path(hf_path, rollout_id, job_id))
        for critic_path in committed_critics:
            self.restore_tracker(critic_path.parent, rollout_id, complete)
        self.restore_tracker(actor_path.parent, rollout_id, complete)
        for path in (actor_path, *committed_critics):
            self.remove_asset_durable(path, self._tombstone_path(path, rollout_id, job_id))
        for iteration in (actor_path, *committed_critics):
            pending_scheduler_path(iteration.parent, rollout_id).unlink(missing_ok=True)
        fsync_dir(self.meta_root)
        self.intent_path.unlink(missing_ok=True)
        fsync_dir(self.meta_root)

    @staticmethod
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

    @classmethod
    def restore_tracker(
        cls, root: Path, abandoned_rollout_id: int, complete_records: Sequence[Mapping[str, Any]]
    ) -> None:
        """Restore ``root``'s Megatron tracker to the newest complete checkpoint before ``abandoned_rollout_id``."""
        previous = cls.prior_complete_rollout(root, abandoned_rollout_id, complete_records)
        tracker = root / MEGATRON_TRACKER
        if previous is not None:
            write_text(tracker, str(previous))
        else:
            tracker.unlink(missing_ok=True)
            fsync_dir(root)

    def clean_uncommitted_critics(
        self, job_id: str, rollout_id: int, critic_paths: Sequence[Path]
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
                self.remove_asset_durable(critic_path, self._tombstone_path(critic_path, rollout_id, job_id))
                pending_file = pending_scheduler_path(critic_path.parent, rollout_id)
                if pending_file.exists():
                    pending_file.unlink(missing_ok=True)
                    removed_samples = True
        if removed_samples:
            fsync_dir(self.meta_root)
        return tuple(committed)

    def hf_staging_entries(self, hf_path: Path, rollout_id: int, job_id: str) -> tuple[list[Path], list[Path]]:
        """Return ``(staging_entries, tombstones)`` under ``self.hf_root`` for an export of ``rollout_id``."""
        if not self.hf_root.exists():
            return [], []
        tmp_pattern = re.compile(rf"\.{re.escape(hf_path.name)}\.[0-9a-f]{{32}}\.tmp")
        staging_name = f".reef-staging-{rollout_id}"
        tombstone_prefix = f".reef-delete-staging-{rollout_id}-{job_id[:12]}-"
        staging: list[Path] = []
        tombstones: list[Path] = []
        for entry in list(self.hf_root.iterdir()):
            if entry.name.startswith(tombstone_prefix):
                tombstones.append(entry)
            elif entry.name == staging_name or tmp_pattern.fullmatch(entry.name):
                staging.append(entry)
        return staging, tombstones

    def remove_hf_staging(self, hf_path: Path, rollout_id: int, job_id: str) -> None:
        """Remove HF staging directories and their tombstones left by an interrupted export of ``rollout_id``."""
        staging, tombstones = self.hf_staging_entries(hf_path, rollout_id, job_id)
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
            self.remove_asset_durable(entry, tombstone)

    @staticmethod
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
        if publication_step(record) is not None and deleting:
            raise CheckpointStorageError("cannot delete a checkpoint pending publication")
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

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self.hold_lock():
            yield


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
