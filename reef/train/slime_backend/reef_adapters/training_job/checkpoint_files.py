"""The durable files that Slime workers and the driver share across saves and restarts.

Native tracker and scheduler counts, optimizer metadata and the HF completion marker
have to be readable even before admission has a checkpoint inventory.
"""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Any

from reef.core.errors import InternalError
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    ROOT_ID_FILE,
    STARTS_DIRECTORY,
    published_export_directory,
    read_root_id,
)


class CheckpointStorageError(InternalError, RuntimeError):
    """A checkpoint or its durable record could not be validated or stored."""


#: The file Megatron keeps beside its checkpoints, naming the newest iteration.
MEGATRON_TRACKER = "latest_checkpointed_iteration.txt"
SCHEDULER_SAMPLES = "reef_scheduler_samples.txt"
#: Where the storage keeps a record of each saved rollout, under its checkpoint root.
RECORDS_DIRECTORY = Path(".reef-retention", "records")
#: Pre-save intent journal written before workers start writing checkpoints for a rollout.
INTENT_FILE = Path(".reef-retention", "saving.json")
#: True in the record of a rollout whose Megatron save was lost after the job reported its export. The export is then
#: the whole checkpoint: ``assets`` names it alone, and ``scheduler_samples`` has the actor's count.
EXPORT_ONLY = "export_only"
#: Marker written inside an HF export directory only after all files finish writing.
HF_COMPLETE_MARKER = ".reef-complete"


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


def latest_saved_rollout(megatron_root: Path) -> int | None:
    """The newest rollout that Megatron's tracker or a storage record names, or ``None`` before the first one.

    The tracker does not name a rollout whose Megatron save was lost after its export was reported (``start_export``).
    """
    recorded = (int(path.stem) for path in (megatron_root.parent / RECORDS_DIRECTORY).glob("*.json"))
    latest = latest_megatron_iteration(megatron_root)
    return max((*recorded, *(() if latest is None else (latest,))), default=None)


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
    if EXPORT_ONLY in record:
        return record["scheduler_samples"].get(root.name), record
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


def start_export(megatron_root: Path, rollout_id: int) -> Path | None:
    """The Hugging Face export that workers load to continue rollout ``rollout_id`` when its Megatron save was lost,
    or ``None`` for a rollout that the actor's Megatron root ``megatron_root`` holds or that has no such export.

    A job reports an export before it writes the Megatron checkpoint. When the save stops in between, recovery
    records the export as the checkpoint (``EXPORT_ONLY``). Before that recovery, the save intent still names both.
    """
    root = megatron_root.parent
    record = read_json(checkpoint_record_path(root, rollout_id))
    if record is not None:
        return root / record["assets"][0] if record.get("status") == "COMPLETE" and EXPORT_ONLY in record else None
    intent = read_json(root / INTENT_FILE)
    if (
        intent is None
        or intent.get("rollout_id") != rollout_id
        or not isinstance(intent.get("assets"), list)
        or latest_megatron_iteration(megatron_root) == rollout_id
    ):
        return None
    export = root / str(intent["assets"][0])
    return export if hf_export_complete(export, rollout_id) else None


def critic_checkpoint_due(rollout_id: int, interval: int) -> bool:
    """Whether the saved rollout ``rollout_id`` includes the critic checkpoint.

    Every ``interval``-th rollout does, counting from rollout 0; ``interval``
    1 is every rollout. The training component saves the critic on this
    cadence, and the storage requires the critic asset on the same rollouts.
    """
    return (rollout_id + 1) % interval == 0
