"""Local Git LFS file locks and crash recovery for a bare repository.

A local push can change refs even when Git reports failure. The journal tracks the flushes that must
succeed before the repository can acknowledge durability. It never moves a ref or retries a Git command.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from reef.artifact.git_client import RefUpdate
from reef.storage import durable_files

logger = logging.getLogger(__name__)

#: Two-character hexadecimal directory names used for loose Git objects under ``objects/``.
OBJECT_SHARD = re.compile(r"[0-9a-f]{2}")
#: The durable record of local pushes whose post-push fsync has not yet succeeded.
PENDING_FSYNC_FILE = ".reef-pending-fsync.json"
#: The lock file of a local repository that serializes updates and replays of ``PENDING_FSYNC_FILE``.
PENDING_FSYNC_LOCK_FILE = "reef-pending-fsync.lock"


@dataclass
class RefCountedLock:
    """A mutex paired with the count of callers holding or waiting for it.

    Values: ``lock`` serializes concurrent work for one cache destination; ``waiters`` is a positive integer while
    the entry is stored in ``CHECKOUT_LOCKS``.
    Purpose: ``checkout_lock`` uses it to provide singleflight materialization without leaking dictionary entries.
    """

    lock: Lock
    waiters: int = 0


CHECKOUT_LOCKS: dict[Path, RefCountedLock] = {}
CHECKOUT_LOCKS_LOCK = Lock()


@contextmanager
def checkout_lock(destination: Path) -> Iterator[None]:
    """Serialize concurrent cache checkouts targeting the same resolved ``destination``."""
    key = destination.resolve()
    with CHECKOUT_LOCKS_LOCK:
        entry = CHECKOUT_LOCKS.get(key)
        if entry is None:
            entry = RefCountedLock(Lock())
            CHECKOUT_LOCKS[key] = entry
        entry.waiters += 1
    try:
        with entry.lock:
            yield
    finally:
        with CHECKOUT_LOCKS_LOCK:
            entry.waiters -= 1
            if entry.waiters == 0 and CHECKOUT_LOCKS.get(key) is entry:
                CHECKOUT_LOCKS.pop(key, None)


@contextmanager
def exclusive_file_lock(lock_file: Path) -> Iterator[None]:
    """Hold an exclusive ``fcntl.flock`` on ``lock_file`` until the block ends (no-op on Windows)."""
    if os.name == "nt":
        yield
        return
    # Reef imports on platforms without fcntl; a local repository needs it.
    import fcntl

    # On NFS, an exclusive flock needs a descriptor open for writing.
    descriptor = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def fsync_file(path: Path) -> None:
    """Flush the file ``path`` to stable storage so its data and metadata survive a crash."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_tree(root: Path, *, skip_files: Collection[Path] = ()) -> None:
    """Flush every regular file and directory under ``root``, bottom-up, before renaming it into place."""
    if os.name == "nt":
        return
    skipped = set(skip_files)
    for directory, _, files in os.walk(root, topdown=False):
        directory_path = Path(directory)
        for name in files:
            file_path = directory_path / name
            if file_path not in skipped and not file_path.is_symlink():
                fsync_file(file_path)
        durable_files.fsync_dir(directory_path)


def file_state(path: Path) -> tuple[int, int, int, int] | None:
    """Snapshot inode, timestamps, and byte size for ``path``, or None when it does not exist."""
    try:
        status = os.lstat(path)
    except FileNotFoundError:
        return None
    return (status.st_ino, status.st_mtime_ns, status.st_ctime_ns, status.st_size)


def fsync_local_refs(
    repository: Path,
    ref_names: Sequence[str],
    *,
    fsync_packed_refs: bool = True,
) -> None:
    """Flush surviving ref files, changed ``packed-refs``, and ancestor directories up to ``repository``."""
    if os.name == "nt":
        return
    directories: set[Path] = set()
    root = repository.resolve()
    for name in ref_names:
        ref_path = root / name
        if not ref_path.is_symlink() and ref_path.is_file():
            with suppress(FileNotFoundError):
                fsync_file(ref_path)
        current = ref_path.parent
        while current != root.parent:
            directories.add(current)
            if current == root:
                break
            current = current.parent
    if fsync_packed_refs:
        packed_refs = root / "packed-refs"
        if not packed_refs.is_symlink() and packed_refs.is_file():
            with suppress(FileNotFoundError):
                fsync_file(packed_refs)
            directories.add(root)
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        if os.path.isdir(directory):
            durable_files.fsync_dir(directory)


def object_directory_states(repository: Path) -> dict[str, tuple[int, int, int]]:
    """Snapshot inode and timestamp metadata for loose-object fanout directories under ``repository/objects``."""
    objects = repository / "objects"
    if not os.path.isdir(objects):
        return {}
    states: dict[str, tuple[int, int, int]] = {}
    with os.scandir(objects) as entries:
        for entry in entries:
            if OBJECT_SHARD.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                status = entry.stat(follow_symlinks=False)
                states[entry.name] = (status.st_ino, status.st_mtime_ns, status.st_ctime_ns)
    return states


def changed_object_shards(
    repository: Path, updates: Sequence[RefUpdate], before: Mapping[str, tuple[int, int, int]]
) -> set[str]:
    """Use the same directories for the first flush and for a journal entry if it fails.

    Include each commit's shard even when a coarse filesystem clock obscures a write.
    """
    touched = {update.commit[:2] for update in updates if update.commit is not None}
    touched.update(name for name, state in object_directory_states(repository).items() if before.get(name) != state)
    return touched


def fsync_local_push(
    repository: Path,
    updates: Sequence[RefUpdate],
    before_objects: Mapping[str, tuple[int, int, int]],
    *,
    before_packed_refs: tuple[int, int, int, int] | None = None,
) -> None:
    """Flush ref files, ref directories, pack directory, and touched loose-object fanout directories."""
    if os.name == "nt":
        return
    packed_refs_changed = before_packed_refs is None or file_state(repository / "packed-refs") != before_packed_refs
    fsync_local_refs(repository, [update.name for update in updates], fsync_packed_refs=packed_refs_changed)
    objects = repository / "objects"
    if not os.path.isdir(objects):
        return
    for shard in sorted(changed_object_shards(repository, updates, before_objects)):
        shard_dir = objects / shard
        if os.path.isdir(shard_dir):
            durable_files.fsync_dir(shard_dir)
    pack_dir = objects / "pack"
    if os.path.isdir(pack_dir):
        durable_files.fsync_dir(pack_dir)
    durable_files.fsync_dir(objects)


@dataclass(frozen=True)
class PendingLocalFsync:
    """Local bare-repository writes whose post-push durability flush has not succeeded yet.

    Values: ``updates`` holds deduplicated ``RefUpdate`` entries (with ``expected=None``) naming the refs and
    commits that still need flushing. ``object_shards`` holds two-character ``objects/`` fanout directory names
    to flush, or None when the touched shard set could not be scanned and every shard must be flushed.
    ``packed_refs`` is true when ``packed-refs`` may have changed and must be flushed before clearing.
    Purpose: ``GitWorkspace.push`` records this state when ``fsync_local_push`` raises ``OSError``, and
    ``GitWorkspace.ensure_durable`` replays it across retries and process restarts.
    """

    updates: tuple[RefUpdate, ...]
    object_shards: frozenset[str] | None
    packed_refs: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize this pending flush record as a JSON-compatible dictionary."""
        return {
            "updates": [{"name": update.name, "commit": update.commit} for update in self.updates],
            "object_shards": None if self.object_shards is None else sorted(self.object_shards),
            "packed_refs": self.packed_refs,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PendingLocalFsync:
        """Parse and validate a persisted pending flush record, raising ``ValueError`` if malformed."""
        raw_updates = data.get("updates")
        if not isinstance(raw_updates, list):
            raise ValueError("pending fsync updates must be a list")
        updates: list[RefUpdate] = []
        for entry in raw_updates:
            if not isinstance(entry, Mapping):
                raise ValueError("pending fsync update entry must be an object")
            name = entry.get("name")
            commit = entry.get("commit")
            if not isinstance(name, str) or (commit is not None and not isinstance(commit, str)):
                raise ValueError("pending fsync update entry requires string name and optional string commit")
            updates.append(RefUpdate(name, commit))
        if "object_shards" not in data:
            raise ValueError("pending fsync object_shards is required")
        raw_shards = data["object_shards"]
        if raw_shards is None:
            shards: frozenset[str] | None = None
        elif isinstance(raw_shards, list) and all(
            isinstance(item, str) and OBJECT_SHARD.fullmatch(item) for item in raw_shards
        ):
            shards = frozenset(raw_shards)
        else:
            raise ValueError("pending fsync object_shards must be null or a list of two-character hex names")
        packed_refs = data.get("packed_refs")
        if not isinstance(packed_refs, bool):
            raise ValueError("pending fsync packed_refs must be a boolean")
        return cls(updates=tuple(updates), object_shards=shards, packed_refs=packed_refs)


def flush_updates(updates: Sequence[RefUpdate]) -> tuple[RefUpdate, ...]:
    """Deduplicate ref and commit pairs. Expected parents apply only to the original push."""
    keys = sorted(
        {(update.name, update.commit) for update in updates},
        key=lambda item: (item[0], item[1] or ""),
    )
    return tuple(RefUpdate(name, commit) for name, commit in keys)


def merge_pending_fsync(first: PendingLocalFsync, second: PendingLocalFsync | None) -> PendingLocalFsync:
    """Combine two pending local-flush records without dropping any ref, commit, shard, or ``packed-refs`` flag."""
    if second is None:
        return first
    object_shards = (
        None
        if first.object_shards is None or second.object_shards is None
        else first.object_shards | second.object_shards
    )
    return PendingLocalFsync(
        updates=flush_updates((*first.updates, *second.updates)),
        object_shards=object_shards,
        packed_refs=first.packed_refs or second.packed_refs,
    )


def read_pending_fsync(path: Path) -> PendingLocalFsync | None:
    """Load the pending local flush record at ``path``, or None when absent; raise ``OSError`` if malformed."""
    try:
        raw = durable_files.read_json(path)
        return None if raw is None else PendingLocalFsync.from_dict(raw)
    except ValueError as exc:
        raise OSError(f"invalid pending fsync record {path}: {exc}") from exc


def capture_pending_fsync(
    repository: Path,
    updates: Sequence[RefUpdate],
    before_objects: Mapping[str, tuple[int, int, int]],
    *,
    before_packed_refs: tuple[int, int, int, int] | None,
) -> PendingLocalFsync:
    """Build the durability record for ``updates`` whose post-push ``fsync_local_push`` failed."""
    deduped = flush_updates(updates)
    shards: frozenset[str] | None
    try:
        shards = frozenset(changed_object_shards(repository, deduped, before_objects))
    except OSError:
        shards = None
    if before_packed_refs is None:
        packed_refs = True
    else:
        try:
            packed_refs = file_state(repository / "packed-refs") != before_packed_refs
        except OSError:
            packed_refs = True
    return PendingLocalFsync(updates=deduped, object_shards=shards, packed_refs=packed_refs)


def replay_local_fsync(repository: Path, pending: PendingLocalFsync) -> None:
    """Flush the refs, object fanout directories, pack directory, and ``packed-refs`` recorded in ``pending``."""
    if pending.object_shards is None:
        before_objects: dict[str, tuple[int, int, int]] = {}
    else:
        current_objects = object_directory_states(repository)
        before_objects = {name: state for name, state in current_objects.items() if name not in pending.object_shards}
    before_packed_refs = None if pending.packed_refs else file_state(repository / "packed-refs")
    fsync_local_push(repository, pending.updates, before_objects, before_packed_refs=before_packed_refs)


class LocalFsyncJournal:
    """Unfinished flushes of one local repository.

    Values: the pending record belongs to this workspace. All workspaces share the marker on disk.
    Purpose: merge new failures into memory before touching the disk, then replay both records under
    the repository lock. An older replay cannot clear a newer in-memory failure.
    """

    def __init__(self, repository: Path) -> None:
        self.repository = repository
        self.memory_lock = Lock()
        self.pending: PendingLocalFsync | None = None
        self.version = 0

    def flush(
        self,
        updates: Sequence[RefUpdate],
        before_objects: Mapping[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None,
    ) -> None:
        """Flush a completed or partially applied push, recording failures before propagating them."""
        try:
            fsync_local_push(self.repository, updates, before_objects, before_packed_refs=before_packed_refs)
        except OSError:
            pending = capture_pending_fsync(
                self.repository, updates, before_objects, before_packed_refs=before_packed_refs
            )
            self.record(pending)
            raise

    def record(self, pending: PendingLocalFsync) -> None:
        """Persist a failure while retaining an in-memory copy if the marker write fails."""
        with self.memory_lock:
            self.pending = merge_pending_fsync(pending, self.pending)
            self.version += 1
            to_persist = self.pending
        marker = self.repository / PENDING_FSYNC_FILE
        try:
            resolved = self.repository.resolve()
            marker = resolved / PENDING_FSYNC_FILE
            lock_file = resolved / PENDING_FSYNC_LOCK_FILE
            with checkout_lock(lock_file), exclusive_file_lock(lock_file):
                existing = read_pending_fsync(marker)
                merged = merge_pending_fsync(to_persist, existing)
                durable_files.write_json(marker, merged.to_dict())
        except OSError as exc:
            # Keep the in-memory pending record and let the caller propagate the original push flush OSError.
            logger.warning("failed to persist pending local fsync record %s: %s", marker, exc)

    def ensure_durable(self) -> None:
        """Replay all pending flushes and clear the marker only after success."""
        resolved = self.repository.resolve()
        marker = resolved / PENDING_FSYNC_FILE
        with self.memory_lock:
            has_memory = self.pending is not None
        if not has_memory and not marker.exists():
            return
        lock_file = resolved / PENDING_FSYNC_LOCK_FILE
        with checkout_lock(lock_file), exclusive_file_lock(lock_file):
            with self.memory_lock:
                memory_pending = self.pending
                version = self.version
            disk_pending = read_pending_fsync(marker)
            if memory_pending is not None:
                combined = merge_pending_fsync(memory_pending, disk_pending)
            elif disk_pending is not None:
                combined = disk_pending
            else:
                return
            replay_local_fsync(self.repository, combined)
            if disk_pending is not None:
                marker.unlink(missing_ok=True)
                durable_files.fsync_dir(resolved)
            with self.memory_lock:
                if self.version == version:
                    self.pending = None
