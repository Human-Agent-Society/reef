"""Share one read-only copy of a model's weights across the training and inference processes of one host.

The cache holds at most one model, in one of two forms, in a private tmpfs directory of this user:

- ``full``: a verified copy of the model directory's safetensors files and index. SGLang and vLLM fill it with
  ``cpu_cached_model_weights``. A Slime load reads it with ``fill=False`` and never makes one.
- ``shards``: rank shards. Each is one file of the bytes that one process's conversion of the model wrote into its
  parameters, in its parallel layout. Slime publishes one after a normal load (``staged_cpu_model_shard``), and a later
  process with the same key copies it back (``cpu_cached_model_shard``) instead of reading and converting the source.

Trust: a full fill computes the SHA-256 of each file it copies and checks it against the file's blob name. A rank
shard is as trustworthy as the load that made it. Its key (``RankShard.key``) binds the blob names, the blobs' device,
inode and modification time, and the config, so a changed or repaired blob misses. No process hashes the source again.
A hit checks the manifests and the file metadata, and reads no weight bytes of the source.

The cache is on by default. Setting ``REEF_CPU_MODEL_CACHE=0`` skips all cache reads and writes. A fill needs
space on the shared-memory mount for the weights and manifests. Reef checks ``MEMORY_HEADROOM_FRACTION`` against host
memory and each visible cgroup v2 limit. Other users and mounts allocate independently, so Reef rechecks during
allocation and before publication. If a check fails, Reef discards the fill and the loader uses the source weights.

Locks: every process that reads or writes the entry holds ``LOCK_NAME`` shared. A process that replaces the entry, for
another model or form, takes it exclusive without waiting; while another process uses the entry, it reads its own
files. A shard fill takes the short ``QUOTA_NAME`` lock to book its bytes and again to publish its manifest. Both
checks include other ranks' pending allocations. No process holds a lock that others wait for while it
loads. The next access that can hold ``LOCK_NAME`` removes a fill that a killed process left.

The files occupy tmpfs memory until a replacement. Existing mappings keep unlinked pages alive longer. Each user and
shared-memory mount has its own entry.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import mmap
import os
import re
import secrets
import shutil
import stat
import sys
import time
from collections.abc import Iterator, Mapping
from configparser import ConfigParser
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

from reef.core.errors import ReefError

logger = logging.getLogger(__name__)

CPU_MODEL_CACHE_ENV = "REEF_CPU_MODEL_CACHE"
MODEL_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
CONFIG_FILE = "config.json"
WEIGHT_SUFFIX = ".safetensors"
SHA256_NAME = re.compile(r"[0-9a-f]{64}")
LOCK_NAME = "lock"
QUOTA_NAME = "quota"
ENTRY_NAME = "entry"
FILL_NAME = re.compile(r"fill-[0-9a-f]{16}")
WEIGHTS_NAME = "weights"
SHARDS_NAME = "shards"
SHARD_DATA = "data"
STAGE_NAME = re.compile(f"stage-{SHA256_NAME.pattern}")
MANIFEST_NAME = "manifest.json"
#: Version 4 stores a fixed-length digest per file. A different version causes a cache miss.
MANIFEST_FORMAT = 4
#: Size the manifest before the files exist. Every file record has this length.
PLACEHOLDER_RECORD = hashlib.sha256().hexdigest()
#: Bound each JSON read before parsing an index, config or manifest.
MAX_METADATA_BYTES = 64 << 20
#: Limit the copy buffer and recheck memory after each chunk of a copy or reservation.
COPY_CHUNK_BYTES = 16 << 20
#: Leave this share of both host and cgroup memory for workers and other processes.
MEMORY_HEADROOM_FRACTION = 0.25
NO_MEMORY_HEADROOM = "the model would leave too little memory available"
#: Writers finishing together can sleep for up to half a second per lock. Readers never wait.
LEASE_ATTEMPTS = 50
LEASE_RETRY_SECONDS = 0.01
MEMINFO = Path("/proc/meminfo")
MOUNTINFO = Path("/proc/self/mountinfo")
CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")

#: The form of an entry: a copy of the model's files, or rank shards.
EntryKind = Literal["full", "shards"]


class CpuModelCacheBypassError(ReefError):
    """The loader should read its original directory. The message must omit private paths."""


#: The failures of a cache operation after which a load reads its own files.
BYPASS_ERRORS = (CpuModelCacheBypassError, OSError, ValueError, RecursionError)


def log_bypass(backend: str, error: BaseException) -> None:
    """Log that a load of ``backend`` reads its own files after ``error``, without a path: the text of an
    ``OSError`` names its path, and its ``strerror`` does not."""
    if isinstance(error, OSError):
        reason = error.strerror or type(error).__name__
    elif isinstance(error, (CpuModelCacheBypassError, ValueError)):
        reason = str(error)
    else:
        reason = type(error).__name__
    logger.info("CPU model cache bypass for %s: %s", backend, reason)


def log_outcome(backend: str, outcome: str, size_bytes: int, started: float) -> None:
    seconds = time.monotonic() - started
    logger.info("CPU model cache %s for %s: %d bytes in %.3f s", outcome, backend, size_bytes, seconds)


# -- The source model -----------------------------------------------------------------------------------------------


def index_shard_names(index: bytes) -> list[str]:
    """Return distinct shard names in sorted order, rejecting paths outside the model directory."""
    parsed = json.loads(index)
    weight_map = parsed.get("weight_map") if isinstance(parsed, dict) else None
    file_names = list(weight_map.values()) if isinstance(weight_map, dict) else []
    if not file_names or not all(isinstance(name, str) for name in file_names):
        raise ValueError("the index has no weight_map of tensor names to file names")
    names = sorted(set(file_names))
    if any("/" in name or not name.endswith(WEIGHT_SUFFIX) for name in names):
        raise ValueError("the index must name top-level safetensors files")
    return names


@dataclass(frozen=True)
class WeightFile:
    """A top-level safetensors link and the expected digest and size of its target.

    Values: ``source`` is the link, whose name is ``name`` and ends in ``.safetensors``. ``sha256``, 64 lowercase hex
    digits, is the name of the link's target; ``size_bytes``, more than 0, is its size; and ``blob_stat`` is its
    device, inode and modification time in nanoseconds. Construction checks the names and the size.
    Purpose: a full fill reads ``source`` and verifies its bytes against ``sha256``; a rank shard's key binds
    ``blob_stat``.
    """

    name: str
    source: Path
    sha256: str
    size_bytes: int
    blob_stat: tuple[int, int, int]

    def __post_init__(self) -> None:
        if self.source.name != self.name or not self.name.endswith(WEIGHT_SUFFIX) or self.size_bytes <= 0:
            raise ValueError("expected a nonempty top-level safetensors file")
        if not SHA256_NAME.fullmatch(self.sha256):
            raise ValueError("weight files must link to blobs named by SHA-256")


@dataclass(frozen=True)
class SourceModel:
    """The weights of a model directory that the cache can hold.

    Values: ``files`` is non-empty, in name order, and no name occurs twice. ``index`` is the exact bytes of
    ``INDEX_FILE``, whose ``weight_map`` names exactly the names of ``files`` (``index_shard_names``); or None, and
    then ``files`` is ``MODEL_FILE`` alone. Construction checks this and raises ``ValueError``.
    Purpose: ``read_source_model`` makes it; a fill copies it, and an entry serves it when it records ``identity``.
    """

    files: tuple[WeightFile, ...]
    index: bytes | None

    def __post_init__(self) -> None:
        names = [file.name for file in self.files]
        expected = [MODEL_FILE] if self.index is None else index_shard_names(self.index)
        if names != expected:
            raise ValueError("the weight files are not those of the index, or not in name order")

    @property
    def directory(self) -> Path:
        return self.files[0].source.parent

    @property
    def total_bytes(self) -> int:
        """The bytes of a full entry of the model: its weight files and its index."""
        return sum(file.size_bytes for file in self.files) + len(self.index or b"")

    def identity(self) -> dict[str, object]:
        """The JSON value that names these weights: the manifest format, the SHA-256 of the index or None, and the
        name, SHA-256 and size of each weight file, in name order. Equal identities name equal bytes."""
        return {
            "format": MANIFEST_FORMAT,
            "index_sha256": None if self.index is None else hashlib.sha256(self.index).hexdigest(),
            "files": [[file.name, file.sha256, file.size_bytes] for file in self.files],
        }


def read_small_file(path: Path) -> bytes:
    """Read a regular index or config file, following links, up to ``MAX_METADATA_BYTES``."""
    if not path.is_file():
        raise CpuModelCacheBypassError("the model metadata must be a regular file")
    # A replacement between the check and open must not leave a worker waiting for a pipe writer.
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise CpuModelCacheBypassError("the model metadata changed before the read")
        content = stream.read(MAX_METADATA_BYTES + 1)
    if len(content) > MAX_METADATA_BYTES:
        raise CpuModelCacheBypassError(f"{path.name} is larger than {MAX_METADATA_BYTES} bytes")
    return content


def read_source_model(directory: Path) -> SourceModel:
    """The weights of the model in ``directory``, read without reading a weight file.

    Raise ``CpuModelCacheBypassError`` or ``ValueError`` when the cache cannot hold them, and ``OSError`` when a file
    cannot be read.
    """
    index_path = directory / INDEX_FILE
    index = read_small_file(index_path) if index_path.exists() else None
    with os.scandir(directory) as entries:
        present_names = sorted(entry.name for entry in entries if entry.name.endswith(WEIGHT_SUFFIX))
    files: list[WeightFile] = []
    for name in present_names:
        source = directory / name
        if not source.is_symlink():
            raise CpuModelCacheBypassError("weight files must link to immutable blobs")
        # os.path.realpath raises OSError for a link loop, where Path.resolve raises RuntimeError.
        blob = Path(os.path.realpath(source, strict=True))
        status = blob.stat()
        if not stat.S_ISREG(status.st_mode) or not os.access(blob, os.R_OK):
            raise CpuModelCacheBypassError("the source blob must be a readable regular file")
        blob_stat = (status.st_dev, status.st_ino, status.st_mtime_ns)
        files.append(WeightFile(name, source, blob.name, status.st_size, blob_stat))
    return SourceModel(tuple(files), index)


@dataclass(frozen=True)
class ShardSource:
    """A model directory as a load found it before it converted the weights.

    Values: ``model`` is ``read_source_model`` of the directory, and ``config_sha256`` is the SHA-256 of its
    ``config.json``.
    Purpose: ``read_shard_source`` makes it before a load; a rank shard's key names it, and a fill publishes a shard
    only while the directory still reads to an equal value.
    """

    model: SourceModel
    config_sha256: str


def read_shard_source(directory: Path) -> ShardSource:
    """The model in ``directory`` and the digest of its config; raise ``BYPASS_ERRORS`` as ``read_source_model``."""
    model = read_source_model(directory)
    return ShardSource(model, hashlib.sha256(read_small_file(directory / CONFIG_FILE)).hexdigest())


@dataclass(frozen=True)
class RankShard:
    """The bytes that one process's conversion of a model wrote into its parameters, as one shard file.

    Values: ``source`` is the model directory before the conversion. ``layout`` is a JSON object from the backend
    that names the conversion: its code, the parallel layout, and each tensor's name, type, shape and place in the
    file; the cache compares it only as a whole. ``size_bytes``, more than 0, is the file's length. Construction
    checks ``size_bytes`` and raises ``ValueError``.
    Purpose: a Slime load makes it. ``cpu_cached_model_shard`` maps a published shard of an equal ``key``, and
    ``staged_cpu_model_shard`` publishes one. Equal keys name equal bytes when the source blobs are immutable.
    """

    source: ShardSource
    layout: Mapping[str, object]
    size_bytes: int

    def __post_init__(self) -> None:
        if self.size_bytes <= 0:
            raise ValueError("a rank shard holds at least one byte")

    @cached_property
    def key(self) -> dict[str, object]:
        """The JSON value that a shard's manifest records: the model's identity, its blob stats, its config digest,
        the layout and the size. A mapping of the key's tuples is not JSON, so the value is read back from JSON."""
        model = self.source.model
        key = {
            "format": MANIFEST_FORMAT,
            "source": model.identity(),
            "blobs": [[file.name, *file.blob_stat] for file in model.files],
            "config_sha256": self.source.config_sha256,
            "layout": self.layout,
            "size_bytes": self.size_bytes,
        }
        parsed: dict[str, object] = json.loads(json.dumps(key, sort_keys=True))
        return parsed

    @cached_property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.key, sort_keys=True).encode()).hexdigest()


# -- Configuration and host checks ----------------------------------------------------------------------------------


def cache_switched_on(environ: Mapping[str, str] | None = None) -> bool:
    """Read the switch from ``environ`` or the current process. Unset enables caching. Invalid values disable it."""
    value = (os.environ if environ is None else environ).get(CPU_MODEL_CACHE_ENV)
    if value is None:
        return True
    switch = ConfigParser.BOOLEAN_STATES.get(value.strip().lower())
    if switch is None:
        logger.warning("%s is not a boolean. The CPU model cache is off.", CPU_MODEL_CACHE_ENV)
        return False
    return switch


def cpu_model_cache_root() -> Path:
    """The cache directory of this user, in ``/dev/shm``, which is memory on Linux."""
    return Path("/dev/shm") / f"reef-model-cache-{os.geteuid()}"


def cpu_model_cache_enabled() -> bool:
    """Require the switch on (``cache_switched_on``) and a tmpfs mount for shared memory."""
    if not cache_switched_on() or not hasattr(os, "geteuid"):
        return False
    try:
        mount = str(cpu_model_cache_root().parent)
        for line in MOUNTINFO.read_text().splitlines():
            # Linux mountinfo lists the mount point in field five and the filesystem type after the separator.
            fields = line.split()
            if len(fields) > 4 and fields[4] == mount and " - tmpfs " in line:
                return True
    except (OSError, ValueError):
        return False
    return False


def spare_memory_bytes() -> int:
    """Return the tightest memory budget across the host and visible cgroup v2 limits, including ancestors.

    Subtract the reserve from each available amount, rounding the reserve up to whole bytes. A negative result
    means a fill must first release memory. Unreadable limits and invalid cgroup paths cause a cache bypass.
    """
    kibibytes: dict[str, int] = {}
    for line in MEMINFO.read_text().splitlines():
        name, _, amount = line.partition(":")
        if name in ("MemTotal", "MemAvailable"):
            kibibytes[name] = int(amount.strip().removesuffix("kB"))
    if len(kibibytes) != 2:
        raise CpuModelCacheBypassError("the host does not report its available memory")
    total_bytes = kibibytes["MemTotal"] << 10
    spare_bytes = (kibibytes["MemAvailable"] << 10) - math.ceil(total_bytes * MEMORY_HEADROOM_FRACTION)
    for line in CGROUP.read_text().splitlines():
        if not line.startswith("0::/"):
            continue
        relative = Path(line.removeprefix("0::/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise CpuModelCacheBypassError(NO_MEMORY_HEADROOM)
        for part in (relative, *relative.parents):
            directory = CGROUP_ROOT / part
            try:
                limit = (directory / "memory.max").read_text().strip()
            except FileNotFoundError:
                continue
            if limit != "max":
                limit_bytes = int(limit)
                used_bytes = int((directory / "memory.current").read_text())
                headroom_bytes = math.ceil(limit_bytes * MEMORY_HEADROOM_FRACTION)
                spare_bytes = min(spare_bytes, limit_bytes - used_bytes - headroom_bytes)
    return spare_bytes


def check_capacity(size_bytes: int) -> None:
    """Check free space and memory for the change in bytes. A smaller replacement has a negative change."""
    space = os.statvfs(cpu_model_cache_root())
    if space.f_bavail * space.f_frsize < size_bytes:
        raise CpuModelCacheBypassError("the cache file system has no room for the model")
    check_memory(size_bytes)


def check_memory(size_bytes: int) -> None:
    """Stop a fill if its remaining bytes would use the headroom on the host or in a visible cgroup."""
    if size_bytes > spare_memory_bytes():
        raise CpuModelCacheBypassError(NO_MEMORY_HEADROOM)


def reserve_bytes(descriptor: int, size_bytes: int) -> None:
    """Allocate the file's tmpfs pages now. A write through a mapping to a page that tmpfs cannot provide raises
    SIGBUS, which kills the process; ``posix_fallocate`` fails with an error instead."""
    if sys.platform != "linux":
        raise CpuModelCacheBypassError("rank shards need Linux posix_fallocate")
    # Independent cache directories can pass admission at the same time. Check between allocations.
    for offset in range(0, size_bytes, COPY_CHUNK_BYTES):
        remaining = size_bytes - offset
        check_memory(remaining)
        os.posix_fallocate(descriptor, offset, min(remaining, COPY_CHUNK_BYTES))


# -- Files and locks -------------------------------------------------------------------------------------------------


def private_root() -> Path:
    """``cpu_model_cache_root``, made when it does not exist.

    Raise ``CpuModelCacheBypassError`` unless it is a directory, not a link, that this user owns and only this user
    can open.
    """
    root = cpu_model_cache_root()
    with suppress(FileExistsError):
        root.mkdir(mode=0o700)
    status = os.lstat(root)
    if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.geteuid() or status.st_mode & 0o077:
        raise CpuModelCacheBypassError("the cache requires a private directory owned by this user")
    return root


def open_lock(root: Path, name: str = LOCK_NAME) -> int:
    """A descriptor of the lock file ``name`` of ``root``, made when it does not exist.

    Raise ``OSError`` when the lock file is a link, and ``CpuModelCacheBypassError`` unless it is a regular file that
    this user owns and only this user can open.
    """
    descriptor = os.open(root / name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    status = os.fstat(descriptor)
    if (
        not stat.S_ISREG(status.st_mode)
        or status.st_nlink != 1
        or status.st_uid != os.geteuid()
        or status.st_mode & 0o077
    ):
        os.close(descriptor)
        raise CpuModelCacheBypassError("the cache requires a private lock file owned by this user")
    return descriptor


def try_lock(descriptor: int, *, exclusive: bool) -> bool:
    """Take the lock of ``descriptor``, or change the lock that it holds, without waiting; False when another
    process holds a lock that conflicts.

    ``flock`` changes a held lock in two steps, and another process can take the lock between them, so a caller
    checks the entry again after each change.
    """
    # Reef imports on platforms without fcntl; the cache needs it.
    import fcntl

    try:
        fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def unlock(descriptor: int) -> None:
    import fcntl

    fcntl.flock(descriptor, fcntl.LOCK_UN)


def remove_abandoned_fills(root: Path, lock: int) -> None:
    """Remove each fill in ``root`` that a process left when it was killed, and nothing else.

    A writer holds the lock exclusive for the entire copy. Take it exclusive here too, so only one process tries to
    remove a partial copy. If the lock is busy or cleanup fails, a later access can try again.
    """
    if not any(FILL_NAME.fullmatch(name) for name in os.listdir(root)) or not try_lock(lock, exclusive=True):
        return
    try:
        for name in os.listdir(root):
            if FILL_NAME.fullmatch(name):
                with suppress(OSError):
                    remove_owned(root / name)
    finally:
        unlock(lock)


def open_cache(held: ExitStack) -> tuple[Path, int]:
    """The private cache directory (``private_root``) and a descriptor of its lock, which ``held`` closes, after the
    removal of abandoned fills (``remove_abandoned_fills``). The lock is not held."""
    root = private_root()
    lock = open_lock(root)
    held.callback(os.close, lock)
    remove_abandoned_fills(root, lock)
    return root, lock


def file_record(status: os.stat_result) -> str:
    """The SHA-256 of a file's inode, size, modification time and change time. A fill records it for each cached file,
    and a hit compares it: a write, a mode change or a replacement of the file changes it. Its length is fixed, so a
    manifest's length is known before the files exist (``PLACEHOLDER_RECORD``)."""
    fields = [status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def is_read_only_file(status: os.stat_result) -> bool:
    """Whether ``status`` is that of a regular file of this user with mode 0400, as a fill leaves each file."""
    return stat.S_ISREG(status.st_mode) and status.st_uid == os.geteuid() and stat.S_IMODE(status.st_mode) == 0o400


def read_manifest(path: Path) -> dict[str, object]:
    """The JSON object in the manifest ``path``; raise ``ValueError`` unless it is a read-only file of this user
    (``is_read_only_file``) of at most ``MAX_METADATA_BYTES``, and ``OSError`` when it cannot be read."""
    status = os.lstat(path)
    if not is_read_only_file(status) or status.st_size > MAX_METADATA_BYTES:
        raise ValueError("a cache manifest must be a small read-only file")
    manifest = json.loads(path.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("a cache manifest must be a JSON object")
    return manifest


def create_file(path: Path, access: int = os.O_WRONLY) -> int:
    """Create a private file exclusively and return its descriptor, refusing existing files and symlinks."""
    return os.open(path, access | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)


def write_read_only(path: Path, content: bytes) -> str:
    """Write ``content`` to the new file ``path``, make it read-only, and return its record (``file_record``)."""
    with open(create_file(path), "wb") as copy:
        copy.write(content)
        os.fchmod(copy.fileno(), 0o400)
    return file_record(os.lstat(path))


def remove_owned(path: Path) -> None:
    """Remove ``path``, an entry or a fill in the cache directory, but nothing that a link in it leads to."""
    if stat.S_ISDIR(os.lstat(path).st_mode):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def tree_bytes(path: Path) -> int:
    """The sizes of the regular files under ``path``, without following links. A stage counts the bytes that it
    reserved, which its size is from the start."""
    status = os.lstat(path)
    if stat.S_ISDIR(status.st_mode):
        with os.scandir(path) as entries:
            return sum(tree_bytes(Path(item.path)) for item in entries)
    return status.st_size if stat.S_ISREG(status.st_mode) else 0


def remove_abandoned_stages(shards: Path) -> None:
    """Remove each stage in ``shards`` whose writer is gone, as a booking does (``unallocated_stage_bytes``), while the
    caller holds the entry's lock shared, so that a hit recovers the space even when no rank books another shard. A
    hit without stages takes no quota lock. A busy quota lock or a failed removal never prevents the read."""
    with suppress(CpuModelCacheBypassError, OSError):
        if any(STAGE_NAME.fullmatch(name) for name in os.listdir(shards)):
            with shard_quota(wait=False):
                unallocated_stage_bytes(shards)


# -- The entry --------------------------------------------------------------------------------------------------------


def full_copy_matches(weights: Path, model: SourceModel, recorded: object) -> bool:
    """Whether ``weights`` holds exactly the read-only weight files and index of ``model``, each with the record
    (``file_record``) of ``recorded``."""
    names = sorted([*(file.name for file in model.files), *([] if model.index is None else [INDEX_FILE])])
    if not isinstance(recorded, dict) or not stat.S_ISDIR(os.lstat(weights).st_mode):
        return False
    if sorted(os.listdir(weights)) != names:
        return False
    statuses = [os.lstat(weights / name) for name in names]
    return all(
        is_read_only_file(status) and file_record(status) == recorded.get(name)
        for name, status in zip(names, statuses, strict=True)
    )


def entry_kind(entry: Path, model: SourceModel) -> EntryKind | None:
    """The form of ``entry`` when it is a published entry of ``model`` that nothing changed, else None.

    Its manifest records ``model.identity()`` and the form. A ``full`` entry's weights directory holds exactly the
    files of ``model`` as the manifest records them (``full_copy_matches``). A ``shards`` entry has a shards
    directory; a load checks each shard when it maps it (``read_shard``). The check reads manifests and file metadata
    only.
    """
    try:
        if not stat.S_ISDIR(os.lstat(entry).st_mode):
            return None
        manifest = read_manifest(entry / MANIFEST_NAME)
        if manifest.get("identity") != model.identity():
            return None
        if manifest.get("kind") == "shards" and stat.S_ISDIR(os.lstat(entry / SHARDS_NAME).st_mode):
            return "shards"
        if manifest.get("kind") == "full" and full_copy_matches(entry / WEIGHTS_NAME, model, manifest.get("records")):
            return "full"
    except (OSError, ValueError, RecursionError):
        return None
    return None


def copy_verified(file: WeightFile, target: Path) -> str:
    """Copy ``file`` to the new file ``target``, make the copy read-only, and return its record (``file_record``).

    Size the buffer from the memory left after accounting for the file and the reserve. Bypass the cache if
    there is too little room, if the source changes or if the copy fails its SHA-256 check.
    """
    digest = hashlib.sha256()
    buffer_bytes = min(file.size_bytes, COPY_CHUNK_BYTES, spare_memory_bytes() - file.size_bytes)
    if buffer_bytes < min(file.size_bytes, io.DEFAULT_BUFFER_SIZE):
        raise CpuModelCacheBypassError(NO_MEMORY_HEADROOM)
    try:
        buffer = bytearray(buffer_bytes)
    except MemoryError:
        raise CpuModelCacheBypassError(NO_MEMORY_HEADROOM) from None
    view = memoryview(buffer)
    copied_bytes = 0
    with open(create_file(target), "wb") as copy, open(file.source, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != file.size_bytes:
            raise CpuModelCacheBypassError("a weight file changed before the copy")
        while chunk_bytes := source.readinto(buffer):
            if copied_bytes + chunk_bytes > file.size_bytes:
                raise CpuModelCacheBypassError("a weight file grew during the copy")
            check_memory(file.size_bytes - copied_bytes)
            digest.update(view[:chunk_bytes])
            copy.write(view[:chunk_bytes])
            copied_bytes += chunk_bytes
        after = os.fstat(source.fileno())
        os.fchmod(copy.fileno(), 0o400)
    if digest.hexdigest() != file.sha256:
        raise CpuModelCacheBypassError("the bytes of a weight file do not match its SHA-256 blob name")
    unchanged = file_record(before) == file_record(after)
    if not unchanged or copied_bytes != file.size_bytes:
        raise CpuModelCacheBypassError("a weight file changed during the copy")
    return file_record(os.lstat(target))


def copy_model(model: SourceModel, weights: Path) -> dict[str, str]:
    """Copy the weight files and index of ``model`` into the new directory ``weights``, and return their records."""
    weights.mkdir(mode=0o700)
    records = {file.name: copy_verified(file, weights / file.name) for file in model.files}
    if model.index is not None:
        records[INDEX_FILE] = write_read_only(weights / INDEX_FILE, model.index)
    if read_source_model(model.directory) != model:
        raise CpuModelCacheBypassError("the model changed during the copy")
    return records


def entry_manifest(model: SourceModel, kind: EntryKind, records: dict[str, str] | None = None) -> bytes:
    """The manifest of an entry of ``model``: the model's identity, the form, and for ``full`` each file's record."""
    manifest: dict[str, object] = {"identity": model.identity(), "kind": kind}
    if records is not None:
        manifest["records"] = records
    return json.dumps(manifest).encode()


def full_entry_bytes(model: SourceModel) -> int:
    """The bytes of a full entry of ``model``: its weight files, its index and its manifest."""
    names = [*(file.name for file in model.files), *([] if model.index is None else [INDEX_FILE])]
    return model.total_bytes + len(entry_manifest(model, "full", dict.fromkeys(names, PLACEHOLDER_RECORD)))


def replace_entry(root: Path, content: SourceModel | RankShard) -> None:
    """Publish a verified model copy or an empty directory for rank shards under the exclusive lock.

    Check space for the full model or the first shard, including manifests. If removing the old entry would
    still leave too little space, keep it and raise ``CpuModelCacheBypassError``. Otherwise remove it first
    so the cache holds at most one model. Rename the new directory only when complete.
    """
    kind: EntryKind
    if isinstance(content, RankShard):
        model, kind, size_bytes = content.source.model, "shards", shards_entry_bytes(content)
    else:
        model, kind, size_bytes = content, "full", full_entry_bytes(content)
    for name in os.listdir(root):
        if FILL_NAME.fullmatch(name):
            remove_owned(root / name)
    entry = root / ENTRY_NAME
    if os.path.lexists(entry):
        # Keep a usable entry if even releasing it could not make room. A mapping may outlive a loader, so the check
        # after the removal uses the actual free space again.
        previous_bytes = tree_bytes(entry) if stat.S_ISDIR(os.lstat(entry).st_mode) else 0
        check_capacity(size_bytes - previous_bytes)
        remove_owned(entry)
    check_capacity(size_bytes)
    fill = root / f"fill-{secrets.token_hex(8)}"  # Eight bytes give the 16 hex digits that FILL_NAME matches.
    fill.mkdir(mode=0o700)
    try:
        records: dict[str, str] | None = None
        if kind == "full":
            records = copy_model(model, fill / WEIGHTS_NAME)
        else:
            (fill / SHARDS_NAME).mkdir(mode=0o700)
        write_read_only(fill / MANIFEST_NAME, entry_manifest(model, kind, records))
        # Check the actual headroom with the entire entry in memory before publishing it.
        check_capacity(0)
        fill.rename(entry)
    finally:
        if os.path.lexists(fill):
            remove_owned(fill)


def open_entry(directory: Path, held: ExitStack, *, fill: bool) -> tuple[Path, str, int] | None:
    """The weights directory of the full entry of the model in ``directory``, ``hit`` or ``fill``, and its bytes;
    None, without a fill, when ``fill`` is false and the cache holds no full copy of the model.

    The lock of the cache stays shared in ``held`` while the caller reads the weights. The first check of the entry
    takes no lock, so processes that miss together hold no shared lock that stops a fill: the first of them to take
    the lock exclusive fills the entry, and the others get no lock. No process gets the lock exclusive while another
    one reads the entry, so a full fill replaces rank shards only when no process uses them. Raise
    ``BYPASS_ERRORS`` when the load must read ``directory``: the model is not eligible, there is no room for a fill
    (``replace_entry``), another process holds the lock, or a file operation fails.
    """
    # Recover an interrupted copy even if this source is ineligible. Only create a cache for an eligible source.
    existing = open_cache(held) if os.path.lexists(cpu_model_cache_root()) else None
    # Without a full copy, a load that never fills misses before it reads the source.
    if not fill and (existing is None or not (existing[0] / ENTRY_NAME / WEIGHTS_NAME).is_dir()):
        return None
    model = read_source_model(directory)
    root, lock = open_cache(held) if existing is None else existing
    entry = root / ENTRY_NAME
    if entry_kind(entry, model) == "full":
        if not try_lock(lock, exclusive=False) or entry_kind(entry, model) != "full":
            raise CpuModelCacheBypassError("another process replaces the cached model")
        outcome = "hit"
    elif not fill:
        return None
    else:
        if not try_lock(lock, exclusive=True):
            raise CpuModelCacheBypassError("another process uses the cached model")
        if entry_kind(entry, model) == "full":
            outcome = "hit"
        else:
            replace_entry(root, model)
            outcome = "fill"
        if not try_lock(lock, exclusive=False) or entry_kind(entry, model) != "full":
            raise CpuModelCacheBypassError("another process replaced the cached model")
    return entry / WEIGHTS_NAME, outcome, model.total_bytes


@contextmanager
def cpu_cached_model_weights(directory: Path, *, backend: str, fill: bool = True) -> Iterator[Path]:
    """Yield the directory from which ``backend`` loads the weights of the model in ``directory``.

    With the cache off (``cpu_model_cache_enabled``), yield ``directory`` and change nothing. Else yield the weights
    directory of the full cache entry when the entry holds these weights or, when ``fill`` is true, a fill makes it
    hold them now. That directory holds only the read-only weight files and the index. Yield ``directory`` when the
    cache cannot serve the load: the model is not eligible, there is no room for a fill, another process fills or reads
    the entry, a cache operation fails, or ``fill`` is false and the cache holds no full copy. The entry's lock stays
    shared until the block ends, so no process replaces the entry while the block reads it. An exception of the block
    passes through unchanged. Each call logs ``backend``, the outcome and the bytes, but no path; a miss without a fill
    logs nothing.
    """
    if not cpu_model_cache_enabled():
        yield directory
        return
    with ExitStack() as held:
        started = time.monotonic()
        opened: tuple[Path, str, int] | None = None
        try:
            opened = open_entry(directory, held, fill=fill)
        except BYPASS_ERRORS as error:
            log_bypass(backend, error)
        if opened is None:
            held.close()
            weights = directory
        else:
            weights, outcome, size_bytes = opened
            log_outcome(backend, outcome, size_bytes, started)
        yield weights


# -- Rank shards ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShardStage:
    """A rank shard that this process writes: the directory ``stage-<digest>`` in the shards directory.

    Values: ``path`` is that directory. ``descriptor`` is its data file, open for reading and writing, with the
    shard's size reserved and its lock held exclusive, so that no other process takes the stage for one that a
    crashed process left. ``mapping`` is a shared writable mapping of the whole file.
    Purpose: ``open_stage`` makes it; the backend writes the shard into ``mapping``, and ``publish_stage`` renames
    ``path`` to the shard's name.
    """

    path: Path
    descriptor: int
    mapping: mmap.mmap


def read_shard(path: Path, shard: RankShard) -> str | None:
    """The record (``file_record``) of the data file of the published shard ``path`` when its manifest records
    ``shard.key`` and that record, and the data file is a read-only file of ``shard.size_bytes``; None otherwise."""
    try:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            return None
        manifest = read_manifest(path / MANIFEST_NAME)
        status = os.lstat(path / SHARD_DATA)
    except (OSError, ValueError, RecursionError):
        return None
    record = file_record(status)
    if manifest.get("key") != shard.key or manifest.get("record") != record:
        return None
    if not is_read_only_file(status) or status.st_size != shard.size_bytes:
        return None
    return record


def stage_is_stale(path: Path) -> bool:
    """Whether no live process writes the stage ``path``: its data file is missing, or nobody holds its lock. A
    process creates both while it holds the quota lock, which the caller holds."""
    try:
        descriptor = os.open(path / SHARD_DATA, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    except FileNotFoundError:
        return True
    try:
        return try_lock(descriptor, exclusive=True)
    finally:
        os.close(descriptor)


def shard_manifest(shard: RankShard, record: str) -> bytes:
    """The manifest of a published shard: its key and its data file's record."""
    return json.dumps({"key": shard.key, "record": record}).encode()


def shards_entry_bytes(shard: RankShard) -> int:
    """The bytes of a shards entry that holds ``shard`` alone: the entry's manifest, the shard and its manifest."""
    entry_manifest_bytes = len(entry_manifest(shard.source.model, "shards"))
    return entry_manifest_bytes + shard.size_bytes + len(shard_manifest(shard, PLACEHOLDER_RECORD))


def lease_shards(root: Path, lock: int, shard: RankShard) -> Path:
    """The shards directory of the entry of ``shard``'s model, with ``lock`` held shared. When the entry holds no form
    of the model, a new entry replaces it, but only when there is room for the new entry with ``shard``
    (``shards_entry_bytes``).

    A process that tries to stage its shard after a normal load retries ``LEASE_ATTEMPTS`` times: ranks that finish
    their loads together then all stage, as soon as one of them has made the entry. Raise
    ``CpuModelCacheBypassError`` when the entry is a full copy of the model, which Slime does not replace, or when
    other processes keep using the entry.
    """
    model = shard.source.model
    entry = root / ENTRY_NAME
    for _ in range(LEASE_ATTEMPTS):
        kind = entry_kind(entry, model)
        if kind == "full":
            raise CpuModelCacheBypassError("the cache holds a full copy of the model")
        if kind == "shards" and try_lock(lock, exclusive=False):
            if entry_kind(entry, model) == "shards":
                return entry / SHARDS_NAME
            unlock(lock)
        elif kind is None and try_lock(lock, exclusive=True):
            if entry_kind(entry, model) is None:
                replace_entry(root, shard)
            if try_lock(lock, exclusive=False) and entry_kind(entry, model) == "shards":
                return entry / SHARDS_NAME
            unlock(lock)
        time.sleep(LEASE_RETRY_SECONDS)
    raise CpuModelCacheBypassError("other processes keep using the cached model")


@contextmanager
def shard_quota(*, wait: bool = True) -> Iterator[None]:
    """Keep the set of shard paths stable while a rank counts or publishes them.

    Readers try once. No rank holds this lock during a memory reservation, tensor transfer or GPU synchronization.
    """
    quota = open_lock(cpu_model_cache_root(), QUOTA_NAME)
    try:
        for _ in range(LEASE_ATTEMPTS):
            if try_lock(quota, exclusive=True):
                yield
                return
            if not wait:
                break
            time.sleep(LEASE_RETRY_SECONDS)
        raise CpuModelCacheBypassError("other processes keep booking the cache")
    finally:
        os.close(quota)


def unallocated_stage_bytes(shards: Path, own_stage: Path | None = None) -> int:
    """Remove abandoned stages and sum the pending data allocations of all live stages except ``own_stage``.

    The caller holds the quota lock. Free space and available memory already account for allocated blocks.
    """
    unallocated_bytes = 0
    for name in os.listdir(shards):
        stage = shards / name
        if not STAGE_NAME.fullmatch(name) or stage == own_stage:
            continue
        if stage_is_stale(stage):
            remove_owned(stage)
        else:
            status = os.lstat(stage / SHARD_DATA)
            # Linux reports st_blocks in 512-byte units regardless of the file system's block size.
            unallocated_bytes += max(0, status.st_size - status.st_blocks * 512)
    return unallocated_bytes


def book_stage(shards: Path, shard: RankShard) -> tuple[Path, int]:
    """Make the stage of ``shard`` in ``shards``, with its bytes reserved in its size, while the caller holds the
    quota lock; return its path and its data file's descriptor, locked exclusive.

    First remove a published shard of this key that failed its check. Raise ``CpuModelCacheBypassError`` when another
    process publishes or stages this shard, or when the host has no room for this one with its manifest and the
    reserved bytes that other stages have not allocated yet (``unallocated_stage_bytes``). A stage that this call
    cannot complete is gone when it raises.
    """
    published = shards / f"shard-{shard.digest}"
    path = shards / f"stage-{shard.digest}"
    if os.path.lexists(published):
        if read_shard(published, shard) is not None:
            raise CpuModelCacheBypassError("another process cached the shard")
        remove_owned(published)
    published_shard_bytes = shard.size_bytes + len(shard_manifest(shard, PLACEHOLDER_RECORD))
    check_capacity(published_shard_bytes + unallocated_stage_bytes(shards))
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        raise CpuModelCacheBypassError("another process stages the shard") from None
    try:
        descriptor = create_file(path / SHARD_DATA, os.O_RDWR)
        try:
            if not try_lock(descriptor, exclusive=True):
                raise CpuModelCacheBypassError("another process holds the new stage")
            os.ftruncate(descriptor, shard.size_bytes)
        except BaseException:
            os.close(descriptor)
            raise
    except BaseException:
        # The caller still holds the quota lock, so no rank counts the stages while this one goes.
        with suppress(OSError):
            remove_owned(path)
        raise
    return path, descriptor


def open_stage(shard: RankShard, held: ExitStack) -> ShardStage:
    """A new stage of ``shard``, with the entry's lock held shared in ``held`` until it closes.

    Raise ``BYPASS_ERRORS`` when the cache cannot take the shard: the entry is a full copy or in use by others
    (``lease_shards``), the quota lock stays busy, there is no room (``book_stage``), or tmpfs cannot reserve its
    pages; then the stage is gone.
    """
    root, lock = open_cache(held)
    shards = lease_shards(root, lock, shard)
    if read_shard(shards / f"shard-{shard.digest}", shard) is not None:
        raise CpuModelCacheBypassError("another process cached the shard")
    with shard_quota():
        path, descriptor = book_stage(shards, shard)
    held.callback(os.close, descriptor)
    try:
        reserve_bytes(descriptor, shard.size_bytes)
        # Another user or mount may have allocated memory since we booked this shard.
        check_capacity(0)
        mapping = mmap.mmap(descriptor, shard.size_bytes, access=mmap.ACCESS_WRITE)
    except BaseException:
        discard_stage(path)
        raise
    return ShardStage(path, descriptor, mapping)


def publish_stage(stage: ShardStage, shard: RankShard) -> None:
    """Make ``stage`` the published shard of ``shard``: read-only, with a manifest, renamed in one step.

    Raise ``CpuModelCacheBypassError`` while views of the mapping remain, which could write after the publication,
    when the source changed since the load converted it, and when the host has no room for the manifest and the
    reserved bytes that other stages have not allocated yet. The shard's own data already holds its pages, so it does
    not count again. The quota lock holds from the check to the rename.
    """
    try:
        stage.mapping.close()
    except BufferError:
        raise CpuModelCacheBypassError("the shard's mapping is still in use") from None
    if read_shard_source(shard.source.model.directory) != shard.source:
        raise CpuModelCacheBypassError("the model changed during the conversion")
    os.fchmod(stage.descriptor, 0o400)
    manifest = shard_manifest(shard, file_record(os.fstat(stage.descriptor)))
    with shard_quota():
        check_capacity(len(manifest) + unallocated_stage_bytes(stage.path.parent, stage.path))
        write_read_only(stage.path / MANIFEST_NAME, manifest)
        stage.path.rename(stage.path.parent / f"shard-{shard.digest}")


def open_shard(shard: RankShard, held: ExitStack) -> mmap.mmap | None:
    """A private mapping of the published shard of ``shard.key``, with the entry's lock held shared in ``held``; None
    when the cache holds no such shard. A hit also removes abandoned stages (``remove_abandoned_stages``). Raise
    ``BYPASS_ERRORS`` when another process replaces the entry or a file operation fails."""
    root, lock = open_cache(held)
    entry = root / ENTRY_NAME
    path = entry / SHARDS_NAME / f"shard-{shard.digest}"
    if entry_kind(entry, shard.source.model) != "shards" or read_shard(path, shard) is None:
        return None
    if not try_lock(lock, exclusive=False) or entry_kind(entry, shard.source.model) != "shards":
        raise CpuModelCacheBypassError("another process replaces the cached model")
    record = read_shard(path, shard)
    if record is None:
        return None
    remove_abandoned_stages(entry / SHARDS_NAME)
    descriptor = os.open(path / SHARD_DATA, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        # The mapping must be of the file that the check saw.
        if file_record(os.fstat(descriptor)) != record:
            raise CpuModelCacheBypassError("the cached shard changed")
        # A private mapping: a process that writes into its view cannot change the shard.
        return mmap.mmap(descriptor, shard.size_bytes, access=mmap.ACCESS_COPY)
    finally:
        os.close(descriptor)


def release_mapping(mapping: mmap.mmap) -> None:
    """Unmap ``mapping`` unless views of it remain, as in a traceback; the last view then unmaps it. The file is never
    truncated, so such a view stays valid after a replacement unlinks it."""
    with suppress(BufferError):
        mapping.close()


@contextmanager
def cpu_cached_model_shard(shard: RankShard, *, backend: str) -> Iterator[mmap.mmap | None]:
    """Yield a private mapping of the published shard of ``shard.key``, or None on a miss or a bypass.

    The entry's lock stays shared until the block ends, so no process replaces the shard while the block reads it.
    With the cache off, yield None and change nothing. An exception of the block passes through unchanged. A bypass
    logs ``backend`` but no path; a miss logs nothing, and the caller logs a hit once it has used the shard.
    """
    if not cpu_model_cache_enabled():
        yield None
        return
    with ExitStack() as held:
        mapping: mmap.mmap | None = None
        try:
            mapping = open_shard(shard, held)
        except BYPASS_ERRORS as error:
            log_bypass(backend, error)
        if mapping is None:
            held.close()
        else:
            held.callback(release_mapping, mapping)
        yield mapping


def discard_stage(path: Path) -> None:
    """Remove the stage ``path`` under the quota lock, while its descriptor still holds the stage's lock, so that no
    rank that counts the stages sees it go. When the quota lock stays busy or the removal fails, the stage stays; once
    its descriptor closes, nobody holds its lock, and the next booking removes it (``stage_is_stale``)."""
    with suppress(CpuModelCacheBypassError, OSError), shard_quota():
        remove_owned(path)


@contextmanager
def staged_cpu_model_shard(shard: RankShard, *, backend: str) -> Iterator[mmap.mmap | None]:
    """Yield a shared writable mapping of a new shard file of ``shard``, or None when the cache cannot take it.

    The block writes the shard's bytes. When the block ends normally, publish the shard (``publish_stage``); when it
    raises, discard the file and let the exception pass through unchanged. The entry's lock stays shared from the
    stage to the publication, so no process replaces the entry meanwhile. With the cache off, yield None and change
    nothing. A fill and a bypass log ``backend`` but no path.
    """
    if not cpu_model_cache_enabled():
        yield None
        return
    with ExitStack() as held:
        started = time.monotonic()
        stage: ShardStage | None = None
        try:
            stage = open_stage(shard, held)
        except BYPASS_ERRORS as error:
            log_bypass(backend, error)
        if stage is None:
            held.close()
            yield None
            return
        try:
            yield stage.mapping
        except BaseException:
            release_mapping(stage.mapping)
            discard_stage(stage.path)
            raise
        try:
            publish_stage(stage, shard)
        except BYPASS_ERRORS as error:
            discard_stage(stage.path)
            log_bypass(backend, error)
        else:
            log_outcome(backend, "shard fill", shard.size_bytes, started)
