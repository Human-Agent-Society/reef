"""Store, link and reclaim Git LFS objects without moving refs or creating commits.

Local writers retain a shared lock until their ref updates finish. A checkout locks only
the choice of file mode and the link operation. The object directory can belong to a
local bare repository or to a clone of a remote repository.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from reef.artifact.artifact import ArtifactPublicationError
from reef.artifact.composite import link_or_copy
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs_local import exclusive_file_lock
from reef.storage import durable_files

#: The file name patterns that Git LFS stores, and the ``.gitattributes`` text that names them.
LFS_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt")
LFS_ATTRIBUTES = "".join(f"{pattern} filter=lfs diff=lfs merge=lfs -text\n" for pattern in LFS_PATTERNS)
#: The text of an LFS pointer, as the LFS clean filter writes it for a file that is not empty.
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n"
LFS_POINTER_PATTERN = re.compile(
    rb"version https://git-lfs\.github\.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n"
)
#: A canonical pointer must have at least one digit in its size.
MIN_POINTER_BYTES = len(LFS_POINTER.format(oid="0" * 64, size=0))
#: No LFS pointer is longer: the size of an object has at most 20 digits.
MAX_POINTER_BYTES = len(LFS_POINTER.format(oid="0" * 64, size="9" * 20))
#: Most files that one ``link_lfs_objects`` hashes at the same time.
HASH_THREAD_COUNT = 8
#: Chunk size used when copying and hashing non-sole-name LFS files in one pass (1 MiB).
LFS_COPY_CHUNK_BYTES = 1 << 20
#: The lock file of a local repository's LFS objects (``LocalLFSObjects``).
OBJECTS_LOCK_FILE = "reef-objects.lock"
#: The directory beside the LFS objects of one host that holds each object until all its bytes are written.
UNFINISHED_OBJECTS_DIRECTORY = ".tmp"
#: The write log of a local repository: each write that makes a ref reference LFS objects adds one byte.
OBJECTS_WRITES_FILE = "reef-objects.writes"
#: The lock file of a local repository that its checkouts hold while they link LFS objects (``ObjectLinking``).
LINKS_LOCK_FILE = "reef-links.lock"


@dataclass(frozen=True)
class LocalLFSObjects:
    """The LFS objects of a local repository, with the lock and the write log that make their removal safe.

    Values: ``repository`` is the directory of a local bare repository (``local_directory``). Its objects are the
    files ``lfs/objects/<aa>/<bb>/<oid>``. The lock file ``OBJECTS_LOCK_FILE`` and the write log
    ``OBJECTS_WRITES_FILE`` are beside them. The write log holds one byte for each write that started, so its size
    is the count of started writes; it grows by one byte for each write and is never cut.
    Purpose: every write that makes a ref reference LFS objects runs inside ``writing``, and ``reclaim`` removes
    the objects that no ref references.

    The lock is ``fcntl.flock``. It excludes threads of one process and processes of one host on any local
    filesystem, and processes of several hosts on a Linux NFS mount (such as Amazon EFS), where Linux emulates
    ``flock`` with NFS byte-range locks. On another shared filesystem (SMB, a FUSE mount of object storage) it does
    not reach other hosts, so a local repository must not be shared between hosts there. ``fcntl.lockf`` would
    reach NFS too, but it does not exclude threads of one process.
    """

    repository: Path

    @contextmanager
    def writing(self) -> Iterator[None]:
        """Hold the lock shared and add one byte to the write log, for a write that makes a ref reference LFS
        objects: it stores them or finds them stored, or commits trees that another ref holds, and then pushes."""
        # Reef imports on platforms without fcntl; a local repository needs it.
        import fcntl

        with open(self.repository / OBJECTS_LOCK_FILE, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            with open(self.repository / OBJECTS_WRITES_FILE, "ab") as writes:
                writes.write(b".")
            yield

    @contextmanager
    def exclusive(self) -> Iterator[bool]:
        """Hold the lock exclusive and yield True when no write holds it now; else yield False at once."""
        import fcntl

        with open(self.repository / OBJECTS_LOCK_FILE, "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True

    def write_count(self) -> int:
        """The count of writes that started (``writing``): the size of the write log."""
        writes = self.repository / OBJECTS_WRITES_FILE
        return writes.stat().st_size if writes.exists() else 0

    def reclaim(self, git: GitClient) -> tuple[str, ...] | None:
        """Remove each LFS object that no ref references, and return their IDs, sorted; None when the pass
        removed nothing because a write ran.

        A ref references the objects whose pointers are in the commits that it reaches (``git lfs ls-files
        --all``): every snapshot, binding, archived scenario and stored content. The scan runs without the lock, so
        a write never waits for it. The pass works in three steps:

        1. With the lock exclusive, taken at once, it reads the write count. No write is in progress then.
        2. Without the lock, it scans the refs and lists the objects that none references.
        3. With the lock exclusive, taken at once, it removes the listed objects, but only when the write count
           has not changed. Then no write started during the scan, so no ref moved to a listed object.

        When a write holds the lock in step 1 or 3, or a write started during the scan, the pass removes nothing
        and returns None; the next pass removes what this one left. A write that starts after step 3 waits only
        for the removal of the listed files. A file that links a removed object, such as a materialized file,
        keeps its bytes until it is removed too. Step 3 also removes the files that an interrupted write left in the
        directory of its unfinished objects (``link_lfs_objects``).
        """
        with self.exclusive() as idle:
            if not idle:
                return None
            started = self.write_count()
        listed = git.run(("git", "lfs", "ls-files", "--all", "--long"), cwd=self.repository)
        referenced = {line.split(" ", 1)[0] for line in listed.splitlines() if line}
        objects = self.repository / "lfs" / "objects"
        unreferenced = [stored for stored in objects.glob("??/??/*") if stored.name not in referenced]
        with self.exclusive() as idle:
            if not idle or self.write_count() != started:
                return None
            for stored in (*unreferenced, *(objects / UNFINISHED_OBJECTS_DIRECTORY).glob("*")):
                stored.unlink(missing_ok=True)
        return tuple(sorted(stored.name for stored in unreferenced))


@dataclass(frozen=True)
class ObjectLinking:
    """The lock that a checkout holds while it changes the mode of an LFS object and links it (``link_lfs_object``).

    Values: ``thread_lock`` is the one lock of the directory of LFS objects in this process (``LINK_LOCKS``).
    ``lock_file`` is the ``LINKS_LOCK_FILE`` of a local repository, or None for the objects of a clone, which only
    the checkouts of this process link. ``held`` holds ``thread_lock`` and, when there is one, ``lock_file``
    exclusive (``fcntl.flock``, which reaches the same processes as the lock of ``LocalLFSObjects``). A value can be
    held again after it was released.
    Purpose: ``GitWorkspace.check_out`` gives one to ``link_lfs_object``. All the links of an object have one mode,
    so two checkouts that read the links and the mode of one object, and then change the mode or link it, at the
    same time, could give each other's path the wrong mode.
    """

    thread_lock: Lock
    lock_file: Path | None

    @contextmanager
    def held(self) -> Iterator[None]:
        """Hold the lock until the block ends."""
        with self.thread_lock:
            if self.lock_file is None:
                yield
                return
            with exclusive_file_lock(self.lock_file):
                yield


def link_lfs_objects(
    root: Path, paths: Sequence[str], lfs_objects: Path, *, durable: bool
) -> list[tuple[str, int, int]]:
    """Ingest each file of ``paths`` under ``root`` into ``lfs_objects``; return the object ID, the byte count
    and the file mode of each.

    Sole-name regular files on the same filesystem become objects by hard link (``link_or_copy``) after
    parallel SHA-256 hashing. Shared-inode or cross-device files are stream-copied and hashed in one pass into
    a fresh temp file under ``UNFINISHED_OBJECTS_DIRECTORY`` there, so such caller files are never aliased or
    made read-only. An object of another size than its file is damaged, and is replaced. An empty file has no
    object and the ID "". Raise ``ArtifactPublicationError`` when a file cannot be read or stored.
    """
    if not paths:
        return []
    temp_dir = lfs_objects / UNFINISHED_OBJECTS_DIRECTORY

    def ingest(path: str) -> tuple[str, int, int]:
        source_path = root / path
        status = source_path.stat()
        if status.st_size == 0:
            return "", 0, status.st_mode
        written = temp_dir / f"{uuid.uuid4().hex}.tmp"
        try:
            if sole_name(source_path, device):
                with source_path.open("rb") as stream:
                    object_id = hashlib.file_digest(stream, "sha256").hexdigest()
                link_or_copy(str(source_path), str(written))
            else:
                digest = hashlib.sha256()
                with source_path.open("rb") as src, written.open("wb") as dst:
                    while chunk := src.read(LFS_COPY_CHUNK_BYTES):
                        digest.update(chunk)
                        dst.write(chunk)
                object_id = digest.hexdigest()
            stored = lfs_object_path(lfs_objects, object_id)
            if not stored.exists() or stored.stat().st_size != status.st_size:
                if durable:
                    durable_files.mkdir_durable(stored.parent.resolve())
                else:
                    stored.parent.mkdir(parents=True, exist_ok=True)
                written.chmod(0o555 if status.st_mode & stat.S_IXUSR else 0o444)
                if durable:
                    durable_files.fsync_file(written)
                os.replace(written, stored)
            if durable:
                durable_files.fsync_file(stored)
                durable_files.fsync_dir(stored.parent)
        finally:
            written.unlink(missing_ok=True)
        return object_id, status.st_size, status.st_mode

    try:
        if durable:
            durable_files.mkdir_durable(temp_dir.resolve())
        else:
            temp_dir.mkdir(parents=True, exist_ok=True)
        device = temp_dir.stat().st_dev
        # The largest first: one that starts last keeps the others waiting for its one thread.
        ordered = sorted(paths, key=lambda path: (root / path).stat().st_size, reverse=True)
        with ThreadPoolExecutor(min(HASH_THREAD_COUNT, len(paths))) as pool:
            stored = dict(zip(ordered, pool.map(ingest, ordered), strict=True))
        return [stored[path] for path in paths]
    except OSError as exc:
        raise ArtifactPublicationError(f"failed to store the LFS objects of {root}: {exc}") from exc


def lfs_object_path(objects: Path, object_id: str) -> Path:
    """The file of the LFS object ``object_id`` in the object directory ``objects``."""
    return objects / object_id[:2] / object_id[2:4] / object_id


def read_lfs_pointer(path: Path, size: int) -> tuple[str, int] | None:
    """The object ID and the byte count that the LFS pointer in the regular file ``path`` names; None for a file that
    is no pointer."""
    if not MIN_POINTER_BYTES <= size <= MAX_POINTER_BYTES:
        return None
    pointer = LFS_POINTER_PATTERN.fullmatch(path.read_bytes())
    return None if pointer is None else (pointer[1].decode(), int(pointer[2]))


def link_lfs_object(objects: Path, path: Path, object_id: str, byte_count: int, linking: ObjectLinking | None) -> bool:
    """Replace ``path`` by a read-only link to its LFS object in ``objects``, or by a copy across file systems; return
    whether ``objects`` holds the object with ``byte_count`` bytes. Another process can remove the object meanwhile.

    ``path`` keeps the execute permission that its commit gives it, so a publication of the checkout keeps the file
    modes of the commit. All the links of an object have one file mode. An object with no other link takes the mode
    of ``path``. When the object has other links with the other mode, ``path`` becomes a read-only copy. ``linking``
    is held from the read of the links to the link, for objects that other checkouts link too; None for objects that
    only this caller links. A copy of the bytes runs after the lock is released."""
    stored = lfs_object_path(objects, object_id)
    linked = path.with_name(f".{uuid.uuid4().hex}")
    try:
        mode = 0o555 if path.stat().st_mode & stat.S_IXUSR else 0o444
        with nullcontext() if linking is None else linking.held():
            status = stored.stat()
            if status.st_size != byte_count:
                return False
            if stat.S_IMODE(status.st_mode) != mode and status.st_nlink > 1:
                copied = True
            else:
                stored.chmod(mode)
                try:
                    os.link(stored, linked)
                except FileNotFoundError:
                    return False
                except OSError:
                    # Another file system, or a file system without hard links.
                    copied = True
                else:
                    copied = False
        if copied:
            shutil.copyfile(stored, linked)
            linked.chmod(mode)
    except FileNotFoundError:
        return False
    linked.replace(path)
    return True


def sole_name(path: Path, device: int) -> bool:
    """Whether ``path`` is a regular file, not a symbolic link, on the filesystem ``device`` with no other name."""
    status = path.lstat()
    return stat.S_ISREG(status.st_mode) and status.st_dev == device and status.st_nlink == 1
