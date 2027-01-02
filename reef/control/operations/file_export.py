"""Local file publication and retry recovery for data exports.

The export ID in the archive identifies a completed transfer and its staging file. Accept a
retained target only when it is a complete archive. A staged file may be incomplete, so check
its header while holding the descriptor lock before reclaiming it.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import os
import stat
import sys
import tarfile
import uuid
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import IO
from urllib.parse import unquote

from reef.core.plain_files import open_plain
from reef.core.work.data import ExportResult
from reef.storage.durable_files import fsync_dir

#: Global PAX header storing the export work item's ID and creation sequence so retries recognize their own completed archive.
EXPORT_HEADER = "REEF.export"
#: ``os.link`` error codes indicating a filesystem cannot publish a hard link, so ``FileWriter`` falls back to
#: exclusive create + copy + fsync (without swallowing permission or space errors such as ``EACCES`` or ``ENOSPC``).
HARD_LINK_UNSUPPORTED = frozenset(
    {
        errno.EOPNOTSUPP,
        errno.ENOTSUP,
        errno.EPERM,
        errno.EXDEV,
        errno.EMLINK,
        errno.ENOSYS,
        errno.EINVAL,
    }
)
#: ``fcntl.flock`` error codes indicating advisory file locks are unavailable on this filesystem.
FLOCK_UNSUPPORTED = frozenset({errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS, errno.EINVAL, errno.ENOLCK})


def file_export_target(uri: str) -> Path:
    """Return the filesystem path named by a ``file://`` export URI."""
    return Path(unquote(uri.removeprefix("file://"), errors="surrogateescape"))


def existing_file_export(uri: str, export_id: str) -> ExportResult | None:
    """Return the retained ``ExportResult`` when ``uri`` already holds a complete archive for ``export_id``."""
    target = file_export_target(uri)
    if not target.is_absolute() or not target.parent.is_dir():
        return None
    result = sync_retained_export(target, export_id)
    if result is not None and not same_path(export_staging_path(target.parent, export_id), target):
        cleanup_deterministic_staging(target.parent, export_id)
    return result


def open_regular_file(path: Path) -> IO[bytes] | None:
    """Open ``path`` for reading only if it is a regular file (never following a final symlink)."""
    if os.name == "nt":
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        return path.open("rb")
    descriptor = open_plain(path)
    if descriptor is None:
        return None
    try:
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def count_non_empty_lines(stream: IO[bytes]) -> int:
    """Count non-empty LF/CRLF-delimited lines in ``stream`` using bounded memory."""
    count = 0
    in_content = False
    while chunk := stream.read(1024 * 1024):
        parts = chunk.split(b"\n")
        for part in parts[:-1]:
            if in_content or part.rstrip(b"\r"):
                count += 1
            in_content = False
        if parts[-1].rstrip(b"\r"):
            in_content = True
    if in_content:
        count += 1
    return count


def export_archive_info_from_stream(handle: IO[bytes]) -> tuple[str, int, int] | None:
    """Return ``(export_id, item_count, byte_size)`` for an open complete tar.gz regular-file stream, or None."""
    try:
        byte_size = os.fstat(handle.fileno()).st_size
        with gzip.GzipFile(fileobj=handle, mode="rb") as raw, tarfile.open(fileobj=raw, mode="r:") as tar:
            export_id = tar.pax_headers.get(EXPORT_HEADER)
            if not export_id:
                return None
            item_count: int | None = None
            # Stream through every member and drain the gzip trailer so truncated files never match.
            for member in tar:
                if member.name == "manifest.jsonl":
                    if not member.isfile() or item_count is not None:
                        return None
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        return None
                    with extracted:
                        item_count = count_non_empty_lines(extracted)
                elif member.isfile():
                    extracted = tar.extractfile(member)
                    if extracted is not None:
                        with extracted:
                            while extracted.read(1024 * 1024):
                                pass
            while raw.read(1024 * 1024):
                pass
    except (OSError, EOFError, zlib.error, tarfile.TarError):
        return None
    if item_count is None:
        return None
    return export_id, item_count, byte_size


def read_export_source[T](source: Path | int, read: Callable[[IO[bytes]], T | None]) -> T | None:
    """Read a regular file or the already locked staging descriptor, keeping the descriptor open."""
    if isinstance(source, int):
        try:
            os.lseek(source, 0, os.SEEK_SET)
            with os.fdopen(source, "rb", closefd=False) as stream:
                return read(stream)
        except OSError:
            return None
    try:
        handle = open_regular_file(source)
    except OSError:
        return None
    if handle is None:
        return None
    with handle:
        return read(handle)


def export_archive_info(source: Path | int) -> tuple[str, int, int] | None:
    """The export ID, item count and size of a complete archive with exactly one regular manifest."""
    return read_export_source(source, export_archive_info_from_stream)


def export_archive_header_id_from_stream(handle: IO[bytes]) -> str | None:
    """Return the non-empty ``REEF.export`` global PAX header from an open stream without draining its body."""
    try:
        with gzip.GzipFile(fileobj=handle, mode="rb") as raw, tarfile.open(fileobj=raw, mode="r:") as tar:
            export_id = tar.pax_headers.get(EXPORT_HEADER)
            return export_id or None
    except (OSError, EOFError, zlib.error, tarfile.TarError):
        return None


def export_archive_header_id(source: Path | int) -> str | None:
    """Read only the export ID. A stale staging file can have an incomplete body."""
    return read_export_source(source, export_archive_header_id_from_stream)


def export_staging_path(directory: Path, export_id: str) -> Path:
    """Return the deterministic 49-byte ASCII staging path for ``export_id`` inside ``directory``."""
    digest = hashlib.sha256(export_id.encode("utf-8")).hexdigest()[:32]
    return directory / f".reef-export-{digest}.tmp"


def same_path(candidate: Path, protected: Path) -> bool:
    """Whether ``candidate`` and ``protected`` resolve to the same path (including via symlinks)."""
    if os.path.normpath(candidate) == os.path.normpath(protected):
        return True
    try:
        return candidate.resolve(strict=False) == protected.resolve(strict=False)
    except (OSError, RuntimeError):
        return False


def same_or_aliased_path(candidate: Path, protected: Path) -> bool:
    """Whether ``candidate`` and ``protected`` name or alias the same file (via path, symlink, or hard link)."""
    if same_path(candidate, protected):
        return True
    try:
        return os.path.samefile(candidate, protected)
    except OSError:
        return False


def check_dir_syncable(path: Path) -> None:
    """Verify ``path`` can be opened with ``fsync_dir``'s flags before staging or publishing an archive."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_DIRECTORY)
    os.close(descriptor)


def unlink_if_same_file(path: Path, fd_stat: os.stat_result) -> None:
    """Unlink ``path`` only if it still names the same regular inode as ``fd_stat``."""
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISREG(path_stat.st_mode) and (path_stat.st_dev, path_stat.st_ino) == (fd_stat.st_dev, fd_stat.st_ino):
        path.unlink(missing_ok=True)


def create_staging_file(directory: Path) -> tuple[Path, int, bool]:
    """Create a uniquely named staging file in ``directory`` respecting process umask and directory default ACLs."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    if sys.platform == "win32":
        flags |= os.O_BINARY
    else:
        flags |= os.O_CLOEXEC
    for _ in range(16):
        candidate = directory / f".reef-export-{uuid.uuid4().hex}.tmp"
        try:
            return candidate, os.open(candidate, flags, 0o666), False
        except FileExistsError:
            continue
    raise FileExistsError(f"could not create a unique staging file in {directory}")


def open_staging_file(directory: Path, export_id: str | None) -> tuple[Path, int, bool]:
    """Open a staging file in ``directory``, reclaiming an abandoned deterministic file for ``export_id`` if owned.

    Returns ``(path, fd, locked_deterministic)``. On POSIX, when ``export_id`` is non-empty, creates the deterministic
    staging path exclusively or opens an existing regular file at that path, locks it with a non-blocking exclusive
    ``fcntl.flock``, and establishes ownership via its ``REEF.export`` PAX header before truncating or unlinking
    (never truncating an inode with ``st_nlink != 1``). Existing files whose ownership by ``export_id`` is not
    established are left untouched. Falls back to a unique UUID staging file when ``export_id`` is absent, on
    Windows, when ownership cannot be established, or when locking is contended or unsupported.
    """
    if not export_id or sys.platform == "win32":
        return create_staging_file(directory)
    import fcntl

    staging = export_staging_path(directory, export_id)
    create_flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    open_flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    for _ in range(16):
        created = False
        try:
            fd = os.open(staging, create_flags, 0o666)
            created = True
        except FileExistsError:
            try:
                fd = os.open(staging, open_flags)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENOTDIR, errno.ENXIO, errno.EACCES, errno.EPERM):
                    return create_staging_file(directory)
                raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENOTDIR, errno.ENXIO):
                return create_staging_file(directory)
            raise
        keep_open = False
        remove_created = created
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                remove_created = False
                return create_staging_file(directory)
            except OSError as exc:
                if exc.errno in FLOCK_UNSUPPORTED:
                    return create_staging_file(directory)
                raise
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                return create_staging_file(directory)
            try:
                path_stat = os.lstat(staging)
            except FileNotFoundError:
                remove_created = False
                continue
            if not stat.S_ISREG(path_stat.st_mode) or (path_stat.st_dev, path_stat.st_ino) != (
                fd_stat.st_dev,
                fd_stat.st_ino,
            ):
                remove_created = False
                continue
            if created:
                if fd_stat.st_nlink != 1:
                    remove_created = False
                    return create_staging_file(directory)
                os.lseek(fd, 0, os.SEEK_SET)
                keep_open = True
                remove_created = False
                return staging, fd, True
            if export_archive_header_id(fd) != export_id:
                return create_staging_file(directory)
            if fd_stat.st_nlink != 1:
                # Owned stale staging path is still hard-linked (for example to a published target); never truncate it.
                unlink_if_same_file(staging, fd_stat)
                continue
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            keep_open = True
            return staging, fd, True
        finally:
            if not keep_open:
                try:
                    if remove_created:
                        unlink_if_same_file(staging, os.fstat(fd))
                finally:
                    os.close(fd)
    return create_staging_file(directory)


def cleanup_deterministic_staging(directory: Path, export_id: str) -> None:
    """Remove an abandoned unlocked deterministic staging file only if its ``REEF.export`` matches ``export_id``."""
    if sys.platform == "win32":
        return
    import fcntl

    staging = export_staging_path(directory, export_id)
    try:
        fd = os.open(staging, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        if exc.errno in (
            errno.ENOENT,
            errno.ELOOP,
            errno.ENOTDIR,
            errno.EISDIR,
            errno.ENXIO,
            errno.EOPNOTSUPP,
            errno.EACCES,
            errno.EPERM,
        ):
            return
        raise
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        except OSError as exc:
            if exc.errno in FLOCK_UNSUPPORTED:
                return
            raise
        fd_stat = os.fstat(fd)
        if not stat.S_ISREG(fd_stat.st_mode):
            return
        if export_archive_header_id(fd) != export_id:
            return
        unlink_if_same_file(staging, fd_stat)
    finally:
        os.close(fd)


def copy_and_sync(source: IO[bytes], destination: IO[bytes]) -> None:
    while chunk := source.read(1024 * 1024):
        destination.write(chunk)
    destination.flush()
    os.fsync(destination.fileno())


def retained_export(staging_fd: int, target: Path) -> ExportResult | None:
    expected = export_archive_info(staging_fd)
    if expected is None:
        return None
    return sync_retained_export(target, expected[0])


def sync_retained_export(target: Path, export_id: str) -> ExportResult | None:
    """Confirm ownership and completeness before acknowledging a previous attempt's output."""
    existing = export_archive_info(target)
    if existing is None or existing[0] != export_id:
        return None
    sync_regular_file(target)
    fsync_dir(target.parent)
    return ExportResult(existing[1], existing[2])


def sync_regular_file(path: Path) -> None:
    """Fsync the regular file at ``path`` without following a final symlink or truncating it."""
    if sys.platform == "win32":
        if not stat.S_ISREG(path.lstat().st_mode):
            raise OSError(f"retained export target is not a regular file: {path}")
        descriptor = os.open(path, os.O_RDWR | os.O_BINARY)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise OSError(f"retained export target is not a regular file: {path}")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return
    descriptor = open_plain(path)
    if descriptor is None:
        raise OSError(f"retained export target is not a regular file: {path}")
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusive_copy(staging_fd: int, target: Path) -> ExportResult | None:
    """Publish ``staging_fd`` to ``target`` via exclusive create + copy + fsync when hard links are unsupported."""
    try:
        written = target.open("xb")
    except FileExistsError:
        retained = retained_export(staging_fd, target)
        if retained is not None:
            return retained
        raise
    try:
        with written:
            os.lseek(staging_fd, 0, os.SEEK_SET)
            with os.fdopen(staging_fd, "rb", closefd=False) as source:
                copy_and_sync(source, written)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    fsync_dir(target.parent)
    return None


def publish_file_export(uri: str, archive: Path) -> ExportResult | None:
    """Write ``archive`` to ``uri``; return the retained archive's metadata on an idempotent retry, else None."""
    target = file_export_target(uri)
    if not target.is_absolute() or not target.parent.is_dir():
        raise ValueError(f"{uri} does not name a file in an existing absolute directory")
    check_dir_syncable(target.parent)
    export_id = export_archive_header_id(archive)
    allow_deterministic = False
    if export_id:
        staging_candidate = export_staging_path(target.parent, export_id)
        allow_deterministic = not same_or_aliased_path(staging_candidate, archive) and not same_path(
            staging_candidate, target
        )
    temporary: Path | None = None
    staging_fd: int | None = None
    locked_deterministic = False
    try:
        with archive.open("rb") as source:
            temporary, staging_fd, locked_deterministic = open_staging_file(
                target.parent, export_id if allow_deterministic else None
            )
            with os.fdopen(staging_fd, "wb", closefd=False) as written:
                copy_and_sync(source, written)
        result: ExportResult | None = None
        try:
            os.link(temporary, target)
        except FileExistsError:
            result = retained_export(staging_fd, target)
            if result is None:
                raise
        except OSError as exc:
            if exc.errno not in HARD_LINK_UNSUPPORTED:
                raise
            result = publish_exclusive_copy(staging_fd, target)
        else:
            fsync_dir(target.parent)
        if export_id and allow_deterministic and not locked_deterministic:
            cleanup_deterministic_staging(target.parent, export_id)
        return result
    finally:
        if staging_fd is not None:
            try:
                if temporary is not None:
                    unlink_if_same_file(temporary, os.fstat(staging_fd))
            finally:
                os.close(staging_fd)
