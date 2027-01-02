"""Files in a directory that another program, such as an agent in a container, can write at the same time.

An entry there can be a link, which this host would resolve in its own file system, or a pipe, which blocks its
reader. Each function decides on the file that it has opened, so an entry that changes in between does not get through.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import tempfile
from pathlib import Path, PurePosixPath

#: What ``open`` answers for a missing entry, a link and a socket.
NO_PLAIN_FILE = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENXIO, errno.EOPNOTSUPP})


def open_plain(path: str | Path, dir_fd: int | None = None) -> int | None:
    """A descriptor to read the regular file ``path``, relative to the directory ``dir_fd``. None for a missing entry
    and for any other kind of entry. Only the last part of ``path`` is checked for a link."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno in NO_PLAIN_FILE:
            return None
        # A directory without permissions is no regular file either. Only an unreadable regular file is an error.
        if exc.errno == errno.EACCES and not stat.S_ISREG(os.stat(path, dir_fd=dir_fd, follow_symlinks=False).st_mode):
            return None
        raise
    if stat.S_ISREG(os.fstat(descriptor).st_mode):
        return descriptor
    os.close(descriptor)
    return None


def read_plain_text(path: Path, *, errors: str = "strict") -> str | None:
    """The UTF-8 text of the regular file ``path``, or None when it is missing or is no regular file."""
    descriptor = open_plain(path)
    if descriptor is None:
        return None
    with os.fdopen(descriptor, encoding="utf-8", errors=errors) as file:
        return file.read()


def read_plain_bytes_below(directory: Path, relative: str) -> bytes | None:
    """The bytes of the regular file at ``relative`` below ``directory``, or None when it is missing or is no regular
    file. A link at any part of ``relative`` is not followed, also one that takes the place of a directory meanwhile."""
    *parents, name = PurePosixPath(relative).parts
    parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parents:
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
            except OSError as exc:
                if exc.errno in NO_PLAIN_FILE:
                    return None
                raise
            os.close(parent)
            parent = child
        descriptor = open_plain(name, parent)
    finally:
        os.close(parent)
    if descriptor is None:
        return None
    with os.fdopen(descriptor, "rb") as file:
        return file.read()


def write_new_text(path: Path, text: str) -> None:
    """Write ``text`` to a new file ``path``, in place of the entry that has this name."""
    path.unlink(missing_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(text)


def write_new_text_below(root: Path, relative: PurePosixPath, text: str) -> None:
    """Write ``text`` to a new file ``relative`` below the directory ``root``, in place of the entry that has this name.

    Make its directories when they are missing. ``OSError`` when one of them is a link or is no directory, so the file
    is below ``root`` whatever another program puts there.
    """
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    directory = os.open(root, directory_flags)
    try:
        for part in relative.parent.parts:
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, dir_fd=directory)
            child = os.open(part, directory_flags | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        with contextlib.suppress(FileNotFoundError):
            os.unlink(relative.name, dir_fd=directory)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        with os.fdopen(os.open(relative.name, flags, 0o666, dir_fd=directory), "w", encoding="utf-8") as file:
            file.write(text)
    finally:
        os.close(directory)


def raise_unless_gone(error: OSError) -> None:
    """Raise the ``error`` of a directory that could not be listed, such as a full descriptor table. One that another
    program took away, replaced or closed meanwhile is no directory to copy."""
    if error.errno not in NO_PLAIN_FILE and error.errno != errno.EACCES:
        raise error


def copy_plain_tree(source: Path, target: Path) -> None:
    """Copy the directories and the regular files below ``source`` to the new directory ``target``, with their times.
    Leave out every other entry. A ``source`` that is missing, is a link or is no directory gives no ``target``."""
    if source.is_symlink() or not source.is_dir():
        return
    directories: list[tuple[Path, os.stat_result]] = []
    for directory, _, names, dir_fd in os.fwalk(source, onerror=raise_unless_gone, follow_symlinks=False):
        copied = target / Path(directory).relative_to(source)
        copied.mkdir(parents=True)
        directories.append((copied, os.fstat(dir_fd)))
        for name in names:
            descriptor = open_plain(name, dir_fd)
            if descriptor is None:
                continue
            with os.fdopen(descriptor, "rb") as file, (copied / name).open("xb") as copy:
                shutil.copyfileobj(file, copy)
                times = os.fstat(file.fileno())
            os.utime(copied / name, ns=(times.st_atime_ns, times.st_mtime_ns))
    for copied, times in directories:
        os.utime(copied, ns=(times.st_atime_ns, times.st_mtime_ns))


def unlock_entries(directory: Path) -> None:
    """Give the owner of ``directory`` access to it, to each directory below it, and to read each regular file there.
    A link is not followed. An unreadable file with another hard link outside ``directory`` keeps its rights, and its
    name below ``directory`` goes away."""
    directory.chmod(0o700)
    closed: dict[tuple[int, int], list[Path]] = {}
    for parent, directories, files in os.walk(directory):
        for name in directories:
            child = Path(parent) / name
            if not child.is_symlink():
                child.chmod(0o700)
        for name in files:
            child = Path(parent) / name
            status = child.lstat()
            if stat.S_ISREG(status.st_mode) and not status.st_mode & stat.S_IRUSR:
                closed.setdefault((status.st_dev, status.st_ino), []).append(child)
    for names in closed.values():
        status = names[0].lstat()
        if status.st_nlink == len(names):
            names[0].chmod(stat.S_IMODE(status.st_mode) | stat.S_IRUSR)
            continue
        for name in names:
            name.unlink()


def keep_plain_files(directory: Path) -> None:
    """Replace ``directory`` by a copy that holds only its directories and regular files (``copy_plain_tree``), once
    the program that wrote there has ended. What this host then reads or writes below ``directory`` stays there.

    The copy also parts a hard link from the file that it shares. A ``directory`` that is missing, is a link or is no
    directory becomes an empty one. Each directory gets the access rights of a new one."""
    with tempfile.TemporaryDirectory(prefix=".plain-", dir=directory.parent) as temporary:
        copied = Path(temporary) / "copied"
        if directory.is_dir() and not directory.is_symlink():
            unlock_entries(directory)
        copy_plain_tree(directory, copied)
        copied.mkdir(exist_ok=True)
        if not os.path.lexists(directory):
            copied.rename(directory)
            return
        # No automatic cleanup holds the only copy of the files, so a failure never loses them.
        backup = Path(tempfile.mkdtemp(prefix=".replaced-", dir=directory.parent))
        replaced = backup / "replaced"
        directory.rename(replaced)
        try:
            copied.rename(directory)
        except OSError:
            replaced.rename(directory)
            backup.rmdir()
            raise
        shutil.rmtree(backup)


__all__ = [
    "copy_plain_tree",
    "keep_plain_files",
    "open_plain",
    "read_plain_bytes_below",
    "read_plain_text",
    "write_new_text",
]
