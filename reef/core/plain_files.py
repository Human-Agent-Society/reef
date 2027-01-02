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
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

#: The most directories between the top of a copied tree and a file in it.
MAX_TREE_DEPTH = 100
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


def copy_plain_tree(source: Path, target: Path, *, keep_links: bool = False) -> None:
    """Copy the directories and the regular files below ``source`` to the new directory ``target``, with their times,
    and with ``keep_links`` the links as links.

    Leave out every other entry, each one more than ``MAX_TREE_DEPTH`` directories down, and each one whose path is too
    long for this host. A ``source`` that is missing, is a link or is no directory gives no ``target``. ``OSError`` for
    a ``target`` that exists, a file that cannot be read, and a copy that cannot be written."""
    if source.is_symlink() or not source.is_dir():
        return
    directories: list[tuple[Path, os.stat_result]] = []
    for directory, below, names, dir_fd in os.fwalk(source, follow_symlinks=False):
        place = Path(directory).relative_to(source)
        copied = target / place
        with skip_long_path():
            copied.mkdir(parents=True)
            directories.append((copied, os.fstat(dir_fd)))
            for name in [*below, *names] if keep_links else names:
                with skip_long_path():
                    copy_plain_entry(name, dir_fd, copied / name, keep_links)
        # The walk holds a descriptor for each directory above, and another program chose how many there are.
        if len(place.parts) >= MAX_TREE_DEPTH:
            below.clear()
    for copied, times in directories:
        os.utime(copied, ns=(times.st_atime_ns, times.st_mtime_ns))


def copy_plain_entry(name: str, dir_fd: int, copied: Path, keep_links: bool) -> None:
    """Copy the regular file ``name`` of the directory ``dir_fd``, or with ``keep_links`` the link. Leave out any
    other entry."""
    if keep_links:
        try:
            link = os.readlink(name, dir_fd=dir_fd)
        except OSError:
            pass  # no link
        else:
            os.symlink(link, copied)
            return
    descriptor = open_plain(name, dir_fd)
    if descriptor is None:
        return
    with os.fdopen(descriptor, "rb") as file, copied.open("xb") as copy:
        shutil.copyfileobj(file, copy)
        times = os.fstat(file.fileno())
    os.utime(copied, ns=(times.st_atime_ns, times.st_mtime_ns))


@contextlib.contextmanager
def skip_long_path() -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise


__all__ = ["copy_plain_tree", "open_plain", "read_plain_text", "write_new_text"]
