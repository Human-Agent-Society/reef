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
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath
from uuid import uuid4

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


def copy_plain_tree(
    source: Path,
    target: Path,
    *,
    keep_links: bool = False,
    enters: Callable[[tuple[str, ...]], bool] | None = None,
) -> None:
    """Copy the directories and the regular files below ``source`` to the new directory ``target``, with their times,
    and with ``keep_links`` the links as links.

    Leave out every other entry, each one more than ``MAX_TREE_DEPTH`` directories down, and each one whose path is too
    long for this host. A ``source`` that is missing, is a link or is no directory gives no ``target``. ``OSError`` for
    a ``target`` that exists, a file that cannot be read, and a copy that cannot be written.

    ``enters`` says for the path of a directory below ``source``, as its parts, whether to copy it; by default all."""
    if source.is_symlink() or not source.is_dir():
        return
    directories: list[tuple[Path, os.stat_result]] = []
    for directory, below, names, dir_fd in os.fwalk(source, onerror=raise_unless_gone, follow_symlinks=False):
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
        if enters is not None:
            below[:] = [name for name in below if enters((*place.parts, name))]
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


def remove_any_tree(root: Path) -> None:
    """Remove the directory ``root``, whatever its permissions are and however deep it is.

    ``shutil.rmtree`` enters one directory within another, so a deep enough tree stops it. This moves each directory up
    to ``root`` before it enters it.
    """
    root.chmod(stat.S_IRWXU)
    waiting = [root]
    while waiting:
        directory = waiting.pop()
        with os.scandir(directory) as entries:
            for entry in list(entries):
                if entry.is_dir(follow_symlinks=False):
                    # The move of a directory also writes its entry for the one above.
                    os.chmod(entry.path, stat.S_IRWXU)
                    moved = root / f"reef-removed-{uuid4().hex}"
                    os.rename(entry.path, moved)
                    waiting.append(moved)
                else:
                    os.unlink(entry.path)
        if directory != root:
            directory.rmdir()
    root.rmdir()


def unlock_entries(directory: Path) -> None:
    """Give the owner of ``directory`` access to it, and to what ``copy_plain_tree`` copies of it: to enter each
    directory, and to read each regular file. A link is not followed. An unreadable file with another hard link outside
    ``directory`` keeps its rights, and its name below ``directory`` goes away."""
    directory.chmod(stat.S_IRWXU)
    closed: dict[tuple[int, int], list[Path]] = {}
    status: dict[tuple[int, int], os.stat_result] = {}
    for parent, below, names, dir_fd in os.fwalk(directory, onerror=raise_unless_gone, follow_symlinks=False):
        if len(Path(parent).relative_to(directory).parts) >= MAX_TREE_DEPTH:
            below.clear()
        for name in [*below, *names]:
            entry = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISDIR(entry.st_mode):
                os.chmod(name, stat.S_IRWXU, dir_fd=dir_fd)
            elif stat.S_ISREG(entry.st_mode) and not entry.st_mode & stat.S_IRUSR:
                file = (entry.st_dev, entry.st_ino)
                closed.setdefault(file, []).append(Path(parent) / name)
                status[file] = entry
    for file, paths in closed.items():
        for path in paths:
            with skip_long_path():
                if status[file].st_nlink == len(paths):
                    path.chmod(stat.S_IMODE(status[file].st_mode) | stat.S_IRUSR)
                else:
                    path.unlink()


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
        remove_any_tree(backup)


__all__ = [
    "copy_plain_tree",
    "keep_plain_files",
    "open_plain",
    "read_plain_bytes_below",
    "read_plain_text",
    "remove_any_tree",
    "write_new_text",
]
