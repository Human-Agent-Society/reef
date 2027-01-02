"""Unpack a gzipped tar that a sandbox wrote, within limits.

The process that wrote the archive can be hostile, so each value in it is checked before it is used:
:func:`unpack_untrusted` bounds the bytes, the members, their names and their headers, and stops at the first one over a
limit. It writes only inside the copy. While it writes the files, the copy holds no link, so no member can go through
one; the links come last, and only those that lead to something in the copy stay.
"""

from __future__ import annotations

import errno
import gzip
import logging
import os
import stat
import tarfile
import tempfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, override

from reef.core.errors import InternalError

logger = logging.getLogger(__name__)

#: The most bytes of the headers of one member: its own, and the extended ones that hold a long name.
MAX_HEADER_BYTES = 64 * 1024
#: The most characters of a member's name or of a link's target, as ``PATH_MAX`` on Linux.
MAX_NAME_CHARS = 4096
#: The most directories in a member's name.
MAX_DEPTH = 128
#: The most path components that Reef follows to find where a link leads.
MAX_LINK_STEPS = 1024
#: The errors of a host that cannot store or read a file, whatever the file is.
HOST_FAULTS = frozenset(
    {
        errno.ENOSPC,
        errno.EDQUOT,
        errno.EIO,
        errno.EROFS,
        errno.EMFILE,
        errno.ENFILE,
        errno.ENOMEM,
        errno.EACCES,
        errno.EPERM,
    }
)


class UntrustedArchiveError(InternalError):
    """An archive is over a limit, or is not a tar that Reef unpacks; the message says which."""


class HeaderLimitedGzip(gzip.GzipFile):
    """A gzip file that refuses to read more than a budget while a tar header is read.

    Values: ``header_budget`` is the number of bytes (0 or more) that the present header can still read, or None while
    the data of a member is read.
    Purpose: ``tarfile`` reads the whole of a header into memory, with the size that the archive states.
    :class:`UntrustedArchive` sets the budget before each header.
    """

    header_budget: int | None = None

    @override
    def read(self, size: int | None = -1) -> bytes:
        if self.header_budget is not None:
            if size is None or not 0 <= size <= self.header_budget:
                raise UntrustedArchiveError(f"a member has more than {MAX_HEADER_BYTES} bytes of headers")
            self.header_budget -= size
        return super().read(size)


@dataclass(frozen=True)
class ArchivedLink:
    """One link of an archive, before it is made.

    Values: ``place`` holds the components of its path in the copy, at least one, none of them ``..``. ``target`` is
    the text that the archive states: any path for a symbolic link, a member's name for a hard link. ``symbolic``
    tells the two apart.
    Purpose: :class:`UntrustedArchive` collects them while it writes the files, then makes the ones that stay inside.
    """

    place: tuple[str, ...]
    target: str
    symbolic: bool


def path_parts(name: str) -> tuple[str, ...] | None:
    """The components of the member name ``name`` below the copy's root, or None when it leaves the root."""
    parts = tuple(part for part in name.split("/") if part not in ("", "."))
    return None if name.startswith("/") or ".." in parts else parts


def leads_inside(root: Path, parts: tuple[str, ...]) -> bool:
    """Whether the path ``parts`` below ``root`` exists, and no link on the way leaves ``root`` even for a moment.

    A path that leaves the root and returns to it names another place after the copy moves, so it is not inside.
    """
    pending = list(reversed(parts))
    place: list[str] = []
    for _ in range(MAX_LINK_STEPS):
        if not pending:
            return True
        name = pending.pop()
        if name in ("", "."):
            continue
        if name == "..":
            if not place:
                return False
            place.pop()
            continue
        place.append(name)
        current = root.joinpath(*place)
        try:
            if not stat.S_ISLNK(current.lstat().st_mode):
                continue
            target = os.readlink(current)
        except (OSError, ValueError):
            return False
        if target.startswith("/"):
            return False
        place.pop()
        pending.extend(reversed(target.split("/")))
    return False


class UntrustedArchive:
    """The members of one archive on their way into the new directory ``root``.

    Values: ``max_bytes`` bounds the sum of the sizes that the members state, and a hard link counts with the size of
    its file. ``max_files`` bounds the number of members, of each type. ``unpacked_bytes`` and ``members`` count both so
    far. ``links`` holds the links that are not made yet.
    Purpose: :func:`unpack_untrusted` makes one for each copy.
    """

    def __init__(self, root: Path, max_bytes: int, max_files: int) -> None:
        self.root = root
        self.max_bytes = max_bytes
        self.max_files = max_files
        self.unpacked_bytes = 0
        self.members = 0
        self.links: list[ArchivedLink] = []

    def add_bytes(self, count: int) -> None:
        self.unpacked_bytes += count
        if self.unpacked_bytes > self.max_bytes:
            raise UntrustedArchiveError(f"it holds more than {self.max_bytes} bytes")

    def unpack(self, source: HeaderLimitedGzip) -> None:
        source.header_budget = MAX_HEADER_BYTES
        with tarfile.open(fileobj=source, mode="r:") as archive:
            archive.extractall(self.root, members=self.files(archive, source), filter="data")
        self.make_links()

    def files(self, archive: tarfile.TarFile, source: HeaderLimitedGzip) -> Iterator[tarfile.TarInfo]:
        """Each file and directory of ``archive`` that goes into the copy, checked just before it is written."""
        while True:
            source.header_budget = MAX_HEADER_BYTES
            member = archive.next()
            source.header_budget = None
            if member is None:
                return
            self.members += 1
            if self.members > self.max_files:
                raise UntrustedArchiveError(f"it holds more than {self.max_files} files")
            # Such headers apply to each later member, so a member's own header would not bound them. A sparse member
            # states its data twice, and the two can differ. tar writes neither unless a flag asks for it.
            if archive.pax_headers or member.issparse():
                raise UntrustedArchiveError(f"the header type of {member.name[:200]!r} is not supported")
            if member.size < 0:
                raise UntrustedArchiveError(f"the size of {member.name[:200]!r} is negative")
            self.add_bytes(member.size)
            parts = path_parts(member.name)
            if len(member.name) > MAX_NAME_CHARS or len(member.linkname) > MAX_NAME_CHARS:
                raise UntrustedArchiveError(f"a name has more than {MAX_NAME_CHARS} characters")
            if parts is not None and len(parts) > MAX_DEPTH:
                raise UntrustedArchiveError(f"a name has more than {MAX_DEPTH} directories")
            # tarfile keeps each member until the end, so keep its names without the rest of its headers.
            member.pax_headers = {}
            if not parts:
                if parts is None:
                    logger.debug("left %s in the sandbox: it would land outside the copy", member.name)
                continue
            if not self.root.joinpath(*parts[:-1]).is_dir():
                raise UntrustedArchiveError(f"{member.name[:200]!r} comes before its directory")
            if member.issym() or member.islnk():
                self.links.append(ArchivedLink(parts, member.linkname, member.issym()))
            elif member.isreg() or member.isdir():
                yield member
            else:
                logger.debug("left %s in the sandbox: it is no file, directory or link", member.name)

    def make_links(self) -> None:
        """Make the hard links, then the symbolic links, and remove each symbolic link that does not lead to something
        in the copy."""
        for link in self.links:
            if not link.symbolic:
                self.make_hard_link(link)
        symbolic = [link for link in self.links if link.symbolic and self.make_symbolic_link(link)]
        for link in [link for link in symbolic if not leads_inside(self.root, link.place)]:
            logger.debug("left the link %s in the sandbox: it leads to nothing in the copy", "/".join(link.place))
            self.root.joinpath(*link.place).unlink()

    def make_hard_link(self, link: ArchivedLink) -> None:
        # No symbolic link exists yet, so both paths are inside the copy.
        target = path_parts(link.target)
        place = self.root.joinpath(*link.place)
        source = self.root.joinpath(*target or ())
        if os.path.lexists(place) or not source.is_file():
            logger.debug("left the link %s in the sandbox: it leads to no file in the copy", "/".join(link.place))
            return
        self.add_bytes(source.stat().st_size)
        os.link(source, place)

    def make_symbolic_link(self, link: ArchivedLink) -> bool:
        """Make ``link``, unless its place is taken or behind another link; whether it was made."""
        place = self.root
        for part in link.place[:-1]:
            place /= part
            if place.is_symlink():
                return False
        place /= link.place[-1]
        if not link.target or os.path.lexists(place):
            return False
        os.symlink(link.target, place)
        return True


def unpack_untrusted(source: BinaryIO, directory: Path, *, max_bytes: int, max_files: int) -> None:
    """Unpack the gzipped tar ``source`` into the new ``directory``, whose parent exists.

    Leave out each member that would land outside the copy, each link that does not lead to something in it, and each
    device and pipe. Raise :class:`UntrustedArchiveError`, and leave no ``directory``, when the members hold more than
    ``max_bytes`` or there are more than ``max_files``, and for an archive that is not a tar as ``tar -C <dir> .``
    writes it. ``source`` is read no further than the first member over a limit. An ``OSError`` of
    :data:`HOST_FAULTS` says nothing about the archive, so it stays one.
    """
    with tempfile.TemporaryDirectory(prefix="reef-copy-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "root"
        staged.mkdir()
        try:
            with HeaderLimitedGzip(fileobj=source, mode="rb") as unzipped:
                UntrustedArchive(staged, max_bytes, max_files).unpack(unzipped)
        except OSError as exc:
            if exc.errno in HOST_FAULTS:
                raise
            raise UntrustedArchiveError(f"it is no archive that Reef can unpack: {exc}") from exc
        except (tarfile.TarError, zlib.error, EOFError, ValueError, ArithmeticError, RecursionError) as exc:
            raise UntrustedArchiveError(f"it is no archive that Reef can unpack: {exc}") from exc
        staged.rename(directory)
