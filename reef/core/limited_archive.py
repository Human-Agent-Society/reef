"""A tar.gz file that a client made, read with limits on what it can take of the machine."""

from __future__ import annotations

import gzip
import io
import sys
import tarfile
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain
from typing import BinaryIO, cast

from reef.protocol.base import ReefError

#: The most header bytes of one member: its own, and the extended ones that hold a long name.
MAX_MEMBER_HEADER_BYTES = 64 * 1024
#: The most records of an archive's global headers, which ``tarfile`` copies to each member. ``git archive`` writes one.
MAX_GLOBAL_RECORDS = 16
#: The most characters of a member's name, as ``PATH_MAX`` on Linux.
MAX_NAME_CHARS = 4096
#: The most memory that names and sparse maps take, as an average of the members that an archive may have.
MAX_KEPT_BYTES_PER_MEMBER = 512
#: What CPython takes for one region of a sparse file: a tuple of two integers below 2**60 in a list.
SPARSE_REGION_BYTES = 128


class ArchiveLimitError(ReefError, ValueError):
    """An archive holds more than its reader takes."""


class LimitedGzipFile(gzip.GzipFile):
    """The unpacked stream of the gzip file ``packed``, of which no byte after the first ``max_bytes`` is read.

    ``read`` and ``seek`` are those of ``GzipFile`` for an end within ``max_bytes``, and raise ``ArchiveLimitError``
    before they unpack anything for a later end. A read names its number of bytes. ``header_bytes`` is how many bytes
    the next reads may take together, or None for no limit: ``tarfile`` reads a header into memory with the size that
    the archive states.
    """

    def __init__(self, packed: BinaryIO, max_bytes: int) -> None:
        super().__init__(fileobj=packed, mode="rb")
        self.max_bytes = max_bytes
        self.header_bytes: int | None = None

    def check_end(self, end: int) -> None:
        if end > self.max_bytes:
            raise ArchiveLimitError(f"the archive unpacks to more than {self.max_bytes} bytes")

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            raise io.UnsupportedOperation("a limited stream is read by a number of bytes")
        self.check_end(self.tell() + size)
        if self.header_bytes is not None:
            if size > self.header_bytes:
                raise ArchiveLimitError(
                    f"a member of the archive has more than {MAX_MEMBER_HEADER_BYTES} bytes of headers"
                )
            self.header_bytes -= size
        return super().read(size)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = super().seek(0, io.SEEK_CUR) if whence == io.SEEK_CUR else 0
        self.check_end(start + offset)
        return super().seek(offset, whence)


@contextmanager
def open_limited_tar(
    packed: BinaryIO, *, max_bytes: int, max_members: int
) -> Iterator[tuple[tarfile.TarFile, list[tarfile.TarInfo]]]:
    """The tar of the gzip file ``packed``, and its members. Extract them before the end of the context.

    ``ArchiveLimitError`` for more than ``max_members``, for a tar or files of more than ``max_bytes``, and for headers
    over the limits of this module. Nothing behind the first thing over a limit is read.
    """
    with LimitedGzipFile(packed, max_bytes) as unpacked:
        unpacked.header_bytes = MAX_MEMBER_HEADER_BYTES
        with tarfile.open(fileobj=unpacked, mode="r:") as archive:
            members: list[tarfile.TarInfo] = []
            kept_bytes = file_bytes = 0
            for member in archive:
                if len(archive.pax_headers) > MAX_GLOBAL_RECORDS:
                    raise ArchiveLimitError(f"the archive has more than {MAX_GLOBAL_RECORDS} global header records")
                if len(members) == max_members:
                    raise ArchiveLimitError(f"the archive has more than {max_members} entries")
                if len(member.name) > MAX_NAME_CHARS or len(member.linkname) > MAX_NAME_CHARS:
                    raise ArchiveLimitError(f"a name in the archive has more than {MAX_NAME_CHARS} characters")
                # An extended header can hold any integer: a negative one, or one of thousands of digits.
                # The type stubs call ``sparse`` bytes; it is a list of offsets and sizes.
                regions = cast(list[tuple[int, int]], member.sparse or [])
                numbers = (member.size, *chain.from_iterable(regions))
                if min(numbers) < 0:
                    raise ArchiveLimitError("the archive has a negative size")
                unpacked.check_end(max(numbers))
                # A sparse file takes less of the stream than of the disk.
                file_bytes += member.size if member.isfile() else 0
                unpacked.check_end(file_bytes)
                # tarfile keeps each member until the end, so keep its names and its data without its other headers.
                member.pax_headers, member.uname, member.gname, member.uid, member.gid = {}, "", "", 0, 0
                kept_bytes += sys.getsizeof(member.name) + sys.getsizeof(member.linkname)
                kept_bytes += len(regions) * SPARSE_REGION_BYTES
                if kept_bytes > max_members * MAX_KEPT_BYTES_PER_MEMBER:
                    raise ArchiveLimitError("the names and sparse maps of the archive take too much memory")
                members.append(member)
                unpacked.header_bytes = MAX_MEMBER_HEADER_BYTES
            unpacked.header_bytes = None
            yield archive, members
