"""The unpacked stream of a gzip file that someone else made, with a limit on what it can take of the machine."""

from __future__ import annotations

import gzip
import io
from typing import BinaryIO


class UnpackedSizeError(ValueError):
    """An archive unpacks to more bytes than its reader takes."""


class LimitedGzipFile(gzip.GzipFile):
    """The unpacked stream of a gzip file, of which no byte after the first ``max_bytes`` is read.

    Values: ``packed`` is the gzip file, which the caller closes. ``read`` and ``seek`` are those of ``GzipFile`` for
    an end within ``max_bytes``, and raise ``UnpackedSizeError`` before they unpack anything for a later end. A read
    names its number of bytes. Until ``end_headers``, the reads take at most ``max_header_bytes`` together.

    Purpose: ``tarfile`` reads an archive's headers into memory and seeks past its files, and a header says its own
    size. A small gzip file can unpack to far more than its size. Call ``end_headers`` when the members are listed.
    """

    def __init__(self, packed: BinaryIO, max_bytes: int, max_header_bytes: int) -> None:
        super().__init__(fileobj=packed, mode="rb")
        self.max_bytes = max_bytes
        self.max_header_bytes = max_header_bytes
        self.header_bytes = 0
        self.in_headers = True

    def end_headers(self) -> None:
        self.in_headers = False

    def check_end(self, end: int) -> None:
        if end > self.max_bytes:
            raise UnpackedSizeError(f"the archive unpacks to more than {self.max_bytes} bytes")

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            raise io.UnsupportedOperation("a limited stream is read by a number of bytes")
        self.check_end(self.tell() + size)
        if self.in_headers:
            self.header_bytes += size
            if self.header_bytes > self.max_header_bytes:
                raise UnpackedSizeError(f"the headers of the archive take more than {self.max_header_bytes} bytes")
        return super().read(size)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = super().seek(0, io.SEEK_CUR) if whence == io.SEEK_CUR else 0
        self.check_end(start + offset)
        return super().seek(offset, whence)
