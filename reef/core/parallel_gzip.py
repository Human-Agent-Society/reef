"""Write one gzip stream with several cores.

Deflate is the slow part of an archive, and ``zlib`` releases the interpreter lock while it runs. So threads compress
the blocks of the stream, each with the end of the block before it as its dictionary, as ``pigz`` does. The result is
one ordinary gzip member, as large as the one of a single thread.
"""

from __future__ import annotations

import io
import os
import struct
import tarfile
import zlib
from collections import deque
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import IO, cast

#: The bytes that one thread compresses at a time.
BLOCK_BYTES = 1 << 20
#: How far deflate looks back.
WINDOW_BYTES = 1 << 15
#: Most threads of one stream.
GZIP_THREAD_COUNT = 4
#: The header of a gzip member without a name and a time: deflate, no flags, an unknown system.
GZIP_HEADER = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"


def deflate_block(block: bytes, window: bytes, level: int, last: bool) -> bytes:
    """The deflate data of ``block``, which ends on a whole byte, so that the next block can follow it."""
    deflate = zlib.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS, zdict=window)
    return deflate.compress(block) + deflate.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)


class ParallelGzipWriter(io.RawIOBase):
    """Compresses what is written to it into ``file``, which the caller closes.

    The stream is complete after ``finish``. At most two blocks for each thread wait, so memory stays flat.
    """

    def __init__(self, file: IO[bytes], pool: ThreadPoolExecutor, *, level: int, waiting_blocks: int) -> None:
        self.file, self.pool, self.level, self.waiting_blocks = file, pool, level, waiting_blocks
        self.block = bytearray()
        self.window = b""
        self.checksum = zlib.crc32(b"")
        self.length = 0
        self.compressed: deque[Future[bytes]] = deque()
        file.write(GZIP_HEADER)

    def writable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.length + len(self.block)

    def write(self, data: object) -> int:
        view = memoryview(cast(bytes, data)).cast("B")
        for start in range(0, len(view), BLOCK_BYTES):
            self.block += view[start : start + BLOCK_BYTES]
            if len(self.block) >= BLOCK_BYTES:
                self.start_block(last=False)
        return len(view)

    def start_block(self, *, last: bool) -> None:
        block = bytes(self.block)
        self.block.clear()
        self.checksum = zlib.crc32(block, self.checksum)
        self.length += len(block)
        self.compressed.append(self.pool.submit(deflate_block, block, self.window, self.level, last))
        self.window = (self.window + block[-WINDOW_BYTES:])[-WINDOW_BYTES:]
        while self.compressed and (last or len(self.compressed) >= self.waiting_blocks):
            self.file.write(self.compressed.popleft().result())

    def finish(self) -> None:
        self.start_block(last=True)
        self.file.write(struct.pack("<LL", self.checksum, self.length & 0xFFFFFFFF))


@contextmanager
def open_gzip_tar(
    path: Path, *, level: int, pax_headers: Mapping[str, str] | None = None
) -> Iterator[tarfile.TarFile]:
    """Make the tar.gz ``path`` of what the caller adds to the archive. After an error the file is not complete."""
    threads = min(GZIP_THREAD_COUNT, os.cpu_count() or 1)
    with path.open("wb") as file, ThreadPoolExecutor(threads, thread_name_prefix="reef-gzip") as pool:
        stream = ParallelGzipWriter(file, pool, level=level, waiting_blocks=2 * threads)
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT, pax_headers=pax_headers) as tar:
            yield tar
        stream.finish()
