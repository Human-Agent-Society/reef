"""A reader of safetensors checkpoints that feeds SGLang's model loaders at the speed of the GPU's link.

SGLang maps the files of a checkpoint and copies each tensor to the GPU from the mapping. One thread then takes every
page fault, and the driver copies each page through its own buffer: 2.8 to 4.6 GB/s on a host whose GPU takes 26 GB/s.
Engines serve nothing meanwhile. This reader fills page-locked buffers from several threads, ahead of the loader.
"""

from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import time
import weakref
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from typing import Any, NamedTuple

import numpy
import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

# A buffer holds the largest tensors of most models: an MLP matrix of an 8B model has 100 MB. On an A100, buffers of
# 64 MiB and more were equally fast for the tensors that fit, and smaller ones up to 25% slower.
BUFFER_BYTES = 128 * 2**20
# Groups that the threads fill while the loader copies an earlier one. Three were not faster than two.
GROUPS_AHEAD = 2
# One more for the group that the loader copies, and one for the group before it, whose last tensor it still names.
BUFFERS = GROUPS_AHEAD + 2
# What one thread reads at a time. Four threads to sixteen were equally fast.
READ_BYTES = 8 * 2**20
READ_THREADS = 8
# Tensors start at a multiple of this in a buffer, so that each dtype can view its bytes.
ALIGNMENT = 64
# Linux 5.14. Python's ``mmap`` does not name it.
MADV_POPULATE_READ = 22


Bytes = numpy.ndarray[Any, numpy.dtype[numpy.uint8]]


class WeightBuffers:
    """Page-locked buffers of ``BUFFER_BYTES``, which a process allocates at its first load and keeps.

    ``free`` holds the buffers that no tensor uses. A buffer comes back to it when the last tensor over its bytes is
    gone, not when the reader moves on: a loader may keep a tensor to join it with a later one, or keep all of them.
    """

    def __init__(self) -> None:
        self.free: deque[Bytes] = deque()
        self.allocated = False

    def allocate(self) -> None:
        """Allocate the buffers once. Without them, where CUDA refuses the memory, the reader maps every tensor."""
        if self.allocated:
            return
        self.allocated = True
        try:
            memory = pinned_memory(BUFFERS * BUFFER_BYTES)
        # SGLang's host cache met TypeError too, when CUDA could not pin its memory.
        except (RuntimeError, TypeError, MemoryError) as refusal:
            logger.warning("Loading weights without page-locked memory, which is slower: %s", refusal)
            return
        self.free.extend(memory[start : start + BUFFER_BYTES] for start in range(0, len(memory), BUFFER_BYTES))

    def take(self, size: int) -> Bytes | None:
        """``size`` bytes of a free buffer, or None when none is free or ``size`` is larger than a buffer.

        The array is the lease: the buffer is free again once nothing refers to the array, and a tensor over its
        bytes does."""
        if size > BUFFER_BYTES or not self.free:
            return None
        buffer = self.free.popleft()
        # A loader can start a copy to the GPU and drop the tensor before the copy ends.
        finish_copies()
        lease = buffer[:size]
        weakref.finalize(lease, self.free.append, buffer).atexit = False
        return lease


class Piece(NamedTuple):
    """Bytes of a file that go to one place in a buffer."""

    offset: int
    target: memoryview


class Group(NamedTuple):
    """Consecutive tensors of a file and the work that makes their bytes ready."""

    tensors: list[tuple[str, torch.Tensor]]
    work: list[Future[None]]


BUFFERS_OF_PROCESS = WeightBuffers()


def pinned_memory(size: int) -> Bytes:
    """Page-locked memory, which the GPU reads without the driver's own buffer."""
    return torch.empty(size, dtype=torch.uint8, pin_memory=True).numpy()


def finish_copies() -> None:
    """Wait for the copies to the GPU that this process started."""
    torch.cuda.synchronize()


def read_pieces(path: str, pieces: Sequence[Piece]) -> None:
    """Fill each piece from the file. Raise ``OSError`` when the file ends before a piece does."""
    with open(path, "rb", buffering=0) as file:
        for offset, target in pieces:
            done = 0
            while done < len(target):
                count = os.preadv(file.fileno(), [target[done:]], offset + done)
                if count == 0:
                    raise OSError(f"{path} ends before its last tensor")
                done += count


def populate(address: int, size: int) -> None:
    """Map the pages of a mapped file. A kernel that cannot do it ahead does it when the loader reads them."""
    libc = ctypes.CDLL(None)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    start = address - address % mmap.PAGESIZE
    libc.madvise(start, address + size - start, MADV_POPULATE_READ)


class FileTensors(NamedTuple):
    """The tensors of a safetensors file by name: ``mapped`` has each one over the mapped file, and ``offsets`` where
    its bytes start in the file."""

    mapped: dict[str, torch.Tensor]
    offsets: dict[str, int]

    @classmethod
    def open(cls, path: str) -> FileTensors:
        # As in SGLang: the tensors share one mapping, and this reads none of their bytes. It checks the header.
        with safe_open(path, framework="pt", device="cpu") as file:
            mapped = {name: file.get_tensor(name) for name in file.offset_keys()}
        with open(path, "rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(header_size))
        return cls(mapped, {name: 8 + header_size + header[name]["data_offsets"][0] for name in mapped})


def tensor_groups(mapped: dict[str, torch.Tensor]) -> Iterator[tuple[list[tuple[str, int]], int]]:
    """The tensors in the order of their names, which is SGLang's order, in groups that fit into a buffer.

    Each group is the names with their offsets in the buffer, and the size. A tensor larger than a buffer is a group
    alone.
    """
    group: list[tuple[str, int]] = []
    size = 0
    for name in sorted(mapped):
        start = -(-size // ALIGNMENT) * ALIGNMENT
        if group and start + mapped[name].nbytes > BUFFER_BYTES:
            yield group, size
            group, start = [], 0
        group.append((name, start))
        size = start + mapped[name].nbytes
    if group:
        yield group, size


def read_batches(pieces: Sequence[Piece]) -> Iterator[list[Piece]]:
    """The pieces in batches of about ``READ_BYTES``, one for each call of ``read_pieces``."""
    batch: list[Piece] = []
    size = 0
    for offset, target in pieces:
        for start in range(0, len(target), READ_BYTES):
            part = target[start : start + READ_BYTES]
            batch.append(Piece(offset + start, part))
            size += len(part)
            if size >= READ_BYTES:
                yield batch
                batch, size = [], 0
    if batch:
        yield batch


def mapped_group(tensors: list[tuple[str, torch.Tensor]], threads: ThreadPoolExecutor) -> Group:
    """The tensors of a mapped file, with work that maps their pages."""
    work = [
        threads.submit(populate, tensor.data_ptr() + start, min(READ_BYTES, tensor.nbytes - start))
        for _, tensor in tensors
        for start in range(0, tensor.nbytes, READ_BYTES)
    ]
    return Group(tensors, work)


def buffered_group(
    path: str, file: FileTensors, names: list[tuple[str, int]], lease: Bytes, threads: ThreadPoolExecutor
) -> Group:
    """The tensors of ``names`` over the bytes of ``lease``, with work that reads them from the file."""
    target, memory = torch.from_numpy(lease), memoryview(lease)
    tensors, pieces = [], []
    for name, start in names:
        mapped = file.mapped[name]
        end = start + mapped.nbytes
        tensors.append((name, target[start:end].view(mapped.dtype).view(mapped.shape)))
        pieces.append(Piece(file.offsets[name], memory[start:end]))
    return Group(tensors, [threads.submit(read_pieces, path, batch) for batch in read_batches(pieces)])


def file_groups(path: str, buffers: WeightBuffers, threads: ThreadPoolExecutor) -> Iterator[Group]:
    """Start the work for each group of tensors of a file, when the group is asked for."""
    file = FileTensors.open(path)

    def start_group(names: list[tuple[str, int]], size: int) -> Group:
        lease = buffers.take(size)
        if lease is None:
            return mapped_group([(name, file.mapped[name]) for name, _ in names], threads)
        return buffered_group(path, file, names, lease, threads)

    # This generator keeps no name for a group or its lease: the buffer must come back while the generator waits.
    for names, size in tensor_groups(file.mapped):
        yield start_group(names, size)


def read_weights(files: Sequence[str], buffers: WeightBuffers) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the tensors of safetensors files, in the order of the files and then of the names.

    A tensor lies in page-locked memory. When it is larger than a buffer, or when the loader still holds tensors in
    every buffer, it is the tensor of the mapped file that SGLang's own reader yields, with its pages mapped ahead.
    So the reader never holds more than the buffers, whatever the loader keeps.
    """
    began, size = time.monotonic(), 0
    buffers.allocate()
    with ThreadPoolExecutor(READ_THREADS, thread_name_prefix="reef-weights") as threads:
        groups = (group for path in files for group in file_groups(path, buffers, threads))
        ahead = deque(islice(groups, GROUPS_AHEAD))
        while ahead:
            tensors, work = ahead.popleft()
            for future in work:
                future.result()
            while tensors:
                size += tensors[0][1].nbytes
                yield tensors.pop(0)
            ahead.extend(islice(groups, 1))
    logger.info("Read %.2f GB of weights in %.2f s", size / 1e9, time.monotonic() - began)
