"""Segment files: JSON Lines files that keep the large content of data items outside the database.

A segment is one immutable file of JSON Lines, in one partition of a ``SegmentStore``. The data store writes a
batch of contents as one segment, and keeps the place of each line, ``SegmentLine``, in its database. A reader reads
only the bytes of the lines that it needs. A deployment selects the store in ``storage.segment_backend``: ``local``
selects ``LocalSegmentStore``, and a plugin reference selects another subclass of ``SegmentStore``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from typing import Any, Self
from urllib.parse import unquote, urlparse

from reef.core.plugins import NoSettings, Plugin
from reef.protocol.base import ReefError
from reef.storage.durable_files import fsync_dir, fsync_tree, mkdir_durable
from reef.storage.staging import staging_directory, sweep_staging


class SegmentNotFoundError(ReefError):
    """A segment that the store does not hold, or a range past its end."""


@dataclass(frozen=True)
class SegmentLine:
    """The place of one line in a segment.

    Values: ``segment_id`` is a non-empty string. ``offset`` is a non-negative int, the first byte of the line.
    ``length`` is a positive int, the byte count of the line without its newline.

    Purpose: ``segment_lines`` makes it for each line that it writes. The data store keeps it with an item or a
    trajectory node, and gives it to ``SegmentStore.read``.
    """

    segment_id: str
    offset: int
    length: int

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id:
            raise ValueError("a segment line's segment_id is a non-empty string")
        if isinstance(self.offset, bool) or not isinstance(self.offset, int) or self.offset < 0:
            raise ValueError("a segment line's offset is a non-negative int")
        if isinstance(self.length, bool) or not isinstance(self.length, int) or self.length <= 0:
            raise ValueError("a segment line's length is a positive int")


def segment_lines(segment_id: str, lines: Sequence[str]) -> tuple[bytes, tuple[SegmentLine, ...]]:
    """The bytes of the segment ``segment_id`` with ``lines``, and the place of each line, in order.

    Each line is UTF-8 and ends with a newline. A line holds no newline, so that the file is JSON Lines.
    """
    data = bytearray()
    places: list[SegmentLine] = []
    for line in lines:
        if not line or "\n" in line:
            raise ValueError("a segment line is a non-empty string without a newline")
        encoded = line.encode("utf-8")
        places.append(SegmentLine(segment_id, len(data), len(encoded)))
        data += encoded + b"\n"
    return bytes(data), tuple(places)


class DirectoryStore(ABC):
    """Keeps directories of files, such as the data directories of training jobs (``reef.storage.data.job_data``).

    Values: the state of a store is a finite map from keys to directories of files. A key is ``/``-separated words,
    with no ``.`` or ``..`` (``directory_key``).

    Operations:

    * ``read_directory_uri(key)`` is the URI of the directory ``key``, or None when the store does not hold all of it.
    * ``write_directory(key, source)`` keeps a copy of the files under ``source`` as the directory ``key`` and returns
      its URI. A write of a key that the store holds keeps the first copy.
    * ``open_directory(uri)`` returns a local directory with the files of the directory at ``uri``. A remote store
      copies them into its local cache. The directory stays readable until ``delete_directory`` of its key or the end
      of the process that opened it, so a store with a cache must not remove its copy earlier: it cannot tell when a
      reader finishes.
    * ``delete_directory(key)`` removes the directory. A missing directory is not an error.

    Purpose: ``JobDirectories`` keeps the data directories of training jobs in one. Each ``SegmentStore`` has one,
    ``directories``, in the same place as its segments.
    """

    @abstractmethod
    def read_directory_uri(self, key: str) -> str | None: ...

    @abstractmethod
    def write_directory(self, key: str, source: Path) -> str: ...

    @abstractmethod
    def open_directory(self, uri: str) -> Path: ...

    @abstractmethod
    def delete_directory(self, key: str) -> None: ...


class SegmentStore(Plugin, ABC):
    """Keeps segments, each an immutable byte string in one partition, beside a store of directories of files.

    Values: the segments of a store are a finite map from ``(partition, segment_id)`` to bytes. Both keys are
    non-empty strings. ``directories`` is the ``DirectoryStore`` in the same place, which a subclass gives to
    ``__init__``.

    Operations:

    * ``write(partition, segment_id, data)`` stores ``data``. The segment is durable when the method returns. The data
      store gives each segment a new ID, so it never writes one ID twice.
    * ``read(partition, lines)`` returns the bytes of each ``SegmentLine`` of ``lines``, in order, without the
      newline. A missing segment or a line past its end is a ``SegmentNotFoundError``.
    * ``delete(partition, segment_id)`` removes the segment. A missing segment is not an error.
    * ``check_readable(partition, segment_ids)`` returns only when the place that keeps the segments has the first
      byte of each segment of ``segment_ids``. A segment without one is a ``SegmentNotFoundError``. The data store
      calls it before it publishes a reference to a segment. The default reads the byte with ``read``. A store whose
      ``read`` can answer from a cache overrides it, so that a cached byte of a deleted segment does not pass.

    Purpose: a deployment names a subclass in ``storage.segment_backend``. The service builds it at startup, gives it
    to the data store, and closes it at shutdown. The data store keeps the content of trajectory items in its
    segments, and the data directories of training jobs in its ``directories``.
    """

    def __init__(self, directories: DirectoryStore) -> None:
        self.directories = directories

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any], *, directory: Path) -> Self:
        """Build the store that a deployment names.

        ``config`` is the configuration of the plugin. ``directory`` is ``<storage.agent_record_dir>/segments``. A
        local store keeps the segments there. A remote store can use it as a local cache.
        """

    @abstractmethod
    def write(self, partition: str, segment_id: str, data: bytes) -> None: ...

    @abstractmethod
    def read(self, partition: str, lines: Sequence[SegmentLine]) -> tuple[bytes, ...]: ...

    @abstractmethod
    def delete(self, partition: str, segment_id: str) -> None: ...

    def check_readable(self, partition: str, segment_ids: Sequence[str]) -> None:
        """Raise ``SegmentNotFoundError`` unless each segment of ``segment_ids`` has a readable first byte."""
        first_bytes = self.read(partition, [SegmentLine(segment_id, 0, 1) for segment_id in segment_ids])
        if len(first_bytes) != len(segment_ids) or not all(len(data) == 1 for data in first_bytes):
            raise SegmentNotFoundError(f"a segment of {partition!r} has no readable first byte")

    def close(self) -> None:
        """Release the resources of the store. The default holds none."""
        return


def directory_key(key: str) -> str:
    """``key`` when it names a directory of a ``DirectoryStore``: ``/``-separated words, none ``.``, ``..`` or empty."""
    parts = key.split("/") if isinstance(key, str) else [""]
    if any(part in ("", ".", "..") or part.startswith(".") for part in parts):
        raise ValueError(f"a directory key is /-separated names, got {key!r}")
    return key


@dataclass(frozen=True)
class SegmentPartition:
    """One partition of a segment store.

    Values: ``store`` is an open ``SegmentStore``. ``partition`` is a non-empty string.

    Purpose: a data store makes one per owner, and reads and writes that owner's segments through it.
    """

    store: SegmentStore
    partition: str

    def __post_init__(self) -> None:
        if not isinstance(self.partition, str) or not self.partition:
            raise ValueError("a segment partition is a non-empty string")

    def read_text(self, lines: Sequence[SegmentLine]) -> tuple[str, ...]:
        """The text of each line of ``lines``, in order."""
        return tuple(data.decode("utf-8") for data in self.store.read(self.partition, lines))


class LocalSegmentStore(SegmentStore):
    """Keeps the segments in a local directory, as ``<directory>/<sha256 of partition>/<segment_id>.jsonl``, and
    its ``directories`` in ``<directory>/directories`` (``LocalDirectoryStore``).

    The store writes a file under a temporary name and renames it into place. Only the processes of one host, or of
    one shared volume, can share it.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        super().__init__(LocalDirectoryStore(self.directory / "directories"))

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, directory: Path) -> Self:
        NoSettings.parse(config, plugin_class=cls)
        return cls(directory)

    def path(self, partition: str, segment_id: str) -> Path:
        """The file of the segment ``segment_id`` of ``partition``."""
        if not partition or not segment_id or "/" in segment_id or segment_id.startswith("."):
            raise ValueError("a segment's partition and ID are non-empty, and the ID is a plain file name")
        return self.directory / hashlib.sha256(partition.encode("utf-8")).hexdigest() / f"{segment_id}.jsonl"

    def write(self, partition: str, segment_id: str, data: bytes) -> None:
        target = self.path(partition, segment_id)
        mkdir_durable(target.parent.resolve())
        staging = target.with_name(f".{segment_id}.partial")
        try:
            with staging.open("wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            staging.replace(target)
            fsync_dir(target.parent)
        finally:
            staging.unlink(missing_ok=True)

    def read(self, partition: str, lines: Sequence[SegmentLine]) -> tuple[bytes, ...]:
        if not lines:
            return ()
        grouped: dict[str, list[tuple[int, SegmentLine]]] = {}
        for index, line in enumerate(lines):
            grouped.setdefault(line.segment_id, []).append((index, line))
        found: list[bytes] = [b""] * len(lines)
        for segment_id, entries in grouped.items():
            entries.sort(key=lambda pair: pair[1].offset)
            try:
                with self.path(partition, segment_id).open("rb") as file:
                    for index, line in entries:
                        file.seek(line.offset)
                        data = file.read(line.length)
                        if len(data) != line.length:
                            raise SegmentNotFoundError(
                                f"segment {line.segment_id!r} ends before byte {line.offset + line.length}"
                            )
                        found[index] = data
            except FileNotFoundError:
                raise SegmentNotFoundError(f"no segment {segment_id!r} in partition {partition!r}") from None
        return tuple(found)

    def delete(self, partition: str, segment_id: str) -> None:
        target = self.path(partition, segment_id)
        target.unlink(missing_ok=True)
        target.with_name(f".{segment_id}.partial").unlink(missing_ok=True)


class LocalDirectoryStore(DirectoryStore):
    """Keeps each directory ``key`` in a local directory, as ``<root>/<key>``, with the URI ``file://<absolute path>``.

    The store writes a directory in a ``staging_directory`` beside it and renames it into place. Each write and delete
    removes the copies beside its key whose writers were killed. Only the processes of one host, or of one shared volume, can share it.

    Purpose: the ``directories`` of a ``LocalSegmentStore``, and the job data directories of a data store without a
    segment store.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def directory_path(self, key: str) -> Path:
        return (self.root / directory_key(key)).resolve()

    def read_directory_uri(self, key: str) -> str | None:
        path = self.directory_path(key)
        return self.durable_uri(path) if path.is_dir() else None

    def write_directory(self, key: str, source: Path) -> str:
        target = self.directory_path(key)
        if not target.is_dir():
            mkdir_durable(target.parent)
            with staging_directory(target.parent) as staging:
                copied = shutil.copytree(source, staging / target.name)
                # Before the rename: a name that survives a power loss has all its files.
                fsync_tree(copied)
                try:
                    os.replace(copied, target)
                except OSError:
                    # Another writer of the same key renamed its copy into place first.
                    if not target.is_dir():
                        raise
        return self.durable_uri(target)

    def durable_uri(self, path: Path) -> str:
        """The URI of the directory ``path`` of this store, after a flush of each name from the store's root to it.

        The caller stores the URI, so the names must survive a power loss. The flush is here also for a directory that
        was there before: the writer that made it can have failed at its own flush, or not be there yet.
        """
        outside = self.root.resolve().parent
        for parent in takewhile(lambda parent: parent != outside, path.parents):
            fsync_dir(parent)
        fsync_dir(outside)
        return path.as_uri()

    def open_directory(self, uri: str) -> Path:
        parsed = urlparse(uri)
        path = Path(unquote(parsed.path))
        if parsed.scheme != "file" or not path.is_dir():
            raise FileNotFoundError(f"no directory at {uri}")
        return path

    def delete_directory(self, key: str) -> None:
        """Move the directory out of its key in one rename, then remove it.

        After the rename, no reader or writer of ``key`` finds a part of the directory. A missing directory is not
        an error. A failed rename raises, so a caller that deletes the directory's record in the same transaction
        keeps the record, and a later cleanup tries again. Files that the removal leaves stay under ``.deleted``
        until the next delete removes them.
        """
        source = self.directory_path(key)
        sweep_staging(source.parent)
        deleted = self.root / ".deleted"
        for leftover in deleted.iterdir() if deleted.is_dir() else ():
            shutil.rmtree(leftover, ignore_errors=True)
        if not source.exists():
            return
        deleted.mkdir(parents=True, exist_ok=True)
        # A unique name that no other delete knows: its sweep finds the entry only after the rename made it.
        moved = deleted / uuid.uuid4().hex
        try:
            os.replace(source, moved)
        except FileNotFoundError:
            return
        shutil.rmtree(moved, ignore_errors=True)


__all__ = [
    "DirectoryStore",
    "LocalDirectoryStore",
    "LocalSegmentStore",
    "SegmentLine",
    "SegmentNotFoundError",
    "SegmentPartition",
    "SegmentStore",
    "directory_key",
    "segment_lines",
]
