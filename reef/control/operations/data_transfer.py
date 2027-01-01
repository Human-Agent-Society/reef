"""The data service's transfers: imports from a URI, exports to a URI, and the archive of one item (RFC #1028).

An import or an export is a work item of the ``data`` queue, so it runs on a data service worker and outlives the
request that started it. Its ``scenario`` field holds the owner: the transfer belongs to the owner's items, not to
a scenario.

- An import (``data_import``) reads the files at a URI with the deployment's source readers (``ArtifactSources``)
  and stores them as items of the owner with the request's metadata. For ``kind: task`` each Harbor task directory
  becomes a task item: the URI's root when it holds ``task.toml``, else each directory under the root that holds
  one. For ``kind: trajectory`` each ``*.jsonl`` file and each gzip ``*.jsonl.gz`` file at the root holds one ATIF
  document a line, and each line becomes a trajectory item named after its ``session_id``. The import reads the
  files twice (``trajectory_batches``), and holds the documents of one transaction and the ``session_id`` of each
  line so far. Pass 1 checks every line, so a bad line, or a ``session_id`` on two lines, fails the import before it
  stores an item. Pass 2 stores one transaction at a time, and after each one adds ``{items}``, the count stored so
  far, to the progress of its work item. It checks and stores the items as an upload does. A check that only the
  store makes, such as a conflict with a stored item, stops pass 2 and keeps the items of its earlier transactions.
  The import asks control to sync the scenarios without waiting.
- An export (``data_export``) writes the items that the request names, those in its ``set``, or those that match its
  ``kind`` and ``scenario``, to a tar.gz at a URI (``ArchiveWriters``). The archive holds ``manifest.jsonl``, one line
  ``{id, kind, metadata, path}`` for each item, and each item at its ``path``: ``items/<n>.json`` for the content of a
  trajectory or a record, ``items/<n>/`` for the files of a task.
- The archive of one item (``item_archive``) is the tar.gz of a task's files, or the JSON content of another item.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import json
import os
import stat
import sys
import tarfile
import tempfile
import uuid
import zlib
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import IO, Any
from urllib.parse import unquote, urlsplit

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.sources import (
    COMMIT_SHA,
    ArtifactSources,
    HuggingFaceRevision,
    HuggingFaceRevisionFiles,
    SourceChangedError,
    parse_huggingface_source,
)
from reef.control.data_access import DataAccess
from reef.control.operations.data import (
    check_items,
    create_trajectory_items,
    jsonl_trajectories,
    sync_touched,
    using_scenarios,
)
from reef.control.operations.data_tasks import create_task_directories
from reef.core.http.public import TRANSFER_KINDS
from reef.core.plain_files import open_plain
from reef.core.work.data import (
    DATA_EXPORT_KIND_CONTRACT,
    DATA_IMPORT_KIND,
    DATA_IMPORT_KIND_CONTRACT,
    DATA_QUEUE,
    IMPORT_SNAPSHOT,
    MAX_ITEMS_PER_CREATE,
    MAX_QUERY_LIMIT,
    DataExportRequest,
    DataImportRequest,
    ExportResult,
    ItemCount,
    check_owner,
)
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data.items import ItemNotFoundError, NewItem, StoredItem
from reef.storage.data.queries import ItemFilter
from reef.storage.durable_files import fsync_dir
from reef.storage.sql.trajectory_publication import TrajectoryPublisher

#: The files of trajectories that an import reads at the root of its URI: JSON Lines, and gzip JSON Lines.
TRAJECTORY_FILE_SUFFIXES = (".jsonl", ".jsonl.gz")
#: An import ends a transaction at ``MAX_ITEMS_PER_CREATE`` items, or at the line that brings its lines to this
#: many characters.
MAX_IMPORT_BATCH_CHARACTERS = 32 * 1024 * 1024
#: The full items (with content) that ``run_export`` reads at a time, whether selected by ID, by set, or by filter.
#: It holds one batch or page and the item that it wrote last; each item holds its whole content, so a larger read
#: can exceed worker memory. Unfiltered exports list up to ``MAX_QUERY_LIMIT`` items without content first to avoid
#: rescanning an owner's rows every 16 items, then load their content in batches of ``EXPORT_READ_ITEMS``.
EXPORT_READ_ITEMS = 16
#: Global PAX header storing the export work item ID so retries recognize their own completed archive.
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


def start_transfer(data: DataAccess, owner: str, segment: str, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Check the request ``body`` of an import or an export of ``owner`` and queue it; return its status.

    An import body is ``{uri, metadata, set_instances?}`` (``DataImportRequest``); an export body is ``{uri}`` with
    ``ids``, ``set``, or the query fields ``kind`` and ``scenario`` (``DataExportRequest``). Raise ``ValueError`` for
    another owner name or body.
    """
    check_owner(owner)
    kind = TRANSFER_KINDS[segment]
    item_id = f"{kind}:{uuid.uuid4().hex}"
    if kind == DATA_IMPORT_KIND:
        work = DATA_IMPORT_KIND_CONTRACT.new_work(
            DATA_QUEUE, item_id, owner, kind, DataImportRequest.of_body(owner, body)
        )
    else:
        work = DATA_EXPORT_KIND_CONTRACT.new_work(
            DATA_QUEUE, item_id, owner, kind, DataExportRequest.of_body(owner, body)
        )
    return transfer_json(data.queue.append(work))


def transfer_status(data: DataAccess, owner: str, segment: str, transfer_id: str) -> dict[str, JsonValue]:
    """The status of the import or export ``transfer_id`` of ``owner``; ``ItemNotFoundError`` for another ID."""
    item = data.queue.read(DATA_QUEUE, transfer_id)
    if item is None or item.kind != TRANSFER_KINDS[segment] or transfer_request(item).owner != owner:
        raise ItemNotFoundError(f"{owner!r} has no {segment[:-1]} {transfer_id!r}")
    return transfer_json(item)


def transfer_request(item: WorkItem) -> DataImportRequest | DataExportRequest:
    """The request of the import or export ``item``."""
    if item.kind == DATA_IMPORT_KIND:
        return DATA_IMPORT_KIND_CONTRACT.payload_of(item)
    return DATA_EXPORT_KIND_CONTRACT.payload_of(item)


def transfer_json(item: WorkItem) -> dict[str, JsonValue]:
    """A transfer as JSON: ``{id, kind, state, request, progress, result, error}``. ``request`` is the request
    body; ``progress`` is the last progress entry of the item, or None when it has none."""
    result: ItemCount | ExportResult | None
    if item.kind == DATA_IMPORT_KIND:
        progress = DATA_IMPORT_KIND_CONTRACT.progress_of(item)
        last: JsonValue = progress[-1].to_json() if progress else None
        result = DATA_IMPORT_KIND_CONTRACT.result_of(item)
    else:
        # An export adds no progress entry.
        last = None
        result = DATA_EXPORT_KIND_CONTRACT.result_of(item)
    snapshot = item.metadata.get(IMPORT_SNAPSHOT)
    return {
        **({"source_snapshot": snapshot["digest"]} if isinstance(snapshot, dict) and "digest" in snapshot else {}),
        "id": item.id,
        "kind": item.kind,
        "state": item.state,
        "request": transfer_request(item).body(),
        "progress": last,
        "result": None if result is None else result.to_json(),
        "error": item.error,
    }


def import_snapshot(data: DataAccess, claim: WorkItem, proposal: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Read or install the immutable snapshot of a claimed import, including before any progress exists."""
    current = data.queue.write_metadata(DATA_QUEUE, claim.id, IMPORT_SNAPSHOT, proposal, lease=claim)
    if current is None:
        raise WorkLeaseLostError("the import disappeared")
    snapshot = current.metadata.get(IMPORT_SNAPSHOT)
    if not isinstance(snapshot, dict) or (not snapshot and current.progress):
        raise SourceChangedError("an earlier attempt has no verified source snapshot, reconcile its items first")
    return snapshot


def stage_trajectories(
    data: DataAccess, sources: ArtifactSources, request: DataImportRequest, root: Path, claim: WorkItem | None
) -> list[Path]:
    """Verify a private copy of the entire ordered selection before reading or storing any batch.

    Only the manifest digest, never source paths or credentials, stays with the work. Reopen a Hub branch at
    the selected commit. For other sources a new listing must reproduce the selected paths and bytes.
    """
    if claim is not None and (
        claim.scenario != request.owner or DATA_IMPORT_KIND_CONTRACT.payload_of(claim) != request
    ):
        raise WorkLeaseLostError("the import claim does not match the request")
    saved = {} if claim is None else import_snapshot(data, claim, {})
    uri = request.uri
    if "commit" in saved:
        commit = saved["commit"]
        if not isinstance(commit, str) or not COMMIT_SHA.fullmatch(commit) or not uri.startswith("hf://"):
            raise SourceChangedError("invalid Hub commit in the import snapshot")
        uri = HuggingFaceRevision(parse_huggingface_source(uri).model_name, commit).uri
    try:
        source = sources.open(uri)
        paths = sorted(path for path in source.paths() if "/" not in path and path.endswith(TRAJECTORY_FILE_SUFFIXES))
        if not paths or len(paths) != len(set(paths)):
            raise ValueError("a trajectory import needs distinct *.jsonl or *.jsonl.gz files at its root")
        digests = source.stage_files(root, paths)
    except SourceChangedError:
        raise
    except (ValueError, FileNotFoundError):
        if saved:
            raise SourceChangedError("the selected trajectory files are no longer available") from None
        raise ValueError("could not select trajectory files at the import source") from None
    except (ArtifactSourceError, OSError):
        raise ArtifactSourceError("could not stage the trajectory import source") from None
    if claim is not None:
        manifest = [(path, digests[path]) for path in paths]
        identity = [request.owner, MAX_ITEMS_PER_CREATE, MAX_IMPORT_BATCH_CHARACTERS, manifest]
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        proposed: dict[str, JsonValue] = {"digest": digest}
        if isinstance(source, HuggingFaceRevisionFiles):
            proposed["commit"] = source.version
        if import_snapshot(data, claim, proposed) != proposed:
            raise SourceChangedError("the trajectory source differs from the original import snapshot")
    return [root / path for path in paths]


def run_import(
    data: DataAccess,
    sources: ArtifactSources,
    request: DataImportRequest,
    report_stored: Callable[[int], None],
    *,
    claim: WorkItem | None = None,
) -> ItemCount:
    """Import the files at ``request.uri`` as items of ``request.owner``; return the count of items it stored.

    With a worker claim and a shared PostgreSQL database, each trajectory batch uses its zero-based position as
    its publication group. Other deployments keep the ordinary create path.
    A trajectory import checks every line before it stores an item: it raises ``ValueError`` as
    ``trajectory_batches`` and stores nothing. Then it stores the items one transaction at a time, and calls
    ``report_stored`` with the count stored so far after each transaction. An ``ItemConflictError`` with a stored
    item, another refusal of ``create_trajectory_items``, or an error of ``report_stored`` stops it there and keeps
    the items of the earlier transactions. The batches are the same in each run over the same files, and storing an
    item again with the same content changes nothing, so a run again stores only what an earlier run did not.
    With ``request.set_instances``, each transaction checks the expected set instances (``store_items``): a
    ``SetRevisionConflictError`` stops the import in the same way.
    """
    owner, uri, metadata, set_instances = request.owner, request.uri, request.metadata, request.set_instances
    with tempfile.TemporaryDirectory(prefix="reef-data-import-") as work:
        root = Path(work) / "files"
        root.mkdir()
        if request.kind == "task":
            sources.open(uri).copy_into(root)
            directories = (
                [root]
                if (root / "task.toml").is_file()
                else sorted(path for path in root.iterdir() if (path / "task.toml").is_file())
            )
            if not directories:
                raise ValueError(f"{uri} holds no Harbor task directory")
            if directories == [root]:
                # A single task is named after the last segment of its URI.
                name = Path(unquote(urlsplit(uri).path).rstrip("/")).name
                if not name:
                    raise ValueError(f"{uri} holds one task, and its path names no directory to name it after")
                directories = [root.rename(Path(work) / name)]
            create_task_directories(data, owner, directories, metadata, set_instances=set_instances, wait=False)
            return ItemCount(len(directories))
        files = stage_trajectories(data, sources, request, root, claim)
        # Pass 1 checks every line and keeps no batch, so that a bad line fails the import before it stores an item.
        deque(trajectory_batches(files), maxlen=0)
        store = data.require_store()
        publisher = (
            TrajectoryPublisher(store, data.queue) if TrajectoryPublisher.supported(store, data.queue) else None
        )
        stored = 0
        for number, batch in enumerate(trajectory_batches(files)):
            if publisher is None or claim is None:
                create_trajectory_items(data, owner, batch, metadata, set_instances=set_instances, wait=False)
            else:
                items = [NewItem(item_id, document, metadata) for item_id, document in batch]
                created, expected = check_items(data, owner, items, set_instances)
                publisher.publish(owner, claim, number, items, expected_instance_ids=expected)
                sync_touched(data, owner, using_scenarios(store, owner, created), wait=False)
            stored += len(batch)
            report_stored(stored)
        return ItemCount(stored)


def trajectory_batches(files: Sequence[Path]) -> Iterator[list[tuple[str, Mapping[str, Any]]]]:
    """The ATIF documents of the JSON Lines ``files`` in order, each with its item ID (``jsonl_trajectories``), in
    batches. A batch ends at ``MAX_ITEMS_PER_CREATE`` documents, or at the line that brings its lines to
    ``MAX_IMPORT_BATCH_CHARACTERS`` characters. Raise ``ValueError`` as ``jsonl_trajectories`` and
    ``trajectory_file_lines``.
    """
    batch: list[tuple[str, Mapping[str, Any]]] = []
    characters = 0
    texts = ((path.name, trajectory_file_lines(path)) for path in files)
    for item_id, document, line_characters in jsonl_trajectories(texts):
        batch.append((item_id, document))
        characters += line_characters
        if len(batch) == MAX_ITEMS_PER_CREATE or characters >= MAX_IMPORT_BATCH_CHARACTERS:
            yield batch
            batch, characters = [], 0
    if batch:
        yield batch


def trajectory_file_lines(path: Path) -> Iterator[str]:
    """The lines of the JSON Lines file at ``path``, which is gzip when its name ends in ``.gz``. Raise
    ``ValueError`` for a file that is not UTF-8 text or not complete gzip."""
    compressed = path.name.endswith(".gz")
    # gzip reads an empty file as an empty text without an error, but a complete gzip file has a header.
    if compressed and path.stat().st_size == 0:
        raise ValueError(f"{path.name} is not UTF-8 text or not complete gzip: it is empty")
    try:
        with gzip.open(path, "rt", encoding="utf-8") if compressed else path.open(encoding="utf-8") as lines:
            yield from lines
    except (UnicodeDecodeError, EOFError, zlib.error, gzip.BadGzipFile) as exc:
        raise ValueError(f"{path.name} is not UTF-8 text or not complete gzip: {exc}") from exc


def file_export_target(uri: str) -> Path:
    """Return the filesystem path named by a ``file://`` export URI."""
    return Path(unquote(uri.removeprefix("file://"), errors="surrogateescape"))


def existing_file_export(uri: str, export_id: str) -> ExportResult | None:
    """Return the retained ``ExportResult`` when ``uri`` already holds a complete archive for ``export_id``."""
    target = file_export_target(uri)
    if not target.is_absolute() or not target.parent.is_dir():
        return None
    existing = export_archive_info(target)
    if existing is None or existing[0] != export_id:
        return None
    sync_regular_file(target)
    fsync_dir(target.parent)
    if not same_path(export_staging_path(target.parent, export_id), target):
        cleanup_deterministic_staging(target.parent, export_id)
    return ExportResult(existing[1], existing[2])


def run_export(
    data: DataAccess, writers: ArchiveWriters, request: DataExportRequest, *, export_id: str | None = None
) -> ExportResult:
    """Write the items that ``request`` selects to a tar.gz at ``request.uri``; return what it wrote.

    When ``export_id`` is non-empty, store it in the archive's ``REEF.export`` PAX header so a retry can recognize
    its own completed archive without clobbering another export or an unrelated file. For the built-in
    ``FileWriter``, check the destination before reading items so a retry still succeeds even if a selected item
    has since been deleted.
    """
    store = data.require_store()
    if export_id and isinstance(writers, ArchiveWriters) and type(writers.writer_for(request.uri)) is FileWriter:
        existing = existing_file_export(request.uri, export_id)
        if existing is not None:
            return existing
    owner = request.owner

    def selected_items() -> Iterator[StoredItem]:
        if request.ids is not None:
            for batch in batched(request.ids, EXPORT_READ_ITEMS):
                found = {item.item_id: item for item in store.read_many(owner, list(batch))}
                for item_id in batch:
                    item = found.get(item_id)
                    if item is None:
                        raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
                    yield item
                # The next read must not hold this batch beside its own.
                found.clear()
            return
        if request.set is None:
            exported = ItemFilter(kind=request.kind, scenario=request.scenario)
        elif request.set.kind == "benchmark":
            exported = ItemFilter(benchmark=request.set.name)
        else:
            exported = ItemFilter(trajectory_set=request.set.name)
        if exported == ItemFilter():
            # Unfiltered SQLite queries lack an (owner, sequence) index, so list IDs without content in
            # MAX_QUERY_LIMIT pages and load full items in EXPORT_READ_ITEMS batches to keep memory flat without
            # rescanning the owner's rows every 16 items.
            after = 0
            while True:
                listed: tuple[StoredItem, ...] | None = store.query(
                    owner, exported, after=after, limit=MAX_QUERY_LIMIT, content=False
                )
                if not listed:
                    break
                after = listed[-1].sequence
                item_ids = [item.item_id for item in listed]
                listed = None
                for batch in batched(item_ids, EXPORT_READ_ITEMS):
                    found = {item.item_id: item for item in store.read_many(owner, list(batch))}
                    for item_id in batch:
                        item = found.get(item_id)
                        if item is not None:
                            yield item
                    # The next read must not hold this batch beside its own.
                    found.clear()
                item_ids.clear()
            return
        after = 0
        while True:
            page: tuple[StoredItem, ...] | None = store.query(owner, exported, after=after, limit=EXPORT_READ_ITEMS)
            if not page:
                break
            after = page[-1].sequence
            yield from page
            # The next read must not hold this page beside its own.
            page = None

    with tempfile.TemporaryDirectory(prefix="reef-data-export-") as work:
        archive = Path(work) / "export.tar.gz"
        lines: list[str] = []
        with (
            tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={EXPORT_HEADER: export_id})
            if export_id
            else tarfile.open(archive, "w:gz")
        ) as tar:
            for index, item in enumerate(selected_items()):
                if item.kind == "task":
                    path = f"items/{index}"
                    tar.add(store.task_path(item), arcname=path)
                else:
                    path = f"items/{index}.json"
                    add_bytes(tar, path, json.dumps(dict(item.content or {}), ensure_ascii=False).encode())
                lines.append(
                    json.dumps(
                        {"id": item.item_id, "kind": item.kind, "metadata": dict(item.metadata), "path": path},
                        ensure_ascii=False,
                    )
                )
            add_bytes(tar, "manifest.jsonl", ("\n".join(lines) + "\n" if lines else "").encode())
        size = archive.stat().st_size
        retained = writers.write_export(request.uri, archive)
    return retained if retained is not None else ExportResult(len(lines), size)


def item_archive(
    data: DataAccess, owner: str, item_id: str, directory: Path, *, name: str | None = None, reference: bool = False
) -> tuple[Path, str]:
    """Write the archive of the item ``item_id`` of ``owner`` into ``directory``; return its file and media type.

    A task's archive is the tar.gz of its files under its name; another item's is its content as JSON. ``name`` is
    None for the last part of the ID, or another name of the file and of the task's directory. Raise
    ``ItemNotFoundError`` for an unknown ID.
    """
    store = data.require_store()
    item = store.read_reference(owner, item_id) if reference else store.read(owner, item_id)
    if item is None:
        raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
    if name is None:
        name = item_id.rsplit("/", 1)[-1]
    if item.kind == "task":
        archive = directory / f"{name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(store.task_path(item), arcname=name)
        return archive, "application/gzip"
    document = directory / f"{name}.json"
    document.write_text(json.dumps(dict(item.content or {}), ensure_ascii=False), encoding="utf-8")
    return document, "application/json"


def add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    with tempfile.SpooledTemporaryFile() as buffer:
        buffer.write(data)
        buffer.seek(0)
        tar.addfile(info, buffer)


class ArchiveWriter(ABC):
    """Writes one export archive to a URI of its schemes.

    Purpose: ``ArchiveWriters`` dispatches an export's URI to the writer of its scheme.
    """

    @property
    @abstractmethod
    def schemes(self) -> tuple[str, ...]: ...

    @abstractmethod
    def write(self, uri: str, archive: Path) -> None:
        """Write the file ``archive`` at ``uri``; ``ValueError`` for a URI that it cannot write."""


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


def export_archive_info_from_fd(fd: int) -> tuple[str, int, int] | None:
    """Return ``(export_id, item_count, byte_size)`` by rewinding and reading ``fd`` without closing it."""
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return export_archive_info_from_stream(handle)
    except OSError:
        return None


def export_archive_info(path: Path) -> tuple[str, int, int] | None:
    """Return ``(export_id, item_count, byte_size)`` for the complete tar.gz regular file at ``path``, or None.

    Requires a regular file (not a symlink), a non-empty ``REEF.export`` global PAX header, a single regular
    ``manifest.jsonl`` member, and a complete tar/gzip stream through the trailer.
    """
    try:
        handle = open_regular_file(path)
    except OSError:
        return None
    if handle is None:
        return None
    with handle:
        return export_archive_info_from_stream(handle)


def export_archive_header_id_from_stream(handle: IO[bytes]) -> str | None:
    """Return the non-empty ``REEF.export`` global PAX header from an open stream without draining its body."""
    try:
        with gzip.GzipFile(fileobj=handle, mode="rb") as raw, tarfile.open(fileobj=raw, mode="r:") as tar:
            export_id = tar.pax_headers.get(EXPORT_HEADER)
            return export_id or None
    except (OSError, EOFError, zlib.error, tarfile.TarError):
        return None


def export_archive_header_id_from_fd(fd: int) -> str | None:
    """Return the non-empty ``REEF.export`` global PAX header by rewinding and reading ``fd`` without closing it."""
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return export_archive_header_id_from_stream(handle)
    except OSError:
        return None


def export_archive_header_id(path: Path) -> str | None:
    """Return the non-empty ``REEF.export`` global PAX header of ``path`` without draining its body, or None."""
    try:
        handle = open_regular_file(path)
    except OSError:
        return None
    if handle is None:
        return None
    with handle:
        return export_archive_header_id_from_stream(handle)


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


def create_staging_file(directory: Path) -> tuple[Path, int]:
    """Create a uniquely named staging file in ``directory`` respecting process umask and directory default ACLs."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    if sys.platform == "win32":
        flags |= os.O_BINARY
    else:
        flags |= os.O_CLOEXEC
    for _ in range(16):
        candidate = directory / f".reef-export-{uuid.uuid4().hex}.tmp"
        try:
            return candidate, os.open(candidate, flags, 0o666)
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
        path, fd = create_staging_file(directory)
        return path, fd, False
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
                    path, fallback_fd = create_staging_file(directory)
                    return path, fallback_fd, False
                raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENOTDIR, errno.ENXIO):
                path, fallback_fd = create_staging_file(directory)
                return path, fallback_fd, False
            raise
        keep_open = False
        remove_created = created
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                remove_created = False
                path, fallback_fd = create_staging_file(directory)
                return path, fallback_fd, False
            except OSError as exc:
                if exc.errno in FLOCK_UNSUPPORTED:
                    path, fallback_fd = create_staging_file(directory)
                    return path, fallback_fd, False
                raise
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                path, fallback_fd = create_staging_file(directory)
                return path, fallback_fd, False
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
                    path, fallback_fd = create_staging_file(directory)
                    return path, fallback_fd, False
                os.lseek(fd, 0, os.SEEK_SET)
                keep_open = True
                remove_created = False
                return staging, fd, True
            if export_archive_header_id_from_fd(fd) != export_id:
                path, fallback_fd = create_staging_file(directory)
                return path, fallback_fd, False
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
    path, fallback_fd = create_staging_file(directory)
    return path, fallback_fd, False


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
        if export_archive_header_id_from_fd(fd) != export_id:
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
    expected = export_archive_info_from_fd(staging_fd)
    if expected is None:
        return None
    existing = export_archive_info(target)
    if existing is None or existing[0] != expected[0]:
        return None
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
            sync_regular_file(target)
            fsync_dir(target.parent)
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


class FileWriter(ArchiveWriter):
    """Writes ``file:///path``: a new file on the service's file system. It never replaces an existing file.

    Requires ``target.parent`` to be an existing absolute directory with read permission so ``fsync_dir`` can open
    it before publication. Stages the archive under a short fixed ASCII name in ``target.parent`` opened with mode
    ``0o666`` (respecting the process umask and directory default ACLs), fsyncs it, and publishes it with
    ``os.link`` so a failed write leaves no partial target behind. When ``archive`` carries a non-empty
    ``REEF.export`` PAX header on POSIX and neither ``archive`` nor ``target`` names or aliases that staging path,
    it uses a deterministic name guarded by a non-blocking exclusive ``fcntl.flock`` so retries reclaim staging
    files left by killed attempts only after establishing matching ``REEF.export`` ownership (unlinking rather than
    truncating an inode with ``st_nlink != 1`` so a stale hard link cannot wipe a published target, and leaving
    unowned or locked files untouched). Reads of the staged bytes go through the locked descriptor itself rather
    than reopening the path, so mandatory ``flock`` locks (such as CIFS SMB locks) do not block retries or the
    copy fallback. Otherwise, or when locking is contended or unsupported, it uses a unique UUID staging name.

    If ``os.link`` reports that hard links are unsupported (``EOPNOTSUPP``, ``ENOTSUP``, ``EPERM``, ``EXDEV``,
    ``EMLINK``, ``ENOSYS``, or ``EINVAL``), it falls back to exclusive creation (``open("xb")``), copying, fsyncing
    the target, unlinking the newly created target if the copy or target ``fsync`` fails, and then syncing
    ``target.parent`` without removing a complete target if the directory sync fails. This fallback is not atomic:
    a worker killed or losing power mid-copy can leave a partial target that a retry will refuse, and a narrow
    window remains if a stale attempt's file ``fsync`` fails and unlinks the target after a retry has already
    accepted it.

    If ``target`` already exists (via either ``os.link`` or the fallback), it succeeds only when both archives are
    complete regular tar.gz files carrying the same non-empty ``REEF.export`` PAX header and a single regular
    ``manifest.jsonl`` member (a retry after a worker stopped before reporting its result); it then fsyncs the
    retained target and ``target.parent``. ``write_export`` returns the retained archive's ``ExportResult`` when
    retaining an existing target, or ``None`` when publishing a new one.
    """

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("file",)

    def write(self, uri: str, archive: Path) -> None:
        self.write_export(uri, archive)

    def write_export(self, uri: str, archive: Path) -> ExportResult | None:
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
                retained = retained_export(staging_fd, target)
                if retained is not None:
                    sync_regular_file(target)
                    fsync_dir(target.parent)
                    result = retained
                else:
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


class S3Writer(ArchiveWriter):
    """Writes ``s3://bucket/key`` with boto3's standard credential chain, as ``S3Reader`` reads."""

    def __init__(self, endpoint_url: str | None = None) -> None:
        self.endpoint_url = endpoint_url

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("s3",)

    def write(self, uri: str, archive: Path) -> None:
        parts = urlsplit(uri)
        key = parts.path.lstrip("/")
        if not parts.netloc or not key or key.endswith("/"):
            raise ValueError(f"{uri} does not name an object s3://bucket/key")
        try:
            import boto3
        except ImportError as exc:
            raise ValueError("writing s3:// exports needs boto3: uv pip install 'reef-infra[s3]'") from exc
        # A fresh session avoids calling the shared default session concurrently across data worker slots.
        boto3.Session().client("s3", endpoint_url=self.endpoint_url).upload_file(str(archive), parts.netloc, key)


@dataclass(frozen=True)
class ArchiveWriters:
    """The export writers of a deployment, by URI scheme.

    Values: ``writers`` is a tuple of ``ArchiveWriter`` values, no two of which write one scheme. Purpose: the data
    service writes each export with it.
    """

    writers: tuple[ArchiveWriter, ...] = (FileWriter(), S3Writer())

    def __post_init__(self) -> None:
        schemes = [scheme for writer in self.writers for scheme in writer.schemes]
        if len(schemes) != len(set(schemes)):
            raise ValueError(f"two archive writers write one scheme: {sorted(schemes)}")

    def writer_for(self, uri: str) -> ArchiveWriter:
        scheme = uri.partition("://")[0]
        writer = next((writer for writer in self.writers if scheme in writer.schemes), None)
        if writer is None:
            known = sorted(scheme for writer in self.writers for scheme in writer.schemes)
            raise ValueError(f"{uri!r} is no URI that an export writes; the writers write {known}")
        return writer

    def write(self, uri: str, archive: Path) -> None:
        self.writer_for(uri).write(uri, archive)

    def write_export(self, uri: str, archive: Path) -> ExportResult | None:
        writer = self.writer_for(uri)
        if isinstance(writer, FileWriter) and type(writer).write is FileWriter.write:
            return writer.write_export(uri, archive)
        writer.write(uri, archive)
        return None


__all__ = [
    "ArchiveWriter",
    "ArchiveWriters",
    "FileWriter",
    "S3Writer",
    "item_archive",
    "run_export",
    "run_import",
    "start_transfer",
    "trajectory_batches",
    "trajectory_file_lines",
    "transfer_json",
    "transfer_request",
    "transfer_status",
]
