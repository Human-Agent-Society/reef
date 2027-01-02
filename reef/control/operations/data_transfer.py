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

import gzip
import hashlib
import json
import tarfile
import tempfile
import uuid
import zlib
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import batched
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.sources import (
    COMMIT_SHA,
    NEVER_STOPS,
    ArtifactSources,
    Checkpoint,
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
from reef.control.operations.file_export import EXPORT_HEADER, existing_file_export, publish_file_export
from reef.core.errors import RequestStatusError
from reef.core.http.public import TRANSFER_KINDS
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
from reef.protocol.base import JsonValue, canonical_json
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError
from reef.storage.data.items import ItemNotFoundError, NewItem, StoredItem, check_expected_digest
from reef.storage.data.queries import ItemFilter
from reef.storage.data.store import DataStore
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
#: The gzip level of exports and downloads. On 53 MB of trajectories, level 4 takes half the time of ``tarfile``'s
#: default, 9, and its archive is 6% larger.
ARCHIVE_GZIP_LEVEL = 4


def keyed_transfer_id(owner: str, kind: str, key: str) -> str:
    """The ID of the transfer of ``kind`` that ``owner`` starts with the idempotency key ``key``."""
    return f"{kind}:{hashlib.sha256(canonical_json([owner, kind, key]).encode()).hexdigest()}"


def start_transfer(
    data: DataAccess, owner: str, segment: str, body: Mapping[str, JsonValue], *, key: str | None = None
) -> dict[str, JsonValue]:
    """Check the request ``body`` of an import or an export of ``owner`` and queue it; return its status.

    An import body is ``{uri, metadata, set_instances?}`` (``DataImportRequest``); an export body is ``{uri}`` with
    ``ids``, ``set``, or the query fields ``kind`` and ``scenario`` (``DataExportRequest``). Raise ``ValueError`` for
    another owner name or body.

    ``key`` is the request's idempotency key, or None to start a new transfer. The ID of the work item derives from
    it, so the queue keeps the key as long as the item: the same key and body return the first transfer in its
    current state, also when it failed, and another body raises a 409 ``RequestStatusError``.
    """
    check_owner(owner)
    kind = TRANSFER_KINDS[segment]
    item_id = f"{kind}:{uuid.uuid4().hex}" if key is None else keyed_transfer_id(owner, kind, key)
    if kind == DATA_IMPORT_KIND:
        work = DATA_IMPORT_KIND_CONTRACT.new_work(
            DATA_QUEUE, item_id, owner, kind, DataImportRequest.of_body(owner, body)
        )
    else:
        work = DATA_EXPORT_KIND_CONTRACT.new_work(
            DATA_QUEUE, item_id, owner, kind, DataExportRequest.of_body(owner, body)
        )
    try:
        return transfer_json(data.queue.append(work))
    except WorkConflictError:
        raise RequestStatusError(
            f"the Idempotency-Key already started another {segment[:-1]} of {owner!r}",
            code="idempotency_conflict",
            status=409,
        ) from None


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
    data: DataAccess,
    sources: ArtifactSources,
    request: DataImportRequest,
    root: Path,
    claim: WorkItem | None,
    checkpoint: Checkpoint,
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
        source.checkpoint = checkpoint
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
    checkpoint: Checkpoint = NEVER_STOPS,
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

    ``checkpoint`` raises when the import has to stop. The import checks it between files and lines and before it
    stores items, never between a transaction and its report.
    """
    owner, uri, metadata, set_instances = request.owner, request.uri, request.metadata, request.set_instances
    with tempfile.TemporaryDirectory(prefix="reef-data-import-") as work:
        root = Path(work) / "files"
        root.mkdir()
        if request.kind == "task":
            source = sources.open(uri)
            source.checkpoint = checkpoint
            source.copy_into(root)
            directories = (
                [root]
                if (root / "task.toml").is_file()
                else sorted(path for path in root.iterdir() if (path / "task.toml").is_file())
            )
            if not directories:
                raise ValueError(f"{uri} holds no Harbor task directory")
            if directories == [root]:
                # A single task is named after the last segment of its URI, after the bucket or the host. The readers
                # split no URI at '#' or '?', which a directory name or a key can hold.
                name = Path(unquote(uri.partition("://")[2].partition("/")[2]).rstrip("/")).name
                if not name:
                    raise ValueError(f"{uri} holds one task, and its path names no directory to name it after")
                directories = [root.rename(Path(work) / name)]
            checkpoint.check()
            create_task_directories(data, owner, directories, metadata, set_instances=set_instances)
            return ItemCount(len(directories))
        files = stage_trajectories(data, sources, request, root, claim, checkpoint)
        # Pass 1 checks every line and keeps no batch, so that a bad line fails the import before it stores an item.
        deque(trajectory_batches(files, checkpoint), maxlen=0)
        store = data.require_store()
        publisher = (
            TrajectoryPublisher(store, data.queue) if TrajectoryPublisher.supported(store, data.queue) else None
        )
        stored = 0
        for number, batch in enumerate(trajectory_batches(files, checkpoint)):
            if publisher is None or claim is None:
                create_trajectory_items(data, owner, batch, metadata, set_instances=set_instances)
            else:
                items = [NewItem(item_id, document, metadata) for item_id, document in batch]
                created, expected = check_items(data, owner, items, set_instances)
                publisher.publish(owner, claim, number, items, expected_instance_ids=expected)
                sync_touched(data, owner, using_scenarios(store, owner, created))
            stored += len(batch)
            report_stored(stored)
        return ItemCount(stored)


def trajectory_batches(files: Sequence[Path], checkpoint: Checkpoint) -> Iterator[list[tuple[str, Mapping[str, Any]]]]:
    """The ATIF documents of the JSON Lines ``files`` in order, each with its item ID (``jsonl_trajectories``), in
    batches. A batch ends at ``MAX_ITEMS_PER_CREATE`` documents, or at the line that brings its lines to
    ``MAX_IMPORT_BATCH_CHARACTERS`` characters. Raise ``ValueError`` as ``jsonl_trajectories`` and
    ``trajectory_file_lines``. Check ``checkpoint`` for each document.
    """
    batch: list[tuple[str, Mapping[str, Any]]] = []
    characters = 0
    texts = ((path.name, trajectory_file_lines(path)) for path in files)
    for item_id, document, line_characters in jsonl_trajectories(texts):
        checkpoint.check()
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


def run_export(
    data: DataAccess,
    writers: ArchiveWriters,
    request: DataExportRequest,
    *,
    export_id: str | None = None,
    checkpoint: Checkpoint = NEVER_STOPS,
) -> ExportResult:
    """Write the items that ``request`` selects to a tar.gz at ``request.uri``; return what it wrote.

    When ``export_id`` is non-empty, store it in the archive's ``REEF.export`` PAX header so a retry can recognize
    its own completed archive without clobbering another export or an unrelated file. For the built-in
    ``FileWriter``, check the destination before reading items so a retry still succeeds even if a selected item
    has since been deleted.

    ``checkpoint`` raises when the export has to stop. The export checks it for each item and each file of a task, and
    before it writes the finished archive to the URI.
    """
    store = data.require_store()
    if export_id and isinstance(writers, ArchiveWriters) and type(writers.writer_for(request.uri)) is FileWriter:
        existing = existing_file_export(request.uri, export_id)
        if existing is not None:
            return existing
    with tempfile.TemporaryDirectory(prefix="reef-data-export-") as work:
        archive = Path(work) / "export.tar.gz"
        count = write_export_archive(archive, selected_items(store, request), store.task_path, export_id, checkpoint)
        size = archive.stat().st_size
        checkpoint.check()
        retained = writers.write_export(request.uri, archive)
    return retained if retained is not None else ExportResult(count, size)


def ordered_items(store: DataStore, owner: str, ids: Sequence[str], *, required: bool) -> Iterator[StoredItem]:
    """Load items in the given order. Only a listing can lose items between selection and loading."""
    for batch in batched(ids, EXPORT_READ_ITEMS):
        found = {item.item_id: item for item in store.read_many(owner, list(batch))}
        for item_id in batch:
            item = found.get(item_id)
            if item is not None:
                yield item
            elif required:
                raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
        # The next read must not hold this batch beside its own.
        found.clear()


def selected_items(store: DataStore, request: DataExportRequest) -> Iterator[StoredItem]:
    """Read the selection in request order or store sequence order, dropping each batch before the next."""
    owner = request.owner
    if request.ids is not None:
        yield from ordered_items(store, owner, request.ids, required=True)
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
            yield from ordered_items(store, owner, item_ids, required=False)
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


def write_export_archive(
    archive: Path,
    items: Iterator[StoredItem],
    task_path: Callable[[StoredItem], Path],
    export_id: str | None,
    checkpoint: Checkpoint = NEVER_STOPS,
) -> int:
    """Stream the selected items into a tar.gz and append the manifest as its final member."""

    def _checked(member: tarfile.TarInfo) -> tarfile.TarInfo:
        checkpoint.check()
        return member

    count = 0
    headers = {EXPORT_HEADER: export_id} if export_id else None
    # The tar header needs the final size. Write large manifests to disk to bound memory use.
    with (
        tempfile.SpooledTemporaryFile(max_size=1024 * 1024, dir=str(archive.parent)) as manifest,
        tarfile.open(
            archive, "w:gz", format=tarfile.PAX_FORMAT, pax_headers=headers, compresslevel=ARCHIVE_GZIP_LEVEL
        ) as tar,
    ):
        for index, item in enumerate(items):
            checkpoint.check()
            if item.kind == "task":
                path = f"items/{index}"
                tar.add(task_path(item), arcname=path, filter=_checked)
            else:
                path = f"items/{index}.json"
                add_bytes(tar, path, json.dumps(dict(item.content or {}), ensure_ascii=False).encode())
            entry = {"id": item.item_id, "kind": item.kind, "metadata": dict(item.metadata), "path": path}
            manifest.write((json.dumps(entry, ensure_ascii=False) + "\n").encode())
            count += 1
        info = tarfile.TarInfo("manifest.jsonl")
        info.size = manifest.tell()
        manifest.seek(0)
        tar.addfile(info, manifest)
    return count


@dataclass(frozen=True)
class ItemArchive:
    """The download of one item (``item_archive``).

    Values: ``file`` is the path of a file, ``name`` the name to save it under, and ``media_type`` its content type. ``digest`` is the digest of the item
    that the file was made from, so it names the files or the content in it, not the bytes of a tar.gz.

    Purpose: a route sends the file, with ``digest`` as its ``ETag``.
    """

    file: Path
    name: str
    media_type: str
    digest: str


def referenced_item(
    data: DataAccess, owner: str, item_id: str, *, reference: bool = False, expected_digest: str | None = None
) -> StoredItem:
    """The item ``item_id`` of ``owner``, from ``read_reference`` with ``reference``. Raise ``ItemNotFoundError`` for
    an unknown ID, and ``ItemDigestConflictError`` when ``expected_digest`` is given and is not its digest."""
    store = data.require_store()
    item = store.read_reference(owner, item_id) if reference else store.read(owner, item_id)
    if item is None:
        raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
    check_expected_digest(item, expected_digest)
    return item


def item_archive(
    data: DataAccess,
    owner: str,
    item_id: str,
    directory: Path,
    *,
    name: str | None = None,
    reference: bool = False,
    expected_digest: str | None = None,
) -> ItemArchive:
    """Write the archive of the item ``item_id`` of ``owner`` into ``directory``, and return it.

    A task's archive is the tar.gz of its files under its name; another item's is its content as JSON. ``name`` is
    None for the last part of the ID, or another name of the download and of the task's directory. ``reference`` and
    ``expected_digest`` are as in ``referenced_item``. One read of the item gives its digest and its files, so a
    replacement meanwhile does not mix two versions.
    """
    item = referenced_item(data, owner, item_id, reference=reference, expected_digest=expected_digest)
    if name is None:
        name = item_id.rsplit("/", 1)[-1]
    # An ID can hold more bytes than a file name can.
    file = directory / "archive"
    if item.kind == "task":
        with tarfile.open(file, "w:gz", compresslevel=ARCHIVE_GZIP_LEVEL) as tar:
            tar.add(data.require_store().task_path(item), arcname=name)
        return ItemArchive(file, f"{name}.tar.gz", "application/gzip", item.digest)
    file.write_text(json.dumps(dict(item.content or {}), ensure_ascii=False), encoding="utf-8")
    return ItemArchive(file, f"{name}.json", "application/json", item.digest)


def add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, BytesIO(data))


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
        return publish_file_export(uri, archive)


class S3Writer(ArchiveWriter):
    """Writes ``s3://bucket/key`` with boto3's standard credential chain, as ``S3Reader`` reads. It replaces an object
    that has the key."""

    def __init__(self, endpoint_url: str | None = None) -> None:
        self.endpoint_url = endpoint_url

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("s3",)

    def write(self, uri: str, archive: Path) -> None:
        # As ``S3PrefixFiles`` reads it: a key holds any character, so '#' and '?' end nothing.
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        if not bucket or not key or key.endswith("/"):
            raise ValueError(f"{uri} does not name an object s3://bucket/key")
        try:
            import boto3
        except ImportError as exc:
            raise ValueError("writing s3:// exports needs boto3: uv pip install 'reef-infra[s3]'") from exc
        # A fresh session avoids calling the shared default session concurrently across data worker slots.
        boto3.Session().client("s3", endpoint_url=self.endpoint_url).upload_file(str(archive), bucket, key)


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
    "ItemArchive",
    "S3Writer",
    "item_archive",
    "referenced_item",
    "run_export",
    "run_import",
    "start_transfer",
    "trajectory_batches",
    "trajectory_file_lines",
    "transfer_json",
    "transfer_request",
    "transfer_status",
]
