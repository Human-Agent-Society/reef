"""The sources of artifact imports: how a URI becomes files that Reef checks, copies or refers to (RFC #980, #995).

A source reader opens a URI as ``SourceFiles``, the files where the source keeps them: a directory on the service
(``DirectorySource``), an S3 prefix (``S3PrefixFiles``) or a Hugging Face revision (``HuggingFaceRevisionFiles``).
An import checks the component's layout on them before it copies anything, then stores a copy, or a reference to a
revision that cannot change (``REFERENCE_FILE``, which ``read_reference`` reads back).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import stat
import threading
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import Any, Self, cast
from urllib.parse import unquote

from huggingface_hub import HfApi
from huggingface_hub.errors import (
    HTTPError,
    LocalEntryNotFoundError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.composite import copy_file, link_or_copy
from reef.artifact.files import ArtifactFiles, DirectoryFiles, path_order
from reef.artifact.ranged_downloads import RangedDownloadError, RemoteFile, download_files, reached_directly
from reef.core.config import config_option
from reef.core.errors import ResourceConflictError
from reef.core.plugins import ConfiguredPlugin, PluginSettings

logger = logging.getLogger(__name__)

#: The one file of a reference artifact: the Hugging Face revision whose files are the artifact's content.
REFERENCE_FILE = "hf-reference.json"
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
#: Read size used when streaming files and S3 objects for SHA-256 hashing (1 MiB).
HASH_CHUNK_BYTES = 1 << 20
#: Small S3 objects that one import downloads at the same time. Most of a small download is waiting for S3, so more
#: threads are faster, but they delay the requests that the service answers in the same process.
S3_DOWNLOAD_THREADS = 16
#: From this many objects on, processes download them. Threads have fewer before the processes have started.
S3_PROCESS_OBJECTS = 64
#: An object from this size on is downloaded in parts, and the size of one part without ``download_files``.
S3_PART_BYTES = 8 << 20
#: How often one object is asked for while its data stops before the first byte.
S3_READ_ATTEMPTS = 5
#: The error codes of a request for an ETag that an object no longer has.
S3_CHANGED_CODES = frozenset({"404", "412", "NoSuchKey", "PreconditionFailed"})
#: Large files that one import of a directory copies at the same time, and the size of a large one. Threads are slower
#: for small files, whose copies hold the interpreter lock.
COPY_THREADS = 4
LARGE_COPY_BYTES = 8 << 20
#: How long the signed URLs of one download stay valid. A temporary credential can end earlier.
PRESIGNED_SECONDS = 6 * 3600
#: Files of the Hub that one import stages at the same time, as many as ``snapshot_download`` downloads.
HUB_DOWNLOAD_THREADS = 8


class SourceChangedError(ResourceConflictError, ValueError):
    """An import cannot read the files of its selected source snapshot."""

    code = "source_conflict"


def transfer_files[Item](transfer: Callable[[Item], None], paths: Sequence[Item], threads: int) -> None:
    """Run ``transfer`` for each of ``paths``, in up to ``threads`` threads at once.

    Each transfer first checks that none failed. After a failure, a transfer starts only if another thread checked
    before the failure, so at most ``threads - 1`` start after it. Then raise the error of a failed transfer. No
    thread runs after the call, except when a ``KeyboardInterrupt`` ends its wait for the running transfers. Python
    raises that error only on the main thread, and a Reef service imports on other threads.
    """
    # Set by the first transfer that fails. A free thread can take a queued transfer before ``wait`` returns and the
    # pool cancels the rest, so each transfer checks it first. A transfer in another thread that checked just before
    # the failure still starts: the check and the request are not one step.
    failed = threading.Event()

    def _transfer(path: Item) -> None:
        if failed.is_set():
            return
        try:
            transfer(path)
        except BaseException:
            failed.set()
            raise

    pool = ThreadPoolExecutor(threads, thread_name_prefix="reef-source-transfer")
    try:
        transfers = [pool.submit(_transfer, path) for path in paths]
        wait(transfers, return_when=FIRST_EXCEPTION)
    finally:
        # Also after a KeyboardInterrupt, cancel what did not start, and wait for the rest: the caller deletes the
        # directory after a failure.
        pool.shutdown(cancel_futures=True)
    for each in transfers:
        each.result()


def write_hashed(chunks: Iterable[bytes], target: Path) -> str:
    """Write ``chunks`` to the new file ``target``; return the SHA-256 of what it wrote."""
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with target.open("xb") as staged:
        for chunk in chunks:
            digest.update(chunk)
            staged.write(chunk)
    return digest.hexdigest()


class Checkpoint:
    """Ends long work between two of its steps.

    The work calls ``check`` before each step, on any of its threads, and lets what it raises pass. This class never
    raises: it is for work that nobody stops. A worker that can stop subclasses it.
    """

    def check(self) -> None:
        return


NEVER_STOPS = Checkpoint()


class SourceFiles(ArtifactFiles):
    """The files that an import's URI names, where the source keeps them.

    Values: ``ArtifactFiles`` of the source's directory ``D``, and three more members. ``version`` is a non-empty
    name of what the source served, or ``""`` when the source has none; it is recorded for people to trace an
    import. ``reference`` is ``None`` when Reef stores a copy of ``D``; otherwise it maps each path of the files that
    Reef stores instead to their bytes, for a source that keeps ``D`` fixed. ``copy_into(directory)`` writes ``D``
    into the empty ``directory``, so that ``directory_checksum(directory) == checksum()``; it raises
    ``ArtifactSourceError`` when the source fails. The caller can set
    ``checkpoint``, and the built-in readers check it between the files and the chunks that they transfer.

    Purpose: an ``ArtifactSourceReader`` opens one for a URI. The import checks the component's layout on it, which
    reads only the files the check needs, and then stores ``reference`` or a copy.
    """

    checkpoint: Checkpoint = NEVER_STOPS

    @property
    @abstractmethod
    def version(self) -> str: ...

    @property
    def reference(self) -> Mapping[str, bytes] | None:
        return None

    def chunks(self, read: Callable[[int], bytes]) -> Iterator[bytes]:
        """What ``read`` returns until the end, with a check of ``checkpoint`` before each read."""
        self.checkpoint.check()
        while chunk := read(HASH_CHUNK_BYTES):
            yield chunk
            self.checkpoint.check()

    @abstractmethod
    def copy_into(self, directory: Path) -> None: ...

    def stage_files(self, directory: Path, paths: Sequence[str]) -> dict[str, str]:
        """Copy the source and verify selected file digests. Each built-in reader stages just those paths.

        The destination is a private, empty directory. Callers supply normalized paths from this listing.
        A reader that links must ensure its linked files are immutable, as with the Hub's content cache.
        """
        expected = {path: self.sha256(path) for path in paths}
        self.copy_into(directory)
        staged = DirectoryFiles(directory)
        for path, digest in expected.items():
            if (directory / path).is_symlink() or staged.sha256(path) != digest:
                raise SourceChangedError("source changed during staging")
        return expected


class DirectorySource(DirectoryFiles, SourceFiles):
    """A directory that an import copies, which ``source_version`` names.

    ``link`` hard links each file where the file system allows, for a directory whose files are never rewritten,
    such as Hugging Face's cache. Otherwise each file is copied, so a later edit of the directory changes nothing in
    the copy, and the copy drops the setuid and setgid bits, since the service owns it.
    """

    def __init__(self, directory: Path, *, source_version: str, link: bool) -> None:
        super().__init__(directory)
        self.source_version = source_version
        self.link = link

    @property
    def version(self) -> str:
        return self.source_version

    def sha256(self, path: str) -> str:
        digest = hashlib.sha256()
        with self.file(path).open("rb") as file:
            for chunk in self.chunks(file.read):
                digest.update(chunk)
        return digest.hexdigest()

    def copy_into(self, directory: Path) -> None:
        def _copy(relative: str) -> None:
            self.checkpoint.check()
            target = directory / relative
            copy_file(str(self.directory / relative), str(target))
            os.chmod(target, stat.S_IMODE(target.stat().st_mode) & ~(stat.S_ISUID | stat.S_ISGID))

        large = []
        for relative in self.paths():
            self.checkpoint.check()
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if self.link:
                link_or_copy(str(self.directory / relative), str(target))
            elif (self.directory / relative).stat().st_size >= LARGE_COPY_BYTES:
                large.append(relative)
            else:
                _copy(relative)
        transfer_files(_copy, large, COPY_THREADS)

    def stage_files(self, directory: Path, paths: Sequence[str]) -> dict[str, str]:
        """Copy just the chosen files. Each digest covers the staged bytes. After the last copy, a second read of every
        file must give its digest again, so that the staged files are those of one moment."""
        digests = {}
        for path in paths:
            with self.file(path).open("rb") as file:
                digests[path] = write_hashed(self.chunks(file.read), directory / path)
        if any(self.sha256(path) != digest for path, digest in digests.items()):
            raise SourceChangedError("source changed during staging")
        return digests


class S3PrefixFiles(SourceFiles):
    """An import's files from one S3 bucket and prefix, indexed by normalized relative path.

    Skip zero-byte folder markers whose raw keys end in ``/``. Raise ``ValueError`` when a marker holds data.
    For each remaining key, remove the prefix and parse the suffix with ``PurePosixPath``. It must be relative
    and have at least one component and no ``..`` component. Otherwise, raise ``ArtifactSourceError``.
    Each ``as_posix()`` path maps to one raw key. The suffixes ``./weights`` and ``weights`` both become
    ``weights``.
    Raise ``ValueError``, before any download, if two distinct keys map to paths that are equal after Unicode
    canonical caseless matching (NFD, ``casefold``, NFD), such as ``weights`` and ``./weights``, ``Weights`` and
    ``weights``, or the NFC and NFD forms of ``é``. A case-insensitive or normalizing filesystem would store
    those paths as one file, and ``copy_into`` would overwrite one object with the other. For the same reason,
    raise ``ValueError`` if a folder and another folder or a file, such as ``A/x`` and ``a/y`` or ``Sub`` and
    ``sub/w.bin``, have names that are equal after this matching. Also raise ``ValueError`` if a path is both a
    file and a folder, or the prefix has no files.

    ``paths()`` lists normalized paths in component order. ``key(path)`` returns the mapped raw key.
    ``read_bytes(path)`` reads that object's bytes. Both raise ``FileNotFoundError`` for paths absent from
    ``paths()``.
    If the only key below ``model/`` is ``model/./weights``, callers use ``weights`` to read that raw key.
    ``version`` is the SHA-256 of sorted path and ETag pairs. ``sha256(path)`` streams the object body in chunks.
    Each method that reads an object reads the listed version, or raises ``SourceChangedError``.
    ``copy_into(directory)`` downloads each mapped key to its normalized path under the directory: many or large objects
    in processes (``download_files``), and others, or all when that fails, in ``S3_DOWNLOAD_THREADS`` threads of the one
    ``client`` (``transfer_files``). The processes ask for no empty object, since the listing says all about its bytes.
    It raises ``ArtifactSourceError`` with the key of a failed download.
    """

    def __init__(self, uri: str, client: Any, client_errors: tuple[type[Exception], ...]) -> None:
        self.uri, self.client, self.client_errors = uri, client, client_errors
        bucket, _, prefix = uri.removeprefix("s3://").partition("/")
        if not bucket:
            raise ValueError(f"{uri} names no bucket")
        self.bucket = bucket
        prefix = prefix if not prefix or prefix.endswith("/") else f"{prefix}/"
        self.keys: dict[str, str] = {}
        self.size_bytes: dict[str, int] = {}
        # The raw key of each path, by the path's canonical caseless form.
        caseless_keys: dict[str, str] = {}
        self.etags: dict[str, str] = {}
        try:
            for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
                for item in page.get("Contents", ()):
                    if item["Key"].endswith("/"):
                        if item.get("Size", 0):
                            raise ValueError(f"{uri} holds data in {item['Key']}, a key that names a folder")
                        continue
                    relative = PurePosixPath(item["Key"][len(prefix) :])
                    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                        raise ArtifactSourceError(f"{uri} holds an object outside its prefix: {item['Key']}")
                    path = relative.as_posix()
                    caseless = unicodedata.normalize("NFD", unicodedata.normalize("NFD", path).casefold())
                    earlier = caseless_keys.setdefault(caseless, item["Key"])
                    if earlier != item["Key"]:
                        raise ValueError(
                            f"{uri} holds multiple objects for file {path}: {earlier}, {item['Key']}. Keys must "
                            "differ by more than './', letter case or Unicode normalization"
                        )
                    self.keys[path] = item["Key"]
                    self.size_bytes[path] = item.get("Size", 0)
                    self.etags[path] = str(item["ETag"])
        except client_errors as exc:
            raise ArtifactSourceError(f"failed to read {uri}: {exc}") from exc
        if not self.keys:
            raise ValueError(f"{uri} holds no object")
        folders = {parent.as_posix() for path in self.keys for parent in PurePosixPath(path).parents}
        if both := sorted(folders & set(self.keys)):
            raise ValueError(f"{uri} holds a key that is both a file and a folder: {prefix}{both[0]}")
        # Two files with one caseless path were refused above. Here, the names of folders, and of a file and a
        # folder, must not be equal after the same matching either.
        caseless_names: dict[str, str] = {}
        for name in sorted(folders | set(self.keys)):
            earlier = caseless_names.setdefault(
                unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold()), name
            )
            if earlier != name:
                raise ValueError(
                    f"{uri} holds {prefix}{earlier} and {prefix}{name}, which differ only by letter case or Unicode "
                    "normalization. One filesystem can store them as one file or folder"
                )
        self.listed = tuple(sorted(self.keys, key=path_order))
        self.etag_version = hashlib.sha256(json.dumps(sorted(self.etags.items())).encode()).hexdigest()

    @property
    def version(self) -> str:
        return self.etag_version

    def paths(self) -> tuple[str, ...]:
        return self.listed

    def read(self, path: str, start: int = 0, end: int | None = None) -> Iterator[bytes]:
        """The bytes ``start`` to ``end`` (exclusive; None for all) of the object of ``path`` in chunks, with a check
        of ``checkpoint`` before each. Each request asks for the listed ETag: raise ``SourceChangedError`` for an
        object that changed or disappeared since the listing. After lost data, ask for the bytes that are missing."""
        from botocore.exceptions import ClientError, FlexibleChecksumError

        key, size = self.key(path), self.size_bytes[path]
        offset, end = start, size if end is None else end
        attempts = 0
        while True:
            first = offset
            # An empty object has no range.
            ranged = {} if (offset, end) == (0, size) else {"Range": f"bytes={offset}-{end - 1}"}
            self.checkpoint.check()
            try:
                answer = self.client.get_object(Bucket=self.bucket, Key=key, IfMatch=self.etags[path], **ranged)
            except self.client_errors as exc:
                if isinstance(exc, ClientError) and exc.response["Error"]["Code"] in S3_CHANGED_CODES:
                    raise SourceChangedError("a listed object changed or disappeared") from None
                raise ArtifactSourceError(f"failed to read {key} of {self.uri}: {exc}") from exc
            with contextlib.closing(answer["Body"]) as body:
                if ranged and answer.get("ContentRange") != f"bytes {offset}-{end - 1}/{size}":
                    raise ArtifactSourceError(f"failed to read {key} of {self.uri}: S3 answered with another range")
                try:
                    while chunk := body.read(HASH_CHUNK_BYTES):
                        offset += len(chunk)
                        yield chunk
                        self.checkpoint.check()
                    if offset != end:
                        raise ArtifactSourceError(f"failed to read {key} of {self.uri}: its size is another")
                    return
                except FlexibleChecksumError as exc:
                    # Comes after the last chunk: the bytes are damaged, and not too few.
                    raise ArtifactSourceError(f"failed to read {key} of {self.uri}: {exc}") from exc
                except self.client_errors as exc:
                    attempts = 0 if offset > first else attempts + 1
                    if offset == end:
                        return
                    if attempts == S3_READ_ATTEMPTS:
                        raise ArtifactSourceError(f"failed to read {key} of {self.uri}: {exc}") from exc

    def read_answered(self, path: str) -> Iterator[bytes]:
        """``read`` of a whole object whose first request S3 answered, so that a refused object makes no file."""
        chunks = self.read(path)
        return chain((next(chunks, b""),), chunks)

    def sha256(self, path: str) -> str:
        digest = hashlib.sha256()
        for chunk in self.read(path):
            digest.update(chunk)
        return digest.hexdigest()

    def read_bytes(self, path: str) -> bytes:
        return b"".join(self.read(path))

    def stage_files(self, directory: Path, paths: Sequence[str]) -> dict[str, str]:
        """Stream the listed objects in ``S3_DOWNLOAD_THREADS`` threads. Each digest covers exactly the staged
        bytes."""
        digests: dict[str, str] = {}

        def _stage(path: str) -> None:
            digests[path] = write_hashed(self.read_answered(path), directory / path)

        transfer_files(_stage, paths, S3_DOWNLOAD_THREADS)
        return digests

    def copy_into(self, directory: Path) -> None:
        def _copy(path: str) -> None:
            chunks = self.read_answered(path)
            with (directory / path).open("xb") as file:
                file.writelines(chunks)

        def _copy_part(part: tuple[str, int]) -> None:
            path, start = part
            with (directory / path).open("r+b") as file:
                file.seek(start)
                file.writelines(self.read(path, start, min(start + S3_PART_BYTES, self.size_bytes[path])))

        for path in self.listed:
            (directory / path).parent.mkdir(parents=True, exist_ok=True)
        large = [path for path in self.listed if self.size_bytes[path] >= S3_PART_BYTES]
        if (large or len(self.listed) >= S3_PROCESS_OBJECTS) and self.copy_ranges(directory):
            return
        small = [path for path in self.listed if self.size_bytes[path] < S3_PART_BYTES]
        transfer_files(_copy, small, S3_DOWNLOAD_THREADS)
        for path in large:
            with (directory / path).open("xb") as file:
                file.truncate(self.size_bytes[path])
        parts = [(path, start) for path in large for start in range(0, self.size_bytes[path], S3_PART_BYTES)]
        transfer_files(_copy_part, parts, S3_DOWNLOAD_THREADS)

    def copy_ranges(self, directory: Path) -> bool:
        """Download each object below ``directory`` with ``download_files``, and return whether it could. Threads of
        this process decrypt one after the other. Each request asks for the listed ETag: raise ``SourceChangedError``
        for an object that changed or disappeared since the listing."""
        files = []
        for path in self.listed:
            self.checkpoint.check()
            request = {"Bucket": self.bucket, "Key": self.keys[path], "ChecksumMode": "ENABLED"}
            try:
                url = self.client.generate_presigned_url("get_object", Params=request, ExpiresIn=PRESIGNED_SECONDS)
            except self.client_errors as exc:
                raise ArtifactSourceError(f"failed to read {self.keys[path]} of {self.uri}: {exc}") from exc
            if not reached_directly(url):
                return False
            headers = {"If-Match": self.etags[path], "x-amz-checksum-mode": "ENABLED"}
            files.append(RemoteFile(url, directory / path, self.size_bytes[path], headers, s3_checksum=True))
        try:
            download_files(files, check=self.checkpoint.check, ca_file=os.environ.get("AWS_CA_BUNDLE"))
        except RangedDownloadError as exc:
            if exc.status in (404, 412):
                raise SourceChangedError("a listed object changed or disappeared") from None
            logger.info("threads download the objects of %s: %s", self.uri, exc)
            for file in files:
                file.target.unlink(missing_ok=True)
            return False
        return True

    def key(self, path: str) -> str:
        """The object key of ``path``; ``FileNotFoundError`` unless ``path`` is one of ``paths()``."""
        if path not in self.keys:
            raise FileNotFoundError(f"{self.uri} holds no object {path}")
        return self.keys[path]


@dataclass(frozen=True)
class HuggingFaceSource:
    model_name: str
    version: str | None = None


@dataclass(frozen=True)
class DownloadedSnapshot:
    local_path: Path
    version: str


def parse_huggingface_source(value: str) -> HuggingFaceSource:
    """The Hugging Face model ``value`` names: ``org/model``, optionally after ``hf://`` and before ``@<version>``.

    Raise ``ValueError`` for a value of another form.
    """
    model = value.strip().removeprefix("hf://")
    version: str | None = None
    if "@" in model:
        model, version = model.rsplit("@", 1)
        if not version:
            raise ValueError("Hugging Face version must be non-empty")
    if not model or "/" not in model:
        raise ValueError("Hugging Face source must use org/model syntax")
    return HuggingFaceSource(model, version)


def download_huggingface_snapshot(
    source: HuggingFaceSource,
    *,
    snapshot_download: Callable[..., str] | None = None,
) -> DownloadedSnapshot:
    if snapshot_download is None:
        from huggingface_hub import snapshot_download as huggingface_snapshot_download

        snapshot_download = cast(Callable[..., str], huggingface_snapshot_download)
    try:
        if source.version is None:
            downloaded_path = snapshot_download(repo_id=source.model_name)
        else:
            # "revision" is Hugging Face's keyword for what Reef calls a version.
            downloaded_path = snapshot_download(repo_id=source.model_name, revision=source.version)
        local_path = Path(downloaded_path).resolve()
    except Exception as exc:
        raise ArtifactSourceError(f"failed to download Hugging Face artifact {source.model_name}: {exc}") from exc
    if not local_path.is_dir():
        raise ArtifactSourceError(f"Hugging Face snapshot is not a directory: {local_path}")
    try:
        version = local_path.name if local_path.parent.name == "snapshots" else ""
    except OSError:
        version = ""
    if not version:
        raise ArtifactSourceError(f"cannot determine immutable Hugging Face version from snapshot path: {local_path}")
    return DownloadedSnapshot(local_path=local_path, version=version)


def model_directory(model: str) -> Path:
    """The local directory of the model that ``model`` names: the directory itself, ``~`` expanded, when it is one
    on this host, else the snapshot of the Hugging Face repository ``org/model`` that it names
    (``parse_huggingface_source``), which Hugging Face downloads once into its cache.

    Raise ``ArtifactSourceError`` when ``model`` is neither: a path of this host that is no directory, a name of
    another form, or a repository that does not download.
    """
    directory = Path(model).expanduser()
    if directory.is_dir():
        return directory.resolve()
    # A path of this host names no repository, even when it does not exist: a repository is org/model.
    repository = model.strip().removeprefix("hf://").split("@", 1)[0]
    if model.startswith(("/", "~", ".")) or repository.count("/") != 1:
        raise ArtifactSourceError(f"the model {model!r} is no directory on this host and no Hugging Face repository")
    return download_huggingface_snapshot(parse_huggingface_source(model)).local_path


@dataclass(frozen=True)
class HuggingFaceRevision:
    """One commit of a Hugging Face model repo (RFC #995).

    Values: ``repo`` is ``org/name`` with both parts non-empty and no other ``/``; ``commit`` is a commit SHA of
    40 lowercase hex digits. A commit names fixed bytes, so the files of a value never change while the repo exists.
    Purpose: a reference import stores one in ``REFERENCE_FILE`` as ``{"uri": "hf://<repo>", "version": "<commit>"}``
    (``to_dict``); a consumer that needs the files reads it back with ``read_reference``.
    """

    repo: str
    commit: str

    def __post_init__(self) -> None:
        owner, separator, name = self.repo.partition("/")
        if not separator or not owner or not name or "/" in name:
            raise ValueError(f"a Hugging Face repo is org/name, got {self.repo!r}")
        if not COMMIT_SHA.fullmatch(self.commit):
            raise ValueError(f"a Hugging Face revision is a 40-digit commit SHA, got {self.commit!r}")

    @property
    def uri(self) -> str:
        return f"hf://{self.repo}@{self.commit}"

    @classmethod
    def parse(cls, uri: str) -> HuggingFaceRevision:
        """The revision ``hf://<repo>@<commit>`` names (``uri``); ``ValueError`` for another form."""
        repo, separator, commit = uri.removeprefix("hf://").rpartition("@")
        if not uri.startswith("hf://") or not separator:
            raise ValueError(f"a Hugging Face revision is hf://<repo>@<commit>, got {uri!r}")
        return cls(repo, commit)

    def to_dict(self) -> dict[str, str]:
        return {"uri": f"hf://{self.repo}", "version": self.commit}

    @classmethod
    def from_dict(cls, value: object) -> HuggingFaceRevision:
        """Read a ``to_dict`` value; ``ValueError`` for another shape."""
        if not isinstance(value, Mapping) or set(value) != {"uri", "version"}:
            raise ValueError(f"{REFERENCE_FILE} is the object {{uri, version}}")
        uri, version = value["uri"], value["version"]
        if not isinstance(uri, str) or not uri.startswith("hf://") or not isinstance(version, str):
            raise ValueError(f"{REFERENCE_FILE} names an hf:// repo and its commit")
        return cls(uri.removeprefix("hf://"), version)


def read_reference(directory: Path) -> HuggingFaceRevision | None:
    """The revision whose files are the weights of the artifact in ``directory``; ``None`` for one that holds its own.

    An artifact refers to a revision when ``REFERENCE_FILE`` is at its root. Its other files, such as a training
    service's checkpoint manifest beside it, describe the artifact and hold no weights. Raise ``ValueError`` when the
    file is not a ``HuggingFaceRevision.to_dict`` value.
    """
    if not (directory / REFERENCE_FILE).is_file():
        return None
    try:
        value = json.loads((directory / REFERENCE_FILE).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{directory / REFERENCE_FILE} is no JSON object: {exc}") from exc
    return HuggingFaceRevision.from_dict(value)


class HuggingFaceRevisionFiles(SourceFiles):
    """The files of one commit of ``repo`` on the Hugging Face Hub, read without downloading its weights.

    ``revision`` names the commit: a commit SHA, a branch or a tag, or ``None`` for the default branch. One
    listing resolves it to a commit (``self.revision``), the ``version``, and gives ``paths`` and the SHA-256 that
    the Hub keeps for each LFS file. The SHA-256 of another file, which is below the Hub's LFS size, and
    ``read_bytes`` of any file download that one file into Hugging Face's cache; ``copy_into`` downloads the
    commit's snapshot there and links it. ``reference`` is ``REFERENCE_FILE`` when ``revision`` is the commit's
    full SHA, which names fixed files, and ``None`` for a branch or a tag, which can move. The token is Hugging
    Face's own: ``HF_TOKEN`` or the cached login. Raise ``ValueError`` when the revision does not resolve for that
    token, and ``ArtifactSourceError`` when the Hub fails.
    """

    def __init__(self, repo: str, revision: str | None, api: HfApi | None = None) -> None:
        self.api = HfApi() if api is None else api
        named = f"hf://{repo}" + ("" if revision is None else f"@{revision}")
        try:
            info = self.api.model_info(repo, revision=revision, files_metadata=True)
        except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
            raise ValueError(f"{named} names no revision that the service can read: {exc}") from exc
        except (HTTPError, OSError) as exc:
            raise ArtifactSourceError(f"failed to list {named}: {exc}") from exc
        self.revision = HuggingFaceRevision(repo, str(info.sha))
        self.pinned = revision == self.revision.commit
        self.lfs_sha256 = {
            sibling.rfilename: sibling.lfs.sha256 for sibling in info.siblings or () if sibling.lfs is not None
        }
        self.listed = tuple(sorted((sibling.rfilename for sibling in info.siblings or ()), key=path_order))

    @property
    def version(self) -> str:
        return self.revision.commit

    @property
    def reference(self) -> Mapping[str, bytes] | None:
        if not self.pinned:
            return None
        return {REFERENCE_FILE: (json.dumps(self.revision.to_dict()) + "\n").encode()}

    def paths(self) -> tuple[str, ...]:
        return self.listed

    def sha256(self, path: str) -> str:
        if path in self.lfs_sha256:
            return self.lfs_sha256[path]
        with self.download(path).open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    def read_bytes(self, path: str) -> bytes:
        return self.download(path).read_bytes()

    def copy_into(self, directory: Path) -> None:
        snapshot = download_huggingface_snapshot(HuggingFaceSource(self.revision.repo, self.revision.commit))
        # huggingface_hub writes each file once under its hash and replaces it only by a rename, so a link keeps the
        # bytes that were imported.
        cached = DirectorySource(snapshot.local_path, source_version=self.version, link=True)
        cached.checkpoint = self.checkpoint
        cached.copy_into(directory)

    def stage_files(self, directory: Path, paths: Sequence[str]) -> dict[str, str]:
        """Copy just the chosen files of this commit, verifying any known LFS digests. Download
        ``HUB_DOWNLOAD_THREADS`` files at once."""
        digests: dict[str, str] = {}

        def _stage(path: str) -> None:
            relative = PurePosixPath(path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("a Hub file path must stay inside the staging directory")
            self.checkpoint.check()
            with self.download(path).open("rb") as file:
                digests[path] = write_hashed(self.chunks(file.read), directory / relative)
            if path in self.lfs_sha256 and self.lfs_sha256[path] != digests[path]:
                raise SourceChangedError("Hub file differs from the listed content")

        transfer_files(_stage, paths, HUB_DOWNLOAD_THREADS)
        return digests

    def download(self, path: str) -> Path:
        """The cached copy of the file at ``path``; ``FileNotFoundError`` unless ``path`` is one of ``paths()``."""
        if path not in self.listed:
            raise FileNotFoundError(f"{self.revision.uri} holds no file {path}")
        try:
            # Without dry_run, the download gives the cached file's path.
            return Path(cast(str, self.api.hf_hub_download(self.revision.repo, path, revision=self.revision.commit)))
        except (HTTPError, OSError) as exc:
            # The Hub also uses a FileNotFoundError subclass for an offline cache miss.
            if isinstance(exc, (RemoteEntryNotFoundError, FileNotFoundError)) and not isinstance(
                exc, LocalEntryNotFoundError
            ):
                raise FileNotFoundError(f"{self.revision.uri} no longer holds {path}") from exc
            raise ArtifactSourceError(f"failed to read {path} of {self.revision.uri}: {exc}") from exc


class ArtifactSourceReader(ConfiguredPlugin, ABC):
    """Opens the files that a URI names, for an artifact import (RFC #980).

    Values: ``schemes`` is a non-empty tuple of URI schemes, such as ``s3``, that the reader opens. ``open(uri)``
    returns the ``SourceFiles`` that ``uri`` names, where the source keeps them; opening reads at most a listing, so
    an import checks the component's layout before it copies anything. It raises ``ValueError`` for a URI that
    names nothing the reader can read, such as a missing directory, and ``ArtifactSourceError`` when the source
    fails.

    Purpose: a deployment names extra readers in ``storage.artifact_sources``; ``ArtifactSources`` dispatches a
    URI to the reader of its scheme.
    """

    @property
    @abstractmethod
    def schemes(self) -> tuple[str, ...]: ...

    @abstractmethod
    def open(self, uri: str) -> SourceFiles: ...

    def open_harbor_package(self, uri: str, owner: str) -> SourceFiles:
        """Authorize an isolated application for this workspace and open its bounded source. Disabled by default."""
        raise ValueError("this source does not authorize isolated Harbor packages")


class HuggingFaceReader(ArtifactSourceReader):
    """Opens ``hf://org/model[@revision]``: the files of the commit that the revision names, which is the version.

    A full commit SHA is kept by reference: Reef stores ``REFERENCE_FILE``, and the files stay on the Hub (RFC #995).
    A branch or a tag, which can move, is copied at the commit it names when it is opened.
    """

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("hf",)

    def open(self, uri: str) -> SourceFiles:
        source = parse_huggingface_source(uri)
        return HuggingFaceRevisionFiles(source.model_name, source.version)


class FileReader(ArtifactSourceReader):
    """Opens ``file:///path``: a directory on the service's file system, which has no version.

    The path is percent decoded, as ``Path.as_uri`` encodes it. The files are copied, not linked: files on the
    service can change after the import, and a hard link would carry the change into the store.
    """

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("file",)

    def open(self, uri: str) -> SourceFiles:
        # surrogateescape keeps a non UTF-8 name.
        source = Path(unquote(uri.removeprefix("file://"), errors="surrogateescape"))
        if not source.is_absolute() or not source.is_dir():
            raise ValueError(f"{uri} does not name an absolute directory path")
        return DirectorySource(source, source_version="", link=False)


@dataclass(frozen=True)
class S3ReaderSettings(PluginSettings):
    """The config of ``S3Reader``."""

    endpoint_url: str | None = config_option(None, help="An S3-compatible endpoint; unset is AWS S3.")


class S3Reader(ArtifactSourceReader):
    """Opens ``s3://bucket/prefix/``: every object under the prefix, at its path below it (``S3PrefixFiles``).

    The credentials are boto3's standard chain: the environment, a profile or an instance role.
    """

    def __init__(self, endpoint_url: str | None = None) -> None:
        self.endpoint_url = endpoint_url

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(S3ReaderSettings.parse(config, plugin_class=cls).endpoint_url)

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("s3",)

    def open(self, uri: str) -> SourceFiles:
        try:
            import boto3
            from botocore.config import Config
            from botocore.exceptions import BotoCoreError, ClientError
        except ImportError as exc:
            error = ArtifactSourceError(
                "reading s3:// sources needs boto3 1.40.27 or newer: uv pip install 'reef-infra[s3]'"
            )
            error.retryable = False
            raise error from exc
        # Each download thread keeps its connection. By default the client keeps 10 and closes others after use.
        # A fresh session avoids calling the shared default session concurrently across data worker slots.
        # boto3 signs the URLs of some regions with the version 2 that new buckets refuse, and its requests with 4.
        config = Config(max_pool_connections=S3_DOWNLOAD_THREADS, signature_version="s3v4")
        client = boto3.Session().client("s3", endpoint_url=self.endpoint_url, config=config)
        return S3PrefixFiles(uri, client, (BotoCoreError, ClientError))


@dataclass(frozen=True)
class ArtifactSources:
    """The source readers of a deployment, by URI scheme.

    Values: ``readers`` is a tuple of ``ArtifactSourceReader`` values, no two of which read one scheme.
    ``open(uri)`` is the open of the reader of ``uri``'s scheme; ``ValueError`` for a URI with no scheme or a
    scheme no reader reads. Purpose: the service builds it from ``storage.artifact_sources`` (``from_setting``) and
    opens an import's URI with it.
    """

    readers: tuple[ArtifactSourceReader, ...]

    def __post_init__(self) -> None:
        schemes = [scheme for reader in self.readers for scheme in reader.schemes]
        if len(schemes) != len(set(schemes)):
            raise ValueError(f"two artifact source readers read one scheme: {sorted(schemes)}")

    def open(self, uri: str) -> SourceFiles:
        return self.reader(uri).open(uri)

    def reader(self, uri: str) -> ArtifactSourceReader:
        """Select the configured reader without accessing the source."""
        scheme, separator, _ = uri.partition("://")
        reader = next((reader for reader in self.readers if scheme in reader.schemes), None) if separator else None
        if reader is None:
            known = sorted(scheme for reader in self.readers for scheme in reader.schemes)
            raise ValueError(f"{uri!r} is no URI of a known scheme; the readers read {known}")
        return reader

    @classmethod
    def from_setting(cls, value: Sequence[object]) -> ArtifactSources:
        """The built-in readers (``hf``, ``file``, ``s3``) and the readers ``value`` names.

        A configured reader replaces the built-in reader of a scheme it reads.
        """
        configured = tuple(
            ArtifactSourceReader.from_setting(item, setting="storage.artifact_sources") for item in value
        )
        taken = {scheme for reader in configured for scheme in reader.schemes}
        built_in = tuple(
            reader
            for reader in (HuggingFaceReader(), FileReader(), S3Reader())
            if not taken.intersection(reader.schemes)
        )
        return cls((*built_in, *configured))
