"""A training image publishes the files of one attempt with a write-once manifest.

Only the files listed in the manifest belong to the checkpoint. The training image must finish writing them
before publication and leave them immutable. A reader checks their bytes again, including after a copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from io import BufferedReader
from pathlib import Path
from uuid import uuid4

from reef.core.plain_files import open_plain
from reef.protocol.base import JsonValue, object_copy, require_integer, require_text

MANIFEST_NAME = "manifest.json"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@dataclass(frozen=True)
class CheckpointFile:
    """One regular file that a training image exports, with its byte count and lowercase SHA-256 digest.

    The path uses slash-separated names relative to the attempt directory. A reader checks every component.
    """

    relative_path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        path = require_text(self.relative_path, "relative_path")
        if (
            path == MANIFEST_NAME
            or "\\" in path
            or "\0" in path
            or any(part in ("", ".", "..") for part in path.split("/"))
        ):
            raise ValueError(f"invalid checkpoint relative_path: {path!r}")
        require_integer(self.size_bytes, "size_bytes")
        if not isinstance(self.sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.sha256):
            raise ValueError(f"invalid sha256 for {path}")


@dataclass(frozen=True)
class CheckpointManifest:
    """The files of one job attempt at a nonnegative step, with JSON metadata chosen by the training image.

    Version 1 binds the step and attempt ID to the last two names of the directory. Training backends check
    the job ID against the job they submitted before accepting the result.
    """

    schema_version: int
    job_id: str
    attempt_id: str
    step: int
    files: tuple[CheckpointFile, ...]
    metadata: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported checkpoint schema_version")
        require_text(self.job_id, "job_id")
        name = require_text(self.attempt_id, "attempt_id")
        if name in (".", "..") or any(char in name for char in "/\\\0"):
            raise ValueError("attempt_id must be one directory name")
        require_integer(self.step, "step")
        if (
            not isinstance(self.files, tuple)
            or not self.files
            or not all(isinstance(f, CheckpointFile) for f in self.files)
        ):
            raise ValueError("a checkpoint needs a nonempty tuple of files")
        if len({file.relative_path for file in self.files}) != len(self.files):
            raise ValueError("duplicate checkpoint file")
        object.__setattr__(self, "metadata", object_copy(self.metadata))


def unique_fields(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate key in checkpoint manifest")
    return fields


def parse_manifest(data: bytes) -> CheckpointManifest:
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except RecursionError as exc:
        raise ValueError("excessive nesting in checkpoint manifest") from exc
    if not isinstance(value, dict) or not isinstance(value.get("files"), list):
        raise ValueError("expected a checkpoint manifest with a list of files")
    try:
        value["files"] = tuple(CheckpointFile(**entry) for entry in value["files"])
        return CheckpointManifest(**value)
    except TypeError as exc:
        raise ValueError("invalid checkpoint manifest fields") from exc


@contextmanager
def directory(path: Path, parent: int | None = None) -> Iterator[int]:
    """Keep the directory open through publication. Never follow a link, even for an intermediate component."""
    with ExitStack() as stack:
        for name in path.parts:
            if name == "..":
                raise ValueError(f"invalid checkpoint directory: {path}")
            parent = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
            stack.callback(os.close, parent)
        if parent is None:
            raise ValueError("missing checkpoint directory")
        yield parent


def regular_file(parent: int, name: str) -> BufferedReader:
    descriptor = open_plain(name, parent)
    if descriptor is None:
        raise ValueError(f"expected a regular checkpoint file: {name}")
    return open(descriptor, "rb")


def check_files(attempt_dir: Path, root: int, manifest: CheckpointManifest) -> None:
    if attempt_dir.name != manifest.attempt_id or attempt_dir.parent.name != str(manifest.step):
        raise ValueError("checkpoint step or attempt_id does not match the directory")
    for entry in manifest.files:
        path = Path(entry.relative_path)
        with directory(path.parent, root) as parent, regular_file(parent, path.name) as file:
            size = os.fstat(file.fileno()).st_size
            if size != entry.size_bytes:
                raise ValueError(f"wrong size for checkpoint file {path}")
            if path.suffix == ".safetensors":
                # Check the length prefix against the actual file before allocating anything based on it.
                prefix = os.pread(file.fileno(), 9, 0)
                length = int.from_bytes(prefix[:8], "little")
                if prefix[8:] != b"{" or not 2 <= length <= size - 8:
                    raise ValueError(f"invalid safetensors header length for {path}")
            if hashlib.file_digest(file, "sha256").hexdigest() != entry.sha256:
                raise ValueError(f"wrong sha256 for checkpoint file {path}")


def write_checkpoint_atomic(attempt_dir: Path, manifest: CheckpointManifest) -> Path:
    """Publish an already saved attempt, returning its manifest path. A second writer gets FileExistsError.

    The producer must sync the shard contents and any new ancestors of the attempt directory. This writer
    syncs the shard directories before publication. As for a local training job's result, a hard link
    publishes a complete file atomically without overwriting another writer's result.
    """
    try:
        data = json.dumps(asdict(manifest), separators=(",", ":"), allow_nan=False).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("excessive nesting in checkpoint manifest") from exc
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError("checkpoint manifest exceeds 16 MiB")
    with directory(attempt_dir) as root:
        temporary = f".manifest.{uuid4().hex}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=root)
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            check_files(attempt_dir, root, manifest)
            # A file sync does not persist its name. Sync each directory once, children before parents.
            parents = {parent for entry in manifest.files for parent in Path(entry.relative_path).parents}
            for parent in sorted(parents, key=lambda path: len(path.parts), reverse=True):
                with directory(parent, root) as parent_fd:
                    os.fsync(parent_fd)
            os.link(temporary, MANIFEST_NAME, src_dir_fd=root, dst_dir_fd=root, follow_symlinks=False)
        finally:
            os.unlink(temporary, dir_fd=root)
        os.fsync(root)
    return attempt_dir / MANIFEST_NAME


def verify_checkpoint(attempt_dir: Path) -> CheckpointManifest:
    """Read the marker and check the current bytes of every listed file. Invalid data raises ValueError.

    Filesystem errors, including inaccessible directories, propagate as OSError. A caller may resume only on success.
    """
    with directory(attempt_dir) as root:
        with regular_file(root, MANIFEST_NAME) as file:
            size = os.fstat(file.fileno()).st_size
            if size > MAX_MANIFEST_BYTES:
                raise ValueError("checkpoint manifest exceeds 16 MiB")
            manifest = parse_manifest(file.read(size))
        check_files(attempt_dir, root, manifest)
    return manifest
