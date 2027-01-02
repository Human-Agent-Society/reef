"""Lay out several component artifacts as one local multi-component snapshot."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path

from reef.artifact.artifact import Artifact, ArtifactPublicationError
from reef.core.components import COMPONENTS_METADATA_KEY, ComponentEntry, SnapshotComponents
from reef.core.snapshot import LOCAL_SNAPSHOT_PREFIX, SnapshotRef

#: The most bytes of one request to copy.
COPY_RANGE_BYTES = 1 << 30


def copy_file(source: str, destination: str) -> None:
    """``shutil.copy2``, without moving the bytes where the file system can share them between two files, such as XFS
    and Btrfs, or copy them on its server, such as NFS. A later edit of one file changes nothing in the other."""
    if not share_bytes(source, destination):
        shutil.copy2(source, destination)
        return
    shutil.copystat(source, destination)


def share_bytes(source: str, destination: str) -> bool:
    """Make the new file ``destination`` of the bytes of the regular file ``source`` with ``copy_file_range``; return
    whether it holds them all. Otherwise ``destination`` can be there with a part."""
    # A file without a size can still have bytes, as in /proc.
    if sys.platform != "linux" or not os.path.isfile(source) or not os.path.getsize(source):
        return False
    try:
        with open(source, "rb") as read, open(destination, "xb") as written:
            size, copied = os.fstat(read.fileno()).st_size, 0
            while count := os.copy_file_range(read.fileno(), written.fileno(), COPY_RANGE_BYTES):
                copied += count
            return copied >= size
    except OSError:
        # Two file systems, or one without the call. ``copy2`` names any other fault.
        return False


def link_or_copy(source: str, destination: str) -> None:
    """Hard-link an immutable published file into another tree; copy when the filesystem refuses.

    A symlink in the source resolves first: a plain link on Linux would link
    the symlink itself, and the tree would then carry a link into the cache.
    """
    try:
        os.link(os.path.realpath(source), destination)
    except OSError:
        copy_file(source, destination)


def link_immutable_or_copy(source: str, destination: str) -> None:
    """Hard-link read-only regular files and copy writable files or symlinks.

    Materialized LFS objects are stored read-only (``0o444``), so linking them preserves inode identity without
    exposing mutable caller files to aliasing.
    """
    status = os.lstat(source)
    if stat.S_ISREG(status.st_mode) and (status.st_mode & 0o222) == 0:
        link_or_copy(source, destination)
    else:
        copy_file(source, destination)


def compose_snapshot(components: Mapping[str, Artifact], *, directory: Path) -> Artifact:
    """Place each component's files under ``directory/<name>`` and describe them in a manifest.

    Stored files are immutable, so a carried-forward component is
    hard-linked rather than copied where the filesystem allows; a component
    whose source has no directory yet (a default start that seeded nothing for
    it) composes as an empty directory. The result is a process-local
    view of those components, with no content identity of its own.
    Every component keeps its independently allocated ``artifact_id``, including
    an unpublished component. Each
    component keeps its own metadata in the manifest; a component's
    snapshot-level manifest key, if it was itself a flat snapshot, is not nested.
    """
    if len(components) < 2:
        raise ArtifactPublicationError("a composed snapshot binds at least two components")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    entries: dict[str, ComponentEntry] = {}
    for name, component in components.items():
        source = component.materialize()
        if source.local_path is None:
            raise ArtifactPublicationError(f"component {name!r} has no local content to compose")
        metadata = {key: value for key, value in source.metadata.items() if key != COMPONENTS_METADATA_KEY}
        # Composition changes the layout, never the identity of its components.
        carried = source.artifact_id
        entries[name] = ComponentEntry(metadata=metadata, artifact_id=carried)
        try:
            if source.local_path.is_dir():
                shutil.copytree(source.local_path, directory / name, copy_function=link_or_copy)
            else:
                (directory / name).mkdir()
        except OSError as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise ArtifactPublicationError(
                f"failed to compose component {name!r} from {source.local_path}: {exc}"
            ) from exc
    manifest = SnapshotComponents(entries)
    return Artifact(
        SnapshotRef(revision=f"{LOCAL_SNAPSHOT_PREFIX}{uuid.uuid4().hex}", parent_revision=None),
        None,
        local_path=directory,
        metadata={COMPONENTS_METADATA_KEY: manifest.to_dict()},
    )


__all__ = ["compose_snapshot", "copy_file", "link_immutable_or_copy", "link_or_copy"]
