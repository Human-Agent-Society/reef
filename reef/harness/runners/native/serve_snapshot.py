"""The source tree and release record used when a native harness restarts."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reef.harness.runners.native.artifact_client import ArtifactClient, ArtifactClientError
from reef.harness.runners.native.serve_types import (
    HARNESS_SNAPSHOT_FILE,
    SOURCE_DIR,
    ServeError,
    read_artifact_info,
    read_source,
    tree_of,
)
from reef.harness.tree.tree import HarnessTree


@dataclass(frozen=True)
class BootSnapshot:
    """Tree for the first mount. Only a fetch supplies a manifest to persist after the mount succeeds."""

    tree: HarnessTree
    artifact_id: str | None
    parent: str | None
    manifest: Mapping[str, Any] | None


def boot_snapshot(dest: Path, client: ArtifactClient) -> BootSnapshot:
    """Prefer the stored source when its checksum still agrees with the release record."""
    artifact_info = read_artifact_info(dest)
    artifact_id = str(artifact_info["artifact_id"]) if artifact_info.get("artifact_id") else None
    parent = str(artifact_info["parent_artifact_id"]) if artifact_info.get("parent_artifact_id") else None
    stored = read_source(dest) if artifact_id is not None else None
    checksum = artifact_info.get("tree_checksum")
    if stored is not None and checksum is not None and checksum != stored.checksum():
        # A stop between the two renames of ``install_snapshot`` left the tree of another artifact.
        stored = None
    manifest: Mapping[str, Any] | None = None
    if stored is None:
        # Nothing mounted here yet: the head's source tree, which the boot mount stores for the next start.
        try:
            manifest = client.fetch(artifact_id)
        except ArtifactClientError as exc:
            raise ServeError(f"no source tree under {dest / SOURCE_DIR} and Reef answered none: {exc}") from exc
        stored = tree_of(manifest)
        artifact_id = str(manifest["artifact_id"])
        parent = None if manifest.get("parent_artifact_id") is None else str(manifest["parent_artifact_id"])
    return BootSnapshot(stored, artifact_id, parent, manifest)


def install_snapshot(dest: Path, tree: HarnessTree, manifest: Mapping[str, Any]) -> None:
    """What a restart boots from: the snapshot's source tree under ``source/`` and the snapshot file naming it."""
    staging = dest / f".{SOURCE_DIR}.part"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    tree.write(staging)
    # The record of an earlier Reef has no checksum. It gets the one of its tree before that tree goes, so that a
    # stop between the two renames below is seen. When this write fails, nothing is replaced.
    installed = read_artifact_info(dest)
    if installed and installed.get("tree_checksum") is None:
        installed_tree = read_source(dest)
        if installed_tree is not None:
            write_record(dest, {**installed, "tree_checksum": installed_tree.checksum()}).replace(
                dest / HARNESS_SNAPSHOT_FILE
            )
    record = {
        "artifact_id": manifest.get("artifact_id"),
        "parent_artifact_id": manifest.get("parent_artifact_id"),
        "installed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tree_checksum": tree.checksum(),
    }
    # Both are written in full first, so a full disk does not leave a new source under the name of the old artifact.
    staged_record = write_record(dest, record)
    shutil.rmtree(dest / SOURCE_DIR, ignore_errors=True)
    staging.rename(dest / SOURCE_DIR)
    staged_record.replace(dest / HARNESS_SNAPSHOT_FILE)


def write_record(dest: Path, record: Mapping[str, Any]) -> Path:
    """Write ``record`` in full beside the snapshot file, and return the path that the caller renames onto it."""
    staged_record = dest / f"{HARNESS_SNAPSHOT_FILE}.part"
    staged_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return staged_record
