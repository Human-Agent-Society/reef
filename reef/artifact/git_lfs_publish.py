"""Materialization, publication, and snapshot commit helper for ``GitLFSRepositoryBackend``.

Split out from ``reef.artifact.git_lfs`` with zero back-references.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path

from reef.artifact.artifact import (
    MANIFEST_FILE,
    Artifact,
    ArtifactConflictError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    artifact_components,
)
from reef.artifact.backend import StoredFiles
from reef.artifact.composite import link_or_copy
from reef.artifact.git_lfs_contents import CONTENT_DIRECTORY, ArtifactManifest, GitLFSContents, materialized_metadata
from reef.artifact.git_lfs_workspace import LFS_ATTRIBUTES, GitWorkspace, RefLayout, write_fresh
from reef.core.snapshot import SnapshotRef


class GitLFSPublishHost(ABC):
    """Repository state and hooks that ``GitLFSPublisher`` uses on its backend.

    Values: ``refs`` names the Git ref layout for ``ref_name``; ``ref_name`` is the scenario's Git ref name.
    ``cache_dir`` is the writable local directory used for materialized snapshot checkouts. ``_workspace``,
    ``_manifest``, and ``contents`` are initialized before any publisher method runs and share the same repository
    identity.

    Purpose: decouple ``GitLFSPublisher`` from ``GitLFSRepositoryBackend`` without mixin inheritance.
    """

    refs: RefLayout
    ref_name: str
    cache_dir: Path
    _workspace: GitWorkspace
    _manifest: ArtifactManifest
    contents: GitLFSContents

    @abstractmethod
    def stored_snapshot(self, commit: str) -> Artifact:
        """Return the ``Artifact`` recorded at local Git ``commit`` with metadata and without files."""

    @abstractmethod
    def bind_artifact_ids(self, snapshot: Artifact, *, uploads_lfs: bool = True) -> None:
        """Push binding refs for previously unbound artifact IDs and verify existing bindings."""

    @abstractmethod
    def artifact_ref_name(self, artifact_id: str) -> str:
        """Return the Git ref name that holds ``artifact_id``."""

    @abstractmethod
    def resolve_snapshot(self, revision: str) -> SnapshotRef:
        """Return the ``SnapshotRef`` for ``revision``."""


class GitLFSPublisher:
    """Materialization, publication, sparse checkout, and commit operations for ``GitLFSRepositoryBackend``.

    Values: ``host`` is the ``GitLFSPublishHost`` that owns the workspace, manifest reader, content store, and cache
    directory.

    Purpose: ``GitLFSRepositoryBackend.publisher``.
    """

    def __init__(self, host: GitLFSPublishHost) -> None:
        self.host = host

    def materialize(self, ref: SnapshotRef) -> Artifact:
        destination = self.host.cache_dir / ref.revision
        if destination.is_dir():
            return Artifact(ref, None, local_path=destination, metadata=materialized_metadata(destination))
        temporary = Path(tempfile.mkdtemp(prefix=f".{ref.revision}-", dir=self.host.cache_dir))
        checkout = temporary / "artifact"
        try:
            self.host._workspace.clone_for_materialize(checkout, ref.revision)
            git_metadata = checkout / ".git"
            if git_metadata.is_dir():
                shutil.rmtree(git_metadata)
            else:
                git_metadata.unlink(missing_ok=True)
            try:
                checkout.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
        except ArtifactPublicationError as exc:
            raise ArtifactMaterializationError(f"failed to materialize artifact {ref.revision}: {exc}") from exc
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        if not destination.is_dir():
            raise ArtifactMaterializationError(f"artifact cache was not created: {ref.revision}")
        return Artifact(ref, None, local_path=destination, metadata=materialized_metadata(destination))

    def materialize_component(self, ref: SnapshotRef, name: str) -> Artifact:
        """The component ``name`` of the snapshot ``ref`` from a sparse checkout of its directory: the LFS objects
        of the other components are not fetched. A snapshot that is local as a whole, or that holds one component,
        answers from its whole checkout."""
        with self.host._workspace.lock:
            self.host._workspace.fetch_version(ref.revision)
            snapshot = self.host.stored_snapshot(ref.revision)
        manifest = snapshot.components
        if (self.host.cache_dir / ref.revision).is_dir() or manifest is None or manifest.single:
            return self.materialize(ref).component(name)
        if name not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {name!r}")
        destination = self.host.cache_dir / f"{ref.revision}.{name}"
        if not destination.is_dir():
            temporary = Path(tempfile.mkdtemp(prefix=f".{ref.revision}-", dir=self.host.cache_dir))
            try:
                self.host._workspace.clone_for_materialize(temporary / "artifact", ref.revision, (f"{name}/",))
                # Git keeps no directory for a component with no file.
                (temporary / "artifact" / name).mkdir(exist_ok=True)
                try:
                    (temporary / "artifact" / name).rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
            except ArtifactPublicationError as exc:
                raise ArtifactMaterializationError(
                    f"failed to materialize component {name!r} of {ref.revision}: {exc}"
                ) from exc
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
        return Artifact(
            snapshot.ref,
            None,
            local_path=destination,
            metadata=manifest.entries[name].metadata,
            artifact_id=manifest.artifact_ids(ref.revision)[name],
        )

    def materialize_component_files(
        self, ref: SnapshotRef, name: str | None, paths: tuple[str, ...] | None
    ) -> Artifact:
        """The component ``name`` of the snapshot ``ref`` (the snapshot itself when it is flat) from a sparse
        checkout of the files ``paths`` alone: no other file, and no other LFS object, is fetched. ``paths`` None is
        ``materialize_component``. A snapshot that is local as a whole answers from its whole checkout."""
        if paths is None:
            return self.materialize(ref) if name is None else self.materialize_component(ref, name)
        with self.host._workspace.lock:
            self.host._workspace.fetch_version(ref.revision)
            snapshot = self.host.stored_snapshot(ref.revision)
        if (self.host.cache_dir / ref.revision).is_dir():
            return self.materialize(ref) if name is None else self.materialize_component(ref, name)
        manifest = snapshot.components
        component = None if manifest is None or manifest.single else name
        if manifest is not None and component is not None and component not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {component!r}")
        if manifest is not None and not manifest.single and component is None:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds several components: name one")
        prefix = "" if component is None else f"{component}/"
        digest = hashlib.sha256("\0".join((prefix, *paths)).encode()).hexdigest()[:16]
        destination = self.host.cache_dir / f"{ref.revision}.files-{digest}"
        if not destination.is_dir():
            temporary = Path(tempfile.mkdtemp(prefix=f".{ref.revision}-", dir=self.host.cache_dir))
            try:
                checkout = temporary / "artifact"
                if paths:
                    self.host._workspace.clone_for_materialize(
                        checkout, ref.revision, tuple(f"{prefix}{path}" for path in paths)
                    )
                # Git keeps no directory for a component whose named files are all missing.
                (checkout / prefix).mkdir(parents=True, exist_ok=True)
                shutil.rmtree(checkout / ".git", ignore_errors=True)
                try:
                    (checkout / prefix).rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
            except ArtifactPublicationError as exc:
                raise ArtifactMaterializationError(
                    f"failed to materialize files {list(paths)} of {ref.revision}: {exc}"
                ) from exc
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
        if manifest is None or component is None:
            return Artifact(snapshot.ref, None, local_path=destination, metadata=snapshot.storage_metadata)
        return Artifact(
            snapshot.ref,
            None,
            local_path=destination,
            metadata=manifest.entries[component].metadata,
            artifact_id=manifest.artifact_ids(ref.revision)[component],
        )

    def publish(
        self,
        artifact: Artifact,
        *,
        expected_parent: SnapshotRef,
        advance_head: bool = True,
    ) -> SnapshotRef:
        if artifact.local_path is None or not artifact.local_path.is_dir():
            raise ArtifactPublicationError("artifact ref must contain an existing local artifact directory")
        with self.host._workspace.lock:
            current = self.host._workspace.ls_remote(self.host.ref_name)
            if current != expected_parent.revision:
                raise ArtifactConflictError(
                    f"repository is at {current}, not expected parent {expected_parent.revision}"
                )
            files = {
                ".gitattributes": LFS_ATTRIBUTES,
                MANIFEST_FILE: ArtifactManifest.text(
                    parent_revision=expected_parent.revision,
                    source={"kind": "training"},
                    metadata=artifact.storage_metadata,
                ),
            }
            paths = tuple(path for path in self.host._workspace.source_files(artifact.local_path) if path not in files)
            linked = any((artifact.local_path / path).is_symlink() for path in paths)
            if linked:
                # A symlinked tree is published by its targets' bytes, which only a copy into the work tree resolves.
                self.host._workspace.checkout(expected_parent.revision)
                self.host._workspace.replace_tree(artifact.local_path)
                for path, text in files.items():
                    write_fresh(self.host._workspace.clone_dir / path, text)
                commit = self.host._workspace.commit("publish artifact")
            else:
                commit = self.host._workspace.commit_files(
                    artifact.local_path,
                    paths,
                    parent=expected_parent.revision,
                    carried_from=self.host.cache_dir / expected_parent.revision,
                    files=files,
                    message="publish artifact",
                )
            with self.host._workspace.writing_objects():
                self.push_snapshot(commit, expected_parent, advance_head)
            if not linked:
                self.cache_snapshot(commit, artifact.local_path, paths, files)
            return self.host._manifest.snapshot(commit)

    def push_snapshot(
        self, commit: str, expected_parent: SnapshotRef, advance_head: bool, *, uploads_lfs: bool = True
    ) -> None:
        """Bind the artifact IDs of the local snapshot ``commit`` and push it: to the scenario's ref when
        ``advance_head``, else under the snapshots namespace. The caller holds the workspace lock, and
        ``uploads_lfs`` is as for ``GitWorkspace.push``."""
        self.host.bind_artifact_ids(self.host.stored_snapshot(commit), uploads_lfs=uploads_lfs)
        if not advance_head:
            # A pending snapshot lives under the snapshots namespace; the scenario's ref and the head stay put.
            self.host._workspace.push(f"+{commit}:{self.host.refs.snapshot(commit)}", uploads_lfs=uploads_lfs)
            return
        try:
            self.host._workspace.force_push_with_lease(
                f"--force-with-lease={self.host.ref_name}:{expected_parent.revision}",
                f"{commit}:{self.host.ref_name}",
                uploads_lfs=uploads_lfs,
            )
        except ArtifactPublicationError as exc:
            current = self.host._workspace.ls_remote(self.host.ref_name)
            if current != expected_parent.revision:
                raise ArtifactConflictError(f"repository advanced from {expected_parent.revision}") from exc
            raise

    def publish_parts(
        self,
        parts: Mapping[str | None, StoredFiles],
        *,
        metadata: Mapping[str, object],
        expected_parent: SnapshotRef,
        advance_head: bool,
    ) -> SnapshotRef:
        """Commit the trees of the named files as the child of ``expected_parent`` and push the commit.

        The commit points at the Git trees and LFS pointers that the remote holds already. This clone fetches the
        commits of those trees, not their LFS objects, and it uploads none: the push of the content
        (``GitLFSContents.store``), or of the snapshot that bound an artifact, uploaded them before its ref moved. A
        component's tree is carried byte for byte. At the root of a flat snapshot, the backend's own two files
        replace files of their names, as ``publish`` does. From the read of the trees to the push, the objects
        lock is held shared, so a reclamation does not take the objects of content discarded meanwhile.
        """
        with self.host._workspace.lock, self.host._workspace.writing_objects():
            trees: dict[str | None, str | None] = {}
            removed: list[str] = []
            for directory, part in parts.items():
                trees[directory], flat_snapshot = self.stored_tree(part)
                if flat_snapshot and directory is not None:
                    # The root of a flat snapshot holds the backend's own two files, which are no files of it.
                    removed.extend(f"{directory}/{path}" for path in (".gitattributes", MANIFEST_FILE))
            commit = self.host._workspace.commit_trees(
                trees,
                parent=expected_parent.revision,
                files={
                    ".gitattributes": LFS_ATTRIBUTES,
                    MANIFEST_FILE: ArtifactManifest.text(
                        parent_revision=expected_parent.revision,
                        source={"kind": "training"},
                        metadata=metadata,
                    ),
                },
                removed=removed,
                message="publish artifact",
            )
            self.push_snapshot(commit, expected_parent, advance_head, uploads_lfs=False)
            return self.host._manifest.snapshot(commit)

    def stored_tree(self, files: StoredFiles) -> tuple[str | None, bool]:
        """The fetched Git tree of ``files``, or None for no file, and whether it is the root of a flat snapshot,
        which also holds the backend's own two files."""
        if files.content is not None:
            content = self.host.contents.commit(files.content)
            self.host._workspace.git("fetch", "origin", content)
            holds_files = bool(self._workspace_git("ls-tree", content, CONTENT_DIRECTORY))
            return (f"{content}:{CONTENT_DIRECTORY}" if holds_files else None), False
        artifact_id = str(files.artifact_id)
        commit = self.host._workspace.ls_remote(self.host.artifact_ref_name(artifact_id))
        if commit is None:
            raise ArtifactNotFoundError(f"repository has no artifact {artifact_id!r}")
        self.host._workspace.git("fetch", "origin", commit)
        snapshot = self.host.stored_snapshot(commit)
        components = artifact_components(snapshot)
        if artifact_id not in components:
            raise ArtifactNotFoundError(f"storage snapshot does not contain artifact {artifact_id!r}")
        component = components[artifact_id]
        manifest = snapshot.components
        if component is None or manifest is None or manifest.single:
            return f"{commit}^{{tree}}", True
        # Git keeps no directory for a component with no file.
        if not self.host._workspace.git("ls-tree", commit, component):
            return None, False
        return f"{commit}:{component}", False

    def _workspace_git(self, *args: str) -> str:
        return self.host._workspace.git(*args)

    def cache_snapshot(self, revision: str, source: Path, paths: Sequence[str], files: Mapping[str, str]) -> None:
        """Fill a just-published snapshot's cache entry from the staged tree it was committed from.

        The staged files hold the committed bytes, so the entry links them
        instead of cloning the snapshot and pulling its LFS objects back. An
        entry that cannot be filled is cloned by the first ``materialize``.
        """
        destination = self.host.cache_dir / revision
        if destination.is_dir():
            return
        temporary = Path(tempfile.mkdtemp(prefix=f".{revision}-", dir=self.host.cache_dir))
        tree = temporary / "artifact"
        try:
            tree.mkdir()
            for path in paths:
                (tree / path).parent.mkdir(parents=True, exist_ok=True)
                link_or_copy(str(source / path), str(tree / path))
            for path, text in files.items():
                (tree / path).write_text(text, encoding="utf-8")
            tree.rename(destination)
        except OSError:
            pass
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def commit_snapshot(self, ref: SnapshotRef, *, expected_parent: SnapshotRef) -> None:
        with self.host._workspace.lock:
            staged = self.host.resolve_snapshot(ref.revision)
            if staged != ref or ref.parent_revision != expected_parent.revision:
                raise ArtifactPublicationError("committed snapshot differs from its staged identity or parent")
            current = self.host._workspace.ls_remote(self.host.ref_name)
            if current == ref.revision:
                return
            if current != expected_parent.revision:
                raise ArtifactConflictError("repository head changed before the staged snapshot was committed")
            try:
                # The push of the staged snapshot uploaded its objects, and the clone may hold none of them.
                self.host._workspace.force_push_with_lease(
                    f"--force-with-lease={self.host.ref_name}:{expected_parent.revision}",
                    f"{ref.revision}:{self.host.ref_name}",
                    uploads_lfs=False,
                )
            except ArtifactPublicationError as exc:
                current = self.host._workspace.ls_remote(self.host.ref_name)
                if current == ref.revision:
                    return
                if current != expected_parent.revision:
                    raise ArtifactConflictError("repository head changed while committing a staged snapshot") from exc
                raise


__all__ = ["GitLFSPublishHost", "GitLFSPublisher"]
