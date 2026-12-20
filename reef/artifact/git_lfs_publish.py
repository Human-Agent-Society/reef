"""Materialization, publication, and snapshot commit mixin for ``GitLFSRepositoryBackend``.

Split out from ``reef.artifact.git_lfs`` with zero back-references.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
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
from reef.artifact.backend import RepositoryBackend, StoredFiles
from reef.artifact.composite import link_or_copy
from reef.artifact.git_lfs_contents import CONTENT_DIRECTORY, ArtifactManifest, GitLFSContents, materialized_metadata
from reef.artifact.git_lfs_workspace import LFS_ATTRIBUTES, GitWorkspace, RefLayout, write_fresh
from reef.core.snapshot import SnapshotRef


class _GitLFSPublishBase(RepositoryBackend):
    """Typed attributes and hooks that ``GitLFSRepositoryBackend`` provides to ``GitLFSPublishMixin``.

    Invariants required of any concrete subclass:
    - ``refs`` names the Git ref layout for ``ref_name``; ``ref_name`` is a non-empty Git ref suffix.
    - ``cache_dir`` exists as a writable local directory used for materialized snapshot checkouts.
    - ``_workspace``, ``_manifest``, and ``contents`` are initialized before any mixin method runs and share
      the same repository identity.

    Hook contracts (implemented by ``GitLFSRepositoryBackend``; never instantiated alone):
    - ``stored_snapshot(commit)`` returns the ``Artifact`` recorded at local Git ``commit`` (fetched or
      newly created), with its metadata and without its files. It validates only the outer manifest and metadata mapping;
      component validation runs lazily when ``Artifact.components`` is read. Raises
      ``ArtifactSourceError`` for invalid manifest or outer metadata structure, ``ValueError`` for
      invalid snapshot or ``artifact_id`` values, and ``ArtifactPublicationError`` when reading
      ``commit`` locally fails.
    - ``bind_artifact_ids(snapshot, *, uploads_lfs=True)`` pushes binding refs only for previously
      unbound artifact IDs (forwarding ``uploads_lfs``) and fetches and compares existing bindings
      without pushing. Callers push the snapshot separately to upload its LFS objects.
    - ``artifact_ref_name(artifact_id)`` returns the Git ref name that holds ``artifact_id``.
    """

    refs: RefLayout
    ref_name: str
    cache_dir: Path
    _workspace: GitWorkspace
    _manifest: ArtifactManifest
    contents: GitLFSContents

    def stored_snapshot(self, commit: str) -> Artifact:
        raise NotImplementedError

    def bind_artifact_ids(self, snapshot: Artifact, *, uploads_lfs: bool = True) -> None:
        raise NotImplementedError

    def artifact_ref_name(self, artifact_id: str) -> str:
        raise NotImplementedError


class GitLFSPublishMixin(_GitLFSPublishBase):
    """Materialization, publication, sparse checkout, and commit methods for ``GitLFSRepositoryBackend``.

    Intended solely as a mixin ahead of ``RepositoryBackend`` in ``GitLFSRepositoryBackend``'s MRO, which
    supplies every attribute and hook declared on ``_GitLFSPublishBase``. Methods read from ``cache_dir``
    and ``contents``, and mutate remote refs only through ``_workspace`` on publish or commit.
    """

    def materialize(self, ref: SnapshotRef) -> Artifact:
        destination = self.cache_dir / ref.revision
        if destination.is_dir():
            return Artifact(ref, None, local_path=destination, metadata=materialized_metadata(destination))
        temporary = Path(tempfile.mkdtemp(prefix=f".{ref.revision}-", dir=self.cache_dir))
        checkout = temporary / "artifact"
        try:
            self._workspace.clone_for_materialize(checkout, ref.revision)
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
        with self._workspace.lock:
            self._workspace.fetch_version(ref.revision)
            snapshot = self.stored_snapshot(ref.revision)
        manifest = snapshot.components
        if (self.cache_dir / ref.revision).is_dir() or manifest is None or manifest.single:
            return self.materialize(ref).component(name)
        if name not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {name!r}")
        destination = self.cache_dir / f"{ref.revision}.{name}"
        if not destination.is_dir():
            temporary = Path(tempfile.mkdtemp(prefix=f".{ref.revision}-", dir=self.cache_dir))
            try:
                self._workspace.clone_for_materialize(temporary / "artifact", ref.revision, (f"{name}/",))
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
            return super().materialize_component_files(ref, name, paths)
        with self._workspace.lock:
            self._workspace.fetch_version(ref.revision)
            snapshot = self.stored_snapshot(ref.revision)
        if (self.cache_dir / ref.revision).is_dir():
            return super().materialize_component_files(ref, name, paths)
        manifest = snapshot.components
        component = None if manifest is None or manifest.single else name
        if manifest is not None and component is not None and component not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {component!r}")
        if manifest is not None and not manifest.single and component is None:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds several components: name one")
        prefix = "" if component is None else f"{component}/"
        digest = hashlib.sha256("\0".join((prefix, *paths)).encode()).hexdigest()[:16]
        destination = self.cache_dir / f"{ref.revision}.files-{digest}"
        if not destination.is_dir():
            temporary = Path(tempfile.mkdtemp(prefix=f".{ref.revision}-", dir=self.cache_dir))
            try:
                checkout = temporary / "artifact"
                if paths:
                    self._workspace.clone_for_materialize(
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
        with self._workspace.lock:
            current = self._workspace.ls_remote(self.ref_name)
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
            paths = tuple(path for path in self._workspace.source_files(artifact.local_path) if path not in files)
            linked = any((artifact.local_path / path).is_symlink() for path in paths)
            if linked:
                # A symlinked tree is published by its targets' bytes, which only a copy into the work tree resolves.
                self._workspace.checkout(expected_parent.revision)
                self._workspace.replace_tree(artifact.local_path)
                for path, text in files.items():
                    write_fresh(self._workspace.clone_dir / path, text)
                commit = self._workspace.commit("publish artifact")
            else:
                commit = self._workspace.commit_files(
                    artifact.local_path,
                    paths,
                    parent=expected_parent.revision,
                    carried_from=self.cache_dir / expected_parent.revision,
                    files=files,
                    message="publish artifact",
                )
            with self._workspace.writing_objects():
                self.push_snapshot(commit, expected_parent, advance_head)
            if not linked:
                self._cache_snapshot(commit, artifact.local_path, paths, files)
            return self._manifest.snapshot(commit)

    def push_snapshot(
        self, commit: str, expected_parent: SnapshotRef, advance_head: bool, *, uploads_lfs: bool = True
    ) -> None:
        """Bind the artifact IDs of the local snapshot ``commit`` and push it: to the scenario's ref when
        ``advance_head``, else under the snapshots namespace. The caller holds the workspace lock, and
        ``uploads_lfs`` is as for ``GitWorkspace.push``."""
        self.bind_artifact_ids(self.stored_snapshot(commit), uploads_lfs=uploads_lfs)
        if not advance_head:
            # A pending snapshot lives under the snapshots namespace; the scenario's ref and the head stay put.
            self._workspace.push(f"+{commit}:{self.refs.snapshot(commit)}", uploads_lfs=uploads_lfs)
            return
        try:
            self._workspace.force_push_with_lease(
                f"--force-with-lease={self.ref_name}:{expected_parent.revision}",
                f"{commit}:{self.ref_name}",
                uploads_lfs=uploads_lfs,
            )
        except ArtifactPublicationError as exc:
            current = self._workspace.ls_remote(self.ref_name)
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
        with self._workspace.lock, self._workspace.writing_objects():
            trees: dict[str | None, str | None] = {}
            removed: list[str] = []
            for directory, part in parts.items():
                trees[directory], flat_snapshot = self.stored_tree(part)
                if flat_snapshot and directory is not None:
                    # The root of a flat snapshot holds the backend's own two files, which are no files of it.
                    removed.extend(f"{directory}/{path}" for path in (".gitattributes", MANIFEST_FILE))
            commit = self._workspace.commit_trees(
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
            return self._manifest.snapshot(commit)

    def stored_tree(self, files: StoredFiles) -> tuple[str | None, bool]:
        """The fetched Git tree of ``files``, or None for no file, and whether it is the root of a flat snapshot,
        which also holds the backend's own two files."""
        if files.content is not None:
            content = self.contents.commit(files.content)
            self._workspace.git("fetch", "origin", content)
            holds_files = bool(self._workspace.git("ls-tree", content, CONTENT_DIRECTORY))
            return (f"{content}:{CONTENT_DIRECTORY}" if holds_files else None), False
        artifact_id = str(files.artifact_id)
        commit = self._workspace.ls_remote(self.artifact_ref_name(artifact_id))
        if commit is None:
            raise ArtifactNotFoundError(f"repository has no artifact {artifact_id!r}")
        self._workspace.git("fetch", "origin", commit)
        snapshot = self.stored_snapshot(commit)
        components = artifact_components(snapshot)
        if artifact_id not in components:
            raise ArtifactNotFoundError(f"storage snapshot does not contain artifact {artifact_id!r}")
        component = components[artifact_id]
        manifest = snapshot.components
        if component is None or manifest is None or manifest.single:
            return f"{commit}^{{tree}}", True
        # Git keeps no directory for a component with no file.
        if not self._workspace.git("ls-tree", commit, component):
            return None, False
        return f"{commit}:{component}", False

    def _cache_snapshot(self, revision: str, source: Path, paths: Sequence[str], files: Mapping[str, str]) -> None:
        """Fill a just-published snapshot's cache entry from the staged tree it was committed from.

        The staged files hold the committed bytes, so the entry links them
        instead of cloning the snapshot and pulling its LFS objects back. An
        entry that cannot be filled is cloned by the first ``materialize``.
        """
        destination = self.cache_dir / revision
        if destination.is_dir():
            return
        temporary = Path(tempfile.mkdtemp(prefix=f".{revision}-", dir=self.cache_dir))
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
        with self._workspace.lock:
            staged = self.resolve_snapshot(ref.revision)
            if staged != ref or ref.parent_revision != expected_parent.revision:
                raise ArtifactPublicationError("committed snapshot differs from its staged identity or parent")
            current = self._workspace.ls_remote(self.ref_name)
            if current == ref.revision:
                return
            if current != expected_parent.revision:
                raise ArtifactConflictError("repository head changed before the staged snapshot was committed")
            try:
                # The push of the staged snapshot uploaded its objects, and the clone may hold none of them.
                self._workspace.force_push_with_lease(
                    f"--force-with-lease={self.ref_name}:{expected_parent.revision}",
                    f"{ref.revision}:{self.ref_name}",
                    uploads_lfs=False,
                )
            except ArtifactPublicationError as exc:
                current = self._workspace.ls_remote(self.ref_name)
                if current == ref.revision:
                    return
                if current != expected_parent.revision:
                    raise ArtifactConflictError("repository head changed while committing a staged snapshot") from exc
                raise
