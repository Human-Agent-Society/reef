from __future__ import annotations

import base64
import hashlib
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from reef.artifact.artifact import (
    ARTIFACT_ID_METADATA_KEY,
    MANIFEST_FILE,
    Artifact,
    ArtifactConflictError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
    artifact_components,
    content_metadata,
)
from reef.artifact.backend import ArtifactBackend, RepositoryBackend, RepositoryBackendContext, StoredFiles
from reef.artifact.composite import link_or_copy
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs_contents import (
    CONTENT_DIRECTORY,
    DISCARDED_SUFFIX,
    GitLFSContents,
    check_tools,
    manifest_metadata,
    manifest_snapshot,
    manifest_text,
    materialized_metadata,
    read_manifest,
    token_config,
)
from reef.artifact.git_lfs_workspace import (
    COMMIT_SHA,
    HUB_REFS,
    LFS_ATTRIBUTES,
    MAX_MANIFEST_CACHE,
    REEF_REFS,
    REF_LAYOUTS,
    GitWorkspace,
    LocalLFSObjects,
    RefLayout,
    encoded_scenario,
    local_directory,
    remove_workspace,
    write_fresh,
)
from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.core.snapshot import SnapshotRef

#: The most seconds of one check of a scenario's registration in the Git repository. Requests wait for it, so a remote
#: that does not answer gives an error and not an endless wait.
REGISTRATION_CHECK_TIMEOUT_SECONDS = 15.0


class GitLFSRepositoryBackend(RepositoryBackend):
    """The snapshots of one scenario in a Git LFS repository.

    The factory builds a backend for the scenario requested by a Repository. Its GitWorkspace
    (``_workspace``) opens the configured repository under the work directory. The GitLFSContents
    store (``contents``) shares that workspace, its lock and its checkout cache. Construction rejects
    a repository that contains refs from the other supported layout.

    Let ``encoded`` be the unpadded base64url encoding of the nonempty scenario name. In the
    workspace's ref layout ``refs``, the head ``ref_name`` is ``refs.scenario(encoded)``.
    The prefix ``artifact_ref_prefix`` is ``refs.fixed`` followed by ``artifacts/{encoded}/``.
    Each artifact binding appends the hexadecimal SHA-256 of the artifact ID's UTF-8 bytes.

    Registration returns the existing head if present. Otherwise it attempts to publish a parentless
    root and returns the winning head. Later publications descend from that root. A temporary cache
    failure after a push leaves the published snapshot available for a later checkout.
    """

    contents: GitLFSContents

    def __init__(
        self,
        scenario: str,
        repository: str | Path,
        *,
        work_dir: Path,
        cache_dir: Path,
        refs: RefLayout = REEF_REFS,
        git_config: Mapping[str, str] | None = None,
    ) -> None:
        check_tools()
        self._workspace = GitWorkspace(
            scenario=scenario,
            repository=repository,
            work_dir=work_dir,
            cache_dir=cache_dir,
            git_config=git_config,
            refs=refs,
        )
        encoded = self._workspace.encoded_scenario
        self.artifact_ref_prefix = f"{refs.fixed}artifacts/{encoded}/"
        self.ref_name = refs.scenario(encoded)
        self.verified_clone: tuple[int, int, int] | None = None
        self.scenario_root: str | None = None
        self.verified_snapshots: OrderedDict[str, None] = OrderedDict()
        self.contents = GitLFSContents(self._workspace)
        with self._workspace.lock:
            self._workspace.open_repository()
        other = HUB_REFS if refs == REEF_REFS else REEF_REFS
        if self._workspace.client.git("ls-remote", "origin", *other.patterns):
            raise ArtifactSourceError(
                f"artifact repository {self._workspace.repository} keeps its refs under {other.moving} and {other.fixed}; "
                "configure the storage.artifact-backend refs that match it"
            )

    @classmethod
    def factory(
        cls,
        repository: str | Path,
        *,
        work_dir: Path,
        cache_dir: Path,
        refs: RefLayout = REEF_REFS,
        git_config: Mapping[str, str] | None = None,
    ) -> GitLFSArtifactBackend:
        """A factory of scenario backends over one repository."""
        check_tools()
        return GitLFSArtifactBackend(
            cls,
            repository,
            work_dir=work_dir,
            cache_dir=cache_dir,
            refs=refs,
            git_config=git_config,
        )

    def resolve_snapshot(self, revision: str) -> SnapshotRef:
        selector = revision.removeprefix("git+lfs://")
        workspace = self._workspace
        with workspace.lock:
            try:
                # A selector is a ref name or object ID, never a fetch option or refspec.
                if selector.startswith(("-", "+")):
                    raise ArtifactNotFoundError(f"snapshot does not exist: {revision}")
                workspace.client.git("check-ref-format", "--allow-onelevel", selector)
                release = workspace.ls_remote(workspace.refs.snapshot(selector))
                fetched = workspace.fetch_version(release or selector)
                commit = workspace.client.git("--no-replace-objects", "rev-parse", "--verify", f"{fetched}^{{commit}}")
            except ArtifactPublicationError as exc:
                raise ArtifactNotFoundError(f"snapshot does not exist: {revision}") from exc
            self.require_scenario_snapshot(commit)
            return self.local_snapshot(commit)

    def require_scenario_snapshot(self, commit: str) -> None:
        """Authorize a commit before reading its manifest, checkout, or cached files."""
        missing = f"snapshot does not exist in this scenario: {commit}"
        if not COMMIT_SHA.fullmatch(commit):
            raise ArtifactNotFoundError(missing)
        workspace = self._workspace
        with workspace.lock:
            try:
                info = workspace.clone_dir.stat()
            except FileNotFoundError:
                identity = None
            else:
                identity = (info.st_dev, info.st_ino, info.st_ctime_ns)
            if identity != self.verified_clone:
                self.verified_clone = identity
                self.scenario_root = None
                self.verified_snapshots.clear()
            if commit in self.verified_snapshots:
                self.verified_snapshots.move_to_end(commit)
                return

            roots = self.snapshot_roots(commit)
            if self.scenario_root is None:
                head = workspace.ls_remote_many((self.ref_name,)).get(self.ref_name)
                if head is None:
                    raise ArtifactNotFoundError(missing)
                root = self.snapshot_roots(head)
                if not COMMIT_SHA.fullmatch(root):
                    raise ArtifactNotFoundError(missing)
                # The root is fixed for the registration, even as the head advances.
                self.scenario_root = root
            # Pending and older snapshots share the root even when neither is an ancestor of the current head.
            if roots != self.scenario_root:
                raise ArtifactNotFoundError(missing)
            self.verified_snapshots[commit] = None
            if len(self.verified_snapshots) > MAX_MANIFEST_CACHE:
                self.verified_snapshots.popitem(last=False)

    def snapshot_roots(self, commit: str) -> str:
        workspace = self._workspace
        git = workspace.client.git
        command = ("--no-replace-objects", "rev-list", "--max-parents=0", commit, "--")
        try:
            roots = git(*command)
        except ArtifactPublicationError:
            # The workspace may have been replaced since this process last fetched the commit.
            workspace.fetch_version(commit)
            roots = git(*command)
        if git("rev-parse", "--is-shallow-repository") != "false":
            raise ArtifactSourceError("cannot verify snapshot history in a shallow repository")
        return roots

    def local_snapshot(self, commit: str) -> SnapshotRef:
        """Read the parent of a full commit ID already fetched into this workspace."""
        return manifest_snapshot(commit, read_manifest(self._workspace, commit))

    def artifact_ref_name(self, artifact_id: str) -> str:
        """The Git ref that binds ``artifact_id`` to its snapshot commit in this scenario."""
        return self.artifact_ref_prefix + hashlib.sha256(artifact_id.encode()).hexdigest()

    def cached_snapshot(self, commit: str) -> Artifact | None:
        """Return the cached snapshot ``commit`` without locking or running Git, or None on a miss."""
        manifest = self._workspace.cached_manifest(commit)
        if manifest is None:
            return None
        try:
            metadata = manifest_metadata(manifest)
        except ValueError as exc:
            raise ArtifactSourceError(f"invalid artifact metadata at {commit}") from exc
        return Artifact(manifest_snapshot(commit, manifest), None, metadata=metadata)

    def stored_snapshot(self, commit: str) -> Artifact:
        """The snapshot ``commit``, fetched already, with its metadata and without its files."""
        manifest = read_manifest(self._workspace, commit)
        try:
            metadata = manifest_metadata(manifest)
        except ValueError as exc:
            raise ArtifactSourceError(f"invalid artifact metadata at {commit}") from exc
        return Artifact(manifest_snapshot(commit, manifest), None, metadata=metadata)

    def artifact_content(self, ref: SnapshotRef, artifact_id: str) -> tuple[dict[str, str], dict[str, object]]:
        """The Git file objects and the metadata (``content_metadata``) of the artifact ``artifact_id`` in ``ref``,
        read without fetching weight bytes."""
        commit = ref.revision
        snapshot = self.stored_snapshot(commit)
        components = artifact_components(snapshot)
        if artifact_id not in components:
            raise ArtifactNotFoundError(f"storage snapshot does not contain artifact {artifact_id!r}")
        component = components[artifact_id]
        manifest = snapshot.components
        prefix = "" if component is None or manifest is None or manifest.single else f"{component}/"
        files: dict[str, str] = {}
        for entry in self._workspace.client.git("ls-tree", "-r", "-z", commit).split("\0"):
            if not entry:
                continue
            descriptor, path = entry.split("\t", 1)
            if path in (MANIFEST_FILE, ".gitattributes") or not path.startswith(prefix):
                continue
            files[path.removeprefix(prefix)] = descriptor
        return files, content_metadata(snapshot, component)

    def bind_artifact_ids(self, snapshot: Artifact, *, uploads_lfs: bool = True) -> None:
        """Bind each artifact ID of the stored ``snapshot`` to it, as ``artifact_snapshot`` states: push the
        immutable binding ref of the ID unless it exists, and fetch an existing one to compare its content.
        ``uploads_lfs`` is as for ``GitWorkspace.push``. For a multi-component snapshot, look up existing refs
        in one ``ls-remote`` call and upload LFS objects at most once for the shared commit."""
        ref = snapshot.ref
        ref_names = {artifact_id: self.artifact_ref_name(artifact_id) for artifact_id in artifact_components(snapshot)}
        if not ref_names:
            return
        if len(ref_names) > 1:
            existing_by_ref = self._workspace.ls_remote_many(tuple(ref_names.values()))
        else:
            only_ref = next(iter(ref_names.values()))
            found = self._workspace.ls_remote(only_ref)
            existing_by_ref = {} if found is None else {only_ref: found}
        uploaded_lfs = False
        for artifact_id, ref_name in ref_names.items():
            existing = existing_by_ref.get(ref_name)
            if existing is None:
                push_lfs = uploads_lfs and not uploaded_lfs
                try:
                    self._workspace.push(f"{ref.revision}:{ref_name}", expected=(ref_name, ""), uploads_lfs=push_lfs)
                    if push_lfs:
                        uploaded_lfs = True
                    continue
                except ArtifactPublicationError:
                    existing = self._workspace.ls_remote(ref_name)
                    if existing is None:
                        raise
            if existing == ref.revision:
                continue
            bound = self.local_snapshot(self._workspace.fetch_version(existing))
            if self.artifact_content(bound, artifact_id) != self.artifact_content(ref, artifact_id):
                raise ArtifactConflictError(f"artifact {artifact_id!r} already names different files or metadata")

    def artifact_snapshot(self, artifact_id: str) -> SnapshotRef:
        with self._workspace.lock:
            commit = self._workspace.ls_remote(self.artifact_ref_name(artifact_id))
            if commit is None:
                raise ArtifactNotFoundError(f"repository has no artifact {artifact_id!r}")
            self._workspace.fetch_version(commit)
            return self.local_snapshot(commit)

    def artifact_snapshots(self, artifact_ids: Collection[str]) -> dict[str, SnapshotRef]:
        """Read every binding of this scenario with one ``ls-remote``, and fetch their commits with one ``fetch``."""
        with self._workspace.lock:
            bound = self._workspace.ls_remote_prefix(self.artifact_ref_prefix)
            commits = {
                artifact_id: bound[self.artifact_ref_name(artifact_id)]
                for artifact_id in artifact_ids
                if self.artifact_ref_name(artifact_id) in bound
            }
            self._workspace.fetch_commits(set(commits.values()))
            snapshots = {commit: self.local_snapshot(commit) for commit in set(commits.values())}
            return {artifact_id: snapshots[commit] for artifact_id, commit in commits.items()}

    def register(self, root: Artifact, *, metadata: Mapping[str, object]) -> SnapshotRef:
        """Register a local root directory and return the scenario head.

        Require an existing directory even when the scenario already has a head. In that case,
        bind the head's artifact IDs and return it without replacing its files or metadata.
        Otherwise push a parentless commit and cache its files. If a concurrent registration wins,
        return the head read after the rejected push.
        """
        if root.local_path is None or not root.local_path.is_dir():
            raise ArtifactPublicationError("a root snapshot needs an existing local artifact directory")
        with self._workspace.lock:
            existing = self._workspace.ls_remote(self.ref_name)
            if existing is not None:
                snapshot = self.stored_snapshot(self._workspace.fetch_version(existing))
                self.bind_artifact_ids(snapshot)
                return snapshot.ref
            files = {
                ".gitattributes": LFS_ATTRIBUTES,
                MANIFEST_FILE: manifest_text(
                    parent_revision=None,
                    source={"kind": "root"},
                    metadata={**root.storage_metadata, **dict(metadata)},
                ),
            }
            paths = tuple(path for path in self._workspace.source_files(root.local_path) if path not in files)
            linked = any((root.local_path / path).is_symlink() for path in paths)
            if linked:
                self._workspace.orphan_checkout()
                self._workspace.replace_tree(root.local_path)
                cache_source = self._workspace.clone_dir
                # A linked directory is now a directory of files: commit and cache those files, not the link.
                paths = tuple(path for path in self._workspace.source_files(cache_source) if path not in files)
            else:
                cache_source = root.local_path
            # Identical roots registered in the same second still need distinct snapshot revisions.
            commit = self._workspace.commit_files(
                cache_source,
                paths,
                parent=None,
                carried_from=None,
                files=files,
                message=f"register scenario {uuid.uuid4().hex}",
            )
            existing_head: str | None = None
            with self._workspace.writing_objects():
                snapshot = self.stored_snapshot(commit)
                self.bind_artifact_ids(snapshot)
                try:
                    self._workspace.push(f"{commit}:{self.ref_name}")
                except ArtifactPublicationError:
                    existing_head = self._workspace.ls_remote(self.ref_name)
                    if existing_head is None:
                        raise
            if existing_head is not None:
                self.drop_published_objects(commit)
                return self.local_snapshot(self._workspace.fetch_version(existing_head))
            self.cache_snapshot(commit, cache_source, paths, files)
            self._workspace.fetch_version(commit)
            self.drop_published_objects(commit)
            return snapshot.ref

    def metadata(self) -> Mapping[str, object] | None:
        version = self._workspace.ls_remote(self.ref_name)
        if version is None:
            return None
        with self._workspace.lock:
            manifest = read_manifest(self._workspace, self._workspace.fetch_version(version))
        try:
            metadata = manifest_metadata(manifest)
        except ValueError as exc:
            raise ArtifactSourceError(f"invalid artifact metadata at {version}") from exc
        return {key: value for key, value in metadata.items() if key != ARTIFACT_ID_METADATA_KEY}

    def current(self) -> SnapshotRef:
        version = self._workspace.ls_remote(self.ref_name)
        if version is None:
            raise ArtifactNotFoundError("repository has no current artifact")
        return self.local_snapshot(self._workspace.fetch_version(version))

    def snapshot_metadata(self, ref: SnapshotRef) -> Mapping[str, object]:
        """The metadata in the snapshot's manifest, read from its commit without its LFS objects."""
        self.require_scenario_snapshot(ref.revision)
        cached = self.cached_snapshot(ref.revision)
        if cached is not None:
            return cached.storage_metadata
        with self._workspace.lock:
            return self.stored_snapshot(self._workspace.ensure_commit(ref.revision)).storage_metadata

    def materialize(self, ref: SnapshotRef) -> Artifact:
        self.require_scenario_snapshot(ref.revision)
        destination = self._workspace.cache_dir / ref.revision
        self._workspace.cache_checkout(destination, ref.revision)
        return Artifact(ref, None, local_path=destination, metadata=materialized_metadata(destination))

    def materialize_component(self, ref: SnapshotRef, name: str) -> Artifact:
        """The component ``name`` of the snapshot ``ref`` from a sparse checkout of its directory: the LFS objects
        of the other components are not fetched. A snapshot that is local as a whole, or that holds one component,
        answers from its whole checkout."""
        self.require_scenario_snapshot(ref.revision)
        snapshot = self.cached_snapshot(ref.revision)
        if snapshot is None:
            with self._workspace.lock:
                snapshot = self.stored_snapshot(self._workspace.ensure_commit(ref.revision))
        manifest = snapshot.components
        if (self._workspace.cache_dir / ref.revision).is_dir() or manifest is None or manifest.single:
            return self.materialize(ref).component(name)
        if name not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {name!r}")
        destination = self._workspace.cache_dir / f"{ref.revision}.{name}"
        self._workspace.cache_checkout(destination, ref.revision, component=name)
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
        self.require_scenario_snapshot(ref.revision)
        snapshot = self.cached_snapshot(ref.revision)
        if snapshot is None:
            with self._workspace.lock:
                snapshot = self.stored_snapshot(self._workspace.ensure_commit(ref.revision))
        if (self._workspace.cache_dir / ref.revision).is_dir():
            return self.materialize(ref) if name is None else self.materialize_component(ref, name)
        manifest = snapshot.components
        component = None if manifest is None or manifest.single else name
        if manifest is not None and component is not None and component not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {component!r}")
        if manifest is not None and not manifest.single and component is None:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds several components: name one")
        prefix = "" if component is None else f"{component}/"
        digest = hashlib.sha256("\0".join((prefix, *paths)).encode()).hexdigest()[:16]
        destination = self._workspace.cache_dir / f"{ref.revision}.files-{digest}"
        self._workspace.cache_checkout(destination, ref.revision, component=component, paths=paths)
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
                MANIFEST_FILE: manifest_text(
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
                    carried_from=self._workspace.cache_dir / expected_parent.revision,
                    files=files,
                    message="publish artifact",
                )
            with self._workspace.writing_objects():
                published = self.push_snapshot(commit, expected_parent, advance_head)
            if not linked:
                self.cache_snapshot(commit, artifact.local_path, paths, files)
            self.drop_published_objects(commit)
            return published

    def drop_published_objects(self, commit: str) -> None:
        """Best-effort removal of clone LFS objects for ``commit`` after publication completes."""
        try:
            self._workspace.drop_objects(commit)
        except (ArtifactPublicationError, OSError):
            logging.getLogger(__name__).warning(
                "could not drop clone LFS objects for published commit %s", commit, exc_info=True
            )

    def push_snapshot(
        self, commit: str, expected_parent: SnapshotRef, advance_head: bool, *, uploads_lfs: bool = True
    ) -> SnapshotRef:
        """Bind the artifact IDs of the local snapshot ``commit`` and push it: to the scenario's ref when
        ``advance_head``, else under the snapshots namespace. The caller holds the workspace lock, and
        ``uploads_lfs`` is as for ``GitWorkspace.push``. Return the published snapshot reference."""
        snapshot = self.stored_snapshot(commit)
        self.bind_artifact_ids(snapshot, uploads_lfs=uploads_lfs)
        if not advance_head:
            # A pending snapshot lives under the snapshots namespace; the scenario's ref and the head stay put.
            self._workspace.push(f"+{commit}:{self._workspace.refs.snapshot(commit)}", uploads_lfs=uploads_lfs)
        else:
            self.advance_head(commit, expected_parent, uploads_lfs=uploads_lfs)
        self._workspace.fetch_version(commit)
        return snapshot.ref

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
                    MANIFEST_FILE: manifest_text(
                        parent_revision=expected_parent.revision,
                        source={"kind": "training"},
                        metadata=metadata,
                    ),
                },
                removed=removed,
                message="publish artifact",
            )
            return self.push_snapshot(commit, expected_parent, advance_head, uploads_lfs=False)

    def stored_tree(self, files: StoredFiles) -> tuple[str | None, bool]:
        """The fetched Git tree of ``files``, or None for no file, and whether it is the root of a flat snapshot,
        which also holds the backend's own two files."""
        if files.content is not None:
            content = self.contents.commit(files.content)
            self._workspace.fetch_version(content)
            holds_files = bool(self._workspace.client.git("ls-tree", content, CONTENT_DIRECTORY))
            return (f"{content}:{CONTENT_DIRECTORY}" if holds_files else None), False
        artifact_id = str(files.artifact_id)
        commit = self._workspace.ls_remote(self.artifact_ref_name(artifact_id))
        if commit is None:
            raise ArtifactNotFoundError(f"repository has no artifact {artifact_id!r}")
        self._workspace.fetch_version(commit)
        snapshot = self.stored_snapshot(commit)
        components = artifact_components(snapshot)
        if artifact_id not in components:
            raise ArtifactNotFoundError(f"storage snapshot does not contain artifact {artifact_id!r}")
        component = components[artifact_id]
        manifest = snapshot.components
        if component is None or manifest is None or manifest.single:
            return f"{commit}^{{tree}}", True
        # Git keeps no directory for a component with no file.
        if not self._workspace.client.git("ls-tree", commit, component):
            return None, False
        return f"{commit}:{component}", False

    def cache_snapshot(self, revision: str, source: Path, paths: Sequence[str], files: Mapping[str, str]) -> None:
        """Fill a just-published snapshot's cache entry from the staged tree it was committed from.

        The staged files hold the committed bytes, so the entry links them
        instead of cloning the snapshot and pulling its LFS objects back. An
        entry that cannot be filled is cloned by the first ``materialize``.
        """
        destination = self._workspace.cache_dir / revision
        if destination.is_dir():
            return
        try:
            with tempfile.TemporaryDirectory(prefix=f".{revision}-", dir=self._workspace.cache_dir) as temporary:
                tree = Path(temporary) / "artifact"
                tree.mkdir()
                for path in paths:
                    (tree / path).parent.mkdir(parents=True, exist_ok=True)
                    link_or_copy(str(source / path), str(tree / path))
                for path, text in files.items():
                    (tree / path).write_text(text, encoding="utf-8")
                tree.rename(destination)
        except OSError:
            # Publication already succeeded. Materialization can fetch the snapshot later.
            return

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
            self.advance_head(ref.revision, expected_parent, uploads_lfs=False)

    def advance_head(self, commit: str, parent: SnapshotRef, *, uploads_lfs: bool) -> None:
        """Advance from parent under the workspace lock. A lost reply is success if the head reached commit."""
        try:
            self._workspace.push(
                f"{commit}:{self.ref_name}", expected=(self.ref_name, parent.revision), uploads_lfs=uploads_lfs
            )
        except ArtifactPublicationError as exc:
            current = self._workspace.ls_remote(self.ref_name)
            if current == commit:
                return
            if current != parent.revision:
                raise ArtifactConflictError(f"repository advanced from {parent.revision}") from exc
            raise


@dataclass(frozen=True)
class GitLFSSettings(PluginSettings):
    """The config of ``GitLFSArtifactBackend``."""

    repository: str = config_option(help="The Git repository: a local path, created on first use, or a remote URL.")
    refs: str = config_option(
        "reef",
        help=(
            "Where the refs live: reef keeps them under refs/reef/; branches-and-tags keeps them on branches and "
            "tags under reef/, which a Hugging Face repo needs."
        ),
    )
    token_env: str | None = config_option(
        None, help="The environment variable of a token that authorizes an https:// repository, such as HF_TOKEN."
    )

    def __post_init__(self) -> None:
        if not self.repository.strip():
            raise ValueError("repository must be non-empty")
        if self.refs not in REF_LAYOUTS:
            raise ValueError(f"refs must be one of {sorted(REF_LAYOUTS)}, got {self.refs!r}")


class GitLFSArtifactBackend(ArtifactBackend):
    """Scenario backends over one Git LFS repository; ``storage.artifact_backend: git_lfs`` selects it."""

    def __init__(
        self,
        backend_type: type[GitLFSRepositoryBackend],
        repository: str | Path,
        *,
        work_dir: Path,
        cache_dir: Path,
        refs: RefLayout = REEF_REFS,
        git_config: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._backend_type = backend_type
        # Git reads a relative remote path from the top of the work tree that holds the working directory.
        self._repository = repository.absolute() if isinstance(repository, Path) else repository
        self._work_dir = Path(work_dir)
        self._cache_dir = Path(cache_dir)
        self._refs = refs
        self._git_config = dict(git_config or {})
        #: When the last ``reclaim_discarded`` started, in seconds since the epoch, or None before the first.
        self.reclaimed_at: float | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
        settings = GitLFSSettings.parse(config, plugin_class=cls)
        repository = settings.repository
        git_config: dict[str, str] = {}
        if settings.token_env is not None:
            token = os.environ.get(settings.token_env, "").strip()
            if not token:
                raise ArtifactSourceError(f"the artifact repository's token needs the variable {settings.token_env}")
            git_config = token_config(repository, token)
        check_tools()
        return cls(
            GitLFSRepositoryBackend,
            repository if "://" in repository or repository.startswith("git@") else Path(repository),
            work_dir=context.work_dir,
            cache_dir=context.cache_dir,
            refs=REF_LAYOUTS[settings.refs],
            git_config=git_config,
        )

    def build_backend(self, scenario: str) -> GitLFSRepositoryBackend:
        encoded = encoded_scenario(scenario)
        return self._backend_type(
            scenario,
            self._repository,
            work_dir=self._work_dir / encoded,
            cache_dir=self._cache_dir,
            refs=self._refs,
            git_config=self._git_config,
        )

    def check_registration(self, scenario: str, backend: RepositoryBackend | None) -> bool:
        """Check persisted refs directly so registration checks never block on a scenario's workspace lock."""
        return self.has_persisted_registration(scenario)

    def list_registrations(self) -> tuple[str, ...]:
        """List registered scenarios from one ``ls-remote`` without acquiring any scenario workspace lock."""
        return tuple(sorted(set(self.persisted_registrations())))

    def has_persisted_registration(self, scenario: str) -> bool:
        if isinstance(self._repository, Path) and not self._repository.exists():
            return False
        encoded = encoded_scenario(scenario)
        ref_name = self._refs.scenario(encoded)
        output = GitClient(self._work_dir / ".registration-check", self._git_config).run(
            ("git", "ls-remote", str(self._repository), ref_name),
            source_error=True,
            timeout_s=REGISTRATION_CHECK_TIMEOUT_SECONDS,
        )
        return bool(output)

    @property
    def archives_registrations(self) -> bool:
        """Only a local bare repository can be renamed in place."""
        return isinstance(self._repository, Path)

    def archive_persisted_registration(self, scenario: str) -> tuple[str, ...]:
        """Rename the scenario's ref into the layout's ``archived/<scenario>/<time>`` and drop its work clone.

        The commits stay reachable under the archived ref, so nothing the
        scenario published is lost; its pending snapshots stay under the
        snapshots namespace. Only a local bare
        repository can be renamed in place.
        """
        if not isinstance(self._repository, Path):
            raise NotImplementedError("archiving a scenario needs a local artifact repository")
        encoded = encoded_scenario(scenario)
        archived: list[str] = []
        ref_name = self._refs.scenario(encoded)
        if self._repository.exists():
            client = GitClient(self._work_dir / ".registration-check")
            git_dir = ("git", "--git-dir", str(self._repository))
            sha = client.run((*git_dir, "rev-parse", "--verify", "--quiet", ref_name), source_error=True)
            if sha:
                stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                archived_ref = self._refs.archived(encoded, stamp)
                client.run((*git_dir, "update-ref", archived_ref, sha), source_error=True)
                client.run((*git_dir, "update-ref", "-d", ref_name, sha), source_error=True)
                archived.append(archived_ref)
        work_dir = self._work_dir / encoded
        if remove_workspace(work_dir):
            archived.append(str(work_dir))
        return tuple(archived)

    def persisted_local_scenarios(self) -> tuple[str, ...]:
        """The scenarios with a work clone in the work directory, by its base64url name."""
        if not self._work_dir.is_dir():
            return ()
        names = []
        for entry in self._work_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            try:
                names.append(base64.urlsafe_b64decode(entry.name + "=" * (-len(entry.name) % 4)).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
        return tuple(names)

    def forget_local_state(self, scenario: str) -> None:
        """Remove the scenario's work clone, and the cache entries of its snapshots: each commit of its archived
        refs, and each pending snapshot whose parent is one of them, with the entries of their components and
        files (``<commit>``, ``<commit>.<name>``). The repository keeps everything. A remote repository's
        snapshots are not listed, so their entries stay; a delete needs a local repository anyway."""
        encoded = encoded_scenario(scenario)
        local = local_directory(str(self._repository))
        if local is not None and self._cache_dir.is_dir():
            self.forget_cached_snapshots(local, encoded)
        # The clone goes last: a process that stops before lists the scenario again when it starts.
        remove_workspace(self._work_dir / encoded)

    def forget_cached_snapshots(self, local: Path, encoded: str) -> None:
        """Remove the cache entries of the snapshots of the scenario ``encoded`` in the local repository ``local``
        (``forget_local_state``)."""
        client = GitClient(self._work_dir / ".registration-check", self._git_config)
        git_dir = ("git", "--git-dir", str(local))
        chain = set(
            client.run(
                (*git_dir, "rev-list", f"--glob={self._refs.archived(encoded, '*')}"), source_error=True
            ).split()
        )
        if not chain:
            return
        snapshots = set(chain)
        pending = client.run(
            (*git_dir, "rev-list", "--no-walk", "--parents", f"--glob={self._refs.snapshot('*')}"), source_error=True
        )
        for line in pending.splitlines():
            commit, *parents = line.split()
            if chain.intersection(parents):
                snapshots.add(commit)
        for entry in self._cache_dir.iterdir():
            if entry.name.split(".", 1)[0] not in snapshots:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)

    def reclaim_discarded(self) -> None:
        """Free what discarded content holds on this host, in two steps.

        - Remove each cache entry whose marker (``GitLFSContents.mark_discarded``) is older than the start
          of the previous call of this factory, unless a content ref names the entry's commit again. So an entry
          that a discard marked before one sweep goes in the next sweep, and a process that reads the entry has at
          least one sweep interval to finish. The first call after a start removes no entry.
        - With a local repository, remove the LFS objects that no ref references (``LocalLFSObjects.reclaim``).

        Control's sweep calls it (``EndedWorkSweeper``), so the objects of discarded content stay until the next
        sweep, and a cache entry stays until the sweep after the one that follows its discard. A remote
        repository keeps its objects: its server decides when an object with no ref goes.
        """
        previous, self.reclaimed_at = self.reclaimed_at, time.time()
        client = GitClient(self._work_dir / ".registration-check", self._git_config)
        repository_exists = not (isinstance(self._repository, Path) and not self._repository.exists())
        if previous is not None:
            named: set[str] = set()
            if repository_exists:
                output = client.run(
                    ("git", "ls-remote", str(self._repository), f"{self._refs.moving}contents/*"), source_error=True
                )
                named = {line.split()[0] for line in output.splitlines() if line}
            for marker in self._cache_dir.glob(f"*{DISCARDED_SUFFIX}"):
                if marker.stat().st_mtime >= previous:
                    continue
                commit = marker.name.removesuffix(DISCARDED_SUFFIX)
                if commit not in named:
                    shutil.rmtree(self._cache_dir / commit, ignore_errors=True)
                marker.unlink(missing_ok=True)
        local = local_directory(str(self._repository))
        if local is not None:
            LocalLFSObjects(local).reclaim(client)

    def has_archived_registration(self, scenario: str) -> bool:
        """Whether the repository holds an archived ref of ``scenario`` (``RefLayout.archived``), which
        ``archive_registration`` writes before it deletes the scenario's ref, and nothing deletes."""
        if isinstance(self._repository, Path) and not self._repository.exists():
            return False
        encoded = encoded_scenario(scenario)
        output = GitClient(self._work_dir / ".registration-check", self._git_config).run(
            ("git", "ls-remote", str(self._repository), self._refs.archived(encoded, "*")),
            source_error=True,
        )
        return bool(output)

    def persisted_registrations(self) -> tuple[str, ...]:
        if isinstance(self._repository, Path) and not self._repository.exists():
            return ()
        output = GitClient(self._work_dir / ".registration-check", self._git_config).run(
            ("git", "ls-remote", str(self._repository), self._refs.scenario("*")),
            source_error=True,
        )
        names = []
        for line in output.splitlines():
            encoded = line.split(self._refs.scenario(""))[-1].strip()
            if not encoded:
                continue
            padded = encoded + "=" * (-len(encoded) % 4)
            try:
                names.append(base64.urlsafe_b64decode(padded).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
        return tuple(names)
