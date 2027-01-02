from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import time
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from reef.artifact.artifact import (
    ARTIFACT_ID_METADATA_KEY,
    MANIFEST_FILE,
    Artifact,
    ArtifactConflictError,
    ArtifactError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
    artifact_components,
    content_metadata,
)
from reef.artifact.backend import ArtifactBackend, RepositoryBackend, RepositoryBackendContext, StoredFiles, StoredTree
from reef.artifact.composite import link_or_copy
from reef.artifact.git_client import COMMIT_SHA, GitClient, RefUpdate
from reef.artifact.git_lfs_cache import forget_checkout, pin_checkout, trim_checkouts
from reef.artifact.git_lfs_clone import git_fsync_config, local_directory, remove_workspace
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
from reef.artifact.git_lfs_local import file_state, fsync_local_refs
from reef.artifact.git_lfs_objects import LFS_ATTRIBUTES, LocalLFSObjects
from reef.artifact.git_lfs_refs import HUB_REFS, REEF_REFS, REF_LAYOUTS, RefLayout, encoded_scenario, read_remote_refs
from reef.artifact.git_lfs_tree import removal, same_file, text_change, tree_change
from reef.artifact.git_lfs_workspace import GitWorkspace
from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.core.snapshot import LOCAL_SNAPSHOT_PREFIX, SnapshotRef
from reef.storage import durable_files
from reef.storage.staging import staging_directory, sweep_staging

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
        self.contents = GitLFSContents(self._workspace)
        #: The commit that each artifact ID is bound to, as far as this backend read or wrote it.
        self.bindings: dict[str, str] = {}
        with self._workspace.lock:
            self._workspace.open_repository()
        other = HUB_REFS if refs == REEF_REFS else REEF_REFS
        if self._workspace.ls_remote(*other.patterns):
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
        commit = revision.removeprefix("git+lfs://")
        if not COMMIT_SHA.fullmatch(commit):
            raise ArtifactNotFoundError(f"a snapshot's revision is a full commit ID, not {revision!r}")
        try:
            self._workspace.ensure_commit(commit)
        except ArtifactPublicationError as exc:
            # A repository that does not answer raises here again, and one that names the commit holds it.
            if commit in self._workspace.ls_remote(self.ref_name, self._workspace.refs.snapshot(commit)).values():
                raise
            raise ArtifactNotFoundError(f"snapshot does not exist: {revision}") from exc
        return self.local_snapshot(commit)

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
        client = self._workspace.client
        for entry in client.records(("git", "ls-tree", "-r", "-z", commit), cwd=client.clone_dir):
            descriptor, path = entry.split("\t", 1)
            if path in (MANIFEST_FILE, ".gitattributes") or not path.startswith(prefix):
                continue
            files[path.removeprefix(prefix)] = descriptor
        return files, content_metadata(snapshot, component)

    def binding_refs(self, metadata: Mapping[str, object]) -> list[str]:
        """The binding ref of each artifact ID that the storage metadata ``metadata`` of a snapshot names."""
        snapshot = Artifact(SnapshotRef(f"{LOCAL_SNAPSHOT_PREFIX}unstored", None), None, metadata=metadata)
        return [self.artifact_ref_name(artifact_id) for artifact_id in artifact_components(snapshot)]

    def unbound_refs(self, snapshot: Artifact, names: Mapping[str, str], bound: Mapping[str, str]) -> list[RefUpdate]:
        """The updates that bind each artifact ID of ``names``, with its binding ref, to the stored ``snapshot``, as
        ``artifact_snapshot`` states. ``bound`` holds the commit of each binding ref that exists. An ID that is bound
        already needs no update; raise ``ArtifactConflictError`` when it names other files or metadata."""
        updates = []
        for artifact_id, name in names.items():
            commit = bound.get(name)
            if commit is None:
                updates.append(RefUpdate(name, snapshot.ref.revision, expected=""))
            elif commit != snapshot.ref.revision:
                self._workspace.fetch_commits((commit,))
                existing = self.local_snapshot(commit)
                if self.artifact_content(existing, artifact_id) != self.artifact_content(snapshot.ref, artifact_id):
                    raise ArtifactConflictError(f"artifact {artifact_id!r} already names different files or metadata")
        return updates

    def push_snapshot(self, commit: str, bound: Mapping[str, str] | None, head: RefUpdate | None) -> SnapshotRef:
        """Bind the artifact IDs of the snapshot ``commit``, and move the ref of ``head`` to it when there is one, in
        one push: the last step of every publication. Return the snapshot.

        The clone holds the commit, and the repository its LFS objects. ``bound`` holds the commit of each binding ref
        of the snapshot that exists, as the caller read them, or is None for a staged snapshot, whose IDs are bound.
        ``head`` comes last, so also a remote without atomic pushes moves it only after the IDs are bound.

        After a failure, the refs of the repository decide. A head at ``commit`` is a push whose reply was lost.
        Raise ``ArtifactConflictError`` for a head that is not where ``head`` expects it. When another publication
        bound an ID meanwhile, the push is repeated once without that ID.
        """
        snapshot = self.stored_snapshot(commit)
        names = {} if bound is None else {name: self.artifact_ref_name(name) for name in artifact_components(snapshot)}
        refs = dict(bound or {})
        for repeated in (False, True):
            bindings = self.unbound_refs(snapshot, names, refs)
            updates = bindings if head is None else [*bindings, head]
            if not updates:
                break
            try:
                self._workspace.push(*updates)
                break
            except ArtifactPublicationError as exc:
                refs = self._workspace.ls_remote(*names.values(), *(() if head is None else (head.name,)))
                current = None if head is None else refs.get(head.name)
                if current == commit:
                    break
                if head is not None and head.expected is not None and current != (head.expected or None):
                    raise ArtifactConflictError(
                        f"repository is at {current}, not at {head.expected or 'no snapshot'}"
                    ) from exc
                if repeated or not any(binding.name in refs for binding in bindings):
                    raise
        self.bindings.update({artifact_id: refs.get(name, commit) for artifact_id, name in names.items()})
        return snapshot.ref

    def artifact_snapshot(self, artifact_id: str) -> SnapshotRef:
        snapshot = self.artifact_snapshots((artifact_id,)).get(artifact_id)
        if snapshot is None:
            raise ArtifactNotFoundError(f"repository has no artifact {artifact_id!r}")
        return snapshot

    def artifact_snapshots(self, artifact_ids: Collection[str]) -> dict[str, SnapshotRef]:
        """Read the bindings with one ``ls-remote``, and fetch their commits with one ``fetch``. A binding never
        changes, so one that this backend read before (``bindings``) is not read again."""
        unread = {self.artifact_ref_name(artifact_id): artifact_id for artifact_id in artifact_ids}
        for name in [name for name, artifact_id in unread.items() if artifact_id in self.bindings]:
            unread.pop(name)
        if unread:
            named = tuple(unread) if len(unread) == 1 else (f"{self.artifact_ref_prefix}*",)
            bound = self._workspace.ls_remote(*named)
            self.bindings.update({unread[name]: commit for name, commit in bound.items() if name in unread})
        commits = {
            artifact_id: self.bindings[artifact_id] for artifact_id in artifact_ids if artifact_id in self.bindings
        }
        self._workspace.fetch_commits(commits.values())
        return {artifact_id: self.local_snapshot(commit) for artifact_id, commit in commits.items()}

    def register(self, root: Artifact, *, metadata: Mapping[str, object]) -> SnapshotRef:
        """Register a local root directory and return the scenario head.

        Require an existing directory even when the scenario already has a head. In that case,
        bind the head's artifact IDs and return it without replacing its files or metadata.
        Otherwise push a parentless commit and cache its files. If a concurrent registration wins,
        return the head read after the rejected push.
        """
        if root.local_path is None or not root.local_path.is_dir():
            raise ArtifactPublicationError("a root snapshot needs an existing local artifact directory")
        stored_metadata = {**root.storage_metadata, **dict(metadata)}
        refs = self._workspace.ls_remote(self.ref_name, *self.binding_refs(stored_metadata))
        if self.ref_name not in refs:
            try:
                return self.publish_files(root.local_path, stored_metadata, refs, parent=None, advance_head=True)
            except ArtifactConflictError:
                refs = self._workspace.ls_remote(self.ref_name)
                if self.ref_name not in refs:
                    raise
        head = refs[self.ref_name]
        self._workspace.fetch_commits((head,))
        bound = self._workspace.ls_remote(*self.binding_refs(self.stored_snapshot(head).storage_metadata))
        return self.push_snapshot(head, bound, None)

    def metadata(self) -> Mapping[str, object] | None:
        try:
            snapshot = self.current()
        except ArtifactNotFoundError:
            return None
        metadata = self.stored_snapshot(snapshot.revision).storage_metadata
        return {key: value for key, value in metadata.items() if key != ARTIFACT_ID_METADATA_KEY}

    def current(self) -> SnapshotRef:
        commit = self._workspace.ls_remote(self.ref_name).get(self.ref_name)
        if commit is None:
            raise ArtifactNotFoundError("repository has no current artifact")
        self._workspace.fetch_commits((commit,))
        return self.local_snapshot(commit)

    def snapshot_metadata(self, ref: SnapshotRef) -> Mapping[str, object]:
        """The metadata in the snapshot's manifest, read from its commit without its LFS objects."""
        cached = self.cached_snapshot(ref.revision)
        if cached is not None:
            return cached.storage_metadata
        self._workspace.ensure_commit(ref.revision)
        return self.stored_snapshot(ref.revision).storage_metadata

    def checkout_path(self, revision: str, suffix: str = "") -> Path:
        """The entry of the cache that holds the checkout of the commit ``revision``.

        Raise ``ArtifactNotFoundError`` unless ``revision`` is a full commit ID: any other text, such as a path, could
        name a directory outside the cache, and a directory that exists is served without asking Git.
        """
        if not COMMIT_SHA.fullmatch(revision):
            raise ArtifactNotFoundError(f"a snapshot's revision is a full commit ID, not {revision!r}")
        return self._workspace.cache_dir / f"{revision}{suffix}"

    def checkout(
        self,
        destination: Path,
        revision: str,
        *,
        component: str | None = None,
        paths: tuple[str, ...] | None = None,
    ) -> Path:
        """Pin the installed checkout before exposing any file to a reader."""
        while True:
            self._workspace.cache_checkout(destination, revision, component=component, paths=paths)
            try:
                pinned = pin_checkout(destination)
            except OSError as exc:
                raise ArtifactMaterializationError(f"could not keep checkout of {revision}: {exc}") from exc
            if pinned is not None:
                return pinned

    def materialize(self, ref: SnapshotRef) -> Artifact:
        destination = self.checkout_path(ref.revision)
        destination = self.checkout(destination, ref.revision)
        return Artifact(ref, None, local_path=destination, metadata=materialized_metadata(destination))

    def materialize_component(self, ref: SnapshotRef, name: str) -> Artifact:
        """The component ``name`` of the snapshot ``ref`` from a sparse checkout of its directory: the LFS objects
        of the other components are not fetched. A snapshot that is local as a whole, or that holds one component,
        answers from its whole checkout."""
        whole = self.checkout_path(ref.revision)
        snapshot = self.cached_snapshot(ref.revision)
        if snapshot is None:
            self._workspace.ensure_commit(ref.revision)
            snapshot = self.stored_snapshot(ref.revision)
        manifest = snapshot.components
        if whole.is_dir() or manifest is None or manifest.single:
            return self.materialize(ref).component(name)
        if name not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {name!r}")
        destination = self.checkout_path(ref.revision, f".{name}")
        destination = self.checkout(destination, ref.revision, component=name)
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
        ``materialize_component``. A snapshot or a component that is local as a whole answers from that
        checkout."""
        if paths is None:
            return self.materialize(ref) if name is None else self.materialize_component(ref, name)
        whole = self.checkout_path(ref.revision)
        snapshot = self.cached_snapshot(ref.revision)
        if snapshot is None:
            self._workspace.ensure_commit(ref.revision)
            snapshot = self.stored_snapshot(ref.revision)
        if whole.is_dir() or (name is not None and self.checkout_path(ref.revision, f".{name}").is_dir()):
            return self.materialize(ref) if name is None else self.materialize_component(ref, name)
        manifest = snapshot.components
        component = None if manifest is None or manifest.single else name
        if manifest is not None and component is not None and component not in manifest.entries:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {component!r}")
        if manifest is not None and not manifest.single and component is None:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds several components: name one")
        prefix = "" if component is None else f"{component}/"
        digest = hashlib.sha256("\0".join((prefix, *paths)).encode()).hexdigest()[:16]
        destination = self.checkout_path(ref.revision, f".files-{digest}")
        destination = self.checkout(destination, ref.revision, component=component, paths=paths)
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
        metadata = artifact.storage_metadata
        refs = self._workspace.ls_remote(self.ref_name, *self.binding_refs(metadata))
        self.require_head(refs, expected_parent)
        return self.publish_files(
            artifact.local_path, metadata, refs, parent=expected_parent.revision, advance_head=advance_head
        )

    def require_head(self, refs: Mapping[str, str], expected_parent: SnapshotRef) -> None:
        """Raise ``ArtifactConflictError`` unless the head in ``refs``, as just read, is ``expected_parent``."""
        head = refs.get(self.ref_name)
        if head != expected_parent.revision:
            raise ArtifactConflictError(f"repository is at {head}, not expected parent {expected_parent.revision}")

    def publish_files(
        self,
        directory: Path,
        metadata: Mapping[str, object],
        refs: Mapping[str, str],
        *,
        parent: str | None,
        advance_head: bool,
    ) -> SnapshotRef:
        """Store the files of the local ``directory`` as the child of the head ``parent``, or as a root for None, and
        publish the snapshot (``push_snapshot``). Then fill its cache entry from the files, unless ``directory`` holds
        a symbolic link: the files behind a link can change later, and the entry must keep the committed bytes."""
        files = own_files(parent, metadata)
        with self._workspace.lock, self._workspace.source_files(directory) as (source, listed):
            paths = tuple(path for path in listed if path not in files)
            if parent is not None:
                self._workspace.fetch_commits((parent,))
            with self._workspace.writing_objects():
                changes, object_ids = self._workspace.file_changes(
                    source,
                    paths,
                    parent=parent,
                    carried_from=None if parent is None else self._workspace.cache_dir / parent,
                )
                commit = self.commit_snapshot_files(changes, files, parent)
                try:
                    self._workspace.upload_objects(object_ids)
                    published = self.push_snapshot(commit, refs, self.publication_target(commit, parent, advance_head))
                except (ArtifactError, OSError):
                    # The clone's ref of the commit keeps its objects. A later read fetches the commit again.
                    self._workspace.forget_commits((commit,))
                    raise
            if source == directory:
                self.cache_snapshot(commit, source, paths, files)
        return published

    def commit_snapshot_files(self, changes: str, files: Mapping[str, str], parent: str | None) -> str:
        """Commit the files of ``changes`` (``GitWorkspace.commit``) and the backend's own ``files`` (``own_files``),
        which replace files of their names."""
        # Identical roots registered in the same second still need distinct snapshot revisions.
        message = f"register scenario {uuid.uuid4().hex}" if parent is None else "publish artifact"
        own = "".join(text_change(path, text) for path, text in files.items())
        commit = self._workspace.commit(changes + own, parent=parent, message=message)
        self._workspace.remember_manifest(commit, json.loads(files[MANIFEST_FILE]))
        return commit

    def publication_target(self, commit: str, parent: str | None, advance_head: bool) -> RefUpdate:
        """The ref that a publication of ``commit`` moves after the artifact IDs: the scenario's head from ``parent``,
        or, without ``advance_head``, the ref of a pending snapshot. The head stays put then."""
        if advance_head:
            return RefUpdate(self.ref_name, commit, expected=parent or "")
        return RefUpdate(self._workspace.refs.snapshot(commit), commit)

    def publish_stored(
        self,
        files: StoredTree,
        *,
        metadata: Mapping[str, object],
        expected_parent: SnapshotRef,
        advance_head: bool = True,
    ) -> SnapshotRef:
        """``RepositoryBackend.publish_stored``. ``publish_parts`` checks the head in its one read of the refs."""
        parts: dict[str | None, StoredFiles] = {}
        if isinstance(files, StoredFiles):
            parts[None] = files
        else:
            parts.update(files)
        return self.publish_parts(parts, metadata=metadata, expected_parent=expected_parent, advance_head=advance_head)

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
        commits of those trees, not their LFS objects, and it uploads none: the store of the content
        (``GitLFSContents.store``), or of the snapshot that bound an artifact, uploaded them before its ref moved. A
        component's tree is carried byte for byte. At the root of a flat snapshot, the backend's own two files
        replace files of their names, as ``publish`` does. From the read of the refs to the push, the objects
        lock is held shared, so a reclamation does not take the objects of content discarded meanwhile.
        """
        part_refs = {directory: self.stored_ref(part) for directory, part in parts.items()}
        with self._workspace.writing_objects():
            refs = self._workspace.ls_remote(self.ref_name, *part_refs.values(), *self.binding_refs(metadata))
            self.require_head(refs, expected_parent)
            commits: dict[str | None, str] = {}
            for directory, part in parts.items():
                stored = refs.get(part_refs[directory])
                if stored is None:
                    named = (
                        f"content {part.content!r}" if part.artifact_id is None else f"artifact {part.artifact_id!r}"
                    )
                    raise ArtifactNotFoundError(f"repository has no {named}")
                commits[directory] = stored
                if part.content is not None:
                    self.contents.known_commits[part.content] = stored
            self._workspace.fetch_commits({expected_parent.revision, *commits.values()})
            changes = self.part_changes(parts, commits)
            files = own_files(expected_parent.revision, metadata)
            commit = self.commit_snapshot_files(changes, files, expected_parent.revision)
            try:
                return self.push_snapshot(
                    commit, refs, self.publication_target(commit, expected_parent.revision, advance_head)
                )
            except (ArtifactError, OSError):
                # The clone's ref of the commit keeps its objects. A later read fetches the commit again.
                self._workspace.forget_commits((commit,))
                raise

    def stored_ref(self, files: StoredFiles) -> str:
        """The ref whose commit holds ``files``: of the stored content, or the binding ref of the artifact."""
        if files.content is not None:
            return self.contents.ref(files.content)
        return self.artifact_ref_name(str(files.artifact_id))

    def part_changes(self, parts: Mapping[str | None, StoredFiles], commits: Mapping[str | None, str]) -> str:
        """The changes (``GitWorkspace.commit``) that put the Git tree of each of ``parts`` in its directory. The
        clone holds the commit of each part, ``commits``. A part with no file has no tree there."""
        names: dict[str | None, str] = {}
        flat_snapshots: set[str | None] = set()
        for directory, part in parts.items():
            commit = commits[directory]
            if part.content is not None:
                names[directory] = f"{commit}:{CONTENT_DIRECTORY}"
                continue
            snapshot = self.stored_snapshot(commit)
            components = artifact_components(snapshot)
            if part.artifact_id not in components:
                raise ArtifactNotFoundError(f"storage snapshot does not contain artifact {part.artifact_id!r}")
            component = components[part.artifact_id]
            manifest = snapshot.components
            if component is None or manifest is None or manifest.single:
                names[directory] = f"{commit}^{{tree}}"
                flat_snapshots.add(directory)
            else:
                names[directory] = f"{commit}:{component}"
        changes = []
        for directory, tree in zip(names, self._workspace.tree_ids(tuple(names.values())), strict=True):
            if tree is not None:
                changes.append(tree_change(directory, tree))
            if directory in flat_snapshots and directory is not None:
                # The root of a flat snapshot holds the backend's own two files, which are no files of it.
                changes.extend(removal(f"{directory}/{path}") for path in (".gitattributes", MANIFEST_FILE))
        return "".join(changes)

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
            with staging_directory(self._workspace.cache_dir) as temporary:
                tree = temporary / "artifact"
                tree.mkdir()
                linked_unreadable: list[Path] = []
                for path in paths:
                    source_path = source / path
                    target = tree / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    link_or_copy(str(source_path), str(target))
                    if same_file(source_path, target) and not os.access(target, os.R_OK):
                        linked_unreadable.append(target)
                for path, text in files.items():
                    (tree / path).write_text(text, encoding="utf-8")
                durable_files.fsync_tree(tree, skip_files=linked_unreadable)
                tree.rename(destination)
                durable_files.fsync_dir(destination.parent)
            pin_checkout(destination)
        except OSError:
            # Publication already succeeded. Materialization can fetch the snapshot later.
            return

    def commit_snapshot(self, ref: SnapshotRef, *, expected_parent: SnapshotRef) -> None:
        if self.resolve_snapshot(ref.revision) != ref or ref.parent_revision != expected_parent.revision:
            raise ArtifactPublicationError("committed snapshot differs from its staged identity or parent")
        # Git changes nothing when the head is at the snapshot already.
        self.push_snapshot(ref.revision, None, RefUpdate(self.ref_name, ref.revision, expected_parent.revision))

    def ensure_durable(self, ref: SnapshotRef) -> None:
        """Replay any pending local repository durability flush before reporting ``ref`` synchronized.

        Flushes all pending local updates for the repository so an earlier failed post-push flush is not masked
        when the head already matches ``ref``. A no-op for remote repositories.
        """
        self._workspace.ensure_durable()


def own_files(parent: str | None, metadata: Mapping[str, object]) -> dict[str, str]:
    """The two files, by path, that the backend writes to the root of each snapshot: its LFS attributes, and the
    manifest with the parent's commit, or None for a root, and the storage metadata ``metadata``."""
    source = {"kind": "root" if parent is None else "training"}
    return {
        ".gitattributes": LFS_ATTRIBUTES,
        MANIFEST_FILE: manifest_text(parent_revision=parent, source=source, metadata=metadata),
    }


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

    def read_refs(self, *names: str) -> dict[str, str]:
        """Read refs matching ``names`` from the configured repository without taking any scenario workspace lock."""
        return read_remote_refs(
            GitClient(self._work_dir / ".registration-check", self._git_config),
            str(self._repository),
            names,
            local_repository=local_directory(str(self._repository)),
            source_error=True,
            timeout_s=REGISTRATION_CHECK_TIMEOUT_SECONDS,
        )

    def has_persisted_registration(self, scenario: str) -> bool:
        if isinstance(self._repository, Path) and not self._repository.exists():
            return False
        encoded = encoded_scenario(scenario)
        ref_name = self._refs.scenario(encoded)
        return bool(self.read_refs(ref_name))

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
            client = GitClient(self._work_dir / ".registration-check", dict(git_fsync_config()))
            git_dir = ("git", "--git-dir", str(self._repository))
            sha = client.run((*git_dir, "rev-parse", "--verify", "--quiet", ref_name), source_error=True)
            if sha:
                stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                archived_ref = self._refs.archived(encoded, stamp)
                before_packed_refs = file_state(self._repository / "packed-refs")
                # One transaction makes both changes, so the commits always have a ref.
                client.run(
                    (*git_dir, "update-ref", "--stdin"),
                    source_error=True,
                    input_text=f"update {archived_ref} {sha}\ndelete {ref_name} {sha}\n",
                )
                after_packed_refs = file_state(self._repository / "packed-refs")
                fsync_local_refs(
                    self._repository,
                    (archived_ref, ref_name),
                    fsync_packed_refs=after_packed_refs != before_packed_refs,
                )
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
                forget_checkout(entry)
            else:
                entry.unlink(missing_ok=True)

    def reclaim_local_checkouts(self) -> None:
        """Trim only this host's checkouts, and the unfinished ones of killed processes, without fetching refs or
        reclaiming shared content."""
        sweep_staging(self._cache_dir)
        markers = self._cache_dir / ".checkouts"
        if os.name != "nt" and markers.is_dir():
            trim_checkouts(markers)

    def reclaim_discarded(self) -> None:
        """Reclaim cold checkouts and free what discarded content holds on this host.

        - Retry checkout retirements left by interrupted readers or scenario cleanup.
        - Remove each cache entry whose marker (``GitLFSContents.mark_discarded``) is older than the start
          of the previous call of this factory, unless a content ref names the entry's commit again. So an entry
          that a discard marked before one sweep goes in the next sweep, and a process that reads the entry has at
          least one sweep interval to finish. The first call after a start removes no entry.
        - With a local repository, remove the LFS objects that no ref references (``LocalLFSObjects.reclaim``).

        Control's sweep calls it (``EndedWorkSweeper``), so the objects of discarded content stay until the next
        sweep, and a cache entry stays until the sweep after the one that follows its discard. A remote
        repository keeps its objects: its server decides when an object with no ref goes.
        """
        self.reclaim_local_checkouts()
        previous, self.reclaimed_at = self.reclaimed_at, time.time()
        client = GitClient(self._work_dir / ".registration-check", self._git_config)
        repository_exists = not (isinstance(self._repository, Path) and not self._repository.exists())
        if previous is not None:
            named: set[str] = set()
            if repository_exists:
                named = set(self.read_refs(f"{self._refs.moving}contents/*").values())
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
        return bool(self.read_refs(self._refs.archived(encoded, "*")))

    def persisted_registrations(self) -> tuple[str, ...]:
        if isinstance(self._repository, Path) and not self._repository.exists():
            return ()
        refs = self.read_refs(self._refs.scenario("*"))
        names = []
        for ref_name in refs:
            encoded = ref_name.split(self._refs.scenario(""))[-1].strip()
            if not encoded:
                continue
            padded = encoded + "=" * (-len(encoded) % 4)
            try:
                names.append(base64.urlsafe_b64decode(padded).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
        return tuple(names)
