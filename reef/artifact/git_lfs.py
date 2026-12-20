from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

from reef.artifact.artifact import (
    ARTIFACT_ID_METADATA_KEY,
    MANIFEST_FILE,
    Artifact,
    ArtifactConflictError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
    SnapshotRef,
    artifact_components,
    content_metadata,
)
from reef.artifact.composite import link_or_copy
from reef.artifact.contents import StoredContents
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs_workspace import (
    FETCH_BATCH_COMMITS,
    HUB_REFS,
    LFS_ATTRIBUTES,
    REEF_REFS,
    REF_LAYOUTS,
    GitWorkspace,
    LocalLFSObjects,
    RefLayout,
    local_directory,
    write_fresh,
)
from reef.artifact.repository import ArtifactBackend, RepositoryBackend, RepositoryBackendContext, StoredFiles
from reef.core.config import config_option
from reef.core.plugins import PluginSettings

#: The directory of a content commit that holds the content's files, beside the backend's own LFS attributes.
CONTENT_DIRECTORY = "content"
#: A marker beside a cache entry ``<commit>`` of discarded content: ``<commit>.discarded``.
DISCARDED_SUFFIX = ".discarded"


def check_tools() -> None:
    git = GitClient(Path())
    git.run(("git", "--version"), source_error=True)
    try:
        git.run(("git", "lfs", "version"), source_error=True)
    except ArtifactSourceError as exc:
        raise ArtifactSourceError(f"{exc}; install the Git LFS system package before starting Reef") from exc


def initialize_local_repository(repository: Path, git: GitClient) -> None:
    repository.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{repository.name}-", dir=repository.parent))
    try:
        git.run(("git", "init", "--bare", str(temporary)), source_error=True)
        try:
            temporary.rename(repository)
        except OSError:
            if not repository.is_dir():
                raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def token_config(repository: str, token: str) -> dict[str, str]:
    """Git config that sends ``token`` as Basic authorization to the host of the ``https://`` ``repository`` only.

    The Hugging Face Hub takes a token as the password of Basic authorization for Git, and refuses a Bearer token.
    ``ValueError`` for a repository that is not an ``https://`` URL.
    """
    parts = urlsplit(repository)
    if parts.scheme != "https" or not parts.netloc:
        raise ValueError(f"a token authorizes an https:// repository, not {repository!r}")
    credential = base64.b64encode(f"reef:{token}".encode()).decode()
    return {f"http.https://{parts.netloc}/.extraHeader": f"Authorization: Basic {credential}"}


def manifest_text(*, parent_revision: str | None, source: Mapping[str, object], metadata: Mapping[str, object]) -> str:
    """Encode a snapshot manifest with the original key order, indentation and trailing newline."""
    manifest = {"parent_revision": parent_revision, "source": dict(source), "metadata": dict(metadata)}
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def manifest_metadata(manifest: object) -> Mapping[str, object]:
    """Read metadata from a checkout or commit. Older manifests can omit it."""
    metadata = manifest.get("metadata", {}) if isinstance(manifest, Mapping) else None
    if not isinstance(metadata, Mapping):
        raise ValueError("artifact metadata must be an object")
    return metadata


def manifest_parent(manifest: Mapping[str, object]) -> str | None:
    """Read the parent revision. A root can omit it or store null."""
    parent = manifest.get("parent_revision")
    if parent is not None and not isinstance(parent, str):
        raise TypeError("parent_revision must be a string or null")
    return parent


def materialized_metadata(checkout: Path) -> Mapping[str, object]:
    """The snapshot metadata recorded in a materialized checkout's manifest; a bootstrap tree has none."""
    manifest_path = checkout / MANIFEST_FILE
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as exc:
        raise ArtifactMaterializationError(f"invalid artifact manifest in {checkout}") from exc
    try:
        return dict(manifest_metadata(manifest))
    except ValueError as exc:
        raise ArtifactMaterializationError(f"invalid artifact metadata in {checkout}") from exc


class ArtifactManifest:
    """Read and write the reef-artifact.json manifest inside a git work tree."""

    def __init__(self, workspace: GitWorkspace) -> None:
        self._workspace = workspace

    text = staticmethod(manifest_text)

    def write(
        self,
        *,
        parent_revision: str | None,
        source: Mapping[str, object],
        metadata: Mapping[str, object],
    ) -> None:
        write_fresh(
            self._workspace.clone_dir / MANIFEST_FILE,
            self.text(parent_revision=parent_revision, source=source, metadata=metadata),
        )

    def read(self, version: str, *, local: bool = False) -> Mapping[str, object]:
        raw = (
            self._workspace.git("show", f"{version}:{MANIFEST_FILE}")
            if local
            else self._workspace.show_file(version, MANIFEST_FILE)
        )
        try:
            manifest = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ArtifactSourceError(f"invalid artifact manifest at {version}") from exc
        if not isinstance(manifest, Mapping):
            raise ArtifactSourceError(f"invalid artifact manifest at {version}")
        return manifest

    def snapshot(self, version: str, *, local: bool = False) -> SnapshotRef:
        manifest = self.read(version, local=local)
        try:
            parent_revision = manifest_parent(manifest)
            return SnapshotRef(
                revision=(
                    self._workspace.git("rev-parse", version) if local else self._workspace.fetch_version(version)
                ),
                parent_revision=parent_revision,
            )
        except (KeyError, TypeError) as exc:
            raise ArtifactSourceError(f"invalid artifact manifest at {version}") from exc


class GitLFSRepositoryBackend(RepositoryBackend):
    """The snapshots of one scenario in a Git LFS repository.

    The scenario's ref names its head. ``register`` pushes the scenario's root snapshot, a commit with no parent, to
    that ref; each later snapshot is a descendant of the root. Scenarios of one repository share no snapshot.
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
        if not scenario:
            raise ValueError("scenario must be non-empty")
        check_tools()
        encoded = base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")
        self.refs = refs
        self.artifact_ref_prefix = f"{refs.fixed}artifacts/{encoded}/"
        self.ref_name = refs.scenario(encoded)
        self.work_dir = Path(work_dir)
        self.cache_dir = Path(cache_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._git_client = GitClient(self.work_dir / "repository", git_config)
        local_repository = repository if isinstance(repository, Path) else None
        if local_repository is not None and not local_repository.exists():
            initialize_local_repository(local_repository, self._git_client)
        self.repository = str(repository)
        self._workspace = GitWorkspace(
            repository=self.repository,
            work_dir=self.work_dir,
            git_client=self._git_client,
            refs=refs,
        )
        self._manifest = ArtifactManifest(self._workspace)
        self.contents = GitLFSContents(self, self._workspace, self._git_client, refs.contents(encoded))
        self._open_repository()
        other = HUB_REFS if refs == REEF_REFS else REEF_REFS
        if self._workspace.git("ls-remote", "origin", *other.patterns):
            raise ArtifactSourceError(
                f"artifact repository {self.repository} keeps its refs under {other.moving} and {other.fixed}; "
                "configure the storage.artifact_backend refs that match it"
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
        resolved_snapshot = self._workspace.ls_remote(self.refs.snapshot(selector))
        if resolved_snapshot is None:
            try:
                resolved_snapshot = self._workspace.fetch_version(selector)
            except ArtifactPublicationError as exc:
                raise ArtifactNotFoundError(f"snapshot does not exist: {revision}") from exc
        return self._manifest.snapshot(resolved_snapshot)

    def artifact_ref_name(self, artifact_id: str) -> str:
        """The Git ref that binds ``artifact_id`` to its snapshot commit in this scenario."""
        return self.artifact_ref_prefix + hashlib.sha256(artifact_id.encode()).hexdigest()

    def stored_snapshot(self, commit: str) -> Artifact:
        """The snapshot ``commit``, fetched already, with its metadata and without its files."""
        manifest = self._manifest.read(commit, local=True)
        try:
            metadata = manifest_metadata(manifest)
        except ValueError as exc:
            raise ArtifactSourceError(f"invalid artifact metadata at {commit}") from exc
        return Artifact(self._manifest.snapshot(commit, local=True), None, metadata=metadata)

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
        for entry in self._workspace.git("ls-tree", "-r", "-z", commit).split("\0"):
            if not entry:
                continue
            descriptor, path = entry.split("\t", 1)
            if path in (MANIFEST_FILE, ".gitattributes") or not path.startswith(prefix):
                continue
            files[path.removeprefix(prefix)] = descriptor
        return files, content_metadata(snapshot, component)

    def bind_artifact_id(self, artifact_id: str, ref: SnapshotRef, *, uploads_lfs: bool = True) -> None:
        """Push the immutable binding ref of ``artifact_id`` unless it exists; fetch an existing one to compare its
        content. ``uploads_lfs`` is as for ``GitWorkspace.push``."""
        ref_name = self.artifact_ref_name(artifact_id)
        existing = self._workspace.ls_remote(ref_name)
        if existing is None:
            try:
                self._workspace.force_push_with_lease(
                    f"--force-with-lease={ref_name}:", f"{ref.revision}:{ref_name}", uploads_lfs=uploads_lfs
                )
                return
            except ArtifactPublicationError:
                existing = self._workspace.ls_remote(ref_name)
                if existing is None:
                    raise
        if existing != ref.revision:
            self._workspace.fetch_version(existing)
        bound = self._manifest.snapshot(existing, local=True)
        if bound != ref and self.artifact_content(bound, artifact_id) != self.artifact_content(ref, artifact_id):
            raise ArtifactConflictError(f"artifact {artifact_id!r} already names different files or metadata")

    def artifact_snapshot(self, artifact_id: str) -> SnapshotRef:
        with self._workspace.lock:
            commit = self._workspace.ls_remote(self.artifact_ref_name(artifact_id))
            if commit is None:
                raise ArtifactNotFoundError(f"repository has no artifact {artifact_id!r}")
            self._workspace.fetch_version(commit)
            return self._manifest.snapshot(commit, local=True)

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
            snapshots = {commit: self._manifest.snapshot(commit, local=True) for commit in set(commits.values())}
            return {artifact_id: snapshots[commit] for artifact_id, commit in commits.items()}

    def register(self, root: Artifact, *, metadata: Mapping[str, object]) -> SnapshotRef:
        """Commit the files of ``root`` with no parent and push the commit to the scenario's ref.

        A ref that exists already refuses the unrelated commit, so the first registration wins and a later one
        returns the winner's head. The registration also fills the root's cache entry, so the first
        ``materialize`` links the files and pulls nothing.
        """
        if root.local_path is None or not root.local_path.is_dir():
            raise ArtifactPublicationError("a root snapshot needs an existing local artifact directory")
        with self._workspace.lock:
            existing = self._workspace.ls_remote(self.ref_name)
            if existing is not None:
                self._workspace.fetch_version(existing)
                self.bind_artifact_ids(self.stored_snapshot(existing))
                return self._manifest.snapshot(existing)
            self._workspace.orphan_checkout()
            self._workspace.replace_tree(root.local_path)
            self._workspace.write_lfs_attributes()
            self._manifest.write(
                parent_revision=None,
                source={"kind": "root"},
                metadata={**root.storage_metadata, **dict(metadata)},
            )
            # Identical roots registered in the same second still need distinct snapshot revisions.
            commit = self._workspace.commit(f"register scenario {uuid.uuid4().hex}")
            with self._workspace.writing_objects():
                self.bind_artifact_ids(self.stored_snapshot(commit))
                try:
                    self._workspace.push(f"{commit}:{self.ref_name}")
                except ArtifactPublicationError:
                    existing = self._workspace.ls_remote(self.ref_name)
                    if existing is None:
                        raise
                    return self._manifest.snapshot(existing)
            paths = tuple(
                path
                for path in self._workspace.git("ls-files", "-z").split("\0")
                if path and path != MANIFEST_FILE and path != ".gitattributes"
            )
            self._cache_snapshot(
                commit,
                self._workspace.clone_dir,
                paths,
                {
                    ".gitattributes": LFS_ATTRIBUTES,
                    MANIFEST_FILE: (self._workspace.clone_dir / MANIFEST_FILE).read_text(),
                },
            )
            return self._manifest.snapshot(commit)

    def metadata(self) -> Mapping[str, object] | None:
        version = self._workspace.ls_remote(self.ref_name)
        if version is None:
            return None
        manifest = self._manifest.read(version)
        try:
            metadata = manifest_metadata(manifest)
        except ValueError as exc:
            raise ArtifactSourceError(f"invalid artifact metadata at {version}") from exc
        return {key: value for key, value in metadata.items() if key != ARTIFACT_ID_METADATA_KEY}

    def current(self) -> SnapshotRef:
        version = self._workspace.ls_remote(self.ref_name)
        if version is None:
            raise ArtifactNotFoundError("repository has no current artifact")
        return self._manifest.snapshot(version)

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
        snapshot = self.stored_snapshot(commit)
        for artifact_id in artifact_components(snapshot):
            self.bind_artifact_id(artifact_id, snapshot.ref, uploads_lfs=uploads_lfs)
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

    def snapshot_metadata(self, ref: SnapshotRef) -> Mapping[str, object]:
        """The metadata in the snapshot's manifest, read from its commit without its LFS objects."""
        with self._workspace.lock:
            self._workspace.fetch_version(ref.revision)
            return self.stored_snapshot(ref.revision).storage_metadata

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

    def _open_repository(self) -> None:
        with self._workspace.lock:
            self._workspace.open_repository()


class GitLFSContents(StoredContents):
    """The stored content of one ``GitLFSRepositoryBackend`` (its ``contents``).

    Values: each content is a commit with no parent, which holds the files under ``CONTENT_DIRECTORY``. The ref
    of the content ``name`` is ``ref_prefix`` and the SHA-256 of ``name``. The content shares the clone
    ``workspace``, its lock and the snapshot cache with ``backend``.
    """

    def __init__(
        self, backend: GitLFSRepositoryBackend, workspace: GitWorkspace, git_client: GitClient, ref_prefix: str
    ) -> None:
        self.backend = backend
        self.workspace = workspace
        self.git_client = git_client
        self.ref_prefix = ref_prefix

    def ref(self, name: str) -> str:
        """The Git ref of the stored content ``name`` of this scenario."""
        if not isinstance(name, str) or not name:
            raise ValueError("a content's name is a non-empty string")
        return self.ref_prefix + hashlib.sha256(name.encode()).hexdigest()

    def store(self, name: str, directory: Path) -> None:
        """Commit the files of ``directory`` under ``CONTENT_DIRECTORY``, with no parent, and push the commit to
        the content's ref.

        The files keep every name, also ``.gitattributes`` and the manifest's: the backend's own LFS attributes
        are at the commit's root, outside the content. Weight files are LFS objects, so Git LFS keeps one object
        for equal bytes, whatever content or snapshot holds them. A weight file with no other name becomes its
        object by a hard link (``GitWorkspace.write_tree``), and a local repository links it again. So the caller
        must not change such a file in place afterwards; it may remove the file or replace it by a rename. The
        push uploads the LFS objects before the ref moves, so content that exists has its objects on the remote.
        Then the clone drops its links to them (``GitWorkspace.drop_objects``): the repository holds the bytes.
        """
        ref_name = self.ref(name)
        if not directory.is_dir():
            raise ArtifactPublicationError(f"content {name!r} needs an existing directory, not {directory}")
        with self.workspace.lock:
            paths = self.workspace.source_files(directory)
            if any((directory / path).is_symlink() for path in paths):
                # A symlinked tree is stored by its targets' bytes, which only a copy into the work tree resolves.
                self.workspace.orphan_checkout()
                self.workspace.replace_tree(directory, subdirectory=CONTENT_DIRECTORY)
                self.workspace.write_lfs_attributes()
                commit = self.workspace.commit("store content")
            else:
                commit = self.workspace.commit_trees(
                    {CONTENT_DIRECTORY: self.workspace.write_tree(directory, paths)},
                    parent=None,
                    files={".gitattributes": LFS_ATTRIBUTES},
                    message="store content",
                )
            with self.workspace.writing_objects():
                self.workspace.push(f"+{commit}:{ref_name}")
            self.workspace.drop_objects(commit)

    def commit(self, name: str) -> str:
        """The commit of the stored content ``name``; ``ArtifactNotFoundError`` when the repository has none."""
        commit = self.workspace.ls_remote(self.ref(name))
        if commit is None:
            raise ArtifactNotFoundError(f"repository has no content {name!r}")
        return commit

    def materialize(self, name: str) -> Path:
        with self.workspace.lock:
            commit = self.commit(name)
        path = self.backend.materialize(SnapshotRef(commit, None)).local_path
        if path is None:
            raise ArtifactMaterializationError(f"content {name!r} was not made local")
        # Git keeps no directory for content with no file.
        (path / CONTENT_DIRECTORY).mkdir(exist_ok=True)
        return path / CONTENT_DIRECTORY

    def discard(self, name: str) -> None:
        """Delete the content's ref, and mark its cache entry discarded (``mark_discarded``). The discard removes
        no file: the LFS objects that only this content held, and its cache entry, stay until control's sweep
        removes them (``GitLFSArtifactBackend.reclaim_discarded``)."""
        ref_name = self.ref(name)
        with self.workspace.lock:
            commit = self.workspace.ls_remote(ref_name)
            if commit is None:
                return
            try:
                self.workspace.push(f":{ref_name}")
            except ArtifactPublicationError:
                # Another process can remove the ref between the two calls.
                if self.workspace.ls_remote(ref_name) is not None:
                    raise
            self.mark_discarded((commit,))

    def discard_all(self) -> None:
        """Delete every content ref of the scenario, in groups that fit on a command line, and mark their cache
        entries discarded (``mark_discarded``). Then remove the LFS objects of a local repository that no ref
        references (``LocalLFSObjects.reclaim``), as control's sweep does: the cleanup of a deleted scenario calls
        this, so its checkpoints do not wait for the next sweep. When a write runs meanwhile, the next sweep
        removes them."""
        with self.workspace.lock:
            stored = self.workspace.ls_remote_prefix(self.ref_prefix)
            names = sorted(stored)
            for start in range(0, len(names), FETCH_BATCH_COMMITS):
                self.workspace.push(*(f":{name}" for name in names[start : start + FETCH_BATCH_COMMITS]))
            self.mark_discarded(stored.values())
        if self.workspace.local_repository is not None:
            LocalLFSObjects(self.workspace.local_repository).reclaim(self.git_client)

    def mark_discarded(self, commits: Collection[str]) -> None:
        """Write the marker ``<commit>.discarded`` beside each cache entry of the discarded content ``commits``.
        Another process that shares the cache directory can still read the entry, so the discard does not remove
        it: a later sweep does (``GitLFSArtifactBackend.reclaim_discarded``)."""
        for commit in commits:
            if (self.backend.cache_dir / commit).is_dir():
                (self.backend.cache_dir / f"{commit}{DISCARDED_SUFFIX}").touch()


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
        encoded = base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")
        return self._backend_type(
            scenario,
            self._repository,
            work_dir=self._work_dir / encoded,
            cache_dir=self._cache_dir,
            refs=self._refs,
            git_config=self._git_config,
        )

    def has_persisted_registration(self, scenario: str) -> bool:
        if isinstance(self._repository, Path) and not self._repository.exists():
            return False
        encoded = base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")
        ref_name = self._refs.scenario(encoded)
        output = GitClient(self._work_dir / ".registration-check", self._git_config).run(
            ("git", "ls-remote", str(self._repository), ref_name),
            source_error=True,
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
        encoded = base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")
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
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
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
        encoded = base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")
        local = local_directory(str(self._repository))
        if local is not None and self._cache_dir.is_dir():
            self.forget_cached_snapshots(local, encoded)
        # The clone goes last: a process that stops before lists the scenario again when it starts.
        shutil.rmtree(self._work_dir / encoded, ignore_errors=True)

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
        encoded = base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")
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
