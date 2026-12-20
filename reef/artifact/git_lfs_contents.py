from __future__ import annotations

import base64
import hashlib
import json
import shutil
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from urllib.parse import urlsplit

from reef.artifact.artifact import (
    MANIFEST_FILE,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
)
from reef.artifact.backend import RepositoryBackend
from reef.artifact.contents import StoredContents
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs_workspace import (
    FETCH_BATCH_COMMITS,
    LFS_ATTRIBUTES,
    GitWorkspace,
    LocalLFSObjects,
    write_fresh,
)
from reef.core.snapshot import SnapshotRef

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


class GitLFSContents(StoredContents):
    """The stored content of one ``GitLFSRepositoryBackend`` (its ``contents``).

    Values: each content is a commit with no parent, which holds the files under ``CONTENT_DIRECTORY``. The ref
    of the content ``name`` is ``ref_prefix`` and the SHA-256 of ``name``. The content shares the clone
    ``workspace``, its lock and the snapshot cache with ``backend``.
    """

    def __init__(
        self,
        backend: RepositoryBackend,
        workspace: GitWorkspace,
        git_client: GitClient,
        ref_prefix: str,
        cache_dir: Path,
    ) -> None:
        self.backend = backend
        self.workspace = workspace
        self.git_client = git_client
        self.ref_prefix = ref_prefix
        self.cache_dir = cache_dir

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
            if (self.cache_dir / commit).is_dir():
                (self.cache_dir / f"{commit}{DISCARDED_SUFFIX}").touch()
