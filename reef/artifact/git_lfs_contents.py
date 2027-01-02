from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from collections.abc import Collection, Mapping
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from reef.artifact.artifact import (
    MANIFEST_FILE,
    ArtifactError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
)
from reef.artifact.contents import StoredContents
from reef.artifact.git_client import COMMAND_BATCH_SIZE, GitClient, RefUpdate
from reef.artifact.git_lfs_objects import LFS_ATTRIBUTES, LocalLFSObjects
from reef.artifact.git_lfs_tree import text_change
from reef.artifact.git_lfs_workspace import GitWorkspace
from reef.core.snapshot import SnapshotRef

logger = logging.getLogger(__name__)

#: The directory of a content commit that holds the content's files, beside the backend's own LFS attributes.
CONTENT_DIRECTORY = "content"


#: A marker beside a cache entry ``<commit>`` of discarded content: ``<commit>.discarded``.
DISCARDED_SUFFIX = ".discarded"


#: ``(PATH, PATHEXT)`` environments where ``check_tools`` already verified ``git`` and ``git lfs``.
VERIFIED_TOOL_PATHS: set[tuple[str | None, str | None]] = set()
TOOL_CHECK_LOCK = Lock()


def check_tools() -> None:
    """Verify that ``git`` and ``git lfs`` run on the current ``PATH``, caching successes per ``PATH``."""
    key = (os.environ.get("PATH"), os.environ.get("PATHEXT"))
    with TOOL_CHECK_LOCK:
        if key in VERIFIED_TOOL_PATHS:
            return
        git = GitClient(Path())
        git.run(("git", "--version"), source_error=True)
        try:
            git.run(("git", "lfs", "version"), source_error=True)
        except ArtifactSourceError as exc:
            raise ArtifactSourceError(f"{exc}; install the Git LFS system package before starting Reef") from exc
        VERIFIED_TOOL_PATHS.add(key)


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


def read_manifest(workspace: GitWorkspace, commit: str) -> Mapping[str, object]:
    """Read the manifest from a commit already present in the workspace, caching immutable commits."""
    cached = workspace.cached_manifest(commit)
    if cached is not None:
        return cached
    raw = workspace.client.git("show", f"{commit}:{MANIFEST_FILE}")
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ArtifactSourceError(f"invalid artifact manifest at {commit}") from exc
    if not isinstance(manifest, Mapping):
        raise ArtifactSourceError(f"invalid artifact manifest at {commit}")
    workspace.remember_manifest(commit, manifest)
    return manifest


def manifest_snapshot(commit: str, manifest: Mapping[str, object]) -> SnapshotRef:
    """Pair the commit ID with the parent recorded in its manifest."""
    try:
        return SnapshotRef(revision=commit, parent_revision=manifest_parent(manifest))
    except TypeError as exc:
        raise ArtifactSourceError(f"invalid artifact manifest at {commit}") from exc


class GitLFSContents(StoredContents):
    """The stored content of one ``GitLFSRepositoryBackend`` (its ``contents``).

    Values: ``workspace`` supplies the clone, lock and cache shared with snapshot operations.
    Its ref layout and scenario determine ``ref_prefix``. Each nonempty content name maps to
    this prefix followed by the SHA-256 of its UTF-8 bytes. The ref points to a parentless
    commit with the files under ``CONTENT_DIRECTORY``. Discard removes the ref and marks
    any cached commit for a later sweep.
    """

    def __init__(self, workspace: GitWorkspace) -> None:
        self.workspace = workspace
        self.ref_prefix = workspace.refs.contents(workspace.encoded_scenario)
        #: The commit that the ref of each content had when a snapshot was last made of it, by name, until ``discard``.
        self.known_commits: dict[str, str] = {}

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
        object by a hard link (``link_lfs_objects``). So the caller must not change such a file in
        place afterwards; it may remove the file or replace it by a rename. The repository gets the LFS objects
        before the ref moves (``GitWorkspace.upload_objects``), so content that exists has its objects there.
        """
        ref_name = self.ref(name)
        if not directory.is_dir():
            raise ArtifactPublicationError(f"content {name!r} needs an existing directory, not {directory}")
        with (
            self.workspace.lock,
            self.workspace.source_files(directory) as (source, paths),
            self.workspace.writing_objects(),
        ):
            changes, object_ids = self.workspace.file_changes(source, paths, directory=CONTENT_DIRECTORY)
            commit = self.workspace.commit(
                changes + text_change(".gitattributes", LFS_ATTRIBUTES), parent=None, message="store content"
            )
            try:
                self.workspace.upload_objects(object_ids)
                self.workspace.push(RefUpdate(ref_name, commit))
            except (ArtifactError, OSError):
                # The clone's ref of the commit keeps its objects, and a discard finds no commit when the repository
                # has no ref. When the push made the ref and its answer was lost, a discard deletes that ref.
                self.workspace.forget_commits((commit,))
                raise

    def commit(self, name: str) -> str:
        """The commit of the stored content ``name``; ``ArtifactNotFoundError`` when the repository has none."""
        ref_name = self.ref(name)
        commit = self.workspace.ls_remote(ref_name).get(ref_name)
        if commit is None:
            raise ArtifactNotFoundError(f"repository has no content {name!r}")
        return commit

    def materialize(self, name: str) -> Path:
        """Check out the commit of ``name`` and return its content directory, even when empty."""
        commit = self.commit(name)
        path = self.workspace.cache_dir / commit
        self.workspace.cache_checkout(path, commit)
        # Git keeps no directory for content with no file.
        (path / CONTENT_DIRECTORY).mkdir(exist_ok=True)
        return path / CONTENT_DIRECTORY

    def discard(self, name: str) -> None:
        """Delete the content's ref, and the refs of the clone that keep its commit (``GitWorkspace.forget_commits``),
        and mark its cache entry discarded (``mark_discarded``). The discard removes no file: the LFS objects that only
        this content held, and its cache entry, stay until control's sweep removes them
        (``GitLFSArtifactBackend.reclaim_discarded``). Git removes the other objects of the clone later."""
        ref_name = self.ref(name)
        commit = self.known_commits.pop(name, None) or self.workspace.ls_remote(ref_name).get(ref_name)
        while commit is not None:
            # A marker of content that keeps its ref removes nothing.
            self.mark_discarded((commit,))
            try:
                self.workspace.push(RefUpdate(ref_name, None, commit))
            except ArtifactPublicationError:
                # The answer of the push can be lost, and another process can remove the ref or store other content
                # meanwhile.
                current = self.workspace.ls_remote(ref_name).get(ref_name)
                if current == commit:
                    raise
            else:
                current = None
            # The ref no longer holds the commit.
            self.workspace.forget_commits((commit,))
            commit = current

    def discard_all(self) -> None:
        """Delete every content ref of the scenario, in groups that fit on a command line, and mark their cache
        entries discarded (``mark_discarded``). Then remove the LFS objects of a local repository that no ref
        references (``LocalLFSObjects.reclaim``), as control's sweep does: the cleanup of a deleted scenario calls
        this, so its checkpoints do not wait for the next sweep. When a write runs meanwhile, the next sweep
        removes them."""
        with self.workspace.lock:
            stored = self.workspace.ls_remote(f"{self.ref_prefix}*")
            names = sorted(stored)
            # A marker of content that keeps its ref removes nothing, and a retry finds no ref to mark.
            self.mark_discarded(stored.values())
            for start in range(0, len(names), COMMAND_BATCH_SIZE):
                deletions = [RefUpdate(name, None) for name in names[start : start + COMMAND_BATCH_SIZE]]
                self.workspace.push(*deletions, atomic=False)
        if self.workspace.local_repository is not None:
            LocalLFSObjects(self.workspace.local_repository).reclaim(self.workspace.client)

    def mark_discarded(self, commits: Collection[str]) -> None:
        """Write the marker ``<commit>.discarded`` beside each cache entry of the discarded content ``commits``.
        Another process that shares the cache directory can still read the entry, so the discard does not remove
        it: a later sweep does (``GitLFSArtifactBackend.reclaim_discarded``). A marker that cannot be written is
        logged: the entry then stays on this host's disk, and the discard still removes the content's ref."""
        for commit in commits:
            marker = self.workspace.cache_dir / f"{commit}{DISCARDED_SUFFIX}"
            try:
                # Python 3.12's is_dir raises PermissionError for a cache directory that this process cannot read.
                if (self.workspace.cache_dir / commit).is_dir():
                    marker.touch()
            except OSError:
                logger.warning("cannot mark the discarded content at %s", marker, exc_info=True)
