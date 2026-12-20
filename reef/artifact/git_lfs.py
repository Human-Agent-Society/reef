from __future__ import annotations

import base64
import hashlib
import os
import shutil
import time
import uuid
from collections.abc import Collection, Mapping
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
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs_contents import (
    DISCARDED_SUFFIX,
    ArtifactManifest,
    GitLFSContents,
    check_tools,
    initialize_local_repository,
    manifest_metadata,
    token_config,
)
from reef.artifact.git_lfs_publish import GitLFSPublisher, GitLFSPublishHost
from reef.artifact.git_lfs_workspace import (
    HUB_REFS,
    LFS_ATTRIBUTES,
    REEF_REFS,
    REF_LAYOUTS,
    GitWorkspace,
    LocalLFSObjects,
    RefLayout,
    local_directory,
)
from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.core.snapshot import SnapshotRef


class GitLFSRepositoryBackend(RepositoryBackend, GitLFSPublishHost):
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
        self.contents = GitLFSContents(self, self._workspace, self._git_client, refs.contents(encoded), self.cache_dir)
        self.publisher = GitLFSPublisher(self)
        self._open_repository()
        other = HUB_REFS if refs == REEF_REFS else REEF_REFS
        if self._workspace.git("ls-remote", "origin", *other.patterns):
            raise ArtifactSourceError(
                f"artifact repository {self.repository} keeps its refs under {other.moving} and {other.fixed}; "
                "configure the storage.artifact_backend refs that match it"
            )

    def materialize(self, ref: SnapshotRef) -> Artifact:
        return self.publisher.materialize(ref)

    def materialize_component(self, ref: SnapshotRef, name: str) -> Artifact:
        return self.publisher.materialize_component(ref, name)

    def materialize_component_files(
        self, ref: SnapshotRef, name: str | None, paths: tuple[str, ...] | None
    ) -> Artifact:
        return self.publisher.materialize_component_files(ref, name, paths)

    def publish(
        self,
        artifact: Artifact,
        *,
        expected_parent: SnapshotRef,
        advance_head: bool = True,
    ) -> SnapshotRef:
        return self.publisher.publish(artifact, expected_parent=expected_parent, advance_head=advance_head)

    def publish_parts(
        self,
        parts: Mapping[str | None, StoredFiles],
        *,
        metadata: Mapping[str, object],
        expected_parent: SnapshotRef,
        advance_head: bool,
    ) -> SnapshotRef:
        return self.publisher.publish_parts(
            parts, metadata=metadata, expected_parent=expected_parent, advance_head=advance_head
        )

    def commit_snapshot(self, ref: SnapshotRef, *, expected_parent: SnapshotRef) -> None:
        self.publisher.commit_snapshot(ref, expected_parent=expected_parent)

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

    def bind_artifact_ids(self, snapshot: Artifact, *, uploads_lfs: bool = True) -> None:
        """Bind each artifact ID of the stored ``snapshot`` to it, as ``artifact_snapshot`` states: push the
        immutable binding ref of the ID unless it exists, and fetch an existing one to compare its content.
        ``uploads_lfs`` is as for ``GitWorkspace.push``."""
        ref = snapshot.ref
        for artifact_id in artifact_components(snapshot):
            ref_name = self.artifact_ref_name(artifact_id)
            existing = self._workspace.ls_remote(ref_name)
            if existing is None:
                try:
                    self._workspace.force_push_with_lease(
                        f"--force-with-lease={ref_name}:", f"{ref.revision}:{ref_name}", uploads_lfs=uploads_lfs
                    )
                    continue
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
            self.publisher.cache_snapshot(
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

    def snapshot_metadata(self, ref: SnapshotRef) -> Mapping[str, object]:
        """The metadata in the snapshot's manifest, read from its commit without its LFS objects."""
        with self._workspace.lock:
            self._workspace.fetch_version(ref.revision)
            return self.stored_snapshot(ref.revision).storage_metadata

    def _open_repository(self) -> None:
        with self._workspace.lock:
            self._workspace.open_repository()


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
