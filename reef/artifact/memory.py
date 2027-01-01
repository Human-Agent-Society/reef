from __future__ import annotations

import shutil
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from threading import RLock
from typing import Any, Self

from reef.artifact.artifact import (
    ARTIFACT_ID_METADATA_KEY,
    Artifact,
    ArtifactConflictError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    artifact_components,
    content_metadata,
)
from reef.artifact.backend import ArtifactBackend, RepositoryBackend, RepositoryBackendContext, StoredFiles
from reef.artifact.composite import link_or_copy
from reef.artifact.contents import StoredContents
from reef.artifact.files import directory_checksum
from reef.core.snapshot import SnapshotRef


class _InMemoryStorage:
    def __init__(self, directory: Path | None) -> None:
        self.root = Path(directory) if directory is not None else Path(tempfile.mkdtemp(prefix="reef-artifacts-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.refs: dict[str, SnapshotRef] = {}
        self.paths: dict[str, Path] = {}
        self.metadata: dict[str, dict[str, object]] = {}
        #: The snapshot that each artifact ID is bound to.
        self.artifacts: dict[str, SnapshotRef] = {}

    def copy_artifact(self, source: Path, *, parent_revision: str | None) -> SnapshotRef:
        revision = uuid.uuid4().hex
        destination = self.root / revision
        try:
            shutil.copytree(source, destination)
        except OSError as exc:
            raise ArtifactPublicationError(f"failed to copy artifact into repository from {source}: {exc}") from exc
        ref = SnapshotRef(revision=revision, parent_revision=parent_revision)
        self.refs[revision] = ref
        self.paths[revision] = destination
        return ref


class InMemoryContents(StoredContents):
    """The stored content of one ``InMemoryRepositoryBackend`` (its ``contents``).

    Values: the files of each store of a content are in a new directory under ``root``. ``lock`` is the lock of
    the backend's storage, so a snapshot made of a content reads it in the same step.
    """

    def __init__(self, root: Path, lock: RLock) -> None:
        self.root = root
        self.lock = lock
        #: The directories of each stored content, by its name: the last holds its files now, and those before
        #: held the files that a later ``store`` replaced.
        self.by_name: dict[str, list[Path]] = {}

    def store(self, name: str, directory: Path) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("a content's name is a non-empty string")
        destination = self.root / f"content-{uuid.uuid4().hex}"
        try:
            shutil.copytree(directory, destination)
        except OSError as exc:
            shutil.rmtree(destination, ignore_errors=True)
            raise ArtifactPublicationError(f"failed to store content {name!r} from {directory}: {exc}") from exc
        with self.lock:
            # A reader can hold the directory of the files before, so it stays until the content is discarded.
            self.by_name.setdefault(name, []).append(destination)

    def materialize(self, name: str) -> Path:
        with self.lock:
            stored = self.by_name.get(name)
        if not stored:
            raise ArtifactNotFoundError(f"repository has no content {name!r}")
        return stored[-1]

    def discard(self, name: str) -> None:
        with self.lock:
            stored = self.by_name.pop(name, [])
        for path in stored:
            shutil.rmtree(path, ignore_errors=True)

    def discard_all(self) -> None:
        with self.lock:
            stored = [path for paths in self.by_name.values() for path in paths]
            self.by_name.clear()
        for path in stored:
            shutil.rmtree(path, ignore_errors=True)


class InMemoryRepositoryBackend(RepositoryBackend):
    """One scenario's snapshots in process memory, with their files under ``directory`` (a new temporary
    directory when ``None``)."""

    contents: InMemoryContents

    def __init__(self, scenario: str, *, directory: Path | None = None) -> None:
        if not scenario:
            raise ValueError("scenario must be non-empty")
        self._storage = _InMemoryStorage(directory)
        self.root = self._storage.root
        self.contents = InMemoryContents(self._storage.root, self._storage.lock)
        self._current: SnapshotRef | None = None
        self._metadata: dict[str, object] | None = None

    @classmethod
    def factory(cls, *, directory: Path | None = None) -> ArtifactBackend:
        return _InMemoryArtifactBackend(cls, directory)

    def resolve_snapshot(self, revision: str) -> SnapshotRef:
        ref = self._storage.refs.get(revision)
        if ref is not None:
            return ref
        raise ArtifactNotFoundError(f"snapshot does not exist: {revision}")

    def artifact_snapshot(self, artifact_id: str) -> SnapshotRef:
        with self._storage.lock:
            ref = self._storage.artifacts.get(artifact_id)
        if ref is None:
            raise ArtifactNotFoundError(f"repository has no artifact {artifact_id!r}")
        return ref

    def artifact_content(self, ref: SnapshotRef, artifact_id: str) -> tuple[str, dict[str, object]]:
        """The checksum of the files, and the metadata (``content_metadata``), of the artifact ``artifact_id`` in
        ``ref``."""
        snapshot = self.materialize(ref)
        component = artifact_components(snapshot)[artifact_id]
        files = snapshot if component is None else snapshot.component(component)
        if files.local_path is None:
            raise ArtifactPublicationError("stored artifacts require local files")
        return directory_checksum(files.local_path), content_metadata(snapshot, component)

    def bind_artifact_ids(self, snapshot: Artifact) -> None:
        """Bind each artifact ID of the stored ``snapshot`` to it, as ``artifact_snapshot`` states."""
        for artifact_id in artifact_components(snapshot):
            with self._storage.lock:
                bound = self._storage.artifacts.setdefault(artifact_id, snapshot.ref)
            if bound != snapshot.ref and self.artifact_content(bound, artifact_id) != self.artifact_content(
                snapshot.ref, artifact_id
            ):
                raise ArtifactConflictError(f"artifact {artifact_id!r} already names different files or metadata")

    def register(self, root: Artifact, *, metadata: Mapping[str, object]) -> SnapshotRef:
        if root.local_path is None or not root.local_path.is_dir():
            raise ArtifactPublicationError("a root snapshot needs an existing local artifact directory")
        with self._storage.lock:
            if self._current is not None:
                return self._current
            ref = self._storage.copy_artifact(root.local_path, parent_revision=None)
            stored_metadata = {**root.storage_metadata, **dict(metadata)}
            self._storage.metadata[ref.revision] = stored_metadata
            self.bind_artifact_ids(self.materialize(ref))
            self._current = ref
            self._metadata = dict(stored_metadata)
            return ref

    def forget_head(self) -> None:
        """Drop the head and its metadata, so ``metadata`` is None: the scenario's registration was archived. The
        snapshots and the stored content stay, until ``InMemoryContents.discard_all`` removes the content."""
        with self._storage.lock:
            self._current = None
            self._metadata = None

    def metadata(self) -> Mapping[str, object] | None:
        if self._current is None:
            return None
        return {key: value for key, value in (self._metadata or {}).items() if key != ARTIFACT_ID_METADATA_KEY}

    def current(self) -> SnapshotRef:
        if self._current is None:
            raise ArtifactNotFoundError("repository has no current artifact")
        return self._current

    def materialize(self, ref: SnapshotRef) -> Artifact:
        path = self._storage.paths.get(ref.revision)
        if path is None or not path.is_dir():
            raise ArtifactMaterializationError(f"snapshot does not exist: {ref.revision}")
        return Artifact(ref, None, local_path=path, metadata=self._storage.metadata.get(ref.revision))

    def publish(
        self,
        artifact: Artifact,
        *,
        expected_parent: SnapshotRef,
        advance_head: bool = True,
    ) -> SnapshotRef:
        if artifact.local_path is None or not artifact.local_path.is_dir():
            raise ArtifactPublicationError("artifact ref must contain an existing local artifact directory")
        with self._storage.lock:
            current = self.current()
            if current.revision != expected_parent.revision:
                raise ArtifactConflictError(
                    f"repository is at {current.revision}, not expected parent {expected_parent.revision}"
                )
            ref = self._storage.copy_artifact(
                artifact.local_path,
                parent_revision=current.revision,
            )
            self._storage.metadata[ref.revision] = artifact.storage_metadata
            self.bind_artifact_ids(self.materialize(ref))
            # advance_head=False mints a pending snapshot the head does not move to.
            if advance_head:
                self._current = ref
                self._metadata = artifact.storage_metadata
            return ref

    def publish_parts(
        self,
        parts: Mapping[str | None, StoredFiles],
        *,
        metadata: Mapping[str, object],
        expected_parent: SnapshotRef,
        advance_head: bool,
    ) -> SnapshotRef:
        """Copy the named files into a new snapshot directory, by hard link where the filesystem allows."""
        with self._storage.lock:
            current = self.current()
            if current.revision != expected_parent.revision:
                raise ArtifactConflictError(f"repository advanced from {expected_parent.revision}")
            sources: dict[str | None, Path] = {}
            for directory, part in parts.items():
                if part.content is not None:
                    sources[directory] = self.contents.materialize(part.content)
                else:
                    local_path = self.resolve_artifact(str(part.artifact_id)).local_path
                    if local_path is None:
                        raise ArtifactPublicationError(f"artifact {part.artifact_id!r} has no stored files")
                    sources[directory] = local_path
            revision = uuid.uuid4().hex
            destination = self._storage.root / revision
            try:
                for directory, source in sources.items():
                    target = destination if directory is None else destination / directory
                    if source.is_dir():
                        shutil.copytree(source, target, copy_function=link_or_copy)
                    else:
                        target.mkdir(parents=True)
                destination.mkdir(exist_ok=True)
            except OSError as exc:
                shutil.rmtree(destination, ignore_errors=True)
                raise ArtifactPublicationError(f"failed to store a snapshot of stored files: {exc}") from exc
            ref = SnapshotRef(revision=revision, parent_revision=current.revision)
            self._storage.refs[revision] = ref
            self._storage.paths[revision] = destination
            self._storage.metadata[revision] = dict(metadata)
            self.bind_artifact_ids(self.materialize(ref))
            if advance_head:
                self._current = ref
                self._metadata = dict(metadata)
            return ref

    def snapshot_metadata(self, ref: SnapshotRef) -> Mapping[str, object]:
        # Like materialize(), read the immutable entry directly. Each revision is new,
        # and its metadata is installed before the snapshot is published. Copying the
        # next revision holds the writer lock but never changes an existing entry.
        metadata = self._storage.metadata.get(ref.revision)
        if metadata is None:
            raise ArtifactMaterializationError(f"snapshot does not exist: {ref.revision}")
        return dict(metadata)

    def commit_snapshot(self, ref: SnapshotRef, *, expected_parent: SnapshotRef) -> None:
        with self._storage.lock:
            current = self.current()
            if self._storage.refs.get(ref.revision) != ref or ref.parent_revision != expected_parent.revision:
                raise ArtifactPublicationError("committed snapshot differs from its staged identity or parent")
            if current == ref:
                return
            if current != expected_parent:
                raise ArtifactConflictError("repository head changed before the staged snapshot was committed")
            self._current = ref
            self._metadata = dict(self._storage.metadata[ref.revision])


class _InMemoryArtifactBackend(ArtifactBackend):
    """Scenario backends whose store lives in this process; ``InMemoryRepositoryBackend.factory`` makes one.

    A restart loses every registration, snapshot and deletion mark, and another process sees none of them. Thus no
    deployment can name it in ``storage.artifact_backend``: ``from_config`` refuses.
    """

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
        raise ValueError(
            "the in-memory artifact backend keeps nothing across a restart or between processes; "
            "use git_lfs or a backend on durable storage"
        )

    def __init__(self, backend_type: type[InMemoryRepositoryBackend], directory: Path | None) -> None:
        super().__init__()
        self._backend_type = backend_type
        self._directory = None if directory is None else Path(directory)
        #: The scenarios whose registration this factory archived. The store lives in this process only.
        self.archived: set[str] = set()
        #: The backend that this factory built for each scenario: the store of its snapshots and content.
        self.built: dict[str, InMemoryRepositoryBackend] = {}

    def build_backend(self, scenario: str) -> InMemoryRepositoryBackend:
        """The backend in ``built``, or a new one: a scenario has one store, however often its backend is opened."""
        with self._lock:
            backend = self.built.get(scenario)
            if backend is None:
                backend = self.built[scenario] = self._backend_type(scenario, directory=self._directory)
        return backend

    def archive_registration(self, scenario: str) -> tuple[str, ...]:
        """Archive as ``ArtifactBackend.archive_registration`` does, and keep the scenario's backend
        with no head (``InMemoryRepositoryBackend.forget_head``): the backend is the only holder of the scenario's
        stored content, so a later ``InMemoryContents.discard_all`` of the deleted scenario finds it."""
        archived = super().archive_registration(scenario)
        with self._lock:
            backend = self.built.get(scenario)
            if backend is not None:
                backend.forget_head()
                self._backends[scenario] = backend
        return archived

    def forget_local_state(self, scenario: str) -> None:
        """Drop the scenario's backend from ``built``, and its snapshots with it, once its content is discarded. A
        backend that still holds content stays, because it is the store: the next discard finds the content there."""
        with self._lock:
            backend = self.built.get(scenario)
            if backend is not None and not backend.contents.by_name:
                self.built.pop(scenario)

    def archive_persisted_registration(self, scenario: str) -> tuple[str, ...]:
        self.archived.add(scenario)
        return ()

    def has_archived_registration(self, scenario: str) -> bool:
        return scenario in self.archived
