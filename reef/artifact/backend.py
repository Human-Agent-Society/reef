"""Artifact and repository backend contracts, stored file handles, and default starts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from threading import Lock
from time import monotonic
from typing import Any, Self

from reef.artifact.artifact import (
    Artifact,
    ArtifactConflictError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactRepository,
    SnapshotRef,
    artifact_components,
)
from reef.artifact.contents import StoredContents
from reef.core.plugins import Plugin


@dataclass(frozen=True)
class FileDownload:
    """One file of a snapshot that a client downloads straight from a repository backend's storage.

    Values: ``path`` is the file's path in the snapshot, as the materialized snapshot names it: a relative POSIX
    path, not empty, with no ``.`` or ``..`` part. ``byte_count`` is the file's size, at least 0. ``url`` is an
    absolute ``https`` or ``http`` URL that opens the file with a GET and no Reef credential until ``expires_at``
    (Unix seconds, positive).

    Purpose: ``RepositoryBackend.file_downloads`` makes them, and the data service's artifact file list gives them
    to clients, so that the bytes of a large artifact do not pass through a Reef process.
    """

    path: str
    byte_count: int
    url: str
    expires_at: int

    def __post_init__(self) -> None:
        parts = PurePosixPath(self.path).parts if isinstance(self.path, str) else ()
        if not parts or PurePosixPath(self.path).is_absolute() or any(part in (".", "..") for part in parts):
            raise ValueError(f"a file download's path is a relative path in the snapshot, got {self.path!r}")
        if isinstance(self.byte_count, bool) or not isinstance(self.byte_count, int) or self.byte_count < 0:
            raise ValueError("a file download's byte_count is an int of at least 0")
        if not isinstance(self.url, str) or not self.url.startswith(("https://", "http://")):
            raise ValueError("a file download's url is an absolute http or https URL")
        if isinstance(self.expires_at, bool) or not isinstance(self.expires_at, int) or self.expires_at <= 0:
            raise ValueError("a file download's expires_at is a positive int of Unix seconds")


@dataclass(frozen=True)
class StoredFiles:
    """The files of one artifact, named where a repository backend holds them already.

    Values: exactly one of ``content`` and ``artifact_id`` is a non-empty string, and the other is None.
    ``content`` names stored content of the repository (``RepositoryBackend.contents``). ``artifact_id`` names
    an artifact that a stored snapshot of the repository binds: the files are that snapshot's files of the
    artifact, without the files that the backend adds to a snapshot.

    Purpose: the committer makes them for the snapshot of a training commit, and
    ``RepositoryBackend.publish_stored`` reads them, so that the process that commits a snapshot need not hold
    its files.
    """

    content: str | None = None
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        named = [value for value in (self.content, self.artifact_id) if value is not None]
        if len(named) != 1 or not isinstance(named[0], str) or not named[0]:
            raise ValueError("stored files name exactly one of content and artifact_id, a non-empty string")


#: The files of a snapshot to publish: of a flat snapshot, or of each component of a snapshot of several.
StoredTree = StoredFiles | Mapping[str, StoredFiles]


class RepositoryBackend(ArtifactRepository):
    """Durable storage bound to one scenario repository.

    A backend shares no snapshot between scenarios.

    A snapshot is published in two steps: ``publish(advance_head=False)`` stores it without moving the head, and
    ``commit_snapshot`` moves the head to it after the scenario's commit history holds it. A head that a failure
    left behind is repaired from the commit history; the head never overrides committed scenario state.

    Besides its snapshots, the repository holds stored content (``contents``): named file trees that no head moves
    to. The process that has a checkpoint's files stores them (``StoredContents.store``), and another process
    commits them as a snapshot by name (``publish_stored``, whose storage part a backend implements as
    ``publish_parts``). A snapshot made of a content keeps its files after the content is discarded.

    A subclass sets ``contents`` when it is constructed.
    """

    #: The stored content of the repository.
    contents: StoredContents

    def publish_stored(
        self,
        files: StoredTree,
        *,
        metadata: Mapping[str, object],
        expected_parent: SnapshotRef,
        advance_head: bool = True,
    ) -> SnapshotRef:
        """Store a snapshot of files that the repository holds already, and return it; the caller reads no file.

        The new snapshot has the parent ``expected_parent`` and the metadata ``metadata``, which is complete: it
        holds the component manifest and the artifact IDs, as ``Artifact.storage_metadata`` gives them for
        ``publish``. For one ``StoredFiles``, the snapshot's files are those files, at its root. For a mapping,
        the snapshot holds the files of each value, byte for byte, in the directory that its key names; a value
        with no files gives no file. The backend binds the artifact IDs of the metadata (``bind_artifact_ids``)
        and moves the head as ``publish`` does for ``advance_head``. Every named content stays stored.

        The head must be ``expected_parent``, also when ``advance_head`` is false: this method checks it first,
        and a backend that moves the head checks it again in the same step as the move.

        Raise ``ArtifactConflictError`` when the head is not ``expected_parent`` or an artifact ID of the
        metadata names other content, ``ArtifactNotFoundError`` when the repository holds no such content or
        binds no such artifact, and ``ArtifactPublicationError`` when the snapshot cannot be stored. The head
        does not move then. A failure after the snapshot was stored can leave it stored with its artifact IDs
        bound, and no head on it: a repeated call with the same artifact IDs and files is safe, and the committer
        finds such a snapshot by its artifact ID.
        """
        current = self.current()
        if current.revision != expected_parent.revision:
            raise ArtifactConflictError(
                f"repository is at {current.revision}, not expected parent {expected_parent.revision}"
            )
        parts: dict[str | None, StoredFiles] = {}
        if isinstance(files, StoredFiles):
            parts[None] = files
        else:
            parts.update(files)
        return self.publish_parts(parts, metadata=metadata, expected_parent=expected_parent, advance_head=advance_head)

    @abstractmethod
    def publish_parts(
        self,
        parts: Mapping[str | None, StoredFiles],
        *,
        metadata: Mapping[str, object],
        expected_parent: SnapshotRef,
        advance_head: bool,
    ) -> SnapshotRef:
        """The backend's part of ``publish_stored``, which has checked the head once: store the snapshot of
        ``parts`` and move the head for ``advance_head``. ``parts`` has the one key None for a flat snapshot,
        else the directory of each component. Make the snapshot inside the storage, for example with a server-side
        copy, so that the calling process downloads no file."""

    def snapshot_metadata(self, ref: SnapshotRef) -> Mapping[str, object]:
        """The metadata that the stored snapshot ``ref`` was published or registered with.

        The result is the snapshot's storage metadata (``Artifact.storage_metadata``). This default materializes
        the snapshot. A backend whose snapshots hold large files reads the metadata without them. Raise
        ``ArtifactError`` for a snapshot that the repository does not hold.
        """
        return self.materialize(ref).storage_metadata

    @abstractmethod
    def artifact_snapshot(self, artifact_id: str) -> SnapshotRef:
        """The stored snapshot that ``artifact_id`` is bound to in this repository.

        Raise ``ArtifactNotFoundError`` when this repository has no binding for the ID.
        """

    def artifact_snapshots(self, artifact_ids: Collection[str]) -> dict[str, SnapshotRef]:
        """The stored snapshot of each of ``artifact_ids`` that has a binding; an ID without a binding is absent.

        This default makes one lookup for each ID. A backend whose lookup is slow can look up all of them at once.
        """
        snapshots = {}
        for artifact_id in artifact_ids:
            try:
                snapshots[artifact_id] = self.artifact_snapshot(artifact_id)
            except ArtifactNotFoundError:
                continue
        return snapshots

    def resolve_artifact(self, artifact_id: str, paths: tuple[str, ...] | None = None) -> Artifact:
        """Materialize the component that ``artifact_id`` names, without a caller knowing its snapshot or path,
        and without the files of the other components of that snapshot where the backend can
        (``materialize_component_files``): all its files, or at least those of ``paths``.

        Raise ``ArtifactNotFoundError`` when this repository has no binding for the ID.
        """
        ref = self.artifact_snapshot(artifact_id)
        snapshot = Artifact(ref, None, metadata=self.snapshot_metadata(ref))
        components = artifact_components(snapshot)
        if artifact_id not in components:
            raise ArtifactPublicationError(f"artifact binding does not contain {artifact_id!r}")
        component = components[artifact_id]
        manifest = snapshot.components
        if component is None or manifest is None or manifest.single:
            return self.materialize_component_files(ref, None, paths)
        # Only the files of this artifact are made local, not the other components of its snapshot.
        return self.materialize_component_files(ref, component, paths)

    @abstractmethod
    def bind_artifact_id(self, artifact_id: str, ref: SnapshotRef) -> None:
        """Bind ``artifact_id`` to the stored snapshot ``ref`` unless it is bound already.

        A binding never changes. An ID bound to another snapshot that holds the same files and metadata
        (``content_metadata``) for the artifact keeps that binding, so a repeated publication is safe. Raise
        ``ArtifactConflictError`` when the ID is bound to a snapshot that holds other files or metadata for it. The
        backend stores the binding with the snapshot, so the ID names the same files and metadata after a restart.
        """

    def bind_artifact_ids(self, snapshot: Artifact) -> None:
        """Bind each artifact ID in the stored ``snapshot`` to it (``bind_artifact_id``), before a head moves to it.

        ``snapshot`` needs its metadata, not its files. IDs bound before a failure stay bound, so a repeated call
        completes the rest. A backend whose ``bind_artifact_id`` returns a value follows the contract of an older
        Reef, which left the check of the content to this method: ``TypeError``, so that no conflict passes unseen.
        """
        for artifact_id in artifact_components(snapshot):
            # The old contract returned the earlier binding; the value is checked, so mypy's no-value rule is off.
            earlier = self.bind_artifact_id(artifact_id, snapshot.ref)  # type: ignore[func-returns-value]
            if earlier is not None:
                raise TypeError(
                    f"{type(self).__name__}.bind_artifact_id returned {earlier!r}: it returns None, and raises "
                    "ArtifactConflictError when the ID is bound to other files or metadata"
                )

    def file_downloads(self, ref: SnapshotRef, expires_in_seconds: int) -> tuple[FileDownload, ...] | None:
        """Every file of the snapshot ``ref``, in path order, each with a URL that opens it for ``expires_in_seconds``
        seconds; the backend lists and signs them without materializing the snapshot.

        None, the default, when this backend keeps no copy of its snapshots that a client can open; Reef then lists
        the files of the materialized snapshot, and serves them itself. Raise ``ArtifactNotFoundError`` when the
        backend holds no snapshot ``ref``.
        """
        return None

    def snapshot_uri(self, ref: SnapshotRef) -> str | None:
        """The URI of the directory of the snapshot ``ref``, as ``ArtifactSources`` reads it, ending with ``/``.

        Another scenario imports the snapshot from this URI, also in another deployment that can read the backend's
        storage. None, the default, when the backend keeps no copy that a URI names. Raise ``ArtifactNotFoundError``
        when the backend holds no snapshot ``ref``.
        """
        return None

    @abstractmethod
    def resolve_snapshot(self, revision: str) -> SnapshotRef:
        """The stored snapshot that the backend revision ``revision`` names in this repository.

        Raise ``ArtifactNotFoundError`` for a snapshot the repository does not hold.
        """

    @abstractmethod
    def register(self, root: Artifact, *, metadata: Mapping[str, object]) -> SnapshotRef:
        """Register the scenario with ``root`` as its root snapshot, and return the scenario's head.

        ``root`` is an unpublished artifact whose ``local_path`` is a directory. When the scenario has no head, the
        backend stores the files of ``root`` as a snapshot with no parent, with its artifact IDs and ``metadata``, and makes that snapshot the head in one atomic step. When the scenario has a head, also one
        that another caller registered first, the backend stores nothing and returns that head. Raise
        ``ArtifactPublicationError`` when the files cannot be stored.
        """

    @abstractmethod
    def metadata(self) -> Mapping[str, object] | None:
        """The storage metadata of the head snapshot without ``ARTIFACT_ID_METADATA_KEY``; None when the scenario
        has no head."""

    @abstractmethod
    def current(self) -> SnapshotRef:
        """The head snapshot. Raise ``ArtifactNotFoundError`` when the scenario has no head."""

    @abstractmethod
    def publish(
        self,
        artifact: Artifact,
        *,
        expected_parent: SnapshotRef,
        advance_head: bool = True,
    ) -> SnapshotRef:
        """Store the files and metadata of ``artifact`` as a snapshot with the parent ``expected_parent``, and
        return it.

        With ``advance_head`` false the snapshot is staged: it is stored and resolvable, and the head does not
        move. ``commit_snapshot`` moves the head to it later.
        """

    @abstractmethod
    def commit_snapshot(self, ref: SnapshotRef, *, expected_parent: SnapshotRef) -> None:
        """Move the head from ``expected_parent`` to the staged snapshot ``ref``, after the scenario committed it.

        The files of ``ref`` are not stored again. A head that is ``ref`` already changes nothing, so recovery can
        repeat a move that was interrupted. Raise ``ArtifactConflictError`` when the head is another snapshot.
        """


@dataclass(frozen=True)
class DefaultStart:
    """The content of a new scenario's root snapshot when the scenario starts from the deployment's configuration.

    Values:

    - ``files`` maps relative POSIX paths inside the snapshot to the text of each file. No path is empty or
      absolute, and none has a ``..`` part.
    - ``inputs`` maps non-empty names to non-empty strings. They identify the configuration, for example the
      configured model and the checksum of the configured seed.

    The constructor raises ``ValueError`` for another value. The value holds text only: a start of weights names
    its base model in a small file (a base root, ``reef.artifact.base_root``, or a reference,
    ``reef.artifact.sources.REFERENCE_FILE``) and holds no weight file.

    Purpose: a recipe or a training backend's facts make the value from configuration (``Recipe.default_start``,
    ``TrainingBackendFacts.default_start``). ``ScenarioFactory`` writes it as the root snapshot of a scenario that
    it creates without an artifact item. The root records ``inputs`` in its ``RootSource``, so a training component
    that cannot import a snapshot (Slime) can compare them with its own configuration.
    """

    files: Mapping[str, str] = field(default_factory=dict)
    inputs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for relative, text in self.files.items():
            path = PurePosixPath(relative)
            if not relative or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"default start file {relative!r} must be a relative path inside the snapshot")
            if not isinstance(text, str):
                raise ValueError(f"default start file {relative!r} must hold text")
        for name, value in self.inputs.items():
            if not isinstance(name, str) or not name or not isinstance(value, str) or not value:
                raise ValueError(f"default start input {name!r} must map a non-empty name to a non-empty string")

    def write(self, directory: Path) -> None:
        """Write each of ``files`` at its path under the directory ``directory``."""
        for relative, text in self.files.items():
            path = directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


@dataclass(frozen=True)
class RepositoryBackendContext:
    """The deployment values that a configured factory gets in addition to its own config.

    ``work_dir`` and ``cache_dir`` are ``storage.artifact_work_dir`` and
    ``storage.artifact_cache_dir``.
    """

    work_dir: Path
    cache_dir: Path


class ArtifactBackend(Plugin, ABC):
    """Where a deployment keeps the versions of each scenario's artifact: a deployment names its class in
    ``storage.artifact_backend``.

    A call with a scenario name gives that scenario's ``RepositoryBackend``. The class keeps one backend for each
    scenario in this process, finds and lists the scenarios that the store holds, and archives the registration of a
    deleted scenario so that its ID is never used again.

    A subclass implements ``from_config``, ``build_backend`` and ``has_archived_registration``. A store that keeps the
    registrations of scenarios between runs also implements ``has_persisted_registration``,
    ``persisted_registrations`` and ``archive_persisted_registration``. A store that keeps files of a scenario in this
    process beside the store, such as a clone or a cache, implements ``persisted_local_scenarios`` and
    ``forget_local_state``, and one that keeps the files of discarded content implements ``reclaim_discarded``.
    Reef calls no close method on it.
    """

    _REGISTRATION_MISS_TTL_SECONDS = 5.0
    _REGISTRATION_MISS_CACHE_LIMIT = 1024

    def __init__(self) -> None:
        self._backends: dict[str, RepositoryBackend] = {}
        self._registration_misses: OrderedDict[str, float] = OrderedDict()
        self._lock = Lock()

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
        """Build the backend that a deployment names. ``config`` is the plugin's own configuration. Raise
        ``ValueError`` for an invalid configuration."""

    @abstractmethod
    def build_backend(self, scenario: str) -> RepositoryBackend:
        """Make the backend of ``scenario``. The first call for a scenario in this process makes it; later calls get
        the same backend from the cache."""

    @abstractmethod
    def has_archived_registration(self, scenario: str) -> bool:
        """True exactly when ``archive_registration(scenario)`` has completed in any process that shares this
        store, and never False again after that.

        A deleted scenario's ID is never used again: the scenario factory refuses to register a scenario for which
        this is true (``ScenarioDeletedError``). A backend whose store lives in one process answers for that
        process; a durable backend reads its archive, so that every process refuses the ID.
        """

    def __call__(self, scenario: str) -> RepositoryBackend:
        with self._lock:
            backend = self._backends.get(scenario)
            if backend is None:
                backend = self.build_backend(scenario)
                self._backends[scenario] = backend
            self._registration_misses.pop(scenario, None)
            return backend

    def has_registration(self, scenario: str) -> bool:
        """Whether the store holds the registration of ``scenario``, which ``RepositoryBackend.register`` writes,
        found without making the scenario's backend. A miss is remembered for a few seconds."""
        now = monotonic()
        with self._lock:
            backend = self._backends.get(scenario)
            miss_expires_at = self._registration_misses.get(scenario)
            if miss_expires_at is not None:
                if miss_expires_at > now:
                    self._registration_misses.move_to_end(scenario)
                    return False
                self._registration_misses.pop(scenario, None)

        registered = (
            backend.metadata() is not None if backend is not None else self.has_persisted_registration(scenario)
        )
        with self._lock:
            if registered:
                self._registration_misses.pop(scenario, None)
            else:
                self._registration_misses[scenario] = monotonic() + self._REGISTRATION_MISS_TTL_SECONDS
                self._registration_misses.move_to_end(scenario)
                while len(self._registration_misses) > self._REGISTRATION_MISS_CACHE_LIMIT:
                    self._registration_misses.popitem(last=False)
        return registered

    def list_registrations(self) -> tuple[str, ...]:
        """The name of each scenario whose registration the store holds. Control loads these scenarios when it
        starts."""
        with self._lock:
            loaded = {name for name, backend in self._backends.items() if backend.metadata() is not None}
        return tuple(sorted(loaded | set(self.persisted_registrations())))

    def archive_registration(self, scenario: str) -> tuple[str, ...]:
        """Forget the scenario's backend and move its durable registration aside; what was archived, by name.

        After this the backend answers ``has_registration`` false, ``list_registrations`` without the name, and
        ``has_archived_registration`` true, so no later create registers the ID again. Content-addressed storage
        that the scenario shared with others stays.
        """
        with self._lock:
            self._backends.pop(scenario, None)
            self._registration_misses.pop(scenario, None)
        return self.archive_persisted_registration(scenario)

    @property
    def archives_registrations(self) -> bool:
        """Whether ``archive_registration`` can move a scenario's registration aside here. The default is true. A
        caller asks before it starts to delete a scenario, so that the delete refuses before it changes anything."""
        return True

    def forget_scenario(self, scenario: str) -> None:
        """Drop what this process keeps of ``scenario`` beside the store when the scenario was deleted
        (``has_archived_registration``): its cached backend and its local state (``forget_local_state``). A scenario
        that was not deleted keeps everything, so a caller may call it on any hint of a delete. Each service calls it
        when it learns of the delete (``DeletedScenarioCleanup``, the training workers, ``DeletedScenarioFollower``).
        """
        if not self.has_archived_registration(scenario):
            return
        with self._lock:
            self._backends.pop(scenario, None)
        self.forget_local_state(scenario)

    def local_scenarios(self) -> tuple[str, ...]:
        """The scenarios of which this process keeps something beside the store: those with a cached backend, and
        those of ``persisted_local_scenarios``. ``DeletedScenarioFollower`` forgets the deleted ones when it starts."""
        with self._lock:
            cached = set(self._backends)
        return tuple(sorted(cached | set(self.persisted_local_scenarios())))

    def reclaim_discarded(self) -> None:
        """Free the storage that discarded content still holds. Control's sweep calls it on its schedule
        (``EndedWorkSweeper``). The default frees nothing: it fits a store whose discard frees the content's storage
        at once. A store that keeps the files of discarded content after the discard, such as Git LFS objects or a
        local cache, frees them here."""
        return

    def has_persisted_registration(self, scenario: str) -> bool:
        """Whether the store holds the registration of ``scenario`` from an earlier run. The default is a store that
        registers in memory only."""
        return False

    def persisted_registrations(self) -> tuple[str, ...]:
        """The scenarios whose registration the store holds from an earlier run. The default lists none."""
        return ()

    def archive_persisted_registration(self, scenario: str) -> tuple[str, ...]:
        """Move the durable registration of ``scenario`` aside, and give what was archived. The default is a store
        that registers in memory only, so there is nothing to move."""
        return ()

    def persisted_local_scenarios(self) -> tuple[str, ...]:
        """The scenarios whose local state an earlier run of this process left on disk. The default keeps none."""
        return ()

    def forget_local_state(self, scenario: str) -> None:
        """Remove what this process keeps on disk or in memory for the deleted ``scenario`` beside its cached
        backend. ``forget_scenario`` calls it. The default keeps nothing, so it does nothing."""
        return


__all__ = [
    "ArtifactBackend",
    "DefaultStart",
    "FileDownload",
    "RepositoryBackend",
    "RepositoryBackendContext",
    "StoredFiles",
    "StoredTree",
]
