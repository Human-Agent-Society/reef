from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from threading import Lock

from reef.artifact.artifact import (
    Artifact,
    ArtifactConflictError,
    ArtifactError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactRepository,
    artifact_components,
    content_metadata,
)
from reef.artifact.backend import FileDownload, RepositoryBackend, StoredFiles, StoredTree
from reef.artifact.composite import compose_snapshot, link_immutable_or_copy, link_or_copy
from reef.artifact.temporary_contents import TemporaryContents
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import COMPONENTS_METADATA_KEY, ComponentEntry, SnapshotComponents
from reef.core.snapshot import LOCAL_SNAPSHOT_PREFIX, SELECTION_VIEW_PREFIX, SnapshotRef

logger = logging.getLogger(__name__)


def selection_digest(selection: ArtifactSelection) -> str:
    """The key of the local view of ``selection``. Equal selections have equal keys."""
    return hashlib.sha256(json.dumps(selection.to_dict(), sort_keys=True).encode()).hexdigest()


class Repository(ArtifactRepository):
    """Scenario-scoped snapshot chain and persistence facade.

    ``start_artifact`` is the scenario's root snapshot, the snapshot that the scenario was created with.
    ``current_artifact`` is the active artifact, the one that serves. ``checkpoint_artifact`` is the tip of the
    published chain: the parent of the next publication. Publication of an activated artifact moves both; an
    activation moves only ``current_artifact``.

    The repository knows nothing about scenarios, trainers, or commit histories. Its caller, the scenario
    committer, decides transaction ordering and records the outcome after each artifact operation.
    """

    def __init__(
        self,
        backend: RepositoryBackend,
        start_artifact: SnapshotRef,
        *,
        current_artifact: SnapshotRef | None = None,
        checkpoint_artifact: SnapshotRef | None = None,
        local_dir: Path | None = None,
    ) -> None:
        self._backend = backend
        self._start_artifact = start_artifact
        self._current_artifact = current_artifact
        self._checkpoint_artifact = checkpoint_artifact
        #: The backend's head as this repository last read or moved it, or None when it must be read again: after a
        #: failure, and after another process moved the head (``follow_commit``).
        self.backend_head: SnapshotRef | None = None
        # Guards every mutation of the (current, checkpoint) head pair so the
        # two refs can only move as one atomic record. Reads stay
        # lock-free: a ref read is atomic under the GIL and readers must not
        # be serialized behind a publish.
        self._head_lock = Lock()
        # Non-checkpointed snapshots of pulled files remain process-local. Keep
        # every staged artifact addressable for snapshot and activation reads; a
        # single "latest local" slot would make an older snapshot dangle as
        # soon as the next snapshot is staged.
        self._local_artifacts: dict[str, Artifact] = {}
        #: The files of each staged snapshot that the backend holds already, by the staged revision. Such a
        #: snapshot is in ``_local_artifacts`` with no local path, and it is made local only when a reader asks.
        self.stored_trees: dict[str, StoredTree] = {}
        #: The local copy of each staged snapshot of ``stored_trees`` that a reader asked for.
        self.materialized_stored: dict[str, Artifact] = {}
        #: The stored content that exists for one staged snapshot of ``stored_trees`` alone, by its revision.
        self.owned_content: dict[str, str] = {}
        #: The content that control stores for one publication. Control sets one that notes each name.
        self.temporary_contents = TemporaryContents(backend.contents)
        self.selections: dict[str, ArtifactSelection] = {}
        self.selection_lock = Lock()
        self._process_id = uuid.uuid4().hex
        self._temporary_directory = None
        if local_dir is None:
            self._temporary_directory = tempfile.TemporaryDirectory(prefix="reef-artifact-snapshots-")
            self._local_root = Path(self._temporary_directory.name)
        else:
            self._local_root = Path(local_dir)
        self.local_root.mkdir(parents=True, exist_ok=True)

    @property
    def local_root(self) -> Path:
        return self._local_root

    @property
    def backend(self) -> RepositoryBackend:
        return self._backend

    def file_downloads(self, ref: SnapshotRef, expires_in_seconds: int) -> tuple[FileDownload, ...] | None:
        """The backend's ``file_downloads`` of the durable snapshot ``ref``; None for a snapshot staged on this host,
        which only the local copy holds."""
        if ref.revision in self._local_artifacts:
            return None
        return self.backend.file_downloads(ref, expires_in_seconds)

    def component_downloads(
        self, ref: SnapshotRef, prefix: str, expires_in_seconds: int
    ) -> tuple[FileDownload, ...] | None:
        """The backend's ``component_downloads`` of the durable snapshot ``ref``; None for a snapshot staged on this
        host, which only the local copy holds."""
        if ref.revision in self._local_artifacts:
            return None
        return self.backend.component_downloads(ref, prefix, expires_in_seconds)

    def snapshot_uri(self, ref: SnapshotRef) -> str | None:
        """The backend's ``snapshot_uri`` of the durable snapshot ``ref``; None for a snapshot staged on this host.

        Raise ``ValueError`` when the backend gives a URI that does not end with ``/``.
        """
        if ref.revision in self._local_artifacts:
            return None
        uri = self.backend.snapshot_uri(ref)
        if uri is not None and not uri.endswith("/"):
            raise ValueError(f"the repository backend gave snapshot URI {uri!r}, which does not end with '/'")
        return uri

    @property
    def start_artifact(self) -> SnapshotRef:
        return self._start_artifact

    @property
    def current_artifact(self) -> SnapshotRef | None:
        return self._current_artifact

    @property
    def checkpoint_artifact(self) -> SnapshotRef | None:
        return self._checkpoint_artifact

    def require_current_artifact(self) -> SnapshotRef:
        if self._current_artifact is None:
            raise ArtifactPublicationError("repository has no current artifact")
        return self._current_artifact

    def require_checkpoint_artifact(self) -> SnapshotRef:
        if self._checkpoint_artifact is None:
            raise ArtifactPublicationError("repository has no checkpoint artifact")
        return self._checkpoint_artifact

    def activate(self, ref: SnapshotRef, *, expected: SnapshotRef) -> None:
        """Make ``ref`` the active artifact; the checkpoint and the backend head stay where they are.

        No storage I/O runs: the commit history records the activation, and
        recovery reads the active artifact back from it. The move is a
        compare-and-swap: ``expected`` is the active artifact the caller
        observed. A mismatch raises ``ArtifactConflictError`` and changes nothing.
        """
        with self._head_lock:
            if self._current_artifact != expected:
                raise ArtifactConflictError(
                    f"active artifact moved from {expected.revision} to "
                    f"{None if self._current_artifact is None else self._current_artifact.revision}; "
                    f"refusing to activate {ref.revision}"
                )
            self._current_artifact = ref

    def install_checkpoint(
        self, ref: SnapshotRef, *, expected: SnapshotRef, expected_checkpoint: SnapshotRef, activate: bool
    ) -> None:
        """Install an already-committed snapshot as the checkpoint, the chain tip, without storage I/O. When
        ``activate`` is true, also make it the active artifact (``current``)."""
        with self._head_lock:
            if self._current_artifact != expected or self._checkpoint_artifact != expected_checkpoint:
                raise ArtifactConflictError("repository heads changed before the committed snapshot was installed")
            if activate:
                self._current_artifact = ref
            self._checkpoint_artifact = ref

    def follow_commit(self, snapshot: SnapshotRef, *, activates: bool, trained_artifact: bool) -> None:
        """Advance head references when following a commit written by another process."""
        with self._head_lock:
            if activates:
                self._current_artifact = snapshot
            if trained_artifact:
                self._checkpoint_artifact = snapshot
                self.backend_head = None

    def synchronize_checkpoint(self, *, read_head: bool = False) -> None:
        """Repair a stale backend head from the committed checkpoint, never vice versa. The head is read when
        ``read_head`` is true or ``backend_head`` is None; else ``backend_head`` is the head. A move of the head from
        outside Reef does not clear ``backend_head``, so only a read finds it. Ensures pending durability flushes
        for ``checkpoint`` succeed before marking the head synchronized."""
        checkpoint = self.require_checkpoint_artifact()
        # A failure below leaves the head unknown.
        known, self.backend_head = None if read_head else self.backend_head, None
        head = known or self.backend.current()
        if head != checkpoint:
            if checkpoint.parent_revision is None:
                raise ArtifactConflictError("a committed checkpoint without a parent cannot repair a different head")
            parent = self.backend.resolve_snapshot(checkpoint.parent_revision)
            self.backend.commit_snapshot(checkpoint, expected_parent=parent)
        self.backend.ensure_durable(checkpoint)
        self.backend_head = checkpoint

    def materialize(self, ref: SnapshotRef) -> Artifact:
        local = self._local_artifacts.get(ref.revision)
        if local is not None and local.ref == ref:
            return local if ref.revision not in self.stored_trees else self.materialize_stored(local)
        selection = self.selections.get(ref.revision)
        if selection is not None:
            materialized = self.materialize_selection(selection)
            if materialized.ref == ref:
                return materialized
            return Artifact(ref, self, local_path=materialized.local_path, metadata=materialized.storage_metadata)
        return self.backend.materialize(ref).with_repository(self)

    def materialize_stored(self, staged: Artifact) -> Artifact:
        """The staged snapshot ``staged`` of ``stored_trees`` with its files in a local directory.

        The files of stored content come from ``StoredContents.materialize``, and the files of a bound
        artifact from ``resolve_artifact``. A snapshot of several components is composed once under ``local_root``
        and kept until ``discard``.
        """
        revision = staged.ref.revision
        tree = self.stored_trees[revision]
        if isinstance(tree, StoredFiles):
            return Artifact(staged.ref, self, local_path=self.stored_files(tree), metadata=staged.storage_metadata)
        with self.selection_lock:
            composed = self.materialized_stored.get(revision)
            if composed is None:
                manifest = staged.components
                if manifest is None:
                    raise ArtifactPublicationError("a staged snapshot of several components carries their manifest")
                destination = self.local_root / self._process_id / uuid.uuid4().hex
                compose_snapshot(
                    {
                        name: Artifact(
                            staged.ref,
                            None,
                            local_path=self.stored_files(files),
                            metadata=manifest.entries[name].metadata,
                            artifact_id=manifest.entries[name].artifact_id,
                        )
                        for name, files in tree.items()
                    },
                    directory=destination,
                )
                composed = Artifact(staged.ref, self, local_path=destination, metadata=staged.storage_metadata)
                self.materialized_stored[revision] = composed
            return composed

    def stored_files(self, files: StoredFiles) -> Path:
        """A local directory with the files that ``files`` names; it need not exist when they are no files."""
        if files.content is not None:
            return self.backend.contents.materialize(files.content)
        path = self.backend.resolve_artifact(str(files.artifact_id)).local_path
        if path is None:
            raise ArtifactPublicationError(f"artifact {files.artifact_id!r} has no local files")
        return path

    def materialize_component(self, ref: SnapshotRef, name: str) -> Artifact:
        """The component ``name`` of the snapshot ``ref``, local. A snapshot of this host is local as a whole;
        of a stored snapshot, the backend makes only the component local where it can."""
        if ref.revision in self._local_artifacts:
            return self.materialize(ref).component(name)
        selection = self.selections.get(ref.revision)
        if selection is None:
            return self.backend.materialize_component(ref, name)
        if name not in selection.components:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {name!r}")
        # A view of a selection that is not composed here: only the artifact of this component is made local.
        return self.backend.resolve_artifact(selection.components[name])

    def materialize_component_files(
        self, ref: SnapshotRef, name: str | None, paths: tuple[str, ...] | None
    ) -> Artifact:
        """The component ``name`` of the snapshot ``ref`` with at least the files ``paths`` local
        (``ArtifactRepository.materialize_component_files``). A snapshot of this host is local as a whole; of a
        selection view, the artifact of ``name`` is read; of a stored snapshot, the backend reads only ``paths``
        where it can."""
        if ref.revision in self._local_artifacts:
            local = self.materialize(ref)
            return local if name is None else local.component(name)
        selection = self.selections.get(ref.revision)
        if selection is None:
            return self.backend.materialize_component_files(ref, name, paths)
        if name is None or name not in selection.components:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {name!r}")
        return self.backend.resolve_artifact(selection.components[name], paths)

    def snapshot(self, ref: SnapshotRef) -> Artifact:
        """The snapshot ``ref`` with its metadata and without its files: ``materialize`` or ``component`` of the
        result makes local what a reader asks for."""
        if ref.revision in self.selections:
            return self.select(self.selections[ref.revision])
        return Artifact(ref, self, metadata=self.snapshot_metadata(ref))

    def snapshot_metadata(self, ref: SnapshotRef) -> Mapping[str, object]:
        """The metadata of the snapshot ``ref``, read without its files: of a snapshot staged on this host, or
        the backend's ``snapshot_metadata`` of a stored one."""
        local = self._local_artifacts.get(ref.revision)
        if local is not None and local.ref == ref:
            return local.storage_metadata
        return self.backend.snapshot_metadata(ref)

    def selection(self, ref: SnapshotRef, names: tuple[str, ...]) -> ArtifactSelection:
        """The artifact ID of each of ``names`` in the snapshot ``ref``.

        A selection view answers from the selection it was composed from. Any other snapshot answers from its
        metadata (``snapshot_metadata``), and no file is read: a snapshot of one component gives its artifact for
        every name. Raise ``ArtifactNotFoundError`` for a name that a snapshot of several components does not
        bind.
        """
        selected = self.selections.get(ref.revision)
        if selected is not None:
            return selected
        snapshot = Artifact(ref, None, metadata=self.snapshot_metadata(ref))
        manifest = snapshot.components
        if manifest is None or manifest.single:
            return ArtifactSelection(dict.fromkeys(names, snapshot.artifact_id))
        missing = [name for name in names if name not in manifest.entries]
        if missing:
            raise ArtifactNotFoundError(f"snapshot {ref.revision!r} binds no component {missing[0]!r}")
        return ArtifactSelection({name: manifest.artifact_id(name, ref.revision) for name in names})

    def select(self, selection: ArtifactSelection) -> Artifact:
        """The view of existing component artifacts that ``selection`` names, with its manifest and no file.

        Selecting is a metadata operation: nothing is published, no storage head moves, and no file is fetched.
        A reader of the view makes local what it reads: ``Artifact.component`` one component
        (``materialize_component``), and ``materialize`` the whole view. A selection of one artifact is the stored
        snapshot of that artifact. The deterministic private cache key lets an operation record name the view
        during recovery. Its complete selection must be persisted with that record; the cache key alone cannot
        recover its files.
        """
        if len(selection.components) == 1:
            artifact_id = next(iter(selection.components.values()))
            stored = self.backend.artifact_snapshot(artifact_id)
            snapshot = Artifact(stored, self, metadata=self.backend.snapshot_metadata(stored))
            manifest = snapshot.components
            if manifest is None or manifest.single:
                return snapshot
            return self.backend.resolve_artifact(artifact_id).with_repository(self)
        with self.selection_lock:
            cache_key = f"{SELECTION_VIEW_PREFIX}{selection_digest(selection)}"
            cached = self._local_artifacts.get(cache_key)
            if cached is not None:
                return cached
            manifest = SnapshotComponents(
                {name: self.stored_entry(artifact_id) for name, artifact_id in selection.components.items()}
            )
            self.selections[cache_key] = selection
            return Artifact(SnapshotRef(cache_key, None), self, metadata={COMPONENTS_METADATA_KEY: manifest.to_dict()})

    def stored_entry(self, artifact_id: str) -> ComponentEntry:
        """The manifest entry of the stored artifact ``artifact_id``: its ID and its own metadata, read from the
        metadata of the snapshot that binds it."""
        stored = self.backend.artifact_snapshot(artifact_id)
        snapshot = Artifact(stored, None, metadata=self.backend.snapshot_metadata(stored))
        return ComponentEntry(artifact_id, content_metadata(snapshot, artifact_components(snapshot)[artifact_id]))

    def materialize_selection(self, selection: ArtifactSelection) -> Artifact:
        """The view of ``selection`` with the files of every component in one local directory, composed once."""
        if len(selection.components) == 1:
            artifact_id = next(iter(selection.components.values()))
            return self.backend.resolve_artifact(artifact_id).with_repository(self)
        # Readers can materialize the same recovered view concurrently. Only its first reader builds the tree.
        # This lock is separate from head movement, which never waits for file I/O.
        with self.selection_lock:
            digest = selection_digest(selection)
            cache_key = f"{SELECTION_VIEW_PREFIX}{digest}"
            cached = self._local_artifacts.get(cache_key)
            if cached is not None:
                return cached
            components = {
                name: self.backend.resolve_artifact(artifact_id) for name, artifact_id in selection.components.items()
            }
            destination = self.local_root / self._process_id / digest
            composed = compose_snapshot(components, directory=destination)
            artifact = Artifact(
                SnapshotRef(cache_key, None),
                self,
                local_path=destination,
                metadata=composed.metadata,
            )
            self._local_artifacts[cache_key] = artifact
            self.selections[cache_key] = selection
            return artifact

    def remember_selection(self, ref: SnapshotRef, selection: ArtifactSelection) -> None:
        """Register the recorded selection view ``ref`` without composing its files; other snapshots need nothing."""
        if not ref.selection_view:
            return
        existing = self.selections.get(ref.revision)
        if existing is not None and existing != selection:
            raise ArtifactPublicationError("stored selections disagree for the same local view")
        # select() derives filesystem paths only from the selection's component mapping.
        self.selections[ref.revision] = selection

    def stage(
        self,
        commit_number: int,
        artifact: Artifact,
        *,
        parent: SnapshotRef,
        link: bool = False,
    ) -> Artifact:
        """Stage ``artifact`` as the flat snapshot of commit ``commit_number`` with the parent ``parent``.

        An artifact with a local path is staged under ``local_root``. When ``link`` is True, every file is
        hard-linked for an immutable source tree; when False, read-only immutable files are hard-linked and writable
        files are copied so later edits cannot mutate the staged tree. An artifact of stored content
        (``Artifact.content``) is staged by name: nothing is copied, and ``publish`` has the backend make the
        snapshot of that content.
        """
        if artifact.content is not None:
            return self.stage_stored(
                commit_number, StoredFiles(content=artifact.content), artifact.storage_metadata, parent=parent
            )
        if artifact.local_path is None:
            raise ArtifactPublicationError("staged artifact requires local_path")
        destination = self.local_root / self._process_id / uuid.uuid4().hex
        try:
            shutil.copytree(
                artifact.local_path,
                destination,
                copy_function=link_or_copy if link else link_immutable_or_copy,
            )
        except OSError as exc:
            shutil.rmtree(destination, ignore_errors=True)
            raise ArtifactPublicationError(f"failed to stage artifact from {artifact.local_path}: {exc}") from exc
        return self.register_staged(commit_number, artifact, destination, parent=parent)

    def stage_stored(
        self,
        commit_number: int,
        files: StoredTree,
        metadata: Mapping[str, object],
        *,
        parent: SnapshotRef,
        owned_content: str | None = None,
    ) -> Artifact:
        """Stage the snapshot of commit ``commit_number`` whose files the backend holds already (``files``), with
        the storage metadata ``metadata`` and the parent ``parent``.

        The result has no local path. ``materialize`` makes it local for a reader that asks, ``publish`` stores it
        with ``RepositoryBackend.publish_stored``, and ``discard`` forgets it. ``owned_content`` names stored
        content that exists for this snapshot alone: ``discard`` removes it, also after the publication.
        """
        staged = Artifact(
            SnapshotRef(
                revision=f"{LOCAL_SNAPSHOT_PREFIX}{self._process_id}:{uuid.uuid4().hex}:{commit_number}",
                parent_revision=parent.revision,
            ),
            self,
            metadata=metadata,
        )
        self.stored_trees[staged.ref.revision] = files
        self._local_artifacts[staged.ref.revision] = staged
        if owned_content is not None:
            self.owned_content[staged.ref.revision] = owned_content
        return staged

    def register_staged(
        self, commit_number: int, source: Artifact, destination: Path, *, parent: SnapshotRef
    ) -> Artifact:
        """Record the tree staged at ``destination`` as a local snapshot with ``source``'s artifact IDs and metadata."""
        staged = Artifact(
            SnapshotRef(
                revision=f"{LOCAL_SNAPSHOT_PREFIX}{self._process_id}:{uuid.uuid4().hex}:{commit_number}",
                parent_revision=parent.revision,
            ),
            self,
            local_path=destination,
            metadata=source.storage_metadata,
        )
        self._local_artifacts[staged.ref.revision] = staged
        return staged

    def publish(
        self,
        artifact: Artifact,
        *,
        expected_parent: SnapshotRef,
        metadata: Mapping[str, object] | None = None,
        advance_heads: bool = True,
        activate: bool = True,
    ) -> SnapshotRef:
        """Publish ``artifact`` as the next snapshot.

        ``advance_heads`` moves the chain tip, the checkpoint ref, and the one
        storage head the backend owns (``RepositoryBackend.publish``'s
        ``advance_head``); ``activate`` then also makes the snapshot the active
        artifact (``current``). ``advance_heads=False`` mints a snapshot beside
        the chain that no head moves to.
        """
        stored = self.stored_trees.get(artifact.ref.revision)
        # A failed publication leaves the head unknown.
        head, self.backend_head = self.backend_head, None
        if stored is None:
            ref = self._backend.publish(
                (
                    artifact.with_repository(self)
                    if metadata is None
                    else Artifact(
                        artifact.ref,
                        self,
                        local_path=artifact.local_path,
                        metadata={**artifact.storage_metadata, **dict(metadata)},
                    )
                ),
                expected_parent=expected_parent,
                advance_head=advance_heads,
            )
        else:
            ref = self._backend.publish_stored(
                stored,
                metadata={**artifact.storage_metadata, **dict(metadata or {})},
                expected_parent=expected_parent,
                advance_head=advance_heads,
            )
        self.backend_head = ref if advance_heads else head
        if advance_heads:
            with self._head_lock:
                if activate:
                    self._current_artifact = ref
                self._checkpoint_artifact = ref
        self.discard(artifact)
        return ref

    def discard(self, artifact: Artifact) -> None:
        """Forget the staged snapshot or the view of a selection ``artifact``, and remove its local files.

        A view of a selection is named by its revision, whatever object holds it: the view that ``select``
        returned has no file, and a reader that made it local registered another object for the same view.
        """
        if artifact.ref.selection_view:
            composed = self._local_artifacts.pop(artifact.ref.revision, None)
            self.selections.pop(artifact.ref.revision, None)
            if composed is not None:
                composed.discard()
            return
        if self._local_artifacts.get(artifact.ref.revision) is artifact:
            self._local_artifacts.pop(artifact.ref.revision, None)
            self.selections.pop(artifact.ref.revision, None)
            self.stored_trees.pop(artifact.ref.revision, None)
            composed = self.materialized_stored.pop(artifact.ref.revision, None)
            if composed is not None:
                composed.discard()
            owned = self.owned_content.pop(artifact.ref.revision, None)
            if owned is not None:
                # The snapshot keeps the files. A failure leaves the content for the next control instance.
                try:
                    self.temporary_contents.discard(owned)
                except ArtifactError:
                    logger.warning("could not discard the stored content %s", owned)
        path = artifact.local_path
        artifact.discard()
        if path is not None:
            with contextlib.suppress(OSError):
                path.parent.rmdir()
