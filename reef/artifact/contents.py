"""The stored content of a scenario repository: named file trees beside its snapshots.

The process that has the files of a checkpoint stores them by name (``StoredContents.store``), and another process
commits them as a snapshot by that name (``RepositoryBackend.publish_stored``), without the files passing through
it. A content lives until a discard, and at most until the scenario is deleted.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class StoredContents(ABC):
    """The stored content of one scenario repository (``RepositoryBackend.contents``).

    Values: a map from each name, a non-empty string, to one file tree. A content has no parent, no metadata and no
    artifact ID, and no head moves to it. Each operation names its content, except ``discard_all``. A snapshot made
    of a content (``RepositoryBackend.publish_stored``) keeps its files after a discard of the content.

    Purpose: the training service stores the files of each checkpoint and of each job's records, control's committer
    reads and discards them, and control's delete sweep discards all content of a deleted scenario.
    """

    @abstractmethod
    def store(self, name: str, directory: Path) -> None:
        """Store the files of ``directory`` as the content ``name``, a non-empty string.

        Afterwards the content ``name`` holds exactly the files of ``directory``, by relative path and bytes,
        whatever their names, also when ``name`` held other files before; so a repeated call after a failure is
        safe. A symlink is stored as the file that it names. The change is atomic for a reader: a concurrent
        ``RepositoryBackend.publish_stored`` or ``materialize`` of ``name`` sees all the files of before or all the
        files of after, and a directory that ``materialize`` returned keeps its files. No snapshot, head or artifact
        ID changes. Raise ``ArtifactPublicationError`` when the files cannot be stored; the content ``name`` is then
        as it was before.
        """

    @abstractmethod
    def materialize(self, name: str) -> Path:
        """A local directory that holds exactly the files of the content ``name``. The caller does not change
        it. Raise ``ArtifactNotFoundError`` when the repository holds no content ``name``."""

    @abstractmethod
    def discard(self, name: str) -> None:
        """Remove the content ``name``; a name that the repository does not hold changes nothing.

        Every snapshot keeps its files. Raise ``ArtifactPublicationError`` when the content cannot be removed.
        """

    @abstractmethod
    def discard_all(self) -> None:
        """Remove every content of this scenario's repository, whatever its name. Every snapshot keeps its files.

        Control's sweep calls it after the scenario was deleted, so content lives no longer than its scenario. The
        scenario's registration is archived then (``ArtifactBackend.archive_registration``), so the call must find
        the content of a scenario that has no registration; the sweep repeats a call that failed. Raise
        ``ArtifactPublicationError`` when the content cannot be removed.
        """
