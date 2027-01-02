"""Stored content that control makes for one publication, and finds again after a control process ended in between."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from reef.artifact.artifact import ArtifactError
from reef.artifact.contents import StoredContents
from reef.storage.scenario.state_documents import StateStore

logger = logging.getLogger(__name__)

#: The store of state documents that names the temporary content of a scenario.
TEMPORARY_CONTENTS = "temporary_contents"


class TemporaryContents(StoredContents):
    """The stored content of a scenario repository, with a durable note of each name until its discard.

    Values: ``contents`` is the content of the repository. ``notes`` maps the name of each temporary content to the
    control instance that made it, and ``writer_id`` is the instance of this process. ``notes`` is None in a process
    that is not control: then nothing is noted.

    Purpose: control stores the files of an import or a synced tree as content, publishes a snapshot of it, and
    discards it. A process that ends in between leaves the content, and the artifact store cannot list names. So the
    name is noted before the store, and the next control instance discards what it finds (``discard_abandoned``).
    """

    def __init__(self, contents: StoredContents, notes: StateStore | None = None, writer_id: str = "") -> None:
        self.contents = contents
        self.notes = notes
        self.writer_id = writer_id

    def note(self, name: str) -> None:
        """Note the content ``name`` before its store. The caller holds the scenario's lock or a commit lock, so the
        session of ``notes`` is open."""
        if self.notes is not None:
            self.notes.write_state_document(key=name, document=self.writer_id)

    def forget(self, name: str) -> None:
        """Remove the note of ``name``, whose content is discarded. The caller holds a lock as for ``note``. A failure
        is logged: the next control instance then discards the name once more, which changes nothing."""
        if self.notes is None:
            return
        try:
            self.notes.delete_state_document(key=name)
        except SQLAlchemyError:
            logger.warning("could not remove the note of the temporary content %s", name, exc_info=True)

    def store(self, name: str, directory: Path) -> None:
        self.note(name)
        self.contents.store(name, directory)

    def materialize(self, name: str) -> Path:
        return self.contents.materialize(name)

    def discard(self, name: str) -> None:
        self.contents.discard(name)
        self.forget(name)

    def discard_all(self) -> None:
        self.contents.discard_all()

    def noted_by_others(self) -> tuple[str, ...]:
        """The names that other control instances noted. Content of this instance can belong to an import that still
        runs. While this instance has the control lease after the read, each name is from an earlier instance."""
        if self.notes is None:
            return ()
        return tuple(name for name, writer_id in self.notes.state_documents().items() if writer_id != self.writer_id)

    def discard_abandoned(self, names: Iterable[str]) -> None:
        """Discard the contents ``names`` of earlier control instances. A failure is logged, and the next load of the
        scenario tries again."""
        for name in names:
            try:
                self.discard(name)
            except (ArtifactError, OSError):
                logger.warning("could not discard the abandoned content %s", name, exc_info=True)


__all__ = ["TEMPORARY_CONTENTS", "TemporaryContents"]
