"""The contracts of the state documents of a scenario: texts that change in place, each under a key.

The runs of a recipe keep their state in one store, ``recipe-runs`` (``reef.control.recipe.rounds.store``). The
documents belong to the storage of the scenario: archiving the scenario retires them with its commits. Record
retention does not delete them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping


class StateStoreReads(ABC):
    """The reads of one named store of state documents.

    Operations: each read returns the store's current value and changes nothing, as ``StateStore`` defines it.
    Purpose: ``StateStore`` is one; code that only reads a store takes this type.
    """

    @abstractmethod
    def state_document(self, key: str) -> str | None:
        """Return ``S(key)``, or ``None`` if ``S`` has no document of ``key``."""

    @abstractmethod
    def state_document_keys(self, *, prefix: str = "") -> tuple[str, ...]:
        """Return the keys of ``S`` that start with ``prefix``, in increasing string order."""

    def state_documents(self, *, prefix: str = "", nested: bool = True) -> Mapping[str, str]:
        """Return the documents of ``S`` whose keys start with ``prefix``, by key, in increasing string order of the
        keys. When ``nested`` is false, leave out each key that has a ``/`` after ``prefix``. This reads each document
        on its own; a store that reads them together overrides it."""
        keys = self.state_document_keys(prefix=prefix)
        found = ((key, self.state_document(key)) for key in keys if nested or "/" not in key[len(prefix) :])
        return {key: document for key, document in found if document is not None}

    def latest_state_documents(self, *, prefix: str, count: int) -> Mapping[str, str]:
        """Return the last ``count`` entries of ``state_documents(prefix=prefix)``, or all of them when it has fewer.
        ``count`` is an integer from 1. This reads all of ``state_documents``; a store that reads the last ones alone
        overrides it."""
        return dict(list(self.state_documents(prefix=prefix).items())[-count:])


class StateStore(StateStoreReads):
    """One named store of state documents of a scenario.

    Values: the state is a finite map ``S : K ⇀ Str`` from non-empty keys to texts. A key can be written again and
    removed. The store does not interpret a document.

    A store of a session closes with it. Each write is durable when it returns if the session is durable, and atomic, so
    writers may run on several threads.
    """

    @abstractmethod
    def write_state_document(self, *, key: str, document: str) -> None:
        """Save ``document`` under ``key``: after the call, ``S(key) = document``.

        The call replaces an earlier document of ``key``. Raises ``ValueError`` if ``key`` is empty.
        """

    @abstractmethod
    def delete_state_document(self, *, key: str) -> None:
        """Remove ``key`` from ``S``: after the call, ``S`` has no document of ``key``.

        A key that ``S`` does not hold changes nothing.
        """


class StateStorageReads(ABC):
    """Opens the reads of the stores of state documents of one scenario by name.

    Purpose: ``StateStorage`` is one; ``ScenarioStorage.state_reads`` gives one for a read without a loaded scenario.
    """

    @abstractmethod
    def open(self, name: str) -> StateStoreReads:
        """The reads of the store ``name``. A store that holds nothing yet is empty. ``ValueError`` for a ``name`` that
        is not a non-empty string."""


class StateStorage(StateStorageReads):
    """Opens the stores of state documents of one scenario by name."""

    @abstractmethod
    def open(self, name: str) -> StateStore:
        """Open the store ``name``. A store that holds nothing yet is empty. Each writer uses its own ``name``.
        ``ValueError`` for a ``name`` that is not a non-empty string."""


__all__ = ["StateStorage", "StateStorageReads", "StateStore", "StateStoreReads"]
