"""The deleted items of a data store: what ``DataStore.delete`` keeps, until a restore or a purge.

A delete keeps the removed item, with its sequence, metadata and content, as a deleted item of its owner with the
time of the delete (``DeletedItem``). No read, query, set, group, use or record link has a deleted item. An owner has
at most one deleted item for each ID: a delete purges the deleted item with the same ID first. A ``create`` can store
a new item with the ID of a deleted item.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from reef.core.work.data import MAX_QUERY_LIMIT, ItemKind
from reef.storage.data.items import DeletedItem, StoredItem


class ItemLifecycle(ABC):
    """A deployment's policy for control-plane removal. Install before starting service workers.

    With a policy, store.delete and store.delete_many permanently remove live rows, inactive IDs stay
    reserved, and maintenance leaves reclamation to the deployment. Without one the legacy API is unchanged.
    """

    @abstractmethod
    def archive(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        """Withdraw items atomically, returning their metadata for scenario synchronization."""

    @abstractmethod
    def purge_at(self, item: DeletedItem) -> float | None:
        """The scheduled purge time, or None when no automatic purge is scheduled."""


class DeletedItems(ABC):
    """The deleted items of the owners of one data store (``DataStore.deleted_items``).

    Each operation names its owner, except ``purge_before``, which works across owners. An invalid owner, kind,
    cursor or limit is a ``ValueError``.
    """

    lifecycle: ItemLifecycle | None = None

    @abstractmethod
    def page(
        self, owner: str, *, kind: ItemKind | None = None, before: int | None = None, limit: int = MAX_QUERY_LIMIT
    ) -> tuple[DeletedItem, ...]:
        """The deleted items of ``owner``, of ``kind`` when it is given, by item sequence newest first: those with
        ``sequence < before`` when ``before`` is given, at most ``limit``."""

    @abstractmethod
    def read(self, owner: str, item_ids: Sequence[str]) -> tuple[DeletedItem, ...]:
        """The deleted item of each ID of ``item_ids`` that has one, each once, in the order given."""

    @abstractmethod
    def restore(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        """Make each deleted item of ``item_ids`` an item again, all or none, and return the items without content.

        An item comes back with its sequence, metadata, digest and content, and gets the uses that its metadata
        gives: its own ``scenarios`` and the holds of its sets. Each use gets a new use sequence, so a trainer reads
        the item again. An ID without a deleted item is an ``ItemNotFoundError``, and an ID that the owner stores as
        an item is an ``ItemConflictError``; nothing changes then.
        """

    @abstractmethod
    def purge(self, owner: str, item_id: str) -> bool:
        """Remove the deleted item ``item_id`` for good and return True, or return False when there is none."""

    @abstractmethod
    def purge_before(self, time: float) -> int:
        """Purge each deleted item, across owners, deleted before ``time``, and return their number."""
