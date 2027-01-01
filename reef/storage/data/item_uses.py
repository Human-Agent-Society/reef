"""The uses of the items of a data store by scenarios: the reads of a scenario's trainers and record readers.

A scenario holds sets of items (``DataStore.holds``, RFC #1420): benchmarks, which are sets of tasks, and trajectory
sets (``held_sets``). It uses an item once for the item's own mark, when the scenario is in the item's ``scenarios``
metadata, and once for each set of the item that it holds. So a task in two held benchmarks has two uses, and a task
can have a ``train`` use and an ``eval`` use.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from reef.core.work.data import MAX_QUERY_LIMIT
from reef.storage.data.items import ItemUse


class ItemUses(ABC):
    """The uses of the items of the owners of one data store by scenarios (``DataStore.uses``).

    Each use (``ItemUse``) has its own sequence, which increases across the store: a new use, also of an older item,
    and a use whose split changes get a new one. A deleted item has no use. Each operation names one owner and reads
    only the uses of the items of that owner. An invalid owner, cursor or limit is a ``ValueError``.
    """

    def sync_revisions(self, scopes: Sequence[tuple[str, str]]) -> dict[tuple[str, str], tuple[str, float]]:
        """The latest wake token and Unix time for each requested (owner, scenario) with a pending or past change.

        A store that supports recovery changes the token in the transaction that begins or ends a use.
        Each control tracks its own last delivered token. Other stores return an empty mapping.
        """
        return {}

    def request_sync(self, owner: str, scenario: str) -> bool:
        """Change the wake token without modifying uses. Return False if the store only supports queued syncs."""
        return False

    @abstractmethod
    def page(
        self,
        owner: str,
        scenario: str,
        *,
        kinds: Sequence[str],
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
    ) -> tuple[ItemUse, ...]:
        """The uses by ``scenario`` of the items of ``kinds`` of ``owner``, in the order of their sequences: the uses
        after ``after``, at most ``limit``.

        The store reads no item of another kind. Without ``content``, each item's ``content`` is None, and the store
        does not read it.
        """

    @abstractmethod
    def splits(self, owner: str, scenario: str, item_ids: Sequence[str]) -> dict[str, frozenset[str]]:
        """Map each ID of ``item_ids`` that ``scenario`` uses to the set of the splits of its uses. An ID that the
        scenario does not use is not a key."""

    @abstractmethod
    def record_watermarks(self, owner: str) -> dict[str, int]:
        """Map each scenario that uses a record item of ``owner`` to the largest item ``sequence`` of the record items
        that it uses: the ``DataStore.last_sequence(owner, ItemFilter(kind="record", scenario=...))`` of each, in one
        read.

        A durable reader of record items keeps one cursor for each scenario, because a ``sequence`` orders the items
        of one scenario and not those of several (RFC #1219). It queries only the scenarios whose watermark is past
        its cursor (RFC #1842).
        """
