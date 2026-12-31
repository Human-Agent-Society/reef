"""The retention of record items in a data store: the prune of the oldest record items, and their losses.

A store counts the bytes that it keeps for a record item: its row and the trajectory nodes that only it needs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from reef.core.records_types import RecordLoss


class RecordRetentionStore(ABC):
    """The retention of the record items of the owners of one data store (``DataStore.record_retention``).

    It keeps a ``RecordLoss`` for each origin scenario of an owner whose record items ``prune`` deleted. An invalid
    owner is a ``ValueError``.
    """

    def use_segment_archive(self) -> None:
        """Select non-destructive retention for this store before its first sweep.

        In this mode ``prune`` limits inline inference content. It moves content into the segment store, keeps
        record identities, links and uses, and returns zero deletions. A missing or unavailable segment store
        leaves the excess in place and raises. A store without this capability rejects the opt-in.
        """
        raise NotImplementedError("this store cannot archive records to segments")

    @abstractmethod
    def prune(self, max_bytes: int) -> int:
        """By default, delete the oldest record items of the source ``inference``, across owners, until those items hold at most
        ``max_bytes``, and return their number.

        Soft-deleted inference records are purged before live records are evicted, except when an ``ItemLifecycle``
        owns inactive items, in which case those inactive records are neither purged nor counted against live
        retention. Each deleted live item adds to the ``RecordLoss`` of its origin scenario. Do not delete an
        evaluation call, and do not count its bytes. A retry of a deleted record stores it again. A pruned item is
        gone for good: it does not become a deleted item.
        """

    @abstractmethod
    def loss(self, owner: str, scenario: str) -> RecordLoss:
        """The ``RecordLoss`` of the record items of ``owner`` that ``scenario`` made."""
