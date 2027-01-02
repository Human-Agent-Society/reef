"""The item values of the data store (RFC #1028), and the errors of an item.

A client creates a ``NewItem``, and the store answers with a ``StoredItem``. ``ItemGroup`` describes the items of
one group, ``DeletedItem`` is an item that a delete removed, and ``ItemUse`` is one use of an item by a scenario.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reef.core.errors import MissingResourceError, RequestStatusError, ResourceConflictError
from reef.core.work.data import ItemKind
from reef.protocol.base import ReefError
from reef.storage.data.item_kinds import TaskFilesReference
from reef.storage.data.tasks import SPLIT_NAMES


class ItemConflictError(ResourceConflictError):
    """An item ID that the owner already stores with other content.

    Its code is ``item_conflict``.
    """

    code = "item_conflict"


class ItemNotFoundError(MissingResourceError):
    """An item ID that the owner does not store.

    Its code is ``item_not_found``.
    """

    code = "item_not_found"


class ItemRevisionConflictError(RequestStatusError):
    """An item is absent or its metadata revision does not match the caller's precondition (HTTP 412).

    Its code is ``precondition_failed``, its status is 412, and it is not retryable: the caller reads the item again
    before sending another metadata update.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, code="precondition_failed", status=412, retryable=False)


class ItemDigestConflictError(RequestStatusError):
    """An item is absent or its content does not have the digest that the caller read (HTTP 412, RFCs #1557, #1559).

    Its code is ``precondition_failed``, its status is 412, and it is not retryable: the caller reads the item again
    before it sends another request.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, code="precondition_failed", status=412, retryable=False)


def check_expected_digest(item: StoredItem, expected_digest: str | None) -> None:
    """Raise ``ItemDigestConflictError`` unless ``expected_digest`` is None or the digest of ``item``."""
    if expected_digest is not None and item.digest != expected_digest:
        raise ItemDigestConflictError(
            f"item {item.item_id!r} of {item.owner!r} has the digest {item.digest}, expected {expected_digest}"
        )


def check_expected_revisions(item_ids: Sequence[str], expected_revisions: object) -> dict[str, int]:
    """Return ``expected_revisions`` as a ``{item_id: revision}`` dict if it is a valid precondition for a metadata
    update of ``item_ids`` (RFC #3475): a non-empty mapping from item IDs present in ``item_ids`` to positive integer
    revisions. Raise ``ValueError`` otherwise."""
    if not isinstance(expected_revisions, Mapping) or not expected_revisions:
        raise ValueError("expected_revisions is a non-empty object mapping item IDs to positive integer revisions")
    allowed = set(item_ids)
    checked: dict[str, int] = {}
    for item_id, revision in expected_revisions.items():
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("each key of expected_revisions is a non-empty item ID")
        if item_id not in allowed:
            raise ValueError(f"expected_revisions names {item_id!r}, which is not in ids")
        if type(revision) is not int or revision < 1:
            raise ValueError(f"expected_revisions[{item_id!r}] is a positive int")
        checked[item_id] = revision
    return checked


class ScenarioArchivedError(ReefError):
    """A write of record items for a generation of their scenario that is no longer current.

    Its code is ``scenario_archived``.
    """

    code = "scenario_archived"


@dataclass(frozen=True)
class NewItem:
    """An item that a client creates.

    Values: ``item_id`` passes ``check_item_id``. ``content`` is a JSON object for a trajectory, a record or an
    artifact. For a task, it is the path of a task directory, or a ``TaskFilesReference`` to a directory that the
    owner's task file partition holds; the directory has the name ``item_id``. ``metadata`` is the client's
    metadata, which ``created_metadata`` checks against the owner.

    Purpose: the input of ``DataStore.create``.
    """

    item_id: str
    content: Mapping[str, Any] | Path | TaskFilesReference
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class StoredItem:
    """An item in a data store.

    Values: ``sequence`` is a positive int, the position of the item in the order the store received its items.
    ``owner`` and ``item_id`` identify the item; no two items of one owner have the same ``item_id``.
    ``metadata`` passes ``created_metadata`` for ``owner``, and its ``kind`` is the item's kind. ``digest`` is the
    SHA-256 of the stored content. A harness keeps its stored spelling for this digest even when a read returns
    ``harness`` for the legacy spelling. The digest uses ``json_digest`` of the JSON content, without ``created_at`` for a record
    (``record_digest``), or the task file store's digest of a task directory. A trajectory, a record or an artifact has its JSON ``content``, except in the result of a ``query``
    without content. A task has no ``content``: the task file store
    keeps its directory under ``digest``, in the owner's partition (``task_partition``). ``inserted`` is True only
    in the result of the ``create`` that stored the item.

    Purpose: what ``DataStore`` returns. Training reads a scenario's items, and clients read and query them.
    """

    sequence: int
    owner: str
    item_id: str
    metadata: Mapping[str, Any]
    digest: str
    content: Mapping[str, Any] | None = field(default=None, compare=False)
    inserted: bool = field(default=False, compare=False)
    metadata_revision: int = 1

    def __post_init__(self) -> None:
        if type(self.metadata_revision) is not int or self.metadata_revision < 1:
            raise ValueError("an item's metadata_revision is a positive int")

    @property
    def kind(self) -> ItemKind:
        return self.metadata["kind"]

    @property
    def scenarios(self) -> Mapping[str, str]:
        return self.metadata["scenarios"]


@dataclass(frozen=True)
class ItemGroup:
    """The items of one owner and kind that have one value under one metadata key.

    Values: ``value`` is the string under the key, or None for the items whose metadata has no string there.
    ``item_count`` is a positive int. ``first_sequence`` and ``last_sequence`` are the smallest and the largest
    sequence of the group's items, so ``first_sequence <= last_sequence``. ``metadata`` is the metadata of the item at
    ``first_sequence``.

    The items of one set are a group too: ``value`` is then the set's name.

    Purpose: ``DataStore.groups`` returns it, and ``DataStore.sets`` makes each ``ListedSet`` with items from one.
    A client lists the groups or the sets of an owner's items without reading each item.
    """

    value: str | None
    item_count: int
    first_sequence: int
    last_sequence: int
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.value is not None and not isinstance(self.value, str):
            raise ValueError("a group's value is a string or None")
        for name in ("item_count", "first_sequence", "last_sequence"):
            number = getattr(self, name)
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ValueError(f"a group's {name} is a positive int")
        if self.first_sequence > self.last_sequence:
            raise ValueError("a group's first_sequence is at most its last_sequence")


@dataclass(frozen=True)
class DeletedItem:
    """An item that ``DataStore.delete`` removed, and that ``DeletedItems.restore`` can bring back.

    Values: ``item`` is the item as it was at the delete, without its content: its sequence, ID, metadata and
    digest. ``deleted_at`` is the time of the delete, in seconds since the epoch, a finite number.

    Purpose: ``DeletedItems.page`` and ``DeletedItems.read`` return it. A client lists the deleted items of
    an owner, and chooses the ones to restore.
    """

    item: StoredItem
    deleted_at: float

    def __post_init__(self) -> None:
        if self.item.content is not None:
            raise ValueError("a deleted item is listed without its content")
        if isinstance(self.deleted_at, bool) or not isinstance(self.deleted_at, (int, float)):
            raise ValueError("a deleted item's deleted_at is a number of seconds")
        if not math.isfinite(self.deleted_at):
            raise ValueError("a deleted item's deleted_at is finite")


@dataclass(frozen=True)
class ItemUse:
    """One use of an item by a scenario.

    Values: ``sequence`` is a positive int, the sequence of the use: it increases across the store, and a new use
    and a use whose split changes get a new one. ``item`` is the used item. ``split`` is ``train`` or ``eval``.
    ``held_set`` is the name of the set that the scenario holds and through which it uses the item: a benchmark for
    a task, a trajectory set for a trajectory. It is None for the use that the item's own ``scenarios`` metadata
    gives. So a scenario has at most one use of an item with None, and at most one for each set of the item and
    split.

    Purpose: ``ItemUses.page`` returns it. A trainer reads its scenario's items by the sequences.
    """

    sequence: int
    item: StoredItem
    split: str
    held_set: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 1:
            raise ValueError("a use's sequence is a positive int")
        if self.split not in SPLIT_NAMES:
            raise ValueError(f"a use's split is one of {', '.join(SPLIT_NAMES)}")
        if self.held_set is not None and (not isinstance(self.held_set, str) or not self.held_set):
            raise ValueError("a use's held_set is None or a non-empty string")


@dataclass(frozen=True)
class SetMembers:
    """The trajectories of some trajectory sets, and their uses by one scenario, as one snapshot of the store held them.

    Values: ``sets`` maps each requested pair, a set name and the scenario that must use the members or None, to the
    member items in item order, without content. A pair without members maps to an empty tuple. ``splits`` maps the ID
    of each member that the one scenario uses to the splits of its uses, as ``ItemUses.splits`` does.

    Purpose: ``DataStore.set_members`` makes it. A training request resolves its sets and checks their members with it,
    so both see the same state of the store.
    """

    sets: Mapping[tuple[str, str | None], tuple[StoredItem, ...]]
    splits: Mapping[str, frozenset[str]]

    def uses(self, item_ids: Sequence[str]) -> list[ItemUse]:
        """One use for each ID of ``item_ids`` that is a member and that the one scenario uses. Its sequence is the
        item's, and its split is ``train`` when a use of the item trains, else ``eval``."""
        items = {item.item_id: item for members in self.sets.values() for item in members}
        return [
            ItemUse(items[item_id].sequence, items[item_id], "train" if "train" in self.splits[item_id] else "eval")
            for item_id in dict.fromkeys(item_ids)
            if item_id in items and item_id in self.splits
        ]
