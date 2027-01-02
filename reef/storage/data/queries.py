"""The checks of the arguments of the data store's reads: ``ItemFilter``, the filter of ``DataStore.query``,
``count`` and ``last_sequence``, and the checks of a page, of ``groups``, ``sets`` and ``deleted_items``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from reef.core.values import check_no_nul
from reef.core.work.data import ITEM_KINDS, MAX_QUERY_LIMIT, ItemKind, check_owner
from reef.protocol.records import RequestType
from reef.storage.data.sets import HOLD_ITEM_KINDS
from reef.storage.data.tasks import SPLIT_NAMES, SplitName

#: A metadata key that ``DataStore.groups`` can group by: 1 to 64 letters, digits and underscores.
GROUP_KEY = re.compile(r"[A-Za-z0-9_]{1,64}")


@dataclass(frozen=True)
class ItemFilter:
    """The items of one owner that a read of the data store keeps (RFC #2678).

    Values: each field is None or a condition on an item. An item is in the filter when it meets each condition that
    is not None. ``ItemFilter()`` keeps every item.

    * ``kind``, one of ``ITEM_KINDS``: the item is of this kind.
    * ``scenario``, a scenario name (``check_owner``): the scenario uses the item (``ItemUses``).
    * ``split``, ``"train"`` or ``"eval"``: the scenario uses the item in this split. It needs ``scenario``.
    * ``origin``, a scenario name: the record item is one that ``origin`` made, so its ID starts with ``origin/``.
      It needs ``kind="record"``.
    * ``request_type``, a value of ``RequestType``: the record item has this request type. It needs
      ``kind="record"``.
    * ``group``, a pair ``(key, value)`` with a key of ``GROUP_KEY``: the item has the string ``value`` under ``key``
      in its metadata, or, when ``value`` is None, no string there (``group_value``).
    * ``benchmark``, a non-empty name: the item is a task item whose ``benchmarks`` metadata has the name.
    * ``trajectory_set``, a non-empty name: the item is a trajectory item whose ``trajectory_sets`` metadata has the
      name.
    * ``id_prefix``, a non-empty string: the item's ID starts with it.

    The constructor checks each field and raises ``ValueError`` for a value outside its domain, so a filter that
    exists is valid.

    Purpose: one value names the items of ``DataStore.query``, ``DataStore.count`` and
    ``DataStore.last_sequence``, so that the three reads keep the same items. The callers of the data store and the
    data routes make it; a ``DataStore`` reads it.
    """

    kind: ItemKind | None = None
    scenario: str | None = None
    split: SplitName | None = None
    origin: str | None = None
    request_type: str | None = None
    group: tuple[str, str | None] | None = None
    benchmark: str | None = None
    trajectory_set: str | None = None
    id_prefix: str | None = None

    def __post_init__(self) -> None:
        # PostgreSQL takes no NUL in a parameter.
        check_no_nul(
            (self.scenario, self.origin, self.group, self.benchmark, self.trajectory_set, self.id_prefix), "a filter"
        )
        if self.kind is not None and self.kind not in ITEM_KINDS:
            raise ValueError(f"kind must be one of {', '.join(ITEM_KINDS)}, got {self.kind!r}")
        for name in (self.scenario, self.origin):
            if name is not None:
                check_owner(name)
        if self.split is not None and self.split not in SPLIT_NAMES:
            raise ValueError(f"split must be one of {', '.join(SPLIT_NAMES)}, got {self.split!r}")
        if self.split is not None and self.scenario is None:
            raise ValueError("split filters the uses of one scenario: give scenario")
        if (self.origin is not None or self.request_type is not None) and self.kind != "record":
            raise ValueError("origin and request_type filter record items: give kind='record'")
        if self.request_type is not None and self.request_type not in tuple(RequestType):
            raise ValueError(f"request_type must be one of {', '.join(RequestType)}, got {self.request_type!r}")
        if self.group is not None:
            if not isinstance(self.group, tuple) or len(self.group) != 2:
                raise ValueError("group must be a pair (key, value)")
            check_group_key(self.group[0])
            if self.group[1] is not None and not isinstance(self.group[1], str):
                raise ValueError("a group value is a string or None")
        for field, value in (
            ("benchmark", self.benchmark),
            ("trajectory_set", self.trajectory_set),
            ("id_prefix", self.id_prefix),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{field} must be a non-empty string")


def check_page(owner: str, after: object, limit: object, before: object = None) -> None:
    """Raise ``ValueError`` unless ``owner`` is valid, ``after`` a non-negative int, ``limit`` an int from 1 to
    ``MAX_QUERY_LIMIT``, and ``before`` None or a positive int: the page of ``DataStore.query``."""
    check_owner(owner)
    if isinstance(after, bool) or not isinstance(after, int) or after < 0:
        raise ValueError("after must be a non-negative int")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_QUERY_LIMIT:
        raise ValueError(f"limit must be an int from 1 to {MAX_QUERY_LIMIT}")
    if before is not None and (isinstance(before, bool) or not isinstance(before, int) or before < 1):
        raise ValueError("before must be a positive int")


def check_max_bytes(item_filter: ItemFilter, content: bool, max_bytes: object) -> None:
    """Raise ``ValueError`` unless ``max_bytes`` is None, or a positive int for a page with content of one kind other
    than ``record``: the nodes of a trajectory share the content of its records, so a record has no size of its own."""
    if max_bytes is None:
        return
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive int")
    if not content:
        raise ValueError("max_bytes limits the content of a page, so it needs content")
    if item_filter.kind is None or item_filter.kind == "record":
        raise ValueError("max_bytes needs a kind other than record")


def check_groups(owner: str, kind: object, key: object, scenario: object, before: object, limit: object) -> None:
    """Raise ``ValueError`` unless the arguments of ``DataStore.groups`` are valid."""
    check_page(owner, 0, limit, before)
    if kind not in ITEM_KINDS:
        raise ValueError(f"groups need a kind, one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    if scenario is not None:
        check_owner(scenario)
    check_group_key(key)


def check_group_key(key: object) -> None:
    """Raise ``ValueError`` unless ``key`` is a metadata key that groups items (``GROUP_KEY``)."""
    if not isinstance(key, str) or not GROUP_KEY.fullmatch(key):
        raise ValueError("key must be 1 to 64 letters, digits and underscores")


def check_sets(
    owner: str,
    kind: object,
    scenario: object,
    names: object,
    source_key: object,
    after_name: object,
    limit: object,
) -> None:
    """Raise ``ValueError`` unless the arguments of ``DataStore.sets`` are valid: ``names`` is None or a sequence
    of at most ``MAX_QUERY_LIMIT`` non-empty strings, and ``source_key`` and ``after_name`` are each None or a
    non-empty string."""
    check_owner(owner)
    if scenario is not None:
        check_owner(scenario)
    if kind not in HOLD_ITEM_KINDS:
        raise ValueError(f"a set kind is one of {', '.join(HOLD_ITEM_KINDS)}, got {kind!r}")
    if names is not None:
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise ValueError("names is a list of set names")
        if len(names) > MAX_QUERY_LIMIT:
            raise ValueError(f"a listing of sets names at most {MAX_QUERY_LIMIT} sets")
        if not all(isinstance(name, str) and name for name in names):
            raise ValueError("a set's name is a non-empty string")
    for label, value in (("source_key", source_key), ("after_name", after_name)):
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{label} must be a non-empty string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_QUERY_LIMIT:
        raise ValueError(f"limit must be an int from 1 to {MAX_QUERY_LIMIT}")


def check_deleted_listing(owner: str, kind: object, before: object, limit: object) -> None:
    """Check the arguments of ``DataStore.deleted_items``; ``ValueError`` for a bad one."""
    check_owner(owner)
    if kind is not None and kind not in ITEM_KINDS:
        raise ValueError(f"kind must be one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    if before is not None and (isinstance(before, bool) or not isinstance(before, int) or before < 1):
        raise ValueError("before is a positive int")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_QUERY_LIMIT:
        raise ValueError(f"limit is 1 to {MAX_QUERY_LIMIT}")
