"""The checks of the arguments of the data store's reads: ``DataStore.query``, ``count``, ``groups``, ``sets`` and
``deleted_items``."""

from __future__ import annotations

import re

from reef.core.records_types import RequestType
from reef.core.work import data
from reef.storage.data.metadata import check_owner
from reef.storage.data.sets import HOLD_ITEM_KINDS

ITEM_KINDS = data.ITEM_KINDS

#: The most items that one query returns.
MAX_QUERY_LIMIT = data.MAX_QUERY_LIMIT


#: A metadata key that ``DataStore.groups`` can group by: 1 to 64 letters, digits and underscores.
GROUP_KEY = re.compile(r"[A-Za-z0-9_]{1,64}")


def check_groups(owner: str, kind: object, key: object, scenario: object, before: object, limit: object) -> None:
    """Raise ``ValueError`` unless the arguments of ``DataStore.groups`` are valid."""
    check_query(owner, kind, scenario, 0, limit)
    if kind is None:
        raise ValueError("groups need a kind")
    check_group_key(key)
    if before is not None and (isinstance(before, bool) or not isinstance(before, int) or before < 1):
        raise ValueError("before must be a positive int")


def check_group_key(key: object) -> None:
    """Raise ``ValueError`` unless ``key`` is a metadata key that groups items (``GROUP_KEY``)."""
    if not isinstance(key, str) or not GROUP_KEY.fullmatch(key):
        raise ValueError("key must be 1 to 64 letters, digits and underscores")


def check_sets(owner: str, kind: object, scenario: object, before: object, before_name: object, limit: object) -> None:
    """Raise ``ValueError`` unless the arguments of ``DataStore.sets`` are valid."""
    check_filters(owner, None, scenario, None, None, 0)
    if kind not in HOLD_ITEM_KINDS:
        raise ValueError(f"a set kind is one of {', '.join(HOLD_ITEM_KINDS)}, got {kind!r}")
    if before is not None and (isinstance(before, bool) or not isinstance(before, int) or before < 1):
        raise ValueError("before must be a positive int")
    if before_name is not None and (before is None or not isinstance(before_name, str) or not before_name):
        raise ValueError("before_name must be a non-empty string, and it needs before")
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


def check_query(
    owner: str,
    kind: object,
    scenario: object,
    after: object,
    limit: object,
    *,
    origin: object = None,
    request_type: object = None,
    group: object = None,
    benchmark: object = None,
    trajectory_set: object = None,
    id_prefix: object = None,
    before: object = None,
) -> None:
    """Raise ``ValueError`` unless the arguments of ``DataStore.query`` are valid."""
    if before is not None and (isinstance(before, bool) or not isinstance(before, int) or before < 1):
        raise ValueError("before must be a positive int")
    check_filters(owner, kind, scenario, origin, request_type, after)
    if benchmark is not None and (not isinstance(benchmark, str) or not benchmark):
        raise ValueError("benchmark must be a non-empty benchmark name")
    if trajectory_set is not None and (not isinstance(trajectory_set, str) or not trajectory_set):
        raise ValueError("trajectory_set must be a non-empty trajectory set name")
    if id_prefix is not None and (not isinstance(id_prefix, str) or not id_prefix):
        raise ValueError("id_prefix must be a non-empty string")
    if group is not None:
        if not isinstance(group, tuple) or len(group) != 2:
            raise ValueError("group must be a pair (key, value)")
        check_group_key(group[0])
        if group[1] is not None and not isinstance(group[1], str):
            raise ValueError("a group value is a string or None")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_QUERY_LIMIT:
        raise ValueError(f"limit must be an int from 1 to {MAX_QUERY_LIMIT}")


def check_filters(
    owner: str, kind: object, scenario: object, origin: object, request_type: object, after: object
) -> None:
    """Raise ``ValueError`` unless the filters of ``DataStore.query`` and ``DataStore.count`` are valid."""
    check_owner(owner)
    if kind is not None and kind not in ITEM_KINDS:
        raise ValueError(f"kind must be one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    for name in (scenario, origin):
        if name is not None:
            check_owner(name)
    if (origin is not None or request_type is not None) and kind != "record":
        raise ValueError("origin and request_type filter record items: give kind='record'")
    if request_type is not None and request_type not in tuple(RequestType):
        raise ValueError(f"request_type must be one of {', '.join(RequestType)}, got {request_type!r}")
    if isinstance(after, bool) or not isinstance(after, int) or after < 0:
        raise ValueError("after must be a non-negative int")
