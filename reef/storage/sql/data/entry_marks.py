"""The marks of a request's entries, which tell how many entries of two requests are equal without reading them.

The marks of a request with ``n`` entries are ``n + 1`` hashes. Mark ``i`` covers the first ``i`` entries, each as the
store keeps it (``stored_value_sha256``), so two requests have the same mark ``i`` exactly when those entries are equal.
A trajectory node stores the marks from its ``inherited_count`` on. Those before are its parent's.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping, Sequence

from reef.core.trajectory.atif_calls import CallShape
from reef.core.trajectory.index import CallKey, stored_value_sha256
from reef.protocol.base import JsonValue

#: 128 bits of a SHA-256 in URL-safe Base64.
MARK_LENGTH = 22


def next_mark(mark: str, value_sha256: str) -> str:
    digest = hashlib.sha256((mark + value_sha256).encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest[:16]).decode("ascii")[:MARK_LENGTH]


def marks_of(payload: Mapping[str, JsonValue], key: CallKey, shape: CallShape) -> list[str]:
    """The marks of the request ``payload``, whose key is ``key`` and whose shape is ``shape``."""
    marks = [next_mark("", "")]
    messages = payload[shape.message_field]
    if not isinstance(messages, list):
        raise ValueError("a call has a message list")
    first_message = 0 if shape.system_field is None else 1
    for position, value in enumerate(key.request):
        value_sha256 = value.stored_sha256
        if value_sha256 is None:
            if shape.system_field is not None and position == 0:
                value_sha256 = stored_value_sha256(payload[shape.system_field], system=True)
            else:
                value_sha256 = stored_value_sha256(messages[position - first_message], system=False)
        marks.append(next_mark(marks[-1], value_sha256))
    return marks


def entry_marks(marks: Sequence[str], start: int) -> str:
    """The ``entry_marks`` of a node with ``marks`` that stores its entries from ``start`` on."""
    return "".join(marks[start:])


def read_entry_marks(text: str) -> list[str]:
    return [text[place : place + MARK_LENGTH] for place in range(0, len(text), MARK_LENGTH)]


def same_entries(marks: Sequence[str], stored: Sequence[str], start: int, limit: int) -> int | None:
    """How many of the first ``limit`` entries are equal in the request with ``marks`` and in one whose marks from
    ``start`` on are ``stored``. None when they differ before ``start``, which ``stored`` does not say more about."""
    low, high = start, min(limit, start + len(stored) - 1, len(marks) - 1)
    if high < low or marks[low] != stored[0]:
        return None
    while low < high:
        middle = (low + high + 1) // 2
        if marks[middle] == stored[middle - start]:
            low = middle
        else:
            high = middle - 1
    return low


__all__ = ["entry_marks", "marks_of", "read_entry_marks", "same_entries"]
