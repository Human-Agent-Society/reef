"""The query parameters of a newest-first listing that a client reads in pages: ``limit`` and ``before``."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Sequence
from typing import Any

from aiohttp import web

from reef.core.http.payload import query_int

#: The most rows of one page, and the rows of a page without a ``limit``.
MAX_PAGE_ROWS = 200
DEFAULT_PAGE_ROWS = 50


def page_cursor(*position: float | str) -> str:
    """The opaque ``before`` of the page after the row at ``position``, the values that order the listing."""
    text = json.dumps(position, separators=(",", ":"))
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def storable(value: float | str) -> bool:
    """Whether SQLite and PostgreSQL both take ``value`` as a query parameter: a finite number, an integer of 64 bits,
    or a text without NUL or surrogates."""
    if isinstance(value, str):
        return not any(char == "\0" or "\ud800" <= char <= "\udfff" for char in value)
    return math.isfinite(value) if isinstance(value, float) else -(1 << 63) <= value < 1 << 63


def query_page_limit(request: web.Request) -> int:
    """The ``limit`` of a page. ``ValueError``, which answers HTTP 400, outside 1 to ``MAX_PAGE_ROWS``."""
    limit = query_int(request, "limit", DEFAULT_PAGE_ROWS)
    if not 1 <= limit <= MAX_PAGE_ROWS:
        raise ValueError(f"limit must be from 1 to {MAX_PAGE_ROWS}")
    return limit


def query_before(request: web.Request, kinds: Sequence[type]) -> tuple[Any, ...] | None:
    """The position in the ``before`` cursor, one value of each of ``kinds``, or None without a cursor.
    ``ValueError``, which answers HTTP 400, for a text that ``page_cursor`` did not make for this listing."""
    text = request.query.get("before")
    if not text:
        return None
    try:
        position = json.loads(base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True))
    except (ValueError, RecursionError):
        position = None
    if (
        not isinstance(position, list)
        or [type(value) for value in position] != list(kinds)
        or not all(storable(value) for value in position)
    ):
        raise ValueError("before must be the next of an earlier page of this listing")
    return tuple(position)


__all__ = ["DEFAULT_PAGE_ROWS", "MAX_PAGE_ROWS", "page_cursor", "query_before", "query_page_limit"]
