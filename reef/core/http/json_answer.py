"""The JSON answers of the routes: ``json_response`` for one value, ``page_response`` for a page of large items."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping

import orjson
from aiohttp import web


def json_body(value: object) -> bytes:
    """``value`` as JSON in UTF-8, with the meaning that ``json.dumps`` gives it.

    The event loop writes each answer, so every other request waits for this function. ``orjson`` writes about 2 GB/s,
    which is 8 to 13 times the speed of ``json``. It refuses a few values that ``json`` takes: an integer of more than
    64 bits, a lone surrogate, and a value more than 254 levels deep. ``json`` writes those. A number that is NaN or
    infinite becomes ``null``, because JSON has none; the ``NaN`` of ``json`` breaks strict readers.
    """
    try:
        return orjson.dumps(
            value, option=orjson.OPT_NON_STR_KEYS | orjson.OPT_PASSTHROUGH_DATACLASS | orjson.OPT_PASSTHROUGH_DATETIME
        )
    except orjson.JSONEncodeError:
        pass
    try:
        return json.dumps(value, allow_nan=False).encode("ascii")
    except ValueError:
        # Reading the text back turns each NaN and infinity into None, at any depth.
        return json.dumps(json.loads(json.dumps(value), parse_constant=lambda _: None)).encode("ascii")


def json_response(value: object, *, status: int = 200, headers: Mapping[str, str] | None = None) -> web.Response:
    """Answer ``value`` as JSON (``json_body``)."""
    return web.Response(
        body=json_body(value), status=status, headers=headers, content_type="application/json", charset="utf-8"
    )


def page_body(page: Mapping[str, object]) -> bytes:
    """``page`` as JSON, written one list entry at a time.

    Both encoders hold the interpreter for a whole call, also in a worker thread. After an entry, another thread can
    run. So the event loop waits for about one entry, and not for the page.
    """
    parts = [b"{"]
    for name, value in page.items():
        parts += (b"," if len(parts) > 1 else b"", json_body(name), b":")
        if isinstance(value, list):
            parts.append(b"[")
            for index, entry in enumerate(value):
                parts += (b"," if index else b"", json_body(entry))
            parts.append(b"]")
        else:
            parts.append(json_body(value))
    parts.append(b"}")
    return b"".join(parts)


async def page_response(page: Mapping[str, object], *, headers: Mapping[str, str] | None = None) -> web.Response:
    """Answer ``page``, whose lists can hold many megabytes, without a stop of the event loop (``page_body``)."""
    body = await asyncio.to_thread(page_body, page)
    return web.Response(body=body, headers=headers, content_type="application/json", charset="utf-8")


__all__ = ["json_body", "json_response", "page_body", "page_response"]
