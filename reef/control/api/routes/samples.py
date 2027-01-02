from __future__ import annotations

import asyncio
from typing import cast

from aiohttp import web

from reef.control.dispatcher_records import DispatcherRecords
from reef.control.operations.samples import MAX_SAMPLES_PER_PAGE, list_samples
from reef.core.http.json_answer import json_response
from reef.core.http.payload import query_int
from reef.core.http.web import add_public_route
from reef.protocol.samples import SAMPLE_KINDS, SampleKind


def register_sample_reads(app: web.Application, *, records: DispatcherRecords) -> None:
    """The list of a scenario's samples."""

    async def samples(request: web.Request) -> web.Response:
        try:
            after = query_int(request, "after", 0)
            limit = query_int(request, "limit", MAX_SAMPLES_PER_PAGE)
        except ValueError:
            raise ValueError("after and limit must be integers") from None
        kind = request.query.get("kind")
        if kind is not None and kind not in SAMPLE_KINDS:
            raise ValueError(f"kind is one of {', '.join(SAMPLE_KINDS)}")
        listing = await asyncio.to_thread(
            list_samples,
            records,
            request.match_info["scenario"],
            after_sequence=after,
            limit=limit,
            kind=None if kind is None else cast(SampleKind, kind),
        )
        return json_response(listing)

    add_public_route(app, "samples.get_samples", samples)


__all__ = ["register_sample_reads"]
