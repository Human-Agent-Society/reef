"""The Reef server's side of ``reef.execution.process_key``."""

from __future__ import annotations

from collections.abc import Mapping

from aiohttp import web

from reef.execution.process_key import PROCESS_KEY_ENV, PROCESS_KEY_HEADER


def answer_with_process_key(app: web.Application, environ: Mapping[str, str]) -> None:
    """Send the key that the supervisor put in ``environ`` with each answer of ``/healthz``; without one, nothing."""
    key = environ.get(PROCESS_KEY_ENV)
    if key is None:
        return

    async def add_key(request: web.Request, response: web.StreamResponse) -> None:
        if request.path == "/healthz":
            response.headers[PROCESS_KEY_HEADER] = key

    app.on_response_prepare.append(add_key)


__all__ = ["answer_with_process_key"]
