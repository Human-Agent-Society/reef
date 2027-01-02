"""Shared request body checks for the JSON routes."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from aiohttp import web

from reef.core.errors import RequestStatusError
from reef.core.http.errors import model_route
from reef.core.values import finite_json, strict_json_object


class UploadAcceptance(ABC):
    """A service's deadline and final admission check for one HTTP request body.

    Implementations belong to the application's event loop. The timeout is finite positive seconds.
    After the body arrives, ``check_upload_complete`` either permits handling or raises an HTTP error.
    The caller owns reading and cancellation; this contract neither reads bytes nor starts background tasks.
    """

    @property
    @abstractmethod
    def body_timeout_seconds(self) -> float:
        """The maximum elapsed seconds allowed for reading a request body."""

    @abstractmethod
    def check_upload_complete(self) -> None:
        """Permit handling the completed upload, or raise an HTTP error if admission has ended."""


UPLOAD_ACCEPTANCE = web.AppKey("reef_request_acceptance", UploadAcceptance)


def query_int(request: web.Request, name: str, default: int) -> int:
    """Read a query integer that can be bound by both SQLite and PostgreSQL."""
    try:
        value = int(request.query.get(name, str(default)))
    except ValueError:
        raise web.HTTPBadRequest(text=f"{name} must be an integer") from None
    if not -(1 << 63) <= value < 1 << 63:
        raise web.HTTPBadRequest(text=f"{name} must fit in a signed 64-bit integer")
    return value


async def read_body(request: web.Request) -> bytes:
    """Read a raw upload with the route's deadline and size limit, preserving its bytes."""
    acceptance = request.app.get(UPLOAD_ACCEPTANCE)
    try:
        if acceptance is None:
            data = await request.read()
        else:
            try:
                data = await asyncio.wait_for(request.read(), acceptance.body_timeout_seconds)
            except TimeoutError as exc:
                raise web.HTTPRequestTimeout(text="request body deadline exceeded") from exc
            acceptance.check_upload_complete()
    except web.HTTPRequestEntityTooLarge as exc:
        if model_route(request):
            raise
        raise RequestStatusError(
            exc.text or exc.reason, code="limit_exceeded", status=413, max_body_bytes=request.client_max_size
        ) from exc
    return data


async def read_object(request: web.Request, *, strict: bool = False) -> dict[str, Any]:
    """The decoded JSON body, which must be an object; anything else is a 400, never a traceback.

    The body is read and decoded once. NaN and infinite numbers are refused, because JSON has none. ``strict`` also
    refuses repeated keys, as routed requests require. In a managed deployment the upload has a deadline, and a request whose upload
    ends after the deployment began stopping is refused before it reaches any model.
    """
    data = await read_body(request)
    if strict:
        try:
            return strict_json_object(data)
        except ValueError as exc:
            raise web.HTTPBadRequest(
                text="request body must be one JSON object without repeated keys or non-finite numbers"
            ) from exc
    # The body is buffered now, so this decodes it with its declared charset without reading again.
    try:
        payload = await request.json(loads=finite_json)
    except (LookupError, RecursionError) as exc:
        raise web.HTTPBadRequest(text="request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise web.HTTPBadRequest(text="request body must be an object")
    return payload
