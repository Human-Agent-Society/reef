"""The HTTP application that every Reef service serves: one constructor, so each service reads bodies of the same
size, authenticates the same way, translates errors the same way, and answers ``/healthz``."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from aiohttp import web
from aiohttp.typedefs import Handler

from reef.core.http.auth import add_signed_download, create_authentication_middleware
from reef.core.http.errors import log_refusal, translate_errors
from reef.core.http.public import ROUTES

#: The largest request body a service reads. aiohttp's default is 1 MiB, and a coding agent's first call carries
#: its whole context: Claude Code with a dozen MCP servers and a few hundred skills sends several MiB, which the
#: default answered with 413 and the agent reported as a request too large.
MAX_REQUEST_BYTES = 64 * 1024 * 1024


def add_public_route(
    app: web.Application, operation: str, handler: Handler, *, head: bool = True
) -> web.AbstractRoute:
    """Bind one declared operation and return its route. A GET also answers HEAD unless the service disables it. A
    route that a download signature opens (``signed_download`` in its credentials) is added as a signed download
    (``add_signed_download``), which follows ``head`` the same way."""
    route = ROUTES[operation]
    if "signed_download" in route.credentials:
        return add_signed_download(app, route.path, handler, head=head)
    if route.method == "GET" and head:
        return app.router.add_get(route.path, handler)
    return app.router.add_route(route.method, route.path, handler)


def service_application(
    tokens: str | Iterable[str] | None,
    *,
    evaluation_tokens: str | Iterable[str] | None = None,
    health_check: Callable[[], dict[str, object]] | None = None,
) -> web.Application:
    """An app behind the service ``tokens`` (and ``evaluation_tokens`` on the evaluation routes) that reads bodies of
    up to ``MAX_REQUEST_BYTES``, translates Reef's errors to HTTP statuses, logs the request ID of each refusal, and answers ``/healthz``, which needs no
    token. When ``health_check`` returns ``{"ok": False, ...}``, ``/healthz`` answers HTTP 503."""
    app = web.Application(
        middlewares=[create_authentication_middleware(tokens, evaluation_tokens=evaluation_tokens), translate_errors],
        client_max_size=MAX_REQUEST_BYTES,
    )
    app.on_response_prepare.append(log_refusal)

    async def health(request: web.Request) -> web.Response:
        if health_check is None:
            return web.json_response({"ok": True})
        body = health_check()
        status = 200 if body.get("ok", True) else 503
        return web.json_response(body, status=status)

    add_public_route(app, "service.get_health", health)
    return app


__all__ = ["MAX_REQUEST_BYTES", "add_public_route", "service_application"]
