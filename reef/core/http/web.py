"""The HTTP application that every Reef service serves: one constructor, so each service reads bodies of the same
size, authenticates the same way, translates errors the same way, and answers ``/healthz``."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import PurePosixPath
from urllib.parse import quote

from aiohttp import web
from aiohttp.typedefs import Handler

from reef.core.http.auth import (
    APP_AUTH_ENABLED,
    REGISTERED_ROUTES,
    RequestAuthorizer,
    add_signed_download,
    create_authentication_middleware,
    normalize_tokens,
)
from reef.core.http.errors import log_refusal, mark_response_started, translate_errors
from reef.core.http.public import ROUTES

#: The largest request body a service reads. aiohttp's default is 1 MiB, and a coding agent's first call carries
#: its whole context: Claude Code with a dozen MCP servers and a few hundred skills sends several MiB, which the
#: default answered with 413 and the agent reported as a request too large.
MAX_REQUEST_BYTES = 64 * 1024 * 1024
#: The most bytes of a file name on Linux file systems.
MAX_FILE_NAME_BYTES = 255


@web.middleware
async def refuse_nul(request: web.Request, handler: Handler) -> web.StreamResponse:
    """Refuse a path or a query that holds a NUL character with 400: no ID has one, and PostgreSQL stores none."""
    if "\0" in request.path or "\0" in request.query_string:
        raise web.HTTPBadRequest(text="the path and the query must not contain a NUL character")
    return await handler(request)


def add_public_route(
    app: web.Application, operation: str, handler: Handler, *, head: bool = True
) -> web.AbstractRoute:
    """Bind one declared operation and return its route. A GET also answers HEAD unless the service disables it. A
    route that a download signature opens (``signed_download`` in its credentials) is added as a signed download
    (``add_signed_download``), which also answers HEAD unless ``head`` is False."""
    public_route = ROUTES[operation]
    if "signed_download" in public_route.credentials:
        registered = add_signed_download(app, public_route.path, handler, head=head)
    elif public_route.method == "GET" and head:
        registered = app.router.add_get(public_route.path, handler)
    else:
        registered = app.router.add_route(public_route.method, public_route.path, handler)
    if registered.resource is not None:
        methods = app.setdefault(REGISTERED_ROUTES, {}).setdefault(registered.resource, {})
        methods[public_route.method] = public_route
        if public_route.method == "GET" and head:
            methods["HEAD"] = public_route
    return registered


def attachment_header(name: str) -> dict[str, str]:
    """The ``Content-Disposition`` header of a download that a client saves as ``name`` (RFC 6266).

    A quoted string cannot hold each name: a control character, a quote or a backslash breaks it, and its charset is not
    defined. So for such a name ``filename`` has ``_`` in their place, and ``filename*`` has the name itself. A
    name of more bytes than a file system takes loses the end of its stem.
    """
    suffix = ".tar.gz" if name.endswith(".tar.gz") else PurePosixPath(name).suffix
    stem = name.removesuffix(suffix).encode()[: MAX_FILE_NAME_BYTES - len(suffix.encode())]
    name = stem.decode(errors="ignore") + suffix
    plain = "".join(char if " " <= char <= "~" and char not in '"\\' else "_" for char in name)
    value = f'attachment; filename="{plain}"'
    return {"Content-Disposition": value if plain == name else f"{value}; filename*=UTF-8''{quote(name, safe='')}"}


def service_application(
    tokens: str | Iterable[str] | None = None,
    *,
    evaluation_tokens: str | Iterable[str] | None = None,
    health_check: Callable[[], dict[str, object]] | None = None,
    authorizer: RequestAuthorizer | None = None,
) -> web.Application:
    """An app behind ``authorizer``, or behind the service ``tokens`` (and ``evaluation_tokens`` on the evaluation
    routes) when ``authorizer`` is None. It refuses a NUL character in a path or a query (``refuse_nul``), reads bodies of up to ``MAX_REQUEST_BYTES``, translates Reef's errors to
    HTTP statuses, marks started responses so post-header errors abort instead of writing a second response, logs the
    request ID of each refusal, and answers ``/healthz``, which needs no credential. When ``health_check`` returns
    ``{"ok": False, ...}``, ``/healthz`` answers HTTP 503."""
    sorted_tokens = tuple(sorted(normalize_tokens(tokens)))
    app = web.Application(
        middlewares=[
            create_authentication_middleware(
                sorted_tokens, evaluation_tokens=evaluation_tokens, authorizer=authorizer
            ),
            translate_errors,
            refuse_nul,
        ],
        client_max_size=MAX_REQUEST_BYTES,
        # 100 record IDs of 256 percent-encoded, four-byte characters plus the path.
        handler_args={"max_line_size": 384 * 1024},
    )
    app[APP_AUTH_ENABLED] = authorizer is not None or bool(sorted_tokens)
    app.on_response_prepare.append(log_refusal)
    app.on_response_prepare.append(mark_response_started)

    async def health(request: web.Request) -> web.Response:
        if health_check is None:
            return web.json_response({"ok": True})
        body = health_check()
        status = 200 if body.get("ok", True) else 503
        return web.json_response(body, status=status)

    add_public_route(app, "service.get_health", health)
    return app


__all__ = ["MAX_REQUEST_BYTES", "add_public_route", "service_application"]
