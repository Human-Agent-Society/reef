"""Opt-in browser access to a Reef server from explicitly trusted consoles."""

from collections.abc import Iterable

from aiohttp import web

from reef.core.http.auth import APP_AUTH_ENABLED, QUEUE_ROUTES
from reef.core.http.errors import error_response, model_route, raised_answer
from reef.core.http.origins import allowed_request_hostnames, console_origins, host_header_allowed

METHODS = frozenset({"GET", "POST", "DELETE"})
HEADERS = frozenset({"authorization", "content-type", "idempotency-key", "if-match", "x-reef-scenario"})
EXPOSE_HEADERS = "etag, x-reef-agent-record-id, x-reef-artifact-id"


def configure_browser_access(
    app: web.Application,
    origins: Iterable[str],
    *,
    allowed_hosts: Iterable[str] = (),
    bind_host: str | None = None,
    enforce_host: bool | None = None,
) -> None:
    """Allow CORS preflights before authentication, retaining auth for actual calls, and guard unauthenticated
    deployments against DNS rebinding via the HTTP ``Host`` header.

    Streamed responses prepare headers inside their handler, so CORS headers
    are attached with on_response_prepare, including for authentication errors.
    Unlisted browser origins are refused, in the JSON error body, before a handler can change state.
    When ``origins`` is empty, every request with an Origin header is refused.
    Non-browser clients without an Origin header retain their existing behavior.

    When authentication is disabled (``APP_AUTH_ENABLED`` is False, as recorded by ``service_application`` when no
    tokens and no custom authorizer are configured) or ``enforce_host`` is True, the middleware rejects any request
    with duplicate, malformed, or unlisted ``Host`` headers with HTTP 403 (plain text on model routes, JSON
    ``forbidden`` elsewhere), except role-authenticated queue routes (``QUEUE_ROUTES``) when ``enforce_host`` is
    None. Loopback names (``localhost`` and ``*.localhost``), IP literals, hostnames parsed from
    ``origins``, a non-wildcard ``bind_host``, and ``allowed_hosts`` entries are accepted. Authenticated deployments
    and apps without ``APP_AUTH_ENABLED`` (unless ``enforce_host=True``) do not enforce the ``Host`` check.
    """
    allowed = frozenset(console_origins(origins))
    permitted_hosts = allowed_request_hostnames(allowed, allowed_hosts, bind_host)

    @web.middleware
    async def browser_access(request: web.Request, handler):
        check_host = not request.app.get(APP_AUTH_ENABLED, True) if enforce_host is None else enforce_host
        if enforce_host is None and request.match_info.route in request.app.get(QUEUE_ROUTES, ()):
            check_host = False
        if check_host:
            raw_hosts = request.headers.getall("Host", ())
            if len(raw_hosts) > 1 or (len(raw_hosts) == 1 and not host_header_allowed(raw_hosts[0], permitted_hosts)):
                if model_route(request):
                    raise web.HTTPForbidden(text="host header is not allowed")
                raise raised_answer(error_response(403, "forbidden", "host header is not allowed", retryable=False))
        origin = request.headers.get("Origin")
        if origin is None:
            return await handler(request)
        if origin not in allowed:
            if model_route(request):
                raise web.HTTPForbidden(text="console origin is not allowed")
            raise raised_answer(error_response(403, "forbidden", "console origin is not allowed", retryable=False))
        if request.method == "OPTIONS" and "Access-Control-Request-Method" in request.headers:
            method = request.headers["Access-Control-Request-Method"]
            headers = {
                value.strip().lower()
                for value in request.headers.get("Access-Control-Request-Headers", "").split(",")
                if value.strip()
            }
            if method not in METHODS or not headers.issubset(HEADERS):
                raise raised_answer(
                    error_response(
                        403, "forbidden", "console request method or headers are not allowed", retryable=False
                    )
                )
            response = web.Response(status=204)
            response.headers["Access-Control-Allow-Methods"] = ", ".join(sorted(METHODS))
            response.headers["Access-Control-Allow-Headers"] = ", ".join(sorted(HEADERS))
            response.headers["Access-Control-Max-Age"] = "600"
            if request.headers.get("Access-Control-Request-Private-Network") == "true":
                response.headers["Access-Control-Allow-Private-Network"] = "true"
            return response
        return await handler(request)

    async def prepare(request: web.Request, response: web.StreamResponse) -> None:
        response.headers.add("Vary", "Origin")
        if request.headers.get("Origin") in allowed:
            response.headers["Access-Control-Allow-Origin"] = request.headers["Origin"]
            response.headers["Access-Control-Expose-Headers"] = EXPOSE_HEADERS

    app.middlewares.insert(0, browser_access)
    app.on_response_prepare.append(prepare)
