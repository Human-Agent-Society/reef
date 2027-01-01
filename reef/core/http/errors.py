"""The single Reef-error-to-HTTP-answer table, applied as middleware, and the JSON error body of every route.

Every route raises domain errors and lets this middleware translate them;
routes never carry their own try/except tables. The table is ordered most
specific first because a domain exception can mark both a missing resource
and an unavailable service. Every domain exception is a ``ReefError``.
Unexpected service failures return a generic 500 with a request ID.

A refused request gets one JSON body (``error_response``)::

    {"error": {"code": ..., "message": ..., "retryable": ..., "details": {...}}, "request_id": ...}

The model routes (``MODEL_ROUTES``) keep the error bodies that model clients
read: the text of the error, or the provider's ``{"error": {"message", "code"}}``
for a refusal that names an ``UpstreamLimit``.
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Mapping

from aiohttp import web

from reef.core.errors import (
    InternalError,
    MissingResourceError,
    RequestStatusError,
    ResourceConflictError,
    ScenarioCapacityFullError,
    ServiceUnavailableError,
    UpstreamStatusError,
)
from reef.protocol.base import JsonValue, MessageError, ReefError, require_error_code

logger = logging.getLogger(__name__)

#: Ordered most-specific first; the first isinstance match wins.
ERROR_STATUS_TABLE: tuple[tuple[type[Exception], int], ...] = (
    (MissingResourceError, 404),
    (ResourceConflictError, 409),
    (ServiceUnavailableError, 503),
    (ReefError, 400),
    (ValueError, 400),
    (NotImplementedError, 501),
)

#: Upstream 4xx statuses relayed as they are; any other 4xx becomes 400.
UPSTREAM_CLIENT_STATUSES = frozenset({400, 401, 402, 403, 404, 408, 409, 422, 429})

#: The code of an HTTP error that a route raised as text, by its status. Another status has the code ``http_error``.
HTTP_STATUS_CODES: Mapping[int, str] = {
    400: "invalid_request",
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    408: "request_timeout",
    409: "conflict",
    410: "gone",
    411: "length_required",
    412: "precondition_failed",
    413: "limit_exceeded",
    415: "unsupported_media_type",
    416: "range_not_satisfiable",
    422: "invalid_request",
    429: "rate_limited",
    500: "internal_error",
    501: "not_implemented",
    502: "bad_gateway",
    503: "unavailable",
    504: "upstream_timeout",
}

#: The statuses of an HTTP error, raised as text, whose request can pass later unchanged.
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 502, 503, 504})

#: The headers of a raised HTTP error that its JSON answer keeps; the others describe the text body.
KEPT_HTTP_HEADERS = ("Allow", "Retry-After", "WWW-Authenticate")

#: The routes whose clients read the error bodies of a model provider. ``add_inference_routes`` and the routed
#: chat fill it.
MODEL_ROUTES = web.AppKey("model_routes", set[web.AbstractRoute])

#: Set on a request by ``mark_response_started`` (``on_response_prepare``) right before response headers are sent.
RESPONSE_STARTED = web.RequestKey("response_started", bool)


def error_response(
    status: int,
    code: str,
    message: str,
    *,
    retryable: bool,
    details: Mapping[str, JsonValue] | None = None,
    headers: Mapping[str, str] | None = None,
) -> web.Response:
    """The JSON answer of a refused request.

    Input: ``status`` is an HTTP status from 400 to 599. ``code`` matches ``ERROR_CODE_PATTERN``. ``message`` is
    text for a person. ``retryable`` tells whether the same request can pass later unchanged. ``details`` holds
    the JSON fields of this kind of failure; None is an empty object. ``headers`` are added to the answer.

    Output: an answer with ``status`` and the body
    ``{"error": {"code", "message", "retryable", "details"}, "request_id"}``. ``request_id`` is a new random
    32-character hex string, also in the ``X-Request-ID`` header, that the service logs with the failure. Raises
    ``ValueError`` for another status, code or ``retryable``.
    """
    if type(status) is not int or not 400 <= status <= 599:
        raise ValueError("an error answer has an HTTP status from 400 to 599")
    require_error_code(code, retryable)
    request_id = uuid.uuid4().hex
    body = {
        "error": {"code": code, "message": message, "retryable": retryable, "details": dict(details or {})},
        "request_id": request_id,
    }
    return web.json_response(
        body, status=status, headers={**(headers or {}), "X-Request-ID": request_id, "Cache-Control": "no-store"}
    )


def upstream_status(exc: UpstreamStatusError) -> int:
    """The status for an upstream failure: an upstream 4xx in ``UPSTREAM_CLIENT_STATUSES`` as it is, another 4xx as
    400, and a 5xx or other status as 502, because the upstream, not the caller, is at fault."""
    if 400 <= exc.status < 500:
        return exc.status if exc.status in UPSTREAM_CLIENT_STATUSES else 400
    return 502


def error_status(exc: Exception) -> int | None:
    """The HTTP status of a domain exception, or None when it is not mapped or is an ``InternalError``."""
    if isinstance(exc, InternalError):
        return None
    if isinstance(exc, RequestStatusError):
        return exc.status
    if isinstance(exc, UpstreamStatusError):  # Before the table: the status is dynamic.
        return upstream_status(exc)
    for error_type, status in ERROR_STATUS_TABLE:
        if isinstance(exc, error_type):
            return status
    return None


def retry_after_header(exc: Exception) -> dict[str, str]:
    """The ``Retry-After`` header of an error whose wait is known, in whole seconds rounded up; else no header."""
    if isinstance(exc, ScenarioCapacityFullError):
        return {"Retry-After": str(exc.retry_after_seconds)}
    if isinstance(exc, UpstreamStatusError) and 400 <= exc.status < 500 and exc.retry_after_seconds is not None:
        return {"Retry-After": str(math.ceil(exc.retry_after_seconds))}
    return {}


def error_details(exc: Exception) -> dict[str, JsonValue]:
    """The ``details`` of an error's JSON answer: the body limit of a 413, the JSON key of a ``MessageError`` that
    names one, and the status of an upstream that failed. Another error has no details."""
    if isinstance(exc, RequestStatusError) and exc.max_body_bytes is not None:
        return {"max_body_bytes": exc.max_body_bytes}
    if isinstance(exc, MessageError) and exc.key is not None:
        return {"key": exc.key}
    if isinstance(exc, UpstreamStatusError):
        return {"upstream_status": exc.status}
    return {}


def translate_error(exc: Exception) -> web.Response | None:
    """The JSON answer (``error_response``) for a domain exception, or None when it is not mapped or is an
    ``InternalError``.

    A ``ReefError`` gives its own ``code`` and ``retryable``. Another mapped exception, a ``ValueError`` or a
    ``NotImplementedError``, has the code ``invalid_request`` or ``not_implemented`` and is not retryable.
    """
    status = error_status(exc)
    if status is None:
        return None
    if isinstance(exc, ReefError):
        code, retryable = exc.code, exc.retryable
    elif isinstance(exc, NotImplementedError):
        code, retryable = "not_implemented", False
    else:
        code, retryable = "invalid_request", False
    return error_response(
        status, code, str(exc), retryable=retryable, details=error_details(exc), headers=retry_after_header(exc)
    )


def translate_model_error(exc: Exception) -> web.Response | None:
    """The answer of a model route (``MODEL_ROUTES``) for a domain exception, or None as ``translate_error``.

    Model clients read these bodies, so they stay as they were before the JSON error body. A refusal that names an
    ``UpstreamLimit`` answers ``{"error": {"message": ..., "code": <limit value>}}``: the status alone does not carry
    the limit, because a 403 refuses both a spending cap and a policy. ``refusal_limit`` of the evaluation endpoint
    reads that code back. A ``RequestStatusError`` answers the text ``"<code>: <message>"``. Another error answers
    its text. An upstream 4xx keeps the upstream's own message, because agents parse it to repair the next attempt.
    """
    status = error_status(exc)
    if status is None:
        return None
    headers = retry_after_header(exc)
    if isinstance(exc, UpstreamStatusError) and exc.limit is not None:
        body = {"error": {"message": str(exc), "code": exc.limit.value}}
        return web.json_response(body, status=status, headers=headers)
    text = f"{exc.code}: {exc}" if isinstance(exc, RequestStatusError) else str(exc)
    return web.Response(status=status, text=text, headers=headers)


def model_route(request: web.Request) -> bool:
    """Whether ``request`` matched one of the app's ``MODEL_ROUTES``."""
    return request.match_info.route in request.config_dict.get(MODEL_ROUTES, ())


def translate_http_error(request: web.Request, exc: web.HTTPException) -> web.Response | None:
    """The JSON answer (``error_response``) of an HTTP error with a text body, or None to raise it as it is: on a
    model route (``model_route``), for a status below 400, and for a body that is not text, such as one that already
    is JSON.

    The code is the status's code in ``HTTP_STATUS_CODES``, else ``http_error``. The message is the text of the
    error, and the answer keeps the error's ``KEPT_HTTP_HEADERS``.
    """
    if model_route(request) or exc.status < 400 or exc.content_type != "text/plain":
        return None
    headers = {name: exc.headers[name] for name in KEPT_HTTP_HEADERS if name in exc.headers}
    return error_response(
        exc.status,
        HTTP_STATUS_CODES.get(exc.status, "http_error"),
        exc.text or exc.reason,
        retryable=exc.status in RETRYABLE_HTTP_STATUSES,
        headers=headers,
    )


def raised_answer(answer: web.Response) -> web.HTTPError:
    """``answer`` as an exception with the same status, headers and body.

    The middleware raises its answer, as a route raises an HTTP error, so the middlewares outside it treat it as
    an error before response headers are sent. aiohttp does not close a started stream on a raised
    ``HTTPException``; it writes the exception as a second HTTP response, so ``translate_errors`` never raises one
    after ``RESPONSE_STARTED`` is set.
    """
    headers = {name: value for name, value in answer.headers.items() if name.lower() != "content-type"}
    error = web.HTTPError(headers=headers, text=answer.text, content_type=answer.content_type)
    error.set_status(answer.status)
    return error


async def mark_response_started(request: web.Request, response: web.StreamResponse) -> None:
    """Record on ``request`` that response headers are about to be written (``on_response_prepare``)."""
    request[RESPONSE_STARTED] = True


async def log_refusal(request: web.Request, response: web.StreamResponse) -> None:
    """Log the method, path, status and ``X-Request-ID`` of an answer that ``error_response`` made.

    The app calls it before it sends each answer (``on_response_prepare``), so the log holds the request ID of
    every refusal: a raised HTTP error, an authentication or origin refusal, and a route's own JSON error body.
    Another answer has no ``X-Request-ID`` and is not logged.
    """
    request_id = response.headers.get("X-Request-ID")
    if request_id is not None and response.status >= 400:
        logger.warning(
            "%s %r answered HTTP %d (request %s)", request.method, request.path, response.status, request_id
        )


@web.middleware
async def translate_errors(request: web.Request, handler):
    """Answer a refused request with the JSON error body, and a model route with the body that model clients read.

    A mapped domain error (``ERROR_STATUS_TABLE``) answers ``translate_error``, or ``translate_model_error`` on a
    ``MODEL_ROUTES`` route. An HTTP error that a route raised with a text body answers ``translate_http_error``,
    except on a model route. Unexpected failures give a generic JSON 500 on service routes.

    The log of a mapped error holds its text. On a model route, a 4xx that Reef itself refused logs only the type
    and the status, because its text can repeat the client's request. Once ``RESPONSE_STARTED`` is set on the
    request, the middleware logs the failure, aborts ``request.transport``, and raises a non-``HTTPException``
    instead of writing a second HTTP response: ``RuntimeError`` without the original cause for an
    ``HTTPException`` or a non-upstream domain error on a model route (so the server error log omits request text),
    and otherwise the original domain exception or ``RuntimeError`` chained from the ``HTTPException``.
    """
    try:
        return await handler(request)
    except web.HTTPException as exc:
        if request.get(RESPONSE_STARTED, False):
            logger.warning(
                "%s %r failed with HTTP %d after response headers were sent",
                request.method,
                request.path,
                exc.status,
            )
            if request.transport is not None:
                request.transport.abort()
            if model_route(request):
                raise RuntimeError(f"HTTP {exc.status} after response headers were sent") from None
            raise RuntimeError(f"HTTP {exc.status} after response headers were sent") from exc
        answer = translate_http_error(request, exc)
        if answer is None:
            raise
        raise raised_answer(answer) from exc
    except Exception as exc:
        if request.get(RESPONSE_STARTED, False):
            redact = model_route(request) and not isinstance(exc, UpstreamStatusError)
            if redact:
                # The text of these refusals can repeat the client's request, at any length.
                logger.warning(
                    "%s %r failed with %s after response headers were sent",
                    request.method,
                    request.path,
                    type(exc).__name__,
                )
            else:
                logger.warning(
                    "%s %r failed with %s after response headers were sent: %s",
                    request.method,
                    request.path,
                    type(exc).__name__,
                    exc,
                )
            if request.transport is not None:
                request.transport.abort()
            if redact:
                raise RuntimeError(f"{type(exc).__name__} after response headers were sent") from None
            raise
        translated = translate_model_error(exc) if model_route(request) else translate_error(exc)
        if translated is None:
            if model_route(request) or isinstance(exc, TimeoutError):
                raise
            translated = error_response(500, "internal_error", "Internal server error", retryable=False)
            logger.exception(
                "%s %r failed (request %s)", request.method, request.path, translated.headers["X-Request-ID"]
            )
            raise raised_answer(translated) from exc
        if model_route(request) and translated.status < 500 and not isinstance(exc, UpstreamStatusError):
            # The text of these refusals can repeat the client's request, at any length.
            logger.warning(
                "%s %r failed with %s (HTTP %d)", request.method, request.path, type(exc).__name__, translated.status
            )
        else:
            logger.warning(
                "%s %r failed with %s: %s (HTTP %d, request %s)",
                request.method,
                request.path,
                type(exc).__name__,
                exc,
                translated.status,
                translated.headers.get("X-Request-ID", "-"),
            )
        raise raised_answer(translated) from exc


__all__ = [
    "ERROR_STATUS_TABLE",
    "MODEL_ROUTES",
    "RESPONSE_STARTED",
    "error_response",
    "log_refusal",
    "mark_response_started",
    "model_route",
    "raised_answer",
    "translate_error",
    "translate_errors",
    "translate_http_error",
    "translate_model_error",
]
