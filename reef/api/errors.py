"""The single Reef-error-to-HTTP-status table, applied as middleware.

Every route raises domain errors and lets this middleware translate them;
routes never carry their own try/except tables. The table is ordered most
specific first because several entries are subclasses of later ones
(``ArtifactNotFoundError`` is an ``ArtifactError``, everything is a ``ReefError``).
An ``InternalError`` is not the caller's fault: the middleware does not
translate it, so the route answers HTTP 500.
"""

from __future__ import annotations

import json
import logging
import math

from aiohttp import web

from reef.api.routed_inference import InferenceRetryTimeoutError
from reef.artifact.artifact import ArtifactConflictError, ArtifactError, ArtifactNotFoundError
from reef.artifact.snapshot_chain import SnapshotNotRestorableError
from reef.control.operations.data import DataStoreUnavailableError
from reef.core.errors import (
    CommitPendingError,
    InferenceUnavailableError,
    InternalError,
    ReefError,
    ScenarioCapacityFullError,
    ScenarioDeletedError,
    ScenarioLimitReachedError,
    ScenarioNotFoundError,
    UpstreamStatusError,
)
from reef.routing.manifest import RoutingRequestError
from reef.routing.preview import PREVIEW_BODY_LIMIT_BYTES
from reef.storage.data.store import ItemConflictError, ItemNotFoundError, SetNotFoundError
from reef.storage.data.task_collections import CollectionNotFoundError
from reef.storage.data.tasks import TaskFilesNotFoundError
from reef.storage.scenario.evaluations import EvaluationStartConflictError, EvaluationStateConflictError
from reef.storage.scenario.records import RecordConflictError

logger = logging.getLogger(__name__)

#: Ordered most-specific first; the first isinstance match wins.
ERROR_STATUS_TABLE: tuple[tuple[type[Exception], type[web.HTTPError]], ...] = (
    (ArtifactNotFoundError, web.HTTPNotFound),
    (ScenarioNotFoundError, web.HTTPNotFound),
    (ItemNotFoundError, web.HTTPNotFound),
    (SetNotFoundError, web.HTTPNotFound),
    (CollectionNotFoundError, web.HTTPNotFound),
    (TaskFilesNotFoundError, web.HTTPNotFound),
    (ItemConflictError, web.HTTPConflict),
    (DataStoreUnavailableError, web.HTTPServiceUnavailable),
    (ScenarioLimitReachedError, web.HTTPConflict),
    (ScenarioDeletedError, web.HTTPConflict),
    (ScenarioCapacityFullError, web.HTTPServiceUnavailable),
    (ArtifactConflictError, web.HTTPConflict),
    (CommitPendingError, web.HTTPConflict),
    (SnapshotNotRestorableError, web.HTTPBadRequest),
    (RecordConflictError, web.HTTPConflict),
    (EvaluationStartConflictError, web.HTTPConflict),
    (EvaluationStateConflictError, web.HTTPConflict),
    (InferenceRetryTimeoutError, web.HTTPServiceUnavailable),
    (InferenceUnavailableError, web.HTTPServiceUnavailable),
    (ArtifactError, web.HTTPServiceUnavailable),
    (ReefError, web.HTTPBadRequest),
    (ValueError, web.HTTPBadRequest),
    (NotImplementedError, web.HTTPNotImplemented),
)


#: Upstream 4xx worth relaying verbatim; anything else 4xx becomes 400. The
#: statuses whose aiohttp classes require extra constructor arguments (413's
#: max_size, for one) are deliberately absent — they fall back to 400 rather
#: than crash the translation.
_UPSTREAM_CLIENT_ERRORS: dict[int, type[web.HTTPError]] = {
    400: web.HTTPBadRequest,
    401: web.HTTPUnauthorized,
    402: web.HTTPPaymentRequired,
    403: web.HTTPForbidden,
    404: web.HTTPNotFound,
    408: web.HTTPRequestTimeout,
    409: web.HTTPConflict,
    422: web.HTTPUnprocessableEntity,
    429: web.HTTPTooManyRequests,
}

#: Every status a routing check or routing preview reports. A 413 is a preview body over the router's limit.
ROUTING_ERRORS: dict[int, type[web.HTTPError]] = {
    400: web.HTTPBadRequest,
    403: web.HTTPForbidden,
    409: web.HTTPConflict,
    429: web.HTTPTooManyRequests,
    502: web.HTTPBadGateway,
    503: web.HTTPServiceUnavailable,
    504: web.HTTPGatewayTimeout,
}


def _translate_upstream(exc: UpstreamStatusError) -> web.HTTPError:
    """Relay an upstream failure without flattening it into a 500.

    A 4xx means the caller's request was rejected, so it is passed through
    with the upstream's own message — agents parse those to repair the next
    attempt — and with the upstream's ``Retry-After`` wait, in whole seconds
    rounded up, when it named one. A 5xx is the upstream's own fault, not the
    caller's, so it becomes 502 rather than blaming the request.

    A refusal that names an ``UpstreamLimit`` answers with the JSON body
    ``{"error": {"message": ..., "code": <limit value>}}``. The status alone
    does not carry the limit: a 403 refuses both a spending cap and a policy,
    and a 402 can be a wait rather than a payment. The ``code`` is the one
    that ``reef.evaluation.service.artifact_endpoint.refusal_limit`` reads
    back, so a caller learns whether the same request can pass later. A
    refusal that names no limit keeps the plain-text message it has always
    had.
    """
    if 400 <= exc.status < 500:
        error_class = _UPSTREAM_CLIENT_ERRORS.get(exc.status, web.HTTPBadRequest)
        wait = exc.retry_after_seconds
        headers = None if wait is None else {"Retry-After": str(math.ceil(wait))}
    else:
        error_class = web.HTTPBadGateway
        headers = None
    if exc.limit is None:
        return error_class(text=str(exc), headers=headers)
    body = json.dumps({"error": {"message": str(exc), "code": exc.limit.value}})
    return error_class(text=body, content_type="application/json", headers=headers)


def translate_error(exc: Exception) -> web.HTTPError | None:
    """The HTTP error for a domain exception, or None when it is not mapped or is an ``InternalError``."""
    if isinstance(exc, InternalError):
        return None
    if isinstance(exc, RoutingRequestError):
        text = f"{exc.code}: {exc}"
        if exc.status == 413:
            return web.HTTPRequestEntityTooLarge(PREVIEW_BODY_LIMIT_BYTES, text=text)
        return ROUTING_ERRORS[exc.status](text=text)
    if isinstance(exc, UpstreamStatusError):  # before the table: status is dynamic
        return _translate_upstream(exc)
    if isinstance(exc, ScenarioCapacityFullError):  # Before the table: the response tells when to retry.
        return web.HTTPServiceUnavailable(text=str(exc), headers={"Retry-After": str(exc.retry_after_seconds)})
    for error_type, http_error in ERROR_STATUS_TABLE:
        if isinstance(exc, error_type):
            return http_error(text=str(exc))
    return None


@web.middleware
async def translate_errors(request: web.Request, handler):
    """Translate domain errors into HTTP responses via ERROR_STATUS_TABLE."""
    try:
        return await handler(request)
    except InternalError:
        raise
    except tuple(error_type for error_type, _ in ERROR_STATUS_TABLE) as exc:
        translated = translate_error(exc)
        if translated is None:
            raise RuntimeError("mapped service error did not translate") from exc
        logger.warning(
            "%s %s failed with %s: %s (HTTP %d)",
            request.method,
            request.path,
            type(exc).__name__,
            exc,
            translated.status,
        )
        raise translated from exc


__all__ = [
    "ERROR_STATUS_TABLE",
    "translate_error",
    "translate_errors",
]
