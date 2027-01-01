"""SDK sessions on a Tinker-compatible service: the SDK module, the context windows of the models that a
``ServiceClient`` serves, and closing a ``ServiceClient``.

This module and the SDK classes that use it (``reef.integration.tinker.sampling.TinkerSDKSampler``,
``reef.integration.tinker.weights.TinkerSamplerWeights`` and ``reef.train.tinker_backend.client.TinkerSDKClient``) are
the only code that imports Tinker's SDK.
"""

from __future__ import annotations

import email.utils
import importlib
import logging
import math
import time
from collections.abc import Mapping
from datetime import UTC
from enum import Enum
from typing import Any

import httpx

from reef.core.errors import CONTEXT_LENGTH_EXCEEDED, UpstreamStatusError

logger = logging.getLogger(__name__)


def tinker_sdk() -> Any:
    """The installed ``tinker`` SDK module; ``RuntimeError`` naming the extra to install when it is missing."""
    try:
        return importlib.import_module("tinker")
    except ImportError as exc:
        raise RuntimeError("install Tinker support with uv pip install 'reef-infra[tinker]'") from exc


def retry_after_from_headers(headers: Mapping[str, str] | None) -> float | None:
    """The wait in seconds from an SDK error response's ``Retry-After`` header, or None."""
    if not isinstance(headers, Mapping):
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.isascii() and text.isdigit():
        seconds = float(text)
        return seconds if math.isfinite(seconds) else None
    try:
        moment = email.utils.parsedate_to_datetime(text)
        # An HTTP date is in GMT; a date that names no zone reads as one.
        epoch_seconds = (moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None
    return max(0.0, epoch_seconds - time.time())


def retryable_tinker_errors() -> tuple[type[Exception], ...]:
    """The installed SDK's ``RetryableException`` in a tuple, or an empty tuple when unavailable.

    In Tinker, ``RetryableException`` subclasses ``Exception`` rather than ``TinkerError`` and escapes a request
    future's ``.result()`` on HTTP 410 when retries are disabled.
    """
    try:
        return (importlib.import_module("tinker.lib.retryable_exception").RetryableException,)
    except ImportError:
        return ()


def upstream_error_from_tinker(exc: Exception) -> UpstreamStatusError:
    """Translate a Tinker SDK error into an ``UpstreamStatusError`` with its status and reason.

    An ``APIStatusError`` keeps its 4xx status (prefixing 400 context-window errors with
    ``CONTEXT_LENGTH_EXCEEDED``) and maps 5xx or other statuses to 502 while forwarding any valid
    ``Retry-After`` header. An ``APITimeoutError`` maps to 504, an ``APIConnectionError`` to 502, a
    ``RequestFailedError`` to 400 for category ``"user"`` and 502 otherwise, and any other ``TinkerError`` or
    SDK exception (such as ``RetryableException``) to 502.
    """
    sdk = tinker_sdk()
    message = str(exc)
    if isinstance(exc, sdk.APIStatusError):
        status_code = exc.status_code
        retry_after = retry_after_from_headers(None if exc.response is None else exc.response.headers)
        if 400 <= status_code < 500:
            if status_code == 400 and "context window" in message:
                message = f"{CONTEXT_LENGTH_EXCEEDED} {message}"
            return UpstreamStatusError(message, status=status_code, retry_after_seconds=retry_after)
        return UpstreamStatusError(message, status=502, retry_after_seconds=retry_after)
    if isinstance(exc, sdk.APITimeoutError):
        return UpstreamStatusError(message, status=504)
    if isinstance(exc, sdk.APIConnectionError):
        return UpstreamStatusError(message, status=502)
    if isinstance(exc, sdk.RequestFailedError):
        category = exc.category
        raw_category = category.value if isinstance(category, Enum) else category
        return UpstreamStatusError(message, status=400 if str(raw_category).lower() == "user" else 502)
    return UpstreamStatusError(message, status=502)


def served_context_windows(service: Any) -> dict[str, int]:
    """The context window in tokens, prompt and reply together, of each model that the SDK ``ServiceClient``
    ``service`` serves and states a window for, by model name.

    Tinker SDK failures are raised as ``UpstreamStatusError``.
    """
    sdk = tinker_sdk()
    try:
        capabilities = service.get_server_capabilities()
    except sdk.TinkerError as exc:
        raise upstream_error_from_tinker(exc) from exc
    return {
        model.model_name: int(model.max_context_length)
        for model in capabilities.supported_models
        if model.max_context_length
    }


def close_service(sdk: Any, service: Any, status: str, *, timeout_s: float | None) -> None:
    """Close the SDK ``ServiceClient`` ``service``, ending its session with ``status`` (``success`` or ``errored``).

    A Tinker-compatible service without the session-finish call, such as Spindle, answers 404 to it and ends
    the session when its heartbeats stop; closing still releases the client's connections. Any other failed or
    timed-out close is logged as a warning so it never discards the caller's result or masks the caller's error.
    """
    try:
        service.close(status).result(timeout=timeout_s)
    except sdk.NotFoundError:
        return
    except (
        sdk.TinkerError,
        TimeoutError,
        ValueError,
        OSError,
        RuntimeError,
        httpx.HTTPError,
        *retryable_tinker_errors(),
    ) as exc:
        logger.warning("could not close Tinker session with status %s: %s", status, exc)
