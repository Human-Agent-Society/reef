"""Authenticated HTTP requests shared by Data's queue, serving and record clients."""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Mapping
from ipaddress import ip_address
from urllib.parse import urlsplit

import httpx

from reef.core.http.resources import ROOT
from reef.core.values import strict_json_object
from reef.data.wire import RevisionConflictError
from reef.protocol.base import ReefError, require_text
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError


def loopback_host(host: str) -> bool:
    """Allow plaintext credentials only for localhost and literal loopback addresses."""
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class RemoteQueueUnavailableError(ReefError, OSError):
    """The Data Service cannot answer after the bounded transport retries."""


class RemoteQueueSizeError(ReefError, ValueError):
    """An HTTP 413 rejects a queue request or response exceeding the server's size limit."""


class DataClient:
    """Send authenticated JSON requests to one Data deployment.

    The origin and optional base path contain no credentials, query or fragment. Only loopback
    hosts may use HTTP. Both ``token`` and ``deployment`` are nonempty strings. Each attempt has a
    finite positive ``timeout_seconds``. The maximum number of additional attempts, ``retries``,
    is a nonnegative integer excluding booleans. Mutations keep their idempotency key across attempts.
    The owner closes the connection pool after all adapters finish using it.
    """

    def __init__(
        self,
        url: str,
        *,
        token: str,
        deployment: str = "default",
        timeout_seconds: float = 30.0,
        retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        require_text(url, "Data Service URL")
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or any(character in url for character in ("?", "#", "\\", "%"))
            or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url)
            or parsed.netloc.endswith(":")
            or parsed.port == 0
            or "//" in parsed.path
            or any(segment in (".", "..") for segment in parsed.path.split("/"))
        ):
            raise ValueError("the Data Service URL must be an unambiguous HTTP(S) origin and literal base path")
        if parsed.scheme == "http" and not loopback_host(parsed.hostname):
            raise ValueError("the Data Service URL requires HTTPS outside loopback")
        require_text(token, "token")
        require_text(deployment, "deployment")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        self.base_url = url.rstrip("/") + ROOT
        self.retries = retries
        self.close_lock = threading.Lock()
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {token}", "X-Reef-Deployment": deployment},
            timeout=httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds)),
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        with self.close_lock:
            if not self.client.is_closed:
                self.client.close()

    def request_json(
        self,
        method: str,
        path: str,
        body: Mapping[str, object] | None = None,
        *,
        params: Mapping[str, str | int] | None = None,
        missing_ok: bool = False,
    ) -> dict[str, object] | None:
        """Send an HTTP method and a path relative to the Data API root. Return the successful JSON object.

        Use an uppercase method and a path starting with a slash. ``body`` is an optional JSON object.
        ``params`` maps query names to strings or integers. Only a 404 with error code ``not_found``
        and ``missing_ok`` set returns None. Non-GET attempts share one idempotency key.

        Retry transport errors and HTTP 429, 502, 503 and 504. Exhausted retries, invalid JSON objects
        and unrecognized failures raise ``RemoteQueueUnavailableError``. A 413 raises ``RemoteQueueSizeError``.
        The error code ``lease_lost`` raises ``WorkLeaseLostError``. A 409 raises ``ControlLeaseConflictError``
        for ``control_lease_lost``, ``RevisionConflictError`` for ``revision_conflict`` and ``WorkConflictError``
        otherwise. Other 400 and 422 errors raise ``ValueError``. Other 401 and 403 errors raise ``PermissionError``.
        """
        headers = {"Idempotency-Key": uuid.uuid4().hex} if method != "GET" else {}
        for retry in range(self.retries + 1):
            try:
                response = self.client.request(method, self.base_url + path, json=body, params=params, headers=headers)
            except httpx.TransportError as error:
                if retry == self.retries:
                    raise RemoteQueueUnavailableError("the Data Service did not answer the queue request") from error
                time.sleep(min(0.1 * 2**retry, 1.0))
                continue
            if response.status_code in (429, 502, 503, 504):
                if retry == self.retries:
                    raise RemoteQueueUnavailableError(f"the Data Service returned HTTP {response.status_code}")
                time.sleep(min(0.1 * 2**retry, 1.0))
                continue
            if response.status_code == 413:
                raise RemoteQueueSizeError("the queue request or response exceeds the server's size limit")
            try:
                value = strict_json_object(response.content)
            except ValueError as error:
                raise RemoteQueueUnavailableError("the Data Service returned an invalid JSON object") from error
            if response.is_success:
                return value
            problem = value.get("error")
            fields = problem if isinstance(problem, dict) else {}
            if response.status_code == 404 and missing_ok and fields.get("code") == "not_found":
                return None
            message = fields.get("message")
            detail = message if isinstance(message, str) else f"queue request failed with HTTP {response.status_code}"
            if fields.get("code") == "lease_lost":
                raise WorkLeaseLostError(detail)
            if response.status_code == 409 and fields.get("code") == "control_lease_lost":
                raise ControlLeaseConflictError(detail)
            if response.status_code == 409 and fields.get("code") == "revision_conflict":
                raise RevisionConflictError(detail)
            if response.status_code == 409:
                raise WorkConflictError(detail)
            if response.status_code in (400, 422):
                raise ValueError(detail)
            if response.status_code in (401, 403):
                raise PermissionError(detail)
            raise RemoteQueueUnavailableError(detail)
        raise RemoteQueueUnavailableError("the Data Service did not answer the queue request")
