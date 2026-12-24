"""Explicit queue HTTP configuration for split service processes.

The Data process serves its local queue. Other split services may replace their
queue with an HTTP client while retaining the local stores used by domain transactions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from urllib.parse import urlsplit

from reef.data.client import RemoteWorkQueue
from reef.data.serving_client import RemoteServingRequests
from reef.execution.workers import SERVICE_NAMES
from reef.storage.coordination.store import Coordination, CoordinationResource


def queue_header_value(value: object, setting: str) -> str:
    """Require nonempty visible ASCII for a queue credential or deployment header."""
    if not isinstance(value, str) or not value or any(not 33 <= ord(character) <= 126 for character in value):
        raise ValueError(f"{setting} must contain only nonempty visible ASCII without whitespace")
    return value


class QueueTransportResources(CoordinationResource):
    """Own one remote queue client and the local coordination database it accompanies.

    ``queue`` handles ordinary work operations; ``database`` still owns domain
    transactions and the queue's local lock operation. ``Coordination.close``
    closes both once, including when closing the HTTP client fails.
    """

    def __init__(self, database: CoordinationResource, queue: RemoteWorkQueue) -> None:
        self.database = database
        self.queue = queue
        self.closed = False

    def close(self) -> None:
        """Close the client and database; repeated calls have no effect."""
        if self.closed:
            return
        self.closed = True
        try:
            self.queue.close()
        finally:
            self.database.close()


def configure_queue_transport(
    coordination: Coordination, environ: Mapping[str, str], *, components: frozenset[str]
) -> None:
    """Install an explicitly configured remote queue before a split service builds workers.

    Without queue environment variables, leave ``coordination`` unchanged.
    A client requires URL, deployment and its role's token. Monoliths reject this
    configuration; Data permits only its separate server token configuration.
    Errors never fall back to local queue operations.
    """
    names = ("REEF_QUEUE_URL", "REEF_QUEUE_DEPLOYMENT", "REEF_QUEUE_TOKEN", "REEF_QUEUE_TOKENS")
    if not any(name in environ for name in names):
        return
    if len(components) != 1 or not components <= frozenset(SERVICE_NAMES):
        raise ValueError("queue HTTP configuration requires one split service")
    if components == frozenset({"data"}):
        if "REEF_QUEUE_URL" in environ or "REEF_QUEUE_TOKEN" in environ:
            raise ValueError("the data service uses REEF_QUEUE_TOKENS, not queue client configuration")
        return
    if "REEF_QUEUE_TOKENS" in environ:
        raise ValueError("REEF_QUEUE_TOKENS is only valid for the split data service")
    values: dict[str, str] = {}
    for name in names[:3]:
        values[name] = queue_header_value(environ.get(name), name)
    url = urlsplit(values["REEF_QUEUE_URL"])
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("REEF_QUEUE_URL must be an HTTP(S) URL without credentials, query or fragment")
    # Accessing port also rejects malformed ports before constructing a client.
    try:
        if url.port == 0:
            raise ValueError("port zero cannot identify a queue server")
    except ValueError as error:
        raise ValueError("REEF_QUEUE_URL has an invalid port") from error
    local_queue = coordination.work_queue
    queue = RemoteWorkQueue(
        values["REEF_QUEUE_URL"],
        token=values["REEF_QUEUE_TOKEN"],
        deployment=values["REEF_QUEUE_DEPLOYMENT"],
        lease_seconds=local_queue.lease_seconds,
        max_attempts=local_queue.max_attempts,
        default_attempts=local_queue.default_attempts,
        lock_queue=local_queue,
    )
    coordination.database = QueueTransportResources(coordination.database, queue)
    coordination.work_queue = queue
    coordination.serving_requests = RemoteServingRequests(queue)


def data_queue_settings(
    environ: Mapping[str, str], *, public_tokens: Sequence[str]
) -> tuple[str, dict[str, str]] | None:
    """Read the split Data queue deployment and distinct role credentials.

    With no queue variables return None. Otherwise require a deployment and a
    nonempty JSON object mapping service roles (``SERVICE_NAMES``) to distinct nonempty tokens.
    An unknown role raises ``ValueError``, so a typo stops the start.
    Duplicate role keys, public credentials and client configuration are invalid.
    Secrets never appear in configuration errors.
    """
    if "REEF_QUEUE_URL" in environ or "REEF_QUEUE_TOKEN" in environ:
        raise ValueError("the data service uses REEF_QUEUE_TOKENS, not queue client configuration")
    if "REEF_QUEUE_TOKENS" not in environ and "REEF_QUEUE_DEPLOYMENT" not in environ:
        return None
    deployment = queue_header_value(environ.get("REEF_QUEUE_DEPLOYMENT"), "REEF_QUEUE_DEPLOYMENT")

    def _token_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for role, token in pairs:
            if role in result:
                raise ValueError("REEF_QUEUE_TOKENS contains a duplicate role")
            result[role] = token
        return result

    try:
        decoded = json.loads(environ.get("REEF_QUEUE_TOKENS", ""), object_pairs_hook=_token_object)
    except json.JSONDecodeError:
        raise ValueError("REEF_QUEUE_TOKENS must be a JSON object of service roles and tokens") from None
    if not isinstance(decoded, dict) or not decoded:
        raise ValueError("REEF_QUEUE_TOKENS must be a nonempty JSON object")
    tokens: dict[str, str] = {}
    for role, token in decoded.items():
        if role not in SERVICE_NAMES:
            raise ValueError(
                f"REEF_QUEUE_TOKENS contains an unknown service role; the roles are {', '.join(SERVICE_NAMES)}"
            )
        token = queue_header_value(token, "REEF_QUEUE_TOKENS values")
        if token in public_tokens or token in tokens.values():
            raise ValueError("queue role tokens must be distinct from each other and public service credentials")
        tokens[role] = token
    return deployment, tokens
