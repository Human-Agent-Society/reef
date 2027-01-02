"""Served-model caching, traffic bucketing, and provider response helpers for the inference service."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web
from sqlalchemy.exc import SQLAlchemyError

from reef.core.cancellation import await_shared, run_to_end
from reef.core.chat_requests import strip_billing_header_blocks
from reef.core.errors import ServiceUnavailableError
from reef.core.http.scenarios import BUCKET_COUNT, TrafficWeights
from reef.core.serving import ServedArtifact
from reef.core.values import finite_json
from reef.core.work.inference import ACTIVE, CACHE_SECONDS
from reef.inference.types import RuntimeLoadMismatchError
from reef.protocol.base import JsonValue, ReefError
from reef.storage.coordination.served_models import ServedModels

logger = logging.getLogger(__name__)


class NotServedError(ReefError):
    """The scenario serves no model under the request's name."""


class StaleServedModelsError(ReefError):
    """The replica could not read ``served_models`` for longer than it may serve from its cache."""


@dataclass(frozen=True)
class TrafficChoice:
    """The artifact that a traffic split gives one request.

    Values: ``artifact_id`` is the artifact of ``bucket`` under ``weights``, which are a split. Purpose:
    ``RowSelection.route`` makes it, and ``CallRecords.record`` stores ``bucket`` and ``weights``.
    """

    artifact_id: str
    bucket: int
    weights: TrafficWeights


def message_text(content: object) -> str:
    """The text of a message's ``content``: a string, or the ``text`` of each of its blocks.

    Clients change other block fields between turns, for example ``cache_control``, so only the text counts.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        block["text"] for block in content if isinstance(block, Mapping) and isinstance(block.get("text"), str)
    )


def conversation_bucket(scenario: str, payload: Mapping[str, object], session_key: str | None = None) -> int | None:
    """The bucket of a provider-native request, or None when Reef cannot identify its conversation.

    With ``session_key``, the bucket is a hash of ``scenario`` and that key. Without it, the bucket is a hash of
    ``scenario``, the system text, the first message and the first user message. The later turns of a conversation
    repeat these messages.

    The result is None for a request without a message. It is also None for a request with ``previous_response_id``
    and no ``session_key``, because that request holds only its new input. The system text comes from ``system``,
    ``instructions`` or the first system or developer message. Billing-header blocks
    (``x-anthropic-billing-header:``) are ignored in list-valued ``system`` only, so changing header values keep one
    bucket while ``instructions`` stays unchanged. The messages come from ``messages`` or ``input``.
    """
    if session_key:
        head = [scenario, session_key]
    else:
        if payload.get("previous_response_id"):
            return None
        entries = payload.get("messages", payload.get("input"))
        if isinstance(entries, str):
            entries = [{"role": "user", "content": entries}]
        messages = [entry for entry in entries if isinstance(entry, Mapping)] if isinstance(entries, list) else []
        if not messages:
            return None

        def first_text(*roles: str) -> str:
            found = next((message for message in messages if message.get("role") in roles), None)
            return "" if found is None else message_text(found.get("content"))

        raw_system = payload.get("system", payload.get("instructions"))
        if "system" in payload and isinstance(raw_system, list):
            raw_system = strip_billing_header_blocks(raw_system)
        system = message_text(raw_system) or first_text("system", "developer")
        head = [scenario, system, message_text(messages[0].get("content")), first_text("user")]
    encoded = json.dumps(head, ensure_ascii=False)
    try:
        raw = encoded.encode("utf-8")
    except UnicodeEncodeError:
        raw = json.dumps(head, ensure_ascii=True).encode("ascii")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big") % BUCKET_COUNT


@dataclass(frozen=True)
class ScenarioServing:
    """What a replica read of one scenario's serving state.

    Values: ``read_at`` is a ``time.monotonic`` reading and ``sequence`` is the table's ``changed_sequence`` at the
    read. ``rows``, ``serving_config`` and ``traffic_weights`` are the scenario's values at the read. Purpose:
    ``ServedModelsCache`` makes and keeps it.
    """

    read_at: float
    sequence: int
    rows: Mapping[str, ServedArtifact]
    serving_config: Mapping[str, JsonValue]
    traffic_weights: TrafficWeights


def row_for_model(scenario: str, rows: Mapping[str, ServedArtifact], model: object) -> ServedArtifact:
    """The row that answers a request for ``model``: the row of that name, else the active row. Raise
    ``NotServedError`` when that row does not exist."""
    name = model if isinstance(model, str) and model in rows else ACTIVE
    served = rows.get(name)
    if served is None:
        raise NotServedError(f"scenario {scenario!r} serves no model {name!r}")
    return served


@dataclass
class ServedModelsCache:
    """A replica's cache of ``served_models``, by scenario.

    Values: ``table`` is the table; ``cache_seconds`` is how long a read stays fresh while the table's
    ``changed_sequence`` stays the same, so a change reaches the next request at once; ``max_cache_age_seconds`` is
    how long the replica serves from an old read while the table cannot be read; ``reads`` holds the last read of
    each scenario.

    Purpose: each request of a replica reads its ``ServedArtifact`` (``read``) and the serving config that its
    handler applies (``serving_config``) through it.
    """

    table: ServedModels
    cache_seconds: float = CACHE_SECONDS
    max_cache_age_seconds: float = 300.0
    reads: dict[str, ScenarioServing] = field(default_factory=dict)
    locks_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    scenario_locks: dict[str, threading.Lock] = field(default_factory=dict, init=False, repr=False, compare=False)

    @asynccontextmanager
    async def hold(self, scenario: str, served: ServedArtifact, *, tracked: bool) -> AsyncIterator[None]:
        """Hold the selected endpoint through the upstream call, even when another replica owns retirement."""
        if not tracked:
            yield
            return
        admission = asyncio.create_task(asyncio.to_thread(self.table.begin_request, scenario, served))

        async def release() -> None:
            # Cancellation can't stop the database thread. Wait for its commit before removing the call.
            try:
                registered = await admission
            except (SQLAlchemyError, ReefError, OSError):
                return  # The admission error is reported to the caller.
            if registered is not None:
                await asyncio.to_thread(self.table.end_request, registered)

        try:
            try:
                request_id = await await_shared(admission)
            except (SQLAlchemyError, ReefError, OSError) as exc:
                raise ServiceUnavailableError("Cannot register the inference request.") from exc
            if request_id is None:
                raise RuntimeLoadMismatchError("The selected route was withdrawn.")
            yield
        finally:
            await run_to_end(release())

    def lock_for(self, scenario: str) -> threading.Lock:
        with self.locks_lock:
            lock = self.scenario_locks.get(scenario)
            if lock is None:
                lock = threading.Lock()
                self.scenario_locks[scenario] = lock
            return lock

    def serving(self, scenario: str, *, refresh: bool = False) -> ScenarioServing:
        """The serving state of ``scenario``, from the cache while it is fresh."""
        now = time.monotonic()
        held = self.reads.get(scenario)
        if not refresh and held is not None and now - held.read_at < self.cache_seconds:
            try:
                if self.table.changed_sequence() == held.sequence:
                    return held
            except (SQLAlchemyError, ReefError, OSError) as exc:
                if now - held.read_at < self.max_cache_age_seconds:
                    logger.warning("serving %s from a cached read of served_models: %s", scenario, exc)
                    return held
                raise StaleServedModelsError(f"served_models cannot be read: {exc}") from exc
        with self.lock_for(scenario):
            now = time.monotonic()
            held = self.reads.get(scenario)
            try:
                sequence = self.table.changed_sequence()
                if (
                    held is not None
                    and not refresh
                    and now - held.read_at < self.cache_seconds
                    and sequence == held.sequence
                ):
                    return held
                rows = self.table.read_scenario(scenario)
                serving_config = self.table.read_serving_config(scenario)
                weights = TrafficWeights(self.table.read_traffic_weights(scenario))
            except (SQLAlchemyError, ReefError, OSError) as exc:
                if held is not None and now - held.read_at < self.max_cache_age_seconds:
                    logger.warning("serving %s from a cached read of served_models: %s", scenario, exc)
                    return held
                raise StaleServedModelsError(f"served_models cannot be read: {exc}") from exc
            self.reads[scenario] = ScenarioServing(now, sequence, rows, serving_config, weights)
            return self.reads[scenario]

    def scenario_rows(self, scenario: str, *, refresh: bool = False) -> Mapping[str, ServedArtifact]:
        return self.serving(scenario, refresh=refresh).rows

    def serving_config(self, scenario: str) -> Mapping[str, JsonValue]:
        """The override that ``scenario``'s routes serve with (``ServedModels.read_serving_config``)."""
        return self.serving(scenario).serving_config

    def read(self, scenario: str, model: object, *, refresh: bool = False) -> ServedArtifact:
        """The ``ServedArtifact`` that answers a request for ``model`` of ``scenario``."""
        return row_for_model(scenario, self.scenario_rows(scenario, refresh=refresh), model)

    def read_named(self, scenario: str, name: str, *, refresh: bool = False) -> ServedArtifact:
        """The ``ServedArtifact`` of the row ``name`` of ``scenario``; ``NotServedError`` when there is none."""
        served = self.scenario_rows(scenario, refresh=refresh).get(name)
        if served is None:
            raise NotServedError(f"scenario {scenario!r} serves no artifact {name!r}")
        return served


async def read_object(request: web.Request) -> dict[str, Any]:
    """The request's JSON object; 400 for a body that is not one."""
    try:
        payload = await request.json(loads=finite_json)
    except (json.JSONDecodeError, LookupError, RecursionError) as exc:
        raise ValueError("request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    return payload


def provider_response(response: Mapping[str, Any]) -> dict[str, Any]:
    """``response`` as the client gets it and the record keeps it: without a ``training`` block, which an engine
    handler may return. Serving returns no training tensors; a training component computes the ones it needs. The
    record names the artifact that answered by its ``artifact_id``."""
    return {key: value for key, value in response.items() if key != "training"}


__all__ = [
    "NotServedError",
    "ScenarioServing",
    "ServedModelsCache",
    "StaleServedModelsError",
    "TrafficChoice",
    "conversation_bucket",
    "message_text",
    "provider_response",
    "read_object",
    "row_for_model",
]
