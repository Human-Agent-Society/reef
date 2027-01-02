"""The row of ``served_models`` that answers a model request of the inference service.

A request names its row, or its model, or neither. ``RowSelection`` reads the rows of the request's scenario once and
gives the row with the scenario's serving config: the row of a named route, the choice of the scenario's traffic
split, or the row of the request's model. A retry reads the row again and keeps an artifact that the request
selected. A model without a row answers 503 while its artifact starts or after its startup failed, and 404 for an
unknown model (``StartupStatus``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from aiohttp import web
from sqlalchemy.exc import SQLAlchemyError

from reef.core.errors import MissingResourceError, ServiceUnavailableError
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE
from reef.inference.api.served_models import (
    NotServedError,
    ServedModelsCache,
    StaleServedModelsError,
    TrafficChoice,
    conversation_bucket,
    row_for_model,
)
from reef.inference.api.startup_status import StartupStatus
from reef.protocol.base import JsonValue, ReefError


class StartingScenarioListener(ABC):
    """Notified when a model request observes a scenario in ``pending`` or ``starting`` state."""

    @abstractmethod
    def scenario_starting(self, scenario: str) -> None:
        """Record demand for ``scenario`` so an embedded control process can prioritize loading it."""


@dataclass
class RowSelection:
    """The rows of ``served_models`` that answer the model requests of one inference replica.

    Values: ``cache`` reads local routes. ``status`` reads the startup status of a model without a row, which
    selects the answer of its request. ``on_starting``, when set, is notified with the scenario name whenever a
    model request observes ``pending`` or ``starting`` so an embedded control process can prioritize preloading it.

    Purpose: ``InferenceReplica.answer`` asks it for the row of each request and of each retry, and
    ``add_inference_routes`` routes the target read to ``bound_target``.
    """

    cache: ServedModelsCache
    status: StartupStatus
    on_starting: StartingScenarioListener | None = None

    def route(
        self, scenario: str, payload: Mapping[str, Any], session_key: str | None, *, refresh: bool
    ) -> tuple[ServedArtifact, TrafficChoice | None, Mapping[str, JsonValue]]:
        """The row that answers ``payload``, with the choice of the scenario's traffic split and the scenario's
        serving config from the same cached read.

        The choice is None when the scenario has no split, the request names another row, Reef cannot identify the
        conversation, or the selected artifact has no route, as while it starts. Then ``row_for_model`` gives the row. Only a split computes
        a bucket.
        """
        serving = self.cache.serving(scenario, refresh=refresh)
        weights = serving.traffic_weights
        model = payload.get("model")
        names_row = isinstance(model, str) and model != ACTIVE and model in serving.rows
        bucket = conversation_bucket(scenario, payload, session_key) if weights.is_split and not names_row else None
        if bucket is not None:
            artifact_id = weights.artifact_for(bucket)
            selected = serving.rows.get(artifact_id)
            if selected is not None:
                return selected, TrafficChoice(artifact_id, bucket, weights), serving.serving_config
            # The artifact has no route yet, or the scenario stopped serving it: the active artifact answers.
        return row_for_model(scenario, serving.rows, model), None, serving.serving_config

    async def resolve(
        self,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        name: str | None,
        refresh: bool,
        use_split: bool = False,
        session_key: str | None = None,
    ) -> tuple[ServedArtifact, TrafficChoice | None, Mapping[str, JsonValue]]:
        """The serving row for ``name``, else for ``payload``, with the traffic-split choice (when ``use_split``)
        and the scenario's serving config, read once off the event loop. A missing route answers 503 during startup
        or after failure, and 404 for an unknown model."""
        try:
            if name is not None:
                serving = await asyncio.to_thread(self.cache.serving, scenario, refresh=refresh)
                row = serving.rows.get(name)
                if row is None:
                    raise NotServedError(f"scenario {scenario!r} serves no artifact {name!r}")
                return row, None, serving.serving_config
            if use_split:
                return await asyncio.to_thread(self.route, scenario, payload, session_key, refresh=refresh)
            serving = await asyncio.to_thread(self.cache.serving, scenario, refresh=refresh)
            return row_for_model(scenario, serving.rows, payload.get("model")), None, serving.serving_config
        except NotServedError as exc:
            # A model call to a scenario that serves nothing, or to no scenario, answers 404 as it always has.
            unserved = f"scenario {scenario!r} has no inference startup request"
            status = await asyncio.to_thread(
                self.status.read, scenario, ACTIVE if name is None else name, check_scenario=False
            )
            if status["state"] == "not_serving":
                raise MissingResourceError(unserved) from exc
            # Keep the provider JSON body (and Retry-After header while starting).
            if status["state"] in ("pending", "starting"):
                if self.on_starting is not None:
                    self.on_starting.scenario_starting(scenario)
                raise web.HTTPServiceUnavailable(
                    text=json.dumps(
                        {"error": {"type": "inference_starting", "message": "The inference engine is starting."}}
                    ),
                    content_type="application/json",
                    headers={"Retry-After": "30"},
                ) from exc
            if status["state"] == "failed":
                raise web.HTTPServiceUnavailable(
                    text=json.dumps({"error": {"type": "inference_start_failed", "message": status["error"]}}),
                    content_type="application/json",
                ) from exc
            raise ServiceUnavailableError("The inference route is unavailable.") from exc
        except StaleServedModelsError as exc:
            raise ServiceUnavailableError(str(exc)) from exc

    async def row_for_retry(
        self, scenario: str, payload: Mapping[str, Any], *, kept_row: str | None, kept_artifact: str | None
    ) -> tuple[ServedArtifact, Mapping[str, JsonValue]]:
        """The row and serving config for the retry of a request to ``scenario``, read again without running the
        split.

        At most one of ``kept_row`` and ``kept_artifact`` is set. ``kept_row`` is the row that the request selected:
        the artifact of a split's choice, or a named route's row. ``kept_artifact`` is the artifact that the
        request's ``model`` named and that was selected for the first attempt. Such a request keeps its artifact:
        the retry reads the row ``kept_row``, or the row for ``payload``'s model, which must still serve
        ``kept_artifact``. When that row is gone, or serves another artifact, the retry answers 503 with
        ``Retry-After``; a new request selects again. Any other request reads the row for its model again, as
        ``resolve`` reads it without a split, so its retry can reach a new active artifact.

        The read goes through the cache, which compares the table's ``changed_sequence`` and so sees each change at
        once. A full read for each retry would hold the scenario's lock in turn: many held calls would then fill the
        threads that the other scenarios' requests need.
        """
        if kept_row is None and kept_artifact is None:
            served, _, config = await self.resolve(scenario, payload, name=None, refresh=False)
            return served, config
        gone = f"artifact {kept_row or kept_artifact!r} of scenario {scenario!r} has no route any more"
        try:
            serving = await asyncio.to_thread(self.cache.serving, scenario, refresh=False)
            if kept_row is not None:
                found = serving.rows.get(kept_row)
                if found is None:
                    raise NotServedError(f"scenario {scenario!r} serves no artifact {kept_row!r}")
                return found, serving.serving_config
            # The row of the model's name, else the active row, as at the first read.
            served = row_for_model(scenario, serving.rows, kept_artifact)
        except NotServedError as exc:
            # Keep HTTPServiceUnavailable so Retry-After is preserved.
            raise web.HTTPServiceUnavailable(text=gone, headers={"Retry-After": "1"}) from exc
        except StaleServedModelsError as exc:
            raise ServiceUnavailableError(str(exc)) from exc
        if served.artifact_id != kept_artifact:
            # The artifact lost its row: the model now reaches the active artifact, which is another one.
            raise web.HTTPServiceUnavailable(text=gone, headers={"Retry-After": "1"})
        return served, serving.serving_config

    def bound_target(self, scenario: str, name: str) -> tuple[ServedArtifact, Mapping[str, JsonValue], str]:
        """Read one exact serving row and its settings without the stale-read fallback.

        Return the row, settings and their scenario-scoped SHA-256 binding ID. Refuse missing or changing state.
        The ID identifies configuration, not a lease, credential, reservation or idempotency key.
        """
        table = self.cache.table
        try:
            sequence = table.changed_sequence()
            served = table.read_scenario(scenario).get(name)
            config = table.read_serving_config(scenario)
            after = table.changed_sequence()
        except (SQLAlchemyError, ReefError, OSError) as exc:
            raise ServiceUnavailableError("The serving state could not be read.") from exc
        if sequence != after:
            raise ServiceUnavailableError("The serving state changed during target resolution.")
        if served is None:
            raise MissingResourceError("The requested model has no serving route.")
        value = [1, scenario, name, served.to_json(), config]
        binding_id = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return served, config, binding_id


__all__ = ["RowSelection", "StartingScenarioListener"]
