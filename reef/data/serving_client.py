"""Serving requests over HTTP. The remote queue owns the client and credentials."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from reef.core.http.data import work_item
from reef.core.http.resources import data_path
from reef.core.serving import ServedArtifact
from reef.core.work.inference import INFERENCE_OWNER_QUEUE, SERVING_KIND, SERVING_QUEUE, ScheduledStop, ServePayload
from reef.core.work.queue import WorkItem
from reef.data.client import RemoteWorkQueue
from reef.protocol.base import JsonValue
from reef.storage.coordination.served_models import ServingRequests
from reef.storage.coordination.work_queue import WorkLeaseLostError


class RemoteServingRequests(ServingRequests):
    """Send serving work through one authenticated Data queue.

    The queue holds the credentials for the claims this client completes. An HTTP failure
    propagates to the caller. The client has no local store to retry against.
    """

    def __init__(self, queue: RemoteWorkQueue) -> None:
        self.queue = queue

    def owner_claim(self, owner: WorkItem, worker_id: str) -> dict[str, object]:
        """Require the inference-owner credential acquired through this same HTTP client."""
        if owner.queue != INFERENCE_OWNER_QUEUE or owner.kind != INFERENCE_OWNER_QUEUE:
            raise WorkLeaseLostError("HTTP serving operations require the inference owner")
        _item, credential = self.queue.held_claim(owner.queue, owner.id, worker_id, owner)
        return {"owner_id": owner.id, "claim": credential}

    def current_request(self, scenario: str) -> WorkItem | None:
        response = self.queue.http.request_json(
            "POST", data_path("serving", "current-request"), {"scenario": scenario}
        )
        if response is None or "current" not in response:
            raise ValueError("serving response must contain current")
        current = response["current"]
        if current is None:
            return None
        item = work_item(current)
        if item.queue != SERVING_QUEUE or item.kind != SERVING_KIND or item.scenario != scenario:
            raise ValueError("Data returned a different serving request")
        return item

    def request(
        self,
        scenario: str,
        payload: ServePayload,
        *,
        control_lease_number: int,
        stop_delay_seconds: float = 0.0,
        retry_failed: bool = False,
        automatic_retries: int = 0,
        now: float | None = None,
    ) -> WorkItem:
        response = self.queue.http.request_json(
            "POST",
            data_path("serving", "request"),
            {
                "scenario": scenario,
                "configuration": payload.to_json(),
                "control_lease_number": control_lease_number,
                "stop_delay_seconds": stop_delay_seconds,
                "retry_failed": retry_failed,
                "automatic_retries": automatic_retries,
            },
        )
        return self.queue.response_item(response)

    def complete_request(
        self,
        item: WorkItem,
        worker_id: str,
        models: Mapping[str, ServedArtifact],
        *,
        serving_config: Mapping[str, JsonValue],
        stop_delay_seconds: float,
        owner: WorkItem,
        route_ended: bool = False,
        now: float | None = None,
    ) -> WorkItem:
        _item, credential = self.queue.held_claim(item.queue, item.id, worker_id, item)
        response = self.queue.http.request_json(
            "POST",
            data_path("serving", "publish"),
            {
                "serving_request_id": item.id,
                "claim": credential,
                "owner": self.owner_claim(owner, worker_id),
                "routes": {name: model.to_json() for name, model in models.items()},
                "configuration": dict(serving_config),
                "stop_delay_seconds": stop_delay_seconds,
                # A data service from before this field refuses it, so the data service upgrades before inference.
                **({"route_ended": True} if route_ended else {}),
            },
        )
        return self.queue.response_item(response)

    def complete_stop(
        self,
        item: WorkItem,
        worker_id: str,
        stop: ScheduledStop,
        *,
        owner: WorkItem,
        now: float | None = None,
    ) -> WorkItem:
        _item, credential = self.queue.held_claim(item.queue, item.id, worker_id, item)
        response = self.queue.http.request_json(
            "POST",
            data_path("serving", "complete-stop"),
            {
                "serving_request_id": item.id,
                "claim": credential,
                "owner": self.owner_claim(owner, worker_id),
                "stop": stop.to_json(),
            },
        )
        return self.queue.response_item(response)

    def recover_completed(
        self,
        owner: WorkItem,
        worker_id: str,
        *,
        stop_delay_seconds: float,
        kept: Collection[ServedArtifact],
        now: float | None = None,
    ) -> None:
        self.queue.http.request_json(
            "POST",
            data_path("serving", "recover"),
            {
                "owner": self.owner_claim(owner, worker_id),
                "retained_routes": [model.to_json() for model in kept],
                "stop_delay_seconds": stop_delay_seconds,
            },
        )
