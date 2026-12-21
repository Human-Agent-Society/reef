"""Serving work submitted and completed through Data, with local route reads.

The explicitly listed route administration methods retain the local domain store.
Serving request, completion and recovery never fall back to local writes after an
HTTP failure. The accompanying remote queue owns the HTTP client and credentials.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from reef.core.http.resources import data_path
from reef.core.serving import ServedArtifact
from reef.core.work.inference import INFERENCE_OWNER_QUEUE, ScenarioModel, ScheduledStop, ServePayload
from reef.core.work.queue import WorkItem
from reef.data.client import RemoteWorkQueue
from reef.protocol.base import JsonValue
from reef.storage.coordination.served_models import ServedModelsWriter
from reef.storage.coordination.work_queue import WorkLeaseLostError


class RemoteServedModels(ServedModelsWriter):
    """Adapt serving queue operations to one Data Service and keep the existing local route view.

    ``local`` is the deployment's existing serving store, and ``queue`` is its
    authenticated HTTP queue. Neither is closed here; Coordination owns both.
    """

    def __init__(self, local: ServedModelsWriter, queue: RemoteWorkQueue) -> None:
        self.local = local
        self.queue = queue

    def owner_claim(self, owner: WorkItem | None, worker_id: str) -> dict[str, object]:
        """Require the inference-owner credential acquired through this same HTTP client."""
        if owner is None or owner.queue != INFERENCE_OWNER_QUEUE or owner.kind != INFERENCE_OWNER_QUEUE:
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
        return None if current is None else self.queue.response_item(current)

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
        owner: WorkItem | None = None,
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
            },
        )
        return self.queue.response_item(response)

    def complete_stop(
        self,
        item: WorkItem,
        worker_id: str,
        stop: ScheduledStop,
        *,
        owner: WorkItem | None = None,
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

    def read(self, key: ScenarioModel) -> ServedArtifact | None:
        return self.local.read(key)

    def read_scenario(self, scenario: str) -> Mapping[str, ServedArtifact]:
        return self.local.read_scenario(scenario)

    def read_serving_config(self, scenario: str) -> Mapping[str, JsonValue]:
        return self.local.read_serving_config(scenario)

    def read_traffic_weights(self, scenario: str) -> Mapping[str, int]:
        return self.local.read_traffic_weights(scenario)

    def changed_sequence(self) -> int:
        return self.local.changed_sequence()

    def write(self, key: ScenarioModel, served: ServedArtifact, *, control_lease_number: int) -> None:
        self.local.write(key, served, control_lease_number=control_lease_number)

    def write_traffic_weights(self, scenario: str, weights: Mapping[str, int], *, control_lease_number: int) -> None:
        self.local.write_traffic_weights(scenario, weights, control_lease_number=control_lease_number)

    def delete(self, key: ScenarioModel, *, control_lease_number: int) -> ServedArtifact | None:
        return self.local.delete(key, control_lease_number=control_lease_number)

    def schedule_stop(self, stop: ScheduledStop, *, control_lease_number: int) -> None:
        self.local.schedule_stop(stop, control_lease_number=control_lease_number)

    def due_stops(self, now: float) -> tuple[ScheduledStop, ...]:
        return self.local.due_stops(now)

    def delete_stop(self, served: ServedArtifact, *, control_lease_number: int) -> None:
        self.local.delete_stop(served, control_lease_number=control_lease_number)

    def all_served(self) -> frozenset[ServedArtifact]:
        return self.local.all_served()
