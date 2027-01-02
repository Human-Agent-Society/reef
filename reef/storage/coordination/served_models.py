"""Serving requests, the routes that completed requests publish, and the stops of replaced routes.

Control selects artifacts under its control lease. Inference publishes routes and finishes their work under its work lease.
The newest request of a scenario supplies its startup status and stays through queue cleanup.
Direct route writes retain their control lease checks for callers that manage routes without startup work.

The queue messages and contracts are defined in ``reef.core.work.inference``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence

from reef.core.serving import ServedArtifact
from reef.core.work.inference import ScenarioModel, ScheduledStop, ServePayload
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue, ReefError


class ControlLeaseConflictError(ReefError):
    """A control write carried a ``control_lease_number`` that is not the current one."""


class ServedModels(ABC):
    """Read published routes and register calls that use them.

    Values: the state is a partial function from ``ScenarioModel`` to ``ServedArtifact``, a function from scenario
    name to the override that its routes serve with (a JSON object, empty when the scenario sets no serving field), a
    finite set of ``ScheduledStop`` rows, and ``changed_sequence``, an integer that increases at each change of any
    of them.

    Purpose: inference replicas read the served artifact of a request's key (``read``) and the override that the
    handler applies to the request (``read_serving_config``).
    Readers find route changes by ``changed_sequence``.
    """

    @abstractmethod
    def read(self, key: ScenarioModel) -> ServedArtifact | None:
        """The served artifact of ``key``, or None when the scenario serves nothing under that name."""

    @abstractmethod
    def read_scenario(self, scenario: str) -> Mapping[str, ServedArtifact]:
        """Every row of ``scenario``, by name."""

    @abstractmethod
    def read_serving_config(self, scenario: str) -> Mapping[str, JsonValue]:
        """The override of the served component that ``scenario``'s routes serve with (RFC #1097): what the last
        published request carried, and ``{}`` before one or after a withdrawal."""

    @abstractmethod
    def read_traffic_weights(self, scenario: str) -> Mapping[str, int]:
        """The weight of each artifact in ``scenario``'s traffic split, and ``{}`` without a split."""

    @abstractmethod
    def changed_sequence(self) -> int:
        """The number of changes so far; it increases at each write, removal and stop change."""

    @abstractmethod
    def begin_request(self, scenario: str, served: ServedArtifact, *, require_artifact: bool = True) -> str | None:
        """Register before withdrawal, or return None for a stale binding. Harness-only snapshots can
        change while the same URL and model serve the evaluation (``require_artifact=False``)."""

    @abstractmethod
    def end_request(self, request_id: str) -> None:
        """Release a call after its upstream response closes. Registration never changes the route sequence."""


class ServedModelsWriter(ServedModels):
    """Writes of routes and scheduled stops, with the lease of the operation's owner.

    Direct operations ``write``, ``delete``, ``schedule_stop`` and ``delete_stop`` check ``control_lease_number``.
    A stale control number raises ``ControlLeaseConflictError`` without a change. Reads require no lease.
    """

    @abstractmethod
    def write(self, key: ScenarioModel, served: ServedArtifact, *, control_lease_number: int) -> None:
        """Make ``served`` the row of ``key``."""

    @abstractmethod
    def write_traffic_weights(self, scenario: str, weights: Mapping[str, int], *, control_lease_number: int) -> None:
        """Make ``weights`` the traffic split of ``scenario``. Empty ``weights`` remove the split.

        An artifact can have a weight before it has a route: inference then gives its requests to the active
        artifact (``RowSelection.route``). A withdrawal of the scenario also removes the split.
        """

    @abstractmethod
    def delete(self, key: ScenarioModel, *, control_lease_number: int) -> ServedArtifact | None:
        """Remove the row of ``key``; return the removed value, or None when there was none."""

    @abstractmethod
    def schedule_stop(self, stop: ScheduledStop, *, control_lease_number: int) -> None:
        """Add ``stop``; a stop of the same served artifact is replaced."""

    @abstractmethod
    def due_stops(self, now: float) -> tuple[ScheduledStop, ...]:
        """The scheduled stops with ``stop_after <= now``, oldest first."""

    @abstractmethod
    def has_requests(self, served: ServedArtifact) -> bool:
        """Whether any inference replica holds this URL and model, across scenarios and artifact aliases."""

    @abstractmethod
    def due_or_idle_stops(self, now: float) -> tuple[ScheduledStop, ...]:
        """The scheduled stops with ``stop_after <= now``, and the later ones whose endpoint has no registered call
        (``has_requests``), oldest first, in one read."""

    def is_referenced(self, served: ServedArtifact) -> bool:
        """Whether any published route uses ``served``'s engine URL and model name."""
        return any((route.url, route.model_name) == (served.url, served.model_name) for route in self.all_served())

    @abstractmethod
    def all_served(self) -> frozenset[ServedArtifact]:
        """Every served artifact that some row names."""


class ServingStatus(ABC):
    """Read the latest serving work of each scenario for an inference replica's startup status.

    A scenario has no work before its first request. Its latest request remains readable
    after completion, failure or withdrawal, until control selects newer work.
    """

    @abstractmethod
    def current_request(self, scenario: str) -> WorkItem | None:
        """The newest serving request for ``scenario``, or None before its first request.

        Its payload (``ServePayload``) is a withdrawal, or describes the scenario's desired artifacts.
        The work item supplies startup status; its result is ready only after its routes were published.
        """


class ServingRequests(ServingStatus):
    """The serving work of a deployment, accessed in SQL or through the Data Service.

    Each scenario has at most one current request. Control selects it under a control lease.
    The inference owner completes startup and stops, and recovers work after a takeover.
    """

    def current_requests(self, scenarios: Sequence[str]) -> Mapping[str, WorkItem]:
        """The ``current_request`` of each of ``scenarios`` that has one, by scenario, or an empty mapping from a store
        that cannot read them all at once or whose read of them all failed. The caller then reads the request of each
        scenario that it needs."""
        return {}

    @abstractmethod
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
        """Select ``payload`` for ``scenario`` under the control lease and return its serving work.

        An unchanged payload returns the current item, except a failed item when ``retry_failed`` is true. The
        comparison is of the JSON of the two payloads without ``redeploy``, and a payload with a ``redeploy`` number
        always makes a new item.
        A new item that retries a failed item of the same payload records the non-negative int
        ``automatic_retries`` as ``metadata[AUTOMATIC_RETRIES]`` when it is positive. Every other new item has no
        such key, so its count is 0.
        A new request fails earlier queued work with the error ``REPLACED`` and gets a new ID. Held work finishes
        without publishing, except as ``complete_request`` says for ``route_ended``.
        Each scenario's serving work has its own serial key (``serving_serial_key``). A runtime that serves more than
        one work at once locks the engines that scenarios share.
        A withdrawal (``WITHDRAWAL``) removes the routes and the serving config immediately and records a completed
        request.
        Unreferenced withdrawn routes stop after the finite, non-negative ``stop_delay_seconds``.
        """

    @abstractmethod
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
        """Publish ``models`` and ``serving_config`` for ``item.scenario`` and finish its serving work in one
        transaction.

        The item must be held by ``worker_id`` in the same attempt; otherwise raise ``WorkLeaseLostError``.
        The worker must also hold the current inference lease for the attempt in ``owner``.
        Superseded work finishes with an empty result and changes no route. Schedule its unreferenced endpoints for cleanup.
        With ``route_ended``, the activation of this work ended what a published route of the scenario names. The
        routes then name what serves, so superseded work publishes as current work does, until the newer request
        publishes. A scenario whose newest request is a withdrawal stays without routes.
        Each model name is non-empty. Schedule unreferenced replaced routes after ``stop_delay_seconds``.
        The delay must be finite and non-negative.
        The returned finished item's result maps model names to their serialized served artifacts.
        """

    @abstractmethod
    def complete_stop(
        self,
        item: WorkItem,
        worker_id: str,
        stop: ScheduledStop,
        *,
        owner: WorkItem,
        now: float | None = None,
    ) -> WorkItem:
        """Remove ``stop`` and finish its held cleanup work in one transaction.

        A later stop of the same endpoint stays when its ``stop_after`` differs.
        An expired lease or another attempt raises ``WorkLeaseLostError`` without changing anything.
        The worker must also hold the current inference lease for the attempt in ``owner``.
        """

    @abstractmethod
    def recover_completed(
        self,
        owner: WorkItem,
        worker_id: str,
        *,
        stop_delay_seconds: float,
        kept: Collection[ServedArtifact],
        now: float | None = None,
    ) -> None:
        """Queue completed current selections again after an inference owner takes over.

        ``owner`` is a held item of the inference-owner queue and kind, in the same attempt.
        ``kept`` holds the routes that stay until the queued selections replace them: before the runtime opens, the
        routes at a URL that it serves (``InferenceRuntime.handler_for``); after, the routes whose engines still serve
        them (``InferenceRuntime.adopt``). Remove current selections' other routes and schedule cleanup after the
        finite, non-negative delay.
        Failed, unfinished, and withdrawn requests keep their state.
        A later call queues a selection again only after its queued work completes, so the inference worker can call
        it before and after it opens the runtime.
        """


__all__ = [
    "ControlLeaseConflictError",
    "ServedModels",
    "ServedModelsWriter",
    "ServingRequests",
    "ServingStatus",
]
