"""The selection of the target of an automatic routed request, behind one interface.

A routed request asks for its Scenario's automatic model or names one of the Scenario's targets.
``RoutingAdapter.explicit_decision`` resolves a named target without a selector. A ``TargetSelector``
picks the target of an automatic request. ``reef.routing.preview.RoutingPreviewClient``, which asks the
Semantic Router, is the one implementation.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Mapping

from reef.routing.adapter import RoutingAdapter, RoutingDecision, RoutingRequestError
from reef.routing.manifest import RoutingScenario

#: The message of a readiness selection. Any selection valid for the Scenario passes, whichever rule it names.
READINESS_TEXT = "Reef routing readiness check."


class TargetSelector(ABC):
    """Picks the target of each automatic request of the Scenarios of a routing snapshot.

    State: a selector is stopped until ``start`` and after ``close``. ``start`` refuses a started selector
    with ``RuntimeError``. ``close`` stops a started selector and does nothing to a stopped one, so a later
    ``start`` is allowed. ``select`` and ``check_ready`` raise ``RuntimeError`` on a stopped selector.

    Operations:

    - ``select(routing, scenario, payload)`` takes an automatic request: ``payload["model"]`` is
      ``routing.snapshot.automatic_model``, and ``scenario`` is a Scenario of ``routing.snapshot``. A call
      outside this domain raises ``ValueError``. Otherwise it returns a ``RoutingDecision`` for
      ``scenario.name`` whose reason is ``default`` or ``rule`` and whose target is one of
      ``scenario.target_ids``, or it raises ``RoutingRequestError``. That error's ``status`` and ``code``
      are what the client gets. A cancelled ``select`` raises ``CancelledError`` and leaves no background
      work.
    - ``check_ready(routing)`` selects one fixed request (``READINESS_TEXT``) for each Scenario of
      ``routing.snapshot``, at most ``readiness_concurrency()`` at once, and raises a ``RoutingRequestError``
      of a failed selection.
    - ``readiness_concurrency()`` is an int of at least 1: how many readiness selections may run at once
      without exceeding what the selector accepts. It is 1 unless a subclass knows a larger capacity.

    Purpose: ``RoutedInference`` asks a selector for the target of each automatic request. The Reef app
    and the replica router run ``check_ready`` before they serve under a routing snapshot. One service
    owns one selector, and its requests share it.
    """

    @abstractmethod
    async def start(self) -> None:
        """Start the selector: open what ``select`` needs."""

    @abstractmethod
    async def close(self) -> None:
        """Stop the selector and release what ``start`` opened."""

    @abstractmethod
    async def select(
        self, routing: RoutingAdapter, scenario: RoutingScenario, payload: Mapping[str, object]
    ) -> RoutingDecision:
        """The decision for the automatic request ``payload`` of ``scenario`` under ``routing``.

        Raises:
            RoutingRequestError: The selector cannot make a decision for the request.
            ValueError: The call is outside the domain of ``select``.
            RuntimeError: The selector is not started.
        """

    def readiness_concurrency(self) -> int:
        """How many readiness selections ``check_ready`` runs at once."""
        return 1

    async def check_ready(self, routing: RoutingAdapter) -> None:
        """Select one fixed request for each Scenario; any decision valid for that Scenario passes.

        Raises:
            RoutingRequestError: The selection of a Scenario failed.
        """
        payload = {
            "model": routing.snapshot.automatic_model,
            "messages": [{"role": "user", "content": READINESS_TEXT}],
        }
        semaphore = asyncio.Semaphore(self.readiness_concurrency())

        async def check_one(scenario: RoutingScenario) -> None:
            async with semaphore:
                await self.select(routing, scenario, payload)

        try:
            async with asyncio.TaskGroup() as group:
                for scenario in routing.snapshot.scenarios.values():
                    group.create_task(check_one(scenario))
        except ExceptionGroup as exc_group:
            for sub_exc in exc_group.exceptions:
                if isinstance(sub_exc, RoutingRequestError):
                    raise sub_exc from None
            raise exc_group.exceptions[0] from None


__all__ = ["READINESS_TEXT", "TargetSelector"]
