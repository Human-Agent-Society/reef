"""The ``TargetSelector`` contract: routed inference asks a selector only for automatic requests."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from reef.inference.api.routed_inference import InferenceRetryPolicy, RoutedInference, RoutedRecords, RoutedScenario
from reef.inference.connections import ProviderConnections
from reef.protocol.records import AgentRecord
from reef.routing.adapter import RoutingAdapter, RoutingDecision, RoutingRequestError
from reef.routing.manifest import DEFAULT_RULE, RoutingScenario
from reef.routing.preview import PreviewSettings, RoutingPreviewClient
from reef.routing.selection import READINESS_TEXT, TargetSelector
from tests.routing.routing_fakes import routing_adapter
from tests.support.polling import WAIT_SECONDS


class DefaultTargetSelector(TargetSelector):
    """Picks each Scenario's default target, and keeps the requests it was asked about."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, Mapping[str, object]]] = []

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def select(
        self, routing: RoutingAdapter, scenario: RoutingScenario, payload: Mapping[str, object]
    ) -> RoutingDecision:
        self.requests.append((scenario.name, payload))
        return RoutingDecision(
            routing.snapshot.targets[scenario.default_target],
            routing.snapshot.version,
            scenario.name,
            routing.snapshot.automatic_model,
            "default",
            DEFAULT_RULE,
            routing.router_config_hash,
        )


class NoRecords(RoutedRecords):
    """Records that selection never reads."""

    def open_scenario(self, name: str, model: str, *, create: bool) -> RoutedScenario:
        raise NotImplementedError

    def has_scenario(self, name: str) -> bool:
        raise NotImplementedError

    def accept_record(self, item: AgentRecord) -> AgentRecord:
        raise NotImplementedError


def test_routed_inference_asks_the_selector_only_for_automatic_requests(tmp_path: Path) -> None:
    routing = routing_adapter(tmp_path, "http://127.0.0.1:9")
    scenario = routing.snapshot.scenarios["coding"]
    selector = DefaultTargetSelector()
    routed = RoutedInference(NoRecords(), selector, InferenceRetryPolicy(), None, ProviderConnections())

    automatic = asyncio.run(routed.select_route(routing, scenario, {"model": "auto", "messages": []}))
    pinned = asyncio.run(routed.select_route(routing, scenario, {"model": "teacher", "messages": []}))

    assert (automatic.target.target_id, automatic.reason) == ("student", "default")
    assert (pinned.target.target_id, pinned.reason) == ("teacher", "explicit_pin")
    assert [name for name, _ in selector.requests] == ["coding"]


def routing_with_scenarios(tmp_path: Path, count: int) -> RoutingAdapter:
    routing = routing_adapter(tmp_path, "http://127.0.0.1:9")
    base = routing.snapshot.scenarios["coding"]
    scenarios = {f"task-{i}": replace(base, name=f"task-{i}") for i in range(count)}
    return replace(routing, snapshot=replace(routing.snapshot, scenarios=scenarios))


@pytest.mark.parametrize("capacity", [None, 1, 2, 3, 7, 8, 9, 32])
def test_readiness_checks_every_scenario_once_within_capacity(tmp_path: Path, capacity: int | None) -> None:
    routing = routing_with_scenarios(tmp_path, 11)
    active = peak = 0

    class CountingSelector(DefaultTargetSelector):
        def readiness_concurrency(self) -> int:
            if capacity is None:
                return super().readiness_concurrency()
            settings = PreviewSettings("http://127.0.0.1:9", "t", max_concurrency=capacity)
            return RoutingPreviewClient(settings).readiness_concurrency()

        async def select(self, routing, scenario, payload):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)  # Let every other runnable selection enter.
            active -= 1
            return await super().select(routing, scenario, payload)

    selector = CountingSelector()
    asyncio.run(selector.check_ready(routing))
    assert peak == min(capacity or 1, 8)
    assert sorted(name for name, _ in selector.requests) == sorted(routing.snapshot.scenarios)
    assert all(
        body == {"model": "auto", "messages": [{"role": "user", "content": READINESS_TEXT}]}
        for _, body in selector.requests
    )


def test_readiness_propagates_the_failure_after_cancelling_the_other_selection(tmp_path: Path) -> None:
    routing = routing_with_scenarios(tmp_path, 2)
    started = asyncio.Event()
    cancelled = asyncio.Event()
    failure = RoutingRequestError("bad scenario", code="target_unavailable", status=503)

    class FailingSelector(DefaultTargetSelector):
        def readiness_concurrency(self) -> int:
            return 2

        async def select(self, routing, scenario, payload):
            if scenario.name == "task-1":
                await started.wait()
                raise failure
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    async def check() -> None:
        async with asyncio.timeout(WAIT_SECONDS):
            with pytest.raises(RoutingRequestError) as caught:
                await FailingSelector().check_ready(routing)
            assert caught.value is failure
            assert cancelled.is_set()

    asyncio.run(check())
