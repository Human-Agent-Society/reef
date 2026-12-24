"""The ``TargetSelector`` contract: routed inference asks a selector only for automatic requests."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path

from tests.routing.routing_fakes import routing_adapter

from reef.inference.api.routed_inference import InferenceRetryPolicy, RoutedInference, RoutedRecords, RoutedScenario
from reef.inference.connections import ProviderConnections
from reef.protocol.records import AgentRecord
from reef.routing.adapter import RoutingAdapter, RoutingDecision
from reef.routing.manifest import DEFAULT_RULE, RoutingScenario
from reef.routing.selection import READINESS_TEXT, TargetSelector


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


def test_check_ready_selects_one_fixed_request_for_each_scenario(tmp_path: Path) -> None:
    routing = routing_adapter(tmp_path, "http://127.0.0.1:9")
    selector = DefaultTargetSelector()

    asyncio.run(selector.check_ready(routing))

    assert selector.requests == [
        ("coding", {"model": "auto", "messages": [{"role": "user", "content": READINESS_TEXT}]})
    ]
