"""A new scenario takes its activation rule with its first stored settings, and a refused rule creates nothing."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubTrainingComponent, live_objects

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.evaluation.activation import NeverActivate
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

TOKEN = "service-token"

AUTH = {"Authorization": f"Bearer {TOKEN}"}

NEVER = {"module": "never", "config": {}}

ALWAYS = {"module": "always", "config": {}}

EVALUATED = {"module": "evaluated", "config": {"min_mean_score": 0.5}}

OWN_RULE = {"module": "tests.support.activation_rule_plugin:ScoredRule"}


Start = Callable[..., Dispatcher]


@pytest.fixture(params=["sqlite", "postgres"])
def start(request, tmp_path: Path) -> Iterator[Start]:
    """Start a dispatcher over one store: each call is a process of the deployment after a restart."""
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    postgres = request.getfixturevalue("postgres_config") if request.param == "postgres" else None

    def run() -> Dispatcher:
        if postgres is None:
            storage = SQLiteScenarioStorage(tmp_path / "records")
        else:
            storage = PostgresScenarioStorage(postgres[0], tmp_path / "records", schema=postgres[1])
        return assemble_dispatcher(
            repository,
            live=live_objects(StubTrainingComponent(tmp_path / "checkpoints")),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=storage,
            coordination=memory_coordination(),
        ).start()

    return run


def post(dispatcher: Dispatcher, path: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """The status and the JSON answer of one request with the service token."""

    async def send() -> tuple[int, dict[str, Any]]:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            response = await client.post(path, headers=AUTH, json=body)
            return response.status, await response.json()

    return asyncio.run(send())


def stored_changes(dispatcher: Dispatcher, monkeypatch: pytest.MonkeyPatch) -> list[ScenarioSettings]:
    """The list that gets each settings value that the store takes from now on: after a stop, one of them is left."""
    write, changes = dispatcher.storage.write_settings, []

    def record(scenario: str, settings: ScenarioSettings) -> None:
        write(scenario, settings)
        changes.append(settings)

    monkeypatch.setattr(dispatcher.storage, "write_settings", record)
    return changes


def test_a_new_scenario_has_its_activation_rule_from_the_first_write(start: Start, monkeypatch) -> None:
    with closing(start()) as dispatcher:
        changes = stored_changes(dispatcher, monkeypatch)
        body = {"name": "math", "activation": {"module": "never"}}
        status, answer = post(dispatcher, "/reef/scenarios", body)
        assert status == 201, answer
        # A creation stores the settings before it registers the scenario, so no reader sees it without the rule.
        assert changes and all(settings.activation == NEVER for settings in changes)
        assert isinstance(dispatcher.lifecycle.registry.require("math").activation_rule, NeverActivate)
        # An existing scenario ignores the field, also a rule that a new scenario could not have.
        assert post(dispatcher, "/reef/scenarios", {"name": "math", "activation": EVALUATED})[0] == 200
        status, _ = post(dispatcher, "/reef/scenarios", {"name": "math", "activation": ALWAYS})
        assert status == 200 and dispatcher.storage.read_settings("math").activation == NEVER
    with closing(start()) as restarted:
        assert restarted.settings.scenario_settings("math")["activation"] == NEVER
        assert isinstance(restarted.lifecycle.registry.require("math").activation_rule, NeverActivate)


@pytest.mark.parametrize(
    ("activation", "message"),
    [
        ({"module": "sometimes"}, "one of always, never, evaluated"),
        ({"module": []}, "one of always, never, evaluated"),
        (OWN_RULE, "one of always, never, evaluated"),
        ("never", "must be an object"),
        ({"module": "always", "config": {"kinds": []}}, "takes no config, got kinds"),
        ({"module": "always", "config": {"review_kinds": ["skill"]}}, "takes no config, got review_kinds"),
        (EVALUATED, "set artifact_evaluation"),
    ],
)
def test_a_refused_rule_creates_nothing(start: Start, monkeypatch, activation, message) -> None:
    with closing(start()) as dispatcher:
        changes = stored_changes(dispatcher, monkeypatch)
        status, answer = post(dispatcher, "/reef/scenarios", {"name": "math", "activation": activation})
        assert status == 400 and message in str(answer)
        assert not dispatcher.scenarios.has("math") and changes == []


def test_a_creation_whose_first_load_fails_keeps_the_rule(start: Start, monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise ValueError("the store does not open")

    body = {"name": "math", "activation": NEVER}
    with closing(start()) as dispatcher:
        with monkeypatch.context() as patch:
            patch.setattr(dispatcher.lifecycle.registry.factory, "recover_scenario", fail)
            assert post(dispatcher, "/reef/scenarios", body)[0] == 400
        assert dispatcher.storage.read_settings("math").activation == NEVER


@pytest.mark.parametrize("key", ["recipe", "samples_config", "training_mode"])
def test_a_scenario_has_no_recipe_no_samples_config_and_no_training_mode(start: Start, monkeypatch, key) -> None:
    with closing(start()) as dispatcher:
        changes = stored_changes(dispatcher, monkeypatch)
        # The keys are unknown, whatever their value is.
        for value in (None, {}):
            status, answer = post(dispatcher, "/reef/scenarios", {"name": "math", key: value})
            assert status == 400 and key in str(answer)
        assert not dispatcher.scenarios.has("math") and changes == []

        status, created = post(dispatcher, "/reef/scenarios", {"name": "math"})
        assert status == 201 and key not in created
        before = dispatcher.storage.read_settings("math")
        changes.clear()
        for value in (None, {}):
            assert post(dispatcher, "/reef/scenarios/math/update", {key: value})[0] == 400
        assert dispatcher.storage.read_settings("math") == before and changes == []
        assert key not in dispatcher.settings.scenario_settings("math")
        assert key not in dispatcher.training_status.build()["scenarios"]["math"]
