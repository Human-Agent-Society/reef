"""A scenario takes its activation rule when it is created, and loses its recipe in one stored change: a stop or a
refusal never leaves a scenario that activates each checkpoint by itself, or one without its samples settings."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.runtime_stubs import StubTrainingComponent, live_objects

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import RecipeLoader
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate, activation_reference
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
POLICY = "tests.support.policy_recipe:TestPolicyRecipe"
NEVER = {"module": "never", "config": {}}
ALWAYS = {"module": "always", "config": {}}
EVALUATED = {"module": "evaluated", "config": {"min_mean_score": 0.5}}
OWN_RULE = {"module": "tests.support.activation_rule_plugin:ScoredRule"}
SAMPLES = {"weights": {"accept_multi_turn_policy_samples": False}}


class ActivationRecipes(RecipeLoader):
    """Loads ``TestPolicyRecipe`` with the ``activation`` section of the mounted recipe."""

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        activation = recipe.get("activation")
        return TestPolicyRecipe(activation=None if activation is None else activation_reference(activation))


class RefusingRecipes(RecipeLoader):
    """A loader after a change of the deployment: no mounted recipe loads any more."""

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        raise ValueError("the recipe no longer loads")


Start = Callable[..., Dispatcher]


@pytest.fixture(params=["sqlite", "postgres"])
def start(request, tmp_path: Path) -> Iterator[Start]:
    """Start a dispatcher over one store: each call is a process of the deployment after a restart."""
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    postgres = request.getfixturevalue("postgres_config") if request.param == "postgres" else None

    def run(recipes: RecipeLoader | None = None) -> Dispatcher:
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
            recipes=ActivationRecipes() if recipes is None else recipes,
        ).start()

    return run


def post(dispatcher: Dispatcher, path: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """The status and the JSON answer of one request with the service token."""

    async def send() -> tuple[int, dict[str, Any]]:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            response = await client.post(path, headers=AUTH, json=body)
            return response.status, await response.json()

    return asyncio.run(send())


def update(dispatcher: Dispatcher, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    return post(dispatcher, "/reef/scenarios/math/update", body)


def mount(dispatcher: Dispatcher, activation: Mapping[str, Any] | None = NEVER) -> ScenarioSettings:
    """Create ``math`` with a recipe of the rule ``activation`` and with samples settings; its stored settings."""
    recipe = {"implementation": POLICY, **({} if activation is None else {"activation": activation})}
    dispatcher.lifecycle.create_scenario("math", recipe=recipe)
    dispatcher.settings.set_samples_config("math", SAMPLES)
    return dispatcher.storage.read_settings("math")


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
        # An existing scenario keeps its rule.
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
        ({"module": "always", "config": {"kinds": []}}, "takes only review_kinds"),
        ({"module": "always", "config": {"review_kinds": [[]]}}, "must be a list of node kind names"),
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

    body = {"name": "math", "activation": NEVER, "recipe": {"implementation": POLICY}}
    with closing(start()) as dispatcher:
        with monkeypatch.context() as patch:
            patch.setattr(dispatcher.lifecycle.registry.factory, "recover_scenario", fail)
            assert post(dispatcher, "/reef/scenarios", body)[0] == 400
        kept = dispatcher.storage.read_settings("math")
        assert kept.activation == NEVER and kept.recipe is None


@pytest.mark.parametrize(
    ("rule", "stored"),
    [
        ({"module": "never"}, NEVER),
        (EVALUATED, EVALUATED),
        (None, ALWAYS),
        ({"module": "always", "config": {"review_kinds": ["skill"]}}, None),
        ({"module": "evaluated", "config": {"min_mean_score": 1, "min_scored_share": 0.5}}, None),
    ],
)
def test_a_removal_stores_the_recipes_rule_and_clears_its_samples_settings_in_one_change(
    start: Start, monkeypatch, rule, stored
) -> None:
    expected = rule if stored is None else stored
    with closing(start()) as dispatcher:
        mount(dispatcher, rule)
        served = dispatcher.settings.scenario_settings("math")["served"]
        changes = stored_changes(dispatcher, monkeypatch)
        assert update(dispatcher, {"recipe": None}) == (200, {"scenario": "math", "recipe": None})
        # One write: a stop before it leaves the recipe, and a stop after it leaves the rule.
        assert changes == [ScenarioSettings(owner="math", activation=expected, activation_from_recipe=True)]
        assert dispatcher.settings.scenario_settings("math")["served"] == served
    with closing(start()) as restarted:
        settings = restarted.settings.scenario_settings("math")
        assert (settings["recipe"], settings["samples_config"]) == (None, {})
        assert settings["activation"] == settings["effective_activation"] == expected


def test_a_stop_after_the_stored_removal_leaves_the_rule(start: Start, monkeypatch) -> None:
    """The process stops between the stored removal and the load of the scenario."""
    first = start()
    mount(first)

    def stop(*args, **kwargs):
        # A stopped process writes nothing more, so the refusal cannot take the settings back.
        monkeypatch.setattr(first.storage, "write_settings", stop)
        raise RuntimeError("the process stops")

    monkeypatch.setattr(first.lifecycle.registry, "reload", stop)
    with pytest.raises(RuntimeError, match="the process stops"):
        first.settings.set_recipe("math", None)
    first.close()
    with closing(start()) as restarted:
        assert restarted.storage.read_settings("math") == ScenarioSettings(
            owner="math", activation=NEVER, activation_from_recipe=True
        )
        assert isinstance(restarted.lifecycle.registry.require("math").activation_rule, NeverActivate)


def test_a_removal_keeps_a_stored_rule_and_takes_the_rule_of_the_request(start: Start, monkeypatch) -> None:
    with closing(start()) as dispatcher:
        before = mount(dispatcher)
        assert update(dispatcher, {"activation": ALWAYS})[0] == 200
        assert update(dispatcher, {"recipe": None})[0] == 200
        assert dispatcher.storage.read_settings("math") == ScenarioSettings(owner="math", activation=ALWAYS)

        assert update(dispatcher, {"recipe": before.recipe})[0] == 200
        changes = stored_changes(dispatcher, monkeypatch)
        # The two settings are checked together, as in an update that removes no recipe.
        evaluation = {"harness": {"name": "terminus-2"}}
        status, answer = update(dispatcher, {"recipe": None, "activation": EVALUATED})
        assert status == 400 and "set artifact_evaluation" in str(answer) and changes == []
        monkeypatch.setattr(
            "reef.control.evaluations.artifact_evaluations.EvaluationAdmission.checked", lambda *arguments: None
        )
        status, answer = update(
            dispatcher, {"recipe": None, "activation": EVALUATED, "artifact_evaluation": evaluation}
        )
        assert status == 200, answer
        assert (answer["recipe"], answer["activation"]) == (None, EVALUATED)
        assert answer["artifact_evaluation"]["harness"] == evaluation["harness"]
        assert len(changes) == 1 and changes[0].activation == EVALUATED and changes[0].recipe is None
        assert isinstance(dispatcher.lifecycle.registry.require("math").activation_rule, EvaluatedActivation)


def test_a_rule_that_a_scenario_cannot_store_refuses_the_removal(start: Start, monkeypatch) -> None:
    with closing(start()) as dispatcher:
        before = mount(dispatcher, OWN_RULE)
        loaded = dispatcher.lifecycle.registry.require("math")
        changes = stored_changes(dispatcher, monkeypatch)
        status, answer = update(dispatcher, {"recipe": None})
        assert status == 400
        assert "tests.support.activation_rule_plugin:ScoredRule" in str(answer) and "send activation" in str(answer)
        assert changes == [] and dispatcher.lifecycle.registry.require("math") is loaded
        # A repeated creation with a null recipe removes it too, with the same rule.
        status, answer = post(dispatcher, "/reef/scenarios", {"name": "math", "recipe": None})
        assert status == 400 and "send activation" in str(answer) and changes == []
    with closing(start()) as restarted:
        assert restarted.storage.read_settings("math") == before
        status, answer = update(restarted, {"recipe": None, "activation": {"module": "never"}})
        assert (status, answer) == (200, {"scenario": "math", "recipe": None, "activation": NEVER})
        assert restarted.storage.read_settings("math") == ScenarioSettings(owner="math", activation=NEVER)


def test_a_removal_whose_load_fails_leaves_everything_as_before(start: Start, monkeypatch) -> None:
    with closing(start()) as dispatcher:
        before = mount(dispatcher)

        def fail(instance) -> None:
            raise RuntimeError("reload hook failed")

        with monkeypatch.context() as patch:
            patch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_reloaded", fail)
            with pytest.raises(RuntimeError, match="reload hook failed"):
                dispatcher.settings.set_recipe("math", None)
        assert dispatcher.storage.read_settings("math") == before
        assert dispatcher.lifecycle.registry.require("math").recipe_setting == before.recipe


def test_a_recipe_that_no_longer_loads_needs_the_rule_of_the_request(start: Start) -> None:
    with closing(start()) as dispatcher:
        before = mount(dispatcher)
    with closing(start(RefusingRecipes())) as dispatcher:
        status, answer = update(dispatcher, {"recipe": None})
        assert status == 400 and "no longer loads" in str(answer) and "send activation" in str(answer)
        assert dispatcher.storage.read_settings("math") == before
        assert update(dispatcher, {"recipe": None, "activation": NEVER})[0] == 200
        assert dispatcher.storage.read_settings("math") == ScenarioSettings(owner="math", activation=NEVER)
        assert dispatcher.lifecycle.registry.require("math").recipe_setting is None


def test_a_removal_without_a_mounted_recipe_changes_nothing(start: Start, monkeypatch) -> None:
    with closing(start()) as dispatcher:
        dispatcher.lifecycle.create_scenario("math")
        loaded = dispatcher.lifecycle.registry.require("math")
        changes = stored_changes(dispatcher, monkeypatch)
        assert update(dispatcher, {"recipe": None}) == (200, {"scenario": "math", "recipe": None})
        assert changes == [] and dispatcher.lifecycle.registry.require("math") is loaded
        assert isinstance(loaded.activation_rule, AlwaysActivate)
        # The other settings of the request apply as before.
        status, answer = update(dispatcher, {"recipe": None, "activation": NEVER})
        assert (status, answer) == (200, {"scenario": "math", "recipe": None, "activation": NEVER})
        assert post(dispatcher, "/reef/scenarios/other/update", {"recipe": None})[0] == 404


def test_a_later_recipe_replaces_the_rule_of_the_removed_one_and_not_the_rule_of_a_client(start: Start) -> None:
    with closing(start()) as dispatcher:
        mount(dispatcher, None)
        assert update(dispatcher, {"recipe": None})[0] == 200
        # Another setting leaves the kept rule what it is.
        assert update(dispatcher, {"artifact_evaluation": None})[0] == 200
    recipe = {"implementation": POLICY, "activation": {"module": "never"}}
    with closing(start()) as restarted:
        assert restarted.settings.scenario_settings("math")["effective_activation"] == ALWAYS
        assert update(restarted, {"recipe": recipe})[0] == 200
        settings = restarted.settings.scenario_settings("math")
        assert (settings["activation"], settings["effective_activation"]) == (None, NEVER)
        # A client that gives the kept rule makes it the scenario's own.
        assert update(restarted, {"recipe": None})[0] == 200
        assert update(restarted, {"activation": NEVER})[0] == 200
        assert update(restarted, {"recipe": {"implementation": POLICY}})[0] == 200
        assert restarted.settings.scenario_settings("math")["effective_activation"] == NEVER
