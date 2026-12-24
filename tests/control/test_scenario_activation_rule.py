"""The activation rule of a scenario: its own setting, else the rule of the older recipe that it mounts, else
``always``, which no recipe class gives. The rule alone decides, whatever an artifact changes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import HarnessJobs, harness_jobs
from tests.support.harness_render import NATIVE_SEED_FILES, native_loop
from tests.support.harness_service import catalog, create_harness_scenario, harness_dispatcher, run_step

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.core.activation import ActivationRule
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.evaluation.activation import AlwaysActivate, NeverActivate, activation_reference
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

ALWAYS = {"module": "always", "config": {}}
NEVER = {"module": "never", "config": {}}
MOUNT = {"implementation": "recipe", "config": {}}


class ReviewedRecipes(RecipeLoader):
    """Loads each mounted recipe as a record-only one that activates nothing."""

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        return Recipe(activation=activation_reference({"module": "never"}))


@contextmanager
def opened(
    repository: ArtifactBackend, records: Path, recipes: RecipeLoader | None = None
) -> Iterator[ScenarioRegistry]:
    """The scenario registry of one process of a deployment that stores its artifacts in ``repository``, which keeps
    the registrations, and its records in ``records``."""
    dispatcher = assemble_dispatcher(
        repository,
        scenario_storage=SQLiteScenarioStorage(records),
        coordination=memory_coordination(),
        recipes=recipes,
    )
    try:
        yield dispatcher.lifecycle.registry
    finally:
        dispatcher.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("settings", "rule", "effective"),
    [
        (ScenarioSettings(), AlwaysActivate, ALWAYS),
        (ScenarioSettings(activation=NEVER), NeverActivate, NEVER),
        # An older recipe keeps its rule while it is mounted, and the scenario's own rule replaces it.
        (ScenarioSettings(recipe=MOUNT), NeverActivate, NEVER),
        (ScenarioSettings(recipe=MOUNT, activation=ALWAYS), AlwaysActivate, ALWAYS),
    ],
)
def test_the_rule_of_a_scenario(
    tmp_path: Path, settings: ScenarioSettings, rule: type[ActivationRule], effective: dict[str, object]
) -> None:
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with opened(repository, tmp_path / "records", ReviewedRecipes()) as registry:
        assert type(registry.activation_rule("s", settings)) is rule
        assert dict(registry.effective_activation("s", settings)) == effective
        # Stored settings count from the scenario's registration on, so it exists first.
        registry.get_or_create("s")
        registry.storage.write_settings("s", settings)
    with opened(repository, tmp_path / "records", ReviewedRecipes()) as registry:
        assert type(registry.get_or_create("s").activation_rule) is rule


@pytest.mark.unit
def test_the_default_rule_asks_no_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_: object) -> ActivationRule:
        raise AssertionError("the scenario mounts no recipe")

    monkeypatch.setattr(Recipe, "activation_rule", refused)
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with opened(repository, tmp_path / "records") as registry:
        assert type(registry.get_or_create("s").activation_rule) is AlwaysActivate


def native_dispatcher(tmp_path: Path) -> tuple[Dispatcher, HarnessJobs]:
    """A deployment of the native harness. Each job changes ``native_loop``, a part that runs code in
    the process of the harness, and keeps the change."""

    def change(workspace: Any, services: Any) -> TreePatch:
        return TreePatch(native_loop("main", f"def run_turn(ctx):\n    ctx.finish({workspace.request().text!r})\n"))

    jobs, live = harness_jobs(
        tmp_path,
        change,
        seed=HarnessTree(NATIVE_SEED_FILES),
        score=None,
        tasks=(),
        evaluation={"policy": "none"},
        adapter="native",
    )
    return harness_dispatcher(tmp_path, live, hold_local_cycles=True), jobs


def active_harness(scenario: Scenario) -> str | None:
    """The ID of the harness artifact that ``scenario`` serves."""
    return scenario.artifact_status()["harness"]["active"]


def end_evaluation(dispatcher: Dispatcher, scenario: Scenario, artifact_id: str, score: float) -> None:
    """End an automatic evaluation of ``artifact_id`` with ``score``, and make the activation that it asks for."""
    scores = RolloutScores.by_task(["task"], [RolloutScore(score)])
    request = ArtifactEvaluationRequest(artifact_id, "harness", model="m")
    evaluation_id = f"{artifact_id}-{score}"
    scenario.store.evaluations.create(
        evaluation_id=evaluation_id, owner=scenario.name, request=request, created_at=1.0
    )
    results = assemble_evaluations(dispatcher).results
    evaluation = PolicyEvaluation(PolicyHarness("native"), PolicyModel("m"), scores)
    if results.end(scenario, evaluation_id, request, evaluation):
        results.activations.activate(scenario.name, request)


@pytest.mark.integration
def test_the_rule_alone_decides_about_a_requested_change_of_the_native_loop(tmp_path: Path) -> None:
    dispatcher, jobs = native_dispatcher(tmp_path)
    try:
        scenario = create_harness_scenario(dispatcher, "agents", jobs.seed, activation=ALWAYS)

        def made(name: str) -> str:
            step = run_step(scenario, jobs, name)
            assert set(step.metrics["patch_parts"].values()) == {"native_loop"}
            return str(catalog(scenario)[0]["artifact_id"])

        first = made("first")
        assert active_harness(scenario) == first

        dispatcher.settings.set_evaluation_and_activation("agents", {"activation": NEVER})
        second = made("second")
        assert active_harness(scenario) == first
        end_evaluation(dispatcher, scenario, second, 1.0)
        assert active_harness(scenario) == first

        evaluated = {"module": "evaluated", "config": {"min_mean_score": 0.5}}
        dispatcher.settings.set_evaluation_and_activation(
            "agents", {"artifact_evaluation": {"model": "m"}, "activation": evaluated}
        )
        third = made("third")
        end_evaluation(dispatcher, scenario, third, 0.4)
        assert active_harness(scenario) == first
        end_evaluation(dispatcher, scenario, third, 0.6)
        assert active_harness(scenario) == third
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_stored_rule_that_reef_refuses_activates_nothing_until_a_person_sets_another(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    refused = {"module": "always", "config": {"review_kinds": ["skill"]}}
    dispatcher, jobs = native_dispatcher(tmp_path)
    try:
        scenario = create_harness_scenario(dispatcher, "agents", jobs.seed)
        run_step(scenario, jobs, "first")
        served = active_harness(scenario)
        # An earlier Reef took this rule.
        dispatcher.storage.write_settings("agents", ScenarioSettings(owner="agents", activation=refused))
    finally:
        dispatcher.close()

    restarted, jobs = native_dispatcher(tmp_path)

    async def requests() -> None:
        async with TestClient(TestServer(create_app(restarted))) as client:

            async def settings() -> Mapping[str, Any]:
                response = await client.get("/reef/scenarios/agents/settings")
                assert response.status == 200, await response.text()
                return await response.json()

            async def update(body: Mapping[str, Any]) -> None:
                response = await client.post("/reef/scenarios/agents/update", json=body)
                assert response.status == 200, await response.text()

            for _ in range(2):
                found = await settings()
                assert (found["activation"], found["effective_activation"]) == (refused, NEVER)
                listing = await client.get("/reef/scenarios")
                assert listing.status == 200 and "agents" in await listing.text()
            # A change of another setting keeps the stored rule, which still activates nothing.
            await update({"artifact_evaluation": None})
            found = await settings()
            assert (found["activation"], found["effective_activation"]) == (refused, NEVER)
            assert type(restarted.lifecycle.registry.require("agents").activation_rule) is NeverActivate
            # Another rule needs no restart.
            await update({"activation": ALWAYS})
            assert (await settings())["effective_activation"] == ALWAYS

    try:
        scenario = restarted.lifecycle.registry.get_or_create("agents")
        assert type(scenario.activation_rule) is NeverActivate
        run_step(scenario, jobs, "second")
        made = str(catalog(scenario)[0]["artifact_id"])
        assert made != served and active_harness(scenario) == served
        end_evaluation(restarted, scenario, made, 1.0)
        assert active_harness(scenario) == served
        asyncio.run(requests())
        run_step(scenario, jobs, "third")
        assert active_harness(scenario) == catalog(scenario)[0]["artifact_id"] != made
    finally:
        restarted.close()
    [error] = [record.getMessage() for record in caplog.records if "stored activation" in record.getMessage()]
    assert "'agents'" in error and "got review_kinds" in error and "POST /reef/scenarios/agents/update" in error


@pytest.mark.unit
def test_a_refused_rule_of_the_recipe_still_stops_the_load(tmp_path: Path) -> None:
    """Only the rule that a scenario stores for itself falls back to ``never``."""

    class RefusedRecipes(RecipeLoader):
        def load(self, recipe: Mapping[str, Any]) -> Recipe:
            reference = activation_reference({"module": "always", "config": {"review_kinds": ["skill"]}})
            return Recipe(activation=reference)

    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with (
        opened(repository, tmp_path / "records", RefusedRecipes()) as registry,
        pytest.raises(RecipeConfigError, match="takes no config, got review_kinds"),
    ):
        registry.activation_rule("s", ScenarioSettings(recipe=MOUNT))
