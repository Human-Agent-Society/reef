"""The activation rule of a scenario: its own setting, else the rule of the older recipe that it mounts, else
``always``, which no recipe class gives."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import HarnessJobs, harness_jobs
from tests.support.harness_render import NATIVE_SEED_FILES, native_loop
from tests.support.harness_service import catalog, create_harness_scenario, harness_dispatcher, run_step

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.registry import ScenarioRegistry
from reef.core.activation import ActivationRule
from reef.core.plugins import PluginConfigError
from reef.evaluation.activation import AlwaysActivate, NeverActivate, activation_reference
from reef.harness.tree.tree import HarnessTree, TreePatch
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
    """A deployment of the native harness, whose adapter has ``review: true`` on the part ``native_loop``. The jobs
    write the files of the request's text, and keep every change."""
    changes = {
        "loop": native_loop("main", "def run_turn(ctx):\n    ctx.finish('done')\n"),
        "skill": {"skills/notes/SKILL.md": "# notes\n"},
    }
    jobs, live = harness_jobs(
        tmp_path,
        lambda workspace, services: TreePatch(changes[workspace.request().text.removeprefix("step ")]),
        seed=HarnessTree(NATIVE_SEED_FILES),
        score=None,
        tasks=(),
        evaluation={"policy": "none"},
        adapter="native",
    )
    return harness_dispatcher(tmp_path, live, hold_local_cycles=True), jobs


@pytest.mark.integration
@pytest.mark.parametrize("activation", [None, ALWAYS, {"module": "always", "config": {"review_kinds": ["rules"]}}])
def test_a_requested_change_of_a_reviewed_part_waits_for_a_person(
    tmp_path: Path, activation: dict[str, object] | None
) -> None:
    dispatcher, jobs = native_dispatcher(tmp_path)
    try:
        scenario = create_harness_scenario(dispatcher, "agents", jobs.seed, activation=activation)
        run_step(scenario, jobs, "skill")
        skill = catalog(scenario)[0]
        assert skill["active"], "a part without review serves at once"
        run_step(scenario, jobs, "loop")
        loop, served = catalog(scenario)[:2]
        assert not loop["active"] and served["active"] and served["artifact_id"] == skill["artifact_id"]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_settings_name_the_reviewed_parts_and_refuse_an_unknown_one(tmp_path: Path) -> None:
    unknown = {"module": "always", "config": {"review_kinds": ["plugin"]}}
    dispatcher, jobs = native_dispatcher(tmp_path)
    try:
        create_harness_scenario(dispatcher, "agents", jobs.seed)

        def effective(activation: object) -> object:
            dispatcher.settings.set_evaluation_and_activation(
                "agents", artifact_evaluation=None, activation=activation
            )
            return dispatcher.settings.scenario_settings("agents")["effective_activation"]

        assert effective(None) == {"module": "always", "config": {"review_kinds": ["native_loop"]}}
        assert effective(NEVER) == NEVER
        rules = {"module": "always", "config": {"review_kinds": ["rules"]}}
        assert effective(rules) == {"module": "always", "config": {"review_kinds": ["native_loop", "rules"]}}
        message = "review_kinds names plugin, not a part of the native tree: .*native_loop"
        with pytest.raises(PluginConfigError, match=message):
            effective(unknown)
        with pytest.raises(PluginConfigError, match=message):
            dispatcher.settings.creation_activation("other", unknown, None)
        assert dispatcher.settings.scenario_settings("agents")["activation"] == rules
        # An earlier Reef stored such a name.
        registry = dispatcher.lifecycle.registry
        registry.storage.write_settings("agents", ScenarioSettings(activation=unknown))
    finally:
        dispatcher.close()
    restarted, _ = native_dispatcher(tmp_path)
    try:
        rule = restarted.lifecycle.registry.get_or_create("agents").activation_rule
        assert isinstance(rule, AlwaysActivate) and rule.review_kinds == {"native_loop", "plugin"}
        # Another setting goes on with the stored name.
        restarted.settings.set_evaluation_and_activation("agents", artifact_evaluation=None, activation=unknown)
    finally:
        restarted.close()
