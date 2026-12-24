"""The activation rule of a scenario: its own setting, else the rule of the older recipe that it mounts, else
``always``, which no recipe class gives."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.support.coordination import memory_coordination

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.registry import ScenarioRegistry
from reef.core.activation import ActivationRule
from reef.evaluation.activation import AlwaysActivate, NeverActivate, activation_reference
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
