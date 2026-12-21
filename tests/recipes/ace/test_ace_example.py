"""The ACE example: the deployment file and the recipe file of ``recipes/ace/examples``."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from tests.support.harness_jobs import configured_component, objects_of

from reef.control.recipe.config import load_recipe_config
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import build_recipe
from reef.train.harness_backend.methods.ace.algorithm import ACE, ACESettings

EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "ace" / "examples" / "serve.yaml"


def test_the_example_serves_ace_on_pi_with_no_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    # reef serve runs the example from the repository root, where its paths start.
    monkeypatch.chdir(EXAMPLE.parents[3])
    # The recipe file beside the deployment file, which a scenario mounts.
    config = load_recipe_config(EXAMPLE.with_name("recipe.yaml"))
    # The example names the harness recipe, the built-in method ace, and the none policy.
    assert config["implementation"] == "reef.plugins.recipe_host:HarnessEvolutionRecipe"
    assert config["evolution"]["method"]["module"] == "ace" and config["evolution"]["evaluation"] == {"policy": "none"}
    recipe = build_recipe(config["implementation"], {}, config=config)
    assert type(recipe) is HarnessEvolutionRecipe
    component = configured_component(recipe, harness=yaml.safe_load(EXAMPLE.read_text())["harness"])
    assert isinstance(objects_of(component).method, ACE)
    assert objects_of(component).method.settings == ACESettings(max_bullets=100, prune_margin=2)
    assert (recipe.adapter, recipe.evaluation_settings.policy, objects_of(component).scorer) == ("pi", "none", None)
    assert set(recipe.seed.files) == {"rules.md"}
