"""The tools of ``reef.testing`` for a deployment's tests: a recipe file."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from reef.config.parsing import service_config_from_mapping
from reef.control.recipe.base import WeightTrainingRecipe
from reef.deploy.orchestrator import resolve_deployment_config
from reef.evaluation.activation import NeverActivate
from reef.testing.recipes import mounted_recipe
from reef.train.jobs.sft import SFTJobData

DEPLOYMENTS = Path(__file__).resolve().parents[2] / "contributing" / "data" / "production_interfaces"


@pytest.fixture
def settings(monkeypatch, tmp_path):
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("REEF_RECORD_DATABASE_URL", "postgresql://reef:secret@database.example/reef")
    raw = yaml.safe_load((DEPLOYMENTS / "weights.yaml").read_text(encoding="utf-8"))
    config, _ = resolve_deployment_config(raw, None, tmp_path / "weights.yaml")
    return service_config_from_mapping(config)


@pytest.mark.unit
def test_a_recipe_file_loads_as_control_loads_a_mounted_recipe(settings, tmp_path) -> None:
    recipe = mounted_recipe(DEPLOYMENTS / "weights.recipe.yaml", settings)
    assert isinstance(recipe, WeightTrainingRecipe)
    # The sections of the file apply: the stages and the activation rule are the ones that it names.
    file = tmp_path / "recipe.yaml"
    file.write_text(
        "recipe:\n  implementation: reef.plugins.samples:WeightTrainingRecipe\n"
        "pipeline:\n  jobs:\n    module: reef.plugins.samples:SFTJobData\n"
        "activation:\n  module: never\n",
        encoding="utf-8",
    )
    recipe = mounted_recipe(file, settings, environ={})
    assert recipe.stages().jobs.plugin_class is SFTJobData
    assert isinstance(recipe.activation_rule(), NeverActivate)


@pytest.mark.unit
def test_a_recipe_file_that_does_not_load_is_refused(settings, tmp_path) -> None:
    file = tmp_path / "recipe.yaml"
    file.write_text("recipe:\n  implementation: reef.plugins.recipe_host:NoSuchRecipe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NoSuchRecipe"):
        mounted_recipe(file, settings)
