"""A deployment checks each recipe that a scenario mounts against its backends. These tests end with the recipe classes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.harness_jobs import runtime
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.recipe_files import SDFT_MOUNT
from tests.support.slime_builtin_recipe import SLIME_BUILTIN_RECIPE, SlimeBuiltinRecipe
from tests.support.training_deployment import LocalFacts

from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.recipe.errors import RecipeConfigError
from reef.control.scenario.live_objects import LiveObjects, check_recipe_components, check_recipe_objects
from reef.core.errors import DeployConfigError
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.startup_recipes import DeploymentRecipes


def method_config():
    return {"training": {"backend": "slime", "options": {"micro-batch-size": 1}}}


MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"
TOKEN = "service-token"


TOKEN = "service-token"


def settings(tmp_path: Path) -> ServiceSettings:
    return ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={"module": MEMORY_BACKEND, "config": {"label": "memory"}},
        tokens=(TOKEN,),
    )


def weight_settings(tmp_path: Path, training: dict, inference: dict | None = None) -> ServiceSettings:
    """The settings of a deployment that trains weights on the ``training`` section's backend, with its stores
    under ``tmp_path``."""
    raw = {"inference": inference or {}, "training": training}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    stores = settings(tmp_path)
    return replace(
        service_config_from_mapping(config),
        agent_record_dir=stores.agent_record_dir,
        artifact_work_dir=stores.artifact_work_dir,
        artifact_cache_dir=stores.artifact_cache_dir,
        artifact_backend=stores.artifact_backend,
        tokens=stores.tokens,
    )


@pytest.mark.unit
def test_a_tinker_deployment_refuses_a_recipe_whose_algorithm_only_slime_has(tmp_path: Path, monkeypatch) -> None:
    for name in ("TINKER_API_KEY", "REEF_REMOTE_CONTROL_TOKEN", "REEF_REMOTE_INFERENCE_TOKEN"):
        monkeypatch.setenv(name, "test-key")
    training = {"backend": "tinker", "options": {"state-dir": str(tmp_path / "state"), "lora-rank": 16}}
    inference = {"backend": "sglang", "num-gpus": 2, "remote": {"url": "https://gpu.example"}}
    deployment = weight_settings(tmp_path, training, inference)
    from reef.deploy.server import startup_recipes

    live = startup_recipes.deployment_objects(deployment, {}, runs_training=False)
    try:
        # A recipe whose algorithm has a Slime class only cannot train on Tinker, nor can a recipe that names an
        # algorithm that only Slime has. The built-in tttd can, and so can a class that a job names.
        recipes = startup_recipes.DeploymentRecipes(deployment, {})
        with pytest.raises(RecipeConfigError, match=r"SlimeOnlyRecipe cannot train on the tinker training backend"):
            check_recipe_objects(
                recipes.load({"implementation": "tests.support.grouped_pg_recipe:SlimeOnlyRecipe"}), live
            )
        unknown = "cannot train on the tinker training backend: unknown tinker objective '{}': the built-in ones are group_mean_baseline, sft"
        with pytest.raises(RecipeConfigError, match="SlimeBuiltinRecipe " + unknown.format("openclawrl")):
            check_recipe_objects(recipes.load({"implementation": SLIME_BUILTIN_RECIPE}), live)
        with pytest.raises(RecipeConfigError, match="WeightTrainingRecipe " + unknown.format("sdft")):
            check_recipe_objects(recipes.load(SDFT_MOUNT), live)
        check_recipe_objects(recipes.load({"implementation": "tests.support.step_recipe:StepRecipe"}), live)
        reference = {"job_parameters": {"objective": "my_methods.losses:MyLoss"}}
        check_recipe_objects(recipes.load({**SDFT_MOUNT, "config": reference}), live)
    finally:
        assert live.runtime is not None
        live.runtime.shutdown()


@pytest.mark.unit
def test_a_weight_recipe_needs_declared_weights_and_an_inference_runtime() -> None:
    recipe = TestPolicyRecipe()
    # A deployment without the facts of a training backend declares no weights, which a weight recipe trains.
    with pytest.raises(RecipeConfigError, match="trains the weights component, which the deployment does not declare"):
        check_recipe_components(recipe, LiveObjects(runtime=runtime()))
    with pytest.raises(RecipeConfigError, match="inference runtime"):
        check_recipe_objects(recipe, LiveObjects(training=LocalFacts()))


#: The recipe that a scenario mounts, with a setting of its samples class.
MOUNTED_RECIPE = {
    "implementation": SLIME_BUILTIN_RECIPE,
    "config": {},
    "pipeline": {"samples": {"config": {"realign_threshold": 2}}},
}


def test_a_recipe_keeps_the_config_of_its_samples_class(tmp_path):
    config, _ = resolve_deployment_config(method_config(), None, tmp_path / "serve.yaml")
    recipe = DeploymentRecipes(service_config_from_mapping(config), {}).load(MOUNTED_RECIPE)
    assert isinstance(recipe, SlimeBuiltinRecipe)
    assert recipe.stages().samples.config == {"realign_threshold": 2}


@pytest.mark.parametrize("field", ["prm", "user-simulator"])
def test_recipe_rejects_model_service_launch_options(tmp_path, field):
    config, _ = resolve_deployment_config(method_config(), None, tmp_path / "serve.yaml")
    recipe = {**MOUNTED_RECIPE, "config": {field: {"model-path": "/models/auxiliary"}}}
    with pytest.raises(DeployConfigError, match="unknown"):
        DeploymentRecipes(service_config_from_mapping(config), {}).load(recipe)
