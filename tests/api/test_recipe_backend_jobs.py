"""A mounted recipe submits its jobs to the training backend of its deployment. This test ends with the recipe classes."""

from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.trainers import recipe_trainer

from reef.config.parsing import service_config_from_mapping
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.startup_recipes import DeploymentRecipes, deployment_objects


BACKEND = "tests.support.training_deployment:LocalDeployment"


RECIPE = "reef.plugins.samples:WeightTrainingRecipe"


def deployment():
    return {"training": {"backend": BACKEND, "options": {"lora-rank": 8, "checkpoint-layers": True}}}


def test_recipe_build_submits_jobs_to_the_backend_component_and_preserves_cleanup(tmp_path):
    from reef.control.recipe.base import WeightTrainingRecipe

    config, _ = resolve_deployment_config(deployment(), None, tmp_path / "serve.yaml")
    settings = service_config_from_mapping(config)
    recipe = DeploymentRecipes(settings, {}).load(
        {
            "implementation": RECIPE,
            "config": {"job-parameters": {"objective": "sao"}},
            "pipeline": {"jobs": {"config": {"job_samples": 2}}},
        }
    )
    live = deployment_objects(settings, {}, runs_training=True)
    records = memory_records("scenario")
    try:
        trainer = recipe_trainer(recipe, live, "scenario", records, root=STUB_ROOT)
        assert trainer.job_loop.component is live.training_component
        assert isinstance(recipe, WeightTrainingRecipe)
        assert type(live.training_component).__name__ == "LocalRuntime"
        # The mounted recipe's pipeline section sets the job size.
        assert trainer.job_samples == 2
    finally:
        live.runtime.shutdown()
        live.training_component.close()
        records.close()
