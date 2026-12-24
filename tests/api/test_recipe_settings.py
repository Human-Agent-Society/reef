"""The settings of a recipe file: its sections reach the recipe that they load. These tests end with the recipe classes."""

import dataclasses
from pathlib import Path

import pytest
from tests.support.activation_rule_plugin import ComponentRule
from tests.support.harness_jobs import IdleMethod
from tests.support.harness_recipes import evolution_config
from tests.support.slime_builtin_recipe import SLIME_BUILTIN_RECIPE

from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import mounted_recipe_settings, recipe_settings_from_mapping, service_config_from_mapping
from reef.config.recipe_settings import RecipeSettings
from reef.config.settings import ServiceSettings
from reef.config.training import training_recipe_config
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.plugins import PluginConfigError
from reef.deploy.server.startup import build_dispatcher
from reef.deploy.server.startup_recipes import recipe_of
from reef.evaluation.activation import NeverActivate
from reef.samples.context import PipelineContext
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.service.job_queue import JobQueueComponent


WEIGHT_TRAINING_RECIPE = "reef.plugins.samples:WeightTrainingRecipe"


#: The CPU in-process training deployment, whose component records the settings it was built with.
LOCAL_TRAINING_BACKEND = "tests.support.training_deployment:LocalDeployment"


#: The fields of a recipe's settings (``RecipeSettings``), which ``load`` takes beside the deployment's.
RECIPE_FIELDS = frozenset(field.name for field in dataclasses.fields(RecipeSettings))


def service_settings(**overrides) -> ServiceSettings:
    values = {
        "host": "0.0.0.0",
        "port": 8900,
        "tokens": ("token",),
        "ray_address": "ray-head:6379",
        "ray_namespace": "reef",
        "inference_url": "http://ray-head:30000",
        "model_path": "/models/demo",
        "training_backend": LOCAL_TRAINING_BACKEND,
        "training_backend_options": {"batch-size": 4},
        "inference_timeout_s": 30.0,
        "inference_handler_factory": None,
        "inference_handler_config": {},
        "artifact_repository": "/state/artifacts.git",
        "artifact_work_dir": "/state/work",
        "artifact_cache_dir": "/state/cache",
        "agent_record_dir": "/state/agent-record",
    }
    values.update(overrides)
    return ServiceSettings(**values)


@pytest.fixture
def stub_repository(monkeypatch):
    """Build no Git LFS repository: every scenario's backend is a placeholder."""
    monkeypatch.setattr(
        GitLFSArtifactBackend, "from_config", lambda *args, **kwargs: InMemoryRepositoryBackend.factory()
    )


def build(tmp_path: Path, **overrides) -> Dispatcher:
    """``build_dispatcher`` of ``service_settings(**overrides)``, with its records under ``tmp_path``."""
    return build_dispatcher(service_settings(agent_record_dir=str(tmp_path / "agent-record"), **overrides), environ={})


def load(**overrides):
    """The recipe that the ``RecipeSettings`` fields of ``overrides`` describe (``recipe_of``; ``recipe`` is
    ``SlimeBuiltinRecipe`` by default), with the deployment of ``service_settings`` and the other ``overrides``, as a scenario
    that mounts it loads it."""
    recipe = {
        "recipe": SLIME_BUILTIN_RECIPE,
        **{key: value for key, value in overrides.items() if key in RECIPE_FIELDS},
    }
    deployment = {key: value for key, value in overrides.items() if key not in RECIPE_FIELDS}
    return recipe_of(RecipeSettings(**recipe), service_settings(**deployment), {})


@pytest.mark.unit
def test_recipe_settings_expose_shared_batch_controls() -> None:
    recipe = recipe_settings_from_mapping({"reef": {"recipe": SLIME_BUILTIN_RECIPE, "batch_size": 4}})

    assert recipe.recipe == SLIME_BUILTIN_RECIPE
    # Recipe config fields are not settings fields: they pass through raw so each
    # default lives with its recipe.
    assert not hasattr(recipe, "batch_size")
    assert not hasattr(recipe, "groups_per_step")
    assert recipe.recipe_config["batch_size"] == 4
    assert "groups_per_step" not in recipe.recipe_config
    args = service_config_from_mapping({"reef": {}})
    assert args.inference_handler_factory is None
    assert args.inference_handler_config == {}


@pytest.mark.unit
def test_a_recipe_file_preserves_the_activation_section() -> None:
    activation = {"module": "evaluated", "config": {"min_mean_score": 0.8}}

    recipe = recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "activation": activation})

    assert recipe.activation_settings == activation
    with pytest.raises(ValueError, match="activation must be an object"):
        recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "activation": "never"})


@pytest.mark.unit
def test_a_recipe_file_reads_the_pipeline_section() -> None:
    section = {"samples": {"module": "reef.plugins.samples:GeneratedTaskSamples", "config": {"rounds": 1}}}

    recipe = recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "pipeline": section})

    assert recipe.pipeline_settings == section
    with pytest.raises(ValueError, match="pipeline must be an object"):
        recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "pipeline": "generated"})


@pytest.mark.unit
def test_a_recipe_file_names_the_record_only_recipe_by_default() -> None:
    assert mounted_recipe_settings({}).recipe == "recipe"


@pytest.mark.unit
@pytest.mark.parametrize(
    "recipe", ["recipe", "reef.control.recipe.base:Recipe"], ids=["bare-name", "dotted-reference"]
)
def test_a_recipe_that_trains_nothing_loads_under_the_recipe_name(recipe) -> None:
    assert load(recipe=recipe).name == "recipe"


@pytest.mark.unit
def test_build_dispatcher_passes_recipe_settings_to_a_dotted_reference(stub_repository, tmp_path) -> None:
    settings = {
        "harness_settings": {"adapter": "pi", "state_dir": str(tmp_path / "state")},
        # A harness deployment trains no weights.
        "training_backend": None,
    }
    with build(tmp_path, **settings) as dispatcher:
        recipe = load(
            recipe="reef.plugins.recipe_host:HarnessEvolutionRecipe", recipe_config=evolution_config(), **settings
        )
        assert isinstance(recipe, HarnessEvolutionRecipe) and recipe.adapter == "pi"
        # The dispatcher's live objects hold the jobs queue's view; the training workers hold the component that the
        # service built.
        assert isinstance(dispatcher.live.harness_component, JobQueueComponent)
        (harness,) = dispatcher.job_components
        assert isinstance(harness, HarnessTrainingComponent)
        assert isinstance(harness.job_objects(recipe.job_settings()).method, IdleMethod)
        assert recipe.configured_tasks() == ("t",)


@pytest.mark.unit
def test_a_recipe_applies_common_recipe_controls() -> None:
    recipe = load(recipe=SLIME_BUILTIN_RECIPE, pipeline_settings={"jobs": {"config": {"buffer_size": 4}}})
    assert TrainingPipeline.of(recipe.stages(), PipelineContext("s")).facts.buffer_size == 4


@pytest.mark.unit
def test_a_jobs_batch_size_is_an_unknown_stage_key() -> None:
    # The training backend owns the batch size; the stage config has no batch_size key and no fallback.
    recipe = load(recipe=SLIME_BUILTIN_RECIPE, pipeline_settings={"jobs": {"config": {"batch_size": 4}}})
    # Stage configs are checked when a scenario builds its pipeline.
    with pytest.raises(PluginConfigError, match="unknown config fields: batch_size"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("s"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("recipe", "activation", "rule_type"),
    [
        (
            SLIME_BUILTIN_RECIPE,
            {"module": "tests.support.activation_rule_plugin:ComponentRule", "config": {"component": "weights"}},
            ComponentRule,
        ),
        # A recipe that trains no weights reads the section too.
        ("reef.control.recipe.base:Recipe", {"module": "never"}, NeverActivate),
    ],
)
def test_the_activation_section_reaches_the_recipe(recipe, activation, rule_type) -> None:
    assert isinstance(load(recipe=recipe, activation_settings=activation).activation_rule(), rule_type)


@pytest.mark.unit
def test_the_pipeline_section_reaches_the_recipe() -> None:
    generator = {"module": "tests.control.recipe.test_generated_tasks:ScriptedGenerator", "config": {"count": 1}}
    pipeline = {
        "samples": {
            "module": "reef.plugins.samples:GeneratedTaskSamples",
            "config": {"generator": generator},
        },
        "jobs": {"module": "reef.plugins.samples:GeneratedTaskJobData"},
    }

    # The recipe trains task jobs, so its jobs carry the training component's rollout settings.
    recipe_config = {"job_parameters": {"rollout": {"rollouts_per_task": 2}}}
    recipe = load(recipe=WEIGHT_TRAINING_RECIPE, pipeline_settings=pipeline, recipe_config=recipe_config)

    stages = recipe.pipeline_stages
    assert stages is not None and stages.jobs.plugin_class.__name__ == "GeneratedTaskJobData"
    assert stages.jobs.config == {}
    assert stages.samples is not None and stages.samples.plugin_class.__name__ == "GeneratedTaskSamples"
    assert stages.samples.config == {"generator": generator}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("recipe", "error", "message"),
    [
        (SLIME_BUILTIN_RECIPE, RecipeConfigError, "must name a class that inherits Samples"),
        # A recipe that trains no weights reads the section too, and refuses the same mistake.
        ("reef.control.recipe.base:Recipe", RecipeConfigError, "must name a class that inherits Samples"),
    ],
)
def test_a_recipe_rejects_a_pipeline_section_it_cannot_use(recipe, error, message) -> None:
    pipeline = {"samples": {"module": "tests.control.recipe.test_generated_tasks:ScriptedGenerator"}}
    with pytest.raises(error, match=message):
        load(recipe=recipe, pipeline_settings=pipeline)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["groups_per_step", "batch_size"])
def test_a_recipe_rejects_recipe_settings_nothing_consumes(key) -> None:
    """A recipe-shaped reef.* key no config field consumes must fail the recipe's load loudly: the alternative is a
    scenario silently running on recipe defaults. A stage setting such as batch_size belongs under its pipeline
    key, not under reef.*."""
    with pytest.raises(RecipeConfigError, match="SlimeBuiltinRecipe does not consume") as excinfo:
        load(recipe=SLIME_BUILTIN_RECIPE, recipe_config={key: 4})
    # The error names the key as a recipe file spells it, and lists what the recipe would consume.
    assert f"does not consume recipe.config.{key.replace('_', '-')};" in str(excinfo.value)
    assert "recipe.config.training-mode" in str(excinfo.value)


@pytest.mark.unit
def test_a_stage_key_reaches_the_record_to_sample_stage_only(stub_repository, tmp_path) -> None:
    pipeline = {"samples": {"config": {"realign_threshold": 2}}}
    recipe = load(recipe=SLIME_BUILTIN_RECIPE, pipeline_settings=pipeline)

    # The key belongs to the samples class; the training component never receives it.
    with build(tmp_path) as dispatcher:
        assert "realign_threshold" not in dispatcher.job_components[0].config
    assert recipe.stages().samples.config == {"realign_threshold": 2}
    TrainingPipeline.of(recipe.stages(), PipelineContext("s")).close()


@pytest.mark.unit
def test_a_weight_recipe_of_a_deployment_that_names_no_model_loads_without_one() -> None:
    # Each scenario names its model (RFC #1972): the deployment's recipes load with no model of their own.
    assert isinstance(load(recipe=WEIGHT_TRAINING_RECIPE, model_path=""), WeightTrainingRecipe)
    assert training_recipe_config(WeightTrainingRecipe, {}, model_path=None) == {"data": {}}


def test_service_tokens_never_reach_the_recipe() -> None:
    config = {"reef": {"recipe": "openclawrl", "tokens": ["next"], "batch_size": 2}}
    owned = recipe_settings_from_mapping(config).recipe_config
    assert set(owned) == {"batch_size"}


def test_a_retired_service_token_is_never_passed_to_a_recipe() -> None:
    with pytest.raises(ValueError, match=r"reef\.tokens") as error:
        recipe_settings_from_mapping({"reef": {"token": "secret", "tokens": ["next"]}})
    assert "secret" not in str(error.value)
