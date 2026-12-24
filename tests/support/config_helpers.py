"""Views of shipped examples through the production config translation paths."""

import os
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import yaml

from reef.config.layout import (
    component_config_arguments,
    name_recipe_classes,
    normalize_component_config,
    normalize_component_layout,
    translate_layout,
)
from reef.config.loading import load_config
from reef.config.parsing import normalize_service_config, service_config_from_mapping
from reef.config.training import training_deployment_for
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.scenario_cli import recipe_object
from reef.deploy.server.startup_recipes import DeploymentRecipes, connect_weight_objects
from reef.storage.scenario.store import RECIPE_FILE_SECTIONS
from reef.testing import OfflinePipeline
from reef.train.component import training_backend_facts


def example_paths():
    """The paths that the examples read from the shell, with test values where the environment has none."""
    return {
        # Guidance's launcher supplies these paths before resolving its deployment.
        "GUIDANCE_MODEL_PATH": os.environ.get("GUIDANCE_MODEL_PATH") or "/tmp/reef-test-model",
        "REEF_INFERENCE_HOST": os.environ.get("REEF_INFERENCE_HOST") or "127.0.0.1",
        "GUIDANCE_STATE_DIR": os.environ.get("GUIDANCE_STATE_DIR") or "/tmp/reef-test-guidance",
        # The OpenClaw-RL launcher's state root and host address.
        "OPENCLAWRL_RUN_DIR": os.environ.get("OPENCLAWRL_RUN_DIR") or "/tmp/reef-openclawrl",
        "OPENCLAWRL_HOST_IP": os.environ.get("OPENCLAWRL_HOST_IP") or "127.0.0.1",
        # The paths that the AutoEnvScaling Slime example reads from the shell.
        "REEF_AUTOENVSCALING_MODEL_PATH": os.environ.get("REEF_AUTOENVSCALING_MODEL_PATH") or "/tmp/reef-model",
        "REEF_AUTOENVSCALING_STATE_DIR": os.environ.get("REEF_AUTOENVSCALING_STATE_DIR") or "/tmp/reef-aes",
        "REEF_AUTOENVSCALING_SEEDS_PATH": os.environ.get("REEF_AUTOENVSCALING_SEEDS_PATH") or "/tmp/reef-seeds",
        # The paths that the continual-environments Slime example reads from the shell.
        "REEF_CONTINUAL_ENVS_MODEL_PATH": os.environ.get("REEF_CONTINUAL_ENVS_MODEL_PATH") or "/tmp/reef-model",
        # The address at which the rounds' containers of the SAO IMO-AnswerBench example reach Reef.
        "SAO_RECIPE_API_URL": os.environ.get("SAO_RECIPE_API_URL") or "http://172.17.0.1:8900",
        "REEF_CONTINUAL_ENVS_STATE_DIR": os.environ.get("REEF_CONTINUAL_ENVS_STATE_DIR") or "/tmp/reef-ce",
    }


def load_deployment(path):
    with patch.dict(os.environ, example_paths()):
        return resolve_deployment_config(load_config(path, interpolate_env=False), None, path)[0]


def recipe_file_of(deployment):
    """The recipe file of the example deployment file ``deployment``: ``recipe.yaml`` beside ``serve.yaml``;
    ``recipe-<name>.yaml`` beside ``serve-<name>.yaml``, or ``recipe.yaml`` when the two deployments share it; and
    ``<name>.recipe.yaml`` beside another ``<name>.yaml``."""
    deployment = Path(deployment)
    if deployment.stem == "serve" or deployment.stem.startswith("serve-"):
        own = deployment.with_name(f"recipe{deployment.stem.removeprefix('serve')}.yaml")
        return own if own.is_file() else deployment.with_name("recipe.yaml")
    return deployment.with_name(f"{deployment.stem}.recipe.yaml")


def example_sections(deployment):
    """The YAML sections of the example deployment file ``deployment`` and of its recipe file (``recipe_file_of``),
    as one mapping, uninterpolated: the deployment's sections beside ``recipe``, ``pipeline`` and ``activation``."""
    deployment = Path(deployment)
    sections = yaml.safe_load(deployment.read_text())
    return {**sections, **yaml.safe_load(recipe_file_of(deployment).read_text())}


def resolved_recipe(path):
    """The resolved sections of the recipe file at ``path``, as a scenario that mounts it reads them
    (``reef.config.parsing.mounted_recipe_settings``): ``reef`` holds the recipe's keys, beside ``pipeline``,
    ``activation`` and ``report``."""
    with patch.dict(os.environ, example_paths()):
        recipe = recipe_object(Path(path))
    public = {"recipe": {key: value for key, value in recipe.items() if key not in RECIPE_FILE_SECTIONS}}
    public.update({section: recipe[section] for section in RECIPE_FILE_SECTIONS if section in recipe})
    config = translate_layout(public, recipe=True)
    arguments = component_config_arguments(config)
    config = normalize_component_layout(config, arguments)
    return name_recipe_classes(normalize_component_config(normalize_service_config(config), arguments))


def mounted_deployment(path, recipe_path=None):
    """The resolved config of the example deployment file at ``path`` with its recipe file mounted: the
    deployment's config (``load_deployment``) with the recipe's resolved sections (``resolved_recipe``) in place of
    the record-only recipe. ``recipe_path`` is the recipe file, ``recipe_file_of(path)`` by default."""
    config = load_deployment(path)
    recipe = resolved_recipe(recipe_path or recipe_file_of(path))
    mounted = {**config, **{key: value for key, value in recipe.items() if key not in ("reef", "run_dir")}}
    mounted["reef"] = {**config["reef"], **{key: value for key, value in recipe["reef"].items() if key != "host"}}
    return mounted


def offline_pipeline(path, recipe_path=None, *, scenario="test"):
    """The ``OfflinePipeline`` of the example deployment file at ``path`` with its recipe file mounted: the recipe
    loads with the deployment's settings, as a scenario that mounts it loads it (``DeploymentRecipes``), and the jobs
    are for the deployment's training backend. ``recipe_path`` is the recipe file, ``recipe_file_of(path)`` by
    default."""
    settings = service_config_from_mapping(load_deployment(path))
    with patch.dict(os.environ, example_paths()):
        recipe = DeploymentRecipes(settings, os.environ).load(recipe_object(Path(recipe_path or recipe_file_of(path))))
    component_config = training_deployment_for(settings.training_backend).component_config(asdict(settings))
    facts = training_backend_facts(component_config, model_path=settings.model_path)
    return OfflinePipeline(recipe, backend=facts.algorithm_backend, scenario=scenario)


def deployment_layout(config):
    """Inspect generated example topology using test provider values when absent."""
    with patch.dict(
        os.environ,
        {
            "REEF_UPSTREAM_URL": os.environ.get("REEF_UPSTREAM_URL") or "http://127.0.0.1:8000",
            "ACE_MODEL": os.environ.get("ACE_MODEL") or "test-model",
            "REEFINE_MODEL": os.environ.get("REEFINE_MODEL") or "test-model",
            # Examples that bind every address need a token to start.
            "REEF_TOKEN": os.environ.get("REEF_TOKEN") or "test-token",
            **example_paths(),
        },
    ):
        return resolve_deployment_config(config, None, Path(__file__).resolve().parents[2] / "<example>")[0]


def load_harness_deployment(path):
    """The resolved config of the harness example deployment file at ``path``, with the recipe sections of its
    recipe file (``recipe_file_of``) at the top level, as ``recipe_config_from_file_layout`` reads them."""
    from tests.support.recipe_files import recipe_config_from_file_layout

    return {**load_deployment(path), **recipe_config_from_file_layout(load_config(recipe_file_of(path)))}


def connect_training_objects(settings, *, model_path):
    """The training component and the serving runtime that a training service builds for ``settings``
    (``connect_weight_objects`` with ``runs_training``)."""
    live = connect_weight_objects(settings, model_path=model_path, runs_training=True)
    return live.training_component, live.runtime
