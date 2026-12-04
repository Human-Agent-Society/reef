"""Views of shipped examples through the production config translation paths."""

import os
from pathlib import Path
from unittest.mock import patch

from reef.api.assembly.server import connect_weight_objects
from reef.config.loading import load_config
from reef.deploy.orchestrator import resolve_deployment_config


def load_deployment(path):
    # Guidance's launcher supplies these paths before resolving its deployment.
    with patch.dict(
        os.environ,
        {
            "GUIDANCE_MODEL_PATH": os.environ.get("GUIDANCE_MODEL_PATH") or "/tmp/reef-test-model",
            "GUIDANCE_STATE_DIR": os.environ.get("GUIDANCE_STATE_DIR") or "/tmp/reef-test-guidance",
            # The paths that the AutoEnvScaling Slime example reads from the shell.
            "REEF_AUTOENVSCALING_MODEL_PATH": os.environ.get("REEF_AUTOENVSCALING_MODEL_PATH") or "/tmp/reef-model",
            "REEF_AUTOENVSCALING_STATE_DIR": os.environ.get("REEF_AUTOENVSCALING_STATE_DIR") or "/tmp/reef-aes",
            "REEF_AUTOENVSCALING_SEEDS_PATH": os.environ.get("REEF_AUTOENVSCALING_SEEDS_PATH") or "/tmp/reef-seeds",
            # The paths that the continual-environments Slime example reads from the shell.
            "REEF_CONTINUAL_ENVS_MODEL_PATH": os.environ.get("REEF_CONTINUAL_ENVS_MODEL_PATH") or "/tmp/reef-model",
            "REEF_CONTINUAL_ENVS_STATE_DIR": os.environ.get("REEF_CONTINUAL_ENVS_STATE_DIR") or "/tmp/reef-ce",
        },
    ):
        return resolve_deployment_config(load_config(path, interpolate_env=False), None, path)[0]


def deployment_layout(config):
    """Inspect generated example topology using test provider values when absent."""
    with patch.dict(
        os.environ,
        {
            "REEF_UPSTREAM_URL": os.environ.get("REEF_UPSTREAM_URL") or "http://127.0.0.1:8000",
            "REEF_UPSTREAM_MODEL": os.environ.get("REEF_UPSTREAM_MODEL") or "test-model",
            # Examples that bind every address need a token to start.
            "REEF_TOKEN": os.environ.get("REEF_TOKEN") or "test-token",
            "GUIDANCE_MODEL_PATH": os.environ.get("GUIDANCE_MODEL_PATH") or "/tmp/reef-test-model",
            "GUIDANCE_STATE_DIR": os.environ.get("GUIDANCE_STATE_DIR") or "/tmp/reef-test-guidance",
            # The paths that the AutoEnvScaling Slime example reads from the shell.
            "REEF_AUTOENVSCALING_MODEL_PATH": os.environ.get("REEF_AUTOENVSCALING_MODEL_PATH") or "/tmp/reef-model",
            "REEF_AUTOENVSCALING_STATE_DIR": os.environ.get("REEF_AUTOENVSCALING_STATE_DIR") or "/tmp/reef-aes",
            "REEF_AUTOENVSCALING_SEEDS_PATH": os.environ.get("REEF_AUTOENVSCALING_SEEDS_PATH") or "/tmp/reef-seeds",
            # The paths that the continual-environments Slime example reads from the shell.
            "REEF_CONTINUAL_ENVS_MODEL_PATH": os.environ.get("REEF_CONTINUAL_ENVS_MODEL_PATH") or "/tmp/reef-model",
            "REEF_CONTINUAL_ENVS_STATE_DIR": os.environ.get("REEF_CONTINUAL_ENVS_STATE_DIR") or "/tmp/reef-ce",
        },
    ):
        return resolve_deployment_config(config, None, Path(__file__).resolve().parents[2] / "<example>")[0]


def load_harness_deployment(path):
    from reef.recipe.config import recipe_config_from_file_layout

    raw = load_config(path)
    config = load_deployment(path)
    return {**config, **recipe_config_from_file_layout(raw)}


def connect_training_objects(settings, *, model_path, default_parameters, objectives=None):
    """The training component and the serving runtime that a training service builds for ``settings``
    (``connect_weight_objects`` with ``runs_training``), for a recipe that provides ``objectives`` (none by default).
    """
    live = connect_weight_objects(
        settings,
        model_path=model_path,
        default_parameters=default_parameters,
        objectives={} if objectives is None else objectives,
        runs_training=True,
    )
    return live.training_component, live.runtime
