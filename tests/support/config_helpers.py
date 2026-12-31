"""Views of shipped examples through the production config translation paths."""

import os
from pathlib import Path
from unittest.mock import patch


from reef.config.loading import load_config
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.startup_objects import connect_weight_objects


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


def connect_training_objects(settings, *, model_path):
    """The training component and the serving runtime that a training service builds for ``settings``
    (``connect_weight_objects`` with ``runs_training``)."""
    live = connect_weight_objects(settings, model_path=model_path, runs_training=True)
    return live.training_component, live.runtime
