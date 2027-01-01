"""Resolve the shipped deployment at different sizes without allocating GPUs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.config.loading import load_config
from reef.config.parsing import service_config_from_mapping
from reef.deploy.orchestrator import resolve_deployment_config


# Fixes: 9b032268f
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 4), st.integers(1, 4))
def test_coral_leaves_gpu_placement_to_the_managed_ray_runtime(actor_pairs, engines):
    path = Path(__file__).resolve().parents[3] / "recipes/beta/coral/examples/serve.yaml"
    raw = load_config(path, interpolate_env=False)
    options = raw["training"]["options"]
    actors = actor_pairs * options["tensor-model-parallel-size"]
    options["actor-num-gpus-per-node"] = actors
    options["num-gpus-per-node"] = actors + engines
    raw["inference"]["num-gpus"] = engines
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setenv("REEF_TOKEN", "test")
        patch.setenv("REEF_CORAL_STATE_DIR", root)
        patch.delenv("RAY_ADDRESS", raising=False)
        cfg, _ = resolve_deployment_config(raw, None, path)
        service = service_config_from_mapping(cfg)
        assert cfg["execution"]["training"] == "ray"
        assert all("cuda" not in process for process in cfg["processes"])
        assert service.ray_address is None
        assert service.inference_num_gpus == engines
        assert service.training_backend_options["actor-num-gpus-per-node"] == actors
        assert service.training_backend_options["num-gpus-per-node"] == actors + engines
        # An existing Ray runtime supplies the same placement without changing the GPU split.
        raw["training"]["ray-address"] = "ray://127.0.0.1:10001"
        external, _ = resolve_deployment_config(raw, None, path)
        connected = service_config_from_mapping(external)
        assert connected.ray_address == "ray://127.0.0.1:10001"
        assert connected.inference_num_gpus == engines
        assert connected.training_backend_options["actor-num-gpus-per-node"] == actors
