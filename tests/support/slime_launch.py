"""Slime launch settings and SAO job arguments that several Slime test modules share."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tests.support.objectives import SLIME_ALGORITHMS

from reef.config.parsing import service_config_from_mapping
from reef.deploy.orchestrator import resolve_deployment_config
from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES

#: The model of a scenario, which the tests hand the Slime component factory.
MODEL = "/models/demo"


def deployment_config(tmp_path: Path, *, inference: dict | None = None, training: dict | None = None) -> dict:
    """The resolved configuration of a Slime deployment, which names no model: each scenario names its own."""
    raw = {
        "inference": {"num-gpus": 2, **(inference or {})},
        "training": {
            "backend": "slime",
            "ray-address": "ray://head:10001",
            "options": {"micro-batch-size": 1, "seq-length": 4096},
            **(training or {}),
        },
    }
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    return config


def settings_of(config: dict) -> dict:
    return service_config_from_mapping(config).__dict__


def sao_args(**overrides: object) -> SimpleNamespace:
    """The namespace fields ``configure_reef_loss_args`` reads for SAO with score centering on, with the reference of
    the family that the driver stamps."""
    values: dict[str, object] = {
        "loss_family": "sao",
        "custom_rollout_data_keys": None,
        "score_centering": True,
        "score_centering_top_k": 128,
        "score_centering_min_tail_mass": 1e-6,
        "context_parallel_size": 1,
        "use_tis": False,
        "get_mismatch_metrics": False,
        "use_opsm": False,
        "custom_pg_loss_reducer_function_path": None,
        "eps_clip": 0.2,
        "eps_clip_high": 0.28,
        "advantage_estimator": "grpo",
    }
    values.update(overrides)
    family = values["loss_family"]
    values.setdefault("loss_family_ref", SLIME_ALGORITHMS.get(family) or BUILTIN_LOSS_FAMILIES.get(family))
    return SimpleNamespace(**values)
