"""Slime launch settings and SAO job arguments that several Slime test modules share."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tests.support.objectives import SLIME_OBJECTIVES

from recipes.sao.recipe import SAORecipe
from reef.config.parsing import service_config_from_mapping
from reef.deploy.orchestrator import resolve_deployment_config
from reef.train.slime_backend.objectives.loss_families import loss_family_reference

SAO = {"trajectory": {"objective": "sao"}}


#: The objectives that the SAO recipe provides, by backend.
SAO_OBJECTIVES = SAORecipe.objectives


MODEL = "/models/demo"


def deployment_config(tmp_path: Path, *, inference: dict | None = None, training: dict | None = None) -> dict:
    """The resolved configuration of a Slime deployment of SAO."""
    raw = {
        "recipe": {"implementation": "recipes.sao.recipe:SAORecipe"},
        "inference": {"model-path": MODEL, "num-gpus": 2, **(inference or {})},
        "training": {
            "backend": "slime",
            "ray-address": "ray://head:10001",
            "options": {"global-batch-size": 4, "lr": 1e-6},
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
        "reef_configured_advantage_estimator": None,
    }
    values.update(overrides)
    values.setdefault("loss_family_ref", loss_family_reference(values["loss_family"], SLIME_OBJECTIVES))
    return SimpleNamespace(**values)
