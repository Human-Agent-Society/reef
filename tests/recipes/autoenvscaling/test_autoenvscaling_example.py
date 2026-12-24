"""The deployment files and the run configs of the AutoEnvScaling example: each pair fits together."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import pytest
import yaml
from tests.recipes.autoenvscaling.rounds import RECIPE

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.train.slime_backend import objectives as slime_objectives
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS as TINKER_ALGORITHMS

EXAMPLE = RECIPE.parent / "examples" / "tmax_seeds"


def run_config(name: str) -> dict[str, Any]:
    """The config of a run with the file ``name``, over the defaults of ``recipe.yml``."""
    config = json.loads((EXAMPLE / name).read_text())
    defaults = read_recipe_manifest(RECIPE).config
    assert set(config) <= set(defaults)
    return {**defaults, **config}


def deployment(name: str) -> dict[str, Any]:
    found: dict[str, Any] = yaml.safe_load((EXAMPLE / name).read_text())
    return found


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "objective", "algorithms", "rollouts"),
    [
        ("config.json", "slime_dataset", slime_objectives.BUILTIN_ALGORITHMS, "harbor"),
        ("config-tinker.json", "group_mean_baseline", TINKER_ALGORITHMS, "rollout"),
    ],
)
def test_each_config_trains_a_built_in_algorithm_and_calibrates_with_the_agent_of_its_jobs(
    name: str, objective: str, algorithms: Mapping[str, object], rollouts: str
) -> None:
    config = run_config(name)
    assert config["objective"] == objective and objective in algorithms
    # The recipe directory permits the algorithm of Tinker. The README says to replace it for Slime.
    assert read_recipe_manifest(RECIPE).permissions.objectives == ("group_mean_baseline",)
    # Variants need two secrets, so a config leaves them off.
    assert config["variant_share"] == 0 and config["calibration"] == "refuse"
    agent = config["job_parameters"][rollouts]["agent"]
    # A training rollout that fills the context ends and is scored.
    assert agent["import_path"] == "reef.plugins.task_generator:VerifiedTerminus2"
    options = agent["kwargs"]
    assert config["calibration_agent"] == {
        "enable_thinking": options["llm_kwargs"]["extra_body"]["chat_template_kwargs"]["enable_thinking"],
        "max_reply_tokens": options["llm_kwargs"]["max_tokens"],
        "enable_summarize": options["enable_summarize"],
        "score_full_context": True,
    }


@pytest.mark.unit
def test_both_backends_train_the_same_agent_on_the_same_seeds() -> None:
    slime, tinker = run_config("config.json"), run_config("config-tinker.json")
    harbor, rollout = slime["job_parameters"]["harbor"], tinker["job_parameters"]["rollout"]
    for key in ("agent", "sandbox", "scaffold_tolerance"):
        assert harbor[key] == rollout[key]
    for key in ("seeds", "band_low", "band_high", "claude_model", "calibration", "calibration_agent"):
        assert slime[key] == tinker[key]


@pytest.mark.unit
def test_a_whole_job_is_one_optimizer_step() -> None:
    tinker = run_config("config-tinker.json")
    rollouts = tinker["job_parameters"]["rollout"]["rollouts_per_task"]
    assert deployment("serve-tinker.yaml")["training"]["options"]["batch-size"] == tinker["job_tasks"] * rollouts
    # A job of fewer tasks would fill Slime's rollout with its first tasks again.
    slime = run_config("config.json")
    options = slime["job_parameters"]["options"]
    tasks, rollouts = int(options["rollout-batch-size"]), int(options["n-samples-per-prompt"])
    assert slime["job_tasks"] == slime["min_job_tasks"] == tasks and rollouts >= 2
    assert int(options["global-batch-size"]) == tasks * rollouts


@pytest.mark.unit
def test_the_slime_deployment_fits_one_node_and_one_context_window() -> None:
    serve = deployment("serve.yaml")
    parameters = run_config("config.json")["job_parameters"]
    # The deployment and the jobs set different options.
    assert not parameters["options"].keys() & serve["training"]["options"].keys()
    options = {**serve["training"]["options"], **parameters["options"]}
    actor = int(options["actor-num-gpus-per-node"])
    serving = serve["inference"]
    assert actor + int(options["rollout-num-gpus"]) + serving["num-gpus"] == int(options["num-gpus-per-node"])
    layout = ("tensor-model-parallel-size", "context-parallel-size", "pipeline-model-parallel-size")
    assert actor % math.prod(int(options[name]) for name in layout) == 0
    assert serving["options"]["router-port"] != int(options["sglang-router-port"])
    # The engines serve the window that the trainer's samples fit in, and a training reply has the calibration's cap.
    window = serving["options"]["context-length"]
    assert int(options["sglang-context-length"]) == int(options["rollout-max-context-len"]) == window
    reply_tokens = parameters["harbor"]["agent"]["kwargs"]["llm_kwargs"]["max_tokens"]
    assert int(options["rollout-max-response-len"]) == reply_tokens


@pytest.mark.unit
def test_the_slime_jobs_train_the_reward_minus_the_mean_reward_of_the_task() -> None:
    parameters = run_config("config.json")["job_parameters"]
    options = parameters["options"]
    assert options["advantage-estimator"] == "grpo" and options["disable-grpo-std-normalization"] is True
    # REINFORCE with truncated importance sampling and score centering. Reef sets loss-type to the loss family's.
    objective = slime_objectives.resolve_objective("slime_dataset")
    assert resolve_loss_family(objective.loss_family).loss_type == "policy_loss"
    assert "loss-type" not in options and options["pg-loss-type"] == "reinforce"
    assert options["use-tis"] is True and (float(options["tis-clip-low"]), float(options["tis-clip"])) == (0.0, 2.0)
    assert options["use-score-centering"] is True and options["calculate-per-token-loss"] is True
    # Slime refuses get-mismatch-metrics with score centering; use-kl-loss with coef 0 only loads a reference model.
    assert not {"get-mismatch-metrics", "use-kl-loss"} & options.keys()
