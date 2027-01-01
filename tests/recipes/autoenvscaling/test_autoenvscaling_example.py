"""The deployment files and the run configs of the AutoEnvScaling example: each pair fits together."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import pytest
import yaml

from recipes.beta.autoenvscaling.recipe.src.pool import Band, Pool, ReviewRule
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.train.slime_backend import objectives as slime_objectives
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS as TINKER_ALGORITHMS
from tests.recipes.autoenvscaling.rounds import RECIPE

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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "objective", "algorithms", "rollouts"),
    [
        ("config.json", "slime_dataset", slime_objectives.BUILTIN_ALGORITHMS, "harbor"),
        ("config-tinker.json", "group_mean_baseline", TINKER_ALGORITHMS, "rollout"),
    ],
)
def test_both_example_backends_calibrate_with_the_same_agent_they_train(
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
    assert agent["import_path"] == "reef.plugins.harbor_task:VerifiedTerminus2"
    options = agent["kwargs"]
    assert config["calibration_agent"] == {
        "enable_thinking": options["llm_kwargs"]["extra_body"]["chat_template_kwargs"]["enable_thinking"],
        "max_reply_tokens": options["llm_kwargs"]["max_tokens"],
        "enable_summarize": options["enable_summarize"],
        "score_full_context": True,
    }

    alternate = run_config("config-tinker.json" if name == "config.json" else "config.json")
    other = alternate["job_parameters"]["rollout" if rollouts == "harbor" else "harbor"]
    for key in ("agent", "sandbox", "scaffold_tolerance"):
        assert other[key] == config["job_parameters"][rollouts][key]
    for key in ("seeds", "band_low", "band_high", "claude_model", "calibration", "calibration_agent"):
        assert alternate[key] == config[key]
    band = Band(config["band_low"], config["band_high"])
    for endpoint in (band.low, band.high):
        if endpoint is not None:
            assert band.place(endpoint) == "inside"
    assert 0 < config["min_job_tasks"] <= config["job_tasks"] <= 1000


@pytest.mark.property
def test_configured_job_sizes_survive_pool_restart_and_fill_one_optimizer_step() -> None:
    tinker = run_config("config-tinker.json")
    rollouts = tinker["job_parameters"]["rollout"]["rollouts_per_task"]
    assert deployment("serve-tinker.yaml")["training"]["options"]["batch-size"] == tinker["job_tasks"] * rollouts
    # A job of fewer tasks would fill Slime's rollout with its first tasks again.
    slime = run_config("config.json")
    options = slime["job_parameters"]["options"]
    tasks, rollouts = int(options["rollout-batch-size"]), int(options["n-samples-per-prompt"])
    assert slime["job_tasks"] == slime["min_job_tasks"] == tasks and rollouts >= 2
    assert int(options["global-batch-size"]) == tasks * rollouts

    for config in (slime, tinker):
        maximum, minimum = config["job_tasks"], config["min_job_tasks"]
        rule = ReviewRule(0, 2, Band(config["band_low"], config["band_high"]), 0.0)
        for count in range(2 * maximum + 1):
            pool = Pool(Pool.empty(), config["pool_capacity"], rule)
            names = [f"task-{i}" for i in range(count)]
            for name in names:
                pool.add(name)
            selected = pool.take(minimum, maximum)
            assert selected == (names[:maximum] if count >= minimum else [])
            assert pool.waiting_count == count - len(selected)
            restored = Pool(json.loads(json.dumps(pool.value)), config["pool_capacity"], rule)
            restored.give_back(selected, ())
            assert restored.take(minimum, maximum) == selected
            if selected and config is slime:
                assert len(selected) * rollouts == int(options["global-batch-size"])


@pytest.mark.integration
def test_training_and_serving_options_agree_after_native_argument_rendering() -> None:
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

    from reef.execution.executor.arguments import native_arguments

    flags = native_arguments(options)
    for key in (
        *layout,
        "sglang-context-length",
        "rollout-max-context-len",
        "rollout-max-response-len",
        "sglang-router-port",
    ):
        assert flags.count(f"--{key}={options[key]}") == 1
    assert 0 < reply_tokens <= window
