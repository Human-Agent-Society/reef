"""The ``config*.json`` of SAO's examples: the numbers that each one trains with, on the recipe directory's config."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from tests.support.config_helpers import load_deployment

from reef.config.parsing import service_config_from_mapping
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.execution.executor.arguments import native_arguments
from reef.train.slime_backend.arguments import job_arguments, slime_arguments
from reef.train.slime_backend.launch import SlimeDeployment
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.settings import SlimeSettings

SAO = Path(__file__).resolve().parents[3] / "recipes" / "sao"
SHARED = {
    "num-rollout": "100000000",
    "n-samples-per-prompt": "1",
    "optimizer": "adam",
    "lr-decay-style": "constant",
    "eps-clip": "0.3",
    "eps-clip-high": "5.0",
    "critic-steps-per-actor": "2",
    "gamma": "1.0",
    "lambd": "1.0",
    "entropy-coef": "0.0",
}
PAPER = {"lr": "1e-6", "critic-lr": "5e-6", "num-critic-only-steps": "10"}
EXAMPLES = [
    ("imo_answerbench/config.json", 1, 18, {**PAPER, "rollout-max-response-len": "2048"}),
    ("imo_answerbench/config-30b.json", 8, 18, {**PAPER, "rollout-max-response-len": "61440"}),
    ("imo_answerbench/config-30b-multi.json", 128, 4, {**PAPER, "rollout-max-response-len": "24576"}),
    (
        "ceobench/config.json",
        8,
        64,
        {
            "lr": "1e-5",
            "critic-lr": "5e-5",
            "num-critic-only-steps": "2",
            "rollout-max-response-len": "16384",
            "rollout-max-context-len": "131072",
            "rollout-temperature": "1.0",
            "attention-dropout": "0.0",
            "hidden-dropout": "0.0",
        },
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize(("name", "batch", "lag", "options"), EXAMPLES, ids=[row[0] for row in EXAMPLES])
def test_a_config_trains_one_optimizer_step_a_job_with_its_numbers(
    name: str, batch: int, lag: int, options: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = json.loads((SAO / "examples" / name).read_text())
    sizes = {"rollout-batch-size": str(batch), "global-batch-size": str(batch)}
    assert config == {
        "job_samples": batch,
        "max_artifact_lag": lag,
        "job_parameters": {
            "algorithm_options": {"length-adaptive-lambda": True, "lambda-alpha": "1.5"},
            "options": {**SHARED, **options, **sizes},
        },
    }
    # Reef refuses a run with a key that the recipe's config does not have.
    assert config.keys() <= read_recipe_manifest(SAO / "recipe").config.keys()

    # The deployment beside it runs recipes, and leaves the training hyperparameters to each job.
    for variable, value in {
        "REEF_TOKEN": "token",
        "REEF_SERVICE_URL": "http://10.0.0.7:28900",
        "RUN_DIR": "/tmp/reef-ceobench",
        "SAO_CKPT_DIR": "/tmp/sao",
        "SAO_RECIPE_API_URL": "http://172.17.0.1:8900",
        "SAO_ROLLOUT_GPUS": "8",
        "SAO_TRAIN_NODES": "4",
    }.items():
        monkeypatch.setenv(variable, value)
    deployment = (SAO / "examples" / name).with_name(f"serve{Path(name).stem.removeprefix('config')}.yaml")
    settings = service_config_from_mapping(load_deployment(deployment))
    assert settings.recipe_api_url and settings.tokens
    deployed = slime_arguments(SlimeDeployment().component_config(asdict(settings))["settings"])
    # Reef's own checks of a job, short of Slime's parser: the job's options are not in the deployment too, and the
    # sao family takes the algorithm options.
    parameters = SlimeJobParameters.from_parameters({"objective": "sao", **config["job_parameters"]})
    arguments = job_arguments(SlimeSettings(tuple(deployed), {}, "auto", "reef"), parameters.options)
    assert {f"--global-batch-size={batch}", f"--lr={options['lr']}"} <= set(arguments)
    flags = {f"sao-{option}": value for option, value in parameters.algorithm_options.items()}
    taken, left = resolve_loss_family("sao").parse_driver_options(native_arguments(flags))
    assert (taken.lambda_alpha, taken.length_adaptive_lambda, left) == (1.5, True, [])
