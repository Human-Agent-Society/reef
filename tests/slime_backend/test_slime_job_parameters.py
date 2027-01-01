"""The shape of a Slime job's parameters and its JSON Schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jsonschema
import pytest

from reef.train.learning_rate import LearningRateSchedule
from reef.train.slime_backend.dataset import DatasetSettings
from reef.train.slime_backend.parameters import SlimeJobParameters, slime_parameters_schema
from reef.train.step_scheduling import StepScheduling
from reef.train.task_rollouts import HarborSettings

SCHEDULE = {"name": "warmup", "peak_learning_rate": 1e-5, "warmup_steps": 2}
HARBOR = {
    "sandbox": "docker",
    "concurrency": 3,
    "agent": {"name": "pi"},
    "agent_host": "host.docker.internal",
    "verifier_timeout_reward": None,
    "scaffold_tolerance": 2,
}


def test_the_parameters_of_a_task_job_parse_into_their_typed_value() -> None:
    parameters = SlimeJobParameters.from_parameters(
        {
            "objective": "sft",
            "learning_rate_schedule": SCHEDULE,
            "scheduling": {"shuffle": True},
            "save_interval": 2,
            "harbor": HARBOR,
        }
    )
    assert parameters == SlimeJobParameters(
        "sft",
        LearningRateSchedule("warmup", 1e-5, warmup_steps=2),
        StepScheduling(shuffle=True),
        2,
        None,
        HarborSettings(**HARBOR),
    )


def test_a_job_queued_before_the_sandbox_rename_names_its_sandbox_environment() -> None:
    old = {("environment" if key == "sandbox" else key): value for key, value in HARBOR.items()}
    parameters = SlimeJobParameters.from_parameters({"objective": "sft", "harbor": old})
    assert parameters.harbor == HarborSettings(**HARBOR)
    with pytest.raises(ValueError, match="takes no"):
        SlimeJobParameters.from_parameters({"objective": "sft", "harbor": {**HARBOR, "environment": "e2b"}})
    harbor_schema = slime_parameters_schema("task")["properties"]["harbor"]["properties"]
    assert "sandbox" in harbor_schema and "environment" not in harbor_schema


def test_the_parameters_of_a_dataset_job_parse_into_their_typed_value() -> None:
    parameters = SlimeJobParameters.from_parameters(
        {"objective": "slime_dataset", "dataset": {"path": "/d.jsonl", "epochs": 2}}
    )
    assert parameters.dataset == DatasetSettings(Path("/d.jsonl"), 2)
    assert parameters.harbor is None
    assert SlimeJobParameters.from_parameters(
        {"objective": "sft", "harbor": {**HARBOR, "max_failed_fraction": 0.5}}
    ).harbor == HarborSettings(**HARBOR, max_failed_fraction=0.5)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"method": {"objective": "sft"}}, r"accept no parameters \['method'\]"),
        ({"rollout": HARBOR}, r"accept no parameters \['rollout'\]"),
        ({"scheduling": {"unit": "sample"}}, "scheduling parameter must be an object"),
        ({"learning_rate_schedule": {**SCHEDULE, "unknown": 1}}, "unknown or missing fields"),
        ({"save_interval": 0}, "save_interval must be a positive int"),
        ({"load_optimizer_state": "yes"}, "load_optimizer_state must be true, false or null"),
        ({"dataset": {"path": "relative.jsonl"}}, "dataset.path must be an absolute path"),
        ({"dataset": {"path": "/d.jsonl", "shuffle": True}}, "dataset parameter is an object"),
        ({"harbor": {"verifier_timeout_reward": float("inf")}}, "verifier_timeout_reward must be a finite number"),
        ({"harbor": {"max_failed_fraction": 0}}, "max_failed_fraction must be a number between 0 and 1"),
        ({"harbor": {"max_failed_fraction": 1}}, "max_failed_fraction must be a number between 0 and 1"),
        ({"harbor": {"max_failed_fraction": float("nan")}}, "max_failed_fraction must be a number between 0 and 1"),
        ({"harbor": {"max_failed_fraction": float("inf")}}, "max_failed_fraction must be a number between 0 and 1"),
        ({"harbor": {"max_failed_fraction": True}}, "max_failed_fraction must be a number between 0 and 1"),
        ({"harbor": None}, "needs the harbor parameter as an object"),
        ({"harbor": {"n_samples_per_prompt": 4}}, r"harbor parameter takes no \['n_samples_per_prompt'\]"),
        ({"harbor": {"rollouts_per_task": 4}}, r"harbor parameter takes no \['rollouts_per_task'\]"),
        ({"harbor": {"concurrency": 0}}, "concurrency must be an int of at least 1"),
        ({"algorithm_options": ["lambda-alpha"]}, "algorithm_options must map non-empty option names"),
        ({"algorithm_options": {"": 1}}, "algorithm_options must map non-empty option names"),
        ({"algorithm_options": {"lambda-alpha": [1, 2]}}, "to strings, numbers or booleans"),
        ({"algorithm_options": {"lambda-alpha": None}}, "to strings, numbers or booleans"),
        ({"options": ["lr"]}, "options must map Slime flag names"),
        ({"options": {"lr": [1, 2]}}, "options must map Slime flag names"),
        # A job sets only training hyperparameters; the deployment sets the workers' layout and the engines.
        ({"options": {"micro-batch-size": 1}}, r"set micro-batch-size in the deployment's training\.options"),
        ({"options": {"global_batch_size": 4}}, r"set global_batch_size in the deployment's training\.options"),
    ],
)
def test_a_malformed_parameter_is_refused(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SlimeJobParameters.from_parameters({"objective": "sft", **overrides})


def test_the_schema_of_a_kind_says_what_the_parser_takes() -> None:
    for kind in ("trajectory", "task"):
        jsonschema.Draft202012Validator.check_schema(slime_parameters_schema(kind))
    task = jsonschema.Draft202012Validator(slime_parameters_schema("task"))
    trajectory = jsonschema.Draft202012Validator(slime_parameters_schema("trajectory"))

    complete = {
        "objective": "sft",
        "learning_rate_schedule": SCHEDULE,
        "harbor": HARBOR,
        "save_interval": 2,
        "load_optimizer_state": False,
        "algorithm_options": {"lambda-alpha": 0.5, "length-adaptive-lambda": True, "divergence": "jsd"},
        "options": {
            "global-batch-size": 16,
            "lr": "1e-5",
            "use-tis": True,
            "override-opt-param-scheduler": False,
            "use-checkpoint-opt-param-scheduler": True,
        },
    }
    assert task.is_valid(complete)
    parsed = SlimeJobParameters.from_parameters(complete)
    assert parsed.load_optimizer_state is False
    assert parsed.algorithm_options == complete["algorithm_options"]
    assert parsed.options == complete["options"]
    assert SlimeJobParameters.from_parameters({"objective": "sft"}).algorithm_options == {}
    assert SlimeJobParameters.from_parameters({"objective": "sft"}).options == {}
    dataset = {"objective": "slime_dataset", "dataset": {"path": "/d.jsonl", "epochs": 2}, "scheduling": {}}
    assert trajectory.is_valid(dataset)
    SlimeJobParameters.from_parameters(dataset)

    assert not task.is_valid({"objective": "sft"}), "a task job needs harbor"
    assert not trajectory.is_valid({"objective": "sft", "harbor": HARBOR}), "a trajectory job takes no harbor"
    assert not task.is_valid({**complete, "dataset": {"path": "/d.jsonl"}}), "a task job has its samples"
    assert not trajectory.is_valid({"objective": "sft", "method": {}}), "no key but the backend's"
    assert not task.is_valid({**complete, "harbor": {**HARBOR, "unknown": 1}})
    assert not task.is_valid({**complete, "harbor": {"rollouts_per_task": 4}}), "n-samples-per-prompt gives the count"
    assert task.is_valid({"objective": "slime_dataset", "harbor": {}}), "every harbor key has a default"
    assert not trajectory.is_valid({"save_interval": 2}), "a job needs its objective"
    assert not task.is_valid({**complete, "algorithm_options": {"lambda-alpha": [1]}}), "an option is a scalar"
    assert not task.is_valid({**complete, "algorithm_options": {"": 1}}), "an option has a name"
    assert not task.is_valid({**complete, "options": {"micro-batch-size": 1}}), "the deployment sets the layout"
    assert not task.is_valid({**complete, "options": {"lr": [1]}}), "a flag's value is a scalar"
    for fraction, valid in ((0.5, True), (None, True), (0, False), (1, False), (True, False), ("half", False)):
        harbor = {**HARBOR, "max_failed_fraction": fraction}
        assert task.is_valid({"objective": "sft", "harbor": harbor}) == valid, fraction


def test_a_slime_job_refuses_the_step_deadline_of_tinkers_rollouts() -> None:
    parameters = {"objective": "slime_dataset", "harbor": {"step_deadline_seconds": 30}}
    with pytest.raises(ValueError, match=r"the harbor parameter takes no \['step_deadline_seconds'\]"):
        SlimeJobParameters.from_parameters(parameters)
    assert not jsonschema.Draft202012Validator(slime_parameters_schema("task")).is_valid(parameters)
    # Null sets nothing.
    absent = SlimeJobParameters.from_parameters({"objective": "slime_dataset", "harbor": {}})
    null = {"objective": "slime_dataset", "harbor": {"step_deadline_seconds": None}}
    assert SlimeJobParameters.from_parameters(null) == absent
