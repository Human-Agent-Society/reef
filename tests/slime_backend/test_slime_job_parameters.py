"""The shape of a Slime job's parameters and its JSON Schema."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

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


@pytest.mark.property
@given(st.integers(1, 64), st.integers(1, 20), st.booleans(), st.integers(1, 100))
@example(2, 2, True, 3)
def test_job_kinds_accept_their_own_typed_parameters(interval, epochs, shuffle, concurrency):
    common = {"learning_rate_schedule": SCHEDULE, "scheduling": {"shuffle": shuffle}, "save_interval": interval}
    harbor = {**HARBOR, "concurrency": concurrency}
    task = {**common, "objective": "sft", "harbor": harbor}
    dataset = {**common, "objective": "slime_dataset", "dataset": {"path": "/d.jsonl", "epochs": epochs}}
    schedule = LearningRateSchedule("warmup", 1e-5, warmup_steps=2)
    plan = StepScheduling(shuffle=shuffle)
    assert SlimeJobParameters.from_parameters(task) == SlimeJobParameters(
        "sft", schedule, plan, interval, None, HarborSettings(**harbor)
    )
    assert SlimeJobParameters.from_parameters(dataset) == SlimeJobParameters(
        "slime_dataset", schedule, plan, interval, DatasetSettings(Path("/d.jsonl"), epochs), None
    )
    task_schema = jsonschema.Draft202012Validator(slime_parameters_schema("task"))
    trajectory_schema = jsonschema.Draft202012Validator(slime_parameters_schema("trajectory"))
    assert task_schema.is_valid(task) and not task_schema.is_valid({**task, "dataset": dataset["dataset"]})
    assert trajectory_schema.is_valid(dataset) and not trajectory_schema.is_valid(task)


def test_a_job_queued_before_the_sandbox_rename_names_its_sandbox_environment() -> None:
    old = {("environment" if key == "sandbox" else key): value for key, value in HARBOR.items()}
    parameters = SlimeJobParameters.from_parameters({"objective": "sft", "harbor": old})
    assert parameters.harbor == HarborSettings(**HARBOR)
    with pytest.raises(ValueError, match="takes no"):
        SlimeJobParameters.from_parameters({"objective": "sft", "harbor": {**HARBOR, "environment": "e2b"}})
    harbor_schema = slime_parameters_schema("task")["properties"]["harbor"]["properties"]
    assert "sandbox" in harbor_schema and "environment" not in harbor_schema


@pytest.mark.property
@given(st.one_of(st.none(), st.booleans(), st.floats(), st.text(max_size=12)))
@example(0.5)
@example(None)
@example(0)
@example(1)
@example(True)
@example("half")
@example(float("nan"))
@example(float("inf"))
def test_task_failure_budget_matches_the_open_unit_interval(fraction):
    budget = {**HARBOR, "max_failed_fraction": fraction}
    job = {"objective": "sft", "harbor": budget}
    valid = fraction is None or (type(fraction) in (float, int) and 0 < fraction < 1)
    # Non-finite values cannot appear in a JSON document but can arrive via the Python API.
    if not isinstance(fraction, float) or math.isfinite(fraction):
        assert jsonschema.Draft202012Validator(slime_parameters_schema("task")).is_valid(job) is valid
    if valid:
        assert SlimeJobParameters.from_parameters(job).harbor == HarborSettings(**budget)
    else:
        with pytest.raises(ValueError, match="max_failed_fraction must be a number between 0 and 1"):
            SlimeJobParameters.from_parameters(job)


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


@pytest.mark.integration
def test_a_slime_job_refuses_the_step_deadline_of_tinkers_rollouts() -> None:
    parameters = {"objective": "slime_dataset", "harbor": {"step_deadline_seconds": 30}}
    with pytest.raises(ValueError, match=r"the harbor parameter takes no \['step_deadline_seconds'\]"):
        SlimeJobParameters.from_parameters(parameters)
    assert not jsonschema.Draft202012Validator(slime_parameters_schema("task")).is_valid(parameters)
    # Null sets nothing.
    absent = SlimeJobParameters.from_parameters({"objective": "slime_dataset", "harbor": {}})
    null = {"objective": "slime_dataset", "harbor": {"step_deadline_seconds": None}}
    assert SlimeJobParameters.from_parameters(null) == absent
    assert SlimeJobParameters.from_parameters(parameters, is_submitted=True) == absent
    assert parameters["harbor"]["step_deadline_seconds"] == 30


@pytest.mark.parametrize(
    ("job", "unsupported", "supported"),
    [
        ({"objective": "sft"}, "rollout-max-response-len", "critic-lr"),
        ({"objective": "slime_dataset", "harbor": {}}, "critic-steps-per-actor", "rollout-top-k"),
        (
            {"objective": "slime_dataset", "dataset": {"path": "/prompts.jsonl"}},
            "num-critic-only-steps",
            "over-sampling-batch-size",
        ),
    ],
)
def test_options_for_another_kind_warn_at_admission_and_survive_replay(job, unsupported, supported, caplog):
    options = {unsupported: 2, supported: 3, "rollout-temperature": 0.75, "lr": 1e-5}
    submitted = {**job, "options": options.copy()}
    parsed = SlimeJobParameters.from_parameters(submitted)
    assert parsed.options == submitted["options"] == options
    assert unsupported in caplog.text and "will be refused" in caplog.text
    assert all(name not in caplog.text for name in options if name != unsupported)
    caplog.clear()
    assert SlimeJobParameters.from_parameters(submitted, is_submitted=True) == parsed
    assert not caplog.records
    with pytest.raises(ValueError, match="unknown-flag"):
        SlimeJobParameters.from_parameters({**job, "options": {"unknown-flag": 7}})
