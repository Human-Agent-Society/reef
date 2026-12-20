"""One named weight recipe requests one job with its configured algorithm on the mounted trainer."""

from typing import Any

import pytest

from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.context import Invocation
from reef.control.recipe.history import action_json
from reef.control.recipe.program import RunResult, advance
from reef.core.training_request import TrainingRequest
from reef.core.values import JsonValue
from reef.protocol.recipe import Step
from reef.protocol.training.job_data import SampleKind
from reef.train.jobs.generated_tasks import GeneratedTaskJobData
from reef.train.objectives import WeightAlgorithm, class_reference

pytestmark = pytest.mark.unit
INPUTS: dict[str, JsonValue] = {"start": "a0", "sets": [{"name": "one"}, {"name": "two"}]}


class TinkerMethod(WeightAlgorithm):
    backend = "tinker"
    name = "method"


class CustomRecipe(WeightTrainingRecipe):
    algorithm = TinkerMethod


class TaskRecipe(WeightTrainingRecipe):
    jobs = GeneratedTaskJobData
    algorithm = "method"


def test_a_weight_recipe_runs_its_own_objective_and_returns_only_the_completed_job_and_artifact() -> None:
    recipe = WeightTrainingRecipe.from_config({"job-parameters": {"objective": "sft", "learning_rate": 0.0001}})
    action = advance(recipe, INPUTS, [])
    assert isinstance(action, Step) and action.kind == "train"
    request = TrainingRequest.from_json(action.request)
    assert request.train_from == "a0"
    assert action.request["sets"] == INPUTS["sets"] and "samples" not in action.request
    assert request.parameters == {"objective": "sft", "learning_rate": 0.0001}
    assert "isolated" not in action.request
    result: dict[str, JsonValue] = {"request_id": "r", "job_id": "j", "artifact_id": "a1", "metrics": {"loss": 1.2}}
    history: list[dict[str, JsonValue]] = [{"action": action_json(action), "result": result}]
    assert advance(recipe, INPUTS, history) == RunResult({"job_id": "j", "artifact_id": "a1"})
    with pytest.raises(ValueError, match="training artifact_id"):
        advance(recipe, INPUTS, [{"action": action_json(action), "result": {"job_id": "j"}}])


def test_only_the_installed_backend_selects_the_algorithm_class_and_options() -> None:
    recipe = CustomRecipe(algorithm_options={"max-artifact-lag": 1, "temperature": 0.7})
    context = Invocation(INPUTS, algorithm_backend="tinker")
    action = advance(recipe, context, [])
    assert isinstance(action, Step)
    assert action.request["parameters"] == {
        "objective": class_reference(TinkerMethod),
        "algorithm_options": {"temperature": 0.7},
    }
    with pytest.raises(ValueError, match="none for slime"):
        advance(recipe, Invocation(INPUTS, algorithm_backend="slime"), [])


def test_a_full_request_can_select_trajectory_sets_without_guessing_the_kind() -> None:
    recipe = WeightTrainingRecipe(job_parameters={"objective": "sft"}, job_parameter_kinds=("trajectory",))
    inputs: dict[str, JsonValue] = {
        "request": {"text": "Fit the examples", "train_from": "a", "sets": [{"name": "x"}]}
    }
    action = advance(recipe, inputs, [])
    assert isinstance(action, Step) and action.kind == "train"
    assert action.request["text"] == "Fit the examples"
    assert action.request["sets"] == [{"name": "x"}]
    assert action.request["train_from"] == "a"
    assert action.request["parameters"] == {"objective": "sft"}
    with pytest.raises(ValueError, match="task trainer"):
        advance(recipe, Invocation(inputs, sample_kind="task"), [])


@pytest.mark.parametrize("kind", ["task", "trajectory"])
def test_a_known_kind_uses_exactly_its_parameters(kind: SampleKind) -> None:
    recipe = WeightTrainingRecipe(job_parameters={"objective": "method"}, job_parameter_kinds=(kind,))
    inputs: dict[str, JsonValue] = {"start": "a0", "sets": [{"benchmark" if kind == "task" else "name": "new"}]}
    action = advance(recipe, Invocation(inputs, sample_kind=kind), [])
    assert isinstance(action, Step) and action.request["sets"] == inputs["sets"]
    assert action.request["parameters"] == {"objective": "method"}
    other: SampleKind = "task" if kind == "trajectory" else "trajectory"
    with pytest.raises(ValueError, match="trainer cannot train"):
        advance(recipe, Invocation(inputs, sample_kind=other), [])
    assert advance(recipe, inputs, []) == action


def test_a_task_recipe_requires_a_task_only_trainer() -> None:
    recipe = TaskRecipe()
    inputs: dict[str, JsonValue] = {"start": "a0", "sets": [{"benchmark": "train"}]}
    action = advance(recipe, Invocation(inputs, sample_kind="task"), [])
    assert isinstance(action, Step) and action.request["parameters"] == {"objective": "method"}
    with pytest.raises(ValueError, match="task-only"):
        advance(recipe, INPUTS, [])


def test_a_recipe_must_supply_its_own_objective() -> None:
    with pytest.raises(ValueError, match="objective"):
        advance(WeightTrainingRecipe(), INPUTS, [])


@pytest.mark.parametrize(
    "invalid",
    [
        {"samples": ["s"]},
        {"start": "a", "samples": []},
        {"start": "a", "samples": ["s", "s"]},
        {**INPUTS, "sample_ids": ["override"]},
        {**INPUTS, "objective": "override"},
        {**INPUTS, "sample_kind": "task"},
        {**INPUTS, "algorithm_backend": "override"},
        {"start": "a0", "samples": ["one"], "request": {"samples": ["other"], "train_from": "a"}},
        {"request": {"train_from": "a"}},
        {"request": {"samples": ["s"], "train_from": "a", "parameters": {"objective": "other"}}},
        {"request": {"samples": ["s"], "train_from": "a", "isolated": False}},
        {"request": {"sets": [], "train_from": "a"}},
    ],
)
def test_ambiguous_unpinned_or_overriding_training_inputs_are_rejected(invalid: dict[str, Any]) -> None:
    recipe = WeightTrainingRecipe(job_parameters={"objective": "sft"})
    with pytest.raises(ValueError):
        advance(recipe, invalid, [])
