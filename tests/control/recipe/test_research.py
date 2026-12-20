"""Compare training candidates through the installed recipes and the real parent and child run loop."""

from typing import Any

import pytest
from tests.support.procedures import NoRecipe, StateOnly

from reef.control.recipe.base import Recipe
from reef.control.recipe.history import action_json
from reef.control.recipe.interface import CallFinished, CommandGiven, JobEnded, RequestTraining, StartEvaluation
from reef.control.recipe.program import advance
from reef.control.recipe.research import AutoResearcher, TrainAndScore
from reef.control.recipe.run_state import RunSettings
from reef.control.recipe.runs import StepRunner
from reef.core.plugins import PluginConfigError
from reef.protocol.base import JsonValue
from reef.protocol.recipe import RunRecipe, Step
from reef.protocol.training.job_data import JobOutcome

pytestmark = pytest.mark.unit

EVALUATION: dict[str, JsonValue] = {
    "harness": {"name": "terminus-2"},
    "task_names": ["holdout"],
    "rollouts_per_task": 2,
    "max_concurrent_rollouts": 1,
}
RESEARCH = {"candidates": ["small", "large"], "evaluation": EVALUATION}


def evaluated(artifact: str, score: float) -> dict[str, JsonValue]:
    return {
        "evaluation_id": f"score-{artifact}",
        "mean_score": score,
        "evaluation": {"scores": [{"task": "holdout", "scores": [score, score]}]},
    }


@pytest.mark.parametrize(
    ("target", "scores", "winner"),
    [
        (None, [0.25, 0.75, 0.5], 1),
        (None, [0.5, 0.25, 0.5], 0),
        (None, [-1.0, -0.5, 0.0], 2),
        (0.0, [0.0], 0),
        (0.75, [0.25, 0.75], 1),
    ],
)
def test_the_same_start_and_evaluation_apply_to_every_candidate_until_the_target(
    target: float | None, scores: list[float], winner: int
) -> None:
    settings = {**RESEARCH, **({} if target is None else {"target_score": target})}
    recipes = {
        "research": {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe.research:AutoResearcher.run",
            "config": settings,
        }
    }
    for name, rate in (("small", 0.00001), ("large", 0.00002)):
        recipes[name] = {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe.research:TrainAndScore.run",
            "config": {"sets": [{"name": "s1"}], "parameters": {"learning_rate": rate}},
        }
    catalog = RunSettings.from_config(
        {"recipes": recipes, "entrypoints": ["research"], "kinds": ["train", "evaluate"], "isolated_training": True}
    )
    runner = StepRunner(NoRecipe(), catalog)
    control = StateOnly()
    start = CommandGiven("run", {"name": "research", "request_id": "study", "inputs": {"start": "m0"}})
    decisions = control.give(runner, start)
    names = [None, "small", "large"]
    expected = []
    for number, score in enumerate(scores):
        artifact = f"m{number}"
        if number:
            [train] = decisions
            assert isinstance(train, RequestTraining)
            assert train.request == {
                "text": "Train one research candidate",
                "session": "",
                "artifact_id": "",
                "train_from": "m0",
                "sets": [{"name": "s1"}],
                "parameters": {"learning_rate": 0.00001 if number == 1 else 0.00002},
                "isolated": True,
            }
            request = f"request-{number}"
            assert control.give(runner, CallFinished(train.call_id, result={"request_id": request})) == []
            job = f"job-{number}"
            decisions = control.give(runner, JobEnded(job, JobOutcome(job, "tinker", "finished"), request, artifact))
        [evaluation] = decisions
        assert isinstance(evaluation, StartEvaluation)
        assert evaluation.request == {**EVALUATION, "artifact_id": artifact}
        result = evaluated(artifact, score)
        decisions = control.give(runner, CallFinished(evaluation.call_id, result=result))
        expected.append(
            {
                "recipe": names[number],
                "artifact_id": artifact,
                "evaluation_id": result["evaluation_id"],
                "mean_score": score,
            }
        )
    assert decisions == []
    state: Any = runner.status()["procedure"]
    runs = state["procedure"]["runs"]
    assert [run["name"] for run in runs] == ["research", *names[1 : len(scores)]]
    assert all(run["status"] == "finished" for run in runs)
    assert runs[0]["result"] == {**expected[winner], "results": expected}


@pytest.mark.parametrize(
    "change",
    [
        {"candidates": []},
        {"candidates": ["small", "small"]},
        {"candidates": [" "]},
        {"target_score": True},
        {"target_score": float("inf")},
        {"target_score": None},
        {"evaluation": {**EVALUATION, "artifact_id": "override"}},
        {"evaluation": {**EVALUATION, "task_names": []}},
        {"evaluation": {**EVALUATION, "rollouts_per_task": False}},
        {"evaluation": {**EVALUATION, "harness": {}}},
        {"unknown": 5},
    ],
)
def test_invalid_studies_fail_at_configuration(change: dict[str, Any]) -> None:
    with pytest.raises(PluginConfigError):
        AutoResearcher.from_config({**RESEARCH, **change})


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"sets": [{"name": "s"}, {"name": "s"}]},
        {"sets": [{"name": "s"}], "train_from": "override"},
        {"sets": [{"name": "s"}], "parameters": []},
    ],
)
def test_invalid_training_candidates_fail_at_configuration(config: dict[str, Any]) -> None:
    with pytest.raises(PluginConfigError):
        TrainAndScore.from_config(config)


def test_validate_inputs_before_spending_any_training_budget() -> None:
    child = TrainAndScore.from_config({"sets": [{"name": "s"}]})
    with pytest.raises(ValueError, match="start"):
        advance(child, {"evaluation": EVALUATION}, [])
    with pytest.raises(ValueError, match="evaluation"):
        advance(child, {"start": "m0"}, [])


@pytest.mark.parametrize(
    "change",
    [
        {"mean_score": None},
        {"mean_score": False},
        {"mean_score": 0.7},
        {"evaluation": {"scores": [{"task": "holdout", "scores": [0.5, "failed"]}]}},
        {"evaluation": {"scores": [{"task": "holdout", "scores": [0.5]}]}},
        {"evaluation": {"scores": [{"task": "other", "scores": [0.5, 0.5]}]}},
    ],
)
def test_unusable_baseline_never_launches_a_child(change: dict[str, JsonValue]) -> None:
    action = action_json(Step("evaluate", {**EVALUATION, "artifact_id": "m0"}))
    with pytest.raises(ValueError, match=r"mean_score|every requested task"):
        advance(
            AutoResearcher.from_config(RESEARCH),
            {"start": "m0"},
            [{"action": action, "result": {**evaluated("m0", 0.5), **change}}],
        )


@pytest.mark.parametrize("bad", [None, True, "0.75", [], {}])
def test_invalid_child_mean_cannot_win_or_trigger_early_stopping(bad: JsonValue) -> None:
    history: list[dict[str, JsonValue]] = [
        {"action": action_json(Step("evaluate", {**EVALUATION, "artifact_id": "m0"})), "result": evaluated("m0", 0.5)},
        {
            "action": action_json(RunRecipe("small", {"start": "m0", "evaluation": EVALUATION})),
            "result": {"artifact_id": "m1", "evaluation_id": "score-m1", "mean_score": bad},
        },
    ]
    with pytest.raises(ValueError, match="mean_score"):
        advance(AutoResearcher.from_config(RESEARCH), {"start": "m0"}, history)


def test_the_parent_scores_a_plain_weight_recipe_on_the_baseline_tasks() -> None:
    assert issubclass(AutoResearcher, Recipe) and issubclass(TrainAndScore, Recipe)
    catalog = RunSettings.from_config(
        {
            "recipes": {
                "research": {
                    "protocol": "reef.recipe/v1",
                    "entrypoint": "reef.control.recipe.research:AutoResearcher.run",
                    "config": {"candidates": ["fit"], "evaluation": EVALUATION, "sets": [{"name": "s1"}]},
                },
                "fit": {
                    "protocol": "reef.recipe/v1",
                    "entrypoint": "reef.control.recipe:WeightTrainingRecipe.run",
                    "config": {"job_parameters": {"objective": "sft", "learning_rate": 0.0002}},
                },
            },
            "entrypoints": ["research"],
            "kinds": ["train", "evaluate"],
            "isolated_training": True,
        }
    )
    runner = StepRunner(NoRecipe(), catalog)
    control = StateOnly()
    [baseline] = control.give(
        runner, CommandGiven("run", {"name": "research", "request_id": "r", "inputs": {"start": "m0"}})
    )
    assert isinstance(baseline, StartEvaluation)
    [train] = control.give(runner, CallFinished(baseline.call_id, result=evaluated("m0", 0.4)))
    assert isinstance(train, RequestTraining)
    assert train.request["isolated"] is True
    assert train.request["train_from"] == "m0" and train.request["sets"] == [{"name": "s1"}]
    assert train.request["parameters"] == {"objective": "sft", "learning_rate": 0.0002}
    assert control.give(runner, CallFinished(train.call_id, result={"request_id": "req"})) == []
    [followup] = control.give(runner, JobEnded("j", JobOutcome("j", "tinker", "finished"), "req", "m1"))
    assert isinstance(followup, StartEvaluation)
    assert followup.request == {**baseline.request, "artifact_id": "m1"}
    assert control.give(runner, CallFinished(followup.call_id, result=evaluated("m1", 0.9))) == []
    state: Any = runner.status()["procedure"]
    parent, child = state["procedure"]["runs"]
    assert child["result"] == {"artifact_id": "m1", "job_id": "j"}
    assert parent["result"]["recipe"] == "fit"
    assert parent["result"]["mean_score"] == 0.9


def test_a_run_can_supply_the_shared_sets_once() -> None:
    inputs: dict[str, JsonValue] = {"start": "m0", "sets": [{"name": "s1"}]}
    action = action_json(Step("evaluate", {**EVALUATION, "artifact_id": "m0"}))
    history: list[dict[str, JsonValue]] = [{"action": action, "result": evaluated("m0", 0.25)}]
    assert advance(AutoResearcher.from_config(RESEARCH), inputs, history) == RunRecipe(
        "small", {"start": "m0", "sets": [{"name": "s1"}], "evaluation": EVALUATION}
    )
    with pytest.raises(ValueError, match="supply sets once"):
        advance(AutoResearcher.from_config({**RESEARCH, "sets": [{"name": "configured"}]}), inputs, [])
