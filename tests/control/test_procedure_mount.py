"""A recipe names its procedure in ``pipeline.procedure``, and control runs it in the trainer's pipeline."""

import pytest
from tests.support.procedures import ListedSteps

from reef.control.recipe import Recipe
from reef.control.recipe.channel import stages_from_json, stages_json
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.interface import CallFinished, ProcessTrajectories, StartEvaluation
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.procedure import StepRunner
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.plugins import PluginConfigError
from reef.samples.context import PipelineContext

EVALUATE = {"kind": "evaluate", "request": {"artifact_id": "a0", "task_names": ["add"]}}
PROCESS = {"kind": "process", "request": {"evaluation_id": "e1", "steps": []}}
PROCEDURE = {
    "protocol": "reef.recipe/v1",
    "entrypoint": "tests.support.procedures:ListedSteps.run",
    "config": {"steps": [EVALUATE, PROCESS]},
}


def stages_with(procedure: object) -> PipelineSettings:
    return PipelineSettings.from_setting({"procedure": procedure}, spec=PipelineSpec(), environ={})


@pytest.mark.unit
def test_a_pipeline_runs_the_procedure_that_its_recipe_names() -> None:
    pipeline = TrainingPipeline.of(stages_with(PROCEDURE), PipelineContext("s"))
    assert isinstance(pipeline.recipe, StepRunner) and isinstance(pipeline.recipe.procedure, ListedSteps)
    assert pipeline.facts.commands == {"retry", "stop", "restart"}
    assert pipeline.samples is pipeline.recipe.inner.samples, "control still reads the stage classes of the recipe"
    calls = RecipeCalls()
    pipeline.use_recipe_calls(calls)

    pipeline.produce()
    assert pipeline.background_jobs_running(), "control comes back for the end of the step without a new record"
    evaluation = calls.submitted.get_nowait()
    assert evaluation == RecipeCall("s", "", StartEvaluation("step-0-0", EVALUATE["request"]))
    calls.deliver(evaluation, CallFinished("step-0-0", result={"evaluation_id": "e1", "mean_score": 1.0}))
    pipeline.produce()
    processing = calls.submitted.get_nowait()
    assert processing == RecipeCall("s", "", ProcessTrajectories("step-1-0", PROCESS["request"]))
    calls.deliver(processing, CallFinished("step-1-0", error="this deployment has no trajectory processor"))
    pipeline.produce()

    status = pipeline.recipe.status()["procedure"]
    assert (status["status"], status["reason"]) == ("paused", "this deployment has no trajectory processor")
    assert pipeline.queries.state("procedure") == status, "the procedure's state is the recipe's stored state"
    pipeline.give_command("stop", {})
    assert pipeline.queries.state("procedure")["status"] == "stopped"
    assert not pipeline.background_jobs_running()
    assert calls.submitted.empty()


@pytest.mark.unit
def test_a_pipeline_without_a_procedure_runs_the_recipe_of_its_stage_classes() -> None:
    pipeline = TrainingPipeline.of(stages_with(None), PipelineContext("s"))
    assert not isinstance(pipeline.recipe, StepRunner) and pipeline.facts.commands == frozenset()


@pytest.mark.unit
def test_the_procedure_goes_to_a_recipe_in_its_own_process_with_the_stages() -> None:
    stages = stages_with(PROCEDURE)
    read = stages_from_json(stages_json(stages))
    assert read.procedure == stages.procedure and read.procedure is not None
    assert stages_from_json(stages_json(stages_with(None))).procedure is None


@pytest.mark.unit
def test_a_pipeline_refuses_a_procedure_that_is_no_procedure_class_or_whose_config_it_refuses() -> None:
    with pytest.raises(PluginConfigError, match=r"pipeline\.procedure"):
        stages_with({"module": "reef.samples:NoSamples"})
    with pytest.raises(PluginConfigError, match="unknown key"):
        PipelineSettings.from_setting({"procedures": PROCEDURE}, spec=PipelineSpec(), environ={})
    refused = stages_with(
        {
            "protocol": "reef.recipe/v1",
            "entrypoint": "tests.support.procedures:ListedSteps.run",
            "config": {"rounds": 3},
        }
    )
    with pytest.raises(PluginConfigError, match="a list of"):
        TrainingPipeline.of(refused, PipelineContext("s"))


@pytest.mark.unit
def test_a_recipe_mounts_the_rounds_procedure_by_its_reference() -> None:
    config = {
        "start_artifact_id": "a0",
        "rollout": {"task_names": ["add"]},
        "score": {"task_names": ["sum"]},
        "harness": {"name": "terminus-2"},
    }
    stages = stages_with(
        {"protocol": "reef.recipe/v1", "entrypoint": "reef.control.recipe.rounds:Rounds.run", "config": config}
    )
    pipeline = TrainingPipeline.of(stages, PipelineContext("s"))
    calls = RecipeCalls()
    pipeline.use_recipe_calls(calls)
    pipeline.produce()
    scoring = calls.submitted.get_nowait()
    assert scoring.decision == StartEvaluation(
        "step-0-0",
        {"artifact_id": "a0", "harness": {"name": "terminus-2"}, "task_names": ["sum"], "rollouts_per_task": 1},
    )
    assert pipeline.recipe.status()["procedure"]["procedure"]["phase"] == "base"
    with pytest.raises(PluginConfigError, match="share the tasks add"):
        bad = {**config, "score": {"task_names": ["add"]}}
        TrainingPipeline.of(
            stages_with(
                {"protocol": "reef.recipe/v1", "entrypoint": "reef.control.recipe.rounds:Rounds.run", "config": bad}
            ),
            PipelineContext("s"),
        )


@pytest.mark.unit
@pytest.mark.parametrize("data", [{}, {"training_mode": "manual"}, {"training-mode": "manual"}])
def test_a_recipe_with_a_procedure_runs_manual(data: dict[str, str]) -> None:
    recipe = load_recipe(Recipe, {"data": data, "pipeline": {"procedure": PROCEDURE}}, {})
    assert recipe.training_mode == "manual"
    assert load_recipe(Recipe, {"data": data}, {}).training_mode == ("manual" if data else "auto")


@pytest.mark.unit
def test_a_recipe_with_a_procedure_refuses_auto() -> None:
    with pytest.raises(RecipeConfigError, match=r"pipeline\.procedure runs training_mode manual"):
        load_recipe(Recipe, {"data": {"training_mode": "auto"}, "pipeline": {"procedure": PROCEDURE}}, {})
    with pytest.raises(ValueError, match=r"pipeline\.procedure runs training_mode manual"):
        Recipe(pipeline_stages=stages_with(PROCEDURE))
