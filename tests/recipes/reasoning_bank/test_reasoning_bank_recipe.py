"""The ReasoningBank recipe in the standard form: the class of each service, the example that names only the recipe,
the samples stage, which makes one sample of each recorded run, and one run through every service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.support.harness_jobs import PI_SEED, configured_live, configured_objects, rebuilt_recipe
from tests.support.harness_methods import QueueChat, served_runtime
from tests.support.harness_service import drive_job, harness_dispatcher
from tests.support.samples_service import make_samples

from recipes.reasoning_bank import ReasoningBank, ReasoningBankRecipe, RunSamples
from reef.control.recipe import RecipeConfigError
from reef.control.recipe.config import recipe_config_from_file_layout
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.registry import recipe_class_for
from reef.control.recipe.stages import PipelineSettings
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core import AgentRecord, RequestType
from reef.core.reports import ScoredRolloutReport
from reef.core.trajectory.atif import make_trajectory, source_record_id
from reef.evaluation.harness import NoEvaluationPolicy
from reef.harness.adapters import get_adapter
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.train.harness_backend import Workspace
from reef.train.jobs.traces import TraceJobData

# The recipe file of the example deployment, which the clients' scenario mounts.
EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "reasoning_bank" / "examples" / "recipe.yaml"


def example_file() -> dict[str, Any]:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def recorded_call(record: str, task: str | None, *, calls_tool: bool = False, scenario: str = "s") -> AgentRecord:
    """One recorded model call of ``scenario``: it answers the user prompt ``task``, or a request without a user
    message for None, and it ends with a reply, or with a tool call when ``calls_tool``."""
    message: dict[str, Any] = {"role": "assistant", "content": "my answer"}
    if calls_tool:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
    messages = [{"role": "system", "content": "rules"}]
    if task is not None:
        messages.append({"role": "user", "content": task})
    payload = {"messages": messages, "response": {"choices": [{"message": message}]}}
    return AgentRecord.create(
        scenario=scenario, request_type=RequestType.INFERENCE, payload=payload, agent_record_id=record, created_at=0.0
    )


def test_the_recipe_names_one_class_for_each_service_and_the_example_names_only_the_recipe() -> None:
    declared = (
        ReasoningBankRecipe.report,
        ReasoningBankRecipe.samples,
        ReasoningBankRecipe.jobs,
        ReasoningBankRecipe.algorithm,
        ReasoningBankRecipe.evaluation,
    )
    assert declared == (ScoredRolloutReport, RunSamples, TraceJobData, ReasoningBank, NoEvaluationPolicy)
    # The example names the recipe class, and no class or key that the recipe class fixes.
    file = example_file()
    assert recipe_class_for(file["recipe"]["implementation"]) is ReasoningBankRecipe
    evolution = file["recipe"]["config"]["evolution"]
    assert "module" not in evolution["method"] and "evaluation" not in evolution
    assert "pipeline" not in file and "jobs" not in file["recipe"]
    recipe = load_recipe(ReasoningBankRecipe, recipe_config_from_file_layout(file), {})
    assert isinstance(recipe, ReasoningBankRecipe)
    # control and samples: a report with a score, one sample for each recorded run, and one run for each job.
    assert recipe.report_type is ScoredRolloutReport
    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("s"))
    assert (type(pipeline.samples), type(pipeline.jobs)) == (RunSamples, TraceJobData)
    assert pipeline.jobs.job_samples == 1
    # training: the recipe's method, with the example's config.
    method = configured_objects(recipe).method
    assert type(method) is ReasoningBank and method.settings.max_items_per_trace == 3
    # evaluation: every valid tree is kept.
    assert recipe.evaluation_settings.policy == "none" and recipe.publication_policy() is NoEvaluationPolicy


def test_a_deployment_may_name_the_stage_of_reported_runs_and_no_other_method() -> None:
    reported = recipe_config_from_file_layout(
        {**example_file(), "pipeline": {"samples": {"module": "reef.samples.reports:ReportSamples"}}}
    )
    assert load_recipe(ReasoningBankRecipe, reported, {}).stages().samples.plugin_class is ReportSamples
    # The method keeps its name in the package, so a deployment may still name it.
    named = recipe_config_from_file_layout(example_file())
    named["evolution"]["method"]["module"] = "recipes.reasoning_bank:ReasoningBank"
    assert type(configured_objects(load_recipe(ReasoningBankRecipe, named, {})).method) is ReasoningBank
    other = recipe_config_from_file_layout(example_file())
    other["evolution"]["method"] = "tests.support.harness_jobs:IdleMethod"
    with pytest.raises(RecipeConfigError, match="ReasoningBankRecipe runs the method ReasoningBank"):
        load_recipe(ReasoningBankRecipe, other, {})


def test_each_call_that_ends_a_run_is_one_sample_and_one_job_as_the_method_reads_a_run(tmp_path: Path) -> None:
    calls = [
        recorded_call("i1", "fix the parser", calls_tool=True),
        recorded_call("i2", "fix the parser"),
        recorded_call("i3", None),
        recorded_call("i4", "sum the column"),
    ]
    stages = PipelineSettings.from_setting(None, spec=ReasoningBankRecipe.pipeline_spec(), environ={})
    processor = TrainingPipeline.of(stages, PipelineContext("s"))
    for call in calls:
        processor.push(call)
    # A call that ends with a tool call, and a call without a user prompt, make no sample. Each run is one job.
    made = []
    while processor.ready(1):
        data = processor.build_job_data(1)
        made.append([source_record_id(sample) for sample in data.samples])
        processor.acknowledge(data.data_id)
    assert made == [["i2"], ["i4"]]
    # The method reads the same calls as runs when a job holds every call, as with InferenceSamples.
    workspace = Workspace.create(
        tmp_path / "step",
        history_dir=tmp_path / "history",
        step=1,
        tree=PI_SEED,
        descriptor=get_adapter("pi"),
        tasks=(),
        repeats=0,
        task_directories=False,
        samples=[make_trajectory((call,)) for call in calls],
    )
    runs = ReasoningBank.from_config({}).runs_of(workspace.traces())
    assert [trace.record for trace in runs] == ["i2", "i4"]


def test_one_recorded_run_goes_through_every_service_and_publishes_its_memory_item_as_a_skill(tmp_path: Path) -> None:
    config = recipe_config_from_file_layout(example_file())
    config["evolution"]["method"]["config"].update(judge_model="judge", extract_model="extract")
    judge = QueueChat(json.dumps({"reason": "the tests fail", "outcome": "failure"}))
    item = {"title": "Run the tests", "description": "Use when you fix code.", "content": "- Run them."}
    extractor = QueueChat(json.dumps({"items": [item]}))
    recipe = load_recipe(ReasoningBankRecipe, config, {})
    recipe, live = rebuilt_recipe(
        recipe,
        configured_live(
            recipe, LiveObjects(runtime=served_runtime()), harness={"state_dir": str(tmp_path / "harness")}
        ),
        models={"judge": judge, "extract": extractor},
    )
    dispatcher = harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)
    try:
        scenario = dispatcher.get_or_create_scenario("demo")
        for call in (
            recorded_call("i1", "fix the parser", calls_tool=True, scenario="demo"),
            recorded_call("i2", "fix the parser", scenario="demo"),
        ):
            scenario.records.append_result(call)
        # samples: the call that ends the run is the one sample. control: that one run is the data of one job.
        make_samples(scenario)
        step = drive_job(scenario)
        # training: the job labels the run with the judge, and writes the extractor's item as a skill.
        notes = step.metrics["method_notes"]
        assert (notes["traces"], notes["runs"], notes["judged"], notes["added"]) == (1, 1, 1, ["run-the-tests"])
        assert (len(judge.prompts), len(extractor.prompts)) == (1, 1)
        assert list(step.metrics["patch"]) == ["skills/rb-run-the-tests/SKILL.md"]
        # evaluation: the tree is kept without a task run.
        assert (step.metrics["selected"], step.metrics["selection"]["policy"]) == (True, "none")
        assert step.metrics["evaluation_task_count"] == 0
        assert scenario.next_commit() is None
    finally:
        dispatcher.close()
