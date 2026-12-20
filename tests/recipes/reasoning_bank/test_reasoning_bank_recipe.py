"""The ReasoningBank example's recipe file: the harness recipe with the built-in method reasoning_bank, the samples
stage that makes one sample of each recorded run, and one run through every service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from tests.support.harness_jobs import configured_live, configured_objects, rebuilt_recipe
from tests.support.harness_methods import QueueChat, served_runtime
from tests.support.harness_service import drive_job, harness_dispatcher
from tests.support.samples_service import make_samples

from reef.control.recipe.config import recipe_config_from_file_layout
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.registry import recipe_class_for
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.reports import ScoredRolloutReport
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.samples.traces import FinishedRunSamples
from reef.train.harness_backend.methods.reasoning_bank import ReasoningBank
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


def test_the_example_names_the_method_the_samples_stage_and_the_policy() -> None:
    file = example_file()
    assert recipe_class_for(file["recipe"]["implementation"]) is HarnessEvolutionRecipe
    evolution = file["recipe"]["config"]["evolution"]
    assert evolution["method"]["module"] == "reasoning_bank" and evolution["evaluation"] == {"policy": "none"}
    assert file["pipeline"] == {"samples": {"module": "reef.plugins.samples:FinishedRunSamples"}}
    assert "jobs" not in file["recipe"]
    recipe = load_recipe(HarnessEvolutionRecipe, recipe_config_from_file_layout(file), {})
    # control and samples: a report with a score, one sample for each recorded run, and one run for each job.
    assert recipe.report_type is ScoredRolloutReport
    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("s"))
    assert (type(pipeline.samples), type(pipeline.jobs)) == (FinishedRunSamples, TraceJobData)
    assert pipeline.jobs.job_samples == 1
    # training: the built-in method, with the example's config.
    method = configured_objects(recipe).method
    assert type(method) is ReasoningBank and method.settings.max_items_per_trace == 3
    assert method.settings.max_items == 50
    # evaluation: every valid tree is kept, and no task runs.
    assert recipe.evaluation_settings.policy == "none" and recipe.publication_policy() is None
    assert configured_objects(recipe).scorer is None


def test_a_deployment_may_name_the_stage_of_reported_runs_and_the_method_by_its_class() -> None:
    reported = recipe_config_from_file_layout(
        {**example_file(), "pipeline": {"samples": {"module": "reef.plugins.samples:ReportSamples"}}}
    )
    assert load_recipe(HarnessEvolutionRecipe, reported, {}).stages().samples.plugin_class is ReportSamples
    # The method's class, by its reference, is the same method as its built-in name.
    named = recipe_config_from_file_layout(example_file())
    named["evolution"]["method"]["module"] = "reef.train.harness_backend.methods.reasoning_bank:ReasoningBank"
    assert type(configured_objects(load_recipe(HarnessEvolutionRecipe, named, {})).method) is ReasoningBank


def test_one_recorded_run_goes_through_every_service_and_publishes_its_memory_item_as_a_skill(tmp_path: Path) -> None:
    config = recipe_config_from_file_layout(example_file())
    config["evolution"]["method"]["config"].update(judge_model="judge", extract_model="extract")
    judge = QueueChat(json.dumps({"reason": "the tests fail", "outcome": "failure"}))
    item = {"title": "Run the tests", "description": "Use when you fix code.", "content": "- Run them."}
    extractor = QueueChat(json.dumps({"items": [item]}))
    recipe = load_recipe(HarnessEvolutionRecipe, config, {})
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
