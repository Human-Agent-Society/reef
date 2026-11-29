"""The minimal recipe: its example deployment loads as ``reef serve`` loads it, and reported runs become one job.

The tests need no GPU and no Tinker account. They also keep the recipe guide's code blocks identical to the files.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from recipes.minimal import MinimalRecipe
from reef.api.assembly import _recipe_owned_settings
from reef.api.training import training_recipe_config
from reef.cli import main as cli_main
from reef.core import AgentRecord, RequestType
from reef.core.job_data import TrajectorySample
from reef.deploy import orchestrator
from reef.deploy.config_utils import load_config
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.service_config import service_config_from_mapping
from reef.recipe import Recipe, load_recipe
from reef.recipe.registry import recipe_class_for
from reef.samples import ReportSamples
from reef.train import PipelineContext
from reef.train.objectives import NO_RECIPE_OBJECTIVES
from reef.train.pipeline import TrainingPipeline
from reef.train.sample2job import DistillJobData
from reef.train.slime_backend import objectives as slime_objectives
from reef.train.tinker_backend import objectives as tinker_objectives

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "recipes" / "minimal" / "recipe.py"
EXAMPLE = REPO_ROOT / "recipes" / "minimal" / "examples" / "tinker" / "serve.yaml"
GUIDE = REPO_ROOT / "docs" / "developer-guide" / "write-a-recipe.rst"
ENVIRONMENT = {"REEF_TOKEN": "test-token", "TINKER_API_KEY": "test-key", "REEF_MINIMAL_STATE_DIR": "/tmp/reef-minimal"}


def code_blocks(source: str, language: str) -> list[str]:
    """The text of each ``.. code:: <language>`` block of an RST page, at any indent, without the block's indent."""
    blocks = []
    for match in re.finditer(rf"^( *)\.\. code:: {language}\n\n", source, re.MULTILINE):
        indent = match.group(1) + "   "
        lines = []
        for line in source[match.end() :].split("\n"):
            if line and not line.startswith(indent):
                break
            lines.append(line.removeprefix(indent))
        blocks.append("\n".join(lines).strip("\n") + "\n")
    return blocks


def example_recipe() -> Recipe:
    """The recipe of the example deployment, loaded as ``reef serve`` loads a weight recipe (``_training_recipe``)."""
    with patch.dict(os.environ, ENVIRONMENT):
        config, _ = resolve_deployment_config(load_config(EXAMPLE, interpolate_env=False), None, EXAMPLE)
        settings = service_config_from_mapping(config)
        recipe_type = recipe_class_for(settings.recipe)
        assert recipe_type is MinimalRecipe
        assert settings.model_path is not None and settings.pipeline_settings is not None
        recipe_config = training_recipe_config(
            recipe_type, _recipe_owned_settings(settings), model_path=settings.model_path
        )
        recipe_config["pipeline"] = dict(settings.pipeline_settings)
        return load_recipe(recipe_type, recipe_config, os.environ)


def call(record_id: str, messages: list[dict[str, Any]], reply: str) -> AgentRecord:
    """One served chat completion of the scenario ``demo``."""
    payload = {
        "model": "Qwen/Qwen3-8B",
        "messages": messages,
        "response": {"choices": [{"message": {"role": "assistant", "content": reply}}]},
    }
    return AgentRecord.create(
        scenario="demo", request_type=RequestType.INFERENCE, payload=payload, agent_record_id=record_id
    )


def report(record_id: str, last_call: str) -> AgentRecord:
    return AgentRecord.create(
        scenario="demo",
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": [last_call]},
        agent_record_id=record_id,
        references=(last_call,),
    )


@pytest.mark.unit
def test_the_recipe_guide_shows_the_recipe_and_its_example_as_they_are() -> None:
    guide = GUIDE.read_text(encoding="utf-8")
    assert RECIPE.read_text(encoding="utf-8") in code_blocks(guide, "python")
    assert EXAMPLE.read_text(encoding="utf-8") in code_blocks(guide, "yaml")


@pytest.mark.unit
def test_reef_serve_print_config_reads_the_example(monkeypatch, tmp_path, capsys) -> None:
    def must_not_run(*args: object, **kwargs: object) -> None:
        pytest.fail("--print-config must not download models or start services")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", must_not_run)
    monkeypatch.setattr(orchestrator, "_Stack", must_not_run)
    monkeypatch.chdir(tmp_path)
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as result:
        cli_main(["serve", "-c", str(EXAMPLE), "--print-config"])
    assert result.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    assert "  recipe.implementation = recipes.minimal.recipe:MinimalRecipe  (file)" in lines
    assert '  pipeline = {"sample2job": {"config": {"job-samples": 4}}}  (file)' in lines


@pytest.mark.unit
def test_the_example_loads_the_built_in_stages_and_the_sft_objective() -> None:
    recipe = example_recipe()

    stages = recipe.stages()
    assert stages.record2sample.plugin_class is ReportSamples
    assert stages.sample2job.plugin_class is DistillJobData
    assert recipe.report_type is None
    assert recipe.parameters_by_kind()["trajectory"] == {"objective": "sft"}
    # Both backends have the objective that the job parameters name.
    assert type(recipe).objectives == {}
    assert slime_objectives.resolve_objective("sft", NO_RECIPE_OBJECTIVES).loss_family == "sft"
    assert tinker_objectives.resolve_objective("sft", NO_RECIPE_OBJECTIVES).loss_family == "sft"


@pytest.mark.unit
def test_each_reported_run_becomes_one_sample_of_an_sft_job() -> None:
    recipe = example_recipe()
    assert isinstance(recipe, MinimalRecipe)
    context = PipelineContext("demo", recipe.report_type, job_parameters=recipe.parameters_by_kind())
    pipeline: TrainingPipeline = recipe.stages().build(context)
    job_samples = pipeline.sample2job.job_samples
    assert job_samples == 4

    for run in range(job_samples):
        question = {"role": "user", "content": f"What is {run} + {run}?"}
        pipeline.push(call(f"run{run}-call1", [question], "Let me add them."))
        follow_up = [
            question,
            {"role": "assistant", "content": "Let me add them."},
            {"role": "user", "content": "Go on."},
        ]
        pipeline.push(call(f"run{run}-call2", follow_up, str(2 * run)))
        if run < job_samples - 1:
            assert not pipeline.ready(job_samples)
        pipeline.push(report(f"run{run}-report", f"run{run}-call2"))

    data = pipeline.build_job_data(job_samples)

    assert len(data.samples) == job_samples
    first = data.samples[0]
    assert isinstance(first, TrajectorySample)
    # The sample holds both calls of the run; each reply of the served model is an agent step.
    assert first.source_agent_record_ids == ("run0-call1", "run0-call2", "run0-report")
    replies = [step["message"] for step in first.trajectory["steps"] if step["source"] == "agent"]
    assert replies == ["Let me add them.", "0"]
    assert pipeline.sample2job.job_parameters(data) == {"objective": "sft"}
