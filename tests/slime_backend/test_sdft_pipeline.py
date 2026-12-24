"""The ``sdft`` algorithm from its samples class to Slime: the demonstration composition, the recipe file and the
Slime wire payload.

Everything here is torch/ray free so it runs in the minimal CI gate; the
shared processor is covered in ``test_distill_stage.py`` and the tensor
kernels in ``test_distill_parity.py``. The samples class renders
nothing; ``CharTemplate`` stands in for the training component's chat template
to check the teacher sequence the component renders from a sample.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from tests.support.recipe_files import SDFT_MOUNT, mounted_recipe

from tests.support.records import teacher_context_report
from reef.config.training import training_recipe_config
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.plugins import PluginConfigError
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.trajectory.atif import source_record_id
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.distill import DEFAULT_CONTEXT_TEMPLATE, DemonstrationSamples, DemonstrationSettings
from reef.samples.student_call import student_call
from reef.train.jobs.distill import DistillJobData
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm

#: The built-in name of the SDFT algorithm on Slime: each job's objective, and the workers' loss family.
SDFT = "sdft"

QUESTION = "What is the boiling point of water?"
REPLY = "About 90 degrees."
TOOLS = [
    {
        "type": "function",
        "function": {"name": "lookup", "description": "Look up a fact.", "parameters": {"type": "object"}},
    }
]


def inference_record(
    agent_record_id: str, *, messages: list[dict[str, Any]] | None = None, tools: list[dict[str, Any]] | None = None
) -> AgentRecord:
    """A served call: the request and the reply, with no training tensors."""
    payload: dict[str, Any] = {
        "messages": messages or [{"role": "user", "content": QUESTION}],
        "tools": TOOLS if tools is None else tools,
        "response": {"choices": [{"message": {"role": "assistant", "content": REPLY}}]},
    }
    return AgentRecord.create(
        scenario="science",
        request_type=RequestType.INFERENCE,
        payload=payload,
        agent_record_id=agent_record_id,
        artifact_id="slime-v3",
    )


def sdft_pipeline(**config: Any) -> TrainingPipeline:
    context = PipelineContext("science", TeacherContextReport)
    return TrainingPipeline(
        context,
        samples=DemonstrationSamples(context, DemonstrationSettings(**config)),
        jobs=DistillJobData(context, 1, None),
    )


def one_job_data(processor: TrainingPipeline, inference: AgentRecord, teacher_context: str) -> JobData:
    processor.push(inference)
    processor.push(teacher_context_report("r1", (inference.agent_record_id,), teacher_context))
    return processor.build_job_data(1)


# --- the teacher's request --------------------------------------------------


@pytest.mark.unit
def test_the_demonstration_block_is_added_to_the_final_user_message() -> None:
    request = [
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Question?"}]},
    ]

    batch = one_job_data(sdft_pipeline(), inference_record("i1", messages=request), "The answer.")

    (sample,) = batch.samples
    assert sample.metadata["teacher"]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Question?\n\n" + DEFAULT_CONTEXT_TEMPLATE.replace("{context}", "The answer.")},
    ]
    assert sample.metadata["teacher"]["tools"] == TOOLS
    # The student's own request is left as recorded.
    assert student_call(sample).messages[-1] == {"role": "user", "content": "Question?"}


@pytest.mark.unit
def test_the_block_becomes_a_user_message_after_a_tool_result() -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}
    request = [
        {"role": "user", "content": "Run it."},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
    ]
    processor = sdft_pipeline(context_template="Demonstration: {context}")

    batch = one_job_data(processor, inference_record("i1", messages=request, tools=[]), "call bash with cat a.txt")

    teacher = batch.samples[0].metadata["teacher"]
    assert teacher["messages"][-1] == {"role": "user", "content": "Demonstration: call bash with cat a.txt"}
    assert teacher["messages"][:3] == [
        {"role": "user", "content": "Run it."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{**call, "function": {"name": "bash", "arguments": {"cmd": "ls"}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
    ]
    assert teacher["tools"] is None


@pytest.mark.unit
@pytest.mark.parametrize("teacher_context", ["", " \n"])
def test_a_report_without_a_demonstration_is_left_out_and_the_next_report_trains(
    caplog: pytest.LogCaptureFixture, teacher_context: str
) -> None:
    processor = sdft_pipeline()
    processor.push(inference_record("bad"))
    processor.push(teacher_context_report("r-bad", ("bad",), teacher_context))
    question = [{"role": "user", "content": "Another question?"}]

    batch = one_job_data(processor, inference_record("good", messages=question), "The answer.")

    assert [source_record_id(sample) for sample in batch.samples] == ["good"]
    assert "report r-bad does not train" in caplog.text and "no demonstration" in caplog.text


# --- recipe -----------------------------------------------------------------


def sdft_recipe(config: Mapping[str, Any]) -> WeightTrainingRecipe:
    return mounted_recipe(SDFT_MOUNT, config)


@pytest.mark.unit
def test_the_sdft_recipe_file_names_the_built_in_algorithm_and_its_stages() -> None:
    recipe = sdft_recipe({})

    assert recipe.report_type is TeacherContextReport
    assert recipe.parameters_by_kind("slime")["trajectory"] == {"objective": SDFT}
    # The algorithm declares no staleness bound of its own: a sample of an artifact that no longer serves does
    # not train.
    assert recipe.max_artifact_lag == 0
    assert SdftAlgorithm.loss_family == "sdft"
    assert SdftAlgorithm.rollout_unit == "sample"
    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("science", TeacherContextReport))
    classic = pipeline.classic_recipe
    assert isinstance(classic.samples, DemonstrationSamples)
    assert classic.samples.exclusive_sources, "each report owns its inference records"
    assert isinstance(classic.jobs, DistillJobData)
    assert pipeline.facts.buffer_size is None, "without a trainer default the buffer holds every sample"
    assert classic.samples.max_teacher_tokens == 0
    assert classic.samples.settings.context_template == DEFAULT_CONTEXT_TEMPLATE


@pytest.mark.unit
def test_sdft_recipe_hands_each_stage_its_pipeline_config() -> None:
    recipe = sdft_recipe(
        {
            "pipeline": {
                "samples": {"config": {"max_teacher_tokens": 24000, "context_template": "Example: {context}"}},
                "jobs": {"config": {"job_samples": 4, "buffer_size": 16}},
            },
        }
    )

    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("science", TeacherContextReport))
    classic = pipeline.classic_recipe
    assert isinstance(classic.samples, DemonstrationSamples)
    assert (pipeline.facts.job_samples, pipeline.facts.buffer_size) == (4, 16)
    assert classic.samples.max_teacher_tokens == 24000
    assert classic.samples.settings.context_template == "Example: {context}"


@pytest.mark.unit
def test_sdft_recipe_validates_the_demonstration_template_when_the_pipeline_builds() -> None:
    recipe = sdft_recipe({"pipeline": {"samples": {"config": {"context_template": "bare"}}}})
    with pytest.raises(PluginConfigError, match=r"context_template must contain \{context\}"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("science", TeacherContextReport))


@pytest.mark.unit
def test_sdft_recipe_refuses_a_tokenizer_path_and_algorithm_options_outside_the_job_parameters() -> None:
    # The training component renders with its own chat template; the stage has no tokenizer to configure.
    recipe = sdft_recipe({"pipeline": {"samples": {"config": {"tokenizer_path": "/models/served"}}}})
    with pytest.raises(PluginConfigError, match="unknown config fields: tokenizer_path"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("science", TeacherContextReport))
    # The recipe file names no algorithm class: the algorithm's options go in job_parameters.algorithm_options.
    with pytest.raises(RecipeConfigError, match=r"recipe\.algorithm"):
        sdft_recipe({"algorithm": {"divergence": "reverse"}})
    options = sdft_recipe({"data": {"job_parameters": {"algorithm_options": {"divergence": "reverse"}}}})
    assert options.parameters_by_kind("slime")["trajectory"] == {
        "objective": SDFT,
        "algorithm_options": {"divergence": "reverse"},
    }


@pytest.mark.unit
def test_sdft_recipe_refuses_stage_settings_in_the_recipe_config() -> None:
    # A recipe config key that a stage reads is refused: the stage reads it from the pipeline section.
    with pytest.raises(RecipeConfigError, match="does not consume"):
        sdft_recipe({"data": {"batch_size": 4}})
    with pytest.raises(RecipeConfigError, match="does not consume"):
        training_recipe_config(
            WeightTrainingRecipe, {"context-template": "Example: {context}"}, model_path="/models/served"
        )
    # A key in the wrong stage fails when the pipeline builds.
    recipe = sdft_recipe({"pipeline": {"samples": {"config": {"batch_size": 4}}}})
    with pytest.raises(PluginConfigError, match="batch_size"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("science", TeacherContextReport))


# --- algorithm and Slime wire payload ----------------------------------------
