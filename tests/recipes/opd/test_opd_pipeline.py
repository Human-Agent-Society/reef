"""Same-prefix OPD contracts from captured inference through Slime settings."""

from types import SimpleNamespace

import pytest
from tests.support.chat_templates import CharTemplate

from recipes.opd import OPDRecipe, OPDSamples
from recipes.opd.slime.algorithm import OpdAlgorithm, OpdSettings
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core import AgentRecord, RequestType
from reef.core.reports import TeacherContextReport
from reef.core.trajectory.rendering import TeacherRequest, rendered_job_data
from reef.recipe.loading import build_recipe
from reef.samples.context import PipelineContext
from reef.samples.distill import DistillSamplesSettings
from reef.train.sample2job import DistillJobData
from reef.train.slime_backend.data_builder import to_slime_rollout_data
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.distill import settings_from_args
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.reef_adapters.preparation import prepare_slime_job
from reef.train.slime_backend.schedule import StepScheduling
from reef.train.types import JobData

#: The objectives and loss families that the OPD recipe provides on Slime.
OPD = OPDRecipe.objectives["slime"]

QUESTION = [{"role": "user", "content": "Compute 1 + 1."}]
REPLY = "2"


def opd_pipeline(max_teacher_tokens: int = 0) -> TrainingPipeline:
    context = PipelineContext("math", TeacherContextReport)
    return TrainingPipeline(
        context,
        samples=OPDSamples(context, DistillSamplesSettings(max_teacher_tokens=max_teacher_tokens)),
        sample2job=DistillJobData(context, 1, None),
    )


@pytest.fixture
def processor() -> TrainingPipeline:
    return opd_pipeline()


def inference() -> AgentRecord:
    """A served call: the request and the reply, with no training tensors."""
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        agent_record_id="i1",
        artifact_id="slime-v3",
        payload={
            "messages": QUESTION,
            "chat_template_kwargs": {"enable_thinking": False},
            "response": {"choices": [{"message": {"role": "assistant", "content": REPLY}}]},
        },
    )


def report(context: str = "", score: float = 0.0) -> AgentRecord:
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.REPORT,
        agent_record_id="r1",
        references=("i1",),
        payload=TeacherContextReport(teacher_context=context, score=score).to_dict(references=("i1",)),
    )


@pytest.mark.unit
@pytest.mark.parametrize("score", [0.0, 1.0])
def test_exact_student_tokens_and_no_scalar_reward_reach_slime(processor: TrainingPipeline, score: float) -> None:
    processor.push(inference())
    processor.push(report(score=score))
    batch = processor.build_job_data(1)
    assert isinstance(batch, JobData)
    assert batch.data_id == "math:data:1"
    # The teacher reads the student's own sequence: its request names no messages.
    (sample,) = batch.samples
    assert sample.metadata["teacher"] == TeacherRequest().as_json()
    # The training component renders the student, and the teacher sequence is that same sequence.
    template = CharTemplate()
    rendered, left_out = rendered_job_data(batch, template)
    assert left_out == ()
    tokens = template.render([*QUESTION, {"role": "assistant", "content": REPLY}], None, prompt=False)
    prepared = prepare_slime_job(rendered, "opd", {}, StepScheduling(), step_size=1, objectives=OPD)
    payload = prepared.payload
    assert payload is not None
    assert "advantages" not in payload
    # No rollout log-probabilities: Slime recomputes them with the training weights.
    assert payload["samples"] == [["i1", tokens, [1], [], 0.0, tokens, 1.0]]
    data = to_slime_rollout_data(payload, OPD)
    assert data["teacher_tokens"] == data["tokens"] == [tokens]
    assert data["response_lengths"] == [1]
    assert data["distill_sample_weights"] == [1.0]


@pytest.mark.unit
def test_privileged_teacher_context_is_rejected(processor: TrainingPipeline) -> None:
    processor.push(inference())
    with pytest.raises(ValueError, match="teacher_context must be empty"):
        processor.push(report(context="The answer is 2."))


@pytest.mark.unit
def test_recipe_resolves_and_rejects_multiple_epochs() -> None:
    recipe = build_recipe(
        "recipes.opd.recipe:OPDRecipe",
        {},
        {},
    )
    assert isinstance(recipe, OPDRecipe)
    assert recipe.report_type is TeacherContextReport
    assert recipe.default_parameters()["trajectory"] == {"objective": "opd"}
    assert OpdAlgorithm.loss_family == "opd"
    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("math", TeacherContextReport))
    assert isinstance(pipeline.samples, OPDSamples)
    assert pipeline.samples.exclusive_sources, "each report owns its inference records"
    assert isinstance(pipeline.sample2job, DistillJobData)
    assert OpdAlgorithm.rollout_unit == "sample"
    # A job's ``objective`` parameter ``opd`` resolves to the recipe's algorithm class.
    algorithm = resolve_objective("opd", OPD)
    assert OPD.objectives == OPD.loss_families == {"opd": "recipes.opd.slime.algorithm:OpdAlgorithm"}
    with pytest.raises(ValueError, match="epochs"):
        algorithm.validate_scheduling(StepScheduling(epochs=2))


@pytest.mark.unit
def test_algorithm_trains_every_job_and_refuses_a_job_without_samples(processor: TrainingPipeline) -> None:
    algorithm = resolve_objective("opd", OPD)
    processor.push(inference())
    processor.push(report())
    batch = processor.build_job_data(1)

    signal = algorithm.prepare_job(batch, {"steps": 2})

    assert (signal.action, signal.next_algorithm_state, signal.advantages) == ("train", {"steps": 3}, None)
    assert signal.metrics == {"steps": 3, "samples": 1}
    with pytest.raises(ValueError, match="OPD requires student rollouts"):
        algorithm.prepare_job(JobData("math:data:2"), {"steps": 3})


@pytest.mark.unit
def test_driver_parses_required_checkpoint_before_validating_defaults() -> None:
    family = resolve_loss_family("opd", OPD)
    settings, remaining = family.parse_driver_options(["--opd-teacher-checkpoint=/teacher", "--lr=0.00005"])
    assert isinstance(settings, OpdSettings)
    assert remaining == ["--lr=0.00005"]
    assert (settings.teacher, settings.teacher_checkpoint, settings.teacher_update_rate) == (
        "separate",
        "/teacher",
        0.0,
    )
    assert (settings.divergence, settings.top_k, settings.importance_sampling_cap) == ("reverse", 1, 0.0)
    assert settings.advantage_clip == 0.0
    args = SimpleNamespace()
    family.apply_driver_options(args, settings)
    assert args.distill_teacher_checkpoint == "/teacher"
    assert args.distill_divergence == "reverse"
    assert args.distill_top_k == 1
    assert args.distill_importance_sampling_cap == 0.0
    assert args.distill_advantage_clip == 0.0
    clipped, remaining = family.parse_driver_options(["--opd-teacher-checkpoint=/teacher", "--opd-advantage-clip=1.0"])
    assert remaining == []
    family.apply_driver_options(args, clipped)
    assert args.distill_advantage_clip == 1.0
    assert settings_from_args(args).advantage_clip == 1.0
    with pytest.raises(ValueError, match="teacher_checkpoint"):
        family.parse_driver_options([])


@pytest.mark.unit
def test_a_sequence_over_the_teacher_window_is_left_out_when_the_component_renders() -> None:
    limited = opd_pipeline(max_teacher_tokens=3)
    limited.push(inference())
    limited.push(report())
    batch = limited.build_job_data(1)
    assert batch.samples[0].metadata["teacher"] == TeacherRequest(max_tokens=3).as_json()
    # The student's sequence renders to more than three tokens, so the component leaves the sample out.
    rendered, left_out = rendered_job_data(batch, CharTemplate())
    assert left_out == (0,)
    assert rendered.samples == ()
