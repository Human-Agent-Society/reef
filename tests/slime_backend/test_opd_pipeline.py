"""The ``opd`` algorithm's same-prefix contracts, from captured inference and its samples class through Slime
settings."""

from types import SimpleNamespace

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.recipe_files import OPD_MOUNT, mounted_recipe

from recipes.opd.samples import StudentSequenceSamples
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.trajectory.rendering import TeacherRequest, rendered_job_data
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.distill import DistillSamplesSettings
from reef.train.jobs.distill import DistillJobData
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.distill.algorithm import settings_from_args
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.opd.algorithm import OpdAlgorithm, OpdSettings
from reef.train.slime_backend.preparation import prepare_slime_job, to_slime_rollout_data
from reef.train.step_scheduling import StepScheduling

#: The built-in name of the OPD algorithm on Slime: each job's objective, and the workers' loss family.
OPD = "opd"

QUESTION = [{"role": "user", "content": "Compute 1 + 1."}]
REPLY = "2"


def opd_pipeline(max_teacher_tokens: int = 0) -> TrainingPipeline:
    context = PipelineContext("math", TeacherContextReport)
    return TrainingPipeline(
        context,
        samples=StudentSequenceSamples(context, DistillSamplesSettings(max_teacher_tokens=max_teacher_tokens)),
        jobs=DistillJobData(context, 1, None),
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
    prepared = prepare_slime_job(rendered, OPD, {}, StepScheduling(), step_size=1)
    payload = prepared.payload
    assert payload is not None
    assert "advantages" not in payload
    # No rollout log-probabilities: Slime recomputes them with the training weights.
    assert payload["samples"] == [["i1", tokens, [1], [], 0.0, tokens, 1.0]]
    data = to_slime_rollout_data(payload, resolve_loss_family(OPD))
    assert data["teacher_tokens"] == data["tokens"] == [tokens]
    assert data["response_lengths"] == [1]
    assert data["distill_sample_weights"] == [1.0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("content", "finish_reason", "reply_ids"),
    [("Okay", "stop", [151667, 35439, 151645]), ("", "stop", [151645]), ("Okay", "length", [151667, 35439])],
)
def test_opd_scores_the_sampled_reply_even_when_text_cannot_reproduce_it(
    processor: TrainingPipeline, content: str, finish_reason: str, reply_ids: list[int]
) -> None:
    # The text omits the thinking and stop tokens. A length-capped reply has no stop token.
    prompt_ids = [11, 12, 13]
    processor.push(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.INFERENCE,
            agent_record_id="i1",
            artifact_id="slime-v3",
            payload={
                "messages": QUESTION,
                "return_token_ids": True,
                "response": {
                    "prompt_token_ids": prompt_ids,
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": finish_reason,
                            "token_ids": reply_ids,
                        }
                    ],
                },
            },
        )
    )
    processor.push(report())
    batch = processor.build_job_data(1)
    rendered, left_out = rendered_job_data(batch, CharTemplate())
    assert left_out == ()
    prepared = prepare_slime_job(rendered, OPD, {}, StepScheduling(), step_size=1)
    assert prepared.payload is not None
    data = to_slime_rollout_data(prepared.payload, resolve_loss_family(OPD))
    assert data["tokens"] == data["teacher_tokens"] == [prompt_ids + reply_ids]
    assert data["response_lengths"] == [len(reply_ids)]
    assert rendered.samples[0].training["loss_mask"] == [1] * len(reply_ids)


@pytest.mark.unit
def test_privileged_teacher_context_is_rejected(processor: TrainingPipeline) -> None:
    processor.push(inference())
    with pytest.raises(ValueError, match="teacher_context must be empty"):
        processor.push(report(context="The answer is 2."))


@pytest.mark.unit
def test_recipe_file_resolves_and_rejects_multiple_epochs() -> None:
    recipe = mounted_recipe(OPD_MOUNT)
    assert recipe.report_type is TeacherContextReport
    assert recipe.parameters_by_kind("slime")["trajectory"] == {"objective": OPD}
    # The algorithm declares no staleness bound of its own: training is on-policy.
    assert recipe.max_artifact_lag == 0
    assert OpdAlgorithm.loss_family == "opd"
    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("math", TeacherContextReport))
    classic = pipeline.classic_recipe
    assert isinstance(classic.samples, StudentSequenceSamples)
    assert classic.samples.exclusive_sources, "each report owns its inference records"
    assert isinstance(classic.jobs, DistillJobData)
    assert OpdAlgorithm.rollout_unit == "sample"
    # A job's ``objective`` parameter, the built-in name, resolves to the algorithm class.
    algorithm = resolve_objective(OPD)
    assert type(algorithm) is OpdAlgorithm
    with pytest.raises(ValueError, match="epochs"):
        algorithm.validate_scheduling(StepScheduling(epochs=2))


@pytest.mark.unit
def test_algorithm_trains_every_job_and_refuses_a_job_without_samples(processor: TrainingPipeline) -> None:
    algorithm = resolve_objective(OPD)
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
    family = resolve_loss_family(OPD)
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
