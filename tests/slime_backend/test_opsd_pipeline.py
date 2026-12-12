"""The ``opsd`` algorithm from a report to Slime's wire row: the samples class, the recipe file and the algorithm.

``reef.samples.distill.HintSamples`` makes one sample of each scored report, and the report's score selects the
sample's teacher. The tests follow a failed and a solved attempt to the row that the workers get, and check the
algorithm's settings. ``tests/slime_backend/test_opsd_worker.py`` tests the worker functions.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.recipe_files import OPSD_MOUNT, mounted_recipe

from reef.control.recipe import WeightTrainingRecipe
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core import AgentRecord, RequestType
from reef.core.plugins import PluginConfigError
from reef.core.reports import TeacherContextReport
from reef.core.trajectory.rendering import TeacherRequest, rendered_job_data
from reef.samples.distill import DEFAULT_HINT_TEMPLATE, HintSamples, HintSettings
from reef.train import PipelineContext
from reef.train.jobs import DistillJobData
from reef.train.slime_backend.data_builder import to_slime_rollout_data
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.opsd import OpsdAlgorithm, OpsdSettings
from reef.train.slime_backend.reef_adapters.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from reef.train.types import JobData

#: The built-in name of the OPSD algorithm on Slime: each job's objective, and the workers' loss family.
OPSD = "opsd"

TASK = "Make the build pass."
HINT = "Read the compiler log before you change a file."
#: The first call of an attempt, and its second call, whose request holds the first reply and its result.
FIRST_REQUEST = [{"role": "system", "content": "Use the terminal."}, {"role": "user", "content": TASK}]
SECOND_REQUEST = [*FIRST_REQUEST, {"role": "assistant", "content": "make"}, {"role": "user", "content": "error"}]
HINTED_TASK = f"{TASK}\n\n" + DEFAULT_HINT_TEMPLATE.replace("{context}", HINT)


def inference_record(
    agent_record_id: str, messages: list[dict[str, Any]], reply: str, finish_reason: str = "stop"
) -> AgentRecord:
    """A served call: the request and the reply, with no training tensors."""
    choice = {"message": {"role": "assistant", "content": reply}, "finish_reason": finish_reason}
    payload = {"messages": messages, "response": {"choices": [choice]}}
    return AgentRecord.create(
        scenario="terminal",
        request_type=RequestType.INFERENCE,
        payload=payload,
        agent_record_id=agent_record_id,
        artifact_id="slime-v3",
    )


def report_record(references: tuple[str, ...], score: float | None, hint: str = HINT) -> AgentRecord:
    body = TeacherContextReport(teacher_context=hint, score=score).to_dict(references=references)
    return AgentRecord.create(
        scenario="terminal",
        request_type=RequestType.REPORT,
        payload=body,
        agent_record_id="r1",
        references=references,
    )


def opsd_pipeline(**config: Any) -> TrainingPipeline:
    context = PipelineContext("terminal", TeacherContextReport)
    return TrainingPipeline(
        context,
        samples=HintSamples(context, HintSettings(**config)),
        jobs=DistillJobData(context, 1, None),
    )


def attempt_job_data(processor: TrainingPipeline, score: float | None, hint: str = HINT) -> JobData:
    """The job data of one attempt of two calls, with its report."""
    processor.push(inference_record("i1", FIRST_REQUEST, "make"))
    processor.push(inference_record("i2", SECOND_REQUEST, "done"))
    processor.push(report_record(("i2",), score, hint))
    return processor.build_job_data(1)


# --- the teacher's request ---------------------------------------------------


@pytest.mark.unit
def test_the_teacher_of_a_failed_attempt_reads_the_hint_after_the_task() -> None:
    batch = attempt_job_data(opsd_pipeline(), score=0.0)

    (sample,) = batch.samples
    # The last reply trains: the earlier turns stay as recorded, and the hint goes to the first user message.
    assert sample.metadata["teacher"]["messages"] == [
        FIRST_REQUEST[0],
        {"role": "user", "content": HINTED_TASK},
        *SECOND_REQUEST[2:],
    ]
    assert sample.training["distill_sample_weight"] == 1.0
    template = CharTemplate()
    rendered, left_out = rendered_job_data(batch, template)
    assert left_out == ()
    (row,) = rendered.samples
    teacher = TeacherRequest.of_sample(sample)
    assert teacher is not None and teacher.messages is not None
    reply_ids = row.training["tokens"][-len(row.training["loss_mask"]) :]
    assert row.training["teacher_tokens"] == [*template.render(teacher.messages, None, prompt=True), *reply_ids]


@pytest.mark.unit
def test_every_reply_of_a_failed_attempt_trains_against_the_hinted_teacher_with_multi_turn_samples() -> None:
    batch = attempt_job_data(opsd_pipeline(accept_multi_turn_policy_samples=True), score=0.0)

    (sample,) = batch.samples
    # The teacher's request ends before the first trained reply: the task with the hint.
    assert sample.metadata["teacher"]["messages"] == [FIRST_REQUEST[0], {"role": "user", "content": HINTED_TASK}]
    template = CharTemplate()
    rendered, left_out = rendered_job_data(batch, template)
    assert left_out == ()
    (row,) = rendered.samples
    tokens, loss_mask, teacher_tokens = (row.training[key] for key in ("tokens", "loss_mask", "teacher_tokens"))
    # The mask covers both replies, and the teacher sequence is the student's sequence with the hint after the task.
    assert sum(loss_mask) == len("make") + len("done")
    assert teacher_tokens[-len(loss_mask) :] == tokens[-len(loss_mask) :]
    hinted_prompt = template.render([FIRST_REQUEST[0], {"role": "user", "content": HINTED_TASK}], None, prompt=True)
    assert teacher_tokens[: -len(loss_mask)] == hinted_prompt
    assert len(teacher_tokens) > len(tokens)


@pytest.mark.unit
@pytest.mark.parametrize("multi_turn", [False, True])
def test_the_teacher_of_a_solved_attempt_reads_the_students_own_sequence(multi_turn: bool) -> None:
    processor = opsd_pipeline(accept_multi_turn_policy_samples=multi_turn, anchor_weight=0.25)

    batch = attempt_job_data(processor, score=1.0)

    (sample,) = batch.samples
    # The hint does not reach a solved attempt.
    assert sample.metadata["teacher"]["messages"] is None
    assert sample.training["distill_sample_weight"] == 0.25
    rendered, left_out = rendered_job_data(batch, CharTemplate())
    assert left_out == ()
    (row,) = rendered.samples
    assert row.training["teacher_tokens"] == row.training["tokens"]


@pytest.mark.unit
def test_the_threshold_decides_which_attempt_is_solved() -> None:
    weights = {}
    for score in (0.4, 0.5):
        batch = attempt_job_data(opsd_pipeline(success_reward_threshold=0.5), score=score)
        weights[score] = batch.samples[0].training["distill_sample_weight"]

    assert weights == {0.4: 1.0, 0.5: 0.1}


@pytest.mark.unit
def test_a_failed_attempt_without_a_hint_stays_in_its_job_without_a_target() -> None:
    batch = attempt_job_data(opsd_pipeline(), score=0.0, hint="  ")

    (sample,) = batch.samples
    assert sample.metadata["teacher"]["messages"] is None
    assert sample.training["distill_sample_weight"] == 0.0


@pytest.mark.unit
def test_the_hint_goes_before_the_text_that_insert_before_names() -> None:
    request = [{"role": "user", "content": "Solve: fix the build.\n\nRules of the agent: one command at a time."}]
    block = DEFAULT_HINT_TEMPLATE.replace("{context}", HINT)

    def teacher_message(insert_before: str) -> str:
        processor = opsd_pipeline(insert_before=insert_before)
        processor.push(inference_record("i1", request, "make"))
        processor.push(report_record(("i1",), 0.0))
        (sample,) = processor.build_job_data(1).samples
        return sample.metadata["teacher"]["messages"][0]["content"]

    # The hint follows the task, and the agent's own rules follow the hint.
    assert teacher_message("Rules of the agent") == (
        f"Solve: fix the build.\n\n{block}\n\nRules of the agent: one command at a time."
    )
    # Without the setting, and with a text that the message does not hold, the hint ends the message.
    for absent in ("", "no such text"):
        assert teacher_message(absent) == f"{request[0]['content']}\n\n{block}"


@pytest.mark.unit
@pytest.mark.parametrize("score", [0.0, 1.0])
def test_an_attempt_whose_only_reply_the_token_limit_cut_makes_no_sample(score: float) -> None:
    processor = opsd_pipeline()
    processor.push(inference_record("i1", FIRST_REQUEST, "make", finish_reason="length"))
    processor.push(report_record(("i1",), score))

    assert processor.ready(1) is False
    assert processor.holds_job_data(1) is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("context_template", "no placeholder", r"\{context\}"),
        ("success_reward_threshold", float("nan"), "success_reward_threshold"),
        ("anchor_weight", -0.1, "anchor_weight"),
        ("anchor_weight", float("inf"), "anchor_weight"),
        ("max_teacher_tokens", -1, "max_teacher_tokens"),
    ],
)
def test_the_samples_settings_reject_invalid_values(name: str, value: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        HintSettings(**{name: value})


# --- recipe -----------------------------------------------------------------


def opsd_recipe(config: Mapping[str, Any]) -> WeightTrainingRecipe:
    return mounted_recipe(OPSD_MOUNT, config)


@pytest.mark.unit
def test_the_opsd_recipe_file_names_the_built_in_algorithm_and_its_stages() -> None:
    recipe = opsd_recipe(
        {
            "pipeline": {
                "samples": {"config": {"max_teacher_tokens": 65536, "anchor_weight": 0.2}},
                "jobs": {"config": {"job_samples": 32}},
            },
        }
    )

    assert recipe.report_type is TeacherContextReport
    assert recipe.parameters_by_kind("slime")["trajectory"] == {"objective": OPSD}
    assert (OpsdAlgorithm.loss_family, OpsdAlgorithm.rollout_unit) == ("opsd", "sample")
    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("terminal", TeacherContextReport))
    assert isinstance(pipeline.samples, HintSamples)
    assert pipeline.samples.exclusive_sources, "each report owns its inference records"
    assert isinstance(pipeline.jobs, DistillJobData)
    assert pipeline.jobs.job_samples == 32
    assert pipeline.samples.max_teacher_tokens == 65536
    assert pipeline.samples.settings.anchor_weight == 0.2
    assert pipeline.samples.settings.context_template == DEFAULT_HINT_TEMPLATE
    assert pipeline.samples.settings.success_reward_threshold == 1.0


@pytest.mark.unit
def test_the_opsd_recipe_validates_the_samples_settings_when_the_pipeline_builds() -> None:
    recipe = opsd_recipe({"pipeline": {"samples": {"config": {"anchor_weight": -1}}}})
    with pytest.raises(PluginConfigError, match="anchor_weight"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("terminal", TeacherContextReport))


# --- algorithm and Slime wire payload ----------------------------------------


@pytest.mark.unit
def test_algorithm_trains_every_batch_and_refuses_multiple_epochs() -> None:
    algorithm = resolve_objective(OPSD)
    batch = attempt_job_data(opsd_pipeline(), score=0.0)

    signal = algorithm.prepare_job(batch, {"steps": 2})

    assert (signal.action, signal.next_algorithm_state, signal.advantages) == ("train", {"steps": 3}, None)
    with pytest.raises(ValueError, match="epochs"):
        algorithm.validate_scheduling(StepScheduling(epochs=2))
    # The class names the functions of the GPU workers by reference, so the training service imports no torch.
    assert OpsdAlgorithm().worker_function_problems() == []


@pytest.mark.unit
@pytest.mark.parametrize(("score", "weight", "own_sequence"), [(0.0, 1.0, False), (1.0, 0.1, True)])
def test_slime_payload_carries_the_teacher_sequence_and_the_weight_of_the_outcome(
    score: float, weight: float, own_sequence: bool
) -> None:
    batch = attempt_job_data(opsd_pipeline(accept_multi_turn_policy_samples=True), score=score)
    rendered, left_out = rendered_job_data(batch, CharTemplate())
    assert left_out == ()
    (sample,) = rendered.samples
    tokens, loss_mask, teacher_tokens = (sample.training[key] for key in ("tokens", "loss_mask", "teacher_tokens"))

    prepared = prepare_slime_job(rendered, OPSD, {}, StepScheduling(), step_size=1)
    payload = prepared.payload
    assert payload is not None
    assert payload["loss"] == "opsd"
    assert "advantages" not in payload
    assert payload["samples"] == [["i2", tokens, loss_mask, [], score, teacher_tokens, weight]]

    data = to_slime_rollout_data(payload, resolve_loss_family(OPSD))
    assert data["tokens"] == [tokens]
    assert data["teacher_tokens"] == [teacher_tokens]
    assert data["distill_sample_weights"] == [weight]
    # The workers select the anchor for a sample whose teacher sequence is its own sequence.
    assert (data["teacher_tokens"] == data["tokens"]) == own_sequence


@pytest.mark.unit
def test_opsd_driver_options_travel_from_argv_onto_args() -> None:
    family = resolve_loss_family(OPSD)
    settings, remaining = family.parse_driver_options(
        ["--opsd-top-k=16", "--opsd-teacher-update-rate=0", "--opsd-anchor-checkpoint=/models/base", "--lr=1"]
    )

    assert settings == OpsdSettings(top_k=16, teacher_update_rate=0.0, anchor_checkpoint="/models/base")
    assert remaining == ["--lr=1"]
    args = SimpleNamespace()
    family.apply_driver_options(args, settings)
    assert args.loss_family == "opsd"
    # The base stamps the settings under distill_* names, whatever the family's prefix.
    assert (args.distill_top_k, args.distill_teacher_update_rate, args.distill_anchor_checkpoint) == (
        16,
        0.0,
        "/models/base",
    )

    defaults = SimpleNamespace()
    family.apply_driver_options(defaults, None)
    # The defaults of the method: the forward KL on the teacher's 64 highest ids with a bucket for the rest, no
    # importance weight, a self-teacher that moves by 1% for each step, and the weights of the start as the anchor.
    assert (
        defaults.distill_teacher,
        defaults.distill_divergence,
        defaults.distill_top_k,
        defaults.distill_top_k_source,
        defaults.distill_top_k_distribution,
        defaults.distill_teacher_update_rate,
        defaults.distill_importance_sampling_cap,
        defaults.distill_anchor_checkpoint,
    ) == ("self", "forward", 64, "teacher", "tail", 0.01, 0.0, "")
    assert family.bind(settings) is family
    with pytest.raises(TypeError, match="OpsdSettings"):
        family.bind(SimpleNamespace())
    # The marks of the anchor samples reach each micro-batch beside the teacher's rows.
    assert "opsd_anchor_samples" in family.external_batch_keys
    assert "distill_sample_weights" in family.external_batch_keys


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("teacher", "separate", "opsd teacher must be self"),
        ("teacher", "oracle", "teacher"),
        ("anchor_checkpoint", 3, "anchor_checkpoint"),
        ("teacher_update_rate", 1.5, "teacher_update_rate"),
        ("top_k", -1, "top_k"),
    ],
)
def test_opsd_settings_reject_invalid_values(name: str, value: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        OpsdSettings(**{name: value})
