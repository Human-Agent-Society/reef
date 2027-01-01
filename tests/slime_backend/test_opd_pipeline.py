"""The ``opd`` algorithm's same-prefix contracts, from the samples that a round of the OPD recipe registers through
Slime settings."""

from argparse import Namespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.trajectory.rendering import TeacherRequest, rendered_job_data
from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.distill.algorithm import settings_from_args
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.opd.algorithm import OpdSettings
from reef.train.slime_backend.preparation import prepare_slime_job, to_slime_rollout_data
from reef.train.step_scheduling import StepScheduling
from tests.support.chat_templates import CharTemplate
from tests.support.trajectories import recorded_trajectory

#: The built-in name of the OPD algorithm on Slime: each job's objective, and the workers' loss family.
OPD = "opd"

QUESTION = [{"role": "user", "content": "Compute 1 + 1."}]
REPLY = "2"


def student_job(payload: dict[str, Any], *, max_teacher_tokens: int = 0) -> JobData:
    """A job of one sample, the call ``payload``, with the teacher request that the recipe's script gives it: no
    messages, so the teacher reads the student's own sequence."""
    sample = recorded_trajectory("i1", payload, 0.0)
    teacher = TeacherRequest(max_tokens=max_teacher_tokens)
    return JobData("math:data:1", (sample.with_metadata(teacher=teacher.as_json(), records=[{"payload": payload}]),))


def text_call() -> dict[str, Any]:
    """A served call: the request and the reply, with no training tensors."""
    return {
        "messages": QUESTION,
        "chat_template_kwargs": {"enable_thinking": False},
        "response": {"choices": [{"message": {"role": "assistant", "content": REPLY}}]},
    }


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(
    st.text(max_size=12),
    st.sampled_from(["stop", "length"]),
    st.lists(st.integers(0, 160000), min_size=1, max_size=12),
)
@example("Okay", "stop", [151667, 35439, 151645])
@example("", "stop", [151645])
@example("Okay", "length", [151667, 35439])
def test_recorded_and_rendered_replies_keep_their_exact_tokens_through_a_mixed_job(content, reason, reply):
    prompt = [11, 12, 13]
    choice = {"message": {"role": "assistant", "content": content}, "finish_reason": reason, "token_ids": reply}
    captured = {
        "messages": QUESTION,
        "return_token_ids": True,
        "response": {"prompt_token_ids": prompt, "choices": [choice]},
    }
    first = student_job(text_call()).samples[0]
    request = TeacherRequest().as_json()
    second = recorded_trajectory("i2", captured, 0.0).with_metadata(teacher=request, records=[{"payload": captured}])
    template = CharTemplate()
    rendered, left = rendered_job_data(JobData("math:data:2", (first, second)), template)
    assert left == ()
    text = template.render([*QUESTION, {"role": "assistant", "content": REPLY}], None, prompt=False)
    expected = {"i1": [text, [1]], "i2": [prompt + reply, [1] * len(reply)]}
    assert rendered.samples[1].training["loss_mask"] == [1] * len(reply)
    prepared = prepare_slime_job(rendered, OPD, {}, StepScheduling(), step_size=1)
    payload = prepared.payload
    assert payload is not None and "advantages" not in payload
    names = [s[0] for s in payload["samples"]]
    assert sorted(names) == ["i1", "i2"]
    assert payload["samples"] == [[name, *expected[name], [], 0.0, expected[name][0], 1.0] for name in names]
    data = to_slime_rollout_data(payload, resolve_loss_family(OPD))
    assert data["teacher_tokens"] == data["tokens"] == [expected[name][0] for name in names]
    assert data["response_lengths"] == [len(expected[name][1]) for name in names]
    assert data["distill_sample_weights"] == [1.0, 1.0]


@pytest.mark.integration
def test_algorithm_trains_every_job_and_refuses_a_job_without_samples() -> None:
    algorithm = resolve_objective(OPD)
    batch = student_job(text_call())
    signal = algorithm.prepare_job(batch, {"steps": 2})

    assert (signal.action, signal.next_algorithm_state, signal.advantages) == ("train", {"steps": 3}, None)
    assert signal.metrics == {"steps": 3, "samples": 1}
    with pytest.raises(ValueError, match="OPD requires student rollouts"):
        algorithm.prepare_job(JobData("math:data:2"), signal.next_algorithm_state)
    rendered, left = rendered_job_data(batch, CharTemplate())
    assert not left
    retry = prepare_slime_job(rendered, OPD, signal.next_algorithm_state, StepScheduling(), step_size=1)
    assert retry.next_algorithm_state == {"steps": 4}
    assert retry.payload is not None
    data = to_slime_rollout_data(retry.payload, resolve_loss_family(OPD))
    assert data["teacher_tokens"] == data["tokens"]


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.integers(1, 12), st.text(alphabet="abc-012", min_size=1, max_size=10))
@example(1, "teacher")
def test_checkpoint_settings_replace_previous_job_options_without_losing_the_path(clip, name) -> None:
    checkpoint = "/" + name
    family = resolve_loss_family(OPD)
    settings, remaining = family.parse_driver_options([f"--opd-teacher-checkpoint={checkpoint}", "--lr=0.00005"])
    assert isinstance(settings, OpdSettings)
    assert remaining == ["--lr=0.00005"]
    assert (settings.teacher, settings.teacher_checkpoint, settings.teacher_update_rate) == (
        "separate",
        checkpoint,
        0.0,
    )
    assert (settings.divergence, settings.top_k, settings.importance_sampling_cap) == ("reverse", 1, 0.0)
    assert settings.advantage_clip == 0.0
    args = Namespace()
    family.apply_driver_options(args, settings)
    assert args.distill_teacher_checkpoint == checkpoint
    assert args.distill_divergence == "reverse"
    assert args.distill_top_k == 1
    assert args.distill_importance_sampling_cap == 0.0
    assert args.distill_advantage_clip == 0.0
    clipped, remaining = family.parse_driver_options(
        [f"--opd-teacher-checkpoint={checkpoint}", f"--opd-advantage-clip={clip}"]
    )
    assert remaining == []
    family.apply_driver_options(args, clipped)
    assert args.distill_advantage_clip == clip
    assert settings_from_args(args).advantage_clip == clip
    with pytest.raises(ValueError, match="teacher_checkpoint"):
        family.parse_driver_options([])

    family.apply_driver_options(args, settings)
    assert settings_from_args(args).advantage_clip == 0.0
    assert settings_from_args(args).teacher_checkpoint == checkpoint
