"""The ``sdft`` algorithm on Slime: the objective of a job, the payload with the teacher's sequence, and the options."""

from __future__ import annotations

from argparse import Namespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import TeacherRequest, rendered_job_data
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.sdft.algorithm import SdftSettings
from reef.train.slime_backend.preparation import prepare_slime_job, to_slime_rollout_data
from reef.train.step_scheduling import StepScheduling
from tests.support.chat_templates import CharTemplate
from tests.support.records import inference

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


def demonstrated_batch(reply: str) -> JobData:
    """A job of one recorded call with the teacher request that holds a demonstration, as the round script of the
    ``sdft`` recipe directory writes it."""
    question = {"role": "user", "content": QUESTION}
    call = inference(
        "i1",
        messages=[question],
        tools=TOOLS,
        response={"choices": [{"message": {"role": "assistant", "content": reply}}]},
    )
    demonstrated = {"role": "user", "content": f"{QUESTION}\n\nAn example: 100 degrees Celsius."}
    teacher = TeacherRequest([demonstrated], tools=TOOLS)
    return JobData("science:data:1", (make_trajectory((call,), 0.0).with_metadata(teacher=teacher.as_json()),))


@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.text(alphabet="aé⭐9 ?.!\n", min_size=1, max_size=32))
@example(REPLY)
def test_sdft_demonstrations_retain_the_exact_policy_reply_after_worker_unpacking(reply: str) -> None:
    batch = demonstrated_batch(reply)
    assert isinstance(batch.samples[0], TrajectorySample)
    teacher = TeacherRequest.of_sample(batch.samples[0])
    assert teacher is not None and teacher.messages is not None

    template = CharTemplate()
    rendered, left_out = rendered_job_data(batch, template)
    assert left_out == ()
    (sample,) = rendered.samples
    assert isinstance(sample, TrajectorySample)
    tokens, loss_mask, teacher_tokens = (sample.training[key] for key in ("tokens", "loss_mask", "teacher_tokens"))
    reply_ids = [100 + ord(character) for character in reply]
    assert tokens == [8, 2, *(100 + ord(character) for character in QUESTION), 9, *reply_ids]
    assert loss_mask == [1] * len(reply)
    # The teacher reads the demonstration prompt, then the student's reply tokens verbatim.
    assert teacher_tokens == [*template.render(teacher.messages, TOOLS, prompt=True), *reply_ids]

    prepared = prepare_slime_job(rendered, SDFT, {}, StepScheduling(), step_size=1)
    payload = prepared.payload
    assert payload is not None
    assert payload["loss"] == "sdft"
    assert "advantages" not in payload
    # No rollout log-probabilities: Slime recomputes them with the training weights.
    assert payload["samples"] == [["i1", tokens, loss_mask, [], 0.0, teacher_tokens, 1.0]]

    data = to_slime_rollout_data(payload, resolve_loss_family(SDFT))
    assert data["loss"] == "sdft"
    assert data["tokens"] == [tokens]
    assert data["response_lengths"] == [len(reply)]
    assert "rollout_log_probs" not in data
    assert data["teacher_tokens"] == [teacher_tokens]
    # Every SDFT sample weighs the same in the step's mean.
    assert data["distill_sample_weights"] == [1.0]


@pytest.mark.integration
def test_sdft_driver_options_travel_from_argv_onto_args() -> None:
    from reef.train.slime_backend.objectives.distill.algorithm import settings_from_args

    family = resolve_loss_family(SDFT)
    settings, remaining = family.parse_driver_options(
        [
            "--sdft-divergence=reverse",
            "--sdft-importance-sampling-cap=0",
            "--sdft-skip-response-tokens=3",
            "--sdft-teacher-update-rate=1",
            "--lr=1",
        ]
    )

    assert settings == SdftSettings(
        divergence="reverse", importance_sampling_cap=0.0, skip_response_tokens=3, teacher_update_rate=1.0
    )
    assert remaining == ["--lr=1"]
    args = Namespace()
    family.apply_driver_options(args, settings)
    assert args.loss_family == "sdft"
    # The base stamps the settings under distill_* names, whatever the family's prefix.
    assert (args.distill_divergence, args.distill_importance_sampling_cap, args.distill_skip_response_tokens) == (
        "reverse",
        0.0,
        3,
    )
    assert (args.distill_teacher, args.distill_teacher_update_rate, args.distill_top_k) == ("self", 1.0, 0)

    # Reuse the same worker namespace so stale per-job settings are observable.
    assert settings_from_args(args).teacher_update_rate == 1.0
    family.apply_driver_options(args, None)
    defaults = args
    restored = settings_from_args(defaults)
    assert (restored.top_k, restored.teacher_update_rate, restored.skip_response_tokens) == (0, 0.01, 0)
    assert (
        defaults.distill_divergence,
        defaults.distill_importance_sampling_cap,
        defaults.distill_skip_response_tokens,
    ) == (
        "forward",
        2.0,
        0,
    )
    # The reference's ref_model_mixup_alpha: the teacher copy moves toward the policy by 1% per step.
    assert (defaults.distill_teacher, defaults.distill_teacher_update_rate, defaults.distill_top_k) == (
        "self",
        0.01,
        0,
    )
