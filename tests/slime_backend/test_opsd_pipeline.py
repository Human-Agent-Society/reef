"""The ``opsd`` algorithm from a sample to Slime's wire row, and its settings.

A sample of the algorithm is a scored attempt. It holds the request that its teacher reads
(``extra.reef.teacher``) when it has a hint, as the platform's ``hint`` operator of sample processing writes it,
and no teacher request when it has none. The tests follow both to the row that the workers get, and check the
algorithm's settings. ``tests/slime_backend/test_opsd_worker.py`` tests the worker functions.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from tests.support.chat_templates import CharTemplate

from reef.core.trajectory.rendering import TeacherRequest, rendered_job_data
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.opsd.algorithm import OpsdSettings
from reef.train.slime_backend.preparation import prepare_slime_job, to_slime_rollout_data
from reef.train.step_scheduling import StepScheduling

#: The built-in name of the OPSD algorithm on Slime: each job's objective, and the workers' loss family.
OPSD = "opsd"

TASK = "Make the build pass."
HINT = "Read the compiler log before you change a file."
SYSTEM = {"role": "system", "content": "Use the terminal."}


def attempt(score: float, *, hinted: bool) -> TrajectorySample:
    """An attempt of two replies at a task, as a trajectory set holds it: with the request that its teacher reads
    when ``hinted``, and else without a teacher request."""
    steps = [
        {"source": "system", "message": SYSTEM["content"]},
        {"source": "user", "message": TASK},
        {"source": "agent", "message": "make"},
        {"source": "user", "message": "error"},
        {"source": "agent", "message": "done"},
    ]
    reef: dict[str, Any] = {"reward": score}
    if hinted:
        request = TeacherRequest([SYSTEM, {"role": "user", "content": f"{TASK}\n\n{HINT}"}])
        reef["teacher"] = request.as_json()
    return TrajectorySample(
        {"schema_version": "ATIF-v1.7", "session_id": "a1", "agent": {"name": "a"}, "steps": steps}
        | {"extra": {"reef": reef}}
    )


def rendered(sample: TrajectorySample) -> JobData:
    data, left_out = rendered_job_data(JobData("d1", (sample,)), CharTemplate())
    assert left_out == ()
    return data


@pytest.mark.integration
@pytest.mark.parametrize(("score", "hinted"), [(0.0, True), (1.0, False), (0.0, False)])
def test_the_row_of_a_sample_without_a_teacher_request_holds_its_own_sequence(score: float, hinted: bool) -> None:
    (sample,) = rendered(attempt(score, hinted=hinted)).samples
    tokens, loss_mask = sample.training["tokens"], sample.training["loss_mask"]
    # A sample with a hint was rendered with its teacher sequence; another sample has none.
    assert ("teacher_tokens" in sample.training) == hinted
    teacher_tokens = sample.training["teacher_tokens"] if hinted else tokens

    prepared = prepare_slime_job(JobData("d1", (sample,)), OPSD, {}, StepScheduling(), step_size=1)
    payload = prepared.payload
    assert payload is not None
    assert payload["loss"] == "opsd"
    assert "advantages" not in payload
    # The row holds the score and the weight of the row, 1. The workers set the weight of the outcome.
    assert payload["samples"] == [["a1", tokens, loss_mask, [], score, teacher_tokens, 1.0]]

    data = to_slime_rollout_data(payload, resolve_loss_family(OPSD))
    assert data["tokens"] == [tokens]
    assert data["teacher_tokens"] == [teacher_tokens]
    assert (data["rewards"], data["distill_sample_weights"]) == ([score], [1.0])
    # The workers select the anchor for a sample whose teacher sequence is its own sequence.
    assert (data["teacher_tokens"] == data["tokens"]) == (not hinted)


@pytest.mark.integration
def test_opsd_driver_options_travel_from_argv_onto_args() -> None:
    family = resolve_loss_family(OPSD)
    settings, remaining = family.parse_driver_options(
        [
            "--opsd-top-k=16",
            "--opsd-teacher-update-rate=0",
            "--opsd-anchor-checkpoint=/models/base",
            "--opsd-anchor-weight=0.25",
            "--opsd-success-reward-threshold=0.5",
            "--lr=1",
        ]
    )

    assert settings == OpsdSettings(
        top_k=16,
        teacher_update_rate=0.0,
        anchor_checkpoint="/models/base",
        anchor_weight=0.25,
        success_reward_threshold=0.5,
    )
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
    assert (args.distill_anchor_weight, args.distill_success_reward_threshold) == (0.25, 0.5)

    # A subsequent job's default options must reset the anchor and all shared distillation fields.
    defaults = args
    family.apply_driver_options(defaults, None)
    stamped = {
        key.removeprefix("distill_"): value for key, value in vars(defaults).items() if key.startswith("distill_")
    }
    assert OpsdSettings(**stamped) == OpsdSettings()
    # The defaults of the method: the forward KL on the teacher's 64 highest ids with a bucket for the rest, no
    # importance weight, a self-teacher that moves by 1% for each step, the weights of the start as the anchor, and
    # a tenth of the weight for an attempt with the full score.
    assert (
        defaults.distill_teacher,
        defaults.distill_divergence,
        defaults.distill_top_k,
        defaults.distill_top_k_source,
        defaults.distill_top_k_distribution,
        defaults.distill_teacher_update_rate,
        defaults.distill_importance_sampling_cap,
        defaults.distill_anchor_checkpoint,
        defaults.distill_anchor_weight,
        defaults.distill_success_reward_threshold,
    ) == ("self", "forward", 64, "teacher", "tail", 0.01, 0.0, "", 0.1, 1.0)
    assert family.bind(settings) is family
    with pytest.raises(TypeError, match="OpsdSettings"):
        family.bind(SimpleNamespace())
    # The marks of the anchor samples reach each micro-batch beside the teacher's rows.
    assert "opsd_anchor_samples" in family.external_batch_keys
    assert "distill_sample_weights" in family.external_batch_keys


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("teacher", "separate", "teacher must be self"),
        ("anchor_checkpoint", 3, "anchor_checkpoint"),
        ("success_reward_threshold", float("nan"), "success_reward_threshold"),
        ("anchor_weight", -0.1, "anchor_weight"),
        ("anchor_weight", float("inf"), "anchor_weight"),
    ],
)
def test_the_settings_refuse_invalid_values(name: str, value: Any, message: str) -> None:
    family = resolve_loss_family(OPSD)
    settings, remaining = family.parse_driver_options(["--opsd-top-k=8", "--opsd-anchor-weight=0.25"])
    assert not remaining
    args = SimpleNamespace()
    family.apply_driver_options(args, settings)
    stamped = {key.removeprefix("distill_"): value for key, value in vars(args).items() if key.startswith("distill_")}
    assert OpsdSettings(**stamped) == settings
    with pytest.raises(ValueError, match=message):
        OpsdSettings(**{**stamped, name: value})
