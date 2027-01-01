"""The distillation base of the Slime backend: what every distilling family gets from ``DistillAlgorithm``.

Torch/ray free: a toy family subclasses the base under its own prefix, the
way ``recipes/<name>/slime/`` does, and the tests exercise the flags, the
settings stamped on ``args``, the seven-column wire row and the payload
checks. The kernels are pinned in ``test_distill_parity.py``.
"""

from __future__ import annotations

import ast
from argparse import Namespace
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.trajectory.atif import source_record_id
from reef.protocol.samples import TrajectorySample
from reef.train.slime_backend.objectives.distill.algorithm import (
    DistillAlgorithm,
    DistillAlgorithmSettings,
    settings_from_args,
)
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.preparation import to_slime_rollout_data
from tests.support.trajectories import policy_trajectory

STUDENT_TOKENS = [5, 6, 7, 1, 2, 3]  # three prompt ids, three response ids
STUDENT_LOSS_MASK = [1, 1, 1]
STUDENT_LOG_PROBS = [-0.1, -0.2, -0.3]
TEACHER_TOKENS = [9, 9, 9, 9, 1, 2, 3]


@dataclass(frozen=True)
class ToySettings(DistillAlgorithmSettings):
    """A recipe's defaults: a separate teacher with the reverse KL at the sampled token."""

    teacher: str = "separate"
    divergence: str = "reverse"
    top_k: int = 32
    teacher_checkpoint: str = "/models/teacher"
    importance_sampling_cap: float = 0.0


def toy_actor_pre_train(actor, rollout_data):
    """The toy family's teacher pass; no test calls it on a worker."""


def toy_loss(args, batch, logits, sum_of_sample_mean):
    """The toy family's loss; no test calls it on a worker."""


class ToyAlgorithm(DistillAlgorithm):
    loss_family = "toydistill"
    settings_type = ToySettings
    before_train = f"{__name__}:toy_actor_pre_train"
    loss = f"{__name__}:toy_loss"


#: The recipe declaration that provides the toy family.
TOY = f"{__name__}:ToyAlgorithm"


@pytest.fixture
def toy_family():
    return resolve_loss_family(TOY)


def _sample() -> TrajectorySample:
    sample = policy_trajectory("i1", STUDENT_TOKENS, STUDENT_LOSS_MASK, STUDENT_LOG_PROBS, 0.0, artifact_id="v0")
    return sample.with_training(teacher_tokens=TEACHER_TOKENS)


def _payload(teacher_tokens: list[Any], sample_weight: Any = 1.0, **overrides: Any) -> dict[str, Any]:
    row = ["i1", STUDENT_TOKENS, STUDENT_LOSS_MASK, STUDENT_LOG_PROBS, 0.0, teacher_tokens, sample_weight]
    return {"samples": [row], "rollout_ids": [0], "external_step_sizes": [1], "loss": "toydistill", **overrides}


@pytest.mark.property
@given(st.integers(1, 99), st.integers(0, 12), st.integers(1, 8))
@example(30, 3, 2)
def test_reordered_flags_overwrite_every_distillation_setting_and_preserve_other_arguments(beta, skipped, cap):
    toy_family = resolve_loss_family(TOY)
    options = [
        "--toydistill-teacher=self",
        "--toydistill-divergence=jsd",
        "--toydistill-top-k=0",
        "--toydistill-teacher-update-rate=0.02",
        f"--toydistill-importance-sampling-cap={cap}",
        f"--toydistill-skip-response-tokens={skipped}",
        f"--toydistill-jsd-beta={beta / 100}",
        "--lr=1",
    ]
    settings, remaining = toy_family.parse_driver_options(options)
    assert toy_family.parse_driver_options(options[::-1]) == (settings, remaining)
    assert settings == ToySettings(
        teacher="self",
        divergence="jsd",
        top_k=0,
        teacher_update_rate=0.02,
        importance_sampling_cap=float(cap),
        skip_response_tokens=skipped,
        jsd_beta=beta / 100,
    )
    assert remaining == ["--lr=1"]
    args = Namespace()
    toy_family.apply_driver_options(args, settings)
    assert args.loss_family == "toydistill"
    stamped = settings_from_args(args)
    assert stamped == DistillAlgorithmSettings(**vars(settings))
    assert stamped.exact and stamped.teacher_checkpoint == "/models/teacher"

    # A later job reuses the driver's namespace but supplies no options.
    toy_family.apply_driver_options(args, None)
    assert settings_from_args(args) == DistillAlgorithmSettings(**vars(ToySettings()))
    assert (args.distill_teacher, args.distill_divergence, args.distill_top_k) == ("separate", "reverse", 32)
    assert toy_family.bind(settings) is toy_family
    with pytest.raises(TypeError, match="ToySettings"):
        toy_family.bind(Namespace())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("teacher", "oracle"),
        ("divergence", "hellinger"),
        ("top_k", -1),
        ("top_k", 2.5),
        ("teacher_update_rate", 1.5),
        ("teacher_update_rate", -0.1),
        ("teacher_checkpoint", 3),
        ("teacher_checkpoint", ""),
        ("advantage_clip", -1.0),
        ("advantage_clip", float("nan")),
        ("advantage_clip", float("inf")),
        ("advantage_clip", True),
        ("importance_sampling_cap", -1.0),
        ("importance_sampling_cap", float("nan")),
        ("skip_response_tokens", -1),
        ("jsd_beta", 1.0),
        ("top_k_source", "oracle"),
        ("top_k_distribution", "flat"),
        ("importance_sampling_level", "batch"),
    ],
)
def test_worker_rejects_a_corrupted_driver_setting(toy_family, name: str, value: Any) -> None:
    args = Namespace()
    toy_family.apply_driver_options(args, ToySettings())
    pristine = settings_from_args(args)
    assert pristine == DistillAlgorithmSettings(**vars(ToySettings()))
    setattr(args, f"distill_{name}", value)
    with pytest.raises(ValueError, match=name):
        settings_from_args(args)
    toy_family.apply_driver_options(args, ToySettings())
    assert settings_from_args(args) == pristine


@pytest.mark.property
def test_advantage_clipping_requires_sampled_reverse_kl() -> None:
    for divergence, top_k, distribution in product(("forward", "jsd", "reverse"), (0, 1, 4), ("renormalized", "tail")):
        settings = DistillAlgorithmSettings(divergence=divergence, top_k=top_k, top_k_distribution=distribution)
        if divergence == "reverse" and top_k and distribution == "renormalized":
            assert replace(settings, advantage_clip=1.0).advantage_clip == 1.0
        else:
            with pytest.raises(ValueError, match="advantage_clip requires sampled reverse KL"):
                replace(settings, advantage_clip=1.0)


@pytest.mark.property
def test_distillation_requires_one_step_and_trainer_probabilities_after_driver_projection(toy_family):
    for loss, use_rollout, steps in product(
        ("custom_loss", "policy_loss", "sft_loss"), (False, True), (None, 1, 2, 4)
    ):
        args = Namespace(loss_type=loss, use_rollout_logprobs=use_rollout, num_steps_per_rollout=steps)
        toy_family.apply_driver_options(args, None)
        if loss != "custom_loss":
            error = "loss-type custom_loss"
        elif use_rollout:
            error = "remove --use-rollout-logprobs"
        elif steps not in (None, 1):
            error = "num-steps-per-rollout"
        else:
            toy_family.validate_backend_args(args)
            continue
        with pytest.raises(RuntimeError, match=error):
            toy_family.validate_backend_args(args)


@pytest.mark.property
def test_selecting_the_support_with_the_student_needs_zero_dropout(toy_family):
    for source, top_k, attention, hidden in product(("student", "teacher"), (0, 1, 8), (0.0, 0.1), (0.0, 0.1)):
        args = Namespace(
            loss_type="custom_loss",
            use_rollout_logprobs=False,
            num_steps_per_rollout=1,
            attention_dropout=attention,
            hidden_dropout=hidden,
        )
        toy_family.apply_driver_options(args, ToySettings(top_k_source=source, top_k=top_k))
        if source == "student" and top_k and (attention or hidden):
            with pytest.raises(RuntimeError, match="dropout"):
                toy_family.validate_backend_args(args)
        else:
            toy_family.validate_backend_args(args)


@pytest.mark.property
def test_distillation_keeps_partial_sampler_values_only_in_its_own_columns(toy_family):
    for count in range(1, 5):
        for recorded in product((False, True), repeat=count):
            rows = []
            for i, present in enumerate(recorded):
                row = toy_family.shape_sample_row(_sample().with_training(distill_sample_weight=i))
                rows.append([*row[:3], row[3] if present else [], *row[4:]])
            payload = _payload(
                TEACHER_TOKENS, samples=rows, rollout_ids=list(range(count)), external_step_sizes=[count]
            )
            data = to_slime_rollout_data(payload, toy_family)
            assert data["tokens"] == [STUDENT_TOKENS] * count
            assert data["teacher_tokens"] == [TEACHER_TOKENS] * count
            assert data["distill_sample_weights"] == list(range(count))
            if all(recorded):
                assert data["rollout_log_probs"] == [STUDENT_LOG_PROBS] * count
            else:
                assert "rollout_log_probs" not in data
            if any(recorded) and not all(recorded):
                assert data["distill_sampler_present"] == list(recorded)
                assert data["distill_sampler_log_probs"] == [
                    STUDENT_LOG_PROBS if present else [0.0] * 3 for present in recorded
                ]
            else:
                assert "distill_sampler_present" not in data and "distill_sampler_log_probs" not in data


@pytest.mark.property
def test_mixed_distillation_requires_finite_sampler_values_for_the_full_response(toy_family):
    row = toy_family.shape_sample_row(_sample())
    malformed = [[0.0] * count for count in (1, 2, 4)]
    for index in range(3):
        for invalid in (float("inf"), float("-inf"), float("nan")):
            values = [0.0, -0.5, -1.0]
            values[index] = invalid
            malformed.append(values)
    for values in malformed:
        for index in (0, 1):
            rows = [[*row[:3], values if i == index else [], *row[4:]] for i in (0, 1)]
            payload = _payload(TEACHER_TOKENS, samples=rows, rollout_ids=[0, 1], external_step_sizes=[2])
            with pytest.raises(ValueError, match=f"sample {index}"):
                to_slime_rollout_data(payload, toy_family)


@pytest.mark.property
def test_the_payload_rejects_an_invalid_sample_weight(toy_family):
    family = resolve_loss_family(TOY)
    for weight in (-1.0, "1", None, float("nan"), True, False, float("inf"), -float("inf"), -1e-20, 0, 0.5, 2.0):
        payload = _payload(TEACHER_TOKENS, sample_weight=weight)
        if type(weight) in (int, float) and 0 <= weight < float("inf"):
            assert to_slime_rollout_data(payload, family)["distill_sample_weights"] == [weight]
        else:
            with pytest.raises(ValueError, match="sample_weight"):
                to_slime_rollout_data(payload, family)


@pytest.mark.integration
def test_the_payload_rejects_a_teacher_sequence_that_does_not_end_with_the_response(toy_family) -> None:
    family = resolve_loss_family(TOY)
    for prefix in ([9], [9, 8, 7], list(range(10))):
        teacher = [*prefix, 1, 2, 3]
        assert to_slime_rollout_data(_payload(teacher), family)["teacher_tokens"] == [teacher]
        for index in (-1, -2, -3):
            corrupted = teacher.copy()
            corrupted[index] += 1
            with pytest.raises(ValueError, match="end with the student's response ids"):
                to_slime_rollout_data(_payload(corrupted), family)
    with pytest.raises(ValueError, match="carry a prompt"):
        to_slime_rollout_data(_payload([1, 2, 3]), resolve_loss_family(TOY))
    with pytest.raises(ValueError, match="sequence of integers"):
        to_slime_rollout_data(_payload([9, "1", 2, 3]), resolve_loss_family(TOY))
    with pytest.raises(ValueError, match="must be \\[source_id"):
        to_slime_rollout_data(
            {"samples": [["i1", [5, 1], [1], [-0.1], 0.0]], "rollout_ids": [0], "loss": "toydistill"},
            resolve_loss_family(TOY),
        )
    with pytest.raises(ValueError, match="must omit advantages"):
        to_slime_rollout_data(_payload(TEACHER_TOKENS, advantages=[1.0]), resolve_loss_family(TOY))


@pytest.mark.integration
def test_the_base_never_registers_a_family_or_imports_adapters_even_on_cold_start() -> None:
    # The base is backend machinery: recipes build their families on it,
    # and it stays family-blind toward reef_adapters like the rest of the backend contract.
    package = Path(__file__).resolve().parents[2] / "reef" / "train" / "slime_backend" / "objectives" / "distill"
    paths = sorted(package.rglob("*.py"))
    assert paths
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "reef_adapters" not in node.module, path
                assert node.module != "reef.train.slime_backend.objectives.loss_families", path
            if isinstance(node, ast.Import):
                assert all("reef_adapters" not in alias.name for alias in node.names), path
    with pytest.raises(Exception, match="unsupported Slime loss family 'distill'"):
        resolve_loss_family("distill")

    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithmSettings\n"
                "assert DistillAlgorithmSettings\n"
                "assert not any('reef_adapters' in key for key in sys.modules)\n"
                "assert not {'torch','slime','ray'} & sys.modules.keys()\n"
            ),
        ],
        check=True,
    )


@pytest.mark.property
def test_distillation_rejects_per_token_loss_with_skipped_response_tokens():
    algorithm = ToyAlgorithm()
    for per_token, skip in product((True, False), (0, 1, 2, 8)):
        args = Namespace(num_steps_per_rollout=1, calculate_per_token_loss=per_token)
        algorithm.apply_driver_options(args, ToySettings(skip_response_tokens=skip))
        if per_token and skip:
            with pytest.raises(RuntimeError, match="cannot combine per-token loss with skipped response tokens"):
                algorithm.validate_specific_args(args, "distillation")
        else:
            algorithm.validate_specific_args(args, "distillation")


# Fixes: 5dee0a19e
@pytest.mark.property
@given(st.lists(st.one_of(st.none(), st.integers(1, 100)), min_size=1, max_size=8), st.integers(0, 2))
@example([7, 20], 0)
@example([1, 2, 3], 0)
@example([7, None], 1)
def test_distillation_accepts_only_complete_sampler_rows_and_full_token_denominators(scores, skipped):
    payload = _payload(TEACHER_TOKENS)
    algorithm = resolve_loss_family(TOY)
    sample = _sample()
    row = algorithm.shape_sample_row(sample)
    assert (
        row
        == payload["samples"][0]
        == [source_record_id(sample), STUDENT_TOKENS, STUDENT_LOSS_MASK, STUDENT_LOG_PROBS, 0.0, TEACHER_TOKENS, 1.0]
    )
    assert algorithm.shape_sample_row(sample.with_training(distill_sample_weight=0))[6] == 0.0

    weights = [(i + 1) / 2 for i in range(len(scores))]
    samples = [
        [f"i{i}", *row[1:3], [] if score is None else [-score / 100] * 3, *row[4:6], weights[i]]
        for i, score in enumerate(scores)
    ]
    payload.update(samples=samples, rollout_ids=list(range(len(scores))), external_step_sizes=[len(scores)])
    data = to_slime_rollout_data(payload, algorithm)
    assert data["loss"] == "toydistill" and data["response_lengths"] == [3] * len(scores)
    assert data["tokens"] == [STUDENT_TOKENS] * len(scores)
    assert data["teacher_tokens"] == [TEACHER_TOKENS] * len(scores)
    assert data["distill_sample_weights"] == weights
    assert algorithm.rollout_data_keys[:2] == ("teacher_tokens", "distill_sample_weights")
    assert "rollout_log_probs" not in algorithm.external_batch_keys
    assert set(algorithm.external_batch_keys) >= {
        "distill_sample_weights",
        "distill_teacher_log_probs",
    }
    assert set(algorithm.rollout_log_skip_keys) >= {"teacher_tokens", "distill_teacher_topk_ids"}
    if None in scores:
        assert "rollout_log_probs" not in data
    else:
        assert data["rollout_log_probs"] == [sample[3] for sample in samples]
    # Repair every missing score and reverse the wire order before a second dispatch.
    repaired = [[s[0], s[1], s[2], s[3] or STUDENT_LOG_PROBS, *s[4:]] for s in reversed(samples)]
    fixed = to_slime_rollout_data({**payload, "samples": repaired}, algorithm)
    assert fixed["rollout_log_probs"] == [s[3] for s in repaired]
    assert fixed["distill_sample_weights"] == weights[::-1]
    args = Namespace(num_steps_per_rollout=1, calculate_per_token_loss=True)
    algorithm.apply_driver_options(args, ToySettings(skip_response_tokens=skipped))
    if skipped:
        with pytest.raises(RuntimeError, match="cannot combine per-token loss with skipped response tokens"):
            algorithm.validate_specific_args(args, "distillation")
    else:
        algorithm.validate_specific_args(args, "distillation")
