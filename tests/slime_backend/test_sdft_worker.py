"""SDFT's worker functions on CPU torch: the steps that the worker module writes out against the library's general
ones.

``reef/train/slime_backend/objectives/sdft/worker.py`` writes the loss and the self-teacher's pass as explicit steps.
For every setting of SDFT's method they must give what ``distill_loss`` and ``distill_actor_pre_train`` give. The
tests run both on the inputs of the distillation parity tests (``tests/support/distill_cpu.py``), with the Megatron and Slime batch
functions replaced by plain ones.
"""

from __future__ import annotations

import sys
from argparse import Namespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from reef.train.slime_backend.objectives.distill import objective
from reef.train.slime_backend.objectives.sdft import worker
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm, SdftSettings
from tests.support.distill_cpu import install_cpu_batch_adapters, student_and_teacher_rows
from tests.support.distill_worker_cpu import (
    PASS_VOCAB_SIZE,
    RESPONSE_LENGTHS,
    SAMPLED_TOKENS,
    assert_same_loss,
    loss_and_gradient,
    two_step_teacher_passes,
)


def loss_inputs(settings: SdftSettings, *, rollout_log_probs: bool) -> tuple[Namespace, dict]:
    """The worker's arguments and one micro-batch of two samples, as the teacher pass leaves it."""
    student, teacher_rows = student_and_teacher_rows(seed=7)
    args = Namespace(score_centering=False, calculate_per_token_loss=False, log_probs_chunk_size=2)
    SdftAlgorithm().apply_driver_options(args, settings)
    batch = {
        "total_lengths": [length + 1 for length in RESPONSE_LENGTHS],
        "response_lengths": RESPONSE_LENGTHS,
        "unconcat_tokens": [
            torch.cat([torch.tensor([0]), tokens]) for tokens in SAMPLED_TOKENS.split(RESPONSE_LENGTHS)
        ],
        "loss_masks": [torch.tensor([1.0, 0.0, 1.0]), torch.ones(2)],
        "distill_sample_weights": [1.0, 1.0],
        "distill_teacher_log_probs": [rows.to(torch.float16) for rows in teacher_rows.split(RESPONSE_LENGTHS)],
    }
    if rollout_log_probs:
        # The old-policy log-probabilities that the actor computes with the weights of the job's start.
        sampler = torch.log_softmax(student + 0.5 * torch.sin(student), dim=-1)
        batch["log_probs"] = list(sampler.gather(-1, SAMPLED_TOKENS[:, None])[:, 0].split(RESPONSE_LENGTHS))
    return args, batch


@pytest.mark.property
@pytest.mark.parametrize("divergence", ["forward", "reverse", "jsd"])
@pytest.mark.parametrize(
    # The steps after the divergence do not depend on each other, so each row changes several of them.
    ("skip", "cap", "level", "rollout_log_probs"),
    [(0, 2.0, "sequence", True), (0, 1.2, "token", True), (1, 2.0, "sequence", False), (0, 0.0, "sequence", True)],
)
def test_the_written_out_loss_is_the_library_loss(
    monkeypatch: pytest.MonkeyPatch, divergence: str, skip: int, cap: float, level: str, rollout_log_probs: bool
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    settings = SdftSettings(
        divergence=divergence, skip_response_tokens=skip, importance_sampling_cap=cap, importance_sampling_level=level
    )
    args, batch = loss_inputs(settings, rollout_log_probs=rollout_log_probs)
    expected_loss, expected_metrics, expected_gradient = loss_and_gradient(objective.distill_loss, args, batch)

    def no_library_loss(*_arguments):
        raise AssertionError("SDFT's method does not call the library's general loss")

    # The algorithm's hook runs its own steps for these settings and avoids recomputing student log-probs.
    monkeypatch.setattr(worker, "distill_loss", no_library_loss)

    def forbid_log_probs(*_args, **_kwargs):
        raise AssertionError("sdft_loss must reuse sampled_log_probs instead of calling get_log_probs_and_entropy")

    monkeypatch.setattr(
        sys.modules["slime.backends.megatron_utils.loss"], "get_log_probs_and_entropy", forbid_log_probs
    )
    if cap == 0:

        def forbid_sampled(*_args, **_kwargs):
            raise AssertionError("without importance weights, sdft_loss does not read the sampled log-probs")

        monkeypatch.setattr(worker, "full_vocabulary_divergences_with_sampled", forbid_sampled)
    loss, metrics, gradient = loss_and_gradient(worker.sdft_loss, args, batch)

    assert_same_loss((loss, metrics, gradient), (expected_loss, expected_metrics, expected_gradient))
    assert not gradient[1].any()
    if skip:
        assert not gradient[0].any() and not gradient[3].any()
    assert ("distill_is_weight" in metrics) == (cap > 0)
    # The skipped tokens leave a copy of the masks, not the batch's own.
    assert torch.equal(batch["loss_masks"][0], torch.tensor([1.0, 0.0, 1.0]))


@pytest.mark.property
@settings(max_examples=18, deadline=None)
@given(
    recorded=st.lists(st.booleans(), min_size=1, max_size=6),
    level=st.sampled_from(["token", "sequence"]),
    actor=st.booleans(),
)
@example(recorded=[True, False], level="sequence", actor=True)
@example(recorded=[False, True], level="token", actor=False)
def test_distill_importance_weights_select_the_reference_per_row(recorded, level, actor):
    # Student p=0.5, recorded q=0.25, actor q=1.0. Only absent rows can use the actor or student.
    lengths = list(range(1, len(recorded) + 1))
    masks = [torch.ones(n) for n in lengths]
    student = [torch.full((n,), 0.5).log().requires_grad_() for n in lengths]
    sampler = [torch.full((n,), 0.25 if present else 1.0).log() for n, present in zip(lengths, recorded, strict=True)]
    batch = {}
    if actor:
        batch["log_probs"] = [torch.zeros(n) for n in lengths]
    if all(recorded):
        batch["rollout_log_probs"] = sampler
    elif any(recorded):
        batch.update(distill_sampler_present=recorded, distill_sampler_log_probs=sampler)

    def reduce(values):
        return sum(row.mean() for row in values.split(lengths))

    weights, metrics = objective.truncated_importance_weights(
        Namespace(), batch, torch.empty(0), masks, reduce, cap=2.0, level=level, student_log_probs=student
    )
    expected = [2.0 if present else (0.5 if actor else 1.0) for present in recorded]
    for weight, value in zip(weights, expected, strict=True):
        assert not weight.requires_grad
        torch.testing.assert_close(weight, torch.full_like(weight, value))
    assert metrics["distill_is_weight"].item() == pytest.approx(sum(expected))


@pytest.mark.property
def test_mixed_sampler_gradients_match_an_explicit_per_row_reference(monkeypatch):
    install_cpu_batch_adapters(monkeypatch)
    for level in ("token", "sequence"):
        config = SdftSettings(importance_sampling_cap=2.0, importance_sampling_level=level)
        args, batch = loss_inputs(config, rollout_log_probs=True)
        for index in (0, 1):
            for offset in (-1.0, 0.25, 1.0):
                reference = list(batch["log_probs"])
                reference[index] = reference[index] - offset
                expected = loss_and_gradient(worker.sdft_loss, args, {**batch, "rollout_log_probs": reference})
                # The placeholder in an unrecorded row must have no influence on loss or gradient.
                for fill in (0.0, -90.0):
                    mixed = {
                        **batch,
                        "distill_sampler_present": [index == 0, index == 1],
                        "distill_sampler_log_probs": [
                            row if i == index else torch.full_like(row, fill) for i, row in enumerate(reference)
                        ],
                    }
                    assert_same_loss(loss_and_gradient(worker.sdft_loss, args, mixed), expected)


@pytest.mark.integration
@pytest.mark.parametrize("update_rate", [0.0, 0.5, 1.0])
def test_the_written_out_teacher_pass_is_the_library_pass(monkeypatch: pytest.MonkeyPatch, update_rate: float) -> None:
    settings = SdftSettings(teacher_update_rate=update_rate)
    expected = two_step_teacher_passes(monkeypatch, objective.distill_actor_pre_train, SdftAlgorithm(), settings)

    def no_library_pass(*_arguments):
        raise AssertionError("SDFT's method does not call the library's general hook")

    monkeypatch.setattr(worker, "distill_actor_pre_train", no_library_pass)
    run = two_step_teacher_passes(monkeypatch, worker.sdft_actor_pre_train, SdftAlgorithm(), settings)
    key = "distill_teacher_log_probs"
    for batch, reference in ((run.first, expected.first), (run.second, expected.second)):
        for rows, expected_rows in zip(batch[key], reference[key], strict=True):
            assert torch.equal(rows, expected_rows)
    assert [rows.shape for rows in run.first[key]] == [
        (2, PASS_VOCAB_SIZE),
        (1, PASS_VOCAB_SIZE),
        (1, PASS_VOCAB_SIZE),
    ]
    assert run.timed == expected.timed == ["distill_teacher", "distill_teacher"]
    # After each pass the model holds the trained weights again.
    assert run.weights == expected.weights == [2.0, 2.0, 2.0]
    # The self-teacher: a rate of 0 keeps the weights of the start, and a higher rate follows the trained weights.
    same_teacher = all(
        torch.equal(before, after) for before, after in zip(run.first[key], run.second[key], strict=True)
    )
    assert same_teacher == (update_rate == 0.0)


@pytest.mark.integration
def test_an_option_outside_the_method_scores_with_the_library_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    # Run the shared implementation and record the actual batches delegated to it.
    delegated = []

    def score(actor, batch):
        delegated.append(batch)
        objective.distill_actor_pre_train(actor, batch)

    monkeypatch.setattr(worker, "distill_actor_pre_train", score)
    settings = SdftSettings(divergence="reverse", top_k=2)
    run = two_step_teacher_passes(monkeypatch, worker.sdft_actor_pre_train, SdftAlgorithm(), settings)
    assert len(delegated) == 2 and delegated[0] is run.first and delegated[1] is run.second
    assert len(run.passes) == 2 and run.weights == [2.0, 2.0, 2.0]
    for batch in delegated:
        assert [ids.shape for ids in batch["distill_teacher_topk_ids"]] == [(2, 2), (1, 2), (1, 2)]
        assert torch.isfinite(torch.cat(batch["distill_teacher_sampled_log_probs"])).all()
