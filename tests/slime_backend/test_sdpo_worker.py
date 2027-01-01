"""SDPO's worker hooks on CPU torch: the steps that the worker module writes out against the library's general hooks.

``reef/train/slime_backend/objectives/sdpo/worker.py`` writes the loss and the self-teacher's pass as explicit steps.
For every setting of SDPO's method they must give what ``distill_loss`` and ``distill_actor_pre_train`` give. The
tests run both on the same inputs (``tests/support/distill_worker_cpu.py``), with the Megatron and Slime functions replaced by
plain ones.
"""

from __future__ import annotations

import sys

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from tests.support.distill_cpu import install_cpu_batch_adapters
from tests.support.distill_worker_cpu import (
    PASS_VOCAB_SIZE,
    assert_same_loss,
    loss_and_gradient,
    top_k_loss_inputs,
    two_step_teacher_passes,
)

from reef.train.slime_backend.objectives.distill import objective
from reef.train.slime_backend.objectives.distill.algorithm import TEACHER_BATCH_KEYS
from reef.train.slime_backend.objectives.sdpo import worker
from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoAlgorithm, SdpoSettings

TOP_K_KEYS = TEACHER_BATCH_KEYS[1:]


@pytest.mark.property
@pytest.mark.parametrize("divergence", ["jsd", "forward", "reverse"])
@pytest.mark.parametrize(
    # Compare each divergence on single-id, partial and complete supports. Zero-weight rows are independent of K.
    ("top_k", "skip", "cap", "level", "rollout_log_probs", "sample_weights"),
    [
        (1, 0, 2.0, "token", True, [1.0, 1.0]),
        (11, 0, 1.2, "sequence", True, [1.0, 1.0]),
        (4, 1, 0.5, "token", False, [0.0, 1.0]),
        (4, 0, 0.0, "token", True, [0.0, 0.0]),
        (4, 0, 0.0, "token", True, [0.5, 1.5]),
    ],
)
def test_the_written_out_loss_is_the_library_loss(
    monkeypatch: pytest.MonkeyPatch,
    divergence: str,
    top_k: int,
    skip: int,
    cap: float,
    level: str,
    rollout_log_probs: bool,
    sample_weights: list[float],
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    settings = SdpoSettings(
        divergence=divergence,
        top_k=top_k,
        skip_response_tokens=skip,
        importance_sampling_cap=cap,
        importance_sampling_level=level,
    )
    args, batch = top_k_loss_inputs(
        SdpoAlgorithm(), settings, sample_weights=sample_weights, rollout_log_probs=rollout_log_probs
    )
    expected = loss_and_gradient(objective.distill_loss, args, batch)

    def no_library_loss(*_arguments):
        raise AssertionError("SDPO's method does not call the library's general loss")

    # The algorithm's hook runs its own steps for these settings and avoids recomputing student log-probs.
    monkeypatch.setattr(worker, "distill_loss", no_library_loss)

    def forbid_log_probs(*_args, **_kwargs):
        raise AssertionError("sdpo_loss must reuse sampled_log_probs instead of calling get_log_probs_and_entropy")

    monkeypatch.setattr(
        sys.modules["slime.backends.megatron_utils.loss"], "get_log_probs_and_entropy", forbid_log_probs
    )
    actual = loss_and_gradient(worker.sdpo_loss, args, batch)

    assert_same_loss(actual, expected)
    loss, metrics, gradient = actual
    assert ("distill_is_weight" in metrics) == (cap > 0)
    assert metrics["distill_sample_weight"].item() == sum(sample_weights)
    # A sample of weight 0 adds nothing to the loss: a step of only such samples has a zero loss and gradient.
    if not any(sample_weights):
        assert loss.item() == 0.0
        assert not gradient.any()
    assert not gradient[1].any()
    if skip:
        assert not gradient[0].any() and not gradient[3].any()
    if sample_weights[0] == 0:
        assert not gradient[:3].any()
    # The skipped tokens leave a copy of the masks, not the batch's own.
    assert torch.equal(batch["loss_masks"][0], torch.tensor([1.0, 0.0, 1.0]))


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(0, 100), st.integers(1, PASS_VOCAB_SIZE))
@example(0, 1)
@example(5, 1)
@example(100, 1)
@example(0, 3)
@example(5, 3)
@example(100, 3)
def test_two_steps_gather_the_teacher_at_the_actual_student_support(rate, top_k):
    with pytest.MonkeyPatch.context() as patch:
        check_updates(patch, rate / 100, top_k)


def check_updates(monkeypatch, update_rate, top_k):
    settings = SdpoSettings(teacher_update_rate=update_rate, top_k=top_k)
    expected = two_step_teacher_passes(monkeypatch, objective.distill_actor_pre_train, SdpoAlgorithm(), settings)

    def no_library_pass(*_arguments):
        raise AssertionError("SDPO's method does not call the library's general hook")

    monkeypatch.setattr(worker, "distill_actor_pre_train", no_library_pass)
    run = two_step_teacher_passes(monkeypatch, worker.sdpo_actor_pre_train, SdpoAlgorithm(), settings)

    for batch, expected_batch in ((run.first, expected.first), (run.second, expected.second)):
        assert "distill_teacher_log_probs" not in batch
        for key in TOP_K_KEYS:
            for values, expected_values in zip(batch[key], expected_batch[key], strict=True):
                assert torch.equal(values, expected_values), key
    assert [ids.shape for ids in run.first["distill_teacher_topk_ids"]] == [(2, top_k), (1, top_k), (1, top_k)]
    # Each step has two passes: the student's over its own sequences, then the teacher's over the teacher sequences.
    assert run.passes == expected.passes
    assert len(run.passes) == 4
    assert run.timed == expected.timed == ["distill_teacher", "distill_teacher"]
    # After each pass the model holds the trained weights again.
    assert run.weights == expected.weights == [2.0, 2.0, 2.0]

    # The fake actor has a bfloat16 scalar weight. Its second teacher is an EMA between 1 and 2.
    columns = torch.arange(1, PASS_VOCAB_SIZE + 1).float()
    updated = torch.tensor(1.0 + update_rate, dtype=torch.bfloat16).item()
    for batch, scale in ((run.first, 1.0), (run.second, updated)):
        for i, length in enumerate(batch["response_lengths"]):
            student = batch["tokens"][i]
            teacher = batch["teacher_tokens"][i]
            ranks = torch.outer(student[-length - 1 : -1].float(), columns).sin()
            ids = batch["distill_teacher_topk_ids"][i]
            assert torch.equal(ids.sort(-1).values, ranks.topk(top_k).indices.sort(-1).values)
            dense = (torch.outer(teacher[-length - 1 : -1].float(), columns).sin() * scale).log_softmax(-1)
            torch.testing.assert_close(batch["distill_teacher_topk_log_probs"][i], dense.gather(-1, ids))
            reply = teacher[-length:, None]
            torch.testing.assert_close(batch["distill_teacher_sampled_log_probs"][i], dense.gather(-1, reply)[:, 0])
    # The self-teacher: a rate of 0 keeps the weights of the start, and a higher rate follows the trained weights.
    same_teacher = all(
        torch.equal(before, after)
        for before, after in zip(
            run.first["distill_teacher_sampled_log_probs"],
            run.second["distill_teacher_sampled_log_probs"],
            strict=True,
        )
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
    settings = SdpoSettings(top_k_source="teacher", top_k=2)
    run = two_step_teacher_passes(monkeypatch, worker.sdpo_actor_pre_train, SdpoAlgorithm(), settings)
    assert len(delegated) == 2 and delegated[0] is run.first and delegated[1] is run.second
    assert len(run.passes) == 2 and run.weights == [2.0, 2.0, 2.0]
    for batch in delegated:
        assert [ids.shape for ids in batch["distill_teacher_topk_ids"]] == [(2, 2), (1, 2), (1, 2)]
        assert torch.isfinite(torch.cat(batch["distill_teacher_sampled_log_probs"])).all()
