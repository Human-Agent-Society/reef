"""OPD's worker hooks on CPU torch: the steps that the worker module writes out against the library's general hooks.

``reef/train/slime_backend/objectives/opd/worker.py`` writes the loss and the teacher's scores as explicit steps. For
every setting of OPD's method they must give what ``distill_loss`` and ``distill_actor_pre_train`` give. The tests
run both on the same inputs (``tests/support/distill_worker_cpu.py``), with the Megatron and Slime functions replaced by plain
ones.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from types import SimpleNamespace

import pytest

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
from reef.train.slime_backend.objectives.distill.teacher import TEACHER_TAG
from reef.train.slime_backend.objectives.opd import worker
from reef.train.slime_backend.objectives.opd.algorithm import OpdAlgorithm, OpdSettings

TOP_K_KEYS = TEACHER_BATCH_KEYS[1:]
CHECKPOINT = "/models/teacher"


@pytest.mark.property
@pytest.mark.parametrize("advantage_clip", [0.0, 0.5])
@pytest.mark.parametrize(
    # OPD reads only the sampled log probability. The unused head may have one or several entries.
    ("top_k", "skip", "cap", "level", "rollout_log_probs"),
    [
        (1, 0, 0.0, "token", False),
        (4, 1, 1.2, "token", True),
        (1, 0, 2.0, "sequence", True),
        (4, 1, 2.0, "sequence", False),
    ],
)
def test_the_written_out_loss_is_the_library_loss(
    monkeypatch: pytest.MonkeyPatch,
    advantage_clip: float,
    top_k: int,
    skip: int,
    cap: float,
    level: str,
    rollout_log_probs: bool,
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    settings = OpdSettings(
        teacher_checkpoint=CHECKPOINT,
        top_k=top_k,
        advantage_clip=advantage_clip,
        skip_response_tokens=skip,
        importance_sampling_cap=cap,
        importance_sampling_level=level,
    )
    args, batch = top_k_loss_inputs(
        OpdAlgorithm(), settings, sample_weights=[1.0, 1.0], rollout_log_probs=rollout_log_probs
    )
    expected = loss_and_gradient(objective.distill_loss, args, batch)

    def no_library_loss(*_arguments):
        raise AssertionError("OPD's method does not call the library's general loss")

    # The algorithm's hook runs its own steps for these settings and avoids recomputing student log-probs.
    monkeypatch.setattr(worker, "distill_loss", no_library_loss)

    def forbid_log_probs(*_args, **_kwargs):
        raise AssertionError("opd_loss must reuse sampled_log_probs instead of calling get_log_probs_and_entropy")

    monkeypatch.setattr(
        sys.modules["slime.backends.megatron_utils.loss"], "get_log_probs_and_entropy", forbid_log_probs
    )
    actual = loss_and_gradient(worker.opd_loss, args, batch)

    assert_same_loss(actual, expected)
    _, metrics, gradient = actual
    assert ("distill_is_weight" in metrics) == (cap > 0)
    # The loss reads the student only at the tokens that it sampled: a token that the mask or the skipped
    # tokens leave out has no gradient.
    assert not gradient[1].any()
    assert gradient[2].any()
    assert gradient[0].any() == (skip == 0)
    assert gradient[3].any() == (skip == 0)
    # The softmax score is invariant to a constant logit offset in each vocabulary row.
    torch.testing.assert_close(gradient.sum(-1), torch.zeros_like(gradient[:, 0]), atol=1e-12, rtol=0)
    # The skipped tokens leave a copy of the masks, not the batch's own.
    assert torch.equal(batch["loss_masks"][0], torch.tensor([1.0, 0.0, 1.0]))


@pytest.mark.property
def test_every_checkpoint_head_width_keeps_the_same_sampled_scores_for_both_steps(monkeypatch):
    baseline = None
    for top_k in range(1, PASS_VOCAB_SIZE + 1):
        run = checkpoint_passes(monkeypatch, top_k)
        scores = torch.cat(run.first["distill_teacher_sampled_log_probs"])
        if baseline is None:
            baseline = scores
        torch.testing.assert_close(scores, baseline)
        for i, length in enumerate(run.first["response_lengths"]):
            tokens = run.first["teacher_tokens"][i]
            logits = torch.outer(tokens[-length - 1 : -1].float(), torch.arange(1, PASS_VOCAB_SIZE + 1).float()).sin()
            dense = (7 * logits).log_softmax(-1)
            ids = run.first["distill_teacher_topk_ids"][i]
            assert torch.equal(ids.sort(-1).values, dense.topk(top_k).indices.sort(-1).values)
            torch.testing.assert_close(run.first["distill_teacher_topk_log_probs"][i], dense.gather(-1, ids))
            torch.testing.assert_close(
                run.first["distill_teacher_sampled_log_probs"][i], dense.gather(-1, tokens[-length:, None])[:, 0]
            )


def checkpoint_passes(monkeypatch, top_k):
    settings = OpdSettings(teacher_checkpoint=CHECKPOINT, top_k=top_k)
    expected = two_step_teacher_passes(monkeypatch, objective.distill_actor_pre_train, OpdAlgorithm(), settings)

    def no_library_pass(*_arguments):
        raise AssertionError("OPD's method does not call the library's general hook")

    monkeypatch.setattr(worker, "distill_actor_pre_train", no_library_pass)
    run = two_step_teacher_passes(monkeypatch, worker.opd_actor_pre_train, OpdAlgorithm(), settings)

    for batch, expected_batch in ((run.first, expected.first), (run.second, expected.second)):
        for key in TOP_K_KEYS:
            for values, expected_values in zip(batch[key], expected_batch[key], strict=True):
                assert torch.equal(values, expected_values), key
    assert [values.shape for values in run.first["distill_teacher_sampled_log_probs"]] == [(2,), (1,), (1,)]
    # One pass for each step, on the teacher's weights; the worker loads the checkpoint once.
    assert run.passes == expected.passes
    assert len(run.passes) == 2
    assert run.loaded == expected.loaded == [(TEACHER_TAG, CHECKPOINT)]
    assert run.timed == expected.timed == ["distill_teacher", "distill_teacher"]
    # After each pass the model holds the student's weights again.
    assert run.weights == expected.weights == [2.0, 2.0, 2.0]
    # The teacher is frozen: the student's training step between the two passes does not change its scores.
    for before, after in zip(
        run.first["distill_teacher_sampled_log_probs"], run.second["distill_teacher_sampled_log_probs"], strict=True
    ):
        assert torch.equal(before, after)
    return run


def engine_actor() -> SimpleNamespace:
    """An actor of a deployment with a teacher engine, which the training service asks for the scores."""
    args = Namespace(score_centering=False)
    settings = OpdSettings(teacher_url="http://127.0.0.1:1", teacher_model_path="/models/teacher")
    OpdAlgorithm().apply_driver_options(args, settings)
    return SimpleNamespace(args=args)


@pytest.mark.integration
def test_teacher_engine_columns_are_atomic_for_both_hooks_and_reusable_after_rejection(monkeypatch):
    from copy import deepcopy

    def no_library_pass(*_arguments):
        raise AssertionError("OPD's method does not call the library's general hook")

    monkeypatch.setattr(worker, "distill_actor_pre_train", no_library_pass)
    # No forward pass and no teacher weights exist in this test: the hook must not ask for them.
    monkeypatch.setitem(sys.modules, "slime.observability.timer", SimpleNamespace(timer=None))
    scored = {
        "teacher_tokens": [[5, 6, 1, 2], [7, 3]],
        "distill_teacher_topk_ids": [[[1], [2]], [[3]]],
        "distill_teacher_topk_log_probs": [[[-0.1], [-0.2]], [[-0.3]]],
        "distill_teacher_sampled_log_probs": [[-0.1, -0.2], [-0.3]],
    }
    before = deepcopy(scored)
    for hook in (worker.opd_actor_pre_train, objective.distill_actor_pre_train):
        actor = engine_actor()
        hook(actor, scored)
        for missing in TOP_K_KEYS:
            unscored = deepcopy(scored)
            del unscored[missing]
            with pytest.raises(ValueError, match="teacher engine's columns must be filled"):
                hook(actor, unscored)
            assert unscored == {k: v for k, v in before.items() if k != missing}
            unscored[missing] = deepcopy(before[missing])
            hook(actor, unscored)
            assert unscored == before
        with pytest.raises(ValueError, match="must carry teacher_tokens"):
            hook(actor, {**scored, "teacher_tokens": []})
        assert scored == before


@pytest.mark.integration
def test_an_option_outside_the_method_scores_with_the_library_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    # Run the shared implementation and record the actual batches delegated to it.
    delegated = []

    def score(actor, batch):
        delegated.append(batch)
        objective.distill_actor_pre_train(actor, batch)

    monkeypatch.setattr(worker, "distill_actor_pre_train", score)
    settings = OpdSettings(teacher_checkpoint=CHECKPOINT, divergence="jsd", top_k=2)
    run = two_step_teacher_passes(monkeypatch, worker.opd_actor_pre_train, OpdAlgorithm(), settings)
    assert len(delegated) == 2 and delegated[0] is run.first and delegated[1] is run.second
    assert len(run.passes) == 2 and run.weights == [2.0, 2.0, 2.0]
    for batch in delegated:
        assert [ids.shape for ids in batch["distill_teacher_topk_ids"]] == [(2, 2), (1, 2), (1, 2)]
        assert torch.isfinite(torch.cat(batch["distill_teacher_sampled_log_probs"])).all()
