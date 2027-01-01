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


@pytest.mark.integration
def test_an_option_outside_the_method_trains_with_the_library_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    install_cpu_batch_adapters(monkeypatch)
    calls = []
    monkeypatch.setattr(worker, "distill_loss", lambda *arguments: calls.append(arguments) or "library loss")

    outside_settings = (
        OpdSettings(teacher="self"),
        OpdSettings(teacher_checkpoint=CHECKPOINT, divergence="forward"),
        OpdSettings(teacher_checkpoint=CHECKPOINT, top_k=0),
        OpdSettings(teacher_checkpoint=CHECKPOINT, top_k_distribution="tail"),
    )
    for outside in outside_settings:
        args = Namespace(score_centering=False)
        OpdAlgorithm().apply_driver_options(args, outside)
        assert worker.opd_loss(args, {}, None, None) == "library loss"
    args = Namespace(score_centering=True)
    OpdAlgorithm().apply_driver_options(args, OpdSettings(teacher_checkpoint=CHECKPOINT))
    assert worker.opd_loss(args, {}, None, None) == "library loss"
    assert len(calls) == len(outside_settings) + 1


@pytest.mark.integration
@pytest.mark.parametrize("top_k", [1, 3])
def test_the_written_out_pass_of_a_teacher_checkpoint_is_the_library_pass(
    monkeypatch: pytest.MonkeyPatch, top_k: int
) -> None:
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


def engine_actor() -> SimpleNamespace:
    """An actor of a deployment with a teacher engine, which the training service asks for the scores."""
    args = Namespace(score_centering=False)
    settings = OpdSettings(teacher_url="http://127.0.0.1:1", teacher_model_path="/models/teacher")
    OpdAlgorithm().apply_driver_options(args, settings)
    return SimpleNamespace(args=args)


@pytest.mark.integration
@pytest.mark.parametrize("hook_name", ["library", "recipe"])
def test_a_batch_that_a_teacher_engine_scored_needs_no_pass_on_the_workers(
    monkeypatch: pytest.MonkeyPatch, hook_name: str
) -> None:
    def no_library_pass(*_arguments):
        raise AssertionError("OPD's method does not call the library's general hook")

    hook = objective.distill_actor_pre_train
    if hook_name == "recipe":
        monkeypatch.setattr(worker, "distill_actor_pre_train", no_library_pass)
        hook = worker.opd_actor_pre_train
    # No forward pass and no teacher weights exist in this test: the hook must not ask for them.
    monkeypatch.setitem(sys.modules, "slime.observability.timer", SimpleNamespace(timer=None))
    scored = {
        "teacher_tokens": [[5, 6, 1, 2], [7, 3]],
        "distill_teacher_topk_ids": [[[1], [2]], [[3]]],
        "distill_teacher_topk_log_probs": [[[-0.1], [-0.2]], [[-0.3]]],
        "distill_teacher_sampled_log_probs": [[-0.1, -0.2], [-0.3]],
    }
    before = {key: list(value) for key, value in scored.items()}

    hook(engine_actor(), scored)

    assert scored == before
    # The training service fills the engine's columns before the step; the workers refuse a batch without them.
    for missing in ("distill_teacher_sampled_log_probs", "distill_teacher_topk_ids"):
        unscored = {key: value for key, value in scored.items() if key != missing}
        with pytest.raises(ValueError, match="teacher engine's columns must be filled"):
            hook(engine_actor(), unscored)
    with pytest.raises(ValueError, match="must carry teacher_tokens"):
        hook(engine_actor(), {**scored, "teacher_tokens": []})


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
