"""OPSD's worker functions on CPU torch: the two teachers' passes and the loss.

``reef/train/slime_backend/objectives/opsd/worker.py`` scores each sample with the weights that its teacher
sequence selects, and its loss is the library's loss with the two kinds of sample apart in the metrics. The tests
run the functions on the inputs of ``tests/support/distill_worker_cpu.py``, with the Megatron and Slime functions
replaced by plain ones, and compare them with the library's functions.
"""

from __future__ import annotations

from argparse import Namespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.support.distill_cpu import install_cpu_batch_adapters
from tests.support.distill_worker_cpu import (
    assert_same_loss,
    loss_and_gradient,
    step_batch,
    top_k_loss_inputs,
    two_step_teacher_passes,
)

from reef.train.slime_backend.objectives.distill import TEACHER_BATCH_KEYS, objective
from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES, resolve_objective_paths
from reef.train.slime_backend.objectives.opsd import worker
from reef.train.slime_backend.objectives.opsd.algorithm import OpsdAlgorithm, OpsdSettings

TOP_K_KEYS = TEACHER_BATCH_KEYS[1:]
OPSD_METRICS = ("opsd_hinted_divergence", "opsd_anchor_divergence", "opsd_anchor_share")


def mixed_batch() -> dict[str, Any]:
    """The samples of one step: the second is a solved attempt, whose teacher sequence is its own sequence."""
    batch = step_batch()
    batch["teacher_tokens"][1] = batch["tokens"][1].clone()
    return batch


def two_mixed_batches() -> tuple[dict[str, Any], dict[str, Any]]:
    """The samples of two steps, each a ``mixed_batch``."""
    return mixed_batch(), mixed_batch()


def solved_batch() -> dict[str, Any]:
    """The samples of one step without a failed attempt: each teacher sequence is the student's own."""
    batch = step_batch()
    batch["teacher_tokens"] = [tokens.clone() for tokens in batch["tokens"]]
    return batch


def fresh_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh worker process has kept no anchor."""
    monkeypatch.setattr(worker, "PROCESS_ANCHORS", {})


# --- the teachers' passes ----------------------------------------------------


@pytest.mark.unit
def test_a_solved_attempt_is_a_sample_whose_teacher_sequence_holds_the_same_token_ids() -> None:
    rollout_data = {
        "tokens": [torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3])],
        # The same ids in another integer type; one more token; the same length with another id.
        "teacher_tokens": [
            torch.tensor([1, 2, 3], dtype=torch.int32),
            torch.tensor([1, 9, 2, 3]),
            torch.tensor([1, 2, 4]),
        ],
    }

    assert worker.anchor_samples(rollout_data) == [True, False, False]


@pytest.mark.unit
@pytest.mark.parametrize("update_rate", [0.0, 0.05, 1.0])
@pytest.mark.parametrize("top_k", [1, 3])
def test_the_teacher_sequence_of_a_sample_selects_the_weights_that_score_it(
    monkeypatch: pytest.MonkeyPatch, update_rate: float, top_k: int
) -> None:
    settings = OpsdSettings(teacher_update_rate=update_rate, top_k=top_k)
    frozen = OpsdSettings(teacher_update_rate=0.0, top_k=top_k)
    # The library's pass scores every sample with one teacher: the self-teacher, and a copy that does not move.
    self_teacher = two_step_teacher_passes(
        monkeypatch, objective.distill_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )
    start = two_step_teacher_passes(
        monkeypatch, objective.distill_actor_pre_train, OpsdAlgorithm(), frozen, two_mixed_batches()
    )

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )

    for batch, by_self_teacher, by_start in (
        (run.first, self_teacher.first, start.first),
        (run.second, self_teacher.second, start.second),
    ):
        assert batch["opsd_anchor_samples"] == [0.0, 1.0, 0.0]
        assert "distill_teacher_log_probs" not in batch
        for key in TOP_K_KEYS:
            # The failed attempts: the self-teacher, which follows the trained weights by the update rate.
            assert torch.equal(batch[key][0], by_self_teacher[key][0]), key
            assert torch.equal(batch[key][2], by_self_teacher[key][2]), key
            # The solved attempt: the weights of the start, in every step.
            assert torch.equal(batch[key][1], by_start[key][1]), key
    assert [ids.shape for ids in run.first["distill_teacher_topk_ids"]] == [(2, top_k), (1, top_k), (1, top_k)]
    # The anchor does not move: the solved attempt has the same values after a training step.
    assert torch.equal(
        run.first["distill_teacher_sampled_log_probs"][1], run.second["distill_teacher_sampled_log_probs"][1]
    )
    # Each step has two passes, one for each teacher, and the model holds the trained weights afterwards.
    assert len(run.passes) == 4
    assert run.timed == ["distill_teacher", "opsd_anchor", "distill_teacher", "opsd_anchor"]
    assert run.weights == [2.0, 2.0, 2.0]
    assert run.loaded == []


@pytest.mark.unit
def test_a_step_without_a_failed_attempt_has_one_pass_and_still_starts_the_self_teacher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = OpsdSettings(teacher_update_rate=0.05, top_k=2)
    expected = two_step_teacher_passes(
        monkeypatch, objective.distill_actor_pre_train, OpsdAlgorithm(), settings, (step_batch(), step_batch())
    )

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, (solved_batch(), step_batch())
    )

    assert run.first["opsd_anchor_samples"] == [1.0, 1.0, 1.0]
    assert run.second["opsd_anchor_samples"] == [0.0, 0.0, 0.0]
    # The first step has the anchor's pass only, the second the self-teacher's only.
    assert len(run.passes) == 2
    # The self-teacher's copy starts from the weights of the first step, not from the weights that a step trained:
    # its values in the second step are those of a worker whose first step had failed attempts.
    for key in TOP_K_KEYS:
        for values, expected_values in zip(run.second[key], expected.second[key], strict=True):
            assert torch.equal(values, expected_values), key
    assert run.weights == [2.0, 2.0, 2.0]


@pytest.mark.unit
def test_a_named_checkpoint_is_the_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(top_k=2, anchor_checkpoint="/models/base")

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )

    # The worker loads the checkpoint once, for the first anchor pass, and keeps it for the later steps.
    assert run.loaded == [("opsd_anchor", "/models/base")]
    assert torch.equal(
        run.first["distill_teacher_sampled_log_probs"][1], run.second["distill_teacher_sampled_log_probs"][1]
    )
    assert run.weights == [2.0, 2.0, 2.0]


@pytest.mark.unit
def test_the_whole_distribution_of_each_teacher_is_kept_with_top_k_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(top_k=0)

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )

    assert [rows.shape[0] for rows in run.first["distill_teacher_log_probs"]] == [2, 1, 1]
    assert "distill_teacher_topk_ids" not in run.first


@pytest.mark.unit
def test_a_batch_without_teacher_sequences_is_refused() -> None:
    with pytest.raises(ValueError, match="teacher_tokens"):
        worker.opsd_actor_pre_train(Namespace(args=Namespace()), {"teacher_tokens": []})


# --- the loss ----------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("divergence", ["forward", "jsd", "reverse"])
@pytest.mark.parametrize("top_k", [1, 4, 11])
@pytest.mark.parametrize("distribution", ["tail", "renormalized"])
@pytest.mark.parametrize("sample_weights", [[1.0, 0.1], [1.0, 0.0], [0.0, 0.1]])
def test_the_loss_is_the_library_loss_with_the_two_kinds_of_sample_apart(
    monkeypatch: pytest.MonkeyPatch, divergence: str, top_k: int, distribution: str, sample_weights: list[float]
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    settings = OpsdSettings(divergence=divergence, top_k=top_k, top_k_distribution=distribution)
    args, batch = top_k_loss_inputs(OpsdAlgorithm(), settings, sample_weights=sample_weights, rollout_log_probs=False)
    # The first sample is a failed attempt, the second a solved one.
    batch["opsd_anchor_samples"] = [0.0, 1.0]
    expected = loss_and_gradient(objective.distill_loss, args, batch)

    def no_library_loss(*_arguments):
        raise AssertionError("OPSD's method does not call the library's general loss")

    monkeypatch.setattr(worker, "distill_loss", no_library_loss)
    loss, metrics, gradient = loss_and_gradient(worker.opsd_loss, args, batch)

    library_metrics = {name: value for name, value in metrics.items() if name not in OPSD_METRICS}
    assert_same_loss((loss, library_metrics, gradient), expected)
    assert set(metrics) - set(library_metrics) == set(OPSD_METRICS)
    hinted, anchor = metrics["opsd_hinted_divergence"], metrics["opsd_anchor_divergence"]
    # The two terms are the divergence of every sample, and with their weights they are the loss.
    torch.testing.assert_close(hinted + anchor, metrics["distill_divergence"])
    torch.testing.assert_close(sample_weights[0] * hinted + sample_weights[1] * anchor, loss)
    # One of the two samples is an anchor sample.
    assert metrics["opsd_anchor_share"].item() == 1.0
    # OPSD's default sets no importance weight.
    assert "distill_is_weight" not in metrics


@pytest.mark.unit
def test_the_loss_refuses_a_batch_that_the_pre_train_function_did_not_mark(monkeypatch: pytest.MonkeyPatch) -> None:
    install_cpu_batch_adapters(monkeypatch)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(), OpsdSettings(top_k=4), sample_weights=[1.0, 0.1], rollout_log_probs=False
    )

    with pytest.raises(RuntimeError, match="opsd_anchor_samples is missing"):
        loss_and_gradient(worker.opsd_loss, args, batch)


@pytest.mark.unit
def test_score_centering_trains_with_the_library_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(worker, "distill_loss", lambda *arguments: calls.append(arguments) or "library loss")
    args = Namespace(score_centering=True)
    OpsdAlgorithm().apply_driver_options(args, OpsdSettings())

    assert worker.opsd_loss(args, {}, None, None) == "library loss"
    assert len(calls) == 1


@pytest.mark.unit
def test_a_worker_imports_the_two_functions_that_the_class_names() -> None:
    assert OpsdAlgorithm.worker_functions() == {
        "before_train": "reef.train.slime_backend.objectives.opsd.worker:opsd_actor_pre_train",
        "loss": "reef.train.slime_backend.objectives.opsd.worker:opsd_loss",
    }
    # A worker gets the algorithm's reference on its arguments, and imports the functions that the class names.
    args = Namespace(loss_family="opsd", loss_family_ref=BUILTIN_LOSS_FAMILIES["opsd"])

    resolve_objective_paths(args)

    assert args.custom_loss_function_path == "reef.train.slime_backend.objectives.opsd.worker.opsd_loss"
    assert (
        args.reef_actor_pre_train_hook_path == "reef.train.slime_backend.objectives.opsd.worker.opsd_actor_pre_train"
    )
