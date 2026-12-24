"""OPSD's worker functions on CPU torch: the two teachers' passes and the loss.

``reef/train/slime_backend/objectives/opsd/worker.py`` scores each sample with the weights that its teacher
sequence selects, and its loss is the library's loss with the two kinds of sample apart in the metrics. The tests
run the functions on the inputs of ``tests/support/distill_worker_cpu.py``, with the Megatron and Slime functions
replaced by plain ones, and compare them with the library's functions.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.support.distill_cpu import FakeActor, install_cpu_batch_adapters
from tests.support.distill_worker_cpu import (
    assert_same_loss,
    loss_and_gradient,
    step_batch,
    top_k_loss_inputs,
    two_step_teacher_passes,
)

from reef.train.slime_backend.objectives.distill import objective
from reef.train.slime_backend.objectives.distill.algorithm import TEACHER_BATCH_KEYS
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
    """A fresh worker process has built no anchor and no self-teacher."""
    monkeypatch.setattr(worker, "PROCESS_ANCHORS", {})
    monkeypatch.setattr(worker, "PROCESS_SELF_TEACHERS", [])
    monkeypatch.setattr(worker, "LOGITS_DTYPE_KEPT", [])


class JobActor(FakeActor):
    """The actor of one job's worker: it starts from the weights and the count of trained samples of a checkpoint,
    as a worker that Reef starts for a job does."""

    def __init__(
        self, weight: float, trained_samples: int, *, loaded_rollout: int | None = None, trains_rollout: int = 0
    ) -> None:
        super().__init__()
        self.model["w"].fill_(weight)
        self.opt_param_scheduler.num_steps = trained_samples
        self.args.ckpt_step = loaded_rollout
        self.training_rollout_id = trains_rollout


def teacher_weight(copy: worker.KeptCopy, actor: FakeActor) -> float:
    """The weight that a pass on the self-teacher runs on; the model holds the trained weights afterwards."""
    copy.switch_in(actor)
    weight = float(actor.model["w"][0])
    copy.switch_out(actor)
    return weight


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

    # The worker loads the checkpoint once, for the first anchor pass, and keeps it for the later steps. It loads
    # it as weights that the job does not train (``load_frozen_checkpoint``).
    assert run.loaded == [("opsd_anchor", "/models/base")]
    assert run.frozen_loads == 1
    assert torch.equal(
        run.first["distill_teacher_sampled_log_probs"][1], run.second["distill_teacher_sampled_log_probs"][1]
    )
    assert run.weights == [2.0, 2.0, 2.0]


@pytest.mark.unit
def test_the_first_start_of_the_scenario_is_the_anchor_when_no_checkpoint_is_named() -> None:
    # A job's worker starts from the checkpoint of the job before: its own weights are not the weights of the start.
    def anchor(named: str, reference: str | None, model: str | None) -> str:
        return worker.anchor_checkpoint(
            Namespace(distill_anchor_checkpoint=named, ref_load=reference, hf_checkpoint=model)
        )

    assert anchor("", None, "/models/base") == "/models/base"
    # A process that runs one job sets --hf-checkpoint to the start of that job, and names the first start as the
    # reference model.
    assert anchor("", "/models/first", "/jobs/3/start") == "/models/first"
    assert anchor(" /models/other ", "/models/first", "/m") == "/models/other"
    assert anchor("", None, None) == ""


@pytest.mark.unit
def test_the_self_teacher_of_the_next_job_goes_on_from_the_kept_copy(tmp_path) -> None:
    path = tmp_path / "opsd-self-teacher" / "rank-0.pt"
    # The first job: the copy starts from the weights of the start, 1.0, and the job trains them to 2.0.
    # It loads the startup weights and trains rollout 0.
    first_job = JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0)
    assert teacher_weight(worker.KeptCopy(0.5, path), first_job) == 1.0

    # The second job has a new worker, which starts from the checkpoint of rollout 0. The copy moves from the
    # kept 1.0 half of the way to 2.0. A copy that only the worker's memory holds would be 2.0.
    second_job = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), second_job) == 1.5
    assert float(second_job.model["w"][0]) == 2.0
    memory_only = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, None), memory_only) == 2.0

    # The second job runs again, from the same checkpoint: the copy does not move a second time.
    again = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), again) == 1.5
    # The third job moves it again.
    third_job = JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=2)
    assert teacher_weight(worker.KeptCopy(0.5, path), third_job) == 2.25


@pytest.mark.unit
def test_a_self_teacher_that_does_not_move_keeps_the_weights_of_the_start_over_the_jobs(tmp_path) -> None:
    path = tmp_path / "rank-0.pt"
    # With the update rate 0 the copy stays at the weights of the start, 1.0. Each job still writes the file,
    # which names the rollout that the job trains, so the next job finds its copy.
    jobs = [
        JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0),
        JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1),
        JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=2),
    ]
    assert [teacher_weight(worker.KeptCopy(0.0, path), job) for job in jobs] == [1.0, 1.0, 1.0]


@pytest.mark.unit
def test_a_kept_copy_of_later_weights_is_left_out(tmp_path) -> None:
    path = tmp_path / "rank-0.pt"
    later = JobActor(weight=4.0, trained_samples=24, loaded_rollout=2, trains_rollout=3)
    assert teacher_weight(worker.KeptCopy(0.5, path), later) == 4.0
    # The scenario went back to an earlier checkpoint: the kept copy followed weights that this run does not have.
    earlier = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=4)
    assert teacher_weight(worker.KeptCopy(0.5, path), earlier) == 2.0


@pytest.mark.unit
def test_a_kept_copy_of_another_branch_is_left_out(tmp_path) -> None:
    path = tmp_path / "rank-0.pt"
    # A job of another branch loaded the checkpoint of rollout 3 at 400 trained samples and trained rollout 9.
    branch = JobActor(weight=5.0, trained_samples=400, loaded_rollout=3, trains_rollout=9)
    assert teacher_weight(worker.KeptCopy(0.5, path), branch) == 5.0
    # This job goes on from rollout 7, at 800 trained samples. The copy moved at fewer samples, but it follows
    # the weights of the other branch: it loaded neither rollout 7 nor the checkpoint of this job.
    resumed = JobActor(weight=2.0, trained_samples=800, loaded_rollout=7, trains_rollout=10)
    assert teacher_weight(worker.KeptCopy(0.5, path), resumed) == 2.0
    # A file of the earlier format names no rollout, and belongs to no checkpoint.
    torch.save({"moved_at": 0, "weights": {"w": torch.full((3,), 9.0), "steps": torch.tensor([0])}}, path)
    old_file = JobActor(weight=3.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), old_file) == 3.0


@pytest.mark.unit
def test_the_kept_copy_is_a_file_beside_the_checkpoints() -> None:
    assert worker.kept_copy_path(Namespace(save="/run/checkpoints/scenario/megatron")) == Path(
        "/run/checkpoints/scenario/opsd-self-teacher/rank-0.pt"
    )
    assert worker.kept_copy_path(Namespace(save=None)) is None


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
@pytest.mark.parametrize(
    ("distribution", "sample_weights"),
    [("tail", [1.0, 0.1]), ("renormalized", [1.0, 0.0]), ("tail", [0.0, 0.1])],
)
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
    # The loss and the metrics are the library's bit for bit. OPSD computes the gradient of each block of rows by
    # itself and then multiplies by the weight of the row, so its last bits can differ from one backward pass.
    assert_same_loss((loss, library_metrics, expected[2]), expected)
    torch.testing.assert_close(gradient, expected[2], rtol=1e-12, atol=1e-15)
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
@pytest.mark.parametrize("chunk_size", [0, 1, 2, 64])
def test_the_loss_does_not_depend_on_the_size_of_a_block_of_rows(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(), OpsdSettings(top_k=4), sample_weights=[1.0, 0.1], rollout_log_probs=False
    )
    batch["opsd_anchor_samples"] = [0.0, 1.0]
    expected = loss_and_gradient(objective.distill_loss, args, batch)

    args.log_probs_chunk_size = chunk_size
    loss, _metrics, gradient = loss_and_gradient(worker.opsd_loss, args, batch)

    torch.testing.assert_close(loss, expected[0], rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(gradient, expected[2], rtol=1e-12, atol=1e-15)
    # A token whose loss mask is 0 trains nothing: the second token of the first sample.
    assert torch.count_nonzero(gradient[1]) == 0


@pytest.mark.unit
@pytest.mark.parametrize("block_size", [1, 2, 16])
def test_half_precision_logits_give_the_values_of_their_float32_rows(
    monkeypatch: pytest.MonkeyPatch, block_size: int
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    torch.manual_seed(0)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(), OpsdSettings(top_k=4), sample_weights=[1.0, 0.1], rollout_log_probs=False
    )
    args.log_probs_chunk_size = block_size
    base_logits = torch.randn(5, 11, dtype=torch.float32)
    bf16_logits = base_logits.to(torch.bfloat16).requires_grad_(True)
    ref_logits = bf16_logits.detach().float().requires_grad_(True)
    settings = worker.settings_from_args(args)

    values = worker.block_top_k_divergences(args, settings, batch, bf16_logits)
    torch.cat(values).sum().backward()
    ref_values = objective.top_k_divergences(settings, batch, objective.student_response_rows(args, batch, ref_logits))
    ref_masks = batch["loss_masks"]
    sum((val * mask).sum() for val, mask in zip(ref_values, ref_masks, strict=True)).backward()

    for val, ref_val, mask in zip(values, ref_values, ref_masks, strict=True):
        assert val.dtype == torch.float32
        keep = mask > 0
        torch.testing.assert_close(val[keep], ref_val[keep], rtol=1e-5, atol=1e-6)
        assert torch.count_nonzero(val[~keep]) == 0
    assert bf16_logits.grad.dtype == torch.bfloat16
    torch.testing.assert_close(bf16_logits.grad.float(), ref_logits.grad, rtol=2e-2, atol=1e-5)
    # The masked token of sample 0 (row 1) trains nothing.
    assert torch.count_nonzero(bf16_logits.grad[1]) == 0


@pytest.mark.unit
@pytest.mark.parametrize("divergence", ["forward", "reverse", "jsd"])
@pytest.mark.parametrize("distribution", ["renormalized", "tail"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("chunk_size", [0, 1, 2])
@pytest.mark.parametrize("cap,level", [(0.0, "sequence"), (2.0, "sequence"), (2.0, "token")])
def test_block_top_k_parity_and_skips_log_prob_recompute(
    monkeypatch: pytest.MonkeyPatch,
    divergence: str,
    distribution: str,
    temperature: float,
    chunk_size: int,
    cap: float,
    level: str,
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    loss_module = sys.modules["slime.backends.megatron_utils.loss"]
    original_get_responses = loss_module.get_responses

    def scaled_responses(logits, *, args, unconcat_tokens, total_lengths, response_lengths, apply_temperature=True):
        scaled = logits / float(args.rollout_temperature) if apply_temperature else logits
        return original_get_responses(
            scaled,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            apply_temperature=apply_temperature,
        )

    def forbid_log_probs(*_args, **_kwargs):
        raise AssertionError("opsd_loss must reuse sampled_log_probs instead of calling get_log_probs_and_entropy")

    monkeypatch.setattr(loss_module, "get_responses", scaled_responses)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(),
        OpsdSettings(
            top_k=4,
            divergence=divergence,
            top_k_distribution=distribution,
            importance_sampling_cap=cap,
            importance_sampling_level=level,
        ),
        sample_weights=[1.0, 0.1],
        rollout_log_probs=cap > 0,
    )
    args.rollout_temperature = temperature
    args.log_probs_chunk_size = chunk_size
    batch["opsd_anchor_samples"] = [0.0, 1.0]
    expected_loss, expected_metrics, expected_grad = loss_and_gradient(objective.distill_loss, args, batch)

    monkeypatch.setattr(loss_module, "get_log_probs_and_entropy", forbid_log_probs)
    loss, metrics, grad = loss_and_gradient(worker.opsd_loss, args, batch)

    torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-15)
    for name, value in expected_metrics.items():
        torch.testing.assert_close(metrics[name], value, rtol=1e-12, atol=1e-15)


def _sharded_block_top_k_worker(rank: int, world: int, rendezvous_file: str) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=world)
    original_all_reduce = dist.all_reduce
    counts = {"all_reduce": 0}

    def counted_all_reduce(*args, **kwargs):
        counts["all_reduce"] += 1
        return original_all_reduce(*args, **kwargs)

    dist.all_reduce = counted_all_reduce
    try:
        group = dist.group.WORLD
        generator = torch.Generator().manual_seed(17)
        vocab = 16
        rows_count = 5
        logits_full = torch.randn(rows_count, vocab, generator=generator, dtype=torch.float64)
        teacher_full = torch.log_softmax(torch.randn(rows_count, vocab, generator=generator, dtype=torch.float64), -1)
        topk_vals, topk_ids = torch.topk(teacher_full, 4, dim=-1)
        sampled = torch.tensor([1, 4, 9, 12, 15], dtype=torch.long)
        teacher_sampled = teacher_full.gather(-1, sampled[:, None]).squeeze(-1)
        gather_ids = torch.cat([topk_ids, sampled[:, None]], dim=-1)
        rows = torch.arange(rows_count, dtype=torch.long)
        row_weights = torch.tensor([1.0, 0.5, 0.25, 0.75, 1.5], dtype=torch.float64)
        shard = slice(rank * vocab // world, (rank + 1) * vocab // world)

        for divergence in ("forward", "reverse", "jsd"):
            for distribution in ("renormalized", "tail"):
                ns = SimpleNamespace()
                OpsdAlgorithm().apply_driver_options(
                    ns, OpsdSettings(divergence=divergence, top_k=4, top_k_distribution=distribution)
                )
                settings = worker.settings_from_args(ns)
                use_ids = (
                    sampled[:, None] if (divergence == "reverse" and distribution == "renormalized") else gather_ids
                )
                dense = logits_full.clone().requires_grad_(True)
                dense_vals, dense_lp = worker.BlockTopKDivergence.apply(
                    dense, rows, use_ids, topk_vals, teacher_sampled, 0.8, settings, 1, None, 1, 0
                )
                (dense_vals * row_weights).sum().backward()

                local = logits_full[:, shard].clone().requires_grad_(True)
                counts["all_reduce"] = 0
                local_vals, local_lp = worker.BlockTopKDivergence.apply(
                    local, rows, use_ids, topk_vals, teacher_sampled, 0.8, settings, 1, group, world, rank
                )
                assert counts["all_reduce"] == 2, (divergence, distribution, counts)
                counts["all_reduce"] = 0
                (local_vals * row_weights).sum().backward()
                assert counts["all_reduce"] == 0, (divergence, distribution, counts)
                torch.testing.assert_close(local_vals, dense_vals.detach(), atol=1e-9, rtol=1e-9)
                torch.testing.assert_close(local_lp, dense_lp.detach(), atol=1e-9, rtol=1e-9)
                torch.testing.assert_close(local.grad, dense.grad[:, shard], atol=1e-9, rtol=1e-9)
    finally:
        dist.all_reduce = original_all_reduce
        dist.destroy_process_group()


@pytest.mark.unit
def test_sharded_block_top_k_uses_two_forward_and_zero_backward_collectives(tmp_path) -> None:
    import torch.multiprocessing as multiprocessing

    rendezvous_file = str(tmp_path / "opsd-ranks")
    multiprocessing.spawn(_sharded_block_top_k_worker, args=(2, rendezvous_file), nprocs=2, join=True)


class HalfPrecisionWrapper(torch.nn.Module):
    """Megatron's ``Float16Module`` for a test: the output is float32 unless the caller asks otherwise."""

    def forward(self, rows: torch.Tensor, fp32_output: bool = True) -> torch.Tensor:
        return rows.float() if fp32_output else rows


@pytest.mark.unit
def test_the_wrapped_model_hands_out_its_logits_in_the_dtype_of_the_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh_worker(monkeypatch)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", ModuleType("megatron.core.transformer"))
    monkeypatch.setitem(
        sys.modules, "megatron.core.transformer.module", SimpleNamespace(Float16Module=HalfPrecisionWrapper)
    )
    wrapper = HalfPrecisionWrapper()
    actor = SimpleNamespace(model=[torch.nn.Sequential(wrapper)])
    rows = torch.ones(2, 3, dtype=torch.bfloat16)
    assert wrapper(rows).dtype == torch.float32

    # A second job of the same process finds the model already set.
    worker.keep_logits_dtype(actor)
    worker.keep_logits_dtype(actor)

    assert wrapper(rows).dtype == torch.bfloat16
    assert len(worker.LOGITS_DTYPE_KEPT) == 1
    # A model that is no Megatron module, as in the CPU tests of the passes, is left as it is.
    worker.keep_logits_dtype(FakeActor())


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
def test_the_score_of_a_sample_gives_its_weight_in_the_loss() -> None:
    # A sample with a hint keeps the weight of its row. A sample without one is solved at the threshold or above,
    # and has the anchor weight; below the threshold it has no target.
    weights = worker.outcome_weights(
        [1.0, 2.0, 1.0, 1.0, 2.0],
        [0.0, 1.0, 1.0, 0.5, 0.4],
        [False, False, True, True, True],
        success_reward_threshold=0.5,
        anchor_weight=0.25,
    )
    assert weights == [1.0, 2.0, 0.25, 0.25, 0.0]


@pytest.mark.unit
def test_the_pass_before_a_step_sets_the_weight_of_each_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(top_k=2, anchor_weight=0.2)
    fresh_worker(monkeypatch)
    # The scores of a step's samples are 0, 1 and 0. In the first step the second sample has no hint and is
    # solved. In the second step no sample has a hint, so the two failed attempts have no target.
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, (mixed_batch(), solved_batch())
    )
    assert run.first["distill_sample_weights"] == [1.0, 0.2, 1.0]
    assert run.second["distill_sample_weights"] == [0.0, 0.2, 0.0]


@pytest.mark.unit
@pytest.mark.parametrize(("cap", "kept"), [(0.0, True), (2.0, False)])
def test_the_logits_stay_float32_for_the_importance_weights(
    monkeypatch: pytest.MonkeyPatch, cap: float, kept: bool
) -> None:
    # Slime's function of the importance weights reads the whole tensor of the logits and needs float32.
    calls: list[object] = []
    monkeypatch.setattr(worker, "keep_logits_dtype", calls.append)
    fresh_worker(monkeypatch)
    settings = OpsdSettings(top_k=2, importance_sampling_cap=cap)
    two_step_teacher_passes(monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches())
    assert bool(calls) == kept


@pytest.mark.unit
def test_empty_hinted_indices_advances_kept_copy_without_model_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(teacher_update_rate=0.5, top_k=2)
    fresh_worker(monkeypatch)
    swaps = 0
    original_switch = FakeActor._switch_model

    def counting_switch(self, tag: str) -> None:
        nonlocal swaps
        swaps += 1
        original_switch(self, tag)

    monkeypatch.setattr(FakeActor, "_switch_model", counting_switch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, (solved_batch(), solved_batch())
    )
    assert run.first["opsd_anchor_samples"] == [1.0, 1.0, 1.0]
    # Only the anchor pass switches in and out (2 swaps per step, 0 swaps for the empty self-teacher).
    assert swaps == 4


@pytest.mark.unit
def test_kept_copy_zero_rate_writes_weights_once_and_skips_torch_load_on_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rank-0.pt"
    saves = 0
    original_save = torch.save

    def counting_save(*args, **kwargs):
        nonlocal saves
        saves += 1
        return original_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", counting_save)
    for job in (
        JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0),
        JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1),
        JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=2),
    ):
        assert teacher_weight(worker.KeptCopy(0.0, path), job) == 1.0
    assert saves == 1
    assert path.with_name("rank-0.pt.meta.json").is_file()

    def forbid_load(*_args, **_kwargs):
        raise AssertionError("branch mismatch must reject using meta.json without torch.load")

    monkeypatch.setattr(torch, "load", forbid_load)
    other_branch = JobActor(weight=9.0, trained_samples=40, loaded_rollout=7, trains_rollout=8)
    assert not worker.KeptCopy(0.5, path).read_kept(40)
    assert other_branch.model["w"][0].item() == 9.0

    # A replica rank with writes_kept=False never writes to disk.
    readonly = tmp_path / "readonly.pt"
    teacher_weight(
        worker.KeptCopy(0.5, readonly, writes_kept=False),
        JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0),
    )
    assert not readonly.exists()


@pytest.mark.unit
def test_kept_copy_warm_worker_continuation_and_retry_recovery(tmp_path: Path) -> None:
    path = tmp_path / "rank-0.pt"
    copy = worker.KeptCopy(0.5, path)
    # Job 0 trains from startup weights (rollout None) to rollout 0.
    actor = JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0)
    assert teacher_weight(copy, actor) == 1.0
    # Warm worker continues rollout 1 at weight 2.0 (moved once toward 2.0 -> 1.5).
    actor.model["w"].fill_(2.0)
    actor.opt_param_scheduler.num_steps = 8
    actor.training_rollout_id = 1
    assert teacher_weight(copy, actor) == 1.5
    # New worker retries rollout 1 from held_rollout=0 with different sample count estimate: copy must NOT move again.
    retry = JobActor(weight=2.0, trained_samples=12, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), retry) == 1.5


@pytest.mark.unit
@pytest.mark.parametrize("cap", [0.0, 2.0])
def test_opsd_loss_all_masked_microbatch_keeps_gradient_path(monkeypatch: pytest.MonkeyPatch, cap: float) -> None:
    install_cpu_batch_adapters(monkeypatch)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(),
        OpsdSettings(top_k=4, divergence="reverse", top_k_distribution="tail", importance_sampling_cap=cap),
        sample_weights=[1.0, 1.0],
        rollout_log_probs=cap > 0,
    )
    batch["loss_masks"] = [torch.zeros_like(mask) for mask in batch["loss_masks"]]
    batch["opsd_anchor_samples"] = [0.0, 0.0]

    loss, _metrics, grad = loss_and_gradient(worker.opsd_loss, args, batch)

    assert loss.item() == 0.0
    assert grad is not None
    assert torch.count_nonzero(grad).item() == 0
