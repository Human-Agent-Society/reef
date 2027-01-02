"""The distillation package's tensor code on CPU torch: the kernels against the pure-Python reference, and the teacher's weights.

The reference (torch free) is the source of truth for the per-token
divergences in ``distill.objective`` and the importance-sampling weights in
``distill.reduction``. These tests run both on
the same inputs at tensor-parallel world size one, on CPU tensors, so they
are cheap enough for the minimal CI gate that installs CPU torch; the
sharded test spawns two gloo ranks on the CPU. The teacher's weights are
exercised through a fake actor: a dict of bfloat16 tensors as the model, a
backuper that copies and restores them by tag, and a tagged checkpoint
loader that fills the model. No Megatron is needed: the kernels take the
tensor-parallel group as an argument, and the teacher module imports
Megatron only where the pass runs.
"""

from __future__ import annotations

from argparse import Namespace
from itertools import product

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")
from torch import Tensor

from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithmSettings
from reef.train.slime_backend.objectives.distill.objective import (
    chunked_token_divergence,
    restricted_divergence,
    sampled_reverse_kl,
    token_divergence,
)
from reef.train.slime_backend.objectives.distill.reduction import sequence_importance_weight
from reef.train.slime_backend.objectives.distill.teacher import (
    ACTOR_TAG,
    TEACHER_TAG,
    MovingCopy,
    SeparateCheckpoint,
    mix_teacher_weights,
    teacher_weights,
)
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids, native_topk_ids
from tests.support.distill_cpu import ROWS as _ROWS
from tests.support.distill_cpu import FakeActor
from tests.support.distill_cpu import student_and_teacher_rows as _rows
from tests.support.reference_algorithms import distill

_DIVERGENCES = ("forward", "reverse", "jsd")


def _reference_gradient(student: Tensor, teacher: Tensor, divergence: str) -> Tensor:
    """Autograd through the dense divergence written out on the full vocabulary."""
    dense = student.detach().clone().requires_grad_(True)
    log_probs = torch.log_softmax(dense, dim=-1)
    if divergence == "forward":
        value = (teacher.exp() * (teacher - log_probs)).sum()
    elif divergence == "reverse":
        value = (log_probs.exp() * (log_probs - teacher)).sum()
    else:
        mixture = torch.log(0.5 * teacher.exp() + 0.5 * log_probs.exp())
        value = (
            0.5 * (teacher.exp() * (teacher - mixture)).sum() + 0.5 * (log_probs.exp() * (log_probs - mixture)).sum()
        )
    value.backward()
    assert dense.grad is not None
    return dense.grad


@pytest.mark.property
@pytest.mark.parametrize("divergence", _DIVERGENCES)
def test_token_divergence_and_derivative_match_independent_dense_references(divergence):
    for seed, vocab in enumerate((1, 2, 7, 11, 37)):
        student, teacher = _rows(seed, vocab=vocab)
        student.requires_grad_()
        value = token_divergence(student, teacher, divergence=divergence, tp_group=None, tp_world=1)
        expected = [
            distill.divergence(x.tolist(), y.tolist(), divergence) for x, y in zip(student, teacher, strict=True)
        ]
        assert value.tolist() == pytest.approx(expected, abs=1e-9)
        assert (value >= -1e-14).all()
        # Unequal incoming derivatives detect cross-row leakage hidden by a plain sum.
        weights = torch.arange(len(student), dtype=student.dtype) - 1
        (value * weights).sum().backward()
        expected_grad = _reference_gradient(student, teacher, divergence) * weights[:, None]
        torch.testing.assert_close(student.grad, expected_grad, atol=1e-9, rtol=0)


@pytest.mark.property
def test_jsd_beta_weights_the_teacher_in_the_mixture() -> None:
    student, teacher = _rows(9)
    student.requires_grad_()
    for beta in (0.01, 0.2, 0.5, 0.8, 0.99):
        value = token_divergence(student, teacher, divergence="jsd", jsd_beta=beta, tp_group=None, tp_world=1)
        expected = [
            distill.divergence(student[row].tolist(), teacher[row].tolist(), "jsd", beta) for row in range(_ROWS)
        ]
        assert value.tolist() == pytest.approx(expected, abs=1e-9)
        # Swapping both distributions and their mixture weights must preserve JSD.
        swapped = token_divergence(
            teacher, student.log_softmax(-1).detach(), divergence="jsd", jsd_beta=1 - beta, tp_group=None, tp_world=1
        )
        torch.testing.assert_close(value, swapped, atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match="divergence must be one of"):
        token_divergence(student, teacher, divergence="hellinger", tp_group=None, tp_world=1)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(0, 1000), st.integers(1, 4))
@example(7, 1)
def test_storage_floor_keeps_values_and_gradients_finite_at_any_removed_token(seed, excluded):
    student, teacher = _rows(seed)
    teacher[:, :excluded] = -float("inf")
    finite = teacher.clamp_min(-1e4)
    stored = finite.half()
    for divergence in _DIVERGENCES:
        logits = student.clone().requires_grad_()
        value = token_divergence(logits, stored, divergence=divergence, tp_group=None, tp_world=1)
        value.sum().backward()
        assert torch.isfinite(value).all() and torch.isfinite(logits.grad).all()
        expected = [
            distill.divergence(x.tolist(), y.tolist(), divergence) for x, y in zip(student, finite, strict=True)
        ]
        assert value.tolist() == pytest.approx(expected, rel=2.0e-2, abs=2.0e-2)
        torch.testing.assert_close(logits.grad, _reference_gradient(student, stored.double(), divergence))


# --- the top-K representation ------------------------------------------------------


@pytest.mark.property
@pytest.mark.parametrize("divergence", _DIVERGENCES)
@given(k=st.integers(1, 16), omitted=st.integers(0, 16), seed=st.integers(0, 2**32 - 1))
@example(k=4, omitted=7, seed=10)
@example(k=1, omitted=5, seed=0)
@example(k=7, omitted=0, seed=1)
@settings(max_examples=12, deadline=None)
def test_restricted_divergence_renormalizes_both_distributions_over_the_ids(
    divergence: str, k: int, omitted: int, seed: int
) -> None:
    student, teacher = _rows(seed, vocab=k + omitted)
    student.requires_grad_()
    ids = native_topk_ids(teacher, k, None, 1, 0)
    assert ids.tolist() == torch.topk(teacher, k, dim=-1).indices.tolist()
    student_at = gather_log_probs_at_ids(student, ids, None, 1, 0)
    torch.testing.assert_close(student_at, student.log_softmax(-1).gather(-1, ids))
    teacher_at = teacher.gather(-1, ids)

    value = restricted_divergence(student_at, teacher_at, divergence=divergence)
    selected = student.gather(-1, ids)
    expected = [
        distill.restricted_divergence(x.tolist(), y.tolist(), divergence)
        for x, y in zip(selected, teacher_at, strict=True)
    ]
    assert value.tolist() == pytest.approx(expected, abs=1e-9)
    value.sum().backward()
    # Conditioning cancels the full-vocabulary denominator, so excluded logits receive no gradient.
    grad = _reference_gradient(selected, teacher_at.log_softmax(-1), divergence)
    torch.testing.assert_close(student.grad, torch.zeros_like(student).scatter_(-1, ids, grad), atol=1e-9, rtol=0)


@pytest.mark.property
@given(vocab=st.integers(1, 32), seed=st.integers(0, 2**32 - 1))
@example(vocab=11, seed=11)
@settings(max_examples=16, deadline=None)
def test_sampled_reverse_kl_is_the_gap_with_the_score_function_gradient(vocab: int, seed: int) -> None:
    student, teacher = _rows(seed, vocab=vocab)
    student.requires_grad_()
    teacher.requires_grad_()
    student_lp = student.log_softmax(-1)
    # Enumerate every possible sampled token. The on-policy mean of the score estimator
    # must equal the exact reverse KL, including its derivative.
    gaps = sampled_reverse_kl(student_lp.flatten(), teacher.flatten()).view_as(student)
    torch.testing.assert_close(gaps, student_lp - teacher)
    probs = student.detach().softmax(-1)
    # An additive error in the score multiplier could cancel in the mean.
    ids = torch.tensor([0, 3, 5, 7, 10]) % vocab
    sampled = gaps.gather(1, ids[:, None])
    scores = torch.nn.functional.one_hot(ids, vocab) - probs
    (gradient,) = torch.autograd.grad(sampled.sum(), student, retain_graph=True)
    torch.testing.assert_close(gradient, sampled.detach() * scores)
    weights = torch.arange(_ROWS, dtype=student.dtype) - 1
    expected = _reference_gradient(student, teacher.detach(), "reverse")
    ((gaps * probs).sum(-1) * weights).sum().backward()
    torch.testing.assert_close(student.grad, weights[:, None] * expected, atol=1e-9, rtol=0)
    assert teacher.grad is None


@pytest.mark.property
@given(clip=st.floats(min_value=0.01, max_value=2))
@example(clip=1.0)
@settings(max_examples=12, deadline=None)
def test_sampled_reverse_kl_clips_gradient_but_preserves_reported_gap(clip: float) -> None:
    gap = torch.arange(-4.0, 4.25, 0.25, dtype=torch.float64) * clip
    logits = torch.tensor([[-9.0, 0.0]] * len(gap), dtype=torch.float64, requires_grad=True)
    student_log_probs = logits.log_softmax(-1)[:, 0]
    teacher_log_probs = (student_log_probs.detach() - gap).requires_grad_()

    loss = sampled_reverse_kl(student_log_probs, teacher_log_probs, advantage_clip=clip)
    loss.sum().backward()

    scores = torch.tensor([1.0, 0.0], dtype=torch.float64) - logits.detach().softmax(-1)
    expected_gradient = gap.clamp(-clip, clip)[:, None] * scores
    torch.testing.assert_close(logits.grad, expected_gradient)
    torch.testing.assert_close(loss.detach(), gap)
    assert teacher_log_probs.grad is None


# --- the importance weight and the teacher copy -------------------------------------


@pytest.mark.property
@pytest.mark.parametrize("cap", [2.0, 0.5])
def test_sequence_importance_weight_matches_reference(cap: float) -> None:
    student = torch.tensor([-0.5, -1.0, -0.2, -2.0], dtype=torch.float64)
    rollout = torch.tensor([-0.4, -2.0, -0.3, -0.1], dtype=torch.float64)
    # Every subset of trained positions, including the all-masked sample.
    for mask in product((0, 1), repeat=student.numel()):
        weight = sequence_importance_weight(student, rollout, torch.tensor(mask), cap)
        expected = distill.sequence_importance_weight(student.tolist(), rollout.tolist(), mask, cap)
        assert weight.item() == pytest.approx(expected, abs=1e-12)


@pytest.mark.property
def test_teacher_weights_move_toward_the_actor_in_float32() -> None:
    # The reference's ref = 0.99 * ref + 0.01 * policy, accumulated where a
    # 1% step of a small change survives (bfloat16 would round it away).
    teacher = {"w": torch.full((4,), 1.0, dtype=torch.float32), "steps": torch.tensor([3])}
    actor = {"w": torch.full((4,), 1.0 + 2**-7, dtype=torch.bfloat16), "steps": torch.tensor([9])}

    for rate in (0.0, 0.01, 0.5, 1.0):
        teacher["w"].fill_(1.0)
        for step in range(1, 5):
            mix_teacher_weights(teacher, actor, rate)
            expected = 1.0 + (1 - (1 - rate) ** step) * 2**-7
            torch.testing.assert_close(teacher["w"], torch.full((4,), expected), rtol=0, atol=1e-6)
            assert teacher["steps"].tolist() == [3]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        mix_teacher_weights(teacher, actor, 1.5)


# --- the vocab shards -----------------------------------------------------------


def _sharded_worker(rank: int, world: int, rendezvous_file: str, seed: int) -> None:
    """One tensor-parallel rank: for each divergence, its vocab shard's values and gradients must match the dense computation."""
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=world)
    original_all_reduce = dist.all_reduce
    original_all_gather = dist.all_gather
    counts = {"all_reduce": 0, "all_gather": 0}

    def counted_all_reduce(*args, **kwargs):
        counts["all_reduce"] += 1
        return original_all_reduce(*args, **kwargs)

    def counted_all_gather(*args, **kwargs):
        counts["all_gather"] += 1
        return original_all_gather(*args, **kwargs)

    dist.all_reduce = counted_all_reduce
    dist.all_gather = counted_all_gather
    try:
        group = dist.group.WORLD
        vocab = 24
        student, teacher = _rows(seed, vocab=vocab, scale=3.0)
        shard = slice(rank * vocab // world, (rank + 1) * vocab // world)

        gradients = []
        # The exact representation: the shard's rows against the dense value and gradient, with 0 backward collectives.
        for divergence in _DIVERGENCES:
            dense = student.clone().requires_grad_(True)
            dense_value = token_divergence(dense, teacher, divergence=divergence, tp_group=None, tp_world=1)
            dense_value.sum().backward()
            local = student[:, shard].clone().requires_grad_(True)
            counts["all_reduce"] = 0
            value = chunked_token_divergence(
                local, teacher[:, shard], divergence=divergence, chunk_size=2, tp_group=group, tp_world=world
            )
            expected_forward = 3 if divergence == "jsd" else 2
            assert counts["all_reduce"] == expected_forward, (rank, divergence, counts)
            counts["all_reduce"] = 0
            value.sum().backward()
            assert counts["all_reduce"] == 0, (rank, divergence, counts)
            assert torch.allclose(value, dense_value.detach(), atol=1e-9), (rank, divergence, value, dense_value)
            assert local.grad is not None and dense.grad is not None
            gradients.append(local.grad)
            expected = dense.grad[:, shard]
            assert torch.allclose(local.grad, expected, atol=1e-9), (rank, divergence, local.grad, expected)

        # In float32, with logits far from zero and a student near the teacher, a shard's gradient still matches
        # the dense one: the value that scales the gradient uses the log-sum-exp that the backward pass uses.
        offset = (student + 300.0).float()
        near_teacher = torch.log_softmax(student + 0.05 * teacher, dim=-1).float()
        for divergence in _DIVERGENCES:
            dense = offset.clone().requires_grad_(True)
            token_divergence(dense, near_teacher, divergence=divergence, tp_group=None, tp_world=1).sum().backward()
            local = offset[:, shard].clone().requires_grad_(True)
            chunked_token_divergence(
                local, near_teacher[:, shard], divergence=divergence, chunk_size=2, tp_group=group, tp_world=world
            ).sum().backward()
            assert local.grad is not None and dense.grad is not None
            gradients.append(local.grad)
            expected = dense.grad[:, shard]
            assert torch.allclose(local.grad, expected, rtol=0, atol=1e-6), (rank, divergence, local.grad, expected)

        torch.save(torch.stack(gradients), f"{rendezvous_file}.{rank}")
        # The top-K representation: the gathered log-probs are replicated, their gradient lands on the owner.
        ids = native_topk_ids(teacher[:, shard], 4, group, world, rank)
        assert ids.tolist() == torch.topk(teacher, 4, dim=-1).indices.tolist()
        dense = student.clone().requires_grad_(True)
        dense_at = torch.log_softmax(dense, -1).gather(-1, ids)
        dense_at.sum().backward()
        local = student[:, shard].clone().requires_grad_(True)
        at_ids = gather_log_probs_at_ids(local, ids, group, world, rank)
        at_ids.sum().backward()
        assert torch.allclose(at_ids, dense_at.detach(), atol=1e-9), (rank, at_ids, dense_at)
        assert local.grad is not None and dense.grad is not None
        assert torch.allclose(local.grad, dense.grad[:, shard], atol=1e-9), (rank, local.grad, dense.grad[:, shard])

        # Batched teacher callbacks across a multi-sample micro-batch including an empty response.
        import sys
        from types import SimpleNamespace

        from reef.train.slime_backend.objectives.distill.teacher import gather_teacher_log_probs, gather_teacher_topk

        mpu = SimpleNamespace(get_tensor_model_parallel_group=lambda: group, get_context_parallel_world_size=lambda: 1)
        with pytest.MonkeyPatch.context() as patch:
            core = SimpleNamespace(mpu=mpu)
            patch.setitem(sys.modules, "megatron", SimpleNamespace(core=core))
            patch.setitem(sys.modules, "megatron.core", core)
            packed = torch.cat(
                [student[:3], torch.zeros(1, vocab), torch.zeros(1, vocab), student[3:5], torch.zeros(1, vocab)]
            )
            total_lengths = [4, 1, 3]
            response_lengths = [3, 0, 2]
            unconcat_tokens = [
                torch.tensor([0, 1, 9, 17], dtype=torch.long),
                torch.tensor([5], dtype=torch.long),
                torch.tensor([0, 4, 21], dtype=torch.long),
            ]
            cb_args = SimpleNamespace(rollout_temperature=1.0, distill_top_k=4, log_probs_chunk_size=2)
            counts["all_reduce"] = 0
            counts["all_gather"] = 0
            _, sharded_lp = gather_teacher_log_probs(
                packed[:, shard][None],
                args=cb_args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
            )
            assert counts == {"all_reduce": 2, "all_gather": 0}, (rank, counts)
            dense_lp = torch.log_softmax(student.float(), dim=-1).clamp_min(-1.0e4).to(torch.float16)
            torch.testing.assert_close(
                sharded_lp["distill_teacher_log_probs"][0], dense_lp[:3, shard], atol=1e-2, rtol=1e-2
            )
            assert sharded_lp["distill_teacher_log_probs"][1].shape == (0, vocab // world)
            torch.testing.assert_close(
                sharded_lp["distill_teacher_log_probs"][2], dense_lp[3:5, shard], atol=1e-2, rtol=1e-2
            )

            counts["all_reduce"] = 0
            counts["all_gather"] = 0
            _, sharded_topk = gather_teacher_topk(
                packed[:, shard][None],
                args=cb_args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
            )
            assert counts == {"all_reduce": 2, "all_gather": 2}, (rank, counts)
            full_lp = torch.log_softmax(student.float(), dim=-1)
            full_vals, full_ids = torch.topk(full_lp, 4, dim=-1)
            assert torch.equal(sharded_topk["distill_teacher_topk_ids"][0], full_ids[:3])
            assert sharded_topk["distill_teacher_topk_ids"][1].shape == (0, 4)
            assert torch.equal(sharded_topk["distill_teacher_topk_ids"][2], full_ids[3:5])
            assert torch.allclose(sharded_topk["distill_teacher_topk_log_probs"][0], full_vals[:3], atol=1e-5)
            assert torch.allclose(sharded_topk["distill_teacher_topk_log_probs"][2], full_vals[3:5], atol=1e-5)
            sampled_expected_0 = full_lp[:3].gather(-1, torch.tensor([[1], [9], [17]])).squeeze(-1)
            sampled_expected_2 = full_lp[3:5].gather(-1, torch.tensor([[4], [21]])).squeeze(-1)
            assert torch.allclose(sharded_topk["distill_teacher_sampled_log_probs"][0], sampled_expected_0, atol=1e-5)
            assert sharded_topk["distill_teacher_sampled_log_probs"][1].shape == (0,)
            assert torch.allclose(sharded_topk["distill_teacher_sampled_log_probs"][2], sampled_expected_2, atol=1e-5)

            selected = [full_ids[:3], torch.empty((0, 4), dtype=torch.long), full_ids[3:5]]
            counts["all_reduce"] = 0
            counts["all_gather"] = 0
            _, sharded_selected = gather_teacher_topk(
                packed[:, shard][None],
                args=cb_args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                topk_indices=selected,
            )
            assert counts == {"all_reduce": 2, "all_gather": 0}, (rank, counts)
            assert torch.allclose(sharded_selected["distill_teacher_topk_log_probs"][0], full_vals[:3], atol=1e-5)
            assert torch.allclose(
                sharded_selected["distill_teacher_sampled_log_probs"][2], sampled_expected_2, atol=1e-5
            )
    finally:
        dist.all_reduce = original_all_reduce
        dist.all_gather = original_all_gather
        dist.destroy_process_group()


@pytest.mark.integration
def test_two_gloo_ranks_reconstruct_the_dense_derivative_and_teacher_outputs(tmp_path) -> None:
    # Every rank sees one vocab shard and the all-reduced totals, the way
    # tensor-parallel Megatron hands the loss its logits; the gradient on a
    # shard must be the dense gradient's slice, coupling through the global
    # log-sum-exp included.
    import torch.multiprocessing as multiprocessing

    # The ranks meet through a file of this test alone. A TCP rendezvous needs a port chosen before rank 0 binds
    # it, and another test process can take that port in between.
    rendezvous_file = str(tmp_path / "ranks")
    multiprocessing.spawn(_sharded_worker, args=(2, rendezvous_file, 3), nprocs=2, join=True)

    # Reassemble the two real rank outputs and check them against dense autograd outside both workers.
    full = torch.cat([torch.load(f"{rendezvous_file}.{rank}", weights_only=True) for rank in (0, 1)], -1)
    student, teacher = _rows(3, vocab=24, scale=3.0)
    offset = (student + 300.0).float().double()
    near_teacher = torch.log_softmax(student + 0.05 * teacher, -1).float().double()
    expected = torch.stack(
        [
            _reference_gradient(logits, targets, d)
            for logits, targets in ((student, teacher), (offset, near_teacher))
            for d in _DIVERGENCES
        ]
    )
    torch.testing.assert_close(full[:3], expected[:3], atol=1.0e-9, rtol=0)
    torch.testing.assert_close(full[3:], expected[3:], atol=1.0e-6, rtol=0)


# --- the teacher's weights -----------------------------------------------------------


@pytest.mark.integration
def test_the_moving_copy_is_seeded_from_the_actor_then_moves_toward_it_in_float32() -> None:
    actor = FakeActor()
    teacher = teacher_weights(DistillAlgorithmSettings(teacher_update_rate=0.001))

    teacher.switch_in(actor)
    assert actor.active == TEACHER_TAG
    assert actor.model["w"].tolist() == [1.0, 1.0, 1.0]  # the seed is the actor's weights
    teacher.switch_out(actor)
    assert actor.active == ACTOR_TAG

    actor.train_step(1.0)
    for _ in range(19):
        teacher.switch_in(actor)
        teacher.switch_out(actor)
    teacher.switch_in(actor)
    # Each step of 0.001 is below half a bfloat16 unit: a bfloat16 accumulator would stay at the seed.
    expected = 1.0 + (1.0 - 0.999**20)
    assert torch.equal(actor.model["w"], torch.full((3,), expected, dtype=torch.bfloat16))
    assert actor.weights_backuper.get(TEACHER_TAG)["w"].dtype == torch.bfloat16
    assert actor.model["steps"].tolist() == [0]  # integer buffers stay the seed's, unmixed
    teacher.switch_out(actor)
    assert actor.model["w"].tolist() == [2.0, 2.0, 2.0]  # the trained weights are back
    assert actor.model["steps"].tolist() == [1]


@pytest.mark.integration
def test_a_frozen_copy_keeps_the_seed() -> None:
    actor = FakeActor()
    teacher = teacher_weights(DistillAlgorithmSettings(teacher_update_rate=0.0))
    teacher.switch_in(actor)
    teacher.switch_out(actor)
    actor.train_step(5.0)

    teacher.switch_in(actor)
    assert actor.model["w"].tolist() == [1.0, 1.0, 1.0]
    teacher.switch_out(actor)
    assert actor.model["w"].tolist() == [6.0, 6.0, 6.0]
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        MovingCopy(1.0)


@pytest.mark.integration
def test_a_separate_checkpoint_is_loaded_once_beside_the_actor() -> None:
    actor = FakeActor()
    teacher = teacher_weights(DistillAlgorithmSettings(teacher="separate", teacher_checkpoint="/models/teacher"))

    teacher.switch_in(actor)
    assert actor.loaded == [(TEACHER_TAG, "/models/teacher")]
    # As frozen weights: the step that the actor resumed (``--ckpt-step``) names no iteration of the teacher.
    assert len(actor.frozen_load_steps) == 1
    assert actor.model["w"].tolist() == [7.0, 7.0, 7.0]
    teacher.switch_out(actor)
    assert actor.model["w"].tolist() == [1.0, 1.0, 1.0]

    actor.train_step(1.0)
    teacher.switch_in(actor)
    assert actor.loaded == [(TEACHER_TAG, "/models/teacher")]  # not loaded again
    assert actor.model["w"].tolist() == [7.0, 7.0, 7.0]
    teacher.switch_out(actor)
    assert actor.model["w"].tolist() == [2.0, 2.0, 2.0]
    with pytest.raises(ValueError, match="checkpoint"):
        SeparateCheckpoint(" ")


@pytest.mark.integration
def test_the_current_weights_need_no_switch() -> None:
    actor = FakeActor()
    teacher = teacher_weights(DistillAlgorithmSettings(teacher_update_rate=1.0))
    for step in range(1, 4):
        actor.train_step(1.0)
        teacher.switch_in(actor)
        assert actor.model["w"].tolist() == [1.0 + step] * 3
        teacher.switch_out(actor)
        assert actor.model["steps"].tolist() == [step]
    assert actor.weights_backuper.backup_tags == set()
    assert actor.active == ACTOR_TAG


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(4, 20), st.integers(0, 4), st.integers(1, 8))
@example(4, 0, 0)
@example(4, 1, 0)
def test_shifted_row_probabilities_match_for_teacher_student_and_old_policy(vocab, chunk, seed):
    import sys
    from types import SimpleNamespace

    from reef.train.slime_backend.objectives.distill import teacher
    from reef.train.slime_backend.objectives.distill.objective import ChunkedTokenDivergence

    # 32 is one float32 step at 2**28. These offsets preserve all of the centered differences.
    centered = torch.randint(-1, 2, (2, vocab), generator=torch.Generator().manual_seed(seed)).float() * 32
    if not seed:
        centered.zero_()
    logits = (centered + torch.tensor([2**28, -(2**28)])[:, None]).requires_grad_()
    expected = centered.log_softmax(-1)
    tokens = torch.tensor([0, 1, vocab - 1])
    args = SimpleNamespace(rollout_temperature=1.0, distill_top_k=2, log_probs_chunk_size=chunk)
    inputs = {"args": args, "unconcat_tokens": [tokens], "total_lengths": [3], "response_lengths": [2]}
    packed = torch.cat([logits.detach(), torch.zeros(1, vocab)])[None]
    mpu = SimpleNamespace(get_tensor_model_parallel_group=lambda: None, get_context_parallel_world_size=lambda: 1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
        _, full = teacher.gather_teacher_log_probs(packed, **inputs)
        torch.testing.assert_close(full["distill_teacher_log_probs"][0], expected.half())
        for selected in (None, [torch.tensor([[0, 1], [vocab - 1, 2]])]):
            _, head = teacher.gather_teacher_topk(packed, topk_indices=selected, **inputs)
            old = head["distill_teacher_sampled_log_probs"][0]
            current = gather_log_probs_at_ids(logits, tokens[1:, None], None, 1, 0).flatten()
            torch.testing.assert_close(old, expected.gather(1, tokens[1:, None])[:, 0])
            torch.testing.assert_close((current - old).exp(), torch.ones_like(old))
            ids = head["distill_teacher_topk_ids"][0]
            if selected:
                assert torch.equal(ids, selected[0])
            torch.testing.assert_close(head["distill_teacher_topk_log_probs"][0], expected.gather(1, ids))
    targets = (
        (torch.tensor([[0.0, -1.0, 0.5, 1.0]]) if vocab == 4 else torch.arange(vocab).float()[None])
        .expand(2, -1)
        .log_softmax(-1)
    )
    sampled_ids = torch.tensor([0, vocab - 1])
    for divergence in _DIVERGENCES:
        values, sampled = ChunkedTokenDivergence.apply(
            1, sampled_ids, divergence, 0.5, chunk, None, 1, 0, logits, targets
        )
        dense = token_divergence(centered, targets, divergence=divergence, tp_group=None, tp_world=1)
        torch.testing.assert_close(values, dense)
        torch.testing.assert_close(sampled, expected.gather(1, sampled_ids[:, None])[:, 0])
        (gradient,) = torch.autograd.grad(values.sum(), logits)
        torch.testing.assert_close(
            gradient, _reference_gradient(centered.double(), targets.double(), divergence).float()
        )


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 65535), st.integers(2, 512))
@example(14, 4096)
def test_nearby_students_track_wide_precision_in_both_directions_after_a_logit_shift(seed, vocab):
    student, teacher = _rows(seed, vocab=vocab, scale=1.0)
    teacher = torch.log_softmax(student + 0.1 * teacher, dim=-1)
    for divergence in _DIVERGENCES:
        exact = token_divergence(student, teacher, divergence=divergence, tp_group=None, tp_world=1)
        expected = _reference_gradient(student, teacher, divergence)
        for shift in (-64.0, 64.0):
            logits = (student + shift).float().requires_grad_()
            value = token_divergence(logits, teacher.float(), divergence=divergence, tp_group=None, tp_world=1)
            value.sum().backward()
            torch.testing.assert_close(value.double(), exact, rtol=0, atol=2.0e-6)
            torch.testing.assert_close(logits.grad.double(), expected, rtol=0, atol=2.0e-6)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.integers(1, 4), min_size=1, max_size=5), st.integers(0, 8))
@example([2, 3], 0)
@example([2, 3], 4)
@example([2, 2, 1], 2)
def test_partitioning_preserves_bounded_chunks_constant_collectives_and_dense_answers(lengths, chunk):
    import sys
    from types import SimpleNamespace

    import torch.distributed as dist

    from reef.train.slime_backend.objectives.distill import objective, teacher

    size = sum(lengths)
    bound = chunk or max(lengths)
    rng = torch.Generator().manual_seed(17)
    student = torch.randn(size, 7, generator=rng, dtype=torch.float64)
    targets = torch.randn(size, 7, generator=rng, dtype=torch.float64).log_softmax(-1)
    sampled = torch.arange(size) % 7
    batch = {"distill_teacher_log_probs": list(targets.split(lengths))}
    args = SimpleNamespace(log_probs_chunk_size=chunk, rollout_temperature=1.0, distill_top_k=2)
    mpu = SimpleNamespace(get_tensor_model_parallel_group=lambda: "fake-tp", get_context_parallel_world_size=lambda: 1)
    chunks = []
    ops = []
    cat, read, temper = torch.cat, objective.chunk_slice, teacher._tempered

    def track_cat(tensors, dim=0, *args, **kwargs):
        if tensors and tensors[0].ndim == 2 and tensors[0].shape[-1] == student.shape[-1] and dim == 0:
            assert sum(t.size(0) for t in tensors) <= bound
        return cat(tensors, dim, *args, **kwargs)

    def track_read(*args, **kwargs):
        values = read(*args, **kwargs)
        chunks.append(values.size(0))
        return values

    def track_temperature(rows, args):
        chunks.append(rows.size(0))
        return temper(rows, args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
        patch.setattr(teacher, "_tempered", track_temperature)
        packed = cat([cat([row, row[:1]]) for row in student.split(lengths)])[None]
        inputs = {
            "unconcat_tokens": [torch.arange(n + 1) for n in lengths],
            "total_lengths": [n + 1 for n in lengths],
            "response_lengths": lengths,
        }
        for callback in (teacher.gather_teacher_log_probs, teacher.gather_teacher_topk):
            chunks.clear()
            _, results = callback(packed, args=args, **inputs)
            assert chunks and max(chunks) == min(bound, size)
            assert all([len(sample) for sample in column] == lengths for column in results.values())
        # Model the other shard as having no probability mass. Count the real reductions requested by this rank.
        patch.setattr(dist, "is_initialized", lambda: True)
        patch.setattr(dist, "get_world_size", lambda group=None: 2)
        patch.setattr(dist, "get_rank", lambda group=None: 0)
        patch.setattr(dist, "all_reduce", lambda tensor, op, group=None: ops.append(op))
        patch.setattr(objective, "chunk_slice", track_read)
        for divergence in _DIVERGENCES:
            logits = student.clone().requires_grad_()
            rows = list(zip(logits.split(lengths), sampled.split(lengths), strict=True))
            chunks.clear()
            ops.clear()
            with patch.context() as limit:
                limit.setattr(torch, "cat", track_cat)
                if divergence == "jsd":
                    values, old = objective.full_vocabulary_divergences_with_sampled(
                        args, batch, rows, divergence=divergence
                    )
                    torch.testing.assert_close(cat(old), student.log_softmax(-1).gather(1, sampled[:, None])[:, 0])
                else:
                    values = objective.full_vocabulary_divergences(args, batch, rows, divergence=divergence)
                cat(values).sum().backward()
            assert ops == [dist.ReduceOp.MAX, dist.ReduceOp.SUM] + [dist.ReduceOp.SUM] * (divergence == "jsd")
            assert max(chunks) == min(bound, size)
            assert [len(v) for v in values] == lengths
            torch.testing.assert_close(logits.grad, _reference_gradient(student, targets, divergence))
        ids = targets.topk(2).indices
        topk = {
            "distill_teacher_topk_ids": list(ids.split(lengths)),
            "distill_teacher_topk_log_probs": list(targets.gather(-1, ids).split(lengths)),
            "distill_teacher_sampled_log_probs": list(targets.gather(1, sampled[:, None])[:, 0].split(lengths)),
        }
        ops.clear()
        values, old, lse = objective.top_k_divergences_with_stats(
            DistillAlgorithmSettings(divergence="forward", top_k=2), topk, rows
        )
        assert [len(v) for v in values] == [len(v) for v in old] == lengths
        assert ops == [dist.ReduceOp.MAX, dist.ReduceOp.SUM, dist.ReduceOp.SUM]
        torch.testing.assert_close(lse, student.logsumexp(-1))
        torch.testing.assert_close(cat(old), student.log_softmax(-1).gather(1, sampled[:, None])[:, 0])


BATCH_LENGTHS = st.lists(st.integers(0, 6), min_size=1, max_size=6).filter(any)


def check_batch_divergence(
    lengths: list[int], chunk_size: int, divergence: str, seed: int, *, with_sampled: bool
) -> None:
    import sys
    from types import SimpleNamespace

    from reef.train.slime_backend.objectives.distill.objective import (
        full_vocabulary_divergences,
        full_vocabulary_divergences_with_sampled,
    )

    generator = torch.Generator().manual_seed(seed)
    shape = (sum(lengths), 11)
    student = torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(shape, generator=generator, dtype=torch.float64).log_softmax(-1)
    ids = torch.randint(shape[1], (shape[0],), generator=generator)
    rows = list(zip(student.split(lengths), ids.split(lengths), strict=True))
    batch = {"distill_teacher_log_probs": list(teacher.split(lengths))}
    args = Namespace(log_probs_chunk_size=chunk_size)
    with pytest.MonkeyPatch.context() as patch:
        mpu = SimpleNamespace(get_tensor_model_parallel_group=lambda: None)
        patch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
        if with_sampled:
            values, sampled = full_vocabulary_divergences_with_sampled(args, batch, rows, divergence=divergence)
            assert [s.shape for s in sampled] == [(r,) for r in lengths]
            assert not torch.cat(sampled).requires_grad
            torch.testing.assert_close(torch.cat(sampled), student.log_softmax(-1).gather(1, ids[:, None])[:, 0])
        else:
            values = full_vocabulary_divergences(args, batch, rows, divergence=divergence)

    assert [v.shape for v in values] == [(r,) for r in lengths]
    expected = [distill.divergence(x.tolist(), y.tolist(), divergence) for x, y in zip(student, teacher, strict=True)]
    assert torch.cat(values).tolist() == pytest.approx(expected, abs=1e-9)
    weights = torch.randn(shape[0], generator=generator, dtype=student.dtype)
    torch.cat(values).backward(weights)
    torch.testing.assert_close(
        student.grad, _reference_gradient(student, teacher, divergence) * weights[:, None], atol=1e-9, rtol=0
    )


@pytest.mark.property
@given(lengths=BATCH_LENGTHS, chunk_size=st.integers(0, 10), divergence=st.sampled_from(_DIVERGENCES))
@example(lengths=[2, 0, 2, 1], chunk_size=3, divergence="forward")
@example(lengths=[0, 4, 1], chunk_size=0, divergence="reverse")
@example(lengths=[1, 2, 0], chunk_size=7, divergence="jsd")
@settings(max_examples=24, deadline=None)
def test_full_vocabulary_divergences_cut_rows_across_samples_and_keep_values_and_gradients(
    lengths: list[int], chunk_size: int, divergence: str
) -> None:
    check_batch_divergence(lengths, chunk_size, divergence, 17, with_sampled=False)


@pytest.mark.property
@given(lengths=BATCH_LENGTHS, chunk_size=st.integers(0, 10), divergence=st.sampled_from(_DIVERGENCES))
@example(lengths=[2, 0, 2, 1], chunk_size=3, divergence="forward")
@example(lengths=[2, 1, 0], chunk_size=1, divergence="reverse")
@example(lengths=[0, 3, 3], chunk_size=0, divergence="jsd")
@settings(max_examples=24, deadline=None)
def test_full_vocabulary_divergences_with_sampled_matches_values_and_gradients(
    lengths: list[int], chunk_size: int, divergence: str
) -> None:
    check_batch_divergence(lengths, chunk_size, divergence, 23, with_sampled=True)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 7), st.integers(2, 24), st.integers(0, 8))
@example(1, 8, 4)
def test_empty_response_shards_keep_each_gradient_path_and_detach_every_score(count, vocab, chunk):
    import sys
    from types import SimpleNamespace

    from reef.train.slime_backend.objectives.distill.objective import (
        ChunkedTokenDivergence,
        full_vocabulary_divergences_with_sampled,
    )

    ids = torch.empty(0, dtype=torch.long)
    empty = torch.empty(0, vocab)
    mpu = SimpleNamespace(get_tensor_model_parallel_group=lambda: None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
        for divergence in _DIVERGENCES:
            logits = [empty.clone().requires_grad_() for _ in range(count)]
            values, sampled = ChunkedTokenDivergence.apply(
                count, ids, divergence, 0.5, chunk, None, 1, 0, *logits, *[empty] * count
            )
            batch = {"distill_teacher_log_probs": [empty] * count}
            losses, old = full_vocabulary_divergences_with_sampled(
                SimpleNamespace(log_probs_chunk_size=chunk), batch, [(x, ids) for x in logits], divergence=divergence
            )
            assert len(losses) == len(old) == count
            for divs, scores in (([values], [sampled]), (losses, old)):
                assert all(d.shape == (0,) and d.requires_grad for d in divs)
                assert all(s.shape == (0,) and not s.requires_grad for s in scores)
                grads = torch.autograd.grad(torch.cat(divs).sum(), logits)
                assert [g.shape for g in grads] == [(0, vocab)] * count


@pytest.mark.property
@given(
    layout=st.lists(st.tuples(st.integers(1, 8), st.integers(1, 7)), min_size=1, max_size=16),
    temperature=st.sampled_from([0.5, 0.7, 1.0, 1.25]),
    extra_padding=st.integers(0, 9),
)
@example(layout=[(1, 1)], temperature=1.0, extra_padding=5)
@example(layout=[(2, 1), (3, 4)], temperature=0.7, extra_padding=0)
@example(layout=[(2, 1), (3, 4)], temperature=1.0, extra_padding=0)
@example(layout=[(1, 7), (6, 1)] * 4, temperature=1.0, extra_padding=0)
@example(layout=[(3, 4), (2, 5)] * 8, temperature=0.7, extra_padding=5)
@settings(max_examples=12, deadline=None)
def test_split_response_rows_matches_per_sample_slicing_and_allocates_one_logits_gradient(
    layout: list[tuple[int, int]], temperature: float, extra_padding: int
) -> None:
    from tests.support.distill_cpu import install_cpu_batch_adapters

    with pytest.MonkeyPatch.context() as patch:
        install_cpu_batch_adapters(patch)
        check_split_response_rows(layout, temperature, extra_padding)


def check_split_response_rows(layout: list[tuple[int, int]], temperature: float, extra_padding: int) -> None:

    from torch.utils._python_dispatch import TorchDispatchMode

    from reef.train.slime_backend.objectives.base import PolicyGradientWeight
    from reef.train.slime_backend.objectives.distill.objective import (
        full_vocabulary_divergences_with_sampled,
        student_response_rows,
    )
    from reef.train.slime_backend.objectives.score_centering import (
        TOPK_INDICES_KEY,
        TOPK_LOG_PROBS_KEY,
        ScoreCentering,
    )
    from reef.train.slime_backend.objectives.score_centering.term import score_centering_term
    from reef.train.slime_backend.vocab_parallel import split_response_rows

    def reference_slices(logits: Tensor) -> list[tuple[Tensor, Tensor]]:
        # Slice one sample at a time so the reference has a separate backward allocation per span.
        flat = logits.squeeze(0)
        if temperature != 1.0:
            flat = flat.div(temperature)
        offset = 0
        pairs = []
        for tokens, (prompt, response) in zip(unconcat_tokens, layout, strict=True):
            start = offset + prompt - 1
            pairs.append((flat[start : start + response], tokens[prompt:]))
            offset += len(tokens)
        return pairs

    sample_count = len(layout)
    generator = torch.Generator().manual_seed(100 + sample_count * 7 + extra_padding)
    vocab_size = 32
    response_lengths = [r for _, r in layout]
    total_lengths = [p + r for p, r in layout]
    total_rows = sum(total_lengths) + extra_padding
    unconcat_tokens = [
        torch.randint(0, vocab_size, (total,), generator=generator, dtype=torch.long) for total in total_lengths
    ]
    teacher_rows = [
        torch.log_softmax(torch.randn(resp, vocab_size, generator=generator), dim=-1) for resp in response_lengths
    ]
    head_k = 4
    batch = {
        "unconcat_tokens": unconcat_tokens,
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "distill_teacher_log_probs": teacher_rows,
        "advantages": [torch.randn(resp, generator=generator) for resp in response_lengths],
        TOPK_INDICES_KEY: [
            torch.stack([torch.randperm(vocab_size, generator=generator)[:head_k] for _ in range(resp)])
            for resp in response_lengths
        ],
        TOPK_LOG_PROBS_KEY: [
            torch.log_softmax(torch.randn(resp, vocab_size, generator=generator), dim=-1)[:, :head_k]
            for resp in response_lengths
        ],
    }
    args = Namespace(rollout_temperature=temperature, log_probs_chunk_size=16)
    base_logits = torch.randn(1, total_rows, vocab_size, generator=generator, dtype=torch.float32)

    class CountAllocatedBytes(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.total = 0

        def __torch_dispatch__(self, func, types, func_args=(), func_kwargs=None):
            out = func(*func_args, **(func_kwargs or {}))
            known = {arg.untyped_storage()._cdata for arg in func_args if isinstance(arg, Tensor)}
            if isinstance(out, Tensor) and out.untyped_storage()._cdata not in known:
                self.total += out.untyped_storage().nbytes()
            return out

    # 1. Exact forward/backward parity and backward allocation bound on student_response_rows + distill divergence.
    logits_split = base_logits.clone().requires_grad_(True)
    logits_slice = base_logits.clone().requires_grad_(True)
    split_pairs = student_response_rows(args, batch, logits_split)
    slice_pairs = reference_slices(logits_slice)
    for (rows_got, tok_got), (rows_exp, tok_exp) in zip(split_pairs, slice_pairs, strict=True):
        assert torch.equal(rows_got, rows_exp)
        assert torch.equal(tok_got, tok_exp)

    divs_got, sampled_got = full_vocabulary_divergences_with_sampled(args, batch, split_pairs, divergence="forward")
    divs_exp, sampled_exp = full_vocabulary_divergences_with_sampled(args, batch, slice_pairs, divergence="forward")
    loss_got = torch.cat(divs_got).sum()
    loss_exp = torch.cat(divs_exp).sum()
    with CountAllocatedBytes() as alloc_split:
        loss_got.backward()
    with CountAllocatedBytes() as alloc_slice:
        loss_exp.backward()

    assert torch.equal(loss_got, loss_exp)
    for lp_a, lp_b in zip(sampled_got, sampled_exp, strict=True):
        assert torch.equal(lp_a, lp_b)
    assert logits_split.grad is not None and logits_slice.grad is not None
    # +0.0 vs -0.0 compares equal under torch.equal after adding 0.0.
    assert torch.equal(logits_split.grad + 0.0, logits_slice.grad + 0.0)
    if sample_count >= 8:
        logits_bytes = base_logits.numel() * base_logits.element_size()
        assert alloc_split.total < alloc_slice.total
        assert alloc_slice.total - alloc_split.total >= (sample_count - 2) * logits_bytes

    # 2. Score centering parity through split_response_rows.
    sc_split = base_logits.clone().requires_grad_(True)
    sc_slice = base_logits.clone().requires_grad_(True)

    def centered(logits: Tensor, responses=None):
        return score_centering_term(
            args,
            batch,
            logits,
            torch.sum,
            PolicyGradientWeight("truncated", upper=1.4),
            ScoreCentering(top_k=head_k),
            responses=responses,
        )

    term_got, metrics_got = centered(sc_split)
    term_exp, metrics_exp = centered(sc_slice, reference_slices(sc_slice))
    term_got.backward()
    term_exp.backward()
    assert torch.equal(term_got, term_exp)
    torch.testing.assert_close(metrics_got, metrics_exp, rtol=0, atol=0)
    assert sc_split.grad is not None and sc_slice.grad is not None
    assert torch.equal(sc_split.grad + 0.0, sc_slice.grad + 0.0)

    # 3. Float64 gradcheck on split_response_rows.
    if sample_count == 2 and extra_padding == 0:
        double_logits = base_logits.to(torch.float64).detach().requires_grad_(True)

        def scalar_fn(inp: Tensor) -> Tensor:
            pairs = split_response_rows(
                inp,
                args=args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
            )
            return torch.stack([rows.logsumexp(dim=-1).sum() for rows, _ in pairs]).sum()

        assert torch.autograd.gradcheck(scalar_fn, (double_logits,))


@pytest.mark.property
@pytest.mark.parametrize("divergence", _DIVERGENCES)
@given(chunk_size=st.integers(0, 6), vocab=st.integers(2, 32))
@example(chunk_size=0, vocab=4)
@example(chunk_size=1, vocab=4)
@example(chunk_size=3, vocab=4)
@settings(max_examples=12, deadline=None)
def test_common_offsets_preserve_full_vocabulary_divergence_and_gradients(
    divergence: str, chunk_size: int, vocab: int
) -> None:
    # Multiples of 32 stay representable even after adding 2**28 in float32.
    offsets = torch.tensor([0, 2**28, -(2**28), 2**20], dtype=torch.float32)
    generator = torch.Generator().manual_seed(vocab)
    centered = torch.randint(-1, 2, (4, vocab), generator=generator).float() * 32
    centered[1:3, ::2] = 32
    if vocab == 4:
        centered.zero_()  # Include exact ties on every offset.
    teacher = torch.randn(4, vocab, generator=generator).log_softmax(-1)
    shifted = (centered + offsets[:, None]).requires_grad_()
    actual = chunked_token_divergence(
        shifted, teacher, divergence=divergence, chunk_size=chunk_size, tp_group=None, tp_world=1
    )
    expected = [distill.divergence(x.tolist(), y.tolist(), divergence) for x, y in zip(centered, teacher, strict=True)]
    torch.testing.assert_close(actual, torch.tensor(expected))
    actual.sum().backward()
    torch.testing.assert_close(
        shifted.grad, _reference_gradient(centered.double(), teacher.double(), divergence).float()
    )
