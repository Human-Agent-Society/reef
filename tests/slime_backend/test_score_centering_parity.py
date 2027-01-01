"""Score centering's term on CPU torch: added to a weighted policy-gradient loss, against a full-vocabulary reference.

A loss ``-A * sg[f(r_y)] * log p_y`` plus the term must have the gradient
``-A (f(r_y) s_y - sum_v q_v f(r_v) s_v)`` on the trainer's logits, with
``s_v = e_v - p`` the score of token ``v`` and ``r = p / q``: the loss's
weighted score, centered under the sampler. With the head covering the
vocabulary the sum must match it exactly; with a smaller head it must match
exactly when the sampler's tail is proportional to the trainer's (the
approximation's assumption), which separates approximation error from
implementation error. SAO's own loss, with the weight SAO declares, must
compose the same way. The trainer's log-probs come from the tensor-parallel
gather at world size one, and across two ranks in the last test.
"""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")
from torch import Tensor
from torch import dtype as torch_dtype

from reef.train.slime_backend.objectives.base import PolicyGradientWeight
from reef.train.slime_backend.objectives.importance_sampling import ImportanceSamplingAlgorithm
from reef.train.slime_backend.objectives.importance_sampling.objective import truncated_importance_sampling
from reef.train.slime_backend.objectives.sao.algorithm import SaoAlgorithm
from reef.train.slime_backend.objectives.score_centering import ScoreCentering
from reef.train.slime_backend.objectives.score_centering.heads import PADDING_LOG_PROB
from reef.train.slime_backend.objectives.score_centering.term import centering_term, importance_weight
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids

pytestmark = pytest.mark.usefixtures("without_torch_compile")

VOCAB = 7
MIN_TAIL_MASS = ScoreCentering().min_tail_mass
WEIGHTS = (
    PolicyGradientWeight("none"),
    PolicyGradientWeight("truncated", upper=1.2),
    PolicyGradientWeight("masked", lower=0.7, upper=1.4),
)


def distributions(seed: int, rows: int = 4, mismatch: float = 0.5) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    trainer_logits = torch.randn(rows, VOCAB, generator=generator, dtype=torch.float64)
    sampler_log_probs = torch.log_softmax(
        trainer_logits + mismatch * torch.randn(rows, VOCAB, generator=generator, dtype=torch.float64), dim=-1
    )
    return trainer_logits, sampler_log_probs


def loss_with_term_gradient(
    trainer_logits: Tensor,
    sampler_log_probs: Tensor,
    head_ids: Tensor,
    sampled: Tensor,
    advantages: Tensor,
    weight: PolicyGradientWeight,
) -> tuple[Tensor, Tensor]:
    """Gradient on the logits of ``-A sg[f(r_y)] log p_y`` plus the term, and the term's correction."""
    logits = trainer_logits.detach().clone().requires_grad_(True)
    trainer_at = gather_log_probs_at_ids(logits, torch.cat([head_ids, sampled[:, None]], -1), None, 1, 0)
    with torch.no_grad():
        sampled_ratio = (trainer_at[:, -1] - sampler_log_probs.gather(-1, sampled[:, None])[:, 0]).exp()
    base = -advantages * importance_weight(sampled_ratio, weight) * trainer_at[:, -1]
    result = centering_term(
        trainer_at[:, :-1], torch.gather(sampler_log_probs, -1, head_ids), advantages, weight, MIN_TAIL_MASS
    )
    (base + result.term).sum().backward()
    assert logits.grad is not None
    return logits.grad, result.correction


def reference_gradient(
    trainer_logits: Tensor,
    sampler_log_probs: Tensor,
    sampled: Tensor,
    advantages: Tensor,
    weight: PolicyGradientWeight,
) -> Tensor:
    """``-A (f(r_y) s_y - sum_v q_v f(r_v) s_v)`` per row, over the whole vocabulary."""
    probabilities = torch.softmax(trainer_logits, dim=-1)
    sampler = sampler_log_probs.exp()
    ratios = probabilities / sampler
    weights = torch.ones_like(ratios)
    if weight.kind == "truncated":
        weights = ratios.clamp_max(weight.upper)
    elif weight.kind == "masked":
        weights = ratios * ((ratios > weight.lower) & (ratios < weight.upper))
    scores = torch.eye(VOCAB, dtype=torch.float64)[None, :, :] - probabilities[:, None, :]  # [R, v, logit]
    rows = torch.arange(trainer_logits.size(0))
    sampled_term = weights[rows, sampled][:, None] * scores[rows, sampled]
    expected_term = ((sampler * weights)[:, :, None] * scores).sum(dim=1)
    return -advantages[:, None] * (sampled_term - expected_term)


def proportional_tail_sampler(trainer_logits: Tensor, head_ids: Tensor, seed: int) -> Tensor:
    """A sampler that differs from the trainer on the head and is ``rho p`` on the tail."""
    probabilities = torch.softmax(trainer_logits, dim=-1)
    generator = torch.Generator().manual_seed(seed)
    head_probabilities = torch.rand(head_ids.shape, generator=generator, dtype=torch.float64) + 0.1
    head_probabilities = 0.8 * head_probabilities / head_probabilities.sum(dim=-1, keepdim=True)
    in_head = torch.zeros_like(probabilities, dtype=torch.bool).scatter(-1, head_ids, True)
    tail = torch.where(in_head, torch.zeros_like(probabilities), probabilities)
    sampler = 0.2 * tail / tail.sum(dim=-1, keepdim=True)
    return sampler.scatter(-1, head_ids, head_probabilities).log()


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(0, 2**20), st.integers(1, VOCAB - 1), st.integers(1, 12))
@example(0, 3, 5)
@example(1, 1, 5)
@example(2, 3, 5)
@example(3, 3, 5)
def test_all_tokens_match_the_dense_weighted_score_and_cancel_in_expectation(seed, width, mismatch):
    """Enumerate every possible sampled token, including tokens outside a partial head."""
    trainer, sampler = distributions(seed, mismatch=mismatch / 10)
    full = torch.arange(VOCAB).expand(len(trainer), -1)
    matched = torch.log_softmax(trainer, -1)
    head = matched.topk(width).indices
    shifted = full.roll(seed, 1)[:, :width]
    if seed == 3 and width == 3:
        shifted = torch.tensor([[0, 1, 2], [4, 5, 6], [1, 3, 5], [6, 0, 2]])
    proportional = proportional_tail_sampler(trainer, shifted, seed)
    sampled = torch.arange(VOCAB).repeat(len(trainer))
    advantages = torch.tensor([1.0, -0.5, 2.0, 0.25], dtype=torch.float64).repeat_interleave(VOCAB)
    logits = trainer.repeat_interleave(VOCAB, 0)
    for ids, distribution in ((full, sampler), (head, matched), (shifted, proportional)):
        expanded = ids.repeat_interleave(VOCAB, 0)
        q = distribution.repeat_interleave(VOCAB, 0)
        for weight in WEIGHTS:
            gradient, correction = loss_with_term_gradient(logits, q, expanded, sampled, advantages, weight)
            torch.testing.assert_close(gradient, reference_gradient(logits, q, sampled, advantages, weight))
            mean = (gradient.view(-1, VOCAB, VOCAB) * distribution.exp()[:, :, None]).sum(1)
            torch.testing.assert_close(mean, torch.zeros_like(mean), atol=1e-12, rtol=0)
            if distribution is matched:
                torch.testing.assert_close(correction, torch.zeros_like(correction), atol=1e-12, rtol=0)
                assert torch.allclose(
                    gradient, -advantages[:, None] * (torch.eye(VOCAB)[sampled] - logits.softmax(-1))
                )
            # Mixing in a padded position cannot affect the trained rows or their gradients.
            padded = trainer.clone().requires_grad_()
            positions = torch.zeros_like(ids)
            positions[1:] = ids[1:]
            values = gather_log_probs_at_ids(padded, positions, None, 1, 0)
            recorded = distribution.gather(-1, positions)
            recorded[0] = PADDING_LOG_PROB
            term = centering_term(values, recorded, torch.tensor([0.0, 1.0, 1.0, 1.0]), weight, MIN_TAIL_MASS)
            term.term.sum().backward()
            assert torch.isfinite(term.term).all() and torch.isfinite(padded.grad).all()
            assert term.term[0] == 0 and not padded.grad[0].any()
            torch.testing.assert_close(term.correction[1:], correction.reshape(-1, VOCAB)[1:, 0])


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(0, 10000), st.integers(5, 45), st.integers(5, 45))
@example(7, 20, 28)
@example(11, 20, 28)
def test_family_losses_center_their_own_gradients_for_varying_trust_regions(seed, left, right):
    from reef.train.slime_backend.objectives.sao.worker import compute_sao_loss

    low, high = left / 100, right / 100
    cap = 1 + low
    sao = SaoAlgorithm().policy_gradient_weight(SimpleNamespace(eps_clip=low, eps_clip_high=high))
    tis = ImportanceSamplingAlgorithm().policy_gradient_weight(SimpleNamespace(tis_clip=cap))
    assert sao == PolicyGradientWeight("masked", lower=1 - low, upper=1 + high)
    assert tis == PolicyGradientWeight("truncated", upper=cap)
    sampled = torch.arange(6)
    advantages = torch.tensor([1.0, -1.0, 0.5, 2.0, -0.3, 1.5], dtype=torch.float64)
    for weight, mismatch in ((sao, 0.3), (tis, 0.4)):
        trainer, sampler = distributions(seed, rows=6, mismatch=mismatch)
        logits = trainer.clone().requires_grad_()
        ids = torch.arange(VOCAB).expand(6, -1)
        values = gather_log_probs_at_ids(logits, torch.cat([ids, sampled[:, None]], -1), None, 1, 0)
        current, recorded = values[:, -1], sampler.gather(-1, sampled[:, None])[:, 0]
        ratio = (current.detach() - recorded).exp()
        if weight == sao:
            losses, _ = compute_sao_loss(recorded - current, current, advantages, low, high)
            active = (ratio > 1 - low) & (ratio < 1 + high)
        else:
            losses, _ = truncated_importance_sampling(current, recorded, advantages, cap)
            active = ratio < cap
        if (seed, low, high) == (7 if weight == sao else 11, 0.2, 0.28):
            assert active.any() and not active.all()
        result = centering_term(values[:, :-1], sampler, advantages, weight, MIN_TAIL_MASS)
        (losses + result.term).sum().backward()
        torch.testing.assert_close(logits.grad, reference_gradient(trainer, sampler, sampled, advantages, weight))


@pytest.mark.property
def test_declared_weights_evaluate_elementwise() -> None:
    ratios = torch.arange(0, 3.0, 0.1, dtype=torch.float64)
    assert importance_weight(ratios, PolicyGradientWeight("none")).tolist() == [1.0] * len(ratios)
    for cap in (0.5, 1.0, 2.0):
        truncated = PolicyGradientWeight("truncated", upper=cap)
        assert importance_weight(ratios, truncated).tolist() == [min(r, cap) for r in ratios.tolist()]
        # The trust interval excludes both endpoints.
        masked = PolicyGradientWeight("masked", lower=cap / 2, upper=cap)
        assert importance_weight(ratios, masked).tolist() == [r if cap / 2 < r < cap else 0.0 for r in ratios.tolist()]


@pytest.mark.property
def test_nearly_empty_tails_are_clipped_and_counted() -> None:
    tails = torch.logspace(-8, -14, steps=7, dtype=torch.float64)
    trainer_logits = torch.tensor([[8.0, 7.0, -30.0, -30.0]], dtype=torch.float64)
    trainer_log_probs = torch.log_softmax(trainer_logits, dim=-1).expand(len(tails), -1)
    sampler_log_probs = torch.stack((torch.full_like(tails, 0.6), 0.4 - tails), dim=-1).log()

    result = centering_term(
        trainer_log_probs[:, :2].requires_grad_(True),
        sampler_log_probs,
        torch.ones_like(tails),
        PolicyGradientWeight("truncated", upper=2.0),
        MIN_TAIL_MASS,
    )

    assert result.tail_clipped.tolist() == [1.0] * len(tails)
    assert torch.isfinite(result.term).all()
    assert torch.isfinite(result.tail_ratio).all()


def sharded_worker(rank: int, world: int, rendezvous: str) -> None:
    """One tensor-parallel rank: the gradient on its vocab shard must be the dense gradient's slice."""
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world)
    try:
        vocab = 24
        generator = torch.Generator().manual_seed(7)
        trainer_logits = torch.randn(3, vocab, generator=generator, dtype=torch.float64) * 2
        sampler_log_probs = torch.log_softmax(
            trainer_logits + torch.randn(3, vocab, generator=generator, dtype=torch.float64), dim=-1
        )
        gradients = []
        for k, weight in product((1, 5, 24), (*WEIGHTS, PolicyGradientWeight("truncated", upper=2.0))):
            head_ids = torch.topk(sampler_log_probs, k=k, dim=-1).indices
            advantages = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
            shard = slice(rank * vocab // world, (rank + 1) * vocab // world)

            dense = trainer_logits.clone().requires_grad_(True)
            dense_term = centering_term(
                torch.log_softmax(dense, -1).gather(-1, head_ids),
                sampler_log_probs.gather(-1, head_ids),
                advantages,
                weight,
                MIN_TAIL_MASS,
            ).term
            dense_term.sum().backward()
            local = trainer_logits[:, shard].clone().requires_grad_(True)
            at_ids = gather_log_probs_at_ids(local, head_ids, dist.group.WORLD, world, rank)
            local_term = centering_term(
                at_ids, sampler_log_probs.gather(-1, head_ids), advantages, weight, MIN_TAIL_MASS
            ).term
            local_term.sum().backward()
            assert torch.allclose(local_term, dense_term.detach(), atol=1e-9), (rank, local_term, dense_term)
            assert torch.allclose(local.grad, dense.grad[:, shard], atol=1e-9), (
                rank,
                local.grad,
                dense.grad[:, shard],
            )
            gradients.append(local.grad)
        torch.save(torch.stack(gradients), f"{rendezvous}.{rank}")
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
def test_sharded_centering_matches_dense_autograd_for_each_weight_and_support(tmp_path) -> None:
    import torch.multiprocessing as multiprocessing

    # The ranks meet through a file, not a reserved TCP port that another process could take first.
    multiprocessing.spawn(sharded_worker, args=(2, str(tmp_path / "rendezvous")), nprocs=2, join=True)

    gradients = torch.cat(
        [torch.load(tmp_path / f"rendezvous.{rank}", weights_only=True) for rank in range(2)], dim=-1
    )
    assert gradients.shape == (12, 3, 24)
    torch.testing.assert_close(gradients.sum(-1), torch.zeros_like(gradients[:, :, 0]), atol=1e-12, rtol=0)


def test_float32_inputs_track_the_float64_term_when_the_head_covers_nearly_everything() -> None:
    """The coefficients are detached, so they are evaluated wide enough to survive ``1 - head_mass``.

    A head that leaves a tail near ``min_tail_mass`` is the case the correction is most useful in and the
    one float32 handles worst: the subtraction cancels, and the tail ratio and coefficients inherit the
    error. Evaluating the same already-rounded float32 log-probs both ways pins that drift down.
    """
    tail = torch.tensor([0.8e-6, 1.2e-6, 3e-6, 1e-9], dtype=torch.float64)
    head = torch.linspace(1, 3, 128, dtype=torch.float64)
    head /= head.sum()
    trainer = ((1 - tail[:, None]) * head).log().float()
    sampler = ((1 - tail.flip(0)[:, None]) * head.flip(0)).log().float()
    advantages = torch.tensor([0.2, -0.5, 0.1, -0.2])
    weight = PolicyGradientWeight("truncated", upper=2.0)

    def run(dtype: torch_dtype) -> tuple[Tensor, Tensor]:
        inputs = trainer.to(dtype).detach().requires_grad_()
        term = centering_term(inputs, sampler.to(dtype), advantages.to(dtype), weight, 1e-6).term
        (gradient,) = torch.autograd.grad(term.sum(), inputs)
        return term.detach().double(), gradient.double()

    narrow_value, narrow_gradient = run(torch.float32)
    wide_value, wide_gradient = run(torch.float64)

    # The independent algebra the wide path must agree with, straight from the paper's coefficients.
    p, q = trainer.double().exp(), sampler.double().exp()
    rho = (1 - q.sum(-1)).clamp_min(1e-6) / (1 - p.sum(-1)).clamp_min(1e-6)
    alpha = torch.minimum(2 * rho, torch.ones_like(rho))
    expected_gradient = advantages.double()[:, None] * (torch.minimum(p, 2 * q) - alpha[:, None] * p)
    torch.testing.assert_close(wide_gradient, expected_gradient, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(wide_value, (expected_gradient * trainer.double()).sum(-1), atol=1e-12, rtol=1e-10)

    # Float32 storage still rounds the result, but the arithmetic behind it must not add error of its own.
    assert (narrow_value - wide_value).abs().max() < 1e-6
    assert (narrow_gradient - wide_gradient).norm() / wide_gradient.norm() < 1e-6


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 16), st.integers(56, 80), st.integers(0, 15))
@example(1, 60, 0)
@example(2, 60, 0)
@example(8, 60, 7)
def test_small_tail_ratios_and_gradients_are_invariant_to_the_head_order(width, power, offset):
    """The floor applies to the unobserved mass, after accounting for every runner-up."""
    import math

    settings = ScoreCentering(top_k=width, min_tail_mass=2.0**-100)
    # exp(-x) rounds to one in float64 for these x. The input log probabilities still distinguish the tails.
    trainer = torch.full((2, width), -1000.0)
    sampler = trainer.clone()
    trainer[:, 0] = torch.tensor([-(2.0**-power), -(2.0 ** -(power + 12))])
    sampler[:, 0] = trainer[:, 0] * 2
    if width > 1:
        trainer[:, -1] = sampler[:, -1] = torch.tensor([-power - 2.0, -power - 14.0]) * math.log(2)
    if width > 2:
        trainer, sampler = trainer.flip(1), sampler.flip(1)
    trainer, sampler = trainer.roll(offset, 1), sampler.roll(offset, 1)
    trainer.requires_grad_()

    def tail(row):
        values = sorted(row, reverse=True)
        return -math.expm1(values[0]) - math.fsum(map(math.exp, values[1:]))

    rho = torch.tensor([tail(q) / tail(p) for q, p in zip(sampler.tolist(), trainer.tolist(), strict=True)])
    for weight in WEIGHTS:
        trainer.grad = None
        result = centering_term(trainer, sampler, torch.ones(2), weight, settings.min_tail_mass)

        torch.testing.assert_close(result.tail_ratio, rho)
        assert not result.tail_clipped.any()
        expected = sampler.exp() * importance_weight((trainer.detach() - sampler).exp(), weight)
        expected -= (rho * importance_weight(1 / rho, weight))[:, None] * trainer.detach().exp()
        result.term.sum().backward()
        torch.testing.assert_close(trainer.grad, expected)
